use axum::{
    extract::{Multipart, State},
    http::{HeaderMap, StatusCode},
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    routing::{get, post},
    Json, Router,
};
use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use futures_util::stream;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::{HashMap, VecDeque},
    convert::Infallible,
    env,
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::sync::{oneshot, Notify, RwLock};
use uuid::Uuid;

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ArenaModel {
    id: String,
    uuid: String,
    modality: String,
    owned_by: String,
}

#[derive(Clone, Debug, Serialize)]
struct EvalJob {
    job_id: String,
    eval_id: String,
    user_message_id: String,
    model_a_message_id: String,
    model_b_message_id: String,
    mode: String,
    model_a_id: String,
    model_b_id: String,
    prompt: String,
    attachments: Vec<Value>,
    modality: String,
}

#[derive(Deserialize)]
struct JobResultSubmission {
    job_id: String,
    ok: bool,
    status: Option<u16>,
    raw_stream: Option<String>,
    error: Option<String>,
}

struct AppState {
    http: Client,
    api_key: String,
    models: RwLock<HashMap<String, ArenaModel>>,
    job_queue: RwLock<VecDeque<EvalJob>>,
    job_notify: Notify,
    waiters: RwLock<HashMap<String, oneshot::Sender<JobResultSubmission>>>,
    last_worker_seen: RwLock<Option<Instant>>,
}

#[derive(Deserialize)]
struct ChatCompletionRequest {
    model: Option<String>,
    messages: Vec<Value>,
    stream: Option<bool>,
}

#[derive(Deserialize)]
struct ImageGenRequest {
    model: Option<String>,
    prompt: String,
    response_format: Option<String>,
}

#[derive(Deserialize)]
struct VideoGenRequest {
    model: Option<String>,
    prompt: String,
    image: Option<String>,
}

#[derive(Deserialize)]
struct CompareRequest {
    prompt: String,
    model_a: Option<String>,
    model_b: Option<String>,
    modality: Option<String>,
}

#[derive(Deserialize)]
struct SessionPushRequest {
    models: Option<Vec<ArenaModel>>,
}

struct ArenaEvalResult {
    text_a: String,
    reasoning_a: String,
    media_a: Vec<String>,
    text_b: String,
    media_b: Vec<String>,
}

fn default_models() -> HashMap<String, ArenaModel> {
    let list = vec![
        ArenaModel {
            id: "gpt-6.1-terra-low".into(),
            uuid: "01a17964-d631-70ad-99d5-54f60ed1b6cd".into(),
            modality: "chat".into(),
            owned_by: "openai".into(),
        },
        ArenaModel {
            id: "arena-auto".into(),
            uuid: "01a17964-d631-70ad-99d5-54f60ed1b6cd".into(),
            modality: "chat".into(),
            owned_by: "arena".into(),
        },
        ArenaModel {
            id: "arena-battle".into(),
            uuid: "".into(),
            modality: "chat".into(),
            owned_by: "arena".into(),
        },
        ArenaModel {
            id: "arena-search".into(),
            uuid: "".into(),
            modality: "search".into(),
            owned_by: "arena".into(),
        },
        ArenaModel {
            id: "arena-image".into(),
            uuid: "".into(),
            modality: "image".into(),
            owned_by: "arena".into(),
        },
        ArenaModel {
            id: "arena-video".into(),
            uuid: "".into(),
            modality: "video".into(),
            owned_by: "arena".into(),
        },
    ];
    list.into_iter().map(|m| (m.id.clone(), m)).collect()
}

#[tokio::main]
async fn main() {
    let api_key = env::var("API_KEY").unwrap_or_else(|_| "sk-naveed-arena-2026".into());

    let http = Client::builder()
        .timeout(Duration::from_secs(120))
        .build()
        .expect("Failed to build reqwest client");

    let state = Arc::new(AppState {
        http,
        api_key,
        models: RwLock::new(default_models()),
        job_queue: RwLock::new(VecDeque::new()),
        job_notify: Notify::new(),
        waiters: RwLock::new(HashMap::new()),
        last_worker_seen: RwLock::new(None),
    });

    let app = Router::new()
        .route("/", get(health_check))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/images/generations", post(image_generations))
        .route("/v1/images/edits", post(image_edits))
        .route("/v1/videos/generations", post(video_generations))
        .route("/v1/arena/compare", post(arena_compare))
        .route("/v1/arena/session", post(push_session))
        .route("/v1/arena/next-job", get(next_job))
        .route("/v1/arena/job-result", post(submit_job_result))
        .with_state(state);

    let port: u16 = env::var("PORT")
        .ok()
        .and_then(|p| p.parse().ok())
        .unwrap_or(10000);
    let addr = format!("0.0.0.0:{}", port);
    println!("[RustArenaBridge] Listening on http://{}", addr);

    let listener = tokio::net::TcpListener::bind(&addr).await.unwrap();
    axum::serve(listener, app).await.unwrap();
}

async fn health_check(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let model_count = state.models.read().await.len();
    let worker_connected = state
        .last_worker_seen
        .read()
        .await
        .map(|t| t.elapsed() < Duration::from_secs(35))
        .unwrap_or(false);
    Json(json!({
        "status": "ok",
        "service": "RustArenaBridge",
        "browser_worker_connected": worker_connected,
        "registered_models": model_count
    }))
}

fn check_auth(headers: &HeaderMap, expected: &str) -> bool {
    if let Some(auth) = headers.get("authorization").and_then(|v| v.to_str().ok()) {
        let token = auth.strip_prefix("Bearer ").unwrap_or(auth).trim();
        return token == expected;
    }
    false
}

async fn list_models(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Json<Value>, StatusCode> {
    if !check_auth(&headers, &state.api_key) {
        return Err(StatusCode::UNAUTHORIZED);
    }
    let models = state.models.read().await;
    let mut data: Vec<Value> = models
        .values()
        .map(|m| {
            json!({
                "id": m.id,
                "object": "model",
                "owned_by": m.owned_by,
                "modality": m.modality,
                "arena_uuid": m.uuid
            })
        })
        .collect();
    data.sort_by(|a, b| a["id"].as_str().cmp(&b["id"].as_str()));
    Ok(Json(json!({ "object": "list", "data": data })))
}

async fn push_session(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(payload): Json<SessionPushRequest>,
) -> Result<Json<Value>, StatusCode> {
    if !check_auth(&headers, &state.api_key) {
        return Err(StatusCode::UNAUTHORIZED);
    }
    *state.last_worker_seen.write().await = Some(Instant::now());
    if let Some(models) = payload.models {
        let mut map = state.models.write().await;
        for m in models {
            map.insert(m.id.clone(), m);
        }
    }
    Ok(Json(json!({
        "status": "ok",
        "total_models": state.models.read().await.len()
    })))
}

async fn next_job(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Json<Value>, StatusCode> {
    if !check_auth(&headers, &state.api_key) {
        return Err(StatusCode::UNAUTHORIZED);
    }
    *state.last_worker_seen.write().await = Some(Instant::now());

    if let Some(job) = state.job_queue.write().await.pop_front() {
        return Ok(Json(json!({ "job": job })));
    }

    let _ = tokio::time::timeout(Duration::from_secs(20), state.job_notify.notified()).await;
    *state.last_worker_seen.write().await = Some(Instant::now());

    if let Some(job) = state.job_queue.write().await.pop_front() {
        Ok(Json(json!({ "job": job })))
    } else {
        Ok(Json(json!({ "job": Value::Null })))
    }
}

async fn submit_job_result(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(sub): Json<JobResultSubmission>,
) -> Result<Json<Value>, StatusCode> {
    if !check_auth(&headers, &state.api_key) {
        return Err(StatusCode::UNAUTHORIZED);
    }
    *state.last_worker_seen.write().await = Some(Instant::now());
    if let Some(tx) = state.waiters.write().await.remove(&sub.job_id) {
        let _ = tx.send(sub);
    }
    Ok(Json(json!({ "status": "ok" })))
}

async fn resolve_model(state: &Arc<AppState>, requested: Option<&str>, fallback_modality: &str) -> (String, String) {
    let name = requested.unwrap_or("gpt-6.1-terra-low").trim();
    if name.len() == 36 && name.chars().filter(|c| *c == '-').count() == 4 {
        return (name.to_string(), fallback_modality.to_string());
    }
    let map = state.models.read().await;
    let pick_for_modality = |target_mod: &str| -> String {
        for cand in map.values() {
            if cand.modality == target_mod && !cand.uuid.is_empty() {
                return cand.uuid.clone();
            }
        }
        String::new()
    };

    if let Some(m) = map.get(name) {
        let mod_str = if fallback_modality != "chat" {
            fallback_modality.to_string()
        } else {
            m.modality.clone()
        };
        let uuid = if m.uuid.is_empty() && mod_str != "chat" {
            pick_for_modality(&mod_str)
        } else {
            m.uuid.clone()
        };
        return (uuid, mod_str);
    }
    let lower = name.to_lowercase();
    for m in map.values() {
        if m.id.to_lowercase() == lower {
            let mod_str = if fallback_modality != "chat" {
                fallback_modality.to_string()
            } else {
                m.modality.clone()
            };
            let uuid = if m.uuid.is_empty() && mod_str != "chat" {
                pick_for_modality(&mod_str)
            } else {
                m.uuid.clone()
            };
            return (uuid, mod_str);
        }
    }
    if fallback_modality != "chat" {
        let uuid = pick_for_modality(fallback_modality);
        return (uuid, fallback_modality.to_string());
    }
    if fallback_modality == "chat" && !lower.contains("battle") {
        ("01a17964-d631-70ad-99d5-54f60ed1b6cd".into(), "chat".into())
    } else {
        ("".into(), fallback_modality.into())
    }
}

fn extract_prompt_and_attachments(messages: &[Value]) -> (String, Vec<Value>) {
    let mut prompt_lines = Vec::new();
    let mut attachments = Vec::new();

    for msg in messages {
        let role = msg["role"].as_str().unwrap_or("user");
        let prefix = match role {
            "system" => "System: ",
            "assistant" => "Assistant: ",
            _ => "",
        };

        if let Some(text) = msg["content"].as_str() {
            prompt_lines.push(format!("{}{}", prefix, text));
        } else if let Some(parts) = msg["content"].as_array() {
            let mut part_texts = Vec::new();
            for p in parts {
                match p["type"].as_str().unwrap_or("") {
                    "text" => {
                        if let Some(t) = p["text"].as_str() {
                            part_texts.push(t.to_string());
                        }
                    }
                    "image_url" => {
                        let url = p["image_url"]["url"]
                            .as_str()
                            .or_else(|| p["image_url"].as_str())
                            .unwrap_or("");
                        if !url.is_empty() {
                            let content_type = if url.starts_with("data:image/jpeg") {
                                "image/jpeg"
                            } else if url.starts_with("data:image/webp") {
                                "image/webp"
                            } else {
                                "image/png"
                            };
                            attachments.push(json!({
                                "name": format!("upload-{}.png", Uuid::new_v4()),
                                "contentType": content_type,
                                "url": url
                            }));
                        }
                    }
                    _ => {}
                }
            }
            if !part_texts.is_empty() {
                prompt_lines.push(format!("{}{}", prefix, part_texts.join("\n")));
            }
        }
    }

    (prompt_lines.join("\n\n"), attachments)
}

fn collect_urls(val: &Value, out: &mut Vec<String>) {
    match val {
        Value::String(s) => {
            if (s.starts_with("https://") || s.starts_with("http://")) && !out.contains(s) {
                out.push(s.clone());
            }
        }
        Value::Array(arr) => {
            for item in arr {
                collect_urls(item, out);
            }
        }
        Value::Object(map) => {
            for (k, v) in map {
                if k == "url" || k == "image" || k == "video" || k == "src" || v.is_array() || v.is_object() {
                    collect_urls(v, out);
                }
            }
        }
        _ => {}
    }
}

async fn call_arena_evaluation(
    state: &Arc<AppState>,
    prompt: &str,
    attachments: Vec<Value>,
    model_a_uuid: &str,
    model_b_uuid: Option<&str>,
    modality: &str,
) -> Result<ArenaEvalResult, String> {
    let job_id = Uuid::new_v4().to_string();
    let mode = if model_a_uuid.is_empty() {
        "battle".to_string()
    } else {
        "direct-battle".to_string()
    };

    let job = EvalJob {
        job_id: job_id.clone(),
        eval_id: Uuid::now_v7().to_string(),
        user_message_id: Uuid::now_v7().to_string(),
        model_a_message_id: Uuid::now_v7().to_string(),
        model_b_message_id: Uuid::now_v7().to_string(),
        mode,
        model_a_id: model_a_uuid.to_string(),
        model_b_id: model_b_uuid.unwrap_or("").to_string(),
        prompt: prompt.to_string(),
        attachments,
        modality: modality.to_string(),
    };

    let (tx, rx) = oneshot::channel();
    state.waiters.write().await.insert(job_id.clone(), tx);
    state.job_queue.write().await.push_back(job);
    state.job_notify.notify_one();

    let timeout_secs = if modality == "video" { 480 } else { 150 };
    let sub = match tokio::time::timeout(Duration::from_secs(timeout_secs), rx).await {
        Ok(Ok(res)) => res,
        Ok(Err(_)) => return Err("Worker channel closed unexpectedly.".into()),
        Err(_) => {
            state.waiters.write().await.remove(&job_id);
            return Err("Timed out waiting for Chrome Arena worker. Keep https://arena.ai/chat open in Chrome.".into());
        }
    };

    if !sub.ok {
        return Err(sub.error.unwrap_or_else(|| {
            format!("Arena returned HTTP {}", sub.status.unwrap_or(500))
        }));
    }

    let raw = sub.raw_stream.unwrap_or_default();
    let mut text_a = String::new();
    let mut reasoning_a = String::new();
    let mut media_a = Vec::new();
    let mut text_b = String::new();
    let mut media_b = Vec::new();

    for line in raw.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("a0:") {
            if let Ok(s) = serde_json::from_str::<String>(rest) {
                text_a.push_str(&s);
            }
        } else if let Some(rest) = line.strip_prefix("b0:") {
            if let Ok(s) = serde_json::from_str::<String>(rest) {
                text_b.push_str(&s);
            }
        } else if let Some(rest) = line.strip_prefix("ag:") {
            if let Ok(s) = serde_json::from_str::<String>(rest) {
                reasoning_a.push_str(&s);
            }
        } else if let Some(rest) = line.strip_prefix("a2:") {
            if let Ok(v) = serde_json::from_str::<Value>(rest) {
                collect_urls(&v, &mut media_a);
            }
        } else if let Some(rest) = line.strip_prefix("b2:") {
            if let Ok(v) = serde_json::from_str::<Value>(rest) {
                collect_urls(&v, &mut media_b);
            }
        } else if let Some(rest) = line.strip_prefix("3:") {
            return Err(format!("Arena stream error: {}", rest));
        }
    }

    Ok(ArenaEvalResult {
        text_a,
        reasoning_a,
        media_a,
        text_b,
        media_b,
    })
}

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    if !check_auth(&headers, &state.api_key) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "Invalid API key"}))).into_response();
    }

    let model_name = req.model.clone().unwrap_or_else(|| "gpt-6.1-terra-low".into());
    let (model_uuid, modality) = resolve_model(&state, Some(&model_name), "chat").await;
    let (prompt, attachments) = extract_prompt_and_attachments(&req.messages);

    let eval = match call_arena_evaluation(&state, &prompt, attachments, &model_uuid, None, &modality).await {
        Ok(r) => r,
        Err(e) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "error": { "message": e, "type": "arena_bridge_error" } })),
            )
                .into_response();
        }
    };

    let mut full_content = String::new();
    if !eval.reasoning_a.is_empty() {
        full_content.push_str("<think>\n");
        full_content.push_str(&eval.reasoning_a);
        full_content.push_str("\n</think>\n\n");
    }
    full_content.push_str(&eval.text_a);
    for url in &eval.media_a {
        if !full_content.contains(url) {
            full_content.push_str(&format!("\n\n![Arena Output]({})", url));
        }
    }
    if full_content.trim().is_empty() && !eval.text_b.is_empty() {
        full_content = eval.text_b;
    }

    let id = format!("chatcmpl-{}", Uuid::new_v4());
    let created = chrono::Utc::now().timestamp();

    if req.stream.unwrap_or(false) {
        let chunk = json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [{
                "index": 0,
                "delta": { "role": "assistant", "content": full_content },
                "finish_reason": "stop"
            }]
        });
        let events = vec![
            Ok::<Event, Infallible>(Event::default().data(chunk.to_string())),
            Ok::<Event, Infallible>(Event::default().data("[DONE]")),
        ];
        return Sse::new(stream::iter(events))
            .keep_alive(KeepAlive::default())
            .into_response();
    }

    Json(json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model_name,
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": full_content },
            "finish_reason": "stop"
        }],
        "usage": { "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0 }
    }))
    .into_response()
}

async fn image_generations(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<ImageGenRequest>,
) -> Response {
    if !check_auth(&headers, &state.api_key) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "Invalid API key"}))).into_response();
    }

    let (model_uuid, _) = resolve_model(&state, req.model.as_deref(), "image").await;
    let eval = match call_arena_evaluation(&state, &req.prompt, vec![], &model_uuid, None, "image").await {
        Ok(r) => r,
        Err(e) => {
            return (StatusCode::BAD_GATEWAY, Json(json!({ "error": { "message": e } }))).into_response();
        }
    };

    let mut urls = eval.media_a;
    urls.extend(eval.media_b);

    let mut data = Vec::new();
    for url in urls {
        if req.response_format.as_deref() == Some("b64_json") {
            if let Ok(resp) = state.http.get(&url).send().await {
                if let Ok(bytes) = resp.bytes().await {
                    data.push(json!({ "b64_json": B64.encode(bytes), "url": url }));
                    continue;
                }
            }
        }
        data.push(json!({ "url": url }));
    }

    Json(json!({
        "created": chrono::Utc::now().timestamp(),
        "data": data,
        "text": eval.text_a
    }))
    .into_response()
}

async fn image_edits(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    mut multipart: Multipart,
) -> Response {
    if !check_auth(&headers, &state.api_key) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "Invalid API key"}))).into_response();
    }

    let mut prompt = String::new();
    let mut model = None;
    let mut image_url = String::new();

    while let Ok(Some(field)) = multipart.next_field().await {
        let name = field.name().unwrap_or("").to_string();
        if name == "prompt" {
            prompt = field.text().await.unwrap_or_default();
        } else if name == "model" {
            model = Some(field.text().await.unwrap_or_default());
        } else if name == "image" {
            let ct = field.content_type().unwrap_or("image/png").to_string();
            if let Ok(bytes) = field.bytes().await {
                image_url = format!("data:{};base64,{}", ct, B64.encode(bytes));
            }
        }
    }

    let attachments = if image_url.is_empty() {
        vec![]
    } else {
        vec![json!({
            "name": format!("edit-{}.png", Uuid::new_v4()),
            "contentType": "image/png",
            "url": image_url
        })]
    };

    let (model_uuid, _) = resolve_model(&state, model.as_deref(), "image").await;
    let eval = match call_arena_evaluation(&state, &prompt, attachments, &model_uuid, None, "image").await {
        Ok(r) => r,
        Err(e) => {
            return (StatusCode::BAD_GATEWAY, Json(json!({ "error": { "message": e } }))).into_response();
        }
    };

    let mut urls = eval.media_a;
    urls.extend(eval.media_b);
    let data: Vec<Value> = urls.into_iter().map(|url| json!({ "url": url })).collect();

    Json(json!({
        "created": chrono::Utc::now().timestamp(),
        "data": data,
        "text": eval.text_a
    }))
    .into_response()
}

async fn video_generations(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<VideoGenRequest>,
) -> Response {
    if !check_auth(&headers, &state.api_key) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "Invalid API key"}))).into_response();
    }

    let attachments = if let Some(img) = req.image {
        vec![json!({
            "name": format!("frame-{}.png", Uuid::new_v4()),
            "contentType": "image/png",
            "url": img
        })]
    } else {
        vec![]
    };

    let (model_uuid, _) = resolve_model(&state, req.model.as_deref(), "video").await;
    let eval = match call_arena_evaluation(&state, &req.prompt, attachments, &model_uuid, None, "video").await {
        Ok(r) => r,
        Err(e) => {
            return (StatusCode::BAD_GATEWAY, Json(json!({ "error": { "message": e } }))).into_response();
        }
    };

    let mut data = Vec::new();
    for url in eval.media_a {
        data.push(json!({ "side": "A", "url": url }));
    }
    for url in eval.media_b {
        data.push(json!({ "side": "B", "url": url }));
    }

    Json(json!({
        "created": chrono::Utc::now().timestamp(),
        "data": data,
        "text_a": eval.text_a,
        "text_b": eval.text_b
    }))
    .into_response()
}

async fn arena_compare(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<CompareRequest>,
) -> Response {
    if !check_auth(&headers, &state.api_key) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "Invalid API key"}))).into_response();
    }

    let mod_str = req.modality.as_deref().unwrap_or("chat");
    let (uuid_a, _) = resolve_model(&state, req.model_a.as_deref(), mod_str).await;
    let uuid_b = if let Some(ref b) = req.model_b {
        let (u, _) = resolve_model(&state, Some(b), mod_str).await;
        if u.is_empty() { None } else { Some(u) }
    } else {
        None
    };

    let eval = match call_arena_evaluation(&state, &req.prompt, vec![], &uuid_a, uuid_b.as_deref(), mod_str).await {
        Ok(r) => r,
        Err(e) => {
            return (StatusCode::BAD_GATEWAY, Json(json!({ "error": { "message": e } }))).into_response();
        }
    };

    Json(json!({
        "created": chrono::Utc::now().timestamp(),
        "model_a": { "text": eval.text_a, "reasoning": eval.reasoning_a, "media": eval.media_a },
        "model_b": { "text": eval.text_b, "media": eval.media_b }
    }))
    .into_response()
}

