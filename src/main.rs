use axum::{
    extract::{Multipart, Query, State},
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
    collections::{HashMap, HashSet, VecDeque},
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
    #[serde(default)]
    supports_vision: bool,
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
    disabled_uuids: RwLock<HashSet<String>>,
    discovered_routes: RwLock<Vec<String>>,
    captured_templates: RwLock<HashMap<String, Value>>,
    video_jobs: RwLock<HashMap<String, Value>>,
    job_queue: RwLock<VecDeque<EvalJob>>,
    job_notify: Notify,
    waiters: RwLock<HashMap<String, oneshot::Sender<JobResultSubmission>>>,
    last_worker_seen: RwLock<Option<Instant>>,
}

#[derive(Deserialize)]
struct ModelsQuery {
    modality: Option<String>,
}

#[derive(Deserialize)]
struct VideoStatusQuery {
    job_id: String,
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
    #[serde(rename = "async")]
    is_async: Option<bool>,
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
    routes: Option<Vec<String>>,
    templates: Option<HashMap<String, Value>>,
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
            id: "arena-chat".into(),
            uuid: "".into(),
            modality: "chat".into(),
            owned_by: "arena".into(),
            supports_vision: true,
        },
        ArenaModel {
            id: "arena-vision".into(),
            uuid: "".into(),
            modality: "chat".into(),
            owned_by: "arena".into(),
            supports_vision: true,
        },
        ArenaModel {
            id: "arena-code".into(),
            uuid: "".into(),
            modality: "code".into(),
            owned_by: "arena".into(),
            supports_vision: false,
        },
        ArenaModel {
            id: "arena-search".into(),
            uuid: "".into(),
            modality: "search".into(),
            owned_by: "arena".into(),
            supports_vision: false,
        },
        ArenaModel {
            id: "arena-image".into(),
            uuid: "".into(),
            modality: "image".into(),
            owned_by: "arena".into(),
            supports_vision: false,
        },
        ArenaModel {
            id: "arena-video".into(),
            uuid: "".into(),
            modality: "video".into(),
            owned_by: "arena".into(),
            supports_vision: false,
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
        disabled_uuids: RwLock::new(HashSet::new()),
        discovered_routes: RwLock::new(Vec::new()),
        captured_templates: RwLock::new(HashMap::new()),
        video_jobs: RwLock::new(HashMap::new()),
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
        .route("/v1/videos/status", get(video_status))
        .route("/v1/arena/compare", post(arena_compare))
        .route("/v1/arena/session", post(push_session))
        .route("/v1/arena/next-job", get(next_job))
        .route("/v1/arena/job-result", post(submit_job_result))
        .route("/v1/arena/debug", get(arena_debug))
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
    let routes = state.discovered_routes.read().await.clone();
    Json(json!({
        "status": "ok",
        "version": "1.2.0",
        "service": "RustArenaBridge",
        "browser_worker_connected": worker_connected,
        "registered_models": model_count,
        "discovered_api_routes": routes
    }))
}

fn check_auth(headers: &HeaderMap, expected: &str) -> bool {
    if let Some(auth) = headers.get("authorization").and_then(|v| v.to_str().ok()) {
        let token = auth.strip_prefix("Bearer ").unwrap_or(auth).trim();
        return token == expected;
    }
    false
}

async fn arena_debug(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Json<Value>, StatusCode> {
    if !check_auth(&headers, &state.api_key) {
        return Err(StatusCode::UNAUTHORIZED);
    }
    Ok(Json(json!({
        "registered_models": state.models.read().await.len(),
        "discovered_api_routes": *state.discovered_routes.read().await,
        "captured_templates": *state.captured_templates.read().await
    })))
}

async fn list_models(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<ModelsQuery>,
) -> Result<Json<Value>, StatusCode> {
    if !check_auth(&headers, &state.api_key) {
        return Err(StatusCode::UNAUTHORIZED);
    }
    let filter = q.modality.map(|s| s.to_lowercase());
    let models = state.models.read().await;
    let mut data: Vec<Value> = models
        .values()
        .filter(|m| match filter.as_deref() {
            Some("vision") => m.supports_vision,
            Some(f) => m.modality.to_lowercase() == f,
            None => true,
        })
        .map(|m| {
            json!({
                "id": m.id,
                "object": "model",
                "owned_by": m.owned_by,
                "modality": m.modality,
                "supports_vision": m.supports_vision,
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
    let disabled = state.disabled_uuids.read().await.clone();

    if let Some(models) = payload.models {
        if !models.is_empty() {
            let mut map = state.models.write().await;
            for m in models {
                if !m.id.is_empty() && !m.uuid.is_empty() && !disabled.contains(&m.uuid) {
                    map.insert(m.id.clone(), m);
                }
            }
        }
    }
    if let Some(routes) = payload.routes {
        if !routes.is_empty() {
            *state.discovered_routes.write().await = routes;
        }
    }
    if let Some(templates) = payload.templates {
        if !templates.is_empty() {
            let mut tmap = state.captured_templates.write().await;
            for (k, v) in templates {
                tmap.insert(k, v);
            }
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
    let need_sync = state.models.read().await.len() <= 10;

    if let Some(job) = state.job_queue.write().await.pop_front() {
        return Ok(Json(json!({ "job": job, "need_sync": need_sync })));
    }

    let _ = tokio::time::timeout(Duration::from_secs(20), state.job_notify.notified()).await;
    *state.last_worker_seen.write().await = Some(Instant::now());
    let need_sync = state.models.read().await.len() <= 10;

    if let Some(job) = state.job_queue.write().await.pop_front() {
        Ok(Json(json!({ "job": job, "need_sync": need_sync })))
    } else {
        Ok(Json(json!({ "job": Value::Null, "need_sync": need_sync })))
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

fn ranked_candidates_for_category(
    map: &HashMap<String, ArenaModel>,
    disabled: &HashSet<String>,
    category: &str,
    needs_vision: bool,
) -> Vec<(String, String, String)> {
    if category == "video" {
        let mut out = vec![("arena-video-battle".into(), "".into(), "video".into())];
        for kw in ["wan2.7-t2v", "seedance-v1-pro", "kling-v3", "hailuo-3"] {
            if let Some(m) = map.values().find(|m| {
                !m.uuid.is_empty() && !disabled.contains(&m.uuid) && m.modality == "video" && m.id.to_lowercase().contains(kw)
            }) {
                out.push((m.id.clone(), m.uuid.clone(), "video".into()));
                break;
            }
        }
        return out;
    }

    let preferred_keywords: &[&str] = match category {
        "search" => &[
            "gpt-6.1-terra-low",
            "grok-4.7-xhigh",
            "claude-haiku-5.5-high",
            "deepseek-v4.1-flash-max",
            "kimi-k3",
            "mimo-v2.6-pro",
        ],
        "image" => &[
            "seedream-5.5",
            "ideogram-4-6",
            "flux-3.1-image",
            "recraft-v4.1-flash-v2",
            "seedream-5.0-pro",
        ],
        "code" => &[
            "claude-opus-5.5-high",
            "claude-sonnet-5-5-high",
            "gemini-4-hydrogen-high",
            "gpt-6-luna-max",
        ],
        _ if needs_vision => &[
            "gemini-4-neon-high",
            "gemini-4-hydrogen-high",
            "claude-sonnet-5-5-high",
            "gpt-6-luna-max",
        ],
        _ => &[
            "gemini-4-hydrogen-high",
            "claude-sonnet-5-5-high",
            "gpt-6-luna-max",
            "kimi-k3",
        ],
    };

    let mut out = Vec::new();
    let mut seen_uuids = HashSet::new();

    let push_if_valid = |m: &ArenaModel, out: &mut Vec<(String, String, String)>, seen: &mut HashSet<String>| {
        if m.uuid.is_empty() || disabled.contains(&m.uuid) || seen.contains(&m.uuid) {
            return;
        }
        if needs_vision && !m.supports_vision {
            return;
        }
        if category != "chat" && m.modality != category {
            return;
        }
        if category == "image" {
            let l = m.id.to_lowercase();
            if l.contains("edit") || l.contains("inpaint") || l.contains("upscale") || l.contains("img2img") || l.contains("kontext") {
                return;
            }
        }
        seen.insert(m.uuid.clone());
        let arena_mod = if m.modality == "code" {
            "chat".to_string()
        } else {
            m.modality.clone()
        };
        out.push((m.id.clone(), m.uuid.clone(), arena_mod));
    };

    for kw in preferred_keywords {
        let kw_lower = kw.to_lowercase();
        for m in map.values() {
            if m.id.to_lowercase().contains(&kw_lower) {
                push_if_valid(m, &mut out, &mut seen_uuids);
            }
        }
    }

    let mut remaining: Vec<&ArenaModel> = map.values().collect();
    remaining.sort_by(|a, b| a.id.cmp(&b.id));
    for m in remaining {
        push_if_valid(m, &mut out, &mut seen_uuids);
    }

    out.truncate(2);
    out
}

async fn resolve_candidates(
    state: &Arc<AppState>,
    requested: Option<&str>,
    fallback_modality: &str,
    needs_vision: bool,
) -> Result<Vec<(String, String, String)>, String> {
    let raw_req = requested.unwrap_or("").trim();
    if raw_req.len() == 36 && raw_req.chars().filter(|c| *c == '-').count() == 4 {
        return Ok(vec![(
            raw_req.to_string(),
            raw_req.to_string(),
            fallback_modality.to_string(),
        )]);
    }

    let map = state.models.read().await;
    let disabled = state.disabled_uuids.read().await;
    let lower = raw_req.to_lowercase();

    let alias_category = match lower.as_str() {
        "" | "arena-auto" | "arena-chat" => Some("chat"),
        "arena-vision" => Some("vision"),
        "arena-search" => Some("search"),
        "arena-image" => Some("image"),
        "arena-video" | "arena-video-battle" => Some("video"),
        "arena-code" => Some("code"),
        _ => None,
    };

    if let Some(cat) = alias_category {
        let target_cat = if fallback_modality != "chat" {
            fallback_modality
        } else if cat == "vision" {
            "chat"
        } else {
            cat
        };
        let vision_req = needs_vision || cat == "vision";
        let cands = ranked_candidates_for_category(&map, &disabled, target_cat, vision_req);
        if !cands.is_empty() {
            return Ok(cands);
        }
        return Err(format!(
            "No active '{}' models synced yet ({} total models loaded). Keep https://arena.ai/chat open in Chrome.",
            target_cat,
            map.len()
        ));
    }

    if let Some(m) = map
        .get(raw_req)
        .or_else(|| map.values().find(|m| m.id.to_lowercase() == lower))
    {
        if !m.uuid.is_empty() {
            let arena_mod = if fallback_modality != "chat" {
                fallback_modality.to_string()
            } else if m.modality == "code" {
                "chat".to_string()
            } else {
                m.modality.clone()
            };
            return Ok(vec![(m.id.clone(), m.uuid.clone(), arena_mod)]);
        }
    }

    Err(format!(
        "Model '{}' not found in synced Arena catalog ({} models loaded). Call GET /v1/models to list available models.",
        raw_req,
        map.len()
    ))
}

async fn mark_model_unavailable(state: &Arc<AppState>, uuid: &str) {
    if uuid.is_empty() {
        return;
    }
    state.disabled_uuids.write().await.insert(uuid.to_string());
    state.models.write().await.retain(|_, m| m.uuid != uuid);
}

fn is_permanent_unavailable_error(err: &str) -> bool {
    let lower = err.to_lowercase();
    lower.contains("no longer available")
        || lower.contains("not available for user selection")
        || lower.contains("models not found")
}

fn is_retryable_model_error(err: &str) -> bool {
    let lower = err.to_lowercase();
    is_permanent_unavailable_error(err)
        || lower.contains("429")
        || lower.contains("prompt failed")
        || lower.contains("rate limit")
        || lower.contains("overloaded")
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
                            let content_type = if url.starts_with("data:image/jpeg")
                                || url.ends_with(".jpg")
                                || url.ends_with(".jpeg")
                            {
                                "image/jpeg"
                            } else if url.starts_with("data:image/webp") || url.ends_with(".webp") {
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

async fn run_with_fallback(
    state: &Arc<AppState>,
    candidates: Vec<(String, String, String)>,
    prompt: &str,
    attachments: Vec<Value>,
) -> Result<(String, ArenaEvalResult), (String, String)> {
    let mut last_err = String::from("No candidates available");
    let mut last_model = String::new();

    for (idx, (name, uuid, modality)) in candidates.into_iter().enumerate() {
        if idx > 0 {
            tokio::time::sleep(Duration::from_secs(2)).await;
        }
        last_model = name.clone();
        match call_arena_evaluation(state, prompt, attachments.clone(), &uuid, None, &modality).await {
            Ok(res) => return Ok((name, res)),
            Err(e) => {
                if is_permanent_unavailable_error(&e) {
                    mark_model_unavailable(state, &uuid).await;
                    last_err = e;
                    continue;
                }
                if is_retryable_model_error(&e) {
                    last_err = e;
                    break;
                }
                return Err((name, e));
            }
        }
    }

    Err((last_model, last_err))
}

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    if !check_auth(&headers, &state.api_key) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "Invalid API key"}))).into_response();
    }

    let (prompt, attachments) = extract_prompt_and_attachments(&req.messages);
    let has_images = !attachments.is_empty();
    let candidates = match resolve_candidates(&state, req.model.as_deref(), "chat", has_images).await {
        Ok(v) => v,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": { "message": e, "type": "model_resolution_error" } })),
            )
                .into_response();
        }
    };

    let (resolved_name, eval) = match run_with_fallback(&state, candidates, &prompt, attachments).await {
        Ok(r) => r,
        Err((model_name, e)) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "error": { "message": e, "type": "arena_bridge_error", "resolved_model": model_name } })),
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
            "model": resolved_name,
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
        "model": resolved_name,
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

    let candidates = match resolve_candidates(&state, req.model.as_deref(), "image", false).await {
        Ok(v) => v,
        Err(e) => {
            return (StatusCode::BAD_REQUEST, Json(json!({ "error": { "message": e } }))).into_response();
        }
    };

    let (resolved_name, eval) = match run_with_fallback(&state, candidates, &req.prompt, vec![]).await {
        Ok(r) => r,
        Err((model_name, e)) => {
            return (StatusCode::BAD_GATEWAY, Json(json!({ "error": { "message": e, "resolved_model": model_name } }))).into_response();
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
        "model": resolved_name,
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

    let candidates = match resolve_candidates(&state, model.as_deref(), "image", false).await {
        Ok(v) => v,
        Err(e) => {
            return (StatusCode::BAD_REQUEST, Json(json!({ "error": { "message": e } }))).into_response();
        }
    };

    let (resolved_name, eval) = match run_with_fallback(&state, candidates, &prompt, attachments).await {
        Ok(r) => r,
        Err((model_name, e)) => {
            return (StatusCode::BAD_GATEWAY, Json(json!({ "error": { "message": e, "resolved_model": model_name } }))).into_response();
        }
    };

    let mut urls = eval.media_a;
    urls.extend(eval.media_b);
    let data: Vec<Value> = urls.into_iter().map(|url| json!({ "url": url })).collect();

    Json(json!({
        "created": chrono::Utc::now().timestamp(),
        "model": resolved_name,
        "data": data,
        "text": eval.text_a
    }))
    .into_response()
}

fn format_video_response(resolved_name: &str, eval: ArenaEvalResult) -> Value {
    let mut data = Vec::new();
    for url in eval.media_a {
        data.push(json!({ "side": "A", "url": url }));
    }
    for url in eval.media_b {
        data.push(json!({ "side": "B", "url": url }));
    }
    json!({
        "created": chrono::Utc::now().timestamp(),
        "model": resolved_name,
        "data": data,
        "text_a": eval.text_a,
        "text_b": eval.text_b
    })
}

async fn video_status(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<VideoStatusQuery>,
) -> Response {
    if !check_auth(&headers, &state.api_key) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "Invalid API key"}))).into_response();
    }
    match state.video_jobs.read().await.get(&q.job_id).cloned() {
        Some(val) => Json(val).into_response(),
        None => (StatusCode::NOT_FOUND, Json(json!({"error": "Video job not found"}))).into_response(),
    }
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

    let candidates = match resolve_candidates(&state, req.model.as_deref(), "video", false).await {
        Ok(v) => v,
        Err(e) => {
            return (StatusCode::BAD_REQUEST, Json(json!({ "error": { "message": e } }))).into_response();
        }
    };

    if req.is_async.unwrap_or(false) {
        let vid_id = Uuid::new_v4().to_string();
        state.video_jobs.write().await.insert(
            vid_id.clone(),
            json!({ "id": vid_id, "status": "processing" }),
        );
        let st = state.clone();
        let prompt = req.prompt.clone();
        let id_clone = vid_id.clone();
        tokio::spawn(async move {
            let entry = match run_with_fallback(&st, candidates, &prompt, attachments).await {
                Ok((resolved, eval)) => {
                    let mut payload = format_video_response(&resolved, eval);
                    payload["id"] = json!(id_clone);
                    payload["status"] = json!("completed");
                    payload
                }
                Err((model_name, e)) => json!({
                    "id": id_clone,
                    "status": "failed",
                    "resolved_model": model_name,
                    "error": e
                }),
            };
            st.video_jobs.write().await.insert(id_clone, entry);
        });

        return (
            StatusCode::ACCEPTED,
            Json(json!({
                "id": vid_id,
                "status": "processing",
                "poll_url": format!("/v1/videos/status?job_id={}", vid_id)
            })),
        )
            .into_response();
    }

    let (resolved_name, eval) = match run_with_fallback(&state, candidates, &req.prompt, attachments).await {
        Ok(r) => r,
        Err((model_name, e)) => {
            return (StatusCode::BAD_GATEWAY, Json(json!({ "error": { "message": e, "resolved_model": model_name } }))).into_response();
        }
    };

    Json(format_video_response(&resolved_name, eval)).into_response()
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
    let cands_a = match resolve_candidates(&state, req.model_a.as_deref(), mod_str, false).await {
        Ok(v) => v,
        Err(e) => {
            return (StatusCode::BAD_REQUEST, Json(json!({ "error": { "message": e } }))).into_response();
        }
    };
    let uuid_b = if let Some(ref b) = req.model_b {
        resolve_candidates(&state, Some(b), mod_str, false)
            .await
            .ok()
            .and_then(|v| v.into_iter().next().map(|x| x.1))
    } else {
        None
    };

    let (_, uuid_a, _) = cands_a.into_iter().next().unwrap();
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

