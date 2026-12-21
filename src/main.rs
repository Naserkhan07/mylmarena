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
use bytes::Bytes;
use futures_util::{stream, StreamExt};
use regex::Regex;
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
use tokio::sync::{Notify, RwLock};
use uuid::Uuid;

const USER_AGENT: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/134.0.0.0 Safari/537.36";

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ArenaModel {
    id: String,
    uuid: String,
    modality: String,
    owned_by: String,
}

#[derive(Clone, Debug)]
struct CaptchaTicket {
    recaptcha_token: String,
    cx: String,
    created_at: Instant,
}

struct AppState {
    http: Client,
    api_key: String,
    cookie_header: RwLock<String>,
    tickets: RwLock<VecDeque<CaptchaTicket>>,
    ticket_notify: Notify,
    pending_requests: RwLock<usize>,
    models: RwLock<HashMap<String, ArenaModel>>,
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
struct ImageEditJsonRequest {
    model: Option<String>,
    prompt: String,
    image: String,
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
    #[serde(rename = "recaptchaV2Token")]
    recaptcha_v2_token: Option<String>,
    cx: Option<String>,
    cookie: Option<String>,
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
    let cookie_header = env::var("COOKIE_HEADER").unwrap_or_default();

    let mut initial_tickets = VecDeque::new();
    if let (Ok(rc), Ok(cx)) = (env::var("RECAPTCHA_TOKEN"), env::var("CX_TOKEN")) {
        if !rc.trim().is_empty() && !cx.trim().is_empty() {
            initial_tickets.push_back(CaptchaTicket {
                recaptcha_token: rc.trim().to_string(),
                cx: cx.trim().to_string(),
                created_at: Instant::now(),
            });
        }
    }

    let http = Client::builder()
        .timeout(Duration::from_secs(300))
        .build()
        .expect("Failed to build reqwest client");

    let state = Arc::new(AppState {
        http,
        api_key,
        cookie_header: RwLock::new(cookie_header),
        tickets: RwLock::new(initial_tickets),
        ticket_notify: Notify::new(),
        pending_requests: RwLock::new(0),
        models: RwLock::new(default_models()),
    });

    // Attempt initial live model discovery from arena.ai
    let bg_state = state.clone();
    tokio::spawn(async move {
        let _ = sync_models_from_arena(&bg_state).await;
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
        .route("/v1/arena/pending", get(check_pending))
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
    let ticket_count = state.tickets.read().await.len();
    let model_count = state.models.read().await.len();
    let has_cookie = !state.cookie_header.read().await.is_empty();
    Json(json!({
        "status": "ok",
        "service": "RustArenaBridge",
        "cookie_configured": has_cookie,
        "queued_captcha_tickets": ticket_count,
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

async fn sync_models_from_arena(state: &Arc<AppState>) -> Result<usize, String> {
    let cookie = state.cookie_header.read().await.clone();
    let mut req = state
        .http
        .get("https://arena.ai/?mode=direct")
        .header("User-Agent", USER_AGENT)
        .header("Accept", "text/html,application/xhtml+xml");
    if !cookie.is_empty() {
        req = req.header("Cookie", cookie);
    }

    let html = req
        .send()
        .await
        .map_err(|e| e.to_string())?
        .text()
        .await
        .map_err(|e| e.to_string())?;

    // Unescape Next.js flight payload quotes
    let unescaped = html.replace("\\\"", "\"");
    let re = Regex::new(
        r#"\{"id":"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})","publicName":"([^"]+)""#,
    )
    .map_err(|e| e.to_string())?;

    let mut map = state.models.write().await;
    let mut added = 0;
    for cap in re.captures_iter(&unescaped) {
        let uuid = cap[1].to_string();
        let name = cap[2].to_string();
        let lower = name.to_lowercase();
        let modality = if lower.contains("imagen")
            || lower.contains("flux")
            || lower.contains("dall-e")
            || lower.contains("seedream")
            || lower.contains("recraft")
            || lower.contains("ideogram")
            || lower.contains("midjourney")
            || lower.contains("gpt-image")
        {
            "image"
        } else if lower.contains("veo")
            || lower.contains("sora")
            || lower.contains("kling")
            || lower.contains("runway")
            || lower.contains("luma")
            || lower.contains("hailuo")
            || lower.contains("wan")
        {
            "video"
        } else if lower.contains("search") || lower.contains("sonar") || lower.contains("grounding") {
            "search"
        } else {
            "chat"
        };

        map.insert(
            name.clone(),
            ArenaModel {
                id: name,
                uuid,
                modality: modality.into(),
                owned_by: "arena".into(),
            },
        );
        added += 1;
    }
    println!("[RustArenaBridge] Synced {} models from arena.ai", added);
    Ok(added)
}

async fn list_models(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Json<Value>, StatusCode> {
    if !check_auth(&headers, &state.api_key) {
        return Err(StatusCode::UNAUTHORIZED);
    }
    if state.models.read().await.len() <= 6 {
        let _ = sync_models_from_arena(&state).await;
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

async fn check_pending(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Json<Value>, StatusCode> {
    if !check_auth(&headers, &state.api_key) {
        return Err(StatusCode::UNAUTHORIZED);
    }
    let pending = *state.pending_requests.read().await;
    let queued = state.tickets.read().await.len();
    Ok(Json(json!({
        "need_token": pending > 0 || queued == 0,
        "pending_requests": pending,
        "queued_tickets": queued
    })))
}

async fn push_session(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(payload): Json<SessionPushRequest>,
) -> Result<Json<Value>, StatusCode> {
    if !check_auth(&headers, &state.api_key) {
        return Err(StatusCode::UNAUTHORIZED);
    }
    if let Some(cookie) = payload.cookie {
        if !cookie.trim().is_empty() {
            *state.cookie_header.write().await = cookie.trim().to_string();
        }
    }
    if let Some(models) = payload.models {
        let mut map = state.models.write().await;
        for m in models {
            map.insert(m.id.clone(), m);
        }
    }
    if let (Some(rc), Some(cx)) = (payload.recaptcha_v2_token, payload.cx) {
        if !rc.trim().is_empty() && !cx.trim().is_empty() {
            let mut q = state.tickets.write().await;
            // Purge tickets older than 110 seconds (reCAPTCHA v2 expires ~120s)
            q.retain(|t| t.created_at.elapsed() < Duration::from_secs(110));
            q.push_back(CaptchaTicket {
                recaptcha_token: rc.trim().to_string(),
                cx: cx.trim().to_string(),
                created_at: Instant::now(),
            });
            drop(q);
            state.ticket_notify.notify_one();
        }
    }
    Ok(Json(json!({
        "status": "ok",
        "queued_tickets": state.tickets.read().await.len(),
        "total_models": state.models.read().await.len()
    })))
}

async fn acquire_ticket(state: &Arc<AppState>) -> Result<CaptchaTicket, String> {
    {
        let mut q = state.tickets.write().await;
        while let Some(t) = q.pop_front() {
            if t.created_at.elapsed() < Duration::from_secs(110) {
                return Ok(t);
            }
        }
    }

    // Signal browser helper that a request is waiting for a fresh token
    {
        let mut p = state.pending_requests.write().await;
        *p += 1;
    }

    let wait_res = tokio::time::timeout(Duration::from_secs(20), state.ticket_notify.notified()).await;

    {
        let mut p = state.pending_requests.write().await;
        *p = p.saturating_sub(1);
    }

    if wait_res.is_ok() {
        let mut q = state.tickets.write().await;
        while let Some(t) = q.pop_front() {
            if t.created_at.elapsed() < Duration::from_secs(110) {
                return Ok(t);
            }
        }
    }

    Err("No valid recaptchaV2Token/cx available. Keep arena.ai open with arena-helper.user.js or set RECAPTCHA_TOKEN & CX_TOKEN.".into())
}

async fn resolve_model(state: &Arc<AppState>, requested: Option<&str>, fallback_modality: &str) -> (String, String) {
    let name = requested.unwrap_or("gpt-6.1-terra-low").trim();
    // Direct UUID passed by caller
    if name.len() == 36 && name.chars().filter(|c| *c == '-').count() == 4 {
        return (name.to_string(), fallback_modality.to_string());
    }
    let map = state.models.read().await;
    if let Some(m) = map.get(name) {
        let mod_str = if fallback_modality != "chat" {
            fallback_modality.to_string()
        } else {
            m.modality.clone()
        };
        return (m.uuid.clone(), mod_str);
    }
    // Case-insensitive match
    let lower = name.to_lowercase();
    for m in map.values() {
        if m.id.to_lowercase() == lower {
            let mod_str = if fallback_modality != "chat" {
                fallback_modality.to_string()
            } else {
                m.modality.clone()
            };
            return (m.uuid.clone(), mod_str);
        }
    }
    // Fallback to gpt-6.1-terra-low UUID unless battle/video/image/search mode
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
    let cookie = state.cookie_header.read().await.clone();
    if cookie.is_empty() {
        return Err("COOKIE_HEADER is empty on server.".into());
    }

    let ticket = acquire_ticket(state).await?;
    let eval_id = Uuid::now_v7().to_string();
    let user_msg_id = Uuid::now_v7().to_string();
    let model_a_msg_id = Uuid::now_v7().to_string();

    let mode = if model_a_uuid.is_empty() {
        "battle"
    } else {
        "direct-battle"
    };

    let mut body = json!({
        "id": eval_id,
        "mode": mode,
        "userMessageId": user_msg_id,
        "modelAMessageId": model_a_msg_id,
        "userMessage": {
            "content": prompt,
            "experimental_attachments": attachments,
            "metadata": {}
        },
        "modality": modality,
        "cx": ticket.cx,
        "recaptchaV2Token": ticket.recaptcha_token
    });

    if !model_a_uuid.is_empty() {
        body["modelAId"] = Value::String(model_a_uuid.to_string());
    }
    if let Some(b_uuid) = model_b_uuid {
        if !b_uuid.is_empty() {
            body["modelBId"] = Value::String(b_uuid.to_string());
            body["modelBMessageId"] = Value::String(Uuid::now_v7().to_string());
        }
    }

    let resp = state
        .http
        .post("https://arena.ai/nextjs-api/stream/create-evaluation")
        .header("User-Agent", USER_AGENT)
        .header("Accept", "*/*")
        .header("Content-Type", "application/json")
        .header("Origin", "https://arena.ai")
        .header("Referer", "https://arena.ai/")
        .header("Cookie", cookie)
        .json(&body)
        .send()
        .await
        .map_err(|e| format!("Arena HTTP request failed: {}", e))?;

    let status = resp.status();
    let raw = resp
        .text()
        .await
        .map_err(|e| format!("Failed reading Arena stream: {}", e))?;

    if !status.is_success() {
        return Err(format!("Arena returned HTTP {}: {}", status, raw));
    }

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
