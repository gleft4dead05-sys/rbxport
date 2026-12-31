//! Embedded Gemini DJ assistant backed by the app's own live MCP tools.
//!
//! Calls Google's Generative Language REST API (`generateContent`) directly
//! with function calling. When the built-in MCP server is running on
//! loopback, every tool definition is fetched from `tools/list` and every
//! `functionCall` is dispatched straight to `tools/call` — so Gemini edits
//! go through the exact same Library Protection, Undo, and `library:changed`
//! path as the UI itself.
//!
//! The API key is sent per request from the frontend (stored locally in
//! WebView `localStorage`) and is never logged or persisted by the backend.

use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value as Json};
use tauri::State;

use crate::error::{AppError, ErrorKind};
use crate::mcp::{self, McpServer};

const DEFAULT_MODEL: &str = "gemini-3.5-flash-lite";
const MAX_TOOL_ROUNDS: usize = 10;
const MAX_TOOL_RESULT_CHARS: usize = 24_000;

const SYSTEM_INSTRUCTION: &str = "You are Gemini DJ, an assistant built directly into rbxport (a rekordbox-compatible DJ library manager). \
You can search the user's live library, inspect playlists and play history, recommend harmonic transitions, and create or reorder playlists using the provided tools. \
Follow these DJ rules:
- Use Camelot wheel notation (1A-12B) alongside BPM when recommending mixes; note half-time/double-time equivalents (e.g., 87 BPM = 174 BPM).
- When asked to set cue points, inspect `get_track_phrases` and `get_track_details` first so cues land cleanly on real phrase transitions (Intro, Up/Drop, Chorus, Breakdown, Outro), then call `set_cue` / `set_loop_cue` / `move_cue` / `set_cue_comment` / `delete_cue`.
- Always check `library_status` before making edits if you haven't checked yet.
- For destructive actions (`delete_playlist`, `remove_tracks_from_collection`, `remove_missing_tracks`), ask for confirmation first unless the user explicitly asked to delete them.
- Mention that undoable edits can be reverted with `undo_last_edit` or Edit > Undo.
- Keep responses concise, scannable, and practical for a DJ in the booth or prepping a set.";

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiMessage {
    /// `"user"` or `"model"`.
    pub role: String,
    pub text: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiChatRequest {
    pub api_key: String,
    pub model: Option<String>,
    #[serde(default)]
    pub history: Vec<GeminiMessage>,
    pub prompt: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiToolCallLog {
    pub name: String,
    pub args: String,
    pub ok: bool,
    pub summary: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiChatResponse {
    pub reply: String,
    pub tool_calls: Vec<GeminiToolCallLog>,
    pub used_mcp: bool,
    pub model: String,
}

fn bad_request(message: &str) -> AppError {
    AppError::new(ErrorKind::Malformed, message.to_owned())
}

fn clean_model(raw: Option<&str>) -> Result<String, AppError> {
    let model = raw.unwrap_or(DEFAULT_MODEL).trim();
    let chosen = if model.is_empty() { DEFAULT_MODEL } else { model };
    // Strip optional `models/` prefix so both forms work.
    let bare = chosen.strip_prefix("models/").unwrap_or(chosen);
    if !bare
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return Err(bad_request("Model name contains invalid characters."));
    }
    Ok(bare.to_owned())
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_owned();
    }
    let mut out: String = text.chars().take(max_chars).collect();
    out.push_str("\n…[truncated]");
    out
}

/// Convert an MCP tool JSON Schema node into a Gemini Schema object.
fn json_schema_to_gemini(value: &Json) -> Json {
    let Some(obj) = value.as_object() else {
        return json!({ "type": "STRING" });
    };
    let mut out = Map::new();

    if let Some(t) = obj.get("type") {
        let mut nullable = false;
        let primary = match t {
            Json::String(s) => Some(s.as_str()),
            Json::Array(arr) => {
                let mut chosen = None;
                for item in arr {
                    if let Some(s) = item.as_str() {
                        if s == "null" {
                            nullable = true;
                        } else if chosen.is_none() {
                            chosen = Some(s);
                        }
                    }
                }
                chosen
            }
            _ => None,
        };
        if let Some(p) = primary {
            let gem_type = match p {
                "integer" => "INTEGER",
                "number" => "NUMBER",
                "boolean" => "BOOLEAN",
                "array" => "ARRAY",
                "object" => "OBJECT",
                _ => "STRING",
            };
            out.insert("type".to_owned(), Json::String(gem_type.to_owned()));
        }
        if nullable {
            out.insert("nullable".to_owned(), Json::Bool(true));
        }
    } else if let Some(any_of) = obj.get("anyOf").and_then(Json::as_array) {
        let mut nullable = false;
        let mut chosen_branch: Option<&Json> = None;
        for branch in any_of {
            if branch.get("type").and_then(Json::as_str) == Some("null") {
                nullable = true;
            } else if chosen_branch.is_none() {
                chosen_branch = Some(branch);
            }
        }
        if let Some(branch) = chosen_branch {
            if let Some(converted) = json_schema_to_gemini(branch).as_object() {
                for (k, v) in converted {
                    out.insert(k.clone(), v.clone());
                }
            }
        }
        if nullable {
            out.insert("nullable".to_owned(), Json::Bool(true));
        }
    }

    if let Some(desc) = obj.get("description").and_then(Json::as_str) {
        out.insert("description".to_owned(), Json::String(desc.to_owned()));
    }
    if let Some(en) = obj.get("enum").and_then(Json::as_array) {
        let strings: Vec<Json> = en
            .iter()
            .filter_map(Json::as_str)
            .map(|s| Json::String(s.to_owned()))
            .collect();
        if !strings.is_empty() {
            out.insert("enum".to_owned(), Json::Array(strings));
        }
    }
    if let Some(items) = obj.get("items") {
        out.insert("items".to_owned(), json_schema_to_gemini(items));
    }
    if let Some(props) = obj.get("properties").and_then(Json::as_object) {
        let mut converted_props = Map::new();
        for (k, v) in props {
            converted_props.insert(k.clone(), json_schema_to_gemini(v));
        }
        let valid_req: Vec<Json> = obj
            .get("required")
            .and_then(Json::as_array)
            .map(|req| {
                req.iter()
                    .filter_map(Json::as_str)
                    .filter(|k| converted_props.contains_key(*k))
                    .map(|k| Json::String(k.to_owned()))
                    .collect()
            })
            .unwrap_or_default();
        if !out.contains_key("type") {
            out.insert("type".to_owned(), Json::String("OBJECT".to_owned()));
        }
        out.insert("properties".to_owned(), Json::Object(converted_props));
        if !valid_req.is_empty() {
            out.insert("required".to_owned(), Json::Array(valid_req));
        }
    }
    if !out.contains_key("type") {
        out.insert("type".to_owned(), Json::String("OBJECT".to_owned()));
    }
    Json::Object(out)
}

async fn mcp_rpc(client: &reqwest::Client, url: &str, method: &str, params: Json, id: u64) -> Result<Json, String> {
    let body = json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": method,
        "params": params,
    });
    let bytes = serde_json::to_vec(&body).map_err(|e| format!("Failed to encode MCP request: {e}"))?;
    let resp = client
        .post(url)
        .header("content-type", "application/json")
        .header("accept", "application/json, text/event-stream")
        .body(bytes)
        .send()
        .await
        .map_err(|e| format!("MCP request failed: {e}"))?;
    let status = resp.status();
    let payload = resp.bytes().await.map_err(|e| format!("MCP response read failed: {e}"))?;
    if !status.is_success() {
        return Err(format!("MCP HTTP {status}"));
    }
    let parsed: Json = serde_json::from_slice(&payload).map_err(|e| format!("MCP JSON parse failed: {e}"))?;
    if let Some(err) = parsed.get("error") {
        let msg = err.get("message").and_then(Json::as_str).unwrap_or("Unknown MCP error");
        return Err(msg.to_owned());
    }
    Ok(parsed.get("result").cloned().unwrap_or(Json::Null))
}

async fn fetch_mcp_declarations(client: &reqwest::Client, url: &str) -> Result<Vec<Json>, String> {
    let result = mcp_rpc(client, url, "tools/list", json!({}), 1).await?;
    let Some(tools) = result.get("tools").and_then(Json::as_array) else {
        return Ok(Vec::new());
    };
    let mut declarations = Vec::with_capacity(tools.len());
    for tool in tools {
        let Some(name) = tool.get("name").and_then(Json::as_str) else {
            continue;
        };
        let description = tool.get("description").and_then(Json::as_str).unwrap_or("");
        let schema = tool
            .get("inputSchema")
            .map(json_schema_to_gemini)
            .unwrap_or_else(|| json!({ "type": "OBJECT", "properties": {} }));
        declarations.push(json!({
            "name": name,
            "description": description,
            "parameters": schema,
        }));
    }
    Ok(declarations)
}

async fn invoke_mcp_tool(client: &reqwest::Client, url: &str, name: &str, args: &Json, id: u64) -> (bool, String) {
    match mcp_rpc(client, url, "tools/call", json!({ "name": name, "arguments": args }), id).await {
        Ok(result) => {
            let is_err = result.get("isError").and_then(Json::as_bool).unwrap_or(false);
            let text = result
                .get("content")
                .and_then(Json::as_array)
                .map(|items| {
                    items
                        .iter()
                        .filter_map(|item| item.get("text").and_then(Json::as_str))
                        .collect::<Vec<_>>()
                        .join("\n")
                })
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| result.to_string());
            (!is_err, truncate_chars(&text, MAX_TOOL_RESULT_CHARS))
        }
        Err(err) => (false, err),
    }
}

async fn call_gemini_api(client: &reqwest::Client, api_key: &str, model: &str, body: &Json) -> Result<Json, AppError> {
    let url = format!("https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent");
    let bytes = serde_json::to_vec(body).map_err(|e| AppError::internal(format!("Failed to encode Gemini request: {e}")))?;
    let resp = client
        .post(&url)
        .header("content-type", "application/json")
        .header("x-goog-api-key", api_key)
        .body(bytes)
        .send()
        .await
        .map_err(|e| AppError::internal(format!("Could not reach Gemini API: {e}")))?;
    let status = resp.status();
    let payload = resp
        .bytes()
        .await
        .map_err(|e| AppError::internal(format!("Could not read Gemini response: {e}")))?;
    let parsed: Json = serde_json::from_slice(&payload)
        .map_err(|e| AppError::internal(format!("Gemini returned invalid JSON (HTTP {status}): {e}")))?;
    if !status.is_success() {
        let msg = parsed
            .pointer("/error/message")
            .and_then(Json::as_str)
            .unwrap_or("Gemini API request failed.");
        return Err(AppError::internal(format!("Gemini ({status}): {msg}")));
    }
    Ok(parsed)
}

#[tauri::command]
// Tauri hands command arguments by value.
#[allow(clippy::needless_pass_by_value)]
pub async fn gemini_chat(
    server: State<'_, Arc<McpServer>>,
    request: GeminiChatRequest,
) -> Result<GeminiChatResponse, AppError> {
    let api_key = request.api_key.trim().to_owned();
    if api_key.is_empty() {
        return Err(bad_request("Enter your Gemini API key first."));
    }
    let prompt = request.prompt.trim().to_owned();
    if prompt.is_empty() {
        return Err(bad_request("Type a message for Gemini first."));
    }
    let model = clean_model(request.model.as_deref())?;

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(90))
        .build()
        .map_err(|e| AppError::internal(format!("HTTP client error: {e}")))?;

    let mcp_status = server.status();
    let mcp_url = mcp::url(mcp::port());
    let declarations = if mcp_status.running {
        fetch_mcp_declarations(&client, &mcp_url).await.unwrap_or_default()
    } else {
        Vec::new()
    };
    let used_mcp = !declarations.is_empty();

    let mut contents: Vec<Json> = Vec::with_capacity(request.history.len() + 1);
    for msg in &request.history {
        let role = if msg.role == "model" { "model" } else { "user" };
        if !msg.text.trim().is_empty() {
            contents.push(json!({
                "role": role,
                "parts": [{ "text": msg.text }],
            }));
        }
    }
    contents.push(json!({
        "role": "user",
        "parts": [{ "text": prompt }],
    }));

    let sys_text = if used_mcp {
        SYSTEM_INSTRUCTION.to_owned()
    } else {
        format!(
            "{SYSTEM_INSTRUCTION}\nNote: The built-in MCP server is currently OFF, so you have no live library tools right now. Mention that the user can click 'Enable MCP' at the top of this panel to search and edit their library live."
        )
    };

    let mut tool_logs: Vec<GeminiToolCallLog> = Vec::new();
    let mut rpc_id: u64 = 10;

    for _round in 0..MAX_TOOL_ROUNDS {
        let mut payload = json!({
            "systemInstruction": { "parts": [{ "text": sys_text }] },
            "contents": contents,
        });
        if used_mcp {
            payload["tools"] = json!([{ "functionDeclarations": declarations }]);
        }

        let response = call_gemini_api(&client, &api_key, &model, &payload).await?;
        let candidate_content = response
            .pointer("/candidates/0/content")
            .cloned()
            .unwrap_or_else(|| json!({ "role": "model", "parts": [] }));
        let parts = candidate_content
            .get("parts")
            .and_then(Json::as_array)
            .cloned()
            .unwrap_or_default();

        let mut fn_calls: Vec<(String, Json)> = Vec::new();
        let mut texts: Vec<String> = Vec::new();
        for part in &parts {
            if let Some(fc) = part.get("functionCall") {
                if let Some(name) = fc.get("name").and_then(Json::as_str) {
                    let args = fc.get("args").cloned().unwrap_or_else(|| json!({}));
                    fn_calls.push((name.to_owned(), args));
                }
            } else if let Some(text) = part.get("text").and_then(Json::as_str) {
                texts.push(text.to_owned());
            }
        }

        if fn_calls.is_empty() || !used_mcp {
            let reply = if texts.is_empty() {
                "Done.".to_owned()
            } else {
                texts.join("\n")
            };
            return Ok(GeminiChatResponse {
                reply,
                tool_calls: tool_logs,
                used_mcp,
                model,
            });
        }

        // Append the model turn verbatim so Gemini keeps thought/call context.
        contents.push(candidate_content);

        let mut response_parts: Vec<Json> = Vec::with_capacity(fn_calls.len());
        for (name, args) in fn_calls {
            rpc_id += 1;
            let (ok, output) = invoke_mcp_tool(&client, &mcp_url, &name, &args, rpc_id).await;
            let summary = truncate_chars(output.lines().next().unwrap_or(&output), 140);
            tool_logs.push(GeminiToolCallLog {
                name: name.clone(),
                args: truncate_chars(&args.to_string(), 160),
                ok,
                summary,
            });
            response_parts.push(json!({
                "functionResponse": {
                    "name": name,
                    "response": { "result": output, "ok": ok },
                }
            }));
        }
        contents.push(json!({
            "role": "user",
            "parts": response_parts,
        }));
    }

    Ok(GeminiChatResponse {
        reply: "Reached the maximum tool-call rounds for this turn. Ask me to continue if you want more steps.".to_owned(),
        tool_calls: tool_logs,
        used_mcp,
        model,
    })
}
