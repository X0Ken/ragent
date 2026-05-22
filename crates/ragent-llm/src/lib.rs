use anyhow::{Context, Result, anyhow};
use async_trait::async_trait;
use ragent_core::{ContentBlock, Message, Role, ToolDefinition};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::time::Duration;
use tokio::time::sleep;
use uuid::Uuid;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChatRequest {
    pub system: String,
    pub messages: Vec<Message>,
    pub tools: Vec<ToolDefinition>,
    pub model_limit: usize,
    pub temperature: f32,
    pub max_tokens: Option<usize>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChatResponse {
    pub message: Message,
    pub finish_reason: Option<String>,
    pub raw: Option<Value>,
}

#[async_trait]
pub trait LlmProvider: Send + Sync {
    fn name(&self) -> &str;
    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse>;
}

#[derive(Clone, Debug)]
pub struct EchoProvider;

#[async_trait]
impl LlmProvider for EchoProvider {
    fn name(&self) -> &str {
        "echo"
    }

    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse> {
        let last = request
            .messages
            .iter()
            .rev()
            .find(|m| matches!(m.role, Role::User))
            .map(Message::text_content)
            .unwrap_or_default();
        let text = if last.trim().is_empty() {
            "echo provider is ready".to_string()
        } else if last.contains("[Agent Progress Check]") {
            "[GOAL_COMPLETE] Echo provider cannot take external actions, but the agent loop is healthy.".to_string()
        } else {
            format!("Echo provider received: {last}")
        };
        Ok(ChatResponse {
            message: Message::text(Role::Assistant, text),
            finish_reason: Some("stop".to_string()),
            raw: None,
        })
    }
}

#[derive(Clone, Debug)]
pub struct OpenAiCompatibleProvider {
    client: reqwest::Client,
    pub base_url: String,
    pub api_key: String,
    pub model: String,
    pub timeout_secs: u64,
    pub retries: usize,
}

impl OpenAiCompatibleProvider {
    pub fn new(
        base_url: impl Into<String>,
        api_key: impl Into<String>,
        model: impl Into<String>,
    ) -> Self {
        Self {
            client: reqwest::Client::builder()
                .timeout(Duration::from_secs(
                    std::env::var("RAGENT_REQUEST_TIMEOUT_SECS")
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(120),
                ))
                .build()
                .unwrap_or_else(|_| reqwest::Client::new()),
            base_url: base_url.into().trim_end_matches('/').to_string(),
            api_key: api_key.into(),
            model: model.into(),
            timeout_secs: std::env::var("RAGENT_REQUEST_TIMEOUT_SECS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(120),
            retries: std::env::var("RAGENT_RETRIES")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(2),
        }
    }

    pub fn from_env() -> Option<Self> {
        let api_key = std::env::var("RAGENT_API_KEY")
            .or_else(|_| std::env::var("OPENAI_API_KEY"))
            .ok()?;
        let base_url = std::env::var("RAGENT_BASE_URL")
            .or_else(|_| std::env::var("OPENAI_BASE_URL"))
            .unwrap_or_else(|_| "https://api.openai.com/v1".to_string());
        let model = std::env::var("RAGENT_MODEL").unwrap_or_else(|_| "gpt-4o-mini".to_string());
        Some(Self::new(base_url, api_key, model))
    }
}

#[async_trait]
impl LlmProvider for OpenAiCompatibleProvider {
    fn name(&self) -> &str {
        &self.model
    }

    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse> {
        let mut messages = Vec::with_capacity(request.messages.len() + 1);
        if !request.system.trim().is_empty() {
            messages.push(json!({
                "role": "system",
                "content": request.system,
            }));
        }
        for message in &request.messages {
            messages.push(message_to_openai(message));
        }

        let mut body = json!({
            "model": self.model,
            "messages": messages,
            "temperature": request.temperature,
        });

        if let Some(max_tokens) = request.max_tokens {
            body["max_tokens"] = json!(max_tokens);
        }

        if !request.tools.is_empty() {
            body["tools"] = Value::Array(
                request
                    .tools
                    .iter()
                    .map(|tool| {
                        json!({
                            "type": "function",
                            "function": {
                                "name": tool.name,
                                "description": tool.description,
                                "parameters": tool.input_schema,
                            }
                        })
                    })
                    .collect(),
            );
            body["tool_choice"] = json!("auto");
        }

        let url = format!("{}/chat/completions", self.base_url);
        let mut last_error = None;
        for attempt in 0..=self.retries {
            let result = self
                .client
                .post(&url)
                .bearer_auth(&self.api_key)
                .json(&body)
                .send()
                .await
                .context("LLM request failed")
                .and_then(|response| {
                    let status = response.status();
                    if status.is_success() {
                        Ok(response)
                    } else {
                        Err(anyhow!("LLM provider returned status {status}"))
                    }
                });
            match result {
                Ok(response) => {
                    let value: Value =
                        response.json().await.context("LLM response was not JSON")?;
                    return parse_openai_response(value);
                }
                Err(err) => {
                    last_error = Some(err);
                    if attempt < self.retries {
                        sleep(Duration::from_millis(250 * (attempt as u64 + 1))).await;
                    }
                }
            }
        }
        Err(last_error.unwrap_or_else(|| anyhow!("LLM request failed")))
    }
}

pub fn provider_from_env() -> Box<dyn LlmProvider> {
    if let Some(provider) = OpenAiCompatibleProvider::from_env() {
        let fallbacks = fallback_providers_from_env(provider.api_key.clone());
        if fallbacks.is_empty() {
            Box::new(provider)
        } else {
            Box::new(FallbackProvider {
                name: provider.name().to_string(),
                providers: std::iter::once(provider).chain(fallbacks).collect(),
            })
        }
    } else {
        Box::new(EchoProvider)
    }
}

#[derive(Clone, Debug)]
pub struct FallbackProvider {
    name: String,
    providers: Vec<OpenAiCompatibleProvider>,
}

#[async_trait]
impl LlmProvider for FallbackProvider {
    fn name(&self) -> &str {
        &self.name
    }

    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse> {
        let mut errors = Vec::new();
        for provider in &self.providers {
            match provider.chat(request.clone()).await {
                Ok(response) => return Ok(response),
                Err(err) => errors.push(format!("{}: {err:#}", provider.name())),
            }
        }
        Err(anyhow!("all LLM providers failed:\n{}", errors.join("\n")))
    }
}

fn fallback_providers_from_env(default_api_key: String) -> Vec<OpenAiCompatibleProvider> {
    let Ok(raw) = std::env::var("RAGENT_FALLBACKS") else {
        return Vec::new();
    };
    raw.split(';')
        .filter_map(|entry| {
            let parts = entry.split('|').collect::<Vec<_>>();
            if parts.len() < 2 {
                return None;
            }
            let model = parts[0].trim();
            let base_url = parts[1].trim();
            if model.is_empty() || base_url.is_empty() {
                return None;
            }
            let api_key = parts
                .get(2)
                .map(|v| v.trim())
                .filter(|v| !v.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| default_api_key.clone());
            Some(OpenAiCompatibleProvider::new(base_url, api_key, model))
        })
        .collect()
}

fn role_to_openai(role: &Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    }
}

fn message_to_openai(message: &Message) -> Value {
    match message.role {
        Role::Assistant => {
            let mut tool_calls = Vec::new();
            let mut text_parts = Vec::new();
            for block in &message.content {
                match block {
                    ContentBlock::Text { text } => text_parts.push(text.clone()),
                    ContentBlock::ToolUse { id, name, input } => {
                        tool_calls.push(json!({
                            "id": id,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": input.to_string(),
                            }
                        }));
                    }
                    ContentBlock::ToolResult { .. } => {}
                }
            }
            let mut value = json!({
                "role": "assistant",
                "content": text_parts.join("\n"),
            });
            if !tool_calls.is_empty() {
                value["tool_calls"] = Value::Array(tool_calls);
            }
            value
        }
        Role::Tool => json!({
            "role": "tool",
            "tool_call_id": message.tool_call_id,
            "content": message.text_content(),
        }),
        _ => json!({
            "role": role_to_openai(&message.role),
            "content": message.text_content(),
        }),
    }
}

fn parse_openai_response(value: Value) -> Result<ChatResponse> {
    let choice = value
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|choices| choices.first())
        .ok_or_else(|| anyhow!("missing choices[0] in LLM response"))?;
    let finish_reason = choice
        .get("finish_reason")
        .and_then(Value::as_str)
        .map(str::to_string);
    let message = choice
        .get("message")
        .ok_or_else(|| anyhow!("missing choices[0].message in LLM response"))?;

    let mut blocks = Vec::new();
    if let Some(text) = message.get("content").and_then(Value::as_str) {
        if !text.trim().is_empty() {
            blocks.push(ContentBlock::text(text.to_string()));
        }
    }

    if let Some(tool_calls) = message.get("tool_calls").and_then(Value::as_array) {
        for call in tool_calls {
            let id = call
                .get("id")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| Uuid::new_v4().to_string());
            let function = call.get("function").unwrap_or(&Value::Null);
            let name = function
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("unknown")
                .to_string();
            let args = function
                .get("arguments")
                .and_then(Value::as_str)
                .unwrap_or("{}");
            let input = serde_json::from_str(args).unwrap_or_else(|_| json!({ "raw": args }));
            blocks.push(ContentBlock::ToolUse { id, name, input });
        }
    }

    if blocks.is_empty() {
        blocks.push(ContentBlock::text(""));
    }

    Ok(ChatResponse {
        message: Message::new(Role::Assistant, blocks),
        finish_reason,
        raw: Some(value),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_tool_calls() {
        let value = json!({
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "read",
                            "arguments": "{\"path\":\"Cargo.toml\"}"
                        }
                    }]
                }
            }]
        });
        let response = parse_openai_response(value).unwrap();
        let calls = response.message.tool_calls();
        assert_eq!(calls[0].name, "read");
        assert_eq!(calls[0].input["path"], "Cargo.toml");
    }
}
