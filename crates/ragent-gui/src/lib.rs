use anyhow::Result;
use chrono::{DateTime, Utc};
use ragent_core::{ToolCallOutcome, TurnEvent};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use tokio::io::AsyncWriteExt;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum UiEvent {
    Thinking {
        at: DateTime<Utc>,
    },
    AssistantMessage {
        at: DateTime<Utc>,
        text: String,
    },
    ToolStarted {
        at: DateTime<Utc>,
        id: String,
        name: String,
    },
    ToolFinished {
        at: DateTime<Utc>,
        id: String,
        name: String,
        outcome: ToolCallOutcome,
    },
    ApprovalRequested {
        at: DateTime<Utc>,
        id: String,
        name: String,
    },
    ApprovalDenied {
        at: DateTime<Utc>,
        id: String,
        name: String,
        reason: String,
    },
    Compact {
        at: DateTime<Utc>,
        before_tokens: usize,
        after_tokens: usize,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ApprovalRequest {
    pub id: String,
    pub name: String,
    pub input_preview: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalResponse {
    AllowOnce,
    AllowAlways,
    Deny { reason: String },
}

pub trait UiEventSink: Send + Sync {
    fn emit(&self, event: UiEvent);
}

pub struct StdoutSink;

impl UiEventSink for StdoutSink {
    fn emit(&self, event: UiEvent) {
        println!("{}", render_terminal_line(&event));
    }
}

#[derive(Clone)]
pub struct JsonlEventSink {
    path: PathBuf,
}

impl JsonlEventSink {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    pub async fn emit_async(&self, event: &UiEvent) -> Result<()> {
        if let Some(parent) = self.path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        let mut file = tokio::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .await?;
        let mut line = serde_json::to_vec(event)?;
        line.push(b'\n');
        file.write_all(&line).await?;
        Ok(())
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

pub fn turn_to_ui(event: TurnEvent) -> UiEvent {
    let at = Utc::now();
    match event {
        TurnEvent::LlmStart => UiEvent::Thinking { at },
        TurnEvent::LlmMessage { message } => UiEvent::AssistantMessage {
            at,
            text: message.text_content(),
        },
        TurnEvent::ToolUseStart { id, name } => UiEvent::ToolStarted { at, id, name },
        TurnEvent::ToolUseResult { id, name, outcome } => UiEvent::ToolFinished {
            at,
            id,
            name,
            outcome,
        },
        TurnEvent::PermissionRequired { id, name } => UiEvent::ApprovalRequested { at, id, name },
        TurnEvent::PermissionDenied { id, name, reason } => UiEvent::ApprovalDenied {
            at,
            id,
            name,
            reason,
        },
        TurnEvent::Compact {
            before_tokens,
            after_tokens,
        } => UiEvent::Compact {
            at,
            before_tokens,
            after_tokens,
        },
    }
}

pub fn render_terminal_line(event: &UiEvent) -> String {
    match event {
        UiEvent::Thinking { .. } => "thinking...".to_string(),
        UiEvent::AssistantMessage { text, .. } => text.clone(),
        UiEvent::ToolStarted { name, .. } => format!("tool started: {name}"),
        UiEvent::ToolFinished { name, outcome, .. } => {
            if outcome.is_error {
                format!("tool failed: {name}: {}", outcome.content)
            } else {
                format!("tool finished: {name}")
            }
        }
        UiEvent::ApprovalRequested { name, .. } => format!("approval requested: {name}"),
        UiEvent::ApprovalDenied { name, reason, .. } => {
            format!("approval denied: {name}: {reason}")
        }
        UiEvent::Compact {
            before_tokens,
            after_tokens,
            ..
        } => format!("context compacted: {before_tokens} -> {after_tokens} tokens"),
    }
}
