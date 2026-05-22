use anyhow::{Context, Result};
use async_trait::async_trait;
use chrono::{DateTime, Utc};
use ragent_core::{Message, Session, ToolCallOutcome, ToolDefinition, ToolHost};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs::{self, OpenOptions},
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    sync::Arc,
};
use uuid::Uuid;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SessionEvent {
    Created {
        at: DateTime<Utc>,
        session_id: String,
        source: String,
        model: String,
        cwd: PathBuf,
    },
    Message {
        at: DateTime<Utc>,
        session_id: String,
        message: Message,
    },
    Ended {
        at: DateTime<Utc>,
        session_id: String,
        reason: String,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SessionSummary {
    pub session_id: String,
    pub source: String,
    pub model: String,
    pub cwd: PathBuf,
    pub started_at: DateTime<Utc>,
    pub ended_at: Option<DateTime<Utc>>,
    pub message_count: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SessionSearchHit {
    pub session_id: String,
    pub role: String,
    pub message_index: usize,
    pub score: usize,
    pub snippet: String,
    pub at: DateTime<Utc>,
}

#[derive(Clone)]
pub struct SessionStore {
    root: PathBuf,
}

impl SessionStore {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn default_in(home: &Path) -> Self {
        Self::new(home.join("sessions"))
    }

    pub fn init(&self) -> Result<()> {
        fs::create_dir_all(&self.root)?;
        Ok(())
    }

    pub fn create(&self, source: &str, model: &str, cwd: &Path) -> Result<Session> {
        self.init()?;
        let session = Session {
            id: Uuid::new_v4().to_string(),
            messages: Vec::new(),
            created_at: Utc::now(),
        };
        self.append_event(
            &session.id,
            &SessionEvent::Created {
                at: session.created_at,
                session_id: session.id.clone(),
                source: source.to_string(),
                model: model.to_string(),
                cwd: cwd.to_path_buf(),
            },
        )?;
        Ok(session)
    }

    pub fn append_message(&self, session_id: &str, message: &Message) -> Result<()> {
        self.append_event(
            session_id,
            &SessionEvent::Message {
                at: Utc::now(),
                session_id: session_id.to_string(),
                message: message.clone(),
            },
        )
    }

    pub fn end(&self, session_id: &str, reason: &str) -> Result<()> {
        self.append_event(
            session_id,
            &SessionEvent::Ended {
                at: Utc::now(),
                session_id: session_id.to_string(),
                reason: reason.to_string(),
            },
        )
    }

    pub fn load(&self, session_id: &str) -> Result<Session> {
        let events = self.read_events(session_id)?;
        let mut session = Session {
            id: session_id.to_string(),
            messages: Vec::new(),
            created_at: Utc::now(),
        };
        for event in events {
            match event {
                SessionEvent::Created { at, .. } => session.created_at = at,
                SessionEvent::Message { message, .. } => session.messages.push(message),
                SessionEvent::Ended { .. } => {}
            }
        }
        Ok(session)
    }

    pub fn read_events(&self, session_id: &str) -> Result<Vec<SessionEvent>> {
        read_jsonl(&self.session_path(session_id))
    }

    pub fn list(&self) -> Result<Vec<SessionSummary>> {
        self.init()?;
        let mut summaries = Vec::new();
        for entry in fs::read_dir(&self.root)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|ext| ext.to_str()) != Some("jsonl") {
                continue;
            }
            let Some(stem) = path.file_stem().and_then(|stem| stem.to_str()) else {
                continue;
            };
            let events = self.read_events(stem)?;
            let mut summary: Option<SessionSummary> = None;
            for event in events {
                match event {
                    SessionEvent::Created {
                        at,
                        session_id,
                        source,
                        model,
                        cwd,
                    } => {
                        summary = Some(SessionSummary {
                            session_id,
                            source,
                            model,
                            cwd,
                            started_at: at,
                            ended_at: None,
                            message_count: 0,
                        });
                    }
                    SessionEvent::Message { .. } => {
                        if let Some(summary) = summary.as_mut() {
                            summary.message_count += 1;
                        }
                    }
                    SessionEvent::Ended { at, .. } => {
                        if let Some(summary) = summary.as_mut() {
                            summary.ended_at = Some(at);
                        }
                    }
                }
            }
            if let Some(summary) = summary {
                summaries.push(summary);
            }
        }
        summaries.sort_by(|a, b| b.started_at.cmp(&a.started_at));
        Ok(summaries)
    }

    pub fn search(&self, query: &str, limit: usize) -> Result<Vec<SessionSearchHit>> {
        let terms = tokenize(query);
        if terms.is_empty() {
            return Ok(Vec::new());
        }
        let mut hits = Vec::new();
        for summary in self.list()? {
            let session = self.load(&summary.session_id)?;
            for (idx, message) in session.messages.iter().enumerate() {
                let body = message.text_content();
                let lower = body.to_ascii_lowercase();
                let score = terms
                    .iter()
                    .filter(|term| lower.contains(term.as_str()))
                    .count();
                if score == 0 {
                    continue;
                }
                hits.push(SessionSearchHit {
                    session_id: summary.session_id.clone(),
                    role: format!("{:?}", message.role).to_ascii_lowercase(),
                    message_index: idx,
                    score,
                    snippet: make_snippet(&body, &terms, 500),
                    at: message.created_at,
                });
            }
        }
        hits.sort_by(|a, b| {
            b.score
                .cmp(&a.score)
                .then_with(|| b.at.cmp(&a.at))
                .then_with(|| a.session_id.cmp(&b.session_id))
        });
        hits.truncate(limit);
        Ok(hits)
    }

    pub fn scroll(
        &self,
        session_id: &str,
        around_message_index: usize,
        radius: usize,
    ) -> Result<Vec<Message>> {
        let session = self.load(session_id)?;
        let start = around_message_index.saturating_sub(radius);
        let end = (around_message_index + radius + 1).min(session.messages.len());
        Ok(session.messages[start..end].to_vec())
    }

    fn append_event(&self, session_id: &str, event: &SessionEvent) -> Result<()> {
        self.init()?;
        let path = self.session_path(session_id);
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .with_context(|| format!("failed to open {}", path.display()))?;
        serde_json::to_writer(&mut file, event)?;
        file.write_all(b"\n")?;
        Ok(())
    }

    fn session_path(&self, session_id: &str) -> PathBuf {
        self.root.join(format!("{session_id}.jsonl"))
    }
}

pub struct SessionToolHost {
    store: Arc<SessionStore>,
}

impl SessionToolHost {
    pub fn new(store: Arc<SessionStore>) -> Self {
        Self { store }
    }
}

#[async_trait]
impl ToolHost for SessionToolHost {
    fn definitions(&self) -> Vec<ToolDefinition> {
        vec![ToolDefinition::new(
            "session_search",
            "Search or scroll past JSONL sessions. Use query for discovery, or session_id + around_message_index to scroll context.",
            json!({
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer", "default": 8},
                    "session_id": {"type": "string"},
                    "around_message_index": {"type": "integer"},
                    "radius": {"type": "integer", "default": 3}
                }
            }),
        )]
    }

    fn handles(&self, name: &str) -> bool {
        name == "session_search"
    }

    async fn call(&self, _name: &str, input: Value) -> Result<ToolCallOutcome> {
        if let Some(session_id) = input.get("session_id").and_then(Value::as_str) {
            let around = input
                .get("around_message_index")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize;
            let radius = input.get("radius").and_then(Value::as_u64).unwrap_or(3) as usize;
            let messages = self.store.scroll(session_id, around, radius)?;
            return Ok(ToolCallOutcome::ok(serde_json::to_string_pretty(
                &messages,
            )?));
        }
        let query = input.get("query").and_then(Value::as_str).unwrap_or("");
        let limit = input.get("limit").and_then(Value::as_u64).unwrap_or(8) as usize;
        let hits = self.store.search(query, limit)?;
        Ok(ToolCallOutcome::ok(serde_json::to_string_pretty(&hits)?))
    }
}

fn tokenize(text: &str) -> Vec<String> {
    text.split(|ch: char| !ch.is_alphanumeric())
        .filter(|part| !part.is_empty())
        .map(|part| part.to_ascii_lowercase())
        .collect()
}

fn make_snippet(text: &str, terms: &[String], max_chars: usize) -> String {
    let lower = text.to_ascii_lowercase();
    let byte_idx = terms
        .iter()
        .filter_map(|term| lower.find(term))
        .min()
        .unwrap_or(0);
    let char_idx = text[..byte_idx].chars().count();
    let start = char_idx.saturating_sub(max_chars / 3);
    let snippet = text.chars().skip(start).take(max_chars).collect::<String>();
    if start > 0 {
        format!("...{snippet}")
    } else {
        snippet
    }
}

fn read_jsonl<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<Vec<T>> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let file = fs::File::open(path)?;
    let mut out = Vec::new();
    for line in BufReader::new(file).lines() {
        let line = line?;
        if !line.trim().is_empty() {
            out.push(serde_json::from_str(&line)?);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ragent_core::{Message, Role};

    #[test]
    fn persists_and_loads_messages() {
        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::new(dir.path());
        let session = store.create("test", "echo", Path::new(".")).unwrap();
        store
            .append_message(&session.id, &Message::text(Role::User, "hello"))
            .unwrap();
        let loaded = store.load(&session.id).unwrap();
        assert_eq!(loaded.messages.len(), 1);
        assert_eq!(loaded.messages[0].text_content(), "hello");
    }
}
