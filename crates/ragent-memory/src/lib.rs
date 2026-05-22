use anyhow::{Context, Result, anyhow};
use async_trait::async_trait;
use chrono::{DateTime, Utc};
use ragent_core::{ToolCallOutcome, ToolDefinition, ToolHost};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, OpenOptions},
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    sync::Arc,
};
use uuid::Uuid;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Confidence {
    Low,
    Medium,
    High,
}

impl Confidence {
    fn weight(&self) -> f64 {
        match self {
            Confidence::Low => 0.75,
            Confidence::Medium => 0.9,
            Confidence::High => 1.0,
        }
    }
}

impl Default for Confidence {
    fn default() -> Self {
        Self::Medium
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Memory {
    pub id: String,
    pub source: String,
    pub confidence: Confidence,
    pub zone: String,
    pub tags: Vec<String>,
    pub pinned: bool,
    pub supersedes: Vec<String>,
    pub body: String,
    #[serde(default)]
    pub deleted: bool,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NewMemory {
    pub source: String,
    pub confidence: Confidence,
    pub zone: String,
    pub tags: Vec<String>,
    pub pinned: bool,
    pub supersedes: Vec<String>,
    pub body: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MemoryStatEntry {
    pub at: DateTime<Utc>,
    pub memory_id: String,
    pub event: MemoryEvent,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum MemoryEvent {
    Loaded,
    Referenced,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RetrievedMemory {
    pub memory: Memory,
    pub score: f64,
    pub effectiveness: f64,
}

#[derive(Clone)]
pub struct MemoryStore {
    root: PathBuf,
}

impl MemoryStore {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn default_in(home: &Path) -> Self {
        Self::new(home.join("memory"))
    }

    pub fn init(&self) -> Result<()> {
        fs::create_dir_all(&self.root)?;
        Ok(())
    }

    pub fn put(&self, input: NewMemory) -> Result<Memory> {
        self.init()?;
        let now = Utc::now();
        let memory = Memory {
            id: Uuid::new_v4().to_string(),
            source: input.source,
            confidence: input.confidence,
            zone: input.zone,
            tags: input.tags,
            pinned: input.pinned,
            supersedes: input.supersedes,
            body: input.body,
            deleted: false,
            created_at: now,
            updated_at: now,
        };
        append_jsonl(&self.memories_path(), &memory)?;
        Ok(memory)
    }

    pub fn delete(&self, id: &str, reason: Option<&str>) -> Result<Memory> {
        self.init()?;
        let now = Utc::now();
        let memory = Memory {
            id: Uuid::new_v4().to_string(),
            source: "delete".to_string(),
            confidence: Confidence::High,
            zone: "general".to_string(),
            tags: vec!["deleted".to_string()],
            pinned: false,
            supersedes: vec![id.to_string()],
            body: reason.unwrap_or("deleted").to_string(),
            deleted: true,
            created_at: now,
            updated_at: now,
        };
        append_jsonl(&self.memories_path(), &memory)?;
        Ok(memory)
    }

    pub fn list_all(&self) -> Result<Vec<Memory>> {
        read_jsonl(&self.memories_path())
    }

    pub fn list_active(&self) -> Result<Vec<Memory>> {
        let memories = self.list_all()?;
        let superseded = transitive_superseded(&memories);
        Ok(memories
            .into_iter()
            .filter(|memory| !memory.deleted && !superseded.contains(&memory.id))
            .collect())
    }

    pub fn list_zone(&self, zone: &str) -> Result<Vec<Memory>> {
        Ok(self
            .list_active()?
            .into_iter()
            .filter(|memory| memory.zone == zone)
            .collect())
    }

    pub fn retrieve(
        &self,
        query: &str,
        zone: Option<&str>,
        limit: usize,
    ) -> Result<Vec<RetrievedMemory>> {
        let stats = self.effectiveness_map()?;
        let query_terms = tokenize(query);
        let mut scored = Vec::new();
        for memory in self.list_active()? {
            if let Some(zone) = zone {
                if memory.zone != zone {
                    continue;
                }
            }
            let body_terms = tokenize(&memory.body);
            let tag_terms = memory
                .tags
                .iter()
                .flat_map(|tag| tokenize(tag))
                .collect::<BTreeSet<_>>();
            let mut overlap = 0.0;
            for term in &query_terms {
                if body_terms.contains(term) {
                    overlap += 1.0;
                }
                if tag_terms.contains(term) {
                    overlap += 0.5;
                }
            }
            if query_terms.is_empty() && memory.pinned {
                overlap = 1.0;
            }
            if overlap == 0.0 && !memory.pinned {
                continue;
            }
            let effectiveness = stats.get(&memory.id).copied().unwrap_or(1.0);
            let pinned = if memory.pinned { 0.35 } else { 0.0 };
            let denom = query_terms.len().max(1) as f64;
            let score = ((overlap / denom) + pinned) * memory.confidence.weight() * effectiveness;
            scored.push(RetrievedMemory {
                memory,
                score,
                effectiveness,
            });
        }
        scored.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        scored.truncate(limit);
        for item in &scored {
            self.record_stat(&item.memory.id, MemoryEvent::Loaded)?;
        }
        Ok(scored)
    }

    pub fn record_stat(&self, memory_id: &str, event: MemoryEvent) -> Result<()> {
        self.init()?;
        append_jsonl(
            &self.stats_path(),
            &MemoryStatEntry {
                at: Utc::now(),
                memory_id: memory_id.to_string(),
                event,
            },
        )
    }

    pub fn record_references(&self, assistant_text: &str, memory_ids: &[String]) -> Result<()> {
        let memories = self
            .list_all()?
            .into_iter()
            .map(|memory| (memory.id.clone(), memory))
            .collect::<BTreeMap<_, _>>();
        for id in memory_ids {
            let Some(memory) = memories.get(id) else {
                continue;
            };
            let body_fragments = memory.body.split_whitespace().collect::<Vec<_>>();
            let fragment_len = body_fragments.len().min(5);
            if fragment_len >= 3 {
                let probe = body_fragments[..fragment_len].join(" ");
                if assistant_text.contains(&probe) {
                    self.record_stat(id, MemoryEvent::Referenced)?;
                }
            }
        }
        Ok(())
    }

    pub fn effectiveness_map(&self) -> Result<BTreeMap<String, f64>> {
        let stats: Vec<MemoryStatEntry> = read_jsonl(&self.stats_path())?;
        let mut loaded = BTreeMap::<String, usize>::new();
        let mut referenced = BTreeMap::<String, usize>::new();
        for stat in stats {
            match stat.event {
                MemoryEvent::Loaded => *loaded.entry(stat.memory_id).or_default() += 1,
                MemoryEvent::Referenced => *referenced.entry(stat.memory_id).or_default() += 1,
            }
        }
        let mut out = BTreeMap::new();
        for (id, count) in loaded {
            let refs = referenced.get(&id).copied().unwrap_or(0);
            let ratio = refs as f64 / count.max(1) as f64;
            out.insert(id, (0.5 + ratio * 0.5).clamp(0.5, 1.0));
        }
        Ok(out)
    }

    fn memories_path(&self) -> PathBuf {
        self.root.join("memories.jsonl")
    }

    fn stats_path(&self) -> PathBuf {
        self.root.join("stats.jsonl")
    }
}

pub struct MemoryToolHost {
    store: Arc<MemoryStore>,
}

impl MemoryToolHost {
    pub fn new(store: Arc<MemoryStore>) -> Self {
        Self { store }
    }
}

#[async_trait]
impl ToolHost for MemoryToolHost {
    fn definitions(&self) -> Vec<ToolDefinition> {
        vec![
            ToolDefinition::new(
                "memory_save",
                "Persist a durable memory fact with metadata. Requires confirmation.",
                json!({
                    "type": "object",
                    "required": ["body"],
                    "properties": {
                        "body": {"type": "string"},
                        "zone": {"type": "string", "default": "general"},
                        "source": {"type": "string", "default": "agent"},
                        "confidence": {"type": "string", "enum": ["low", "medium", "high"], "default": "medium"},
                        "tags": {"type": "array", "items": {"type": "string"}},
                        "pinned": {"type": "boolean", "default": false},
                        "supersedes": {"type": "array", "items": {"type": "string"}}
                    }
                }),
            ),
            ToolDefinition::new(
                "memory_search",
                "Retrieve active memories by keyword overlap, confidence, and effectiveness.",
                json!({
                    "type": "object",
                    "required": ["query"],
                    "properties": {
                        "query": {"type": "string"},
                        "zone": {"type": "string"},
                        "limit": {"type": "integer", "default": 8}
                    }
                }),
            ),
            ToolDefinition::new(
                "memory_list",
                "List active memories, optionally restricted to one zone.",
                json!({
                    "type": "object",
                    "properties": {
                        "zone": {"type": "string"}
                    }
                }),
            ),
            ToolDefinition::new(
                "memory_delete",
                "Delete a memory by appending a tombstone that supersedes it. Requires confirmation.",
                json!({
                    "type": "object",
                    "required": ["id"],
                    "properties": {
                        "id": {"type": "string"},
                        "reason": {"type": "string"}
                    }
                }),
            ),
        ]
    }

    fn handles(&self, name: &str) -> bool {
        matches!(
            name,
            "memory_save" | "memory_search" | "memory_list" | "memory_delete"
        )
    }

    async fn call(&self, name: &str, input: Value) -> Result<ToolCallOutcome> {
        match name {
            "memory_save" => {
                let memory = self.store.put(NewMemory {
                    source: input
                        .get("source")
                        .and_then(Value::as_str)
                        .unwrap_or("agent")
                        .to_string(),
                    confidence: parse_confidence(
                        input
                            .get("confidence")
                            .and_then(Value::as_str)
                            .unwrap_or("medium"),
                    ),
                    zone: input
                        .get("zone")
                        .and_then(Value::as_str)
                        .unwrap_or("general")
                        .to_string(),
                    tags: parse_string_array(input.get("tags")),
                    pinned: input
                        .get("pinned")
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                    supersedes: parse_string_array(input.get("supersedes")),
                    body: required_str(&input, "body")?.to_string(),
                })?;
                Ok(ToolCallOutcome::ok(serde_json::to_string_pretty(&memory)?))
            }
            "memory_search" => {
                let query = required_str(&input, "query")?;
                let zone = input.get("zone").and_then(Value::as_str);
                let limit = input.get("limit").and_then(Value::as_u64).unwrap_or(8) as usize;
                let memories = self.store.retrieve(query, zone, limit)?;
                Ok(ToolCallOutcome::ok(serde_json::to_string_pretty(
                    &memories,
                )?))
            }
            "memory_list" => {
                let memories = if let Some(zone) = input.get("zone").and_then(Value::as_str) {
                    self.store.list_zone(zone)?
                } else {
                    self.store.list_active()?
                };
                Ok(ToolCallOutcome::ok(serde_json::to_string_pretty(
                    &memories,
                )?))
            }
            "memory_delete" => {
                let id = required_str(&input, "id")?;
                let reason = input.get("reason").and_then(Value::as_str);
                let tombstone = self.store.delete(id, reason)?;
                Ok(ToolCallOutcome::ok(serde_json::to_string_pretty(
                    &tombstone,
                )?))
            }
            _ => Ok(ToolCallOutcome::error(format!("unknown tool: {name}"))),
        }
    }
}

fn parse_confidence(value: &str) -> Confidence {
    match value.to_ascii_lowercase().as_str() {
        "low" => Confidence::Low,
        "high" => Confidence::High,
        _ => Confidence::Medium,
    }
}

fn parse_string_array(value: Option<&Value>) -> Vec<String> {
    value
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

fn required_str<'a>(input: &'a Value, key: &str) -> Result<&'a str> {
    input
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("missing string field '{key}'"))
}

fn transitive_superseded(memories: &[Memory]) -> BTreeSet<String> {
    let mut direct = BTreeMap::<String, Vec<String>>::new();
    for memory in memories {
        for old in &memory.supersedes {
            direct
                .entry(memory.id.clone())
                .or_default()
                .push(old.to_string());
        }
    }
    let mut out = BTreeSet::new();
    for memory in memories {
        let mut stack = memory.supersedes.clone();
        while let Some(id) = stack.pop() {
            if out.insert(id.clone()) {
                if let Some(parent_supersedes) = direct.get(&id) {
                    stack.extend(parent_supersedes.clone());
                }
            }
        }
    }
    out
}

fn tokenize(text: &str) -> BTreeSet<String> {
    text.split(|ch: char| !ch.is_alphanumeric())
        .filter(|part| !part.is_empty())
        .map(|part| part.to_ascii_lowercase())
        .collect()
}

fn append_jsonl<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    serde_json::to_writer(&mut file, value)?;
    file.write_all(b"\n")?;
    Ok(())
}

fn read_jsonl<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<Vec<T>> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let file =
        fs::File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let mut out = Vec::new();
    for line in BufReader::new(file).lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        out.push(serde_json::from_str(&line)?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supersedes_filters_old_memory() {
        let dir = tempfile::tempdir().unwrap();
        let store = MemoryStore::new(dir.path());
        let first = store
            .put(NewMemory {
                source: "test".to_string(),
                confidence: Confidence::High,
                zone: "core".to_string(),
                tags: vec!["style".to_string()],
                pinned: false,
                supersedes: vec![],
                body: "User likes verbose reports".to_string(),
            })
            .unwrap();
        store
            .put(NewMemory {
                source: "test".to_string(),
                confidence: Confidence::High,
                zone: "core".to_string(),
                tags: vec!["style".to_string()],
                pinned: false,
                supersedes: vec![first.id.clone()],
                body: "User likes concise reports".to_string(),
            })
            .unwrap();
        let active = store.list_active().unwrap();
        assert_eq!(active.len(), 1);
        assert!(active[0].body.contains("concise"));
    }
}
