use anyhow::Result;
use chrono::{DateTime, Utc};
use ragent_core::{Message, Role, Session};
use ragent_memory::{Confidence, MemoryStore, NewMemory};
use ragent_skills::SkillStore;
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MemoryCandidate {
    pub fact: String,
    pub zone: String,
    pub tags: Vec<String>,
    pub confidence: Confidence,
    pub reason: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SkillCandidate {
    pub name: String,
    pub description: String,
    pub triggers: Vec<String>,
    pub body: String,
    pub reason: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Conflict {
    pub label: String,
    pub details: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ReflectOutput {
    pub memory_candidates: Vec<MemoryCandidate>,
    pub skill_candidates: Vec<SkillCandidate>,
    pub conflicts: Vec<Conflict>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReflectLogEntry {
    pub at: DateTime<Utc>,
    pub session_id: String,
    pub kind: String,
    pub action: String,
    pub label: String,
}

#[derive(Clone)]
pub struct Reflector {
    root: PathBuf,
}

impl Reflector {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn default_in(home: &Path) -> Self {
        Self::new(home.join("reflect"))
    }

    pub fn micro_reflect(&self, session: &Session) -> ReflectOutput {
        let recent = session
            .messages
            .iter()
            .rev()
            .take(8)
            .cloned()
            .collect::<Vec<_>>();
        reflect_messages(&recent)
    }

    pub fn full_reflect(&self, session: &Session) -> ReflectOutput {
        reflect_messages(&session.messages)
    }

    pub fn auto_accept_memories(
        &self,
        session_id: &str,
        store: &MemoryStore,
        output: &ReflectOutput,
    ) -> Result<Vec<String>> {
        let mut accepted = Vec::new();
        for candidate in &output.memory_candidates {
            if eligible_for_auto_accept(candidate) {
                let memory = store.put(NewMemory {
                    source: "reflection".to_string(),
                    confidence: candidate.confidence.clone(),
                    zone: candidate.zone.clone(),
                    tags: candidate.tags.clone(),
                    pinned: false,
                    supersedes: Vec::new(),
                    body: candidate.fact.clone(),
                })?;
                accepted.push(memory.id.clone());
                self.log(ReflectLogEntry {
                    at: Utc::now(),
                    session_id: session_id.to_string(),
                    kind: "memory".to_string(),
                    action: "auto_accept".to_string(),
                    label: candidate.fact.lines().next().unwrap_or("").to_string(),
                })?;
            } else {
                self.log(ReflectLogEntry {
                    at: Utc::now(),
                    session_id: session_id.to_string(),
                    kind: "memory".to_string(),
                    action: "deferred".to_string(),
                    label: candidate.fact.lines().next().unwrap_or("").to_string(),
                })?;
            }
        }
        Ok(accepted)
    }

    pub fn compile_profile(&self, store: &MemoryStore, output_path: &Path) -> Result<String> {
        let active = store.list_active()?;
        let mut by_zone = std::collections::BTreeMap::<String, Vec<String>>::new();
        for memory in active {
            by_zone
                .entry(memory.zone)
                .or_default()
                .push(memory.body.trim().to_string());
        }
        let mut profile = String::from("# RAgent Profile\n\n");
        for (zone, facts) in by_zone {
            profile.push_str("## ");
            profile.push_str(&zone);
            profile.push('\n');
            for fact in facts.into_iter().take(12) {
                profile.push_str("- ");
                profile.push_str(&fact);
                profile.push('\n');
            }
            profile.push('\n');
        }
        if let Some(parent) = output_path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(output_path, &profile)?;
        Ok(profile)
    }

    pub fn maybe_create_skill(
        &self,
        _session_id: &str,
        _skill_store: &SkillStore,
        _candidate: &SkillCandidate,
    ) -> Result<()> {
        Ok(())
    }

    fn log(&self, entry: ReflectLogEntry) -> Result<()> {
        fs::create_dir_all(&self.root)?;
        let path = self.root.join("reflect.jsonl");
        let mut file = OpenOptions::new().create(true).append(true).open(path)?;
        serde_json::to_writer(&mut file, &entry)?;
        file.write_all(b"\n")?;
        Ok(())
    }
}

pub fn should_micro_reflect(session: &Session, turns_since_last_reflect: usize) -> bool {
    session.messages.len() >= 2 && turns_since_last_reflect >= 1
}

pub fn eligible_for_auto_accept(candidate: &MemoryCandidate) -> bool {
    matches!(candidate.confidence, Confidence::High | Confidence::Medium)
        && candidate.fact.len() <= 500
        && !candidate.fact.to_ascii_lowercase().contains("password")
        && !candidate.fact.to_ascii_lowercase().contains("secret")
}

pub fn reflect_messages(messages: &[Message]) -> ReflectOutput {
    let mut output = ReflectOutput::default();
    for message in messages {
        if !matches!(message.role, Role::User) {
            continue;
        }
        let text = message.text_content();
        for fact in extract_memory_facts(&text) {
            output.memory_candidates.push(MemoryCandidate {
                fact,
                zone: infer_zone(&text).to_string(),
                tags: infer_tags(&text),
                confidence: Confidence::Medium,
                reason: "user stated a stable preference or fact".to_string(),
            });
        }
        if text.to_ascii_lowercase().contains("next time")
            || text.contains("下次")
            || text.contains("以后")
        {
            output.skill_candidates.push(SkillCandidate {
                name: "user-workflow".to_string(),
                description: "Workflow pattern inferred from user instruction".to_string(),
                triggers: vec!["next time".to_string(), "以后".to_string()],
                body: format!("Follow this user workflow:\n\n{}", text.trim()),
                reason: "user described a reusable behavior pattern".to_string(),
            });
        }
    }
    dedupe_memory_candidates(&mut output.memory_candidates);
    output
}

fn extract_memory_facts(text: &str) -> Vec<String> {
    let mut facts = Vec::new();
    let lowered = text.to_ascii_lowercase();
    let patterns = [
        "remember that ",
        "please remember ",
        "i prefer ",
        "i like ",
        "always ",
    ];
    for pattern in patterns {
        if let Some(idx) = lowered.find(pattern) {
            let start = idx + pattern.len();
            let fact = text[start..]
                .split(['\n', '.', '。'])
                .next()
                .unwrap_or("")
                .trim();
            if fact.len() >= 6 {
                facts.push(format!(
                    "User {}{}",
                    pattern.trim(),
                    normalize_fact_tail(fact)
                ));
            }
        }
    }
    for marker in ["记住", "请记住", "我喜欢", "我偏好", "以后"] {
        if let Some(idx) = text.find(marker) {
            let fact = text[idx + marker.len()..]
                .split(['\n', '.', '。'])
                .next()
                .unwrap_or("")
                .trim_matches([':', '：', ' ', '\t']);
            if fact.chars().count() >= 3 {
                facts.push(format!("用户{}{}", marker, fact));
            }
        }
    }
    facts
}

fn normalize_fact_tail(fact: &str) -> String {
    let trimmed = fact.trim();
    if trimmed.starts_with("that ") {
        trimmed.trim_start_matches("that ").to_string()
    } else {
        trimmed.to_string()
    }
}

fn infer_zone(text: &str) -> &'static str {
    let lowered = text.to_ascii_lowercase();
    if lowered.contains("project") || text.contains("项目") {
        "project"
    } else if lowered.contains("prefer") || text.contains("喜欢") || text.contains("偏好") {
        "core"
    } else {
        "general"
    }
}

fn infer_tags(text: &str) -> Vec<String> {
    let mut tags = Vec::new();
    let lowered = text.to_ascii_lowercase();
    for (needle, tag) in [
        ("rust", "rust"),
        ("python", "python"),
        ("test", "testing"),
        ("review", "review"),
        ("style", "style"),
        ("代码", "code"),
        ("测试", "testing"),
    ] {
        if lowered.contains(needle) || text.contains(needle) {
            tags.push(tag.to_string());
        }
    }
    tags.sort();
    tags.dedup();
    tags
}

fn dedupe_memory_candidates(candidates: &mut Vec<MemoryCandidate>) {
    let mut seen = std::collections::BTreeSet::new();
    candidates.retain(|candidate| seen.insert(candidate.fact.clone()));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_user_preference() {
        let mut session = Session::default();
        session.push(Message::text(Role::User, "I prefer concise Rust code."));
        let output = Reflector::new(".").micro_reflect(&session);
        assert_eq!(output.memory_candidates.len(), 1);
        assert!(
            output.memory_candidates[0]
                .fact
                .contains("concise Rust code")
        );
    }
}
