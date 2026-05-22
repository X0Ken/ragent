use anyhow::{Context, Result};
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

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Skill {
    pub name: String,
    pub description: String,
    pub triggers: Vec<String>,
    pub always_active: bool,
    pub body: String,
    pub path: PathBuf,
}

#[derive(Clone, Debug, Default, Deserialize)]
struct SkillFrontmatter {
    name: Option<String>,
    description: Option<String>,
    #[serde(default)]
    triggers: Vec<String>,
    #[serde(default)]
    always_active: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SkillMatch {
    pub skill: Skill,
    pub score: f64,
    pub effectiveness: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SkillStatEntry {
    pub at: DateTime<Utc>,
    pub skill_name: String,
    pub event: SkillEvent,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum SkillEvent {
    Matched,
    Used,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ActiveSkillPrompt {
    pub prompt: String,
    pub names: Vec<String>,
}

#[derive(Clone)]
pub struct SkillStore {
    root: PathBuf,
}

impl SkillStore {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn default_in(home: &Path) -> Self {
        Self::new(home.join("skills"))
    }

    pub fn init(&self) -> Result<()> {
        fs::create_dir_all(&self.root)?;
        Ok(())
    }

    pub fn list(&self) -> Result<Vec<Skill>> {
        let mut files = Vec::new();
        find_skill_files(&self.root, &mut files)?;
        let mut skills = Vec::new();
        for file in files {
            match parse_skill_file(&file) {
                Ok(skill) => skills.push(skill),
                Err(err) => {
                    eprintln!("failed to parse skill {}: {err}", file.display());
                }
            }
        }
        skills.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(skills)
    }

    pub fn get(&self, name: &str) -> Result<Option<Skill>> {
        Ok(self.list()?.into_iter().find(|skill| skill.name == name))
    }

    pub fn view_file(&self, name: &str, relative_path: Option<&str>) -> Result<Option<String>> {
        let Some(skill) = self.get(name)? else {
            return Ok(None);
        };
        let Some(relative_path) = relative_path else {
            return Ok(Some(skill.body));
        };
        let base = skill.path.parent().unwrap_or_else(|| self.root.as_path());
        let path = base.join(relative_path);
        let canonical_base = base.canonicalize()?;
        let canonical_path = path.canonicalize()?;
        if !canonical_path.starts_with(&canonical_base) {
            return Ok(Some("error: path escapes skill directory".to_string()));
        }
        Ok(Some(fs::read_to_string(canonical_path)?))
    }

    pub fn create_or_update(
        &self,
        name: &str,
        description: &str,
        triggers: &[String],
        body: &str,
    ) -> Result<PathBuf> {
        self.init()?;
        let dir = self.root.join("user").join(slug(name));
        fs::create_dir_all(&dir)?;
        let content = format!(
            "---\nname: {name}\ndescription: {description}\ntriggers: [{}]\nalways_active: false\n---\n{body}\n",
            triggers
                .iter()
                .map(|trigger| format!("\"{}\"", trigger.replace('"', "\\\"")))
                .collect::<Vec<_>>()
                .join(", ")
        );
        let path = dir.join("SKILL.md");
        fs::write(&path, content)?;
        Ok(path)
    }

    pub fn delete(&self, name: &str) -> Result<bool> {
        let Some(skill) = self.get(name)? else {
            return Ok(false);
        };
        let dir = skill.path.parent().unwrap_or(&skill.path);
        if dir.starts_with(self.root.join("user")) {
            fs::remove_dir_all(dir)?;
            Ok(true)
        } else {
            fs::remove_file(skill.path)?;
            Ok(true)
        }
    }

    pub fn active_for(&self, input: &str, limit: usize) -> Result<Vec<SkillMatch>> {
        let stats = self.effectiveness_map()?;
        let input_lower = input.to_ascii_lowercase();
        let input_terms = tokenize(input);
        let mut matches = Vec::new();
        for skill in self.list()? {
            let mut score = if skill.always_active { 1.0 } else { 0.0 };
            for trigger in &skill.triggers {
                if !trigger.is_empty() && input_lower.contains(&trigger.to_ascii_lowercase()) {
                    score += 2.0;
                }
            }
            let searchable = format!("{} {} {}", skill.name, skill.description, skill.body);
            let skill_terms = tokenize(&searchable);
            for term in &input_terms {
                if skill_terms.contains(term) {
                    score += 1.0 / input_terms.len().max(1) as f64;
                }
            }
            if score <= 0.0 {
                continue;
            }
            let effectiveness = stats.get(&skill.name).copied().unwrap_or(1.0);
            score *= effectiveness;
            matches.push(SkillMatch {
                skill,
                score,
                effectiveness,
            });
        }
        matches.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        matches.truncate(limit);
        for item in &matches {
            self.record_stat(&item.skill.name, SkillEvent::Matched)?;
        }
        Ok(matches)
    }

    pub fn render_active_prompt(&self, input: &str, limit: usize) -> Result<ActiveSkillPrompt> {
        let matches = self.active_for(input, limit)?;
        if matches.is_empty() {
            return Ok(ActiveSkillPrompt {
                prompt: String::new(),
                names: Vec::new(),
            });
        }
        let mut prompt = String::from("## Active Skills\n");
        let mut names = Vec::new();
        for item in matches {
            names.push(item.skill.name.clone());
            prompt.push_str("\n### ");
            prompt.push_str(&item.skill.name);
            prompt.push('\n');
            prompt.push_str(item.skill.body.trim());
            prompt.push('\n');
        }
        Ok(ActiveSkillPrompt { prompt, names })
    }

    pub fn record_stat(&self, skill_name: &str, event: SkillEvent) -> Result<()> {
        self.init()?;
        append_jsonl(
            &self.stats_path(),
            &SkillStatEntry {
                at: Utc::now(),
                skill_name: skill_name.to_string(),
                event,
            },
        )
    }

    pub fn record_used_from_text(&self, assistant_text: &str, names: &[String]) -> Result<()> {
        let skills = self
            .list()?
            .into_iter()
            .map(|skill| (skill.name.clone(), skill))
            .collect::<BTreeMap<_, _>>();
        for name in names {
            let Some(skill) = skills.get(name) else {
                continue;
            };
            let probe = skill
                .body
                .split_whitespace()
                .take(5)
                .collect::<Vec<_>>()
                .join(" ");
            if probe.split_whitespace().count() >= 3 && assistant_text.contains(&probe) {
                self.record_stat(name, SkillEvent::Used)?;
            }
        }
        Ok(())
    }

    pub fn effectiveness_map(&self) -> Result<BTreeMap<String, f64>> {
        let stats: Vec<SkillStatEntry> = read_jsonl(&self.stats_path())?;
        let mut matched = BTreeMap::<String, usize>::new();
        let mut used = BTreeMap::<String, usize>::new();
        for stat in stats {
            match stat.event {
                SkillEvent::Matched => *matched.entry(stat.skill_name).or_default() += 1,
                SkillEvent::Used => *used.entry(stat.skill_name).or_default() += 1,
            }
        }
        let mut out = BTreeMap::new();
        for (name, count) in matched {
            let hits = used.get(&name).copied().unwrap_or(0);
            let ratio = hits as f64 / count.max(1) as f64;
            out.insert(name, (0.5 + ratio * 0.5).clamp(0.5, 1.0));
        }
        Ok(out)
    }

    fn stats_path(&self) -> PathBuf {
        self.root.join("stats.jsonl")
    }
}

pub struct SkillToolHost {
    store: Arc<SkillStore>,
}

impl SkillToolHost {
    pub fn new(store: Arc<SkillStore>) -> Self {
        Self { store }
    }
}

#[async_trait]
impl ToolHost for SkillToolHost {
    fn definitions(&self) -> Vec<ToolDefinition> {
        vec![
            ToolDefinition::new(
                "skill_list",
                "List installed skills and their trigger metadata.",
                json!({
                    "type": "object",
                    "properties": {}
                }),
            ),
            ToolDefinition::new(
                "skill_view",
                "View a skill body by name, or a relative file inside that skill such as references/foo.md.",
                json!({
                    "type": "object",
                    "required": ["name"],
                    "properties": {
                        "name": {"type": "string"},
                        "path": {"type": "string"}
                    }
                }),
            ),
            ToolDefinition::new(
                "skill_manage",
                "Create, update, or delete procedural skills under the user skill directory. Requires confirmation.",
                json!({
                    "type": "object",
                    "required": ["action", "name"],
                    "properties": {
                        "action": {"type": "string", "enum": ["create", "update", "delete"]},
                        "name": {"type": "string"},
                        "description": {"type": "string"},
                        "triggers": {"type": "array", "items": {"type": "string"}},
                        "body": {"type": "string"}
                    }
                }),
            ),
        ]
    }

    fn handles(&self, name: &str) -> bool {
        matches!(name, "skill_list" | "skill_view" | "skill_manage")
    }

    async fn call(&self, name: &str, input: Value) -> Result<ToolCallOutcome> {
        match name {
            "skill_list" => {
                let rows = self
                    .store
                    .list()?
                    .into_iter()
                    .map(|skill| {
                        json!({
                            "name": skill.name,
                            "description": skill.description,
                            "triggers": skill.triggers,
                            "always_active": skill.always_active,
                            "path": skill.path,
                        })
                    })
                    .collect::<Vec<_>>();
                Ok(ToolCallOutcome::ok(serde_json::to_string_pretty(&rows)?))
            }
            "skill_view" => {
                let name = input
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let path = input.get("path").and_then(Value::as_str);
                match self.store.view_file(name, path)? {
                    Some(body) => Ok(ToolCallOutcome::ok(body)),
                    None => Ok(ToolCallOutcome::error(format!("skill not found: {name}"))),
                }
            }
            "skill_manage" => {
                let action = input
                    .get("action")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let name = input
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                match action {
                    "create" | "update" => {
                        let description = input
                            .get("description")
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        let body = input.get("body").and_then(Value::as_str).unwrap_or("");
                        let triggers = input
                            .get("triggers")
                            .and_then(Value::as_array)
                            .map(|items| {
                                items
                                    .iter()
                                    .filter_map(Value::as_str)
                                    .map(str::to_string)
                                    .collect::<Vec<_>>()
                            })
                            .unwrap_or_default();
                        let path =
                            self.store
                                .create_or_update(name, description, &triggers, body)?;
                        Ok(ToolCallOutcome::ok(format!(
                            "{action}d skill {name} at {}",
                            path.display()
                        )))
                    }
                    "delete" => {
                        if self.store.delete(name)? {
                            Ok(ToolCallOutcome::ok(format!("deleted skill {name}")))
                        } else {
                            Ok(ToolCallOutcome::error(format!("skill not found: {name}")))
                        }
                    }
                    _ => Ok(ToolCallOutcome::error(format!(
                        "unknown skill_manage action: {action}"
                    ))),
                }
            }
            _ => Ok(ToolCallOutcome::error(format!("unknown tool: {name}"))),
        }
    }
}

fn find_skill_files(root: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    if !root.exists() {
        return Ok(());
    }
    for entry in fs::read_dir(root).with_context(|| format!("failed to read {}", root.display()))? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            find_skill_files(&path, out)?;
        } else if path.file_name().and_then(|name| name.to_str()) == Some("SKILL.md") {
            out.push(path);
        }
    }
    Ok(())
}

fn parse_skill_file(path: &Path) -> Result<Skill> {
    let text = fs::read_to_string(path)?;
    let (frontmatter, body) = split_frontmatter(&text);
    let fm: SkillFrontmatter = if frontmatter.trim().is_empty() {
        SkillFrontmatter::default()
    } else {
        serde_yaml::from_str(frontmatter)?
    };
    let fallback_name = path
        .parent()
        .and_then(Path::file_name)
        .and_then(|name| name.to_str())
        .unwrap_or("skill")
        .to_string();
    let name = fm.name.unwrap_or(fallback_name);
    let description = fm.description.unwrap_or_else(|| {
        body.lines()
            .find(|line| !line.trim().is_empty() && !line.starts_with('#'))
            .unwrap_or("")
            .trim()
            .to_string()
    });
    Ok(Skill {
        name,
        description,
        triggers: fm.triggers,
        always_active: fm.always_active,
        body: body.trim().to_string(),
        path: path.to_path_buf(),
    })
}

fn split_frontmatter(text: &str) -> (&str, &str) {
    let stripped = text
        .strip_prefix("---\n")
        .or_else(|| text.strip_prefix("---\r\n"));
    let Some(rest) = stripped else {
        return ("", text);
    };
    if let Some(idx) = rest.find("\n---") {
        let fm = &rest[..idx];
        let body = rest[idx + 4..].trim_start_matches(['\n', '\r']);
        (fm, body)
    } else {
        ("", text)
    }
}

fn tokenize(text: &str) -> BTreeSet<String> {
    text.split(|ch: char| !ch.is_alphanumeric())
        .filter(|part| !part.is_empty())
        .map(|part| part.to_ascii_lowercase())
        .collect()
}

fn slug(name: &str) -> String {
    let slug = name
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
                ch.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect::<String>()
        .trim_matches('-')
        .to_string();
    if slug.is_empty() {
        "skill".to_string()
    } else {
        slug
    }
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

    #[test]
    fn parses_and_matches_skill() {
        let dir = tempfile::tempdir().unwrap();
        let skill_dir = dir.path().join("code-review");
        fs::create_dir_all(&skill_dir).unwrap();
        fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: code-review\ndescription: Review code\ntriggers: [review]\n---\n# Code Review\nCheck tests.",
        )
        .unwrap();
        let store = SkillStore::new(dir.path());
        let active = store.active_for("please review this diff", 3).unwrap();
        assert_eq!(active[0].skill.name, "code-review");
    }
}
