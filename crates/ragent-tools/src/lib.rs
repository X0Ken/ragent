use anyhow::{Context, Result, anyhow};
use async_trait::async_trait;
use ragent_core::{ToolCallOutcome, ToolDefinition, ToolHost};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    process::Stdio,
    sync::{Arc, Mutex},
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio::{process::Command, sync::Mutex as AsyncMutex, time::timeout};

const MAX_OUTPUT_BYTES: usize = 64 * 1024;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TodoItem {
    pub id: usize,
    pub text: String,
    pub status: String,
}

#[derive(Clone, Default)]
pub struct TodoStore {
    items: Arc<Mutex<Vec<TodoItem>>>,
}

impl TodoStore {
    pub fn add(&self, text: String) -> TodoItem {
        let mut items = self.items.lock().expect("todo mutex poisoned");
        let id = items.last().map(|item| item.id + 1).unwrap_or(1);
        let item = TodoItem {
            id,
            text,
            status: "pending".to_string(),
        };
        items.push(item.clone());
        item
    }

    pub fn update(&self, id: usize, status: String) -> Option<TodoItem> {
        let mut items = self.items.lock().expect("todo mutex poisoned");
        let item = items.iter_mut().find(|item| item.id == id)?;
        item.status = status;
        Some(item.clone())
    }

    pub fn list(&self) -> Vec<TodoItem> {
        self.items.lock().expect("todo mutex poisoned").clone()
    }
}

pub struct CompositeToolHost {
    hosts: Vec<Arc<dyn ToolHost>>,
}

impl CompositeToolHost {
    pub fn new(hosts: Vec<Arc<dyn ToolHost>>) -> Self {
        Self { hosts }
    }

    pub fn push(&mut self, host: Arc<dyn ToolHost>) {
        self.hosts.push(host);
    }
}

#[async_trait]
impl ToolHost for CompositeToolHost {
    fn definitions(&self) -> Vec<ToolDefinition> {
        let mut defs = Vec::new();
        for host in &self.hosts {
            defs.extend(host.definitions());
        }
        defs
    }

    fn handles(&self, name: &str) -> bool {
        self.hosts.iter().any(|host| host.handles(name))
    }

    async fn call(&self, name: &str, input: Value) -> Result<ToolCallOutcome> {
        for host in &self.hosts {
            if host.handles(name) {
                return host.call(name, input).await;
            }
        }
        Ok(ToolCallOutcome::error(format!("unknown tool: {name}")))
    }
}

#[derive(Clone)]
pub struct BuiltinToolHost {
    cwd: PathBuf,
    todo: TodoStore,
    processes: ProcessStore,
    http: reqwest::Client,
}

impl BuiltinToolHost {
    pub fn new(cwd: impl Into<PathBuf>) -> Self {
        Self {
            cwd: cwd.into(),
            todo: TodoStore::default(),
            processes: ProcessStore::default(),
            http: reqwest::Client::new(),
        }
    }

    pub fn with_todo(cwd: impl Into<PathBuf>, todo: TodoStore) -> Self {
        Self {
            cwd: cwd.into(),
            todo,
            processes: ProcessStore::default(),
            http: reqwest::Client::new(),
        }
    }
}

#[derive(Clone, Default)]
struct ProcessStore {
    next_id: Arc<Mutex<usize>>,
    processes: Arc<AsyncMutex<BTreeMap<usize, ManagedProcess>>>,
}

struct ManagedProcess {
    id: usize,
    command: String,
    log_path: PathBuf,
    started_ms: u128,
    child: tokio::process::Child,
}

#[derive(Clone, Debug, Serialize)]
struct ProcessSnapshot {
    id: usize,
    command: String,
    status: String,
    log_path: PathBuf,
    started_ms: u128,
}

impl ProcessStore {
    fn allocate_id(&self) -> usize {
        let mut next = self.next_id.lock().expect("process id mutex poisoned");
        *next += 1;
        *next
    }
}

#[async_trait]
impl ToolHost for BuiltinToolHost {
    fn definitions(&self) -> Vec<ToolDefinition> {
        builtin_definitions()
    }

    fn handles(&self, name: &str) -> bool {
        matches!(
            name,
            "read"
                | "write"
                | "append"
                | "edit"
                | "patch"
                | "bash"
                | "terminal"
                | "process"
                | "execute_code"
                | "read_file"
                | "search_files"
                | "web_search"
                | "web_extract"
                | "grep"
                | "glob"
                | "list_dir"
                | "git"
                | "think"
                | "todo_add"
                | "todo_update"
                | "todo_list"
        )
    }

    async fn call(&self, name: &str, input: Value) -> Result<ToolCallOutcome> {
        match name {
            "read" => self.read(input).await,
            "read_file" => self.read_file(input).await,
            "write" => self.write(input, false).await,
            "append" => self.write(input, true).await,
            "edit" => self.edit(input).await,
            "patch" => self.patch(input).await,
            "bash" => self.bash(input).await,
            "terminal" => self.terminal(input).await,
            "process" => self.process(input).await,
            "execute_code" => self.execute_code(input).await,
            "search_files" => self.search_files(input).await,
            "web_search" => self.web_search(input).await,
            "web_extract" => self.web_extract(input).await,
            "grep" => self.grep(input).await,
            "glob" => self.glob(input).await,
            "list_dir" => self.list_dir(input).await,
            "git" => self.git(input).await,
            "think" => self.think(input).await,
            "todo_add" => self.todo_add(input).await,
            "todo_update" => self.todo_update(input).await,
            "todo_list" => self.todo_list().await,
            _ => Ok(ToolCallOutcome::error(format!("unknown tool: {name}"))),
        }
    }
}

impl BuiltinToolHost {
    async fn read(&self, input: Value) -> Result<ToolCallOutcome> {
        let path = self.resolve(required_str(&input, "path")?);
        let max_bytes = input
            .get("max_bytes")
            .and_then(Value::as_u64)
            .unwrap_or(MAX_OUTPUT_BYTES as u64) as usize;
        let bytes = tokio::fs::read(&path)
            .await
            .with_context(|| format!("failed to read {}", path.display()))?;
        let truncated = bytes.len() > max_bytes;
        let slice = &bytes[..bytes.len().min(max_bytes)];
        let mut text = String::from_utf8_lossy(slice).to_string();
        if truncated {
            text.push_str("\n[truncated]\n");
        }
        Ok(ToolCallOutcome::ok(text))
    }

    async fn read_file(&self, input: Value) -> Result<ToolCallOutcome> {
        let path = self.resolve(required_str(&input, "path")?);
        let offset = input.get("offset").and_then(Value::as_u64).unwrap_or(1) as usize;
        let limit = input.get("limit").and_then(Value::as_u64).unwrap_or(200) as usize;
        let content = tokio::fs::read_to_string(&path)
            .await
            .with_context(|| format!("failed to read {}", path.display()))?;
        let lines = content.lines().collect::<Vec<_>>();
        let start = offset.saturating_sub(1);
        let end = (start + limit).min(lines.len());
        let mut out = String::new();
        for (idx, line) in lines[start..end].iter().enumerate() {
            let line_no = start + idx + 1;
            out.push_str(&format!("{line_no:>6}|{line}\n"));
        }
        if end < lines.len() {
            out.push_str(&format!(
                "[{} more lines; call read_file with offset={}]\n",
                lines.len() - end,
                end + 1
            ));
        }
        Ok(ToolCallOutcome::ok(out))
    }

    async fn write(&self, input: Value, append: bool) -> Result<ToolCallOutcome> {
        let path = self.resolve(required_str(&input, "path")?);
        let content = required_str(&input, "content")?;
        if let Some(parent) = path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        if append {
            use tokio::io::AsyncWriteExt;
            let mut file = tokio::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)
                .await?;
            file.write_all(content.as_bytes()).await?;
        } else {
            tokio::fs::write(&path, content).await?;
        }
        Ok(ToolCallOutcome::ok(format!(
            "{} {} bytes to {}",
            if append { "appended" } else { "wrote" },
            content.len(),
            display_path(&self.cwd, &path)
        )))
    }

    async fn edit(&self, input: Value) -> Result<ToolCallOutcome> {
        let path = self.resolve(required_str(&input, "path")?);
        let old = required_str(&input, "old")?;
        let new = required_str(&input, "new")?;
        let replace_all = input
            .get("replace_all")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let original = tokio::fs::read_to_string(&path).await?;
        if !original.contains(old) {
            return Ok(ToolCallOutcome::error(format!(
                "old text not found in {}",
                display_path(&self.cwd, &path)
            )));
        }
        let count = original.matches(old).count();
        if count > 1 && !replace_all {
            return Ok(ToolCallOutcome::error(format!(
                "old text occurs {count} times; set replace_all=true or make it unique"
            )));
        }
        let updated = if replace_all {
            original.replace(old, new)
        } else {
            original.replacen(old, new, 1)
        };
        tokio::fs::write(&path, updated).await?;
        Ok(ToolCallOutcome::ok(format!(
            "edited {} occurrence(s) in {}",
            if replace_all { count } else { 1 },
            display_path(&self.cwd, &path)
        )))
    }

    async fn patch(&self, input: Value) -> Result<ToolCallOutcome> {
        let path = self.resolve(required_str(&input, "path")?);
        let old = required_str(&input, "old")?;
        let new = required_str(&input, "new")?;
        let preview = input
            .get("preview")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let replace_all = input
            .get("replace_all")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let original = tokio::fs::read_to_string(&path).await?;
        let occurrences = original.matches(old).count();
        if occurrences == 0 {
            return Ok(ToolCallOutcome::error(format!(
                "old text not found in {}",
                display_path(&self.cwd, &path)
            )));
        }
        if occurrences > 1 && !replace_all {
            return Ok(ToolCallOutcome::error(format!(
                "old text occurs {occurrences} times; set replace_all=true or make old text unique"
            )));
        }
        let updated = if replace_all {
            original.replace(old, new)
        } else {
            original.replacen(old, new, 1)
        };
        let diff = simple_diff(&original, &updated);
        if !preview {
            tokio::fs::write(&path, updated).await?;
        }
        Ok(ToolCallOutcome::ok(format!(
            "{} {} occurrence(s) in {}\n{}",
            if preview { "would patch" } else { "patched" },
            if replace_all { occurrences } else { 1 },
            display_path(&self.cwd, &path),
            diff
        )))
    }

    async fn bash(&self, input: Value) -> Result<ToolCallOutcome> {
        let command = required_str(&input, "command")?;
        let timeout_secs = input
            .get("timeout_secs")
            .and_then(Value::as_u64)
            .unwrap_or(30)
            .clamp(1, 600);
        let output = timeout(
            Duration::from_secs(timeout_secs),
            Command::new("sh")
                .arg("-lc")
                .arg(command)
                .current_dir(&self.cwd)
                .output(),
        )
        .await
        .map_err(|_| anyhow!("command timed out after {timeout_secs}s"))??;

        let mut text = String::new();
        if !output.stdout.is_empty() {
            text.push_str(&String::from_utf8_lossy(&output.stdout));
        }
        if !output.stderr.is_empty() {
            if !text.is_empty() {
                text.push('\n');
            }
            text.push_str("[stderr]\n");
            text.push_str(&String::from_utf8_lossy(&output.stderr));
        }
        let text = truncate(text, MAX_OUTPUT_BYTES);
        Ok(ToolCallOutcome {
            content: if text.is_empty() {
                format!("exit status: {}", output.status)
            } else {
                text
            },
            is_error: !output.status.success(),
        })
    }

    async fn terminal(&self, input: Value) -> Result<ToolCallOutcome> {
        let background = input
            .get("background")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if background {
            self.start_process(input).await
        } else {
            self.bash(input).await
        }
    }

    async fn process(&self, input: Value) -> Result<ToolCallOutcome> {
        let action = input
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or("list");
        match action {
            "start" => self.start_process(input).await,
            "list" => self.list_processes().await,
            "poll" => self.poll_process(input).await,
            "log" => self.process_log(input).await,
            "kill" => self.kill_process(input).await,
            _ => Ok(ToolCallOutcome::error(format!(
                "unknown process action: {action}"
            ))),
        }
    }

    async fn start_process(&self, input: Value) -> Result<ToolCallOutcome> {
        let command = required_str(&input, "command")?.to_string();
        let id = self.processes.allocate_id();
        let log_path = std::env::temp_dir().join(format!("ragent-process-{id}.log"));
        let log_file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_path)?;
        let err_file = log_file.try_clone()?;
        let child = Command::new("sh")
            .arg("-lc")
            .arg(&command)
            .current_dir(&self.cwd)
            .stdin(Stdio::null())
            .stdout(Stdio::from(log_file))
            .stderr(Stdio::from(err_file))
            .spawn()?;
        let process = ManagedProcess {
            id,
            command,
            log_path: log_path.clone(),
            started_ms: now_ms(),
            child,
        };
        self.processes.processes.lock().await.insert(id, process);
        Ok(ToolCallOutcome::ok(format!(
            "started process {id}; log: {}",
            log_path.display()
        )))
    }

    async fn list_processes(&self) -> Result<ToolCallOutcome> {
        let mut processes = self.processes.processes.lock().await;
        let mut rows = Vec::new();
        for process in processes.values_mut() {
            let status = match process.child.try_wait()? {
                Some(status) => format!("exited({status})"),
                None => "running".to_string(),
            };
            rows.push(ProcessSnapshot {
                id: process.id,
                command: process.command.clone(),
                status,
                log_path: process.log_path.clone(),
                started_ms: process.started_ms,
            });
        }
        Ok(ToolCallOutcome::ok(serde_json::to_string_pretty(&rows)?))
    }

    async fn poll_process(&self, input: Value) -> Result<ToolCallOutcome> {
        let id = input
            .get("id")
            .and_then(Value::as_u64)
            .map(|id| id as usize);
        let tail_bytes = input
            .get("tail_bytes")
            .and_then(Value::as_u64)
            .unwrap_or(16_384) as usize;
        let mut processes = self.processes.processes.lock().await;
        let mut rows = Vec::new();
        for process in processes.values_mut() {
            if id.is_some() && id != Some(process.id) {
                continue;
            }
            let status = match process.child.try_wait()? {
                Some(status) => format!("exited({status})"),
                None => "running".to_string(),
            };
            let log = tail_file(&process.log_path, tail_bytes).unwrap_or_default();
            rows.push(json!({
                "id": process.id,
                "command": process.command.clone(),
                "status": status,
                "log_path": process.log_path.clone(),
                "log_tail": log,
            }));
        }
        if rows.is_empty() {
            return Ok(ToolCallOutcome::error("process not found"));
        }
        Ok(ToolCallOutcome::ok(serde_json::to_string_pretty(&rows)?))
    }

    async fn process_log(&self, input: Value) -> Result<ToolCallOutcome> {
        let id = input
            .get("id")
            .and_then(Value::as_u64)
            .ok_or_else(|| anyhow!("missing numeric field 'id'"))? as usize;
        let max_bytes = input
            .get("max_bytes")
            .and_then(Value::as_u64)
            .unwrap_or(MAX_OUTPUT_BYTES as u64) as usize;
        let processes = self.processes.processes.lock().await;
        let Some(process) = processes.get(&id) else {
            return Ok(ToolCallOutcome::error(format!("process {id} not found")));
        };
        Ok(ToolCallOutcome::ok(tail_file(
            &process.log_path,
            max_bytes,
        )?))
    }

    async fn kill_process(&self, input: Value) -> Result<ToolCallOutcome> {
        let id = input
            .get("id")
            .and_then(Value::as_u64)
            .ok_or_else(|| anyhow!("missing numeric field 'id'"))? as usize;
        let mut processes = self.processes.processes.lock().await;
        let Some(mut process) = processes.remove(&id) else {
            return Ok(ToolCallOutcome::error(format!("process {id} not found")));
        };
        process.child.start_kill()?;
        Ok(ToolCallOutcome::ok(format!("killed process {id}")))
    }

    async fn execute_code(&self, input: Value) -> Result<ToolCallOutcome> {
        let language = input
            .get("language")
            .and_then(Value::as_str)
            .unwrap_or("python");
        if !matches!(language, "python" | "python3") {
            return Ok(ToolCallOutcome::error(
                "execute_code currently supports language='python' only",
            ));
        }
        let code = required_str(&input, "code")?;
        let timeout_secs = input
            .get("timeout_secs")
            .and_then(Value::as_u64)
            .unwrap_or(30)
            .clamp(1, 600);
        let path = std::env::temp_dir().join(format!("ragent-code-{}.py", now_ms()));
        tokio::fs::write(&path, code).await?;
        let output = timeout(
            Duration::from_secs(timeout_secs),
            Command::new("python3")
                .arg(&path)
                .current_dir(&self.cwd)
                .output(),
        )
        .await
        .map_err(|_| anyhow!("code execution timed out after {timeout_secs}s"))??;
        let _ = tokio::fs::remove_file(&path).await;
        let mut text = String::new();
        if !output.stdout.is_empty() {
            text.push_str(&String::from_utf8_lossy(&output.stdout));
        }
        if !output.stderr.is_empty() {
            if !text.is_empty() {
                text.push('\n');
            }
            text.push_str("[stderr]\n");
            text.push_str(&String::from_utf8_lossy(&output.stderr));
        }
        Ok(ToolCallOutcome {
            content: truncate(text, MAX_OUTPUT_BYTES),
            is_error: !output.status.success(),
        })
    }

    async fn search_files(&self, input: Value) -> Result<ToolCallOutcome> {
        let query = required_str(&input, "query")?;
        let target = input
            .get("target")
            .and_then(Value::as_str)
            .unwrap_or("content");
        let path = input.get("path").and_then(Value::as_str).unwrap_or(".");
        let max_results = input
            .get("max_results")
            .and_then(Value::as_u64)
            .unwrap_or(100) as usize;
        if target == "name" {
            let output = Command::new("rg")
                .arg("--files")
                .arg(path)
                .current_dir(&self.cwd)
                .output()
                .await?;
            let query_lower = query.to_ascii_lowercase();
            let rows = String::from_utf8_lossy(&output.stdout)
                .lines()
                .filter(|line| line.to_ascii_lowercase().contains(&query_lower))
                .take(max_results)
                .collect::<Vec<_>>()
                .join("\n");
            return Ok(ToolCallOutcome {
                content: if rows.is_empty() {
                    "no matches".to_string()
                } else {
                    rows
                },
                is_error: !output.status.success(),
            });
        }
        self.grep(json!({
            "pattern": query,
            "path": path,
            "max_results": max_results,
        }))
        .await
    }

    async fn web_extract(&self, input: Value) -> Result<ToolCallOutcome> {
        let url = required_str(&input, "url")?;
        let max_chars = input
            .get("max_chars")
            .and_then(Value::as_u64)
            .unwrap_or(20_000) as usize;
        let text = self
            .http
            .get(url)
            .header("user-agent", "ragent/0.1")
            .send()
            .await?
            .error_for_status()?
            .text()
            .await?;
        let rendered = if looks_like_html(&text) {
            html_to_text(&text)
        } else {
            text
        };
        Ok(ToolCallOutcome::ok(truncate_chars(rendered, max_chars)))
    }

    async fn web_search(&self, input: Value) -> Result<ToolCallOutcome> {
        let query = required_str(&input, "query")?;
        let limit = input.get("limit").and_then(Value::as_u64).unwrap_or(5) as usize;
        let url = format!(
            "https://duckduckgo.com/html/?q={}",
            percent_encode_component(query)
        );
        let html = self
            .http
            .get(url)
            .header("user-agent", "ragent/0.1")
            .send()
            .await?
            .error_for_status()?
            .text()
            .await?;
        let results = parse_duckduckgo_results(&html, limit);
        Ok(ToolCallOutcome::ok(if results.is_empty() {
            "no results parsed".to_string()
        } else {
            serde_json::to_string_pretty(&results)?
        }))
    }

    async fn grep(&self, input: Value) -> Result<ToolCallOutcome> {
        let pattern = required_str(&input, "pattern")?;
        let path = input.get("path").and_then(Value::as_str).unwrap_or(".");
        let max_results = input
            .get("max_results")
            .and_then(Value::as_u64)
            .unwrap_or(100) as usize;
        let output = Command::new("rg")
            .arg("--line-number")
            .arg("--color")
            .arg("never")
            .arg(pattern)
            .arg(path)
            .current_dir(&self.cwd)
            .output()
            .await;
        let output = match output {
            Ok(output) => output,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Ok(ToolCallOutcome::error("rg is not installed"));
            }
            Err(err) => return Err(err.into()),
        };
        if output.status.code() == Some(1) {
            return Ok(ToolCallOutcome::ok("no matches"));
        }
        let text = String::from_utf8_lossy(&output.stdout);
        let limited = text
            .lines()
            .take(max_results)
            .collect::<Vec<_>>()
            .join("\n");
        Ok(ToolCallOutcome {
            content: truncate(limited, MAX_OUTPUT_BYTES),
            is_error: !output.status.success(),
        })
    }

    async fn glob(&self, input: Value) -> Result<ToolCallOutcome> {
        let pattern = required_str(&input, "pattern")?;
        let pattern_path = if Path::new(pattern).is_absolute() {
            PathBuf::from(pattern)
        } else {
            self.cwd.join(pattern)
        };
        let mut matches = Vec::new();
        for entry in glob::glob(&pattern_path.to_string_lossy())? {
            match entry {
                Ok(path) => matches.push(display_path(&self.cwd, &path)),
                Err(err) => matches.push(format!("glob error: {err}")),
            }
        }
        matches.sort();
        Ok(ToolCallOutcome::ok(if matches.is_empty() {
            "no matches".to_string()
        } else {
            matches.join("\n")
        }))
    }

    async fn list_dir(&self, input: Value) -> Result<ToolCallOutcome> {
        let path = self.resolve(input.get("path").and_then(Value::as_str).unwrap_or("."));
        let mut entries = tokio::fs::read_dir(&path).await?;
        let mut rows = Vec::new();
        while let Some(entry) = entries.next_entry().await? {
            let file_type = entry.file_type().await?;
            let marker = if file_type.is_dir() { "/" } else { "" };
            rows.push(format!("{}{}", entry.file_name().to_string_lossy(), marker));
        }
        rows.sort();
        Ok(ToolCallOutcome::ok(rows.join("\n")))
    }

    async fn git(&self, input: Value) -> Result<ToolCallOutcome> {
        let args = parse_args(&input)?;
        let first = args.first().map(String::as_str).unwrap_or("status");
        let readonly = matches!(
            first,
            "status"
                | "diff"
                | "log"
                | "show"
                | "branch"
                | "rev-parse"
                | "ls-files"
                | "grep"
                | "blame"
        );
        if !readonly {
            return Ok(ToolCallOutcome::error(format!(
                "git subcommand '{first}' is not read-only; use bash with confirmation"
            )));
        }
        let output = Command::new("git")
            .arg("-C")
            .arg(&self.cwd)
            .args(args)
            .output()
            .await?;
        let mut text = String::from_utf8_lossy(&output.stdout).to_string();
        if !output.stderr.is_empty() {
            if !text.is_empty() {
                text.push('\n');
            }
            text.push_str("[stderr]\n");
            text.push_str(&String::from_utf8_lossy(&output.stderr));
        }
        Ok(ToolCallOutcome {
            content: truncate(text, MAX_OUTPUT_BYTES),
            is_error: !output.status.success(),
        })
    }

    async fn think(&self, input: Value) -> Result<ToolCallOutcome> {
        let thought = input
            .get("thought")
            .or_else(|| input.get("text"))
            .and_then(Value::as_str)
            .unwrap_or("");
        Ok(ToolCallOutcome::ok(format!("noted: {thought}")))
    }

    async fn todo_add(&self, input: Value) -> Result<ToolCallOutcome> {
        let text = required_str(&input, "text")?;
        let item = self.todo.add(text.to_string());
        Ok(ToolCallOutcome::ok(serde_json::to_string_pretty(&item)?))
    }

    async fn todo_update(&self, input: Value) -> Result<ToolCallOutcome> {
        let id = input
            .get("id")
            .and_then(Value::as_u64)
            .ok_or_else(|| anyhow!("missing numeric field 'id'"))? as usize;
        let status = required_str(&input, "status")?.to_string();
        match self.todo.update(id, status) {
            Some(item) => Ok(ToolCallOutcome::ok(serde_json::to_string_pretty(&item)?)),
            None => Ok(ToolCallOutcome::error(format!("todo {id} not found"))),
        }
    }

    async fn todo_list(&self) -> Result<ToolCallOutcome> {
        Ok(ToolCallOutcome::ok(serde_json::to_string_pretty(
            &self.todo.list(),
        )?))
    }

    fn resolve(&self, path: &str) -> PathBuf {
        let path = Path::new(path);
        if path.is_absolute() {
            path.to_path_buf()
        } else {
            self.cwd.join(path)
        }
    }
}

fn builtin_definitions() -> Vec<ToolDefinition> {
    vec![
        ToolDefinition::new(
            "read",
            "Read a UTF-8 text file from the workspace.",
            json!({
                "type": "object",
                "required": ["path"],
                "properties": {
                    "path": {"type": "string"},
                    "max_bytes": {"type": "integer", "default": MAX_OUTPUT_BYTES}
                }
            }),
        ),
        ToolDefinition::new(
            "read_file",
            "Read a text file with stable line numbers and pagination. Prefer this over shell cat/head/tail.",
            json!({
                "type": "object",
                "required": ["path"],
                "properties": {
                    "path": {"type": "string"},
                    "offset": {"type": "integer", "default": 1},
                    "limit": {"type": "integer", "default": 200}
                }
            }),
        ),
        ToolDefinition::new(
            "write",
            "Write a file, creating parent directories as needed. Requires confirmation.",
            json!({
                "type": "object",
                "required": ["path", "content"],
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"}
                }
            }),
        ),
        ToolDefinition::new(
            "append",
            "Append text to a file, creating parent directories as needed. Requires confirmation.",
            json!({
                "type": "object",
                "required": ["path", "content"],
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"}
                }
            }),
        ),
        ToolDefinition::new(
            "edit",
            "Replace text in a file. Requires confirmation.",
            json!({
                "type": "object",
                "required": ["path", "old", "new"],
                "properties": {
                    "path": {"type": "string"},
                    "old": {"type": "string"},
                    "new": {"type": "string"},
                    "replace_all": {"type": "boolean", "default": false}
                }
            }),
        ),
        ToolDefinition::new(
            "patch",
            "Targeted text replacement that returns a compact diff. Prefer this over shell sed/perl for file edits. Requires confirmation.",
            json!({
                "type": "object",
                "required": ["path", "old", "new"],
                "properties": {
                    "path": {"type": "string"},
                    "old": {"type": "string"},
                    "new": {"type": "string"},
                    "replace_all": {"type": "boolean", "default": false},
                    "preview": {"type": "boolean", "default": false}
                }
            }),
        ),
        ToolDefinition::new(
            "bash",
            "Run a shell command in the workspace. Requires confirmation.",
            json!({
                "type": "object",
                "required": ["command"],
                "properties": {
                    "command": {"type": "string"},
                    "timeout_secs": {"type": "integer", "default": 30}
                }
            }),
        ),
        ToolDefinition::new(
            "terminal",
            "Run a shell command. Set background=true for long-running servers, then use process(action='poll'|'log'|'kill'). Requires confirmation.",
            json!({
                "type": "object",
                "required": ["command"],
                "properties": {
                    "command": {"type": "string"},
                    "timeout_secs": {"type": "integer", "default": 30},
                    "background": {"type": "boolean", "default": false}
                }
            }),
        ),
        ToolDefinition::new(
            "process",
            "Manage background processes started by terminal(background=true): start/list/poll/log/kill. Requires confirmation for start/kill.",
            json!({
                "type": "object",
                "required": ["action"],
                "properties": {
                    "action": {"type": "string", "enum": ["start", "list", "poll", "log", "kill"]},
                    "command": {"type": "string"},
                    "id": {"type": "integer"},
                    "tail_bytes": {"type": "integer", "default": 16384},
                    "max_bytes": {"type": "integer", "default": MAX_OUTPUT_BYTES}
                }
            }),
        ),
        ToolDefinition::new(
            "execute_code",
            "Run a short Python script in the workspace for data processing or local checks. Requires confirmation.",
            json!({
                "type": "object",
                "required": ["code"],
                "properties": {
                    "language": {"type": "string", "default": "python"},
                    "code": {"type": "string"},
                    "timeout_secs": {"type": "integer", "default": 30}
                }
            }),
        ),
        ToolDefinition::new(
            "search_files",
            "Search file contents or filenames. Prefer this over shell rg/find.",
            json!({
                "type": "object",
                "required": ["query"],
                "properties": {
                    "query": {"type": "string"},
                    "target": {"type": "string", "enum": ["content", "name"], "default": "content"},
                    "path": {"type": "string", "default": "."},
                    "max_results": {"type": "integer", "default": 100}
                }
            }),
        ),
        ToolDefinition::new(
            "web_search",
            "Search the web using a lightweight DuckDuckGo HTML backend. Use for current public information.",
            json!({
                "type": "object",
                "required": ["query"],
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer", "default": 5}
                }
            }),
        ),
        ToolDefinition::new(
            "web_extract",
            "Fetch a URL and return readable text/markdown-ish content.",
            json!({
                "type": "object",
                "required": ["url"],
                "properties": {
                    "url": {"type": "string"},
                    "max_chars": {"type": "integer", "default": 20000}
                }
            }),
        ),
        ToolDefinition::new(
            "grep",
            "Search files with ripgrep.",
            json!({
                "type": "object",
                "required": ["pattern"],
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string", "default": "."},
                    "max_results": {"type": "integer", "default": 100}
                }
            }),
        ),
        ToolDefinition::new(
            "glob",
            "List filesystem paths matching a glob pattern.",
            json!({
                "type": "object",
                "required": ["pattern"],
                "properties": {
                    "pattern": {"type": "string"}
                }
            }),
        ),
        ToolDefinition::new(
            "list_dir",
            "List files and directories under a path.",
            json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string", "default": "."}
                }
            }),
        ),
        ToolDefinition::new(
            "git",
            "Run read-only git subcommands such as status, diff, log, show, branch, rev-parse, ls-files, grep, or blame.",
            json!({
                "type": "object",
                "properties": {
                    "args": {
                        "oneOf": [
                            {"type": "array", "items": {"type": "string"}},
                            {"type": "string"}
                        ],
                        "default": ["status", "--short"]
                    }
                }
            }),
        ),
        ToolDefinition::new(
            "think",
            "Record private planning or reasoning as a tool result so the next step can use it.",
            json!({
                "type": "object",
                "properties": {
                    "thought": {"type": "string"},
                    "text": {"type": "string"}
                }
            }),
        ),
        ToolDefinition::new(
            "todo_add",
            "Add an item to the agent-local todo list.",
            json!({
                "type": "object",
                "required": ["text"],
                "properties": {
                    "text": {"type": "string"}
                }
            }),
        ),
        ToolDefinition::new(
            "todo_update",
            "Update an agent-local todo status.",
            json!({
                "type": "object",
                "required": ["id", "status"],
                "properties": {
                    "id": {"type": "integer"},
                    "status": {"type": "string", "enum": ["pending", "in_progress", "done", "blocked"]}
                }
            }),
        ),
        ToolDefinition::new(
            "todo_list",
            "List the agent-local todo items.",
            json!({
                "type": "object",
                "properties": {}
            }),
        ),
    ]
}

fn required_str<'a>(input: &'a Value, key: &str) -> Result<&'a str> {
    input
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("missing string field '{key}'"))
}

fn parse_args(input: &Value) -> Result<Vec<String>> {
    let Some(args) = input.get("args") else {
        return Ok(vec!["status".to_string(), "--short".to_string()]);
    };
    if let Some(array) = args.as_array() {
        return Ok(array
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_string)
            .collect());
    }
    if let Some(s) = args.as_str() {
        return Ok(s.split_whitespace().map(str::to_string).collect());
    }
    Err(anyhow!("args must be a string or string array"))
}

fn now_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
}

fn tail_file(path: &Path, max_bytes: usize) -> Result<String> {
    let bytes = std::fs::read(path)?;
    let start = bytes.len().saturating_sub(max_bytes);
    let slice = &bytes[start..];
    let mut text = String::from_utf8_lossy(slice).to_string();
    if start > 0 {
        text.insert_str(0, "[truncated head]\n");
    }
    Ok(text)
}

fn simple_diff(old: &str, new: &str) -> String {
    let old_lines = old.lines().collect::<Vec<_>>();
    let new_lines = new.lines().collect::<Vec<_>>();
    let mut first = 0;
    while first < old_lines.len() && first < new_lines.len() && old_lines[first] == new_lines[first]
    {
        first += 1;
    }
    let mut old_end = old_lines.len();
    let mut new_end = new_lines.len();
    while old_end > first && new_end > first && old_lines[old_end - 1] == new_lines[new_end - 1] {
        old_end -= 1;
        new_end -= 1;
    }
    let context_start = first.saturating_sub(3);
    let context_old_end = (old_end + 3).min(old_lines.len());
    let context_new_end = (new_end + 3).min(new_lines.len());
    let mut out = String::new();
    out.push_str(&format!(
        "@@ -{},{} +{},{} @@\n",
        context_start + 1,
        context_old_end.saturating_sub(context_start),
        context_start + 1,
        context_new_end.saturating_sub(context_start)
    ));
    for line in &old_lines[context_start..first] {
        out.push_str(" ");
        out.push_str(line);
        out.push('\n');
    }
    for line in &old_lines[first..old_end] {
        out.push_str("-");
        out.push_str(line);
        out.push('\n');
    }
    for line in &new_lines[first..new_end] {
        out.push_str("+");
        out.push_str(line);
        out.push('\n');
    }
    for line in &new_lines[new_end..context_new_end] {
        out.push_str(" ");
        out.push_str(line);
        out.push('\n');
    }
    out
}

fn truncate(mut text: String, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text;
    }
    text.truncate(max_bytes);
    while !text.is_char_boundary(text.len()) {
        text.pop();
    }
    text.push_str("\n[truncated]\n");
    text
}

fn truncate_chars(text: String, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text;
    }
    let mut out = text.chars().take(max_chars).collect::<String>();
    out.push_str("\n[truncated]\n");
    out
}

fn looks_like_html(text: &str) -> bool {
    let lower = text[..text.len().min(512)].to_ascii_lowercase();
    lower.contains("<html") || lower.contains("<!doctype") || lower.contains("<body")
}

fn html_to_text(html: &str) -> String {
    let mut out = String::new();
    let mut in_tag = false;
    let mut in_entity = false;
    let mut entity = String::new();
    for ch in html.chars() {
        match ch {
            '<' => {
                in_tag = true;
                if !out.ends_with('\n') {
                    out.push('\n');
                }
            }
            '>' => in_tag = false,
            '&' if !in_tag => {
                in_entity = true;
                entity.clear();
            }
            ';' if in_entity => {
                in_entity = false;
                out.push_str(match entity.as_str() {
                    "amp" => "&",
                    "lt" => "<",
                    "gt" => ">",
                    "quot" => "\"",
                    "apos" => "'",
                    "nbsp" => " ",
                    _ => "",
                });
            }
            _ if in_tag => {}
            _ if in_entity => entity.push(ch),
            _ => out.push(ch),
        }
    }
    out.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

fn percent_encode_component(input: &str) -> String {
    let mut out = String::new();
    for byte in input.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(byte as char);
        } else if byte == b' ' {
            out.push('+');
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

fn parse_duckduckgo_results(html: &str, limit: usize) -> Vec<Value> {
    let mut results = Vec::new();
    for chunk in html.split("result__a").skip(1) {
        let href = extract_between(chunk, "href=\"", "\"")
            .or_else(|| extract_between(chunk, "href='", "'"))
            .unwrap_or_default();
        let raw_title = chunk
            .split('>')
            .nth(1)
            .and_then(|part| part.split('<').next())
            .unwrap_or("")
            .trim();
        if href.is_empty() || raw_title.is_empty() {
            continue;
        }
        results.push(json!({
            "title": html_unescape(raw_title),
            "url": html_unescape(&href),
        }));
        if results.len() >= limit {
            break;
        }
    }
    results
}

fn extract_between(input: &str, start: &str, end: &str) -> Option<String> {
    let after = input.split_once(start)?.1;
    Some(after.split_once(end)?.0.to_string())
}

fn html_unescape(input: &str) -> String {
    input
        .replace("&amp;", "&")
        .replace("&quot;", "\"")
        .replace("&#x27;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
}

fn display_path(cwd: &Path, path: &Path) -> String {
    path.strip_prefix(cwd)
        .unwrap_or(path)
        .to_string_lossy()
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn todo_tools_update_state() {
        let host = BuiltinToolHost::new(".");
        host.call("todo_add", json!({"text": "write tests"}))
            .await
            .unwrap();
        let outcome = host
            .call("todo_update", json!({"id": 1, "status": "done"}))
            .await
            .unwrap();
        assert!(!outcome.is_error);
        let list = host.call("todo_list", json!({})).await.unwrap().content;
        assert!(list.contains("write tests"));
        assert!(list.contains("done"));
    }
}
