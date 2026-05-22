use anyhow::Result;
use async_trait::async_trait;
use chrono::Utc;
use clap::{Args, Parser, Subcommand};
use ragent_core::{Message, PermissionConfig, Role, ToolCall, ToolHost, TurnEvent, ragent_home};
use ragent_llm::{LlmProvider, provider_from_env};
use ragent_mcp::McpToolHost;
use ragent_memory::{Confidence, MemoryStore, MemoryToolHost, NewMemory};
use ragent_reflect::Reflector;
use ragent_skills::{SkillStore, SkillToolHost};
use ragent_store::{SessionStore, SessionToolHost};
use ragent_tools::{BuiltinToolHost, CompositeToolHost};
use ragent_turn::{
    AgentOptions, Approval, ApprovalHandler, AutoApprove, TurnOptions, run_agent, run_turn,
};
use serde::{Deserialize, Serialize};
use std::{
    io::{self, Write},
    path::{Path, PathBuf},
    sync::Arc,
};

#[derive(Parser)]
#[command(name = "ragent", version, about = "A self-improving Rust agent")]
struct Cli {
    #[arg(long, env = "RAGENT_HOME")]
    home: Option<PathBuf>,
    #[arg(long)]
    cwd: Option<PathBuf>,
    #[arg(long, help = "Approve dangerous tool calls without prompting")]
    yes: bool,
    #[arg(short, long)]
    verbose: bool,
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    Init,
    Ask(PromptArgs),
    Chat,
    Resume {
        session_id: String,
    },
    Agent(PromptArgs),
    Memory {
        #[command(subcommand)]
        command: MemoryCommand,
    },
    Skills {
        #[command(subcommand)]
        command: SkillCommand,
    },
    Reflect {
        session_id: Option<String>,
    },
    CompileProfile,
    Sessions,
    Tools,
}

#[derive(Args)]
struct PromptArgs {
    prompt: Vec<String>,
}

#[derive(Subcommand)]
enum MemoryCommand {
    List {
        #[arg(long)]
        zone: Option<String>,
    },
    Search {
        query: Vec<String>,
        #[arg(long)]
        zone: Option<String>,
        #[arg(long, default_value_t = 8)]
        limit: usize,
    },
    Save {
        fact: Vec<String>,
        #[arg(long, default_value = "general")]
        zone: String,
        #[arg(long, default_value = "medium")]
        confidence: String,
        #[arg(long)]
        tag: Vec<String>,
        #[arg(long)]
        pinned: bool,
    },
    Delete {
        id: String,
        #[arg(long)]
        reason: Option<String>,
    },
}

#[derive(Subcommand)]
enum SkillCommand {
    List,
    View { name: String },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Config {
    #[serde(default = "default_model_limit")]
    model_limit: usize,
    #[serde(default = "default_temperature")]
    temperature: f32,
    #[serde(default)]
    permissions: PermissionConfig,
}

fn default_model_limit() -> usize {
    128_000
}

fn default_temperature() -> f32 {
    0.2
}

impl Default for Config {
    fn default() -> Self {
        Self {
            model_limit: default_model_limit(),
            temperature: default_temperature(),
            permissions: PermissionConfig::default(),
        }
    }
}

struct Runtime {
    home: PathBuf,
    cwd: PathBuf,
    config: Config,
    provider: Box<dyn LlmProvider>,
    host: Arc<CompositeToolHost>,
    memory_store: Arc<MemoryStore>,
    skill_store: Arc<SkillStore>,
    session_store: SessionStore,
    reflector: Reflector,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let home = cli.home.unwrap_or_else(ragent_home);
    let cwd = cli.cwd.unwrap_or(std::env::current_dir()?);
    let runtime = Runtime::build(home, cwd).await?;

    match cli.command.unwrap_or(Command::Chat) {
        Command::Init => init_home(&runtime.home)?,
        Command::Ask(args) => {
            let prompt = args.prompt.join(" ");
            run_ask(&runtime, &prompt, cli.yes, cli.verbose).await?;
        }
        Command::Chat => run_chat(&runtime, cli.yes, cli.verbose).await?,
        Command::Resume { session_id } => {
            let session = runtime.session_store.load(&session_id)?;
            run_chat_with_session(&runtime, session, cli.yes, cli.verbose).await?
        }
        Command::Agent(args) => {
            let goal = args.prompt.join(" ");
            run_agent_command(&runtime, &goal, cli.yes, cli.verbose).await?;
        }
        Command::Memory { command } => run_memory_command(&runtime, command)?,
        Command::Skills { command } => run_skill_command(&runtime, command)?,
        Command::Reflect { session_id } => run_reflect_command(&runtime, session_id)?,
        Command::CompileProfile => {
            let path = runtime.home.join("profile.md");
            let profile = runtime
                .reflector
                .compile_profile(&runtime.memory_store, &path)?;
            println!("{profile}");
        }
        Command::Sessions => {
            for summary in runtime.session_store.list()? {
                println!(
                    "{}  {}  {} messages  {}",
                    summary.session_id,
                    summary.started_at,
                    summary.message_count,
                    summary.cwd.display()
                );
            }
        }
        Command::Tools => {
            for def in runtime.host.definitions() {
                println!("{} - {}", def.name, def.description);
            }
        }
    }
    Ok(())
}

impl Runtime {
    async fn build(home: PathBuf, cwd: PathBuf) -> Result<Self> {
        std::fs::create_dir_all(&home)?;
        let config = load_config(&home)?;
        let provider = provider_from_env();
        let memory_store = Arc::new(MemoryStore::default_in(&home));
        let skill_store = Arc::new(SkillStore::default_in(&home));
        let session_store = Arc::new(SessionStore::default_in(&home));
        memory_store.init()?;
        skill_store.init()?;
        session_store.init()?;
        let mut hosts: Vec<Arc<dyn ToolHost>> = vec![
            Arc::new(BuiltinToolHost::new(&cwd)),
            Arc::new(MemoryToolHost::new(memory_store.clone())),
            Arc::new(SkillToolHost::new(skill_store.clone())),
            Arc::new(SessionToolHost::new(session_store.clone())),
        ];
        let mcp_path = home.join("mcp.toml");
        match McpToolHost::from_file(&mcp_path).await {
            Ok(mcp) => hosts.push(Arc::new(mcp)),
            Err(err) => eprintln!(
                "warning: failed to load MCP config {}: {err}",
                mcp_path.display()
            ),
        }
        Ok(Self {
            session_store: (*session_store).clone(),
            reflector: Reflector::default_in(&home),
            home,
            cwd,
            config,
            provider,
            host: Arc::new(CompositeToolHost::new(hosts)),
            memory_store,
            skill_store,
        })
    }

    fn turn_options(&self) -> TurnOptions {
        TurnOptions {
            model_limit: self.config.model_limit,
            temperature: self.config.temperature,
            permissions: self.config.permissions.clone(),
            ..TurnOptions::default()
        }
    }
}

async fn run_ask(runtime: &Runtime, prompt: &str, yes: bool, verbose: bool) -> Result<()> {
    let mut session = runtime
        .session_store
        .create("cli", runtime.provider.name(), &runtime.cwd)?;
    let result = run_prompt(runtime, &mut session, prompt, yes, verbose).await?;
    runtime.session_store.end(&session.id, "ask_complete")?;
    println!("{}", result.assistant_text.trim());
    Ok(())
}

async fn run_chat(runtime: &Runtime, yes: bool, verbose: bool) -> Result<()> {
    let session = runtime
        .session_store
        .create("cli", runtime.provider.name(), &runtime.cwd)?;
    run_chat_with_session(runtime, session, yes, verbose).await
}

async fn run_chat_with_session(
    runtime: &Runtime,
    mut session: ragent_core::Session,
    yes: bool,
    verbose: bool,
) -> Result<()> {
    println!("ragent chat - session {}", session.id);
    println!("slash commands: /exit /memory /skills /reflect /compile /sessions");
    loop {
        print!("> ");
        io::stdout().flush()?;
        let mut input = String::new();
        if io::stdin().read_line(&mut input)? == 0 {
            break;
        }
        let input = input.trim();
        if input.is_empty() {
            continue;
        }
        if input.starts_with('/') {
            if handle_slash(runtime, &mut session, input)? {
                break;
            }
            continue;
        }
        let result = run_prompt(runtime, &mut session, input, yes, verbose).await?;
        println!("{}", result.assistant_text.trim());
        if ragent_reflect::should_micro_reflect(&session, 1) {
            let output = runtime.reflector.micro_reflect(&session);
            let accepted = runtime.reflector.auto_accept_memories(
                &session.id,
                &runtime.memory_store,
                &output,
            )?;
            if verbose && !accepted.is_empty() {
                eprintln!("accepted reflected memories: {}", accepted.join(", "));
            }
        }
    }
    runtime.session_store.end(&session.id, "user_exit")?;
    Ok(())
}

async fn run_agent_command(runtime: &Runtime, goal: &str, yes: bool, verbose: bool) -> Result<()> {
    let mut session =
        runtime
            .session_store
            .create("agent", runtime.provider.name(), &runtime.cwd)?;
    let bundle = build_system_prompt(runtime, goal)?;
    let approver = approver(yes);
    let options = AgentOptions {
        turn: runtime.turn_options(),
        ..AgentOptions::default()
    };
    let before = session.messages.len();
    let result = run_agent(
        runtime.provider.as_ref(),
        runtime.host.as_ref(),
        &mut session,
        &bundle.system,
        goal,
        options,
        approver.as_ref(),
        |event| log_event(event, verbose),
    )
    .await?;
    persist_new_messages(&runtime.session_store, &session, before)?;
    runtime
        .memory_store
        .record_references(&result.final_text, &bundle.memory_ids)?;
    runtime
        .skill_store
        .record_used_from_text(&result.final_text, &bundle.skill_names)?;
    runtime.session_store.end(&session.id, "agent_complete")?;
    println!("{}", result.final_text.trim());
    eprintln!(
        "status: {:?}, iterations: {}",
        result.status, result.iterations
    );
    Ok(())
}

async fn run_prompt(
    runtime: &Runtime,
    session: &mut ragent_core::Session,
    prompt: &str,
    yes: bool,
    verbose: bool,
) -> Result<ragent_turn::TurnResult> {
    let bundle = build_system_prompt(runtime, prompt)?;
    let user = Message::text(Role::User, prompt);
    session.push(user);
    let before = session.messages.len() - 1;
    let approver = approver(yes);
    let result = run_turn(
        runtime.provider.as_ref(),
        runtime.host.as_ref(),
        session,
        &bundle.system,
        runtime.turn_options(),
        approver.as_ref(),
        |event| log_event(event, verbose),
    )
    .await?;
    persist_new_messages(&runtime.session_store, session, before)?;
    runtime
        .memory_store
        .record_references(&result.assistant_text, &bundle.memory_ids)?;
    runtime
        .skill_store
        .record_used_from_text(&result.assistant_text, &bundle.skill_names)?;
    Ok(result)
}

fn approver(yes: bool) -> Box<dyn ApprovalHandler> {
    if yes {
        Box::new(AutoApprove)
    } else {
        Box::new(InteractiveApprover)
    }
}

struct InteractiveApprover;

#[async_trait]
impl ApprovalHandler for InteractiveApprover {
    async fn approve(&self, call: &ToolCall) -> Approval {
        eprintln!(
            "confirm {}: {}\n[y] once, [a] always, [N] deny > ",
            call.name, call.input
        );
        let mut input = String::new();
        if io::stdin().read_line(&mut input).is_err() {
            return Approval::deny("failed to read approval");
        }
        match input.trim() {
            "y" | "Y" => Approval::allow_once(),
            "a" | "A" => Approval::allow_always(),
            "" | "n" | "N" => Approval::deny("denied by user"),
            other => Approval::deny(other.to_string()),
        }
    }
}

fn build_system_prompt(runtime: &Runtime, input: &str) -> Result<PromptBundle> {
    let mut sections = Vec::new();
    sections.push(load_identity(&runtime.home)?);
    sections.push(tool_guidance());

    let memories = runtime.memory_store.retrieve(input, None, 8)?;
    let memory_ids = memories
        .iter()
        .map(|item| item.memory.id.clone())
        .collect::<Vec<_>>();
    if !memories.is_empty() {
        let mut text = String::from("## Persistent Memory\n");
        for item in &memories {
            text.push_str("- [");
            text.push_str(&item.memory.zone);
            text.push_str("] ");
            text.push_str(item.memory.body.trim());
            text.push('\n');
        }
        sections.push(text);
    }

    let profile_path = runtime.home.join("profile.md");
    if profile_path.exists() {
        sections.push(format!(
            "## Compiled Profile\n{}",
            std::fs::read_to_string(profile_path)?
        ));
    }

    let active_skills = runtime.skill_store.render_active_prompt(input, 4)?;
    if !active_skills.prompt.trim().is_empty() {
        sections.push(active_skills.prompt.clone());
    }

    if let Some(context) = load_project_context(&runtime.cwd)? {
        sections.push(context);
    }

    sections.push(format!(
        "Current time: {}\nSession platform: cli\nWorking directory: {}",
        Utc::now().to_rfc3339(),
        runtime.cwd.display()
    ));

    Ok(PromptBundle {
        system: sections.join("\n\n"),
        memory_ids,
        skill_names: active_skills.names,
    })
}

struct PromptBundle {
    system: String,
    memory_ids: Vec<String>,
    skill_names: Vec<String>,
}

fn load_identity(home: &Path) -> Result<String> {
    let soul = home.join("SOUL.md");
    if soul.exists() {
        return Ok(std::fs::read_to_string(soul)?);
    }
    Ok(
        "You are RAgent, a direct and reliable Rust-built AI agent. You use tools to inspect and change the workspace when needed. You are concise, explicit about uncertainty, and you verify work before claiming completion."
            .to_string(),
    )
}

fn tool_guidance() -> String {
    "You have persistent memory, skills, session_search, read_file/search_files/patch, terminal/process, execute_code, web_search/web_extract, git inspection, todo planning, and optional MCP tools. Use safe read/search/session tools freely. Mutating tools and code/process execution require confirmation. Prefer concrete tool use over describing work you could do."
        .to_string()
}

fn load_project_context(cwd: &Path) -> Result<Option<String>> {
    let candidates = [
        ".ragent.md",
        "RAGENT.md",
        "AGENTS.md",
        "CLAUDE.md",
        ".cursorrules",
    ];
    let mut dir = cwd.to_path_buf();
    loop {
        for candidate in candidates {
            let path = dir.join(candidate);
            if path.exists() {
                let text = std::fs::read_to_string(&path)?;
                return Ok(Some(format!(
                    "# Project Context\n\n## {}\n{}",
                    path.display(),
                    truncate_chars(&strip_frontmatter(&text), 20_000)
                )));
            }
        }
        if dir.join(".git").exists() || !dir.pop() {
            break;
        }
    }
    Ok(None)
}

fn strip_frontmatter(text: &str) -> String {
    let Some(rest) = text.strip_prefix("---\n") else {
        return text.to_string();
    };
    if let Some(idx) = rest.find("\n---") {
        rest[idx + 4..].trim_start_matches(['\n', '\r']).to_string()
    } else {
        text.to_string()
    }
}

fn persist_new_messages(
    store: &SessionStore,
    session: &ragent_core::Session,
    before: usize,
) -> Result<()> {
    for message in session.messages.iter().skip(before) {
        store.append_message(&session.id, message)?;
    }
    Ok(())
}

fn handle_slash(
    runtime: &Runtime,
    session: &mut ragent_core::Session,
    input: &str,
) -> Result<bool> {
    match input {
        "/exit" | "/quit" => return Ok(true),
        "/memory" => {
            for memory in runtime.memory_store.list_active()? {
                println!("{} [{}] {}", memory.id, memory.zone, memory.body);
            }
        }
        "/skills" => {
            for skill in runtime.skill_store.list()? {
                println!("{} - {}", skill.name, skill.description);
            }
        }
        "/reflect" => {
            let output = runtime.reflector.full_reflect(session);
            println!("{}", serde_json::to_string_pretty(&output)?);
            let accepted = runtime.reflector.auto_accept_memories(
                &session.id,
                &runtime.memory_store,
                &output,
            )?;
            if !accepted.is_empty() {
                println!("accepted memories: {}", accepted.join(", "));
            }
        }
        "/compile" => {
            let profile = runtime
                .reflector
                .compile_profile(&runtime.memory_store, &runtime.home.join("profile.md"))?;
            println!("{profile}");
        }
        "/sessions" => {
            for summary in runtime.session_store.list()? {
                println!("{}  {}", summary.session_id, summary.started_at);
            }
        }
        other => println!("unknown slash command: {other}"),
    }
    Ok(false)
}

fn run_memory_command(runtime: &Runtime, command: MemoryCommand) -> Result<()> {
    match command {
        MemoryCommand::List { zone } => {
            let memories = if let Some(zone) = zone {
                runtime.memory_store.list_zone(&zone)?
            } else {
                runtime.memory_store.list_active()?
            };
            println!("{}", serde_json::to_string_pretty(&memories)?);
        }
        MemoryCommand::Search { query, zone, limit } => {
            let rows = runtime
                .memory_store
                .retrieve(&query.join(" "), zone.as_deref(), limit)?;
            println!("{}", serde_json::to_string_pretty(&rows)?);
        }
        MemoryCommand::Save {
            fact,
            zone,
            confidence,
            tag,
            pinned,
        } => {
            let memory = runtime.memory_store.put(NewMemory {
                source: "user".to_string(),
                confidence: parse_confidence(&confidence),
                zone,
                tags: tag,
                pinned,
                supersedes: Vec::new(),
                body: fact.join(" "),
            })?;
            println!("{}", serde_json::to_string_pretty(&memory)?);
        }
        MemoryCommand::Delete { id, reason } => {
            let tombstone = runtime.memory_store.delete(&id, reason.as_deref())?;
            println!("{}", serde_json::to_string_pretty(&tombstone)?);
        }
    }
    Ok(())
}

fn run_skill_command(runtime: &Runtime, command: SkillCommand) -> Result<()> {
    match command {
        SkillCommand::List => {
            for skill in runtime.skill_store.list()? {
                println!("{} - {}", skill.name, skill.description);
            }
        }
        SkillCommand::View { name } => match runtime.skill_store.get(&name)? {
            Some(skill) => println!("{}", skill.body),
            None => println!("skill not found: {name}"),
        },
    }
    Ok(())
}

fn run_reflect_command(runtime: &Runtime, session_id: Option<String>) -> Result<()> {
    let session = if let Some(session_id) = session_id {
        runtime.session_store.load(&session_id)?
    } else {
        let summaries = runtime.session_store.list()?;
        let Some(summary) = summaries.first() else {
            println!("no sessions");
            return Ok(());
        };
        runtime.session_store.load(&summary.session_id)?
    };
    let output = runtime.reflector.full_reflect(&session);
    println!("{}", serde_json::to_string_pretty(&output)?);
    Ok(())
}

fn log_event(event: TurnEvent, verbose: bool) {
    if !verbose {
        return;
    }
    match event {
        TurnEvent::ToolUseStart { name, .. } => eprintln!("tool: {name}"),
        TurnEvent::ToolUseResult { name, outcome, .. } => {
            eprintln!(
                "tool result: {name} ({})",
                if outcome.is_error { "error" } else { "ok" }
            );
        }
        TurnEvent::PermissionRequired { name, .. } => eprintln!("permission required: {name}"),
        TurnEvent::Compact {
            before_tokens,
            after_tokens,
        } => eprintln!("compact: {before_tokens} -> {after_tokens}"),
        _ => {}
    }
}

fn load_config(home: &Path) -> Result<Config> {
    let path = home.join("config.toml");
    if !path.exists() {
        return Ok(Config::default());
    }
    Ok(toml::from_str(&std::fs::read_to_string(path)?)?)
}

fn init_home(home: &Path) -> Result<()> {
    std::fs::create_dir_all(home.join("skills/user/code-review"))?;
    write_if_missing(
        &home.join("config.toml"),
        r#"# RAgent configuration
model_limit = 128000
temperature = 0.2

[permissions]
allow = ["read", "read_file", "grep", "search_files", "glob", "list_dir", "git", "think", "todo_add", "todo_update", "todo_list", "memory_search", "memory_list", "skill_list", "skill_view", "session_search", "web_search", "web_extract"]
deny = []
"#,
    )?;
    write_if_missing(
        &home.join("SOUL.md"),
        "You are RAgent, a self-improving Rust agent. Be direct, careful, and verify your work.",
    )?;
    write_if_missing(
        &home.join("skills/user/code-review/SKILL.md"),
        r#"---
name: code-review
description: Structured code review workflow
triggers: [review, 审查, code review, PR]
always_active: false
---
# Code Review

1. Inspect the diff or relevant files first.
2. Prioritize correctness, security, data loss, and missing tests.
3. Report findings with concrete file and line references when possible.
4. Keep summaries brief and secondary to findings.
"#,
    )?;
    write_if_missing(
        &home.join("mcp.toml"),
        r#"# Example MCP configuration
# [servers.example]
# transport = "stdio"
# command = "example-mcp-server"
# args = []
# enabled = true
"#,
    )?;
    println!("initialized {}", home.display());
    Ok(())
}

fn write_if_missing(path: &Path, content: &str) -> Result<()> {
    if path.exists() {
        return Ok(());
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, content)?;
    Ok(())
}

fn parse_confidence(value: &str) -> Confidence {
    match value.to_ascii_lowercase().as_str() {
        "low" => Confidence::Low,
        "high" => Confidence::High,
        _ => Confidence::Medium,
    }
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let head = max_chars * 7 / 10;
    let tail = max_chars - head;
    let head_text = text.chars().take(head).collect::<String>();
    let tail_text = text
        .chars()
        .rev()
        .take(tail)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect::<String>();
    format!("{head_text}\n[truncated]\n{tail_text}")
}
