# RAgent

RAgent is a Rust implementation of the self-improving agent architecture described in `docs/degin.txt`.

It is organized as an 11-crate workspace:

| Crate | Responsibility |
| --- | --- |
| `ragent-core` | Message/content types, `ToolHost`, permissions, context estimation/compaction |
| `ragent-llm` | LLM provider abstraction, OpenAI-compatible adapter, retry and fallback chain |
| `ragent-turn` | Single-turn tool loop, permission handling, parallel safe tool execution, agent loop |
| `ragent-tools` | Built-in tools: read_file/search_files/patch/terminal/process/execute_code/web/git/todo |
| `ragent-mcp` | MCP stdio and HTTP tool discovery/calls using `server__tool` names |
| `ragent-memory` | Memory palace with zones, supersedes chains, stats, retrieval, memory tools |
| `ragent-skills` | `SKILL.md` loader, trigger matching, effectiveness tracking, skill tools |
| `ragent-reflect` | Micro/full reflection candidates, audit log, profile compilation |
| `ragent-store` | Append-only JSONL session persistence and resume support |
| `ragent-cli` | `ragent` command: ask/chat/agent/memory/skills/reflect/profile/tools |
| `ragent-gui` | Stable UI event bridge for Tauri/TUI/web frontends |

## Build

```bash
cargo fmt --all
cargo test --workspace
cargo build --workspace
```

## First Run

```bash
cargo run -p ragent-cli -- init
cargo run -p ragent-cli -- ask "hello"
cargo run -p ragent-cli -- chat
```

Without API credentials, RAgent uses the offline `echo` provider so the CLI, storage, memory, and reflection paths still work.

For an OpenAI-compatible provider:

```bash
export RAGENT_API_KEY="..."
export RAGENT_BASE_URL="https://api.openai.com/v1"
export RAGENT_MODEL="gpt-4o-mini"
cargo run -p ragent-cli -- ask "Use grep to find TODOs"
```

Resilience knobs:

```bash
export RAGENT_RETRIES=2
export RAGENT_REQUEST_TIMEOUT_SECS=120
export RAGENT_FALLBACKS="fallback-model|https://fallback.example/v1|fallback-key"
```

## Commands

```bash
ragent init
ragent ask "explain this repo"
ragent chat
ragent agent "add tests for the parser"
ragent memory save --zone core --tag rust "User prefers concise Rust code"
ragent memory search "Rust code"
ragent skills list
ragent reflect
ragent compile-profile
ragent sessions
ragent tools
```

Productivity tools include:

- `read_file` with line numbers and pagination
- `search_files` for content/name search
- `patch` for targeted edits with compact diffs
- `terminal` and `process` for foreground/background commands
- `execute_code` for short Python data-processing scripts
- `web_search` and `web_extract`
- `session_search` over persisted JSONL sessions
- `skill_manage` for creating/updating procedural skills

Dangerous tools (`terminal`, `bash`, `process`, `execute_code`, `write`, `append`, `edit`, `patch`, `memory_save`, `memory_delete`, `skill_manage`, and MCP tools) require confirmation unless `--yes` is passed or the tool is allowed in `~/.ragent/config.toml`.

## Files Under `~/.ragent`

```text
~/.ragent/
├── SOUL.md
├── config.toml
├── profile.md
├── mcp.toml
├── memory/
│   ├── memories.jsonl
│   └── stats.jsonl
├── reflect/
│   └── reflect.jsonl
├── sessions/
│   └── <session-id>.jsonl
└── skills/
    └── user/<skill>/SKILL.md
```

## MCP Example

```toml
[servers.files]
transport = "stdio"
command = "some-mcp-server"
args = ["--stdio"]
enabled = true

[servers.remote]
transport = "http"
url = "http://127.0.0.1:8765/mcp"
enabled = true
```

Discovered tools are exposed as `files__tool_name` or `remote__tool_name` and are treated as dangerous by default.
