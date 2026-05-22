# Usage

## Initialize

```bash
cargo run -p ragent-cli -- init
```

This creates `~/.ragent/config.toml`, `SOUL.md`, an example skill, and an example MCP config.

## Run With No API Key

```bash
cargo run -p ragent-cli -- ask "hello"
```

The offline echo provider is selected automatically when no API key is present.

## Run With an LLM

```bash
export RAGENT_API_KEY="..."
export RAGENT_BASE_URL="https://api.openai.com/v1"
export RAGENT_MODEL="gpt-4o-mini"
cargo run -p ragent-cli -- chat
```

Fallback and retry:

```bash
export RAGENT_RETRIES=2
export RAGENT_REQUEST_TIMEOUT_SECS=120
export RAGENT_FALLBACKS="gpt-4o-mini|https://api.openai.com/v1|$RAGENT_API_KEY;other-model|https://other.example/v1|other-key"
```

## Production Tools Added

```text
read_file       line-numbered, paginated reads
search_files    content/name search
patch           targeted replacement with diff output
terminal        foreground or background shell execution
process         list/poll/log/kill background commands
execute_code    short Python scripts in the workspace
web_search      lightweight web search
web_extract     fetch and clean URL content
session_search  recall prior JSONL sessions
skill_manage    create/update/delete procedural skills
```

## Useful Checks for Course Delivery

```bash
cargo fmt --all -- --check
cargo test --workspace
cargo run -p ragent-cli -- init
cargo run -p ragent-cli -- tools
cargo run -p ragent-cli -- memory save --zone core "User prefers concise answers"
cargo run -p ragent-cli -- memory search concise
cargo run -p ragent-cli -- skills list
cargo run -p ragent-cli -- ask "hello"
```
