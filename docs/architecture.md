# RAgent Architecture

RAgent follows the crate boundaries from `docs/degin.txt`.

The execution path is:

```text
CLI input
  -> prompt assembly (identity + memory + profile + skills + project context)
  -> ragent-turn::run_turn
  -> ragent-llm provider call
  -> assistant tool calls
  -> permission classification
  -> safe tools via join_all
  -> dangerous tools via approval handler
  -> tool results appended to session
  -> loop until final assistant text
  -> session JSONL persistence
  -> reflection/memory/skill/session stats
```

## Memory Palace

`ragent-memory` stores memories as JSONL records with:

- globally unique `id`
- `zone`: `core`, `work`, `project`, `episode`, or `general`
- `confidence`: `low`, `medium`, `high`
- `tags`
- `pinned`
- `supersedes`
- `deleted` tombstones

`list_active()` computes the transitive supersedes set and hides old memories without deleting history. Retrieval combines keyword overlap, tag overlap, confidence, pinned boost, and effectiveness.

Effectiveness is based on:

- `Loaded`: memory was injected into the prompt
- `Referenced`: assistant output reused a fragment of the memory

The final multiplier is clamped to `0.5..=1.0`.

## Skills

`ragent-skills` reads recursive `SKILL.md` files:

```markdown
---
name: code-review
description: Structured review workflow
triggers: [review, code review]
always_active: false
---
Skill body...
```

Activation combines exact trigger matches with token overlap. Matched/used stats lower the rank of ineffective skills while never making them unreachable.

## Permissions

`ragent-core::classify_tool` uses:

- explicit deny list
- explicit allow list
- dangerous defaults for mutating tools and MCP tools

Safe tool calls are run concurrently. Dangerous calls are confirmed sequentially.

The current dangerous set includes shell/process/code execution, file mutation, memory mutation, skill mutation, and MCP tools. Tool results are passed through `redact_secrets` before being appended back into model context.

## Provider Resilience

`ragent-llm` supports OpenAI-compatible providers with:

- request timeout via `RAGENT_REQUEST_TIMEOUT_SECS`
- retry count via `RAGENT_RETRIES`
- fallback chain via `RAGENT_FALLBACKS`

Fallback entries use:

```text
model|base_url|api_key;model2|base_url2|api_key2
```

If the fallback key is omitted, the primary API key is reused.

## Context Management

The turn engine estimates tokens for system prompt, messages, and tool schemas. Once the configured context threshold is exceeded, older messages are locally compacted into a `[Context Summary]` while recent messages remain intact.

The compaction interface is isolated in `ragent-core`, so replacing local compaction with LLM compaction does not affect tool execution.

## Agent Loop

`ragent-turn::run_agent` adds the PLAN/EXECUTE/VERIFY instructions from the design and loops until one of:

- `[GOAL_COMPLETE]`
- `[GOAL_FAILED]`
- iteration budget exhausted

Progress checks are injected between iterations to keep the model aligned with the goal and todo list.
