use anyhow::Result;
use async_trait::async_trait;
use futures::future::join_all;
use ragent_core::{
    ContentBlock, DEFAULT_HEADROOM, Message, PermissionConfig, Role, Session, ToolCall,
    ToolCallOutcome, ToolHost, ToolRisk, TurnEvent, classify_tool, local_compact_session,
    redact_secrets, should_compact,
};
use ragent_llm::{ChatRequest, LlmProvider};
use std::collections::BTreeMap;

pub const AGENT_SYSTEM_SUFFIX: &str = r#"
PHASE 1 - PLAN (first turn):
- Use `think` to analyze the goal.
- Use `todo_add` to create a step-by-step plan.
- Do not write files in this phase unless the user explicitly asked for a one-shot edit.

PHASE 2 - EXECUTE:
- Work through the todo list one step at a time.
- Use `todo_update` to mark progress.
- Prefer read/search tools before mutating files.

PHASE 3 - VERIFY:
- Test, inspect, or explain the verification before declaring completion.
- End with [GOAL_COMPLETE] when the goal is done, or [GOAL_FAILED] with a concrete reason.
"#;

#[derive(Clone, Debug)]
pub struct TurnOptions {
    pub max_tool_rounds: usize,
    pub model_limit: usize,
    pub headroom: f64,
    pub temperature: f32,
    pub max_tokens: Option<usize>,
    pub compact_keep_recent: usize,
    pub permissions: PermissionConfig,
}

impl Default for TurnOptions {
    fn default() -> Self {
        Self {
            max_tool_rounds: 12,
            model_limit: 128_000,
            headroom: DEFAULT_HEADROOM,
            temperature: 0.2,
            max_tokens: None,
            compact_keep_recent: 12,
            permissions: PermissionConfig::default(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct TurnResult {
    pub assistant_text: String,
    pub tool_rounds: usize,
    pub finish_reason: Option<String>,
}

#[derive(Clone, Debug)]
pub struct Approval {
    pub allow: bool,
    pub remember: bool,
    pub reason: Option<String>,
}

impl Approval {
    pub fn allow_once() -> Self {
        Self {
            allow: true,
            remember: false,
            reason: None,
        }
    }

    pub fn allow_always() -> Self {
        Self {
            allow: true,
            remember: true,
            reason: None,
        }
    }

    pub fn deny(reason: impl Into<String>) -> Self {
        Self {
            allow: false,
            remember: false,
            reason: Some(reason.into()),
        }
    }
}

#[async_trait]
pub trait ApprovalHandler: Send + Sync {
    async fn approve(&self, call: &ToolCall) -> Approval;
}

pub struct AutoApprove;

#[async_trait]
impl ApprovalHandler for AutoApprove {
    async fn approve(&self, _call: &ToolCall) -> Approval {
        Approval::allow_once()
    }
}

pub struct AutoDeny;

#[async_trait]
impl ApprovalHandler for AutoDeny {
    async fn approve(&self, call: &ToolCall) -> Approval {
        Approval::deny(format!("tool '{}' requires confirmation", call.name))
    }
}

pub async fn run_turn<P, H, A, F>(
    provider: &P,
    host: &H,
    session: &mut Session,
    system: &str,
    mut options: TurnOptions,
    approver: &A,
    on_event: F,
) -> Result<TurnResult>
where
    P: LlmProvider + ?Sized,
    H: ToolHost + ?Sized,
    A: ApprovalHandler + ?Sized,
    F: Fn(TurnEvent) + Send + Sync,
{
    let tools = host.definitions();
    let tools_json_approx = serde_json::to_string(&tools)
        .map(|s| s.len() / 4)
        .unwrap_or(0);
    let decision = should_compact(
        system,
        session,
        tools_json_approx,
        options.model_limit,
        options.headroom,
    );
    if decision.should_compact {
        let (before_tokens, after_tokens) =
            local_compact_session(session, options.compact_keep_recent);
        on_event(TurnEvent::Compact {
            before_tokens,
            after_tokens,
        });
    }

    let mut last_text = String::new();
    let mut finish_reason = None;
    for round in 0..options.max_tool_rounds {
        on_event(TurnEvent::LlmStart);
        let response = provider
            .chat(ChatRequest {
                system: system.to_string(),
                messages: session.messages.clone(),
                tools: tools.clone(),
                model_limit: options.model_limit,
                temperature: options.temperature,
                max_tokens: options.max_tokens,
            })
            .await?;
        finish_reason = response.finish_reason.clone();
        last_text = response.message.text_content();
        on_event(TurnEvent::LlmMessage {
            message: response.message.clone(),
        });
        let tool_calls = response.message.tool_calls();
        session.push(response.message);

        if tool_calls.is_empty() {
            return Ok(TurnResult {
                assistant_text: last_text,
                tool_rounds: round,
                finish_reason,
            });
        }

        let outcomes = execute_tool_calls(
            host,
            tool_calls,
            &mut options.permissions,
            approver,
            &on_event,
        )
        .await;

        for (_idx, call, outcome) in outcomes {
            session.push(Message::tool_result(
                call.id.clone(),
                outcome.content,
                outcome.is_error,
            ));
        }
    }

    Ok(TurnResult {
        assistant_text: if last_text.is_empty() {
            format!(
                "Stopped after {} tool rounds without a final assistant message.",
                options.max_tool_rounds
            )
        } else {
            last_text
        },
        tool_rounds: options.max_tool_rounds,
        finish_reason,
    })
}

async fn execute_tool_calls<H, A, F>(
    host: &H,
    tool_calls: Vec<ToolCall>,
    permissions: &mut PermissionConfig,
    approver: &A,
    on_event: &F,
) -> Vec<(usize, ToolCall, ToolCallOutcome)>
where
    H: ToolHost + ?Sized,
    A: ApprovalHandler + ?Sized,
    F: Fn(TurnEvent) + Send + Sync,
{
    let mut safe = Vec::new();
    let mut confirm = Vec::new();
    let mut done = Vec::new();

    for (idx, call) in tool_calls.into_iter().enumerate() {
        match classify_tool(&call.name, permissions) {
            ToolRisk::Denied => {
                let outcome = ToolCallOutcome::error(format!(
                    "permission denied by config for tool '{}'",
                    call.name
                ));
                on_event(TurnEvent::PermissionDenied {
                    id: call.id.clone(),
                    name: call.name.clone(),
                    reason: outcome.content.clone(),
                });
                done.push((idx, call, outcome));
            }
            ToolRisk::Safe => safe.push((idx, call)),
            ToolRisk::Dangerous => confirm.push((idx, call)),
        }
    }

    let safe_futs = safe.into_iter().map(|(idx, call)| async move {
        let outcome = execute_one(host, &call, on_event).await;
        (idx, call, outcome)
    });
    done.extend(join_all(safe_futs).await);

    for (idx, call) in confirm {
        on_event(TurnEvent::PermissionRequired {
            id: call.id.clone(),
            name: call.name.clone(),
        });
        let approval = approver.approve(&call).await;
        if approval.allow {
            if approval.remember {
                permissions.allow.insert(call.name.to_ascii_lowercase());
            }
            let outcome = execute_one(host, &call, on_event).await;
            done.push((idx, call, outcome));
        } else {
            let reason = approval
                .reason
                .unwrap_or_else(|| "user denied permission".to_string());
            on_event(TurnEvent::PermissionDenied {
                id: call.id.clone(),
                name: call.name.clone(),
                reason: reason.clone(),
            });
            done.push((idx, call, ToolCallOutcome::error(reason)));
        }
    }

    done.sort_by_key(|(idx, _, _)| *idx);
    done
}

async fn execute_one<H, F>(host: &H, call: &ToolCall, on_event: &F) -> ToolCallOutcome
where
    H: ToolHost + ?Sized,
    F: Fn(TurnEvent) + Send + Sync,
{
    on_event(TurnEvent::ToolUseStart {
        id: call.id.clone(),
        name: call.name.clone(),
    });
    let outcome = match host.call(&call.name, call.input.clone()).await {
        Ok(outcome) => outcome,
        Err(err) => ToolCallOutcome::error(format!("tool call failed: {err}")),
    };
    let outcome = ToolCallOutcome {
        content: redact_secrets(&outcome.content),
        is_error: outcome.is_error,
    };
    on_event(TurnEvent::ToolUseResult {
        id: call.id.clone(),
        name: call.name.clone(),
        outcome: outcome.clone(),
    });
    outcome
}

#[derive(Clone, Debug)]
pub struct AgentOptions {
    pub max_iterations: usize,
    pub turn: TurnOptions,
}

impl Default for AgentOptions {
    fn default() -> Self {
        Self {
            max_iterations: 20,
            turn: TurnOptions::default(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct AgentResult {
    pub status: AgentStatus,
    pub iterations: usize,
    pub final_text: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AgentStatus {
    Complete,
    Failed,
    BudgetExhausted,
}

pub async fn run_agent<P, H, A, F>(
    provider: &P,
    host: &H,
    session: &mut Session,
    base_system: &str,
    goal: &str,
    options: AgentOptions,
    approver: &A,
    on_event: F,
) -> Result<AgentResult>
where
    P: LlmProvider + ?Sized,
    H: ToolHost + ?Sized,
    A: ApprovalHandler + ?Sized,
    F: Fn(TurnEvent) + Send + Sync,
{
    let system = format!("{base_system}\n{AGENT_SYSTEM_SUFFIX}");
    session.push(Message::text(
        Role::User,
        format!("Goal:\n{goal}\n\nStart with PLAN, then EXECUTE and VERIFY."),
    ));
    let mut final_text = String::new();

    for iteration in 0..options.max_iterations {
        let result = run_turn(
            provider,
            host,
            session,
            &system,
            options.turn.clone(),
            approver,
            &on_event,
        )
        .await?;
        final_text = result.assistant_text;
        if final_text.contains("[GOAL_COMPLETE]") {
            return Ok(AgentResult {
                status: AgentStatus::Complete,
                iterations: iteration + 1,
                final_text,
            });
        }
        if final_text.contains("[GOAL_FAILED]") {
            return Ok(AgentResult {
                status: AgentStatus::Failed,
                iterations: iteration + 1,
                final_text,
            });
        }
        session.push(Message::text(
            Role::User,
            format!(
                "[Agent Progress Check]\nGoal: {goal}\nIterations completed: {}/{}\nReview your todo list with `todo_list`. If all tasks are done and verified, respond with [GOAL_COMPLETE]. If blocked, respond with [GOAL_FAILED].",
                iteration + 1,
                options.max_iterations
            ),
        ));
    }

    Ok(AgentResult {
        status: AgentStatus::BudgetExhausted,
        iterations: options.max_iterations,
        final_text,
    })
}

pub fn tool_use_message(id: &str, name: &str, input: serde_json::Value) -> Message {
    Message::new(
        Role::Assistant,
        vec![ContentBlock::ToolUse {
            id: id.to_string(),
            name: name.to_string(),
            input,
        }],
    )
}

pub fn summarize_tool_results(session: &Session) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for message in &session.messages {
        for block in &message.content {
            if let ContentBlock::ToolResult {
                tool_use_id,
                content,
                ..
            } = block
            {
                out.insert(tool_use_id.clone(), content.clone());
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use ragent_core::{ToolDefinition, ToolHost};
    use ragent_llm::ChatResponse;
    use serde_json::{Value, json};
    use std::sync::Mutex;

    struct ScriptedProvider {
        calls: Mutex<usize>,
    }

    #[async_trait]
    impl LlmProvider for ScriptedProvider {
        fn name(&self) -> &str {
            "scripted"
        }

        async fn chat(&self, _request: ChatRequest) -> Result<ChatResponse> {
            let mut calls = self.calls.lock().unwrap();
            *calls += 1;
            if *calls == 1 {
                Ok(ChatResponse {
                    message: tool_use_message("1", "echo_tool", json!({"x": 1})),
                    finish_reason: Some("tool_calls".to_string()),
                    raw: None,
                })
            } else {
                Ok(ChatResponse {
                    message: Message::text(Role::Assistant, "done"),
                    finish_reason: Some("stop".to_string()),
                    raw: None,
                })
            }
        }
    }

    struct EchoTool;

    #[async_trait]
    impl ToolHost for EchoTool {
        fn definitions(&self) -> Vec<ToolDefinition> {
            vec![ToolDefinition::new(
                "echo_tool",
                "echo",
                json!({"type":"object"}),
            )]
        }

        fn handles(&self, name: &str) -> bool {
            name == "echo_tool"
        }

        async fn call(&self, _name: &str, input: Value) -> Result<ToolCallOutcome> {
            Ok(ToolCallOutcome::ok(input.to_string()))
        }
    }

    #[tokio::test]
    async fn runs_tool_loop_until_final_text() {
        let provider = ScriptedProvider {
            calls: Mutex::new(0),
        };
        let mut session = Session::default();
        session.push(Message::text(Role::User, "hi"));
        let result = run_turn(
            &provider,
            &EchoTool,
            &mut session,
            "",
            TurnOptions::default(),
            &AutoApprove,
            |_| {},
        )
        .await
        .unwrap();
        assert_eq!(result.assistant_text, "done");
        assert_eq!(
            summarize_tool_results(&session).get("1").unwrap(),
            "{\"x\":1}"
        );
    }
}
