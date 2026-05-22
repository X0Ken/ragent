use crate::{ContentBlock, Message, Role, Session};

pub const DEFAULT_HEADROOM: f64 = 0.18;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompactDecision {
    pub should_compact: bool,
    pub estimated_tokens: usize,
    pub threshold_tokens: usize,
}

pub fn estimate_text_tokens(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    let cjk_chars = text
        .chars()
        .filter(|ch| matches!(*ch as u32, 0x4E00..=0x9FFF | 0x3400..=0x4DBF))
        .count();
    let asciiish = text.len().saturating_sub(cjk_chars * 3);
    let whitespace_tokens = text.split_whitespace().count();
    let latin_estimate = asciiish / 4;
    cjk_chars + whitespace_tokens.max(latin_estimate)
}

pub fn estimate_message_tokens(message: &Message) -> usize {
    let role_cost = 4;
    role_cost
        + message
            .content
            .iter()
            .map(|block| match block {
                ContentBlock::Text { text } => estimate_text_tokens(text),
                ContentBlock::ToolUse { name, input, .. } => {
                    estimate_text_tokens(name) + estimate_text_tokens(&input.to_string()) + 12
                }
                ContentBlock::ToolResult { content, .. } => estimate_text_tokens(content) + 8,
            })
            .sum::<usize>()
}

pub fn estimate_session_tokens(system: &str, session: &Session, tools_json_approx: usize) -> usize {
    estimate_text_tokens(system)
        + tools_json_approx
        + session
            .messages
            .iter()
            .map(estimate_message_tokens)
            .sum::<usize>()
}

pub fn should_compact(
    system: &str,
    session: &Session,
    tools_json_approx: usize,
    model_limit: usize,
    headroom: f64,
) -> CompactDecision {
    let estimated_tokens = estimate_session_tokens(system, session, tools_json_approx);
    let threshold_tokens = (model_limit as f64 * (1.0 - headroom.clamp(0.0, 0.8))) as usize;
    CompactDecision {
        should_compact: session.messages.len() > 8 && estimated_tokens > threshold_tokens,
        estimated_tokens,
        threshold_tokens,
    }
}

pub fn local_compact_session(session: &mut Session, keep_recent_messages: usize) -> (usize, usize) {
    if session.messages.len() <= keep_recent_messages + 1 {
        let tokens = session.messages.iter().map(estimate_message_tokens).sum();
        return (tokens, tokens);
    }

    let before = session.messages.iter().map(estimate_message_tokens).sum();
    let split_at = session.messages.len().saturating_sub(keep_recent_messages);
    let old = session.messages[..split_at].to_vec();
    let recent = session.messages[split_at..].to_vec();
    let mut summary = String::from("[Context Summary]\n");

    for message in old.iter().filter(|m| !matches!(m.role, Role::Tool)) {
        let label = match message.role {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        };
        let body = message.text_content();
        if body.trim().is_empty() {
            continue;
        }
        let trimmed = body.chars().take(700).collect::<String>();
        summary.push_str("- ");
        summary.push_str(label);
        summary.push_str(": ");
        summary.push_str(trimmed.trim());
        if body.chars().count() > 700 {
            summary.push_str("...");
        }
        summary.push('\n');
    }

    let mut compacted = vec![Message::text(Role::User, summary)];
    compacted.extend(recent);
    session.messages = compacted;
    let after = session.messages.iter().map(estimate_message_tokens).sum();
    (before, after)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_keeps_recent_messages() {
        let mut session = Session::default();
        for idx in 0..12 {
            session.push(Message::text(Role::User, format!("message {idx}")));
        }
        let (_before, _after) = local_compact_session(&mut session, 4);
        assert_eq!(session.messages.len(), 5);
        assert!(
            session.messages[0]
                .text_content()
                .contains("[Context Summary]")
        );
        assert!(
            session
                .messages
                .last()
                .unwrap()
                .text_content()
                .contains("message 11")
        );
    }
}
