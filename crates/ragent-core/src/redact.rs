pub fn redact_secrets(input: &str) -> String {
    let mut out = Vec::new();
    for token in input.split_whitespace() {
        out.push(redact_token(token));
    }
    out.join(" ")
}

fn redact_token(token: &str) -> String {
    let trimmed = token.trim_matches(|ch: char| {
        matches!(
            ch,
            '"' | '\'' | ',' | ';' | ')' | '(' | '[' | ']' | '{' | '}' | '<' | '>'
        )
    });
    if let Some((prefix, value)) = trimmed.split_once('=') {
        if prefix.to_ascii_lowercase().contains("key")
            || prefix.to_ascii_lowercase().contains("token")
            || prefix.to_ascii_lowercase().contains("secret")
        {
            let redacted = redact_token(value);
            if redacted.contains("[REDACTED]") {
                return token.replace(value, "[REDACTED]");
            }
        }
    }
    let lower = trimmed.to_ascii_lowercase();
    let looks_secret = lower.starts_with("sk-")
        || lower.starts_with("xox")
        || lower.starts_with("ghp_")
        || lower.starts_with("github_pat_")
        || lower.starts_with("pat_")
        || (trimmed.len() >= 32
            && trimmed.chars().any(|ch| ch.is_ascii_digit())
            && trimmed.chars().any(|ch| ch.is_ascii_uppercase())
            && trimmed.chars().any(|ch| ch.is_ascii_lowercase()));
    if looks_secret {
        token.replace(trimmed, "[REDACTED]")
    } else {
        token.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redacts_openai_style_keys() {
        let text = "key=sk-abcdefghijklmnopqrstuvwxyz123456";
        assert!(redact_secrets(text).contains("[REDACTED]"));
    }
}
