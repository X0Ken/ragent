use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PermissionConfig {
    #[serde(default)]
    pub allow: BTreeSet<String>,
    #[serde(default)]
    pub deny: BTreeSet<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToolRisk {
    Safe,
    Dangerous,
    Denied,
}

pub fn normalize_tool_name(name: &str) -> String {
    name.trim().to_ascii_lowercase()
}

pub fn is_dangerous_tool(name: &str) -> bool {
    let normalized = normalize_tool_name(name);
    matches!(
        normalized.as_str(),
        "bash"
            | "terminal"
            | "process"
            | "execute_code"
            | "write"
            | "append"
            | "edit"
            | "patch"
            | "memory_save"
            | "memory_delete"
            | "skill_manage"
    ) || normalized.contains("__")
}

pub fn classify_tool(name: &str, config: &PermissionConfig) -> ToolRisk {
    let normalized = normalize_tool_name(name);
    if config.deny.contains(&normalized) {
        return ToolRisk::Denied;
    }
    if config.allow.contains(&normalized) {
        return ToolRisk::Safe;
    }
    if is_dangerous_tool(&normalized) {
        ToolRisk::Dangerous
    } else {
        ToolRisk::Safe
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marks_mutating_tools_as_dangerous() {
        assert_eq!(
            classify_tool("bash", &PermissionConfig::default()),
            ToolRisk::Dangerous
        );
        assert_eq!(
            classify_tool("grep", &PermissionConfig::default()),
            ToolRisk::Safe
        );
        assert_eq!(
            classify_tool("github__create_issue", &PermissionConfig::default()),
            ToolRisk::Dangerous
        );
    }
}
