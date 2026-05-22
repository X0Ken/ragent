use anyhow::{Context, Result, anyhow};
use async_trait::async_trait;
use ragent_core::{ToolCallOutcome, ToolDefinition, ToolHost};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{collections::BTreeMap, path::Path, process::Stdio, time::Duration};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::Command,
    time::timeout,
};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct McpConfig {
    #[serde(default)]
    pub servers: BTreeMap<String, McpServerConfig>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "transport", rename_all = "lowercase")]
pub enum McpServerConfig {
    Stdio {
        command: String,
        #[serde(default)]
        args: Vec<String>,
        #[serde(default = "default_enabled")]
        enabled: bool,
    },
    Http {
        url: String,
        #[serde(default = "default_enabled")]
        enabled: bool,
    },
}

fn default_enabled() -> bool {
    true
}

#[derive(Clone, Debug)]
struct McpRuntimeServer {
    config: McpServerConfig,
}

#[derive(Clone, Debug)]
pub struct McpToolHost {
    servers: BTreeMap<String, McpRuntimeServer>,
    definitions: Vec<ToolDefinition>,
}

impl McpToolHost {
    pub fn empty() -> Self {
        Self {
            servers: BTreeMap::new(),
            definitions: Vec::new(),
        }
    }

    pub async fn from_config(config: McpConfig) -> Result<Self> {
        let mut host = Self::empty();
        for (name, server_config) in config.servers {
            if !server_config.enabled() {
                continue;
            }
            let tools = discover_tools(&server_config)
                .await
                .with_context(|| format!("failed to discover MCP server '{name}'"))?;
            for tool in tools {
                let tool_name = tool
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown")
                    .to_string();
                let description = tool
                    .get("description")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let schema = tool
                    .get("inputSchema")
                    .cloned()
                    .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
                host.definitions.push(ToolDefinition::new(
                    format!("{name}__{tool_name}"),
                    format!("MCP tool from server '{name}': {description}"),
                    schema,
                ));
            }
            host.servers.insert(
                name,
                McpRuntimeServer {
                    config: server_config,
                },
            );
        }
        Ok(host)
    }

    pub async fn from_file(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::empty());
        }
        let text = tokio::fs::read_to_string(path).await?;
        let config: McpConfig = toml::from_str(&text)?;
        Self::from_config(config).await
    }
}

impl McpServerConfig {
    fn enabled(&self) -> bool {
        match self {
            McpServerConfig::Stdio { enabled, .. } | McpServerConfig::Http { enabled, .. } => {
                *enabled
            }
        }
    }
}

#[async_trait]
impl ToolHost for McpToolHost {
    fn definitions(&self) -> Vec<ToolDefinition> {
        self.definitions.clone()
    }

    fn handles(&self, name: &str) -> bool {
        name.contains("__")
            && name
                .split_once("__")
                .map(|(server, _)| self.servers.contains_key(server))
                .unwrap_or(false)
    }

    async fn call(&self, name: &str, input: Value) -> Result<ToolCallOutcome> {
        let Some((server_name, tool_name)) = name.split_once("__") else {
            return Ok(ToolCallOutcome::error(format!(
                "invalid MCP tool name: {name}"
            )));
        };
        let Some(server) = self.servers.get(server_name) else {
            return Ok(ToolCallOutcome::error(format!(
                "unknown MCP server: {server_name}"
            )));
        };
        let result = call_tool(&server.config, tool_name, input).await?;
        Ok(ToolCallOutcome {
            content: render_mcp_result(&result),
            is_error: result
                .get("isError")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        })
    }
}

async fn discover_tools(config: &McpServerConfig) -> Result<Vec<Value>> {
    let value = match config {
        McpServerConfig::Stdio { .. } => {
            let mut session = StdioMcpSession::start(config).await?;
            session.initialize().await?;
            session.request("tools/list", json!({})).await?
        }
        McpServerConfig::Http { .. } => {
            let client = HttpMcpClient::new(config)?;
            client.initialize().await?;
            client.request("tools/list", json!({})).await?
        }
    };
    Ok(value
        .get("tools")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default())
}

async fn call_tool(config: &McpServerConfig, tool_name: &str, input: Value) -> Result<Value> {
    let params = json!({
        "name": tool_name,
        "arguments": input,
    });
    match config {
        McpServerConfig::Stdio { .. } => {
            let mut session = StdioMcpSession::start(config).await?;
            session.initialize().await?;
            session.request("tools/call", params).await
        }
        McpServerConfig::Http { .. } => {
            let client = HttpMcpClient::new(config)?;
            client.initialize().await?;
            client.request("tools/call", params).await
        }
    }
}

struct StdioMcpSession {
    child: tokio::process::Child,
    stdin: tokio::process::ChildStdin,
    stdout: BufReader<tokio::process::ChildStdout>,
    next_id: u64,
}

impl StdioMcpSession {
    async fn start(config: &McpServerConfig) -> Result<Self> {
        let McpServerConfig::Stdio { command, args, .. } = config else {
            return Err(anyhow!("not a stdio server"));
        };
        let mut child = Command::new(command)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .with_context(|| format!("failed to spawn MCP server '{command}'"))?;
        let stdin = child.stdin.take().ok_or_else(|| anyhow!("missing stdin"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| anyhow!("missing stdout"))?;
        Ok(Self {
            child,
            stdin,
            stdout: BufReader::new(stdout),
            next_id: 1,
        })
    }

    async fn initialize(&mut self) -> Result<()> {
        self.request(
            "initialize",
            json!({
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "ragent", "version": env!("CARGO_PKG_VERSION")}
            }),
        )
        .await?;
        self.notify("notifications/initialized", json!({})).await
    }

    async fn request(&mut self, method: &str, params: Value) -> Result<Value> {
        let id = self.next_id;
        self.next_id += 1;
        let message = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        self.write_message(&message).await?;
        loop {
            let response = self.read_message().await?;
            if response.get("id").and_then(Value::as_u64) != Some(id) {
                continue;
            }
            if let Some(error) = response.get("error") {
                return Err(anyhow!("MCP error: {error}"));
            }
            return Ok(response.get("result").cloned().unwrap_or(Value::Null));
        }
    }

    async fn notify(&mut self, method: &str, params: Value) -> Result<()> {
        let message = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        });
        self.write_message(&message).await
    }

    async fn write_message(&mut self, value: &Value) -> Result<()> {
        let mut line = serde_json::to_vec(value)?;
        line.push(b'\n');
        self.stdin.write_all(&line).await?;
        self.stdin.flush().await?;
        Ok(())
    }

    async fn read_message(&mut self) -> Result<Value> {
        let mut line = String::new();
        timeout(Duration::from_secs(20), self.stdout.read_line(&mut line))
            .await
            .map_err(|_| anyhow!("timed out waiting for MCP response"))??;
        if line.trim().is_empty() {
            return Err(anyhow!("MCP server closed stdout"));
        }
        Ok(serde_json::from_str(line.trim())?)
    }
}

impl Drop for StdioMcpSession {
    fn drop(&mut self) {
        let _ = self.child.start_kill();
    }
}

struct HttpMcpClient {
    client: reqwest::Client,
    url: String,
}

impl HttpMcpClient {
    fn new(config: &McpServerConfig) -> Result<Self> {
        let McpServerConfig::Http { url, .. } = config else {
            return Err(anyhow!("not an HTTP server"));
        };
        Ok(Self {
            client: reqwest::Client::new(),
            url: url.clone(),
        })
    }

    async fn initialize(&self) -> Result<()> {
        self.request(
            "initialize",
            json!({
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "ragent", "version": env!("CARGO_PKG_VERSION")}
            }),
        )
        .await?;
        Ok(())
    }

    async fn request(&self, method: &str, params: Value) -> Result<Value> {
        let body = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params,
        });
        let response: Value = self
            .client
            .post(&self.url)
            .header("accept", "application/json, text/event-stream")
            .json(&body)
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        if let Some(error) = response.get("error") {
            return Err(anyhow!("MCP HTTP error: {error}"));
        }
        Ok(response.get("result").cloned().unwrap_or(Value::Null))
    }
}

fn render_mcp_result(value: &Value) -> String {
    if let Some(content) = value.get("content").and_then(Value::as_array) {
        let mut parts = Vec::new();
        for block in content {
            if let Some(text) = block.get("text").and_then(Value::as_str) {
                parts.push(text.to_string());
            } else {
                parts.push(block.to_string());
            }
        }
        return parts.join("\n");
    }
    value.to_string()
}
