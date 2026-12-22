//! 一条逻辑消息，只描述来源、内容和身份。模型请求、流式分片和用量在其他层。
pub use crate::traits::Message;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::HashSet;
use uuid::Uuid;

macro_rules! message_id {
    ($name:ident) => {
        #[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $name(String);

        impl $name {
            pub fn new(id: impl Into<String>) -> Self {
                Self(id.into())
            }
            pub fn generate() -> Self {
                Self::new(Uuid::new_v4().to_string())
            }
            pub fn as_str(&self) -> &str {
                &self.0
            }
        }
        impl std::fmt::Display for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                self.0.fmt(f)
            }
        }
    };
}
message_id!(MessageId);
message_id!(ToolCallId);
message_id!(ResourceId);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    System,
    Developer,
    User,
    Assistant,
    Tool,
}

/// 由接入端根据已认证的生产者赋值。外部 JSON 不能直接作为受信消息导入。
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MessageSource {
    User,
    Model,
    Harness,
    Tool,
    Memory,
    Knowledge,
    Worker { harness: String, worker_id: String },
    External,
}

/// 信息的语义独立于模型角色及最终文本标记。
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MessageKind {
    SystemPrompt,
    DeveloperInstruction,
    SystemReminder,
    UserInput,
    AssistantOutput,
    ToolResult,
    MemoryRecall,
    KnowledgeRecall,
    Summary,
    FocusArguments,
    FocusReturn,
    WorkerNotification,
    ArtifactReference,
    ExternalEvent,
    Plan,
    CommandExecution,
    FileChange,
    ToolExecution,
    Custom(String),
}

impl MessageKind {
    pub(crate) fn default_role(&self) -> Role {
        match self {
            Self::SystemPrompt => Role::System,
            Self::DeveloperInstruction | Self::SystemReminder | Self::FocusArguments => {
                Role::Developer
            }
            Self::AssistantOutput => Role::Assistant,
            Self::ToolResult => Role::Tool,
            _ => Role::User,
        }
    }
}

/// 标明原生字段的协议边界，避免在切换接口时误用签名、原生 ID 等数据。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Protocol {
    ChatCompletions,
    Responses,
    Messages,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct NativeCallId {
    pub protocol: Protocol,
    pub id: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ToolCall {
    /// Forest 内部的关联键。不同 Worker 上相同的厂商 ID 不能串到一起。
    pub id: ToolCallId,
    pub name: String,
    pub arguments: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native: Option<NativeCallId>,
}

impl ToolCall {
    pub fn new(name: impl Into<String>, arguments: Value) -> Self {
        Self {
            id: ToolCallId::generate(),
            name: name.into(),
            arguments,
            native: None,
        }
    }

    pub fn from_wire(protocol: Protocol, id: &str, name: &str, arguments: Value) -> Self {
        Self {
            native: Some(NativeCallId {
                protocol,
                id: id.into(),
            }),
            ..Self::new(name, arguments)
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ToolResult {
    pub call_id: ToolCallId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub content: String,
    #[serde(default)]
    pub is_error: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum ResourceRef {
    /// Forest 的持久化引用。请求组装时将它解析为供应商支持的临时引用。
    Resource(ResourceId),
    Url(String),
    Base64 {
        media_type: String,
        data: String,
    },
    FileId(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
pub enum Part {
    Text(String),
    Image(ResourceRef),
    Audio(ResourceRef),
    File(ResourceRef),
    ToolCall(ToolCall),
    ToolResult(ToolResult),
    Refusal(String),
    /// 仅限原协议回放，不能作为普通文本注入另一个模型。
    Native {
        protocol: Protocol,
        value: Value,
    },
}

impl Part {
    pub fn as_tool_call(&self) -> Option<&ToolCall> {
        match self {
            Self::ToolCall(call) => Some(call),
            _ => None,
        }
    }
}

/// Forest 的默认 [`Message`] 实现。可直接序列化，保留内容顺序和原生协议元数据。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StandardMessage {
    pub id: MessageId,
    pub source: MessageSource,
    pub kind: MessageKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<Role>,
    pub parts: Vec<Part>,
    pub created_at: DateTime<Utc>,
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub metadata: Map<String, Value>,
}

impl Message for StandardMessage {
    fn id(&self) -> &MessageId {
        &self.id
    }
    fn source(&self) -> &MessageSource {
        &self.source
    }
    fn kind(&self) -> &MessageKind {
        &self.kind
    }
    fn role(&self) -> Option<Role> {
        self.role
    }
    fn parts(&self) -> &[Part] {
        &self.parts
    }
    fn created_at(&self) -> DateTime<Utc> {
        self.created_at
    }
    fn metadata(&self) -> &Map<String, Value> {
        &self.metadata
    }
}

impl StandardMessage {
    pub fn new(role: Role, parts: Vec<Part>) -> Self {
        let (source, kind) = match role {
            Role::System => (MessageSource::Harness, MessageKind::SystemPrompt),
            Role::Developer => (MessageSource::Harness, MessageKind::DeveloperInstruction),
            Role::User => (MessageSource::User, MessageKind::UserInput),
            Role::Assistant => (MessageSource::Model, MessageKind::AssistantOutput),
            Role::Tool => (MessageSource::Tool, MessageKind::ToolResult),
        };
        Self {
            role: Some(role),
            ..Self::context(source, kind, parts)
        }
    }

    pub fn context(source: MessageSource, kind: MessageKind, parts: Vec<Part>) -> Self {
        Self {
            id: MessageId::generate(),
            source,
            kind,
            role: None,
            parts,
            created_at: Utc::now(),
            metadata: Map::new(),
        }
    }

    /// 以预先获取的 URL、Base64 或文件 ID 生成请求副本。原消息不保存临时凭证。
    pub fn resolve_resources<E>(
        &self,
        mut resolve: impl FnMut(&ResourceId) -> Result<ResourceRef, E>,
    ) -> Result<Self, E> {
        let mut copy = self.clone();
        for part in &mut copy.parts {
            if let Part::Image(resource) | Part::Audio(resource) | Part::File(resource) = part
                && let ResourceRef::Resource(id) = resource
            {
                *resource = resolve(id)?;
            }
        }
        Ok(copy)
    }

    /// 从其他 Harness 的只读视图入库，保留同一条消息的身份和时间。
    pub fn from_view(view: &dyn Message) -> Self {
        Self {
            id: view.id().clone(),
            source: view.source().clone(),
            kind: view.kind().clone(),
            role: view.role(),
            parts: view.parts().to_vec(),
            created_at: view.created_at(),
            metadata: view.metadata().clone(),
        }
    }

    pub fn text(role: Role, content: impl Into<String>) -> Self {
        Self::new(role, vec![Part::Text(content.into())])
    }
    pub fn system(c: impl Into<String>) -> Self {
        Self::text(Role::System, c)
    }
    pub fn developer(c: impl Into<String>) -> Self {
        Self::text(Role::Developer, c)
    }
    pub fn user(c: impl Into<String>) -> Self {
        Self::text(Role::User, c)
    }
    pub fn assistant(c: impl Into<String>) -> Self {
        Self::text(Role::Assistant, c)
    }
    pub fn refusal(c: impl Into<String>) -> Self {
        Self::new(Role::Assistant, vec![Part::Refusal(c.into())])
    }
    pub fn assistant_tool_calls(calls: Vec<ToolCall>) -> Self {
        Self::new(
            Role::Assistant,
            calls.into_iter().map(Part::ToolCall).collect(),
        )
    }
    pub fn tool_result(
        id: ToolCallId,
        name: impl Into<String>,
        content: impl Into<String>,
    ) -> Self {
        Self::tool_reply(id, name.into(), content.into(), false)
    }
    pub fn tool_error(id: ToolCallId, name: impl Into<String>, content: impl Into<String>) -> Self {
        Self::tool_reply(id, name.into(), content.into(), true)
    }
    fn tool_reply(call_id: ToolCallId, name: String, content: String, is_error: bool) -> Self {
        Self::new(
            Role::Tool,
            vec![Part::ToolResult(ToolResult {
                call_id,
                name: Some(name),
                content,
                is_error,
            })],
        )
    }
    pub fn text_content(&self) -> String {
        Message::text_content(self)
    }
    pub fn tool_calls(&self) -> impl Iterator<Item = &ToolCall> {
        self.parts.iter().filter_map(Part::as_tool_call)
    }
    pub fn tool_output(&self) -> Option<&ToolResult> {
        Message::tool_output(self)
    }
    /// 校验单条消息。跨消息的调用/结果配对由请求适配器校验。
    pub fn validate(&self) -> Result<(), String> {
        validate_message(self)
    }
}

/// 所有消息实现共用的结构校验，外部类型无需复制为 Forest 的 StandardMessage。
pub(crate) fn validate_message(message: &(impl Message + ?Sized)) -> Result<(), String> {
    let role = message
        .role()
        .unwrap_or_else(|| message.kind().default_role());
    validate_role(message, role)?;
    validate_parts(message.id(), role, message.parts())
}

/// 渲染前后必须分别检查，防止自定义渲染器将外部数据提升为指令。
pub(crate) fn validate_role(message: &(impl Message + ?Sized), role: Role) -> Result<(), String> {
    use MessageSource as S;
    let permitted = match role {
        Role::System | Role::Developer => matches!(message.source(), S::Harness),
        Role::Assistant => matches!(message.source(), S::Model | S::Worker { .. }),
        Role::Tool => matches!(message.source(), S::Tool),
        Role::User => true,
    };
    if !permitted {
        return Err(format!("source {:?} cannot use {role:?}", message.source()));
    }
    let compatible = match message.kind() {
        MessageKind::SystemPrompt
        | MessageKind::DeveloperInstruction
        | MessageKind::FocusArguments => matches!(role, Role::System | Role::Developer),
        MessageKind::SystemReminder => matches!(role, Role::System | Role::Developer | Role::User),
        MessageKind::Custom(name) => !name.trim().is_empty() && role != Role::Tool,
        kind => role == kind.default_role(),
    };
    if !compatible {
        return Err(format!(
            "incompatible kind {:?} and role {role:?}",
            message.kind()
        ));
    }
    Ok(())
}

pub(crate) fn validate_parts(id: &MessageId, role: Role, parts: &[Part]) -> Result<(), String> {
    if id.as_str().trim().is_empty() || parts.is_empty() {
        return Err("message requires an id and at least one part".into());
    }
    if role == Role::Tool && parts.len() != 1 {
        return Err("a tool message must carry exactly one result".into());
    }
    let mut local = HashSet::new();
    let mut native = HashSet::new();
    let mut refused = false;
    for part in parts {
        match (role, part) {
            (Role::System | Role::Developer | Role::User | Role::Assistant, Part::Text(_)) => {}
            (Role::User, Part::Image(r) | Part::Audio(r) | Part::File(r)) => {
                let valid = match r {
                    ResourceRef::Resource(id) => !id.as_str().trim().is_empty(),
                    ResourceRef::Url(s) | ResourceRef::FileId(s) => !s.trim().is_empty(),
                    ResourceRef::Base64 { media_type, data } => {
                        !media_type.trim().is_empty() && !data.is_empty()
                    }
                };
                if !valid {
                    return Err("empty resource reference".into());
                }
            }
            (Role::Assistant, Part::Refusal(_)) => refused = true,
            (Role::Assistant, Part::Native { value, .. }) if value.is_object() => {}
            (Role::Assistant, Part::ToolCall(call)) => {
                if call.id.as_str().trim().is_empty()
                    || !local.insert(&call.id)
                    || call.name.trim().is_empty()
                    || !call.arguments.is_object()
                {
                    return Err("tool call requires a unique id, name and object arguments".into());
                }
                if let Some(key) = &call.native
                    && (key.id.trim().is_empty() || !native.insert(key))
                {
                    return Err("empty or duplicate native tool call id".into());
                }
            }
            (Role::Tool, Part::ToolResult(r)) if !r.call_id.as_str().trim().is_empty() => {}
            _ => return Err(format!("invalid part for {role:?} message")),
        }
    }
    if refused && !local.is_empty() {
        return Err("a refusal cannot authorize tool calls".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn view_and_json_roundtrip_keep_identity_order_and_native_metadata() {
        let mut message = StandardMessage::new(
            Role::Assistant,
            vec![
                Part::Text("前".into()),
                Part::ToolCall(ToolCall::from_wire(
                    Protocol::Responses,
                    "call_x",
                    "find",
                    json!({"limit":1}),
                )),
                Part::Text("后".into()),
            ],
        );
        message.metadata.insert("source".into(), json!("worker-a"));
        let view: &dyn Message = &message;
        assert_eq!(view.text_content(), "前后");
        let restored: StandardMessage =
            serde_json::from_value(serde_json::to_value(StandardMessage::from_view(view)).unwrap())
                .unwrap();
        assert_eq!(restored, message);
        assert!(restored.validate().is_ok());
    }

    #[test]
    fn invalid_role_or_tool_shape_is_rejected() {
        let call = ToolCall::new("lookup", json!({}));
        for invalid in [
            StandardMessage::new(Role::User, vec![Part::ToolCall(call.clone())]),
            StandardMessage::text(Role::Tool, "没有关联调用"),
            StandardMessage::new(
                Role::Assistant,
                vec![Part::Refusal("拒绝".into()), Part::ToolCall(call.clone())],
            ),
            StandardMessage::assistant_tool_calls(vec![call.clone(), call]),
            StandardMessage::assistant_tool_calls(vec![ToolCall::new("lookup", json!([]))]),
        ] {
            assert!(invalid.validate().is_err());
        }
    }
}
