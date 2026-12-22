//! 在协议边界解析语义、角色和标记。原始消息及其 ID 始终不变。
use crate::message::{validate_parts, validate_role};
use crate::{Error, Message, MessageKind, Part, Protocol, Role};
use std::{borrow::Cow, collections::BTreeMap, sync::Arc};

/// 由部署方按模型声明能力，不能只凭厂商猜测是否支持中途指令。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelCapabilities {
    pub supports_developer_role: bool,
    pub supports_mid_system_message: bool,
    pub supports_tool_calls: bool,
    pub supports_images: bool,
    pub supports_audio: bool,
    pub supports_files: bool,
}

impl ModelCapabilities {
    pub fn for_protocol(protocol: Protocol) -> Self {
        let openai = protocol != Protocol::Messages;
        Self {
            supports_developer_role: openai,
            supports_mid_system_message: openai,
            supports_tool_calls: true,
            supports_images: true,
            supports_audio: protocol == Protocol::ChatCompletions,
            supports_files: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Marker {
    pub name: String,
    pub attributes: BTreeMap<String, String>,
}

impl Marker {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            attributes: BTreeMap::new(),
        }
    }

    pub fn attr(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.attributes.insert(name.into(), value.into());
        self
    }

    fn wrap(self, parts: &[Part]) -> Result<Vec<Part>, Error> {
        fn valid(name: &str) -> bool {
            let mut bytes = name.bytes();
            bytes
                .next()
                .is_some_and(|c| c.is_ascii_alphabetic() || c == b'_')
                && bytes.all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-' | b'.'))
        }
        fn escape(text: &str) -> String {
            text.replace('&', "&amp;")
                .replace('<', "&lt;")
                .replace('>', "&gt;")
        }
        if !valid(&self.name) || !self.attributes.keys().all(|k| valid(k)) {
            return Err(Error::InvalidRequest(
                "invalid marker or attribute name".into(),
            ));
        }
        let mut open = format!("<{}", self.name);
        for (name, value) in self.attributes {
            let escaped = escape(&value)
                .replace('"', "&quot;")
                .replace('\'', "&apos;");
            open.push_str(&format!(" {name}=\"{escaped}\""));
        }
        open.push('>');
        let close = format!("</{}>", self.name);
        let mut result = Vec::new();
        let mut text = open;
        for part in parts {
            match part {
                Part::Text(s) => text.push_str(&escape(s)),
                Part::File(_) | Part::Audio(_) | Part::Image(_) => {
                    if !text.is_empty() {
                        result.push(Part::Text(std::mem::take(&mut text)));
                    }
                    result.push(part.clone());
                }
                _ => {
                    return Err(Error::InvalidRequest(
                        "cannot wrap protocol parts in a marker".into(),
                    ));
                }
            }
        }
        text.push_str(&close);
        result.push(Part::Text(text));
        Ok(result)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RenderFormat {
    Plain,
    Tagged(Marker),
    /// 保留结构化调用和结果，不将它们序列化为提示词。
    Native,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderPlan {
    pub role: Role,
    pub format: RenderFormat,
}
impl RenderPlan {
    pub fn plain(role: Role) -> Self {
        Self {
            role,
            format: RenderFormat::Plain,
        }
    }
    pub fn tagged(role: Role, name: impl Into<String>) -> Self {
        Self {
            role,
            format: RenderFormat::Tagged(Marker::new(name)),
        }
    }
    pub fn native(role: Role) -> Self {
        Self {
            role,
            format: RenderFormat::Native,
        }
    }
}

pub trait MessageRenderer: Send + Sync {
    fn render(&self, message: &dyn Message, caps: &ModelCapabilities) -> Result<RenderPlan, Error>;
}

#[derive(Debug, Clone, Copy, Default)]
pub struct StandardMessageRenderer;

impl MessageRenderer for StandardMessageRenderer {
    fn render(&self, message: &dyn Message, caps: &ModelCapabilities) -> Result<RenderPlan, Error> {
        use MessageKind::*;
        let role = message.role().unwrap_or_else(|| match message.kind() {
            SystemReminder | FocusArguments | DeveloperInstruction
                if !caps.supports_developer_role =>
            {
                Role::System
            }
            kind => kind.default_role(),
        });
        let marker = match message.kind() {
            SystemPrompt | DeveloperInstruction | UserInput => return Ok(RenderPlan::plain(role)),
            AssistantOutput | ToolResult => return Ok(RenderPlan::native(role)),
            SystemReminder => "system-reminder",
            MemoryRecall => "memory",
            KnowledgeRecall => "knowledge",
            Summary => "summary",
            FocusArguments => "arguments",
            FocusReturn => "return",
            WorkerNotification => "worker-notification",
            ArtifactReference => "artifact",
            ExternalEvent => "event",
            CommandExecution => "command-execution",
            FileChange => "file-change",
            ToolExecution => "tool-execution",
            Plan => "plan",
            Custom(name) => {
                return Err(Error::InvalidRequest(format!(
                    "no renderer for custom kind {name}"
                )));
            }
        };
        Ok(RenderPlan::tagged(role, marker))
    }
}

/// 可被多个模型请求和 Harness 会话复用。缺省能力根据目标协议选取。
#[derive(Clone)]
pub struct RenderConfig {
    pub renderer: Arc<dyn MessageRenderer>,
    pub capabilities: Option<ModelCapabilities>,
}
impl std::fmt::Debug for RenderConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RenderConfig")
            .field("capabilities", &self.capabilities)
            .finish_non_exhaustive()
    }
}
impl Default for RenderConfig {
    fn default() -> Self {
        Self {
            renderer: Arc::new(StandardMessageRenderer),
            capabilities: None,
        }
    }
}

/// 仅在组装请求时使用。无需标记的消息直接借用历史中的内容。
pub struct RenderedMessage<'a> {
    pub original: &'a dyn Message,
    pub role: Role,
    pub parts: Cow<'a, [Part]>,
}

impl RenderConfig {
    /// 供自定义协议复用的单条消息渲染和校验，调用方仍负责历史顺序与调用配对。
    pub fn project<'a>(
        &self,
        message: &'a dyn Message,
        protocol: Protocol,
    ) -> Result<RenderedMessage<'a>, Error> {
        let caps = self
            .capabilities
            .unwrap_or_else(|| ModelCapabilities::for_protocol(protocol));
        let plan = self.renderer.render(message, &caps)?;
        if message.role().is_some_and(|r| r != plan.role) {
            return Err(Error::InvalidRequest(
                "renderer cannot rewrite an explicit role".into(),
            ));
        }
        validate_role(message, plan.role).map_err(Error::InvalidRequest)?;
        validate_parts(message.id(), plan.role, message.parts()).map_err(Error::InvalidRequest)?;
        if plan.role == Role::Developer
            && (!caps.supports_developer_role || protocol == Protocol::Messages)
        {
            return Err(Error::InvalidRequest(
                "developer role unsupported by this target".into(),
            ));
        }
        for part in message.parts() {
            let supported = match part {
                Part::Image(_) => caps.supports_images,
                Part::File(_) => caps.supports_files,
                Part::Audio(_) => caps.supports_audio,
                Part::ToolCall(_) | Part::ToolResult(_) => caps.supports_tool_calls,
                _ => true,
            };
            if !supported {
                return Err(Error::InvalidRequest(
                    "message part unsupported by selected model".into(),
                ));
            }
            if let Part::Image(crate::ResourceRef::Resource(id))
            | Part::File(crate::ResourceRef::Resource(id))
            | Part::Audio(crate::ResourceRef::Resource(id)) = part
            {
                return Err(Error::UnresolvedResource(id.clone()));
            }
        }
        let parts = match plan.format {
            RenderFormat::Tagged(marker) => Cow::Owned(marker.wrap(message.parts())?),
            RenderFormat::Native | RenderFormat::Plain => Cow::Borrowed(message.parts()),
        };
        Ok(RenderedMessage {
            original: message,
            role: plan.role,
            parts,
        })
    }
}
