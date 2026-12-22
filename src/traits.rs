//! 可供 Harness、外部 Worker 和 Transcript 投影共同实现的只读消息接口。
use crate::message::{MessageId, MessageKind, MessageSource, Part, Role, ToolResult};
use chrono::{DateTime, Utc};
use serde_json::{Map, Value};

/// 一条已成形的消息。流式 delta、请求参数和任务归属不属于这层接口。
pub trait Message: Send + Sync {
    fn id(&self) -> &MessageId;
    fn source(&self) -> &MessageSource;
    fn kind(&self) -> &MessageKind;
    /// 已发生的交互可保留原角色。上下文信息可在编码时再选取角色。
    fn role(&self) -> Option<Role> {
        None
    }
    fn parts(&self) -> &[Part];
    fn created_at(&self) -> DateTime<Utc>;
    fn metadata(&self) -> &Map<String, Value>;

    fn tool_output(&self) -> Option<&ToolResult> {
        match self.parts() {
            [Part::ToolResult(result)] => Some(result),
            _ => None,
        }
    }

    /// UI、检索等场景的文本投影。协议编码必须遍历 parts，避免丢掉结构或顺序。
    fn text_content(&self) -> String {
        self.parts()
            .iter()
            .filter_map(|part| match part {
                Part::Text(text) | Part::Refusal(text) => Some(text.as_str()),
                Part::ToolResult(result) => Some(result.content.as_str()),
                _ => None,
            })
            .collect()
    }
}

/// 允许请求直接借用 Harness 中的消息，或混合多种 &dyn Message。
impl<M: Message + ?Sized> Message for &M {
    fn id(&self) -> &MessageId {
        (**self).id()
    }
    fn source(&self) -> &MessageSource {
        (**self).source()
    }
    fn kind(&self) -> &MessageKind {
        (**self).kind()
    }
    fn role(&self) -> Option<Role> {
        (**self).role()
    }
    fn parts(&self) -> &[Part] {
        (**self).parts()
    }
    fn created_at(&self) -> DateTime<Utc> {
        (**self).created_at()
    }
    fn metadata(&self) -> &Map<String, Value> {
        (**self).metadata()
    }
}
