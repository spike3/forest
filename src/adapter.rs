//! 无网络依赖的协议契约。每个请求只携带已选定的消息和模型参数。
use crate::message::{Message, Protocol, StandardMessage};
use crate::render::{MessageRenderer, ModelCapabilities, RenderConfig};
use crate::stream::StreamDecoder;
use serde_json::Value;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("resource {0} must be resolved before encoding")]
    UnresolvedResource(crate::ResourceId),
    #[error("invalid request: {0}")]
    InvalidRequest(String),
    #[error("stream read failed: {0}")]
    Io(#[from] std::io::Error),
    #[error("stream consumer disconnected")]
    Cancelled,
    #[error("protocol error: {0}")]
    Protocol(String),
}

#[derive(Debug, Clone)]
pub struct ToolSchema {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
}

#[derive(Debug, Clone)]
pub struct Request<M: Message = StandardMessage> {
    pub model: String,
    pub messages: Vec<M>,
    pub tools: Vec<ToolSchema>,
    pub rendering: RenderConfig,
    pub max_output_tokens: u64,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub stop: Vec<String>,
}

impl<M: Message> Request<M> {
    pub fn new(model: impl Into<String>, messages: Vec<M>) -> Self {
        Self {
            model: model.into(),
            messages,
            tools: vec![],
            rendering: RenderConfig::default(),
            max_output_tokens: 4096,
            temperature: None,
            top_p: None,
            stop: vec![],
        }
    }

    pub fn with_renderer(mut self, renderer: impl MessageRenderer + 'static) -> Self {
        self.rendering.renderer = std::sync::Arc::new(renderer);
        self
    }

    pub fn with_capabilities(mut self, capabilities: ModelCapabilities) -> Self {
        self.rendering.capabilities = Some(capabilities);
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    ToolUse,
    Length,
    Refusal,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Usage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub total_tokens: u64,
    pub cached_input_tokens: Option<u64>,
    pub cache_write_tokens: Option<u64>,
    pub reasoning_tokens: Option<u64>,
    /// 接口是否缺失完整用量。缺失的计数字段为 0。
    pub incomplete: bool,
}

#[derive(Debug)]
pub struct Response<M: Message = StandardMessage> {
    /// 协议原生响应 ID，与 Forest 的 MessageId 独立。
    pub id: Option<String>,
    pub message: M,
    pub finish_reason: FinishReason,
    pub usage: Usage,
    pub provider_meta: Value,
}

/// `M` 是 Harness 选择的消息类型。动态分派时可使用 `&dyn ModelAdapter<M>`，默认类型为 [`StandardMessage`]。
/// 编码只读取 [`Message`]，支持 `Request<&dyn Message>`。
/// 解码、流式收尾和导入通过 `From<StandardMessage>` 转移所有权，不要求外部类型实现 `Clone`。
///
/// ```
/// use forest::{ModelAdapter, Message, Request, Response, ResponsesAdapter, StandardMessage};
/// use serde_json::Value;
///
/// fn exchange<M: Message + From<StandardMessage>>(
///     req: &Request<M>, reply: &Value,
/// ) -> Result<Response<M>, forest::Error> {
///     let adapter: &dyn ModelAdapter<M> = &ResponsesAdapter;
///     let _body = adapter.encode(req)?;
///     adapter.decode(reply)
/// }
/// ```
pub trait ModelAdapter<M: Message = StandardMessage>: Send + Sync {
    fn protocol(&self) -> Protocol;

    /// 将已选定的一条历史编码为请求体。
    fn encode(&self, request: &Request<M>) -> Result<Value, Error>;

    fn encode_stream(&self, request: &Request<M>) -> Result<Value, Error> {
        let mut body = self.encode(request)?;
        body["stream"] = true.into();
        Ok(body)
    }

    /// 仅解码本轮新增输出。多候选、错误和未完成的工具调用返回错误。
    fn decode(&self, body: &Value) -> Result<Response<M>, Error>
    where
        M: From<StandardMessage>;

    /// 导入外部 messages 或 input 数组。支持已闭合的文本及客户端工具回合。
    /// 受信指令需由调用方单独提供。每次导入重新分配本地 ID。
    fn import_history(&self, rows: &[Value]) -> Result<Vec<M>, Error>
    where
        M: From<StandardMessage>;

    /// 流状态仅属于本次调用。可以同时用一个适配器创建多个流。
    fn stream(&self) -> StreamDecoder<'_, M>
    where
        M: From<StandardMessage>;
}
