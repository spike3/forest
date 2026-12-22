//! Forest 消息、模型协议和外部 Harness 接口。
//!
//! 模型适配器只处理协议，调用者负责发送 HTTP 请求并交回 JSON 或 SSE。
//! [HarnessAdapter] 管理外部 Agent 的会话和事件，[CodexHarness] 连接本地 App Server。
//! [`Message`] 定义消息的只读接口，[`StandardMessage`] 是 [`ModelAdapter`] 默认使用的消息类型。
//!
//! ```
//! use forest::{ModelAdapter, StandardMessage, Request, ResponsesAdapter};
//!
//! let adapter: &dyn ModelAdapter = &ResponsesAdapter;
//! let request = Request::new("my-model", vec![StandardMessage::user("你好")]);
//! let body = adapter.encode_stream(&request)?;
//! assert_eq!(body["stream"], true);
//!
//! let mut stream = adapter.stream();
//! let bytes = br#"data: {"type":"response.completed","response":{"status":"completed","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"hello"}]}]}}
//!
//! "#;
//! stream.push(bytes)?;
//! let response = stream.finish()?;
//! assert_eq!(response.message.text_content(), "hello");
//! # Ok::<(), forest::Error>(())
//! ```
pub mod adapter;
pub mod harness;
pub mod message;
pub mod protocols;
pub mod render;
pub mod stream;
pub mod traits;

pub use render::{
    Marker, MessageRenderer, ModelCapabilities, RenderConfig, RenderFormat, RenderPlan,
    RenderedMessage, StandardMessageRenderer,
};

pub use adapter::{Error, FinishReason, ModelAdapter, Request, Response, ToolSchema, Usage};
pub use message::{
    Message, MessageId, MessageKind, MessageSource, NativeCallId, Part, Protocol, ResourceId,
    ResourceRef, Role, StandardMessage, ToolCall, ToolCallId, ToolResult,
};
pub use protocols::{ChatCompletionsAdapter, MessagesAdapter, ResponsesAdapter};
pub use stream::{Delta, StreamDecoder};

pub use harness::{
    ApprovalDecision, ApprovalRequest, CodexHarness, ExecutionHandle, ExecutionId, HarnessAdapter,
    HarnessError, HarnessFuture, SessionId, SessionOptions, WorkerEvent, WorkerUpdate,
};
