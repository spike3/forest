//! 控制外部 Agent 的执行。会话可跨多轮复用，执行句柄只消费一轮的事件。
//! 模型协议在 [ModelAdapter](crate::ModelAdapter) 中处理，执行记录不会自动触发工具。
//!
//! ```no_run
//! use forest::{CodexHarness, HarnessAdapter, SessionOptions, StandardMessage, WorkerEvent};
//! # async fn example() -> Result<(), forest::HarnessError> {
//! let codex=CodexHarness::spawn().await?;
//! let session=codex.start_session(SessionOptions::default()).await?;
//! let mut run=codex.start(&session,&[&StandardMessage::user("分析当前项目")]).await?;
//! while let Some(event)=run.next_event().await? {
//!     match event {
//!         WorkerEvent::MessageCompleted(message)=>println!("{}",message.text_content()),
//!         WorkerEvent::Failed(reason)=>eprintln!("{reason}"),
//!         // 此示例不会批准任何操作。生产调用方应显式处理审批和中断。
//!         _=>{}
//!     }
//! }
//! # Ok(())
//! # }
//! ```
mod codex;
mod items;
mod rpc;

use crate::{Delta, Message, MessageId, StandardMessage};
pub use codex::CodexHarness;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{future::Future, path::PathBuf, pin::Pin};
use tokio::sync::{mpsc, oneshot};

#[derive(Debug, thiserror::Error)]
pub enum HarnessError {
    #[error("harness I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid harness protocol: {0}")]
    Protocol(String),
    #[error("invalid event in {execution:?}: {reason}")]
    InvalidEvent {
        execution: ExecutionId,
        reason: String,
    },
    #[error("harness disconnected before completion")]
    Closed,
    #[error("harness RPC failed ({code}): {message}")]
    Rpc { code: i64, message: String },
    #[error("harness request timed out")]
    Timeout,
    #[error("this session already has an active execution")]
    Busy,
    #[error("harness input: {0}")]
    Input(#[from] crate::Error),
}

/// 由外部 Harness 签发。与 Forest 的 MessageId、上下文版本及任务 ID 独立。
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct SessionId(String);
impl SessionId {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ExecutionId {
    pub session: SessionId,
    pub turn_id: String,
}

/// 未指定的选项继承外部 Harness 的配置及审批规则。
#[derive(Debug, Clone, Default)]
pub struct SessionOptions {
    pub cwd: Option<PathBuf>,
    pub model: Option<String>,
    pub ephemeral: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApprovalDecision {
    AcceptOnce,
    Decline,
}

/// 仅可回复一次。丢弃请求或未及时处理时，Codex 适配器会拒绝本次操作。
#[derive(Debug)]
pub struct ApprovalRequest {
    pub method: String,
    pub params: Value,
    reply: oneshot::Sender<ApprovalDecision>,
}
impl ApprovalRequest {
    pub fn new(method: String, params: Value) -> (Self, oneshot::Receiver<ApprovalDecision>) {
        let (reply, rx) = oneshot::channel();
        (
            Self {
                method,
                params,
                reply,
            },
            rx,
        )
    }
    pub fn respond(self, decision: ApprovalDecision) -> Result<(), HarnessError> {
        self.reply.send(decision).map_err(|_| HarnessError::Closed)
    }
}

#[derive(Debug)]
pub enum WorkerEvent {
    Started,
    MessageDelta {
        id: MessageId,
        delta: Delta,
    },
    /// 只将完成项写入历史。增量与完成项共用同一个 ID。
    MessageCompleted(StandardMessage),
    /// 进度、产物变更或无消息正文的控制事件。
    Activity {
        method: String,
        params: Value,
    },
    ApprovalRequested(ApprovalRequest),
    Completed,
    Interrupted,
    Failed(String),
}

impl WorkerEvent {
    pub fn is_terminal(&self) -> bool {
        matches!(self, Self::Completed | Self::Interrupted | Self::Failed(_))
    }
}

#[derive(Debug)]
pub struct WorkerUpdate {
    pub execution: ExecutionId,
    pub event: WorkerEvent,
}

/// 丢弃句柄仅停止消费。要停止外部执行，请先调用 [HarnessAdapter::interrupt]。
pub struct ExecutionHandle {
    pub id: ExecutionId,
    events: mpsc::Receiver<Result<WorkerUpdate, HarnessError>>,
    finished: bool,
}
impl ExecutionHandle {
    pub fn new(
        id: ExecutionId,
        events: mpsc::Receiver<Result<WorkerUpdate, HarnessError>>,
    ) -> Self {
        Self {
            id,
            events,
            finished: false,
        }
    }

    /// 收到终态后返回 None。断连或协议失败只报一次，不能按成功处理。
    pub async fn next_event(&mut self) -> Result<Option<WorkerEvent>, HarnessError> {
        while !self.finished {
            match self
                .events
                .recv()
                .await
                .unwrap_or(Err(HarnessError::Closed))
            {
                Ok(update) if update.execution != self.id => continue,
                Err(HarnessError::InvalidEvent { execution, .. }) if execution != self.id => {
                    continue;
                }
                Ok(update) => {
                    if update.event.is_terminal() {
                        self.finish();
                    }
                    return Ok(Some(update.event));
                }
                Err(e) => {
                    self.finish();
                    return Err(e);
                }
            }
        }
        Ok(None)
    }
    fn finish(&mut self) {
        self.finished = true;
        self.events.close();
        while self.events.try_recv().is_ok() {}
    }
}

/// 保持 trait 可通过 &dyn HarnessAdapter 调用，同时支持 Tokio 多线程调度。
pub type HarnessFuture<'a, T> = Pin<Box<dyn Future<Output = Result<T, HarnessError>> + Send + 'a>>;

pub trait HarnessAdapter: Send + Sync {
    fn start_session(&self, options: SessionOptions) -> HarnessFuture<'_, SessionId>;
    fn resume<'a>(&'a self, session: &'a SessionId) -> HarnessFuture<'a, SessionId>;
    fn fork<'a>(&'a self, session: &'a SessionId) -> HarnessFuture<'a, SessionId>;
    /// 追加选定的上下文，不启动模型调用。调用方保留原始输入及其 ID。
    /// Codex 的注入项不保证在公开的 Turn/Item 历史中可见。
    fn inject<'a>(
        &'a self,
        session: &'a SessionId,
        messages: &'a [&'a dyn Message],
    ) -> HarnessFuture<'a, ()>;
    /// 新一轮的用户输入。其他历史信息应通过 inject 传入。
    fn start<'a>(
        &'a self,
        session: &'a SessionId,
        input: &'a [&'a dyn Message],
    ) -> HarnessFuture<'a, ExecutionHandle>;
    fn steer<'a>(
        &'a self,
        execution: &'a ExecutionId,
        input: &'a [&'a dyn Message],
    ) -> HarnessFuture<'a, ()>;
    fn interrupt<'a>(&'a self, execution: &'a ExecutionId) -> HarnessFuture<'a, ()>;
    /// 读取外部 Harness 可见的已保存消息，不等同于模型原始请求。
    fn history<'a>(&'a self, session: &'a SessionId) -> HarnessFuture<'a, Vec<StandardMessage>>;
}
