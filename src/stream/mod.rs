//! SSE 字节 → 协议事件 → 增量预览。只有完整响应通过校验后，才能写入历史或触发工具。
mod chat;
mod messages;
mod responses;

use crate::adapter::{Error, ModelAdapter, Response};
use crate::message::{Message, Protocol, StandardMessage};
use chat::ChatStream;
use messages::MessagesStream;
use serde_json::Value;
use sse_parse::SseParser;
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::sync::mpsc::Sender;

/// 只供展示。参数片段可能不是完整 JSON，index 仅在当前流内有效。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Delta {
    Text(String),
    Refusal(String),
    ToolArguments { index: u64, fragment: String },
}

enum State {
    Chat(ChatStream),
    Messages(MessagesStream),
    Responses(Option<Value>),
}

/// 每个请求持有独立状态。出错后整个流失效，不能继续拼接缺了一段的参数。
pub struct StreamDecoder<'a, M: Message = StandardMessage> {
    adapter: &'a dyn ModelAdapter<M>,
    sse: SseParser,
    state: Option<State>,
    done: bool,
}

impl<'a, M: Message + From<StandardMessage>> StreamDecoder<'a, M> {
    pub fn new(adapter: &'a dyn ModelAdapter<M>) -> Self {
        let state = match adapter.protocol() {
            Protocol::ChatCompletions => State::Chat(ChatStream::default()),
            Protocol::Messages => State::Messages(MessagesStream::default()),
            Protocol::Responses => State::Responses(None),
        };
        Self {
            adapter,
            sse: SseParser::new(),
            state: Some(state),
            done: false,
        }
    }

    /// 接收任意长度的网络分片，允许 UTF-8 字符或一条事件跨越多个分片。
    pub fn push(&mut self, bytes: &[u8]) -> Result<Vec<Delta>, Error> {
        let mut state = self.state.take().ok_or_else(invalid_stream)?;
        self.sse.feed(bytes);
        let mut deltas = vec![];
        while let Some(frame) = self.sse.next_event() {
            if frame.event == "error" {
                return Err(Error::Protocol("SSE error event".into()));
            }
            let data = frame.data;
            if data.is_empty() {
                continue;
            }

            if self.done {
                return Err(invalid_stream());
            }
            if data == "[DONE]" && matches!(state, State::Chat(_)) {
                self.done = true;
                continue;
            }
            let event: Value = serde_json::from_str(&data)
                .map_err(|e| Error::Protocol(format!("bad SSE data: {e}")))?;
            if !event.is_object() || !event["error"].is_null() || event["type"] == "error" {
                return Err(Error::Protocol(
                    "model stream returned an error or malformed event".into(),
                ));
            }
            match &mut state {
                State::Chat(chat) => chat.push(&event, &mut deltas)?,
                State::Messages(messages) => {
                    if let Some(delta) = messages.push(&event)? {
                        deltas.push(delta);
                    }
                    self.done = event["type"] == "message_stop";
                }
                State::Responses(body) => {
                    if let Some(delta) = responses::push(body, event)? {
                        deltas.push(delta);
                    }
                    self.done = body.is_some();
                }
            }
        }
        self.state = Some(state);
        Ok(deltas)
    }

    /// 从 Tokio 异步输入读取 SSE，将预览送入有界通道。应并发消费接收端。
    /// 通道已满时暂停读取，接收端关闭或取消 future 时停止消费上游。
    /// 终态事件到达就返回，无需等待长连接关闭。
    ///
    /// ```
    /// use forest::{ModelAdapter, ResponsesAdapter};
    /// use tokio::sync::mpsc;
    /// # #[tokio::main(flavor = "current_thread")]
    /// # async fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let adapter: &dyn ModelAdapter = &ResponsesAdapter;
    /// let (tx, mut rx) = mpsc::channel(16);
    /// # let sse = b"data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"output\":[{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"ok\"}]}]}}\n\n";
    /// # let reader = &sse[..];
    /// let task = tokio::spawn(adapter.stream().read_from(reader, tx));
    /// while let Some(delta) = rx.recv().await {
    ///     // 这里可将增量转发给下游。
    ///     println!("{delta:?}");
    /// }
    /// let response = task.await??;
    /// # assert_eq!(response.message.text_content(), "ok");
    /// # Ok(()) }
    /// ```
    pub async fn read_from(
        mut self,
        mut reader: impl AsyncRead + Unpin,
        output: Sender<Delta>,
    ) -> Result<Response<M>, Error> {
        let mut buf = [0; 8192];
        while !self.done {
            let n = tokio::select! {
                biased;
                _ = output.closed() => return Err(Error::Cancelled),
                read = reader.read(&mut buf) => read?,
            };
            let bytes = if n == 0 {
                b"\n\n".as_slice()
            } else {
                &buf[..n]
            };
            for delta in self.push(bytes)? {
                output.send(delta).await.map_err(|_| Error::Cancelled)?;
            }
            if n == 0 {
                break;
            }
        }
        self.complete()
    }

    /// 处理尚未换行的最后一帧，校验协议终态，复用非流式解码器生成一条完整消息。
    pub fn finish(mut self) -> Result<Response<M>, Error> {
        // 部分网关在最终事件后立即关闭连接。补齐分隔符，仍必须校验 JSON 和协议终态。
        self.push(b"\n\n")?;
        self.complete()
    }

    fn complete(mut self) -> Result<Response<M>, Error> {
        self.sse.finish();
        let body = match self.state.ok_or_else(invalid_stream)? {
            State::Chat(chat) => chat.finish()?,
            State::Messages(messages) => messages.finish()?,
            State::Responses(body) => {
                body.ok_or_else(|| Error::Protocol("missing Responses terminal event".into()))?
            }
        };
        self.adapter.decode(&body)
    }
}

fn invalid_stream() -> Error {
    Error::Protocol("invalid or already terminated stream".into())
}
