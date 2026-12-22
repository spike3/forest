//! 模拟独立 Harness。消息无需 Clone、Serialize，也无需继承 Forest 的存储布局。
use chrono::{DateTime, Utc};
use forest::{
    ChatCompletionsAdapter, Delta, Message, MessageId, MessageKind, MessageSource, MessagesAdapter,
    ModelAdapter, Part, Request, Response, ResponsesAdapter, Role, StandardMessage,
};
use serde_json::{Map, Value, json};
use tokio::sync::mpsc;

struct HarnessMessage {
    key: MessageId,
    author: Option<Role>,
    source: MessageSource,
    kind: MessageKind,
    blocks: Vec<Part>,
    timestamp: DateTime<Utc>,
    attributes: Map<String, Value>,
}

impl Message for HarnessMessage {
    fn id(&self) -> &MessageId {
        &self.key
    }
    fn source(&self) -> &MessageSource {
        &self.source
    }
    fn kind(&self) -> &MessageKind {
        &self.kind
    }
    fn role(&self) -> Option<Role> {
        self.author
    }
    fn parts(&self) -> &[Part] {
        &self.blocks
    }
    fn created_at(&self) -> DateTime<Utc> {
        self.timestamp
    }
    fn metadata(&self) -> &Map<String, Value> {
        &self.attributes
    }
}

impl From<StandardMessage> for HarnessMessage {
    fn from(message: StandardMessage) -> Self {
        Self {
            key: message.id,
            author: message.role,
            source: message.source,
            kind: message.kind,
            blocks: message.parts,
            timestamp: message.created_at,
            attributes: message.metadata,
        }
    }
}

#[test]
fn encode_can_borrow_mixed_messages_without_an_output_constructor() {
    let system = StandardMessage::system("只读");
    let user = HarnessMessage::from(StandardMessage::user("查询"));
    let input: Vec<&dyn Message> = vec![&system, &user];
    let req = Request::new("model", input);
    assert_eq!(
        ChatCompletionsAdapter.encode(&req).unwrap()["messages"][1]["content"],
        "查询"
    );
    assert_eq!(
        ResponsesAdapter.encode(&req).unwrap()["input"][1]["content"][0]["text"],
        "查询"
    );
    assert_eq!(
        MessagesAdapter.encode(&req).unwrap()["messages"][0]["content"][0]["text"],
        "查询"
    );
}

#[test]
fn all_protocols_decode_and_replay_the_harness_type() {
    let fixtures: [(&dyn ModelAdapter<HarnessMessage>, Value); 3] = [
        (
            &ChatCompletionsAdapter,
            json!({"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"好"}}]}),
        ),
        (
            &ResponsesAdapter,
            json!({"status":"completed","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"好"}]}]}),
        ),
        (
            &MessagesAdapter,
            json!({"role":"assistant","stop_reason":"end_turn","content":[{"type":"text","text":"好"}]}),
        ),
    ];
    for (adapter, raw) in fixtures {
        let response: Response<HarnessMessage> = adapter.decode(&raw).unwrap();
        assert_eq!(response.message.author, Some(Role::Assistant));
        let req = Request::new(
            "model",
            vec![StandardMessage::user("你好").into(), response.message],
        );
        let body = adapter.encode_stream(&req).unwrap();
        let rows = body
            .get("messages")
            .unwrap_or(&body["input"])
            .as_array()
            .unwrap();
        let restored: Vec<HarnessMessage> = adapter.import_history(rows).unwrap();
        assert_eq!(restored[1].blocks, [Part::Text("好".into())]);
    }
}

#[tokio::test]
async fn tokio_stream_yields_custom_message_and_honors_backpressure() {
    use tokio::io::AsyncWriteExt;
    let adapter: &'static dyn ModelAdapter<HarnessMessage> = &ResponsesAdapter;
    let (reader, mut writer) = tokio::io::duplex(1024);
    let (tx, mut rx) = mpsc::channel(1);
    let task = adapter.stream().read_from(reader, tx);
    tokio::pin!(task);
    let final_event = json!({"type":"response.completed","response":{"status":"completed","output":[
        {"type":"message","role":"assistant","content":[{"type":"output_text","text":"你好"}]}
    ]}});
    let data = format!(
        "data: {{\"type\":\"response.output_text.delta\",\"delta\":\"你\"}}\n\ndata: {{\"type\":\"response.output_text.delta\",\"delta\":\"好\"}}\n\ndata: {final_event}\n\n"
    );
    writer.write_all(data.as_bytes()).await.unwrap();
    // 主动轮询一次。在第二个增量处因通道已满挂起，不依赖 Tokio 的任务调度顺序。
    tokio::select! {
        biased;
        result = &mut task => panic!("reader finished before downstream consumed: {}", result.is_ok()),
        _ = std::future::ready(()) => {}
    }
    assert_eq!(rx.len(), 1);
    assert_eq!(rx.recv().await, Some(Delta::Text("你".into())));
    // 上游连接仍然打开。终态到达后，不应继续等待 EOF。
    let response = task.await.unwrap();
    assert_eq!(rx.recv().await, Some(Delta::Text("好".into())));
    assert_eq!(response.message.blocks, [Part::Text("你好".into())]);
    assert!(rx.recv().await.is_none());
    drop(writer);
}

#[tokio::test]
async fn dropping_the_consumer_cancels_an_idle_read() {
    let adapter: &dyn ModelAdapter = &MessagesAdapter;
    let (reader, _writer) = tokio::io::duplex(8);
    let (tx, rx) = mpsc::channel(1);
    let task = tokio::spawn(adapter.stream().read_from(reader, tx));
    tokio::task::yield_now().await;
    drop(rx);
    assert!(matches!(task.await.unwrap(), Err(forest::Error::Cancelled)));
}
