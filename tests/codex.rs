//! 用本地标准输入输出模拟 App Server。无需 Codex 安装、登录或模型调用。
#![cfg(unix)]
use forest::*;
use std::time::Duration;
use tokio::{process::Command, time::timeout};

// 请求 ID 由客户端分配。服务端按实际收到的 ID 应答，避免依赖请求编号。
const SETUP: &str = r#"
set -eu
expect() {
    case "$frame" in
        *"$1"*) ;;
        *) echo "mock app-server expected $1" >&2; exit 1 ;;
    esac
}
read_rpc() {
    IFS= read -r frame
    expect "\"method\":\"$1\""
    id=$(printf '%s\n' "$frame" | sed -En 's/.*"id":("[^"]*"|[0-9]+).*/\1/p')
}
reply() { printf '{"id":%s,"result":%s}\n' "$id" "$1"; }
emit() { printf '%s\n' "$1"; }
read_rpc initialize
expect '"clientInfo"'
reply '{"userAgent":"mock","platformFamily":"unix","platformOs":"macos","codexHome":"/tmp"}'
read_rpc initialized
read_rpc thread/start
reply '{"thread":{"id":"a","turns":[]}}'
"#;

async fn connect(script: &str) -> CodexHarness {
    let mut command = Command::new("sh");
    command
        .arg("-c")
        .arg(format!("{SETUP}\n{script}\ncat >/dev/null"));
    CodexHarness::connect(command).await.unwrap()
}

async fn bounded(test: impl Future<Output = ()>) {
    timeout(Duration::from_secs(5), test)
        .await
        .expect("模拟 App Server 超时");
}

#[tokio::test]
async fn codex_replays_completed_items_with_the_same_identity() {
    bounded(async {
        let client = connect(r#"
read_rpc thread/inject_items
expect '"threadId":"a"'
expect '"role":"user"'
expect '<memory>'
expect 'Rust'
expect '</memory>'
reply '{}'

read_rpc turn/start
expect '"threadId":"a"'
expect '"text":"hi"'
# 故意在响应前发送事件，防止注册监听器太晚导致丢失开头。
emit '{"method":"turn/started","params":{"threadId":"a","turn":{"id":"t1","status":"inProgress","items":[]}}}'
emit '{"method":"item/agentMessage/delta","params":{"threadId":"a","turnId":"t1","itemId":"m1","delta":"早"}}'
reply '{"turn":{"id":"t1","status":"inProgress","items":[]}}'
answer='{"type":"agentMessage","id":"m1","phase":"final_answer","text":"早上好"}'
emit '{"method":"item/completed","params":{"threadId":"a","turnId":"t1","completedAtMs":1700000000000,"item":'"$answer"'}}'
emit '{"method":"turn/completed","params":{"threadId":"a","turn":{"id":"t1","status":"completed","items":[]}}}'

read_rpc thread/items/list
expect '"threadId":"a"'
reply '{"data":[{"turnId":"t1","item":{"id":"u1","type":"userMessage","content":[{"type":"text","text":"hi"}]}}],"nextCursor":"page2"}'
read_rpc thread/items/list
expect '"cursor":"page2"'
reply '{"data":[{"turnId":"t1","completedAtMs":1700000000000,"item":'"$answer"'}],"nextCursor":null}'
"#).await;
        let harness: &dyn HarnessAdapter = &client;
        let session = harness.start_session(SessionOptions::default()).await.unwrap();
        assert_eq!(session.as_str(), "a");
        let memory = StandardMessage::context(MessageSource::Memory, MessageKind::MemoryRecall, vec![Part::Text("Rust".into())]);
        harness.inject(&session, &[&memory]).await.unwrap();
        let mut execution = harness.start(&session, &[&StandardMessage::user("hi")]).await.unwrap();
        assert_eq!(execution.id.turn_id, "t1");
        let mut preview = None;
        let mut completed = None;
        let mut ended = false;
        while let Some(event) = execution.next_event().await.unwrap() {
            assert!(!ended, "终态之后不应再收到消息");
            match event {
                WorkerEvent::MessageDelta {id, delta: Delta::Text(text)} => {
                    assert_eq!(text, "早");
                    assert!(preview.replace(id).is_none());
                }
                WorkerEvent::MessageCompleted(message) => {
                    assert_eq!(preview.as_ref(), Some(&message.id));
                    assert_eq!(message.text_content(), "早上好");
                    assert_eq!(message.metadata["phase"], "final_answer");
                    assert!(completed.replace(message.id.clone()).is_none());
                }
                WorkerEvent::Completed => {
                    assert!(completed.is_some());
                    ended = true;
                }
                _ => {}
            }
        }
        assert!(ended);
        let history = harness.history(&session).await.unwrap();
        assert_eq!(history.len(), 2);
        assert_eq!(history[0].text_content(), "hi");
        assert_eq!(history[1].id, completed.unwrap());
        assert_eq!(history[1].text_content(), "早上好");
    }).await;
}

#[tokio::test]
async fn codex_steers_and_interrupts_the_correct_fork() {
    bounded(async {
        let client = connect(r#"
read_rpc thread/resume
expect '"threadId":"a"'
reply '{"thread":{"id":"a","turns":[]}}'
read_rpc thread/fork
expect '"threadId":"a"'
reply '{"thread":{"id":"b","turns":[]}}'
read_rpc turn/start
expect '"threadId":"b"'
reply '{"turn":{"id":"t2","status":"inProgress","items":[]}}'
emit '{"method":"turn/started","params":{"threadId":"b","turn":{"id":"t2","status":"inProgress","items":[]}}}'
read_rpc turn/steer
expect '"threadId":"b"'
expect '"expectedTurnId":"t2"'
expect '"text":"focus"'
reply '{"turnId":"t2"}'
read_rpc turn/interrupt
expect '"threadId":"b"'
expect '"turnId":"t2"'
reply '{}'
emit '{"method":"turn/completed","params":{"threadId":"b","turn":{"id":"t2","status":"interrupted","items":[]}}}'
"#).await;
        let harness: &dyn HarnessAdapter = &client;
        let session = harness.start_session(SessionOptions::default()).await.unwrap();
        let resumed = harness.resume(&session).await.unwrap();
        let branch = harness.fork(&resumed).await.unwrap();
        assert_eq!(branch.as_str(), "b");
        let mut execution = harness.start(&branch, &[&StandardMessage::user("hi")]).await.unwrap();
        harness.steer(&execution.id, &[&StandardMessage::user("focus")]).await.unwrap();
        harness.interrupt(&execution.id).await.unwrap();
        while let Some(event) = execution.next_event().await.unwrap() {
            match event {
                WorkerEvent::Interrupted => return,
                WorkerEvent::Completed => panic!("中断不应视作正常完成"),
                _ => {}
            }
        }
        panic!("缺少中断事件");
    }).await;
}

#[tokio::test]
async fn approvals_are_single_use_and_drop_is_a_decline() {
    bounded(async {
        let client=connect(r#"
read_rpc turn/start
reply '{"turn":{"id":"t1","status":"inProgress"}}'
emit '{"method":"item/commandExecution/requestApproval","id":"cmd","params":{"threadId":"a","turnId":"t1","itemId":"i","command":"ls"}}'
IFS= read -r frame
expect '"id":"cmd"'
expect '"decision":"decline"'
emit '{"method":"item/fileChange/requestApproval","id":111,"params":{"threadId":"a","turnId":"t1","itemId":"f"}}'
IFS= read -r frame
expect '"id":111'
expect '"decision":"accept"'
emit '{"method":"turn/completed","params":{"threadId":"a","turn":{"id":"t1","status":"completed"}}}'
"#).await;
        let session=client.start_session(SessionOptions::default()).await.unwrap();
        let mut run=client.start(&session,&[&StandardMessage::user("hello")]).await.unwrap();
        match run.next_event().await.unwrap().unwrap(){
            WorkerEvent::ApprovalRequested(request)=>{assert_eq!(request.params["itemId"],"i"); drop(request);}
            _=>panic!("missing command approval"),
        }
        match run.next_event().await.unwrap().unwrap(){
            WorkerEvent::ApprovalRequested(request)=>request.respond(ApprovalDecision::AcceptOnce).unwrap(),
            _=>panic!("missing file approval"),
        }
        assert!(matches!(run.next_event().await.unwrap(),Some(WorkerEvent::Completed)));
    }).await;
}

#[tokio::test]
async fn concurrent_threads_ignore_unrelated_turns_and_report_failure() {
    bounded(async{
        let client=connect(r#"
read_rpc thread/start
reply '{"thread":{"id":"b"}}'
read_rpc turn/start
expect '"threadId":"a"'
emit '{"method":"item/completed","params":{"threadId":"a","turnId":"old","item":{"type":"agentMessage"}}}'
reply '{"turn":{"id":"a1"}}'
read_rpc turn/start
expect '"threadId":"b"'
reply '{"turn":{"id":"b1"}}'
emit '{"method":"turn/completed","params":{"threadId":"a","turn":{"id":"a2","status":"completed"}}}'
emit '{"method":"item/completed","params":{"threadId":"a","turnId":"a1","item":{"id":"m1","type":"agentMessage","text":"review","phase":"commentary"}}}'
emit '{"method":"turn/completed","params":{"threadId":"b","turn":{"id":"b1","status":"failed","error":{"message":"failed test"}}}}'
emit '{"method":"turn/completed","params":{"threadId":"a","turn":{"id":"a1","status":"completed"}}}'
read_rpc thread/inject_items
expect '"phase":"commentary"'
expect '"type":"output_text"'
expect '"text":"review"'
reply '{}'
"#).await;
        let a=client.start_session(SessionOptions::default()).await.unwrap();
        let b=client.start_session(SessionOptions::default()).await.unwrap();
        let user=StandardMessage::user("test");
        let mut left=client.start(&a,&[&user]).await.unwrap();
        assert!(matches!(client.start(&a,&[&user]).await,Err(HarnessError::Busy)));
        let mut right=client.start(&b,&[&user]).await.unwrap();
        assert!(matches!(right.next_event().await.unwrap(),Some(WorkerEvent::Failed(s)) if s=="failed test"));
        let Some(WorkerEvent::MessageCompleted(msg))=left.next_event().await.unwrap() else {panic!("missing message")};
        assert_eq!(msg.metadata["phase"],"commentary");
        assert!(matches!(left.next_event().await.unwrap(),Some(WorkerEvent::Completed)));
        client.inject(&b,&[&msg]).await.unwrap();
    }).await;
}

#[tokio::test]
async fn history_falls_back_only_when_item_pagination_is_unsupported() {
    bounded(async {
        let client=connect(r#"
read_rpc thread/items/list
printf '{"id":%s,"error":{"code":-32601,"message":"unavailable"}}\n' "$id"
read_rpc thread/turns/list
expect '"itemsView":"full"'
reply '{"data":[{"id":"t1","itemsView":"full","items":[{"type":"agentMessage","id":"m1","text":"past answer"}]}]}'
read_rpc thread/items/list
printf '{"id":%s,"error":{"code":-32000,"message":"not authorized"}}\n' "$id"
"#).await;
        let s=client.start_session(SessionOptions::default()).await.unwrap();
        assert_eq!(client.history(&s).await.unwrap()[0].text_content(),"past answer");
        assert!(matches!(client.history(&s).await,Err(HarnessError::Rpc{code:-32000,..})));
    }).await;
}

#[tokio::test]
async fn losing_the_transport_cannot_complete_a_turn() {
    bounded(async {
        let harness = connect(
            r#"
read_rpc turn/start
reply '{"turn":{"id":"t1"}}'
read_rpc turn/steer
reply '{"turnId":"t1"}'
exit 0
"#,
        )
        .await;
        let session = harness
            .start_session(SessionOptions::default())
            .await
            .unwrap();
        let user = StandardMessage::user("hi");
        let mut handle = harness.start(&session, &[&user]).await.unwrap();
        harness.steer(&handle.id, &[&user]).await.unwrap();
        assert!(matches!(
            handle.next_event().await,
            Err(HarnessError::Closed)
        ));
        assert!(handle.next_event().await.unwrap().is_none());
    })
    .await;
}
