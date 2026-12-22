//! Codex App Server 的逐行 JSON-RPC 传输。只有这里持有子进程和两端管道。
use super::HarnessError;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::process::Stdio;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{ChildStdin, ChildStdout, Command};
use tokio::sync::{Mutex, mpsc, oneshot};
use tokio::time::timeout;

type Reply = Result<Value, HarnessError>;
type Pending = Mutex<HashMap<u64, oneshot::Sender<Reply>>>;

const EVENT_CAPACITY: usize = 256;
const MAX_FRAME: usize = 32 * 1024 * 1024;
const RPC_TIMEOUT: Duration = Duration::from_secs(30);

struct Frame {
    body: Value,
    expect_reply: bool,
    done: oneshot::Sender<Reply>,
}

pub(super) struct Rpc {
    outbound: mpsc::Sender<Frame>,
    // 即使写管道阻塞，最后一个所有者释放时也要能中断收发并回收子进程。
    _shutdown: oneshot::Sender<()>,
}

impl Rpc {
    pub(super) fn spawn(
        mut command: Command,
    ) -> Result<(Self, mpsc::Receiver<Reply>), HarnessError> {
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()?;
        let stdin = child.stdin.take().ok_or(HarnessError::Closed)?;
        let stdout = child.stdout.take().ok_or(HarnessError::Closed)?;
        let (outbound, frames) = mpsc::channel(32);
        let (events, incoming) = mpsc::channel(EVENT_CAPACITY + 1);
        let (shutdown, dropped) = oneshot::channel();

        tokio::spawn(async move {
            let pending = Pending::default();
            let end = tokio::select! {
                _ = dropped => None,
                _ = events.closed() => None,
                err = read_frames(stdout, &events, &pending) => Some(err),
                err = write_frames(stdin, frames, &pending) => Some(err),
            };
            drop(pending);
            if let Some(error) = end {
                let _ = events.try_send(Err(error));
            }
            drop(events);
            let _ = child.start_kill();
            let _ = child.wait().await;
        });

        Ok((
            Self {
                outbound,
                _shutdown: shutdown,
            },
            incoming,
        ))
    }

    pub(super) async fn call(&self, method: &str, params: Value) -> Reply {
        self.send(json!({"method":method,"params":params}), true)
            .await
    }

    pub(super) async fn notify(&self, method: &str, params: Value) -> Result<(), HarnessError> {
        self.send(json!({"method":method,"params":params}), false)
            .await
            .map(drop)
    }

    pub(super) async fn respond(
        &self,
        id: Value,
        result: Result<Value, (i64, String)>,
    ) -> Result<(), HarnessError> {
        let body = match result {
            Ok(value) => json!({"id":id,"result":value}),
            Err((code, message)) => json!({"id":id,"error":{"code":code,"message":message}}),
        };
        self.send(body, false).await.map(drop)
    }

    async fn send(&self, body: Value, expect_reply: bool) -> Reply {
        timeout(RPC_TIMEOUT, async {
            let (done, result) = oneshot::channel();
            self.outbound
                .send(Frame {
                    body,
                    expect_reply,
                    done,
                })
                .await
                .map_err(|_| HarnessError::Closed)?;
            result.await.map_err(|_| HarnessError::Closed)?
        })
        .await
        .map_err(|_| HarnessError::Timeout)?
    }
}

// 由独立写循环发送整帧，调用方取消 future 不会把半行 JSON 留在管道中。
async fn write_frames(
    mut stdin: ChildStdin,
    mut frames: mpsc::Receiver<Frame>,
    pending: &Pending,
) -> HarnessError {
    let mut id = 0u64;
    while let Some(Frame {
        mut body,
        expect_reply,
        done,
    }) = frames.recv().await
    {
        if done.is_closed() {
            continue;
        }
        let ack = if expect_reply {
            id += 1;
            body["id"] = id.into();
            let mut waiting = pending.lock().await;
            waiting.retain(|_, tx| !tx.is_closed());
            waiting.insert(id, done);
            None
        } else {
            Some(done)
        };
        let mut data = body.to_string().into_bytes();
        data.push(b'\n');
        if let Err(error) = stdin.write_all(&data).await {
            return error.into();
        }
        if let Some(tx) = ack {
            let _ = tx.send(Ok(Value::Null));
        }
    }
    HarnessError::Closed
}

async fn read_frames(
    stdout: ChildStdout,
    events: &mpsc::Sender<Reply>,
    pending: &Pending,
) -> HarnessError {
    let mut reader = BufReader::new(stdout);
    let mut line = Vec::new();
    loop {
        line.clear();
        match (&mut reader)
            .take((MAX_FRAME + 1) as u64)
            .read_until(b'\n', &mut line)
            .await
        {
            Ok(0) => return HarnessError::Closed,
            Ok(n) if n > MAX_FRAME => return HarnessError::Protocol("RPC frame too large".into()),
            Err(error) => return error.into(),
            Ok(_) => {}
        }
        let Ok(mut frame) = serde_json::from_slice::<Value>(&line) else {
            return HarnessError::Protocol("invalid JSON from app-server".into());
        };
        // 双向调用可重用相同的 id，先识别带 method 的服务端请求。
        if frame["method"].is_string() {
            // 预留一个终止通知槽。不能阻塞在这里，否则同一管道后续的 RPC 应答无法送达。
            if events.capacity() <= 1 {
                return HarnessError::Protocol("RPC event queue overflow".into());
            }
            if events.try_send(Ok(frame)).is_err() {
                return HarnessError::Closed;
            }
            continue;
        }
        let Some(id) = frame["id"].as_u64() else {
            return HarnessError::Protocol("missing RPC response id".into());
        };
        // 超时、取消后的迟到响应不再有接收者。
        if let Some(tx) = pending.lock().await.remove(&id) {
            let result = if let Some(result) = frame.get_mut("result") {
                Ok(result.take())
            } else if let (Some(code), Some(message)) = (
                frame["error"]["code"].as_i64(),
                frame["error"]["message"].as_str(),
            ) {
                Err(HarnessError::Rpc {
                    code,
                    message: message.to_owned(),
                })
            } else {
                Err(HarnessError::Protocol("invalid RPC response".into()))
            };
            let _ = tx.send(result);
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    fn server(script: &str) -> (Rpc, mpsc::Receiver<Reply>) {
        let mut cmd = Command::new("sh");
        cmd.args(["-ec", script]);
        Rpc::spawn(cmd).unwrap()
    }

    #[tokio::test]
    async fn bidirectional_ids_and_reordered_responses() {
        let (rpc, mut events) = server(
            r#"
            read -r init
            read -r first
            read -r second
            printf '%s\n' '{"method":"ready"}' '{"method":"approve","id":1}'
            read -r answer
            printf '{"id":2,"result":%s}\n' "$answer"
            printf '%s\n' '{"id":1,"error":{"code":-32000,"message":"failed"}}'
        "#,
        );
        rpc.notify("initialized", json!({})).await.unwrap();
        let (first, second, ()) = tokio::join!(
            biased;
            rpc.call("first", Value::Null),
            rpc.call("second", Value::Null),
            async {
                assert_eq!(events.recv().await.unwrap().unwrap()["method"],"ready");
                let approval = events.recv().await.unwrap().unwrap();
                rpc.respond(approval["id"].clone(), Ok(json!({"decision":"decline"}))).await.unwrap();
            }
        );
        assert!(matches!(first, Err(HarnessError::Rpc { code: -32000, .. })));
        assert_eq!(
            second.unwrap(),
            json!({"id":1,"result":{"decision":"decline"}})
        );
    }

    #[tokio::test]
    async fn notification_flood_never_blocks_a_pending_call() {
        let (rpc, mut events) = server(
            r#"
            read -r request
            i=0
            while [ "$i" -lt 300 ]; do
                printf '%s\n' '{"method":"event"}'
                i=$((i + 1))
            done
            read -r more
        "#,
        );
        let call = timeout(Duration::from_secs(5), rpc.call("request", Value::Null))
            .await
            .unwrap();
        assert!(matches!(call, Err(HarnessError::Closed)));
        for _ in 0..EVENT_CAPACITY {
            assert!(events.recv().await.unwrap().is_ok());
        }
        assert!(
            matches!(events.recv().await, Some(Err(HarnessError::Protocol(msg))) if msg.contains("overflow"))
        );
    }

    #[tokio::test]
    async fn malformed_frame_closes_transport_without_echoing_payload() {
        let (rpc, mut events) = server("read -r request; echo 'secret invalid frame'");
        assert!(matches!(
            rpc.call("request", Value::Null).await,
            Err(HarnessError::Closed)
        ));
        let err = events.recv().await.unwrap().unwrap_err();
        assert!(matches!(err, HarnessError::Protocol(msg) if !msg.contains("secret")));
    }
}
