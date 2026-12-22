//! Codex App Server v2。启动握手与每轮执行分离，可在一个子进程中并发使用不同线程。
use super::items::{convert_item, message_id};
use super::rpc::Rpc;
use super::*;
use crate::{Part, Protocol, RenderConfig, ResourceRef, ResponsesAdapter, Role};
use serde_json::json;
use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, Mutex, OnceLock, Weak},
    time::Duration,
};
use tokio::process::Command;

type Queue = mpsc::Sender<Result<WorkerUpdate, HarnessError>>;
struct Route {
    turn: Arc<OnceLock<String>>,
    tx: Queue,
}
type Routes = Arc<Mutex<HashMap<String, Route>>>;

pub struct CodexHarness {
    rpc: Arc<Rpc>,
    routes: Routes,
    pub rendering: RenderConfig,
}

fn required<'a>(value: &'a Value, key: &str) -> Result<&'a str, HarnessError> {
    value[key]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| HarnessError::Protocol(format!("missing Codex {key}")))
}

impl CodexHarness {
    /// 使用 PATH 中的 codex。需要在启用 I/O 和时间驱动的 Tokio Runtime 中调用。
    pub async fn spawn() -> Result<Self, HarnessError> {
        let mut cmd = Command::new("codex");
        cmd.arg("app-server");
        Self::connect(cmd).await
    }

    /// 调用者可指定可执行文件、参数、工作目录及隔离的 CODEX_HOME。
    pub async fn connect(command: Command) -> Result<Self, HarnessError> {
        let (rpc, events) = Rpc::spawn(command)?;
        let rpc = Arc::new(rpc);
        let routes = Routes::default();
        tokio::spawn(dispatch(Arc::downgrade(&rpc), routes.clone(), events));
        rpc.call(
            "initialize",
            json!({"clientInfo":{"name":"forest","version":env!("CARGO_PKG_VERSION")}}),
        )
        .await?;
        rpc.notify("initialized", json!({})).await?;
        Ok(Self {
            rpc,
            routes,
            rendering: RenderConfig::default(),
        })
    }

    async fn session_request(
        &self,
        method: &str,
        params: Value,
    ) -> Result<SessionId, HarnessError> {
        let result = self.rpc.call(method, params).await?;
        Ok(SessionId::new(required(&result["thread"], "id")?))
    }

    fn user_input(&self, messages: &[&dyn Message]) -> Result<Vec<Value>, HarnessError> {
        let mut input = vec![];
        // turn/start 的输入类型独立于 Responses 的历史注入格式。
        let mut rendering = self.rendering.clone();
        rendering
            .capabilities
            .get_or_insert(crate::ModelCapabilities {
                supports_audio: true,
                supports_files: false,
                ..crate::ModelCapabilities::for_protocol(Protocol::Responses)
            });
        for message in messages {
            let rendered = rendering.project(*message, Protocol::Responses)?;
            if rendered.role != Role::User {
                return Err(HarnessError::Protocol(
                    "turn input requires user content, use inject for history".into(),
                ));
            }
            for part in rendered.parts.iter() {
                input.push(match part {
                    Part::Text(text) => json!({"type":"text","text":text}),
                    Part::Image(resource) | Part::Audio(resource) => {
                        let ty = if matches!(part, Part::Audio(_)) {
                            "audio"
                        } else {
                            "image"
                        };
                        match resource {
                            ResourceRef::Resource(id) => {
                                return Err(crate::Error::UnresolvedResource(id.clone()).into());
                            }
                            ResourceRef::Url(url) => json!({"type":ty,"url":url}),
                            ResourceRef::FileId(id) => json!({"type":ty,"fileId":id}),
                            ResourceRef::Base64 { media_type, data } => {
                                json!({"type":ty,"url":format!("data:{media_type};base64,{data}")})
                            }
                        }
                    }
                    _ => {
                        return Err(HarnessError::Protocol(
                            "unsupported Codex user input".into(),
                        ));
                    }
                });
            }
        }
        if input.is_empty() {
            return Err(HarnessError::Protocol("empty Codex turn".into()));
        }
        Ok(input)
    }

    async fn load_history(
        &self,
        session: &SessionId,
    ) -> Result<Vec<StandardMessage>, HarnessError> {
        let mut params = json!({"threadId":session,"sortDirection":"asc"});
        let mut history = vec![];
        let mut cursors = HashSet::new();
        let mut seen = HashSet::new();
        let mut method = "thread/items/list";
        loop {
            let page = match self.rpc.call(method, params.clone()).await {
                // 某些存储后端只支持按轮分页。仅在首个请求明确不支持时回退。
                Err(HarnessError::Rpc { code: -32601, .. })
                    if method == "thread/items/list" && cursors.is_empty() =>
                {
                    method = "thread/turns/list";
                    params["itemsView"] = "full".into();
                    continue;
                }
                result => result?,
            };
            let records = page["data"]
                .as_array()
                .ok_or_else(|| HarnessError::Protocol("missing history page".into()))?;
            for entry in records {
                let (turn, items, time) = if method == "thread/items/list" {
                    (
                        required(entry, "turnId")?,
                        std::slice::from_ref(&entry["item"]),
                        entry["completedAtMs"].as_i64(),
                    )
                } else {
                    let items = entry["items"]
                        .as_array()
                        .ok_or_else(|| HarnessError::Protocol("missing turn items".into()))?;
                    if entry["itemsView"].as_str().is_some_and(|v| v != "full") {
                        return Err(HarnessError::Protocol("incomplete turn items".into()));
                    }
                    (required(entry, "id")?, items.as_slice(), None)
                };
                for item in items {
                    if let Some(message) = convert_item(session.as_str(), turn, item, time)?
                        && seen.insert(message.id.clone())
                    {
                        history.push(message);
                    }
                }
            }
            if page["nextCursor"].is_null() {
                break;
            }
            let cursor = required(&page, "nextCursor")?;
            if !cursors.insert(cursor.to_owned()) {
                return Err(HarnessError::Protocol("repeated history cursor".into()));
            }
            params["cursor"] = cursor.into();
        }
        Ok(history)
    }
}

impl HarnessAdapter for CodexHarness {
    fn start_session(&self, options: SessionOptions) -> HarnessFuture<'_, SessionId> {
        Box::pin(async move {
            let mut params = json!({"ephemeral":options.ephemeral});
            if let Some(cwd) = options.cwd {
                params["cwd"] = cwd
                    .to_str()
                    .ok_or_else(|| HarnessError::Protocol("non-UTF-8 cwd".into()))?
                    .into();
            }
            if let Some(model) = options.model {
                params["model"] = model.into();
            }
            self.session_request("thread/start", params).await
        })
    }

    fn resume<'a>(&'a self, session: &'a SessionId) -> HarnessFuture<'a, SessionId> {
        Box::pin(self.session_request(
            "thread/resume",
            json!({"threadId":session,"excludeTurns":true}),
        ))
    }
    fn fork<'a>(&'a self, session: &'a SessionId) -> HarnessFuture<'a, SessionId> {
        Box::pin(self.session_request(
            "thread/fork",
            json!({"threadId":session,"excludeTurns":true}),
        ))
    }
    fn inject<'a>(
        &'a self,
        session: &'a SessionId,
        messages: &'a [&'a dyn Message],
    ) -> HarnessFuture<'a, ()> {
        Box::pin(async move {
            let mut items = ResponsesAdapter.encode_input(messages, &self.rendering)?;
            // App Server 的 ResponseItem 比公开 Responses API 的简写更严格。
            for item in &mut items {
                if item["type"] != "message" {
                    continue;
                }
                if let Some(text) = item["content"].as_str() {
                    item["content"] = json!([{"type":"output_text","text":text}]);
                }
                if let Some(parts) = item["content"].as_array()
                    && parts.iter().any(|p| {
                        !matches!(
                            p["type"].as_str(),
                            Some("input_text" | "output_text" | "input_image" | "input_audio")
                        )
                    })
                {
                    return Err(HarnessError::Protocol(
                        "unsupported Codex content block in injected history".into(),
                    ));
                }
            }
            self.rpc
                .call(
                    "thread/inject_items",
                    json!({"threadId":session, "items":items}),
                )
                .await?;
            Ok(())
        })
    }
    fn start<'a>(
        &'a self,
        session: &'a SessionId,
        input: &'a [&'a dyn Message],
    ) -> HarnessFuture<'a, ExecutionHandle> {
        Box::pin(async move {
            let input = self.user_input(input)?;
            let (tx, rx) = mpsc::channel(257);
            let turn = Arc::new(OnceLock::new());
            // 在发送 RPC 之前订阅，处理比 turn/start 应答更早到达的增量。
            {
                let mut active = self.routes.lock().expect("route lock");
                active.retain(|_, route| !route.tx.is_closed());
                if active.contains_key(session.as_str()) {
                    return Err(HarnessError::Busy);
                }
                active.insert(
                    session.as_str().into(),
                    Route {
                        turn: turn.clone(),
                        tx,
                    },
                );
            }
            let response = self
                .rpc
                .call("turn/start", json!({"threadId":session,"input":input}))
                .await?;
            let turn_id = required(&response["turn"], "id")?.to_owned();
            let _ = turn.set(turn_id.clone());
            Ok(ExecutionHandle::new(
                ExecutionId {
                    session: session.clone(),
                    turn_id,
                },
                rx,
            ))
        })
    }
    fn steer<'a>(
        &'a self,
        execution: &'a ExecutionId,
        input: &'a [&'a dyn Message],
    ) -> HarnessFuture<'a, ()> {
        Box::pin(async move {
            let input = self.user_input(input)?;
            let params = json!({
                "threadId":execution.session,
                "expectedTurnId":execution.turn_id,
                "input":input
            });
            let reply = self.rpc.call("turn/steer", params).await?;
            if required(&reply, "turnId")? != execution.turn_id {
                return Err(HarnessError::Protocol("steer turn mismatch".into()));
            }
            Ok(())
        })
    }
    fn interrupt<'a>(&'a self, execution: &'a ExecutionId) -> HarnessFuture<'a, ()> {
        Box::pin(async move {
            self.rpc
                .call(
                    "turn/interrupt",
                    json!({"threadId":execution.session,"turnId":execution.turn_id}),
                )
                .await?;
            Ok(())
        })
    }
    fn history<'a>(&'a self, session: &'a SessionId) -> HarnessFuture<'a, Vec<StandardMessage>> {
        Box::pin(self.load_history(session))
    }
}

fn notification(
    method: &str,
    params: Value,
    thread: &str,
    turn: &str,
) -> Result<Option<WorkerEvent>, HarnessError> {
    Ok(Some(match method {
        "turn/started" => WorkerEvent::Started,
        "turn/completed" => match required(&params["turn"], "status")? {
            "completed" => WorkerEvent::Completed,
            "interrupted" => WorkerEvent::Interrupted,
            "failed" => WorkerEvent::Failed(
                params["turn"]["error"]["message"]
                    .as_str()
                    .unwrap_or("Codex failed")
                    .into(),
            ),
            _ => return Err(HarnessError::Protocol("invalid terminal status".into())),
        },
        "item/agentMessage/delta" => WorkerEvent::MessageDelta {
            id: message_id(thread, turn, required(&params, "itemId")?),
            delta: Delta::Text(
                params["delta"]
                    .as_str()
                    .ok_or_else(|| HarnessError::Protocol("invalid text delta".into()))?
                    .to_owned(),
            ),
        },
        "item/completed" => {
            if let Some(msg) = convert_item(
                thread,
                turn,
                &params["item"],
                params["completedAtMs"].as_i64(),
            )? {
                return Ok(Some(WorkerEvent::MessageCompleted(msg)));
            }
            if params["item"]["type"] == "reasoning" {
                return Ok(None);
            }
            WorkerEvent::Activity {
                method: method.into(),
                params,
            }
        }
        "item/started" if params["item"]["type"] == "reasoning" => return Ok(None),
        name if name.starts_with("item/reasoning/") => return Ok(None),
        _ => WorkerEvent::Activity {
            method: method.into(),
            params,
        },
    }))
}

fn approval(rpc: Weak<Rpc>, id: Value, method: String, params: Value) -> WorkerEvent {
    let (request, answer) = ApprovalRequest::new(method, params);
    tokio::spawn(async move {
        let approved = matches!(
            tokio::time::timeout(Duration::from_secs(300), answer).await,
            Ok(Ok(ApprovalDecision::AcceptOnce))
        );
        if let Some(rpc) = rpc.upgrade() {
            let decision = if approved { "accept" } else { "decline" };
            let _ = rpc.respond(id, Ok(json!({"decision":decision}))).await;
        }
    });
    WorkerEvent::ApprovalRequested(request)
}

async fn dispatch(
    rpc: Weak<Rpc>,
    routes: Routes,
    mut incoming: mpsc::Receiver<Result<Value, HarnessError>>,
) {
    while let Some(frame) = incoming.recv().await {
        let mut frame = match frame {
            Ok(frame) => frame,
            Err(e) => {
                for (_, sender) in routes.lock().expect("route lock").drain() {
                    let failure = match e {
                        HarnessError::Closed => HarnessError::Closed,
                        _ => HarnessError::Protocol(e.to_string()),
                    };
                    let _ = sender.tx.try_send(Err(failure));
                }
                return;
            }
        };
        let params = frame["params"].take();
        let method = frame["method"].as_str().unwrap_or_default();
        let request_id = frame.get("id").cloned();
        let thread = params["threadId"].as_str().unwrap_or_default().to_owned();
        let turn = params["turnId"]
            .as_str()
            .or_else(|| params["turn"]["id"].as_str())
            .unwrap_or_default()
            .to_owned();
        let mut active = routes.lock().expect("route lock");
        let target = active
            .get(&thread)
            .filter(|route| route.turn.get().is_none_or(|id| id == &turn))
            .map(|route| &route.tx);
        let event = if let Some(id) = request_id {
            if matches!(
                method,
                "item/commandExecution/requestApproval" | "item/fileChange/requestApproval"
            ) {
                Ok(approval(rpc.clone(), id, method.into(), params))
            } else {
                if let Some(client) = rpc.upgrade() {
                    tokio::spawn(async move {
                        let _ = client
                            .respond(id, Err((-32601, "unsupported server request".into())))
                            .await;
                    });
                }
                continue;
            }
        } else {
            if target.is_none() || turn.is_empty() {
                continue;
            }
            match notification(method, params, &thread, &turn) {
                Ok(Some(evt)) => Ok(evt),
                Ok(None) => continue,
                Err(e) => Err(e),
            }
        };
        let Some(tx) = target else { continue };
        if turn.is_empty() {
            continue;
        }
        // 留一个错误槽。慢消费者不能阻塞 RPC 应答和其他线程。
        if tx.capacity() <= 1 {
            let _ = tx.try_send(Err(HarnessError::Protocol(
                "execution event queue overflow".into(),
            )));
            active.remove(&thread);
            continue;
        }
        let execution = ExecutionId {
            session: SessionId::new(&thread),
            turn_id: turn,
        };
        let update = match event {
            Ok(event) => Ok(WorkerUpdate { execution, event }),
            Err(error) => Err(HarnessError::InvalidEvent {
                execution,
                reason: error.to_string(),
            }),
        };
        if tx.try_send(update).is_err() {
            active.remove(&thread);
        }
    }
    routes.lock().expect("route lock").clear();
}
