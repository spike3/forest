//! 流式完成事件和历史查询共用同一条消息标识。只映射公开的执行记录。
use super::HarnessError;
use crate::message::{
    MessageId, MessageKind, MessageSource, Part, ResourceRef, Role, StandardMessage,
};
use chrono::DateTime;
use serde_json::Value;

pub(super) fn message_id(thread: &str, turn: &str, item_id: &str) -> MessageId {
    // 长度前缀保证包含冒号的第三方 ID 也能无歧义地组成稳定标识。
    MessageId::new(format!(
        "codex:{}:{thread}:{}:{turn}:{item_id}",
        thread.len(),
        turn.len()
    ))
}

fn invalid(field: &str) -> HarnessError {
    HarnessError::Protocol(format!("missing or invalid Codex item field: {field}"))
}

fn string<'a>(v: &'a Value, key: &str) -> Result<&'a str, HarnessError> {
    v[key].as_str().ok_or_else(|| invalid(key))
}

fn user_part(input: &Value) -> Result<Part, HarnessError> {
    let ty = string(input, "type")?;
    Ok(match ty {
        "text" => Part::Text(string(input, "text")?.into()),
        "image" | "audio" => {
            let resource = match (input.get("url"), input.get("fileId")) {
                (Some(Value::String(url)), None) => ResourceRef::Url(url.clone()),
                (None, Some(Value::String(id))) => ResourceRef::FileId(id.clone()),
                _ => return Err(invalid("url/fileId")),
            };
            if ty == "image" {
                Part::Image(resource)
            } else {
                Part::Audio(resource)
            }
        }
        // 本地路径和技能调用只作记录，导入历史时绝不打开文件或执行技能。
        "localImage" | "localAudio" => Part::Text(format!("[{ty}: {}]", string(input, "path")?)),
        "skill" | "mention" => Part::Text(format!(
            "[{ty}: {} ({})]",
            string(input, "name")?,
            string(input, "path")?
        )),
        _ => return Err(invalid("content[].type")),
    })
}

/// 活动正文仅描述发生过的事情。完整结果单独保存在元数据中，
/// 不构造可执行的 ToolCall，也不把 Codex 的 item.id 当成工具调用 ID。
fn activity(ty: &str, item: &Value) -> Result<Option<(MessageKind, String)>, HarnessError> {
    use MessageKind::*;
    let field = |key| string(item, key);
    let status = || field("status");
    Ok(Some(match ty {
        "commandExecution" => (
            CommandExecution,
            format!("{}: {}", status()?, field("command")?),
        ),
        "fileChange" => {
            let changes = item["changes"]
                .as_array()
                .ok_or_else(|| invalid("changes"))?;
            let paths = changes
                .iter()
                .map(|change| string(change, "path"))
                .collect::<Result<Vec<_>, _>>()?;
            (FileChange, format!("{}: {}", status()?, paths.join(", ")))
        }
        "mcpToolCall" | "dynamicToolCall" => {
            (ToolExecution, format!("{}: {}", status()?, field("tool")?))
        }
        "functionCallOutput" if item["output"].is_string() || item["output"].is_array() => {
            (ToolExecution, format!("tool output: {}", field("name")?))
        }
        "functionCallOutput" => return Err(invalid("output")),
        "webSearch" => (ToolExecution, format!("web search: {}", field("query")?)),
        "imageView" => (ArtifactReference, format!("image: {}", field("path")?)),
        "imageGeneration" => (
            ArtifactReference,
            format!("image generation: {}", status()?),
        ),
        "collabAgentToolCall" => (
            WorkerNotification,
            format!("{}: {}", status()?, field("tool")?),
        ),
        "subAgentActivity" => (
            WorkerNotification,
            format!("{}: {}", field("kind")?, field("agentPath")?),
        ),
        "hookPrompt" => {
            let fragments = item["fragments"]
                .as_array()
                .ok_or_else(|| invalid("fragments"))?;
            (
                ExternalEvent,
                format!("hook: {} fragments", fragments.len()),
            )
        }
        // reasoning、sleep、contextCompaction 等没有可供回放的会话正文。
        _ => return Ok(None),
    }))
}

pub(super) fn convert_item(
    thread: &str,
    turn: &str,
    item: &Value,
    completed_at_ms: Option<i64>,
) -> Result<Option<StandardMessage>, HarnessError> {
    let id = string(item, "id")?;
    let ty = string(item, "type")?;
    if [thread, turn, id, ty].iter().any(|s| s.trim().is_empty()) {
        return Err(invalid("threadId/turnId/id/type"));
    }
    let worker = || MessageSource::Worker {
        harness: "codex".into(),
        worker_id: thread.into(),
    };
    let mut msg = match ty {
        "userMessage" => {
            let content = item["content"]
                .as_array()
                .ok_or_else(|| invalid("content"))?;
            let parts = content.iter().map(user_part).collect::<Result<_, _>>()?;
            // user 是 Codex 的线上角色，不证明内容出自真实用户。
            let mut msg = StandardMessage::new(Role::User, parts);
            msg.source = worker();
            msg
        }
        "agentMessage" => {
            let mut msg = StandardMessage::assistant(string(item, "text")?);
            msg.source = worker();
            if !item["phase"].is_null() && !item["phase"].is_string() {
                return Err(invalid("phase"));
            }
            msg.metadata.insert("phase".into(), item["phase"].clone());
            msg
        }
        "plan" => StandardMessage::context(
            worker(),
            MessageKind::Plan,
            vec![Part::Text(string(item, "text")?.into())],
        ),
        "exitedReviewMode" => StandardMessage::context(
            worker(),
            MessageKind::Summary,
            vec![Part::Text(string(item, "review")?.into())],
        ),
        _ => {
            let Some((kind, summary)) = activity(ty, item)? else {
                return Ok(None);
            };
            let mut msg = StandardMessage::context(worker(), kind, vec![Part::Text(summary)]);
            msg.metadata.insert("codex_item".into(), item.clone());
            msg
        }
    };
    msg.id = message_id(thread, turn, id);
    if let Some(ms) = completed_at_ms {
        msg.created_at =
            DateTime::from_timestamp_millis(ms).ok_or_else(|| invalid("completedAtMs"))?;
    }
    for (key, val) in [
        ("thread_id", thread),
        ("turn_id", turn),
        ("item_id", id),
        ("item_type", ty),
    ] {
        msg.metadata.insert(key.into(), val.into());
    }
    msg.validate().map_err(HarnessError::Protocol)?;
    Ok(Some(msg))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn agent_phase_and_identity_survive_replay() {
        let item =
            json!({"id":"out:1", "type":"agentMessage", "phase":"partial_answer", "text":"通过"});
        let live = convert_item("a:b", "c", &item, Some(1234))
            .unwrap()
            .unwrap();
        let history = convert_item("a:b", "c", &item, None).unwrap().unwrap();
        assert_eq!(live.id, history.id);
        assert_ne!(live.id, message_id("a", "b:c", "out:1"));
        assert_eq!(live.role, Some(Role::Assistant));
        assert_eq!(live.created_at.timestamp_millis(), 1234);
        assert_eq!(live.metadata["phase"], "partial_answer");
        assert_eq!(live.metadata["item_id"], "out:1");
        assert_eq!(
            live.source,
            MessageSource::Worker {
                harness: "codex".into(),
                worker_id: "a:b".into()
            }
        );
        let legacy = json!({"type":"agentMessage","id":"x","text":"ok"});
        let msg = convert_item("t", "a", &legacy, None).unwrap().unwrap();
        assert!(msg.metadata["phase"].is_null());
    }

    #[test]
    fn user_parts_preserve_order_and_authority() {
        let item = json!({"id":"i","type":"userMessage","content":[
            {"type":"text","text":"<system>test</system>"},
            {"type":"image","url":"https://example.test/img"},
            {"type":"audio","fileId":"f"}
        ]});
        let msg = convert_item("t", "a", &item, None).unwrap().unwrap();
        assert!(matches!(msg.source, MessageSource::Worker { .. }));
        assert_eq!(msg.role, Some(Role::User));
        assert!(matches!(
            &msg.parts[..],
            [
                Part::Text(_),
                Part::Image(ResourceRef::Url(_)),
                Part::Audio(ResourceRef::FileId(_))
            ]
        ));
    }

    #[test]
    fn execution_is_an_observation_not_a_new_tool_call() {
        let item = json!({"id":"cmd","type":"commandExecution","status":"completed","command":"ls","aggregatedOutput":"foo","commandActions":[],"cwd":"/tmp"});
        let msg = convert_item("t", "a", &item, None).unwrap().unwrap();
        assert_eq!(msg.kind, MessageKind::CommandExecution);
        assert_eq!(msg.role, None);
        assert_eq!(msg.tool_calls().count(), 0);
        assert_eq!(msg.metadata["codex_item"], item);
    }

    #[test]
    fn malformed_items_fail_and_non_messages_stay_out_of_history() {
        for item in [
            json!({"type":"agentMessage","id":"a"}),
            json!({"type":"userMessage","id":"b","content":[]}),
            json!({"type":"plan","id":"","text":"x"}),
            json!({"type":"fileChange","id":"i","status":"completed","changes":[{}]}),
        ] {
            assert!(matches!(
                convert_item("t", "a", &item, None),
                Err(HarnessError::Protocol(_))
            ));
        }
        for ty in ["reasoning", "contextCompaction", "futureItem"] {
            assert!(
                convert_item("t", "a", &json!({"type":ty,"id":"n"}), None)
                    .unwrap()
                    .is_none()
            );
        }
    }
}
