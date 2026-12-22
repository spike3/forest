use crate::adapter::{Error, Request};
use crate::message::{Message, Part, Protocol, Role, StandardMessage, ToolCallId, ToolResult};
use crate::render::RenderedMessage;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};

pub(super) struct Prepared<'a> {
    pub messages: Vec<RenderedMessage<'a>>,
    pub ids: HashMap<ToolCallId, String>,
}

/// 先校验选定的一条历史，再统一分配线上的调用 ID。结果可以乱序返回，但不能跨批次。
pub(super) fn validate_history<M: Message>(
    req: &Request<M>,
    protocol: Protocol,
) -> Result<Prepared<'_>, Error> {
    use Error::InvalidRequest;
    let messages = &req.messages;
    if req.model.trim().is_empty() || messages.is_empty() || req.max_output_tokens == 0 {
        return Err(InvalidRequest(
            "expected model, messages and positive output limit".into(),
        ));
    }
    if req.temperature.is_some_and(|t| !t.is_finite()) || req.top_p.is_some_and(|p| !p.is_finite())
    {
        return Err(InvalidRequest("non-finite sampling parameter".into()));
    }
    if !req.tools.is_empty()
        && req
            .rendering
            .capabilities
            .is_some_and(|c| !c.supports_tool_calls)
    {
        return Err(InvalidRequest(
            "selected model does not support tool definitions".into(),
        ));
    }
    prepare(messages, &req.rendering, protocol)
}

pub(super) fn prepare<'a, M: Message>(
    messages: &'a [M],
    rendering: &crate::RenderConfig,
    protocol: Protocol,
) -> Result<Prepared<'a>, Error> {
    use Error::InvalidRequest;
    if messages.is_empty() {
        return Err(InvalidRequest("empty input".into()));
    }
    let mut seen = HashSet::new();
    let mut pending = HashMap::new();
    let mut ids = HashMap::new();
    let mut wire_ids = HashSet::new();
    let caps = rendering
        .capabilities
        .unwrap_or_else(|| crate::ModelCapabilities::for_protocol(protocol));
    let mut projected = Vec::with_capacity(messages.len());
    let mut in_conversation = false;
    for message in messages {
        let rendered = rendering.project(message, protocol)?;
        if rendered.role == Role::System && in_conversation && !caps.supports_mid_system_message {
            return Err(InvalidRequest(
                "target does not accept system messages here".into(),
            ));
        }
        in_conversation |= !matches!(rendered.role, Role::System | Role::Developer);
        projected.push(rendered);
        if !seen.insert(message.id()) {
            return Err(InvalidRequest("duplicate message id in history".into()));
        }
        if let [Part::ToolResult(result)] = message.parts() {
            let name = pending
                .remove(&result.call_id)
                .ok_or_else(|| InvalidRequest("orphan or duplicate tool result".into()))?;
            if result.name.as_deref().is_some_and(|value| value != name) {
                return Err(InvalidRequest("tool name does not match call".into()));
            }
            continue;
        }
        if !pending.is_empty() {
            return Err(InvalidRequest(
                "tool results must immediately follow their calls".into(),
            ));
        }
        for part in message.parts() {
            if let Part::Native {
                protocol: source, ..
            } = part
                && *source != protocol
            {
                return Err(InvalidRequest(
                    "native block cannot be replayed across protocols".into(),
                ));
            }
        }
        for call in message.parts().iter().filter_map(Part::as_tool_call) {
            let prefix = if protocol == Protocol::Messages {
                "toolu"
            } else {
                "call"
            };
            let projected = || format!("{prefix}_{}", call.id);
            let mut wire_id = match &call.native {
                Some(native) if native.protocol == protocol => native.id.clone(),
                Some(_) => projected(),
                None => call.id.to_string(),
            };
            // 两个独立 Worker 可能各自收到相同的厂商 ID。首次出现保留，后续按本地键改写。
            if wire_ids.contains(&wire_id) {
                wire_id = projected();
            }
            if !wire_ids.insert(wire_id.clone()) || ids.insert(call.id.clone(), wire_id).is_some() {
                return Err(InvalidRequest("duplicate tool call id in history".into()));
            }
            pending.insert(&call.id, call.name.as_str());
        }
    }
    if !pending.is_empty() {
        return Err(InvalidRequest("missing tool result".into()));
    }
    Ok(Prepared {
        messages: projected,
        ids,
    })
}

/// Chat 和 Responses 没有独立的客户端函数失败标志，失败信息保留在工具通道内。
pub(crate) fn tool_output(result: &ToolResult) -> String {
    if result.is_error {
        json!({"is_error":true,"content":result.content}).to_string()
    } else {
        result.content.clone()
    }
}

/// 外部记录的调用 ID 仅在当前未闭合的批次内可见。导入只建立关联，不执行调用。
#[derive(Default)]
pub(super) struct History {
    messages: Vec<StandardMessage>,
    pending: HashMap<String, (ToolCallId, String)>,
}

impl History {
    pub fn push(&mut self, message: StandardMessage) -> Result<(), Error> {
        if !self.pending.is_empty() {
            return Err(Error::Protocol(
                "history interrupted before tool results".into(),
            ));
        }
        for call in message.tool_calls() {
            let key = call
                .native
                .as_ref()
                .ok_or_else(|| Error::Protocol("missing native call id".into()))?;
            self.pending
                .insert(key.id.clone(), (call.id.clone(), call.name.clone()));
        }
        self.messages.push(message);
        Ok(())
    }

    pub fn result(&mut self, key: &Value, content: &Value, is_error: bool) -> Result<(), Error> {
        let (id, name) = key
            .as_str()
            .and_then(|k| self.pending.remove(k))
            .ok_or_else(|| Error::Protocol("unknown or duplicate tool result in history".into()))?;
        let text = plain_text(content)?;
        self.messages.push(if is_error {
            StandardMessage::tool_error(id, name, text)
        } else {
            StandardMessage::tool_result(id, name, text)
        });
        Ok(())
    }

    pub fn finish<M: From<StandardMessage>>(self) -> Result<Vec<M>, Error> {
        if !self.pending.is_empty() {
            return Err(Error::Protocol("history has unresolved tool calls".into()));
        }
        Ok(self.messages.into_iter().map(M::from).collect())
    }
}

pub(super) fn plain_text(value: &Value) -> Result<String, Error> {
    if let Some(text) = value.as_str() {
        return Ok(text.into());
    }
    let unsupported = || Error::Protocol("history import expects text content".into());
    value
        .as_array()
        .filter(|parts| !parts.is_empty())
        .ok_or_else(unsupported)?
        .iter()
        .map(|part| match part["type"].as_str() {
            Some("text" | "input_text" | "output_text") => {
                part["text"].as_str().ok_or_else(unsupported)
            }
            _ => Err(unsupported()),
        })
        .collect()
}
