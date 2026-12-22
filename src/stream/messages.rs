//! 按 Messages 的块顺序还原完整响应。工具参数只在对应块结束时解析。
use super::Delta;
use crate::adapter::Error;
use serde_json::Value;

#[derive(Default)]
pub(super) struct MessagesStream {
    body: Value,
    block: Option<Value>,
    partial_json: Option<String>,
    stopped: bool,
}

impl MessagesStream {
    pub(super) fn push(&mut self, event: &Value) -> Result<Option<Delta>, Error> {
        let kind = event["type"].as_str().unwrap_or_default();
        let invalid = || Error::Protocol(format!("invalid Messages stream event: {kind}"));
        if self.stopped {
            return Err(invalid());
        }
        match kind {
            "ping" => {}
            "message_start" if self.body.is_null() => {
                let message = &event["message"];
                if !message["content"].as_array().is_some_and(Vec::is_empty)
                    || !message["stop_reason"].is_null()
                {
                    return Err(invalid());
                }
                self.body = message.clone();
            }
            "message_delta" if self.body.is_object() && self.block.is_none() => {
                // 仅更新允许变化的字段，避免 delta 改写已完成的内容或角色。
                for key in ["stop_reason", "stop_sequence", "stop_details"] {
                    if let Some(value) = event["delta"].get(key) {
                        self.body[key] = value.clone();
                    }
                }
                // usage 为累计值，保留 message_start 中已给出的输入统计。
                if let Some(usage) = event["usage"].as_object() {
                    if !self.body["usage"].is_object() {
                        self.body["usage"] = Value::Object(Default::default());
                    }
                    for (key, value) in usage {
                        self.body["usage"][key] = value.clone();
                    }
                }
            }
            "message_stop" if self.block.is_none() && self.body["stop_reason"].is_string() => {
                self.stopped = true;
            }
            "content_block_start" | "content_block_delta" | "content_block_stop"
                if self.body["stop_reason"].is_null() =>
            {
                let content = self
                    .body
                    .get_mut("content")
                    .and_then(Value::as_array_mut)
                    .ok_or_else(invalid)?;
                if event["index"].as_u64() != Some(content.len() as u64) {
                    return Err(invalid());
                }
                match kind {
                    "content_block_start"
                        if self.block.is_none() && event["content_block"].is_object() =>
                    {
                        self.block = Some(event["content_block"].clone());
                    }
                    "content_block_delta" => {
                        let block = self.block.as_mut().ok_or_else(invalid)?;
                        let delta = &event["delta"];
                        let key = match (block["type"].as_str(), delta["type"].as_str()) {
                            (Some("text"), Some("text_delta")) => "text",
                            (Some("thinking"), Some("thinking_delta")) => "thinking",
                            (Some("thinking"), Some("signature_delta")) => "signature",
                            (Some("tool_use"), Some("input_json_delta")) => {
                                let chunk = delta["partial_json"].as_str().ok_or_else(invalid)?;
                                self.partial_json.get_or_insert_default().push_str(chunk);
                                return Ok((!chunk.is_empty()).then(|| Delta::ToolArguments {
                                    index: content.len() as u64,
                                    fragment: chunk.into(),
                                }));
                            }
                            _ => return Err(invalid()),
                        };
                        let chunk = delta[key].as_str().ok_or_else(invalid)?;
                        if block[key].is_null() {
                            block[key] = Value::String(String::new());
                        }
                        let Value::String(buffer) = &mut block[key] else {
                            return Err(invalid());
                        };
                        buffer.push_str(chunk);
                        if key == "text" {
                            return Ok(Some(Delta::Text(chunk.into())));
                        }
                    }
                    "content_block_stop" => {
                        let mut block = self.block.take().ok_or_else(invalid)?;
                        if let Some(input) = self.partial_json.take().filter(|s| !s.is_empty()) {
                            block["input"] = serde_json::from_str(&input).map_err(|_| {
                                Error::Protocol("incomplete Messages tool input".into())
                            })?;
                        }
                        content.push(block);
                    }
                    _ => return Err(invalid()),
                }
            }
            _ => return Err(invalid()),
        }
        Ok(None)
    }

    pub(super) fn finish(self) -> Result<Value, Error> {
        if !self.stopped {
            return Err(Error::Protocol("stream ended before message_stop".into()));
        }
        Ok(self.body)
    }
}
