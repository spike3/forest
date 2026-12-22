//! Anthropic Messages（2026-10-21）。只在协议边界把工具结果折叠到 user 内容块。
use super::history::{History, Prepared, plain_text, validate_history};
use crate::adapter::{Error, FinishReason, ModelAdapter, Request, Response, Usage};
use crate::message::{Message, Part, Protocol, ResourceRef, Role, StandardMessage, ToolCall};
use crate::stream::StreamDecoder;
use serde_json::{Value, json};

#[derive(Debug, Default, Clone, Copy)]
pub struct MessagesAdapter;

impl<M: Message> ModelAdapter<M> for MessagesAdapter {
    fn protocol(&self) -> Protocol {
        Protocol::Messages
    }

    fn stream(&self) -> StreamDecoder<'_, M>
    where
        M: From<StandardMessage>,
    {
        StreamDecoder::new(self)
    }

    fn encode(&self, req: &Request<M>) -> Result<Value, Error> {
        let Prepared {
            messages: rendered,
            ids,
        } = validate_history(req, Protocol::Messages)?;
        if req.temperature.is_some() || req.top_p.is_some() {
            return Err(Error::InvalidRequest(
                "Messages 2026-10-21 does not accept temperature or top_p".into(),
            ));
        }
        let mut system = Vec::new();
        let mut messages = Vec::new();
        // 连续工具结果和可选的下一条用户消息组成同一轮，先回传所有结果。
        // 只将 Tool → Tool / User 合组，避免吞掉后面的普通用户轮次。
        for group in rendered.chunk_by(|left, right| {
            left.role == Role::Tool && matches!(right.role, Role::Tool | Role::User)
        }) {
            let role = match group[0].role {
                Role::System if messages.is_empty() => "system",
                Role::System if messages.last().is_some_and(|m: &Value| m["role"] == "user") => {
                    "system"
                }
                Role::System | Role::Developer => {
                    return Err(Error::InvalidRequest(
                        "mid-conversation instructions must follow a user turn".into(),
                    ));
                }
                Role::User | Role::Tool => "user",
                Role::Assistant => "assistant",
            };
            let mut blocks = Vec::new();
            for part in group.iter().flat_map(|message| message.parts.iter()) {
                blocks.push(match part {
                    Part::Text(text) | Part::Refusal(text) => json!({"type":"text","text":text}),
                    Part::ToolCall(call) => json!({
                        "type":"tool_use","id":ids[&call.id],"name":call.name.as_str(),
                        "input":call.arguments,
                    }),
                    Part::ToolResult(result) => json!({
                        "type":"tool_result","tool_use_id":ids[&result.call_id],
                        "content":result.content,"is_error":result.is_error,
                    }),
                    Part::Image(source) => media_block("image", source)?,
                    Part::File(source) => media_block("document", source)?,
                    Part::Native {
                        protocol: Protocol::Messages,
                        value,
                    } if is_thinking(value) => value.clone(),
                    Part::Audio(_) | Part::Native { .. } => {
                        return Err(Error::InvalidRequest(
                            "unsupported audio or native block in Messages".into(),
                        ));
                    }
                });
            }
            if role == "system" && messages.is_empty() {
                system.extend(blocks);
            } else {
                messages.push(json!({"role":role,"content":blocks}));
            }
        }
        if messages.is_empty() {
            return Err(Error::InvalidRequest(
                "Messages requires a conversation and positive max_tokens".into(),
            ));
        }
        let mut body = json!({
            "model":req.model,
            "max_tokens":req.max_output_tokens,
            "messages":messages,
        });
        if !system.is_empty() {
            body["system"] = Value::Array(system);
        }
        if !req.stop.is_empty() {
            body["stop_sequences"] = json!(req.stop);
        }
        if !req.tools.is_empty() {
            body["tools"] = req
                .tools
                .iter()
                .map(|tool| {
                    json!({
                        "name":tool.name.as_str(),"description":tool.description,
                        "input_schema":tool.input_schema,
                    })
                })
                .collect();
        }
        Ok(body)
    }

    fn import_history(&self, rows: &[Value]) -> Result<Vec<M>, Error>
    where
        M: From<StandardMessage>,
    {
        let mut history = History::default();
        for row in rows {
            match (row["role"].as_str(), &row["content"]) {
                (Some("user"), Value::Array(blocks)) if !blocks.is_empty() => {
                    let mut texts = vec![];
                    for block in blocks {
                        if block["type"] == "tool_result" && texts.is_empty() {
                            let error = match block.get("is_error") {
                                None => false,
                                Some(Value::Bool(flag)) => *flag,
                                _ => {
                                    return Err(Error::Protocol(
                                        "invalid tool_result.is_error".into(),
                                    ));
                                }
                            };
                            history.result(&block["tool_use_id"], &block["content"], error)?;
                        } else if block["type"] == "text" {
                            texts.push(block.clone());
                        } else {
                            return Err(Error::Protocol(
                                "unexpected or misplaced Messages user block".into(),
                            ));
                        }
                    }
                    if !texts.is_empty() {
                        history.push(StandardMessage::user(plain_text(&Value::Array(texts))?))?;
                    }
                }
                (Some("user"), Value::String(text)) => history.push(StandardMessage::user(text))?,
                (Some("assistant"), Value::String(text)) => {
                    history.push(StandardMessage::assistant(text))?
                }
                (Some("assistant"), Value::Array(blocks)) if !blocks.is_empty() => {
                    let stop = if blocks.iter().any(|b| b["type"] == "tool_use") {
                        "tool_use"
                    } else {
                        "end_turn"
                    };
                    history.push(
                        ModelAdapter::<StandardMessage>::decode(
                            self,
                            &json!({"role":"assistant","content":blocks,"stop_reason":stop}),
                        )?
                        .message,
                    )?;
                }
                _ => {
                    return Err(Error::Protocol(
                        "unsupported Messages history role or content".into(),
                    ));
                }
            }
        }
        history.finish()
    }

    fn decode(&self, body: &Value) -> Result<Response<M>, Error>
    where
        M: From<StandardMessage>,
    {
        if body["role"] != "assistant" || body.get("type").is_some_and(|kind| kind != "message") {
            return Err(Error::Protocol(
                "expected a Messages assistant response".into(),
            ));
        }
        let finish_reason = match body["stop_reason"].as_str() {
            Some("end_turn" | "stop_sequence") => FinishReason::Stop,
            Some("tool_use") => FinishReason::ToolUse,
            Some("max_tokens" | "model_context_window_exceeded") => FinishReason::Length,
            Some("refusal") => FinishReason::Refusal,
            _ => {
                return Err(Error::Protocol(
                    "unsupported or missing Messages stop_reason".into(),
                ));
            }
        };
        let blocks = body["content"]
            .as_array()
            .ok_or_else(|| Error::Protocol("missing Messages content array".into()))?;
        let mut parts = Vec::with_capacity(blocks.len());
        for block in blocks {
            let string = |key: &str| {
                block[key]
                    .as_str()
                    .ok_or_else(|| Error::Protocol(format!("missing Messages block.{key}")))
            };
            parts.push(match string("type")? {
                "text" if finish_reason == FinishReason::Refusal => {
                    Part::Refusal(string("text")?.into())
                }
                "text" => Part::Text(string("text")?.into()),
                "tool_use" if finish_reason == FinishReason::ToolUse => {
                    Part::ToolCall(ToolCall::from_wire(
                        Protocol::Messages,
                        string("id")?,
                        string("name")?,
                        block["input"].clone(),
                    ))
                }
                "tool_use" => {
                    return Err(Error::Protocol(
                        "cannot execute an incomplete or non-tool Messages turn".into(),
                    ));
                }
                _ if is_thinking(block) => Part::Native {
                    protocol: Protocol::Messages,
                    value: block.clone(),
                },
                _ => {
                    return Err(Error::Protocol("unsupported Messages content block".into()));
                }
            });
        }
        // 空 end_turn 和空 refusal 都是合法的完成状态，保留其区别。
        if parts.is_empty() {
            match finish_reason {
                FinishReason::Stop => parts.push(Part::Text(String::new())),
                FinishReason::Refusal => parts.push(Part::Refusal(String::new())),
                _ => {}
            }
        }
        let message = StandardMessage::new(Role::Assistant, parts);
        message.validate().map_err(Error::Protocol)?;
        if finish_reason == FinishReason::ToolUse && message.tool_calls().next().is_none() {
            return Err(Error::Protocol(
                "stop_reason tool_use without a tool call".into(),
            ));
        }
        Ok(Response {
            id: body["id"].as_str().map(str::to_owned),
            message: M::from(message),
            finish_reason,
            usage: usage(&body["usage"]),
            provider_meta: json!({
                "stop_reason":body["stop_reason"],
                "stop_sequence":body["stop_sequence"],
                "stop_details":body["stop_details"],
            }),
        })
    }
}

fn media_block(kind: &str, source: &ResourceRef) -> Result<Value, Error> {
    let source = match source {
        ResourceRef::Resource(id) => return Err(Error::UnresolvedResource(id.clone())),
        ResourceRef::Url(url) => json!({"type":"url","url":url}),
        ResourceRef::FileId(id) => json!({"type":"file","file_id":id}),
        ResourceRef::Base64 { media_type, data }
            if matches!(
                (kind, media_type.as_str()),
                (
                    "image",
                    "image/png" | "image/jpeg" | "image/webp" | "image/gif"
                ) | ("document", "application/pdf")
            ) =>
        {
            json!({"type":"base64","media_type":media_type,"data":data})
        }
        ResourceRef::Base64 { .. } => {
            return Err(Error::InvalidRequest(format!(
                "unsupported Messages {kind} media type"
            )));
        }
    };
    Ok(json!({"type":kind,"source":source}))
}

// 保留签名与原始块顺序。禁止原生块绕过 ToolCall 的 ID 和配对校验。
fn is_thinking(block: &Value) -> bool {
    match block["type"].as_str() {
        Some("thinking") => block["thinking"].is_string() && block["signature"].is_string(),
        Some("redacted_thinking") => block["data"].is_string(),
        _ => false,
    }
}

fn usage(raw: &Value) -> Usage {
    // Messages 的 input_tokens 仅含未缓存的输入，读写缓存需另计。
    let cached = raw["cache_read_input_tokens"].as_u64();
    let written = raw["cache_creation_input_tokens"].as_u64();
    let input = raw["input_tokens"].as_u64();
    let output = raw["output_tokens"].as_u64();
    let input_tokens = input
        .unwrap_or_default()
        .saturating_add(cached.unwrap_or_default())
        .saturating_add(written.unwrap_or_default());
    let output_tokens = output.unwrap_or_default();
    Usage {
        input_tokens,
        output_tokens,
        total_tokens: input_tokens.saturating_add(output_tokens),
        cached_input_tokens: cached,
        cache_write_tokens: written,
        reasoning_tokens: raw["output_tokens_details"]["thinking_tokens"].as_u64(),
        incomplete: input.is_none() || output.is_none(),
    }
}
