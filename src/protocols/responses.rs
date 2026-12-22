//! Responses 的一次 output 可混排多条助手消息、推理项和函数调用。
//! Transcript 只保存一条有序 StandardMessage，回放时按原顺序展开成 input items。
use super::history::{History, Prepared, plain_text, tool_output, validate_history};
use crate::adapter::{Error, FinishReason, ModelAdapter, Request, Response, Usage};
use crate::message::{Message, Part, Protocol, ResourceRef, Role, StandardMessage, ToolCall};
use crate::stream::StreamDecoder;
use serde_json::{Map, Value, json};

#[derive(Debug, Default, Clone, Copy)]
pub struct ResponsesAdapter;

impl ResponsesAdapter {
    /// 给外部 Harness 注入历史时只生成 input 数组，不伪造一次模型调用。
    pub fn encode_input<M: Message>(
        &self,
        messages: &[M],
        rendering: &crate::RenderConfig,
    ) -> Result<Vec<Value>, Error> {
        encode_items(super::history::prepare(
            messages,
            rendering,
            Protocol::Responses,
        )?)
    }
}

fn encode_items(
    Prepared {
        messages: rendered,
        ids,
    }: Prepared<'_>,
) -> Result<Vec<Value>, Error> {
    let mut input = vec![];
    for message in &rendered {
        let role = match message.role {
            Role::System => "system",
            Role::Developer => "developer",
            Role::User => "user",
            Role::Assistant | Role::Tool => {
                let mut cursor = 0;
                while cursor < message.parts.len() {
                    let info = &message
                        .original
                        .metadata()
                        .get("responses_items")
                        .unwrap_or(&Value::Null)[cursor.to_string()];
                    let part = &message.parts[cursor];
                    let item = match part {
                        Part::Text(_) | Part::Refusal(_) => {
                            let (mut item, len) = assistant_item(&message.parts[cursor..], info)?;
                            if item.get("phase").is_none()
                                && let Some(phase) = message
                                    .original
                                    .metadata()
                                    .get("phase")
                                    .and_then(Value::as_str)
                                && matches!(phase, "commentary" | "partial_answer" | "final_answer")
                            {
                                item["phase"] = phase.into();
                            }
                            cursor += len;
                            input.push(item);
                            continue;
                        }
                        Part::ToolCall(call) => {
                            let mut item = json!({
                                "type":"function_call", "call_id":ids[&call.id],
                                "name":call.name.as_str(), "arguments":call.arguments.to_string()
                            });
                            if let Some(id) = info["id"].as_str()
                                && call
                                    .native
                                    .as_ref()
                                    .is_some_and(|key| key.id == ids[&call.id])
                            {
                                item["id"] = id.into();
                            }
                            item
                        }
                        Part::ToolResult(result) => json!({
                            "type":"function_call_output", "call_id":ids[&result.call_id],
                            "output":tool_output(result)
                        }),
                        Part::Native {
                            protocol: Protocol::Responses,
                            value,
                        } if value["type"] == "reasoning" => value.clone(),
                        _ => {
                            return Err(Error::InvalidRequest(
                                "unsupported Responses history item".into(),
                            ));
                        }
                    };
                    input.push(item);
                    cursor += 1;
                }
                continue;
            }
        };
        let content = message
            .parts
            .iter()
            .map(input_part)
            .collect::<Result<Vec<_>, _>>()?;
        input.push(json!({"type":"message", "role":role, "content":content}));
    }
    Ok(input)
}

impl<M: Message> ModelAdapter<M> for ResponsesAdapter {
    fn protocol(&self) -> Protocol {
        Protocol::Responses
    }

    fn stream(&self) -> StreamDecoder<'_, M>
    where
        M: From<StandardMessage>,
    {
        StreamDecoder::new(self)
    }

    fn encode(&self, req: &Request<M>) -> Result<Value, Error> {
        let history = validate_history(req, Protocol::Responses)?;
        if !req.stop.is_empty() {
            return Err(Error::InvalidRequest(
                "Responses does not support stop sequences".into(),
            ));
        }
        let input = encode_items(history)?;
        let mut body = json!({
            "model":req.model, "input":input,
            "max_output_tokens":req.max_output_tokens,
        });
        if let Some(t) = req.temperature {
            body["temperature"] = json!(t);
        }
        if let Some(p) = req.top_p {
            body["top_p"] = json!(p);
        }
        if !req.tools.is_empty() {
            body["tools"] = req.tools.iter().map(|tool| json!({
                "type":"function", "name":tool.name.as_str(), "description":tool.description,
                "parameters":tool.input_schema, "strict":false
            })).collect();
        }
        Ok(body)
    }

    fn import_history(&self, rows: &[Value]) -> Result<Vec<M>, Error>
    where
        M: From<StandardMessage>,
    {
        let mut history = History::default();
        // 扁平 input 没有模型调用边界。连续的助手消息、推理项和函数调用视作同一轮。
        let mut rows = rows.iter().peekable();
        while let Some(row) = rows.peek() {
            if row["type"] == "function_call_output" {
                history.result(&row["call_id"], &row["output"], false)?;
                rows.next();
            } else if row["role"] == "user" && (row["type"].is_null() || row["type"] == "message") {
                history.push(StandardMessage::user(plain_text(&row["content"])?))?;
                rows.next();
            } else {
                let mut output = vec![];
                while let Some(item) = rows.peek() {
                    if matches!(item["type"].as_str(), Some("function_call" | "reasoning")) {
                        output.push((*item).clone());
                    } else if item["role"] == "assistant"
                        && (item["type"].is_null() || item["type"] == "message")
                    {
                        let mut normalized = (*item).clone();
                        normalized["type"] = "message".into();
                        if !item["content"].as_array().is_some_and(|parts| {
                            parts.iter().all(|p| {
                                matches!(p["type"].as_str(), Some("output_text" | "refusal"))
                            })
                        }) {
                            normalized["content"] = json!([{"type":"output_text","text":plain_text(&item["content"])?}]);
                        }
                        output.push(normalized);
                    } else {
                        break;
                    }
                    rows.next();
                }
                if output.is_empty() {
                    return Err(Error::Protocol(
                        "unresolved or unsupported Responses input item".into(),
                    ));
                }
                history.push(
                    ModelAdapter::<StandardMessage>::decode(
                        self,
                        &json!({"status":"completed","output":output}),
                    )?
                    .message,
                )?;
            }
        }
        history.finish()
    }

    fn decode(&self, body: &Value) -> Result<Response<M>, Error>
    where
        M: From<StandardMessage>,
    {
        let mut finish = match body["status"].as_str() {
            Some("completed") if body["error"].is_null() => FinishReason::Stop,
            Some("incomplete") => match body["incomplete_details"]["reason"].as_str() {
                Some("max_output_tokens") => FinishReason::Length,
                Some("content_filter") => FinishReason::Refusal,
                _ => {
                    return Err(Error::Protocol("unknown incomplete response reason".into()));
                }
            },
            _ => {
                return Err(Error::Protocol(
                    "Responses request failed or is not final".into(),
                ));
            }
        };
        let output = body["output"]
            .as_array()
            .ok_or_else(|| Error::Protocol("missing Responses output".into()))?;
        let mut parts = vec![];
        let mut items = Map::new();
        for item in output {
            let start = parts.len().to_string();
            let status = item["status"].as_str();
            let kind = item["type"].as_str();
            let partial_text = status == Some("incomplete")
                && kind == Some("message")
                && body["status"] == "incomplete";
            if !item["status"].is_null() && status != Some("completed") && !partial_text {
                return Err(Error::Protocol("unfinished Responses output item".into()));
            }
            match kind {
                Some("message") if item["role"] == "assistant" => {
                    let content = item["content"]
                        .as_array()
                        .filter(|c| !c.is_empty())
                        .ok_or_else(|| Error::Protocol("empty assistant item".into()))?;
                    let mut annotations = Vec::with_capacity(content.len());
                    for block in content {
                        parts.push(match block["type"].as_str() {
                            Some("output_text") if finish == FinishReason::Refusal => {
                                Part::Refusal(field(block, "text")?.into())
                            }
                            Some("output_text") => Part::Text(field(block, "text")?.into()),
                            Some("refusal") => {
                                finish = FinishReason::Refusal;
                                Part::Refusal(field(block, "refusal")?.into())
                            }
                            _ => {
                                return Err(Error::Protocol(
                                    "unsupported Responses content block".into(),
                                ));
                            }
                        });
                        annotations.push(&block["annotations"]);
                    }
                    // 只保留回放所需的边界和附属字段，不再复制正文。
                    let phase = &item["phase"];
                    if !phase.is_null()
                        && !matches!(phase.as_str(), Some("commentary" | "final_answer"))
                    {
                        return Err(Error::Protocol("unknown assistant phase".into()));
                    }
                    items.insert(
                        start,
                        json!({"id":item["id"], "phase":phase, "status":status,
                        "len":content.len(), "annotations":annotations}),
                    );
                }
                Some("function_call") => {
                    if body["status"] != "completed" || !item["namespace"].is_null() {
                        return Err(Error::Protocol(
                            "incomplete or namespaced function call".into(),
                        ));
                    }
                    let args = serde_json::from_str(field(item, "arguments")?)
                        .map_err(|e| Error::Protocol(format!("invalid function arguments: {e}")))?;
                    parts.push(Part::ToolCall(ToolCall::from_wire(
                        Protocol::Responses,
                        field(item, "call_id")?,
                        field(item, "name")?,
                        args,
                    )));
                    if let Some(id) = item["id"].as_str() {
                        items.insert(start, json!({"id":id}));
                    }
                    finish = FinishReason::ToolUse;
                }
                Some("reasoning") => parts.push(Part::Native {
                    protocol: Protocol::Responses,
                    value: item.clone(),
                }),
                _ => {
                    return Err(Error::Protocol("unsupported Responses output item".into()));
                }
            }
        }
        if parts.iter().all(|p| matches!(p, Part::Native { .. })) {
            return Err(Error::Protocol("no visible output or function call".into()));
        }
        let mut message = StandardMessage::new(Role::Assistant, parts);
        if !items.is_empty() {
            message
                .metadata
                .insert("responses_items".into(), Value::Object(items));
        }
        message.validate().map_err(Error::Protocol)?;
        let u = &body["usage"];
        let input = u["input_tokens"].as_u64().unwrap_or(0);
        let output = u["output_tokens"].as_u64().unwrap_or(0);
        Ok(Response {
            id: body["id"].as_str().map(String::from),
            message: M::from(message),
            finish_reason: finish,
            usage: Usage {
                input_tokens: input,
                output_tokens: output,
                total_tokens: u["total_tokens"]
                    .as_u64()
                    .unwrap_or_else(|| input.saturating_add(output)),
                cached_input_tokens: u["input_tokens_details"]["cached_tokens"].as_u64(),
                reasoning_tokens: u["output_tokens_details"]["reasoning_tokens"].as_u64(),
                incomplete: !u["input_tokens"].is_u64() || !u["output_tokens"].is_u64(),
                ..Default::default()
            },
            provider_meta: json!({"model":body["model"]}),
        })
    }
}

fn field<'a>(value: &'a Value, key: &str) -> Result<&'a str, Error> {
    value[key]
        .as_str()
        .ok_or_else(|| Error::Protocol(format!("missing Responses {key}")))
}

fn input_part(part: &Part) -> Result<Value, Error> {
    Ok(match part {
        Part::Text(text) => json!({"type":"input_text","text":text}),
        Part::Image(source) => {
            let mut image = json!({"type":"input_image","detail":"auto"});
            match source {
                ResourceRef::Resource(id) => return Err(Error::UnresolvedResource(id.clone())),
                ResourceRef::Url(url) => image["image_url"] = url.as_str().into(),
                ResourceRef::Base64 { media_type, data } => {
                    image["image_url"] = format!("data:{media_type};base64,{data}").into()
                }
                ResourceRef::FileId(id) => image["file_id"] = id.as_str().into(),
            }
            image
        }
        Part::File(ResourceRef::Url(url)) => json!({"type":"input_file","file_url":url}),
        Part::File(ResourceRef::FileId(id)) => json!({"type":"input_file","file_id":id}),
        Part::File(ResourceRef::Base64 { media_type, data }) if media_type == "application/pdf" => {
            json!({"type":"input_file","filename":"file.pdf","file_data":format!("data:{media_type};base64,{data}")})
        }
        _ => {
            return Err(Error::InvalidRequest(
                "unsupported Responses input part".into(),
            ));
        }
    })
}

/// 带原生 ID 时复原 output message。其他协议转入的普通助手文本使用 easy input。
fn assistant_item(parts: &[Part], info: &Value) -> Result<(Value, usize), Error> {
    let len = info["len"].as_u64().unwrap_or(1) as usize;
    let invalid = || Error::InvalidRequest("invalid Responses message boundary".into());
    let group = parts
        .get(..len)
        .filter(|g| !g.is_empty())
        .ok_or_else(invalid)?;
    let mut item = json!({"type":"message","role":"assistant"});
    if let Some(phase) = info["phase"].as_str() {
        item["phase"] = phase.into();
    }
    if let Some(id) = info["id"].as_str() {
        item["id"] = id.into();
        item["status"] = info["status"].as_str().unwrap_or("completed").into();
        let mut content = vec![];
        for (i, part) in group.iter().enumerate() {
            content.push(match part {
                Part::Text(text) => {
                    let annotations = info["annotations"][i]
                        .as_array()
                        .map(Vec::as_slice)
                        .unwrap_or_default();
                    json!({"type":"output_text", "text":text,"annotations":annotations})
                }
                Part::Refusal(text) => json!({"type":"refusal","refusal":text}),
                _ => return Err(invalid()),
            });
        }
        item["content"] = Value::Array(content);
    } else {
        let mut text = String::new();
        for part in group {
            match part {
                Part::Text(t) => text.push_str(t),
                Part::Refusal(_) => {
                    return Err(Error::InvalidRequest(
                        "Responses refusal replay requires a native message id".into(),
                    ));
                }
                _ => return Err(invalid()),
            }
        }
        item["content"] = text.into();
    }
    Ok((item, len))
}
