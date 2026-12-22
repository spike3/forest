//! Chat Completions 把正文和 tool_calls 分开放置，只能表示先正文、后调用。
use super::history::{History, Prepared, plain_text, tool_output, validate_history};
use crate::adapter::{Error, FinishReason, ModelAdapter, Request, Response, Usage};
use crate::message::{
    Message, Part, Protocol, ResourceRef, Role, StandardMessage, ToolCall, ToolCallId,
};
use crate::stream::StreamDecoder;
use serde_json::{Value, json};
use std::collections::HashMap;

#[derive(Debug, Default, Clone, Copy)]
pub struct ChatCompletionsAdapter;

impl<M: Message> ModelAdapter<M> for ChatCompletionsAdapter {
    fn protocol(&self) -> Protocol {
        Protocol::ChatCompletions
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
        } = validate_history(req, Protocol::ChatCompletions)?;
        let messages = rendered
            .iter()
            .map(|message| encode_message(message, &ids))
            .collect::<Result<Vec<_>, _>>()?;
        let mut body = json!({
            "model": req.model,
            "messages": messages,
            "max_completion_tokens": req.max_output_tokens,
        });
        if let Some(t) = req.temperature {
            body["temperature"] = json!(t);
        }
        if let Some(p) = req.top_p {
            body["top_p"] = json!(p);
        }
        if !req.stop.is_empty() {
            body["stop"] = json!(req.stop);
        }
        if !req.tools.is_empty() {
            body["tools"] = req
                .tools
                .iter()
                .map(|tool| {
                    json!({
                        "type":"function",
                        "function":{"name":tool.name.as_str(), "description":tool.description,
                            "parameters":tool.input_schema}
                    })
                })
                .collect();
        }
        Ok(body)
    }

    fn encode_stream(&self, request: &Request<M>) -> Result<Value, Error> {
        let mut body = self.encode(request)?;
        body["stream"] = true.into();
        body["stream_options"] = json!({"include_usage":true});
        Ok(body)
    }

    fn import_history(&self, rows: &[Value]) -> Result<Vec<M>, Error>
    where
        M: From<StandardMessage>,
    {
        let mut history = History::default();
        for row in rows {
            match row["role"].as_str() {
                Some("user") => {
                    history.push(StandardMessage::user(plain_text(&row["content"])?))?
                }
                Some("assistant") => {
                    let mut message = row.clone();
                    if !message["content"].is_null() {
                        message["content"] = plain_text(&row["content"])?.into();
                    }
                    let finish = if row["tool_calls"].as_array().is_some_and(|a| !a.is_empty()) {
                        "tool_calls"
                    } else {
                        "stop"
                    };
                    let decoded = ModelAdapter::<StandardMessage>::decode(
                        self,
                        &json!({"choices":[{"message":message,"finish_reason":finish}]}),
                    )?;
                    history.push(decoded.message)?;
                }
                Some("tool") => history.result(&row["tool_call_id"], &row["content"], false)?,
                _ => {
                    return Err(Error::Protocol(
                        "expected a Chat conversation row without instructions".into(),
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
        use Error::Protocol as Invalid;
        let choice = body["choices"]
            .as_array()
            .filter(|items| items.len() == 1)
            .and_then(|items| items.first())
            .ok_or_else(|| Invalid("expected exactly one chat choice".into()))?;
        let raw = &choice["message"];
        if raw["role"] != "assistant" || !raw["audio"].is_null() || !raw["function_call"].is_null()
        {
            return Err(Invalid("unsupported chat assistant message".into()));
        }
        let mut finish_reason = match choice["finish_reason"].as_str() {
            Some("stop") => FinishReason::Stop,
            Some("tool_calls") => FinishReason::ToolUse,
            Some("length") => FinishReason::Length,
            Some("content_filter") => FinishReason::Refusal,
            _ => return Err(Invalid("unknown or missing chat finish_reason".into())),
        };
        let mut parts = vec![];
        if !raw["content"].is_null() {
            let s = raw["content"]
                .as_str()
                .ok_or_else(|| Invalid("expected chat text".into()))?;
            if !s.is_empty() {
                parts.push(if finish_reason == FinishReason::Refusal {
                    Part::Refusal(s.into())
                } else {
                    Part::Text(s.into())
                });
            }
        }
        if !raw["refusal"].is_null() {
            let refusal = raw["refusal"]
                .as_str()
                .ok_or_else(|| Invalid("invalid chat refusal".into()))?;
            parts.push(Part::Refusal(refusal.into()));
            finish_reason = FinishReason::Refusal;
        }
        if finish_reason == FinishReason::Refusal && parts.is_empty() {
            parts.push(Part::Refusal(String::new()));
        }
        if !raw["tool_calls"].is_null() {
            let calls = raw["tool_calls"]
                .as_array()
                .ok_or_else(|| Invalid("expected tool_calls array".into()))?;
            for call in calls {
                if finish_reason != FinishReason::ToolUse || call["type"] != "function" {
                    return Err(Invalid("incomplete or unsupported chat tool call".into()));
                }
                let field = |path: &str| {
                    call.pointer(path)
                        .and_then(Value::as_str)
                        .ok_or_else(|| Invalid(format!("missing tool call {path}")))
                };
                let arguments = serde_json::from_str(field("/function/arguments")?)
                    .map_err(|e| Invalid(format!("invalid chat arguments: {e}")))?;
                parts.push(Part::ToolCall(ToolCall::from_wire(
                    Protocol::ChatCompletions,
                    field("/id")?,
                    field("/function/name")?,
                    arguments,
                )));
            }
        }
        let message = StandardMessage::new(Role::Assistant, parts);
        message.validate().map_err(Invalid)?;
        if finish_reason == FinishReason::ToolUse && message.tool_calls().next().is_none() {
            return Err(Invalid("tool_calls finish without calls".into()));
        }
        Ok(Response {
            id: body["id"].as_str().map(str::to_owned),
            message: M::from(message),
            finish_reason,
            usage: openai_usage(&body["usage"]),
            provider_meta: json!({"model":body["model"]}),
        })
    }
}

fn encode_message(
    m: &crate::render::RenderedMessage<'_>,
    ids: &HashMap<ToolCallId, String>,
) -> Result<Value, Error> {
    match m.role {
        Role::System | Role::Developer => {
            let text = m
                .parts
                .iter()
                .filter_map(|p| match p {
                    Part::Text(s) => Some(s.as_str()),
                    _ => None,
                })
                .collect::<String>();
            Ok(json!({"role":m.role,"content":text}))
        }
        Role::User => {
            if let [Part::Text(text)] = m.parts.as_ref() {
                return Ok(json!({"role":"user","content":text}));
            }
            let content = m
                .parts
                .iter()
                .map(user_part)
                .collect::<Result<Vec<_>, _>>()?;
            Ok(json!({"role":"user","content":content}))
        }
        Role::Tool => {
            let [Part::ToolResult(r)] = m.parts.as_ref() else {
                return Err(Error::InvalidRequest("missing tool result".into()));
            };
            Ok(json!({"role":"tool", "tool_call_id":ids[&r.call_id], "content":tool_output(r)}))
        }
        Role::Assistant => {
            let mut calls = Vec::new();
            let mut text = String::new();
            let mut refusal = None;
            for part in m.parts.as_ref() {
                match part {
                    Part::Text(s) if calls.is_empty() && refusal.is_none() => text.push_str(s),
                    Part::Refusal(s) if calls.is_empty() && refusal.is_none() => refusal = Some(s),
                    Part::ToolCall(c) => calls.push(json!({
                        "id":ids[&c.id],"type":"function",
                        "function":{"name":c.name.as_str(),"arguments":c.arguments.to_string()}
                    })),
                    _ => {
                        return Err(Error::InvalidRequest(
                            "Chat cannot preserve this assistant part or its order".into(),
                        ));
                    }
                }
            }
            let mut message = json!({"role":"assistant","content":null});
            if !text.is_empty() || (calls.is_empty() && refusal.is_none()) {
                message["content"] = text.into();
            }
            if !calls.is_empty() {
                message["tool_calls"] = calls.into();
            }
            if let Some(s) = refusal {
                message["refusal"] = json!(s);
            }
            Ok(message)
        }
    }
}

fn user_part(part: &Part) -> Result<Value, Error> {
    Ok(match part {
        Part::Text(s) => json!({"type":"text","text":s}),
        Part::Image(ResourceRef::Url(url)) => json!({"type":"image_url","image_url":{"url":url}}),
        Part::Image(ResourceRef::Base64 { media_type, data })
            if media_type.starts_with("image/") =>
        {
            json!({"type":"image_url","image_url":{"url":format!("data:{media_type};base64,{data}")}})
        }
        Part::File(ResourceRef::FileId(id)) => json!({"type":"file","file":{"file_id":id}}),
        Part::File(ResourceRef::Base64 { media_type, data }) if media_type == "application/pdf" => {
            json!({"type":"file","file":{"filename":"file.pdf","file_data":format!("data:{media_type};base64,{data}")}})
        }
        Part::Audio(ResourceRef::Base64 { media_type, data }) => {
            let format = match media_type.as_str() {
                "audio/wav" => "wav",
                "audio/mp3" | "audio/mpeg" => "mp3",
                _ => {
                    return Err(Error::InvalidRequest("expected WAV or MP3 audio".into()));
                }
            };
            json!({"type":"input_audio","input_audio":{"format":format,"data":data}})
        }
        _ => {
            return Err(Error::InvalidRequest("unsupported Chat input part".into()));
        }
    })
}

fn openai_usage(u: &Value) -> Usage {
    let input = u["prompt_tokens"].as_u64();
    let output = u["completion_tokens"].as_u64();
    let input_tokens = input.unwrap_or_default();
    let output_tokens = output.unwrap_or_default();
    Usage {
        input_tokens,
        output_tokens,
        total_tokens: u["total_tokens"]
            .as_u64()
            .unwrap_or_else(|| input_tokens.saturating_add(output_tokens)),
        cached_input_tokens: u["prompt_tokens_details"]["cached_tokens"].as_u64(),
        reasoning_tokens: u["completion_tokens_details"]["reasoning_tokens"].as_u64(),
        incomplete: input.is_none() || output.is_none(),
        ..Default::default()
    }
}
