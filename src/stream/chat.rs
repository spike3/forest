use super::Delta;
use crate::adapter::Error;
use serde_json::{Value, json};
use std::collections::BTreeMap;

#[derive(Default)]
struct CallDelta {
    id: String,
    name: String,
    arguments: String,
}

#[derive(Default)]
pub(super) struct ChatStream {
    id: Option<String>,
    text: String,
    refusal: String,
    calls: BTreeMap<u64, CallDelta>,
    usage: Value,
    finish: Option<String>,
}

impl ChatStream {
    pub(super) fn push(&mut self, event: &Value, out: &mut Vec<Delta>) -> Result<(), Error> {
        let invalid = || Error::Protocol("invalid chat stream chunk".into());
        if let Some(id) = event["id"].as_str() {
            if self.id.as_deref().is_some_and(|prev| prev != id) {
                return Err(invalid());
            }
            self.id.get_or_insert_with(|| id.into());
        }
        if !event["usage"].is_null() {
            self.usage = event["usage"].clone();
        }
        let choices = event["choices"].as_array().ok_or_else(invalid)?;
        if choices.is_empty() {
            return Ok(());
        }
        if choices.len() != 1
            || choices[0]["index"].as_u64().unwrap_or(0) != 0
            || self.finish.is_some()
        {
            return Err(invalid());
        }
        let delta = &choices[0]["delta"];
        if (!delta["role"].is_null() && delta["role"] != "assistant")
            || !delta["function_call"].is_null()
            || !delta["audio"].is_null()
        {
            return Err(invalid());
        }
        for (key, buffer) in [("content", &mut self.text), ("refusal", &mut self.refusal)] {
            if !delta[key].is_null() {
                let s = delta[key].as_str().ok_or_else(invalid)?;
                if s.is_empty() {
                    continue;
                }
                buffer.push_str(s);
                out.push(if key == "refusal" {
                    Delta::Refusal(s.into())
                } else {
                    Delta::Text(s.into())
                });
            }
        }
        if !delta["tool_calls"].is_null() {
            for call in delta["tool_calls"].as_array().ok_or_else(invalid)? {
                let index = call["index"].as_u64().ok_or_else(invalid)?;
                if !call["type"].is_null() && call["type"] != "function" {
                    return Err(invalid());
                }
                let slot = self.calls.entry(index).or_default();
                for (value, buffer) in [
                    (&call["id"], &mut slot.id),
                    (&call["function"]["name"], &mut slot.name),
                ] {
                    if !value.is_null() {
                        buffer.push_str(value.as_str().ok_or_else(invalid)?);
                    }
                }
                let args = &call["function"]["arguments"];
                if !args.is_null() {
                    let fragment = args.as_str().ok_or_else(invalid)?;
                    slot.arguments.push_str(fragment);
                    if !fragment.is_empty() {
                        out.push(Delta::ToolArguments {
                            index,
                            fragment: fragment.into(),
                        });
                    }
                }
            }
        }
        self.finish = choices[0]["finish_reason"].as_str().map(str::to_owned);
        Ok(())
    }

    pub(super) fn finish(self) -> Result<Value, Error> {
        let finish = self
            .finish
            .ok_or_else(|| Error::Protocol("chat stream ended without finish_reason".into()))?;
        let mut message = json!({"role":"assistant","content":self.text});
        if !self.refusal.is_empty() {
            message["refusal"] = self.refusal.into();
        }
        let mut calls = vec![];
        for (index, call) in self.calls {
            if index != calls.len() as u64 {
                return Err(Error::Protocol("missing tool call fragment".into()));
            }
            calls.push(json!({"type":"function","id":call.id,"function":{"name":call.name,"arguments":call.arguments}}));
        }
        if !calls.is_empty() {
            message["tool_calls"] = calls.into();
        }
        Ok(
            json!({"id":self.id,"usage":self.usage,"choices":[{"message":message,"finish_reason":finish}]}),
        )
    }
}
