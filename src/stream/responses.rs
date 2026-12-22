use super::{Delta, invalid_stream};
use crate::adapter::Error;
use serde_json::Value;

// Responses 终态包含完整 output，之前的增量不能重复写入消息。
pub(super) fn push(body: &mut Option<Value>, mut event: Value) -> Result<Option<Delta>, Error> {
    if body.is_some() {
        return Err(invalid_stream());
    }
    let text = || {
        event["delta"]
            .as_str()
            .map(str::to_owned)
            .ok_or_else(invalid_stream)
    };
    let delta = match event["type"].as_str().ok_or_else(invalid_stream)? {
        "response.output_text.delta" => Delta::Text(text()?),
        "response.refusal.delta" => Delta::Refusal(text()?),
        "response.function_call_arguments.delta" => Delta::ToolArguments {
            index: event["output_index"].as_u64().ok_or_else(invalid_stream)?,
            fragment: text()?,
        },
        "response.completed" | "response.incomplete" => {
            let status = if event["type"] == "response.completed" {
                "completed"
            } else {
                "incomplete"
            };
            if event["response"]["status"] != status {
                return Err(invalid_stream());
            }
            *body = Some(event["response"].take());
            return Ok(None);
        }
        "response.failed" | "response.cancelled" => return Err(invalid_stream()),
        _ => return Ok(None),
    };
    Ok(Some(delta))
}
