use forest::{
    ChatCompletionsAdapter, Delta, FinishReason, MessagesAdapter, ModelAdapter, Part, Request,
    ResponsesAdapter, StandardMessage,
};
use serde_json::{Value, json};

// 绑定默认消息类型，也覆盖按运行时配置选择协议的调用方式。
const CHAT: &dyn ModelAdapter = &ChatCompletionsAdapter;
const MESSAGES: &dyn ModelAdapter = &MessagesAdapter;
const RESPONSES: &dyn ModelAdapter = &ResponsesAdapter;

fn wire(events: &[Value]) -> String {
    events
        .iter()
        .map(|event| format!("data: {event}\r\n\r\n"))
        .collect()
}

#[test]
fn chat_sse_handles_utf8_and_interleaved_calls_by_index() {
    let data = wire(&[
        json!({"choices":[{"delta":{"role":"assistant","content":"查询","tool_calls":[
            {"index":1,"id":"b","function":{"name":"read","arguments":"{"}},
            {"index":0,"id":"a","function":{"name":"find","arguments":"{\"q\":"}}
        ]}}]}),
        json!({"choices":[{"delta":{"tool_calls":[
            {"index":0,"function":{"arguments":"1}"}},{"index":1,"function":{"arguments":"}"}}
        ]},"finish_reason":"tool_calls"}]}),
        json!({"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":3}}),
    ]) + "data: [DONE]";
    let mut stream = CHAT.stream();
    let mut preview = vec![];
    for byte in data.as_bytes().chunks(1) {
        preview.extend(stream.push(byte).unwrap());
    }
    assert_eq!(preview[0], Delta::Text("查询".into()));
    assert!(matches!(preview[1], Delta::ToolArguments { index: 1, .. }));
    let response = stream.finish().unwrap();
    assert_eq!(response.finish_reason, FinishReason::ToolUse);
    assert_eq!(response.usage.total_tokens, 13);
    let calls: Vec<_> = response.message.tool_calls().collect();
    assert_eq!(calls[0].arguments, json!({"q":1}));
    assert_eq!(calls[1].native.as_ref().unwrap().id, "b");
}

#[test]
fn responses_uses_the_terminal_snapshot_once() {
    let mut stream = RESPONSES.stream();
    let events = wire(&[
        json!({"type":"response.output_text.delta","delta":"先查"}),
        json!({"type":"response.function_call_arguments.delta","output_index":1,"delta":"{}"}),
        json!({"type":"response.completed","response":{"status":"completed","output":[
            {"type":"message","role":"assistant","content":[{"type":"output_text","text":"先查"}]},
            {"type":"function_call","id":"fc_2","call_id":"call_x","name":"read","arguments":"{}"}
        ]}}),
    ]);
    let deltas = stream.push(events.as_bytes()).unwrap();
    assert_eq!(
        deltas,
        [
            Delta::Text("先查".into()),
            Delta::ToolArguments {
                index: 1,
                fragment: "{}".into()
            }
        ]
    );
    let response = stream.finish().unwrap();
    assert_eq!(response.message.text_content(), "先查");
    assert_eq!(response.message.parts.len(), 2);
    assert_eq!(
        response
            .message
            .tool_calls()
            .next()
            .unwrap()
            .native
            .as_ref()
            .unwrap()
            .id,
        "call_x"
    );
}

#[test]
fn messages_preserves_signed_blocks_and_waits_for_complete_arguments() {
    let data = wire(&[
        json!({"type":"message_start","message":{"role":"assistant","content":[],"usage":{"input_tokens":7}}}),
        json!({"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig"}}),
        json!({"type":"content_block_stop","index":0}),
        json!({"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}),
        json!({"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"查询"}}),
        json!({"type":"content_block_stop","index":1}),
        json!({"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_a","name":"find","input":{}}}),
        json!({"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\"q\":"}}),
        json!({"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"1}"}}),
        json!({"type":"content_block_stop","index":2}),
        json!({"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":5}}),
        json!({"type":"message_stop"}),
    ]);
    let mut stream = MESSAGES.stream();
    let deltas = stream.push(data.as_bytes()).unwrap();
    assert_eq!(deltas.len(), 3);
    assert_eq!(deltas[0], Delta::Text("查询".into()));
    assert!(matches!(deltas[1], Delta::ToolArguments { index: 2, .. }));
    let response = stream.finish().unwrap();
    assert_eq!(response.usage.total_tokens, 12);
    assert!(
        matches!(&response.message.parts[0],Part::Native{value,..} if value["signature"]=="sig")
    );
    assert_eq!(
        response.message.tool_calls().next().unwrap().arguments,
        json!({"q":1})
    );
}

#[test]
fn a_failed_or_incomplete_stream_cannot_produce_an_executable_message() {
    let endpoints: [&dyn ModelAdapter; 3] = [CHAT, RESPONSES, MESSAGES];
    for adapter in endpoints {
        let req = Request::new("test", vec![StandardMessage::user("hi")]);
        let body = adapter.encode_stream(&req).unwrap();
        assert_eq!(body["stream"], true);
        assert_eq!(
            body["stream_options"]["include_usage"].as_bool(),
            (adapter.protocol() == forest::Protocol::ChatCompletions).then_some(true)
        );
        assert!(adapter.stream().finish().is_err());
        let mut failed = adapter.stream();
        assert!(failed.push(b"data: {broken}\n\n").is_err());
        assert!(failed.finish().is_err());
    }
    let mut chat = CHAT.stream();
    let data = wire(&[json!({"choices":[{"delta":{"tool_calls":[
        {"index":0,"id":"a","function":{"name":"send","arguments":"{"}}
    ]},"finish_reason":"tool_calls"}]})]);
    chat.push(data.as_bytes()).unwrap();
    assert!(chat.finish().is_err());
}

#[test]
fn sse_supports_multiline_data_comments_cr_and_split_unicode() {
    let wire = concat!(
        ": ping\revent: message\r\n",
        "data: {\"choices\":\n",
        "data: [{\"delta\":{\"content\":\"你好\"},\"finish_reason\":\"stop\"}]}\r\rdata: [DONE]"
    );
    for size in 1..=wire.len() {
        let mut stream = CHAT.stream();
        let mut preview = vec![];
        for part in wire.as_bytes().chunks(size) {
            preview.extend(stream.push(part).unwrap());
        }
        assert_eq!(preview, [Delta::Text("你好".into())]);
        assert_eq!(stream.finish().unwrap().message.text_content(), "你好");
    }
}
