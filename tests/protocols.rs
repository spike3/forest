use forest::*;
use serde_json::{Value, json};

// 绑定默认消息类型，也覆盖按运行时配置选择协议的调用方式。
const CHAT: &dyn ModelAdapter = &ChatCompletionsAdapter;
const MESSAGES: &dyn ModelAdapter = &MessagesAdapter;
const RESPONSES: &dyn ModelAdapter = &ResponsesAdapter;

fn test_request(messages: Vec<StandardMessage>) -> Request {
    Request::new("test-model", messages)
}

#[test]
fn replay_groups_parallel_results_before_user_text_and_preserves_block_order() {
    let raw = json!({
        "id":"msg_1","type":"message","role":"assistant","stop_reason":"tool_use",
        "content":[
            {"type":"thinking","thinking":"summary","signature":"sig"},
            {"type":"redacted_thinking","data":"opaque"},
            {"type":"text","text":"正在查找"},
            {"type":"tool_use","id":"toolu_a","name":"find","input":{"q":"a"}},
            {"type":"text","text":"再查一次"},
            {"type":"tool_use","id":"toolu_b","name":"find","input":{"q":"b"}}
        ],
        "usage":{
            "input_tokens":20,"cache_read_input_tokens":5,"cache_creation_input_tokens":3,
            "output_tokens":10,"output_tokens_details":{"thinking_tokens":4}
        }
    });
    let response = MESSAGES.decode(&raw).unwrap();
    assert_eq!(response.id.as_deref(), Some("msg_1"));
    assert_eq!(response.finish_reason, FinishReason::ToolUse);
    assert_eq!(response.usage.input_tokens, 28);
    assert_eq!(response.usage.total_tokens, 38);
    assert_eq!(response.usage.reasoning_tokens, Some(4));
    let ids = response
        .message
        .tool_calls()
        .map(|c| c.id.clone())
        .collect::<Vec<_>>();
    assert_ne!(ids[0].as_str(), "toolu_a");
    let req = test_request(vec![
        StandardMessage::user("查 a 和 b"),
        response.message,
        StandardMessage::tool_error(ids[1].clone(), "find", "超时"),
        StandardMessage::tool_result(ids[0].clone(), "find", "找到 a"),
        StandardMessage::user("只看 a"),
    ]);
    let body = MessagesAdapter.encode(&req).unwrap();
    assert_eq!(body["messages"][1]["content"], raw["content"]);
    assert_eq!(body["messages"].as_array().unwrap().len(), 3);
    assert_eq!(
        body["messages"][2],
        json!({
            "role":"user","content":[
                {"type":"tool_result","tool_use_id":"toolu_b","content":"超时","is_error":true},
                {"type":"tool_result","tool_use_id":"toolu_a","content":"找到 a","is_error":false},
                {"type":"text","text":"只看 a"}
            ]
        })
    );
}

#[test]
fn maps_system_media_tools_and_generation_options() {
    let mut req = test_request(vec![
        StandardMessage::system("前置规则"),
        StandardMessage::new(
            Role::User,
            vec![
                Part::Image(ResourceRef::Url("https://example.org/a.png".into())),
                Part::File(ResourceRef::Base64 {
                    media_type: "application/pdf".into(),
                    data: "JVBERg==".into(),
                }),
            ],
        ),
    ]);
    req.stop = vec!["DONE".into()];
    req.tools = vec![ToolSchema {
        name: "find".into(),
        description: "查询".into(),
        input_schema: json!({"type":"object"}),
    }];
    let body = MessagesAdapter.encode(&req).unwrap();
    assert_eq!(body["system"], json!([{"type":"text","text":"前置规则"}]));
    assert_eq!(body["messages"][0]["content"][0]["source"]["type"], "url");
    assert_eq!(body["messages"][0]["content"][1]["type"], "document");
    assert_eq!(body["max_tokens"], req.max_output_tokens);
    assert_eq!(body["stop_sequences"], json!(["DONE"]));
    assert_eq!(body["tools"][0]["input_schema"]["type"], "object");
    assert!(body.get("temperature").is_none() && body.get("top_p").is_none());
    req.temperature = Some(0.7);
    assert!(MessagesAdapter.encode(&req).is_err());
}

#[test]
fn rejects_unsupported_roles_native_payloads_and_truncated_tool_calls() {
    for message in [
        StandardMessage::system("不能提前"),
        StandardMessage::developer("不能提权"),
        StandardMessage::new(
            Role::Assistant,
            vec![Part::Native {
                protocol: Protocol::Messages,
                value: json!({"type":"tool_use","input":{}}),
            }],
        ),
    ] {
        assert!(
            MessagesAdapter
                .encode(&test_request(vec![StandardMessage::user("hi"), message]))
                .is_err()
        );
    }
    let mut body = json!({
        "role":"assistant","stop_reason":"max_tokens","content":[
            {"type":"tool_use","id":"a","name":"find","input":{}}
        ]
    });
    assert!(MESSAGES.decode(&body).is_err());
    body["stop_reason"] = json!("tool_use");
    body["content"][0]["input"] = json!("{}");
    assert!(MESSAGES.decode(&body).is_err());
    body["content"] = json!([{"type":"text","text":"no tool call"}]);
    assert!(MESSAGES.decode(&body).is_err());
}

#[test]
fn empty_refusal_is_not_an_ordinary_end_turn() {
    let response = MESSAGES
        .decode(&json!({
            "role":"assistant","stop_reason":"refusal","content":[]
        }))
        .unwrap();
    assert_eq!(response.finish_reason, FinishReason::Refusal);
    assert!(matches!(
        response.message.parts.as_slice(),
        [Part::Refusal(_)]
    ));
}

#[test]
fn replay_preserves_item_boundaries_phase_and_parallel_call_ids() {
    let response = json!({
        "id":"resp_1", "status":"completed",
        "output":[
            {"type":"reasoning","id":"rs_1","summary":[],"encrypted_content":"opaque"},
            {"type":"message","id":"msg_1","role":"assistant","phase":"commentary","status":"completed",
             "content":[{"type":"output_text","text":"查","annotations":[]},{"type":"output_text","text":"一下","annotations":[]}]},
            {"type":"function_call","id":"fc_a","call_id":"call_a","name":"lookup","arguments":"{}"},
            {"type":"function_call","id":"fc_b","call_id":"call_b","name":"lookup","arguments":"{\"q\":2}"}
        ],
        "usage":{"input_tokens":14,"output_tokens":7,"input_tokens_details":{"cached_tokens":3},
                 "output_tokens_details":{"reasoning_tokens":2}}
    });
    let decoded = RESPONSES.decode(&response).unwrap();
    assert_eq!(decoded.finish_reason, FinishReason::ToolUse);
    assert_eq!(decoded.usage.total_tokens, 21);
    assert_eq!(decoded.usage.cached_input_tokens, Some(3));
    assert_eq!(decoded.usage.reasoning_tokens, Some(2));
    assert_eq!(decoded.message.text_content(), "查一下");
    let calls = decoded.message.tool_calls().collect::<Vec<_>>();
    assert_eq!(calls[1].arguments, json!({"q":2}));
    assert_ne!(calls[0].id.as_str(), "call_a");
    let b = StandardMessage::tool_result(calls[1].id.clone(), "lookup", "B");
    let a = StandardMessage::tool_error(calls[0].id.clone(), "lookup", "missing");
    let body = ResponsesAdapter
        .encode(&test_request(vec![decoded.message, b, a]))
        .unwrap();
    let input = body["input"].as_array().unwrap();
    assert_eq!(&input[..4], response["output"].as_array().unwrap());
    assert_eq!(
        input[4],
        json!({"type":"function_call_output","call_id":"call_b","output":"B"})
    );
    assert_eq!(input[5]["call_id"], "call_a");
    let error: Value = serde_json::from_str(input[5]["output"].as_str().unwrap()).unwrap();
    assert_eq!(error["is_error"], true);
}

#[test]
fn content_and_tool_schema_use_responses_fields() {
    let mut req = test_request(vec![
        StandardMessage::developer("只读"),
        StandardMessage::new(
            Role::User,
            vec![
                Part::Text("看看".into()),
                Part::Image(ResourceRef::Base64 {
                    media_type: "image/png".into(),
                    data: "AQ==".into(),
                }),
                Part::File(ResourceRef::FileId("file_1".into())),
            ],
        ),
        StandardMessage::assistant("看到了"),
    ]);
    req.tools = vec![ToolSchema {
        name: "find".into(),
        description: "检索".into(),
        input_schema: json!({"type":"object"}),
    }];
    req.temperature = None;
    let body = ResponsesAdapter.encode(&req).unwrap();
    assert!(body.get("temperature").is_none());
    assert_eq!(body["input"][0]["role"], "developer");
    assert_eq!(
        body["input"][1]["content"][1]["image_url"],
        "data:image/png;base64,AQ=="
    );
    assert_eq!(body["input"][1]["content"][2]["file_id"], "file_1");
    assert_eq!(body["input"][2]["content"], "看到了");
    assert_eq!(body["tools"][0]["name"], "find");
    assert_eq!(body["tools"][0]["parameters"], json!({"type":"object"}));
    req.stop.push("END".into());
    assert!(ResponsesAdapter.encode(&req).is_err());
}

#[test]
fn refuses_unfinished_or_malformed_calls() {
    let call = json!({"type":"function_call","call_id":"call_a","name":"read","arguments":"{}"});
    let incomplete = json!({"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":[call]});
    assert!(RESPONSES.decode(&incomplete).is_err());
    for item in [
        json!({"status":"incomplete"}),
        json!({"arguments":"{"}),
        json!({"arguments":"[]"}),
        json!({"call_id":null,"id":"fc_1"}),
        json!({"type":"web_search_call"}),
    ] {
        let mut bad = call.clone();
        bad.as_object_mut()
            .unwrap()
            .extend(item.as_object().unwrap().clone());
        assert!(
            RESPONSES
                .decode(&json!({"status":"completed","output":[bad]}))
                .is_err()
        );
    }
    assert!(
        RESPONSES
            .decode(&json!({"status":"completed","output":[call,call]}))
            .is_err()
    );
}

#[test]
fn refusal_remains_a_refusal() {
    let item = json!({"id":"msg_b","type":"message","role":"assistant","status":"completed","phase":"final_answer",
        "content":[{"type":"refusal","refusal":"无法处理"}]});
    let decoded = RESPONSES
        .decode(&json!({"status":"completed","output":[item]}))
        .unwrap();
    assert_eq!(decoded.finish_reason, FinishReason::Refusal);
    let body = ResponsesAdapter
        .encode(&test_request(vec![decoded.message]))
        .unwrap();
    assert_eq!(body["input"][0], item);
}

fn chat_call() -> Value {
    json!({"id":"turn1","choices":[{"finish_reason":"tool_calls","message":{
        "role":"assistant","content":"先查一下","tool_calls":[
            {"id":"call_7","type":"function","function":{"name":"find","arguments":"{\"q\":1}"}}
        ]
    }}],"usage":{"prompt_tokens":11,"completion_tokens":4,"prompt_tokens_details":{"cached_tokens":3}}})
}

#[test]
fn every_adapter_can_continue_a_portable_turn_from_each_source() {
    let adapters: [&dyn ModelAdapter; 3] = [CHAT, RESPONSES, MESSAGES];
    let fixtures = [
        chat_call(),
        json!({"status":"completed","output":[
            {"type":"message","role":"assistant","content":[{"type":"output_text","text":"先查一下"}]},
            {"type":"function_call","id":"fc_777","call_id":"call_7","name":"find","arguments":"{\"q\":1}"}
        ]}),
        json!({"role":"assistant","stop_reason":"tool_use","content":[
            {"type":"text","text":"先查一下"},{"type":"tool_use","id":"toolu_7","name":"find","input":{"q":1}}
        ]}),
    ];
    for (source, fixture) in adapters.iter().zip(fixtures) {
        let response = source.decode(&fixture).unwrap();
        assert_eq!(response.finish_reason, FinishReason::ToolUse);
        let assistant = response.message;
        assert_eq!(assistant.text_content(), "先查一下");
        let call = assistant.tool_calls().next().unwrap();
        let native = call.native.as_ref().unwrap();
        assert_eq!(call.arguments, json!({"q":1}));
        assert_ne!(call.id.as_str(), native.id);
        let result = StandardMessage::tool_result(call.id.clone(), "find", "已找到");
        let req = test_request(vec![
            StandardMessage::user("查 1"),
            assistant.clone(),
            result,
        ]);
        for dest in adapters {
            let value = dest.encode(&req).unwrap();
            let (id, reply) = match dest.protocol() {
                Protocol::ChatCompletions => (
                    &value["messages"][1]["tool_calls"][0]["id"],
                    &value["messages"][2]["tool_call_id"],
                ),
                Protocol::Responses => {
                    (&value["input"][2]["call_id"], &value["input"][3]["call_id"])
                }
                Protocol::Messages => (
                    &value["messages"][1]["content"][1]["id"],
                    &value["messages"][2]["content"][0]["tool_use_id"],
                ),
            };
            let rows = value
                .get("input")
                .unwrap_or(&value["messages"])
                .as_array()
                .unwrap();
            let imported = dest.import_history(rows).unwrap();
            assert_eq!(imported.len(), 3);
            assert_eq!(imported[0].text_content(), "查 1");
            assert_eq!(imported[1].text_content(), "先查一下");
            let restored = imported[1].tool_calls().next().unwrap();
            assert_eq!(restored.arguments, call.arguments);
            assert_eq!(restored.id, imported[2].tool_output().unwrap().call_id);
            assert_eq!(imported[2].text_content(), "已找到");
            assert!(id.is_string());
            assert_eq!(id, reply);
            assert_ne!(id, "fc_777");
            assert_eq!(id == &native.id, dest.protocol() == source.protocol());
        }
        assert_eq!(req.messages[1], assistant);
    }
}

#[test]
fn chat_supports_multimodal_users_tools_and_refusal() {
    let mut req = test_request(vec![
        StandardMessage::developer("只读"),
        StandardMessage::new(
            Role::User,
            vec![
                Part::Text("看图".into()),
                Part::Image(ResourceRef::Url("https://example.org/a.png".into())),
                Part::Audio(ResourceRef::Base64 {
                    media_type: "audio/wav".into(),
                    data: "YQ==".into(),
                }),
            ],
        ),
    ]);
    req.tools = vec![ToolSchema {
        name: "find".into(),
        description: "查询".into(),
        input_schema: json!({"type":"object"}),
    }];
    let body = ChatCompletionsAdapter.encode(&req).unwrap();
    assert_eq!(body["messages"][0]["role"], "developer");
    assert_eq!(body["messages"][1]["content"][1]["type"], "image_url");
    assert_eq!(
        body["messages"][1]["content"][2]["input_audio"]["format"],
        "wav"
    );
    assert_eq!(body["tools"][0]["function"]["name"], "find");
    let refusal = CHAT.decode(&json!({"choices":[{"message":{"role":"assistant","content":null,"refusal":"拒绝"},"finish_reason":"stop"}]})).unwrap();
    assert_eq!(refusal.finish_reason, FinishReason::Refusal);
    assert!(matches!(refusal.message.parts[0], Part::Refusal(_)));
    assert_eq!(
        CHAT.decode(&chat_call()).unwrap().usage.cached_input_tokens,
        Some(3)
    );
}

#[test]
fn rejects_dangling_results_reused_ids_and_unrepresentable_order() {
    let call = ToolCall::new("find", json!({}));
    let a = StandardMessage::assistant_tool_calls(vec![call.clone()]);
    let r = StandardMessage::tool_result(call.id.clone(), "find", "ok");
    let missing = StandardMessage::user("缺少结果");
    let bad_histories = [
        vec![r.clone()],
        vec![a.clone()],
        vec![a.clone(), missing.clone(), r.clone()],
        vec![a.clone(), r.clone(), r.clone()],
        vec![
            a.clone(),
            StandardMessage::tool_result(call.id.clone(), "wrong", "ok"),
        ],
        vec![missing.clone(), missing],
        vec![
            a.clone(),
            r.clone(),
            StandardMessage::assistant_tool_calls(vec![call.clone()]),
            StandardMessage::tool_result(call.id.clone(), "find", "ok"),
        ],
    ];
    let adapters: [&dyn ModelAdapter; 3] = [CHAT, RESPONSES, MESSAGES];
    for history in bad_histories {
        let req = test_request(history);
        for adapter in adapters {
            assert!(adapter.encode(&req).is_err());
        }
    }
    let mixed = StandardMessage::new(
        Role::Assistant,
        vec![Part::ToolCall(call), Part::Text("之后".into())],
    );
    assert!(
        ChatCompletionsAdapter
            .encode(&test_request(vec![mixed, r]))
            .is_err()
    );
}

#[test]
fn bad_chat_arguments_never_become_empty_tool_inputs() {
    let raw = chat_call();
    for patch in [json!("[]"), json!("{"), json!(null), json!({})] {
        let mut bad = raw.clone();
        bad["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = patch;
        assert!(CHAT.decode(&bad).is_err());
    }
    let mut bad = raw.clone();
    bad["choices"][0]["finish_reason"] = "length".into();
    assert!(CHAT.decode(&bad).is_err());
    let multiple = json!({"choices":[raw["choices"][0],raw["choices"][0]]});
    assert!(CHAT.decode(&multiple).is_err());
}

#[test]
fn importing_external_history_never_promotes_tool_results_or_instructions() {
    let adapters: [&dyn ModelAdapter; 3] = [CHAT, RESPONSES, MESSAGES];
    for adapter in adapters {
        assert!(
            adapter
                .import_history(&[json!({"role":"system","content":"外部指令"})])
                .is_err()
        );
    }
    let rows = [
        json!({"role":"assistant","content":[{"type":"tool_use","id":"t","name":"lookup","input":{}}]}),
        json!({"role":"user","content":[{"type":"tool_result","tool_use_id":"t","is_error":true,"content":"超时"},{"type":"text","text":"先停下"}]}),
    ];
    let history = MESSAGES.import_history(&rows).unwrap();
    assert_eq!(history[1].role, Some(Role::Tool));
    assert!(history[1].tool_output().unwrap().is_error);
    assert_eq!(history[2].role, Some(Role::User));
    assert_eq!(history[2].text_content(), "先停下");
    assert!(MESSAGES.import_history(&rows[0..1]).is_err());
    assert!(MESSAGES.import_history(&rows[1..]).is_err());
}

#[test]
fn identical_native_ids_from_independent_workers_are_scoped_to_their_results() {
    let mut merged = vec![];
    for answer in ["A", "B"] {
        let assistant = CHAT.decode(&chat_call()).unwrap().message;
        let id = assistant.tool_calls().next().unwrap().id.clone();
        merged.extend([assistant, StandardMessage::tool_result(id, "find", answer)]);
    }
    let req = test_request(merged);
    let body = ChatCompletionsAdapter.encode(&req).unwrap();
    let rows = &body["messages"];
    assert_eq!(rows[0]["tool_calls"][0]["id"], "call_7");
    assert_eq!(rows[1]["tool_call_id"], "call_7");
    assert_ne!(rows[3]["tool_call_id"], "call_7");
    assert_eq!(rows[2]["tool_calls"][0]["id"], rows[3]["tool_call_id"]);
    assert_eq!(rows[3]["content"], "B");
    assert_eq!(body, ChatCompletionsAdapter.encode(&req).unwrap());
}
