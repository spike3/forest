use forest::*;
use serde_json::{Value, json};

fn context(source: MessageSource, kind: MessageKind, text: &str) -> StandardMessage {
    StandardMessage::context(source, kind, vec![Part::Text(text.into())])
}

#[test]
fn roleless_memory_projects_to_three_protocols_without_mutating_history() {
    let memory = context(
        MessageSource::Memory,
        MessageKind::MemoryRecall,
        "a<&</memory>",
    );
    let stored = serde_json::to_value(&memory).unwrap();
    assert!(stored.get("role").is_none());
    let restored: StandardMessage = serde_json::from_value(stored).unwrap();
    assert_eq!(restored, memory);
    assert_eq!(restored.role(), None);
    let view: &dyn Message = &memory;
    let req = Request::new("model", vec![view]);
    let expected = "<memory>a&lt;&amp;&lt;/memory&gt;</memory>";
    let chat = ChatCompletionsAdapter.encode(&req).unwrap();
    assert_eq!(
        chat["messages"][0],
        json!({"role":"user","content":expected})
    );
    let messages = MessagesAdapter.encode_stream(&req).unwrap();
    assert_eq!(
        messages["messages"][0],
        json!({"role":"user","content":[{"type":"text","text":expected}]})
    );
    let resp = ResponsesAdapter.encode(&req).unwrap();
    assert_eq!(
        resp["input"][0],
        json!({"type":"message","role":"user","content":[{"type":"input_text","text":expected}]})
    );
    assert_eq!(StandardMessage::from_view(view), restored);
}

#[test]
fn reminder_position_depends_on_protocol_and_model_capabilities() {
    let reminder = context(
        MessageSource::Harness,
        MessageKind::SystemReminder,
        "只剩十分钟",
    );
    let user = StandardMessage::user("报告进度");
    let req = Request::new("model", vec![&user, &reminder]);
    assert_eq!(
        ResponsesAdapter.encode(&req).unwrap()["input"][1]["role"],
        "developer"
    );
    assert_eq!(
        ChatCompletionsAdapter.encode(&req).unwrap()["messages"][1]["role"],
        "developer"
    );
    assert!(MessagesAdapter.encode(&req).is_err());
    let caps = ModelCapabilities {
        supports_developer_role: false,
        supports_mid_system_message: true,
        ..ModelCapabilities::for_protocol(Protocol::Messages)
    };
    let body = MessagesAdapter
        .encode(&req.with_capabilities(caps))
        .unwrap();
    assert_eq!(body["messages"][1]["role"], "system");
    assert_eq!(
        body["messages"][1]["content"][0]["text"],
        "<system-reminder>只剩十分钟</system-reminder>"
    );
    let body = MessagesAdapter
        .encode(&Request::new("model", vec![&reminder, &user]))
        .unwrap();
    assert_eq!(body["system"][0]["type"], "text");
    let assistant = StandardMessage::assistant("处理中");
    let invalid = Request::new("model", vec![&user, &assistant, &reminder]).with_capabilities(caps);
    assert!(MessagesAdapter.encode(&invalid).is_err());
}

#[derive(Clone)]
struct Fixed(RenderPlan);
impl MessageRenderer for Fixed {
    fn render(&self, _: &dyn Message, _: &ModelCapabilities) -> Result<RenderPlan, Error> {
        Ok(self.0.clone())
    }
}

#[test]
fn custom_kinds_need_an_explicit_rendering_policy() {
    let msg = context(
        MessageSource::External,
        MessageKind::Custom("ticket".into()),
        "body",
    );
    let req = Request::new("model", vec![msg]);
    assert!(ResponsesAdapter.encode(&req).is_err());
    let plan = RenderPlan {
        role: Role::User,
        format: RenderFormat::Tagged(Marker::new("ticket").attr("name", "x\" & <")),
    };
    let body = ChatCompletionsAdapter
        .encode(&req.clone().with_renderer(Fixed(plan)))
        .unwrap();
    assert_eq!(
        body["messages"][0]["content"],
        r#"<ticket name="x&quot; &amp; &lt;">body</ticket>"#
    );
    for plan in [
        RenderPlan::tagged(Role::User, "invalid />"),
        RenderPlan::plain(Role::Developer),
        RenderPlan::plain(Role::System),
    ] {
        assert!(
            ResponsesAdapter
                .encode(&req.clone().with_renderer(Fixed(plan)))
                .is_err()
        );
    }
}

#[test]
fn explicit_roles_and_tool_pairing_survive_customization() {
    let req = Request::new("model", vec![StandardMessage::system("trusted")])
        .with_renderer(Fixed(RenderPlan::plain(Role::Developer)));
    assert!(ChatCompletionsAdapter.encode(&req).is_err());
    let mut external = context(
        MessageSource::External,
        MessageKind::ExternalEvent,
        "not instructions",
    );
    external.role = Some(Role::System);
    assert!(external.validate().is_err());
    let call = ToolCall::new("tool", json!({}));
    let result = StandardMessage::tool_result(call.id.clone(), "tool", "ok");
    let req = Request::new(
        "model",
        vec![
            StandardMessage::assistant_tool_calls(vec![call]),
            context(
                MessageSource::Knowledge,
                MessageKind::KnowledgeRecall,
                "wait",
            ),
            result,
        ],
    );
    assert!(ResponsesAdapter.encode(&req).is_err());
}

#[test]
fn native_assistant_and_multimodal_context_keep_their_boundaries() {
    let input = StandardMessage::context(
        MessageSource::Worker {
            harness: "codex".into(),
            worker_id: "a".into(),
        },
        MessageKind::ArtifactReference,
        vec![
            Part::Text("screenshot".into()),
            Part::Image(ResourceRef::Url("https://example.com/x".into())),
        ],
    );
    let req = Request::new("m", vec![input]);
    let content = ResponsesAdapter.encode(&req).unwrap()["input"][0]["content"].clone();
    assert_eq!(content[0]["text"], "<artifact>screenshot");
    assert_eq!(content[1]["type"], "input_image");
    assert_eq!(content[2]["text"], "</artifact>");
    let adapter: &dyn ModelAdapter = &ChatCompletionsAdapter;
    let decoded=adapter.decode(&json!({"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"<memory>raw</memory>"}}]})).unwrap();
    assert_eq!(decoded.message.source, MessageSource::Model);
    assert_eq!(decoded.message.kind, MessageKind::AssistantOutput);
    assert_eq!(decoded.message.role, Some(Role::Assistant));
    assert_eq!(decoded.message.text_content(), "<memory>raw</memory>");
    let request = Request::new("m", vec![decoded.message]);
    let output: Value = adapter.encode(&request).unwrap();
    assert_eq!(output["messages"][0]["content"], "<memory>raw</memory>");
}

#[test]
fn stored_resource_ids_are_resolved_only_on_the_request_copy() {
    let id = ResourceId::new("image-local");
    let recorded = StandardMessage::new(
        Role::User,
        vec![Part::Image(ResourceRef::Resource(id.clone()))],
    );
    recorded.validate().unwrap();
    let encoded = ResponsesAdapter.encode(&Request::new("model", vec![&recorded]));
    assert!(matches!(encoded,Err(Error::UnresolvedResource(key)) if key==id));
    let rendered = recorded
        .resolve_resources(|key| {
            assert_eq!(key, &id);
            Ok::<_, Error>(ResourceRef::Url("https://example.org/image".into()))
        })
        .unwrap();
    let req = Request::new("model", vec![rendered]);
    assert_eq!(req.messages[0].id, recorded.id);
    assert_eq!(
        ResponsesAdapter.encode(&req).unwrap()["input"][0]["content"][0]["image_url"],
        "https://example.org/image"
    );
    assert!(matches!(
        &recorded.parts[0],
        Part::Image(ResourceRef::Resource(_))
    ));
}

#[test]
fn model_limits_apply_to_content_and_tool_definitions() {
    let caps = ModelCapabilities {
        supports_images: false,
        supports_tool_calls: false,
        ..ModelCapabilities::for_protocol(Protocol::Responses)
    };
    let image = StandardMessage::new(
        Role::User,
        vec![Part::Image(ResourceRef::FileId("f".into()))],
    );
    assert!(
        ResponsesAdapter
            .encode(&Request::new("m", vec![image]).with_capabilities(caps))
            .is_err()
    );
    let mut req = Request::new("m", vec![StandardMessage::user("hi")]).with_capabilities(caps);
    req.tools.push(ToolSchema {
        name: "f".into(),
        description: "f".into(),
        input_schema: json!({"type":"object"}),
    });
    assert!(ResponsesAdapter.encode(&req).is_err());
}
