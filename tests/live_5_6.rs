//! First-party Claude Opus 5.6 and Sonnet 5.6 request-shape checks.
//!
//! The `live_ok_*` cases send bodies the crate produces; the `live_400_*` cases
//! send raw bodies the crate cannot produce and read how the API refuses them.
//! They consume credentials only when a non-empty `.key` exists in the crate
//! root, and cap output at a small token count. First exercised on 2026-12-22.

#[macro_use]
mod live_harness;
use live_harness::*;

use anthropic::context::{Context, Opening, Tool};
use anthropic::request::{Model, Opus5_6Effort, OutputFormat, Request, Sonnet5_6Effort};
use anthropic::response::Response;
use anthropic::system::{PerMessageEffort, SystemBlock, ToolReference};
use anthropic::{MESSAGES_PATH, PrefixMismatchBehavior, ThinkingDisplayWithUpdates};
use serde_json::json;

#[test]
fn live_ok_opus_5_6_default_and_summarized_xhigh() {
    let key = key_or_skip!();
    let ctx = user_ctx("Reply with the single word: ok");
    let (code, body) = post(MESSAGES_PATH, &Request::new(&ctx, Model::opus_5_6(), 1).unwrap(), &key);
    assert_ok(code, &body);
    assert_eq!(body["model"], "claude-opus-5-6");

    let model =
        Model::opus_5_6().with_display(ThinkingDisplayWithUpdates::Summarized).with_effort(Opus5_6Effort::Xhigh);
    let (code, body) = post(MESSAGES_PATH, &Request::new(&ctx, model, 64).unwrap(), &key);
    assert_ok(code, &body);
    assert_eq!(body["model"], "claude-opus-5-6");
    let response = Response::decode(&body.to_string()).expect("Opus 5.6 response decodes");
    assert!(!response.blocks.is_empty());
}

#[test]
fn live_ok_sonnet_5_6_default_and_summarized_xhigh() {
    let key = key_or_skip!();
    let ctx = user_ctx("Reply with the single word: ok");
    let (code, body) = post(MESSAGES_PATH, &Request::new(&ctx, Model::sonnet_5_6(), 1).unwrap(), &key);
    assert_ok(code, &body);
    assert_eq!(body["model"], "claude-sonnet-5-6");

    let model =
        Model::sonnet_5_6().with_display(ThinkingDisplayWithUpdates::Summarized).with_effort(Sonnet5_6Effort::Xhigh);
    let (code, body) = post(MESSAGES_PATH, &Request::new(&ctx, model, 64).unwrap(), &key);
    assert_ok(code, &body);
    assert_eq!(body["model"], "claude-sonnet-5-6");
    let response = Response::decode(&body.to_string()).expect("Sonnet 5.6 response decodes");
    assert!(!response.blocks.is_empty());
}

#[test]
fn live_ok_opus_5_6_and_sonnet_5_6_structured_output_and_custom_tools() {
    let key = key_or_skip!();
    let format = OutputFormat::json_schema(json!({
        "type": "object", "additionalProperties": false,
        "required": ["answer"], "properties": {"answer": {"type": "string"}},
    }));
    let tool = Tool::new(
        "get_weather",
        json!({
            "type": "object", "properties": {"location": {"type": "string"}}, "required": ["location"],
        }),
    );

    for model in [
        Model::from(Model::opus_5_6().with_effort(Opus5_6Effort::Low)),
        Model::from(Model::sonnet_5_6().with_effort(Sonnet5_6Effort::Low)),
    ] {
        let mut ctx = Context::new(Opening::instruction("Extract the requested value."));
        ctx.push_user_text("The answer is ok.");
        let req = Request::new(&ctx, model, 32).unwrap().with_output_format(format.clone());
        let (code, body) = post(MESSAGES_PATH, &req, &key);
        assert_ok(code, &body);
    }

    for model in [
        Model::from(Model::opus_5_6().with_effort(Opus5_6Effort::Low)),
        Model::from(Model::sonnet_5_6().with_effort(Sonnet5_6Effort::Low)),
    ] {
        let mut ctx = Context::new(Opening::None).with_tools(vec![tool.clone()]);
        ctx.push_user_text("Reply ok without calling a tool.");
        let req = Request::new(&ctx, model, 1).unwrap();
        let (code, body) = post(MESSAGES_PATH, &req, &key);
        assert_ok(code, &body);
    }
}

#[test]
fn live_ok_opus_5_6_and_sonnet_5_6_beta_controls_and_inferred_headers() {
    let key = key_or_skip!();
    let mut ctx = Context::new(Opening::None).with_tools(vec![Tool::new("noop", json!({"type": "object"}))]);
    ctx.push_effort(PerMessageEffort::Low);
    ctx.push_user_text("Reply with the single word: ok");
    ctx.push_system(vec![SystemBlock::tool_removal(ToolReference::tool("noop"))]).unwrap();
    ctx.push_turn_scoped_text("Use one word.").unwrap();

    for model in [
        Model::from(Model::opus_5_6().with_display(ThinkingDisplayWithUpdates::Updates)),
        Model::from(Model::sonnet_5_6().with_display(ThinkingDisplayWithUpdates::Updates)),
    ] {
        let request = Request::new(&ctx, model, 1)
            .unwrap()
            .with_prefix_mismatch_behavior(PrefixMismatchBehavior::DropBlock)
            .unwrap();
        assert_eq!(request.required_beta_features().count(), 5);
        let (code, body) = post_request(&request, &key);
        assert_ok(code, &body);
        let response = Response::from_json(&body).unwrap();
        assert_eq!(response.input_transformations, Some(Vec::new()));
    }
}

#[test]
fn live_400_opus_5_6_and_sonnet_5_6_reject_thinking_off_sampling_and_forced_tool_choice() {
    let key = key_or_skip!();
    for model in ["claude-opus-5-6", "claude-sonnet-5-6"] {
        let cases = [
            (
                json!({"model": model, "max_tokens": 1, "messages": [{"role": "user", "content": "hi"}], "thinking": {"type": "disabled"}}),
                "thinking.type.disabled",
            ),
            (
                json!({"model": model, "max_tokens": 1, "messages": [{"role": "user", "content": "hi"}], "thinking": {"type": "between_tools"}}),
                "thinking.type.between_tools",
            ),
            (
                json!({"model": model, "max_tokens": 2048, "messages": [{"role": "user", "content": "hi"}], "thinking": {"type": "enabled", "budget_tokens": 1024}}),
                "thinking.type.enabled",
            ),
            (
                json!({"model": model, "max_tokens": 1, "messages": [{"role": "user", "content": "hi"}], "temperature": 0.5}),
                "deprecated",
            ),
            (
                json!({"model": model, "max_tokens": 1, "messages": [{"role": "user", "content": "hi"}], "tools": [{"name": "noop", "input_schema": {"type": "object"}}], "tool_choice": {"type": "any"}}),
                "not supported",
            ),
            (
                json!({"model": model, "max_tokens": 1, "messages": [{"role": "user", "content": "hi"}], "tools": [{"name": "noop", "input_schema": {"type": "object"}}], "tool_choice": {"type": "tool", "name": "noop"}}),
                "not supported",
            ),
        ];
        for (body, expected) in cases {
            let (code, response) = msg(MESSAGES_PATH, &body, &key);
            let message = assert_400(code, &response);
            assert!(message.contains(expected), "{model}: expected `{expected}` in `{message}`");
        }
    }
}

#[test]
fn live_400_opus_5_6_and_sonnet_5_6_beta_controls_require_their_headers() {
    let key = key_or_skip!();
    for model in ["claude-opus-5-6", "claude-sonnet-5-6"] {
        let cases = [
            (
                json!({"model": model, "max_tokens": 1, "thinking": {"type": "adaptive", "display": "updates"}, "messages": [{"role": "user", "content": "hi"}]}),
                "display",
            ),
            (
                json!({"model": model, "max_tokens": 1, "thinking": {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "drop_block"}}, "messages": [{"role": "user", "content": "hi"}]}),
                "block_binding",
            ),
            (
                json!({"model": model, "max_tokens": 1, "messages": [{"role": "system", "content": [], "output_config": {"effort": "low"}}, {"role": "user", "content": "hi"}]}),
                "output_config",
            ),
            (
                json!({"model": model, "max_tokens": 1, "messages": [{"role": "user", "content": "hi"}, {"role": "system", "clear_at": "next_user_message", "content": "one turn"}]}),
                "clear_at",
            ),
        ];
        for (body, field) in cases {
            let (code, response) = msg(MESSAGES_PATH, &body, &key);
            let message = assert_400(code, &response);
            assert!(message.contains(field), "{model}: unexpected message for {field}: {message}");
        }
    }
}
