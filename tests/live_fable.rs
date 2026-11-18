//! Live checks of the Claude Fable models against the real Messages API.
//!
//! Gated on a `.key` in the crate root like the rest of the live suite, and
//! further on the org having the model: Fable is access-gated, and an org
//! without it answers every request, valid or not, with a 404 that these tests
//! treat as a skip. Fable 5.2 was first exercised on 2026-11-18 and agrees with
//! Fable 5.1 on everything measured, so the rejected-combination cases run both.
//!
//! The Fable 5 cases (added 2026-06-18) skipped on the test org that first ran them:
//! Fable 5 is access-gated and returned 404 "not available", so they assert the
//! documented behavior for orgs that do have access.
//!
//! The Fable 5.1 cases (added 2026-09-02) encode its published GA behavior.
//! Stable controls and all five beta headers were exercised first-party on
//! 2026-09-03. A separate bounded probe against the configured inference
//! gateway found that its model catalog does not yet list Fable 5.1 and its
//! credential rejects the model with `key_model_access_denied`; this deployment
//! gap remains recorded rather than being mistaken for the first-party grammar.

#[macro_use]
mod live_harness;
use live_harness::*;

use anthropic::MESSAGES_PATH;
use anthropic::PrefixMismatchBehavior;
use anthropic::ThinkingDisplayWithUpdates;
use anthropic::context::{Context, Opening, Tool};
use anthropic::request::{Fable5_1Effort, Fable5_2Effort, Fable5Effort, Model, Request};
use anthropic::response::Response;
use anthropic::system::{PerMessageEffort, SystemBlock, ToolReference};
use serde_json::json;

#[test]
fn live_ok_fable_5_1_summarized_xhigh() {
    let key = key_or_skip!();
    let ctx = user_ctx("Think briefly, then reply with the single word: ok");
    let model =
        Model::fable_5_1().with_display(ThinkingDisplayWithUpdates::Summarized).with_effort(Fable5_1Effort::Xhigh);
    let (code, body) = post(MESSAGES_PATH, &Request::new(&ctx, model, 64).unwrap(), &key);
    if fable5_unavailable(code, &body) {
        return;
    }
    assert_ok(code, &body);
    assert_eq!(body["model"], "claude-fable-5-1");
    let response = Response::decode(&body.to_string()).expect("Fable 5.1 response decodes");
    assert!(!response.blocks.is_empty());
}

#[test]
fn live_ok_fable_5_1_beta_controls_and_inferred_headers() {
    let key = key_or_skip!();
    let mut ctx = Context::new(Opening::None).with_tools(vec![Tool::new("noop", json!({"type": "object"}))]);
    ctx.push_effort(PerMessageEffort::Low);
    ctx.push_user_text("Reply with the single word: ok");
    ctx.push_system(vec![SystemBlock::tool_removal(ToolReference::tool("noop"))]).unwrap();
    ctx.push_turn_scoped_text("Use one word.").unwrap();
    let request = Request::new(&ctx, Model::fable_5_1().with_display(ThinkingDisplayWithUpdates::Updates), 1)
        .unwrap()
        .with_prefix_mismatch_behavior(PrefixMismatchBehavior::DropBlock)
        .unwrap();
    assert_eq!(request.required_beta_features().count(), 5);
    let (code, body) = post_request(&request, &key);
    if fable5_unavailable(code, &body) {
        return;
    }
    assert_ok(code, &body);
    let response = Response::from_json(&body).unwrap();
    assert_eq!(response.input_transformations, Some(Vec::new()));
}

#[test]
fn live_ok_fable_5_2_summarized_xhigh() {
    let key = key_or_skip!();
    let ctx = user_ctx("Think briefly, then reply with the single word: ok");
    let model =
        Model::fable_5_2().with_display(ThinkingDisplayWithUpdates::Summarized).with_effort(Fable5_2Effort::Xhigh);
    let (code, body) = post(MESSAGES_PATH, &Request::new(&ctx, model, 64).unwrap(), &key);
    if fable5_unavailable(code, &body) {
        return;
    }
    assert_ok(code, &body);
    assert_eq!(body["model"], "claude-fable-5-2");
    let response = Response::decode(&body.to_string()).expect("Fable 5.2 response decodes");
    assert!(!response.blocks.is_empty());
}

#[test]
fn live_ok_fable_5_2_beta_controls_and_inferred_headers() {
    let key = key_or_skip!();
    let mut ctx = Context::new(Opening::None).with_tools(vec![Tool::new("noop", json!({"type": "object"}))]);
    ctx.push_effort(PerMessageEffort::Low);
    ctx.push_user_text("Reply with the single word: ok");
    ctx.push_system(vec![SystemBlock::tool_removal(ToolReference::tool("noop"))]).unwrap();
    ctx.push_turn_scoped_text("Use one word.").unwrap();
    let request = Request::new(&ctx, Model::fable_5_2().with_display(ThinkingDisplayWithUpdates::Updates), 1)
        .unwrap()
        .with_prefix_mismatch_behavior(PrefixMismatchBehavior::DropBlock)
        .unwrap();
    assert_eq!(request.required_beta_features().count(), 5);
    let (code, body) = post_request(&request, &key);
    if fable5_unavailable(code, &body) {
        return;
    }
    assert_ok(code, &body);
    let response = Response::from_json(&body).unwrap();
    assert_eq!(response.input_transformations, Some(Vec::new()));
}

#[test]
fn live_ok_fable_5_updates_display() {
    let key = key_or_skip!();
    let ctx = user_ctx("Reply ok");
    let request = Request::new(&ctx, Model::fable_5().with_display(ThinkingDisplayWithUpdates::Updates), 1).unwrap();
    let (code, body) = post_request(&request, &key);
    if fable5_unavailable(code, &body) {
        return;
    }
    assert_ok(code, &body);
}

#[test]
fn live_ok_fable_5_default() {
    // The crate's default Fable 5 body: always-on adaptive thinking (omitted
    // display), effort high, no sampling. Accepted (200) on orgs with access.
    let key = key_or_skip!();
    let ctx = user_ctx("Reply with the single word: ok");
    let (code, body) = post(MESSAGES_PATH, &Request::new(&ctx, Model::fable_5(), 16).unwrap(), &key);
    if fable5_unavailable(code, &body) {
        return;
    }
    assert_ok(code, &body);
    assert_eq!(body["model"], "claude-fable-5");
}

#[test]
fn live_ok_fable_5_summarized_xhigh() {
    // `xhigh` + summarized thinking — exercises `Fable5Effort::Xhigh` and the
    // visible-reasoning display.
    let key = key_or_skip!();
    let ctx = user_ctx("Think briefly, then reply: ok");
    let model = Model::fable_5().with_display(ThinkingDisplayWithUpdates::Summarized).with_effort(Fable5Effort::Xhigh);
    let (code, body) = post(MESSAGES_PATH, &Request::new(&ctx, model, 16).unwrap(), &key);
    if fable5_unavailable(code, &body) {
        return;
    }
    assert_ok(code, &body);
}

#[test]
fn live_400_fable_5_1_and_5_2_reject_disabled_thinking_and_forced_tool_choice() {
    let key = key_or_skip!();
    let cases = ["claude-fable-5-1", "claude-fable-5-2"].into_iter().flat_map(|model| {
        [
            json!({
                "model": model, "max_tokens": 16,
                "messages": [{"role": "user", "content": "hi"}],
                "thinking": {"type": "disabled"},
            }),
            json!({
                "model": model, "max_tokens": 16,
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": 0.5,
            }),
            json!({
                "model": model, "max_tokens": 16,
                "messages": [{"role": "user", "content": "call noop"}],
                "tools": [{"name": "noop", "input_schema": {"type": "object", "properties": {}}}],
                "tool_choice": {"type": "tool", "name": "noop"},
            }),
        ]
    });
    for body in cases {
        let (code, response) = msg(MESSAGES_PATH, &body, &key);
        if fable5_unavailable(code, &response) {
            return;
        }
        assert_400(code, &response);
    }
}

#[test]
fn live_400_fable_5_1_and_5_2_beta_controls_require_their_headers() {
    let key = key_or_skip!();
    for model in ["claude-fable-5-1", "claude-fable-5-2"] {
        fable_beta_controls_require_their_headers(&key, model);
    }
}

fn fable_beta_controls_require_their_headers(key: &str, model: &str) {
    let common = || json!({"model": model, "max_tokens": 1});
    let mut updates = common();
    updates["thinking"] = json!({"type": "adaptive", "display": "updates"});
    updates["messages"] = json!([{"role": "user", "content": "hi"}]);
    let mut binding = common();
    binding["thinking"] = json!({"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "drop_block"}});
    binding["messages"] = json!([{"role": "user", "content": "hi"}]);
    let mut effort = common();
    effort["messages"] = json!([
        {"role": "system", "content": [], "output_config": {"effort": "low"}},
        {"role": "user", "content": "hi"}
    ]);
    let mut scoped = common();
    scoped["messages"] = json!([
        {"role": "user", "content": "hi"},
        {"role": "system", "clear_at": "next_user_message", "content": "one turn"}
    ]);

    for (body, field) in
        [(updates, "display"), (binding, "block_binding"), (effort, "output_config"), (scoped, "clear_at")]
    {
        let (code, response) = msg(MESSAGES_PATH, &body, key);
        if fable5_unavailable(code, &response) {
            return;
        }
        let message = assert_400(code, &response);
        assert!(message.contains(field), "unexpected message for {field}: {message}");
    }
}

#[test]
fn live_400_fable_5_disabled_thinking() {
    // Fable 5 has no thinking-off state: `{type:"disabled"}` 400s — why `Fable5`
    // always emits adaptive thinking and exposes only `display` (no off variant,
    // unlike `Opus4_8Thinking::Off`).
    let key = key_or_skip!();
    let body = json!({
        "model": "claude-fable-5", "max_tokens": 16,
        "messages": [{"role": "user", "content": "hi"}],
        "thinking": {"type": "disabled"},
    });
    let (code, resp) = msg(MESSAGES_PATH, &body, &key);
    if fable5_unavailable(code, &resp) {
        return;
    }
    assert_400(code, &resp);
}

#[test]
fn live_400_fable_5_temperature() {
    // Fable 5 rejects sampling params (like Opus) — why `Fable5` carries no temperature.
    let key = key_or_skip!();
    let body = json!({
        "model": "claude-fable-5", "max_tokens": 16,
        "messages": [{"role": "user", "content": "hi"}], "temperature": 0.5,
    });
    let (code, resp) = msg(MESSAGES_PATH, &body, &key);
    if fable5_unavailable(code, &resp) {
        return;
    }
    assert_400(code, &resp);
}
