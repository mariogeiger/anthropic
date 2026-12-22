use super::*;
use crate::context::{CacheSlot, Opening, Tool};
use crate::prompt_cache::{CacheKeys, Position, PrefixTokens, PromptCache};
use crate::system::{PerMessageEffort, SystemBlock, ToolReference};
use crate::tool_choice::ToolChoice;
use crate::{BetaFeature, CacheTtl, PrefixMismatchBehavior};
use serde_json::Value;
use std::time::Duration;

fn req(m: impl Into<Model>) -> Value {
    serde_json::to_value(Request::new(&Context::new(Opening::None), m, 1024).unwrap()).unwrap()
}

#[test]
fn opus_5_6_default_and_constants() {
    let v = req(Model::opus_5_6());
    assert_eq!(v["model"], "claude-opus-5-6");
    assert_eq!(v["thinking"], serde_json::json!({"type": "adaptive", "display": "omitted"}));
    assert_eq!(v["output_config"]["effort"], "medium");
    assert!(v.get("temperature").is_none());

    let id = ModelId::Opus5_6;
    assert_eq!(id.api_id(), "claude-opus-5-6");
    assert_eq!(id.context_window_tokens(), 1_000_000);
    assert_eq!(id.max_output_tokens(), 128_000);
    assert_eq!(id.min_cacheable_prefix_tokens(), 512);
    assert_eq!(id.knowledge_cutoff(), YearMonth::new(2026, Month::October));
    assert_eq!(id.training_cutoff(), YearMonth::new(2026, Month::October));
    assert_eq!(
        id.price_per_mtok(),
        Pricing { input_cents_per_mtok: 400, cache_read_input_cents_per_mtok: 20, output_cents_per_mtok: 2_000 }
    );
    assert_eq!(id.long_prompt_threshold_tokens(), None);
    assert!(id.accepts_mid_conversation_system_message());
    assert!(id.accepts_per_message_effort());
    assert!(!id.accepts_forced_tool_choice());
    assert!(!id.accepts_prefill());
}

#[test]
fn sonnet_5_6_default_and_constants() {
    let v = req(Model::sonnet_5_6());
    assert_eq!(v["model"], "claude-sonnet-5-6");
    assert_eq!(v["thinking"], serde_json::json!({"type": "adaptive", "display": "omitted"}));
    assert_eq!(v["output_config"]["effort"], "medium");
    assert!(v.get("temperature").is_none());

    let id = ModelId::Sonnet5_6;
    assert_eq!(id.api_id(), "claude-sonnet-5-6");
    assert_eq!(id.context_window_tokens(), 1_000_000);
    assert_eq!(id.max_output_tokens(), 128_000);
    assert_eq!(id.min_cacheable_prefix_tokens(), 512);
    assert_eq!(id.knowledge_cutoff(), YearMonth::new(2026, Month::October));
    assert_eq!(id.training_cutoff(), YearMonth::new(2026, Month::October));
    assert_eq!(
        id.price_per_mtok(),
        Pricing { input_cents_per_mtok: 200, cache_read_input_cents_per_mtok: 10, output_cents_per_mtok: 1_000 }
    );
    assert_eq!(id.long_prompt_threshold_tokens(), None);
    assert!(id.accepts_mid_conversation_system_message());
    assert!(id.accepts_per_message_effort());
    assert!(!id.accepts_forced_tool_choice());
    assert!(!id.accepts_prefill());
}

#[test]
fn opus_5_6_and_sonnet_5_6_support_every_documented_effort_and_display() {
    for (effort, name) in [
        (Opus5_6Effort::Low, "low"),
        (Opus5_6Effort::Medium, "medium"),
        (Opus5_6Effort::High, "high"),
        (Opus5_6Effort::Xhigh, "xhigh"),
        (Opus5_6Effort::Max, "max"),
    ] {
        let v = req(Model::opus_5_6().with_display(ThinkingDisplayWithUpdates::Summarized).with_effort(effort));
        assert_eq!(v["thinking"]["display"], "summarized");
        assert_eq!(v["output_config"]["effort"], name);
    }

    for (effort, name) in [
        (Sonnet5_6Effort::Low, "low"),
        (Sonnet5_6Effort::Medium, "medium"),
        (Sonnet5_6Effort::High, "high"),
        (Sonnet5_6Effort::Xhigh, "xhigh"),
        (Sonnet5_6Effort::Max, "max"),
    ] {
        let v = req(Model::sonnet_5_6().with_display(ThinkingDisplayWithUpdates::Summarized).with_effort(effort));
        assert_eq!(v["thinking"]["display"], "summarized");
        assert_eq!(v["output_config"]["effort"], name);
    }
}

#[test]
fn opus_5_6_and_sonnet_5_6_infer_all_five_beta_headers() {
    let mut ctx =
        Context::new(Opening::None).with_tools(vec![Tool::new("noop", serde_json::json!({"type": "object"}))]);
    ctx.push_effort(PerMessageEffort::Low);
    ctx.push_user_text("hi");
    ctx.push_system(vec![SystemBlock::tool_removal(ToolReference::tool("noop"))]).unwrap();
    ctx.push_turn_scoped_text("brief").unwrap();

    for model in [
        Model::from(Model::opus_5_6().with_display(ThinkingDisplayWithUpdates::Updates)),
        Model::from(Model::sonnet_5_6().with_display(ThinkingDisplayWithUpdates::Updates)),
    ] {
        let request = Request::new(&ctx, model, 16)
            .unwrap()
            .with_prefix_mismatch_behavior(PrefixMismatchBehavior::DropBlock)
            .unwrap();
        assert_eq!(
            request.required_beta_features().collect::<Vec<_>>(),
            vec![
                BetaFeature::MidConversationOutputConfig,
                BetaFeature::MidConversationToolChanges,
                BetaFeature::ThinkingDisplayUpdates,
                BetaFeature::ThinkingBindingControls,
                BetaFeature::MidConversationSystemClearAt,
            ]
        );
        let value = serde_json::to_value(request).unwrap();
        assert_eq!(value["thinking"]["display"], "updates");
        assert_eq!(value["thinking"]["block_binding"]["prefix_mismatch_behavior"], "drop_block");
    }
}

#[test]
fn opus_5_6_and_sonnet_5_6_refuse_forced_tool_choice_and_prefill() {
    let mut ctx =
        Context::new(Opening::None).with_tools(vec![Tool::new("noop", serde_json::json!({"type": "object"}))]);
    ctx.push_user_text("hi");

    for (model, id) in
        [(Model::from(Model::opus_5_6()), ModelId::Opus5_6), (Model::from(Model::sonnet_5_6()), ModelId::Sonnet5_6)]
    {
        assert_eq!(
            Request::new(&ctx, model, 16).unwrap().with_tool_choice(ToolChoice::any()).err(),
            Some(RequestError::ForcedToolChoiceUnsupported { model: id, choice: "any" })
        );
    }

    for (model, id) in
        [(Model::from(Model::opus_5_6()), ModelId::Opus5_6), (Model::from(Model::sonnet_5_6()), ModelId::Sonnet5_6)]
    {
        assert_eq!(
            Request::new(&ctx, model, 16).unwrap().with_tool_choice(ToolChoice::tool("noop")).err(),
            Some(RequestError::ForcedToolChoiceUnsupported { model: id, choice: "tool" })
        );
    }

    assert!(Request::new(&ctx, Model::opus_5_6(), 16).unwrap().with_tool_choice(ToolChoice::auto()).is_ok());
    assert!(Request::new(&ctx, Model::opus_5_6(), 16).unwrap().with_tool_choice(ToolChoice::none()).is_ok());
    assert!(Request::new(&ctx, Model::sonnet_5_6(), 16).unwrap().with_tool_choice(ToolChoice::auto()).is_ok());
    assert!(Request::new(&ctx, Model::sonnet_5_6(), 16).unwrap().with_tool_choice(ToolChoice::none()).is_ok());

    let mut open = Context::new(Opening::None);
    open.push_user_text("Name a colour.");
    open.push_assistant_text("Blue");
    assert_eq!(
        Request::new(&open, Model::opus_5_6(), 1).err(),
        Some(RequestError::PrefillUnsupported { model: ModelId::Opus5_6 })
    );
    assert_eq!(
        Request::new(&open, Model::sonnet_5_6(), 1).err(),
        Some(RequestError::PrefillUnsupported { model: ModelId::Sonnet5_6 })
    );
}

#[test]
fn opus_5_6_and_sonnet_5_6_keep_prompt_cache_across_effort_and_display_changes() {
    let mut ctx = Context::new(Opening::cached_instruction("system", CacheSlot::S0, CacheTtl::FiveMinutes));
    ctx.push_user_text("hello");
    let sizes = PrefixTokens::new(vec![600], 608);

    for (first, second) in [
        (
            Model::from(Model::opus_5_6().with_effort(Opus5_6Effort::Low)),
            Model::from(
                Model::opus_5_6().with_display(ThinkingDisplayWithUpdates::Summarized).with_effort(Opus5_6Effort::Max),
            ),
        ),
        (
            Model::from(Model::sonnet_5_6().with_effort(Sonnet5_6Effort::Low)),
            Model::from(
                Model::sonnet_5_6()
                    .with_display(ThinkingDisplayWithUpdates::Summarized)
                    .with_effort(Sonnet5_6Effort::Max),
            ),
        ),
    ] {
        let mut cache = PromptCache::new();
        let req1 = Request::new(&ctx, first, 1).unwrap();
        let req2 = Request::new(&ctx, second, 1).unwrap();
        cache.serve(&CacheKeys::of(&req1), Duration::ZERO, &sizes).unwrap();
        let served = cache.serve(&CacheKeys::of(&req2), Duration::from_secs(1), &sizes).unwrap();
        assert_eq!(served.read.map(|r| r.position), Some(Position::System(0)));
        assert_eq!(served.usage.cache_read_input_tokens, 600);
        assert_eq!(served.usage.cache_creation.total(), 0);
    }
}
