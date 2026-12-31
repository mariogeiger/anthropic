//! Fast mode in a request: where `speed` is written, which header it needs, and
//! what it costs.

use super::*;
use crate::BetaFeature;
use crate::context::Opening;
use serde_json::Value;

fn sent(model: impl Into<Model>) -> (Value, Vec<BetaFeature>) {
    let context = Context::new(Opening::None);
    let request = Request::new(&context, model, 1024).unwrap();
    (serde_json::to_value(&request).unwrap(), request.required_beta_features().collect())
}

#[test]
fn fast_mode_is_asked_for_by_name_and_only_opus_5_needs_its_header() {
    let models: [(Model, &[BetaFeature]); 3] = [
        (Model::fable_5_2().with_speed(Speed::Fast).into(), &[]),
        (Model::opus_5_5().with_speed(Speed::Fast).into(), &[]),
        (Model::opus_5().with_speed(Speed::Fast).into(), &[BetaFeature::FastMode]),
    ];
    for (model, beta) in models {
        assert!(model.id().fast_price_per_mtok().is_some());
        let (body, needed) = sent(model);
        assert_eq!(body["speed"], "fast");
        assert_eq!(needed, beta);
    }
    assert_eq!(BetaFeature::FastMode.as_str(), "fast-mode-2026-02-01");
}

#[test]
fn a_request_at_standard_speed_says_nothing_of_speed() {
    let models: [Model; 4] = [
        Model::fable_5_2().into(),
        Model::opus_5_5().with_speed(Speed::Standard).into(),
        Model::opus_5().into(),
        Model::opus_5_6().into(),
    ];
    for model in models {
        let (body, needed) = sent(model);
        assert!(body.get("speed").is_none());
        assert!(needed.is_empty());
    }
}

#[test]
fn fast_mode_has_the_documented_prices() {
    let price = |input, cache_read, output| {
        Some(Pricing {
            input_cents_per_mtok: input,
            cache_read_input_cents_per_mtok: cache_read,
            output_cents_per_mtok: output,
        })
    };
    assert_eq!(ModelId::Fable5_2.fast_price_per_mtok(), price(1_600, 40, 8_000));
    assert_eq!(ModelId::Opus5_5.fast_price_per_mtok(), price(800, 40, 4_000));
    assert_eq!(ModelId::Opus5.fast_price_per_mtok(), price(1_000, 100, 5_000));
    assert_eq!(ModelId::Opus5_6.fast_price_per_mtok(), None);
    assert_eq!(ModelId::Haiku5_5.fast_price_per_mtok(), None);
}
