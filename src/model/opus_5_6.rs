//! Claude Opus 5.6 parameters and its always-on thinking controls.

use crate::ThinkingDisplayWithUpdates;
use crate::values::api_enum;

api_enum! {
    /// How much thinking Claude Opus 5.6 spends.
    ///
    /// Thinking cannot be disabled on this model, so effort is its only depth,
    /// latency, and cost control.
    Opus5_6Effort {
        /// The least thinking.
        Low => "low",
        /// Moderate thinking and the documented default.
        Medium => "medium",
        /// Deep thinking for difficult work.
        High => "high",
        /// More exploration than `high`.
        Xhigh => "xhigh",
        /// The most thinking.
        Max => "max",
    }
}

/// Claude Opus 5.6's per-call parameters.
///
/// Thinking is always adaptive: `disabled`, `between_tools`, and legacy
/// fixed-budget thinking are all rejected, and sampling parameters
/// (`temperature`, `top_p`, `top_k`) are refused as deprecated. Forced tool
/// choice is likewise rejected and is checked when
/// [`crate::request::Request::with_tool_choice`] combines the model and choice.
/// A type of its own, not an alias of [`crate::model::Opus5_5`], because each
/// model's accepted parameters belong to its own type so a later divergence
/// widens nothing.
///
/// ```compile_fail,E0599
/// let _ = anthropic::request::Model::opus_5_6().with_thinking_off();
/// ```
///
/// ```compile_fail,E0599
/// let _ = anthropic::request::Model::opus_5_6().with_temperature(anthropic::request::Temperature::default());
/// ```
pub struct Opus5_6 {
    /// Which safe subset of thinking text the provider returns.
    pub display: ThinkingDisplayWithUpdates,
    /// How much work the model spends over the complete supported range.
    pub effort: Opus5_6Effort,
}

impl Default for Opus5_6 {
    fn default() -> Self {
        Self { display: ThinkingDisplayWithUpdates::Omitted, effort: Opus5_6Effort::Medium }
    }
}

impl Opus5_6 {
    /// The documented defaults: adaptive thinking, no returned thinking text,
    /// and medium effort.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets how much work the model spends.
    pub fn with_effort(mut self, effort: Opus5_6Effort) -> Self {
        self.effort = effort;
        self
    }

    /// Chooses whether summaries, progress updates, or no thinking text returns.
    pub fn with_display(mut self, display: ThinkingDisplayWithUpdates) -> Self {
        self.display = display;
        self
    }
}
