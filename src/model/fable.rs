//! Claude Fable 5.2, Fable 5.1, and Fable 5 parameters and their always-on
//! thinking controls.

use crate::values::api_enum;
use crate::{Speed, ThinkingDisplayWithUpdates};

/// Fable 5.2's per-call parameters.
///
/// Thinking is always adaptive: disabling it, `between_tools` and the legacy
/// fixed-budget form are all rejected, and so is `temperature`. Like Fable 5.1,
/// and unlike Fable 5, forced tool choice is also rejected; that request-level
/// relation is enforced by [`crate::request::Request::with_tool_choice`]. A
/// type of its own, not an alias of [`Fable5_1`], because a model's accepted
/// parameters are what its type is for: the two agree today (measured
/// 2026-11-18), and nothing says they will tomorrow.
///
/// ```compile_fail
/// let _ = anthropic::request::Model::fable_5_2().with_thinking_off();
/// ```
pub struct Fable5_2 {
    /// Which safe subset of thinking text the provider returns.
    pub display: ThinkingDisplayWithUpdates,
    /// How much work the model spends over the complete supported range.
    pub effort: Fable5_2Effort,
    /// How fast it answers.
    pub speed: Speed,
}

impl Default for Fable5_2 {
    fn default() -> Self {
        Self { display: ThinkingDisplayWithUpdates::Omitted, effort: Fable5Effort::High, speed: Speed::Standard }
    }
}

impl Fable5_2 {
    /// The documented defaults: adaptive thinking, no returned thinking text,
    /// high effort, and standard speed.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets how much work the model spends.
    pub fn with_effort(mut self, effort: Fable5_2Effort) -> Self {
        self.effort = effort;
        self
    }

    /// Chooses whether summaries, progress updates, or no thinking text returns.
    pub fn with_display(mut self, display: ThinkingDisplayWithUpdates) -> Self {
        self.display = display;
        self
    }

    /// Chooses how fast it answers.
    pub fn with_speed(mut self, speed: Speed) -> Self {
        self.speed = speed;
        self
    }
}

/// Fable 5.2 accepts the same five effort levels as Fable 5.
pub type Fable5_2Effort = Fable5Effort;

/// Fable 5.1's per-call parameters.
///
/// Thinking is always adaptive: disabling it and the legacy fixed-budget form
/// are both rejected. Unlike Fable 5, forced tool choice is also rejected; that
/// request-level relation is enforced by [`crate::request::Request::with_tool_choice`].
///
/// ```compile_fail
/// let _ = anthropic::request::Model::fable_5_1().with_thinking_off();
/// ```
pub struct Fable5_1 {
    /// Which safe subset of thinking text the provider returns.
    pub display: ThinkingDisplayWithUpdates,
    /// How much work the model spends over the complete supported range.
    pub effort: Fable5_1Effort,
}

impl Default for Fable5_1 {
    fn default() -> Self {
        Self { display: ThinkingDisplayWithUpdates::Omitted, effort: Fable5Effort::High }
    }
}

impl Fable5_1 {
    /// The documented defaults: adaptive thinking, no returned thinking text,
    /// and high effort.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets how much work the model spends.
    pub fn with_effort(mut self, effort: Fable5_1Effort) -> Self {
        self.effort = effort;
        self
    }

    /// Chooses whether summaries, progress updates, or no thinking text returns.
    pub fn with_display(mut self, display: ThinkingDisplayWithUpdates) -> Self {
        self.display = display;
        self
    }
}

/// Fable 5.1 accepts the same five effort levels as Fable 5.
pub type Fable5_1Effort = Fable5Effort;

// Frontier tier. No sampling (temperature/top_p/top_k rejected). Thinking is
// always on: `{type: "disabled"}` and legacy `{type: "enabled", budget_tokens}`
// both 400, so unlike Opus 4.8 there is no "off" state — the only knob is
// `display`. Depth is controlled by `output_config.effort` (low..=max, incl.
// xhigh). `display` defaults to `Omitted` (blocks stream, text empty).

/// Fable 5's per-call parameters.
///
/// Thinking is always on: both `{type: "disabled"}` and the legacy fixed-budget
/// form are refused, so unlike Opus 4.8 there is no off state to express. Depth is
/// [`Fable5Effort`]; visibility is `display`.
pub struct Fable5 {
    /// Whether reasoning text is sent back. `Omitted` by default.
    pub display: ThinkingDisplayWithUpdates,
    /// How much thinking to spend.
    pub effort: Fable5Effort,
}

impl Default for Fable5 {
    fn default() -> Self {
        Self { display: ThinkingDisplayWithUpdates::Omitted, effort: Fable5Effort::High }
    }
}

impl Fable5 {
    /// The default parameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets how much thinking to spend.
    pub fn with_effort(mut self, effort: Fable5Effort) -> Self {
        self.effort = effort;
        self
    }

    /// Set the thinking summary visibility. Thinking can't be turned off on
    /// Fable 5; pass `Summarized` for visible reasoning text, `Omitted` (default)
    /// for empty thinking blocks.
    pub fn with_display(mut self, display: ThinkingDisplayWithUpdates) -> Self {
        self.display = display;
        self
    }
}

api_enum! {
    /// How much thinking Fable 5 spends, as `output_config.effort`. The full
    /// Opus-tier range: thinking cannot be turned off on this model, so effort is
    /// the only depth control it has.
    Fable5Effort {
        /// The least thinking.
        Low => "low",
        /// Between `low` and `high`.
        Medium => "medium",
        /// The documented default.
        High => "high",
        /// Above `high`. Opus-tier and Fable only; Sonnet 4.6 rejects it.
        Xhigh => "xhigh",
        /// The most thinking.
        Max => "max",
    }
}
