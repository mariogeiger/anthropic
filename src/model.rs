//! One type per model, carrying only the parameters that model accepts.
//!
//! The API returns 400 for a parameter a model does not take, and the subsets
//! differ per model in ways no shared struct can express honestly. So each model
//! is its own type: a parameter Sonnet 4.6 rejects does not exist on `Sonnet4_6`,
//! and the compiler refuses the request the API would have refused.
//!
//! The differences are not cosmetic. Thinking is always on for Opus 5.5,
//! Fable 5.2, Fable 5.1, and Fable 5 and has no off state; Opus 5.5, Sonnet 5.5,
//! Fable 5.2 and Fable 5.1 refuse forced tool choice. On Opus 4.8, "off" is an *omitted*
//! `thinking` field; on Opus 5 and Sonnet 5 an omitted field means thinking stays
//! *on*, so off must be stated, and Sonnet 5.5 states it as `between_tools`.
//! Where the accepted effort range depends on whether thinking is on, effort
//! lives inside the thinking state, as in [`Opus5Thinking`]. Mutually exclusive
//! settings are sum types, never two optional fields a caller must keep in sync,
//! as in [`Sonnet4_6Sampling`].
//!
//! Alongside the parameters, [`ModelId`] carries the documented per-model
//! constants: context window, maximum output, cacheable-prefix minimum,
//! knowledge and training cutoffs, and list pricing.

#![allow(non_camel_case_types)]

use crate::values::api_enum;
use crate::{ThinkingDisplay, ThinkingDisplayWithUpdates};

// ── Temperature ──────────────────────────────────────────────────────────────

/// Sampling temperature. API-accepted range is `[0.0, 1.0]` and the value must
/// be finite — constructing a `Temperature` is the only way to prove that,
/// so downstream code never has to re-check.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Temperature(f32);

/// Why a temperature was refused.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TemperatureError {
    /// Value was NaN or infinite.
    NotFinite,
    /// Value was finite but outside the API-accepted `[0.0, 1.0]` range.
    OutOfRange(f32),
}

impl std::fmt::Display for TemperatureError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TemperatureError::NotFinite => write!(f, "temperature must be finite"),
            TemperatureError::OutOfRange(v) => write!(f, "temperature {v} is outside [0.0, 1.0]"),
        }
    }
}

impl std::error::Error for TemperatureError {}

impl Temperature {
    /// A temperature, if the value is finite and within `[0.0, 1.0]`.
    pub fn new(v: f32) -> Result<Self, TemperatureError> {
        if !v.is_finite() {
            Err(TemperatureError::NotFinite)
        } else if !(0.0..=1.0).contains(&v) {
            Err(TemperatureError::OutOfRange(v))
        } else {
            Ok(Self(v))
        }
    }

    /// The value.
    pub fn get(self) -> f32 {
        self.0
    }
}

impl Default for Temperature {
    /// API default is `1.0` (per Anthropic docs).
    fn default() -> Self {
        Self(1.0)
    }
}

// ── Model variants ───────────────────────────────────────────────────────────

/// Model identity without per-call parameters. Used where only the `model`
/// field is meaningful (e.g. `CountRequest`, which ignores sampling/thinking).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelId {
    /// `claude-fable-5-2`, the current frontier tier.
    Fable5_2,
    /// `claude-fable-5-1`, the prior frontier tier.
    Fable5_1,
    /// `claude-fable-5`, the prior frontier tier.
    Fable5,
    /// `claude-opus-5-5`, the current Opus tier.
    Opus5_5,
    /// `claude-opus-5`, the prior Opus tier.
    Opus5,
    /// `claude-opus-4-8`, the prior Opus tier.
    Opus4_8,
    /// `claude-haiku-5-5`, the current small tier.
    Haiku5_5,
    /// `claude-sonnet-5-5`, the current Sonnet tier.
    Sonnet5_5,
    /// `claude-sonnet-5`, the prior Sonnet tier.
    Sonnet5,
    /// `claude-sonnet-4-6`, the prior Sonnet tier.
    Sonnet4_6,
    /// `claude-haiku-4-5`, the prior small tier.
    Haiku4_5,
}

/// Standard list price per million tokens (MTok), in US cents (e.g. 500 = $5.00).
///
/// Cache reads are explicit because the rate is not one fraction of the base input
/// price: Fable 5.2 and Fable 5.1 read at 2.5% of it ($0.20 and $0.25), Opus 5.5
/// and Sonnet 5.5 at 5% ($0.20 and $0.10), and the other modeled models at the
/// usual 10%. Batch,
/// cache-write, promotional, and per-platform rates are not represented. A model
/// priced by prompt length has one `Pricing` per length tier; see
/// [`ModelId::price_per_mtok_for_prompt`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pricing {
    /// Price of a million uncached input tokens, in US cents.
    pub input_cents_per_mtok: u32,
    /// Price of a million input tokens read from prompt cache, in US cents.
    pub cache_read_input_cents_per_mtok: u32,
    /// Price of a million output tokens, in US cents.
    pub output_cents_per_mtok: u32,
}

/// A calendar month, used for documented model cutoff dates (no day granularity).
///
/// Readers plus one checked constructor, not public fields, because "the month, 1
/// through 12" is a claim a `pub month: u8` cannot keep. Ordering is derived and
/// therefore correct: the fields are declared most-significant first, so the
/// lexicographic order Rust derives *is* chronological order, and comparing two
/// cutoffs needs no helper.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct YearMonth {
    year: u16,
    month: Month,
}

impl YearMonth {
    /// A calendar month.
    pub fn new(year: u16, month: Month) -> Self {
        Self { year, month }
    }

    /// The year.
    pub fn year(self) -> u16 {
        self.year
    }

    /// The month.
    pub fn month(self) -> Month {
        self.month
    }

    /// The month as its ordinal, 1 for January through 12 for December.
    pub fn month_number(self) -> u8 {
        self.month as u8 + 1
    }
}

/// A month of the year.
///
/// Twelve variants rather than a range-checked integer, so there is no invalid
/// month to construct and no validation to run. Ordering is declaration order,
/// which is calendar order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Month {
    /// January.
    January,
    /// February.
    February,
    /// March.
    March,
    /// April.
    April,
    /// May.
    May,
    /// June.
    June,
    /// July.
    July,
    /// August.
    August,
    /// September.
    September,
    /// October.
    October,
    /// November.
    November,
    /// December.
    December,
}

impl Month {
    /// Every month, in calendar order.
    pub const ALL: [Month; 12] = [
        Month::January,
        Month::February,
        Month::March,
        Month::April,
        Month::May,
        Month::June,
        Month::July,
        Month::August,
        Month::September,
        Month::October,
        Month::November,
        Month::December,
    ];

    /// The month an ordinal names, 1 for January through 12 for December, or
    /// `None` for an ordinal that names no month.
    pub fn from_number(n: u8) -> Option<Self> {
        Self::ALL.get(usize::from(n.checked_sub(1)?)).copied()
    }
}

impl ModelId {
    /// The `model` field value sent on the wire.
    pub fn api_id(self) -> &'static str {
        match self {
            ModelId::Fable5_2 => "claude-fable-5-2",
            ModelId::Fable5_1 => "claude-fable-5-1",
            ModelId::Fable5 => "claude-fable-5",
            ModelId::Opus5_5 => "claude-opus-5-5",
            ModelId::Opus5 => "claude-opus-5",
            ModelId::Opus4_8 => "claude-opus-4-8",
            ModelId::Haiku5_5 => "claude-haiku-5-5",
            ModelId::Sonnet5_5 => "claude-sonnet-5-5",
            ModelId::Sonnet5 => "claude-sonnet-5",
            ModelId::Sonnet4_6 => "claude-sonnet-4-6",
            ModelId::Haiku4_5 => "claude-haiku-4-5",
        }
    }

    /// Minimum prefix length, in tokens, that this model will cache. A cached
    /// prefix shorter than this is a *silent* no-op — the API caches nothing and
    /// returns no error (detectable only via `usage.cache_read_input_tokens`), so
    /// this is documented behavior, not a request-validity rule the type system
    /// can enforce. Values per the Anthropic prompt-caching docs (first-party API;
    /// some platforms differ).
    pub fn min_cacheable_prefix_tokens(self) -> u32 {
        match self {
            ModelId::Fable5_2 | ModelId::Fable5_1 | ModelId::Fable5 => 512,
            ModelId::Opus5_5 | ModelId::Opus5 => 512,
            ModelId::Opus4_8 => 1_024,
            ModelId::Sonnet5_5 | ModelId::Haiku5_5 => 512,
            ModelId::Sonnet5 => 1_024,
            ModelId::Sonnet4_6 => 1_024,
            ModelId::Haiku4_5 => 4_096,
        }
    }

    /// Total context-window size in tokens. Input and output share this budget.
    pub fn context_window_tokens(self) -> u32 {
        match self {
            ModelId::Fable5_2 | ModelId::Fable5_1 | ModelId::Fable5 => 1_000_000,
            ModelId::Opus5_5 | ModelId::Opus5 => 1_000_000,
            ModelId::Opus4_8 => 1_000_000,
            ModelId::Sonnet5_5 | ModelId::Sonnet5 | ModelId::Haiku5_5 => 1_000_000,
            ModelId::Sonnet4_6 => 1_000_000,
            ModelId::Haiku4_5 => 200_000,
        }
    }

    /// Whether this model accepts a `{"role": "system"}` entry inside `messages`.
    ///
    /// A closed list, not a tier rule: the feature is documented as available on
    /// Fable 5.1, Fable 5, Mythos 5.1, Mythos 5, Opus 5.5, Opus 5, Opus 4.8,
    /// Sonnet 5.5, Haiku 5.5, and *not* on Sonnet 5, where the documentation says to use the top-level
    /// `system` field instead. Every model the list omits is therefore `false`
    /// here, so adding a model states its answer rather than inheriting a guess.
    ///
    /// Mid-conversation *tool* changes carry the same availability, and need no
    /// second predicate: a [`crate::system::SystemBlock::ToolAddition`] or
    /// `ToolRemoval` can only ride inside a system message, so refusing the
    /// message refuses the tool change with it.
    ///
    /// [`crate::request::Request::new`] refuses a conversation holding one on a
    /// model that answers `false`; see
    /// [`crate::request::RequestError::MidConversationSystemMessageUnsupported`]
    /// for why that is a runtime refusal rather than a type error.
    pub fn accepts_mid_conversation_system_message(self) -> bool {
        match self {
            ModelId::Fable5_2
            | ModelId::Fable5_1
            | ModelId::Fable5
            | ModelId::Opus5_5
            | ModelId::Opus5
            | ModelId::Opus4_8
            | ModelId::Sonnet5_5
            | ModelId::Haiku5_5 => true,
            ModelId::Sonnet5 | ModelId::Sonnet4_6 | ModelId::Haiku4_5 => false,
        }
    }

    /// Whether this model accepts an effort-only system message.
    ///
    /// The beta is a closed model list: Fable 5.1, Mythos 5.1, Opus 5.5, Opus 5,
    /// Sonnet 5.5, and Haiku 5.5. Mythos is not modeled by this crate.
    pub fn accepts_per_message_effort(self) -> bool {
        matches!(
            self,
            ModelId::Fable5_2
                | ModelId::Fable5_1
                | ModelId::Opus5_5
                | ModelId::Opus5
                | ModelId::Sonnet5_5
                | ModelId::Haiku5_5
        )
    }

    /// Whether this model accepts `tool_choice` values that force a call.
    ///
    /// Opus 5.5, Sonnet 5.5 and Fable 5.1 reject both `any` and a named
    /// `tool`, answering `tool_choice: type "tool" and "any" are not supported
    /// for this model`. Every other model carried here accepts the full
    /// tool-choice vocabulary.
    pub fn accepts_forced_tool_choice(self) -> bool {
        !matches!(self, ModelId::Fable5_2 | ModelId::Fable5_1 | ModelId::Opus5_5 | ModelId::Sonnet5_5)
    }

    /// Whether this model continues an assistant turn left open at the end of
    /// the conversation.
    ///
    /// Every model carried here but Haiku 4.5 answers a conversation that ends
    /// with an assistant turn with `This model does not support assistant message
    /// prefill. The conversation must end with a user message.` Measured
    /// first-party on 2026-10-13 for each model. [`crate::request::Request::new`]
    /// refuses such a conversation on a model that answers `false`; see
    /// [`crate::request::RequestError::PrefillUnsupported`].
    pub fn accepts_prefill(self) -> bool {
        matches!(self, ModelId::Haiku4_5)
    }

    /// Maximum output tokens in a single synchronous Messages API response.
    /// `Request::new` rejects `max_tokens` outside `1..=max_output_tokens()`.
    /// (The Message Batches API permits more on some models via a beta header,
    /// which this crate does not model.)
    pub fn max_output_tokens(self) -> u32 {
        match self {
            ModelId::Fable5_2 | ModelId::Fable5_1 | ModelId::Fable5 => 128_000,
            ModelId::Opus5_5 | ModelId::Opus5 => 128_000,
            ModelId::Opus4_8 => 128_000,
            ModelId::Sonnet5_5 | ModelId::Sonnet5 | ModelId::Haiku5_5 => 128_000,
            ModelId::Sonnet4_6 => 128_000,
            ModelId::Haiku4_5 => 64_000,
        }
    }

    /// Reliable knowledge cutoff: the date through which the model's knowledge is
    /// most extensive and reliable (per the Anthropic models docs).
    pub fn knowledge_cutoff(self) -> YearMonth {
        let (year, month) = match self {
            ModelId::Fable5_2 | ModelId::Fable5_1 => (2026, Month::June),
            ModelId::Fable5 => (2026, Month::January),
            ModelId::Opus5_5 => (2026, Month::June),
            ModelId::Opus5 => (2026, Month::May),
            ModelId::Opus4_8 => (2026, Month::January),
            ModelId::Sonnet5_5 | ModelId::Haiku5_5 => (2026, Month::June),
            ModelId::Sonnet5 => (2026, Month::January),
            ModelId::Sonnet4_6 => (2025, Month::August),
            ModelId::Haiku4_5 => (2025, Month::February),
        };
        YearMonth::new(year, month)
    }

    /// Training data cutoff: the broader end of the training-data date range.
    pub fn training_cutoff(self) -> YearMonth {
        let (year, month) = match self {
            ModelId::Fable5_2 | ModelId::Fable5_1 => (2026, Month::June),
            ModelId::Fable5 => (2026, Month::January),
            ModelId::Opus5_5 => (2026, Month::June),
            ModelId::Opus5 => (2026, Month::May),
            ModelId::Opus4_8 => (2026, Month::January),
            ModelId::Sonnet5_5 | ModelId::Haiku5_5 => (2026, Month::June),
            ModelId::Sonnet5 => (2026, Month::January),
            ModelId::Sonnet4_6 => (2026, Month::January),
            ModelId::Haiku4_5 => (2025, Month::July),
        };
        YearMonth::new(year, month)
    }

    /// Standard list price per MTok of a prompt within
    /// [`Self::long_prompt_threshold_tokens`], or of any prompt where the model
    /// has no such threshold (see [`Pricing`] for caveats).
    pub fn price_per_mtok(self) -> Pricing {
        let (input, cache_read_input, output) = match self {
            ModelId::Fable5_2 => (800, 20, 4_000),
            ModelId::Fable5_1 => (1_000, 25, 5_000),
            ModelId::Fable5 => (1_000, 100, 5_000),
            ModelId::Opus5_5 => (400, 20, 2_000),
            ModelId::Opus5 | ModelId::Opus4_8 => (500, 50, 2_500),
            ModelId::Sonnet5_5 => (200, 10, 1_000),
            ModelId::Sonnet5 => (200, 20, 1_000),
            ModelId::Sonnet4_6 => (300, 30, 1_500),
            ModelId::Haiku5_5 => (10, 1, 50),
            ModelId::Haiku4_5 => (100, 10, 500),
        };
        Pricing {
            input_cents_per_mtok: input,
            cache_read_input_cents_per_mtok: cache_read_input,
            output_cents_per_mtok: output,
        }
    }

    /// The prompt length above which a request pays the higher
    /// [`Self::long_prompt_price_per_mtok`], or `None` where the price does not
    /// depend on prompt length.
    ///
    /// Haiku 5.5 is the one model priced by prompt length: the full context
    /// window, but a request whose prompt exceeds this pays more for every token
    /// it is billed, output included.
    pub fn long_prompt_threshold_tokens(self) -> Option<u32> {
        match self {
            ModelId::Haiku5_5 => Some(100_000),
            _ => None,
        }
    }

    /// The price of a request whose prompt exceeds
    /// [`Self::long_prompt_threshold_tokens`]; [`Self::price_per_mtok`] for a model
    /// without such a threshold.
    pub fn long_prompt_price_per_mtok(self) -> Pricing {
        match self {
            ModelId::Haiku5_5 => {
                Pricing { input_cents_per_mtok: 50, cache_read_input_cents_per_mtok: 5, output_cents_per_mtok: 250 }
            }
            _ => self.price_per_mtok(),
        }
    }

    /// The price a request is billed at, given its prompt length.
    ///
    /// Each request is priced on its own, and its prompt length counts every
    /// input token, cache reads and writes included, so the argument is
    /// [`crate::usage::Usage::total_input_tokens`], not the uncached tail.
    pub fn price_per_mtok_for_prompt(self, prompt_tokens: u64) -> Pricing {
        match self.long_prompt_threshold_tokens() {
            Some(threshold) if prompt_tokens > u64::from(threshold) => self.long_prompt_price_per_mtok(),
            _ => self.price_per_mtok(),
        }
    }
}

/// A Claude model plus its per-call parameters.
pub enum Model {
    /// Opus 5.5 and its parameters.
    Opus5_5(Opus5_5),
    /// Fable 5.2 and its parameters.
    Fable5_2(Fable5_2),
    /// Fable 5.1 and its parameters.
    Fable5_1(Fable5_1),
    /// Fable 5 and its parameters.
    Fable5(Fable5),
    /// Opus 5 and its parameters.
    Opus5(Opus5),
    /// Opus 4.8 and its parameters.
    Opus4_8(Opus4_8),
    /// Haiku 5.5 and its parameters.
    Haiku5_5(Haiku5_5),
    /// Sonnet 5.5 and its parameters.
    Sonnet5_5(Sonnet5_5),
    /// Sonnet 5 and its parameters.
    Sonnet5(Sonnet5),
    /// Sonnet 4.6 and its parameters.
    Sonnet4_6(Sonnet4_6),
    /// Haiku 4.5 and its parameters.
    Haiku4_5(Haiku4_5),
}

impl Model {
    /// Identity without per-call parameters.
    pub fn id(&self) -> ModelId {
        match self {
            Model::Opus5_5(_) => ModelId::Opus5_5,
            Model::Fable5_2(_) => ModelId::Fable5_2,
            Model::Fable5_1(_) => ModelId::Fable5_1,
            Model::Fable5(_) => ModelId::Fable5,
            Model::Opus5(_) => ModelId::Opus5,
            Model::Opus4_8(_) => ModelId::Opus4_8,
            Model::Haiku5_5(_) => ModelId::Haiku5_5,
            Model::Sonnet5_5(_) => ModelId::Sonnet5_5,
            Model::Sonnet5(_) => ModelId::Sonnet5,
            Model::Sonnet4_6(_) => ModelId::Sonnet4_6,
            Model::Haiku4_5(_) => ModelId::Haiku4_5,
        }
    }

    /// The `model` field value sent on the wire.
    pub fn api_id(&self) -> &'static str {
        self.id().api_id()
    }

    /// Minimum cacheable prefix length, in tokens
    /// (see [`ModelId::min_cacheable_prefix_tokens`]).
    pub fn min_cacheable_prefix_tokens(&self) -> u32 {
        self.id().min_cacheable_prefix_tokens()
    }

    /// Default params for each model. Chain `.with_*` on the returned struct,
    /// then pass to `Request::new` (which accepts `impl Into<Model>`).
    /// Opus 5.5 with its default parameters.
    pub fn opus_5_5() -> Opus5_5 {
        Opus5_5::default()
    }
    /// Fable 5.2 with its default parameters.
    pub fn fable_5_2() -> Fable5_2 {
        Fable5_2::default()
    }
    /// Fable 5.1 with its default parameters.
    pub fn fable_5_1() -> Fable5_1 {
        Fable5_1::default()
    }
    /// Fable 5 with its default parameters.
    pub fn fable_5() -> Fable5 {
        Fable5::default()
    }
    /// Opus 5 with its default parameters.
    pub fn opus_5() -> Opus5 {
        Opus5::default()
    }
    /// Opus 4.8 with its default parameters.
    pub fn opus_4_8() -> Opus4_8 {
        Opus4_8::default()
    }
    /// Haiku 5.5 with its default parameters.
    pub fn haiku_5_5() -> Haiku5_5 {
        Haiku5_5::default()
    }
    /// Sonnet 5.5 with its default parameters.
    pub fn sonnet_5_5() -> Sonnet5_5 {
        Sonnet5_5::default()
    }
    /// Sonnet 5 with its default parameters.
    pub fn sonnet_5() -> Sonnet5 {
        Sonnet5::default()
    }
    /// Sonnet 4.6 with its default parameters.
    pub fn sonnet_4_6() -> Sonnet4_6 {
        Sonnet4_6::default()
    }
    /// Haiku 4.5 with its default parameters.
    pub fn haiku_4_5() -> Haiku4_5 {
        Haiku4_5::default()
    }
}

impl From<Opus5_5> for Model {
    fn from(p: Opus5_5) -> Self {
        Model::Opus5_5(p)
    }
}
impl From<Fable5_2> for Model {
    fn from(p: Fable5_2) -> Self {
        Model::Fable5_2(p)
    }
}
impl From<Fable5_1> for Model {
    fn from(p: Fable5_1) -> Self {
        Model::Fable5_1(p)
    }
}
impl From<Fable5> for Model {
    fn from(p: Fable5) -> Self {
        Model::Fable5(p)
    }
}
impl From<Opus5> for Model {
    fn from(p: Opus5) -> Self {
        Model::Opus5(p)
    }
}
impl From<Opus4_8> for Model {
    fn from(p: Opus4_8) -> Self {
        Model::Opus4_8(p)
    }
}
impl From<Haiku5_5> for Model {
    fn from(p: Haiku5_5) -> Self {
        Model::Haiku5_5(p)
    }
}
impl From<Sonnet5_5> for Model {
    fn from(p: Sonnet5_5) -> Self {
        Model::Sonnet5_5(p)
    }
}
impl From<Sonnet5> for Model {
    fn from(p: Sonnet5) -> Self {
        Model::Sonnet5(p)
    }
}
impl From<Sonnet4_6> for Model {
    fn from(p: Sonnet4_6) -> Self {
        Model::Sonnet4_6(p)
    }
}
impl From<Haiku4_5> for Model {
    fn from(p: Haiku4_5) -> Self {
        Model::Haiku4_5(p)
    }
}

// ── Opus 5.5 ────────────────────────────────────────────────────────────────

mod opus_5_5;
pub use opus_5_5::{Opus5_5, Opus5_5Effort};

// ── Fable 5.2 and Fable 5.1 ──────────────────────────────────────────────────

mod fable;
pub use fable::{Fable5_1, Fable5_1Effort, Fable5_2, Fable5_2Effort};

// ── Fable 5 ──────────────────────────────────────────────────────────────────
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

// ── Opus 5 ───────────────────────────────────────────────────────────────────

mod opus_5;
pub use opus_5::{Opus5, Opus5Effort, Opus5Thinking, Opus5ThinkingOffEffort};

// ── Opus 4.8 ─────────────────────────────────────────────────────────────────
// No sampling (temperature/top_p/top_k rejected). Adaptive thinking only;
// legacy `{type: "enabled", budget_tokens}` is removed.

/// Opus 4.8's per-call parameters.
///
/// No sampling: `temperature`, `top_p` and `top_k` are all refused. Adaptive
/// thinking only; the legacy fixed-budget form is gone. Unlike Opus 5, its off
/// state *is* the omitted field.
pub struct Opus4_8 {
    /// Whether the model thinks.
    pub thinking: Opus4_8Thinking,
    /// How much thinking to spend.
    pub effort: Opus4_8Effort,
}

impl Default for Opus4_8 {
    fn default() -> Self {
        Self { thinking: Opus4_8Thinking::Off, effort: Opus4_8Effort::High }
    }
}

impl Opus4_8 {
    /// The default parameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets how much thinking to spend.
    pub fn with_effort(mut self, effort: Opus4_8Effort) -> Self {
        self.effort = effort;
        self
    }

    /// Enable adaptive thinking. `display` defaults to `Omitted` on Opus 4.8
    /// (blocks stream but text is empty); pass `Summarized` for visible text.
    pub fn with_adaptive_thinking(mut self, display: ThinkingDisplay) -> Self {
        self.thinking = Opus4_8Thinking::Adaptive { display };
        self
    }

    /// Turns thinking off by omitting the `thinking` field, which on Opus 4.8 is
    /// what off means.
    pub fn with_thinking_off(mut self) -> Self {
        self.thinking = Opus4_8Thinking::Off;
        self
    }
}

/// Whether Opus 4.8 thinks.
pub enum Opus4_8Thinking {
    /// `thinking` field omitted from the request.
    Off,
    /// Adaptive thinking on.
    Adaptive {
        /// Whether reasoning text is sent back.
        display: ThinkingDisplay,
    },
}

api_enum! {
    /// How much thinking Opus 4.8 spends, as `output_config.effort`.
    Opus4_8Effort {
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

// ── Haiku 5.5 ────────────────────────────────────────────────────────────────

mod haiku_5_5;
pub use haiku_5_5::{Haiku5_5, Haiku5_5Effort, Haiku5_5Thinking, Haiku5_5ThinkingOffEffort};

// ── Sonnet 5.5 ───────────────────────────────────────────────────────────────

mod sonnet_5_5;
pub use sonnet_5_5::{Sonnet5_5, Sonnet5_5BetweenToolsEffort, Sonnet5_5Effort, Sonnet5_5Thinking};

// ── Sonnet 5 ─────────────────────────────────────────────────────────────────
// Prior Sonnet tier. No sampling (temperature/top_p/top_k non-default rejected,
// like Opus 4.8). Adaptive thinking is *on by default*: omitting `thinking` leaves
// it on, so "off" has to be sent explicitly as `{type: "disabled"}` — unlike Opus
// 4.8, whose off state is simply the omitted field. Legacy `{type: "enabled",
// budget_tokens}` is removed (400). Full Opus-tier effort incl. `xhigh` (Sonnet 4.6
// rejects `xhigh`). New tokenizer (~30% more tokens than Sonnet 4.6) — no wire effect.

/// Sonnet 5's per-call parameters.
///
/// No sampling. Adaptive thinking is on by default, so off has to be stated
/// explicitly — an omitted field would leave it on. Accepts `xhigh`, which Sonnet
/// 4.6 does not.
pub struct Sonnet5 {
    /// Whether the model thinks.
    pub thinking: Sonnet5Thinking,
    /// How much thinking to spend.
    pub effort: Sonnet5Effort,
}

impl Default for Sonnet5 {
    /// Adaptive thinking on with `Omitted` display — the runtime default the API
    /// applies when `thinking` is absent, emitted explicitly.
    fn default() -> Self {
        Self { thinking: Sonnet5Thinking::Adaptive { display: ThinkingDisplay::Omitted }, effort: Sonnet5Effort::High }
    }
}

impl Sonnet5 {
    /// The default parameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets how much thinking to spend.
    pub fn with_effort(mut self, effort: Sonnet5Effort) -> Self {
        self.effort = effort;
        self
    }

    /// Set adaptive thinking's summary visibility. `display` defaults to `Omitted`
    /// (blocks stream but text is empty); pass `Summarized` for visible text.
    pub fn with_adaptive_thinking(mut self, display: ThinkingDisplay) -> Self {
        self.thinking = Sonnet5Thinking::Adaptive { display };
        self
    }

    /// Turn thinking off. Emits `{type: "disabled"}` explicitly: on Sonnet 5 an
    /// omitted `thinking` field leaves adaptive thinking on, so off must be stated.
    pub fn with_thinking_off(mut self) -> Self {
        self.thinking = Sonnet5Thinking::Disabled;
        self
    }
}

/// Whether Sonnet 5 thinks.
pub enum Sonnet5Thinking {
    /// Adaptive thinking on.
    Adaptive {
        /// Whether reasoning text is sent back.
        display: ThinkingDisplay,
    },
    /// Explicit `{type: "disabled"}` — distinct from an omitted field, which on
    /// Sonnet 5 means adaptive thinking on.
    Disabled,
}

api_enum! {
    /// How much thinking Sonnet 5 spends. The full Opus-tier range: `xhigh` is
    /// accepted here, unlike on Sonnet 4.6.
    Sonnet5Effort {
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

// ── Sonnet 4.6 ───────────────────────────────────────────────────────────────
// Temperature OR adaptive thinking (API forces temperature=1.0 under adaptive).
// No `Xhigh` effort (Opus-tier only; Sonnet rejects it).

/// Sonnet 4.6's per-call parameters.
///
/// Temperature *or* adaptive thinking, never both: the API pins temperature to
/// 1.0 under adaptive thinking, so the two are one sum type rather than two
/// fields a caller must keep in sync.
pub struct Sonnet4_6 {
    /// Temperature or adaptive thinking.
    pub sampling: Sonnet4_6Sampling,
    /// How much thinking to spend.
    pub effort: Sonnet4_6Effort,
}

impl Default for Sonnet4_6 {
    fn default() -> Self {
        Self { sampling: Sonnet4_6Sampling::Temperature(Temperature::default()), effort: Sonnet4_6Effort::High }
    }
}

impl Sonnet4_6 {
    /// The default parameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets how much thinking to spend.
    pub fn with_effort(mut self, effort: Sonnet4_6Effort) -> Self {
        self.effort = effort;
        self
    }

    /// Samples at this temperature, turning adaptive thinking off.
    pub fn with_temperature(mut self, t: Temperature) -> Self {
        self.sampling = Sonnet4_6Sampling::Temperature(t);
        self
    }

    /// Enable adaptive thinking. Overrides any previously-set temperature
    /// (API pins it to 1.0 internally under adaptive).
    pub fn with_adaptive_thinking(mut self, display: ThinkingDisplay) -> Self {
        self.sampling = Sonnet4_6Sampling::Adaptive { display };
        self
    }
}

/// Sonnet 4.6's two mutually exclusive sampling modes.
///
/// Temperature *or* adaptive thinking, never both, because the API pins
/// temperature to 1.0 under adaptive thinking.
pub enum Sonnet4_6Sampling {
    /// `Temperature::default()` (1.0) matches the API default when `temperature` is omitted.
    Temperature(Temperature),
    /// Adaptive thinking, under which the API pins temperature to 1.0.
    Adaptive {
        /// Whether reasoning text is sent back.
        display: ThinkingDisplay,
    },
}

api_enum! {
    /// How much thinking Sonnet 4.6 spends. No `xhigh`: that level is Opus-tier
    /// and Sonnet 4.6 rejects it, so it is absent from the type.
    Sonnet4_6Effort {
        /// The least thinking.
        Low => "low",
        /// Between `low` and `high`.
        Medium => "medium",
        /// The documented default.
        High => "high",
        /// The most thinking.
        Max => "max",
    }
}

// ── Haiku 4.5 ────────────────────────────────────────────────────────────────
// Temperature + legacy fixed-budget thinking. `output_config.effort` rejected
// (400); adaptive thinking rejected (400).

/// Haiku 4.5's per-call parameters.
///
/// Temperature plus the legacy fixed-budget thinking form. `output_config.effort`
/// and adaptive thinking are both refused, so neither exists here.
pub struct Haiku4_5 {
    /// The sampling temperature.
    pub temperature: Temperature,
    /// Whether the model thinks, and on what budget.
    pub thinking: Haiku4_5Thinking,
}

impl Default for Haiku4_5 {
    fn default() -> Self {
        Self { temperature: Temperature::default(), thinking: Haiku4_5Thinking::Off }
    }
}

impl Haiku4_5 {
    /// The default parameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Samples at this temperature.
    pub fn with_temperature(mut self, t: Temperature) -> Self {
        self.temperature = t;
        self
    }

    /// Enable legacy fixed-budget thinking. Haiku 4.5 accepts the legacy
    /// `{type: "enabled", budget_tokens: N}` form; adaptive thinking is rejected.
    /// `budget_tokens` must be below the request's `max_tokens` — `Request::new`
    /// enforces this and returns `RequestError` otherwise.
    pub fn with_thinking(mut self, budget_tokens: u32) -> Self {
        self.thinking = Haiku4_5Thinking::Enabled { budget_tokens };
        self
    }

    /// Turns thinking off by omitting the `thinking` field.
    pub fn with_thinking_off(mut self) -> Self {
        self.thinking = Haiku4_5Thinking::Off;
        self
    }
}

/// Whether Haiku 4.5 thinks, and on what budget.
pub enum Haiku4_5Thinking {
    /// `thinking` field omitted from the request.
    Off,
    /// Legacy fixed-budget thinking: `{type: "enabled", budget_tokens: N}`.
    Enabled {
        /// The thinking budget, which [`crate::request::Request::new`] checks stays below
        /// `max_tokens`.
        budget_tokens: u32,
    },
}
