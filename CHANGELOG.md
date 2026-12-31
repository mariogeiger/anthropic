# Changelog

## 0.23.0

- Fast mode: `Speed` (`standard`, `fast`), set with `with_speed` on the models
  that have it on the Claude API, `Fable5_2`, `Opus5_5` and `Opus5`. The body says
  `"speed": "fast"` only where it was asked for, so every other request is byte
  for byte what it was. On Opus 5, where it is a research preview,
  `required_beta_features` names the new `BetaFeature::FastMode`
  (`fast-mode-2026-02-01`); the other two need no header. Opus 5.6 has fast mode
  on Google Cloud only, so its type has no speed.
- `ModelId::fast_price_per_mtok` gives its list prices, twice the standard ones:
  $16, $0.40 and $80 per MTok of input, cache read and output for Fable 5.2, $8,
  $0.40 and $40 for Opus 5.5, $10, $1 and $50 for Opus 5.
- `Usage::speed` says at which speed a request ran.
- `PromptCache` keeps the system prompt and the messages of the two speeds apart,
  as the documentation says; only the tools are read across them. The keys of
  requests at the standard speed are unchanged.

All of it is taken from the documentation of 2026-12-31 and none of it was
measured.

### Breaking: `Fable5_2`, `Opus5_5` and `Opus5` have a `speed` field

**Migration.** A struct literal that names every field of one of them adds
`speed: Speed::Standard`, or ends with `..Default::default()`. An exhaustive
pattern adds `speed` or `..`. Code that starts from `Model::opus_5_5()` and the
like changes nothing. `Usage` gains a field too, which concerns only a literal
that names them all.

## 0.22.0

- Claude Opus 5.6 and Claude Sonnet 5.6 are now first-class models:
  `Model::opus_5_6`, `Opus5_6`, `Opus5_6Effort`, `ModelId::Opus5_6`
  (`claude-opus-5-6`), and `Model::sonnet_5_6`, `Sonnet5_6`, `Sonnet5_6Effort`,
  `ModelId::Sonnet5_6` (`claude-sonnet-5-6`). Each is a type of its own.
- On both models, adaptive thinking is always on with `medium` default effort
  (unlike Sonnet 5.5, whose default effort was `high` and which accepted
  `between_tools` to turn up-front thinking off): `disabled`, `between_tools`,
  legacy budgeted `enabled`, and sampling parameters (`temperature`, `top_p`,
  `top_k`) all answer a 400, measured first-party on 2026-12-22. Both accept
  all five effort levels, `omitted`, `summarized` and `updates` display,
  mid-conversation system messages, per-message effort, and all five inferred
  beta headers; both refuse forced `tool_choice` (`any` and a named tool) and
  assistant prefill.
- Documented facts sit beside the other models: 1M-token context, 128K maximum
  output, 512-token cache minimum (measured the same day on both models: a
  506-token system prompt wrote nothing, a 527-token prompt wrote an entry),
  October 2026 knowledge and training cutoffs, and list prices of $4, $0.20 and
  $20 per MTok for Opus 5.6 and $2, $0.10 and $10 per MTok for Sonnet 5.6 (both
  at 5% cache read).
- `PromptCache` renders effort and thinking mode after every cacheable position
  on both Opus 5.6 and Sonnet 5.6, measured first-party on 2026-12-22: with a
  system prompt cached, switching effort from `low` to `max` or `xhigh` and
  switching display to `summarized` read the entry the first request wrote.
- `StopReason::SchemaEnforcementFailed` (`schema_enforcement_failed`) and
  `RefusalCategory::Cryptanalysis` (`cryptanalysis`) join the inbound
  vocabularies for responses from models later than Claude 5.5.
- `Fable5` and `Fable5Effort` move into `model::fable` with no public path
  change, keeping `src/model.rs` under 1,000 lines.
- The live suite covers Opus 5.6 and Sonnet 5.6 in `tests/live_5_6.rs` and
  `tests/live_prefill.rs`.

## 0.21.1

- `Usage` reads a field sent as `null` as nothing counted, as it already read an
  absent one. The API's schema marks most of these fields nullable, and a
  gateway measured on 2026-12-15 sends `"output_tokens_details": null` and
  `"server_tool_use": null` in every `message_start`; until now that failed the
  whole `usage` object, and with it the stream. This covers every counter and
  every nested object (`cache_creation`, `output_tokens_details`,
  `server_tool_use`), and the captured stream is kept as
  `tests/captured/null-usage-objects.sse`.

## 0.21.0

- Claude Fable 5.2 is now a first-party model: `Model::fable_5_2`, `Fable5_2`,
  `Fable5_2Effort` and `ModelId::Fable5_2`. The emitted model ID is
  `claude-fable-5-2`. It is a type of its own, though it agrees with Fable 5.1 on
  every wire fact measured on 2026-11-18, so a later divergence widens nothing:
  adaptive thinking is always on (`disabled`, `between_tools`, `enabled` with a
  budget and `temperature` all answer a 400), the five effort levels are
  accepted, forced `tool_choice` (`any` and a named tool) is refused with `type
  "tool" and "any" are not supported for this model`, an assistant turn left open
  at the end is refused as on every model but Haiku 4.5, and a mid-conversation
  system message is accepted.
- Documented facts sit beside the other models: 1M-token context, 128K maximum
  output, 512-token cache minimum (measured the same day: a 501-token prefix
  wrote nothing, a 515-token prefix wrote an entry), June 2026 knowledge and
  training cutoffs, and $8, $0.20 and $40 per million input, cache-read and
  output tokens. Its cache read is 2.5% of the input price, the rate Fable 5.1
  already had at $0.25.
- `PromptCache` renders Fable 5.2's effort and thinking mode after every
  cacheable position, as for Fable 5.1, measured first-party on 2026-11-18: with a
  system prompt cached, a request at `low`, `max` or `xhigh` effort and with
  `summarized` display read the entry the first request wrote.
- The cache-read price of Sonnet 5.5 is corrected from $0.20 to $0.10 per
  million tokens, 5% of its $2 input price, as the pricing page states. The
  entry had been copied from Sonnet 5, whose rate is the usual 10%.
  `ModelId::price_per_mtok` answers differently for `Sonnet5_5` only in
  `cache_read_input_cents_per_mtok`.
- The README names Haiku 5.5, which 0.18.0 modeled without listing it, and
  lists the request parameters and models the API serves that the crate does not
  yet cover.
- The live suite covers Fable 5.2 as it covers Fable 5.1: the summarized `xhigh`
  call, the five inferred beta headers, the rejected disabled thinking,
  temperature and forced tool choice, the headers each beta control requires, and
  the refused prefill.

## 0.20.0

- `prompt_cache::Digest` is public: the key an entry is found by, opaque,
  ordered and serialized as before, so a caller can follow one entry across
  requests from what the server reported, without the requests.
- `CacheKeys::breakpoints` names the key and TTL of each breakpoint, in prompt
  order; `CacheKeys::lookback` lists every key a read looks up, each once, in
  the order the server looks, so that the first one live is the entry read.
  `PromptCache` finds its entry by the same order.
- `PromptCache` records where a gateway departs from its rules, measured on
  20,000 requests replayed with `explain` on 2026-10-20: it reads an entry about
  the size of the tools and system prompt that no breakpoint placed, long after
  any TTL sent, and reads 5-minute entries up to 320 s after their last use.

## 0.19.0

### Breaking: a conversation ending with an assistant turn is refused

- `Request::new` returns `RequestError::PrefillUnsupported` for a `Context`
  whose last entry is an assistant turn, on every model but Haiku 4.5. The API
  answers such a conversation with a 400, `This model does not support assistant
  message prefill. The conversation must end with a user message.`, measured
  first-party on 2026-10-13 for each model. `ModelId::accepts_prefill` names the
  models that continue it. A caller that replayed a model's reply and asked again
  must end its conversation with a user turn.

## 0.18.0

- Claude Haiku 5.5 is now a first-class model: `Model::haiku_5_5`, `Haiku5_5`,
  `Haiku5_5Thinking`, `Haiku5_5Effort`, `Haiku5_5ThinkingOffEffort`, and
  `ModelId::Haiku5_5`. The emitted model ID is `claude-haiku-5-5`.
- Its thinking is adaptive by default, with all five effort levels (`medium`
  by default) and omitted, summarized or updates display. Thinking off is
  `{type: "disabled"}`, which this model accepts, at `low`, `medium` or `high`
  only: `xhigh` and `max` are refused with thinking disabled, so they are absent
  from `Haiku5_5ThinkingOffEffort`. `between_tools`, legacy budgeted thinking,
  `temperature`, `top_p`, `top_k` and prefill are all refused and do not exist
  on the type.
- Forced tool choice is accepted, unlike on Opus 5.5, Sonnet 5.5 and Fable 5.1.
  Mid-conversation system messages and per-message effort are supported, and
  with thinking disabled an effort message must restate the effort in effect.
- Documented facts sit beside the other models: 1M-token context, 128K maximum
  output, 512-token cache minimum, June 2026 knowledge and training cutoffs.
- Haiku 5.5 is the first model priced by prompt length. Up to 100,000 prompt
  tokens a million input, cache-read and output tokens cost $0.10, $0.01 and
  $0.50; above, $0.50, $0.05 and $2.50. `ModelId::price_per_mtok_for_prompt`
  takes the prompt length, which counts cache reads and writes
  (`Usage::total_input_tokens`), and answers the tier a request is billed at;
  `long_prompt_threshold_tokens` and `long_prompt_price_per_mtok` expose the
  two halves. `price_per_mtok` stays the base tier, and is the only tier of every
  other model.
- `PromptCache` renders Haiku 5.5's effort after every cacheable position and
  its thinking mode before the tools, measured first-party on 2026-10-11: an
  effort change misses nothing, while switching adaptive to disabled misses all
  three breakpoints. Display does not render.

  `anthropic` is now 0.18.0.

## 0.17.1

- A rolling cache breakpoint no longer lands on a thinking or redacted
  thinking block, which the API refuses with `thinking.cache_control: Extra
  inputs are not permitted`. It goes on the last block of the tail message
  that may carry one; a tail message of thinking alone, as an unfinished answer
  leaves, takes none and `roll_cache` answers `NoBlocksToCache`. Thinking
  blocks no longer hold a `cache_control` at all.

  `anthropic` is now 0.17.1.

## 0.17.0

- The display vocabulary is split by what the API accepts rather than by
  model: `ThinkingDisplay` (`summarized`, `omitted`) for the models that refuse
  `updates`, and the new `ThinkingDisplayWithUpdates` (`summarized`, `omitted`,
  `updates`) for Fable 5.1, Fable 5, Opus 5.5 and Sonnet 5.5. Both live at the
  crate root. A `compile_fail` doctest proves `updates` cannot reach a model
  that refuses it (E0599). The request infers the `updates` beta header from one
  place instead of one arm per model. No request body changes.

### Breaking: three per-model display enums become `ThinkingDisplayWithUpdates`

`FableThinkingDisplay`, `Opus5_5ThinkingDisplay` and `Sonnet5_5ThinkingDisplay`
had the same three values and are removed.

**Migration.** Rename each, and import it from the crate root, as
`ThinkingDisplay` already is:

```text
anthropic::request::FableThinkingDisplay     → anthropic::ThinkingDisplayWithUpdates
anthropic::request::Opus5_5ThinkingDisplay   → anthropic::ThinkingDisplayWithUpdates
anthropic::request::Sonnet5_5ThinkingDisplay → anthropic::ThinkingDisplayWithUpdates
```

  `anthropic` is now 0.17.0.

## 0.16.0

- Claude Sonnet 5.5 is now a first-class model: `Model::sonnet_5_5`,
  `Sonnet5_5`, `Sonnet5_5Thinking`, `Sonnet5_5Effort`,
  `Sonnet5_5BetweenToolsEffort`, `Sonnet5_5ThinkingDisplay`, and
  `ModelId::Sonnet5_5`. The emitted model ID is `claude-sonnet-5-5`.
- Its thinking is adaptive, with all five effort levels and omitted, summarized
  or beta progress-update display, or `between_tools`, its off state: no
  thinking before responding, and progress updates between tool calls returned
  as thinking blocks. `between_tools` carries only `low`, `medium` and `high`
  and no display, the only shape the API accepts. There is no `disabled`,
  fixed-budget, temperature, or prefill path, because the API refuses each.
  `ThinkingType::BetweenTools` is its wire tag.
- `Request::new` applies the thinking-off effort rule of 0.15.0 to
  `between_tools`, `with_tool_choice` refuses a forced call, and
  `with_prefix_mismatch_behavior` refuses `between_tools`, whose object takes no
  `block_binding`.
- Documented facts are recorded beside the other models: 1M-token context,
  128K maximum output, 512-token cache minimum, June 2026 knowledge and
  training cutoffs, and $2/$10 input/output plus $0.20 cache-read pricing.
  Mid-conversation system messages and per-message effort are supported.
- `PromptCache` renders Sonnet 5.5's effort after every cacheable position and
  its thinking mode before the tools, measured first-party on 2026-09-29: an
  effort change read all three breakpoints, a switch between adaptive and
  `between_tools` read none, and a display change read all three. Every other
  model renders the two at one level, and its keys are unchanged.
- First-party probes on 2026-09-29 returned 200 for typed max-effort,
  `between_tools` at each accepted effort, `updates` display with
  `block_binding`, and a restated per-message effort beside a system message,
  and the documented 400s for `disabled`, a fixed budget, `between_tools` at
  `xhigh` or with `display`, an effort change under `between_tools`,
  `temperature`, forced tool choice, and prefill. Two captures join
  `tests/captured/`: a `between_tools` progress update streamed as a signed
  thinking block before a tool call, and a `reasoning_extraction` refusal of a
  benign request to explain the model's reasoning before each tool call.
- Where the wire disagrees with the documentation: the documented `disabled`
  refusal reads `"thinking.type.disabled" is not supported for this model. Use
  "thinking.type.between_tools"`, while the API answers `To turn thinking off on
  this model, send "thinking": {"type": "between_tools"} instead of {"type":
  "disabled"}`, on `count_tokens` too. Real first-party streams carry `ping`
  frames, which decode as `StreamEvent::Unmodeled` by design.
- The Opus 5 parameters moved to `model/opus_5.rs`, keeping `model.rs` below
  1,000 lines; every public path is unchanged.

### Breaking: `ModelId`, `Model` and `ThinkingType` gain a variant

**Migration.** Exhaustive matches over `ModelId` or `Model` add a
`Sonnet5_5` arm, and over `ThinkingType` a `BetweenTools` arm.

  `anthropic` is now 0.16.0.

## 0.15.0

- With thinking off, `Request::new` refuses every effort-only message whose
  level differs from the top-level effort. The effort documentation states that
  with thinking off "effort can't change mid-conversation: a per-message
  `output_config.effort` that differs from the level in effect returns a 400
  error". Before this release Opus 5 with thinking off refused only levels above
  `high`, and serialized a change within `low`..=`high` that the API answers
  with `effort cannot change when thinking is disabled on this model`.
- Measured first-party on 2026-09-29, the API is more permissive than its
  documentation: it compares only the last two user turns, so it accepts a
  change an earlier turn made and the final turn inherits, a level overwritten
  before any user turn, and a trailing effort message. A 200 is not evidence of
  legality, so the crate follows the documented rule and refuses all three.
- The Opus 5 thinking-off live tests move to
  `tests/live_effort_with_thinking_off.rs`, which adds a live 400 for a
  final-turn change, a live 200 for a restated level, and a report of the
  inherited change the API accepts.

### Breaking: one refusal for any effort change while thinking is off

`RequestError::PerMessageEffortUnsupportedWithThinkingOff { at, effort }` is
replaced by `RequestError::PerMessageEffortChangedWithThinkingOff { model, at,
effort, in_effect }`. A level above `high` is one such change, since the
top-level effort cannot exceed `high` with thinking off; `in_effect` is that
top-level effort, and `model` names the model because the rule is no longer
Opus 5's alone.

**Migration.** Rename the variant and add the two fields to patterns:

```text
PerMessageEffortUnsupportedWithThinkingOff { at, effort }
→ PerMessageEffortChangedWithThinkingOff { model, at, effort, in_effect }
```

To make a refused conversation sendable, either turn thinking on, or with
thinking off push only effort messages that restate `in_effect`.

  `anthropic` is now 0.15.0.

## 0.14.1

- Every file's header now fits in 20 lines. The explanation a header used to
  carry now sits on the item it explains: the prompt-cache rules on
  `PromptCache`, the `tool_choice` cache table on `ToolChoice`, the merge
  argument on `Usage::merge_cumulative`, the stream example and the
  `stop_reason` trap on `Settling`, why the two system positions are disjoint
  on `SystemMessage`, and each `compile_fail` proof on `Message`, `Opening`,
  and `Context`. Documentation only; no type or behavior changed.

  `anthropic` is now 0.14.1.

## 0.14.0

- The web search server tool is declarable: `web_search::WebSearchTool`
  (`web_search_20250305`), with `max_uses`, an allowed- or blocked-domain
  `DomainFilter` that cannot hold both, and a `UserLocation` that cannot be
  empty.
- A search decodes instead of arriving as `Unmodeled`:
  `StreamedBlock::ServerToolUse` grows by `input_json_delta` exactly as a tool
  call does, so its query is no longer lost, and
  `StreamedBlock::WebSearchToolResult` carries a `WebSearchOutcome` — the
  results with their `encrypted_content`, or a `WebSearchErrorCode`. A result
  with an error code this crate does not know stays `Unmodeled`.
- Both blocks replay: `ContentBlock::ServerToolUse` and
  `ContentBlock::WebSearchToolResult` send them back exactly as they arrived,
  which the API requires of every search result.
- `Context::push_system` accepts a system message after an assistant turn ending
  in a search result, which the API allows and this crate could not build before.

### Breaking: the tool list is a list of `ToolDefinition`s

The `tools` array is a union of custom and server tools, so `Context` holds
`ToolDefinition::Custom(Tool)` and `ToolDefinition::WebSearch(WebSearchTool)` in
one ordered list. `Context::tools` returns `&[ToolDefinition]`, and
`with_tools` and `with_tools_cached` take anything that converts into one.

**Migration.** Code passing a `Vec<Tool>` compiles unchanged. Code reading
`Context::tools` matches the variant, or calls `ToolDefinition::name` and
`ToolDefinition::is_deferred`:

```text
ctx.tools()[0].name          → ctx.tools()[0].name()
ctx.tools()[0].defer_loading → ctx.tools()[0].is_deferred()
```

To offer search beside custom tools, convert each entry:

```text
ctx.with_tools(vec![Tool::new(..).into(), WebSearchTool::new().into()])
```

## 0.13.0

- `PromptCache::peek` names the entry a request would read without serving
  it. What a request reads is decided before any token count matters, so a
  caller that knows only what `usage` reports — the entry read and the last
  breakpoint — can bound an earlier breakpoint's count by it.

## 0.12.0

- `prompt_cache::CacheKeys` is a request as the prompt cache meets it: every
  position a breakpoint's lookback reaches, keyed by the SHA-256 digest of the
  prefix ending there, with the breakpoints' TTLs and the model's smallest
  cacheable prefix. It serializes, so a caller can record it as each request is
  sent and replay the sequence later without the requests, at a size that does
  not grow with the conversation.
- `CacheKeys::with_ttls` gives the same keys under other TTLs, one per
  breakpoint, refusing a 1-hour breakpoint after a 5-minute one with
  `TtlsError`. A TTL renders nowhere in the prefix, so replaying recorded keys
  this way answers what another caching policy would have cost.
- `PromptCache` keys its entries by digest rather than by the whole rendered
  prefix, so its memory no longer grows with each entry's prompt.

### Breaking: `PromptCache` serves `CacheKeys`

`PromptCache::serve` and `PromptCache::explain` take `&CacheKeys` where they
took `&Request`.

**Migration.** Wrap the request argument:

```text
cache.serve(&request, started_at, &tokens)
→ cache.serve(&CacheKeys::of(&request), started_at, &tokens)

cache.explain(&request, started_at, &tokens, &observed)
→ cache.explain(&CacheKeys::of(&request), started_at, &tokens, &observed)
```

## 0.11.0

- `prompt_cache` predicts what the server's prompt cache does with a sequence
  of requests: `PromptCache::serve` takes a `Request`, its start time and a
  `PrefixTokens` count per breakpoint, and returns a `Served` naming the entry
  read (`Touched`, located by `Position`), the entries written, and the
  `PromptUsage` that `usage` will report. `LOOKBACK_POSITIONS` is the measured
  lookback window. Inconsistent inputs are refused with a `ServeError`.
- `PromptCache::explain` serves a request given the usage the server reported,
  attributing any shortfall in the read to entries the server lost — the least
  loss that explains it, returned in `Served::lost` — and refuses anything else
  as `ServeError::Unexplained`. The live test and the trace replay hold the
  prediction to this: exact up to loss, with every hand-written scenario
  recorded loss-free.
- `CacheTtl::from_str` is public, the inverse of `as_str`.
- `tests/prompt_cache_traces.rs` replays the live traces recorded in
  `tests/captured/prompt_cache/`; `tests/live_prompt_cache.rs` (ignored,
  `.key`-gated) records them again.
- First-party measurements of 2026-09-25 that disagree with the documentation,
  and which the prediction follows:
  - The lookback window holds 22 positions counting the breakpoint, not 20.
  - A breakpoint at or before the entry read places its own entry, free.
  - An entry exists only where a breakpoint placed it.
  - Reading an entry keeps alive what its writer built it on, but not an entry
    that merely shares its prefix; writing refreshes nothing.
  - `tool_choice` `auto` and `none` share entries, as do `any` and a named
    `tool`; only forcing, and under forcing `disable_parallel_tool_use`, moves
    the messages. Adding an image moves nothing. This held on every model
    measured.
  - Where the thinking configuration and effort render is per model: after
    every cacheable position on Opus 5.5 and Fable 5.1, before the messages on
    Haiku 4.5, before the tools on the rest. Thinking `display` renders nowhere.
- First-party behaviour the prediction does not model:
  - A 5-minute entry was still read 310 s after its write, and gone by 315 s.
  - Entries are lost before their TTL, and not as a function of the requests:
    replaying one recorded sequence of bodies read a different entry at some
    steps each time, never more than predicted.
  - Sonnet 4.6 billed every write but read none, not even of the system
    prompt, whenever the first user and assistant turns both ran to tens of
    words; with either turn a single word it cached normally.
  - `count_tokens` on a truncated request exceeds the prefix it ends with: by 4
    after a user turn, 2 after an assistant turn, and 70 more when tools are
    present.

  `anthropic` is now 0.11.0.

## 0.10.1

- Claude Sonnet 5 pricing now records the permanent $2/MTok input,
  $0.20/MTok cache-read, and $10/MTok output rates. Anthropic canceled the
  previously scheduled September increase to $3/$15; Sonnet 4.6 remains at
  $3/$15 with $0.30 cache reads.

  `anthropic` is now 0.10.1.

## 0.10.0

- Claude Opus 5.5 is now a first-class model: `Model::opus_5_5`,
  `Opus5_5`, `Opus5_5Effort`, `Opus5_5ThinkingDisplay`, and
  `ModelId::Opus5_5`. The emitted model ID is `claude-opus-5-5`.
- Its type admits adaptive thinking only, all five effort levels, and omitted,
  summarized, or beta progress-update display. The documented default is
  medium effort. Forced tool choice is refused before serialization.
- Documented facts are recorded beside the other models: 1M-token context,
  128K maximum output, 512-token cache minimum, June 2026 knowledge and
  training cutoffs, and $4/$20 input/output plus $0.20 cache-read pricing.
  Mid-conversation system messages, per-message effort, and preserved-thinking
  binding controls are supported.
- First-party live probes returned 200 for typed low-effort, structured-output,
  and custom-tool requests, and the documented 400 errors for disabled thinking and forced tool choice.

  `anthropic` is now 0.10.0.

## 0.9.0

- Claude Fable 5.1 now models all documented beta controls. Per-message effort
  is an effort-only system message; turn-scoped system text clears after the
  next user message without leaving history; both Fable 5 models expose
  `display: "updates"` for progress notes; and every adaptive or enabled thinking
  configuration can set `thinking.block_binding.prefix_mismatch_behavior` to
  `error` or `drop_block` through `Request`.
- `Request::required_beta_features` and the matching `CountRequest` method infer
  every required `anthropic-beta` value from the typed body. This includes the
  previously missing header for mid-conversation tool additions and removals.
- System-message placement is checked by maximal consecutive runs. Effort-only
  runs are position-free, while any run containing persistent or turn-scoped
  content must follow a user turn and end the array or precede an assistant
  turn. A turn-scoped tail cannot take a cache breakpoint.
- Buffered responses, `message_start`, final fallback `message_delta` events,
  and settled streams now carry optional typed `input_transformations`.
  `None` means the controls beta was absent; `Some([])` means it checked and
  dropped nothing. Known thinking drops preserve their path, typed and raw
  reason; unknown transformation kinds preserve their complete JSON.
- `Pricing` now includes cache-read input price. Fable 5.1 records its special
  $0.25/MTok rate; Fable 5 remains $1/MTok and the other modeled models retain
  their documented 10%-of-input rates.
- First-party probes confirmed all five beta headers: each typed form returned
  200 with its inferred header and 400 without it. Verbatim Fable 5.1 responses
  capture both `input_transformations: []` and a thinking block dropped after
  its signed system prefix changed; explicit `error` rejected that edit with the
  documented 400. Separate probes confirmed `updates` on Fable 5,
  `block_binding` on Opus 4.8, and the documented rejection of per-message
  `xhigh` while Opus 5 thinking is disabled.
- `context.rs` is below 1,000 lines; its tests now have the separate bounded
  mission `context/tests.rs`.

### Breaking: system-message, display, pricing, and response types are exact

`Message::System(Vec<SystemBlock>)` is now
`Message::System(SystemMessage::Persistent(Vec<SystemBlock>))`.
`Fable5::with_display` and `Fable5_1::with_display` now take
`FableThinkingDisplay`, whose additional `Updates` variant cannot leak onto
non-Fable models. `Pricing` adds
`cache_read_input_cents_per_mtok`. `Response`, `MessageStart`, `MessageDelta`,
and non-exhaustive `Settled` expose `input_transformations`; `RequestError` and
`RollCacheError` each add the new refusal their expanded input domain needs.

**Migration.** Calls through `Context::push_system` need no change. For direct
construction and display configuration, apply these substitutions and add the
cache-read field to any `Pricing` literal:

```text
Message::System(blocks)
→ Message::System(SystemMessage::Persistent(blocks))

.with_display(ThinkingDisplay::Summarized)
→ .with_display(FableThinkingDisplay::Summarized)
```

Exhaustive matches over the expanded public enums and structs must handle their
new cases. Use `required_beta_features().map(BetaFeature::as_str)` to build the
header instead of maintaining a parallel beta list.

  `anthropic` is now 0.9.0.

## 0.8.0

- Claude Fable 5.1 is now a first-class model: `Model::fable_5_1`,
  `Fable5_1`, `Fable5_1Effort`, and `ModelId::Fable5_1`. Its request always
  carries adaptive thinking, accepts all five effort levels from `low` through
  `max`, and offers only omitted or summarized reasoning display. There is no
  temperature, thinking-off, or fixed-budget path because the API refuses each.
- Its documented facts are recorded beside the other models: API ID
  `claude-fable-5-1`, 1M-token context, 128K maximum output, 512-token cache
  minimum, June 2026 knowledge and training cutoffs, and $10/$50 per-million
  base input/output pricing. Mid-conversation system messages are supported.
- Fable 5.1 rejects forced tool choice. `Request::with_tool_choice` now checks
  the request's model and returns `RequestError::ForcedToolChoiceUnsupported`
  for `any` or a named tool on Fable 5.1; `auto` and `none` remain valid.
- Bounded live probes were run against the configured inference gateway.
  Its model catalog does not yet list Fable 5.1, and attempts through the AWS,
  Azure, first-party, and unqualified model names returned
  `key_model_access_denied`, while the same bounded control request to Opus 5
  returned 200. This establishes the deployment gap, not the first-party grammar; gated first-party tests retain the documented 200/400
  assertions for an organization with access.
- `request.rs` is again below 1,000 lines: its tests moved unchanged to
  `request/tests.rs`.

### Breaking: `Request::with_tool_choice` can refuse a model-choice pair

The method now returns `Result<Request, RequestError>` rather than `Request`.

**Migration.** Propagate or handle the result:

```text
request.with_tool_choice(choice)
→ request.with_tool_choice(choice)?
```

This is the only way to keep one reusable `ToolChoice` vocabulary while making
Fable 5.1's rejected pair impossible to serialize.

  `anthropic` is now 0.8.0.

## 0.7.0

- Assistant text can now replay the citations the provider attached to it.
  `TextBlock::with_citations` keeps each complete typed citation beside the text
  it grounds.
- `ThinkingBlock::replay` and `RedactedThinkingBlock::replay` construct the
  exact opaque blocks a stateless tool loop must return unchanged.
- Unknown produced content blocks now retain their complete JSON value instead
  of only their type name, so a consumer can preserve or explicitly reject
  them rather than silently lose provider state.

  `anthropic` is now 0.7.0.

## 0.6.0

The conversation type now holds the wire order instead of rebuilding it. Pure
restructuring: every request body this crate emits is byte-identical to 0.5.0,
verified by serializing all three openings on both revisions and diffing.

### Breaking: the opening is an argument to `Context::new`

`Context::new()` followed by `with_system(...)` let the opening be installed at
any moment, including after messages had been appended, and `system` sat as a
field beside `tools` and `messages` as though the three were peers. The API says
otherwise: the prefix is hashed `tools`, then `system`, then `messages`, and a
system instruction that applies from the start is *not* a message — a
`{"role": "system"}` entry "cannot be the first entry in `messages`".

- `context::Opening` is new, with one variant per legitimate opening:
  `Opening::None`, `Opening::Instruction(String)`, and
  `Opening::CachedInstruction { text, slot, ttl }`. Three and not two, because the
  API documents `system` as optional, so "no opening" is a state the type records
  rather than an unset field. Constructors `Opening::instruction` and
  `Opening::cached_instruction` mirror the two former builders.
- `Context::new` takes it: `Context::new(opening)`. `Context::with_system` and
  `Context::with_system_cached` are gone.
- `Context::new` is now **infallible**. `with_system_cached` returned
  `Result<_, AnchorError>` because a slot might already be occupied; on a
  conversation that did not exist a moment ago it cannot be, so the error is gone
  by construction rather than ignored. `AnchorError` remains for
  `with_tools_cached`, its only remaining source.
- `Context::opening()` reads the instruction back, for a caller replaying a
  conversation or tracing a cache miss to the prefix it is measured against.
- `Context`'s field order is now `tools`, `system`, `messages` — the wire order.
- `Context::default()` is `Context::new(Opening::None)`.

**Migration.** Mechanical, three cases:

```text
Context::new()                                    → Context::new(Opening::None)
Context::new().with_system(text)                  → Context::new(Opening::instruction(text))
Context::new().with_system_cached(slot, text, ttl)? → Context::new(Opening::cached_instruction(text, slot, ttl))
```

Note the argument order in the cached form: text first, then slot, then TTL, so
the three constructors read the same way. The `?` or `.unwrap()` on the cached
form is dropped — it no longer returns a `Result`. Import `anthropic::context::Opening`.

### Three new `compile_fail` proofs

The opening cannot be installed late (`with_system` does not exist, E0599) and is
not an assignable field (`system` is private, E0616). Each was checked to fail for
its stated reason, alongside the existing proof that `messages` is private.
`every_opening_reaches_its_documented_wire_shape` asserts all three wire shapes:
absent field, bare string, one-element block array.

### Unchanged, deliberately

The sequence rules stay exactly where they were: `push_system` refuses the first
position and an assistant predecessor, `Request::new` refuses a wrong successor and
a model without the feature. A typestate encoding of those rules was designed and
prototyped — the placement rules are a regular language, recognized by a four-state
DFA that matched all ten live measurements — and deliberately not adopted, because
the one real consumer builds its message list in a loop and a loop cannot carry a
compile-time state. The analysis is recorded here so the option is not re-derived
from scratch.

## 0.5.0

Mid-conversation system messages are not a second spelling of the top-level
`system` field. They are disjoint by position and limited by model, and the crate
now enforces the second of those and writes down both.

### Mid-conversation system messages are refused on a model that does not accept one

The documentation states the feature is available on Fable 5, Mythos 5, Opus 4.8
and Opus 5, and "not available on Claude Sonnet 5; use the top-level `system`
field instead". The crate enforced every *placement* rule already and none of the
*availability* rule, so a Sonnet 5 request carrying a mid-conversation system
message serialized happily and earned a 400.

- `ModelId::accepts_mid_conversation_system_message()` is new: a closed list, so
  adding a model states its answer rather than inheriting a guess. Mid-conversation
  tool changes share the availability and need no second predicate, because a
  `tool_addition` or `tool_removal` block can only travel inside a system message.
- `RequestError::MidConversationSystemMessageUnsupported { model, at }` is new.
  `Request::new` returns it, naming the model and the index of the entry to remove.
- Its doc comment justifies why this is a runtime refusal rather than an
  unrepresentable combination: it pairs the model with the conversation, and those
  are separate types precisely so one conversation can be sent to several models.
  Parameterizing `Context` by model would buy one 400 and cost that. `SOUL.md` now
  states the same boundary as a principle.

### Why both positions exist, written down

The two forms produce identical behaviour and identical token counts, which is why
the question comes up. The `system` module now records that they are nonetheless
disjoint: by placement, because a system message may not be first and the
top-level field is the only legal home for an instruction that applies from the
start; and by model, because the top-level field is the only portable one. Both
rules are cited to the Anthropic documentation.

### Placement rules: no change in behaviour, one test per rule

The audit found no placement gap. Every documented rule was already enforced —
not first, must follow a user turn (`tool_result` blocks included), must end the
array or precede an assistant turn, never between a `tool_use` and its
`tool_result`, and consecutive system messages treated as one section. What was
missing was a test naming each rule, so a regression now names the rule it broke.
The "never between a `tool_use` and its `tool_result`" case is the existing
`AfterAssistant` refusal, because the only entry between them is the assistant
turn holding the `tool_use`.

A `compile_fail` doctest now proves `Context::messages` is private, which is what
makes `push_system` the only door and its checks unavoidable. It fails with
E0616, verified.

### A gateway's 200 is not evidence of legality

`AGENTS.md` recorded only the case where a deployment refuses what the API
documents. The reverse direction matters as much and is not symmetric: our gateway
*accepts* a leading system message, a documented 400, and `count_tokens` validates
placement not at all. It does enforce the successor rule, so the permissiveness is
specific rather than general — which is exactly why a placement or per-model rule
can only be established from the documentation, never from a successful probe.
`tests/live_api.rs` gained
`live_report_the_gateway_is_more_permissive_than_the_documented_placement_rules`,
which reports the status rather than asserting one, so an endpoint that changes its
mind in either direction becomes visible without a false failure.

The Sonnet 5 rule cannot be checked live on this gateway: only the two Opus models
are reachable there, so that rule rests on the documentation alone.

## 0.4.0

The crate's mission is now written down — *represent the entire Anthropic Messages
API faithfully in types* — and this release closes most of the gap between that
claim and the code. Everything below was measured: probed against a live endpoint,
or read from the published stable schema where a deployment refuses it.

### Documents: `SOUL.md` and `AGENTS.md` replace `CLAUDE.md`

`CLAUDE.md` held two jobs in one file. `SOUL.md` now states the mission and the
stable design principles; `AGENTS.md` holds the working instructions — required
checks, versioning and changelog rules, where things live, what is out of scope,
and how to verify against the live API. Nothing was dropped. The numbered section
references in the source named CLAUDE.md's headings, and each now names the
principle it invokes instead.

### Breaking: `Message` is an enum whose variant is the role

The three roles do not admit the same content: a system message takes text and
tool changes only, and the API answers `role 'system' supports text,
tool_addition, and tool_removal blocks only` for anything else. A struct with a
public `role` beside a public `content` let that rejection be written.

- `context::Message` is now `Message::User(Vec<ContentBlock>)`,
  `Message::Assistant(Vec<ContentBlock>)`, and
  `Message::System(Vec<SystemBlock>)`. `Message::role()` derives the wire value,
  and the serializer writes it from there, so it cannot disagree with the content.
- Readers: `role()`, `content()` for the two `ContentBlock` roles, and
  `system_content()` for the system role. `content()` returns `None` on a system
  message, which is the whole point of the split.
- `values::Role` gains `System`.
- **Migration.** `Message { role: Role::User, content: blocks }` becomes
  `Message::User(blocks)`. `msg.role` becomes `msg.role()`, and `msg.content`
  becomes `msg.content()` — an `Option<&[ContentBlock]>`, so `msg.content()
  .unwrap_or_default()` where a system message is impossible by construction. The
  `push_user*`/`push_assistant*`/`push_tool_result` methods are unchanged.
- Two `compile_fail` doctests prove both halves: neither a `role` field nor a
  system message holding an ordinary `ContentBlock` compiles. Each was verified to
  fail for its stated reason.

### Breaking: content blocks move to `block`

`context.rs` had reached 1,341 lines and two missions. The blocks a caller sends
now live in `anthropic::block`, leaving `context` to the cache-safe conversation.

- **Migration.** `anthropic::context::{ContentBlock, TextBlock, ImageBlock,
  ImageSource, ToolUseBlock, ToolResultBlock, ToolResultContent, ToolResultItem,
  ThinkingBlock, RedactedThinkingBlock}` become `anthropic::block::{…}`.
  `Context`, `CacheSlot`, `CacheControl`, and `Tool` stay in `context`.

### Mid-conversation system messages

An instruction that arrives partway through a conversation had nowhere to go:
rewriting the system prompt costs the whole cache, and a user turn makes the model
read it as something the user said. The API's answer is a `{"role": "system"}`
entry inside `messages`, which sits after the cached prefix.

- New `anthropic::system` module: `SystemBlock` (text, tool addition, tool
  removal) and `ToolReference` (`tool_reference`, `mcp_tool_reference`,
  `mcp_toolset_reference`).
- `Context::push_system` and `push_system_text` append one, returning
  `SystemMessageError` for the placement rules decidable at append time: empty
  content, first position, and following an assistant turn.
- `Request::new` checks the remaining rule — a system message must end `messages`
  or precede an assistant turn — because appending a user turn after a legal
  system message makes it illegal, so only the finished history knows.
  `RequestError::SystemMessageNotFollowedByAssistant` reports the chain's last
  message, which is the position to change.
- Measured: *two system messages in a row are accepted*, contrary to both the old
  `CLAUDE.md` §7 note and the API's own wording. A live test holds that in place.
- Cache breakpoints land on a system message's inner text block, which is where
  the API accepts one: `cache_control on mid_conv_system is not supported; set it
  on an inner content block instead`.

### `tool_addition` and `tool_removal`, which our gateway refuses

Implemented from the documented schema, where they are beta types carrying a tool
reference. **The inference gateway rejects them with a 400** — `Input tag
'tool_removal' … does not match any of the expected tags` — with and without the
beta header. The crate's mission is the API rather than one deployment, so they are
expressed and the refusal is stated here and in their documentation. No test
requires the gateway to accept them.

Their value, where they work: a tool withdrawn this way leaves `tools`
byte-identical, so the tools cache stays warm — the same asymmetry that makes
`ToolChoice::None` cheaper than sending no tools.

### Documents, search results, and citations

- New `anthropic::document` module. `DocumentBlock` is material the caller
  supplies (PDF, plain text, URL, Files API id); `SearchResultBlock` is material a
  search returned, whose source and title are required because a result whose
  origin is unknown cannot be cited usefully. The API counts them separately, as
  `document_index` versus `search_result_index`.
- `Citation` decodes all five documented kinds, and an unmodeled kind is a variant
  meaning ignore me.
- `content::BlockDelta::Citations` replaces `citations_delta`'s former
  `Unmodeled` reading. `StreamedBlock::Text` gains a `citations` field.
  `Settled::citations()` and `Response::citations()` flatten them for a caller
  rendering footnotes.
- Citations are opt-in: a request that never mentioned them is byte-identical to
  one built before this release, so its cache prefix still matches.
- `TextBlock` now serializes with its own `type`, because three of the four
  positions holding one require it — measured: a search result whose blocks omit
  it is `search_result.content.0.type: Field required`. `ContentBlock::Text` is
  the exception, since its enum writes the tag.
- `tests/captured/citations.sse` is a real cited stream: four text blocks, two
  grounded by character range. Note the frame order it records — a block's
  `citations_delta` arrives *before* the `text_delta`s it grounds.

### Per-call parameters

- `service_tier`, as `values::ServiceTier` (`auto`, `standard_only`). A scalar the
  API accepts unconditionally with a documented default, so it is a plain
  always-emitted field.
- `metadata.user_id`, as `request::EndUserId` — a newtype enforcing the documented
  512-character bound, counted in characters as JSON Schema counts it, and
  carrying Anthropic's warning that nothing identifying belongs there.
- `output_config.format`, as `request::OutputFormat::json_schema`. `output_config`
  now appears whenever *either* effort or format is present: Haiku 4.5 takes no
  effort but does take a format.
- `top_p` and `top_k` remain absent, and now for a measured reason: every modeled
  model answers `` `top_p` is deprecated for this model ``.

### Tool declarations

`Tool` gains `defer_loading`, `strict`, and `input_examples`, each emitted only
when set — the field is rendered into the prompt, so emitting a default the caller
never asked for writes a different cache key.

`Request::new` refuses a request whose every tool is deferred, which the API
states as `At least one tool must have defer_loading=false`; that is a relation
across the list, so no single tool's type can carry it. `Context::tools()` is now
readable, which is what the check needs.

Measured: `defer_loading` is accepted; **`strict` and `input_examples` are refused
by our gateway** (`tools.0.custom.strict: Extra inputs are not permitted`). Both
are in the documented stable schema, so both stay.

### Images

`ImageBlock` gains the oversize policy, as `values::ImageOversize`. The API's
default silently rescales an image larger than the model accepts, so the model
observes dimensions the caller never chose; `ImageOversize::Error` asks to be told
instead. Absent stays absent, because naming a policy and inheriting one are
different requests. **Measured: our gateway refuses the `transformations` object**
this becomes; it is in the documented stable schema, so it stays.

### Response side

- `usage.service_tier`, as `values::ServedTier` (`standard`, `priority`, `batch`).
  A deliberately different vocabulary from the request's: `batch` is reported but
  never asked for, `auto` asked for but never reported. It merges by keeping the
  first frame that named one rather than by maximum — it is a fact about the
  request, not a counter.
- `usage.server_tool_use`, as `usage::ServerToolUsage`: web search and web fetch
  request counts, billed per call rather than per token.
- `stop_details`, as `stream::RefusalDetails` with `values::RefusalCategory`
  (`cyber`, `bio`, `frontier_llm`, `reasoning_extraction`, `general_harms`). It
  sits beside the stop reason on `Response`, `MessageDelta`, and
  `Outcome::Stopped`, because a refusal is a message the server finished sending.
- **Migration.** `Outcome::Stopped` gains a `refusal` field; a struct pattern over
  it needs `..` or the new field. `Settled::refusal()` reads it.

### Still missing, in priority order

Server-side tool *declarations*: web search, web fetch, code execution, bash, text
editor, memory, tool search, and the computer and browser toolsets, plus MCP
toolsets and the `container`/skills parameters they need. Their result blocks
already decode as `Unmodeled` rather than failing, and a caller that does not
declare them never sees one. Also absent: `connector_text` and `container_upload`
blocks, `ToolResultBlockParam`'s `toolset_name` and its document, search-result and
tool-reference content forms, `allowed_callers`, `eager_input_streaming`,
`inference_geo`, `user_profile_id`, top-level `cache_control`, `display` on the
legacy fixed-budget thinking form, and `thinking`/`tool_choice`/`output_config` on
`count_tokens`.

## 0.3.0

Wire vocabulary is typed everywhere, not just in the places a caller was expected
to go through. `Message.role` was a `pub role: &'static str` whose doc comment
claimed an unknown role could not reach the wire; it could, because a public
string field accepts any string. The same defect appeared in five other places.
This release replaces every "held by a private constructor or a doc comment" with
"held by the type".

### Breaking: `Message::role` is a `Role`

- `values::Role` is a new enum with exactly the two roles a `messages[]` entry may
  carry: `Role::User` (`"user"`) and `Role::Assistant` (`"assistant"`). It is
  re-exported at the crate root, has `as_str`/`from_str` like the other wire
  enums, and serializes to its wire string.
- `context::Message::role` is now `Role` instead of `&'static str`. The field
  stays public, because a closed enum has no invalid value to write — which is
  what makes the impossibility structural rather than documentary. A
  `compile_fail` doctest on the `context` module proves both halves: neither a
  nonexistent variant nor a bare `"wizard"` compiles.
- **Migration.** Matching or comparing a role: `msg.role == "user"` becomes
  `msg.role == Role::User`, and `match msg.role { "user" => … }` becomes
  `match msg.role { Role::User => … }`. Needing the string: `msg.role` becomes
  `msg.role.as_str()`. Constructing a `Message` literal: `role: "assistant"`
  becomes `role: Role::Assistant`. The `push_user*`/`push_assistant*`/
  `push_tool_result` methods are unchanged and remain the ordinary path.
- `Role` has no `System` variant, deliberately. Anthropic does accept a
  `{"role": "system"}` entry inside `messages[]` — the gateway lists it among
  accepted block types as `mid_conv_system` — but only on some models, and only
  under placement rules the API enforces with a 400: it may not be first, must
  follow a user turn or an assistant turn ending in a server tool use, must be
  last or be followed by an assistant turn, and may not be adjacent to another
  one. A `Role::System` this crate cannot place correctly would make those
  rejections *writable*, which inverts the enum's purpose. Support remains the
  separate work CLAUDE.md §7 describes: a `push_system` that upholds the
  placement rules, plus a shared system-content type and a cache-slot position
  for it.

### Breaking: `Request` and `CountRequest` fields are private, with readers

`Request::new` documented itself as "the single construction path, so the checks
can't be bypassed", while `pub model` and `pub max_tokens` let a caller assign
straight past them. `max_tokens` must lie in `1..=` *this model's* maximum output
and Haiku 4.5's legacy thinking budget must stay below it — cross-field
invariants no single type carries, so the constructor must be the only way in.

- `Request` fields are private. Readers: `context()`, `model()`, `max_tokens()`,
  `stop_sequences()`, `is_streamed()`, `tool_choice()`.
- The two builders that collided with those reader names are renamed to the
  crate's `with_*` idiom: `stop_sequences(v)` → `with_stop_sequences(v)` and
  `tool_choice(c)` → `with_tool_choice(c)`. `streamed()` is unchanged.
- `CountRequest` fields are private, with `context()` and `model()` readers.
- **Migration.** Reading: `req.max_tokens` becomes `req.max_tokens()`, and
  likewise for the others. Building: `.stop_sequences(v)` becomes
  `.with_stop_sequences(v)`, `.tool_choice(c)` becomes `.with_tool_choice(c)`.
  Writing a field after construction was never sound and is now impossible;
  build a new `Request` instead.

### Breaking: `YearMonth` is a year plus a `Month`

`pub month: u8` documented as "1 through 12" was a range nothing enforced.

- `model::Month` is a new twelve-variant enum, so there is no invalid month to
  construct and nothing to validate. `Month::ALL` is calendar order and
  `Month::from_number` maps an ordinal back, `None` outside `1..=12`.
- `YearMonth` has private fields with `year()`, `month()`, and `month_number()`
  readers, and `YearMonth::new(year, month)`. It now derives `Ord`: the fields are
  declared most-significant first, so the lexicographic order Rust derives *is*
  chronological order, and two cutoffs compare with `<` directly.
- **Migration.** `cutoff.year` becomes `cutoff.year()`, and `cutoff.month`
  becomes `cutoff.month_number()` for the integer or `cutoff.month()` for the
  enum. `YearMonth { year: 2026, month: 1 }` becomes
  `YearMonth::new(2026, Month::January)`.

### Breaking: `ImageSource::Base64::media_type` is an `ImageMediaType`

The variant's field was a `&'static str` that only `ImageMediaType::as_str` ever
filled, so an unsupported media type was writable by hand. It now holds the enum.
`ImageSource::base64(ImageMediaType::Png, data)` is unchanged; only the field's
type changed, which matters when matching on the variant.

### Every API enum serializes to its own wire string

`api_enum!` now generates `Serialize` alongside `as_str`, so a wire struct holds
the enum rather than a string obtained from it. This removed the last four
internal `&'static str` wire fields: `CacheControl.kind`/`.ttl`, the private
thinking-config `type` fields, and the system prompt's text-block `type` (now the
new one-variant `values::TextBlockType`). The bytes on the wire are unchanged.

### Audited and left open, with reasons

- `usage::Usage`, `usage::CacheCreation`, `usage::OutputTokensDetails`,
  `response::Response`, `response::ApiError`, `stream::MessageStart`,
  `stream::MessageDelta`, `stream::StreamedError` — decoded inbound records whose
  fields are plain counters and strings the server chose. Every `u64` is a valid
  count and every `String` a valid identifier, so there is no invalid value to
  exclude. `Usage::cache_creation_is_consistent` reports a server-side
  inconsistency rather than refusing it, which §6 requires.
- `model::Pricing` — two `u32` cent amounts, both meaningful at any value. Its
  caveats are about which price list it reflects, which no type can settle.
- `settle::Settled` stays `#[non_exhaustive]` with public fields: the invariant is
  "this came from a finished stream", which the missing struct literal already
  enforces, and reading the fields is the point of holding one.
- `settle::ToolCall`, `context::Tool`, `context::TextBlock` and the other outbound
  block structs — public fields are free-form content by nature (a tool name, a
  schema, some text). Their one constrained field, `cache_control`, is already
  crate-private and reachable only through a `CacheSlot`.
- `content::ToolInput` keeps a private `String` and a `from_wire` constructor. The
  bytes are deliberately unvalidated: `input_json_delta` sends partial JSON, so
  "not yet parseable" is a normal intermediate state and `decode` is where it
  becomes a failure.

## 0.2.0

The response half of the wire. The crate decoded nothing before this release; a
consumer had to hand-match raw JSON, which is where the API's shape gets
re-derived badly and where a stream that stopped early reads as one that
finished.

### Streaming

- `stream::StreamEvent` decodes one Server-Sent Event payload into a typed
  event. Modeled: `message_start`, `content_block_start`,
  `content_block_delta`, `content_block_stop`, `message_delta`, `message_stop`,
  and `error`. `ping` and any event Anthropic adds later decode to
  `StreamEvent::Unmodeled`, which is ignorable and never an error — the
  versioning policy permits new event types, so failing on one would break on a
  server release.
- `content::BlockDelta` covers all four delta kinds: `text_delta`,
  `thinking_delta`, `signature_delta`, and `input_json_delta`. Unrecognized
  kinds are `Unmodeled`, as are unrecognized block kinds
  (`content::StreamedBlock::Unmodeled`), which is what server tools produce.
- `content::ToolInput` holds tool input as bytes, because `input_json_delta`
  sends *partial* JSON that parses only once concatenated. Decoding is a
  separate step that can fail per call rather than per message, and the bytes
  survive so the call can still be answered.
- `frame::data_payload` extracts the payload from one line of an SSE body,
  handling the framing space the grammar allows.

### Settling

- `settle::Settling` accumulates events; `settle::Settled` is a finished
  message. They are different types on purpose: a truncated stream cannot be
  read as a complete one. `Settling::settle` is the only bridge and returns
  `SettleError::Truncated` for a stream that never reached a terminal event.
  `Settled` is `#[non_exhaustive]`, so the struct literal is unavailable outside
  the crate and a finished message can only come from a finished stream.
- `message_delta` is *not* terminal even though it carries the `stop_reason`.
  Only `message_stop` and `error` are. `SettleError::Truncated::had_stop_reason`
  reports the case where the model finished its turn and the stream still broke,
  which is precisely where trusting the stop reason reports success wrongly.

### Response and usage

- `response::Response` decodes a non-streamed body, with `text`, `thinking` and
  `tool_calls` reading exactly as their `Settled` counterparts do, so switching a
  request between streaming and not leaves the reading code alone.
- `response::ApiError` decodes an error body, keeping the raw `error.type`
  beside the parsed `ErrorType` so a type outside the documented set stays
  legible.
- `usage::Usage` carries `input_tokens`, `output_tokens`,
  `cache_read_input_tokens`, `cache_creation_input_tokens`, the TTL split
  (`cache_creation.ephemeral_5m_input_tokens` /
  `ephemeral_1h_input_tokens`), and `output_tokens_details.thinking_tokens`.
  `total_input_tokens`, `cache_hit_rate` and `cache_creation_is_consistent`
  answer "did my cache work", which is otherwise unanswerable: a prefix below
  the model's minimum is cached silently and never errors.
- `Usage::merge_cumulative` is a pointwise maximum, which is the exact merge for
  counters Anthropic documents as cumulative — commutative, associative,
  idempotent, with zero as identity. So frame order does not matter, duplicates
  do not matter, and a later frame that omits a field cannot zero it. Not
  hypothetical: the observed `message_stop` carries only two counters, and a
  last-writer-wins merge would discard both cache numbers.

### Request

- `tool_choice::ToolChoice` types `auto`, `any`, `tool { name }` and `none`,
  with `disable_parallel_tool_use`. The type documents that changing it
  invalidates the *message* cache while leaving the tools and system caches
  valid — the asymmetry exists because the value is rendered near the messages,
  and it is the first thing Anthropic's troubleshooting list says to hold
  constant. `none` carries no parallel-use flag: with no calls permitted there
  is nothing to parallelize and the API refuses the combination.
- `Request::stream` and `Request::streamed()` express the `stream` flag, which
  the request type could not previously say at all.

### Crate

- `#![deny(missing_docs)]`, with a reason-for-existing on every public item. The
  `api_enum` macro now takes per-variant documentation.
- Split into files with one mission each: `frame` (SSE envelope and frame
  errors), `content` (blocks and deltas), `stream` (events), `settle`
  (accumulation), `response` (non-streamed body), `usage` (token counts).
- The model types moved out of `request` into a new `model` module, which had
  grown past the size a single file should hold. `request::Model` and its
  siblings are re-exported, so no existing path changed.
- `CLAUDE.md` §6 is rewritten: the crate is no longer request-only. §7 records
  what mid-conversation system messages would take.

### Tests

- `tests/captured/` holds verbatim bodies from a live Opus 5 endpoint: a forced
  tool call whose input arrives in six partial-JSON fragments, thinking under
  both `summarized` and `omitted` display, and a cache write and read of the
  same 1043-token prefix. `tests/captured_streams.rs` decodes them, and checks
  that *no* prefix of any of them settles before its terminal frame.

### Deliberately out of scope

- Mid-conversation tool changes (`tool_addition`, `tool_removal`). Measured
  against the gateway: rejected with a 400, `Input tag 'tool_removal' … does not
  match any of the expected tags`. Not added.
- Mid-conversation system messages (`{"role": "system"}` in `messages`) *are*
  accepted by the gateway and are a plausible later addition, but they are
  blocked structurally: system content is one private top-level `SystemPrompt`
  with no block form, and the cache slots would need a fourth location whose
  flow key sits among the messages. See `CLAUDE.md` §7.

## 0.1.0

Request-side bindings for the Messages API: a type per model carrying only the
parameters that model accepts, validated newtypes, cache breakpoints in four
named slots, and the token-counting sibling endpoint.
