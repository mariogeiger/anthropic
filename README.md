# anthropic

Rust bindings for the [Anthropic Messages API](https://docs.anthropic.com/en/api/messages) — type-safe, cache-safe, both directions.

Bring your own HTTP client. This crate hands you a `Serialize` request body and decodes what comes back: a streaming decoder, a response decoder, and the usage counts that prove your prompt cache is working.

Currently modeled: `claude-opus-5-6`, `claude-sonnet-5-6`, `claude-fable-5-2`, `claude-opus-5-5`, `claude-fable-5-1`, `claude-fable-5`, `claude-opus-5`, `claude-opus-4-8`, `claude-sonnet-5-5`, `claude-sonnet-5`, `claude-sonnet-4-6`, `claude-haiku-5-5`, `claude-haiku-4-5`.

## What the types make impossible

- **A truncated stream cannot be read as a finished one.** `Settling` accumulates and has no method that yields a message; `Settled` is a finished message and has no method that takes more events. `Settling::settle` is the only bridge, and it fails on a stream that never reached `message_stop`. `Settled` is `#[non_exhaustive]`, so you cannot write the struct literal to get around it.
- **A new server event cannot break the decoder.** Anthropic's versioning policy permits new event types. An unknown event, block kind, or delta kind is a variant that means *ignore me*, never an error. A frame that contradicts the schema still is one.
- **A silent cache failure cannot hide.** A cached prefix below the model's minimum caches nothing and returns no error. `Usage::cache_hit_rate` is how you notice. Merging usage across frames is a pointwise maximum, so a later frame that reports fewer fields cannot zero the cache counts an earlier one gave you.
- **A stop reason cannot be mistaken for the end of a stream.** `message_delta` carries `stop_reason` but is not terminal; only `message_stop` and `error` are. A stream cut off in between fails to settle and says the stop reason had already arrived.
- **A parameter a model rejects does not exist on that model's type.** Opus 5.6, Sonnet 5.6, Opus 5.5, Fable 5.2 and Fable 5.1 have no thinking-off or temperature method; Sonnet 4.6 has no `xhigh` effort; Opus 5 with thinking off and Sonnet 5.5 thinking `between_tools` and Haiku 5.5 thinking `disabled` have no `xhigh` or `max`; Sonnet 5.5 has no `disabled` thinking and Sonnet 5.6 has neither `disabled` nor `between_tools`; Haiku 4.5 has no effort at all and Haiku 5.5 has no temperature. For the request-level relation, `Request::with_tool_choice` rejects forced calls on Opus 5.6, Sonnet 5.6, Opus 5.5, Sonnet 5.5, Fable 5.2 and Fable 5.1 before serialization.
- **A beta field cannot silently lose its header.** `Request::required_beta_features` derives the exact `anthropic-beta` values from system messages and thinking controls, including combinations of several betas. `CountRequest` does the same for its shared conversation.
- **System-message shapes cannot bleed into each other.** Persistent messages carry text or tool changes, effort-only messages carry empty content and `output_config`, and turn-scoped messages carry text with `clear_at` but no cache breakpoint. Consecutive messages are validated as one run, matching the API.
- **A value outside an API vocabulary cannot be named.** Every closed set of wire strings is an enum that serializes to its own string, so there is no `&'static str` field to put an unknown value in. A month is one of twelve variants, not a `u8` documented as 1–12; a temperature is a newtype, not an `f32` documented as 0–1.
- **A role cannot carry content that role refuses.** `Message` is an enum whose variant *is* the role, so a system message holds only the text and tool changes the API accepts there — not an image, and not a tool result. There is no `role` field to set independently of the content.
- **A checked constructor cannot be bypassed.** `Request` and `CountRequest` hold private fields behind readers, so `max_tokens` cannot be reassigned past the range check `Request::new` runs against the model's maximum.
- **The opening cannot be set late, or twice.** `Context::new` takes an `Opening`, so the system prompt exists before the first message can and no method replaces it afterwards. Three variants, because the API documents `system` as optional: no opening, an instruction, or a cached instruction. The struct's field order is the wire's — `tools`, `system`, `messages`.
- **A system message cannot sit where the API forbids one.** `Context::messages` is private, so `push_system` is the only way one enters a conversation, and it refuses the first position outright — that position belongs to the top-level `system` field. `Request::new` refuses the rest: a placement whose successor is wrong, and a model that does not accept a mid-conversation system message at all, which today means Sonnet 5.

## What the crate covers

Both request bodies (`/v1/messages` and `/v1/messages/count_tokens`), the
non-streamed response, the SSE stream, and the error body. On the way out: a type
per model, the four cache breakpoints, tools with their search and validation
flags, `tool_choice`, stop sequences, `service_tier`, `metadata`, structured
output, images, documents, search results, and mid-conversation system messages
including persistent tool additions/removals, per-message effort, and turn-scoped
reminders. Opus 5.6, Sonnet 5.6, Opus 5.5, Sonnet 5.5, Haiku 5.5 and all three Fable models expose progress-update display, and every enabled
thinking model exposes preserved-thinking binding controls. Fable 5.2, Opus 5.5 and
Opus 5 take a speed, fast mode or the standard one. Each required beta header is
inferred from the body. On the way in: every documented event and delta kind, content blocks, citations, refusal
details, input transformations, and the full usage breakdown.

Not covered, deliberately: no HTTP client, and no endpoint but Messages — Batches,
Files, Models, and Skills are separate APIs. Of the server-side tools, web
search is declarable in its basic version, and its call and result blocks decode
and replay. The others (web fetch, code execution, computer and browser use, MCP
toolsets, and web search run from code execution) are not yet declarable; their
blocks decode as `Unmodeled` rather than failing.

Not covered yet, measured against the API on 2026-12-22: the request parameters
`inference_geo`, `container`, `context_management`, the top-level automatic
`cache_control`, beta `thinking.display: "titles"` (`thinking-display-titles-2026-12-01`),
`thinking-token-count-2026-05-13`, and async tools; and the older models
Opus 4.7, Opus 4.6, and Opus 4.5, which the API still serves. Mythos is not
listed for the key the crate is measured with, so it is not modeled either.

## Sending a request

```rust
use anthropic::{
    API_BASE, HEADER_API_KEY, HEADER_BETA, HEADER_VERSION, MESSAGES_PATH, VERSION,
    context::{Context, Opening},
    request::{Model, Request},
};

let mut ctx = Context::new(Opening::instruction("you are helpful"));
ctx.push_user_text("hello");

let request = Request::new(&ctx, Model::opus_5(), 1024)?.streamed();
let body = serde_json::to_value(&request)?;
let betas = request
    .required_beta_features()
    .map(|feature| feature.as_str())
    .collect::<Vec<_>>()
    .join(",");

let client = reqwest::Client::new();
let mut call = client
    .post(format!("{API_BASE}{MESSAGES_PATH}"))
    .header(HEADER_API_KEY, std::env::var("ANTHROPIC_API_KEY")?)
    .header(HEADER_VERSION, VERSION);
if !betas.is_empty() {
    call = call.header(HEADER_BETA, betas);
}
call.json(&body).send().await?;
```

## Reading a stream

```rust
use anthropic::frame::data_payload;
use anthropic::settle::Settling;

let mut settling = Settling::new();
for line in body.lines() {
    if let Some(payload) = data_payload(line) {
        // Returns the decoded event too, so you can render deltas as they land.
        settling.consume_payload(payload)?;
    }
}

// The only way to get a finished message.
let settled = settling.settle()?;
println!("{}", settled.text());
println!("stopped because {:?}", settled.stop_reason());
println!("cache hit rate {:?}", settled.usage.cache_hit_rate());

for call in settled.tool_calls() {
    // Input is bytes until you ask: `input_json_delta` sends partial JSON, and
    // a malformed call should not cost you the whole message.
    println!("{} {:?}", call.name, call.input.decode());
}
```

## Reading a non-streamed response

```rust
use anthropic::response::Response;

let response = Response::decode(&raw_body)?;
println!("{}", response.text());
println!("{} tokens read from cache", response.usage.cache_read_input_tokens);
```

## Predicting the prompt cache

`PromptCache` replays the server's caching rules on a sequence of requests and
says, for each, which entry it reads, which it writes, and what `usage` will
report. A request enters as its `CacheKeys`: each position a lookback reaches,
keyed by a digest of the prefix, so it can be recorded as it is sent and
replayed later. You supply when each request started and how many tokens each
breakpoint's prefix holds; the crate cannot tokenize.

```rust
use std::time::Duration;
use anthropic::CacheTtl;
use anthropic::prompt_cache::{CacheKeys, PrefixTokens, PromptCache, PromptUsage};

let mut cache = PromptCache::new();
let tokens = PrefixTokens::new(vec![1869, 2556], 2560);
let predicted = cache.serve(&CacheKeys::of(&request), Duration::ZERO, &tokens)?;
let observed = cache.explain(&CacheKeys::of(&next), Duration::from_secs(5), &tokens, &PromptUsage::from(&response.usage))?;
println!("predicted {:?}; the server had lost {:?}", predicted.usage, observed.lost);

// The same request, as if every breakpoint had been written for an hour.
let hourly = CacheKeys::of(&request).with_ttls(&[CacheTtl::OneHour; 2])?;
```

`serve` predicts; `explain` takes the usage the server reported and accounts
for entries it lost, which the first-party cache does, unpredictably.
`with_ttls` replays recorded keys under other TTLs, which is how a recorded
sequence answers what another caching policy would have cost. `peek` names the
entry a request would read without serving it, and `lookback` the keys a read
looks up, in the order it looks, for a caller that tracks entries itself. The rules
were measured against the first-party API, and where they differ from the
documentation the module says so. `tests/captured/prompt_cache/`
holds the recorded traces the prediction is checked against.

## Install

```toml
[dependencies]
anthropic = { git = "https://github.com/mariogeiger/anthropic" }
```

## Design

See [SOUL.md](SOUL.md) for the mission and the design principles.

## License

[MIT](LICENSE).
