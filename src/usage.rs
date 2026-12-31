//! What a request cost, and what the cache did.
//!
//! These counts are the only evidence that prompt caching worked: a breakpoint
//! below the model's minimum cacheable prefix is a *silent* no-op, and the sole
//! way to notice is that both cache fields came back zero
//! (see [`crate::request::ModelId::min_cacheable_prefix_tokens`]). So this type
//! decodes them rather than skipping past them, and
//! [`Usage::merge_cumulative`] is written so a later frame can never lose them.
//!
//! [`Usage::input_tokens`] is *not* the whole input. Anthropic documents it as
//! the tokens after the last cache breakpoint — the part that was neither read
//! from nor written to the cache. The whole input is the sum of the three,
//! which is [`Usage::total_input_tokens`].

use serde::{Deserialize, Deserializer};

use crate::values::{ServedTier, Speed};

/// `service_tier` as the API sends it: a string this crate may not know.
///
/// An unrecognized tier reads as absent rather than failing the whole `usage`
/// object, for the same reason an unrecognized stop reason does — the token
/// counts beside it are perfectly good, and Anthropic may add a tier.
fn deserialize_served_tier<'de, D: Deserializer<'de>>(d: D) -> Result<Option<ServedTier>, D::Error> {
    Ok(Option::<String>::deserialize(d)?.as_deref().and_then(ServedTier::from_str))
}

/// `speed` as the API sends it, an unrecognized one read as absent for the same
/// reason as an unrecognized tier.
fn deserialize_speed<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Speed>, D::Error> {
    Ok(Option::<String>::deserialize(d)?.as_deref().and_then(Speed::from_str))
}

/// A counter or object sent as `null`, read as the default it stands for.
///
/// The API's schema marks most of these fields nullable, and `null` says what
/// absence says: nothing of that kind. `#[serde(default)]` covers only the
/// absent field, so without this a gateway that writes
/// `"output_tokens_details": null` where nothing was counted would fail the
/// whole `usage` object, and with it the stream, over a count of zero.
fn null_as_default<'de, D: Deserializer<'de>, T: Default + Deserialize<'de>>(d: D) -> Result<T, D::Error> {
    Ok(Option::<T>::deserialize(d)?.unwrap_or_default())
}

/// Cache writes split by time-to-live.
///
/// Anthropic documents this object's fields as summing to
/// [`Usage::cache_creation_input_tokens`]; [`Usage::cache_creation_is_consistent`]
/// checks it. The split is what separates a cheap 5-minute write from a
/// 1-hour write billed at twice the base input rate, so it is worth reading
/// even when the total is all you thought you needed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(default)]
pub struct CacheCreation {
    /// Tokens written to a 5-minute cache entry, billed at 1.25× base input.
    #[serde(deserialize_with = "null_as_default")]
    pub ephemeral_5m_input_tokens: u64,
    /// Tokens written to a 1-hour cache entry, billed at 2× base input.
    #[serde(deserialize_with = "null_as_default")]
    pub ephemeral_1h_input_tokens: u64,
}

impl CacheCreation {
    /// The two TTL buckets summed.
    pub fn total(self) -> u64 {
        self.ephemeral_5m_input_tokens + self.ephemeral_1h_input_tokens
    }

    /// The pointwise maximum, as described in [`Usage::merge_cumulative`].
    pub fn merge_cumulative(&mut self, other: Self) {
        self.ephemeral_5m_input_tokens = self.ephemeral_5m_input_tokens.max(other.ephemeral_5m_input_tokens);
        self.ephemeral_1h_input_tokens = self.ephemeral_1h_input_tokens.max(other.ephemeral_1h_input_tokens);
    }
}

/// Tokens billed for one request.
///
/// Every field defaults to zero, because the API sends different subsets of
/// this object at different points of a stream and an absent counter means
/// "nothing of that kind", never "unknown". A field sent as `null` means the
/// same. Unrecognized fields are ignored, so a count Anthropic adds later
/// cannot break decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(default)]
pub struct Usage {
    /// Input tokens that were neither read from nor written to the cache —
    /// everything after the last cache breakpoint. Billed at the base input
    /// rate. See [`Self::total_input_tokens`] for the whole input.
    #[serde(deserialize_with = "null_as_default")]
    pub input_tokens: u64,
    /// Tokens generated, thinking included.
    #[serde(deserialize_with = "null_as_default")]
    pub output_tokens: u64,
    /// Input tokens served from a cache entry an earlier request wrote, billed
    /// at the selected model's cache-read rate, which is below the usual 10% of
    /// base input on the newest models; see [`crate::model::Pricing`].
    ///
    /// Zero here *and* in [`Self::cache_creation_input_tokens`] means nothing
    /// was cached at all. The likeliest cause is a cached prefix shorter than
    /// the model's minimum, which the API accepts in silence.
    #[serde(deserialize_with = "null_as_default")]
    pub cache_read_input_tokens: u64,
    /// Input tokens written to a new cache entry, billed above the base input
    /// rate. Equals [`CacheCreation::total`].
    #[serde(deserialize_with = "null_as_default")]
    pub cache_creation_input_tokens: u64,
    /// The same writes split by TTL.
    #[serde(deserialize_with = "null_as_default")]
    pub cache_creation: CacheCreation,
    /// How much of [`Self::output_tokens`] went on thinking, where the API
    /// reports it.
    #[serde(deserialize_with = "null_as_default")]
    pub output_tokens_details: OutputTokensDetails,
    /// How many server-side tool calls the request made, which are billed per
    /// call rather than per token.
    #[serde(deserialize_with = "null_as_default")]
    pub server_tool_use: ServerToolUsage,
    /// Which tier actually served the request.
    ///
    /// `None` where the API did not say. Worth reading against what was asked
    /// for: [`crate::values::ServiceTier::Auto`] requests priority capacity where
    /// the account has it, and this is where a caller learns whether it got it.
    /// The vocabulary differs from the request's on purpose — see
    /// [`crate::values::ServedTier`].
    #[serde(deserialize_with = "deserialize_served_tier")]
    pub service_tier: Option<ServedTier>,
    /// The speed the request ran at, which is the one it is billed at.
    ///
    /// `None` where the API did not say.
    #[serde(deserialize_with = "deserialize_speed")]
    pub speed: Option<Speed>,
}

/// The breakdown of generated tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(default)]
pub struct OutputTokensDetails {
    /// Tokens spent thinking, already counted in [`Usage::output_tokens`].
    #[serde(deserialize_with = "null_as_default")]
    pub thinking_tokens: u64,
}

/// How many server-side tool calls a request made.
///
/// Billed per request rather than per token, which is why they are counted here
/// instead of appearing in the token totals. Zero for a caller using only its own
/// tools, which is the honest count.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(default)]
pub struct ServerToolUsage {
    /// How many times the server ran a web search.
    #[serde(deserialize_with = "null_as_default")]
    pub web_search_requests: u64,
    /// How many times the server fetched a URL.
    #[serde(deserialize_with = "null_as_default")]
    pub web_fetch_requests: u64,
}

impl ServerToolUsage {
    /// The pointwise maximum, as described in [`Usage::merge_cumulative`].
    pub fn merge_cumulative(&mut self, other: Self) {
        self.web_search_requests = self.web_search_requests.max(other.web_search_requests);
        self.web_fetch_requests = self.web_fetch_requests.max(other.web_fetch_requests);
    }
}

impl Usage {
    /// Every input token the request was billed for, cached or not.
    ///
    /// The sum Anthropic documents: reads, plus writes, plus the uncached tail.
    /// [`Self::input_tokens`] alone understates the input whenever caching is
    /// working, which is precisely when someone wants to read it.
    pub fn total_input_tokens(&self) -> u64 {
        self.input_tokens + self.cache_read_input_tokens + self.cache_creation_input_tokens
    }

    /// The share of input tokens that came from the cache, or `None` when there
    /// were no input tokens to divide by.
    ///
    /// The one number that answers "is my cache working". A prefix below the
    /// model's minimum reads as `Some(0.0)`, which is the honest answer: the
    /// request was billed in full.
    pub fn cache_hit_rate(&self) -> Option<f64> {
        let total = self.total_input_tokens();
        (total > 0).then(|| self.cache_read_input_tokens as f64 / total as f64)
    }

    /// Whether the TTL split agrees with the write total.
    ///
    /// Anthropic documents these as equal. Reported rather than enforced: a
    /// gateway that omits the split still gives a usable write total, and
    /// refusing the whole response over a redundant field would trade a real
    /// number for a pedantic error.
    pub fn cache_creation_is_consistent(&self) -> bool {
        self.cache_creation.total() == self.cache_creation_input_tokens
    }

    /// The pointwise maximum of two cumulative records.
    ///
    /// Anthropic documents the counts on `message_delta` as *cumulative*. Each
    /// field is therefore a counter that never decreases across one stream, so the
    /// most complete record of a stream is the pointwise maximum of every `usage`
    /// object it delivered. That operation is the join of a product lattice of
    /// counters: commutative, associative, idempotent, with the all-zero `Usage` as
    /// its identity. Three consequences fall out for free, and none of them needs a
    /// special case:
    ///
    /// * Frames may be merged in any order.
    /// * Merging the same frame twice changes nothing.
    /// * A frame that omits a field cannot zero it. This is not hypothetical: the
    ///   inference gateway sends a `message_stop` carrying only
    ///   `input_tokens` and `output_tokens`, and a last-writer-wins merge would
    ///   throw away exactly the two cache numbers this module exists to report.
    pub fn merge_cumulative(&mut self, other: &Self) {
        self.input_tokens = self.input_tokens.max(other.input_tokens);
        self.output_tokens = self.output_tokens.max(other.output_tokens);
        self.cache_read_input_tokens = self.cache_read_input_tokens.max(other.cache_read_input_tokens);
        self.cache_creation_input_tokens = self.cache_creation_input_tokens.max(other.cache_creation_input_tokens);
        self.cache_creation.merge_cumulative(other.cache_creation);
        self.output_tokens_details.thinking_tokens =
            self.output_tokens_details.thinking_tokens.max(other.output_tokens_details.thinking_tokens);
        self.server_tool_use.merge_cumulative(other.server_tool_use);
        // Not counters, so not maxima: the tier and the speed a frame names are
        // facts about the request, and every frame that names one names the same
        // one. A frame that omits it must not erase it, which is what keeping the
        // first does.
        self.service_tier = self.service_tier.or(other.service_tier);
        self.speed = self.speed.or(other.speed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The `message_start` usage captured from the live gateway, field for field.
    #[test]
    fn a_captured_message_start_usage_decodes() {
        let usage: Usage = serde_json::from_value(json!({
            "input_tokens": 36, "cache_creation_input_tokens": 1043, "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 1043, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 1, "service_tier": "standard"
        }))
        .unwrap();
        assert_eq!(usage.input_tokens, 36);
        assert_eq!(usage.cache_creation_input_tokens, 1_043);
        assert_eq!(usage.cache_creation.ephemeral_5m_input_tokens, 1_043);
        assert_eq!(usage.total_input_tokens(), 1_079, "36 uncached + 1043 written");
        assert!(usage.cache_creation_is_consistent());
        assert_eq!(usage.cache_hit_rate(), Some(0.0), "a write is not yet a read");
    }

    /// Every counter and object the schema marks nullable reads `null` as
    /// nothing counted, exactly as it reads an absent field.
    #[test]
    fn null_fields_read_as_nothing_counted() {
        let usage: Usage = serde_json::from_value(json!({
            "input_tokens": null, "output_tokens": 8, "output_tokens_details": null,
            "cache_creation_input_tokens": null, "cache_read_input_tokens": null,
            "cache_creation": null, "server_tool_use": null, "service_tier": null
        }))
        .unwrap();
        assert_eq!(usage, Usage { output_tokens: 8, ..Usage::default() });
    }

    /// The same prompt sent twice: the second request read the identical 1043
    /// tokens back out of the cache. This pair is the whole point of the module.
    #[test]
    fn a_captured_cache_read_reports_its_hit_rate() {
        let usage: Usage = serde_json::from_value(json!({
            "input_tokens": 36, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 1043,
            "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 2, "service_tier": "standard"
        }))
        .unwrap();
        assert_eq!(usage.cache_read_input_tokens, 1_043);
        assert_eq!(usage.total_input_tokens(), 1_079);
        let rate = usage.cache_hit_rate().unwrap();
        assert!((rate - 1_043.0 / 1_079.0).abs() < 1e-12, "{rate}");
    }

    /// The gateway's `message_stop` carries only two counters. Merging it must
    /// not zero the cache numbers a fuller earlier frame reported.
    #[test]
    fn a_partial_later_frame_cannot_erase_the_cache_counts() {
        let mut usage: Usage = serde_json::from_value(json!({
            "input_tokens": 388, "cache_creation_input_tokens": 512, "cache_read_input_tokens": 1024,
            "cache_creation": {"ephemeral_5m_input_tokens": 12, "ephemeral_1h_input_tokens": 500},
            "output_tokens": 10
        }))
        .unwrap();
        let message_stop: Usage = serde_json::from_value(json!({"input_tokens": 388, "output_tokens": 50})).unwrap();
        usage.merge_cumulative(&message_stop);

        assert_eq!(usage.output_tokens, 50, "the newer, larger count wins");
        assert_eq!(usage.cache_read_input_tokens, 1_024, "kept");
        assert_eq!(usage.cache_creation_input_tokens, 512, "kept");
        assert_eq!(usage.cache_creation.ephemeral_1h_input_tokens, 500, "kept");
    }

    /// Commutative, associative, idempotent, with zero as the identity — so
    /// frame order and duplicate frames cannot change the result.
    #[test]
    fn merging_is_a_join_and_therefore_order_free() {
        let a: Usage = serde_json::from_value(json!({"input_tokens": 5, "output_tokens": 90})).unwrap();
        let b: Usage = serde_json::from_value(json!({"input_tokens": 40, "output_tokens": 2})).unwrap();

        let mut forward = a;
        forward.merge_cumulative(&b);
        let mut backward = b;
        backward.merge_cumulative(&a);
        assert_eq!(forward, backward, "commutative");

        let mut twice = forward;
        twice.merge_cumulative(&b);
        assert_eq!(twice, forward, "idempotent");

        let mut with_identity = forward;
        with_identity.merge_cumulative(&Usage::default());
        assert_eq!(with_identity, forward, "zero is the identity");
        assert_eq!(forward.input_tokens, 40);
        assert_eq!(forward.output_tokens, 90);
    }

    #[test]
    fn an_absent_usage_object_is_all_zero() {
        let usage: Usage = serde_json::from_value(json!({})).unwrap();
        assert_eq!(usage, Usage::default());
        assert_eq!(usage.cache_hit_rate(), None, "nothing to divide by");
        assert!(usage.cache_creation_is_consistent(), "zero equals zero");
    }

    /// A missing TTL split is reported, not fatal: the write total is still real.
    #[test]
    fn an_inconsistent_ttl_split_is_reported_rather_than_refused() {
        let usage: Usage =
            serde_json::from_value(json!({"cache_creation_input_tokens": 900, "output_tokens": 1})).unwrap();
        assert_eq!(usage.cache_creation_input_tokens, 900);
        assert!(!usage.cache_creation_is_consistent());
    }

    /// A response captured live, whose `usage` names the tier that served it — the
    /// answer to "did my priority request get priority capacity".
    #[test]
    fn a_captured_usage_names_the_tier_that_served_it() {
        let usage: Usage = serde_json::from_value(json!({
            "input_tokens": 16, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 4, "output_tokens_details": {"thinking_tokens": 0}, "service_tier": "standard"
        }))
        .unwrap();
        assert_eq!(usage.service_tier, Some(ServedTier::Standard));
        assert_eq!(usage.server_tool_use, ServerToolUsage::default(), "no server tools were used");
    }

    /// A tier this crate does not know reads as absent rather than failing the
    /// whole object: the token counts beside it are still real.
    #[test]
    fn an_unknown_tier_reads_as_absent() {
        let usage: Usage =
            serde_json::from_value(json!({"output_tokens": 7, "service_tier": "some_new_tier"})).unwrap();
        assert_eq!(usage.service_tier, None);
        assert_eq!(usage.output_tokens, 7);
        let absent: Usage = serde_json::from_value(json!({"service_tier": null})).unwrap();
        assert_eq!(absent.service_tier, None);
    }

    /// The speed is named in the usage of a request that had a choice of one, and
    /// a frame that omits it does not erase it.
    #[test]
    fn the_speed_a_request_ran_at_is_read_and_kept() {
        let mut usage: Usage = serde_json::from_value(json!({"input_tokens": 8, "speed": "fast"})).unwrap();
        assert_eq!(usage.speed, Some(Speed::Fast));
        usage.merge_cumulative(&serde_json::from_value(json!({"output_tokens": 12})).unwrap());
        assert_eq!(usage.speed, Some(Speed::Fast));
        for unsaid in [json!({}), json!({"speed": null}), json!({"speed": "some_new_speed"})] {
            assert_eq!(serde_json::from_value::<Usage>(unsaid).unwrap().speed, None);
        }
    }

    /// Server tool calls are billed per call, so they merge like the counters they
    /// are; the tier is a fact rather than a counter, so a frame omitting it cannot
    /// erase it.
    #[test]
    fn server_tool_counts_and_the_tier_both_survive_a_partial_later_frame() {
        let mut usage: Usage = serde_json::from_value(json!({
            "input_tokens": 40, "output_tokens": 2, "service_tier": "priority",
            "server_tool_use": {"web_search_requests": 3, "web_fetch_requests": 1}
        }))
        .unwrap();
        let later: Usage = serde_json::from_value(json!({"output_tokens": 90})).unwrap();
        usage.merge_cumulative(&later);
        assert_eq!(usage.output_tokens, 90, "the newer count wins");
        assert_eq!(usage.service_tier, Some(ServedTier::Priority), "kept");
        assert_eq!(usage.server_tool_use.web_search_requests, 3, "kept");
        assert_eq!(usage.server_tool_use.web_fetch_requests, 1, "kept");
    }

    #[test]
    fn thinking_tokens_decode_where_the_api_reports_them() {
        let usage: Usage = serde_json::from_value(json!({
            "input_tokens": 36, "output_tokens": 45, "output_tokens_details": {"thinking_tokens": 30}
        }))
        .unwrap();
        assert_eq!(usage.output_tokens_details.thinking_tokens, 30);
        assert_eq!(usage.output_tokens, 45, "thinking is already inside the output count");
    }
}
