//! What each model charges for answering in fast mode, where it can.

use super::{ModelId, Pricing};

impl ModelId {
    /// List price per MTok of a request that asks for
    /// [`Speed::Fast`](crate::Speed::Fast), whatever its length; `None` for a
    /// model that has no fast mode on the Claude API and whose type therefore has
    /// no speed to set.
    ///
    /// Every price is twice the standard one, cache reads and writes included: the
    /// documentation applies the cache multipliers on top of the fast input price.
    /// Opus 5.6 is absent because its fast mode exists on Google Cloud only.
    ///
    /// ```compile_fail,E0599
    /// let _ = anthropic::request::Model::opus_5_6().with_speed(anthropic::Speed::Fast);
    /// ```
    pub fn fast_price_per_mtok(self) -> Option<Pricing> {
        match self {
            ModelId::Fable5_2 | ModelId::Opus5_5 | ModelId::Opus5 => {
                let standard = self.price_per_mtok();
                Some(Pricing {
                    input_cents_per_mtok: 2 * standard.input_cents_per_mtok,
                    cache_read_input_cents_per_mtok: 2 * standard.cache_read_input_cents_per_mtok,
                    output_cents_per_mtok: 2 * standard.output_cents_per_mtok,
                })
            }
            _ => None,
        }
    }
}
