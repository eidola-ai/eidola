//! The credit arithmetic of a paid request: what it holds, and what it is
//! charged.
//!
//! A request is paid for up front by a **hold**, the most it can cost, and
//! settled at a **charge**, what it did cost; the difference is refunded. The
//! client computes the hold it presents and the gateway recomputes it from the
//! same request and refuses any other amount, so both sides call the functions
//! here and cannot round or order a term differently. Everything is integer
//! arithmetic on scaled rates.
//!
//! # The terms
//!
//! - **The request fee** ([`REQUEST_FEE_CREDITS`]): a fixed amount charged for
//!   every request whose credentials were accepted, whatever became of it. A
//!   request refused after that point (an unknown model, a hold that is not
//!   the worst case, an engine that refuses or fails before answering) is
//!   charged the fee and nothing else ([`refused_charge`]).
//! - **The prompt**, priced one of two ways ([`Prompt`]):
//!   - *counted*: the shared byte contract's chargeable tokens
//!     ([`crate::chargeable_prompt_tokens`]), capped at the model's context
//!     length ([`Prompt::counted`]), at the prompt rate, charged at the
//!     engine's reported count clamped to that number;
//!   - *declared*: the client states how many of the prompt's leading tokens
//!     an engine holds in its prefix cache and how many more the prompt may
//!     run to ([`crate::engine_protocol::CachedPrefix`]). The cached tokens
//!     are priced at the cached rate and the rest at the prompt rate. The
//!     engine refuses the request before computing anything unless both
//!     numbers hold. The hold is fixed by the request and never by what the
//!     cache happened to contain.
//! - **The completion**, priced at its ceiling in the hold and at the reported
//!   count, clamped to the ceiling, in the charge.
//!
//! Each priced term is rounded up to a whole credit by itself, in the hold and
//! in the charge alike. A tier's charge cannot exceed its candidate hold,
//! and the request holds the maximum candidate.
//!
//! [`TokenPricing`] holds the maximum over the base rates and every tier
//! reachable within [`Prompt::token_limit`]. Settlement selects whole-request
//! rates from the engine's reported real prompt length, capped at that bound.
//! Cache-hit reports never choose rates or the number of cached tokens billed.

/// Credits charged for every request whose credentials were accepted: one
/// tenth of a cent. It prices the work a request causes whatever its outcome
/// (verifying its proofs, recording its spends, reading and tokenizing its
/// body, looking up its cached prefix), so a request that is refused is not
/// free.
pub const REQUEST_FEE_CREDITS: u64 = 1_000;

/// The denominator of a scaled per-token rate: a rate of `v` is `v / RATE_SCALE`
/// credits per token.
pub const RATE_SCALE: u64 = 1_000_000;

/// A model's per-token rates, each scaled by [`RATE_SCALE`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenRates {
    /// A prompt token the engine computes.
    pub prompt: u64,
    /// A prompt token declared cached, where the model sells one. `None` means
    /// a declared prompt cannot be priced for this model.
    pub cached_prompt: Option<u64>,
    /// A completion token.
    pub completion: u64,
}

/// A whole-request replacement for the base rates, starting at an inclusive
/// real prompt length, as counted by the engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptTier {
    pub prompt_tokens_gte: u64,
    pub rates: TokenRates,
}

/// Base rates and at most two prompt-length tiers. Holds cover every rate
/// schedule reachable within the request's bound; settlement selects by the
/// capped real prompt count. Rates need not increase.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenPricing {
    base: TokenRates,
    tiers: [Option<PromptTier>; 2],
}

impl TokenPricing {
    pub const fn flat(base: TokenRates) -> Self {
        Self {
            base,
            tiers: [None; 2],
        }
    }

    /// Check the tier shape. Catalog parsing also bounds thresholds by the
    /// model's context. Cached pricing is available in every tier or none.
    pub fn new(base: TokenRates, tiers: &[PromptTier]) -> Option<Self> {
        if tiers.len() > 2 {
            return None;
        }
        let mut pricing = Self::flat(base);
        let mut previous = 0;
        for (slot, tier) in pricing.tiers.iter_mut().zip(tiers) {
            if tier.prompt_tokens_gte <= previous
                || tier.rates.cached_prompt.is_some() != base.cached_prompt.is_some()
                || tier
                    .rates
                    .cached_prompt
                    .is_some_and(|cached| cached > tier.rates.prompt)
            {
                return None;
            }
            *slot = Some(*tier);
            previous = tier.prompt_tokens_gte;
        }
        Some(pricing)
    }

    fn rates_for_tokens(self, prompt_tokens: u64) -> TokenRates {
        self.tiers
            .into_iter()
            .rev()
            .flatten()
            .find(|tier| prompt_tokens >= tier.prompt_tokens_gte)
            .map_or(self.base, |tier| tier.rates)
    }

    /// Candidate schedules for the request's hold and public output ladder:
    /// the base and each tier whose threshold is at or below its bound.
    pub fn rates_within_bound(self, prompt: Prompt) -> impl Iterator<Item = TokenRates> {
        std::iter::once(self.base).chain(
            self.tiers
                .into_iter()
                .flatten()
                .filter(move |tier| tier.prompt_tokens_gte <= prompt.token_limit())
                .map(|tier| tier.rates),
        )
    }

    pub fn sells_cached_prompt(self) -> bool {
        self.base.cached_prompt.is_some()
    }

    /// The maximum full-bound hold over candidate schedules, rounding each
    /// term within each candidate. Never mix rates from different tiers.
    /// With a zero output ceiling this is the prompt-only fallback when an
    /// admitted stream ends before any usage count is available.
    pub fn hold(self, prompt: Prompt, max_completion_tokens: u64) -> Option<u128> {
        self.rates_within_bound(prompt)
            .try_fold(0u128, |held, rates| {
                Some(held.max(token_hold(&rates, prompt, max_completion_tokens)?))
            })
    }

    pub fn charge(
        self,
        prompt: Prompt,
        max_completion_tokens: u64,
        prompt_tokens: u64,
        completion_tokens: u64,
    ) -> Option<u128> {
        let prompt_tokens = prompt_tokens.min(prompt.token_limit());
        token_charge(
            &self.rates_for_tokens(prompt_tokens),
            prompt,
            max_completion_tokens,
            prompt_tokens,
            completion_tokens,
        )
    }
}

/// How a request's prompt is priced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prompt {
    /// By the byte contract: at most `chargeable_tokens` at the prompt rate,
    /// the request's [`crate::chargeable_prompt_tokens`] capped at the model's
    /// context window. Built by [`Prompt::counted`].
    Counted { chargeable_tokens: u64 },
    /// By the client's declaration: `cached_tokens` at the cached rate and at
    /// most `new_tokens` more at the prompt rate.
    Declared { cached_tokens: u64, new_tokens: u64 },
}

impl Prompt {
    /// A prompt priced by the byte contract, to a model whose context window
    /// is `context_length` tokens: its `chargeable_tokens`
    /// ([`crate::chargeable_prompt_tokens`]) capped at that window.
    ///
    /// The byte contract over-counts tokens, often several times over for a
    /// long prompt, while an engine refuses a prompt longer than its model's
    /// window before computing anything. A charge clamps the reported count to
    /// [`Self::token_limit`], so the cap removes from the hold only what no
    /// answered request could be charged, and the hold stays at least every
    /// charge. The client and the gateway both build a counted prompt here,
    /// from the same catalog row, so they cannot bound it differently.
    pub const fn counted(chargeable_tokens: u64, context_length: u64) -> Self {
        Prompt::Counted {
            chargeable_tokens: if chargeable_tokens < context_length {
                chargeable_tokens
            } else {
                context_length
            },
        }
    }

    /// The most prompt tokens this pricing covers. A prompt reported longer is
    /// charged as this many; a declared prompt longer than this is refused by
    /// the engine before it runs.
    pub const fn token_limit(self) -> u64 {
        match self {
            Prompt::Counted { chargeable_tokens } => chargeable_tokens,
            Prompt::Declared {
                cached_tokens,
                new_tokens,
            } => cached_tokens.saturating_add(new_tokens),
        }
    }

    /// Credits for a prompt the engine reported as `prompt_tokens` long, or
    /// `None` for a declared prompt under rates with no cached rate.
    fn credits(self, rates: &TokenRates, prompt_tokens: u64) -> Option<u128> {
        match self {
            Prompt::Counted { chargeable_tokens } => {
                Some(term(prompt_tokens.min(chargeable_tokens), rates.prompt))
            }
            Prompt::Declared {
                cached_tokens,
                new_tokens,
            } => {
                let computed = prompt_tokens.saturating_sub(cached_tokens).min(new_tokens);
                Some(term(cached_tokens, rates.cached_prompt?) + term(computed, rates.prompt))
            }
        }
    }
}

/// One priced term: `tokens` at a scaled `rate`, rounded up to a whole credit.
fn term(tokens: u64, rate: u64) -> u128 {
    (tokens as u128 * rate as u128).div_ceil(RATE_SCALE as u128)
}

/// The hold of a request priced per token: the fee, the prompt at its limit,
/// and the completion at its ceiling. `None` for a declared prompt under rates
/// with no cached rate.
pub fn token_hold(rates: &TokenRates, prompt: Prompt, max_completion_tokens: u64) -> Option<u128> {
    Some(
        REQUEST_FEE_CREDITS as u128
            + prompt.credits(rates, prompt.token_limit())?
            + term(max_completion_tokens, rates.completion),
    )
}

/// The charge of a request priced per token that an engine answered: the fee,
/// the prompt as reported, and the completion as reported, each clamped to
/// what the hold priced. `None` for a declared prompt under rates with no
/// cached rate.
///
/// A declared prompt is charged its whole cached part even when the report is
/// shorter: the engine admitted it only because that many tokens were cached.
pub fn token_charge(
    rates: &TokenRates,
    prompt: Prompt,
    max_completion_tokens: u64,
    prompt_tokens: u64,
    completion_tokens: u64,
) -> Option<u128> {
    Some(
        REQUEST_FEE_CREDITS as u128
            + prompt.credits(rates, prompt_tokens)?
            + term(
                completion_tokens.min(max_completion_tokens),
                rates.completion,
            ),
    )
}

/// The hold, and the charge, of a request to a model priced per request: the
/// fee and the flat price.
pub fn request_hold(per_request_credits: u128) -> u128 {
    REQUEST_FEE_CREDITS as u128 + per_request_credits
}

/// The charge of a request that was refused, or failed, after its credentials
/// were accepted and before an engine produced anything: the fee, or the whole
/// hold where the hold presented is smaller than the fee.
pub fn refused_charge(hold: u128) -> u128 {
    hold.min(REQUEST_FEE_CREDITS as u128)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// MiMo-V2.6-Flash as its catalog row prices it, with a cached rate a
    /// quarter of the prompt rate.
    const RATES: TokenRates = TokenRates {
        prompt: 750_000,
        cached_prompt: Some(187_500),
        completion: 3_000_000,
    };
    const FEE: u128 = REQUEST_FEE_CREDITS as u128;

    #[test]
    fn holds_cover_reachable_tiers_and_charges_select_capped_real_lengths() {
        let first = PromptTier {
            prompt_tokens_gte: 200_001,
            rates: TokenRates {
                prompt: 2_000_001,
                cached_prompt: Some(500_001),
                completion: 4_000_001,
            },
        };
        let second = PromptTier {
            prompt_tokens_gte: 262_145,
            rates: TokenRates {
                prompt: 1_000_001,
                cached_prompt: Some(250_001),
                completion: 3_000_001,
            },
        };
        let pricing = TokenPricing::new(RATES, &[first, second]).unwrap();
        for bound in [
            200_000, 200_001, 200_002, 262_144, 262_145, 262_146, 400_000,
        ] {
            for prompt in [
                Prompt::Counted {
                    chargeable_tokens: bound,
                },
                Prompt::Declared {
                    cached_tokens: bound - 1,
                    new_tokens: 1,
                },
            ] {
                for ceiling in [0, 1, 8192] {
                    let mut expected_hold = token_hold(&RATES, prompt, ceiling).unwrap();
                    for tier in [first, second] {
                        if tier.prompt_tokens_gte <= bound {
                            expected_hold = expected_hold
                                .max(token_hold(&tier.rates, prompt, ceiling).unwrap());
                        }
                    }
                    assert_eq!(pricing.hold(prompt, ceiling), Some(expected_hold));
                    for reported in [
                        0,
                        199_999,
                        200_000,
                        200_001,
                        262_144,
                        262_145,
                        bound,
                        u64::MAX,
                    ] {
                        let capped = reported.min(bound);
                        let selected = if capped >= second.prompt_tokens_gte {
                            second.rates
                        } else if capped >= first.prompt_tokens_gte {
                            first.rates
                        } else {
                            RATES
                        };
                        for completion in [0, 1, 8192, u64::MAX] {
                            let charge = pricing
                                .charge(prompt, ceiling, reported, completion)
                                .unwrap();
                            assert_eq!(
                                charge,
                                token_charge(&selected, prompt, ceiling, capped, completion)
                                    .unwrap()
                            );
                            assert!((FEE..=expected_hold).contains(&charge));
                        }
                    }
                }
            }
        }
        let prompt = Prompt::Counted {
            chargeable_tokens: 400_000,
        };
        assert_eq!(
            pricing.hold(prompt, 8192),
            token_hold(&first.rates, prompt, 8192)
        );
        assert!(pricing.charge(prompt, 8192, 400_000, 8192) < pricing.hold(prompt, 8192));
        // A decreasing tier must not remove the base candidate either.
        let decreasing = TokenPricing::new(
            first.rates,
            &[PromptTier {
                rates: RATES,
                ..first
            }],
        )
        .unwrap();
        assert_eq!(
            decreasing.hold(prompt, 8192),
            token_hold(&first.rates, prompt, 8192)
        );
    }

    #[test]
    fn a_hundred_thousand_real_tokens_hold_a_reachable_tier_but_settle_at_base() {
        let messages = [serde_json::json!({"role": "user", "content": "word ".repeat(80_000)})];
        let bound = crate::prompt_charge(&messages, None).chargeable_prompt_tokens();
        let tier = PromptTier {
            prompt_tokens_gte: 262_145,
            rates: TokenRates {
                prompt: 2_000_000,
                cached_prompt: Some(500_000),
                completion: 6_000_000,
            },
        };
        let pricing = TokenPricing::new(RATES, &[tier]).unwrap();
        assert!(bound > tier.prompt_tokens_gte);
        for prompt in [
            Prompt::Counted {
                chargeable_tokens: bound,
            },
            Prompt::Declared {
                cached_tokens: 99_840,
                new_tokens: bound - 99_840,
            },
        ] {
            assert_eq!(
                pricing.hold(prompt, 8192),
                token_hold(&tier.rates, prompt, 8192)
            );
            assert_eq!(
                pricing.charge(prompt, 8192, 100_000, 100),
                token_charge(&RATES, prompt, 8192, 100_000, 100)
            );
            assert_eq!(
                pricing.charge(prompt, 8192, 262_144, 100),
                token_charge(&RATES, prompt, 8192, 262_144, 100)
            );
            assert_eq!(
                pricing.charge(prompt, 8192, 262_145, 100),
                token_charge(&tier.rates, prompt, 8192, 262_145, 100)
            );
        }
    }

    #[test]
    fn invalid_tiers_cannot_be_used_for_pricing() {
        let tier = PromptTier {
            prompt_tokens_gte: 100,
            rates: RATES,
        };
        assert!(TokenPricing::new(RATES, &[]).is_some());
        assert!(TokenPricing::new(RATES, &[tier]).is_some());
        assert!(TokenPricing::new(RATES, &[tier, tier]).is_none());
        assert!(TokenPricing::new(RATES, &[tier, tier, tier]).is_none());
        assert!(
            TokenPricing::new(
                RATES,
                &[PromptTier {
                    prompt_tokens_gte: 0,
                    ..tier
                }]
            )
            .is_none()
        );
        assert!(
            TokenPricing::new(
                RATES,
                &[
                    tier,
                    PromptTier {
                        prompt_tokens_gte: 99,
                        ..tier
                    }
                ]
            )
            .is_none()
        );
        for cached_prompt in [None, Some(RATES.prompt + 1)] {
            assert!(
                TokenPricing::new(
                    RATES,
                    &[PromptTier {
                        rates: TokenRates {
                            cached_prompt,
                            ..RATES
                        },
                        ..tier
                    }]
                )
                .is_none()
            );
        }
    }

    #[test]
    fn a_counted_hold_is_the_fee_the_chargeable_prompt_and_the_ceiling() {
        let prompt = Prompt::Counted {
            chargeable_tokens: 1_000,
        };
        assert_eq!(token_hold(&RATES, prompt, 8_192), Some(FEE + 750 + 24_576));
    }

    #[test]
    fn a_declared_hold_prices_the_cached_part_at_the_cached_rate() {
        let prompt = Prompt::Declared {
            cached_tokens: 100_096,
            new_tokens: 1_000,
        };
        // 100,096 × 0.1875 = 18,768; 1,000 × 0.75 = 750; 8,192 × 3 = 24,576.
        assert_eq!(
            token_hold(&RATES, prompt, 8_192),
            Some(FEE + 18_768 + 750 + 24_576)
        );
        assert_eq!(prompt.token_limit(), 101_096);
    }

    #[test]
    fn a_declared_prompt_cannot_be_priced_without_a_cached_rate() {
        let rates = TokenRates {
            cached_prompt: None,
            ..RATES
        };
        let prompt = Prompt::Declared {
            cached_tokens: 256,
            new_tokens: 10,
        };
        assert_eq!(token_hold(&rates, prompt, 1), None);
        assert_eq!(token_charge(&rates, prompt, 1, 266, 1), None);
        // A counted prompt needs none.
        let counted = Prompt::Counted {
            chargeable_tokens: 10,
        };
        assert!(token_hold(&rates, counted, 1).is_some());
    }

    #[test]
    fn a_counted_charge_is_clamped_to_the_contract() {
        let prompt = Prompt::Counted {
            chargeable_tokens: 1_000,
        };
        // Reported under the limit: charged as reported.
        assert_eq!(
            token_charge(&RATES, prompt, 8_192, 400, 100),
            Some(FEE + 300 + 300)
        );
        // Reported over either limit: charged at the limit, which is the hold.
        assert_eq!(
            token_charge(&RATES, prompt, 8_192, 5_000, 99_999),
            token_hold(&RATES, prompt, 8_192)
        );
    }

    #[test]
    fn a_declared_charge_is_the_whole_cached_part_and_the_computed_rest() {
        let prompt = Prompt::Declared {
            cached_tokens: 100_096,
            new_tokens: 1_000,
        };
        // 100,500 reported: 404 computed beyond the declared prefix.
        assert_eq!(
            token_charge(&RATES, prompt, 8_192, 100_500, 0),
            Some(FEE + 18_768 + 303)
        );
        // A report shorter than the declared prefix still pays for the prefix.
        assert_eq!(
            token_charge(&RATES, prompt, 8_192, 50_000, 0),
            Some(FEE + 18_768)
        );
        // A report past the limit is charged at the limit.
        assert_eq!(
            token_charge(&RATES, prompt, 8_192, 900_000, 8_192),
            token_hold(&RATES, prompt, 8_192)
        );
    }

    #[test]
    fn no_charge_exceeds_its_hold() {
        let prompts = [
            Prompt::Counted {
                chargeable_tokens: 0,
            },
            Prompt::Counted {
                chargeable_tokens: 12_345,
            },
            Prompt::Declared {
                cached_tokens: 256,
                new_tokens: 0,
            },
            Prompt::Declared {
                cached_tokens: 999_936,
                new_tokens: 4_321,
            },
        ];
        // Rates that leave a remainder in every term, so each rounds.
        let rates = TokenRates {
            prompt: 750_001,
            cached_prompt: Some(187_499),
            completion: 2_999_999,
        };
        for prompt in prompts {
            for ceiling in [1, 8_192, 65_536] {
                let hold = token_hold(&rates, prompt, ceiling).unwrap();
                for reported_prompt in [0, 1, 255, 256, 12_345, 1_000_000, u64::MAX] {
                    for reported_completion in [0, 1, ceiling, ceiling + 1, u64::MAX] {
                        let charge = token_charge(
                            &rates,
                            prompt,
                            ceiling,
                            reported_prompt,
                            reported_completion,
                        )
                        .unwrap();
                        assert!(charge <= hold, "{prompt:?} {ceiling}");
                        assert!(charge >= FEE);
                    }
                }
            }
        }
    }

    #[test]
    fn extreme_inputs_do_not_overflow() {
        let rates = TokenRates {
            prompt: u64::MAX,
            cached_prompt: Some(u64::MAX),
            completion: u64::MAX,
        };
        let prompt = Prompt::Declared {
            cached_tokens: u64::MAX,
            new_tokens: u64::MAX,
        };
        assert_eq!(prompt.token_limit(), u64::MAX);
        let hold = token_hold(&rates, prompt, u64::MAX).unwrap();
        assert!(hold > 0);
    }

    #[test]
    fn a_counted_bound_is_capped_at_the_context_window() {
        assert_eq!(
            Prompt::counted(1_000, 8_192),
            Prompt::Counted {
                chargeable_tokens: 1_000
            }
        );
        for bound in [8_192, 8_193, u64::MAX] {
            assert_eq!(Prompt::counted(bound, 8_192).token_limit(), 8_192);
        }
    }

    /// Qwen4-35B-A3B as its catalog row prices it: a 1,048,576-token window,
    /// a 65,536-token output ceiling and two prompt tiers. About 900,000 real
    /// tokens of prompt count far past the window by the byte contract; held
    /// at the window, the request holds what one at exactly the window holds,
    /// under one standard credential, and no charge passes it.
    #[test]
    fn an_over_window_byte_bound_holds_what_the_window_holds() {
        const CONTEXT: u64 = 1_048_576;
        const CEILING: u64 = 65_536;
        let tier = |prompt_tokens_gte, prompt, cached, completion| PromptTier {
            prompt_tokens_gte,
            rates: TokenRates {
                prompt,
                cached_prompt: Some(cached),
                completion,
            },
        };
        let base = TokenRates {
            prompt: 60_000,
            cached_prompt: Some(3_000),
            completion: 360_000,
        };
        let pricing = TokenPricing::new(
            base,
            &[
                tier(131_072, 410_000, 20_500, 910_000),
                tier(524_288, 630_000, 31_500, 1_630_000),
            ],
        )
        .unwrap();
        let messages = [serde_json::json!({"role": "user", "content": "hello ".repeat(900_000)})];
        let bound = crate::prompt_charge(&messages, None).chargeable_prompt_tokens();
        assert!(bound > 3 * CONTEXT, "{bound}");
        let prompt = Prompt::counted(bound, CONTEXT);
        let at_window = Prompt::Counted {
            chargeable_tokens: CONTEXT,
        };
        assert_eq!(prompt, at_window);
        let hold = pricing.hold(prompt, CEILING).unwrap();
        assert_eq!(Some(hold), pricing.hold(at_window, CEILING));
        // 1,048,576 × 0.63 = 660,603; 65,536 × 1.63 = 106,824.
        assert_eq!(hold, FEE + 660_603 + 106_824);
        assert!(hold < 1_000_000);
        // Uncapped, the same request would hold more than two credentials.
        let uncapped = Prompt::Counted {
            chargeable_tokens: bound,
        };
        assert!(pricing.hold(uncapped, CEILING).unwrap() > 2_000_000);
        for reported in [0, 131_072, 524_288, 900_000, CONTEXT, CONTEXT + 1, u64::MAX] {
            for completion in [0, CEILING, u64::MAX] {
                let charge = pricing
                    .charge(prompt, CEILING, reported, completion)
                    .unwrap();
                assert!((FEE..=hold).contains(&charge), "{reported} {completion}");
            }
        }
        assert_eq!(
            pricing.charge(prompt, CEILING, u64::MAX, u64::MAX),
            Some(hold)
        );
    }

    #[test]
    fn a_refused_request_is_charged_the_fee_or_all_it_presented() {
        assert_eq!(refused_charge(50_000), FEE);
        assert_eq!(refused_charge(FEE), FEE);
        assert_eq!(refused_charge(7), 7);
        assert_eq!(refused_charge(0), 0);
        assert_eq!(request_hold(10_000), FEE + 10_000);
    }
}
