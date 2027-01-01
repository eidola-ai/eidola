//! What a request is charged: its hold, and its cost once it ends.

use eidola_common::items::Request;
use eidola_common::pricing::{self, Prompt, TokenPricing};

use crate::answer::Usage;
use crate::error::ServerError;
use crate::types::Model;

/// The effective completion-token ceiling for a request: the
/// `max_output_tokens` it asks for, falling back to the model's declared one,
/// and to its context length only for a row that
/// declares none.
///
/// A request that reaches pricing never has the field absent when its model
/// declares a ceiling: the handler writes the declared ceiling into a
/// request that named none
/// (`engine_trust::protocol::ValidatedRequest::default_ceiling`),
/// so the node is asked for exactly what was priced. The fallbacks keep this
/// total for any caller.
pub(crate) fn effective_max_completion(request: &Request, model: &Model) -> u64 {
    request
        .max_output_tokens
        .map(u64::from)
        .or(model.max_output_tokens)
        .unwrap_or(model.context_length)
}

/// Refuse a request asking for more completion than the model's declared
/// ceiling.
///
/// **Refused, not clamped.** The client sized its hold on what it sent, and
/// the hold, the server's pre-flight minimum and the settlement cap are all
/// the same function of that request; quietly lowering the field would
/// answer a different request from the one priced and leave the caller
/// unable to tell why its answer stopped short. A refusal after the
/// nullifier is recorded is charged the request fee, as every validation
/// refusal is, and is padded like every other response. With the ceiling
/// written into a request that named none, every accepted request's
/// completion side is the declared ceiling at most, whoever the client is.
pub(crate) fn check_completion_ceiling(
    request: &Request,
    model: &Model,
) -> Result<(), ServerError> {
    match (request.max_output_tokens, model.max_output_tokens) {
        (Some(asked), Some(declared)) if u64::from(asked) > declared => {
            Err(ServerError::BadRequest {
                message: "max_output_tokens exceeds this model's".to_string(),
            })
        }
        _ => Ok(()),
    }
}

/// How a request's prompt to `model` is priced: by its declared cached prefix
/// when it carries one (refused before pricing when its limit is past the
/// model's window, [`check_declared_prompt`]), otherwise by the byte
/// contract's chargeable tokens capped at the model's window
/// (`eidola_common::pricing::Prompt::counted`, the client's function too).
pub(crate) fn priced_prompt(request: &Request, model: &Model) -> Prompt {
    match request.declared() {
        Some(prefix) => Prompt::Declared {
            cached_tokens: u64::from(prefix.cached_tokens),
            new_tokens: u64::from(prefix.new_tokens),
        },
        None => Prompt::counted(request.prompt_tokens(), model.context_length),
    }
}

/// Everything a request's price is a function of, fixed from the request and
/// its model before it is dispatched: the hold, every charge it can settle at,
/// and nothing an engine reports about its cache.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RequestPrice {
    /// A model priced per request: its flat price in credits.
    per_request: Option<u128>,
    rates: Option<TokenPricing>,
    prompt: Prompt,
    max_completion: u64,
}

impl RequestPrice {
    /// The price of `request` to `model`.
    pub(crate) fn of(request: &Request, model: &Model) -> Self {
        let prompt = priced_prompt(request, model);
        Self {
            per_request: model
                .pricing
                .per_request
                .as_ref()
                .map(|p| (p.value as u128).div_ceil(p.scale_factor as u128)),
            rates: model.pricing.token_pricing(),
            prompt,
            max_completion: effective_max_completion(request, model),
        }
    }

    /// The hold: the most the request can cost, which the client presents
    /// exactly (`eidola_common::pricing::TokenPricing::hold` / `request_hold`). `None`
    /// for a declared prompt to a model that sells no cached rate, which
    /// cannot be priced.
    pub(crate) fn hold(&self) -> Option<u128> {
        match self.per_request {
            Some(flat) => Some(pricing::request_hold(flat)),
            None => self.rates?.hold(self.prompt, self.max_completion),
        }
    }

    /// The charge for `prompt_tokens` and `completion_tokens` as reported,
    /// clamped to the request's bounds, with rates selected by the capped
    /// reported prompt count (`eidola_common::pricing::TokenPricing::charge`).
    pub(crate) fn charge(&self, prompt_tokens: u64, completion_tokens: u64) -> Option<u128> {
        match self.per_request {
            Some(flat) => Some(pricing::request_hold(flat)),
            None => self.rates?.charge(
                self.prompt,
                self.max_completion,
                prompt_tokens,
                completion_tokens,
            ),
        }
    }

    /// An admitted stream with no usage count pays the maximum prompt-only
    /// candidate; a flat-priced request pays its flat price and fee.
    fn unreported_prompt_charge(&self) -> Option<u128> {
        match self.per_request {
            Some(flat) => Some(pricing::request_hold(flat)),
            None => self.rates?.hold(self.prompt, 0),
        }
    }

    /// The tokens a declared prompt prices at the cached rate.
    pub(crate) fn declared_cached_tokens(&self) -> Option<u64> {
        match self.prompt {
            Prompt::Declared { cached_tokens, .. } => Some(cached_tokens),
            Prompt::Counted { .. } => None,
        }
    }
}

/// What a request that ended early costs: the fee, the prompt and the output
/// the engine had generated by the last chunk the gateway received from it,
/// priced and clamped like any usage; before any count arrived, the maximum
/// prompt-only hold across reachable tiers, since the engine has begun on
/// the prompt. No unreported output is charged. `hold` stands in for a
/// price that cannot be computed, which validation has already refused.
///
/// **Generated, not delivered.** The count is the engine's running one, which
/// rides on every delta chunk the gateway receives; it covers output still in
/// the gateway's buffers toward a client that has gone, the chunks queued
/// between the relay and the handler included (`read_queued_counts`). A
/// client cannot make output it caused free by leaving: the engine is
/// released at once, and what it produced up to then is charged. What the
/// engine produced after the last chunk the relay handed over (at most the
/// steps in flight before the cancel reaches it) is not counted: the
/// gateway's count is the one it can vouch for.
pub(crate) fn early_cost(usage: Option<&Usage>, price: &RequestPrice, hold: u128) -> u128 {
    match usage {
        Some(u) => price.charge(u64::from(u.input_tokens), u64::from(u.output_tokens)),
        None => price.unreported_prompt_charge(),
    }
    .unwrap_or(hold)
    .min(hold)
}

/// What a completed request costs: its usage priced and clamped to the
/// contract (`eidola_common::pricing::TokenPricing::charge`), or the whole hold when
/// the upstream reported no usage.
///
/// Only the engine's two counts are read ([`Usage`]): what it reports about
/// its prefix cache (`cached_tokens`) is never an input, nor its reasoning
/// breakdown (`reasoning_tokens`, part of `output_tokens` and forwarded to
/// the client as reported). A declared prompt is priced by
/// its declaration.
pub(crate) fn settled_cost(usage: Option<&Usage>, price: &RequestPrice, hold: u128) -> u128 {
    usage
        .and_then(|u| price.charge(u64::from(u.input_tokens), u64::from(u.output_tokens)))
        .unwrap_or(hold)
        .min(hold)
}

/// Refuse a declared cached prefix this model cannot honour: one to a model
/// that sells no cached prompt rate (its price could not be computed), or one
/// whose prompt limit (`cached_tokens + new_tokens`) is past the model's
/// context window (no prompt it covers could be served whole). Fixed messages:
/// the declared numbers are request-derived and never logged.
pub(crate) fn check_declared_prompt(request: &Request, model: &Model) -> Result<(), ServerError> {
    let Some(prefix) = request.declared() else {
        return Ok(());
    };
    if model.pricing.per_request.is_some() || model.pricing.per_cached_prompt_token.is_none() {
        return Err(ServerError::BadRequest {
            message: "this model sells no cached prompt rate, so a request to it may declare no \
                      cached_prefix"
                .to_string(),
        });
    }
    if prefix.prompt_limit() > model.context_length {
        return Err(ServerError::BadRequest {
            message: "cached_prefix declares a prompt longer than this model's context window"
                .to_string(),
        });
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::backend::PRICING_SCALE_FACTOR;
    use crate::handlers::check_hold_equals_worst_case;
    use crate::types::{
        Capability, Modality, ModelCapabilities, ModelPricing, OutputBudgetClass,
        PinnedWeightsCapability, PromptCacheCapability, ScaledPrice,
    };
    use eidola_common::items::CachedPrefixMember;

    /// Compute the worst-case cost in credits for a request — the hold it must
    /// present, exactly ([`RequestPrice::hold`]).
    ///
    /// The client sizes its hold with the identical function of the identical
    /// request (`eidola_common::pricing`), so the client and server go/no-go
    /// decisions agree bit-for-bit.
    pub(crate) fn worst_case_cost(request: &Request, model: &Model) -> Option<u128> {
        RequestPrice::of(request, model).hold()
    }

    pub(crate) fn test_model() -> Model {
        Model {
            id: "test-model".to_string(),
            sha256: "3".repeat(64),
            tags: vec![],
            architecture: "MimoV26Flash".to_string(),
            weights: crate::types::WeightsProvenance {
                repo: "example/fixture".to_string(),
                revision: "4".repeat(40),
                files: vec![],
            },
            lifecycle: crate::types::ModelLifecycle {
                status: crate::types::LifecycleStatus::Current,
                retire_after: None,
            },
            deployments: vec![],
            name: "Test Model".to_string(),
            description: String::new(),
            context_length: 8192,
            max_output_tokens: Some(4096),
            output_budget_class: OutputBudgetClass::Standard,
            capabilities: ModelCapabilities {
                tool_calling: Capability::new(true),
                reasoning: Capability::new(false),
                input_modalities: vec![Modality::Text],
                output_modalities: vec![Modality::Text],
                prompt_cache: PromptCacheCapability::unsupported(),
                pinned_weights: PinnedWeightsCapability {
                    supported: true,
                    sha256: Some("3".repeat(64)),
                    repo: Some("example/test-model".to_string()),
                    revision: Some("4".repeat(40)),
                },
            },
            pricing: ModelPricing {
                prompt_tiers: Vec::new(),
                per_prompt_token: ScaledPrice {
                    value: PRICING_SCALE_FACTOR,
                    scale_factor: PRICING_SCALE_FACTOR,
                },
                per_completion_token: ScaledPrice {
                    value: 2 * PRICING_SCALE_FACTOR,
                    scale_factor: PRICING_SCALE_FACTOR,
                },
                per_cached_prompt_token: None,
                per_request: None,
            },
        }
    }

    /// Parse a request from the exact JSON shape a client sends, so byte
    /// counting exercises the real deserialization path.
    pub(crate) fn request(contents: &[&str], max_output_tokens: u32) -> Request {
        let input: Vec<serde_json::Value> = contents
            .iter()
            .map(|c| serde_json::json!({"type": "message", "role": "user", "content": c}))
            .collect();
        serde_json::from_value(serde_json::json!({
            "model": "test-model",
            "input": input,
            "max_output_tokens": max_output_tokens,
        }))
        .expect("valid request")
    }

    fn usage(input_tokens: u32, output_tokens: u32) -> Usage {
        Usage {
            input_tokens,
            output_tokens,
        }
    }

    fn tiered_model() -> Model {
        let mut model = cached_model();
        model.context_length = 1_048_576;
        model.pricing = serde_json::from_str(include_str!(
            "../../eidola-common/tests/fixtures/prompt-tier-pricing.json"
        ))
        .unwrap();
        model
    }

    #[test]
    fn gateway_and_client_have_identical_candidate_holds() {
        let base = RequestPrice::of(&request(&["hi"], 100), &tiered_model());
        // The app-core fixture test checks these same golden values.
        for (length, counted_hold, declared_hold) in [
            (2000, 3100, 1601),
            (2001, 5802, 2802),
            (4000, 9800, 3802),
            (4001, 17029, 5029),
            (4002, 17033, 5030),
        ] {
            for (prompt, expected) in [
                (
                    Prompt::Counted {
                        chargeable_tokens: length,
                    },
                    counted_hold,
                ),
                (
                    Prompt::Declared {
                        cached_tokens: length - 1,
                        new_tokens: 1,
                    },
                    declared_hold,
                ),
            ] {
                let price = RequestPrice { prompt, ..base };
                assert_eq!(price.hold(), Some(expected));
                assert!(check_hold_equals_worst_case(expected, &price).is_ok());
                for wrong in [expected - 1, expected + 1] {
                    assert!(check_hold_equals_worst_case(wrong, &price).is_err());
                }
            }
        }
    }

    #[test]
    fn a_large_byte_bound_does_not_select_the_settlement_tier() {
        let mut model = tiered_model();
        model.pricing.prompt_tiers.truncate(1);
        model.pricing.prompt_tiers[0].prompt_tokens_gte = 262_145;
        let req = request(&[&"cat ".repeat(100_000)], 8192);
        let bound = priced_prompt(&req, &model).token_limit();
        assert!(bound > 262_145);
        let price = RequestPrice::of(&req, &model);
        assert_eq!(price.hold(), Some(FEE + u128::from(bound) * 2 + 8192 * 8));
        assert_eq!(price.charge(100_000, 100), Some(FEE + 100_000 + 100));
        assert_eq!(price.charge(262_144, 100), Some(FEE + 262_144 + 100));
        assert_eq!(
            price.charge(262_145, 100),
            Some(FEE + 262_145 * 2 + 100 * 8)
        );
    }

    /// A counted prompt whose byte bound passes the model's window is held as
    /// one at exactly the window, the bound the client computes too.
    #[test]
    fn a_counted_bound_past_the_window_is_held_at_the_window() {
        let model = test_model();
        let req = request(&[&"x".repeat(30_000)], 100);
        assert!(req.prompt_tokens() > model.context_length);
        let price = RequestPrice::of(&req, &model);
        assert_eq!(
            price.prompt,
            Prompt::counted(req.prompt_tokens(), model.context_length)
        );
        assert_eq!(price.prompt.token_limit(), 8192);
        let hold = FEE + 8192 + 100 * 2;
        assert_eq!(price.hold(), Some(hold));
        assert!(check_hold_equals_worst_case(hold, &price).is_ok());
        assert_eq!(price.charge(u64::MAX, u64::MAX), Some(hold));
        assert_eq!(price.charge(8000, 100), Some(FEE + 8000 + 100 * 2));
    }

    /// Qwen4-35B-A3B as the compiled catalog serves it: about 900,000 real
    /// tokens of prompt, with its whole output ceiling, hold what a prompt
    /// at exactly its window holds, under one standard credential.
    #[test]
    fn qwen4s_worst_hold_is_under_one_standard_credential() {
        let model = crate::backend::Catalog::new(None)
            .unwrap()
            .resolve("qwen4-35b-a3b")
            .unwrap()
            .model;
        assert_eq!(model.context_length, 1_048_576);
        let ceiling = model.max_output_tokens.unwrap();
        let req = request(
            &[&"hello ".repeat(900_000)],
            u32::try_from(ceiling).unwrap(),
        );
        let bound = req.prompt_tokens();
        assert!(bound > 3 * model.context_length, "{bound}");
        let price = RequestPrice::of(&req, &model);
        let at_window = Prompt::Counted {
            chargeable_tokens: model.context_length,
        };
        assert_eq!(price.prompt, at_window);
        // 1,048,576 × 0.63 = 660,603; 65,536 × 1.63 = 106,824.
        let hold = FEE + 660_603 + 106_824;
        assert_eq!(price.hold(), Some(hold));
        assert!(hold < 1_000_000);
        assert!(check_hold_equals_worst_case(hold, &price).is_ok());
        for reported in [900_000, model.context_length, u64::MAX] {
            assert!(price.charge(reported, ceiling).unwrap() <= hold);
        }
        assert_eq!(price.charge(u64::MAX, u64::MAX), Some(hold));
        // The uncapped bound would hold more than two standard credentials.
        let uncapped = RequestPrice {
            prompt: Prompt::Counted {
                chargeable_tokens: bound,
            },
            ..price
        };
        assert!(uncapped.hold().unwrap() > 2_000_000);
    }

    #[test]
    fn tiered_settlement_uses_reports_and_fallbacks_cover_missing_counts() {
        let mut model = tiered_model();
        // The middle tier is dearer than the last, including for prompt-only
        // settlement. Using only the rates at the bound would miss it.
        model.pricing.prompt_tiers[0].per_prompt_token.value = 20_000_000;
        model.pricing.prompt_tiers[0]
            .per_cached_prompt_token
            .as_mut()
            .unwrap()
            .value = 5_000_000;
        for declared in [false, true] {
            let mut req = request(&[&"x".repeat(6000)], 100);
            if declared {
                req.cached_prefix = Some(CachedPrefixMember(
                    eidola_common::engine_protocol::CachedPrefix {
                        cached_tokens: 3840,
                        new_tokens: 161,
                    },
                ));
            }
            let prompt = priced_prompt(&req, &model);
            let price = RequestPrice::of(&req, &model);
            let prompt_max = if declared {
                3840 * 5 + 161 * 20
            } else {
                u128::from(prompt.token_limit()) * 20
            };
            let hold = FEE + prompt_max + 800;
            assert_eq!(price.hold(), Some(hold));
            assert_eq!(early_cost(None, &price, hold), FEE + prompt_max);
            assert_eq!(settled_cost(None, &price, hold), hold);
            assert_eq!(pricing::refused_charge(hold), FEE);
            for reported in [1000, 2000, 2001, 4000, 4001, u32::MAX] {
                let capped = u64::from(reported).min(prompt.token_limit());
                let (p, c, o) = if capped >= 4001 {
                    (4_000_000, 1_000_000, 250_000)
                } else if capped >= 2001 {
                    (20_000_000, 5_000_000, 8_000_000)
                } else {
                    (1_000_000, 250_000, 1_000_000)
                };
                let rates = eidola_common::pricing::TokenRates {
                    prompt: p,
                    cached_prompt: Some(c),
                    completion: o,
                };
                for completion in [0, 3, 100, u32::MAX] {
                    let usage = usage(reported, completion);
                    let expected =
                        pricing::token_charge(&rates, prompt, 100, capped, u64::from(completion))
                            .unwrap();
                    assert_eq!(settled_cost(Some(&usage), &price, hold), expected);
                    assert_eq!(early_cost(Some(&usage), &price, hold), expected);
                    assert!((FEE..=hold).contains(&expected));
                    assert_eq!(early_cost(Some(&usage), &price, FEE), FEE);
                }
            }
            assert_eq!(early_cost(None, &price, FEE), FEE);
            let invalid = RequestPrice {
                rates: None,
                ..price
            };
            assert_eq!(early_cost(None, &invalid, hold), hold);
            assert_eq!(settled_cost(None, &invalid, hold), hold);
        }
    }

    /// The request fee, as the pricing contract charges it.
    pub(crate) const FEE: u128 = pricing::REQUEST_FEE_CREDITS as u128;

    /// What `usage` settles `req` to model `model` at.
    pub(crate) fn charge(usage: &Usage, req: &Request, model: &Model) -> u128 {
        settled_cost(Some(usage), &RequestPrice::of(req, model), u128::MAX)
    }

    /// [`test_model`] selling a cached prompt token at a quarter credit.
    pub(crate) fn cached_model() -> Model {
        let mut model = test_model();
        model.pricing.per_cached_prompt_token = Some(ScaledPrice {
            value: PRICING_SCALE_FACTOR / 4,
            scale_factor: PRICING_SCALE_FACTOR,
        });
        model
    }

    /// `request(contents, max_output_tokens)` declaring a cached prefix.
    pub(crate) fn declared(
        contents: &[&str],
        max_output_tokens: u32,
        cached_tokens: u32,
        new_tokens: u32,
    ) -> Request {
        let mut req = request(contents, max_output_tokens);
        req.cached_prefix = Some(CachedPrefixMember(
            eidola_common::engine_protocol::CachedPrefix {
                cached_tokens,
                new_tokens,
            },
        ));
        req
    }

    #[test]
    fn worst_case_cost_uses_the_shared_contract() {
        // One 12-byte message, max 100 completion tokens.
        // chargeable prompt = ceil(12*2/3) + 8*1 + 32 = 8 + 8 + 32 = 48.
        // wc = fee + 48 * 1 credit + 100 * 2 credits = 1,248.
        let req = request(&["hello world!"], 100);
        assert_eq!(req.prompt_tokens(), 48);
        assert_eq!(worst_case_cost(&req, &test_model()), Some(1_248));
        // The cached rate prices nothing for a request that declares nothing.
        assert_eq!(worst_case_cost(&req, &cached_model()), Some(1_248));
    }

    /// **A declared prompt is held and charged by its declaration**, its
    /// cached part at the cached rate and the rest at the prompt rate, against
    /// hand-computed numbers: never by the byte contract, and never by what
    /// the engine reports about its cache.
    #[test]
    fn a_declared_prompt_is_held_and_charged_by_its_declaration() {
        // 1,024 cached at 0.25 = 256; 300 new at 1 = 300; 100 completion at
        // 2 = 200.
        let req = declared(&["hello world!"], 100, 1_024, 300);
        let model = cached_model();
        let price = RequestPrice::of(&req, &model);
        assert_eq!(price.hold(), Some(FEE + 256 + 300 + 200));
        // 1,100 reported: 76 computed past the declared prefix.
        assert_eq!(charge(&usage(1_100, 40), &req, &model), FEE + 256 + 76 + 80);
        // Shorter than the prefix: the prefix is still charged whole.
        assert_eq!(charge(&usage(10, 0), &req, &model), FEE + 256);
        // Past the budget: the budget.
        assert_eq!(
            charge(&usage(9_999, 9_999), &req, &model),
            FEE + 256 + 300 + 200
        );
        // Before any count, an early ending is the fee and the whole prompt
        // the declaration covers.
        assert_eq!(early_cost(None, &price, u128::MAX), FEE + 256 + 300);
        assert_eq!(price.declared_cached_tokens(), Some(1_024));
        assert_eq!(
            RequestPrice::of(&request(&["hi"], 1), &model).declared_cached_tokens(),
            None
        );
    }

    /// A declared prompt to a model that sells no cached rate cannot be
    /// priced and is refused, as is one whose prompt limit is past the
    /// model's context window; both are validation refusals, after the
    /// nullifier, so they are charged the fee.
    #[test]
    fn a_declaration_a_model_cannot_price_or_hold_is_refused() {
        let req = declared(&["hi"], 100, 256, 10);
        let uncached = test_model();
        assert_eq!(worst_case_cost(&req, &uncached), None);
        let refused = check_declared_prompt(&req, &uncached).unwrap_err();
        assert_eq!(refused.status_code(), axum::http::StatusCode::BAD_REQUEST);
        assert!(!refused.to_string().contains("256"), "{refused}");
        assert!(matches!(
            check_hold_equals_worst_case(5_000, &RequestPrice::of(&req, &uncached)),
            Err(ServerError::BadRequest { .. })
        ));

        let mut per_request = cached_model();
        per_request.pricing.per_request = Some(ScaledPrice {
            value: 5 * PRICING_SCALE_FACTOR,
            scale_factor: PRICING_SCALE_FACTOR,
        });
        assert!(check_declared_prompt(&req, &per_request).is_err());

        let cached = cached_model(); // a context window of 8,192
        assert!(check_declared_prompt(&req, &cached).is_ok());
        assert!(check_declared_prompt(&declared(&["hi"], 1, 8_000, 192), &cached).is_ok());
        let past = check_declared_prompt(&declared(&["hi"], 1, 8_000, 193), &cached).unwrap_err();
        assert!(!past.to_string().contains("8000"), "{past}");
        assert!(!past.to_string().contains("8193"), "{past}");
        assert!(check_declared_prompt(&request(&["hi"], 1), &uncached).is_ok());
    }

    /// **A stream that ends early is charged for what was generated**: the
    /// fee and the engine's last running count, priced and clamped by the
    /// contract; before any count, the fee and the prompt at the contract's
    /// cap. Never nothing (a client could otherwise generate freely and
    /// leave), never the whole hold for what was not produced.
    #[test]
    fn an_early_ending_is_charged_for_what_was_generated() {
        let req = request(&["hello world!"], 100);
        let model = test_model();
        let chargeable = req.prompt_tokens();
        let price = RequestPrice::of(&req, &model);
        let hold = price.hold().unwrap();
        // The test model charges one credit a prompt token, two a completion
        // token.
        let prompt = u32::try_from(chargeable).unwrap();
        assert_eq!(
            early_cost(Some(&usage(prompt, 7)), &price, hold),
            FEE + u128::from(prompt) + 14
        );
        assert_eq!(
            early_cost(None, &price, hold),
            FEE + u128::from(prompt),
            "nothing reported yet: the fee and the prompt, which the engine has begun on"
        );
        // Clamped like any usage, so never past the hold.
        assert_eq!(
            early_cost(Some(&usage(prompt + 1000, 1_000_000)), &price, hold),
            hold
        );
        assert!(early_cost(Some(&usage(prompt, 1)), &price, hold) < hold);
    }

    #[test]
    fn token_dense_usage_is_clamped_to_the_contract() {
        // Same request as above: chargeable prompt = 48, max completion 100.
        let req = request(&["hello world!"], 100);
        let model = test_model();

        // Upstream reports 1000 actual prompt tokens (> chargeable): the
        // prompt component is charged at the clamp, not the actual count.
        let usage = usage(1000, 50);
        let cost = charge(&usage, &req, &model);
        assert_eq!(
            cost,
            FEE + 48 + 50 * 2,
            "prompt clamped to 48, completion real"
        );

        // And the refund reflects the clamped charge.
        let wc = worst_case_cost(&req, &model).unwrap();
        assert_eq!(wc - cost, 248 - 148);
    }

    #[test]
    fn completion_usage_is_clamped_defensively() {
        // The model already stops at max_output_tokens; a usage report
        // claiming more is clamped anyway.
        let req = request(&["hello world!"], 100);
        let model = test_model();
        let usage = usage(10, 500);
        assert_eq!(charge(&usage, &req, &model), FEE + 10 + 100 * 2);
    }

    #[test]
    fn per_request_pricing_ignores_token_clamps() {
        let mut model = test_model();
        model.pricing.per_request = Some(ScaledPrice {
            value: 5 * PRICING_SCALE_FACTOR,
            scale_factor: PRICING_SCALE_FACTOR,
        });
        let req = request(&["hi"], 100);
        assert_eq!(worst_case_cost(&req, &model), Some(FEE + 5));
        let usage = usage(1_000_000, 1_000_000);
        assert_eq!(charge(&usage, &req, &model), FEE + 5);
        assert_eq!(
            early_cost(None, &RequestPrice::of(&req, &model), u128::MAX),
            FEE + 5
        );
    }

    /// **No completion past the declared ceiling, and an absent field is the
    /// declared ceiling.** A request asking for more than the model's
    /// `max_output_tokens` is refused rather than clamped — its hold was sized
    /// on what it sent — and one naming none is priced at the declared
    /// ceiling, never at the context window.
    #[test]
    fn the_completion_side_is_held_to_the_declared_ceiling() {
        let model = test_model(); // declares 4096, context 8192
        assert!(check_completion_ceiling(&request(&["hi"], 4_096), &model).is_ok());
        assert!(check_completion_ceiling(&request(&["hi"], 1), &model).is_ok());
        let refused = check_completion_ceiling(&request(&["hi"], 4_097), &model).unwrap_err();
        assert_eq!(refused.status_code(), axum::http::StatusCode::BAD_REQUEST);

        let absent: Request = serde_json::from_value(serde_json::json!({
            "model": "test-model",
            "input": [{"type": "message", "role": "user", "content": "hi"}],
        }))
        .unwrap();
        assert!(check_completion_ceiling(&absent, &model).is_ok());
        assert_eq!(effective_max_completion(&absent, &model), 4_096);
        assert_eq!(
            worst_case_cost(&absent, &model),
            worst_case_cost(&request(&["hi"], 4_096), &model),
            "an absent field is priced as the declared ceiling"
        );

        // A row declaring nothing keeps the window as its last resort.
        let mut undeclared = test_model();
        undeclared.max_output_tokens = None;
        assert!(check_completion_ceiling(&request(&["hi"], 8_000), &undeclared).is_ok());
        assert_eq!(effective_max_completion(&absent, &undeclared), 8_192);
    }

    /// **A request's charge never depends on whether its prompt was served
    /// from an engine's prefix cache, nor on how much of its output was
    /// reasoning.** Answers alike but for the `cached_tokens` and
    /// `reasoning_tokens` their engine reports (none, and nearly all) are
    /// counted, and settle, to one charge, for a token-priced model (with and
    /// without a cached rate) and a per-request-priced one, with and without
    /// the contract's clamp biting, and for a counted prompt and a declared
    /// one. A discount for a cache hit would make the charge, which the refund
    /// reveals, say whether this prompt's prefix was seen before; a declared
    /// prompt is priced by its declaration alone.
    #[test]
    fn the_settled_charge_ignores_cache_hits_and_reasoning() {
        let counted = |cached: u32, reasoning: u32| -> Usage {
            let mut reading = crate::answer::Reading::default();
            for event in [
                serde_json::json!({"type": "response.created", "id": "r", "model": "m",
                    "input_tokens": 900, "cached_tokens": cached}),
                serde_json::json!({"type": "response.done", "status": "completed",
                    "usage": {"input_tokens": 900, "cached_tokens": cached,
                              "output_tokens": 250, "reasoning_tokens": reasoning}}),
            ] {
                if let Some(count) = reading.read(&event.to_string()).unwrap().count
                    && reading.done().is_ok()
                {
                    return count;
                }
            }
            panic!("the answer ends");
        };
        let cold = counted(0, 0);
        let warm = counted(896, 250);

        let token_priced = test_model();
        let cached = cached_model();
        let mut per_request = test_model();
        per_request.pricing.per_request = Some(ScaledPrice {
            value: 7 * PRICING_SCALE_FACTOR,
            scale_factor: PRICING_SCALE_FACTOR,
        });
        let price = |model: &Model, prompt: Prompt| RequestPrice {
            prompt,
            max_completion: 4_096,
            ..RequestPrice::of(&request(&["hi"], 1), model)
        };
        for model in [&token_priced, &cached, &per_request] {
            // Chargeable prompt above the reported count (the usual case) and
            // below it (the clamp charging the contract's figure); a declared
            // prompt whose cached part is below the report and above it.
            let mut prompts = vec![
                Prompt::Counted {
                    chargeable_tokens: 2_000,
                },
                Prompt::Counted {
                    chargeable_tokens: 500,
                },
            ];
            if model.pricing.per_cached_prompt_token.is_some() {
                prompts.push(Prompt::Declared {
                    cached_tokens: 768,
                    new_tokens: 500,
                });
                prompts.push(Prompt::Declared {
                    cached_tokens: 1_024,
                    new_tokens: 0,
                });
            }
            for prompt in prompts {
                let price = price(model, prompt);
                let settle = |usage: &Usage| settled_cost(Some(usage), &price, 99_999);
                assert_eq!(settle(&cold), settle(&warm), "{} with {prompt:?}", model.id);
            }
        }
        // And the figure is the full price of every prompt token reported,
        let counted = Prompt::Counted {
            chargeable_tokens: 2_000,
        };
        assert_eq!(
            settled_cost(Some(&warm), &price(&token_priced, counted), 99_999),
            FEE + 900 + 2 * 250
        );
        // or, declared, its declaration's: 768 at 0.25, 132 at 1.
        let declared = Prompt::Declared {
            cached_tokens: 768,
            new_tokens: 500,
        };
        assert_eq!(
            settled_cost(Some(&cold), &price(&cached, declared), 99_999),
            FEE + 192 + 132 + 2 * 250
        );
    }
}
