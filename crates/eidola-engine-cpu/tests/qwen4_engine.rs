//! The recurrent executor's engine tests on Qwen4's fixture, and what only Qwen4 has:
//! contexts past the indexer's budget and the n-gram hash's reset token.

mod recurrent_common;

use eidola_engine::sampling::SamplingParams;
use eidola_engine_model::qwen4::Qwen4Model;
use recurrent_common::*;

type Harness = recurrent_common::Harness<Qwen4Model>;

suite!(engine::<Qwen4Model>:
    requests_match_the_oracle_at_every_chunking,
    interleaved_rows_under_any_budget_match_the_oracle,
    a_request_alone_and_beside_others_computes_the_same_bits,
    hits_at_every_snapshot_match_the_oracle,
    preemption_and_resumes_match_the_oracle,
    drafts_accepted_and_rejected_in_every_pattern_match_the_oracle,
    greedy_drafting_equals_plain_decoding,
    sampled_drafting_equals_plain_across_widths_batches_and_splits,
    sampled_drafting_equals_plain_across_cache_hits,
    an_ending_inside_accepted_drafts_saves_the_turns_own_state,
    shedding_under_pressure_ends_as_the_engine_says,
    a_required_prefix_resumes_at_a_snapshot_or_is_refused,
    vision_placeholders_run_as_any_other_token,
    a_model_of_one_layer_kind_is_refused,
    drafting_over_more_than_one_mtp_layer_is_refused,
);

/// Contexts far past the indexer's budget (8 positions, two groups), so every attention
/// layer selects among many groups, its open group rebuilt from the pages, across
/// chunkings that end inside groups and across resumes at snapshots.
#[test]
fn contexts_past_the_selection_budget_match_the_oracle() {
    for chunk in [3, 5, 256] {
        let mut h = Harness::fixture(512, 64, 3, chunked(chunk, true));
        let mut rng = TestRng(chunk as u64 + 500);
        let prompt = rng.tokens(41, VOCAB);
        let out = h.run_one(request(
            1,
            prompt.clone(),
            SamplingParams::greedy(),
            15,
            keyed(1),
        ));
        let mut next = prompt.clone();
        next.extend(&out);
        next.extend(rng.tokens(7, VOCAB));
        h.run_one(request(2, next, params(chunk as u64), 12, keyed(1)));
        assert_eq!(h.cached[&2], (41 + 15 - 1) / 4 * 4);
        let sum = h.check_all(true);
        assert!(sum.states > 0 && sum.chain_rows > 0);
    }
}

/// The n-gram reset token (the fixture's 500) inside prompts and at a block boundary:
/// the hash context crosses it as the model's does, from a resumed row too.
#[test]
fn the_ngram_reset_token_crosses_resumes() {
    let g = SamplingParams::greedy();
    let mut h = Harness::fixture(512, 64, 3, chunked(4, true));
    let mut rng = TestRng(29);
    let mut prompt = rng.tokens(13, VOCAB);
    prompt[3] = 500;
    prompt[7] = 500;
    prompt[11] = 500;
    let out = h.run_one(request(1, prompt.clone(), g, 6, keyed(1)));
    h.run_one(request(2, prompt.clone(), g, 6, keyed(1)));
    assert_eq!(h.outputs[&2], out);
    assert_eq!(h.cached[&2], 12);
    h.check_all(true);
}
