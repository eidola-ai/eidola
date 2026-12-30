//! The recurrent executor's engine tests on Qwen3.8's and Qwen3.5's fixtures.

mod recurrent_common;

on_each_qwen_fixture!(engine:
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
