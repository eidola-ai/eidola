//! The recurrent executor's memory tests on Qwen4's fixture.

mod recurrent_common;

suite!(memory::<eidola_engine_model::qwen4::Qwen4Model>:
    idle_snapshots_are_ciphertext_and_a_hit_after_them_is_exact,
    a_recomputed_snapshot_is_the_same_bytes,
    the_host_tier_round_trips_snapshots,
    maintenance_is_logged_only_when_recording,
    expired_snapshots_are_zeroed,
    a_randomized_workload_keeps_every_invariant,
);
