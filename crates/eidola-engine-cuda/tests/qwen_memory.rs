//! What the Qwen3.8 CUDA executor leaves in memory, on host memory with the kernels' own
//! bodies compiled for the host: steps handed to the executor directly, and the host
//! device's counters of what its allocations held when they were freed. Skipped, saying
//! why, without a C++ compiler.

mod qwen_common;

use std::panic::{AssertUnwindSafe, catch_unwind};

use eidola_engine::executor::{
    Executor, Maintenance, RowAux, RowState, SeqEntry, StateRow, StateWrite, StepInput, TableUpdate,
};
use eidola_engine::kv_cipher::KvNonce;
use eidola_engine::sampling::SamplingParams;
use eidola_engine::secret::KvKey;
use eidola_engine::spec::NULL_STATE;
use eidola_engine_cuda::qwen::host::HostDevice;
use eidola_engine_cuda::qwen::{CudaGraphs, QwenCudaExecutor};
use qwen_common::pair::{Geometry, TestRng, VOCAB, cuda_config, fixture};

type Ex = QwenCudaExecutor<HostDevice>;

/// An executor of `k` drafts, with a host tier of `host` blocks and buffers.
fn executor(dev: HostDevice, k: u32, host: u32) -> Ex {
    let g = Geometry {
        host,
        host_buffers: host,
        graphs: CudaGraphs::Off,
        ..Geometry::plain(k)
    };
    QwenCudaExecutor::new(dev, &fixture(), cuda_config(&g)).expect("the executor")
}

/// A step of maintenance alone.
fn rowless(ex: &Ex, maintenance: Vec<Maintenance>) -> StepInput {
    StepInput {
        bucket: ex.spec().buckets[0],
        maintenance,
        kv_keys: Vec::new(),
        table_updates: Vec::new(),
        seqs: Vec::new(),
        token_ids: Vec::new(),
        positions: Vec::new(),
        return_logits: false,
        aux: Vec::new(),
    }
}

/// A fresh slot's prefill of `tokens` from position 0 over blocks `first ..` of every
/// group, sampling nothing, storing the state at its end into `write` when given.
fn prefill(ex: &Ex, slot: u32, tokens: &[u32], first: u32, write: Option<u32>) -> StepInput {
    let n = u32::try_from(tokens.len()).expect("a few tokens");
    let spec = ex.spec();
    let groups = u32::try_from(spec.kv_groups.len()).expect("groups");
    let table_updates = (0..groups)
        .flat_map(|group| {
            (0..n.div_ceil(spec.block_size)).map(move |index| TableUpdate {
                slot,
                group,
                index,
                block: first + index,
            })
        })
        .collect();
    let mut step = rowless(ex, Vec::new());
    step.bucket = *spec
        .buckets
        .iter()
        .find(|b| b.max_tokens >= n)
        .expect("a bucket that holds the row");
    step.table_updates = table_updates;
    step.seqs = vec![SeqEntry {
        slot,
        token_start: 0,
        num_tokens: n,
        context_len: 0,
        num_drafts: 0,
        sample: false,
        sampling: SamplingParams::greedy(),
    }];
    step.token_ids = tokens.to_vec();
    step.positions = (0..n).collect();
    step.aux = vec![RowAux {
        state: Some(RowState {
            base: StateRow {
                base: NULL_STATE,
                base_len: 0,
            },
            writes: (write.iter())
                .map(|&buffer| StateWrite { len: n, buffer })
                .collect(),
            chunked: false,
        }),
        ..Default::default()
    }];
    step
}

/// A host block outside the tier (the null block among them) is refused before any
/// address is formed from it, for the KV groups and the state pool alike; so is any host
/// block of an executor without a host tier.
#[test]
fn host_blocks_outside_the_tier_are_refused() {
    let Some(lib) = qwen_common::library() else {
        return;
    };
    let refused = |host_blocks: u32, group_of: &dyn Fn(&Ex) -> u32, host: u32| {
        let mut ex = executor(qwen_common::host_device(lib.clone()), 0, host_blocks);
        let group = group_of(&ex);
        let step = rowless(&ex, vec![Maintenance::ZeroHost { group, host }]);
        let panic = catch_unwind(AssertUnwindSafe(|| ex.execute(&step)))
            .expect_err("a host block outside the tier is a panic");
        let text = panic
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| panic.downcast_ref::<&str>().map(|s| (*s).to_string()))
            .unwrap_or_default();
        assert!(
            text.contains("host tier"),
            "host block {host} of {host_blocks}: {text}"
        );
    };
    for host in [0, 4, 5, u32::MAX] {
        refused(4, &|_| 0, host);
        refused(4, &Ex::state_pool_index, host);
    }
    refused(0, &|_| 0, 1);
    refused(0, &Ex::state_pool_index, 1);
}

/// A run of host zeros waits for the device's queue once: nothing is queued between
/// them, so the copies listed before the first have completed for all of them. A host
/// zero after other work waits again.
#[test]
fn consecutive_host_zeros_wait_for_the_queue_once() {
    let Some(lib) = qwen_common::library() else {
        return;
    };
    let dev = qwen_common::host_device(lib);
    let counters = dev.counters();
    let mut ex = executor(dev, 0, 4);
    let state = ex.state_pool_index();
    let zero = |group, host| Maintenance::ZeroHost { group, host };
    let before = counters.synchronizes();
    let step = rowless(
        &ex,
        vec![zero(0, 1), zero(0, 2), zero(state, 1), zero(0, 3)],
    );
    ex.execute(&step).expect("the step");
    assert_eq!(counters.synchronizes() - before, 1);
    let before = counters.synchronizes();
    let step = rowless(
        &ex,
        vec![
            zero(0, 1),
            Maintenance::Zero { group: 0, block: 1 },
            zero(0, 2),
            zero(state, 2),
        ],
    );
    ex.execute(&step).expect("the step");
    assert_eq!(counters.synchronizes() - before, 2);
    for host in 1..4 {
        assert!(ex.host_block_is_zero(0, host) && ex.host_block_is_zero(state, host));
    }
}

/// A state saved by a step without rows runs the recurrence's fold through the scratch
/// like a step with rows, and that step scrubs it: no scratch buffer holds anything once
/// it returns, whether or not an idle scrub had already run since the last rows.
#[test]
fn a_state_saved_without_rows_leaves_no_scratch() {
    let Some(lib) = qwen_common::library() else {
        return;
    };
    let mut ex = executor(qwen_common::host_device(lib), 3, 0);
    // Six positions in a tail of six: the state at 4 is a fold of four of them.
    let tokens = TestRng(11).tokens(6, VOCAB);
    ex.execute(&prefill(&ex, 0, &tokens, 1, None))
        .expect("the prefill");
    assert!(!ex.scratch_is_zero());
    ex.execute(&rowless(&ex, Vec::new())).expect("an idle step");
    assert_eq!(ex.idle_scrubs(), 1);
    assert!(ex.scratch_is_zero());
    let save = Maintenance::SaveState {
        slot: 0,
        len: 4,
        buffer: 1,
    };
    ex.execute(&rowless(&ex, vec![save])).expect("the save");
    assert!(
        ex.state_image(1).iter().any(|w| *w != 0),
        "the state stored"
    );
    assert_eq!(ex.idle_scrubs(), 2);
    assert!(ex.scratch_is_zero());
    ex.execute(&rowless(&ex, Vec::new())).expect("an idle step");
    assert_eq!(ex.idle_scrubs(), 2);
}

/// The eager step table grows with the largest step, and the table it grows out of is
/// zeroed before it is freed: no allocation is freed holding a step's words while the
/// executor runs.
#[test]
fn a_grown_step_table_is_freed_zeroed() {
    let Some(lib) = qwen_common::library() else {
        return;
    };
    let dev = qwen_common::host_device(lib);
    let counters = dev.counters();
    let mut ex = executor(dev, 0, 0);
    let mut rng = TestRng(12);
    ex.execute(&prefill(&ex, 0, &rng.tokens(1, VOCAB), 1, None))
        .expect("a small step");
    assert_eq!(counters.dirty_frees(), 0);
    // A larger step, whose table does not fit the first one's.
    ex.execute(&prefill(&ex, 1, &rng.tokens(16, VOCAB), 2, Some(1)))
        .expect("a larger step");
    ex.execute(&prefill(&ex, 2, &rng.tokens(64, VOCAB), 6, Some(2)))
        .expect("a larger step still");
    assert_eq!(counters.dirty_frees(), 0);
}

/// Slot 0 prefilled and its state at 4 saved, then that state and one of its blocks
/// demoted to the host tier as ciphertext in a step that prefills slot 1: live KV, state
/// buffers, tails, kept states, scratch and both host tiers all hold data.
fn used(ex: &mut Ex) {
    let mut rng = TestRng(13);
    let state = ex.state_pool_index();
    ex.execute(&prefill(ex, 0, &rng.tokens(6, VOCAB), 1, None))
        .expect("the prefill");
    let save = Maintenance::SaveState {
        slot: 0,
        len: 4,
        buffer: 1,
    };
    ex.execute(&rowless(ex, vec![save])).expect("the save");
    let nonce = KvNonce::from_words([1, 2, 3]);
    let mut step = prefill(ex, 1, &rng.tokens(5, VOCAB), 3, None);
    step.kv_keys = vec![KvKey::from_bytes([7; 32])];
    for (group, block) in [(0, 1), (state, 1)] {
        step.maintenance.push(Maintenance::Encrypt {
            group,
            block,
            key: 0,
            nonce,
        });
        step.maintenance.push(Maintenance::Demote {
            group,
            block,
            host: 2,
        });
    }
    ex.execute(&step).expect("the demotions");
    assert!(ex.host_block_is_encrypted(0, 2) && ex.host_block_is_encrypted(state, 2));
    assert!(!ex.scratch_is_zero() && !ex.block_is_zero(0, 3));
}

/// `scrub_all` leaves every block, state buffer, slot, scratch buffer and host block
/// zero and the executor as a new one, which then runs a step.
#[test]
fn the_scrub_leaves_a_new_executor() {
    let Some(lib) = qwen_common::library() else {
        return;
    };
    let mut ex = executor(qwen_common::host_device(lib), 3, 4);
    used(&mut ex);
    ex.scrub_all().expect("the scrub");
    let spec = ex.spec().clone();
    let state = spec.state.as_ref().expect("state");
    assert!(ex.scratch_is_zero());
    for (g, group) in (0..).zip(&spec.kv_groups) {
        assert!((1..group.num_blocks).all(|b| ex.block_is_zero(g, b)));
        assert!((1..group.host_blocks).all(|h| ex.host_block_is_zero(g, h)));
    }
    let pool = ex.state_pool_index();
    assert!((1..state.num_buffers).all(|b| ex.block_is_zero(pool, b)));
    assert!((1..state.host_buffers).all(|h| ex.host_block_is_zero(pool, h)));
    assert!((0..spec.num_state_slots).all(|s| ex.slot_state_is_zero(s)));
    used(&mut ex);
}

/// Dropping the executor frees no allocation holding request data: a used executor
/// leaves exactly the allocations a new one does holding anything but zeros (the
/// weights and the scratch's constants).
#[test]
fn dropping_the_executor_frees_only_constants_unzeroed() {
    let Some(lib) = qwen_common::library() else {
        return;
    };
    let dirty = |run: &dyn Fn(&mut Ex)| {
        let dev = qwen_common::host_device(lib.clone());
        let counters = dev.counters();
        let mut ex = executor(dev, 3, 4);
        run(&mut ex);
        assert_eq!(counters.dirty_frees(), 0, "freed while it runs");
        drop(ex);
        counters.dirty_frees()
    };
    let constants = dirty(&|_| {});
    assert!(constants > 0, "the weights are not zeros");
    assert_eq!(dirty(&used), constants);
}

/// On a failed device the scrub still zeroes the host tier, whose memory nothing else
/// zeroes before it is freed, and reports the device's error. The device's own memory is
/// left as it was, which is what shows the device calls failed.
#[test]
fn a_failed_device_still_has_its_host_tier_zeroed() {
    let Some(lib) = qwen_common::library() else {
        return;
    };
    let dev = qwen_common::host_device(lib);
    let counters = dev.counters();
    let mut ex = executor(dev, 3, 4);
    used(&mut ex);
    counters.set_failed(true);
    assert!(ex.scrub_all().is_err(), "the device's error is reported");
    counters.set_failed(false);
    assert!(
        !ex.block_is_zero(0, 3),
        "the device's memory was not reached"
    );
    let spec = ex.spec().clone();
    let state = spec.state.as_ref().expect("state");
    for (g, group) in (0..).zip(&spec.kv_groups) {
        assert!(
            (1..group.host_blocks).all(|h| ex.host_block_is_zero(g, h)),
            "group {g}: the host tier is zero"
        );
    }
    let pool = ex.state_pool_index();
    assert!(
        (1..state.host_buffers).all(|h| ex.host_block_is_zero(pool, h)),
        "the state's host tier is zero"
    );
}
