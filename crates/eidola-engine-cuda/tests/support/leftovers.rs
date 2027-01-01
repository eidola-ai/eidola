//! What requests leave in an executor's memory once they have given everything back, over
//! every allocation it holds: steps handed to the executor directly, and the host device's
//! record of its allocations. The model may keep a recurrent state or none.

use eidola_engine::executor::{
    Executor, Maintenance, RowAux, RowState, SeqEntry, StateRow, StateWrite, StepInput, TableUpdate,
};
use eidola_engine::kv_cipher::KvNonce;
use eidola_engine::sampling::SamplingParams;
use eidola_engine::secret::KvKey;
use eidola_engine::spec::NULL_STATE;
use eidola_engine_cuda::memory::HostCounters;

/// A step of maintenance alone.
pub fn rowless(ex: &impl Executor, maintenance: Vec<Maintenance>) -> StepInput {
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
/// group, sampling nothing, storing the state at its last block boundary into `write` when
/// given.
pub fn prefill(
    ex: &impl Executor,
    slot: u32,
    tokens: &[u32],
    first: u32,
    write: Option<u32>,
) -> StepInput {
    let zero = StateRow {
        base: NULL_STATE,
        base_len: 0,
    };
    let mut step = row(ex, slot, &[], tokens, first, zero);
    let n = step.seqs[0].num_tokens;
    if let Some(buffer) = write {
        let len = n - n % ex.spec().block_size;
        let state = step.aux[0].state.as_mut().expect("the row's state");
        state.writes = vec![StateWrite { len, buffer }];
    }
    step
}

/// `slot`'s next row: `tokens` after the `before` it has run, over blocks `first ..` of
/// every group (those `before` did not reach), its state's base `base`.
fn row(
    ex: &impl Executor,
    slot: u32,
    before: &[u32],
    tokens: &[u32],
    first: u32,
    base: StateRow,
) -> StepInput {
    let len = |t: &[u32]| u32::try_from(t.len()).expect("a few tokens");
    let (c, n) = (len(before), len(tokens));
    let spec = ex.spec();
    let groups = u32::try_from(spec.kv_groups.len()).expect("groups");
    let mapped = c.div_ceil(spec.block_size);
    let mut step = rowless(ex, Vec::new());
    step.bucket = *spec
        .buckets
        .iter()
        .find(|b| b.max_tokens >= n)
        .expect("a bucket that holds the row");
    step.table_updates = (0..groups)
        .flat_map(|group| {
            (mapped..(c + n).div_ceil(spec.block_size)).map(move |index| TableUpdate {
                slot,
                group,
                index,
                block: first + index,
            })
        })
        .collect();
    step.seqs = vec![SeqEntry {
        slot,
        token_start: 0,
        num_tokens: n,
        context_len: c,
        num_drafts: 0,
        sample: false,
        sampling: SamplingParams::greedy(),
    }];
    step.token_ids = tokens.to_vec();
    step.positions = (c..c + n).collect();
    let history = spec.token_history as usize;
    let known = &before[before.len().saturating_sub(history)..];
    step.aux = vec![RowAux {
        history: std::iter::repeat_n(0, history - known.len())
            .chain(known.iter().copied())
            .collect(),
        state: spec.state.as_ref().map(|_| RowState {
            base,
            writes: Vec::new(),
            chunked: false,
        }),
        ..Default::default()
    }];
    step
}

/// Runs `prompt` (six tokens, in blocks of four) in slot 0 and a drafted decode step after
/// it, and demotes its first block of every group to the host tier as ciphertext in a step
/// that prefills `other` in slot 1. A model with a state has it written at 4, saved there
/// again, and demoted with the blocks. Live KV, scratch, the host tier and everything kept
/// of a state all hold data when it returns.
pub fn used<E: Executor>(ex: &mut E, prompt: &[u32], other: &[u32]) {
    let spec = ex.spec().clone();
    let state = spec.state_pool();
    ex.execute(&prefill(ex, 0, prompt, 1, state.map(|_| 2)))
        .expect("the prefill");
    let base = StateRow {
        base: 2,
        base_len: 4,
    };
    let mut decode = row(ex, 0, prompt, &[7], 1, base);
    decode.seqs[0].sample = true;
    decode.seqs[0].num_drafts = spec.max_draft_tokens;
    // The drafts' positions are mapped too.
    let end = decode.seqs[0].context_len + 1 + spec.max_draft_tokens;
    let from = (decode.seqs[0].context_len + 1).div_ceil(spec.block_size);
    for group in 0..u32::try_from(spec.kv_groups.len()).expect("groups") {
        for index in from..end.div_ceil(spec.block_size) {
            decode.table_updates.push(TableUpdate {
                slot: 0,
                group,
                index,
                block: 1 + index,
            });
        }
    }
    ex.execute(&decode).expect("the drafted step");
    let save = Maintenance::SaveState {
        slot: 0,
        len: 4,
        buffer: 1,
    };
    if state.is_some() {
        ex.execute(&rowless(ex, vec![save])).expect("the save");
    }
    let mut step = prefill(ex, 1, other, 11, None);
    step.kv_keys = vec![KvKey::from_bytes([7; 32])];
    let groups = u32::try_from(spec.kv_groups.len()).expect("groups");
    for group in (0..groups).chain(state) {
        step.maintenance.push(Maintenance::Encrypt {
            group,
            block: 1,
            key: 0,
            nonce: KvNonce::from_words([1, 2, group]),
        });
        step.maintenance.push(Maintenance::Demote {
            group,
            block: 1,
            host: 2,
        });
    }
    ex.execute(&step).expect("the demotions");
}

/// Everything the engine issues for what requests held: every slot reset, every block,
/// state buffer and host block zeroed; then the idle step that scrubs the scratch.
pub fn give_back<E: Executor>(ex: &mut E) {
    let spec = ex.spec().clone();
    let pools = spec
        .kv_groups
        .iter()
        .map(|g| (g.num_blocks, g.host_blocks))
        .chain((spec.state.iter()).map(|s| (s.num_buffers, s.host_buffers)));
    let mut all: Vec<Maintenance> = (0..spec.num_state_slots)
        .map(|slot| Maintenance::ResetSlot { slot })
        .collect();
    for (group, (blocks, host)) in (0..).zip(pools) {
        all.extend((1..blocks).map(|block| Maintenance::Zero { group, block }));
        all.extend((1..host).map(|host| Maintenance::ZeroHost { group, host }));
    }
    ex.execute(&rowless(ex, all)).expect("the zeros");
    ex.execute(&rowless(ex, Vec::new())).expect("an idle step");
}

/// A used executor that has been given everything back holds, in every allocation it
/// has, exactly what it held before its first request; and so does one that was scrubbed.
/// The allocations are the device's own record, so a buffer no scrub knows of is found.
pub fn nothing_is_left<E: Executor>(
    make: &dyn Fn() -> (E, std::sync::Arc<HostCounters>),
    scrub_all: &dyn Fn(&mut E),
    prompt: &[u32],
    other: &[u32],
) {
    for (what, clear) in [
        ("the engine's zeros", &give_back::<E> as &dyn Fn(&mut E)),
        ("the scrub", scrub_all),
    ] {
        let (mut ex, counters) = make();
        // SAFETY: the executor computes on this thread only, and no call of it is running.
        let held = || unsafe { counters.held() };
        clear(&mut ex);
        let new = held();
        assert!(!new.is_empty(), "the weights are not zeros");
        used(&mut ex, prompt, other);
        assert_ne!(held().len(), new.len(), "requests hold memory");
        clear(&mut ex);
        let left = held();
        assert_eq!(left.len(), new.len(), "after {what}: allocations not zero");
        for (i, (left, new)) in left.iter().zip(&new).enumerate() {
            let at = left.iter().zip(new).position(|(a, b)| a != b);
            assert!(
                left.len() == new.len() && at.is_none(),
                "after {what}: allocation {i} ({} bytes) differs from a new executor's at {at:?}",
                left.len()
            );
        }
        // And it still runs.
        used(&mut ex, prompt, other);
    }
}
