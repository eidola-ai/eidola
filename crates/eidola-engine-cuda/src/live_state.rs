//! Where a Qwen-family executor's recurrent state stands between steps, and where a row's
//! recurrence starts from (`source`).
//!
//! A slot keeps the seam's base (a state buffer at a block boundary, or the zero state)
//! and the tail of positions since it; under [`StateStrategy::Live`] it also keeps a live
//! image: the state after its last row's host tokens, so the next row folds only the
//! drafts accepted since, not the whole tail. Both strategies give a row the same bits:
//! the recurrence's per-token body is one, whatever position it starts from.

use eidola_engine::executor::Slot;
use eidola_engine::spec::NULL_STATE;

use crate::pools::Pools;

/// How the executor reaches a row's recurrent states at its `context_len`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum StateStrategy {
    /// A live image per slot, at the end of its last row's host tokens: a row folds only
    /// the drafts accepted since. The serving form.
    #[default]
    Live,
    /// Every row loads its base buffer and folds the slot's whole tail, as the reference
    /// executor does. For measurement: the same bits.
    Lagging,
}

impl StateStrategy {
    /// `live` or `lagging`, exactly.
    pub fn parse(s: &str) -> Option<StateStrategy> {
        match s {
            "live" => Some(StateStrategy::Live),
            "lagging" => Some(StateStrategy::Lagging),
            _ => None,
        }
    }
}

/// A slot's state between steps.
#[derive(Clone, Debug, Default)]
pub(crate) struct SlotRec {
    /// `(buffer, base_len)` once a row named it.
    pub base: Option<(u32, u32)>,
    /// Positions of the tail from the base on.
    pub tail_len: u32,
    /// Where the live image stands, when it holds the state after the slot's last row's
    /// host tokens.
    pub live_pos: Option<u32>,
    /// Positions the kept normed states hold, row by row.
    pub hiddens: Vec<u32>,
}

/// Where a run's recurrence starts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Src {
    /// The zero state.
    Zero,
    /// A slot's live image.
    Live(Slot),
    /// A state buffer.
    Buffer(u32),
}

/// The source `slot`'s recurrence starts from for positions up to `upto`, its first state
/// write at `writes_after`: its live image when `strategy` keeps one and it stands at or
/// before `upto` past the base, else its base buffer (the zero state for `NULL_STATE`),
/// and the source's position. Panics on a base buffer that is encrypted or holds another
/// boundary's state.
pub(crate) fn source(
    strategy: StateStrategy,
    pools: &Pools,
    slot: Slot,
    rec: &SlotRec,
    upto: u32,
    writes_after: u32,
) -> (Src, u32) {
    let (base, base_len) = rec.base.expect("a slot with a base");
    if strategy == StateStrategy::Live
        && let Some(lp) = rec.live_pos
        && lp >= base_len
        && lp <= upto
        && lp < writes_after
    {
        return (Src::Live(slot), lp);
    }
    if base == NULL_STATE {
        assert_eq!(
            base_len, 0,
            "the zero state named as the state at {base_len}"
        );
        return (Src::Zero, 0);
    }
    assert!(
        !pools.is_encrypted(pools.state_pool(), base),
        "state buffer {base}: read while encrypted"
    );
    assert_eq!(
        pools.state_tag(base),
        base_len + 1,
        "state buffer {base}: holds another boundary's state"
    );
    (Src::Buffer(base), base_len)
}
