//! [`WriteQueue`]: the write slots of a store whose surface offers several
//! writes at once.
//!
//! - **One slot per key.** A key names what a write assigns (a row, a setting),
//!   so writes on different keys are independent: neither replaces the other
//!   or its report.
//! - **Writes on one key are chained, never replaced.** Dropping a write's
//!   `Task` cancels only its gpui half: the core call runs on and could reach
//!   the database after its successor, and one not polled yet would never run.
//!   So a write owns and awaits the one before it, and last-wins holds by
//!   sequencing.
//! - **Every write lands, and only the last on its key is
//!   [`Landing::Current`].** A superseded one has nothing to report, since the
//!   reader waits on the newer outcome; it lands because a store with
//!   optimistic edits must know whether it was accepted (that is what a
//!   refused successor restores to).
//! - **The resolving read comes after the last write of the batch**, when
//!   [`WriteQueue::is_empty`]. A read each write took for itself could begin
//!   before a sibling's commit and land after it. So a store drops its read in
//!   flight when a write starts, starts none while one is out, and its landing
//!   issues one when the queue is empty: that read runs later than any that
//!   was dropped or declined, and a write starting during it repeats the rule.
//!
//! What a store keeps beside its queue (refusals, restore points) stays the
//! store's: their keys need not be the queue's.

use std::collections::HashMap;
use std::hash::Hash;

use gpui::{Context, Task};

/// Whether a landing write is still the one its key is waiting for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Landing {
    Current,
    Superseded,
}

pub struct WriteQueue<K> {
    slots: HashMap<K, (u64, Task<()>)>,
    last: u64,
}

impl<K> Default for WriteQueue<K> {
    fn default() -> Self {
        Self {
            slots: HashMap::new(),
            last: 0,
        }
    }
}

impl<K: Clone + Eq + Hash + 'static> WriteQueue<K> {
    /// No write is in flight on any key.
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    pub fn contains(&self, key: &K) -> bool {
        self.slots.contains_key(key)
    }

    /// The keys with a write in flight.
    pub fn keys(&self) -> impl Iterator<Item = &K> {
        self.slots.keys()
    }

    /// Run `write` behind any write in flight on `key`, then `land` its result
    /// on the store. `queue` names this queue inside the store. A current
    /// write's slot is empty by the time it lands, so [`Self::is_empty`] there
    /// says whether it was the batch's last.
    pub fn push<S: 'static, T: 'static>(
        &mut self,
        key: K,
        queue: fn(&mut S) -> &mut Self,
        cx: &mut Context<S>,
        write: impl Future<Output = T> + 'static,
        land: impl FnOnce(&mut S, Landing, T, &mut Context<S>) + 'static,
    ) {
        self.last += 1;
        let number = self.last;
        let previous = self.slots.remove(&key).map(|(_, task)| task);
        let slot = key.clone();
        let task = cx.spawn(async move |store, cx| {
            if let Some(previous) = previous {
                previous.await;
            }
            let result = write.await;
            let _ = store.update(cx, |store, cx| {
                let slots = &mut queue(store).slots;
                let landing = if slots.get(&slot).map(|(n, _)| *n) == Some(number) {
                    slots.remove(&slot);
                    Landing::Current
                } else {
                    Landing::Superseded
                };
                land(store, landing, result, cx);
            });
        });
        self.slots.insert(key, (number, task));
    }
}
