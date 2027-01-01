//! An executor driven by steps made here, a slot a sequence and no scheduler: the tokens
//! of each row are given, whatever the logits before them say.

use eidola_engine::executor::{
    Executor, Maintenance, RowAux, SeqEntry, StepInput, StepOutput, TableUpdate,
};
use eidola_engine::sampling::SamplingParams;

/// A row of a step: `tokens` from position `from` of a slot's sequence, and how the next
/// one is chosen, if it is, after how many drafts.
#[derive(Clone)]
pub struct Row<'a> {
    pub slot: u32,
    pub from: u32,
    pub tokens: &'a [u32],
    pub choose: Option<(SamplingParams, u32)>,
}

impl<'a> Row<'a> {
    /// Tokens whose logits nobody reads.
    pub fn prefill(slot: u32, from: u32, tokens: &'a [u32]) -> Row<'a> {
        Row {
            slot,
            from,
            tokens,
            choose: None,
        }
    }

    /// Tokens after which one is chosen greedily, after `drafts` drafts.
    pub fn greedy(slot: u32, from: u32, tokens: &'a [u32], drafts: u32) -> Row<'a> {
        Row {
            choose: Some((SamplingParams::greedy(), drafts)),
            ..Row::prefill(slot, from, tokens)
        }
    }
}

fn n32(x: usize) -> u32 {
    u32::try_from(x).expect("a small count")
}

/// Sequences in slots, each over blocks of its own.
#[derive(Default)]
pub struct Walk {
    /// Blocks each slot has mapped, and the next block no slot has.
    mapped: Vec<u32>,
    next: u32,
}

impl Walk {
    pub fn step(
        &mut self,
        ex: &mut impl Executor,
        rows: &[Row],
        return_logits: bool,
    ) -> Result<StepOutput, String> {
        let spec = ex.spec();
        let groups = n32(spec.kv_groups.len());
        let mut s = StepInput {
            bucket: spec.buckets[0],
            maintenance: Vec::new(),
            kv_keys: Vec::new(),
            table_updates: Vec::new(),
            seqs: Vec::new(),
            token_ids: Vec::new(),
            positions: Vec::new(),
            return_logits,
            aux: vec![RowAux::default(); rows.len()],
        };
        for r in rows {
            let n = n32(r.tokens.len());
            let (params, drafts) = r.choose.unwrap_or((SamplingParams::greedy(), 0));
            let slot = r.slot as usize;
            self.mapped.resize(self.mapped.len().max(slot + 1), 0);
            let until = (r.from + n + drafts).div_ceil(spec.block_size);
            for index in self.mapped[slot]..until {
                self.next += 1;
                let of = |group| TableUpdate {
                    slot: r.slot,
                    group,
                    index,
                    block: self.next,
                };
                s.table_updates.extend((0..groups).map(of));
            }
            self.mapped[slot] = self.mapped[slot].max(until);
            s.seqs.push(SeqEntry {
                slot: r.slot,
                token_start: n32(s.token_ids.len()),
                num_tokens: n,
                context_len: r.from,
                num_drafts: drafts,
                sample: r.choose.is_some(),
                sampling: params,
            });
            s.token_ids.extend(r.tokens);
            s.positions.extend(r.from..r.from + n);
        }
        let fits = |b: &&eidola_engine::spec::Bucket| {
            b.max_seqs as usize >= rows.len() && b.max_tokens >= s.query_tokens()
        };
        s.bucket = *(spec.buckets.iter())
            .find(fits)
            .ok_or("a step past every bucket")?;
        ex.execute(&s).map_err(|e| e.to_string())
    }

    /// `tokens` from position `from`, in chunks of at most `chunk`, nothing chosen.
    pub fn prefill(
        &mut self,
        ex: &mut impl Executor,
        slot: u32,
        from: u32,
        tokens: &[u32],
        chunk: u32,
    ) -> Result<(), String> {
        let mut at = from;
        for part in tokens.chunks(chunk as usize) {
            self.step(ex, &[Row::prefill(slot, at, part)], false)?;
            at += n32(part.len());
        }
        Ok(())
    }

    /// Gives every slot and block back, zeroed.
    pub fn end(self, ex: &mut impl Executor) -> Result<(), String> {
        let spec = ex.spec();
        let groups = n32(spec.kv_groups.len());
        let mut maintenance: Vec<Maintenance> = (0..n32(self.mapped.len()))
            .map(|slot| Maintenance::ResetSlot { slot })
            .collect();
        for group in 0..groups {
            maintenance.extend((1..=self.next).map(|block| Maintenance::Zero { group, block }));
        }
        let step = StepInput {
            bucket: spec.buckets[0],
            maintenance,
            kv_keys: Vec::new(),
            table_updates: Vec::new(),
            seqs: Vec::new(),
            token_ids: Vec::new(),
            positions: Vec::new(),
            return_logits: false,
            aux: Vec::new(),
        };
        ex.execute(&step).map(|_| ()).map_err(|e| e.to_string())
    }
}
