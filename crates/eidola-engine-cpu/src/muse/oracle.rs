//! The dense oracle the executor is diffed against: the model crate's reference forward
//! over a whole token sequence in one call, and the reference drafter over its streams.

use eidola_engine::sampling::{self, Logits, SamplingParams};
use eidola_engine_model::muse::{
    DraftBlock, KvCache, LogitRows, MuseDrafter, MuseModel, MuseOptions,
};
use eidola_engine_model::{Matrix, Result};

/// Dense logits for one token sequence.
#[derive(Debug)]
pub struct MuseDenseRun {
    /// The logits after the soft cap, at every position.
    pub logits: Matrix,
    /// The stream after the final norm, at every position.
    pub normed: Matrix,
    /// The drafter's context at every position, by layer (empty without a drafter).
    pub context: Vec<KvCache>,
}

impl MuseDenseRun {
    /// The logits at `pos`.
    pub fn target(&self, pos: u32) -> &[f32] {
        self.logits.row(pos as usize)
    }
}

/// The dense oracle over a model.
#[derive(Clone, Copy)]
pub struct MuseDenseOracle<'a> {
    pub model: &'a MuseModel,
    pub drafter: Option<&'a MuseDrafter>,
    /// Token ids sampling may return; the head's rows past it are padding.
    pub sampleable_vocab_size: u32,
}

impl MuseDenseOracle<'_> {
    /// The logits at every position of `tokens`, and the drafter's context there.
    pub fn run(&self, tokens: &[u32]) -> Result<MuseDenseRun> {
        let opts = MuseOptions {
            logits: LogitRows::All,
            streams: (self.drafter).map_or(Vec::new(), |d| d.config().target_layers.clone()),
        };
        let out = (self.model).forward(&mut self.model.new_state(), tokens, &opts)?;
        let mut context = Vec::new();
        if let Some(d) = self.drafter {
            context = d.new_context();
            d.extend_context(&mut context, &out.streams)?;
        }
        Ok(MuseDenseRun {
            context,
            logits: out.logits,
            normed: out.normed,
        })
    }

    /// The drafter's whole block after `anchor` at position `p`, from the run's context
    /// before it. Panics without a drafter.
    pub fn block(&self, run: &MuseDenseRun, p: u32, anchor: u32) -> Result<DraftBlock> {
        let d = self.drafter.expect("an oracle with a drafter");
        let w = d.config().attention.kv_width();
        let context = |layer: usize, pos: usize| {
            assert!(pos < p as usize, "a block reads only what is before it");
            let (c, at) = (&run.context[layer], pos * w..(pos + 1) * w);
            (&c.keys[at.clone()], &c.values[at])
        };
        let all = d.config().block_size - 1;
        let ids = self.sampleable_vocab_size;
        d.draft_at(self.model, p as usize, &context, anchor, all, ids)
    }

    /// The token chosen for position `pos + 1` from the logits at `pos`.
    pub fn sample(&self, run: &MuseDenseRun, pos: u32, params: &SamplingParams) -> u32 {
        let logits = Logits::new(run.target(pos), self.sampleable_vocab_size);
        sampling::sample(logits, params, u64::from(pos) + 1)
    }

    /// Whether `output` is exactly what generation from the dense logits produces after a
    /// prompt of `prompt_len` tokens, given the run over the prompt and `output`. Returns
    /// the first position that disagrees.
    pub fn check_generation(
        &self,
        run: &MuseDenseRun,
        prompt_len: usize,
        output: &[u32],
        params: &SamplingParams,
    ) -> std::result::Result<(), usize> {
        let differs = |(i, &t): (usize, &u32)| {
            let pos = prompt_len + i;
            (self.sample(run, pos as u32 - 1, params) != t).then_some(pos)
        };
        match output.iter().enumerate().find_map(differs) {
            Some(pos) => Err(pos),
            None => Ok(()),
        }
    }
}
