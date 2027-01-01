//! The dense oracle the executor is diffed against: the model crate's reference forward
//! over a whole token sequence in one call.

use eidola_engine::sampling::{self, Logits, SamplingParams};
use eidola_engine_model::muse::{LogitRows, MuseModel, MuseOptions};
use eidola_engine_model::{Matrix, Result};

/// Dense logits for one token sequence.
#[derive(Debug)]
pub struct MuseDenseRun {
    /// The logits after the soft cap, at every position.
    pub logits: Matrix,
    /// The stream after the final norm, at every position.
    pub normed: Matrix,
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
    /// Token ids sampling may return; the head's rows past it are padding.
    pub sampleable_vocab_size: u32,
}

impl MuseDenseOracle<'_> {
    /// The logits at every position of `tokens`.
    pub fn run(&self, tokens: &[u32]) -> Result<MuseDenseRun> {
        let opts = MuseOptions {
            logits: LogitRows::All,
            ..Default::default()
        };
        let out = (self.model).forward(&mut self.model.new_state(), tokens, &opts)?;
        Ok(MuseDenseRun {
            logits: out.logits,
            normed: out.normed,
        })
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
