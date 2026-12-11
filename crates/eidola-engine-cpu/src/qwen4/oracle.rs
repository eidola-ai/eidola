//! The dense oracle the Qwen4 executor is diffed against: the model crate's reference
//! forward over a whole token sequence from the zero state, the MTP layer over every
//! position in the executor's row layout, and the draft chain.
//!
//! **Drafter row layout.** The drafter's row at position `s` (for `s >= 1`) consumes the
//! token at `s` and the target's four streams at `s - 1`, attends with RoPE position
//! `s - 1`, and predicts the token at `s + 1`: the model crate's MTP row `s - 1`. The
//! **draft chain** after the last host position `p` is the row at `p` (draft 1), then the
//! same layer recursing on its own output streams: step `i` consumes draft `i` at
//! `p + i` and step `i - 1`'s streams.

use eidola_engine::sampling::{self, Logits, SamplingParams};
use eidola_engine_model::qwen4::attention::AttentionState;
use eidola_engine_model::qwen4::{LayerState, LogitRows, Qwen4ForwardOptions, Qwen4Model};
use eidola_engine_model::{Matrix, Result};

use super::state::Qwen4State;

/// Dense logits for one token sequence.
#[derive(Debug)]
pub struct Qwen4DenseRun {
    /// Target logits at every position.
    pub logits: Matrix,
    /// The target's four streams (before the final mixer) at every position.
    pub streams: Matrix,
    /// The drafter's logits at positions `1 ..` (row `i` is position `i + 1`); empty
    /// without a drafter.
    pub drafter_logits: Matrix,
}

impl Qwen4DenseRun {
    /// Target logits at `pos`.
    pub fn target(&self, pos: u32) -> &[f32] {
        self.logits.row(pos as usize)
    }

    /// The drafter's logits at position `s`, if that row exists.
    pub fn drafter(&self, s: u32) -> Option<&[f32]> {
        let i = (s as usize).checked_sub(1)?;
        (i < self.drafter_logits.rows).then(|| self.drafter_logits.row(i))
    }
}

/// The dense oracle over a model.
#[derive(Clone, Copy)]
pub struct Qwen4DenseOracle<'a> {
    pub model: &'a Qwen4Model,
    /// Whether the drafter's rows are computed.
    pub drafting: bool,
    /// Token ids sampling may return; the head's rows past it are padding.
    pub sampleable_vocab_size: u32,
}

impl Qwen4DenseOracle<'_> {
    /// Target logits and streams at every position of `tokens`, and every drafter row.
    pub fn run(&self, tokens: &[u32]) -> Result<Qwen4DenseRun> {
        let m = self.model;
        let mut state = m.new_state();
        let out = m.forward(
            &mut state,
            tokens,
            &Qwen4ForwardOptions {
                logits: LogitRows::All,
                ..Default::default()
            },
        )?;
        let drafter_logits = if self.drafting && tokens.len() >= 2 {
            let rows: Vec<usize> = (0..tokens.len() - 1).collect();
            let mut st = AttentionState::default();
            m.mtp_forward(
                0,
                &mut st,
                0,
                &tokens[1..],
                &out.streams.select_rows(&rows),
                &LogitRows::All,
            )?
            .logits
        } else {
            Matrix::zeros(0, m.config().vocab_size)
        };
        Ok(Qwen4DenseRun {
            logits: out.logits,
            streams: out.streams,
            drafter_logits,
        })
    }

    /// The draft chain's logits after the last host position `p` of `tokens` (which
    /// holds at least `p + 1` tokens): step 0 is the drafter's row at `p`, and step `i`
    /// consumes `drafts[i - 1]` and step `i - 1`'s streams. One row per element of
    /// `drafts`, plus one.
    pub fn chain(
        &self,
        run: &Qwen4DenseRun,
        tokens: &[u32],
        p: u32,
        drafts: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        let m = self.model;
        let p = p as usize;
        assert!(p >= 1, "no draft chain at position 0");
        let rows: Vec<usize> = (0..p).collect();
        let mut st = AttentionState::default();
        let first = m.mtp_forward(
            0,
            &mut st,
            0,
            &tokens[1..=p],
            &run.streams.select_rows(&rows),
            &LogitRows::Last,
        )?;
        let mut out = vec![first.logits.row(0).to_vec()];
        let mut prev = first.streams.select_rows(&[p - 1]);
        for (i, &d) in drafts.iter().enumerate() {
            let step = m.mtp_forward(0, &mut st, p + i, &[d], &prev, &LogitRows::Last)?;
            out.push(step.logits.row(0).to_vec());
            prev = step.streams;
        }
        Ok(out)
    }

    /// The state at `len`: what a state buffer stored at that boundary holds.
    pub fn state_at(&self, tokens: &[u32], len: usize) -> Result<Qwen4State> {
        let mut state = self.model.new_state();
        self.model
            .forward(&mut state, &tokens[..len], &Qwen4ForwardOptions::default())?;
        Ok(Qwen4State {
            deltanet: state
                .layers
                .into_iter()
                .filter_map(|l| match l {
                    LayerState::DeltaNet(s) => Some(s),
                    LayerState::Attention(_) => None,
                })
                .collect(),
            ngram: state.ngram.into_iter().flatten().map(|n| n.conv).collect(),
        })
    }
}

/// Whether `output` is exactly what non-speculative generation from the dense logits
/// produces after `prompt`, given the dense logits over `prompt ++ output`. Returns the
/// first position that disagrees.
pub fn qwen4_check_generation(
    dense: &Qwen4DenseRun,
    sampleable_vocab_size: u32,
    prompt_len: usize,
    output: &[u32],
    params: &SamplingParams,
) -> std::result::Result<(), usize> {
    for (i, &t) in output.iter().enumerate() {
        let q = (prompt_len + i - 1) as u32;
        let logits = Logits::new(dense.target(q), sampleable_vocab_size);
        if sampling::sample(logits, params, q as u64 + 1) != t {
            return Err(q as usize + 1);
        }
    }
    Ok(())
}
