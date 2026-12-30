//! The dense oracle a recurrent model's executor is diffed against: the model crate's
//! reference forward over a whole token sequence at once, the drafter's canonical rows,
//! and the draft chain. Nothing here pages, schedules, drafts or samples.
//!
//! A drafter row at position `s` (for `s >= 1`) combines the embedding of the token at `s`
//! with the target's row at `s - 1`, attends with RoPE position `s - 1`, and predicts the
//! token at `s + 1`: the model crate's MTP row `s - 1`. Its KV at `s` therefore depends
//! only on tokens `0 ..= s`. The **draft chain** after the last host position `p` is the
//! row at `p` (draft 1), then the same layer recursing on its own output: step `i`
//! consumes draft `i` at `p + i` and step `i - 1`'s output, and predicts draft `i + 1`.
//! Only the row at `p` is canonical; once drafts are accepted the executor rewrites their
//! rows from the target's.

use eidola_engine::sampling::{self, Logits, SamplingParams};
use eidola_engine_model::{Matrix, Result};

use super::{DrafterOutput, RecurrentModel, State};

/// The model crate's own whole-sequence forwards, which share nothing with
/// [`RecurrentModel::target`] and [`RecurrentModel::draft`] but the kernels.
pub trait DenseModel: RecurrentModel {
    /// The target over `tokens` from the start.
    fn dense(&self, tokens: &[u32]) -> Result<DenseOutput>;

    /// The recurrent state after `tokens`.
    fn dense_state(&self, tokens: &[u32]) -> Result<State>;

    /// The model's MTP forward: [`RecurrentModel::draft`]'s contract.
    fn dense_draft(
        &self,
        kv: &mut Self::DrafterKv,
        start: usize,
        toks: &[u32],
        hidden: &Matrix,
        logits: &[usize],
    ) -> Result<DrafterOutput>;
}

/// Logits and the drafter's input at every position.
pub struct DenseOutput {
    pub logits: Matrix,
    pub hidden: Matrix,
}

/// Dense logits for one token sequence.
#[derive(Debug)]
pub struct DenseRun {
    /// Target logits at every position.
    pub logits: Matrix,
    /// The target's rows as the drafter reads them, at every position.
    pub hidden: Matrix,
    /// The drafter's logits at positions `1 ..` (row `i` is position `i + 1`); empty
    /// without a drafter.
    pub drafter_logits: Matrix,
}

impl DenseRun {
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
pub struct DenseOracle<'a, M> {
    pub model: &'a M,
    /// Whether the drafter's rows are computed.
    pub drafting: bool,
    /// Token ids sampling may return; the head's rows past it are padding.
    pub sampleable_vocab_size: u32,
}

impl<M: DenseModel> DenseOracle<'_, M> {
    /// Target logits and rows at every position of `tokens`, and every drafter row.
    pub fn run(&self, tokens: &[u32]) -> Result<DenseRun> {
        let m = self.model;
        let out = m.dense(tokens)?;
        let drafter_logits = if self.drafting && tokens.len() >= 2 {
            let rows: Vec<usize> = (0..tokens.len() - 1).collect();
            let mut kv = M::DrafterKv::default();
            let hidden = out.hidden.select_rows(&rows);
            m.dense_draft(&mut kv, 0, &tokens[1..], &hidden, &rows)?
                .logits
        } else {
            Matrix::zeros(0, out.logits.cols)
        };
        Ok(DenseRun {
            logits: out.logits,
            hidden: out.hidden,
            drafter_logits,
        })
    }

    /// The draft chain's logits after the last host position `p` of `tokens` (which
    /// holds at least `p + 1` tokens): step 0 is the drafter's row at `p`, and step `i`
    /// consumes `drafts[i - 1]` and step `i - 1`'s output. One row per element of
    /// `drafts`, plus one.
    pub fn chain(
        &self,
        run: &DenseRun,
        tokens: &[u32],
        p: u32,
        drafts: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        let m = self.model;
        let p = p as usize;
        assert!(p >= 1, "no draft chain at position 0");
        let rows: Vec<usize> = (0..p).collect();
        let mut kv = M::DrafterKv::default();
        let hidden = run.hidden.select_rows(&rows);
        let first = m.dense_draft(&mut kv, 0, &tokens[1..=p], &hidden, &[p - 1])?;
        let mut out = vec![first.logits.row(0).to_vec()];
        let mut prev = first.hidden.select_rows(&[p - 1]);
        for (i, &d) in drafts.iter().enumerate() {
            let step = m.dense_draft(&mut kv, p + i, &[d], &prev, &[0])?;
            out.push(step.logits.row(0).to_vec());
            prev = step.hidden;
        }
        Ok(out)
    }

    /// The state at `len`: what a state buffer stored at that boundary holds.
    pub fn state_at(&self, tokens: &[u32], len: usize) -> Result<State> {
        self.model.dense_state(&tokens[..len])
    }
}

/// Whether `output` is exactly what non-speculative generation from the dense logits
/// produces after `prompt`, given the dense logits over `prompt ++ output`. Returns the
/// first position that disagrees.
pub fn check_generation(
    dense: &DenseRun,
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
