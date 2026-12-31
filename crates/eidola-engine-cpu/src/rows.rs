//! What every executor here does with a row's target logits: sampling, draft acceptance and
//! the step's output.

use std::collections::BTreeMap;

use eidola_engine::executor::{StepInput, StepOutput};
use eidola_engine::sampling::{self, SamplingParams};
use eidola_engine::spec::ModelSpec;

/// Target logits by position.
pub(crate) type PositionLogits = BTreeMap<u32, Vec<f32>>;

/// The tokens a sampling row produces after its last host position `p`: its sample there,
/// or with `drafts` the accepted ones and the sample after them.
pub(crate) fn produce(
    spec: &ModelSpec,
    params: &SamplingParams,
    p: u32,
    drafts: &[u32],
    logits: &PositionLogits,
) -> Vec<u32> {
    let at = |pos: u32| spec.logits(&logits[&pos]);
    let draw = u64::from(p) + 1;
    if drafts.is_empty() {
        return vec![sampling::sample(at(p), params, draw)];
    }
    let probs: Vec<Vec<f64>> = (p..=p + drafts.len() as u32)
        .map(|pos| sampling::processed_probs(at(pos), params))
        .collect();
    sampling::chain_accept(&probs, drafts, params, draw)
}

/// The step's output, from each row's last host position, the tokens it produced and its
/// target logits.
pub(crate) fn output<'a>(
    spec: &ModelSpec,
    step: &StepInput,
    rows: impl ExactSizeIterator<Item = (u32, &'a [u32], &'a PositionLogits)>,
) -> StepOutput {
    let stride = spec.max_draft_tokens + 1;
    let mut out = StepOutput {
        tokens: vec![0; rows.len() * stride as usize],
        stride,
        num_tokens: vec![0; rows.len()],
        logits: step.return_logits.then(Vec::new),
    };
    for (i, (p, produced, logits)) in rows.enumerate() {
        let base = i * stride as usize;
        out.tokens[base..base + produced.len()].copy_from_slice(produced);
        out.num_tokens[i] = produced.len() as u32;
        if let Some(l) = out.logits.as_mut() {
            let rows = p..p + produced.len() as u32;
            l.push(rows.map(|pos| logits[&pos].clone()).collect());
        }
    }
    out
}
