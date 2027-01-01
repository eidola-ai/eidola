//! Which of the drafter's candidates a request verifies.

use eidola_engine::sampling::{self, Logits, SamplingParams};
use eidola_engine_model::muse::DraftBlock;

/// The path a request with `params` takes through `block`, whose first draft is the token
/// at position `first`: what the request would sample there were the selector's scores the
/// target's logits. Every step draws with the uniform the target's own sample at that
/// position takes, so the two agree as often as their distributions overlap. Nothing but
/// the block, the request's parameters and the position enters, and a draft is kept only
/// where it equals the target's sample, so the path changes how many are kept and never
/// what is emitted.
///
/// # Pinned arithmetic
///
/// Step `i`, from 0, chooses among row `i`'s `n` candidates for position `first + i`:
///
/// 1. **Scores.** `s` is row `c` of `block.scores[i]`, `c` the place of step `i - 1`'s
///    choice among its row's candidates as the block lists them; step 0 reads row 0, its
///    only predecessor being the anchor. The scores are the drafter's `f32`s as they are:
///    the pinned sum of a candidate's raw logit and its selector product.
/// 2. **Greedy** (`temperature == 0`): the best score, ties to the candidate the block
///    lists first (the higher raw logit, then the lower id). That is the best-score path,
///    [`DraftBlock::drafts`]. No uniform is drawn.
/// 3. **Otherwise** the candidates are put in ascending order of token id, and the
///    [`sampling`] definition is applied to that row of `n` scores as if it were a whole
///    vocabulary: each `f32` widened to `f64` and divided by the temperature, the maximum
///    subtracted, `det_exp`, one sum, one division each; then top-k, top-p and min-p, in
///    that order, and the renormalization. All of it is `f64` without contraction. The
///    sums run over the candidates in id order, from 0 and left to right (`n` is far under
///    a chunk of `pinned_sum`). Where the filters rank equal probabilities, the lower id is
///    first. Top-k, top-p and min-p see the candidates alone: no mass is set aside for ids
///    outside them, and a top-k of `n` or more does nothing.
/// 4. **Draw**: `uniform(seed, first + i, Stream::Sample)`, and the first candidate in id
///    order whose cumulative probability exceeds the uniform times the total.
///
/// Distinct ids make the order total, so no step depends on how the block was computed.
pub fn seeded_path(block: &DraftBlock, params: &SamplingParams, first: u64) -> Vec<u32> {
    if params.is_greedy() {
        return block.drafts.clone();
    }
    let mut at = 0;
    (first..)
        .zip(block.candidates.iter().zip(&block.scores))
        .map(|(position, (ids, scores))| {
            let mut by_id: Vec<usize> = (0..ids.len()).collect();
            by_id.sort_unstable_by_key(|&c| ids[c]);
            let row: Vec<f32> = by_id.iter().map(|&c| scores.row(at)[c]).collect();
            let logits = Logits::new(&row, row.len() as u32);
            at = by_id[sampling::propose(logits, params, position) as usize];
            ids[at]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use eidola_engine_model::Matrix;

    use super::*;

    /// Two steps of three candidates, listed best logit first; each row of the second
    /// step's scores prefers another one.
    fn block(first: [f32; 3]) -> DraftBlock {
        let best = (0..3).rev().max_by(|&a, &b| first[a].total_cmp(&first[b]));
        let best = best.unwrap();
        let scores = [
            [&first[..], &[9.0; 6]].concat(),
            vec![5.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 5.0],
        ];
        let matrix = |data| Matrix {
            rows: 3,
            cols: 3,
            data,
        };
        DraftBlock {
            normed: Matrix::zeros(2, 1),
            candidates: vec![vec![30, 10, 20], vec![7, 5, 6]],
            logits: Matrix::zeros(2, 3),
            scores: scores.map(matrix).into(),
            drafts: vec![[30, 10, 20][best], [7, 5, 6][best]],
        }
    }

    /// What a target whose logits are `s` at `ids`, and nothing elsewhere, samples.
    fn target(ids: [usize; 3], s: [f32; 3], p: &SamplingParams, position: u64) -> u32 {
        let mut l = vec![f32::NEG_INFINITY; 32];
        ids.iter().zip(s).for_each(|(&i, s)| l[i] = s);
        sampling::sample(Logits::new(&l, 32), p, position)
    }

    #[test]
    fn a_target_that_agrees_with_the_drafter_keeps_every_draft() {
        let first = [2.0, 1.0, 0.0];
        let filters = [(0, 1.0, 0.0), (2, 1.0, 0.0), (0, 0.7, 0.0), (0, 1.0, 0.3)];
        for (top_k, top_p, min_p) in filters {
            let mut seen = BTreeSet::new();
            for seed in 0..64 {
                let p = SamplingParams::new(1.0, top_k, top_p, min_p, seed).unwrap();
                let path = seeded_path(&block(first), &p, 4);
                assert_eq!(path[0], target([30, 10, 20], first, &p, 4), "seed {seed}");
                let s = match path[0] {
                    30 => [5.0, 0.0, 0.0],
                    10 => [0.0, 5.0, 0.0],
                    _ => [0.0, 0.0, 5.0],
                };
                assert_eq!(path[1], target([7, 5, 6], s, &p, 5), "seed {seed}");
                seen.insert(path[0]);
            }
            // Each filter cuts the least likely candidate and nothing else.
            let all = top_k == 0 && top_p == 1.0 && min_p == 0.0;
            assert_eq!(seen.len(), if all { 3 } else { 2 });
        }
    }

    #[test]
    fn greedy_takes_the_best_score_and_the_first_listed_of_a_tie() {
        let g = SamplingParams::greedy();
        assert_eq!(seeded_path(&block([0.0, 3.0, 1.0]), &g, 4), [10, 5]);
        // 30 is listed before 10, whose id is lower.
        assert_eq!(seeded_path(&block([3.0, 3.0, 1.0]), &g, 4), [30, 7]);
    }
}
