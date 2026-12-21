//! Sparse attention: gated attention over the positions an indexer selects.
//!
//! **Attention** (per position, block input `x`): `q_proj` gives per head a
//! query and an output gate (`[q ‖ gate]`, 2 · head_dim each head); queries and
//! keys take a zero-centred norm per head and partial RoPE
//! ([`crate::attention`]); the cache holds the rotated keys and the raw values.
//! Each query head attends over the selected positions in ascending order
//! (f32, one rounding), is gated by `bf16(σ(gate))` and projected by `o_proj`.
//!
//! **Indexer.** `index_qk_proj` gives `heads` queries and one raw key of
//! `head_dim`. Queries take their norm and RoPE at their position. Positions
//! form groups of `group` (positions `g·group …`); a group's key is
//! `RoPE_{g·group}(zrms(bf16(mean of its raw keys)))`, the mean in f32 in
//! position order, and exists once the group is complete. The score of a
//! complete group is `(Σ_h relu(q_h · K_g)) / √head_dim` (f32 dots in the
//! pinned order, heads summed in order). A query at `t` with
//! `n = ⌊(t + 1) / group⌋` complete groups selects them all when
//! `n ≤ budget_groups`, else the `budget_groups` highest scores, ties to the
//! lower group, and always adds its own unfinished group's positions
//! `n·group … t`. With `(t + 1)` a multiple of `group`, the query's own
//! position is seen only if its group is selected.

use rayon::prelude::*;

use super::config::{AttentionSpec, IndexerSpec};
use super::norm::{zrms, zrms_into};
use crate::attention::{apply_rope, attend, rope_cos_sin};
use crate::linear::{Bf16Matrix, linear_bf16_rows};
use crate::rounding::{bf16_round, pinned_sum, sigmoid32};
use crate::tensor::{Matrix, dot};

pub struct AttentionWeights {
    /// `[heads · 2 · head_dim, hidden]`: per head its query then its gate.
    pub q_proj: Bf16Matrix,
    pub k_proj: Bf16Matrix,
    pub v_proj: Bf16Matrix,
    pub o_proj: Bf16Matrix,
    /// `1 + w`.
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    /// `[(indexer heads + 1) · indexer head_dim, hidden]`.
    pub index_qk_proj: Bf16Matrix,
    pub index_q_norm: Vec<f32>,
    pub index_k_norm: Vec<f32>,
}

/// One sparse-attention layer's state.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AttentionState {
    /// Per position `kv_heads · head_dim` rotated keys and raw values.
    pub keys: Vec<f32>,
    pub values: Vec<f32>,
    /// Per complete group its indexer key, `head_dim` each.
    pub index_keys: Vec<f32>,
    /// The raw indexer keys of the unfinished group (fewer than `group`).
    pub open_group: Vec<f32>,
}

impl AttentionState {
    pub fn len(&self, kv_width: usize) -> usize {
        self.keys.len() / kv_width
    }
}

/// What the layer needs beyond its weights.
pub struct Geometry<'a> {
    pub attention: &'a AttentionSpec,
    pub indexer: &'a IndexerSpec,
    pub inv_freq: &'a [f32],
    pub eps: f32,
}

/// The groups a query at `t` selects, ascending, from the scores of the
/// complete groups (`scores.len()` of them).
pub fn select_groups(scores: &[f32], budget: usize) -> Vec<usize> {
    let mut groups: Vec<usize> = (0..scores.len()).collect();
    if scores.len() > budget {
        groups.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        groups.truncate(budget);
        groups.sort_unstable();
    }
    groups
}

/// The positions a query at `t` reads: the selected groups' and its own
/// unfinished group's, ascending.
pub fn selected_positions(groups: &[usize], group: usize, t: usize) -> Vec<usize> {
    let open = (t + 1) / group * group;
    let mut pos: Vec<usize> = groups
        .iter()
        .flat_map(|&g| g * group..(g + 1) * group)
        .collect();
    pos.extend(open..=t);
    pos
}

/// The layer over the block inputs `x` at positions `start..start + rows`
/// (`state` holds exactly the positions before): its output, and per row the
/// positions it attended to.
pub fn attention_mix(
    g: &Geometry<'_>,
    w: &AttentionWeights,
    state: &mut AttentionState,
    x: &Matrix,
    start: usize,
) -> (Matrix, Vec<Vec<usize>>) {
    let (output, positions, _) = attention_mix_with_index(g, w, state, x, start);
    (output, positions)
}

/// As [`attention_mix`], also returning the raw `index_qk_proj` rows.
/// A paged executor needs the unnormalised keys to resume unfinished groups.
pub fn attention_mix_with_index(
    g: &Geometry<'_>,
    w: &AttentionWeights,
    state: &mut AttentionState,
    x: &Matrix,
    start: usize,
) -> (Matrix, Vec<Vec<usize>>, Matrix) {
    let (a, ix) = (g.attention, g.indexer);
    let (d, nq, nkv) = (a.head_dim, a.num_q_heads, a.num_kv_heads);
    let width = a.kv_width();
    assert_eq!(state.len(width), start, "attention state and call position");
    let qg = linear_bf16_rows(x, &w.q_proj);
    let k = linear_bf16_rows(x, &w.k_proj);
    let v = linear_bf16_rows(x, &w.v_proj);
    let qk = linear_bf16_rows(x, &w.index_qk_proj);
    let (ihd, inh) = (ix.head_dim, ix.num_heads);
    let t_rows = x.rows;
    let mut q = Matrix::zeros(t_rows, nq * d);
    let mut gate = Matrix::zeros(t_rows, nq * d);
    let mut iq = Matrix::zeros(t_rows, inh * ihd);
    for r in 0..t_rows {
        let pos = start + r;
        let (cos, sin) = rope_cos_sin(g.inv_freq, pos);
        for h in 0..nq {
            let src = &qg.row(r)[2 * h * d..(2 * h + 2) * d];
            let qh = &mut q.row_mut(r)[h * d..(h + 1) * d];
            zrms_into(&src[..d], &w.q_norm, g.eps, qh);
            apply_rope(qh, &cos, &sin);
            gate.row_mut(r)[h * d..(h + 1) * d].copy_from_slice(&src[d..]);
        }
        for kvh in 0..nkv {
            let mut kh = zrms(&k.row(r)[kvh * d..(kvh + 1) * d], &w.k_norm, g.eps);
            apply_rope(&mut kh, &cos, &sin);
            state.keys.extend_from_slice(&kh);
        }
        state.values.extend_from_slice(v.row(r));
        for h in 0..inh {
            let qh = &mut iq.row_mut(r)[h * ihd..(h + 1) * ihd];
            zrms_into(
                &qk.row(r)[h * ihd..(h + 1) * ihd],
                &w.index_q_norm,
                g.eps,
                qh,
            );
            apply_rope(qh, &cos, &sin);
        }
        state
            .open_group
            .extend_from_slice(&qk.row(r)[inh * ihd..(inh + 1) * ihd]);
        if state.open_group.len() == ix.group * ihd {
            let first = pos + 1 - ix.group;
            let mut terms = vec![0.0f32; ix.group];
            let mean: Vec<f32> = (0..ihd)
                .map(|i| {
                    for (j, t) in terms.iter_mut().enumerate() {
                        *t = state.open_group[j * ihd + i];
                    }
                    bf16_round(pinned_sum(&terms) / ix.group as f32)
                })
                .collect();
            let mut key = zrms(&mean, &w.index_k_norm, g.eps);
            let (gc, gs) = rope_cos_sin(g.inv_freq, first);
            apply_rope(&mut key, &gc, &gs);
            state.index_keys.extend_from_slice(&key);
            state.open_group.clear();
        }
    }
    let root = (ihd as f64).sqrt() as f32;
    let index_keys = &state.index_keys;
    let selections: Vec<Vec<usize>> = (0..t_rows)
        .into_par_iter()
        .map(|r| {
            let t = start + r;
            let n = (t + 1) / ix.group;
            let iqr = iq.row(r);
            let mut terms = vec![0.0f32; inh];
            let scores: Vec<f32> = (0..n)
                .map(|gi| {
                    let kg = &index_keys[gi * ihd..(gi + 1) * ihd];
                    for (h, t) in terms.iter_mut().enumerate() {
                        *t = dot(&iqr[h * ihd..(h + 1) * ihd], kg).max(0.0);
                    }
                    pinned_sum(&terms) / root
                })
                .collect();
            selected_positions(&select_groups(&scores, ix.budget_groups), ix.group, t)
        })
        .collect();
    let group = a.group();
    let (keys, values) = (&state.keys, &state.values);
    let mut y = Matrix::zeros(t_rows, nq * d);
    y.data.par_chunks_mut(d).enumerate().for_each(|(i, out)| {
        let (r, h) = (i / nq, i % nq);
        let head = (h / group) * d..(h / group + 1) * d;
        let ks: Vec<&[f32]> = selections[r]
            .iter()
            .map(|&p| &keys[p * width..][head.clone()])
            .collect();
        let vs: Vec<&[f32]> = selections[r]
            .iter()
            .map(|&p| &values[p * width..][head.clone()])
            .collect();
        attend(
            &q.row(r)[h * d..(h + 1) * d],
            &ks,
            &vs,
            a.softmax_scale,
            out,
        );
        let gr = &gate.row(r)[h * d..(h + 1) * d];
        for (o, &gv) in out.iter_mut().zip(gr) {
            *o = bf16_round(*o * bf16_round(sigmoid32(gv)));
        }
    });
    (linear_bf16_rows(&y, &w.o_proj), selections, qk)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_is_dense_up_to_the_budget_and_keeps_the_open_group() {
        // Three complete groups of four, budget two: groups 0 and 2 win, and
        // the tie between them and group 1 goes to the lower index.
        assert_eq!(select_groups(&[1.0, 1.0, 2.0], 2), [0, 2]);
        assert_eq!(select_groups(&[1.0, 1.0, 1.0], 2), [0, 1]);
        assert_eq!(select_groups(&[0.5, 3.0], 2), [0, 1]);
        // At t = 13 groups 0..3 are complete and 12, 13 are open.
        assert_eq!(
            selected_positions(&[0, 2], 4, 13),
            [0, 1, 2, 3, 8, 9, 10, 11, 12, 13]
        );
        // At t = 11 the query's own group is complete: seen only if selected.
        assert_eq!(selected_positions(&[0, 1], 4, 11), [0, 1, 2, 3, 4, 5, 6, 7]);
    }
}
