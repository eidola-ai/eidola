//! The mixture of experts: a softmax router choosing `top_k` FP8 experts a
//! token, and a BF16 shared expert scaled by a sigmoid gate.
//!
//! For the block input `x` of one token:
//!
//! 1. [`route`]: logits `l = bf16(W_r x)`; `p = softmax(l)` in f32 (the maximum
//!    subtracted, `exp`, the normaliser summed in the pinned order); the
//!    `top_k` largest `p`, ties to the lower expert index, in rank order;
//!    weights `w_i = bf16(p_i / Σ p)` (the sum over the chosen, in rank order)
//!    when `norm_topk_prob`, else `bf16(p_i)`.
//! 2. Each chosen expert `e`: `h = bf16(bf16(silu(G_e x)) · U_e x)` and
//!    `y_e = D_e h`, every product an FP8 block-scaled GEMM
//!    ([`crate::linear::lin8_rows`]) rounded to BF16.
//! 3. `r = bf16(Σ_i bf16(y_{e_i} · w_i))`, the sum in f32 in rank order: the
//!    reference's batched expert path, its sum's order fixed.
//! 4. Shared: `z = bf16(D_s bf16(bf16(silu(G_s x)) · U_s x))` (BF16 weights),
//!    `σ = bf16(sigmoid(bf16(w_g · x)))`, output `bf16(r + bf16(σ · z))`.
//!
//! A token's routing and arithmetic depend on that token alone: grouping the
//! rows by expert changes no sum's order.

use rayon::prelude::*;

use super::config::MoeSpec;
use crate::linear::{Bf16Matrix, Fp8Linear, lin8_rows, linear_bf16_dense, linear_bf16_rows};
use crate::rounding::{bf16_round, exp32, pinned_sum, sigmoid32, silu32};
use crate::tensor::Matrix;

pub struct ExpertWeights {
    /// `[intermediate, hidden]`.
    pub gate: Fp8Linear,
    pub up: Fp8Linear,
    /// `[hidden, intermediate]`.
    pub down: Fp8Linear,
}

pub struct MoeWeights {
    /// `[experts, hidden]`.
    pub router: Bf16Matrix,
    pub experts: Vec<ExpertWeights>,
    pub shared_gate: Bf16Matrix,
    pub shared_up: Bf16Matrix,
    pub shared_down: Bf16Matrix,
    /// `[1, hidden]`.
    pub shared_expert_gate: Matrix,
}

/// One token's routing: the chosen experts in rank order and their BF16
/// weights.
#[derive(Clone, Debug, PartialEq)]
pub struct Route {
    pub experts: Vec<usize>,
    pub weights: Vec<f32>,
}

/// Step 1 from one token's BF16 router logits.
pub fn route(spec: &MoeSpec, logits: &[f32]) -> Route {
    let m = logits.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
    let mut p: Vec<f32> = logits.iter().map(|&l| exp32(l - m)).collect();
    let s = pinned_sum(&p);
    for v in p.iter_mut() {
        *v /= s;
    }
    let mut order: Vec<usize> = (0..p.len()).collect();
    order.sort_by(|&a, &b| p[b].total_cmp(&p[a]).then(a.cmp(&b)));
    order.truncate(spec.top_k);
    let top: Vec<f32> = order.iter().map(|&e| p[e]).collect();
    let weights = if spec.norm_topk_prob {
        let d = pinned_sum(&top);
        top.iter().map(|&v| bf16_round(v / d)).collect()
    } else {
        top.iter().map(|&v| bf16_round(v)).collect()
    };
    Route {
        experts: order,
        weights,
    }
}

/// The SwiGLU product `bf16(bf16(silu(g)) · u)` in place of `u`.
fn swiglu(g: &Matrix, u: &mut Matrix) {
    for (uv, &gv) in u.data.iter_mut().zip(&g.data) {
        *uv = bf16_round(bf16_round(silu32(gv)) * *uv);
    }
}

/// The block over every row of `x` (`[rows, hidden]`, BF16 values): its
/// output and each row's routing.
pub fn moe(spec: &MoeSpec, w: &MoeWeights, x: &Matrix) -> (Matrix, Vec<Route>) {
    let logits = linear_bf16_rows(x, &w.router);
    let routes: Vec<Route> = (0..x.rows)
        .into_par_iter()
        .map(|r| route(spec, logits.row(r)))
        .collect();
    // Rows by expert, then each expert's rows at once.
    let mut by_expert: Vec<Vec<(usize, usize)>> = vec![Vec::new(); spec.num_experts];
    for (r, route) in routes.iter().enumerate() {
        for (rank, &e) in route.experts.iter().enumerate() {
            by_expert[e].push((r, rank));
        }
    }
    let outputs: Vec<(usize, Matrix)> = by_expert
        .par_iter()
        .enumerate()
        .filter(|(_, rows)| !rows.is_empty())
        .map(|(e, rows)| {
            let xi = x.select_rows(&rows.iter().map(|&(r, _)| r).collect::<Vec<_>>());
            let ew = &w.experts[e];
            let g = lin8_rows(&xi, &ew.gate);
            let mut h = lin8_rows(&xi, &ew.up);
            swiglu(&g, &mut h);
            (e, lin8_rows(&h, &ew.down))
        })
        .collect();
    let hidden = x.cols;
    // Per row and rank, the weighted expert output.
    let mut weighted = vec![vec![Vec::new(); spec.top_k]; x.rows];
    for (e, y) in outputs {
        for (i, &(r, rank)) in by_expert[e].iter().enumerate() {
            let wgt = routes[r].weights[rank];
            weighted[r][rank] = y.row(i).iter().map(|&v| bf16_round(v * wgt)).collect();
        }
    }
    let g = linear_bf16_rows(x, &w.shared_gate);
    let mut h = linear_bf16_rows(x, &w.shared_up);
    swiglu(&g, &mut h);
    let z = linear_bf16_rows(&h, &w.shared_down);
    let sg = linear_bf16_dense(x, &w.shared_expert_gate);
    let mut out = Matrix::zeros(x.rows, hidden);
    let mut terms = vec![0.0f32; spec.top_k];
    for (r, wr) in weighted.iter().enumerate() {
        let sigma = bf16_round(sigmoid32(sg.row(r)[0]));
        let zr = z.row(r);
        for (i, o) in out.row_mut(r).iter_mut().enumerate() {
            for (t, v) in terms.iter_mut().zip(wr) {
                *t = v[i];
            }
            let routed = bf16_round(pinned_sum(&terms));
            *o = bf16_round(routed + bf16_round(sigma * zr[i]));
        }
    }
    (out, routes)
}
