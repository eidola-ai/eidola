//! Qwen4's Gated DeltaNet: the shared per-token core ([`crate::deltanet`]) with
//! BF16 projections and a sigmoid output gate.

use crate::deltanet::{CoreWeights, DeltaNetSpec, DeltaNetState, token_core};
use crate::linear::{Bf16Matrix, linear_bf16_dense, linear_bf16_rows};
use crate::rounding::sigmoid32;
use crate::tensor::Matrix;

pub struct DeltaNetWeights {
    pub in_proj_qkv: Bf16Matrix,
    pub in_proj_z: Bf16Matrix,
    /// `[value heads, hidden]`.
    pub in_proj_b: Matrix,
    pub in_proj_a: Matrix,
    /// `[conv_dim, conv_kernel]`.
    pub conv: Vec<f32>,
    pub a_log: Vec<f32>,
    pub dt_bias: Vec<f32>,
    /// The gated norm's plain weight, `[value head dim]`.
    pub norm: Vec<f32>,
    pub out_proj: Bf16Matrix,
}

impl DeltaNetWeights {
    /// What the per-token core reads, with the norm's epsilon.
    pub fn core(&self, eps: f32) -> CoreWeights<'_> {
        CoreWeights {
            conv: &self.conv,
            a_log: &self.a_log,
            dt_bias: &self.dt_bias,
            norm: &self.norm,
            eps,
            gate: sigmoid32,
        }
    }
}

/// The mixer over the block inputs `x` at consecutive positions from `state`.
pub fn deltanet_mix(
    spec: &DeltaNetSpec,
    w: &DeltaNetWeights,
    state: &mut DeltaNetState,
    x: &Matrix,
    eps: f32,
) -> Matrix {
    let mixed = linear_bf16_rows(x, &w.in_proj_qkv);
    let z = linear_bf16_rows(x, &w.in_proj_z);
    let b = linear_bf16_dense(x, &w.in_proj_b);
    let a = linear_bf16_dense(x, &w.in_proj_a);
    let core = w.core(eps);
    let mut n = Matrix::zeros(x.rows, spec.value_dim());
    for r in 0..x.rows {
        let o = token_core(
            spec,
            state,
            mixed.row(r),
            z.row(r),
            a.row(r),
            b.row(r),
            &core,
        );
        n.row_mut(r).copy_from_slice(&o);
    }
    linear_bf16_rows(&n, &w.out_proj)
}
