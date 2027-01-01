//! The Muse Glimmer 1.5 kernels' parameter structs: `repr(C)` mirrors of
//! `eidola-engine-kernels`' `csrc/muse_abi.cuh`, which is normative and states what each
//! field holds. A device address is a `u64`. Names are the header's without `Mu`.

macro_rules! layout {
    ($t:ty, $size:expr, { $($field:ident: $offset:expr),* $(,)? }) => {
        const _: () = {
            assert!(std::mem::size_of::<$t>() == $size);
            assert!(std::mem::align_of::<$t>() == 8);
            $(assert!(std::mem::offset_of!($t, $field) == $offset);)*
        };
    };
}

/// Columns that share an NVFP4 scale.
pub const BLOCK: u32 = 16;
/// Candidates the drafter keeps a position.
pub const TOP: u32 = 16;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct QuantParams {
    pub x: u64,
    pub gate: u64,
    pub codes: u64,
    pub scales: u64,
    pub gain: f32,
    pub back: f32,
    pub rows: u32,
    pub k: u32,
    pub x_stride: u32,
    pub reserved: u32,
}
layout!(QuantParams, 56, { gain: 32, x_stride: 48 });

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GateParams {
    pub a: u64,
    pub g: u64,
    pub out: u64,
    pub rows: u32,
    pub width: u32,
    pub a_stride: u32,
    pub g_stride: u32,
    pub out_stride: u32,
    /// 0: a sigmoid.
    pub silu: u32,
}
layout!(GateParams, 48, { rows: 24, silu: 44 });

/// The widest row [`NormsParams`] takes.
pub const NORMS_WIDTH: u32 = 6656;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NormsParams {
    pub x: u64,
    pub x_weight: u64,
    pub h: u64,
    pub h_weight: u64,
    pub out: u64,
    pub codes: u64,
    pub scales: u64,
    pub x_eps: f32,
    pub h_eps: f32,
    pub gain: f32,
    pub back: f32,
    pub rows: u32,
    pub n: u32,
}
layout!(NormsParams, 80, { x_eps: 56, n: 76 });

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HeadsParams {
    pub x: u64,
    pub out: u64,
    pub weight: u64,
    pub cos: u64,
    pub sin: u64,
    pub positions: u64,
    pub rows: u32,
    pub heads: u32,
    pub x_stride: u32,
    pub out_stride: u32,
    pub eps: f32,
    pub scale: f32,
}
layout!(HeadsParams, 72, { rows: 48, scale: 68 });

/// Qwen's attention parameters, and each row's first visible key.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AttnParams {
    pub all: crate::qwen::abi::AttnParams,
    pub first: u64,
}
layout!(AttnParams, 112, { first: 104 });

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CapParams {
    pub logits: u64,
    pub multiplier: f32,
    pub cap: f32,
    pub rows: u32,
    pub n: u32,
    pub stride: u32,
    pub reserved: u32,
}
layout!(CapParams, 32, { rows: 16 });

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ConvParams {
    pub x: u64,
    pub coefficients: u64,
    pub base: u64,
    pub out: u64,
    pub rows: u32,
    pub width: u32,
    pub taps: u32,
    pub groups: u32,
    pub side: u32,
    pub block: u32,
}
layout!(ConvParams, 56, { rows: 32, block: 52 });

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TopParams {
    pub logits: u64,
    pub ids: u64,
    pub values: u64,
    pub rows: u32,
    pub n: u32,
    pub stride: u32,
    pub reserved: u32,
}
layout!(TopParams, 40, { rows: 24 });

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScoresParams {
    pub ids: u64,
    pub values: u64,
    pub anchors: u64,
    pub z: u64,
    pub predecessor: u64,
    pub successor: u64,
    pub scores: u64,
    pub rows: u32,
    pub block: u32,
    pub rank: u32,
    pub reserved: u32,
}
layout!(ScoresParams, 72, { rows: 56 });

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PathSeq {
    pub seed: u64,
    pub first: u64,
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub min_p: f32,
}
layout!(PathSeq, 32, { min_p: 28 });

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PathParams {
    pub ids: u64,
    pub scores: u64,
    pub seqs: u64,
    pub drafts: u64,
    pub sequences: u32,
    pub block: u32,
}
layout!(PathParams, 40, { sequences: 32 });

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Lin4Params {
    pub x: u64,
    pub x_scales: u64,
    pub w: u64,
    pub w_scales: u64,
    pub out: u64,
    pub rows: u32,
    pub n: u32,
    pub k: u32,
    pub alpha: f32,
}
layout!(Lin4Params, 56, { rows: 40 });

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Lin16Params {
    pub x: u64,
    pub w: u64,
    pub out: u64,
    pub rows: u32,
    pub n: u32,
    pub k: u32,
    pub alpha: f32,
}
layout!(Lin16Params, 40, { rows: 24 });
