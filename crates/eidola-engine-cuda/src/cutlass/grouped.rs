//! The grouped blockwise FP8 GEMM's launch parameters (`cutlass_fp8_blockwise_grouped`).
//!
//! One launch computes, for every group `e` (an expert), the swapped FP8 product of
//! [`GemmKind::Fp8Swap`](super::gemm::GemmKind::Fp8Swap) at a 32-row activation tile:
//! the expert's weight `[N, K]` against the activation rows routed to it, into those
//! rows' outputs. CUTLASS's pointer-array grouped kernel reads each group's problem
//! shape, operand pointers, strides and scale layouts from device arrays, so its
//! `Params` (2304 bytes) hold only those arrays' addresses, the group count, a
//! workspace for its per-SM descriptor copies, and the SM count: built once, they
//! serve every routing. Its persistent scheduler launches one CTA per SM.
//!
//! [`GroupArrays`] lays the per-group arrays out in one buffer and writes their bytes
//! for given groups ([`Group`]); [`GroupedArgs::params_with`] builds the Params. Both
//! are pinned against CUTLASS's own host path by `tests/mimo_cutlass_params.rs`
//! (the oracle in `oracle/cutlass_params.cu`), byte for byte on every byte CUTLASS
//! defines.

use std::ffi::c_void;

use crate::cutlass::tma::{TmaL2, TmaSpec, TmaSwizzle, TmaType};
use crate::module::{Kernel, KernelModule};
use crate::{CudaError, Gpu, Result};

/// `sizeof(GemmKernel::Params)` of the grouped kernel.
pub const GROUPED_PARAMS_BYTES: usize = 2304;

/// The manifest image and its entry symbol.
pub const GROUPED_KERNEL: (&str, &str) = (
    "cutlass_fp8_blockwise_grouped",
    "eidola_cutlass_fp8_blockwise_grouped32_bf16",
);

/// Activation rows a tile holds (CUTLASS's N tile), and weight rows (its M tile).
pub const GROUP_TILE_ROWS: u32 = 32;
const GROUP_TILE_WEIGHT_ROWS: u32 = 128;

/// Descriptor copies each SM keeps in the workspace: the epilogue's output
/// descriptors (`NumTmaDescriptorsPerSm` of the grouped epilogue), then the
/// mainloop's A and B.
const EPILOGUE_DESCRIPTORS_PER_SM: u64 = 11;
const MAINLOOP_DESCRIPTORS_PER_SM: u64 = 2;
const DESCRIPTOR_BYTES: u64 = 128;

/// `GemmUniversalMode::kGrouped`.
const MODE_GROUPED: u32 = 4;

// Field offsets inside Params.
const OFF_MODE: usize = 0;
const OFF_GROUPS: usize = 8;
const OFF_SHAPES: usize = 16;
const OFF_TMA_A: usize = 128;
const OFF_TMA_B: usize = 384;
const OFF_TMA_A_FALLBACK: usize = 640;
const OFF_TMA_B_FALLBACK: usize = 896;
/// The mainloop's descriptor workspace, then its arrays: A pointers, A strides, B
/// pointers, B strides, SFA pointers, SFA layouts, SFB pointers, SFB layouts.
const OFF_MAINLOOP_TENSORMAPS: usize = 1184;
const OFF_MAINLOOP_ARRAYS: usize = 1192;
const OFF_ALPHA: usize = 1320;
const OFF_TMA_D: usize = 1664;
const OFF_EPILOGUE_TENSORMAPS: usize = 1920;
const OFF_PTR_D: usize = 1944;
const OFF_STRIDE_D: usize = 1952;
const OFF_SCHEDULER: usize = 2048;
const OFF_HW_INFO: usize = 2200;

/// The workspace bytes the kernel needs at `sm_count` SMs (the epilogue's
/// descriptor copies, then the mainloop's), 128-byte aligned in device memory.
pub fn workspace_bytes(sm_count: u32) -> u64 {
    DESCRIPTOR_BYTES
        * (EPILOGUE_DESCRIPTORS_PER_SM + MAINLOOP_DESCRIPTORS_PER_SM)
        * u64::from(sm_count)
}

/// One group's operands: device addresses and shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Group {
    /// The weight's rows (the output's width) and K.
    pub n: u32,
    pub k: u32,
    /// Activation rows routed to the group; zero for an empty group.
    pub rows: u32,
    /// The expert's FP8 weight `[n, k]` and its f32 scales per 128 × 128 block,
    /// stored `[k / 128][n / 128]`.
    pub w: u64,
    pub w_scales: u64,
    /// The group's first FP8 activation row (rows `k` bytes apart).
    pub a: u64,
    /// Its first row's scale in the first K block of an activation-scale array
    /// `[k / 128][scale_stride]`: K block `j` of row `r` at
    /// `a_scales + 4 · (j · scale_stride + r)`.
    pub a_scales: u64,
    pub scale_stride: u32,
    /// The group's first BF16 output row and the output's row stride (elements).
    pub out: u64,
    pub out_stride: u32,
}

impl Group {
    /// What the kernel's TMA and scale loads accept: K a whole number of scale
    /// blocks, the weight a whole number of 16-row TMA rows, 16-byte-aligned output
    /// rows, and a scale stride covering the group's rows.
    pub fn check(&self) -> Result<()> {
        let ok = self.n > 0
            && self.n.is_multiple_of(16)
            && self.k > 0
            && self.k.is_multiple_of(128)
            && self.out_stride >= self.n
            && self.out_stride.is_multiple_of(8)
            && self.scale_stride >= self.rows
            && self.a.is_multiple_of(16)
            && self.w.is_multiple_of(16)
            && self.out.is_multiple_of(16)
            && self.a_scales.is_multiple_of(4)
            && self.w_scales.is_multiple_of(4);
        if ok {
            Ok(())
        } else {
            Err(CudaError::new(format!(
                "the grouped FP8 GEMM cannot run {self:?}"
            )))
        }
    }
}

/// One element of each per-group array: the problem shape `(n, rows, k)`, a
/// pointer, a stride (`int64_t`), a scale layout (five `int32_t`).
const SHAPE_BYTES: usize = 12;
const PTR_BYTES: usize = 8;
const STRIDE_BYTES: usize = 8;
const LAYOUT_BYTES: usize = 20;

/// The per-group arrays, in the order they lie in the buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupArray {
    Shapes,
    PtrA,
    StrideA,
    PtrB,
    StrideB,
    PtrSfa,
    LayoutSfa,
    PtrSfb,
    LayoutSfb,
    PtrD,
    StrideD,
}

impl GroupArray {
    pub const ALL: [GroupArray; 11] = [
        GroupArray::Shapes,
        GroupArray::PtrA,
        GroupArray::StrideA,
        GroupArray::PtrB,
        GroupArray::StrideB,
        GroupArray::PtrSfa,
        GroupArray::LayoutSfa,
        GroupArray::PtrSfb,
        GroupArray::LayoutSfb,
        GroupArray::PtrD,
        GroupArray::StrideD,
    ];

    /// One group's entry's bytes.
    pub fn element(self) -> usize {
        match self {
            GroupArray::Shapes => SHAPE_BYTES,
            GroupArray::StrideA | GroupArray::StrideB | GroupArray::StrideD => STRIDE_BYTES,
            GroupArray::LayoutSfa | GroupArray::LayoutSfb => LAYOUT_BYTES,
            GroupArray::PtrA
            | GroupArray::PtrB
            | GroupArray::PtrSfa
            | GroupArray::PtrSfb
            | GroupArray::PtrD => PTR_BYTES,
        }
    }
}

/// The per-group arrays of `groups` groups in one buffer, each array starting
/// 16-byte aligned. A kernel that writes them on the device after the routing
/// writes these bytes; [`GroupArrays::write`] is their definition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroupArrays {
    pub groups: u32,
}

impl GroupArrays {
    /// Where `array` starts in the buffer.
    pub fn offset(self, array: GroupArray) -> usize {
        let mut off = 0;
        for a in GroupArray::ALL {
            if a == array {
                return off;
            }
            off = (off + a.element() * self.groups as usize).next_multiple_of(16);
        }
        unreachable!("every array is listed")
    }

    /// The buffer's size.
    pub fn bytes(self) -> usize {
        let last = GroupArray::StrideD;
        self.offset(last) + last.element() * self.groups as usize
    }

    /// The bytes of the arrays for `groups` (one per group, in group order).
    pub fn write(self, groups: &[Group]) -> Result<Vec<u8>> {
        if groups.len() != self.groups as usize {
            return Err(CudaError::new(format!(
                "{} groups for arrays of {}",
                groups.len(),
                self.groups
            )));
        }
        let mut b = vec![0u8; self.bytes()];
        for (i, g) in groups.iter().enumerate() {
            g.check()?;
            let kb = g.k / 128;
            let nb = g.n.div_ceil(128);
            let mut put = |array: GroupArray, bytes: &[u8]| {
                let off = self.offset(array) + i * array.element();
                b[off..off + bytes.len()].copy_from_slice(bytes);
            };
            let words = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
            put(GroupArray::Shapes, &words(&[g.n, g.rows, g.k]));
            put(GroupArray::PtrA, &g.w.to_le_bytes());
            put(GroupArray::StrideA, &u64::from(g.k).to_le_bytes());
            put(GroupArray::PtrB, &g.a.to_le_bytes());
            put(GroupArray::StrideB, &u64::from(g.k).to_le_bytes());
            // The weight's scales: ((128, N/128), (128, K/128), L) : ((0, 1), (0, N/128), ·).
            put(GroupArray::PtrSfa, &g.w_scales.to_le_bytes());
            put(GroupArray::LayoutSfa, &words(&[nb, kb, 1, nb, nb * kb]));
            // The activations': ((1, rows), (128, K/128), L) : ((0, 1), (0, stride), ·),
            // the group's rows read in place from the shared scale array.
            put(GroupArray::PtrSfb, &g.a_scales.to_le_bytes());
            put(
                GroupArray::LayoutSfb,
                &words(&[g.rows, kb, 1, g.scale_stride, g.scale_stride * kb]),
            );
            put(GroupArray::PtrD, &g.out.to_le_bytes());
            put(GroupArray::StrideD, &u64::from(g.out_stride).to_le_bytes());
        }
        Ok(b)
    }
}

/// One grouped launch: the per-group arrays' device buffer ([`GroupArrays`]
/// layout) and the workspace ([`workspace_bytes`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroupedArgs {
    pub groups: u32,
    pub arrays: u64,
    pub workspace: u64,
}

impl GroupedArgs {
    /// The descriptors CuTe builds for A, B and D: templates the kernel copies to
    /// its workspace and points at each group's operands, built from a
    /// placeholder problem with null addresses, so the same for every launch.
    pub fn tma_specs() -> [TmaSpec; 3] {
        let spec = |dtype, dims: [u64; 2], box_dims: [u32; 2]| TmaSpec {
            dtype,
            addr: 0,
            dims: dims.to_vec(),
            strides: vec![0],
            box_dims: box_dims.to_vec(),
            swizzle: TmaSwizzle::B128,
            l2: TmaL2::B128,
        };
        [
            spec(TmaType::U8, [1, 1], [128, GROUP_TILE_WEIGHT_ROWS]),
            spec(TmaType::U8, [1, 1], [128, GROUP_TILE_ROWS]),
            spec(TmaType::Bf16, [128, 32], [64, 32]),
        ]
    }

    /// The Params bytes and the grid (one CTA per SM), with each descriptor
    /// produced by `encode` (the driver in production; tests substitute
    /// recorded ones).
    pub fn params_with(
        &self,
        sm_count: u32,
        mut encode: impl FnMut(&TmaSpec) -> Result<[u8; 128]>,
    ) -> Result<([u8; GROUPED_PARAMS_BYTES], [u32; 3])> {
        if self.groups == 0
            || sm_count == 0
            || self.arrays == 0
            || !self.arrays.is_multiple_of(16)
            || self.workspace == 0
            || !self.workspace.is_multiple_of(128)
        {
            return Err(CudaError::new(format!(
                "the grouped FP8 GEMM cannot run {self:?} at {sm_count} SMs"
            )));
        }
        let mut p = [0u8; GROUPED_PARAMS_BYTES];
        let put32 = |p: &mut [u8; GROUPED_PARAMS_BYTES], off: usize, v: u32| {
            p[off..off + 4].copy_from_slice(&v.to_le_bytes())
        };
        let put64 = |p: &mut [u8; GROUPED_PARAMS_BYTES], off: usize, v: u64| {
            p[off..off + 8].copy_from_slice(&v.to_le_bytes())
        };
        let arrays = GroupArrays {
            groups: self.groups,
        };
        let at = |a: GroupArray| self.arrays + arrays.offset(a) as u64;
        // mode; problem shape: groups, device shapes, no host shapes.
        put32(&mut p, OFF_MODE, MODE_GROUPED);
        put32(&mut p, OFF_GROUPS, self.groups);
        put64(&mut p, OFF_SHAPES, at(GroupArray::Shapes));
        let [sa, sb, sd] = Self::tma_specs();
        let mut desc = |s: &TmaSpec| -> Result<[u8; 128]> {
            let mut d = encode(s)?;
            s.cute_fixup(&mut d);
            Ok(d)
        };
        let (da, db, dd) = (desc(&sa)?, desc(&sb)?, desc(&sd)?);
        for (off, d) in [
            (OFF_TMA_A, &da),
            (OFF_TMA_B, &db),
            (OFF_TMA_A_FALLBACK, &da),
            (OFF_TMA_B_FALLBACK, &db),
            (OFF_TMA_D, &dd),
        ] {
            p[off..off + 128].copy_from_slice(d);
        }
        // The epilogue's descriptor copies first in the workspace, then the
        // mainloop's.
        let epilogue_ws = DESCRIPTOR_BYTES * EPILOGUE_DESCRIPTORS_PER_SM * u64::from(sm_count);
        put64(
            &mut p,
            OFF_MAINLOOP_TENSORMAPS,
            self.workspace + epilogue_ws,
        );
        for (i, a) in [
            GroupArray::PtrA,
            GroupArray::StrideA,
            GroupArray::PtrB,
            GroupArray::StrideB,
            GroupArray::PtrSfa,
            GroupArray::LayoutSfa,
            GroupArray::PtrSfb,
            GroupArray::LayoutSfb,
        ]
        .into_iter()
        .enumerate()
        {
            put64(&mut p, OFF_MAINLOOP_ARRAYS + 8 * i, at(a));
        }
        put32(&mut p, OFF_ALPHA, 1.0f32.to_bits());
        put64(&mut p, OFF_EPILOGUE_TENSORMAPS, self.workspace);
        put64(&mut p, OFF_PTR_D, at(GroupArray::PtrD));
        put64(&mut p, OFF_STRIDE_D, at(GroupArray::StrideD));
        // The group scheduler: cluster divisors (major, minor) of 1, the CTA
        // tile's M and N divisors (divisor, multiplier, shift), one block per SM
        // across the problem, the device-side shapes not preprocessed, swizzle 1,
        // raster along M, the problem shape, the CTA tile and the cluster.
        let s = OFF_SCHEDULER;
        put64(&mut p, s, 1);
        put64(&mut p, s + 16, 1);
        put64(&mut p, s + 32, u64::from(GROUP_TILE_WEIGHT_ROWS));
        put32(&mut p, s + 48, GROUP_TILE_WEIGHT_ROWS.trailing_zeros());
        put64(&mut p, s + 56, u64::from(GROUP_TILE_ROWS));
        put32(&mut p, s + 72, GROUP_TILE_ROWS.trailing_zeros());
        put64(&mut p, s + 80, u64::from(sm_count));
        put32(&mut p, s + 92, 1);
        put32(&mut p, s + 104, self.groups);
        put64(&mut p, s + 112, at(GroupArray::Shapes));
        for (i, v) in [GROUP_TILE_WEIGHT_ROWS, GROUP_TILE_ROWS, 128, 1, 1, 1]
            .into_iter()
            .enumerate()
        {
            put32(&mut p, s + 128 + 4 * i, v);
        }
        // hw_info: device 0, SM count; no cluster overrides.
        put32(&mut p, OFF_HW_INFO + 4, sm_count);
        Ok((p, [sm_count, 1, 1]))
    }
}

/// The loaded grouped GEMM kernel, launched as a programmatic dependent launch: its
/// image waits on the grids before it ahead of its first global read, the group arrays
/// included (CUTLASS's grid-dependency control, recorded in the manifest's `grid_sass`).
pub struct GroupedGemm {
    kernel: Kernel,
}

impl GroupedGemm {
    pub fn from_module(module: &KernelModule) -> Result<GroupedGemm> {
        let (image, entry) = GROUPED_KERNEL;
        module.expect_waits()?;
        let kernel = module.bound_kernel(image, entry)?;
        if kernel.meta().params_bytes as usize != GROUPED_PARAMS_BYTES {
            return Err(CudaError::new(format!(
                "the grouped GEMM image's Params is {} bytes, the host mirror {GROUPED_PARAMS_BYTES}",
                kernel.meta().params_bytes
            )));
        }
        Ok(GroupedGemm { kernel })
    }

    /// Launch on the GPU's stream.
    ///
    /// # Safety
    ///
    /// `a.arrays` must hold [`GroupArrays::write`]'s bytes for `a.groups` groups
    /// whose operands cover their shapes, and `a.workspace` [`workspace_bytes`] at
    /// this GPU's SM count, used by nothing else during the launch.
    pub unsafe fn launch(&self, gpu: &Gpu, a: &GroupedArgs) -> Result<()> {
        gpu.context().bind_to_thread()?;
        let (mut params, grid) = a.params_with(gpu.info().sm_count, |s| s.encode())?;
        let mut args = [params.as_mut_ptr() as *mut c_void];
        // SAFETY: the single argument is the kernel's by-value Params, whose
        // size the launch contract confirmed; the arrays and workspace are the
        // caller's; the image waits on the grids before it.
        unsafe { self.kernel.launch_dependent(gpu.stream(), grid, &mut args) }
    }
}
