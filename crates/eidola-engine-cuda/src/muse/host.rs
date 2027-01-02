//! The Muse Glimmer 1.5 kernel families on [`HostDevice`]: each launch through its
//! family's grid function, then the host function the device was given for
//! `muse_<family>` (the kernels' own bodies compiled for the host,
//! `oracle/muse_launch_host.cc`, in the tests), or for Qwen's families theirs.
//!
//! The tensor-core products and FA2 have no host body. A device planning as the fast
//! profile does ([`HostDevice::planning_fast`]) refuses what the GPU's forms refuse,
//! computes each product as the exact one, and reads an FA2 pass as the GPU would: from
//! its work items to their requests, pages and windows, then each row's attention in the
//! reference's order. A row no set of work items covers is left unwritten. The fast
//! profile's launches then compute the exact profile's values, which is what its plans'
//! tests compare.

use eidola_engine_model::attention::attend;

use super::HEAD_DIM;
use super::abi::Lin16Params;
use super::cuda::{bf16_kind, fp4_tile, lin4};
use super::device::{MuseDevice, MuseKernels};
use super::kernels::Launch;
use crate::cutlass::gemm::GemmArgs;
use crate::cutlass::nvfp4::Nvfp4Args;
use crate::fa2::d128::{BLOCK_ROWS, MAX_TILE, check_block};
use crate::fa2::d256::Fa2Args;
use crate::fa2::plan::{KV_TILE, check_view_contract};
use crate::memory::host_slice;
use crate::profile::QwenProfile;
use crate::qwen::QwenDevice;
use crate::qwen::abi::{CopyParams, EmbedParams, KvWriteParams, NormParams, WidenParams};
use crate::qwen::host::HostDevice;
use crate::qwen::kernels::QwenKernels;
use crate::qwen_sampler::SampleArgs;
use crate::{CudaError, Result};

impl MuseKernels for HostDevice {
    unsafe fn embed(&self, p: &EmbedParams) -> Result<()> {
        // SAFETY: the caller's, here and below.
        unsafe { QwenKernels::embed(self, p) }
    }
    unsafe fn norm(&self, p: &NormParams) -> Result<()> {
        unsafe { QwenKernels::norm(self, p) }
    }
    unsafe fn kv_write(&self, p: &KvWriteParams) -> Result<()> {
        unsafe { QwenKernels::kv_write(self, p) }
    }
    unsafe fn widen(&self, p: &WidenParams) -> Result<()> {
        unsafe { QwenKernels::widen(self, p) }
    }
    unsafe fn copy_rows(&self, p: &CopyParams) -> Result<()> {
        unsafe { QwenKernels::copy_rows(self, p) }
    }
    unsafe fn sample(&self, a: &SampleArgs) -> Result<()> {
        unsafe { QwenKernels::sample(self, a) }
    }

    unsafe fn own(&self, l: &Launch<'_>) -> Result<()> {
        let grid = l.grid()?;
        if grid.contains(&0) {
            return Ok(());
        }
        macro_rules! run {
            ($($kind:ident $family:literal),*) => {
                match l {
                    Launch::Norms(p) if l.name() == "norms_few" => {
                        self.run("muse_norms_few", *p, Ok(grid))
                    }
                    $(Launch::$kind(p) => self.run($family, *p, Ok(grid)),)*
                }
            };
        }
        run!(
            Quant "muse_quant", Gate "muse_gate", Norms "muse_norms", Heads "muse_heads", Attn "muse_attn", Cap "muse_cap",
            Conv "muse_conv", Top "muse_top", Scores "muse_scores", Path "muse_path",
            Lin4 "muse_lin4", Lin16 "muse_lin16"
        )
    }

    unsafe fn fp4(&self, a: &Nvfp4Args) -> Result<()> {
        if a.m == 0 {
            return Ok(());
        }
        if QwenDevice::profile(self) == QwenProfile::Fast {
            fp4_tile(a.m).check(a)?;
        }
        unsafe { self.own(&Launch::Lin4(&lin4(a))) }
    }

    unsafe fn bf16(&self, p: &Lin16Params) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        if QwenDevice::profile(self) == QwenProfile::Fast {
            bf16_kind(p.rows).check(&GemmArgs {
                m: p.rows,
                n: p.n,
                k: p.k,
                a: p.x,
                b: p.w,
                d: p.out,
                sfa: 0,
                sfb: 0,
                alpha: p.alpha,
            })?;
        }
        unsafe { self.own(&Launch::Lin16(p)) }
    }

    unsafe fn fa2(&self, a: &Fa2Args, block: bool) -> Result<()> {
        if self.record(&(*a, block), |d, (a, block)| unsafe {
            d.fa2_pass(a, *block)
        }) {
            return Ok(());
        }
        unsafe { self.fa2_pass(a, block) }
    }
}

fn n32(x: usize) -> u32 {
    u32::try_from(x).expect("a count within 32 bits")
}

impl HostDevice {
    /// An FA2 pass over head dimension 128, read as the kernel reads it.
    ///
    /// # Safety
    ///
    /// As [`MuseKernels::fa2`].
    unsafe fn fa2_pass(&self, a: &Fa2Args, block: bool) -> Result<()> {
        self.note(if block { "fa2_block" } else { "fa2" }, a);
        if QwenDevice::profile(self) != QwenProfile::Fast {
            return Err(CudaError::new("FA2 runs in the fast profile"));
        }
        let (v, shape, layer) = (&a.view, &a.view.shape, &a.layer);
        if shape.grid == 0 {
            return Ok(());
        }
        if block {
            check_block(a)?;
        } else {
            check_view_contract(shape, layer, a.num_qo_heads, &a.partials)?;
        }
        if ![16, 64, MAX_TILE].contains(&shape.tile) {
            return Err(CudaError::new(format!("no {}-row tile", shape.tile)));
        }
        // SAFETY: the view's arrays, of the reservation's lengths; the pool's pages.
        unsafe {
            let words = |at: u64, n: usize| &*host_slice::<u32>(at, n);
            let values = |at: u64, n: usize| -> Vec<f32> {
                let bits = &*host_slice::<u16>(at, n);
                bits.iter().map(|&b| crate::bf16::to_f32(b)).collect()
            };
            let n = shape.num_requests as usize;
            let (q_indptr, indptr) = (words(v.q_indptr, n + 1), words(v.indptr, n + 1));
            let (o_indptr, last) = (words(v.o_indptr, n + 1), words(v.last_page_len, n));
            let chunk = words(v.kv_chunk_size, 1)[0];
            if chunk != shape.split_keys {
                return Err(CudaError::new("the pass's split is not its plan's"));
            }
            let work = words(v.work_items, 1)[0] as usize;
            let (of, tiles, chunks) = (
                words(v.request_indices, work),
                words(v.qo_tile_indices, work),
                words(v.kv_tile_indices, work),
            );
            let d = HEAD_DIM as usize;
            let (heads, kv_heads) = (a.num_qo_heads as usize, layer.num_kv_heads as usize);
            let (group, page) = (shape.group_size as usize, shape.page_size);
            let mut partials = 0;
            let mut merged = Vec::new();
            for r in 0..n {
                let rows = (q_indptr[r]..q_indptr[r + 1]).collect::<Vec<_>>();
                let pages = &words(v.indices, indptr[r + 1] as usize)[indptr[r] as usize..];
                if rows.is_empty() {
                    continue;
                }
                let keys = (n32(pages.len()) - 1) * page + last[r];
                let split = if shape.split { keys.div_ceil(chunk) } else { 1 };
                // A work item takes a tile of the rows' (query, head) pairs.
                let mut covered = vec![0; rows.len()];
                for i in (0..work).filter(|&i| of[i] as usize == r && chunks[i] < split) {
                    let pairs = tiles[i] * shape.tile..(tiles[i] + 1) * shape.tile;
                    for pair in pairs {
                        if let Some(c) = covered.get_mut(pair as usize / group) {
                            *c += 1;
                        }
                    }
                }
                for (at, &row) in rows.iter().enumerate() {
                    if shape.split {
                        assert_eq!(o_indptr[r] + n32(at) * split, partials, "partial rows");
                        merged.push(partials);
                        partials += split;
                    } else {
                        assert_eq!(o_indptr[r], q_indptr[r], "output rows");
                    }
                    if covered[at] != n32(group) * split {
                        continue;
                    }
                    let end = keys - n32(rows.len() - at) + 1;
                    let mut window = layer.window_left;
                    if block {
                        window += (BLOCK_ROWS - 1 - q_indptr[r] % BLOCK_ROWS).cast_signed();
                    } else {
                        // No row's tile reaches a KV tile past its own last one.
                        assert_eq!((end - 1) / KV_TILE, (keys - 1) / KV_TILE, "a cut");
                    }
                    let first = match u32::try_from(window) {
                        Ok(w) => end.saturating_sub(w + 1),
                        Err(_) => 0,
                    };
                    if shape.windowed {
                        // An empty chunk's partial would make the merge a NaN.
                        assert!(first < chunk, "a chunk row {row} sees no key of");
                    }
                    let stored = |base: u64, stride: u32| -> Vec<Vec<f32>> {
                        (first..end)
                            .map(|key| {
                                let page_at = u64::from(pages[(key / page) as usize]);
                                let at = page_at * u64::from(stride)
                                    + u64::from(key % page) * (kv_heads * d) as u64;
                                values(base + at * 2, kv_heads * d)
                            })
                            .collect()
                    };
                    let k = stored(layer.k_base, layer.k_page_stride);
                    let v = stored(layer.v_base, layer.v_page_stride);
                    let offset = u64::from(row) * (heads * d * 2) as u64;
                    let q = values(a.q + offset, heads * d);
                    let out = host_slice::<u16>(a.o + offset, heads * d);
                    for h in 0..heads {
                        let g = h / group * d..(h / group + 1) * d;
                        let of = |m: &[Vec<f32>]| -> Vec<Vec<f32>> {
                            m.iter().map(|r| r[g.clone()].to_vec()).collect()
                        };
                        let (k, v) = (of(&k), of(&v));
                        let k: Vec<&[f32]> = k.iter().map(Vec::as_slice).collect();
                        let v: Vec<&[f32]> = v.iter().map(Vec::as_slice).collect();
                        let mut y = vec![0.0; d];
                        attend(&q[h * d..(h + 1) * d], &k, &v, a.scale, &mut y);
                        for (o, y) in out[h * d..(h + 1) * d].iter_mut().zip(y) {
                            *o = crate::bf16::from_f32(y);
                        }
                    }
                }
            }
            if shape.split {
                merged.push(partials);
                let want = words(v.merge_indptr, shape.merge_rows as usize + 1);
                assert_eq!(merged, want, "the merge's partial rows");
                assert_eq!(v.out_row, q_indptr[0], "the merge's first row");
                assert!(partials <= a.partials.rows, "partial rows past the scratch");
            }
        }
        Ok(())
    }
}

impl MuseDevice for HostDevice {
    fn profile(&self) -> QwenProfile {
        QwenDevice::profile(self)
    }
}
