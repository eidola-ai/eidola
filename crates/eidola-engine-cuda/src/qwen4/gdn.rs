//! Bounded, stream-ordered tiles of the chunked forward over lagging state runs.
//! The adapter packs staged rows and publishes only named block-boundary states.

use super::gdn_prefill::{self, Params, Prefill, Variant};
use crate::deltanet::DnRecParams;
use crate::{CudaError, Gpu, Kernel, KernelDir, KernelModule, Result, launch::by_value};

pub const CHUNK: u32 = 64;
/// Includes tail rows and padding. A long run is continued through temporary state.
pub const TILE_TOKENS: u32 = 2048;
pub const IMAGE: &str = "qwen4_gdn_io";

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct IoParams {
    pub rec: DnRecParams,
    pub dense: Params,
    pub ab: u64,
    pub exp_a_log: u64,
    pub dt_bias: u64,
    pub runs: u64,
    pub carry: u64,
    pub start: u32,
    pub reserved: u32,
}
const _: () = {
    assert!(std::mem::size_of::<IoParams>() == 232);
    assert!(std::mem::offset_of!(IoParams, dense) == 88);
    assert!(std::mem::offset_of!(IoParams, start) == 224);
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Batch {
    pub runs: Vec<u32>,
    pub start: u32,
    pub tokens: u32,
}

/// Equal padded lengths share a launch. Long runs occupy successive tiles alone.
/// Rungs supply their fixed per-run reservation instead of the actual lengths.
pub fn batches(counts: &[u32]) -> Vec<Batch> {
    let mut by_len = std::collections::BTreeMap::<u32, Vec<u32>>::new();
    let mut out = Vec::new();
    for (i, &count) in counts.iter().enumerate() {
        let run = u32::try_from(i).expect("a planned run");
        let padded = count.max(1).next_multiple_of(CHUNK);
        if padded > TILE_TOKENS {
            for start in (0..padded).step_by(TILE_TOKENS as usize) {
                out.push(Batch {
                    runs: vec![run],
                    start,
                    tokens: (padded - start).min(TILE_TOKENS),
                });
            }
        } else {
            by_len.entry(padded).or_default().push(run);
        }
    }
    for (tokens, runs) in by_len {
        for group in runs.chunks((TILE_TOKENS / tokens) as usize) {
            out.push(Batch {
                runs: group.to_vec(),
                start: 0,
                tokens,
            });
        }
    }
    out
}

/// One arena: packed inputs, rounded/raw outputs, two state images per run,
/// then the adaptive forward's chunk records. All regions are 256-byte aligned.
pub fn arena(base: u64, sequences: u32, tokens: u32) -> (Params, usize) {
    assert!(sequences > 0 && tokens > 0 && tokens.is_multiple_of(CHUNK));
    assert!(
        sequences
            .checked_mul(tokens)
            .is_some_and(|n| n <= TILE_TOKENS)
    );
    let n = sequences as usize * tokens as usize;
    let mut bytes = 0usize;
    let mut take = |floats: usize| {
        let at = base + bytes as u64;
        bytes += (floats * 4).next_multiple_of(256);
        at
    };
    let p = Params {
        q: take(n * 2048),
        k: take(n * 2048),
        v: take(n * 4096),
        beta: take(n * 32),
        log_decay: take(n * 32),
        output: take(n * 4096),
        raw_output: take(n * 4096),
        initial: take(sequences as usize * 32 * 128 * 128),
        final_state: take(sequences as usize * 32 * 128 * 128),
        scratch: base + bytes as u64,
        sequences,
        tokens,
        tf32_products: 3,
        variant: Variant::UmmaAdaptive as u32,
    };
    bytes += Variant::UmmaAdaptive
        .scratch_bytes(sequences, tokens)
        .expect("a bounded tile");
    (p, bytes)
}

pub fn bytes_for(counts: &[u32]) -> usize {
    batches(counts)
        .iter()
        .map(|b| {
            arena(
                0,
                u32::try_from(b.runs.len()).expect("bounded runs"),
                b.tokens,
            )
            .1
        })
        .max()
        .unwrap_or(0)
}

/// Conservative bound from the total staged rows and number of runs, including
/// per-run padding; used before a device or its step plans exist.
pub fn bound(staged: usize, runs: usize) -> usize {
    let tokens = (staged.max(runs) + runs * (CHUNK as usize - 1)).min(TILE_TOKENS as usize);
    let mut bytes = 0;
    for n in 1..=runs.min((TILE_TOKENS / CHUNK) as usize) {
        for t in (CHUNK..=TILE_TOKENS).step_by(CHUNK as usize) {
            if n * t as usize <= tokens {
                bytes = bytes.max(arena(0, u32::try_from(n).expect("bounded runs"), t).1);
            }
        }
    }
    bytes
}

pub fn grid(p: &IoParams) -> Result<[u32; 3]> {
    let r = &p.rec;
    let d = &p.dense;
    gdn_prefill::grids(d)?;
    if r.k_dim != 128
        || r.v_dim == 0
        || r.v_dim > 128
        || r.k_heads == 0
        || r.k_heads > 16
        || r.v_heads != 2 * r.k_heads
        || p.reserved != 0
        || !p.start.is_multiple_of(CHUNK)
        || (p.start > 0 && (p.carry == 0 || d.sequences != 1))
        || d.sequences
            .checked_mul(d.tokens)
            .is_none_or(|n| n > TILE_TOKENS)
        || [
            r.seqs,
            r.q,
            r.k,
            r.v,
            r.beta,
            r.out,
            p.ab,
            p.exp_a_log,
            p.dt_bias,
            p.runs,
        ]
        .contains(&0)
        || d.variant != Variant::UmmaAdaptive as u32
        || d.tf32_products != 3
    {
        return Err(CudaError::new(
            "Qwen4 chunked DeltaNet: invalid adapter shape or pointers",
        ));
    }
    Ok([d.sequences * (d.tokens + 32), 1, 1])
}

pub struct Forward {
    pack: Kernel,
    unpack: Kernel,
    prefill: Prefill,
}

impl Forward {
    pub fn load(gpu: &Gpu, dir: &KernelDir) -> Result<Self> {
        let m = KernelModule::load(gpu, dir, IMAGE)?;
        let forward = KernelModule::load(gpu, dir, gdn_prefill::IMAGE)?;
        Self::from_modules(&m, &forward)
    }

    /// Bind the adapter and forward from explicitly selected, manifest-checked images.
    pub fn from_modules(m: &KernelModule, forward: &KernelModule) -> Result<Self> {
        let entry = |name| -> Result<Kernel> {
            let k = m.bound_kernel(IMAGE, name)?;
            let meta = k.meta();
            if meta.params_bytes != 232
                || meta.block != [256, 1, 1]
                || meta.cluster != [1, 1, 1]
                || meta.dynamic_smem_bytes != 0
            {
                return Err(CudaError::new(
                    "Qwen4 GDN adapter: launch contract mismatch",
                ));
            }
            Ok(k)
        };
        Ok(Self {
            pack: entry("eidola_qwen4_gdn_pack")?,
            unpack: entry("eidola_qwen4_gdn_unpack")?,
            prefill: Prefill::from_module(forward)?,
        })
    }

    /// # Safety
    /// All pointers cover the ABI's arrays. Runs start at chunk boundaries, writes
    /// are complete host block boundaries, and carry is the preceding tile's final.
    pub unsafe fn run(&self, gpu: &Gpu, p: &IoParams) -> Result<()> {
        let g = grid(p)?;
        // SAFETY: the caller owns the planned buffers; ordinary stream ordering
        // completes prep, all four forward stages and publication in that order.
        unsafe {
            by_value(gpu, &self.pack, p, g)?;
            for stage in 0..4 {
                self.prefill.stage(gpu, &p.dense, stage)?;
            }
            by_value(gpu, &self.unpack, p, g)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ragged_tiles_cover_every_chunk_once_and_stay_bounded() {
        let counts = [0, 1, 63, 64, 65, 127, 128, 2048, 2049, 8193];
        let mut covered = vec![Vec::new(); counts.len()];
        for batch in batches(&counts) {
            assert!(batch.runs.len() * batch.tokens as usize <= TILE_TOKENS as usize);
            assert_eq!(batch.start % CHUNK, 0);
            for &run in &batch.runs {
                covered[run as usize].extend((batch.start..batch.start + batch.tokens).step_by(64));
            }
        }
        for (i, &n) in counts.iter().enumerate() {
            assert_eq!(
                covered[i],
                (0..n.max(1).next_multiple_of(64))
                    .step_by(64)
                    .collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn arena_bound_includes_padding_and_both_adaptive_forms() {
        let maximum = bound(2048 + 128 * 66, 128);
        assert_eq!(maximum, 487_325_696);
        assert_eq!(maximum.next_power_of_two(), 512 << 20);
        for counts in [
            vec![0; 32],
            vec![1; 257],
            vec![67; 128],
            vec![8193],
            vec![256; 8],
            vec![64; 7],
        ] {
            let staged: usize = counts.iter().map(|&n| n as usize).sum();
            assert!(bytes_for(&counts) <= bound(staged, counts.len()));
            for b in batches(&counts) {
                let (p, bytes) = arena(
                    256,
                    u32::try_from(b.runs.len()).expect("bounded runs"),
                    b.tokens,
                );
                assert!(bytes <= maximum);
                assert_eq!(p.scratch % 256, 0);
                assert_eq!(p.final_state % 256, 0);
                assert!(p.initial < p.final_state && p.final_state < p.scratch);
            }
        }
    }
}
