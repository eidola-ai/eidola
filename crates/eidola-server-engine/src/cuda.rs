//! The CUDA executors' part of boot (`cuda` feature): the pools derived from the
//! configured device and host memory, and each executor's configuration with every refusal
//! that needs no device. [`boot`] checks the GPUs' confidential-computing state, opens the
//! devices and builds the executor on the engine thread, in one order for every model.
//!
//! The node never narrows or widens what an executor supports: it hands the executor the
//! configuration and returns the executor's own refusal. Nothing here changes a number the
//! model computes; it only sizes and constructs.

pub mod boot;

use eidola_common::architecture::{
    HybridDims, MemoryModel, Shape, SharedWindowDims, SparseMoeDims,
};
use eidola_common::engine_deployment::{
    DraftSteps, POSITIONS_PER_WINDOW_SET, SharedWindowBlockBytes, cuda_device_reserve_bytes,
    device_weights_bytes, hybrid_host_pools, recurrent_kv_block_bytes, recurrent_state_buffers,
    shared_windows_device_pools, shared_windows_host_pools, sparse_moe_device_pools,
    sparse_moe_kv_block_bytes, sparse_moe_state_buffers,
};
use eidola_engine::spec::{AttentionKind, Bucket, KvGroupSpec, KvRole, ModelSpec};
use eidola_engine_cuda::KernelDir;
use eidola_engine_cuda::deepseek::weights::Half;
use eidola_engine_cuda::deepseek::{DsCudaExecutor, DsCudaExecutorConfig};
use eidola_engine_cuda::mimo::kv::{GroupGeometry, KvLayout};
use eidola_engine_cuda::mimo::{CudaExecutor, CudaExecutorConfig, CudaGraphs, KvBlocks, MtpHidden};
use eidola_engine_cuda::muse::MuseCudaExecutorConfig;
use eidola_engine_cuda::muse::executor::DECODE_LAUNCH;
use eidola_engine_cuda::qwen::{QwenCudaExecutorConfig, QwenProfile, StateStrategy};
use eidola_engine_cuda::qwen4::cutlass::BF16_SPLITS;
use eidola_engine_cuda::qwen4::executor::{
    Qwen4CudaExecutorConfig, ScratchBound, chunked_widths, scratch_bound,
};
use eidola_engine_model::deepseek::DsConfig;
use eidola_engine_model::muse::{DrafterConfig, MuseConfig};
use eidola_engine_model::qwen::QwenConfig;
use eidola_engine_model::qwen4::Qwen4Config;

use crate::BootError;
use crate::config::{CacheConfig, Sizing, env};
use crate::model::{LoadedModel, Served};

/// The device the node runs on. A node serves one model on one GPU; which physical GPU
/// that is is the deployment's choice (`CUDA_VISIBLE_DEVICES`, or the one device a
/// confidential VM is given).
pub const DEVICE_ORDINAL: usize = 0;

/// An executor's own refusal, as the boot's.
fn refused(e: eidola_engine_cuda::CudaError) -> BootError {
    BootError(format!("the engine refused its configuration: {e}"))
}

/// Retention points a keyed sequence may hold per sliding group when the prefix cache is
/// enabled (branch, regeneration, continuation: `eidola-engine`'s KV design).
const RETENTION_POINTS: u64 = 3;

/// The executor's bytes per block of group `g` (`GroupGeometry::block_bytes`: BF16 K and
/// V of every layer, and a drafter block's boundary tap of `hidden` f32 per depth).
fn group_block_bytes(g: &KvGroupSpec, sizing: &Sizing, hidden: u32) -> Result<u64, BootError> {
    let geometry = GroupGeometry {
        num_layers: g.num_layers,
        num_kv_heads: g.num_kv_heads,
        head_dim_qk: g.head_dim_qk,
        head_dim_v: g.head_dim_v,
        block_size: sizing.kv_block_size,
        num_blocks: 2,
        // A drafter block holds a tap of every depth's level beside its KV.
        layout: match g.role {
            KvRole::Target => KvLayout::Blocked,
            KvRole::Drafter => KvLayout::Planar {
                taps: g.num_layers,
                hidden,
            },
        },
    };
    geometry.validate().map_err(refused)?;
    u64::try_from(geometry.block_bytes())
        .map_err(|_| BootError(format!("{} overflows the KV sizing", env::KV_DEVICE_BYTES)))
}

/// Derives the host tier's per-group block counts from `kv_host_bytes`: the device
/// pools' mix (`device`, as [`derive_kv_blocks`] gave it) scaled to the budget, so each
/// group `g` with `n_g` device blocks of `b_g` bytes gets `floor(n_g × H / Σ n_h b_h)`
/// host blocks (`H` = `kv_host_bytes`), the null block among them. The blocks' bytes then
/// sum to at most `H`, which the sizing aid charges to the VM's memory
/// (`engine_deployment::check_fits`). The host tier takes what the device pools hold
/// when they run short, in the same mix. 0 gives no host tier; a budget too small for two
/// blocks in every group is refused. The least accepted budget is
/// `eidola_common::engine_deployment::cuda_kv_host_min_bytes`, the sizing aid's; the two
/// are kept equal by a test here.
pub fn derive_host_blocks(
    spec: &ModelSpec,
    hidden: u32,
    kv_host_bytes: u64,
    sizing: &Sizing,
    device: &KvBlocks,
) -> Result<KvBlocks, BootError> {
    if kv_host_bytes == 0 {
        return Ok(KvBlocks::default());
    }
    let count = |g: &KvGroupSpec| -> u64 {
        u64::from(match (g.attention, g.role) {
            (AttentionKind::Full, _) => device.global,
            (AttentionKind::Sliding { .. }, KvRole::Target) => device.sliding,
            (AttentionKind::Sliding { .. }, KvRole::Drafter) => device.drafter,
        })
    };
    let mut device_bytes = 0u128;
    for g in &spec.kv_groups {
        device_bytes += u128::from(count(g)) * u128::from(group_block_bytes(g, sizing, hidden)?);
    }
    let mut host = KvBlocks::default();
    for g in &spec.kv_groups {
        let n = u128::from(count(g)) * u128::from(kv_host_bytes) / device_bytes.max(1);
        if n < 2 {
            return Err(BootError(format!(
                "{} ({kv_host_bytes}) gives the {} KV group fewer than two host blocks",
                env::KV_HOST_BYTES,
                g.name
            )));
        }
        // Past `i32::MAX` no block id fits the executor's tables; the count stops there.
        let n = u32::try_from(n.min(i32::MAX as u128)).expect("capped");
        match (g.attention, g.role) {
            (AttentionKind::Full, _) => host.global = n,
            (AttentionKind::Sliding { .. }, KvRole::Target) => host.sliding = n,
            (AttentionKind::Sliding { .. }, KvRole::Drafter) => host.drafter = n,
        }
    }
    Ok(host)
}

/// Derives the executor's per-group KV block counts from `kv_device_bytes`.
///
/// `spec` is the executor's own [`ModelSpec`] (from [`CudaExecutor::preflight`]); only its
/// group shapes are read, and `hidden` (the model's hidden size, the width of a drafter
/// block's boundary tap). With `B` the block size and, for a sliding group of window `W`,
/// `R = ceil((W - 1) / B) + 1` (the core's bound on one window's blocks):
///
/// * each **sliding** group gets `1 + max_seqs × ((1 + P) × R + 1) + ceil(max_batched_tokens / B)`
///   blocks: the null block; per seated sequence its live window, the partly filled block
///   after it, and `P` retained windows (`P` = 3 with the prefix cache, else 0); and the
///   positions one step adds. So sliding blocks never run out while the global pool still
///   has room, and the global pool is the one that bounds concurrency and context. The
///   **drafter** group (MTP depths' KV, when drafting) is a sliding window too, and gets the
///   same count by the same rule;
/// * each **global** group gets what is left, `floor((kv_device_bytes − sliding bytes) /
///   global block bytes) − 1`, and must hold at least one `MAX_MODEL_LEN` sequence plus the
///   null block.
///
/// Every pool also holds one pad block past the counts given here (the executor's
/// `GroupGeometry::pad_block`, where padding rows of a replayed decode graph write), so
/// the bytes charged to the budget are one block more per group than the count. Block
/// bytes are the executor's own (`GroupGeometry::block_bytes`). The rule reads only
/// measured values, never the device, so the same configuration derives the same counts
/// on every node. Its least accepted budget is
/// `eidola_common::engine_deployment::cuda_kv_min_bytes`, the sizing aid's; the two are
/// kept equal by a test here.
pub fn derive_kv_blocks(
    spec: &ModelSpec,
    hidden: u32,
    kv_device_bytes: u64,
    sizing: &Sizing,
    cache: &CacheConfig,
) -> Result<KvBlocks, BootError> {
    // The memory bounds the deployment was checked against count this many
    // groups' block tables, host and device (`engine_deployment::kv_groups`).
    let groups = eidola_common::engine_deployment::kv_groups(sizing.draft_tokens);
    if spec.kv_groups.len() as u64 != groups {
        return Err(BootError(format!(
            "the executor reports {} KV groups; {} {} accounts for {groups}",
            spec.kv_groups.len(),
            env::DRAFT_TOKENS,
            sizing.draft_tokens
        )));
    }
    let b = u64::from(sizing.kv_block_size);
    let overflow = || BootError(format!("{} overflows the KV sizing", env::KV_DEVICE_BYTES));
    let block_bytes = |g: &KvGroupSpec| group_block_bytes(g, sizing, hidden);
    let points = if cache.enabled { RETENTION_POINTS } else { 0 };

    let (mut global, mut sliding, mut drafter) = (None, None, None);
    let mut sliding_bytes = 0u64;
    for g in &spec.kv_groups {
        match g.attention {
            AttentionKind::Sliding { window } => {
                let window_blocks = u64::from(window.saturating_sub(1)).div_ceil(b) + 1;
                let per_seq = (1 + points)
                    .checked_mul(window_blocks)
                    .and_then(|x| x.checked_add(1))
                    .ok_or_else(overflow)?;
                let blocks = u64::from(sizing.max_seqs)
                    .checked_mul(per_seq)
                    .and_then(|x| {
                        x.checked_add(1 + u64::from(sizing.max_batched_tokens).div_ceil(b))
                    })
                    .ok_or_else(overflow)?;
                // The count, plus the pool's pad block.
                sliding_bytes = (blocks + 1)
                    .checked_mul(block_bytes(g)?)
                    .and_then(|x| x.checked_add(sliding_bytes))
                    .ok_or_else(overflow)?;
                let slot = match g.role {
                    KvRole::Target => &mut sliding,
                    KvRole::Drafter => &mut drafter,
                };
                if slot.replace(blocks).is_some() {
                    return Err(BootError(
                        "the executor reports two sliding KV groups of one role".into(),
                    ));
                }
            }
            AttentionKind::Full => {
                if global.replace(block_bytes(g)?).is_some() {
                    return Err(BootError(
                        "the executor reports two global KV groups".into(),
                    ));
                }
            }
        }
    }
    let narrow = |n: u64| u32::try_from(n).map_err(|_| overflow());
    let sliding = sliding.map(narrow).transpose()?.unwrap_or(0);
    let drafter = drafter.map(narrow).transpose()?.unwrap_or(0);
    let global = match global {
        None => 0,
        Some(bytes) => {
            let rest = kv_device_bytes.checked_sub(sliding_bytes).ok_or_else(|| {
                BootError(format!(
                    "{} ({kv_device_bytes}) cannot hold the sliding-window KV \
                     ({sliding_bytes} bytes for {} sequences)",
                    env::KV_DEVICE_BYTES,
                    sizing.max_seqs
                ))
            })?;
            // What fits, less the pool's pad block.
            let blocks = (rest / bytes).saturating_sub(1);
            let needed = u64::from(sizing.max_model_len).div_ceil(b) + 1;
            if blocks < needed {
                return Err(BootError(format!(
                    "{} ({kv_device_bytes}) leaves {blocks} global KV blocks, fewer than the \
                     {needed} one {} sequence needs",
                    env::KV_DEVICE_BYTES,
                    env::MAX_MODEL_LEN
                )));
            }
            // Past `i32::MAX` the executor's tables cannot index a block; more memory than
            // that is not usable, so the count stops there.
            narrow(blocks.min(i32::MAX as u64))?
        }
    };
    Ok(KvBlocks {
        global,
        sliding,
        drafter,
    })
}

/// The MiMo-V2.6-Flash CUDA executor's configuration from the node's measured one, with no
/// device: one step shape (`MAX_SEQS` × `MAX_BATCHED_TOKENS`), as on the CPU executor; the
/// block counts from the device budget ([`derive_kv_blocks`]) and the host tier's from
/// `kv_host_bytes` ([`derive_host_blocks`]). The executor's own preflight runs before the
/// derivation (the model, its MTP layers for the draft width, the step shape) and again over
/// the derived geometry.
pub fn mimo_config(
    model: &LoadedModel,
    sizing: &Sizing,
    cache: &CacheConfig,
    kv_device_bytes: u64,
    kv_host_bytes: u64,
    graphs: CudaGraphs,
) -> Result<CudaExecutorConfig, BootError> {
    let Served::Mimo { config: mimo, .. } = model.served() else {
        return Err(BootError("the loaded model is not a MiMo model".into()));
    };
    let drafting = sizing.draft_tokens > 0;
    let mut config = CudaExecutorConfig {
        block_size: sizing.kv_block_size,
        num_blocks: KvBlocks {
            global: 2,
            sliding: 2,
            drafter: if drafting { 2 } else { 0 },
        },
        host_blocks: KvBlocks::default(),
        num_state_slots: sizing.max_seqs,
        max_model_len: sizing.max_model_len,
        buckets: vec![Bucket {
            max_seqs: sizing.max_seqs,
            max_tokens: sizing.max_batched_tokens,
        }],
        sampleable_vocab_size: u32::try_from(model.codec().vocab_size())
            .map_err(|_| BootError("the tokenizer's vocabulary does not fit u32".into()))?,
        image: None,
        graphs,
        draft_tokens: sizing.draft_tokens,
        mtp_hidden: MtpHidden::Normed,
    };
    let spec = CudaExecutor::preflight(model.store(), None, &config).map_err(refused)?;
    let hidden = u32::try_from(mimo.hidden_size)
        .map_err(|_| BootError("the model's hidden size does not fit u32".into()))?;
    config.num_blocks = derive_kv_blocks(&spec, hidden, kv_device_bytes, sizing, cache)?;
    config.host_blocks =
        derive_host_blocks(&spec, hidden, kv_host_bytes, sizing, &config.num_blocks)?;
    CudaExecutor::preflight(model.store(), None, &config).map_err(refused)?;
    Ok(config)
}

/// The GPU of each of the DeepSeek-V4.1 executor's devices (encoder, decoder): device `d`
/// on GPU `d`. Which physical GPUs those are is the deployment's choice, as for
/// [`DEVICE_ORDINAL`].
pub const DEEPSEEK_DEVICES: [usize; 2] = [0, 1];

/// Bytes of one block of every KV group on `half`'s device together, banks (full
/// attention) and windows (sliding) apart: the executor's own block layouts
/// (`eidola_engine_cuda::deepseek::executor::geometry`, each group's block one image padded to
/// 16 bytes).
fn deepseek_half_block_bytes(
    ds: &DsConfig,
    spec: &ModelSpec,
    half: Half,
) -> Result<DsBlockBytes, BootError> {
    let groups =
        eidola_engine_cuda::deepseek::executor::geometry(ds, spec, half).map_err(refused)?;
    let overflow = || BootError(format!("{} overflows the KV sizing", env::KV_DEVICE_BYTES));
    let mut bytes = DsBlockBytes::default();
    for g in groups {
        let b = u64::try_from(g.block_bytes()).map_err(|_| overflow())?;
        let sum = match spec.kv_groups[g.global as usize].attention {
            AttentionKind::Full => &mut bytes.bank,
            AttentionKind::Sliding { .. } => &mut bytes.window,
        };
        *sum = sum.checked_add(b).ok_or_else(overflow)?;
    }
    Ok(bytes)
}

/// Bytes of one block of a device's bank groups together, and of its window groups.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct DsBlockBytes {
    bank: u64,
    window: u64,
}

impl DsBlockBytes {
    fn total(self) -> u64 {
        self.bank.saturating_add(self.window)
    }
}

/// The DeepSeek-V4.1 executor's block counts: every bank group (full attention: the
/// encoder's pooled bank, the decoder's per-position bank) holds `bank` blocks, every
/// window group (the encoder's, the decoder's and the drafter's sliding windows) `window`,
/// each the null block among them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DsKvBlocks {
    pub bank: u32,
    pub window: u32,
}

/// The DeepSeek-V4.1 executor's block counts from the two device budgets (`budgets`,
/// device order), sized as MiMo's sliding pools are ([`derive_kv_blocks`]). With `B` the
/// block size, `W` the model's window (the widest window less the query's own: the
/// drafter's context), `R = ceil(W / B) + 1` and `P` = 3 retention points with the
/// prefix cache (else 0):
///
/// * every **window** group gets `1 + MAX_SEQS × ((1 + P) × R + 1) +
///   ceil(MAX_BATCHED_TOKENS / B)` blocks: the null block; per seat its live window and
///   the block after it, and `P` retained windows; and the positions one step adds. The
///   serving core takes idle windows back from entries running chains keep before an
///   allocation fails, so the blocks a window group cannot give back are those running
///   sequences map, at most `MAX_SEQS × (R + 1) + ceil(MAX_BATCHED_TOKENS / B)`: a window
///   allocation never fails, and the banks bound concurrency and context;
/// * every **bank** group gets what the tighter device leaves,
///   `min_d floor((budgets[d] − window × V_d) / K_d)`, `V_d` and `K_d` the bytes of one
///   block of every window group and every bank group on device `d`, and must hold one
///   `MAX_MODEL_LEN` sequence and the null block (`ceil(MAX_MODEL_LEN / B) + 1`); it
///   stops at the tables' `i32` range.
///
/// The executor captures no graph, so no pool holds a pad block. Measured values only,
/// never the device. The least accepted budgets are
/// `eidola_common::engine_deployment::cuda_kv_min_bytes` of each device's shape, kept
/// equal by a test here.
pub fn derive_deepseek_kv_blocks(
    ds: &DsConfig,
    spec: &ModelSpec,
    budgets: [u64; 2],
    sizing: &Sizing,
    cache: &CacheConfig,
) -> Result<DsKvBlocks, BootError> {
    let b = u64::from(sizing.kv_block_size);
    let overflow = || BootError(format!("{} overflows the KV sizing", env::KV_DEVICE_BYTES));
    let points = if cache.enabled { RETENTION_POINTS } else { 0 };
    let window_blocks = (ds.attention.window as u64).div_ceil(b) + 1;
    let window = (1 + points)
        .checked_mul(window_blocks)
        .and_then(|x| x.checked_add(1))
        .and_then(|x| x.checked_mul(u64::from(sizing.max_seqs)))
        .and_then(|x| x.checked_add(1 + u64::from(sizing.max_batched_tokens).div_ceil(b)))
        .filter(|&x| x <= i32::MAX as u64)
        .ok_or_else(overflow)?;
    let needed = u64::from(sizing.max_model_len).div_ceil(b) + 1;
    let mut bank = i32::MAX as u64;
    for (d, (half, budget)) in [Half::Encoder, Half::Decoder]
        .into_iter()
        .zip(budgets)
        .enumerate()
    {
        let per_block = deepseek_half_block_bytes(ds, spec, half)?;
        let windows = window.checked_mul(per_block.window).ok_or_else(overflow)?;
        let rest = budget.checked_sub(windows).ok_or_else(|| {
            BootError(format!(
                "{} ({budget}, device {d}) cannot hold the window KV ({window} blocks of {} \
                 bytes for {} sequences)",
                env::KV_DEVICE_BYTES,
                per_block.window,
                sizing.max_seqs
            ))
        })?;
        let fits = rest / per_block.bank.max(1);
        if fits < needed {
            return Err(BootError(format!(
                "{} ({budget}, device {d}) leaves {fits} bank KV blocks of {} bytes beside the \
                 window KV, fewer than the {needed} one {} sequence needs",
                env::KV_DEVICE_BYTES,
                per_block.bank,
                env::MAX_MODEL_LEN
            )));
        }
        bank = bank.min(fits);
    }
    Ok(DsKvBlocks {
        bank: u32::try_from(bank).expect("capped at i32::MAX"),
        window: u32::try_from(window).expect("capped at i32::MAX"),
    })
}

/// The DeepSeek-V4.1 executor's host-tier block count from `kv_host_bytes`: one count for
/// every group of both devices (each group's tier holds that many block images), so it is
/// `floor(kv_host_bytes / (S_0 + S_1))` (`S_d` as in [`derive_deepseek_kv_blocks`]) and the
/// tier's bytes never exceed the budget. 0 is no tier; a budget under two blocks (the null
/// block and one more) is refused.
pub fn derive_deepseek_host_blocks(
    ds: &DsConfig,
    spec: &ModelSpec,
    kv_host_bytes: u64,
) -> Result<u32, BootError> {
    if kv_host_bytes == 0 {
        return Ok(0);
    }
    let per_block = deepseek_half_block_bytes(ds, spec, Half::Encoder)?
        .total()
        .saturating_add(deepseek_half_block_bytes(ds, spec, Half::Decoder)?.total())
        .max(1);
    let blocks = kv_host_bytes / per_block;
    if blocks < 2 {
        return Err(BootError(format!(
            "{} ({kv_host_bytes}) holds fewer than two host blocks of {per_block} bytes (every \
             KV group of both devices)",
            env::KV_HOST_BYTES
        )));
    }
    Ok(u32::try_from(blocks.min(i32::MAX as u64)).expect("capped"))
}

/// The DeepSeek-V4.1 CUDA executor's configuration from the node's measured one, with no
/// device: one step shape (`MAX_SEQS` × `MAX_BATCHED_TOKENS`), as on the CPU executor; the
/// block counts from the two device budgets ([`derive_deepseek_kv_blocks`]) and the host
/// tier's from `kv_host_bytes` ([`derive_deepseek_host_blocks`]); `DRAFT_TOKENS` drafts;
/// devices [`DEEPSEEK_DEVICES`]. The executor's own preflight runs before the derivation
/// (the model, the draft width against the drafter's slots, the block size against the
/// pooling ratio, the step shape) and again over the derived counts. `graphs` must be
/// `off`: this executor captures no decode graphs.
pub fn deepseek_config(
    ds: &DsConfig,
    sizing: &Sizing,
    cache: &CacheConfig,
    kv_device_bytes: [u64; 2],
    kv_host_bytes: u64,
    graphs: CudaGraphs,
    sampleable_vocab_size: u32,
) -> Result<DsCudaExecutorConfig, BootError> {
    if graphs == CudaGraphs::On {
        return Err(BootError(format!(
            "{} must be off: the DeepSeek-V4.1 cuda executor captures no decode graphs",
            env::CUDA_GRAPHS
        )));
    }
    let mut config = DsCudaExecutorConfig {
        block_size: sizing.kv_block_size,
        num_blocks: 2,
        window_blocks: 2,
        num_state_slots: sizing.max_seqs,
        max_model_len: sizing.max_model_len,
        buckets: vec![Bucket {
            max_seqs: sizing.max_seqs,
            max_tokens: sizing.max_batched_tokens,
        }],
        sampleable_vocab_size,
        devices: DEEPSEEK_DEVICES,
        draft_width: sizing.draft_tokens,
        host_blocks: 0,
        position_tags: false,
        record: false,
        gemm: eidola_engine_cuda::deepseek::gemm::GemmForm::Exact,
    };
    let (_, spec) = DsCudaExecutor::preflight(ds, &config).map_err(refused)?;
    let blocks = derive_deepseek_kv_blocks(ds, &spec, kv_device_bytes, sizing, cache)?;
    config.num_blocks = blocks.bank;
    config.window_blocks = blocks.window;
    config.host_blocks = derive_deepseek_host_blocks(ds, &spec, kv_host_bytes)?;
    DsCudaExecutor::preflight(ds, &config).map_err(refused)?;
    Ok(config)
}

/// The profile the node runs Qwen3.8's executor in: the fast one, the serving mode
/// (`eidola-engine-cuda/AGENTS.md` → Qwen3.8). Its contract is reproducibility between
/// calls whatever shares the batch; the exact profile, equal to the CPU executor bit for
/// bit, is the verification mode.
pub const QWEN_PROFILE: QwenProfile = QwenProfile::Fast;

pub use crate::model::qwen_dims;

/// The Qwen3.8 executor's device pools: every KV group (the target's attention layers
/// and, drafting, the drafter's) `kv_blocks` blocks, and `state_buffers` state buffers,
/// the null block and the zero state among them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QwenPools {
    pub kv_blocks: u32,
    pub state_buffers: u32,
}

/// The Qwen3.8 executor's pools from `kv_device_bytes`. With `B` the block size, `S` =
/// `MAX_SEQS` and `P` = 3 retention points with the prefix cache (else 0):
///
/// * the **state pool** gets `1 + S × (2 + P)` buffers
///   (`eidola_common::engine_deployment::recurrent_state_buffers`): the zero state; per
///   seat its base and the one fresh buffer a step may store for it, which is the serving
///   core's minimum progress; and its `P` retention points' snapshots, as MiMo's sliding
///   pools hold `P` retained windows a seat. Snapshots of finished turns are cache and
///   share the pool, reclaimed least recently used first (one a queued request awaits
///   last);
/// * every **KV group** gets what is left, `floor((kv_device_bytes − state bytes) / K)`
///   blocks, `K` the bytes of one block of every group together
///   (`recurrent_kv_block_bytes`: BF16 K and V of the target's attention layers and,
///   drafting, of the drafter's layer with its boundary tap), less one: every pool also
///   holds a pad block past its count, where a decode rung's padding rows write. It must
///   hold one `MAX_MODEL_LEN` sequence and the null block; it stops at the tables' `i32`
///   range.
///
/// Measured values only,
/// never the device. The least accepted budget is
/// `eidola_common::engine_deployment::cuda_kv_min_bytes` of the shape, kept equal by a
/// test here.
pub fn derive_qwen_pools(
    dims: &HybridDims,
    kv_device_bytes: u64,
    sizing: &Sizing,
    cache: &CacheConfig,
) -> Result<QwenPools, BootError> {
    let overflow = || BootError(format!("{} overflows the KV sizing", env::KV_DEVICE_BYTES));
    let states = recurrent_state_buffers(sizing, cache);
    let state_buffers = u32::try_from(states)
        .ok()
        .filter(|&n| n <= i32::MAX as u32)
        .ok_or_else(overflow)?;
    let state_bytes = states
        .checked_mul(dims.state_image_bytes())
        .ok_or_else(overflow)?;
    let rest = kv_device_bytes.checked_sub(state_bytes).ok_or_else(|| {
        BootError(format!(
            "{} ({kv_device_bytes}) cannot hold the state pool ({states} buffers of {} bytes \
             for {} sequences)",
            env::KV_DEVICE_BYTES,
            dims.state_image_bytes(),
            sizing.max_seqs
        ))
    })?;
    let block = recurrent_kv_block_bytes(dims, sizing).max(1);
    // What fits, less the pad block.
    let blocks = (rest / block).saturating_sub(1);
    let needed = u64::from(sizing.max_model_len).div_ceil(u64::from(sizing.kv_block_size)) + 1;
    if blocks < needed {
        return Err(BootError(format!(
            "{} ({kv_device_bytes}) leaves {blocks} KV blocks of {block} bytes beside the \
             state pool, fewer than the {needed} one {} sequence needs",
            env::KV_DEVICE_BYTES,
            env::MAX_MODEL_LEN
        )));
    }
    Ok(QwenPools {
        kv_blocks: u32::try_from(blocks.min(i32::MAX as u64)).expect("capped"),
        state_buffers,
    })
}

/// The Qwen3.8 executor's host tier from `kv_host_bytes`, split by conversation
/// (`eidola_common::engine_deployment::hybrid_host_pools`): the most KV blocks whose bytes
/// and a state image for every 8,192 positions of them (and the reserved buffer) fit the
/// budget, so the tier never exceeds it. The tier seats no sequence, so it holds none of
/// the device pool's bases or fresh buffers. 0 gives no tier; a budget giving fewer than
/// two blocks (the null block, and one to hold an entry) is refused. The least accepted
/// budget is `eidola_common::engine_deployment::cuda_kv_host_min_bytes`, kept equal by a
/// test here.
pub fn derive_qwen_host_pools(
    dims: &HybridDims,
    kv_host_bytes: u64,
    sizing: &Sizing,
) -> Result<QwenPools, BootError> {
    let (kv_blocks, state_buffers) = host_tier(
        recurrent_kv_block_bytes(dims, sizing),
        dims.state_image_bytes(),
        kv_host_bytes,
        sizing,
    )?;
    Ok(QwenPools {
        kv_blocks,
        state_buffers,
    })
}

/// A hybrid model's host tier as `(kv_blocks, state_buffers)`, `(0, 0)` for none
/// ([`derive_qwen_host_pools`]).
fn host_tier(
    block: u64,
    image: u64,
    kv_host_bytes: u64,
    sizing: &Sizing,
) -> Result<(u32, u32), BootError> {
    if kv_host_bytes == 0 {
        return Ok((0, 0));
    }
    let (blocks, states) =
        hybrid_host_pools(sizing, block, image, kv_host_bytes).ok_or_else(|| {
            BootError(format!(
                "{} ({kv_host_bytes}) gives the host tier fewer than two KV blocks with their \
             state buffers",
                env::KV_HOST_BYTES
            ))
        })?;
    let cap = |x: u64| u32::try_from(x.min(i32::MAX as u64)).expect("capped");
    Ok((cap(blocks), cap(states)))
}

/// The Qwen3.8 CUDA executor's configuration from the node's measured one, with no device:
/// one step shape (`MAX_SEQS` × `MAX_BATCHED_TOKENS`), as on the CPU executor; the pools
/// from the device budget ([`derive_qwen_pools`]) and the host tier's
/// ([`derive_qwen_host_pools`]); `DRAFT_TOKENS` drafts from the model's MTP layer; the
/// live state strategy; `graphs` as configured: with `on`, construction captures a graph
/// for every rung of the decode ladders of that one step shape (draft width 0, and
/// `DRAFT_TOKENS` when drafting), and uniform decode steps replay them. A checkpoint the
/// executor has no kernels for is refused first (`eidola_engine_cuda::qwen::check_supported`:
/// Qwen3.5's BF16 weights and tied head).
#[allow(clippy::too_many_arguments)]
pub fn qwen_config(
    qwen: &QwenConfig,
    sizing: &Sizing,
    cache: &CacheConfig,
    kv_device_bytes: u64,
    kv_host_bytes: u64,
    graphs: CudaGraphs,
    sampleable_vocab_size: u32,
) -> Result<QwenCudaExecutorConfig, BootError> {
    // Qwen3.5's BF16 weights and tied head have no kernels here: the cpu executor serves
    // them.
    eidola_engine_cuda::qwen::check_supported(qwen).map_err(refused)?;
    crate::check_qwen_drafter(sizing, qwen.mtp_layers)?;
    let dims = qwen_dims(qwen);
    let pools = derive_qwen_pools(&dims, kv_device_bytes, sizing, cache)?;
    let host = derive_qwen_host_pools(&dims, kv_host_bytes, sizing)?;
    Ok(QwenCudaExecutorConfig {
        block_size: sizing.kv_block_size,
        num_blocks: pools.kv_blocks,
        host_blocks: host.kv_blocks,
        state_buffers: pools.state_buffers,
        host_state_buffers: host.state_buffers,
        num_state_slots: sizing.max_seqs,
        max_model_len: sizing.max_model_len,
        buckets: vec![Bucket {
            max_seqs: sizing.max_seqs,
            max_tokens: sizing.max_batched_tokens,
        }],
        draft_tokens: sizing.draft_tokens,
        sampleable_vocab_size,
        strategy: StateStrategy::Live,
        graphs,
    })
}

/// The profile the node runs Qwen4's executor in, as Qwen3.8's ([`QWEN_PROFILE`]): the
/// fast profile, its dense linears and experts on CUTLASS and its attention on FA2, held
/// to batch and chunk invariance rather than to the CPU executor's bits.
pub const QWEN4_PROFILE: QwenProfile = QwenProfile::Fast;

// A declared cached prefix (a multiple of the quantum) is a grid point of the chunked
// spans, so rounding a request's regeneration point down to a boundary its chunked spans
// can stop at never drops below it.
const _: () = assert!(
    eidola_common::engine_protocol::CACHED_PREFIX_QUANTUM
        .is_multiple_of(eidola_engine_cuda::qwen4::gdn_chunk::CHUNK)
);

pub use crate::model::qwen4_dims;

/// The Qwen4 executor's device pools: every KV group (the target's attention layers and,
/// drafting, the drafter's) `kv_blocks` blocks, and `state_buffers` state buffers, the null
/// block and the zero state among them.
pub type Qwen4Pools = QwenPools;

/// The Qwen4 executor's pools from `kv_device_bytes`, by Qwen3.8's rule
/// ([`derive_qwen_pools`]) with Qwen4's numbers. With `B` the block size, `k` =
/// `DRAFT_TOKENS` and `S` = `MAX_SEQS`:
///
/// * every **KV group** gets `n` blocks, `K` the bytes of one block of every group together
///   (`sparse_moe_kv_block_bytes`: BF16 K and V of the target's attention layers and their
///   indexer keys and, drafting, the drafter's layer the same way with its boundary tap),
///   and holds the pad blocks past its count where a decode rung's padding rows write
///   (`sparse_moe_pad_blocks`, `(2k + 1) / B + 1`). The count must hold one
///   `MAX_MODEL_LEN` sequence and the null block; it stops at the tables' `i32` range;
/// * the **state pool** gets `1 + S + max(S / 4, 16, n · B / 8192)` buffers
///   (`eidola_common::engine_deployment::sparse_moe_state_buffers`): the zero state, a base
///   per seat, and a margin shared by every seat for the fresh buffers a step writes when a
///   cache entry holds a base and for the prefix cache's snapshots, reclaimed least recently
///   used first (one a queued request awaits last), growing with the KV the cache holds;
/// * `n` is the most blocks for which both fit the budget
///   (`eidola_common::engine_deployment::sparse_moe_device_pools`).
///
/// Measured values only, never the device. The least accepted budget is
/// `eidola_common::engine_deployment::cuda_kv_min_bytes` of the shape, kept equal by a
/// test here.
pub fn derive_qwen4_pools(
    dims: &SparseMoeDims,
    kv_device_bytes: u64,
    sizing: &Sizing,
) -> Result<Qwen4Pools, BootError> {
    let overflow = || BootError(format!("{} overflows the KV sizing", env::KV_DEVICE_BYTES));
    let (blocks, states) =
        sparse_moe_device_pools(dims, sizing, kv_device_bytes).ok_or_else(|| {
            let states = sparse_moe_state_buffers(sizing, 0);
            BootError(format!(
                "{} ({kv_device_bytes}) cannot hold the state pool ({states} buffers of {} \
                 bytes for {} sequences)",
                env::KV_DEVICE_BYTES,
                dims.state_image_bytes(),
                sizing.max_seqs
            ))
        })?;
    let state_buffers = u32::try_from(states)
        .ok()
        .filter(|&n| n <= i32::MAX as u32)
        .ok_or_else(overflow)?;
    let block = sparse_moe_kv_block_bytes(dims, sizing).max(1);
    let needed = u64::from(sizing.max_model_len).div_ceil(u64::from(sizing.kv_block_size)) + 1;
    if blocks < needed {
        return Err(BootError(format!(
            "{} ({kv_device_bytes}) leaves {blocks} KV blocks of {block} bytes beside the \
             state pool, fewer than the {needed} one {} sequence needs",
            env::KV_DEVICE_BYTES,
            env::MAX_MODEL_LEN
        )));
    }
    Ok(Qwen4Pools {
        kv_blocks: u32::try_from(blocks.min(i32::MAX as u64)).expect("capped"),
        state_buffers,
    })
}

/// The Qwen4 executor's host tier from `kv_host_bytes`, by Qwen3.8's rule
/// ([`derive_qwen_host_pools`]): split by conversation, a state image for every 8,192
/// positions of its KV. The least accepted budget is
/// `eidola_common::engine_deployment::cuda_kv_host_min_bytes`, kept equal by a test here.
pub fn derive_qwen4_host_pools(
    dims: &SparseMoeDims,
    kv_host_bytes: u64,
    sizing: &Sizing,
) -> Result<Qwen4Pools, BootError> {
    let (kv_blocks, state_buffers) = host_tier(
        sparse_moe_kv_block_bytes(dims, sizing),
        dims.state_image_bytes(),
        kv_host_bytes,
        sizing,
    )?;
    Ok(Qwen4Pools {
        kv_blocks,
        state_buffers,
    })
}

/// Why the node serves Qwen4 with the serial recurrence throughout instead of chunked
/// prompt spans, or `None` when it runs them: they need the fast profile, a model of the
/// chunked forward's DeltaNet widths, and a sizing whose blocks of at least two positions
/// divide the 64-position chunk and whose step and prefill chunk each hold a chunk (the
/// engine's conditions on a chunk grid).
pub fn qwen4_serial_reason(qwen4: &Qwen4Config, sizing: &Sizing) -> Option<String> {
    let grid = eidola_engine_cuda::qwen4::gdn_chunk::CHUNK;
    if QWEN4_PROFILE != QwenProfile::Fast {
        return Some("the exact profile".into());
    }
    if !chunked_widths(qwen4) {
        return Some("the model's DeltaNet widths are not the chunked forward's".into());
    }
    if sizing.kv_block_size < 2 || !grid.is_multiple_of(sizing.kv_block_size) {
        return Some(format!(
            "{} ({}) does not divide the {grid}-position chunk in blocks of two or more",
            env::KV_BLOCK_SIZE,
            sizing.kv_block_size
        ));
    }
    if sizing.max_batched_tokens < grid || sizing.max_prefill_chunk < grid {
        return Some(format!(
            "{} ({}) or {} ({}) is under the {grid}-position chunk",
            env::MAX_BATCHED_TOKENS,
            sizing.max_batched_tokens,
            env::MAX_PREFILL_CHUNK,
            sizing.max_prefill_chunk
        ));
    }
    None
}

/// The Qwen4 CUDA executor's configuration from the node's measured one, with no device:
/// one step shape (`MAX_SEQS` × `MAX_BATCHED_TOKENS`), as on the CPU executor; the pools
/// from the device budget ([`derive_qwen4_pools`]) and the host tier's
/// ([`derive_qwen4_host_pools`]); `DRAFT_TOKENS` drafts from the model's MTP layer; the live
/// state strategy; the model's split BF16 projections; decode graphs as `graphs` says (the
/// device must capture them, which the executor checks); the chunked prompt spans with the
/// serial recurrence overlapping them unless [`qwen4_serial_reason`] gives a reason not
/// to, which it logs. A block size that is not a whole number of the indexer's
/// groups is refused here, as the executor would.
#[allow(clippy::too_many_arguments)]
pub fn qwen4_config(
    qwen4: &Qwen4Config,
    sizing: &Sizing,
    kv_device_bytes: u64,
    kv_host_bytes: u64,
    graphs: CudaGraphs,
    sampleable_vocab_size: u32,
) -> Result<Qwen4CudaExecutorConfig, BootError> {
    crate::check_qwen_drafter(sizing, qwen4.mtp_layers)?;
    let group = qwen4.indexer.group as u32;
    if !sizing.kv_block_size.is_multiple_of(group) {
        return Err(BootError(format!(
            "{} ({}) must be a multiple of the indexer's group {group}",
            env::KV_BLOCK_SIZE,
            sizing.kv_block_size
        )));
    }
    let dims = qwen4_dims(qwen4);
    let serial = qwen4_serial_reason(qwen4, sizing);
    if let Some(reason) = &serial {
        tracing::info!(
            reason,
            "Qwen4 serves with the serial DeltaNet recurrence throughout"
        );
    }
    let hybrid = serial.is_none();
    let pools = derive_qwen4_pools(&dims, kv_device_bytes, sizing)?;
    let host = derive_qwen4_host_pools(&dims, kv_host_bytes, sizing)?;
    Ok(Qwen4CudaExecutorConfig {
        block_size: sizing.kv_block_size,
        num_blocks: pools.kv_blocks,
        host_blocks: host.kv_blocks,
        state_buffers: pools.state_buffers,
        host_state_buffers: host.state_buffers,
        num_state_slots: sizing.max_seqs,
        max_model_len: sizing.max_model_len,
        buckets: vec![Bucket {
            max_seqs: sizing.max_seqs,
            max_tokens: sizing.max_batched_tokens,
        }],
        draft_tokens: sizing.draft_tokens,
        sampleable_vocab_size,
        strategy: StateStrategy::Live,
        bf16_splits: BF16_SPLITS.to_vec(),
        graphs,
        record: false,
        span_hybrid: hybrid,
        dn_overlap: hybrid,
    })
}

/// The most step scratch the Qwen4 executor of `config` holds in [`QWEN4_PROFILE`] on a
/// device of `sm_count` SMs: the executor's own bound
/// (`eidola_engine_cuda::qwen4::executor::scratch_bound`), from the functions it sizes its
/// scratch with.
pub fn qwen4_scratch_bound(
    qwen4: &Qwen4Config,
    config: &Qwen4CudaExecutorConfig,
    sm_count: u32,
) -> Result<ScratchBound, BootError> {
    let workspace = eidola_engine_cuda::cutlass::grouped::workspace_bytes(sm_count);
    scratch_bound(
        qwen4,
        config,
        QWEN4_PROFILE,
        usize::try_from(workspace).unwrap_or(usize::MAX),
    )
    .map_err(refused)
}

/// Refuses a KV budget that, beside the executor's step scratch at its bound (`scratch`),
/// is not less than the device's memory (`total`).
fn check_qwen4_scratch(kv_device_bytes: u64, scratch: u64, total: u64) -> Result<(), BootError> {
    if kv_device_bytes.saturating_add(scratch) >= total {
        return Err(BootError(format!(
            "{} ({kv_device_bytes}) and the executor's step scratch ({scratch} bytes at \
             most) are not less than the device's memory ({total} bytes)",
            env::KV_DEVICE_BYTES
        )));
    }
    Ok(())
}

/// Opens GPU `ordinal` with the Qwen4 kernel images of `profile`, each checked against the
/// compiled-in manifest (`eidola_engine_cuda::qwen4::cuda::open_profile`): in the fast
/// profile with its CUTLASS GEMMs and FA2.
pub fn open_qwen4(
    ordinal: usize,
    dir: &KernelDir,
    profile: QwenProfile,
) -> Result<eidola_engine_cuda::qwen4::cuda::CudaDevice, String> {
    eidola_engine_cuda::qwen4::cuda::open_profile(ordinal, dir, profile).map_err(|e| e.to_string())
}

/// The profile the node runs Muse's executor in: the fast one, the serving mode, whose
/// contract is reproducibility between calls whatever shares the batch.
pub const MUSE_PROFILE: QwenProfile = QwenProfile::Fast;

pub use crate::model::muse_dims;

/// The Muse executor's pools, on the device or in the host tier: the global group's blocks,
/// and the sliding group's and, drafting, the drafter's, each with its null block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MusePools {
    pub global: u32,
    pub window: u32,
}

impl MusePools {
    /// Counts the shared rules keep within the tables' `i32` range for the global pool,
    /// which the windowed ones may pass only where a budget could not hold them.
    fn of((global, window): (u64, u64), name: &str) -> Result<Self, BootError> {
        let n = |x: u64| {
            (i32::try_from(x).ok())
                .map(i32::cast_unsigned)
                .ok_or_else(|| BootError(format!("{name} overflows the KV sizing")))
        };
        Ok(MusePools {
            global: n(global)?,
            window: n(window)?,
        })
    }
}

/// The Muse executor's device pools from `kv_device_bytes`
/// (`eidola_common::engine_deployment::shared_windows_device_pools`): each windowed pool
/// holds what every running sequence may need at once and, with the prefix cache, a set of
/// blocks for each 16,384 positions of the global pool, which gets the rest. The global
/// pool must hold one `MAX_MODEL_LEN` sequence. The least accepted budget is
/// `eidola_common::engine_deployment::cuda_kv_min_bytes`.
pub fn derive_muse_pools(
    dims: &SharedWindowDims,
    kv_device_bytes: u64,
    sizing: &Sizing,
    cache: &CacheConfig,
) -> Result<MusePools, BootError> {
    let pools =
        shared_windows_device_pools(dims, sizing, cache, kv_device_bytes).ok_or_else(|| {
            BootError(format!(
                "{} ({kv_device_bytes}) cannot hold one {} sequence beside the windows of {} \
                 running ones",
                env::KV_DEVICE_BYTES,
                env::MAX_MODEL_LEN,
                sizing.max_seqs
            ))
        })?;
    MusePools::of(pools, env::KV_DEVICE_BYTES)
}

/// The Muse executor's host tier from `kv_host_bytes`, split by conversation as the device
/// pools' share is (`eidola_common::engine_deployment::shared_windows_host_pools`). 0 gives
/// no tier, and a budget that cannot hold one conversation of 16,384 positions is refused.
/// The least accepted budget is
/// `eidola_common::engine_deployment::cuda_kv_host_min_bytes`.
pub fn derive_muse_host_pools(
    dims: &SharedWindowDims,
    kv_host_bytes: u64,
    sizing: &Sizing,
) -> Result<MusePools, BootError> {
    if kv_host_bytes == 0 {
        return Ok(MusePools {
            global: 0,
            window: 0,
        });
    }
    let block = SharedWindowBlockBytes::of(dims, sizing);
    let pools = shared_windows_host_pools(dims, sizing, block, kv_host_bytes).ok_or_else(|| {
        BootError(format!(
            "{} ({kv_host_bytes}) cannot hold a conversation of {POSITIONS_PER_WINDOW_SET} \
             positions; 0 is no host tier",
            env::KV_HOST_BYTES
        ))
    })?;
    MusePools::of(pools, env::KV_HOST_BYTES)
}

/// The Muse CUDA executor's configuration from the node's measured one, with no device: one
/// step shape (`MAX_SEQS` x `MAX_BATCHED_TOKENS`); the pools from the device budget
/// ([`derive_muse_pools`]) and the host tier's ([`derive_muse_host_pools`]); `DRAFT_TOKENS`
/// drafts from `drafter`, whose width follows the load by `draft_steps`; graphs as
/// configured. Refuses drafting without a drafter, and more drafts than its block holds.
/// Logs a global pool that leaves a seat fewer positions than a cached conversation is
/// sized for, which serves, but preempts when every seat holds a long one.
#[allow(clippy::too_many_arguments)]
pub fn muse_config(
    muse: &MuseConfig,
    drafter: Option<&DrafterConfig>,
    sizing: &Sizing,
    draft_steps: Option<&DraftSteps>,
    cache: &CacheConfig,
    kv_device_bytes: u64,
    kv_host_bytes: u64,
    graphs: CudaGraphs,
    sampleable_vocab_size: u32,
) -> Result<MuseCudaExecutorConfig, BootError> {
    let widest = drafter.map_or(0, |d| d.block_size.saturating_sub(1));
    if sizing.draft_tokens as usize > widest {
        return Err(BootError(format!(
            "{} ({}) is more than the {widest} tokens the loaded drafter drafts",
            env::DRAFT_TOKENS,
            sizing.draft_tokens
        )));
    }
    let dims = muse_dims(muse, drafter);
    let pools = derive_muse_pools(&dims, kv_device_bytes, sizing, cache)?;
    let host = derive_muse_host_pools(&dims, kv_host_bytes, sizing)?;
    let a_seat = u64::from(pools.global - 1) * u64::from(sizing.kv_block_size)
        / u64::from(sizing.max_seqs.max(1));
    if a_seat < POSITIONS_PER_WINDOW_SET {
        tracing::warn!(
            a_seat,
            "the global KV pool holds few positions a seat: a full node will preempt long \
             sequences"
        );
    }
    Ok(MuseCudaExecutorConfig {
        block_size: sizing.kv_block_size,
        num_blocks: pools.global,
        window_blocks: pools.window,
        host_blocks: host.global,
        window_host_blocks: host.window,
        num_state_slots: sizing.max_seqs,
        max_model_len: sizing.max_model_len,
        buckets: vec![Bucket {
            max_seqs: sizing.max_seqs,
            max_tokens: sizing.max_batched_tokens,
        }],
        draft_tokens: sizing.draft_tokens,
        draft_steps: draft_steps.cloned(),
        sampleable_vocab_size,
        window_split: None,
        decode_launch: Some(DECODE_LAUNCH),
        graphs,
    })
}

/// Refuses a KV budget that does not fit a device of `total` bytes beside the weights and
/// what the executor takes for its steps, at the widest draft
/// (`eidola_common::engine_deployment::cuda_device_reserve_bytes`): the executor would fail
/// while it loads or serves. The same sum as the sizing aid's
/// (`engine_deployment::check_fits`).
pub fn check_muse_device(
    dims: &SharedWindowDims,
    sizing: &Sizing,
    kv_device_bytes: u64,
    total: u64,
) -> Result<(), BootError> {
    let shape = Shape {
        mtp_layers: sizing.draft_tokens,
        output_bytes_per_token: 0,
        memory: MemoryModel::SharedWindows(*dims),
    };
    let weights = device_weights_bytes(&shape, sizing).unwrap_or(0);
    let reserve = cuda_device_reserve_bytes(&shape, sizing);
    let needed = kv_device_bytes
        .saturating_add(weights)
        .saturating_add(reserve);
    if needed > total {
        return Err(BootError(format!(
            "{} ({kv_device_bytes}), the weights ({weights}) and the executor's working memory \
             ({reserve}) need {needed} bytes, more than the GPU's {total}",
            env::KV_DEVICE_BYTES
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use eidola_common::architecture::{MemoryModel, Shape, UniformKvGroup};
    use eidola_engine::spec::KvRole;

    fn group(attention: AttentionKind, layers: u32, heads: u32) -> KvGroupSpec {
        KvGroupSpec {
            name: "g".into(),
            role: KvRole::Target,
            attention,
            num_layers: layers,
            num_kv_heads: heads,
            head_dim_qk: 192,
            head_dim_v: 128,
            num_blocks: 2,
            host_blocks: 0,
            ratio: 1,
            device: 0,
            coverage: eidola_engine::spec::Coverage::All,
        }
    }

    /// Flash's groups with `k` draft depths: a drafter group of `k` MTP layers × 8
    /// heads after the target groups.
    fn flash_drafting(k: u32) -> ModelSpec {
        let mut spec = flash();
        if k > 0 {
            spec.kv_groups.push(KvGroupSpec {
                role: KvRole::Drafter,
                ..group(AttentionKind::Sliding { window: 128 }, k, 8)
            });
            spec.max_draft_tokens = k;
        }
        spec
    }

    /// Flash's two groups: 9 global layers × 4 KV heads, 39 sliding layers × 8 heads.
    fn flash() -> ModelSpec {
        ModelSpec {
            vocab_size: 152_576,
            sampleable_vocab_size: 151_675,
            block_size: 16,
            max_model_len: 4096,
            kv_groups: vec![
                group(AttentionKind::Full, 9, 4),
                group(AttentionKind::Sliding { window: 128 }, 39, 8),
            ],
            max_draft_tokens: 0,
            draft_steps: None,
            num_state_slots: 8,
            buckets: vec![Bucket {
                max_seqs: 8,
                max_tokens: 512,
            }],
            window_chain: None,
            token_history: 0,
            state: None,
        }
    }

    fn sizing() -> Sizing {
        Sizing {
            kv_block_size: 16,
            max_model_len: 4096,
            max_seqs: 8,
            max_batched_tokens: 512,
            max_prefill_chunk: 512,
            draft_tokens: 0,
            max_requests: 16,
        }
    }

    fn cache(enabled: bool) -> CacheConfig {
        CacheConfig {
            enabled,
            idle_ttl_secs: 900,
            max_age_secs: 7200,
        }
    }

    /// The host tier takes the device pools' mix scaled to its budget, its bytes never
    /// past the budget; 0 is none, and too small a budget is refused.
    #[test]
    fn host_blocks_scale_the_device_mix_to_the_budget() {
        let hidden = 4096;
        for k in [0u32, 3] {
            let spec = flash_drafting(k);
            let s = Sizing {
                draft_tokens: k,
                ..sizing()
            };
            let device = derive_kv_blocks(&spec, hidden, 8 << 30, &s, &cache(true)).unwrap();
            assert_eq!(
                derive_host_blocks(&spec, hidden, 0, &s, &device).unwrap(),
                KvBlocks::default()
            );
            let bytes = |b: &KvBlocks| -> u64 {
                spec.kv_groups
                    .iter()
                    .map(|g| {
                        let n = match (g.attention, g.role) {
                            (AttentionKind::Full, _) => b.global,
                            (_, KvRole::Target) => b.sliding,
                            (_, KvRole::Drafter) => b.drafter,
                        };
                        u64::from(n) * group_block_bytes(g, &s, hidden).unwrap()
                    })
                    .sum()
            };
            let on_device = bytes(&device);
            for budget in [on_device, 3 * on_device, 64 << 30, (64 << 30) + 12345] {
                let host = derive_host_blocks(&spec, hidden, budget, &s, &device).unwrap();
                assert!(bytes(&host) <= budget, "k {k} budget {budget}");
                // Each group's share follows the device's, within a block.
                let ratio = budget as f64 / on_device as f64;
                for (h, d) in [
                    (host.global, device.global),
                    (host.sliding, device.sliding),
                    (host.drafter, device.drafter),
                ] {
                    let want = f64::from(d) * ratio;
                    assert!((f64::from(h) - want).abs() <= 1.0, "{h} vs {want}");
                }
                assert_eq!(host.drafter == 0, k == 0);
            }
            assert_eq!(
                derive_host_blocks(&spec, hidden, on_device, &s, &device).unwrap(),
                device
            );
            let e = derive_host_blocks(&spec, hidden, 1 << 20, &s, &device).unwrap_err();
            assert!(e.0.contains(env::KV_HOST_BYTES), "{e}");
        }
    }

    #[test]
    fn kv_blocks_follow_the_documented_rule() {
        // Block bytes: 16 positions × layers × heads × (192 + 128) × 2 bytes.
        let global_bytes = 16 * 9 * 4 * 320 * 2u64;
        let sliding_bytes = 16 * 39 * 8 * 320 * 2u64;
        // R = ceil(127 / 16) + 1 = 9; per sequence (1 + 3) × 9 + 1 = 37 with the cache.
        let sliding = 1 + 8 * 37 + 512 / 16;
        let budget = 40 << 30;
        let blocks = derive_kv_blocks(&flash(), 4096, budget, &sizing(), &cache(true)).unwrap();
        assert_eq!(blocks.sliding, sliding as u32);
        // Each pool holds one pad block past its count.
        assert_eq!(
            u64::from(blocks.global),
            (budget - (sliding + 1) * sliding_bytes) / global_bytes - 1
        );
        // Every derived byte, pad blocks included, fits the budget.
        assert!(
            (u64::from(blocks.global) + 1) * global_bytes
                + (u64::from(blocks.sliding) + 1) * sliding_bytes
                <= budget
        );

        // No retention without the cache: (1 + 0) × 9 + 1 = 10 per sequence.
        let blocks = derive_kv_blocks(&flash(), 4096, budget, &sizing(), &cache(false)).unwrap();
        assert_eq!(blocks.sliding, 1 + 8 * 10 + 32);
        assert_eq!(blocks.drafter, 0);

        // Drafting three tokens: the drafter group gets the sliding count, each block 16
        // positions × 3 depths × 8 heads × (192 + 128) × 2 bytes and a tap of 3 × 4,096
        // f32; the global pool what is left.
        let drafter_bytes = 16 * 3 * 8 * 320 * 2 + 3 * 4096 * 4u64;
        let drafting = Sizing {
            draft_tokens: 3,
            ..sizing()
        };
        let blocks =
            derive_kv_blocks(&flash_drafting(3), 4096, budget, &drafting, &cache(true)).unwrap();
        assert_eq!(
            (blocks.sliding, blocks.drafter),
            (sliding as u32, sliding as u32)
        );
        assert_eq!(
            u64::from(blocks.global),
            (budget - (sliding + 1) * (sliding_bytes + drafter_bytes)) / global_bytes - 1
        );
    }

    #[test]
    fn a_budget_that_cannot_hold_one_sequence_is_refused() {
        // The sliding count plus its pad block.
        let sliding_bytes = (1 + 8 * 37 + 32 + 1) * 16 * 39 * 8 * 320 * 2u64;
        let global_bytes = 16 * 9 * 4 * 320 * 2u64;
        // One 4096-token sequence needs 256 blocks plus the null block, and the pool
        // its pad block.
        let enough = sliding_bytes + 258 * global_bytes;
        let blocks = derive_kv_blocks(&flash(), 4096, enough, &sizing(), &cache(true)).unwrap();
        assert_eq!(blocks.global, 257);
        let e = derive_kv_blocks(&flash(), 4096, enough - 1, &sizing(), &cache(true)).unwrap_err();
        assert!(e.0.contains(env::KV_DEVICE_BYTES), "{e}");
        assert!(e.0.contains(env::MAX_MODEL_LEN), "{e}");
        // Not even the sliding windows fit.
        let e = derive_kv_blocks(&flash(), 4096, sliding_bytes - 1, &sizing(), &cache(true))
            .unwrap_err();
        assert!(e.0.contains("sliding"), "{e}");
    }

    /// The device reserve counts split attention's partial rows as the executor
    /// sizes them, from the node's one bucket.
    #[test]
    fn the_reserved_partial_rows_are_the_executors() {
        for (seats, step) in [(1u32, 4u32), (8, 512), (64, 8192), (1024, 2048)] {
            for draft in 0..=3u32 {
                for len in [1u32, 1024, 1025, 131_072, 1 << 20] {
                    let sizing = Sizing {
                        max_seqs: seats,
                        max_batched_tokens: step,
                        max_model_len: len,
                        draft_tokens: draft,
                        ..sizing()
                    };
                    let bucket = Bucket {
                        max_seqs: seats,
                        max_tokens: step,
                    };
                    assert_eq!(
                        u64::from(
                            eidola_engine_cuda::mimo::executor::split_partial_rows(
                                bucket, draft, len
                            )
                            .unwrap()
                        ),
                        eidola_common::engine_deployment::split_partial_rows(&sizing),
                        "{sizing:?}"
                    );
                }
            }
        }
    }

    /// The sizing aid holds a deployment's budget to
    /// `cuda_kv_min_bytes`; it is exactly the least this derivation accepts, across
    /// block sizes, seats, step sizes, the cache switch and the draft width.
    #[test]
    fn the_shared_minimum_is_the_derivations() {
        use eidola_common::architecture::MIMO_V26_FLASH;
        use eidola_common::engine_deployment::cuda_kv_min_bytes;
        for block in [1, 16, 64, 1024] {
            for (seats, step) in [(1, 4), (8, 512), (64, 8192)] {
                for (enabled, draft) in [(false, 0), (true, 0), (false, 1), (true, 3)] {
                    let sizing = Sizing {
                        kv_block_size: block,
                        max_seqs: seats,
                        max_batched_tokens: step,
                        max_prefill_chunk: step,
                        draft_tokens: draft,
                        ..sizing()
                    };
                    let mut spec = flash_drafting(draft);
                    spec.block_size = block;
                    let min = cuda_kv_min_bytes(&MIMO_V26_FLASH, &sizing, &cache(enabled));
                    let at = (block, seats, step, enabled, draft);
                    derive_kv_blocks(&spec, 4096, min, &sizing, &cache(enabled))
                        .unwrap_or_else(|e| panic!("{at:?}: {e}"));
                    assert!(
                        derive_kv_blocks(&spec, 4096, min - 1, &sizing, &cache(enabled)).is_err(),
                        "{at:?}"
                    );
                }
            }
        }
    }

    /// The sizing aid holds a deployment's non-zero host tier to
    /// `cuda_kv_host_min_bytes`; it is exactly the least the host derivation accepts
    /// for the device pools the same configuration derives, across block sizes, seats,
    /// step sizes, the draft width and device budgets.
    #[test]
    fn the_shared_host_minimum_is_the_derivations() {
        use eidola_common::architecture::MIMO_V26_FLASH;
        use eidola_common::engine_deployment::{cuda_kv_host_min_bytes, cuda_kv_min_bytes};
        for block in [1, 16, 64, 1024] {
            for (seats, step) in [(1, 4), (8, 512), (64, 8192)] {
                for draft in [0, 1, 3] {
                    let sizing = Sizing {
                        kv_block_size: block,
                        max_seqs: seats,
                        max_batched_tokens: step,
                        max_prefill_chunk: step,
                        draft_tokens: draft,
                        ..sizing()
                    };
                    let mut spec = flash_drafting(draft);
                    spec.block_size = block;
                    let least = cuda_kv_min_bytes(&MIMO_V26_FLASH, &sizing, &cache(true));
                    for device_bytes in [least, least + 12_345, 3 * least, 200 << 30] {
                        let at = (block, seats, step, draft, device_bytes);
                        let device =
                            derive_kv_blocks(&spec, 4096, device_bytes, &sizing, &cache(true))
                                .unwrap_or_else(|e| panic!("{at:?}: {e}"));
                        let min = cuda_kv_host_min_bytes(
                            &MIMO_V26_FLASH,
                            &sizing,
                            &cache(true),
                            device_bytes,
                        );
                        let host = derive_host_blocks(&spec, 4096, min, &sizing, &device)
                            .unwrap_or_else(|e| panic!("{at:?}: {e}"));
                        assert!(
                            host.global.min(host.sliding) >= 2 && (draft == 0 || host.drafter >= 2),
                            "{at:?}: {host:?}"
                        );
                        assert!(
                            derive_host_blocks(&spec, 4096, min - 1, &sizing, &device).is_err(),
                            "{at:?}"
                        );
                    }
                }
            }
        }
    }

    /// The host and device bounds count `kv_groups(DRAFT_TOKENS)` block tables;
    /// an executor reporting another count is refused rather than undercounted.
    #[test]
    fn the_group_count_is_the_accounted_one() {
        let drafting = Sizing {
            draft_tokens: 3,
            ..sizing()
        };
        let budget = u64::MAX;
        derive_kv_blocks(&flash_drafting(3), 4096, budget, &drafting, &cache(true)).unwrap();
        let e = derive_kv_blocks(&flash_drafting(3), 4096, budget, &sizing(), &cache(true))
            .unwrap_err();
        assert!(e.0.contains("3 KV groups"), "{e}");
        let e = derive_kv_blocks(&flash(), 4096, budget, &drafting, &cache(true)).unwrap_err();
        assert!(e.0.contains("2 KV groups"), "{e}");
    }

    #[test]
    fn global_blocks_stop_at_the_tables_index_range() {
        let blocks = derive_kv_blocks(&flash(), 4096, u64::MAX, &sizing(), &cache(true)).unwrap();
        assert_eq!(blocks.global, i32::MAX as u32);
    }

    /// The model crate's tiny DeepSeek-V4.1 configuration (pooling ratio 2, a drafter).
    fn deepseek_tiny() -> DsConfig {
        DsConfig::from_file(
            &Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../eidola-engine-model/tests/fixtures/deepseek_tiny/config.json"),
        )
        .unwrap()
    }

    /// The released DeepSeek-V4.1-Flash configuration (the chat crate's copy of its
    /// `config.json`).
    fn deepseek_released() -> DsConfig {
        DsConfig::from_file(
            &Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../eidola-engine-chat/tests/fixtures/deepseek/config.json"),
        )
        .unwrap()
    }

    fn ds_sizing(draft_tokens: u32) -> Sizing {
        Sizing {
            max_model_len: 64,
            max_seqs: 2,
            max_batched_tokens: 32,
            max_prefill_chunk: 32,
            draft_tokens,
            ..sizing()
        }
    }

    /// The executor's spec under `sizing`, and the bytes of one block of every group on
    /// each device, banks and windows apart, summed from the executor's own block layouts.
    fn ds_spec(ds: &DsConfig, sizing: &Sizing) -> (ModelSpec, [DsBlockBytes; 2]) {
        let config = deepseek_config(
            ds,
            sizing,
            &cache(true),
            [u64::MAX; 2],
            0,
            CudaGraphs::Off,
            90,
        )
        .unwrap();
        let (_, spec) = DsCudaExecutor::preflight(ds, &config).unwrap();
        let per = |half| {
            let mut bytes = DsBlockBytes::default();
            for g in eidola_engine_cuda::deepseek::executor::geometry(ds, &spec, half).unwrap() {
                match spec.kv_groups[g.global as usize].attention {
                    AttentionKind::Full => bytes.bank += g.block_bytes() as u64,
                    AttentionKind::Sliding { .. } => bytes.window += g.block_bytes() as u64,
                }
            }
            bytes
        };
        let per_block = [per(Half::Encoder), per(Half::Decoder)];
        (spec, per_block)
    }

    /// The dev model's KV groups in the shared contract's terms (the model crate's tiny
    /// configuration: a 32-wide entry, 35-byte bank entries and 33-byte window entries;
    /// one pooled source at ratio 2 and four window layers on device 0; one bank layer,
    /// four window layers and the drafter's three on device 1).
    const DEV_GROUPS: [&[UniformKvGroup]; 2] = [
        &[
            UniformKvGroup {
                layers: 1,
                ratio: 2,
                entry_bytes: 35,
                window: false,
                drafter: false,
            },
            UniformKvGroup {
                layers: 4,
                ratio: 1,
                entry_bytes: 33,
                window: true,
                drafter: false,
            },
        ],
        &[
            UniformKvGroup {
                layers: 1,
                ratio: 1,
                entry_bytes: 35,
                window: false,
                drafter: false,
            },
            UniformKvGroup {
                layers: 4,
                ratio: 1,
                entry_bytes: 33,
                window: true,
                drafter: false,
            },
            UniformKvGroup {
                layers: 3,
                ratio: 1,
                entry_bytes: 33,
                window: true,
                drafter: true,
            },
        ],
    ];

    /// The sizing aid holds a DeepSeek-V4.1 deployment's per-device budgets
    /// to `cuda_kv_min_bytes` and its host tier to the devices' `cuda_kv_host_min_bytes`
    /// summed. Over the released configuration (the shared `DEEPSEEK_V41_FLASH` shapes)
    /// and the dev model's (`DEV_GROUPS`, window 48), across block sizes, context lengths,
    /// seats, step sizes, the cache switch and every draft width a deployment can set: the
    /// shared block bytes are the executor's, bank and window alike, the shared window
    /// count is the derivation's, the derivation accepts exactly the shared minimum on
    /// each device (one `MAX_MODEL_LEN` sequence of banks) and refuses one byte below on
    /// either, and likewise the host tier.
    #[test]
    fn the_shared_deepseek_minimums_are_the_derivations() {
        use eidola_common::architecture::{DEEPSEEK_V41_FLASH_DIMS, PooledDims};
        use eidola_common::engine_deployment::{
            cuda_kv_host_min_bytes, cuda_kv_min_bytes, uniform_kv_bank_block_bytes,
            uniform_kv_window_block_bytes, uniform_kv_window_blocks,
        };
        let dev = DEV_GROUPS.map(|groups| PooledDims {
            kv_groups: groups,
            sliding_window: 48,
            ..DEEPSEEK_V41_FLASH_DIMS[0]
        });
        let cases = [
            (
                deepseek_released(),
                DEEPSEEK_V41_FLASH_DIMS,
                vec![4096, 131_072, 1 << 20],
            ),
            (deepseek_tiny(), dev, vec![64, 1000, 1024]),
        ];
        for (ds, devices, lengths) in cases {
            let shapes = devices.map(|dims| Shape {
                memory: MemoryModel::Pooled(dims),
                ..eidola_common::architecture::DEEPSEEK_V41_FLASH[0]
            });
            for block in [2u32, 16, 64, 256] {
                for &len in &lengths {
                    for (seats, step) in [(2, 32), (64, 8192)] {
                        for (enabled, draft) in [(true, 0), (true, 1), (false, 2), (true, 3)] {
                            let sizing = Sizing {
                                kv_block_size: block,
                                max_model_len: len,
                                max_seqs: seats,
                                max_batched_tokens: step,
                                max_prefill_chunk: step,
                                ..ds_sizing(draft)
                            };
                            let cache = cache(enabled);
                            let at = (block, len, seats, step, enabled, draft);
                            let (spec, per_block) = ds_spec(&ds, &sizing);
                            for (s, bytes) in devices.iter().zip(per_block) {
                                assert_eq!(
                                    (
                                        uniform_kv_bank_block_bytes(s, &sizing),
                                        uniform_kv_window_block_bytes(s, &sizing)
                                    ),
                                    (bytes.bank, bytes.window),
                                    "{at:?}"
                                );
                            }
                            let min = shapes.map(|s| cuda_kv_min_bytes(&s, &sizing, &cache));
                            let needed = len.div_ceil(block) + 1;
                            let blocks =
                                derive_deepseek_kv_blocks(&ds, &spec, min, &sizing, &cache)
                                    .unwrap_or_else(|e| panic!("{at:?}: {e}"));
                            assert_eq!(blocks.bank, needed, "{at:?}");
                            for s in &devices {
                                assert_eq!(
                                    u64::from(blocks.window),
                                    uniform_kv_window_blocks(s, &sizing, &cache),
                                    "{at:?}"
                                );
                            }
                            for short in [[min[0] - 1, min[1]], [min[0], min[1] - 1]] {
                                assert!(
                                    derive_deepseek_kv_blocks(&ds, &spec, short, &sizing, &cache)
                                        .is_err(),
                                    "{at:?}"
                                );
                            }
                            let host: u64 = shapes
                                .iter()
                                .zip(min)
                                .map(|(s, b)| cuda_kv_host_min_bytes(s, &sizing, &cache, b))
                                .sum();
                            assert_eq!(
                                derive_deepseek_host_blocks(&ds, &spec, host).unwrap(),
                                2,
                                "{at:?}"
                            );
                            assert!(
                                derive_deepseek_host_blocks(&ds, &spec, host - 1).is_err(),
                                "{at:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// The window count is the documented rule: with block 16 and window 48, `R` = 4, so
    /// two seats and a 32-token step take `1 + 2 × (4 × 4 + 1) + 2` = 37 blocks with the
    /// cache and `1 + 2 × 5 + 2` = 13 without; the bank count is what the tighter device
    /// leaves beside them, each budget charged its own device's groups, the drafter's
    /// windows on the decoder's device.
    #[test]
    fn deepseek_blocks_are_what_the_tighter_device_leaves_beside_the_windows() {
        let ds = deepseek_tiny();
        for (enabled, window) in [(true, 37u64), (false, 13)] {
            for k in [0u32, 2] {
                let s = ds_sizing(k);
                let (spec, [e, d]) = ds_spec(&ds, &s);
                assert!(e.bank > 0 && e.window > 0 && d.bank > 0 && d.window > 0);
                for (b0, b1) in [(100, 300), (300, 100), (200, 200)] {
                    let budgets = [
                        window * e.window + b0 * e.bank + 7,
                        window * d.window + b1 * d.bank,
                    ];
                    let n = derive_deepseek_kv_blocks(&ds, &spec, budgets, &s, &cache(enabled))
                        .unwrap();
                    assert_eq!(u64::from(n.window), window, "k {k}");
                    assert_eq!(u64::from(n.bank), b0.min(b1), "k {k}");
                }
            }
        }
        // Drafting adds the drafter's window group to the decoder's device only.
        let (_, [e0, d0]) = ds_spec(&ds, &ds_sizing(0));
        let (spec, [e2, d2]) = ds_spec(&ds, &ds_sizing(2));
        assert_eq!(e0, e2);
        assert_eq!(d0.bank, d2.bank);
        assert!(d2.window > d0.window, "{d2:?} vs {d0:?}");
        assert_eq!(spec.kv_groups.len(), 5);
    }

    /// Each device must hold the windows and, beside them, one `MAX_MODEL_LEN` sequence of
    /// banks and the null block; the bank count stops at the tables' `i32` range.
    #[test]
    fn deepseek_blocks_hold_one_sequence_and_stop_at_the_index_range() {
        let ds = deepseek_tiny();
        let s = ds_sizing(0);
        let (spec, [e, d]) = ds_spec(&ds, &s);
        let c = cache(true);
        let window = 37;
        // 64 positions in blocks of 16, and the null block.
        let needed = 64 / 16 + 1;
        let at = |n: u64| {
            [
                window * e.window + n * e.bank,
                window * d.window + n * d.bank,
            ]
        };
        let blocks = derive_deepseek_kv_blocks(&ds, &spec, at(needed), &s, &c).unwrap();
        assert_eq!((blocks.bank, blocks.window), (needed as u32, window as u32));
        let [b0, b1] = at(needed);
        for (budgets, device) in [([b0 - 1, b1], "device 0"), ([b0, b1 - 1], "device 1")] {
            let e = derive_deepseek_kv_blocks(&ds, &spec, budgets, &s, &c).unwrap_err();
            assert!(e.0.contains(env::KV_DEVICE_BYTES), "{e}");
            assert!(e.0.contains(env::MAX_MODEL_LEN), "{e}");
            assert!(e.0.contains(device), "{e}");
        }
        // Not even the windows fit.
        let e =
            derive_deepseek_kv_blocks(&ds, &spec, [b0, window * d.window - 1], &s, &c).unwrap_err();
        assert!(e.0.contains("window KV") && e.0.contains("device 1"), "{e}");
        let blocks = derive_deepseek_kv_blocks(&ds, &spec, [u64::MAX, u64::MAX], &s, &c).unwrap();
        assert_eq!(blocks.bank, i32::MAX as u32);
    }

    /// The released configuration laid out with no checkpoint, every allocation at its
    /// size, on dry devices; `budgets` the KV budgets, the counts the node derives.
    fn released_layout(
        sizing: &Sizing,
        budgets: [u64; 2],
        capacity: Option<u64>,
    ) -> Result<DsCudaExecutor, String> {
        use eidola_engine_cuda::deepseek::dry::DryDevice;
        let ds = deepseek_released();
        let e = ds.engram.clone().unwrap();
        let map: Vec<u32> = (0..ds.vocab_size)
            .map(|i| u32::try_from(i % e.compressed_vocab).unwrap())
            .collect();
        let config = deepseek_config(
            &ds,
            sizing,
            &cache(true),
            budgets,
            0,
            CudaGraphs::Off,
            129_264,
        )
        .map_err(|e| e.0)?;
        let device = || -> Box<dyn eidola_engine_cuda::deepseek::half::Device> {
            Box::new(DryDevice::new(
                capacity.map(|c| usize::try_from(c).unwrap()),
            ))
        };
        DsCudaExecutor::layout(device(), device(), &ds, Some(map), &config)
            .map_err(|e| e.to_string())
    }

    fn released_sizing(len: u32, seats: u32, step: u32, draft: u32) -> Sizing {
        Sizing {
            kv_block_size: 256,
            max_model_len: len,
            max_seqs: seats,
            max_batched_tokens: step,
            max_prefill_chunk: step.min(4096),
            draft_tokens: draft,
            max_requests: 64,
        }
    }

    /// The sizing aid bounds each device's step scratch by
    /// `engine_deployment::step_scratch_bytes` of the released shapes
    /// (`DEEPSEEK_V41_FLASH_DIMS`' `step_scratch`). Across contexts, step sizes (below and
    /// above a draft pass's rows), seats and draft widths, laid out by the executor
    /// itself: the indexer's scores and candidate mask, the part that grows with step
    /// tokens times the context, are exactly `step_scratch_rows × index_scratch_row_bytes`
    /// on each device; the whole scratch and open entries are at most the shared count
    /// and at least that less its `fixed_bytes`; the block tables are within the shared
    /// term; and the weights the executor loads (its RoPE tables among them) are within
    /// `device_weights_bytes` and the shared RoPE term.
    #[test]
    fn the_shared_step_scratch_is_the_executors() {
        use eidola_common::architecture::{DEEPSEEK_V41_FLASH, DEEPSEEK_V41_FLASH_DIMS};
        use eidola_common::engine_deployment::{
            device_weights_bytes, index_scratch_row_bytes, step_scratch_bytes, step_scratch_rows,
        };
        for len in [4096u32, 1 << 20] {
            for step in [320u32, 8192] {
                for seats in [16u32, 64] {
                    for draft in [0u32, 1, 3] {
                        let sizing = released_sizing(len, seats, step, draft);
                        let at = (len, step, seats, draft);
                        let x = released_layout(&sizing, [1 << 32; 2], None)
                            .unwrap_or_else(|e| panic!("{at:?}: {e}"));
                        for (((half, shape), dims), m) in [Half::Encoder, Half::Decoder]
                            .into_iter()
                            .zip(&DEEPSEEK_V41_FLASH)
                            .zip(&DEEPSEEK_V41_FLASH_DIMS)
                            .zip(x.memory())
                        {
                            let n = x.half(half);
                            let index = (n.s.scores.bytes + n.s.mask.bytes) as u64;
                            assert_eq!(
                                step_scratch_rows(dims, &sizing)
                                    * index_scratch_row_bytes(dims, &sizing),
                                index,
                                "{at:?} {half:?}"
                            );
                            let shared = step_scratch_bytes(dims, &sizing);
                            let fixed = dims.step_scratch.fixed_bytes;
                            let held = m.scratch + m.state;
                            assert!(
                                held <= shared && shared - held <= fixed,
                                "{at:?} {half:?}: {held} against {shared}"
                            );
                            let blocks = u64::from(len.div_ceil(256));
                            let groups = eidola_common::engine_deployment::kv_groups(draft);
                            assert!(m.tables <= u64::from(seats) * blocks * groups * 4);
                            let rope = u64::from(len) * dims.rope_bytes_per_position;
                            assert!(
                                m.weights <= device_weights_bytes(shape, &sizing).unwrap() + rope,
                                "{at:?} {half:?}: weights {}",
                                m.weights
                            );
                        }
                    }
                }
            }
        }
    }

    /// The sizing aid admits no DeepSeek-V4.1 sizing the node cannot lay out. At its
    /// whole 2^20-position window, with each device's budget the most the shared check
    /// accepts (`check_fits`: the budget, `device_weights_bytes` and
    /// `cuda_device_reserve_bytes` exactly a B300's memory; one byte more is refused),
    /// the node derives the counts and the executor lays both devices out, every
    /// allocation at its size, within a B300's memory less the reserve's fixed 4 GiB
    /// (the driver's context and the kernel modules, which a dry device does not hold):
    /// undrafted at 8,192-token steps and drafting three at 4,096. Drafting three at
    /// 8,192, which the shared check refuses at any budget, does not lay out even with
    /// the least KV.
    #[test]
    fn the_released_model_lays_out_wherever_the_shared_check_admits_it() {
        use eidola_common::architecture::DEEPSEEK_V41_FLASH;
        use eidola_common::engine_deployment::{
            DEVICE_FIXED_RESERVE_BYTES, SUPPORTED_GPU_MEMORY_BYTES, cuda_device_reserve_bytes,
            cuda_kv_min_bytes, device_weights_bytes,
        };
        let capacity = SUPPORTED_GPU_MEMORY_BYTES - DEVICE_FIXED_RESERVE_BYTES;
        let room = |sizing: &Sizing| {
            DEEPSEEK_V41_FLASH.map(|d| {
                (SUPPORTED_GPU_MEMORY_BYTES as i128)
                    - device_weights_bytes(&d, sizing).unwrap() as i128
                    - cuda_device_reserve_bytes(&d, sizing) as i128
            })
        };
        for (draft, step) in [(0, 8192), (3, 4096)] {
            let sizing = released_sizing(1 << 20, 64, step, draft);
            let budgets = room(&sizing).map(|r| u64::try_from(r).unwrap());
            let x = released_layout(&sizing, budgets, Some(capacity))
                .unwrap_or_else(|e| panic!("drafts {draft}: {e}"));
            for (d, m) in x.memory().iter().enumerate() {
                assert!(m.kv <= budgets[d], "device {d}");
                eprintln!(
                    "drafts {draft}, step {step}, device {d}: budget {}, {} bytes to spare",
                    budgets[d],
                    capacity - m.total()
                );
            }
        }
        let crowded = released_sizing(1 << 20, 64, 8192, 3);
        assert!(room(&crowded)[1] < 0);
        let least = DEEPSEEK_V41_FLASH.map(|d| cuda_kv_min_bytes(&d, &crowded, &cache(true)));
        let e = released_layout(&crowded, least, Some(capacity))
            .err()
            .unwrap();
        assert!(e.contains("out of device memory"), "{e}");
    }

    /// The host tier: one count for every group of both devices, its bytes within the
    /// budget; 0 is none; under two blocks refused.
    #[test]
    fn deepseek_host_blocks_fit_their_budget() {
        let ds = deepseek_tiny();
        let s = ds_sizing(2);
        let (spec, [e, d]) = ds_spec(&ds, &s);
        let all = e.total() + d.total();
        assert_eq!(derive_deepseek_host_blocks(&ds, &spec, 0).unwrap(), 0);
        for budget in [2 * all, 2 * all + 1, 1000 * all - 1] {
            let n = derive_deepseek_host_blocks(&ds, &spec, budget).unwrap();
            assert_eq!(u64::from(n), budget / all);
            assert!(u64::from(n) * all <= budget);
        }
        let e = derive_deepseek_host_blocks(&ds, &spec, 2 * all - 1).unwrap_err();
        assert!(e.0.contains(env::KV_HOST_BYTES), "{e}");
    }

    /// Graphs are refused (the executor captures none); the executor's own preflight
    /// refuses a draft width past the drafter's slots and a block size the pooling ratio
    /// does not divide; the derived configuration is the node's sizing.
    #[test]
    fn the_deepseek_configuration_is_the_nodes() {
        let ds = deepseek_tiny();
        let c = cache(true);
        let e = deepseek_config(&ds, &ds_sizing(0), &c, [1 << 30; 2], 0, CudaGraphs::On, 90)
            .unwrap_err();
        assert!(e.0.contains(env::CUDA_GRAPHS), "{e}");
        assert!(e.0.contains("no decode graphs"), "{e}");
        let slots = ds.drafter.as_ref().unwrap().slots as u32;
        let e = deepseek_config(
            &ds,
            &ds_sizing(slots + 1),
            &c,
            [1 << 30; 2],
            0,
            CudaGraphs::Off,
            90,
        )
        .unwrap_err();
        assert!(e.0.contains("draft_width"), "{e}");
        let odd = Sizing {
            kv_block_size: 5,
            ..ds_sizing(0)
        };
        let e = deepseek_config(&ds, &odd, &c, [1 << 30; 2], 0, CudaGraphs::Off, 90).unwrap_err();
        assert!(e.0.contains("ratio 2 must divide the block size"), "{e}");

        let s = ds_sizing(2);
        let budgets = [1 << 24, 1 << 23];
        let config = deepseek_config(&ds, &s, &c, budgets, 1 << 22, CudaGraphs::Off, 90).unwrap();
        let (spec, [e0, e1]) = ds_spec(&ds, &s);
        let blocks = derive_deepseek_kv_blocks(&ds, &spec, budgets, &s, &c).unwrap();
        assert_eq!(
            (config.num_blocks, config.window_blocks),
            (blocks.bank, blocks.window)
        );
        // The executor's spec carries them: banks one count, windows the other.
        let (_, derived) = DsCudaExecutor::preflight(&ds, &config).unwrap();
        for g in &derived.kv_groups {
            let want = match g.attention {
                AttentionKind::Full => blocks.bank,
                AttentionKind::Sliding { .. } => blocks.window,
            };
            assert_eq!(g.num_blocks, want, "{}", g.name);
        }
        assert_eq!(
            u64::from(config.host_blocks),
            (1u64 << 22) / (e0.total() + e1.total())
        );
        assert_eq!(config.devices, DEEPSEEK_DEVICES);
        assert_eq!(
            (
                config.block_size,
                config.num_state_slots,
                config.max_model_len,
                config.draft_width
            ),
            (16, 2, 64, 2)
        );
        assert_eq!(
            config.buckets,
            vec![Bucket {
                max_seqs: 2,
                max_tokens: 32
            }]
        );
        assert_eq!(config.sampleable_vocab_size, 90);
        assert!(!config.position_tags && !config.record);
    }

    fn qwen_config_at(rel: &str) -> QwenConfig {
        let bytes =
            std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join(rel)).expect("a config");
        QwenConfig::from_json_bytes(&bytes, rel).unwrap()
    }

    /// The model crate's synthetic Qwen3.8 fixture: one attention and three DeltaNet
    /// layers.
    fn qwen_tiny() -> QwenConfig {
        qwen_config_at("../eidola-engine-model/tests/fixtures/qwen_tiny/config.json")
    }

    /// The released Qwen3.8-27B configuration (the model crate's copy of its
    /// `config.json`).
    fn qwen_released() -> QwenConfig {
        qwen_config_at("../eidola-engine-model/tests/data/qwen3.8-27b.config.json")
    }

    /// The released configuration's dimensions are the shared shape's.
    #[test]
    fn the_released_dimensions_are_the_shapes() {
        use eidola_common::architecture::{Architecture, QWEN38_DIMS};
        let dims = qwen_dims(&qwen_released());
        assert_eq!(dims, QWEN38_DIMS);
        assert_eq!(Architecture::Qwen38Dense27B.devices(), [qwen_shape(dims)]);
    }

    fn qwen_shape(dims: HybridDims) -> Shape {
        Shape {
            memory: MemoryModel::Hybrid(dims),
            ..eidola_common::architecture::QWEN38_DENSE_27B
        }
    }

    /// The pools follow the documented rule: `1 + S × (2 + P)` state buffers, and every
    /// KV group what the budget leaves beside them in blocks of every group together.
    #[test]
    fn qwen_pools_follow_the_documented_rule() {
        let dims = qwen_dims(&qwen_released());
        let sizing = Sizing {
            kv_block_size: 16,
            max_model_len: 262_144,
            max_seqs: 32,
            max_batched_tokens: 128,
            max_prefill_chunk: 128,
            draft_tokens: 3,
            max_requests: 32,
        };
        let budget = 100_000_000_000;
        let pools = derive_qwen_pools(&dims, budget, &sizing, &cache(true)).unwrap();
        assert_eq!(pools.state_buffers, 1 + 32 * 5);
        let block = 16 * 65_536 + 16 * 4096 + 10_240;
        let states = 161 * 156_917_760u64;
        // Less the pad block.
        assert_eq!(u64::from(pools.kv_blocks), (budget - states) / block - 1);
        let undrafted = Sizing {
            draft_tokens: 0,
            ..sizing
        };
        let pools = derive_qwen_pools(&dims, budget, &undrafted, &cache(false)).unwrap();
        assert_eq!(pools.state_buffers, 1 + 32 * 2);
        assert_eq!(
            u64::from(pools.kv_blocks),
            (budget - 65 * 156_917_760) / (16 * 65_536) - 1
        );
    }

    /// The gateway's shared minimums are exactly the least budgets the node accepts, device
    /// and host, over the released configuration and the fixture's, across block sizes,
    /// context lengths, seats, step sizes, the cache switch and draft widths; and the KV
    /// count stops at the tables' index range.
    #[test]
    fn the_shared_qwen_minimums_are_the_derivations() {
        use eidola_common::engine_deployment::{cuda_kv_host_min_bytes, cuda_kv_min_bytes};
        for config in [qwen_released(), qwen_tiny()] {
            let dims = qwen_dims(&config);
            let shape = qwen_shape(dims);
            for block in [1u32, 16, 64, 256] {
                for len in [64u32, 4096, 262_144] {
                    for (seats, step) in [(1, 16), (8, 64), (64, 1024)] {
                        for (enabled, draft) in [(true, 0), (true, 1), (false, 2), (true, 3)] {
                            let sizing = Sizing {
                                kv_block_size: block,
                                max_model_len: len,
                                max_seqs: seats,
                                max_batched_tokens: step,
                                max_prefill_chunk: step,
                                draft_tokens: draft,
                                max_requests: 4,
                            };
                            let cache = cache(enabled);
                            let at = (block, len, seats, step, enabled, draft);
                            let least = cuda_kv_min_bytes(&shape, &sizing, &cache);
                            let pools = derive_qwen_pools(&dims, least, &sizing, &cache)
                                .unwrap_or_else(|e| panic!("{at:?}: {e}"));
                            assert_eq!(
                                u64::from(pools.kv_blocks),
                                u64::from(len).div_ceil(u64::from(block)) + 1,
                                "{at:?}"
                            );
                            assert!(
                                derive_qwen_pools(&dims, least - 1, &sizing, &cache).is_err(),
                                "{at:?}"
                            );
                            for budget in [least, least * 3 + 12_345] {
                                let host = cuda_kv_host_min_bytes(&shape, &sizing, &cache, budget);
                                derive_qwen_host_pools(&dims, host, &sizing)
                                    .unwrap_or_else(|e| panic!("{at:?} {budget}: {e}"));
                                assert!(
                                    derive_qwen_host_pools(&dims, host - 1, &sizing).is_err(),
                                    "{at:?} {budget}"
                                );
                            }
                        }
                    }
                }
            }
        }
        // Past `i32::MAX` blocks the count stops.
        let dims = qwen_dims(&qwen_tiny());
        let sizing = Sizing {
            kv_block_size: 1,
            max_model_len: 64,
            ..sizing()
        };
        let pools = derive_qwen_pools(&dims, u64::MAX / 2, &sizing, &cache(true)).unwrap();
        assert_eq!(pools.kv_blocks, i32::MAX as u32);
    }

    /// The host tier is split by conversation: the most KV blocks whose bytes and a state
    /// image for every 8,192 positions of them, with the reserved buffer, fit the budget,
    /// whatever the device pools hold; 0 is none.
    #[test]
    fn qwen_host_pools_fit_their_budget() {
        let dims = qwen_dims(&qwen_released());
        let sizing = Sizing {
            draft_tokens: 3,
            ..sizing()
        };
        let block = recurrent_kv_block_bytes(&dims, &sizing);
        let image = dims.state_image_bytes();
        let none = derive_qwen_host_pools(&dims, 0, &sizing).unwrap();
        assert_eq!((none.kv_blocks, none.state_buffers), (0, 0));
        for budget in [20_000_000_000u64, 68_719_476_736, 120_259_084_288] {
            let host = derive_qwen_host_pools(&dims, budget, &sizing).unwrap();
            let (n, s) = (u64::from(host.kv_blocks), u64::from(host.state_buffers));
            let states = |n: u64| 1 + (n * 16).div_ceil(8192).max(1);
            assert_eq!(s, states(n), "{budget}");
            assert!(n * block + s * image <= budget, "{budget}");
            assert!((n + 1) * block + states(n + 1) * image > budget, "{budget}");
        }
        let e = derive_qwen_host_pools(&dims, 1_000_000, &sizing).unwrap_err();
        assert!(e.0.contains("fewer than two"), "{e}");
    }

    /// The configuration is the node's sizing, its decode graphs as configured; drafting
    /// without exactly one MTP layer is refused before any device.
    #[test]
    fn the_qwen_configuration_is_the_nodes() {
        let qwen = qwen_tiny();
        let sizing = Sizing {
            draft_tokens: 2,
            ..sizing()
        };
        let c = qwen_config(
            &qwen,
            &sizing,
            &cache(true),
            1 << 30,
            0,
            CudaGraphs::Off,
            512,
        )
        .unwrap();
        assert_eq!(
            (
                c.block_size,
                c.num_state_slots,
                c.max_model_len,
                c.draft_tokens
            ),
            (16, 8, 4096, 2)
        );
        assert_eq!(
            c.buckets,
            vec![Bucket {
                max_seqs: 8,
                max_tokens: 512
            }]
        );
        assert_eq!(c.strategy, StateStrategy::Live);
        assert_eq!((c.host_blocks, c.host_state_buffers), (0, 0));
        assert_eq!(c.graphs, CudaGraphs::Off);
        let on = qwen_config(
            &qwen,
            &sizing,
            &cache(true),
            1 << 30,
            0,
            CudaGraphs::On,
            512,
        )
        .unwrap();
        assert_eq!(on.graphs, CudaGraphs::On);
        let e = qwen_config(
            &qwen.clone().without_mtp(),
            &sizing,
            &cache(true),
            1 << 30,
            0,
            CudaGraphs::Off,
            512,
        )
        .unwrap_err();
        assert!(e.0.contains("MTP layer"), "{e}");
        // Every draft depth runs MTP layer 0: two layers are refused drafting, at any
        // width, and served without.
        let mut two = qwen.clone();
        two.mtp_layers = 2;
        let at = |k| {
            qwen_config(
                &two,
                &Sizing {
                    draft_tokens: k,
                    ..sizing
                },
                &cache(true),
                1 << 30,
                0,
                CudaGraphs::Off,
                512,
            )
        };
        for k in [1, 2] {
            let e = at(k).unwrap_err();
            assert!(e.0.contains("one MTP layer, but the model has 2"), "{e}");
        }
        assert_eq!(at(0).unwrap().draft_tokens, 0);
        assert_eq!(QWEN_PROFILE, QwenProfile::Fast);
    }

    fn qwen4_config_at(rel: &str) -> Qwen4Config {
        let bytes =
            std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join(rel)).expect("a config");
        Qwen4Config::from_json_bytes(&bytes, rel).unwrap()
    }

    /// The model crate's synthetic Qwen4 fixture: two attention and six DeltaNet layers,
    /// one MTP layer.
    fn qwen4_tiny() -> Qwen4Config {
        qwen4_config_at("../eidola-engine-model/tests/fixtures/qwen4_tiny/config.json")
    }

    /// The released Qwen4-35B-A3B configuration (the model crate's copy of its
    /// `config.json`).
    fn qwen4_released() -> Qwen4Config {
        qwen4_config_at("../eidola-engine-model/tests/data/qwen4-35b-a3b.config.json")
    }

    /// The released configuration's dimensions are the shared shape's.
    #[test]
    fn the_released_qwen4_dimensions_are_the_shapes() {
        use eidola_common::architecture::{Architecture, QWEN4_35B_A3B_DIMS};
        let dims = qwen4_dims(&qwen4_released());
        assert_eq!(dims, QWEN4_35B_A3B_DIMS);
        assert_eq!(Architecture::Qwen4Moe35BA3B.devices(), [qwen4_shape(dims)]);
    }

    fn qwen4_shape(dims: SparseMoeDims) -> Shape {
        Shape {
            memory: MemoryModel::SparseMoe(dims),
            ..eidola_common::architecture::QWEN4_MOE_35B_A3B
        }
    }

    /// The pools follow the documented rule: `n` blocks of every group together and
    /// `1 + S + max(S / 4, 16, n · B / 8192)` state buffers, a base a seat and a shared
    /// margin that grows with the KV, `n` the most for which both and the pad blocks fit the
    /// budget. At 64 seats and a 104 GiB budget: blocks of 433,152 (16 positions of 20,480
    /// bytes of K and V and 3,200 of indexer keys; the drafter's 2,048 and 320, and a
    /// 16,384-byte tap) and buffers of 66,191,360 bytes, 190,975 blocks and 437 buffers
    /// drafting, 211,400 of 378,880 bytes and 477 not; and a 112 GiB host tier split by
    /// conversation, 213,608 blocks and 419 buffers drafting, 236,519 and 463 not. At 256
    /// seats and 83 GiB the KV's margin of 250 is the larger too: 507 buffers and 128,271
    /// blocks.
    #[test]
    fn qwen4_pools_follow_the_documented_rule() {
        let dims = qwen4_dims(&qwen4_released());
        let sizing = Sizing {
            kv_block_size: 16,
            max_model_len: 262_144,
            max_seqs: 64,
            max_batched_tokens: 2048,
            max_prefill_chunk: 256,
            draft_tokens: 3,
            max_requests: 64,
        };
        let image = 66_191_360u64;
        // The most blocks whose pools fit, and their buffers.
        let check = |pools: Qwen4Pools, budget: u64, block: u64, seats: u64| {
            let n = u64::from(pools.kv_blocks);
            let states = |n: u64| 1 + seats + (seats / 4).max(16).max(n * 16 / 8192);
            assert_eq!(u64::from(pools.state_buffers), states(n));
            // Less the pad block.
            assert!((n + 1) * block + states(n) * image <= budget);
            assert!((n + 2) * block + states(n + 1) * image > budget);
        };
        let budget = 104u64 << 30;
        let block = 16 * (20_480 + 3_200) + 16 * (2_048 + 320) + 16_384;
        assert_eq!(block, 433_152);
        let pools = derive_qwen4_pools(&dims, budget, &sizing).unwrap();
        check(pools, budget, block, 64);
        assert_eq!((pools.kv_blocks, pools.state_buffers), (190_975, 437));
        let host_tier = 112u64 << 30;
        let host = derive_qwen4_host_pools(&dims, host_tier, &sizing).unwrap();
        assert_eq!((host.kv_blocks, host.state_buffers), (213_608, 419));
        let undrafted = Sizing {
            draft_tokens: 0,
            ..sizing
        };
        let pools = derive_qwen4_pools(&dims, budget, &undrafted).unwrap();
        check(pools, budget, 16 * (20_480 + 3_200), 64);
        assert_eq!((pools.kv_blocks, pools.state_buffers), (211_400, 477));
        let host = derive_qwen4_host_pools(&dims, host_tier, &undrafted).unwrap();
        assert_eq!((host.kv_blocks, host.state_buffers), (236_519, 463));
        let wide = Sizing {
            max_seqs: 256,
            max_requests: 256,
            ..sizing
        };
        let budget = 83u64 << 30;
        let pools = derive_qwen4_pools(&dims, budget, &wide).unwrap();
        check(pools, budget, block, 256);
        assert_eq!((pools.kv_blocks, pools.state_buffers), (128_271, 507));
    }

    /// The gateway's shared minimums are exactly the least budgets the node accepts, device
    /// and host, over the released configuration and the fixture's, across block sizes
    /// (whole indexer groups), context lengths, seats, step sizes, the cache switch and
    /// draft widths (the pad blocks among them); and the KV count stops at the tables'
    /// index range.
    #[test]
    fn the_shared_qwen4_minimums_are_the_derivations() {
        use eidola_common::engine_deployment::{cuda_kv_host_min_bytes, cuda_kv_min_bytes};
        for config in [qwen4_released(), qwen4_tiny()] {
            let dims = qwen4_dims(&config);
            let shape = qwen4_shape(dims);
            for block in [4u32, 16, 64, 256] {
                for len in [64u32, 4096, 262_144] {
                    for (seats, step) in [(1, 16), (8, 64), (64, 1024)] {
                        for (enabled, draft) in [(true, 0), (true, 1), (false, 2), (true, 3)] {
                            let sizing = Sizing {
                                kv_block_size: block,
                                max_model_len: len,
                                max_seqs: seats,
                                max_batched_tokens: step,
                                max_prefill_chunk: step,
                                draft_tokens: draft,
                                max_requests: 4,
                            };
                            let cache = cache(enabled);
                            let at = (block, len, seats, step, enabled, draft);
                            let least = cuda_kv_min_bytes(&shape, &sizing, &cache);
                            let pools = derive_qwen4_pools(&dims, least, &sizing)
                                .unwrap_or_else(|e| panic!("{at:?}: {e}"));
                            assert_eq!(
                                u64::from(pools.kv_blocks),
                                u64::from(len).div_ceil(u64::from(block)) + 1,
                                "{at:?}"
                            );
                            assert!(
                                derive_qwen4_pools(&dims, least - 1, &sizing).is_err(),
                                "{at:?}"
                            );
                            for budget in [least, least * 3 + 12_345] {
                                let host = cuda_kv_host_min_bytes(&shape, &sizing, &cache, budget);
                                derive_qwen4_host_pools(&dims, host, &sizing)
                                    .unwrap_or_else(|e| panic!("{at:?} {budget}: {e}"));
                                assert!(
                                    derive_qwen4_host_pools(&dims, host - 1, &sizing).is_err(),
                                    "{at:?} {budget}"
                                );
                            }
                        }
                    }
                }
            }
        }
        // Past `i32::MAX` blocks the count stops.
        let dims = qwen4_dims(&qwen4_tiny());
        let sizing = Sizing {
            kv_block_size: 4,
            max_model_len: 64,
            ..sizing()
        };
        let pools = derive_qwen4_pools(&dims, u64::MAX / 2, &sizing).unwrap();
        assert_eq!(pools.kv_blocks, i32::MAX as u32);
    }

    /// The host tier is split by conversation, by Qwen3.8's rule, and stays within its
    /// budget; 0 is none.
    #[test]
    fn qwen4_host_pools_fit_their_budget() {
        let dims = qwen4_dims(&qwen4_released());
        let sizing = Sizing {
            draft_tokens: 3,
            ..sizing()
        };
        let block = sparse_moe_kv_block_bytes(&dims, &sizing);
        let image = dims.state_image_bytes();
        let none = derive_qwen4_host_pools(&dims, 0, &sizing).unwrap();
        assert_eq!((none.kv_blocks, none.state_buffers), (0, 0));
        for budget in [20_000_000_000u64, 68_719_476_736, 120_259_084_288] {
            let host = derive_qwen4_host_pools(&dims, budget, &sizing).unwrap();
            let (n, s) = (u64::from(host.kv_blocks), u64::from(host.state_buffers));
            let states = |n: u64| 1 + (n * 16).div_ceil(8192).max(1);
            assert_eq!(s, states(n), "{budget}");
            assert!(n * block + s * image <= budget, "{budget}");
            assert!((n + 1) * block + states(n + 1) * image > budget, "{budget}");
        }
        let e = derive_qwen4_host_pools(&dims, 1_000_000, &sizing).unwrap_err();
        assert!(e.0.contains("fewer than two"), "{e}");
    }

    /// The shared sizing aid's step scratch bounds the executor's own bound
    /// ([`qwen4_scratch_bound`], from the functions the executor sizes its scratch with) in
    /// either profile, decode graphs on, over the released configuration and the fixture's
    /// across block sizes, context lengths, seats, step sizes and draft widths, and is no
    /// looser than half again (it counts both profiles' attention buffers); at the committed
    /// deployment's sizing the two are within 1 GB.
    #[test]
    fn the_shared_qwen4_scratch_bounds_the_executors() {
        use eidola_common::engine_deployment::sparse_moe_step_scratch_bytes;
        let ws = |sms| eidola_engine_cuda::cutlass::grouped::workspace_bytes(sms) as usize;
        for config in [qwen4_released(), qwen4_tiny()] {
            let dims = qwen4_dims(&config);
            for block in [4u32, 16, 64] {
                for len in [4096u32, 262_144, 1_048_576] {
                    for (seats, step) in [
                        (1, 64),
                        (64, 1024),
                        (64, 2048),
                        (64, 16_384),
                        (128, 2048),
                        (128, 4096),
                        (256, 2048),
                        (256, 4096),
                        (256, 8192),
                        (256, 16_384),
                    ] {
                        for draft in [0u32, 1, 3] {
                            let sizing = Sizing {
                                kv_block_size: block,
                                max_model_len: len,
                                max_seqs: seats,
                                max_batched_tokens: step,
                                max_prefill_chunk: step.min(256),
                                draft_tokens: draft,
                                max_requests: seats,
                            };
                            let at = (block, len, seats, step, draft);
                            let cfg = qwen4_config(
                                &config,
                                &sizing,
                                u64::MAX / 4,
                                0,
                                CudaGraphs::On,
                                config.vocab_size as u32,
                            )
                            .unwrap_or_else(|e| panic!("{at:?}: {e}"));
                            let shared = sparse_moe_step_scratch_bytes(&dims, &sizing);
                            let mut most = 0;
                            for profile in [QwenProfile::Exact, QwenProfile::Fast] {
                                for sms in [148, 160] {
                                    let b = scratch_bound(&config, &cfg, profile, ws(sms))
                                        .unwrap()
                                        .total();
                                    assert!(b <= shared, "{at:?} {profile:?}: {b} > {shared}");
                                    most = most.max(b);
                                }
                            }
                            assert!(
                                shared <= most + most / 2 + (16 << 20),
                                "{at:?}: {shared} against {most}"
                            );
                        }
                    }
                }
            }
        }
        let config = qwen4_released();
        let sizing = Sizing {
            kv_block_size: 16,
            max_model_len: 1_048_576,
            max_seqs: 128,
            max_batched_tokens: 2048,
            max_prefill_chunk: 512,
            draft_tokens: 3,
            max_requests: 128,
        };
        let cfg = qwen4_config(
            &config,
            &sizing,
            96 << 30,
            112 << 30,
            CudaGraphs::On,
            248_320,
        )
        .unwrap();
        let shared = sparse_moe_step_scratch_bytes(&qwen4_dims(&config), &sizing);
        let fast = qwen4_scratch_bound(&config, &cfg, 148).unwrap().total();
        assert!(
            fast <= shared && shared - fast < 1_000_000_000,
            "{fast} {shared}"
        );
    }

    /// A step's tokens past 2,048 cost the Qwen4 executor's scratch under 1.25 MB each at 256
    /// seats, in either profile, drafting or not: the drafter's logits take a row a drafting
    /// row, not a row a token.
    #[test]
    fn qwen4_step_tokens_cost_little_scratch() {
        let config = qwen4_released();
        let ws = eidola_engine_cuda::cutlass::grouped::workspace_bytes(148) as usize;
        let bound = |step: u32, draft: u32, profile: QwenProfile| {
            let sizing = Sizing {
                kv_block_size: 16,
                max_model_len: 262_144,
                max_seqs: 256,
                max_batched_tokens: step,
                max_prefill_chunk: 512,
                draft_tokens: draft,
                max_requests: 256,
            };
            let cfg = qwen4_config(&config, &sizing, 80 << 30, 0, CudaGraphs::On, 248_320).unwrap();
            scratch_bound(&config, &cfg, profile, ws).unwrap().total()
        };
        for draft in [0u32, 3] {
            for profile in [QwenProfile::Exact, QwenProfile::Fast] {
                let (small, large) = (bound(2048, draft, profile), bound(16_384, draft, profile));
                assert!(
                    large - small < 14_336 * 1_250_000,
                    "{draft} drafts, {profile:?}: {small} at 2,048 tokens, {large} at 16,384"
                );
            }
        }
    }

    /// A KV budget beside the step scratch's bound must leave some of the device: the
    /// committed deployment's on a B200 does, its whole room is refused.
    #[test]
    fn the_qwen4_kv_budget_leaves_room_for_the_scratch() {
        let config = qwen4_released();
        let sizing = Sizing {
            kv_block_size: 16,
            max_model_len: 1_048_576,
            max_seqs: 128,
            max_batched_tokens: 2048,
            max_prefill_chunk: 512,
            draft_tokens: 3,
            max_requests: 128,
        };
        let budget = 96u64 << 30;
        let cfg =
            qwen4_config(&config, &sizing, budget, 112 << 30, CudaGraphs::On, 248_320).unwrap();
        let scratch = qwen4_scratch_bound(&config, &cfg, 148).unwrap().total();
        let b200 = eidola_common::engine_deployment::SupportedGpu::B200.memory_bytes;
        check_qwen4_scratch(budget, scratch, b200).unwrap();
        let e = check_qwen4_scratch(b200 - scratch, scratch, b200).unwrap_err();
        assert!(e.0.contains(env::KV_DEVICE_BYTES), "{e}");
        check_qwen4_scratch(b200 - scratch - 1, scratch, b200).unwrap();
    }

    /// The shared rule's fast-profile constants are the executor's.
    #[test]
    fn the_shared_qwen4_constants_are_the_executors() {
        use eidola_common::engine_deployment::{
            SPARSE_MOE_EXPERT_BLOCK_ROWS, SPARSE_MOE_LIST_SPLIT_KEYS, SPARSE_MOE_PLACEMENT_EXPERTS,
        };
        assert_eq!(
            eidola_engine_cuda::permute::PERMUTE_GROUPS as u64,
            SPARSE_MOE_PLACEMENT_EXPERTS
        );
        assert_eq!(
            eidola_engine_cuda::permute::EXPERT_BLOCK_ROWS as u64,
            SPARSE_MOE_EXPERT_BLOCK_ROWS
        );
        assert_eq!(
            u64::from(eidola_engine_cuda::fa2::d256::LIST_SPLIT_KEYS),
            SPARSE_MOE_LIST_SPLIT_KEYS
        );
    }

    /// The configuration is the node's sizing, in the fast profile as Qwen3.8's, with the
    /// model's split projections and decode graphs as configured; drafting without exactly
    /// one MTP layer and a block size that is not a whole number of indexer groups are refused
    /// before any device.
    #[test]
    fn the_qwen4_configuration_is_the_nodes() {
        let qwen4 = qwen4_tiny();
        let sizing = Sizing {
            draft_tokens: 2,
            ..sizing()
        };
        let config =
            |q: &Qwen4Config, s: &Sizing, graphs| qwen4_config(q, s, 1 << 30, 0, graphs, 512);
        let c = config(&qwen4, &sizing, CudaGraphs::Off).unwrap();
        assert_eq!(
            (
                c.block_size,
                c.num_state_slots,
                c.max_model_len,
                c.draft_tokens
            ),
            (16, 8, 4096, 2)
        );
        assert_eq!(
            c.buckets,
            vec![Bucket {
                max_seqs: 8,
                max_tokens: 512
            }]
        );
        assert_eq!(c.strategy, StateStrategy::Live);
        assert_eq!((c.host_blocks, c.host_state_buffers), (0, 0));
        // A margin past the seats' 16: one buffer per 8,192 positions of the KV.
        assert_eq!(c.state_buffers, 1 + 8 + c.num_blocks * 16 / 8192);
        assert!(c.state_buffers > 1 + 8 + 16, "{}", c.state_buffers);
        // The CPU executor's pool over as many blocks is the same.
        let cpu = crate::qwen4_cpu_config(&qwen4, &sizing, c.num_blocks, 0, 512).unwrap();
        assert_eq!(cpu.state_buffers, c.state_buffers);
        assert_eq!(c.sampleable_vocab_size, 512);
        assert!(!c.record);
        assert_eq!(c.bf16_splits, BF16_SPLITS.to_vec());
        assert_eq!(c.graphs, CudaGraphs::Off);
        let c = config(&qwen4, &sizing, CudaGraphs::On).unwrap();
        assert_eq!(c.graphs, CudaGraphs::On);
        let e = config(&qwen4.clone().without_mtp(), &sizing, CudaGraphs::Off).unwrap_err();
        assert!(e.0.contains("MTP layer"), "{e}");
        // Every draft depth runs MTP layer 0: two layers are refused drafting, at any
        // width, and served without.
        let mut two = qwen4.clone();
        two.mtp_layers = 2;
        for k in [1, 2] {
            let s = Sizing {
                draft_tokens: k,
                ..sizing
            };
            let e = config(&two, &s, CudaGraphs::Off).unwrap_err();
            assert!(e.0.contains("one MTP layer, but the model has 2"), "{e}");
        }
        let s = Sizing {
            draft_tokens: 0,
            ..sizing
        };
        assert_eq!(config(&two, &s, CudaGraphs::Off).unwrap().draft_tokens, 0);
        let odd = Sizing {
            kv_block_size: 6,
            ..sizing
        };
        let e = config(&qwen4, &odd, CudaGraphs::Off).unwrap_err();
        assert!(e.0.contains("indexer's group"), "{e}");
        assert_eq!(QWEN4_PROFILE, QWEN_PROFILE);
        assert_eq!(QWEN4_PROFILE, QwenProfile::Fast);
        // The tiny model's DeltaNet is narrower than the chunked forward's.
        assert!(!c.span_hybrid && !c.dn_overlap);
    }

    /// The released model runs its prompts' chunked spans with the serial recurrence
    /// overlapping them.
    #[test]
    fn the_released_qwen4_runs_chunked_spans() {
        let sizing = Sizing {
            kv_block_size: 16,
            max_model_len: 262_144,
            max_seqs: 128,
            max_batched_tokens: 2048,
            max_prefill_chunk: 512,
            draft_tokens: 3,
            max_requests: 128,
        };
        let c = qwen4_config(
            &qwen4_released(),
            &sizing,
            80 << 30,
            0,
            CudaGraphs::On,
            248_320,
        )
        .unwrap();
        assert!(c.span_hybrid && c.dn_overlap);
        assert_eq!(qwen4_serial_reason(&qwen4_released(), &sizing), None);
    }

    /// A sizing the chunk grid does not fit still boots, serving with the serial
    /// recurrence throughout: blocks that do not divide the chunk, and a step or prefill
    /// chunk under it.
    #[test]
    fn a_sizing_off_the_chunk_grid_serves_serially() {
        let base = Sizing {
            kv_block_size: 16,
            max_model_len: 16_384,
            max_seqs: 16,
            max_batched_tokens: 2048,
            max_prefill_chunk: 512,
            draft_tokens: 3,
            max_requests: 16,
        };
        for (sizing, want) in [
            (
                Sizing {
                    kv_block_size: 128,
                    ..base
                },
                env::KV_BLOCK_SIZE,
            ),
            (
                Sizing {
                    kv_block_size: 48,
                    ..base
                },
                env::KV_BLOCK_SIZE,
            ),
            (
                Sizing {
                    max_batched_tokens: 48,
                    ..base
                },
                env::MAX_BATCHED_TOKENS,
            ),
            (
                Sizing {
                    max_prefill_chunk: 32,
                    ..base
                },
                env::MAX_PREFILL_CHUNK,
            ),
        ] {
            let reason = qwen4_serial_reason(&qwen4_released(), &sizing)
                .unwrap_or_else(|| panic!("{sizing:?}: no reason"));
            assert!(reason.contains(want), "{sizing:?}: {reason}");
            let c = qwen4_config(
                &qwen4_released(),
                &sizing,
                80 << 30,
                0,
                CudaGraphs::On,
                248_320,
            )
            .unwrap_or_else(|e| panic!("{sizing:?}: {e}"));
            assert!(!c.span_hybrid && !c.dn_overlap, "{sizing:?}");
        }
        let reason = qwen4_serial_reason(&qwen4_tiny(), &base).expect("a reason");
        assert!(reason.contains("widths"), "{reason}");
    }

    fn muse_configs(rel: &str, drafter: &str) -> (MuseConfig, DrafterConfig) {
        let read = |rel: &str| {
            let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../eidola-engine-model/tests");
            std::fs::read(dir.join(rel)).expect("a config")
        };
        (
            MuseConfig::from_json_bytes(&read(rel), rel).unwrap(),
            DrafterConfig::from_json_bytes(&read(drafter), drafter).unwrap(),
        )
    }

    fn muse_released() -> (MuseConfig, DrafterConfig) {
        muse_configs(
            "data/muse-glimmer-1.5-30b-nvfp4.config.json",
            "data/muse-glimmer-1.5-30b-nvfp4-dflash2.config.json",
        )
    }

    /// 128 seats at the whole context, steps of 2,048 tokens.
    fn muse_sizing(draft_tokens: u32) -> Sizing {
        Sizing {
            kv_block_size: 128,
            max_model_len: 1 << 20,
            max_seqs: 128,
            max_batched_tokens: 2048,
            max_prefill_chunk: 2048,
            draft_tokens,
            max_requests: 128,
        }
    }

    /// The released configurations' dimensions are the shared ones.
    #[test]
    fn the_released_muse_dimensions_are_the_shared_ones() {
        use eidola_common::architecture::{BlockDrafterDims, MUSE_GLIMMER_DIMS};
        let (muse, drafter) = muse_released();
        assert_eq!(muse_dims(&muse, Some(&drafter)), MUSE_GLIMMER_DIMS);
        let alone = SharedWindowDims {
            drafter: BlockDrafterDims::NONE,
            ..MUSE_GLIMMER_DIMS
        };
        assert_eq!(muse_dims(&muse, None), alone);
    }

    /// The node's configuration at 128 seats is the shared rules' pools, with the steps
    /// of the draft width, and every budget one byte short is refused.
    #[test]
    fn muse_boots_at_the_shared_minimums_and_no_lower() {
        use eidola_common::engine_deployment::{cuda_kv_host_min_bytes, cuda_kv_min_bytes};
        let (muse, drafter) = muse_released();
        let sizing = muse_sizing(7);
        let steps = DraftSteps::parse("7:6-8,3:48-64,0").unwrap();
        let at = |sizing: &Sizing, cached: bool, kv: u64, host: u64| {
            let steps = (sizing.draft_tokens > 0).then_some(&steps);
            let drafter = (sizing.draft_tokens > 0).then_some(&drafter);
            let on = CudaGraphs::On;
            let cache = cache(cached);
            muse_config(&muse, drafter, sizing, steps, &cache, kv, host, on, 200_100)
        };
        let c = at(&sizing, true, 110 << 30, 128 << 30).unwrap();
        assert_eq!((c.num_blocks, c.window_blocks), (34_254, 7_681));
        assert_eq!((c.host_blocks, c.window_host_blocks), (47_161, 7_381));
        assert_eq!((c.draft_tokens, c.draft_steps), (7, Some(steps.clone())));
        assert_eq!(c.decode_launch, Some(DECODE_LAUNCH));
        assert_eq!((c.num_state_slots, c.max_model_len), (128, 1 << 20));
        let none = at(&sizing, true, 110 << 30, 0).unwrap();
        assert_eq!((none.host_blocks, none.window_host_blocks), (0, 0));

        for (k, cached) in [(0, true), (0, false), (7, true), (7, false)] {
            let sizing = muse_sizing(k);
            let shape = Shape {
                mtp_layers: 7,
                output_bytes_per_token: 0,
                memory: MemoryModel::SharedWindows(muse_dims(&muse, Some(&drafter))),
            };
            let least = cuda_kv_min_bytes(&shape, &sizing, &cache(cached));
            let host = cuda_kv_host_min_bytes(&shape, &sizing, &cache(cached), least);
            let c = at(&sizing, cached, least, host).unwrap();
            assert_eq!((c.num_blocks, c.host_blocks), (8_193, 129));
            let e = at(&sizing, cached, least - 1, host).unwrap_err();
            assert!(e.0.contains(env::KV_DEVICE_BYTES), "{e}");
            let e = at(&sizing, cached, least, host - 1).unwrap_err();
            assert!(e.0.contains(env::KV_HOST_BYTES), "{e}");
        }
    }

    /// No more drafts than the drafter's block holds, and none without a drafter.
    #[test]
    fn muse_drafts_only_with_a_drafter() {
        let (muse, drafter) = muse_released();
        let at = |drafter, k| {
            let (kv, off, on) = (110 << 30, CudaGraphs::Off, cache(true));
            muse_config(
                &muse,
                drafter,
                &muse_sizing(k),
                None,
                &on,
                kv,
                0,
                off,
                200_100,
            )
        };
        at(Some(&drafter), 15).unwrap();
        let e = at(Some(&drafter), 16).unwrap_err();
        assert!(e.0.contains("more than the 15 tokens"), "{e}");
        at(None, 0).unwrap();
        let e = at(None, 1).unwrap_err();
        assert!(e.0.contains("more than the 0 tokens"), "{e}");
    }

    /// The node refuses what the sizing aid does on a B200 at 128 seats.
    #[test]
    fn muse_is_refused_a_budget_its_gpu_cannot_hold() {
        use eidola_common::architecture::MUSE_GLIMMER_DIMS;
        use eidola_common::engine_deployment::SupportedGpu;
        let total = SupportedGpu::B200.memory_bytes;
        let check = |kv: u64| check_muse_device(&MUSE_GLIMMER_DIMS, &muse_sizing(7), kv, total);
        check(135 << 30).unwrap();
        let e = check(137 << 30).unwrap_err();
        assert!(e.0.contains("more than the GPU's"), "{e}");
    }

    /// The shared counts of the executor's working memory, its weights and its pools are
    /// its own allocations: the working memory at the released dimensions too, the rest
    /// built over the synthetic fixture.
    #[test]
    fn muse_memory_is_the_executors_own() {
        use eidola_common::engine_deployment::{
            shared_windows_pools_bytes, shared_windows_scratch_bytes,
        };
        use eidola_engine_cuda::muse::MuseCudaExecutor;
        use eidola_engine_cuda::muse::executor::scratch_bytes;
        use eidola_engine_cuda::qwen::host::HostDevice;
        use eidola_engine_model::muse::{load_drafter, load_reference};
        let config = |muse: &MuseConfig, drafter: &DrafterConfig, sizing: &Sizing, cached| {
            muse_config(
                muse,
                (sizing.draft_tokens > 0).then_some(drafter),
                sizing,
                None,
                &cache(cached),
                400 << 30,
                0,
                CudaGraphs::Off,
                muse.vocab_size as u32,
            )
            .unwrap()
        };
        let tiny = muse_configs(
            "fixtures/muse_tiny_d128/config.json",
            "fixtures/muse_tiny_d128/drafter/config.json",
        );
        for (muse, drafter) in [&muse_released(), &tiny] {
            let dims = muse_dims(muse, Some(drafter));
            for k in [0, 1, 3, 7, 15] {
                for (seats, tokens, max_model_len) in [
                    (1, 16, 1024),
                    (8, 512, 4096),
                    (128, 2048, 4096),
                    (128, 8192, 1 << 20),
                    (512, 8192, 262_144),
                ] {
                    let sizing = Sizing {
                        max_seqs: seats,
                        max_batched_tokens: tokens,
                        max_model_len,
                        ..muse_sizing(k)
                    };
                    let cfg = config(muse, drafter, &sizing, true);
                    assert_eq!(
                        shared_windows_scratch_bytes(&dims, &sizing),
                        scratch_bytes(muse, Some(drafter), &cfg, MUSE_PROFILE).unwrap(),
                        "{k} drafts, {seats} seats, {tokens} tokens, {max_model_len} positions"
                    );
                }
            }
        }

        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../eidola-engine-model/tests/fixtures/muse_tiny_d128");
        let model = load_reference(&dir).unwrap();
        let drafter = load_drafter(&dir.join("drafter"), &model).unwrap();
        let dims = muse_dims(model.config(), Some(drafter.config()));
        for (k, cached) in [(0, false), (3, true)] {
            let sizing = Sizing {
                kv_block_size: 4,
                max_model_len: 1024,
                max_seqs: 4,
                max_batched_tokens: 64,
                ..muse_sizing(k)
            };
            let budget = 4 << 20;
            let cfg = muse_config(
                model.config(),
                (k > 0).then_some(drafter.config()),
                &sizing,
                None,
                &cache(cached),
                budget,
                0,
                CudaGraphs::Off,
                512,
            )
            .unwrap();
            let bytes = shared_windows_pools_bytes(
                &dims,
                &sizing,
                &cache(cached),
                u64::from(cfg.num_blocks),
            );
            // Construction launches nothing.
            let dev = HostDevice::planning_fast(Box::new(|family, _, _, _| panic!("{family}")));
            let ex = MuseCudaExecutor::new(dev, &model, Some(&drafter), cfg).unwrap();
            assert_eq!(ex.pool_bytes(), bytes, "{k} drafts");
            assert!(bytes <= budget);
            let positions = u64::from(sizing.max_model_len) + 16;
            assert_eq!(
                ex.weight_bytes(),
                dims.weights_bytes(k > 0) + positions * dims.rope_bytes_per_position(),
                "{k} drafts"
            );
        }
    }
}
