//! The grammar of an engine deployment's measured configuration, shared by
//! everything that reads one.
//!
//! An Eidola-hosted engine deployment is a `tinfoil-config.yml` whose
//! `eidola-server-engine` container boots from its environment. Three parties
//! read that config and must agree on what it means, so each rule here is the
//! one function they all call:
//!
//! - the node (`eidola-server-engine`), which boots from the values or
//!   refuses to;
//! - the gateway's build (`engine_trust/manifest.rs`), which refuses a pin
//!   for a config the node would refuse, or that it reads differently;
//! - `measure-enclave`, which turns the config into that pin.
//!
//! The node reads every variable under its environment's prefix
//! ([`crate::env`]: `EIDOLA_ENV_PREFIX`, read bare), and a deployment's config
//! declares the prefix it is read under ([`deployment_env`]), so the names
//! here are bare: `MODEL_ID` is `ENGINE_MODEL_ID` in a config that sets
//! `EIDOLA_ENV_PREFIX: "ENGINE_"`, and `MODEL_ID` in an unprefixed
//! development boot.

pub use crate::architecture::{
    Architecture, HybridDims, MemoryModel, PooledDims, Shape, SparseMoeDims, WindowedDims,
};
use crate::env::Env;

/// The node's environment variables, each read under the environment's
/// prefix ([`crate::env::Env::name`]). Every one is required (an empty value
/// counts as missing) except where noted.
pub mod env {
    /// The one model id this node serves.
    pub const MODEL_ID: &str = "MODEL_ID";
    /// Directory holding the model's weights and chat artifacts.
    pub const WEIGHTS_DIR: &str = "WEIGHTS_DIR";
    /// The weights hash the directory must have (64 hex digits).
    pub const WEIGHTS_SHA256: &str = "WEIGHTS_SHA256";
    /// `verified-readonly` (production: a read-only, kernel-verified mount) or
    /// `dev-writable`.
    pub const WEIGHTS_STORAGE: &str = "WEIGHTS_STORAGE";
    /// The bearer tokens the node accepts: the gateway's, or a few separated
    /// by whitespace (each separately revocable, as when rotating the
    /// gateway's or giving another caller its own). The name is singular
    /// because it is a measured deployment's secret name. Secret, so not part
    /// of the measured configuration [`super::parse_measured`] reads, and
    /// never bound to it: the tokens keep anyone but the operator's chosen
    /// callers from spending the node's GPUs, which is the operator's
    /// interest, not a client's.
    pub const GATEWAY_TOKEN: &str = "GATEWAY_TOKEN";
    /// Where the node exports its telemetry over OTLP (`eidola-telemetry`), and
    /// the headers that authenticate it. Secrets, so a measured configuration
    /// names no telemetry vendor; unset or empty, the node exports nothing.
    pub const OTEL_EXPORTER_OTLP_ENDPOINT: &str = "OTEL_EXPORTER_OTLP_ENDPOINT";
    pub const OTEL_EXPORTER_OTLP_HEADERS: &str = "OTEL_EXPORTER_OTLP_HEADERS";
    /// `cpu` or `cuda`.
    pub const EXECUTOR: &str = "EXECUTOR";
    /// Listen address, `host:port`.
    pub const BIND_ADDR: &str = "BIND_ADDR";
    /// Positions per KV block.
    pub const KV_BLOCK_SIZE: &str = "KV_BLOCK_SIZE";
    /// Physical KV blocks per group, including the reserved null block
    /// (`cpu` only).
    pub const KV_BLOCKS: &str = "KV_BLOCKS";
    /// Device memory for the KV pools, in bytes, one value per device the
    /// model runs on, comma-separated in device order; the node derives the
    /// per-group block counts from it (`cuda` only).
    pub const KV_DEVICE_BYTES: &str = "KV_DEVICE_BYTES";
    /// The kernel build output the CUDA executor loads its images from, each
    /// checked against the compiled-in kernel manifest (`cuda` only).
    pub const KERNELS_DIR: &str = "KERNELS_DIR";
    /// Whether the CUDA executor replays captured graphs for decode steps:
    /// `on` or `off` (`cuda` only).
    pub const CUDA_GRAPHS: &str = "CUDA_GRAPHS";
    /// Host memory for the prefix cache's host tier, in bytes: page-locked
    /// memory of the confidential VM where idle entries evicted from the KV
    /// pools under pressure are kept (as ciphertext) instead of dropped. 0
    /// disables the tier; a non-zero value needs the prefix cache. The node
    /// derives the per-group host block counts from it.
    pub const KV_HOST_BYTES: &str = "KV_HOST_BYTES";
    /// Whether the node requires its GPUs in confidential-computing mode
    /// before it opens one: `required` (production; checked through NVML) or
    /// `not-required` (development on a GPU without it) (`cuda` only).
    pub const GPU_CC: &str = "GPU_CC";
    /// Longest sequence (prompt plus completion), in tokens.
    pub const MAX_MODEL_LEN: &str = "MAX_MODEL_LEN";
    /// Sequences per step (and per-sequence state slots).
    pub const MAX_SEQS: &str = "MAX_SEQS";
    /// Query tokens per step.
    pub const MAX_BATCHED_TOKENS: &str = "MAX_BATCHED_TOKENS";
    /// Largest prefill chunk for one sequence in one step.
    pub const MAX_PREFILL_CHUNK: &str = "MAX_PREFILL_CHUNK";
    /// Speculative draft width `k` (MTP depths); 0 disables speculation.
    pub const DRAFT_TOKENS: &str = "DRAFT_TOKENS";
    /// Requests admitted to the engine at once (running plus queued).
    pub const MAX_REQUESTS: &str = "MAX_REQUESTS";
    /// Whether finished keyed requests' KV is kept for reuse (`true` / `false`).
    pub const PREFIX_CACHE: &str = "PREFIX_CACHE";
    /// Prefix-cache idle lifetime, seconds.
    pub const CACHE_IDLE_TTL_SECS: &str = "CACHE_IDLE_TTL_SECS";
    /// Prefix-cache maximum age, seconds.
    pub const CACHE_MAX_AGE_SECS: &str = "CACHE_MAX_AGE_SECS";

    /// Every variable of the measured environment: exactly the names
    /// [`super::parse_measured`] reads. A deployment's env sets these, under
    /// its prefix, and nothing else but the prefix itself, so no variable a
    /// dependency happens to consume (`TOKIO_WORKER_THREADS`,
    /// `RUST_MIN_STACK`, `MALLOC_*`, `LD_*`, `CUDA_*`, …) can reach the node
    /// through its measured config.
    pub const MEASURED: &[&str] = &[
        MODEL_ID,
        WEIGHTS_DIR,
        WEIGHTS_SHA256,
        WEIGHTS_STORAGE,
        EXECUTOR,
        BIND_ADDR,
        KV_BLOCK_SIZE,
        KV_BLOCKS,
        KV_DEVICE_BYTES,
        KERNELS_DIR,
        CUDA_GRAPHS,
        KV_HOST_BYTES,
        GPU_CC,
        MAX_MODEL_LEN,
        MAX_SEQS,
        MAX_BATCHED_TOKENS,
        MAX_PREFILL_CHUNK,
        DRAFT_TOKENS,
        MAX_REQUESTS,
        PREFIX_CACHE,
        CACHE_IDLE_TTL_SECS,
        CACHE_MAX_AGE_SECS,
    ];
}

/// Whether a deployment's measured env sets only [`env::MEASURED`] names
/// under `prefix`, and the variable that names the prefix.
pub fn check_env_names<'a>(
    prefix: &Env,
    names: impl IntoIterator<Item = &'a str>,
) -> Result<(), String> {
    let allowed = |name: &str| {
        name == crate::env::PREFIX_VAR
            || env::MEASURED
                .iter()
                .any(|measured| prefix.name(measured) == name)
    };
    match names.into_iter().find(|name| !allowed(name)) {
        None => Ok(()),
        Some(name) => Err(format!(
            "the engine container's env may not set {name:?}; it sets exactly {} and the \
             node's measured variables under its prefix {:?}",
            crate::env::PREFIX_VAR,
            prefix.prefix()
        )),
    }
}

/// The environment a deployment's measured env is read under: the prefix its
/// `EIDOLA_ENV_PREFIX` names, which a deployment must set, to a valid prefix
/// that is not empty. The platform hands a secret to a container under the
/// secret's own name, and secrets are shared across an organisation, so a
/// deployment's names carry a prefix of their own. `lookup` answers for the
/// config's env.
pub fn deployment_env(lookup: &dyn Fn(&str) -> Option<String>) -> Result<Env, String> {
    let var = crate::env::PREFIX_VAR;
    let prefix = lookup(var).unwrap_or_default();
    if prefix.is_empty() {
        return Err(format!(
            "the engine container's env must set {var}, the prefix the node reads every \
             other variable under"
        ));
    }
    Env::with_prefix(&prefix).map_err(|e| e.to_string())
}

/// Caps on the node's allocation-driving sizes. Each follows from the
/// implemented architectures (MiMo-V2.6-Flash, whose CUDA executor
/// `eidola-engine-cuda`'s `support::check_supported` names, and
/// DeepSeek-V4.1-Flash, whose context window and vocabulary are within
/// MiMo's) and the CUDA executor's own limits, generous but finite.
pub mod caps {
    /// The model's context window (`support::MAX_POSITIONS`, 2^20).
    pub const MAX_MODEL_LEN: u32 = 1 << 20;
    /// Positions per KV block: a block is the attention kernel's page and the
    /// prefix cache's unit of reuse; beyond 1,024 positions paging stops
    /// paying, and the page stride (32-bit) stays far from overflow.
    pub const KV_BLOCK_SIZE: u32 = 1024;
    /// Device memory for the CUDA executor's KV pools on each device: less
    /// than the supported GPU's memory ([`super::SUPPORTED_GPU_MEMORY_BYTES`]), as the
    /// node itself refuses a value not less than its device's. What a
    /// deployment may give the pools, beside its weights and the executor's
    /// own reserve, is [`super::check_fits`]' to say.
    pub const KV_DEVICE_BYTES: u64 = super::SUPPORTED_GPU_MEMORY_BYTES - 1;
    /// Host memory for the prefix cache's host tier: at most 2 TiB, more than
    /// any VM the platform launches. Whether a sizing leaves the VM room for
    /// the rest is [`super::check_fits`]' to say.
    pub const KV_HOST_BYTES: u64 = 2 << 40;
    /// Blocks per KV group (the `cpu` executor's): the device block tables are `i32`
    /// (`kv::GroupGeometry::validate`). The bytes they cost are
    /// [`super::check_fits`]' to size.
    pub const KV_BLOCKS: u32 = i32::MAX as u32;
    /// Sequences per step, which is also the state slots: the sampler's
    /// scratch is rows × the 152,576-entry vocabulary × 4 bytes (625 MB at
    /// 1,024), and each slot holds a block table.
    pub const MAX_SEQS: u32 = 1024;
    /// Query tokens per step: the forward's activation scratch scales with it
    /// (tokens × the 16,384-wide dense intermediate × 2 bytes, 2 GiB at
    /// 65,536).
    pub const MAX_BATCHED_TOKENS: u32 = 65_536;
    /// Largest prefill chunk: bounded by a step's tokens, so the same.
    pub const MAX_PREFILL_CHUNK: u32 = 65_536;
    /// Speculative draft width: MiMo's MTP heads are a handful; the node also
    /// refuses more than the loaded model has.
    pub const DRAFT_TOKENS: u32 = 8;
    /// Speculative draft width with the CUDA executor: the most MTP layers
    /// (`num_nextn_predict_layers`, one per draft depth) an implemented
    /// architecture ships (`crate::architecture::Shape::mtp_layers`;
    /// MiMo-V2.6-Flash's three, `eidola-engine-cuda` `support::MTP_LAYERS`).
    pub const CUDA_DRAFT_TOKENS: u32 = 3;
    /// Admission slots: each may hold a request body of up to
    /// `engine_protocol::MAX_REQUEST_BODY_BYTES` and its parse, which
    /// [`super::check_fits`] sizes against the VM's memory.
    pub const MAX_REQUESTS: u32 = 4096;
}

// The numbers a model fixes (KV bytes per position, the sliding window, the
// drafter's layers, the executor's per-token scratch) are its architecture's:
// `crate::architecture::Shape`, read through `Architecture::devices`.

/// Retention points a keyed sequence may hold per sliding group with the
/// prefix cache enabled (the node's `cuda::RETENTION_POINTS`).
pub const RETENTION_POINTS: u64 = 3;

/// The B300, the largest GPU the CUDA executor runs on (`eidola-engine-cuda`:
/// Blackwell, `sm_103a`), by the name its driver reports. The grammar's caps
/// are its; a deployment names its own GPU ([`SupportedGpu`]).
pub const SUPPORTED_GPU: &str = "NVIDIA B300 SXM6 AC";

/// The B300's device memory, in bytes, as its driver reports it
/// (`cuDeviceTotalMem`, the node's `/v1/engine/info` `device.memory_bytes`
/// on that part): about 267.7 GiB, not the 288 GB of HBM it is sold with.
pub const SUPPORTED_GPU_MEMORY_BYTES: u64 = 287_428_640_768;

/// A GPU the CUDA executor runs on: the name its driver reports and its
/// device memory as the driver reports it, which [`check_fits`] sizes a
/// deployment's device allocations against.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SupportedGpu {
    pub name: &'static str,
    pub memory_bytes: u64,
}

impl SupportedGpu {
    /// The NVIDIA B300 SXM6 AC ([`SUPPORTED_GPU`]).
    pub const B300: SupportedGpu = SupportedGpu {
        name: SUPPORTED_GPU,
        memory_bytes: SUPPORTED_GPU_MEMORY_BYTES,
    };

    /// The NVIDIA B200 (Blackwell, `sm_100a`): 183,359 MiB, about 179.1 GiB,
    /// as its driver reports it on a node (whole MiB, as the B300's byte
    /// count also is).
    pub const B200: SupportedGpu = SupportedGpu {
        name: "NVIDIA B200",
        memory_bytes: 183_359 << 20,
    };

    /// Every supported GPU.
    pub const ALL: [SupportedGpu; 2] = [SupportedGpu::B300, SupportedGpu::B200];
}

/// Device memory the CUDA executor holds whatever its sizing: the CUDA
/// context, the loaded kernel modules, the decode graphs' captures (a few
/// MiB a rung; with drafting, a ladder each for `k` drafts and for none), and the slack of the weights' device layouts over their file
/// bytes (each fused QKV chunk padded to whole 128-row tiles, norm and bias
/// vectors widened to f32): 4 GiB.
pub const DEVICE_FIXED_RESERVE_BYTES: u64 = 4 << 30;

/// Sampler rows per seat (`MAX_SEQS`): one without drafting; with `k`
/// drafts, a step keeps `k` draft distributions, `k + 1` target
/// distributions (`draft::probs_rows`).
pub fn sampler_rows(draft_tokens: u32) -> u64 {
    if draft_tokens == 0 {
        1
    } else {
        2 * u64::from(draft_tokens) + 1
    }
}

/// Rows of the hidden size (4,096 f32, 16 KiB) a drafting executor keeps
/// per seat for `k` drafts: the slot's drafter state (every depth's level
/// at each of the `k + 1` positions a step can leave it at), and the step's
/// level rows (`draft::Levels`: `k` loaded, `2 (k + 1) k` write-only).
pub fn drafter_seat_rows(draft_tokens: u32) -> u64 {
    let k = u64::from(draft_tokens);
    if k == 0 {
        return 0;
    }
    (k + 1) * k + k + 2 * (k + 1) * k
}

/// Step-table bytes a drafting executor may hold per seat beside its global
/// page lists, in a graph's table and an eager step's together: every other
/// per-row array of a drafted step (copy lists, token ids, positions, KV
/// targets, work lists, the drafter's one-position page lists, sampler and
/// acceptance rows; about 2,400 words a table for three depths), bounded by
/// 32 KiB. An eager step's arrays per token beyond those (about 30 words for
/// three depths) are inside [`WindowedDims::step_token_device_bytes`]' rounding.
pub const DRAFT_TABLE_SEAT_BYTES: u64 = 32 << 10;

/// Query slots a step of decode rows takes when every seat has one:
/// `MAX_SEQS × (1 + DRAFT_TOKENS)`, a row's token and its drafts. The
/// grammar holds `MAX_BATCHED_TOKENS` to at least this ([`parse_measured`]).
pub fn decode_step_tokens(sizing: &Sizing) -> u64 {
    u64::from(sizing.max_seqs) * (u64::from(sizing.draft_tokens) + 1)
}

/// Keys per chunk of the CUDA executor's split global attention
/// (`eidola-engine-cuda` `attention::SPLIT_KEYS`): a global row's keys are
/// reduced in chunks of this many positions, each a partial row, then merged.
pub const SPLIT_ATTENTION_KEYS: u64 = 1024;

/// Split attention's partial-row scratch (`eidola-engine-cuda`
/// `executor::split_partial_rows`): the most tokens a captured step holds,
/// `min(MAX_SEQS × (1 + DRAFT_TOKENS), MAX_BATCHED_TOKENS)`, times the
/// chunks of a `MAX_MODEL_LEN` sequence. Saturates.
pub fn split_partial_rows(sizing: &Sizing) -> u64 {
    u64::from(sizing.max_seqs)
        .saturating_mul(u64::from(sizing.draft_tokens) + 1)
        .min(u64::from(sizing.max_batched_tokens))
        .max(1)
        .saturating_mul(u64::from(sizing.max_model_len.max(1)).div_ceil(SPLIT_ATTENTION_KEYS))
}

/// Step-table bytes a drafting executor holds per seat for each chunk of
/// [`SPLIT_ATTENTION_KEYS`] of `MAX_MODEL_LEN`: a row's global work items
/// (its verify run cut in at most two pieces at a 64-key boundary, each a
/// work item per chunk, three words each), in a graph's table and an eager
/// step's.
pub const DRAFT_TABLE_SEAT_BYTES_PER_CHUNK: u64 = 2 * 2 * 3 * 4;

/// Device memory the CUDA executor takes beside its weights and KV pools,
/// bounded from above, for a model of shape `shape`:
/// [`DEVICE_FIXED_RESERVE_BYTES`], and by its memory model the step's scratch,
/// what each seat keeps, the device block tables and the RoPE tables
/// (`windowed_reserve_bytes`, `pooled_reserve_bytes`, `recurrent_reserve_bytes`,
/// `sparse_moe_reserve_bytes`). Saturates.
pub fn cuda_device_reserve_bytes(shape: &Shape, sizing: &Sizing) -> u64 {
    DEVICE_FIXED_RESERVE_BYTES.saturating_add(match &shape.memory {
        MemoryModel::Windowed(dims) => windowed_reserve_bytes(dims, sizing),
        MemoryModel::Pooled(dims) => pooled_reserve_bytes(dims, sizing),
        MemoryModel::Hybrid(dims) => recurrent_reserve_bytes(dims, sizing),
        MemoryModel::SparseMoe(dims) => sparse_moe_reserve_bytes(dims, sizing),
    })
}

/// Bytes of block tables for every seat, one copy: `MAX_SEQS` ×
/// ⌈`MAX_MODEL_LEN` / `KV_BLOCK_SIZE`⌉ `i32` entries per KV group
/// ([`kv_groups`]). Saturates.
fn block_table_bytes(sizing: &Sizing) -> u64 {
    u64::from(sizing.max_seqs)
        .saturating_mul(blocks_per_seq(sizing))
        .saturating_mul(4 * kv_groups(sizing.draft_tokens))
}

/// KV blocks one `MAX_MODEL_LEN` sequence takes.
fn blocks_per_seq(sizing: &Sizing) -> u64 {
    u64::from(sizing.max_model_len).div_ceil(u64::from(sizing.kv_block_size.max(1)))
}

/// A windowed model's reserve ([`cuda_device_reserve_bytes`]):
/// [`WindowedDims::step_token_device_bytes`] per `MAX_BATCHED_TOKENS`,
/// [`WindowedDims::expert_floor_device_bytes`], per `MAX_SEQS`
/// [`sampler_rows`] of [`WindowedDims::sampler_row_device_bytes`], the device
/// block tables, the RoPE tables over `MAX_MODEL_LEN`, and split
/// attention's [`split_partial_rows`] of
/// [`WindowedDims::split_partial_row_bytes`]. With
/// `DRAFT_TOKENS` `k` > 0, per `MAX_SEQS` also [`drafter_seat_rows`] rows of
/// [`WindowedDims::hidden_row_bytes`], [`DRAFT_TABLE_SEAT_BYTES`], the global page lists of a drafted
/// step's table four times over (a graph's and an eager step's, each a row's
/// pages twice when its verify run is cut at a 64-key boundary, one `i32` per
/// block of `MAX_MODEL_LEN`), and [`DRAFT_TABLE_SEAT_BYTES_PER_CHUNK`] per
/// chunk of `MAX_MODEL_LEN`. The MTP layers' own scratch (their
/// copy lists, 36 bytes a token) and the drafted step's copy of the target's
/// states (one hidden row a token) are inside
/// [`WindowedDims::step_token_device_bytes`]' rounding, and their weights
/// inside the pack. Saturates.
fn windowed_reserve_bytes(dims: &WindowedDims, sizing: &Sizing) -> u64 {
    let per_seat = sampler_rows(sizing.draft_tokens)
        .saturating_mul(dims.sampler_row_device_bytes)
        .saturating_add(
            drafter_seat_rows(sizing.draft_tokens).saturating_mul(dims.hidden_row_bytes),
        )
        .saturating_add(if sizing.draft_tokens > 0 {
            let chunks = u64::from(sizing.max_model_len).div_ceil(SPLIT_ATTENTION_KEYS);
            DRAFT_TABLE_SEAT_BYTES
                .saturating_add(blocks_per_seq(sizing).saturating_mul(4 * 4))
                .saturating_add(chunks.saturating_mul(DRAFT_TABLE_SEAT_BYTES_PER_CHUNK))
        } else {
            0
        });
    u64::from(sizing.max_batched_tokens)
        .saturating_mul(dims.step_token_device_bytes)
        .saturating_add(dims.expert_floor_device_bytes)
        .saturating_add(u64::from(sizing.max_seqs).saturating_mul(per_seat))
        .saturating_add(block_table_bytes(sizing))
        .saturating_add(split_partial_rows(sizing).saturating_mul(dims.split_partial_row_bytes))
        .saturating_add(
            u64::from(sizing.max_model_len).saturating_mul(dims.rope_bytes_per_position),
        )
}

/// A pooled model's reserve ([`cuda_device_reserve_bytes`]):
/// [`step_scratch_bytes`], the device block tables, and the RoPE tables over
/// `MAX_MODEL_LEN`. Saturates.
fn pooled_reserve_bytes(dims: &PooledDims, sizing: &Sizing) -> u64 {
    step_scratch_bytes(dims, sizing)
        .saturating_add(block_table_bytes(sizing))
        .saturating_add(
            u64::from(sizing.max_model_len).saturating_mul(dims.rope_bytes_per_position),
        )
}

/// State buffers of a recurrent model's pool (Qwen3.8's): the reserved zero
/// state and, per seat (`MAX_SEQS`), its base, the one fresh buffer a step
/// may store for it, and with the prefix cache [`RETENTION_POINTS`]
/// snapshots (its branch, regeneration and continuation points):
/// 1 + `MAX_SEQS` × (2 + `P`). The serving core's minimum progress needs
/// 1 + 2 × `MAX_SEQS` (`eidola-engine/AGENTS.md` → State pool); the rest
/// holds snapshots, as the sliding pools hold retained windows
/// ([`cuda_kv_min_bytes`]). Saturates.
pub fn recurrent_state_buffers(sizing: &Sizing, cache: &CacheConfig) -> u64 {
    let points = if cache.enabled { RETENTION_POINTS } else { 0 };
    u64::from(sizing.max_seqs)
        .saturating_mul(2 + points)
        .saturating_add(1)
}

/// Bytes of one KV block of a recurrent model on the device, every group
/// together: the target's attention layers and, drafting, the drafter's
/// layer and its block's boundary tap. Every group holds one count of
/// blocks. Saturates.
pub fn recurrent_kv_block_bytes(dims: &HybridDims, sizing: &Sizing) -> u64 {
    let b = u64::from(sizing.kv_block_size.max(1));
    let target = b.saturating_mul(dims.kv_bytes_per_position());
    if sizing.draft_tokens > 0 {
        target
            .saturating_add(b.saturating_mul(dims.drafter_kv_bytes_per_position()))
            .saturating_add(dims.tap_bytes())
    } else {
        target
    }
}

/// Device bytes a recurrent model's executor keeps per seat: its live
/// state image, its tail of `KV_BLOCK_SIZE − 1 + DRAFT_TOKENS` positions,
/// and `DRAFT_TOKENS + 1` kept normed states. Saturates.
pub fn recurrent_seat_bytes(dims: &HybridDims, sizing: &Sizing) -> u64 {
    let k = u64::from(sizing.draft_tokens);
    let tail = u64::from(sizing.kv_block_size.max(1)) - 1 + k;
    dims.state_image_bytes()
        .saturating_add(tail.saturating_mul(dims.tail_bytes_per_position()))
        .saturating_add((k + 1).saturating_mul(dims.kept_row_bytes()))
}

/// Bounds the program's allocations of no row (the sink, the status and
/// zero rows, each allocation's eight-byte floor).
const RECURRENT_SCRATCH_FIXED_BYTES: u64 = 64 << 10;

/// Step-table words a row of a forward takes besides its attention's pages:
/// its token, positions, KV target, DeltaNet sequence and copy items, its
/// FA2 request and work items, sampling and acceptance words. Bounded from
/// above by the node's `cuda::tests`, which hold the executor's tables to it.
pub const RECURRENT_TABLE_ROW_WORDS: u64 = 1024;

/// Words of one step table at its largest, for a recurrent model's executor
/// (`eidola-engine-cuda`'s `qwen::plan`): per target row (the `N` host
/// tokens and drafts of passes A and B) the pages of a `MAX_MODEL_LEN + k +
/// 1`-position sequence, a word a block, and per drafter row (with drafting,
/// `N + 2Sk`: the host positions, the chain and the accepted drafts'
/// rewrite) a word a position (the drafter's pages are positions), each with
/// [`RECURRENT_TABLE_ROW_WORDS`]. Saturates.
pub fn recurrent_table_words(sizing: &Sizing) -> u64 {
    let n = u64::from(sizing.max_batched_tokens);
    let s = u64::from(sizing.max_seqs);
    let k = u64::from(sizing.draft_tokens);
    let positions = u64::from(sizing.max_model_len) + k + 1;
    let blocks = positions.div_ceil(u64::from(sizing.kv_block_size.max(1)));
    let target = n.saturating_mul(blocks.saturating_add(RECURRENT_TABLE_ROW_WORDS));
    let drafter = if k > 0 {
        n.saturating_add(s.saturating_mul(2 * k))
            .saturating_mul(positions.saturating_add(RECURRENT_TABLE_ROW_WORDS))
    } else {
        0
    };
    target.saturating_add(drafter)
}

/// Keys per chunk of FA2's split attention (`eidola-engine-cuda`'s
/// `qwen::plan::SPLIT_KEYS`): a row's keys are reduced in chunks of this
/// many positions, each a partial row.
pub const RECURRENT_SPLIT_KEYS: u64 = 512;

/// Keys a forward row's partial rows are counted at for FA2's scratch
/// (`qwen::plan::PARTIAL_KEYS`): a prefill whose rows need more partial
/// rows runs its attention in passes.
pub const RECURRENT_PARTIAL_KEYS: u64 = 1024;

/// A recurrent model's step scratch in the fast profile (the executor's
/// `capacities` and `program::alloc_scratch`, sized once at construction,
/// plus its step tables), bounded from above. With `N` =
/// `MAX_BATCHED_TOKENS`, `S` = `MAX_SEQS`, `k` = `DRAFT_TOKENS`, `B` =
/// `KV_BLOCK_SIZE`, the tail `T` = `B − 1 + k`, the forward's rows `R` =
/// max(`N`, `Sk`), padded to 4, and the head's rows `H` = max(`S`, `Sk`, 64):
///
/// - per row of `R`, [`HybridDims::program_row_bytes`]; pass A's and pass
///   B's normed rows;
/// - the DeltaNet's staging: max(`N + ST`, `Sk`) staged positions
///   ([`HybridDims::staged_position_bytes`]) and three more convolution rows a
///   seat;
/// - FA2's partial rows: `R` rows times the `MAX_MODEL_LEN + k + 1` positions
///   over [`RECURRENT_PARTIAL_KEYS`], or a decode rung's `S(k + 1)` rows times
///   the chunks of [`RECURRENT_SPLIT_KEYS`], the more
///   ([`HybridDims::partial_row_bytes`]):
///   about 12 bytes per row and position of the context at Qwen3.8's shape,
///   where the exact profile's scores, which this profile does not allocate,
///   take 96 a layer;
/// - the head's input, its f32 output (or the drafter's and the stacked
///   `a`/`b` projections', the largest), the target's logit rows, max(`S`,
///   64) and `Sk` more, and the drafter's (`H`), f32 over the head's rows, and the
///   sampler's f64 distributions: `S` plain, `S(k + 1)` target and `Sk` draft,
///   plus an allowance of `S` vocabulary rows for sampler work;
/// - the padding rows of the row copies, the draft lanes and the read-back;
/// - the step tables: the rungs' fixed table and the eager table, which grows
///   to a power of two, together at most three times
///   [`recurrent_table_words`] words;
/// - `RECURRENT_SCRATCH_FIXED_BYTES` (64 KiB).
///
/// Saturates.
pub fn recurrent_step_scratch_bytes(dims: &HybridDims, sizing: &Sizing) -> u64 {
    let pad4 = |x: u64| x.next_multiple_of(4).max(4);
    let n = u64::from(sizing.max_batched_tokens);
    let s = u64::from(sizing.max_seqs);
    let k = u64::from(sizing.draft_tokens);
    let b = u64::from(sizing.kv_block_size.max(1));
    let tail = b - 1 + k;
    let positions = u64::from(sizing.max_model_len).saturating_add(k + 1);
    let (h, v) = (dims.hidden, dims.vocab);
    let rows = n.max(s * k);
    let r = pad4(rows);
    let head = s.max(s * k).max(64);
    let staged = n.saturating_add(s.saturating_mul(tail)).max(s * k);
    let conv_rows = 3 * s + staged;
    let partial_rows = rows
        .saturating_mul(positions.div_ceil(RECURRENT_PARTIAL_KEYS).max(1))
        .max((s * (k + 1)).saturating_mul(positions.div_ceil(RECURRENT_SPLIT_KEYS).max(1)));
    let head_tmp = (pad4(head) * v).max(r * h).max(r * dims.ab_rows()) * 4;
    let logit_rows = s.max(64) + s * k + head;
    let distributions = s + s * (k + 1) + (s * k).max(1) + s;
    let pad_conv = 3 * s + s * (1 + tail) + 3 * 4 * s + 4 * s;
    let pad_ab = s * (1 + tail) + s;
    let pad_h = s * (k + 1) + s * ((k + 1) / b + 1) + s * k + s;
    let readback = 1 + s + s * (k + 1) + s;
    r.saturating_mul(dims.program_row_bytes())
        .saturating_add((pad4(n) + pad4((s * k).max(1))) * h * 2)
        .saturating_add(staged.saturating_mul(dims.staged_position_bytes()))
        .saturating_add(conv_rows.saturating_mul(dims.conv_row_bytes()))
        .saturating_add(partial_rows.saturating_mul(dims.partial_row_bytes()))
        .saturating_add(pad4(head) * h * 2 + head_tmp)
        .saturating_add(logit_rows.saturating_mul(v * 4))
        .saturating_add(distributions.saturating_mul(v * 8))
        .saturating_add(
            pad_conv * dims.conv_row_bytes()
                + pad_ab * dims.ab_row_bytes()
                + s.max(s * k) * dims.value_row_bytes()
                + pad_h * h * 2
                + (s * k + s) * 4
                + (s * k).max(1) * 4
                + n.max(s * k) * 4
                + readback * 4,
        )
        .saturating_add(recurrent_table_words(sizing).saturating_mul(3 * 4))
        .saturating_add(RECURRENT_SCRATCH_FIXED_BYTES)
}

/// A recurrent model's reserve ([`cuda_device_reserve_bytes`]):
/// [`recurrent_seat_bytes`] for every seat and the padding rows' seat, the RoPE
/// tables over `MAX_MODEL_LEN + DRAFT_TOKENS + 1` positions, and
/// [`recurrent_step_scratch_bytes`]. Saturates.
fn recurrent_reserve_bytes(dims: &HybridDims, sizing: &Sizing) -> u64 {
    let rope_positions = u64::from(sizing.max_model_len) + u64::from(sizing.draft_tokens) + 1;
    (u64::from(sizing.max_seqs) + 1)
        .saturating_mul(recurrent_seat_bytes(dims, sizing))
        .saturating_add(rope_positions.saturating_mul(dims.rope_bytes_per_position()))
        .saturating_add(recurrent_step_scratch_bytes(dims, sizing))
}

/// KV positions of a sparse-MoE model's device pool for each buffer of its
/// state pool's margin ([`sparse_moe_state_buffers`]): about one cached
/// conversation's KV for each snapshot it is continued from.
pub const SPARSE_MOE_POSITIONS_PER_STATE: u64 = 8192;

/// State buffers of a sparse-MoE model's pool (Qwen4's) beside `kv_blocks`
/// KV blocks: the reserved zero state, a base per seat (`MAX_SEQS`, `S`),
/// and a shared margin of max(`S` / 4, 16, `P` /
/// [`SPARSE_MOE_POSITIONS_PER_STATE`]), `P` the pool's `kv_blocks` ×
/// `KV_BLOCK_SIZE` positions, with or without the prefix cache. A Qwen4
/// state image is about 66 MB, so the pool holds no snapshot a seat: a row
/// writes its last boundary into its base in place unless a cache entry
/// holds that base, and the margin holds those fresh buffers and the cache's
/// snapshots (conversations' continuation points, and branch and
/// regeneration points), pooled across seats. A cached conversation keeps
/// its KV and its continuation point's snapshot, so the margin grows with
/// the KV the cache can hold, and neither pool runs out long before the
/// other. The core reclaims snapshots least recently used first, demoting
/// them to the host tier when there is one, unpins a sequence's branch and
/// regeneration points under pressure, and preempts the newest sequence when
/// no buffer is left. Saturates.
pub fn sparse_moe_state_buffers(sizing: &Sizing, kv_blocks: u64) -> u64 {
    let seats = u64::from(sizing.max_seqs);
    let positions = kv_blocks.saturating_mul(u64::from(sizing.kv_block_size));
    let margin = (seats / 4)
        .max(16)
        .max(positions / SPARSE_MOE_POSITIONS_PER_STATE);
    seats.saturating_add(margin).saturating_add(1)
}

/// KV positions of a hybrid model's host tier (Qwen3.8's, Qwen4's) for each
/// state image it holds: the device margin's rate
/// ([`SPARSE_MOE_POSITIONS_PER_STATE`]), about one cached conversation's KV
/// for its continuation point's snapshot.
pub const HOST_TIER_POSITIONS_PER_STATE: u64 = SPARSE_MOE_POSITIONS_PER_STATE;

/// State images a hybrid model's host tier of `kv_blocks` KV blocks holds:
/// the reserved buffer and one per [`HOST_TIER_POSITIONS_PER_STATE`]
/// positions of its KV, at least one. The tier seats no sequence, so it holds
/// none of the device pool's bases or fresh buffers: only the snapshots the
/// cache demotes, each with its conversation's KV. Saturates.
pub fn hybrid_host_state_buffers(sizing: &Sizing, kv_blocks: u64) -> u64 {
    let positions = kv_blocks.saturating_mul(u64::from(sizing.kv_block_size));
    positions
        .div_ceil(HOST_TIER_POSITIONS_PER_STATE)
        .max(1)
        .saturating_add(1)
}

/// A hybrid model's host tier from `kv_host_bytes` (Qwen3.8's node,
/// `cuda::derive_qwen_host_pools`, and Qwen4's,
/// `cuda::derive_qwen4_host_pools`): the most KV blocks of `block` bytes, at
/// most `i32::MAX`, whose blocks and [`hybrid_host_state_buffers`] images of
/// `image` bytes fit the budget, and that state count; `None` when fewer
/// than two blocks fit (the null block, and one to hold an entry). The blocks
/// and images are split by conversation, not in the device pools' mix, which
/// holds a base and fresh buffers for every seat.
pub fn hybrid_host_pools(
    sizing: &Sizing,
    block: u64,
    image: u64,
    kv_host_bytes: u64,
) -> Option<(u64, u64)> {
    let bytes = |n: u64| {
        u128::from(n) * u128::from(block)
            + u128::from(hybrid_host_state_buffers(sizing, n)) * u128::from(image)
    };
    let h = u128::from(kv_host_bytes);
    // A block costs its bytes and its share of an image; the two images the
    // rounding and the reserved buffer add bound the rest, so this many fit.
    let per_block = u128::from(block) * u128::from(HOST_TIER_POSITIONS_PER_STATE)
        + u128::from(sizing.kv_block_size) * u128::from(image);
    let mut n = h.saturating_sub(2 * u128::from(image)) * u128::from(HOST_TIER_POSITIONS_PER_STATE)
        / per_block.max(1);
    let cap = i32::MAX as u128;
    n = n.min(cap);
    while n < cap && bytes(n as u64 + 1) <= h {
        n += 1;
    }
    let n = n as u64;
    (n >= 2 && bytes(n) <= h).then(|| (n, hybrid_host_state_buffers(sizing, n)))
}

/// Device bytes of a sparse-MoE model's pools of `kv_blocks` KV blocks: the
/// blocks with the [`sparse_moe_pad_blocks`] past them, and the
/// [`sparse_moe_state_buffers`] beside them. Saturates.
pub fn sparse_moe_pools_bytes(dims: &SparseMoeDims, sizing: &Sizing, kv_blocks: u64) -> u64 {
    kv_blocks
        .saturating_add(sparse_moe_pad_blocks(sizing))
        .saturating_mul(sparse_moe_kv_block_bytes(dims, sizing))
        .saturating_add(
            sparse_moe_state_buffers(sizing, kv_blocks).saturating_mul(dims.state_image_bytes()),
        )
}

/// A sparse-MoE model's device pools from `kv_device_bytes` (Qwen4's node,
/// `cuda::derive_qwen4_pools`): the most KV blocks, at most `i32::MAX`,
/// whose [`sparse_moe_pools_bytes`] fit the budget, and their
/// [`sparse_moe_state_buffers`]; `None` when not even the state pool of no
/// blocks fits.
pub fn sparse_moe_device_pools(
    dims: &SparseMoeDims,
    sizing: &Sizing,
    kv_device_bytes: u64,
) -> Option<(u64, u64)> {
    let fits = |n: u64| sparse_moe_pools_bytes(dims, sizing, n) <= kv_device_bytes;
    if !fits(0) {
        return None;
    }
    // The bytes grow with the blocks: the most that fit, by bisection.
    let block = sparse_moe_kv_block_bytes(dims, sizing).max(1);
    let (mut lo, mut hi) = (0u64, (kv_device_bytes / block).min(i32::MAX as u64));
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if fits(mid) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    Some((lo, sparse_moe_state_buffers(sizing, lo)))
}

/// Pad blocks the CUDA executor of a sparse-MoE model (Qwen4's) keeps past
/// every KV pool's count, where a decode rung's padding rows write: the
/// blocks a padding row's positions (its own, its drafts' and the drafter's
/// one later) span, `(2k + 1) / B + 1`.
pub fn sparse_moe_pad_blocks(sizing: &Sizing) -> u64 {
    (2 * u64::from(sizing.draft_tokens) + 1) / u64::from(sizing.kv_block_size.max(1)) + 1
}

/// Bytes of one KV block of a sparse-MoE model on the device, every group
/// together: the target's attention layers (BF16 K and V, then their
/// indexer keys) and, drafting, the drafter's layer the same way with its
/// block's boundary tap. Every group holds one count of blocks. Saturates.
pub fn sparse_moe_kv_block_bytes(dims: &SparseMoeDims, sizing: &Sizing) -> u64 {
    let b = u64::from(sizing.kv_block_size.max(1));
    let target = b
        .saturating_mul(dims.kv_bytes_per_position())
        .saturating_add(dims.index_block_bytes(dims.attention_layers, b));
    if sizing.draft_tokens > 0 {
        target
            .saturating_add(b.saturating_mul(2 * dims.kv_width() * 2))
            .saturating_add(dims.index_block_bytes(1, b))
            .saturating_add(dims.tap_bytes())
    } else {
        target
    }
}

/// Device bytes a sparse-MoE model's executor keeps per seat: its live
/// state image, its tail ring of `KV_BLOCK_SIZE − 1 + DRAFT_TOKENS`
/// positions (at least one), and `DRAFT_TOKENS + 1` kept rows of its
/// streams. Saturates.
pub fn sparse_moe_seat_bytes(dims: &SparseMoeDims, sizing: &Sizing) -> u64 {
    let k = u64::from(sizing.draft_tokens);
    let tail = (u64::from(sizing.kv_block_size.max(1)) - 1 + k).max(1);
    dims.state_image_bytes()
        .saturating_add(tail.saturating_mul(dims.tail_bytes_per_position()))
        .saturating_add((k + 1).saturating_mul(dims.kept_row_bytes()))
}

/// Bytes of a sampling row's work area (`eidola-engine-cuda`'s
/// `qwen_sampler::SAMPLE_WORK_ROW`).
pub const SAMPLE_WORK_ROW_BYTES: u64 = 20_608;

/// Bytes of one candidate position's acceptance work (`qwen_sampler::ACCEPT_WORK_ROW`).
pub const ACCEPT_WORK_ROW_BYTES: u64 = 2_064;

/// Rows the sparse attention gathers at once (`qwen4::program::ATTN_CHUNK`).
pub const SPARSE_ATTENTION_CHUNK: u64 = 32;

/// Rows of the fast profile's expert blocks (`eidola-engine-cuda`'s
/// `mimo::engine_ops::EXPERT_BLOCK_ROWS`): its placement rounds each expert's
/// run of routed pairs to whole blocks.
pub const SPARSE_MOE_EXPERT_BLOCK_ROWS: u64 = 128;

/// Experts the fast profile's placement pads a block for
/// (`mimo::support::EXPERTS`), whatever the model routes to.
pub const SPARSE_MOE_PLACEMENT_EXPERTS: u64 = 256;

/// Keys a fast-profile attention split covers (`fa2_d256::LIST_SPLIT_KEYS`):
/// a query's selection makes one partial state a split.
pub const SPARSE_MOE_LIST_SPLIT_KEYS: u64 = 256;

/// Parts of the fast profile's widest split product a row of the hidden
/// size: its split BF16 projections (`qwen4::cutlass::BF16_SPLITS`) are at
/// most four parts of `hidden` rows or of fewer values.
pub const SPARSE_MOE_SPLIT_PARTS: u64 = 4;

/// Bounds the fast profile's buffers of no row: the placement's counts and
/// scratch, each expert's end row, the grouped GEMM's arrays and its
/// workspace (on any supported GPU), the attention's sinks.
pub const SPARSE_MOE_FAST_FIXED_BYTES: u64 = 8 << 20;

/// Words a sparse-MoE pass table holds per row: its positions, targets,
/// table, where its list's pages start, row copies and the rest
/// (`qwen4::scratch`'s `ROW_WORDS`); a sequence's page and KV tables are its
/// rows' together, and its list's pages are written into the step scratch.
pub const SPARSE_MOE_TABLE_ROW_WORDS: u64 = 1024;

/// Words a sparse-MoE pass table holds besides its rows', its alignment in
/// the step's program included (`qwen4::scratch`'s `PASS_WORDS` and
/// `PASS_ALIGN_WORDS`).
pub const SPARSE_MOE_TABLE_PASS_WORDS: u64 = 4096 + 64 * 64;

/// The table ring's least size (`qwen4::program::TABLE_RING_MIN`).
const SPARSE_MOE_TABLE_RING_MIN: u64 = 1 << 20;

/// The key width the DeltaNet's staged queries and keys take, whatever the
/// model's (`eidola-engine-cuda`'s `deltanet::KEY_DIM`).
const SPARSE_MOE_DELTANET_KEY_DIM: u64 = 128;

/// A sparse-MoE model's step scratch, bounded from above in either profile:
/// the buffers its step program grows to (`eidola-engine-cuda`'s
/// `qwen4::program::buffer_bytes`, each allocated at the next power of two),
/// its table ring, its decode rungs' tables and every seat's resident tables,
/// at the most any pass of the
/// sizing needs (`qwen4::scratch::scratch_bound`, the executor's own bound,
/// which the node's tests hold below this one). With `N` =
/// `MAX_BATCHED_TOKENS`, `S` = `MAX_SEQS`, `k` = `DRAFT_TOKENS`, `B` =
/// `KV_BLOCK_SIZE`, the tail `T` = `B − 1 + k`, `G` the groups of a
/// `MAX_MODEL_LEN` sequence:
///
/// - a pass's rows `R` = max(`N`, `S`) (a step's drafts count among its
///   `N` tokens): per row the streams, the
///   mixers', blocks', DeltaNet's, n-gram's, attention's and the experts'
///   rows (the routed pairs, by the larger of the profiles' paddings: the
///   fast one's a block more an expert of
///   [`SPARSE_MOE_PLACEMENT_EXPERTS`]), the
///   fast profile's split products and attention partials;
/// - the DeltaNet's staged positions, `N + Sk` (a live image runs at most
///   `k` positions behind, the node's state strategy), and three convolution
///   rows (or the injection's history) a seat more;
/// - the exact profile's gather of [`SPARSE_ATTENTION_CHUNK`] rows of a
///   whole selection, its scores and its gather table;
/// - the head's `S(k + 1)` rows of input and f32 logits, the drafter's f32
///   logits at its `S` drafting rows (a drafting row is one position, so a
///   pass heads at most `S` rows), and the sampler's f64 distributions,
///   drafts, work areas and read-back;
/// - a decode rung's inert copies, at most the widest row a copy moves for
///   each of a rung's most copies;
/// - the table ring, twice the largest step's program, allocated once at
///   that size: per pass, each row's words, for the target's pass over `N`
///   rows, the drafter's over `N` rows (and the closing groups' tables, `G`
///   words and one a close) and each chain depth's over `S`; and the decode
///   rungs' one table, the largest rung's program (the target over its rows
///   and their drafts);
/// - every seat's resident tables and the padding rows' seat's, for the
///   target and, drafting, the drafter: a page table of `G + 1` words to a
///   whole block's pages (the drafter's score table its words from the
///   second) and a KV table of a word a block and one more;
/// - `RECURRENT_SCRATCH_FIXED_BYTES` (64 KiB),
///   [`SPARSE_MOE_FAST_FIXED_BYTES`], and half the largest buffer but the
///   ring: a buffer's replacement is allocated before the one it replaces is
///   freed (the ring's once, from its least size).
///
/// Saturates.
pub fn sparse_moe_step_scratch_bytes(dims: &SparseMoeDims, sizing: &Sizing) -> u64 {
    let pow2 = |x: u64| x.max(8).checked_next_power_of_two().unwrap_or(u64::MAX);
    let n = u64::from(sizing.max_batched_tokens);
    let s = u64::from(sizing.max_seqs);
    let k = u64::from(sizing.draft_tokens);
    let b = u64::from(sizing.kv_block_size.max(1));
    let d = dims;
    let (sw, hid, cd, vd, v) = (
        d.stream_width(),
        d.hidden,
        d.conv_dim(),
        d.value_dim(),
        d.vocab,
    );
    let r = n.max(s).max(1);
    let staged = n.saturating_add(s.saturating_mul(k)).max(1);
    let conv_rows = staged.saturating_add(3 * s).max(4);
    let ng_rows = staged.saturating_add(d.ngram_history * s);
    let head = (s * (k + 1)).max(1);
    let samples = (s * (k + 1)).max(1);
    let drafting = s.max(1);
    let pairs = r.saturating_mul(d.top_k);
    let block_rows = SPARSE_MOE_EXPERT_BLOCK_ROWS;
    let m_pad = pairs.next_multiple_of(4).max(4).max(
        pairs
            .saturating_add(pairs.min(SPARSE_MOE_PLACEMENT_EXPERTS) * (block_rows - 1))
            .div_ceil(block_rows)
            * block_rows,
    );
    let chunk = r.min(SPARSE_ATTENTION_CHUNK);
    let lcap = d.selection_positions();
    let kvw = d.kv_width();
    let qw = d.q_heads * d.head_dim;
    let groups = u64::from(sizing.max_model_len).div_ceil(b) * b / d.index_group;
    let expert_in = hid.max(d.expert_width);
    let late_words = 4 * (chunk * lcap * 2 + 4) + 2 * (chunk + 4) + 16;
    let partials = r.saturating_mul(lcap.div_ceil(SPARSE_MOE_LIST_SPLIT_KEYS));
    let copy_width = [cd, sw, vd, 2 * d.v_heads, hid, d.index_dim]
        .into_iter()
        .max()
        .unwrap_or(1);
    // A rung's most copies a row: its staging and keeping of the folded
    // positions (at most `k`, a state write a block) and of its drafts, its
    // taps and closes.
    let writes = (k + 1) / b + 1;
    let hn = d.ngram_history;
    let pad_per_row = [
        3 + k + 1 + k,
        3 * writes + 4 + k,
        hn + k,
        hn * writes + hn + 1 + k,
        3 + k,
        hn,
        2,
        d.index_group,
    ]
    .into_iter()
    .max()
    .unwrap_or(1);
    let per_rows = [
        // H, Hn, Mu, NgK, NgG, Dh, Dsrc, Dhn.
        (8, sw * 2),
        // Mx, Ma, Ba, Bm, Ones.
        (1, (d.mixer_rank + d.streams) * 2),
        (1, d.mixer_rank * 2),
        (3, d.streams * 2),
        // X, Y, NgV, Z, De, Den, De1, Xf, Dxf.
        (9, hid * 2),
        (1, d.projection * 2),
        // NewF, AbN, ORows, Nrm, NgE.
        (1, cd * 4),
        (1, 2 * d.v_heads * 4),
        (1, vd * 4),
        (1, vd * 2),
        (1, d.ngram_width * 2),
        // Kr, Q, Iq, Sc, Gr, Cnt, Pg, Ao, Ag.
        (1, kvw * 2),
        (3, qw * 2),
        (1, d.index_heads * d.index_dim * 2),
        (1, groups.saturating_mul(4)),
        (1, (d.index_budget + 1) * 4),
        (1, 4),
        (1, lcap * 4),
        // Exp, Ew, RowOf, Sh.
        (3, d.top_k * 4),
        (1, d.shared_width * 2),
        // The fast profile's split products and attention partials.
        (1, SPARSE_MOE_SPLIT_PARTS * hid * 4),
    ];
    let (mut bytes, mut largest) = (
        RECURRENT_SCRATCH_FIXED_BYTES + SPARSE_MOE_FAST_FIXED_BYTES,
        0,
    );
    let mut add = |x: u64| {
        bytes = bytes.saturating_add(pow2(x));
        largest = largest.max(pow2(x));
    };
    for (count, row) in per_rows {
        for _ in 0..count {
            add(r.saturating_mul(row));
        }
    }
    add(partials.saturating_mul(qw * 2));
    add(partials.saturating_mul(d.q_heads * 4));
    // The DeltaNet's staging: Conv, AbS, Dq, Dk, Dv, Dbeta, Dalpha, Do.
    add(conv_rows.saturating_mul(cd * 4));
    add(staged.saturating_mul(2 * d.v_heads * 4));
    add(staged.saturating_mul(d.k_heads * SPARSE_MOE_DELTANET_KEY_DIM * 4));
    add(staged.saturating_mul(d.k_heads * SPARSE_MOE_DELTANET_KEY_DIM * 4));
    add(staged.saturating_mul(vd * 4));
    add(staged.saturating_mul(d.v_heads * 4));
    add(staged.saturating_mul(d.v_heads * 4));
    add(staged.saturating_mul(vd * 4));
    // The injection's staged convolution rows.
    add(ng_rows.saturating_mul(sw * 4));
    // The exact gather and its scores, the drafter's compression staging.
    add(chunk.saturating_mul(2 * lcap * kvw * 2));
    add(chunk.saturating_mul(d.q_heads * lcap * 4));
    add(r.saturating_mul((d.index_group + 1) * d.index_dim * 2));
    // The routed pairs: codes, scales, gate and up, outputs.
    add(m_pad.saturating_mul(expert_in));
    add(m_pad.saturating_mul(expert_in / 128 * 4));
    add(m_pad.saturating_mul(2 * d.expert_width * 2));
    add(m_pad.saturating_mul(hid * 2));
    // The head and the sampler: the target's logits, the drafter's (a row a
    // drafting row, one when not drafting).
    add(head.saturating_mul(hid * 2));
    add(head.saturating_mul(v * 4));
    add(if k > 0 { drafting } else { 1 }.saturating_mul(v * 4));
    add(samples.saturating_mul(v * 8));
    add(samples.saturating_mul(v * 8));
    add(k.max(1).saturating_mul(drafting).saturating_mul(v * 8));
    add(k.max(1).saturating_mul(drafting).saturating_mul(4));
    add(samples.max(r).saturating_mul(SAMPLE_WORK_ROW_BYTES));
    // Acceptance's work: a row a candidate position, `k + 1` a drafting row.
    add(drafting
        .saturating_mul(k + 1)
        .saturating_mul(ACCEPT_WORK_ROW_BYTES));
    // The zero rows, the read-back, the exact gather's table, a rung's inert
    // copies.
    add(3 * cd * 4);
    add(d.ngram_history.max(1) * sw * 4);
    add((1 + samples + drafting * (k + 2)) * 4);
    add(late_words * 4);
    add(s.saturating_mul(pad_per_row).saturating_mul(copy_width * 4));
    // The tables: the passes' rows name their seats' resident tables.
    let row_words = SPARSE_MOE_TABLE_ROW_WORDS;
    let target = |rows: u64| {
        rows.saturating_mul(row_words)
            .saturating_add(SPARSE_MOE_TABLE_PASS_WORDS)
    };
    let drafter = |rows: u64, closes: u64| {
        rows.saturating_mul(row_words)
            .saturating_add(groups + closes)
            .saturating_add(SPARSE_MOE_TABLE_PASS_WORDS)
    };
    let mut step_words = target(r);
    if k > 0 {
        step_words = step_words
            .saturating_add(drafter(r, r / d.index_group + s))
            .saturating_add(k.saturating_mul(drafter(s, s)));
    }
    let ring =
        (2 * step_words.saturating_mul(4).next_multiple_of(256)).max(SPARSE_MOE_TABLE_RING_MIN);
    bytes = bytes.saturating_add(ring);
    largest = largest.max(SPARSE_MOE_TABLE_RING_MIN);
    let mut rung_table = 0u64;
    let mut widths = vec![0, k];
    widths.dedup();
    for w in widths {
        let cap = s.min(n / (w + 1));
        let mut rungs: Vec<u64> = (0..32)
            .map(|i| 1u64 << i)
            .take_while(|&x| x < cap)
            .collect();
        if cap > 0 {
            rungs.push(cap);
        }
        for rows in rungs {
            let mut words = target(rows * (1 + w));
            if k > 0 {
                words = words.saturating_add(drafter(rows, rows).saturating_mul(w.max(1)));
            }
            rung_table = rung_table.max(words.saturating_mul(4));
        }
    }
    let page_stride = (groups + 1).next_multiple_of((b / d.index_group).max(1));
    let kv_stride = groups
        .saturating_mul(d.index_group)
        .saturating_add(1)
        .div_ceil(b);
    let seat_tables = (s + 1)
        .saturating_mul(1 + u64::from(k > 0))
        .saturating_mul(page_stride.saturating_add(kv_stride).saturating_mul(4));
    bytes
        .saturating_add(rung_table)
        .saturating_add(seat_tables)
        .saturating_add(largest / 2)
}

/// A sparse-MoE model's reserve ([`cuda_device_reserve_bytes`]):
/// [`sparse_moe_seat_bytes`] for every seat and the padding rows' seat, the
/// RoPE tables over `MAX_MODEL_LEN + DRAFT_TOKENS + 1` positions, and
/// [`sparse_moe_step_scratch_bytes`]. Saturates.
fn sparse_moe_reserve_bytes(dims: &SparseMoeDims, sizing: &Sizing) -> u64 {
    let rope_positions = u64::from(sizing.max_model_len) + u64::from(sizing.draft_tokens) + 1;
    (u64::from(sizing.max_seqs) + 1)
        .saturating_mul(sparse_moe_seat_bytes(dims, sizing))
        .saturating_add(rope_positions.saturating_mul(dims.rope_bytes_per_position()))
        .saturating_add(sparse_moe_step_scratch_bytes(dims, sizing))
}

/// The rows a pooled model's step scratch is sized for: `MAX_BATCHED_TOKENS`,
/// or with drafting every slot of `MAX_SEQS` drafting rows when that is more.
pub fn step_scratch_rows(dims: &PooledDims, sizing: &Sizing) -> u64 {
    let pass = if sizing.draft_tokens > 0 {
        u64::from(sizing.max_seqs).saturating_mul(dims.step_scratch.draft_slots)
    } else {
        0
    };
    u64::from(sizing.max_batched_tokens).max(pass)
}

/// Bytes one step row's index scores and candidate mask take on a pooled
/// model's device, for sequences of `MAX_MODEL_LEN`: a 16-bit
/// score for every entry the device's indexer can see (`MAX_MODEL_LEN /
/// index_ratio + 1`), and a 32-bit mask word for every 32 candidate blocks of
/// those entries. Saturates.
pub fn index_scratch_row_bytes(dims: &PooledDims, sizing: &Sizing) -> u64 {
    let s = &dims.step_scratch;
    let entries = u64::from(sizing.max_model_len) / s.index_ratio.max(1) + 1;
    let mask_words = entries.div_ceil(s.candidate_entries.max(1)).div_ceil(32);
    entries
        .saturating_mul(2)
        .saturating_add(mask_words.saturating_mul(4))
}

/// A pooled model's step scratch on a device ([`PooledDims::step_scratch`]):
/// per row of [`step_scratch_rows`] its row bytes and
/// [`index_scratch_row_bytes`], per `MAX_SEQS` its seat bytes, and its fixed
/// bytes. Saturates.
pub fn step_scratch_bytes(dims: &PooledDims, sizing: &Sizing) -> u64 {
    let s = &dims.step_scratch;
    let drafting = sizing.draft_tokens > 0;
    let row = s
        .row_bytes
        .saturating_add(if drafting { s.draft_row_bytes } else { 0 })
        .saturating_add(index_scratch_row_bytes(dims, sizing));
    let seat = s
        .seat_bytes
        .saturating_add(u64::from(sizing.draft_tokens).saturating_mul(s.per_draft_seat_bytes))
        .saturating_add(if drafting { s.drafting_seat_bytes } else { 0 });
    step_scratch_rows(dims, sizing)
        .saturating_mul(row)
        .saturating_add(u64::from(sizing.max_seqs).saturating_mul(seat))
        .saturating_add(s.fixed_bytes)
}

/// The weights a device holds as its executor loads them for `sizing`, where
/// its shape bounds them: [`PooledDims::weights_bytes`], less
/// [`PooledDims::drafter_weights_bytes`] when the executor does not draft.
/// `None` for a model whose pack is all its one device holds
/// ([`artifact_data_bytes`]).
pub fn device_weights_bytes(shape: &Shape, sizing: &Sizing) -> Option<u64> {
    match &shape.memory {
        MemoryModel::Pooled(dims) => Some(if sizing.draft_tokens > 0 {
            dims.weights_bytes
        } else {
            dims.weights_bytes
                .saturating_sub(dims.drafter_weights_bytes)
        }),
        MemoryModel::Windowed(_) | MemoryModel::Hybrid(_) | MemoryModel::SparseMoe(_) => None,
    }
}

/// Bytes a request's parses take per JSON value it holds (object keys
/// included; `engine_protocol::check_request_json` counts them, and refuses
/// a body of more than `MAX_REQUEST_JSON_VALUES` before either parse runs),
/// for the strict `serde_json` tree and the chat crate's order-preserving
/// tree, which `api::parse_request` builds one after the other, dropping the
/// first before the second.
///
/// Measured by `eidola-server-engine`'s `tests/parse_memory.rs` with a
/// counting allocator, over the densest bodies at the value cap: the worst
/// peak is 314.3 bytes a value (one-member objects nested 30 deep,
/// `serde_json`'s default B-tree maps), and 287.4 with its `preserve_order`
/// feature, which a whole-workspace build unifies in (single-element arrays
/// nested 59 deep). 512 holds both trees at once with room.
pub const PARSE_PER_VALUE_BYTES: u64 = 512;

/// Bytes a request's parses take per byte of its body, beside the body
/// itself. The strict parse holds the most: `serde_json` decodes a string
/// with an escape into a buffer it grows by doubling and keeps for the whole
/// parse, so up to twice the longest string's text (a long run of text and
/// then one escape: the run, and the doubling the escape makes), and the
/// strict tree copies every string's text once more. Nothing else copies it:
/// the members a derived untagged enum would buffer and copy again
/// (`content`, `stop`) are read by hand (`api::untagged`). The
/// order-preserving tree, built once the strict one is dropped, holds the
/// text once (its strings sized to their escaped length, which an escape
/// only shortens). Measured as above: 32 MiB of text ending in one escape
/// peaks at four times the body, the body and three times its text.
pub const PARSE_PER_TEXT_BYTE: u64 = 3;

/// Bytes the order-preserving tree an admitted request keeps takes per JSON
/// value: measured as above, at most 126.9 (single-element arrays nested 59
/// deep), rounded up to 160.
pub const ORDERED_PER_VALUE_BYTES: u64 = 160;

/// Bytes that tree takes per byte of the body: its strings' text, once, each
/// string allocated at its escaped length in the body.
pub const ORDERED_PER_TEXT_BYTE: u64 = 1;

/// The most a request holds while `api::parse_request` runs, for a body of
/// `body` bytes and `values` JSON values: the body, the parses' copies of its
/// text ([`PARSE_PER_TEXT_BYTE`]) and both trees' nodes
/// ([`PARSE_PER_VALUE_BYTES`] a value).
pub fn read_slot_bytes(body: u64, values: u64) -> u64 {
    body.saturating_mul(1 + PARSE_PER_TEXT_BYTE)
        .saturating_add(values.saturating_mul(PARSE_PER_VALUE_BYTES))
}

/// The most an admitted request's order-preserving tree holds, for a body of
/// `body` bytes and `values` JSON values.
pub fn ordered_tree_bytes(body: u64, values: u64) -> u64 {
    body.saturating_mul(ORDERED_PER_TEXT_BYTE)
        .saturating_add(values.saturating_mul(ORDERED_PER_VALUE_BYTES))
}

/// Bytes reserved per body byte for prompt preparation, at the body cap.
/// IDs-only tokenization retains the rendered prompt, NFC text (up to three
/// UTF-8 bytes per source byte), a four-byte symbol per pre-token byte, and
/// a block-minimum tournament. Normalization scratch and BPE scratch are not
/// live together; the ID vector stops at `caps::MAX_MODEL_LEN`.
///
/// `eidola-server-engine/tests/prepare_memory.rs` measures retained parse,
/// rendering, normalization and merging with allocate-before-free growth.
/// At the body caps and tournament boundaries above 16 MiB, its largest peak
/// beyond the separate tree allowance is below 20 times the body; 22 leaves
/// over 10% margin. Small requests use the same capped-body slot reservation: their
/// fixed window-sized ID vector can dominate their per-byte allocation ratio.
/// The high-water shapes are a space followed by U+0344
/// (twofold NFC expansion, just above a tournament allocation boundary), and
/// U+1D160 (threefold expansion). Combining 120,000 parameters with an expanding
/// value takes 671 MB at a 32 MiB body; U+1D160 alone takes 604 MB. Both peaks
/// include the retained tree; schema, argument and many-value rendering is tested.
/// The tree's separate reservation covers retained text and per-value costs.
/// The BPE model retains no word cache.
pub const PREPARED_PER_BODY_BYTE: u64 = 22;

/// Bytes a live request's ids keep per position of `MAX_MODEL_LEN`: the prompt
/// ids preparation leaves (a window-sized vector), and the engine's record of
/// the request, its prompt and its tokens grown one step at a time to the
/// window, with the growth's allocate-before-free overlap.
/// `eidola-server-engine`'s `tests/live_memory.rs` measures at most 43 a
/// position over a 2^16-position window filled by its prompt, by its output
/// or by half of each, the mock executor's own step records included.
pub const LIVE_IDS_PER_POSITION: u64 = 48;

/// Bytes a prepared request keeps per byte of its body beside its prompt ids
/// until its last token, with [`LIVE_PER_VALUE_BYTES`] a JSON value: its tool
/// schemas (which its output's reading checks calls against), its stop
/// sequences and its sampling. A description is not kept; names, properties
/// and enumerations are, each a node of the schema. `eidola-server-engine`'s
/// `tests/live_memory.rs` measures it over bodies of tools and stop
/// sequences up to the gateway's body cap.
pub const LIVE_PER_BODY_BYTE: u64 = 2;

/// Bytes a prepared request keeps per JSON value of its body beside
/// [`LIVE_PER_BODY_BYTE`] a byte: a kept schema node's fixed size.
pub const LIVE_PER_VALUE_BYTES: u64 = 32;

/// KV groups an executor keeps block tables for, host mirror and device
/// copy alike: MiMo's global and sliding target groups, and with
/// `DRAFT_TOKENS` > 0 the drafter's. The node refuses to boot an executor
/// that reports another count (`cuda::derive_kv_blocks` in
/// `eidola-server-engine`), so the memory bounds below cannot undercount it.
pub fn kv_groups(draft_tokens: u32) -> u64 {
    if draft_tokens > 0 { 3 } else { 2 }
}

/// The node process's own fixed footprint beside its pools (runtime, engine
/// state, the model's host-side metadata): 4 GiB.
pub const PROCESS_HEADROOM_BYTES: u64 = 4 << 30;

/// The most requests a node prepares at once: reads and parses their bodies,
/// and renders and tokenizes their prompts. Preparation is CPU work on the
/// node's blocking pool, and the most memory a request takes; a request past
/// these waits for a slot holding only its admission permit.
pub const PREPARATION_SLOTS: u32 = 8;

/// A node's preparation slots: [`PREPARATION_SLOTS`], at most `MAX_REQUESTS`.
pub fn preparation_slots(sizing: &Sizing) -> u64 {
    u64::from(sizing.max_requests.min(PREPARATION_SLOTS))
}

/// The most a preparation slot holds, for bodies of up to
/// `MAX_REQUEST_BODY_BYTES` and `MAX_REQUEST_JSON_VALUES`: its body with its
/// strict parse and its order-preserving parse while `api::parse_request`
/// runs ([`read_slot_bytes`]; the second built once the first is dropped,
/// their nodes counted as if live at once), and then that order-preserving
/// tree while the prompt is rendered and tokenized ([`ordered_tree_bytes`]
/// plus body × [`PREPARED_PER_BODY_BYTE`]), the two counted as if held at once.
/// At the caps that is 1,082,130,432 bytes (1,032 MiB): 268.4 MB read, 813.7
/// MB prepared.
pub fn preparation_slot_bytes() -> u64 {
    let body = crate::engine_protocol::MAX_REQUEST_BODY_BYTES as u64;
    let values = crate::engine_protocol::MAX_REQUEST_JSON_VALUES as u64;
    read_slot_bytes(body, values)
        .saturating_add(ordered_tree_bytes(body, values))
        .saturating_add(body * PREPARED_PER_BODY_BYTE)
}

/// What a live request holds beside its ids, prepared request and output
/// reading, whatever its size: its stream's backlog of small events (taken
/// while under 1 MiB, `http::STREAM_BACKLOG_BYTES`; an event that alone is
/// larger is counted with the output's reading), its event buffer, and its
/// response's and reading's fixed state: 2 MiB.
pub const LIVE_FIXED_BYTES: u64 = 2 << 20;

/// The most a prepared request keeps from its preparation to its last token,
/// at worst, for a model of shape `shape`: per position of `MAX_MODEL_LEN`,
/// its ids ([`LIVE_IDS_PER_POSITION`]); per token of the most it generates
/// (`MAX_COMPLETION_TOKENS`, at most the window), its output's reading and
/// the events that give it out ([`Shape::output_bytes_per_token`]); what it
/// keeps from a body at `MAX_REQUEST_BODY_BYTES` and
/// `MAX_REQUEST_JSON_VALUES` ([`LIVE_PER_BODY_BYTE`] a byte,
/// [`LIVE_PER_VALUE_BYTES`] a value); and [`LIVE_FIXED_BYTES`].
pub fn live_request_bytes(shape: &Shape, sizing: &Sizing) -> u64 {
    let body = crate::engine_protocol::MAX_REQUEST_BODY_BYTES as u64;
    let values = crate::engine_protocol::MAX_REQUEST_JSON_VALUES as u64;
    let window = u64::from(sizing.max_model_len);
    let output = window.min(u64::from(crate::engine_protocol::MAX_COMPLETION_TOKENS));
    window
        .saturating_mul(LIVE_IDS_PER_POSITION)
        .saturating_add(output.saturating_mul(shape.output_bytes_per_token))
        .saturating_add(body.saturating_mul(LIVE_PER_BODY_BYTE))
        .saturating_add(values.saturating_mul(LIVE_PER_VALUE_BYTES))
        .saturating_add(LIVE_FIXED_BYTES)
}

/// The host memory a node's configuration commits it to, at worst, from its
/// own code paths (`http::chat`, `api::parse_request`, `pipeline::prepare`,
/// the engine's record and the response's reading), for a model of shape
/// `shape` and bodies of up to `MAX_REQUEST_BODY_BYTES` and
/// `MAX_REQUEST_JSON_VALUES`:
///
/// - the **preparation slots** ([`preparation_slots`] of them), each a
///   request whose body is read and parsed and whose prompt is prepared:
///   [`preparation_slot_bytes`];
/// - the **live requests**: `MAX_REQUESTS` admitted requests, each from its
///   preparation to its last token: [`live_request_bytes`]. A request in a
///   preparation slot is admitted too, so both can be full at once;
/// - the block tables' host mirror: `MAX_SEQS` × ⌈`MAX_MODEL_LEN` /
///   `KV_BLOCK_SIZE`⌉ `i32` entries per KV group ([`kv_groups`]: two, three
///   with drafting);
/// - [`PROCESS_HEADROOM_BYTES`].
pub fn host_memory_bytes(shape: &Shape, sizing: &Sizing) -> u64 {
    let preparing = preparation_slots(sizing).saturating_mul(preparation_slot_bytes());
    let live = u64::from(sizing.max_requests).saturating_mul(live_request_bytes(shape, sizing));
    let blocks_per_seq = u64::from(sizing.max_model_len).div_ceil(u64::from(sizing.kv_block_size));
    let tables = u64::from(sizing.max_seqs) * blocks_per_seq * 4 * kv_groups(sizing.draft_tokens);
    preparing + live + tables + PROCESS_HEADROOM_BYTES
}

/// The fewest bytes of device memory the CUDA executor's KV pools need on a
/// device of shape `shape`: the node's own derivation in
/// `eidola-server-engine`'s `cuda` at its smallest, by its memory model.
/// Saturates rather than wraps.
///
/// - **Windowed** (`cuda::derive_kv_blocks`): `windowed_kv_min_bytes`.
/// - **Pooled** (`cuda::derive_deepseek_kv_blocks`): every window group of
///   every device holds [`uniform_kv_window_blocks`] blocks, and every bank
///   group one count, which must hold one `MAX_MODEL_LEN` sequence and the null
///   block, so a device needs ⌈`MAX_MODEL_LEN` / `B`⌉ + 1 blocks of
///   [`uniform_kv_bank_block_bytes`] beside [`uniform_kv_window_blocks`] of
///   [`uniform_kv_window_block_bytes`]. No pool holds a pad block.
/// - **Hybrid** (`cuda::derive_qwen_pools`): the state pool holds
///   [`recurrent_state_buffers`] images of [`HybridDims::state_image_bytes`],
///   and every KV group one count of blocks, which must hold one
///   `MAX_MODEL_LEN` sequence and the null block, so the device needs
///   ⌈`MAX_MODEL_LEN` / `B`⌉ + 1 blocks of [`recurrent_kv_block_bytes`] and
///   each pool's pad block (where a decode rung's padding rows write) beside
///   the state pool.
/// - **Sparse MoE** (`cuda::derive_qwen4_pools`, [`sparse_moe_device_pools`]):
///   the [`sparse_moe_pools_bytes`] of ⌈`MAX_MODEL_LEN` / `B`⌉ + 1 blocks.
pub fn cuda_kv_min_bytes(shape: &Shape, sizing: &Sizing, cache: &CacheConfig) -> u64 {
    let blocks = blocks_per_seq(sizing) + 1;
    match &shape.memory {
        MemoryModel::Windowed(dims) => windowed_kv_min_bytes(dims, sizing, cache),
        MemoryModel::Pooled(dims) => blocks
            .saturating_mul(uniform_kv_bank_block_bytes(dims, sizing))
            .saturating_add(
                uniform_kv_window_blocks(dims, sizing, cache)
                    .saturating_mul(uniform_kv_window_block_bytes(dims, sizing)),
            ),
        MemoryModel::Hybrid(dims) => (blocks + 1)
            .saturating_mul(recurrent_kv_block_bytes(dims, sizing))
            .saturating_add(
                recurrent_state_buffers(sizing, cache).saturating_mul(dims.state_image_bytes()),
            ),
        MemoryModel::SparseMoe(dims) => sparse_moe_pools_bytes(dims, sizing, blocks),
    }
}

/// [`cuda_kv_min_bytes`] of a windowed model. With `B` = `KV_BLOCK_SIZE`,
/// `R` = ⌈([`WindowedDims::sliding_window`] − 1) / `B`⌉ + 1, and `P` =
/// [`RETENTION_POINTS`] with the prefix cache (else 0):
///
/// - the **sliding** pool: 1 + `MAX_SEQS` × ((1 + `P`) × `R` + 1) +
///   ⌈`MAX_BATCHED_TOKENS` / `B`⌉ blocks;
/// - the **global** pool: one `MAX_MODEL_LEN` sequence and the null block,
///   ⌈`MAX_MODEL_LEN` / `B`⌉ + 1 blocks;
/// - with `DRAFT_TOKENS` `k` > 0, the **drafter** pool (the MTP depths' KV,
///   a sliding window of the same width): as many blocks as the sliding
///   pool;
///
/// each pool one pad block more (where a replayed decode graph's padding rows
/// write), each block `B` positions of
/// [`WindowedDims::sliding_kv_bytes_per_position`],
/// [`WindowedDims::global_kv_bytes_per_position`] or `k` ×
/// [`WindowedDims::drafter_kv_bytes_per_position_per_depth`], a drafter block
/// also `k` × [`WindowedDims::drafter_tap_bytes_per_depth`] of boundary tap.
fn windowed_kv_min_bytes(dims: &WindowedDims, sizing: &Sizing, cache: &CacheConfig) -> u64 {
    (blocks_per_seq(sizing) + 2)
        .saturating_mul(global_block_bytes(dims, sizing))
        .saturating_add(cuda_windowed_pools_bytes(dims, sizing, cache))
}

/// Bytes of one block of every one of a pooled model's [`PooledDims::kv_groups`]
/// together, the drafter's only when drafting: per group `layers` ×
/// (`KV_BLOCK_SIZE` / `ratio`) entries of `entry_bytes`, padded to 16 bytes.
/// Saturates rather than wraps.
pub fn uniform_kv_block_bytes(dims: &PooledDims, sizing: &Sizing) -> u64 {
    uniform_kv_bank_block_bytes(dims, sizing)
        .saturating_add(uniform_kv_window_block_bytes(dims, sizing))
}

/// [`uniform_kv_block_bytes`] of the bank groups alone.
pub fn uniform_kv_bank_block_bytes(dims: &PooledDims, sizing: &Sizing) -> u64 {
    uniform_group_block_bytes(dims, sizing, false)
}

/// [`uniform_kv_block_bytes`] of the window groups alone.
pub fn uniform_kv_window_block_bytes(dims: &PooledDims, sizing: &Sizing) -> u64 {
    uniform_group_block_bytes(dims, sizing, true)
}

/// Blocks of every window group of a pooled model,
/// the null block among them: with `B` = `KV_BLOCK_SIZE`, `W` =
/// [`PooledDims::sliding_window`] (the most positions before a row's own that a
/// window group holds for it: the drafter's context), `R` = ⌈`W` / `B`⌉ + 1
/// and `P` = [`RETENTION_POINTS`] with the prefix cache (else 0),
/// 1 + `MAX_SEQS` × ((1 + `P`) × `R` + 1) + ⌈`MAX_BATCHED_TOKENS` / `B`⌉:
/// per seat its live window, the block after it and `P` retained windows, and
/// the positions one step adds. Saturates rather than wraps.
pub fn uniform_kv_window_blocks(dims: &PooledDims, sizing: &Sizing, cache: &CacheConfig) -> u64 {
    let b = u64::from(sizing.kv_block_size.max(1));
    let points = if cache.enabled { RETENTION_POINTS } else { 0 };
    let window_blocks = dims.sliding_window.div_ceil(b) + 1;
    u64::from(sizing.max_seqs)
        .saturating_mul((1 + points).saturating_mul(window_blocks).saturating_add(1))
        .saturating_add(1 + u64::from(sizing.max_batched_tokens).div_ceil(b))
}

fn uniform_group_block_bytes(dims: &PooledDims, sizing: &Sizing, window: bool) -> u64 {
    let b = u64::from(sizing.kv_block_size);
    dims.kv_groups
        .iter()
        .filter(|g| g.window == window && (sizing.draft_tokens > 0 || !g.drafter))
        .fold(0u64, |sum, g| {
            let image = g
                .layers
                .saturating_mul(b / g.ratio.max(1))
                .saturating_mul(g.entry_bytes);
            sum.saturating_add(image.saturating_add(15) / 16 * 16)
        })
}

/// Blocks of the CUDA executor's sliding pool, and of its drafter pool when
/// drafting (the pad block not among them): [`cuda_kv_min_bytes`]' count.
fn sliding_pool_blocks(dims: &WindowedDims, sizing: &Sizing, cache: &CacheConfig) -> u64 {
    let b = u64::from(sizing.kv_block_size.max(1));
    let points = if cache.enabled { RETENTION_POINTS } else { 0 };
    let window_blocks = (dims.sliding_window - 1).div_ceil(b) + 1;
    u64::from(sizing.max_seqs)
        .saturating_mul((1 + points).saturating_mul(window_blocks).saturating_add(1))
        .saturating_add(1 + u64::from(sizing.max_batched_tokens).div_ceil(b))
}

/// Bytes of one block of the global pool.
fn global_block_bytes(dims: &WindowedDims, sizing: &Sizing) -> u64 {
    u64::from(sizing.kv_block_size.max(1)).saturating_mul(dims.global_kv_bytes_per_position)
}

/// Bytes of one block of the sliding pool.
fn sliding_block_bytes(dims: &WindowedDims, sizing: &Sizing) -> u64 {
    u64::from(sizing.kv_block_size.max(1)).saturating_mul(dims.sliding_kv_bytes_per_position)
}

/// Bytes of one block of the drafter pool (its boundary tap included); 0
/// without drafting, when there is no such pool.
fn drafter_block_bytes(dims: &WindowedDims, sizing: &Sizing) -> u64 {
    let k = u64::from(sizing.draft_tokens);
    u64::from(sizing.kv_block_size.max(1))
        .saturating_mul(k * dims.drafter_kv_bytes_per_position_per_depth)
        .saturating_add(k * dims.drafter_tap_bytes_per_depth)
}

/// Device bytes of the sliding pool and, when drafting, the drafter pool,
/// each with its pad block: what the global pool does not get.
fn cuda_windowed_pools_bytes(dims: &WindowedDims, sizing: &Sizing, cache: &CacheConfig) -> u64 {
    sliding_pool_blocks(dims, sizing, cache)
        .saturating_add(1)
        .saturating_mul(
            sliding_block_bytes(dims, sizing).saturating_add(drafter_block_bytes(dims, sizing)),
        )
}

/// The fewest bytes of host memory a non-zero host tier needs with the CUDA
/// executor on a device of shape `shape`, for the device pools
/// `kv_device_bytes` gives (at least [`cuda_kv_min_bytes`]): the node's own
/// derivation in `eidola-server-engine`'s `cuda` at its smallest, by its memory
/// model. Saturates rather than wraps.
///
/// - **Windowed** (`cuda::derive_host_blocks`): `windowed_kv_host_min_bytes`.
/// - **Pooled** (`cuda::derive_deepseek_host_blocks`): the tier holds one count
///   of blocks for every group of every device, at least two, so this device's
///   share of the least tier is two blocks of [`uniform_kv_block_bytes`],
///   whatever `kv_device_bytes`; [`check_fits`] sums the devices' shares.
/// - **Hybrid** and **sparse MoE**: the tier is split by conversation
///   ([`hybrid_host_pools`]), whatever `kv_device_bytes`: its least is two KV
///   blocks ([`recurrent_kv_block_bytes`], [`sparse_moe_kv_block_bytes`]) and
///   their [`hybrid_host_state_buffers`] state images.
pub fn cuda_kv_host_min_bytes(
    shape: &Shape,
    sizing: &Sizing,
    cache: &CacheConfig,
    kv_device_bytes: u64,
) -> u64 {
    let hybrid = |block: u64, image: u64| {
        block
            .saturating_mul(2)
            .saturating_add(hybrid_host_state_buffers(sizing, 2).saturating_mul(image))
    };
    match &shape.memory {
        MemoryModel::Windowed(dims) => {
            windowed_kv_host_min_bytes(dims, sizing, cache, kv_device_bytes)
        }
        MemoryModel::Pooled(dims) => uniform_kv_block_bytes(dims, sizing).saturating_mul(2),
        MemoryModel::Hybrid(dims) => hybrid(
            recurrent_kv_block_bytes(dims, sizing),
            dims.state_image_bytes(),
        ),
        MemoryModel::SparseMoe(dims) => hybrid(
            sparse_moe_kv_block_bytes(dims, sizing),
            dims.state_image_bytes(),
        ),
    }
}

/// [`cuda_kv_host_min_bytes`] of a windowed model. The node scales the device
/// pools' mix to the tier's budget `H`: a pool of
/// `n` device blocks gets ⌊`n` × `H` / `D`⌋ host blocks, `D` the device
/// pools' bytes (pad blocks not among them), and every pool needs two (the
/// null block and one to hold an entry). The device pools are the sliding
/// pool and, when drafting, the drafter pool at [`cuda_kv_min_bytes`]'
/// count, and a global pool of what is left of `kv_device_bytes` after them,
/// less its pad block, at most `i32::MAX` blocks. So the least `H` is
/// ⌈2 × `D` / the smallest pool's blocks⌉.
fn windowed_kv_host_min_bytes(
    dims: &WindowedDims,
    sizing: &Sizing,
    cache: &CacheConfig,
    kv_device_bytes: u64,
) -> u64 {
    let windowed = sliding_pool_blocks(dims, sizing, cache);
    let global_bytes = global_block_bytes(dims, sizing).max(1);
    let global = (kv_device_bytes.saturating_sub(cuda_windowed_pools_bytes(dims, sizing, cache))
        / global_bytes)
        .saturating_sub(1)
        .min(i32::MAX as u64);
    let device = u128::from(global) * u128::from(global_bytes)
        + u128::from(windowed)
            * (u128::from(sliding_block_bytes(dims, sizing))
                + u128::from(drafter_block_bytes(dims, sizing)));
    let smallest = u128::from(global.min(windowed).max(1));
    u64::try_from((2 * device).div_ceil(smallest)).unwrap_or(u64::MAX)
}

/// The machine a deployment is sized for ([`check_fits`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Machine {
    pub memory_mib: u64,
    /// GPUs the VM attaches, each a `gpu`.
    pub gpus: u64,
    pub gpu: SupportedGpu,
}

/// Host bytes the `cpu` executor holds for one device's layers: `kv_blocks`
/// blocks of every KV group, and for a model with recurrent layers its state
/// pool and seats. It keeps K, V and index keys in f32, twice the BF16 the
/// dimensions count, except a pooled model's, whose entries are packed. The tag it keeps with each row (8 bytes a
/// layer and position) is left to [`PROCESS_HEADROOM_BYTES`]. Saturates.
pub fn cpu_kv_bytes(shape: &Shape, sizing: &Sizing, cache: &CacheConfig, kv_blocks: u32) -> u64 {
    let blocks = u64::from(kv_blocks);
    let k = u64::from(sizing.draft_tokens);
    let positions = blocks.saturating_mul(u64::from(sizing.kv_block_size));
    let drafting = k.min(1);
    // Every block of f32 rows, twice `row` BF16 bytes a position, and its tap.
    let f32_blocks = |row: u64, tap: u64| {
        positions
            .saturating_mul(2 * row)
            .saturating_add(blocks.saturating_mul(tap))
    };
    let states = |buffers: u64, image: u64, seat: u64| {
        buffers
            .saturating_mul(image)
            .saturating_add(u64::from(sizing.max_seqs).saturating_mul(seat))
    };
    match &shape.memory {
        MemoryModel::Windowed(dims) => f32_blocks(
            dims.global_kv_bytes_per_position
                + dims.sliding_kv_bytes_per_position
                + k * dims.drafter_kv_bytes_per_position_per_depth,
            k * dims.drafter_tap_bytes_per_depth,
        ),
        MemoryModel::Pooled(dims) => positions.saturating_mul(
            dims.kv_groups
                .iter()
                .filter(|g| k > 0 || !g.drafter)
                .map(|g| g.layers * g.entry_bytes / g.ratio)
                .sum(),
        ),
        MemoryModel::Hybrid(dims) => f32_blocks(
            dims.kv_bytes_per_position() + drafting * dims.drafter_kv_bytes_per_position(),
            drafting * 2 * dims.tap_bytes(),
        )
        .saturating_add(states(
            recurrent_state_buffers(sizing, cache),
            dims.state_image_bytes(),
            recurrent_seat_bytes(dims, sizing),
        )),
        MemoryModel::SparseMoe(dims) => f32_blocks(
            // The drafter keeps one layer's rows.
            dims.row_kv_bytes_per_position() / dims.attention_layers
                * (dims.attention_layers + drafting),
            drafting * 2 * dims.tap_bytes(),
        )
        .saturating_add(states(
            sparse_moe_state_buffers(sizing, blocks),
            dims.state_image_bytes(),
            sparse_moe_seat_bytes(dims, sizing),
        )),
    }
}

/// A sizing aid: whether `machine` holds what a configuration allocates, as
/// far as configuration alone fixes it, for a model whose devices are
/// `devices` ([`crate::architecture::Architecture::devices`]) and whose
/// weights pack holds `pack_bytes` ([`artifact_data_bytes`]). No pin check
/// calls it: the platform attests neither the VM's memory nor which GPU it
/// attaches, and a node sized past its machine refuses to boot or serves
/// less, which is liveness, not privacy. The node's own boot derivations it is
/// built from are held equal to it by the node's tests.
///
/// - Host memory holds [`host_memory_bytes`] and the prefix cache's host tier
///   (`KV_HOST_BYTES`: page-locked, so it can never be paged out to make
///   room).
/// - The `cpu` executor runs every device's layers in host memory, which also
///   holds [`cpu_kv_bytes`] of each. The weights, which it maps, are not
///   bounded here.
/// - The `cuda` executor runs device `d` on GPU `d`: the VM attaches at least
///   as many GPUs as there are devices, and `KV_DEVICE_BYTES` names one budget
///   per device, in device order. Each budget holds at least
///   [`cuda_kv_min_bytes`] of its device, and fits the GPU's memory beside the
///   device's weights and [`cuda_device_reserve_bytes`].
/// - A device's weights are bounded by its [`PooledDims::weights_bytes`], which
///   together must cover the pack; or, for a one-device model that states no
///   bound, by the whole pack, whether the node loads every file of it or not.
/// - A non-zero host tier holds at least two host blocks of every pool of
///   every device ([`cuda_kv_host_min_bytes`]).
///
/// There is no setting for running a device's experts or Engram tables out
/// of host memory: a deployment places every tensor on its device.
pub fn check_fits(
    devices: &[Shape],
    measured: &MeasuredConfig,
    machine: &Machine,
    pack_bytes: u64,
) -> Result<(), String> {
    let MeasuredConfig {
        sizing,
        cache,
        executor,
        kv_host_bytes,
        ..
    } = measured;
    let kv_host_bytes = *kv_host_bytes;
    let host_kv = match executor {
        ExecutorSettings::Cpu { kv_blocks } => devices.iter().fold(0u64, |sum, d| {
            sum.saturating_add(cpu_kv_bytes(d, sizing, cache, *kv_blocks))
        }),
        ExecutorSettings::Cuda { .. } => 0,
    };
    // One node reads every response: its devices' shapes state the same output reading.
    let reading = devices
        .iter()
        .max_by_key(|d| d.output_bytes_per_token)
        .ok_or("a deployment names at least one device")?;
    let host = host_memory_bytes(reading, sizing)
        .saturating_add(host_kv)
        .saturating_add(kv_host_bytes);
    let host_limit = machine.memory_mib.saturating_mul(1 << 20);
    if host > host_limit {
        return Err(format!(
            "the node's request pools, block tables, host KV, host tier ({}) and headroom \
             need {host} bytes, more than the VM's {host_limit} (memory)",
            env::KV_HOST_BYTES
        ));
    }
    let ExecutorSettings::Cuda {
        kv_device_bytes, ..
    } = executor
    else {
        return Ok(());
    };
    let n = devices.len();
    if machine.gpus < n as u64 {
        return Err(format!(
            "the model runs on {n} GPUs, one per device, and the VM attaches {}",
            machine.gpus
        ));
    }
    let budgets = kv_device_bytes.as_slice();
    if budgets.len() != n {
        return Err(format!(
            "{} names {} budgets; the model runs on {n} devices, one budget each, in device \
             order",
            env::KV_DEVICE_BYTES,
            budgets.len()
        ));
    }
    let mut device_weights = 0u64;
    let mut host_needed = 0u64;
    for (d, (shape, &budget)) in devices.iter().zip(budgets).enumerate() {
        // What the executor loads leaves out the drafter's weights when it
        // does not draft.
        let (weights, loaded) = match &shape.memory {
            MemoryModel::Pooled(dims) => {
                // A block of a pooled group holds whole entries (the executor
                // refuses any other block size).
                let block = u64::from(sizing.kv_block_size);
                if let Some(g) = dims
                    .kv_groups
                    .iter()
                    .find(|g| !block.is_multiple_of(g.ratio.max(1)))
                {
                    return Err(format!(
                        "device {d}: {} ({block}) is not a multiple of the pooling ratio {}",
                        env::KV_BLOCK_SIZE,
                        g.ratio
                    ));
                }
                (
                    dims.weights_bytes,
                    device_weights_bytes(shape, sizing).unwrap_or(dims.weights_bytes),
                )
            }
            _ if n == 1 => (pack_bytes, pack_bytes),
            _ => return Err(format!("device {d} states no weights bound")),
        };
        device_weights = device_weights.saturating_add(weights);
        let needed = cuda_kv_min_bytes(shape, sizing, cache);
        if budget < needed {
            return Err(format!(
                "device {d}: its {} budget ({budget}) is less than the {needed} bytes its KV \
                 pools need at their smallest (one {} sequence, every seat's sliding window, \
                 pad blocks)",
                env::KV_DEVICE_BYTES,
                env::MAX_MODEL_LEN
            ));
        }
        host_needed =
            host_needed.saturating_add(cuda_kv_host_min_bytes(shape, sizing, cache, budget));
        let reserve = cuda_device_reserve_bytes(shape, sizing);
        let device = budget.saturating_add(loaded).saturating_add(reserve);
        if device > machine.gpu.memory_bytes {
            return Err(format!(
                "device {d}: its {} budget ({budget}), its weights ({loaded}) and the \
                 executor's reserve ({reserve}) need {device} bytes of device memory, more \
                 than the {}'s {}",
                env::KV_DEVICE_BYTES,
                machine.gpu.name,
                machine.gpu.memory_bytes
            ));
        }
    }
    if pack_bytes > device_weights {
        return Err(format!(
            "the weights pack holds {pack_bytes} bytes, more than the {device_weights} the \
             devices' weights bounds allow together"
        ));
    }
    if kv_host_bytes > 0 && kv_host_bytes < host_needed {
        return Err(format!(
            "{} ({kv_host_bytes}) is less than the {host_needed} bytes that give every KV pool \
             of every device two host blocks; 0 is no host tier",
            env::KV_HOST_BYTES
        ));
    }
    Ok(())
}

/// The trusted execution environment a deployment runs in. The platform
/// provider's IGVM releases publish every image for both (a release
/// manifest's `igvm.snp` and `igvm.tdx`, each with its own launch
/// measurement), so either may run the gateway or an engine; which one a
/// deployment is pinned on is its sidecar's statement
/// (`deployment::DeploymentPlatform`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Tee {
    /// AMD SEV-SNP.
    SevSnp,
    /// Intel TDX.
    Tdx,
}

impl Tee {
    /// The image-name spelling the platform provider publishes an IGVM image
    /// under (`tinfoil-<name>-v<version>.igvm`).
    pub fn image_name(self) -> &'static str {
        match self {
            Tee::SevSnp => "snp",
            Tee::Tdx => "tdx",
        }
    }
}

/// Which executor the configuration selects. Whether a given node build can
/// run it is the node's concern (a `cuda` node build), not the grammar's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Executor {
    /// The f32 reference executor.
    Cpu,
    /// The CUDA executor.
    Cuda,
}

/// What backs the weights directory, as the measured configuration declares
/// it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightsStorage {
    /// Production: every weights file on read-only, kernel-verified storage
    /// (checked by the node before any weights file is opened).
    VerifiedReadonly,
    /// Development: any filesystem, reported as such by the node.
    DevWritable,
}

impl WeightsStorage {
    /// The configuration spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            WeightsStorage::VerifiedReadonly => "verified-readonly",
            WeightsStorage::DevWritable => "dev-writable",
        }
    }
}

/// KV memory and scheduler sizing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sizing {
    pub kv_block_size: u32,
    pub max_model_len: u32,
    pub max_seqs: u32,
    pub max_batched_tokens: u32,
    pub max_prefill_chunk: u32,
    pub draft_tokens: u32,
    pub max_requests: u32,
}

/// Prefix-cache lifetime policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheConfig {
    pub enabled: bool,
    pub idle_ttl_secs: u64,
    pub max_age_secs: u64,
}

/// Whether the CUDA executor replays captured graphs for decode steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaGraphs {
    /// Every step runs eagerly.
    Off,
    /// Pure-decode steps replay graphs captured at boot.
    On,
}

/// Whether the CUDA executor's node requires its GPUs in confidential-computing
/// mode before it opens one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuCc {
    /// Production: the node refuses to open a GPU unless the driver reports
    /// confidential computing on, DevTools mode off, the production
    /// environment, and the GPUs accepting work. Every pinned deployment sets
    /// this.
    Required,
    /// Development, on a GPU without confidential computing: the node skips the
    /// check. A gateway never pins a deployment that sets this.
    NotRequired,
}

impl GpuCc {
    /// The configuration spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            GpuCc::Required => "required",
            GpuCc::NotRequired => "not-required",
        }
    }
}

/// Device memory for the KV pools, in bytes: one budget per device the model
/// runs on, in device order. Never empty.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceBudgets(Vec<u64>);

impl DeviceBudgets {
    /// `None` for no budget at all.
    pub fn new(budgets: Vec<u64>) -> Option<Self> {
        (!budgets.is_empty()).then_some(Self(budgets))
    }

    pub fn as_slice(&self) -> &[u64] {
        &self.0
    }

    /// The budgets of a model on exactly `N` devices; `None` if they name
    /// another number of devices.
    pub fn for_devices<const N: usize>(&self) -> Option<[u64; N]> {
        self.0.as_slice().try_into().ok()
    }
}

/// The executor and the settings only it takes. A setting of the other
/// executor is refused rather than ignored, so the measured configuration
/// never shows a value that does nothing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExecutorSettings {
    Cpu {
        /// Physical blocks per KV group, including the null block.
        kv_blocks: u32,
    },
    Cuda {
        /// The kernel build output: an absolute, clean path.
        kernels_dir: String,
        kv_device_bytes: DeviceBudgets,
        graphs: CudaGraphs,
        /// Whether the GPUs must be in confidential-computing mode.
        gpu_cc: GpuCc,
    },
}

impl ExecutorSettings {
    /// Which executor these settings are for.
    pub fn kind(&self) -> Executor {
        match self {
            ExecutorSettings::Cpu { .. } => Executor::Cpu,
            ExecutorSettings::Cuda { .. } => Executor::Cuda,
        }
    }

    /// The KV budget of every device, in device order (`cuda`); empty for the
    /// `cpu` executor.
    pub fn kv_device_budgets(&self) -> &[u64] {
        match self {
            ExecutorSettings::Cpu { .. } => &[],
            ExecutorSettings::Cuda {
                kv_device_bytes, ..
            } => kv_device_bytes.as_slice(),
        }
    }
}

/// Whether `path` is absolute and clean: no empty, `.` or `..` component,
/// and not `/` itself.
pub fn is_clean_absolute_path(path: &str) -> bool {
    path.strip_prefix('/').is_some_and(|rest| {
        !rest.is_empty()
            && rest
                .split('/')
                .all(|c| !c.is_empty() && c != "." && c != "..")
    })
}

/// A node's measured configuration: every variable of its environment except
/// the secret gateway token, parsed and validated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeasuredConfig {
    pub model_id: String,
    pub weights_dir: String,
    /// Lowercase hex.
    pub weights_sha256: String,
    pub weights_storage: WeightsStorage,
    pub executor: ExecutorSettings,
    pub bind_addr: core::net::SocketAddr,
    pub sizing: Sizing,
    pub cache: CacheConfig,
    /// Host memory for the prefix cache's host tier, in bytes (0: none).
    pub kv_host_bytes: u64,
}

/// A refused configuration. Names the variable and the problem, never its
/// value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigError(pub String);

impl core::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "configuration refused: {}", self.0)
    }
}

impl std::error::Error for ConfigError {}

/// Parse a node's measured configuration through `lookup` (its environment,
/// or a deployment config's env list), each variable read under `prefix`;
/// errors name the variable as read. **This is the node's boot grammar**:
/// the node calls it and then reads its secret token beside it, so a
/// configuration this accepts is one the node boots with, up to checks
/// against its weights (model length, MTP depth, executor availability) that
/// need the model itself. The gateway's build check runs every pinned
/// deployment's whole env through it.
pub fn parse_measured(
    prefix: &Env,
    lookup: &dyn Fn(&str) -> Option<String>,
) -> Result<MeasuredConfig, ConfigError> {
    let n = |name: &str| prefix.name(name);
    let get = |name: &str| -> Result<String, ConfigError> {
        lookup(&n(name))
            .filter(|v| !v.is_empty())
            .ok_or_else(|| ConfigError(format!("{} is not set", n(name))))
    };
    let positive = |name: &str| -> Result<u32, ConfigError> {
        match get(name)?.parse::<u32>() {
            Ok(v) if v > 0 => Ok(v),
            _ => Err(ConfigError(format!(
                "{} must be a positive integer",
                n(name)
            ))),
        }
    };
    let non_negative = |name: &str| -> Result<u32, ConfigError> {
        get(name)?
            .parse::<u32>()
            .map_err(|_| ConfigError(format!("{} must be a non-negative integer", n(name))))
    };
    let seconds = |name: &str| -> Result<u64, ConfigError> {
        parse_cache_seconds(&get(name)?)
            .ok_or_else(|| ConfigError(format!("{} must be a positive number of seconds", n(name))))
    };

    let model_id = get(env::MODEL_ID)?;
    if model_id
        .chars()
        .any(|c| c.is_control() || c.is_whitespace())
    {
        return Err(ConfigError(format!(
            "{} must not contain whitespace or control characters",
            n(env::MODEL_ID)
        )));
    }
    let weights_dir = get(env::WEIGHTS_DIR)?;
    let weights_sha256 = get(env::WEIGHTS_SHA256)?.to_ascii_lowercase();
    if !(weights_sha256.len() == 64
        && weights_sha256
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
    {
        return Err(ConfigError(format!(
            "{} must be 64 hexadecimal digits",
            n(env::WEIGHTS_SHA256)
        )));
    }
    let weights_storage = match get(env::WEIGHTS_STORAGE)?.as_str() {
        "verified-readonly" => WeightsStorage::VerifiedReadonly,
        "dev-writable" => WeightsStorage::DevWritable,
        _ => {
            return Err(ConfigError(format!(
                "{} must be `verified-readonly` or `dev-writable`",
                n(env::WEIGHTS_STORAGE)
            )));
        }
    };
    let kind = match get(env::EXECUTOR)?.as_str() {
        "cpu" => Executor::Cpu,
        "cuda" => Executor::Cuda,
        _ => {
            return Err(ConfigError(format!(
                "{}: expected `cpu` or `cuda`",
                n(env::EXECUTOR)
            )));
        }
    };
    // Each executor's own settings are required with it and refused without
    // it.
    let refuse_unless = |name: &str, executor: &str| -> Result<(), ConfigError> {
        match lookup(&n(name)) {
            Some(v) if !v.is_empty() => Err(ConfigError(format!(
                "{} applies only to the {executor} executor",
                n(name)
            ))),
            _ => Ok(()),
        }
    };
    let executor = match kind {
        Executor::Cpu => {
            refuse_unless(env::KV_DEVICE_BYTES, "cuda")?;
            refuse_unless(env::KERNELS_DIR, "cuda")?;
            refuse_unless(env::CUDA_GRAPHS, "cuda")?;
            refuse_unless(env::GPU_CC, "cuda")?;
            let kv_blocks = positive(env::KV_BLOCKS)?;
            if kv_blocks < 2 {
                return Err(ConfigError(format!(
                    "{} must be at least 2 (block 0 is reserved)",
                    n(env::KV_BLOCKS)
                )));
            }
            if kv_blocks > caps::KV_BLOCKS {
                return Err(ConfigError(format!(
                    "{} must be at most {}",
                    n(env::KV_BLOCKS),
                    caps::KV_BLOCKS
                )));
            }
            ExecutorSettings::Cpu { kv_blocks }
        }
        Executor::Cuda => {
            refuse_unless(env::KV_BLOCKS, "cpu")?;
            let kv_device_bytes =
                parse_kv_device_bytes(&n(env::KV_DEVICE_BYTES), &get(env::KV_DEVICE_BYTES)?)?;
            let kernels_dir = get(env::KERNELS_DIR)?;
            if !is_clean_absolute_path(&kernels_dir) {
                return Err(ConfigError(format!(
                    "{} must be an absolute path with no empty, `.` or `..` component",
                    n(env::KERNELS_DIR)
                )));
            }
            let graphs = match get(env::CUDA_GRAPHS)?.as_str() {
                "on" => CudaGraphs::On,
                "off" => CudaGraphs::Off,
                _ => {
                    return Err(ConfigError(format!(
                        "{}: expected `on` or `off`",
                        n(env::CUDA_GRAPHS)
                    )));
                }
            };
            let gpu_cc = match get(env::GPU_CC)?.as_str() {
                "required" => GpuCc::Required,
                "not-required" => GpuCc::NotRequired,
                _ => {
                    return Err(ConfigError(format!(
                        "{}: expected `required` or `not-required`",
                        n(env::GPU_CC)
                    )));
                }
            };
            ExecutorSettings::Cuda {
                kernels_dir,
                kv_device_bytes,
                graphs,
                gpu_cc,
            }
        }
    };
    let bind_addr = get(env::BIND_ADDR)?
        .parse::<core::net::SocketAddr>()
        .map_err(|_| ConfigError(format!("{} must be host:port", n(env::BIND_ADDR))))?;

    let sizing = Sizing {
        kv_block_size: positive(env::KV_BLOCK_SIZE)?,
        max_model_len: positive(env::MAX_MODEL_LEN)?,
        max_seqs: positive(env::MAX_SEQS)?,
        max_batched_tokens: positive(env::MAX_BATCHED_TOKENS)?,
        max_prefill_chunk: positive(env::MAX_PREFILL_CHUNK)?,
        draft_tokens: non_negative(env::DRAFT_TOKENS)?,
        max_requests: positive(env::MAX_REQUESTS)?,
    };
    // The engine's boot refusals that depend only on these values (a zero
    // seat, prefill chunk or block count) are the positivity rules above; the
    // rest need the model (its position limit and MTP depth) or the node
    // build (its executor).
    // Every allocation-driving value is capped, so a configuration cannot ask
    // the node for an allocation it cannot make (a table of `MAX_SEQS` slots,
    // a scratch of `MAX_BATCHED_TOKENS` rows): refused here, before any
    // weight is loaded. The caps are in [`caps`], each with its reason.
    for (name, value, cap) in [
        (
            env::KV_BLOCK_SIZE,
            sizing.kv_block_size,
            caps::KV_BLOCK_SIZE,
        ),
        (
            env::MAX_MODEL_LEN,
            sizing.max_model_len,
            caps::MAX_MODEL_LEN,
        ),
        (env::MAX_SEQS, sizing.max_seqs, caps::MAX_SEQS),
        (
            env::MAX_BATCHED_TOKENS,
            sizing.max_batched_tokens,
            caps::MAX_BATCHED_TOKENS,
        ),
        (
            env::MAX_PREFILL_CHUNK,
            sizing.max_prefill_chunk,
            caps::MAX_PREFILL_CHUNK,
        ),
        (env::DRAFT_TOKENS, sizing.draft_tokens, caps::DRAFT_TOKENS),
        (env::MAX_REQUESTS, sizing.max_requests, caps::MAX_REQUESTS),
    ] {
        if value > cap {
            return Err(ConfigError(format!("{} must be at most {cap}", n(name))));
        }
    }
    // A decode row costs `1 + draft_tokens` query slots, and the scheduler
    // leaves a row a step cannot afford out of that step: with fewer slots
    // than every seat's decode row needs, the newest seated sequences would
    // hold their seats and KV without advancing while older ones decode. It
    // also covers the scheduler's own boot refusal (`Engine::new`: a step
    // holds one decode row).
    if u64::from(sizing.max_batched_tokens) < decode_step_tokens(&sizing) {
        return Err(ConfigError(format!(
            "{} must be at least {} x (1 + {}): a step holds every seat's decode row, \
             1 + {} query slots each",
            n(env::MAX_BATCHED_TOKENS),
            n(env::MAX_SEQS),
            n(env::DRAFT_TOKENS),
            n(env::DRAFT_TOKENS)
        )));
    }
    // The CUDA executor drafts with the model's MTP layers, one per depth:
    // no wider than any implemented architecture ships (a deployment is held
    // to its own architecture's layers by `deployment::check_deployment`,
    // and the node to its checkpoint's when it loads).
    if kind == Executor::Cuda && sizing.draft_tokens > caps::CUDA_DRAFT_TOKENS {
        return Err(ConfigError(format!(
            "{} must be at most {} with the cuda executor (the model's MTP layers)",
            n(env::DRAFT_TOKENS),
            caps::CUDA_DRAFT_TOKENS
        )));
    }

    let enabled = parse_prefix_cache(&get(env::PREFIX_CACHE)?).ok_or_else(|| {
        ConfigError(format!(
            "{} must be `true` or `false`",
            n(env::PREFIX_CACHE)
        ))
    })?;
    let cache = CacheConfig {
        enabled,
        idle_ttl_secs: seconds(env::CACHE_IDLE_TTL_SECS)?,
        max_age_secs: seconds(env::CACHE_MAX_AGE_SECS)?,
    };
    if cache.idle_ttl_secs > cache.max_age_secs {
        return Err(ConfigError(format!(
            "{} must not exceed {}",
            n(env::CACHE_IDLE_TTL_SECS),
            n(env::CACHE_MAX_AGE_SECS)
        )));
    }
    // A client declares a cached prefix in multiples of a quantum, which must
    // land on the block boundaries the prefix cache resumes at.
    if cache.enabled && !crate::engine_protocol::quantum_covers_block_size(sizing.kv_block_size) {
        return Err(ConfigError(format!(
            "{} must divide {} when {} is true",
            n(env::KV_BLOCK_SIZE),
            crate::engine_protocol::CACHED_PREFIX_QUANTUM,
            n(env::PREFIX_CACHE)
        )));
    }
    let kv_host_bytes = get(env::KV_HOST_BYTES)?.parse::<u64>().map_err(|_| {
        ConfigError(format!(
            "{} must be a non-negative number of bytes",
            n(env::KV_HOST_BYTES)
        ))
    })?;
    if kv_host_bytes > caps::KV_HOST_BYTES {
        return Err(ConfigError(format!(
            "{} must be at most {}",
            n(env::KV_HOST_BYTES),
            caps::KV_HOST_BYTES
        )));
    }
    // A host tier holds prefix-cache entries: without the cache it would
    // hold nothing, and the measured configuration never shows a value that
    // does nothing.
    if kv_host_bytes > 0 && !cache.enabled {
        return Err(ConfigError(format!(
            "{} must be 0 when {} is false",
            n(env::KV_HOST_BYTES),
            n(env::PREFIX_CACHE)
        )));
    }

    Ok(MeasuredConfig {
        model_id,
        weights_dir,
        weights_sha256,
        weights_storage,
        executor,
        bind_addr,
        sizing,
        cache,
        kv_host_bytes,
    })
}

/// `KV_DEVICE_BYTES` (`name`, the variable it was read from, under its
/// prefix): one budget per device, comma-separated
/// in device order (a model on one GPU names one), each a positive number of
/// bytes of at most [`caps::KV_DEVICE_BYTES`], at most as many as
/// [`CUDA_GPU_COUNTS`] allows GPUs. How many devices the model runs on is its
/// architecture's ([`check_fits`]); the node holds the count to
/// its weights.
pub fn parse_kv_device_bytes(name: &str, text: &str) -> Result<DeviceBudgets, ConfigError> {
    let mut budgets = Vec::new();
    for part in text.split(',') {
        let n = match part.parse::<u64>() {
            Ok(n) if n > 0 => n,
            _ => {
                return Err(ConfigError(format!(
                    "{} must be one positive number of bytes per device, comma-separated",
                    name
                )));
            }
        };
        if n > caps::KV_DEVICE_BYTES {
            return Err(ConfigError(format!(
                "{} must be at most {} per device",
                name,
                caps::KV_DEVICE_BYTES
            )));
        }
        budgets.push(n);
    }
    if budgets.len() as u64 > *CUDA_GPU_COUNTS.end() {
        return Err(ConfigError(format!(
            "{} names more devices than the {} GPUs a deployment may attach",
            name,
            CUDA_GPU_COUNTS.end()
        )));
    }
    Ok(DeviceBudgets(budgets))
}

/// A deployment path component (a deployment's name, a variant):
/// `[a-z0-9][a-z0-9._-]*`. `deploy/engine/<name>/<variant>/` directories
/// are named this way; the gateway's build refuses a pin naming any other,
/// and `measure-enclave` refuses to measure one.
pub fn is_safe_component(s: &str) -> bool {
    let mut bytes = s.bytes();
    bytes
        .next()
        .is_some_and(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
        && bytes.all(|b| {
            b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'_' | b'-')
        })
}

/// Whether the engine container's GPU access matches its executor: the
/// `cuda` executor needs `runtime: nvidia` and every attested GPU
/// (`gpus: all`, so the GPUs the shim attests are the ones the node uses);
/// the `cpu` executor needs neither. `gpus` is the container's selection as
/// written (a number reads as its decimal text).
pub fn check_container_gpu_access(
    executor: Executor,
    runtime: Option<&str>,
    gpus: Option<&str>,
) -> Result<(), String> {
    match (executor, runtime, gpus) {
        (Executor::Cuda, Some("nvidia"), Some("all")) => Ok(()),
        (Executor::Cuda, _, _) => {
            Err("the cuda executor's container needs `runtime: nvidia` and `gpus: all`".into())
        }
        (Executor::Cpu, None, None) => Ok(()),
        (Executor::Cpu, _, _) => {
            Err("the cpu executor's container takes no `runtime` or `gpus`".into())
        }
    }
}

/// Shortest gateway token accepted, in bytes.
pub const GATEWAY_TOKEN_MIN_LEN: usize = 16;
/// Longest gateway token accepted, in bytes.
pub const GATEWAY_TOKEN_MAX_LEN: usize = 1024;

/// The shape of a bearer token the node accepts (each token `GATEWAY_TOKEN`
/// lists): visible ASCII (no space, no control character),
/// [`GATEWAY_TOKEN_MIN_LEN`] to [`GATEWAY_TOKEN_MAX_LEN`] bytes, so it travels
/// in an `Authorization` header unchanged and a node's whitespace-separated
/// list ([`crate::env::secret_list_entries`]) never splits one. The gateway
/// refuses to hold any other token and the node refuses to boot with one.
pub fn is_gateway_token(token: &str) -> bool {
    (GATEWAY_TOKEN_MIN_LEN..=GATEWAY_TOKEN_MAX_LEN).contains(&token.len())
        && token.bytes().all(|b| b.is_ascii_graphic())
}

/// The secrets an engine container takes, under its prefix: the callers'
/// tokens, and where its telemetry goes. Everything else it reads is in the
/// measured env. A secret is delivered outside the measurement, so any other
/// one (a log level, say) would change the node's behaviour unmeasured.
pub const SECRETS: &[&str] = &[
    env::GATEWAY_TOKEN,
    env::OTEL_EXPORTER_OTLP_ENDPOINT,
    env::OTEL_EXPORTER_OTLP_HEADERS,
];

/// Whether the engine container's `secrets` are exactly [`SECRETS`] under
/// `prefix`.
pub fn check_secrets<'a>(
    prefix: &Env,
    secrets: impl IntoIterator<Item = &'a str>,
) -> Result<(), String> {
    let expected: Vec<String> = SECRETS.iter().map(|name| prefix.name(name)).collect();
    if secrets.into_iter().eq(expected.iter().map(String::as_str)) {
        Ok(())
    } else {
        Err(format!(
            "the engine container's secrets must be exactly {expected:?}; any other secret \
             reaches the node outside the measurement"
        ))
    }
}

/// Where Tinfoil mounts a model pack granted to a container: read-only, at
/// `/tinfoil/models/<name>`, in the granted containers only (cvmimage
/// `docs/runtime-policy.md`; `ContainerModelsDir` in its boot paths).
pub const MODEL_MOUNT_ROOT: &str = "/tinfoil/models";

/// Where Tinfoil mounts what the deployment attaches (model packs and the
/// like) inside the container.
pub const TINFOIL_MOUNT_ROOT: &str = "/tinfoil";

/// Whether `kernels_dir` (`KERNELS_DIR`) names a directory of
/// the measured image: the kernels the CUDA executor loads ship in the image
/// the deployment pins, never in an attached mount.
pub fn check_kernels_dir(kernels_dir: &str) -> Result<(), String> {
    let under_mount = kernels_dir
        .strip_prefix(TINFOIL_MOUNT_ROOT)
        .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'));
    if under_mount || !is_clean_absolute_path(kernels_dir) {
        return Err(format!(
            "{} must be a clean absolute path inside the image, not under {TINFOIL_MOUNT_ROOT}",
            env::KERNELS_DIR
        ));
    }
    Ok(())
}

/// Whether `mpk` is a modelwrap artifact reference, `rootHash_hashOffset_uuid`
/// (tinfoilsh/modelwrap `modelwrap.go` `ParseRef` at e61ae511): a 64-hex
/// root hash, a decimal hash offset that fits a `u64` (`HashOffsetBytes`), and
/// a lowercase UUID (8-4-4-4-12 hex), joined by exactly two underscores.
pub fn is_artifact_ref(mpk: &str) -> bool {
    artifact_data_bytes(mpk).is_some()
}

/// The data size of a modelwrap artifact reference: its `hashOffset`, where
/// the dm-verity hash tree starts, which is the byte length of the EROFS
/// image before it (modelwrap `SPEC.md`: "the MWP data area is exactly the
/// bytes preceding the hash area"). The image is built uncompressed
/// (`wrap.go` runs `mkfs.erofs` without `-z`), so every file in the pack is
/// stored whole inside it, and this bounds the pack's file bytes from above.
/// `None` unless `mpk` is a whole reference ([`is_artifact_ref`]).
pub fn artifact_data_bytes(mpk: &str) -> Option<u64> {
    let hex = |s: &str, n: usize| {
        s.len() == n && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    };
    let parts: Vec<&str> = mpk.split('_').collect();
    let [root, offset, uuid] = parts.as_slice() else {
        return None;
    };
    let uuid_ok = {
        let groups: Vec<&str> = uuid.split('-').collect();
        groups.len() == 5 && groups.iter().zip([8, 4, 4, 4, 12]).all(|(g, n)| hex(g, n))
    };
    let ok = hex(root, 64)
        && !offset.is_empty()
        && offset.bytes().all(|b| b.is_ascii_digit())
        && uuid_ok;
    offset.parse::<u64>().ok().filter(|_| ok)
}

/// A model pack as an engine config declares it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelPack<'a> {
    pub name: &'a str,
    /// `<owner>/<name>@<revision>`.
    pub repo: Option<&'a str>,
    /// The pinned pack: `<root hash>_<size>_<id>`.
    pub mpk: Option<&'a str>,
}

/// Whether the weights the node reads are the verified model pack: exactly
/// one pack, from `<weights_repo>@<weights_revision>` and pinned by its root
/// hash (`mpk`), granted to the engine container (and only it), with the
/// node's weights directory inside that pack's mount.
pub fn check_weights_pack(
    packs: &[ModelPack<'_>],
    granted: &[&str],
    weights_dir: &str,
    weights_repo: &str,
    weights_revision: &str,
) -> Result<(), String> {
    let [pack] = packs else {
        return Err("an engine deployment declares exactly one model pack, its weights".into());
    };
    let name_ok = {
        let mut bytes = pack.name.bytes();
        bytes.next().is_some_and(|b| b.is_ascii_alphanumeric())
            && pack.name.len() <= 128
            && bytes.all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    };
    if !name_ok {
        return Err(format!(
            "model pack name {:?} is not a valid pack name",
            pack.name
        ));
    }
    let source = format!("{weights_repo}@{weights_revision}");
    if pack.repo != Some(source.as_str()) {
        return Err(format!(
            "the model pack's repo must be {source:?}, the weights' recorded provenance"
        ));
    }
    if !pack.mpk.is_some_and(is_artifact_ref) {
        return Err("the model pack must be pinned by its artifact reference \
             (`mpk: <64 hex root hash>_<offset>_<uuid>`)"
            .into());
    }
    if granted != [pack.name] {
        return Err(format!(
            "the engine container must be granted exactly the weights pack ({:?})",
            pack.name
        ));
    }
    let mount = format!("{MODEL_MOUNT_ROOT}/{}", pack.name);
    let inside = weights_dir == mount
        || weights_dir
            .strip_prefix(&format!("{mount}/"))
            .is_some_and(|rest| {
                rest.split('/')
                    .all(|part| !part.is_empty() && part != "." && part != "..")
            });
    if !inside {
        return Err(format!(
            "WEIGHTS_DIR must be inside the weights pack's mount, {mount}"
        ));
    }
    Ok(())
}

/// The shim must expose chat, both routes the gateway probes before
/// routing traffic, and the operator's liveness and readiness probes.
pub const NODE_ROUTES: &[&str] = &[
    "/v1/chat/completions",
    "/v1/engine/info",
    "/healthz",
    "/health/live",
    "/health/ready",
];

/// Whether a shim path pattern matches a request path, as the shim decides
/// it (cvmimage `tinfoil/cmd/shim/api.go`, `pathMatchesPattern`): an exact
/// path, or a trailing `*` matching on a segment boundary (`/v1/*` matches
/// `/v1/x`; `/v1*` matches `/v1` and `/v1/x`).
pub fn shim_path_matches(pattern: &str, path: &str) -> bool {
    match pattern.strip_suffix('*') {
        None => pattern == path,
        Some(prefix) if prefix.ends_with('/') => path.starts_with(prefix),
        Some(prefix) => {
            path == prefix
                || path
                    .strip_prefix(prefix)
                    .is_some_and(|rest| rest.starts_with('/'))
        }
    }
}

/// Whether the shim's `paths` expose exactly the node's routes: every route
/// in [`NODE_ROUTES`] matched, and every pattern matching at least one of
/// them (a wildcard such as `/*` does). An absent or empty list is refused
/// even though the shim would then forward every path: the exposure should
/// be stated, not defaulted.
pub fn check_shim_paths(paths: &[&str]) -> Result<(), String> {
    if paths.is_empty() {
        return Err("shim.paths must list the node's routes".into());
    }
    for pattern in paths {
        if !pattern.starts_with('/') || !NODE_ROUTES.iter().any(|r| shim_path_matches(pattern, r)) {
            return Err(format!(
                "shim.paths entry {pattern:?} exposes none of the node's routes {NODE_ROUTES:?}"
            ));
        }
    }
    for route in NODE_ROUTES {
        if !paths.iter().any(|p| shim_path_matches(p, route)) {
            return Err(format!("shim.paths must expose {route}"));
        }
    }
    Ok(())
}

/// The GPU counts a `cuda` deployment may attach (the config's top-level
/// `gpus`): one to eight, the range Tinfoil's validator accepts
/// (`tinfoil-config/validation.go`: `gpus must be between 0 and 8`) less the
/// zero that attaches none. The node computes on one GPU per device of its
/// architecture (device `d` on GPU `d`; [`check_fits`] holds the
/// count to at least that); any further GPU a host shape attaches is attested
/// like the others and left idle, so the count is the platform's shape to
/// choose, and what protects the deployment is that every attached GPU is
/// attested (below).
pub const CUDA_GPU_COUNTS: core::ops::RangeInclusive<u64> = 1..=8;

/// Whether a deployment's GPUs are attested on every handshake.
///
/// The attestation shim collects exactly the config's top-level `gpus` worth
/// of GPU evidence items (Tinfoil's `shimConfig.ExpectedGPUs = config.GPUs`),
/// and a pin's `expected_gpus` requires exactly that many. So:
///
/// - the `cuda` executor needs GPUs, a count in [`CUDA_GPU_COUNTS`], and a pin
///   requiring all of them, or its accelerators would go unattested (or, with
///   no `gpus`, every handshake would fail for want of evidence);
/// - the `cpu` executor attaches none and requires none: its pin asks for no
///   GPU evidence, and its image (the release's CPU image, [`check_cvm_image`])
///   refuses a config that attaches a GPU.
///
/// `gpus` and `expected_gpus` are `None` when absent; `0` reads as absent.
pub fn check_gpu_attestation(
    executor: Executor,
    gpus: Option<u64>,
    expected_gpus: Option<u64>,
) -> Result<(), String> {
    let gpus = gpus.filter(|n| *n > 0);
    let expected = expected_gpus.filter(|n| *n > 0);
    match executor {
        Executor::Cuda => match gpus {
            None => Err("the cuda executor needs the config to attach GPUs (`gpus`)".into()),
            Some(n) if !CUDA_GPU_COUNTS.contains(&n) => Err(format!(
                "`gpus: {n}` is out of range; it must be from {} to {}",
                CUDA_GPU_COUNTS.start(),
                CUDA_GPU_COUNTS.end()
            )),
            Some(n) if expected != Some(n) => Err(format!(
                "the config attaches {n} GPUs, so expected_gpus must be {n} (the shim collects \
                 exactly that many evidence items)"
            )),
            Some(_) => Ok(()),
        },
        Executor::Cpu => {
            if gpus.is_some() || expected.is_some() {
                Err(
                    "the cpu executor attaches no GPUs and requires no GPU evidence \
                     (`gpus` and expected_gpus absent or 0)"
                        .into(),
                )
            } else {
                Ok(())
            }
        }
    }
}

#[cfg(feature = "deployment")]
pub mod deployment;
#[cfg(feature = "deployment")]
pub(crate) mod yaml_events;

/// Largest prefix-cache retention bound, in seconds: the engine core keeps
/// retention in milliseconds as a `u64`.
pub const MAX_CACHE_SECONDS: u64 = u64::MAX / 1000;

/// A prefix-cache retention bound (`CACHE_IDLE_TTL_SECS`,
/// `CACHE_MAX_AGE_SECS`): a positive whole number of seconds,
/// at most [`MAX_CACHE_SECONDS`].
pub fn parse_cache_seconds(text: &str) -> Option<u64> {
    text.parse::<u64>()
        .ok()
        .filter(|n| *n > 0 && *n <= MAX_CACHE_SECONDS)
}

/// The prefix-cache switch (`PREFIX_CACHE`): exactly `true` or
/// `false`.
pub fn parse_prefix_cache(text: &str) -> Option<bool> {
    match text {
        "true" => Some(true),
        "false" => Some(false),
        _ => None,
    }
}

/// The platform release a config's `cvm-version` selects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CvmVersion<'a> {
    /// The bare version (`0.15.0`; no leading `v`).
    pub version: &'a str,
    /// The release manifest's SHA-256, lowercase hex, when the config pins it
    /// inline (`0.15.0@sha256:<hex>`).
    pub manifest_sha256: Option<&'a str>,
}

/// Why a `cvm-version` value is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CvmVersionError {
    /// The version is empty or starts with `v`.
    NotBare,
    /// Something follows `@` other than `sha256:` and 64 lowercase hex
    /// digits.
    MalformedPin,
}

impl core::fmt::Display for CvmVersionError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::NotBare => "cvm-version must be a bare version such as 0.15.0",
            Self::MalformedPin => {
                "malformed cvm-version pin: expected VERSION@sha256:<64 lowercase hex>"
            }
        })
    }
}

/// Parse a config's `cvm-version`: a bare version, optionally followed by
/// exactly one `@sha256:<64 lowercase hex>` release-manifest pin.
pub fn parse_cvm_version(raw: &str) -> Result<CvmVersion<'_>, CvmVersionError> {
    let (version, manifest_sha256) = match raw.split_once('@') {
        None => (raw, None),
        Some((version, pin)) => {
            let hex = pin
                .strip_prefix("sha256:")
                .filter(|h| {
                    h.len() == 64 && h.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
                })
                .ok_or(CvmVersionError::MalformedPin)?;
            (version, Some(hex))
        }
    };
    if version.is_empty() || version.starts_with('v') {
        return Err(CvmVersionError::NotBare);
    }
    Ok(CvmVersion {
        version,
        manifest_sha256,
    })
}

/// The build tag that names a platform release's GPU image
/// (`0.15.3-rc.1+gpu`).
pub const GPU_IMAGE_TAG: &str = "gpu";

/// Whether a `cvm-version` names the image its executor needs.
///
/// Each platform release publishes two images, the CPU image (`X`) and the
/// GPU image (`X+gpu`), each as one IGVM file per TEE ([`Tee`]) with its own
/// launch measurement. Only the GPU image carries the NVIDIA driver, and its
/// measured boot opens the GPUs to work only after it has checked their
/// device IDs and NVIDIA's local verifier has passed for exactly `gpus` of
/// them (cvmimage `tinfoil/cmd/boot/gpu.go`, `gpuattest.go`); the CPU image
/// refuses a config that attaches any (`tinfoil/cmd/boot/gpu_disabled.go`).
/// So the `cuda` executor needs `X+gpu`, and the `cpu` executor, which
/// attaches no GPUs ([`check_gpu_attestation`]), needs the plain `X`, with no
/// build tag, whichever TEE either runs in.
pub fn check_cvm_image(executor: Executor, release: &CvmVersion<'_>) -> Result<(), String> {
    let tag = release.version.split_once('+').map(|(_, tag)| tag);
    match (executor, tag) {
        (Executor::Cuda, Some(GPU_IMAGE_TAG)) | (Executor::Cpu, None) => Ok(()),
        (Executor::Cuda, _) => Err(format!(
            "cvm-version {:?} is not a GPU image; the cuda executor runs on the release's \
             `+{GPU_IMAGE_TAG}` image (VERSION+{GPU_IMAGE_TAG}@sha256:<its manifest>), whose \
             measured boot attests the GPUs before opening them",
            release.version
        )),
        (Executor::Cpu, Some(_)) => Err(format!(
            "cvm-version {:?} names a tagged image; the cpu executor runs on the release's \
             plain CPU image",
            release.version
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::architecture::Architecture;

    #[test]
    fn cache_seconds_are_positive_and_fit_in_milliseconds() {
        assert_eq!(parse_cache_seconds("900"), Some(900));
        assert_eq!(
            parse_cache_seconds(&MAX_CACHE_SECONDS.to_string()),
            Some(MAX_CACHE_SECONDS)
        );
        for bad in [
            "0",
            "-1",
            "",
            " 900",
            "9.5",
            &(MAX_CACHE_SECONDS + 1).to_string(),
        ] {
            assert_eq!(parse_cache_seconds(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn a_deployments_gpus_are_attested_exactly() {
        use Executor::{Cpu, Cuda};
        for n in 1..=8 {
            assert!(check_gpu_attestation(Cuda, Some(n), Some(n)).is_ok(), "{n}");
        }
        assert!(check_gpu_attestation(Cpu, None, None).is_ok());
        assert!(check_gpu_attestation(Cpu, Some(0), Some(0)).is_ok());
        for (executor, gpus, expected) in [
            (Cuda, None, Some(4)),
            (Cuda, None, None),
            (Cuda, Some(0), Some(8)),
            (Cuda, Some(9), Some(9)),
            (Cuda, Some(8), Some(4)),
            (Cuda, Some(8), None),
            (Cuda, Some(8), Some(0)),
            (Cpu, Some(8), Some(8)),
            (Cpu, None, Some(1)),
        ] {
            assert!(
                check_gpu_attestation(executor, gpus, expected).is_err(),
                "{executor:?} gpus={gpus:?} expected={expected:?}"
            );
        }
    }

    /// A measured configuration of the values a fit depends on.
    fn measured(
        sizing: &Sizing,
        cache: &CacheConfig,
        executor: &ExecutorSettings,
        kv_host_bytes: u64,
    ) -> MeasuredConfig {
        MeasuredConfig {
            model_id: "m".into(),
            weights_dir: "/tinfoil/models/weights".into(),
            weights_sha256: "ab".repeat(32),
            weights_storage: WeightsStorage::VerifiedReadonly,
            executor: executor.clone(),
            bind_addr: "0.0.0.0:8080".parse().unwrap(),
            sizing: *sizing,
            cache: *cache,
            kv_host_bytes,
        }
    }

    fn vm(memory_mib: u64, gpus: u64, gpu: SupportedGpu) -> Machine {
        Machine {
            memory_mib,
            gpus,
            gpu,
        }
    }

    fn cuda(kv_device_bytes: u64) -> ExecutorSettings {
        cuda_on(&[kv_device_bytes])
    }

    fn cuda_on(budgets: &[u64]) -> ExecutorSettings {
        ExecutorSettings::Cuda {
            kernels_dir: "/opt/eidola/kernels".into(),
            kv_device_bytes: DeviceBudgets::new(budgets.to_vec()).unwrap(),
            graphs: CudaGraphs::On,
            gpu_cc: GpuCc::Required,
        }
    }

    /// DeepSeek-V4.1-Flash's released sizing on two B300s: its whole context
    /// window, 64 seats, a step of 8,192 tokens, three drafts, the cache on.
    fn ds_sizing() -> Sizing {
        Sizing {
            kv_block_size: 256,
            max_model_len: 1 << 20,
            max_seqs: 64,
            max_batched_tokens: 8192,
            max_prefill_chunk: 4096,
            draft_tokens: 3,
            max_requests: 64,
        }
    }

    const DS_CACHE: CacheConfig = CacheConfig {
        enabled: true,
        idle_ttl_secs: 900,
        max_age_secs: 7200,
    };

    /// Split by conversation, the deployments' 112 GiB host tiers hold more cached
    /// conversations than the device pools' mix scaled to the tier would: a conversation
    /// of 8,192 positions is its KV and one state image, and the mix spends images on the
    /// seats' bases and fresh buffers, which the tier never uses. Qwen3.8's tier holds 163
    /// such conversations, not 123 (its image is about 157 MB, and the mix gives it 312);
    /// Qwen4's 417, not 383.
    #[test]
    fn hybrid_host_tiers_hold_more_conversations_split_by_conversation() {
        let tier = 112u64 << 30;
        // Conversations of 8,192 positions a tier of `n` blocks and `s` images holds.
        let held = |n: u64, s: u64| (s - 1).min(n * 16 / 8192);
        // The device pools' mix scaled to the tier.
        let mixed = |n: u64, block: u64, s: u64, image: u64| {
            let device = u128::from(n) * u128::from(block) + u128::from(s) * u128::from(image);
            let scale = |x: u64| (u128::from(x) * u128::from(tier) / device) as u64;
            (scale(n), scale(s))
        };
        // Qwen3.8-27B: 64 seats, the whole context, a 115 GiB KV budget.
        let dims = crate::architecture::QWEN38_DIMS;
        let sizing = Sizing {
            kv_block_size: 16,
            max_model_len: 262_144,
            max_seqs: 64,
            max_batched_tokens: 2048,
            max_prefill_chunk: 256,
            draft_tokens: 3,
            max_requests: 64,
        };
        let (block, image) = (
            recurrent_kv_block_bytes(&dims, &sizing),
            dims.state_image_bytes(),
        );
        let states = recurrent_state_buffers(&sizing, &DS_CACHE);
        let blocks = ((115u64 << 30) - states * image) / block - 1;
        let (n, s) = mixed(blocks, block, states, image);
        let (hn, hs) = hybrid_host_pools(&sizing, block, image, tier).unwrap();
        assert_eq!((n, s, held(n, s)), (63_326, 312, 123));
        assert_eq!((hn, hs, held(hn, hs)), (83_930, 165, 163));
        // Qwen4-35B-A3B: 128 seats, the whole context, a 96 GiB KV budget.
        let dims = crate::architecture::QWEN4_35B_A3B_DIMS;
        let sizing = Sizing {
            max_model_len: 1_048_576,
            max_seqs: 128,
            max_prefill_chunk: 512,
            max_requests: 128,
            ..sizing
        };
        let (block, image) = (
            sparse_moe_kv_block_bytes(&dims, &sizing),
            dims.state_image_bytes(),
        );
        let (blocks, states) = sparse_moe_device_pools(&dims, &sizing, 96u64 << 30).unwrap();
        let (n, s) = mixed(blocks, block, states, image);
        let (hn, hs) = hybrid_host_pools(&sizing, block, image, tier).unwrap();
        assert_eq!((n, s, held(n, s)), (196_161, 533, 383));
        assert_eq!((hn, hs, held(hn, hs)), (213_608, 419, 417));
    }

    /// Qwen3.8-27B on one B200 at its whole 262,144-position context: 64
    /// seats, steps of 2,048 tokens of prefill chunks of 256, three drafts,
    /// the cache on. The reserve
    /// beside the KV budget is the fixed 4 GiB, 65 seats' state, the RoPE
    /// tables and the fast profile's step scratch; a 115 GiB budget then holds
    /// the state pool's 321 buffers and about 1,040,000 positions of KV. The
    /// state pool is what limits the seats: at 128 the KV would hold about
    /// 150,000 positions. The node's 21.3 GiB of host memory and a 112 GiB
    /// host tier fit the 192 GiB VM; a 171 GiB tier would not.
    #[test]
    fn qwen_fits_one_b200_at_its_whole_context() {
        let shape = &Architecture::Qwen38Dense27B.devices()[0];
        let dims = crate::architecture::QWEN38_DIMS;
        let sizing = Sizing {
            kv_block_size: 16,
            max_model_len: 262_144,
            max_seqs: 64,
            max_batched_tokens: 2048,
            max_prefill_chunk: 256,
            draft_tokens: 3,
            max_requests: 64,
        };
        let reserve = cuda_device_reserve_bytes(shape, &sizing);
        assert_eq!(reserve / 100_000_000, 348, "{reserve}");
        let scratch = recurrent_step_scratch_bytes(&dims, &sizing);
        assert_eq!(scratch / 100_000_000, 178, "{scratch}");
        // The pack's data size: the schema 1 modelwrap pack of the checkpoint,
        // every file of the repository at its revision.
        let pack = 30_890_057_728;
        let budget = 115u64 << 30;
        assert_eq!(recurrent_state_buffers(&sizing, &DS_CACHE), 321);
        let blocks = (budget - 321 * dims.state_image_bytes())
            / recurrent_kv_block_bytes(&dims, &sizing)
            - 1;
        assert_eq!(blocks * 16 / 10_000, 104, "{blocks}");
        assert!(budget >= cuda_kv_min_bytes(shape, &sizing, &DS_CACHE));
        let check = |budget: u64, host: u64, gpu: SupportedGpu| {
            check_fits(
                core::slice::from_ref(shape),
                &measured(&sizing, &DS_CACHE, &cuda_on(&[budget]), host),
                &vm(196_608, 1, gpu),
                pack,
            )
        };
        check(budget, 112 << 30, SupportedGpu::B200).unwrap();
        check(budget, 170 << 30, SupportedGpu::B200).unwrap();
        // A 171 GiB tier does not fit beside the node's host memory.
        let err = check(budget, 171 << 30, SupportedGpu::B200).unwrap_err();
        assert!(err.contains("(memory)"), "{err}");
        // What the B200 leaves is under 4 GB more.
        let room = SupportedGpu::B200.memory_bytes - pack - reserve;
        assert!(room - budget < 4_000_000_000, "{room}");
        let err = check(room + 1, 0, SupportedGpu::B200).unwrap_err();
        assert!(err.contains("NVIDIA B200"), "{err}");
        check(room + 1, 0, SupportedGpu::B300).unwrap();
        // At 128 seats the state pool leaves the KV about 150,000 positions.
        let wide = Sizing {
            max_seqs: 128,
            max_requests: 128,
            ..sizing
        };
        let room = SupportedGpu::B200.memory_bytes - pack - cuda_device_reserve_bytes(shape, &wide);
        let kv = (room - recurrent_state_buffers(&wide, &DS_CACHE) * dims.state_image_bytes())
            / recurrent_kv_block_bytes(&dims, &wide)
            * 16;
        assert_eq!(kv / 10_000, 14, "{kv}");
    }

    /// Qwen4-35B-A3B on one B200 at 128 seats and the whole 1,048,576-position
    /// context, steps of 2,048 tokens of prefill chunks of 512, three drafts,
    /// blocks of 16. Beside the KV budget is the fixed 4 GiB, 129 seats of
    /// about 84.7 MB (a 66.2 MB live image, 18 positions of tail, four kept
    /// rows), the RoPE tables and the step scratch of either profile (about
    /// 10.0 GB); a 96 GiB budget then holds 168,138 blocks of 433,152 bytes
    /// (about 2,690,000 positions) and 457 state buffers: a base a seat and a
    /// pooled margin of 328, one per 8,192 positions. The margin's floor of 32
    /// alone would leave a cache of about 3,410,000 positions 32 snapshots to
    /// continue conversations from. Host memory is 35.2 GiB (128 live
    /// requests of 184 MiB, eight preparation slots, the block tables and the
    /// headroom); with a 112 GiB host tier that is 147.2 GiB.
    #[test]
    fn qwen4_fits_one_b200_at_128_seats() {
        let shape = &Architecture::Qwen4Moe35BA3B.devices()[0];
        let dims = crate::architecture::QWEN4_35B_A3B_DIMS;
        let sizing = Sizing {
            kv_block_size: 16,
            max_model_len: 1_048_576,
            max_seqs: 128,
            max_batched_tokens: 2048,
            max_prefill_chunk: 512,
            draft_tokens: 3,
            max_requests: 128,
        };
        let block = sparse_moe_kv_block_bytes(&dims, &sizing);
        assert_eq!(block, 433_152);
        assert_eq!(sparse_moe_seat_bytes(&dims, &sizing), 84_679_680);
        assert_eq!(sparse_moe_pad_blocks(&sizing), 1);
        let reserve = cuda_device_reserve_bytes(shape, &sizing);
        assert_eq!(reserve / 100_000_000, 257, "{reserve}");
        let scratch = sparse_moe_step_scratch_bytes(&dims, &sizing);
        assert_eq!(scratch / 100_000_000, 99, "{scratch}");
        // The modelwrap schema 1 pack's data size (hashOffset).
        let pack = 60_201_803_776;
        let budget = 96u64 << 30;
        let (blocks, states) = sparse_moe_device_pools(&dims, &sizing, budget).unwrap();
        assert_eq!((blocks, states), (168_138, 457));
        assert_eq!(states, 1 + 128 + blocks * 16 / 8192);
        assert!(sparse_moe_pools_bytes(&dims, &sizing, blocks) <= budget);
        assert!(sparse_moe_pools_bytes(&dims, &sizing, blocks + 1) > budget);
        // The seats' floor alone: 161 buffers beside about 3.4 M positions.
        assert_eq!(sparse_moe_state_buffers(&sizing, 0), 161);
        let floor = (budget - 161 * dims.state_image_bytes()) / block - 1;
        assert_eq!(floor * 16 / 100_000, 34, "{floor}");
        assert!(budget >= cuda_kv_min_bytes(shape, &sizing, &DS_CACHE));
        let check = |budget: u64, host: u64, memory: u64, gpu: SupportedGpu| {
            check_fits(
                core::slice::from_ref(shape),
                &measured(&sizing, &DS_CACHE, &cuda_on(&[budget]), host),
                &vm(memory, 1, gpu),
                pack,
            )
        };
        assert_eq!(live_request_bytes(shape, &sizing), 184 << 20);
        assert_eq!(host_memory_bytes(shape, &sizing), 36_000 << 20);
        let tier = 112u64 << 30;
        check(budget, tier, 262_144, SupportedGpu::B200).unwrap();
        check(budget, tier, 150_688, SupportedGpu::B200).unwrap();
        let err = check(budget, tier, 150_687, SupportedGpu::B200).unwrap_err();
        assert!(err.contains("(memory)"), "{err}");
        // What the B200 leaves is under 3.3 GB more.
        let room = SupportedGpu::B200.memory_bytes - pack - reserve;
        assert!(room - budget < 3_300_000_000, "{room}");
        let err = check(room + 1, 0, 262_144, SupportedGpu::B200).unwrap_err();
        assert!(err.contains("NVIDIA B200"), "{err}");
        check(room + 1, 0, 262_144, SupportedGpu::B300).unwrap();
    }

    /// The published text-only pack, bounded: the shards and files of the
    /// released checkpoint, 510.29 GB, under the devices' 510.66 GB.
    const DS_PACK_BYTES: u64 = 510_300_000_000;

    /// The executor's bank groups hold one `MAX_MODEL_LEN` sequence at least,
    /// and its window groups every seat's windows: a bank block is 128
    /// entries of 356 bytes for each of the three pooled sources on device 0
    /// (136,704 bytes) and 256 entries of 356 on device 1 (91,136); a window
    /// block is 256 entries of 528 bytes for each of 20 layers (2,703,360
    /// bytes), and on device 1 when drafting the drafter's three more
    /// (3,108,864). A window group holds 1 + 64 × ((1 + 3) × 2 + 1) + 32 =
    /// 609 blocks with the cache, 225 without.
    #[test]
    fn deepseek_kv_minimum_is_a_sequence_of_banks_beside_every_seats_windows() {
        let [d0, d1] = Architecture::DeepSeekV41Flash.devices() else {
            panic!()
        };
        let sizing = ds_sizing();
        let undrafted = Sizing {
            draft_tokens: 0,
            ..sizing
        };
        let [p0, p1] = &crate::architecture::DEEPSEEK_V41_FLASH_DIMS;
        let bank = |d, s| uniform_kv_bank_block_bytes(d, s);
        let window = |d, s| uniform_kv_window_block_bytes(d, s);
        assert_eq!(
            (bank(p0, &sizing), window(p0, &sizing)),
            (136_704, 2_703_360)
        );
        assert_eq!(
            (bank(p1, &sizing), window(p1, &sizing)),
            (91_136, 3_108_864)
        );
        assert_eq!(window(p1, &undrafted), 2_703_360);
        // The host tier still counts a block of every group together.
        assert_eq!(uniform_kv_block_bytes(p0, &sizing), 2_840_064);
        assert_eq!(uniform_kv_block_bytes(p1, &sizing), 3_200_000);
        assert_eq!(uniform_kv_block_bytes(p1, &undrafted), 2_794_496);
        let no_cache = CacheConfig {
            enabled: false,
            ..DS_CACHE
        };
        assert_eq!(uniform_kv_window_blocks(p0, &sizing, &DS_CACHE), 609);
        assert_eq!(uniform_kv_window_blocks(p1, &sizing, &DS_CACHE), 609);
        assert_eq!(uniform_kv_window_blocks(p1, &sizing, &no_cache), 225);
        // 2^20 positions are 4,096 blocks and the null block; 2^17, 512.
        assert_eq!(
            cuda_kv_min_bytes(d0, &sizing, &DS_CACHE),
            4097 * 136_704 + 609 * 2_703_360
        );
        assert_eq!(
            cuda_kv_min_bytes(d1, &sizing, &DS_CACHE),
            4097 * 91_136 + 609 * 3_108_864
        );
        assert_eq!(
            cuda_kv_min_bytes(d1, &undrafted, &DS_CACHE),
            4097 * 91_136 + 609 * 2_703_360
        );
        let short = Sizing {
            max_model_len: 1 << 17,
            ..sizing
        };
        assert_eq!(
            cuda_kv_min_bytes(d0, &short, &DS_CACHE),
            513 * 136_704 + 609 * 2_703_360
        );
        assert_eq!(
            cuda_kv_min_bytes(d1, &short, &DS_CACHE),
            513 * 91_136 + 609 * 3_108_864
        );
        // The seats, the step and the cache size the windows; the context does not.
        let crowded = Sizing {
            max_seqs: 128,
            ..short
        };
        assert_eq!(
            uniform_kv_window_blocks(p1, &crowded, &DS_CACHE),
            1 + 128 * 9 + 32
        );
        assert_eq!(
            cuda_kv_min_bytes(d1, &short, &no_cache),
            513 * 91_136 + 225 * 3_108_864
        );
        // A block rounds up to 16 bytes per group: at two positions, device
        // 0's bank is 3 × 356 = 1,068 bytes, held in 1,072, and a window
        // group holds 1 + 64 × (4 × 65 + 1) + 4,096 blocks.
        let tiny = Sizing {
            kv_block_size: 2,
            ..short
        };
        assert_eq!(uniform_kv_bank_block_bytes(p0, &tiny), 1_072);
        assert_eq!(uniform_kv_window_block_bytes(p0, &tiny), 20 * 2 * 528);
        assert_eq!(
            uniform_kv_window_blocks(p0, &tiny, &DS_CACHE),
            1 + 64 * 261 + 4096
        );
        // The host tier's least is two blocks of every group of each device.
        assert_eq!(
            cuda_kv_host_min_bytes(d0, &sizing, &DS_CACHE, 1),
            2 * 2_840_064
        );
        assert_eq!(
            cuda_kv_host_min_bytes(d1, &sizing, &DS_CACHE, u64::MAX),
            2 * 3_200_000
        );
    }

    /// DeepSeek-V4.1 at its whole 2^20-position window on two B300s. The step's
    /// scratch grows with its rows times the context (the indexer scores every
    /// visible entry: 2.1 MB a row on device 1, 1.06 MB on device 0), so the
    /// step size decides: undrafted at 8,192-token steps device 1 keeps
    /// 10.2 GB of KV room, drafting three at 4,096-token steps 10.8 GB (the
    /// least KV is about 2.0 and 2.2 GB, and the room holds about 21 whole
    /// sequences of banks), and drafting three at 8,192-token steps device 1's
    /// weights and reserve alone pass its memory, so that is refused at any
    /// budget.
    #[test]
    fn deepseek_fits_two_b300s_at_its_whole_window_by_its_step() {
        let devices = Architecture::DeepSeekV41Flash.devices();
        let [d0, d1] = devices else { panic!() };
        let [p0, p1] = &crate::architecture::DEEPSEEK_V41_FLASH_DIMS;
        let room = |d: &Shape, s: &Sizing| {
            (SUPPORTED_GPU_MEMORY_BYTES as i128)
                - device_weights_bytes(d, s).unwrap() as i128
                - cuda_device_reserve_bytes(d, s) as i128
        };
        let check = |s: &Sizing, budgets: &[u64]| {
            check_fits(
                devices,
                &measured(s, &DS_CACHE, &cuda_on(budgets), 0),
                &vm(196_608, 2, SupportedGpu::B300),
                DS_PACK_BYTES,
            )
        };
        for (draft_tokens, step, room1) in [(0, 8192, 10_233_054_144), (3, 4096, 10_779_355_392)] {
            let sizing = Sizing {
                draft_tokens,
                max_batched_tokens: step,
                ..ds_sizing()
            };
            let (room0, got1) = (room(d0, &sizing), room(d1, &sizing));
            assert_eq!(got1, room1, "drafts {draft_tokens}");
            let (room0, room1) = (room0 as u64, room1 as u64);
            let min0 = cuda_kv_min_bytes(d0, &sizing, &DS_CACHE);
            let min1 = cuda_kv_min_bytes(d1, &sizing, &DS_CACHE);
            assert!(
                min0 < room0 && min1 < room1,
                "{min0} {room0} {min1} {room1}"
            );
            // The banks the room holds beside the windows, on the tighter device.
            let windows = uniform_kv_window_blocks(p1, &sizing, &DS_CACHE);
            let banks = (room1 - windows * uniform_kv_window_block_bytes(p1, &sizing))
                / uniform_kv_bank_block_bytes(p1, &sizing);
            assert!(banks / 4096 >= 21, "{banks}");
            assert_eq!(check(&sizing, &[room0, room1]), Ok(()));
            assert_eq!(check(&sizing, &[min0, min1]), Ok(()));
            let err = check(&sizing, &[room0, room1 + 1]).unwrap_err();
            assert!(
                err.starts_with("device 1:") && err.contains("device memory"),
                "{err}"
            );
            let err = check(&sizing, &[room0 + 1, room1]).unwrap_err();
            assert!(
                err.starts_with("device 0:") && err.contains("device memory"),
                "{err}"
            );
            let err = check(&sizing, &[room0, min1 - 1]).unwrap_err();
            assert!(
                err.starts_with("device 1:") && err.contains("smallest"),
                "{err}"
            );
        }
        let crowded = Sizing {
            draft_tokens: 3,
            max_batched_tokens: 8192,
            ..ds_sizing()
        };
        assert_eq!(room(d1, &crowded), -317_978_368);
        let min = [d0, d1].map(|d| cuda_kv_min_bytes(d, &crowded, &DS_CACHE));
        let err = check(&crowded, &min).unwrap_err();
        assert!(
            err.starts_with("device 1:") && err.contains("device memory"),
            "{err}"
        );
        // A step's index scratch is its rows times a row's: 2 bytes a visible
        // entry and a mask word per 32 candidate blocks of 8.
        assert_eq!(
            index_scratch_row_bytes(p1, &crowded),
            2 * 1_048_577 + 4 * 4097
        );
        assert_eq!(
            index_scratch_row_bytes(p0, &crowded),
            2 * 524_289 + 4 * 2049
        );
        assert_eq!(step_scratch_rows(p1, &crowded), 8192);
        let few = Sizing {
            max_batched_tokens: 256,
            ..crowded
        };
        // A draft pass computes every slot of every drafting row.
        assert_eq!(step_scratch_rows(p0, &few), 64 * 5);
        // Undrafted, device 1 loads no drafter.
        let undrafted = Sizing {
            draft_tokens: 0,
            ..crowded
        };
        assert_eq!(
            device_weights_bytes(d1, &undrafted),
            Some(259_790_000_000 - 9_257_000_000)
        );
        assert_eq!(device_weights_bytes(d1, &crowded), Some(259_790_000_000));
    }

    /// The fit arithmetic at the released sizes with a 2^17-position context:
    /// device 0 holds 250.87 GB of weights and device 1 259.79 GB, each
    /// beside its KV budget and the executor's reserve on a 287.4 GB B300.
    #[test]
    fn deepseek_fits_two_b300s_at_a_131072_position_context() {
        let devices = Architecture::DeepSeekV41Flash.devices();
        let sizing = Sizing {
            max_model_len: 1 << 17,
            ..ds_sizing()
        };
        let [d0, d1] = devices else { panic!() };
        let [p0, p1] = &crate::architecture::DEEPSEEK_V41_FLASH_DIMS;
        let reserve0 = cuda_device_reserve_bytes(d0, &sizing);
        let reserve1 = cuda_device_reserve_bytes(d1, &sizing);
        // The step's scratch: device 0's indexers score a bank of half the
        // positions, device 1's holds the head's and the drafter's rows.
        assert_eq!((reserve0, reserve1), (10_383_024_128, 12_334_278_528));
        let room0 = SUPPORTED_GPU_MEMORY_BYTES - p0.weights_bytes - reserve0;
        let room1 = SUPPORTED_GPU_MEMORY_BYTES - p1.weights_bytes - reserve1;
        // About 26 GB of KV on device 0 and 15 GB on device 1.
        assert_eq!(room0 / 1_000_000_000, 26, "{room0}");
        assert_eq!(room1 / 1_000_000_000, 15, "{room1}");
        let min0 = cuda_kv_min_bytes(d0, &sizing, &DS_CACHE);
        let min1 = cuda_kv_min_bytes(d1, &sizing, &DS_CACHE);
        assert_eq!(
            (min0, min1),
            (
                513 * 136_704 + 609 * 2_703_360,
                513 * 91_136 + 609 * 3_108_864
            )
        );
        assert!(min0 < room0 && min1 < room1);

        let memory_mib = 196_608;
        let check = |budgets: &[u64], gpus: u64, pack: u64, host: u64| {
            check_fits(
                devices,
                &measured(&sizing, &DS_CACHE, &cuda_on(budgets), host),
                &vm(memory_mib, gpus, SupportedGpu::B300),
                pack,
            )
        };
        assert_eq!(check(&[room0, room1], 2, DS_PACK_BYTES, 0), Ok(()));
        assert_eq!(check(&[min0, min1], 2, DS_PACK_BYTES, 0), Ok(()));
        // More GPUs than devices are attested and left idle.
        assert_eq!(check(&[room0, room1], 8, DS_PACK_BYTES, 0), Ok(()));
        // One byte over on either device, or under its least.
        let err = check(&[room0 + 1, room1], 2, DS_PACK_BYTES, 0).unwrap_err();
        assert!(
            err.starts_with("device 0:") && err.contains("device memory"),
            "{err}"
        );
        let err = check(&[room0, room1 + 1], 2, DS_PACK_BYTES, 0).unwrap_err();
        assert!(
            err.starts_with("device 1:") && err.contains("device memory"),
            "{err}"
        );
        let err = check(&[min0 - 1, room1], 2, DS_PACK_BYTES, 0).unwrap_err();
        assert!(
            err.starts_with("device 0:") && err.contains("smallest"),
            "{err}"
        );
        let err = check(&[room0, min1 - 1], 2, DS_PACK_BYTES, 0).unwrap_err();
        assert!(
            err.starts_with("device 1:") && err.contains("smallest"),
            "{err}"
        );
        // Device 0's room is not device 1's: the same budget on both does not
        // fit.
        assert!(check(&[room0, room0], 2, DS_PACK_BYTES, 0).is_err());
        // The wrong device count, either way, and too few GPUs.
        for budgets in [&[room0][..], &[room0, room1, room1][..]] {
            let err = check(budgets, 3, DS_PACK_BYTES, 0).unwrap_err();
            assert!(err.contains("runs on 2 devices"), "{err}");
        }
        let err = check(&[room0, room1], 1, DS_PACK_BYTES, 0).unwrap_err();
        assert!(err.contains("runs on 2 GPUs"), "{err}");
        // A pack heavier than the devices' bounds together is not this model.
        let total = p0.weights_bytes + p1.weights_bytes;
        assert_eq!(check(&[room0, room1], 2, total, 0), Ok(()));
        let err = check(&[room0, room1], 2, total + 1, 0).unwrap_err();
        assert!(err.contains("weights pack"), "{err}");
        // A host tier gives every pool of both devices two blocks, or is none.
        let least: u64 = devices
            .iter()
            .zip([room0, room1])
            .map(|(d, b)| cuda_kv_host_min_bytes(d, &sizing, &DS_CACHE, b))
            .sum();
        assert_eq!(check(&[room0, room1], 2, DS_PACK_BYTES, least), Ok(()));
        let err = check(&[room0, room1], 2, DS_PACK_BYTES, least - 1).unwrap_err();
        assert!(err.contains("every KV pool of every device"), "{err}");
        // And the VM holds the tier.
        let err = check(&[room0, room1], 2, DS_PACK_BYTES, (memory_mib << 20) - 1).unwrap_err();
        assert!(err.contains("(memory)"), "{err}");
        // A block of the pooled sources holds whole entries.
        let odd = Sizing {
            kv_block_size: 15,
            ..sizing
        };
        let err = check_fits(
            devices,
            &measured(&odd, &DS_CACHE, &cuda_on(&[room0, room1]), 0),
            &vm(memory_mib, 2, SupportedGpu::B300),
            DS_PACK_BYTES,
        )
        .unwrap_err();
        assert!(
            err.starts_with("device 0:") && err.contains("pooling ratio 2"),
            "{err}"
        );

        // The cpu executor runs both devices' pools in host memory.
        let cpu = ExecutorSettings::Cpu { kv_blocks: 64 };
        let per_block = 256 * (534 + 20 * 528 + 356 + 20 * 528 + 3 * 528);
        let host = |mib| {
            check_fits(
                devices,
                &measured(&sizing, &DS_CACHE, &cpu, 0),
                &vm(mib, 0, SupportedGpu::B300),
                0,
            )
        };
        // One node reads both devices' output: DeepSeek-V4.1's reading.
        assert_eq!(
            devices[0].output_bytes_per_token,
            devices[1].output_bytes_per_token
        );
        let needed = host_memory_bytes(&devices[0], &sizing) + 64 * per_block;
        assert_eq!(host(needed.div_ceil(1 << 20)), Ok(()));
        assert!(host(needed / (1 << 20) - 1).is_err());
    }

    #[test]
    fn device_budgets_are_read_for_one_device_count() {
        assert_eq!(DeviceBudgets::new(Vec::new()), None);
        let two = DeviceBudgets::new(vec![7, 9]).unwrap();
        assert_eq!(two.as_slice(), [7, 9]);
        assert_eq!(two.for_devices(), Some([7, 9]));
        assert_eq!(two.for_devices::<1>(), None);
        assert_eq!(two.for_devices::<3>(), None);
    }

    /// A one-device model's budget is unchanged by the list grammar.
    #[test]
    fn kv_device_bytes_name_one_budget_per_device() {
        assert_eq!(
            parse_kv_device_bytes(env::KV_DEVICE_BYTES, "85899345920"),
            Ok(DeviceBudgets(vec![85_899_345_920]))
        );
        assert_eq!(
            parse_kv_device_bytes(env::KV_DEVICE_BYTES, "1,2"),
            Ok(DeviceBudgets(vec![1, 2]))
        );
        assert_eq!(
            parse_kv_device_bytes(env::KV_DEVICE_BYTES, &["1"; 8].join(","))
                .unwrap()
                .as_slice(),
            [1; 8]
        );
        let cap = caps::KV_DEVICE_BYTES;
        assert_eq!(
            parse_kv_device_bytes(env::KV_DEVICE_BYTES, &format!("{cap},{cap}")),
            Ok(DeviceBudgets(vec![cap, cap]))
        );
        for bad in [
            "".to_string(),
            "0".into(),
            "1,0".into(),
            "1,".into(),
            ",1".into(),
            "1,,2".into(),
            "1 ,2".into(),
            "1;2".into(),
            "-1".into(),
            format!("1,{}", cap + 1),
            ["1"; 9].join(","),
        ] {
            assert!(
                parse_kv_device_bytes(env::KV_DEVICE_BYTES, &bad).is_err(),
                "{bad:?}"
            );
        }
    }

    /// The staged-expert path and host-memory Engram tables are development
    /// settings of the executors with no spelling in the measured
    /// configuration, so no pinned deployment can name either.
    #[test]
    fn dev_only_placements_have_no_spelling() {
        let prefix = Env::with_prefix("ENGINE_").unwrap();
        for name in [
            "ENGINE_STAGED_EXPERTS",
            "ENGINE_EXPERTS_ON_HOST",
            "ENGINE_ENGRAM_ON_HOST",
            "ENGINE_ENGRAM_HOST_BYTES",
        ] {
            assert!(check_env_names(&prefix, [name]).is_err(), "{name}");
        }
        for name in env::MEASURED {
            assert!(
                !name.contains("EXPERT") && !name.contains("ENGRAM") && !name.contains("STAGE"),
                "{name}"
            );
        }
    }

    #[test]
    fn each_executor_runs_on_its_own_image() {
        use Executor::{Cpu, Cuda};
        let pin = "ab".repeat(32);
        let check =
            |executor, raw: &str| check_cvm_image(executor, &parse_cvm_version(raw).unwrap());
        for raw in [
            "0.15.3-rc.1+gpu".to_string(),
            format!("0.15.3-rc.1+gpu@sha256:{pin}"),
            "0.16.0+gpu".to_string(),
        ] {
            assert!(check(Cuda, &raw).is_ok(), "{raw}");
            assert!(check(Cpu, &raw).unwrap_err().contains("cpu"), "{raw}");
        }
        for raw in [
            "0.15.3-rc.1".to_string(),
            format!("0.15.3-rc.1@sha256:{pin}"),
        ] {
            assert!(check(Cpu, &raw).is_ok(), "{raw}");
            assert!(check(Cuda, &raw).unwrap_err().contains("+gpu"), "{raw}");
        }
        // Only the exact tag names the GPU image.
        for raw in [
            "0.15.3-rc.1+GPU",
            "0.15.3-rc.1+gpu2",
            "0.15.3-rc.1+gpu+gpu",
            "0.15.3-rc.1+",
            "0.15.3-rc.1-gpu",
        ] {
            assert!(check(Cuda, raw).is_err(), "{raw}");
        }
        for raw in ["0.15.3-rc.1+GPU", "0.15.3-rc.1+", "0.15.3+cpu"] {
            assert!(check(Cpu, raw).is_err(), "{raw}");
        }
    }

    #[test]
    fn resources_fit_the_vm_and_gpus() {
        let sizing = Sizing {
            kv_block_size: 16,
            max_model_len: 131_072,
            max_seqs: 64,
            max_batched_tokens: 8192,
            max_prefill_chunk: 4096,
            draft_tokens: 0,
            max_requests: 8,
        };
        let cache = CacheConfig {
            enabled: true,
            idle_ttl_secs: 900,
            max_age_secs: 3600,
        };
        let kv = cuda(64 << 30);
        assert!(
            check_fits(
                core::slice::from_ref(FLASH),
                &measured(&sizing, &cache, &kv, 0),
                &vm(65_536, 8, SupportedGpu::B300),
                FIXTURE_PACK
            )
            .is_ok()
        );
        // A preparation slot is 1,082,130,432 bytes at the caps: a 32 MiB body
        // read with both parses (the body and 3 × 32 MiB of text, 512 bytes for
        // each of 2^18 values) and prepared from its tree (32 MiB of text, 160
        // bytes a value) with preparation scratch (22 × 32 MiB).
        assert_eq!(preparation_slot_bytes(), 1_082_130_432);
        // A live request keeps 148,897,792 bytes (142 MiB) to its last token:
        // 131,072 positions of ids (48), 65,536 tokens of output (992), what it
        // keeps of a 32 MiB body (2 a byte, 32 for each of 2^18 values) and 2 MiB.
        assert_eq!(live_request_bytes(FLASH, &sizing), 148_897_792);
        let live = live_request_bytes(FLASH, &sizing);
        let one = Sizing {
            max_requests: 1,
            ..sizing
        };
        let tables = 64 * 8192 * 8;
        assert_eq!(
            host_memory_bytes(FLASH, &one) - tables - PROCESS_HEADROOM_BYTES,
            1_082_130_432 + live
        );
        // Drafting adds the drafter group's block tables to the host mirror
        // (and to the device's): a third 64 × 8,192 × 4 bytes.
        for k in 1..=3 {
            let drafting = Sizing {
                draft_tokens: k,
                ..one
            };
            assert_eq!(kv_groups(k), 3);
            assert_eq!(
                host_memory_bytes(FLASH, &drafting) - host_memory_bytes(FLASH, &one),
                64 * 8192 * 4
            );
        }
        assert_eq!(kv_groups(0), 2);
        let near = |n| Sizing {
            max_requests: n,
            ..sizing
        };
        // Requests past the eight preparation slots add only what a live
        // request keeps.
        assert_eq!(preparation_slots(&near(5)), 5);
        assert_eq!(preparation_slots(&near(374)), u64::from(PREPARATION_SLOTS));
        assert_eq!(
            host_memory_bytes(FLASH, &near(374)) - host_memory_bytes(FLASH, &near(8)),
            366 * live
        );
        // Three requests, the headroom and the tables fit 8 GiB; four do not.
        assert!(
            check_fits(
                core::slice::from_ref(FLASH),
                &measured(&near(3), &cache, &kv, 0),
                &vm(8192, 8, SupportedGpu::B300),
                FIXTURE_PACK
            )
            .is_ok()
        );
        assert!(
            check_fits(
                core::slice::from_ref(FLASH),
                &measured(&near(4), &cache, &kv, 0),
                &vm(8192, 8, SupportedGpu::B300),
                FIXTURE_PACK
            )
            .is_err()
        );
        // Near the limit: eight preparation slots and 374 live requests fit 64
        // GiB; 375 do not.
        assert!(
            check_fits(
                core::slice::from_ref(FLASH),
                &measured(&near(374), &cache, &kv, 0),
                &vm(65_536, 8, SupportedGpu::B300),
                FIXTURE_PACK
            )
            .is_ok()
        );
        assert!(
            check_fits(
                core::slice::from_ref(FLASH),
                &measured(&near(375), &cache, &kv, 0),
                &vm(65_536, 8, SupportedGpu::B300),
                FIXTURE_PACK
            )
            .is_err()
        );
        // The cuda executor needs a GPU.
        assert!(
            check_fits(
                core::slice::from_ref(FLASH),
                &measured(&sizing, &cache, &kv, 0),
                &vm(65_536, 0, SupportedGpu::B300),
                FIXTURE_PACK
            )
            .is_err()
        );
        // Block size 1 at the longest model length: 2^20 entries per slot.
        let tables = Sizing {
            kv_block_size: 1,
            max_model_len: caps::MAX_MODEL_LEN,
            max_seqs: caps::MAX_SEQS,
            ..sizing
        };
        assert!(
            check_fits(
                core::slice::from_ref(FLASH),
                &measured(&tables, &cache, &kv, 0),
                &vm(16_384, 8, SupportedGpu::B300),
                FIXTURE_PACK
            )
            .is_err()
        );
        // The cpu executor's KV is host memory: 2^20 blocks of 16 positions
        // are 3.4 TiB.
        let cpu = |kv_blocks| ExecutorSettings::Cpu { kv_blocks };
        assert!(
            check_fits(
                core::slice::from_ref(FLASH),
                &measured(&sizing, &cache, &cpu(1024), 0),
                &vm(65_536, 0, SupportedGpu::B300),
                FIXTURE_PACK
            )
            .is_ok()
        );
        assert!(
            check_fits(
                core::slice::from_ref(FLASH),
                &measured(&sizing, &cache, &cpu(1 << 20), 0),
                &vm(65_536, 0, SupportedGpu::B300),
                FIXTURE_PACK
            )
            .is_err()
        );
    }

    /// The cpu executor's host memory: K, V and taps in f32, and a recurrent
    /// model's state pool and seats, each with and without drafting.
    #[test]
    fn the_cpu_executors_pools_are_counted_as_it_keeps_them() {
        let sizing = Sizing {
            kv_block_size: 16,
            max_model_len: 16_384,
            max_seqs: 4,
            max_batched_tokens: 512,
            max_prefill_chunk: 512,
            draft_tokens: 0,
            max_requests: 8,
        };
        let drafting = Sizing {
            draft_tokens: 3,
            ..sizing
        };
        let off = CacheConfig {
            enabled: false,
            ..DS_CACHE
        };
        let kv = |a: Architecture, s: &Sizing, c: &CacheConfig| {
            cpu_kv_bytes(&a.devices()[0], s, c, 4097)
        };
        // MiMo: 222,720 BF16 bytes a position, and for each draft depth 5,120
        // more and a tap of 4,096 f32 a block.
        let mimo = Architecture::MimoV26Flash;
        assert_eq!(kv(mimo, &sizing, &off), 4097 * 16 * 2 * 222_720);
        assert_eq!(
            kv(mimo, &drafting, &off),
            4097 * (16 * 2 * (222_720 + 3 * 5_120) + 3 * 16_384)
        );
        // Qwen3.5-2B: 12,288 BF16 bytes a position, 9 state buffers (21 with
        // the cache), and 4 seats; drafting, 2,048 bytes a position more and a
        // tap of 2,048 f32.
        let qwen = Architecture::Qwen35Dense2B;
        let dims = &crate::architecture::QWEN35_2B_DIMS;
        let image = dims.state_image_bytes();
        let seats = |s: &Sizing| 4 * recurrent_seat_bytes(dims, s);
        assert_eq!(
            kv(qwen, &sizing, &off),
            4097 * 16 * 2 * 12_288 + 9 * image + seats(&sizing)
        );
        assert_eq!(
            kv(qwen, &drafting, &DS_CACHE),
            4097 * (16 * 2 * (12_288 + 2_048) + 2_048 * 4) + 21 * image + seats(&drafting)
        );
        // Qwen4: 21 state buffers (a base a seat, a margin of 16, the zero).
        let qwen4 = Architecture::Qwen4Moe35BA3B;
        let dims = &crate::architecture::QWEN4_35B_A3B_DIMS;
        assert_eq!(
            kv(qwen4, &sizing, &off),
            4097 * 16 * 2 * dims.row_kv_bytes_per_position()
                + 21 * dims.state_image_bytes()
                + 4 * sparse_moe_seat_bytes(dims, &sizing)
        );
    }

    /// A one-device model without a weights bound is bounded by its pack; a
    /// model split across devices states one for each.
    #[test]
    fn a_split_model_states_its_weights() {
        let sizing = Sizing {
            max_model_len: 1 << 17,
            ..ds_sizing()
        };
        let devices = [*FLASH, *FLASH];
        let fits = |devices: &[Shape], budgets: &[u64]| {
            check_fits(
                devices,
                &measured(&sizing, &DS_CACHE, &cuda_on(budgets), 0),
                &vm(196_608, 2, SupportedGpu::B300),
                FLASH_PACK,
            )
        };
        let budget = 64 << 30;
        assert_eq!(fits(&devices[..1], &[budget]), Ok(()));
        let err = fits(&devices, &[budget, budget]).unwrap_err();
        assert!(err.contains("device 0 states no weights bound"), "{err}");
    }

    #[test]
    fn kv_device_bytes_hold_the_pools_at_their_smallest() {
        let sizing = Sizing {
            kv_block_size: 16,
            max_model_len: 131_072,
            max_seqs: 64,
            max_batched_tokens: 8192,
            max_prefill_chunk: 4096,
            draft_tokens: 0,
            max_requests: 8,
        };
        let cache = |enabled| CacheConfig {
            enabled,
            idle_ttl_secs: 900,
            max_age_secs: 3600,
        };
        // Sliding: R = ⌈127/16⌉ + 1 = 9; 1 + 64 × (4 × 9 + 1) + 512 = 2,881
        // blocks, one pad more, × 16 × 199,680. Global: 8,192 + 1 blocks,
        // one pad more, × 16 × 23,040.
        assert_eq!(
            cuda_kv_min_bytes(FLASH, &sizing, &cache(true)),
            12_228_280_320
        );
        // Without the cache, no retained windows: 1 + 64 × 10 + 512 = 1,153.
        assert_eq!(
            cuda_kv_min_bytes(FLASH, &sizing, &cache(false)),
            6_707_527_680
        );
        // Drafting k tokens adds a drafter pool of the sliding pool's
        // blocks, each 16 positions × k × 5,120 bytes and a tap of k × 16 KiB.
        for k in 1..=3u64 {
            let drafting = Sizing {
                draft_tokens: u32::try_from(k).unwrap(),
                ..sizing
            };
            assert_eq!(
                cuda_kv_min_bytes(FLASH, &drafting, &cache(true)),
                12_228_280_320 + 2_882 * (16 * k * 5_120 + k * 16_384)
            );
        }
        let min = cuda_kv_min_bytes(FLASH, &sizing, &cache(true));
        let fits = |bytes| {
            check_fits(
                core::slice::from_ref(FLASH),
                &measured(&sizing, &cache(true), &cuda(bytes), 0),
                &vm(65_536, 1, SupportedGpu::B300),
                FIXTURE_PACK,
            )
        };
        assert!(fits(min).is_ok());
        assert!(fits(min - 1).is_err());
    }

    /// The shape every check below is held to.
    const FLASH: &Shape = &crate::architecture::MIMO_V26_FLASH;

    /// The weights pack in the gateway's fixture: 17,419,419,648 bytes.
    const FIXTURE_PACK: u64 = 17_419_419_648;

    /// MiMo-V2.6-Flash's checkpoint, about 177.7 GB.
    const FLASH_PACK: u64 = 177_700_003_840;

    #[test]
    fn the_device_holds_kv_weights_and_the_executors_reserve() {
        let sizing = Sizing {
            kv_block_size: 16,
            max_model_len: 131_072,
            max_seqs: 64,
            max_batched_tokens: 8192,
            max_prefill_chunk: 4096,
            draft_tokens: 0,
            max_requests: 8,
        };
        let cache = CacheConfig {
            enabled: true,
            idle_ttl_secs: 900,
            max_age_secs: 3600,
        };
        // 4 GiB fixed; 8,192 step tokens × 1.25 MiB; the 1.5 GiB expert
        // floor; 64 seats × one sampler row of 1.25 MiB; 64 × 8,192 table
        // entries × 2 groups × 4 bytes; split attention's 64 tokens × 128
        // chunks of partial rows of 16,640 bytes; 131,072 positions × 768
        // bytes of RoPE tables.
        let reserve = cuda_device_reserve_bytes(FLASH, &sizing);
        assert_eq!(split_partial_rows(&sizing), 64 * 128);
        assert_eq!(
            crate::architecture::MIMO_V26_FLASH_DIMS.split_partial_row_bytes,
            16_640
        );
        assert_eq!(
            reserve,
            (4 << 30)
                + 8192 * (5 << 18)
                + 65_536 * (24 << 10)
                + 64 * (5 << 18)
                + 64 * 8192 * 8
                + 64 * 128 * 16_640
                + 131_072 * 768
        );
        assert_eq!(reserve, 16_968_056_832);
        // A sampler row holds an f64 distribution over every id of the head.
        const {
            assert!(
                crate::architecture::MIMO_V26_FLASH_DIMS.sampler_row_device_bytes >= 152_576 * 8
            )
        };
        // Drafting three tokens: per seat 7 sampler rows, 39 rows of 16 KiB
        // (12 of drafter state, 3 + 24 level rows), 32 KiB of step tables,
        // four global page lists of 8,192 entries and 48 bytes of work items
        // per chunk; a third group's block tables; and the partial rows of
        // 64 rows of four tokens.
        let drafting = Sizing {
            draft_tokens: 3,
            ..sizing
        };
        assert_eq!(sampler_rows(3), 7);
        assert_eq!(drafter_seat_rows(3), 39);
        assert_eq!(split_partial_rows(&drafting), 256 * 128);
        assert_eq!(
            cuda_device_reserve_bytes(FLASH, &drafting),
            (4 << 30)
                + 8192 * (5 << 18)
                + 65_536 * (24 << 10)
                + 64 * (7 * (5 << 18) + 39 * (16 << 10) + (32 << 10) + 8192 * 16 + 128 * 48)
                + 64 * 8192 * 12
                + 256 * 128 * 16_640
                + 131_072 * 768
        );
        for k in 1..=3 {
            assert!(
                cuda_device_reserve_bytes(
                    FLASH,
                    &Sizing {
                        draft_tokens: k,
                        ..sizing
                    }
                ) > reserve
            );
        }
        // Pinned deployments draft three tokens: with the drafter pool in the
        // KV budget and the larger reserve, 64 GiB of KV still fits beside
        // Flash's checkpoint, and the device is still the bound.
        let drafting_reserve = cuda_device_reserve_bytes(FLASH, &drafting);
        assert!(cuda_kv_min_bytes(FLASH, &drafting, &cache) < 64 << 30);
        let fits_drafting = |kv: u64| {
            check_fits(
                core::slice::from_ref(FLASH),
                &measured(&drafting, &cache, &cuda(kv), 0),
                &vm(65_536, 8, SupportedGpu::B300),
                FLASH_PACK,
            )
        };
        assert!(fits_drafting(64 << 30).is_ok());
        let room = SUPPORTED_GPU_MEMORY_BYTES - FLASH_PACK - drafting_reserve;
        assert!(fits_drafting(room).is_ok());
        assert!(fits_drafting(room + 1).is_err());
        let fits = |kv: u64, weights: u64, gpus: u64| {
            check_fits(
                core::slice::from_ref(FLASH),
                &measured(&sizing, &cache, &cuda(kv), 0),
                &vm(65_536, gpus, SupportedGpu::B300),
                weights,
            )
        };
        // A realistic Flash deployment: 64 GiB of KV beside the checkpoint.
        assert!(fits(64 << 30, FLASH_PACK, 1).is_ok());
        assert!(fits(64 << 30, FLASH_PACK, 8).is_ok());
        // Exactly the device, and one byte past it.
        let room = SUPPORTED_GPU_MEMORY_BYTES - FLASH_PACK - reserve;
        assert!(fits(room, FLASH_PACK, 1).is_ok());
        let err = fits(room + 1, FLASH_PACK, 1).unwrap_err();
        assert!(err.contains(SUPPORTED_GPU), "{err}");
        // The device is what the driver reports, not the HBM it is sold
        // with: a budget that would fill 288 GiB does not fit.
        assert!(fits((288 << 30) - FLASH_PACK - reserve, FLASH_PACK, 1).is_err());
        // A budget that fits only without the weights.
        let without_weights = SUPPORTED_GPU_MEMORY_BYTES - reserve;
        assert!(fits(without_weights, 0, 1).is_ok());
        assert!(fits(without_weights, FIXTURE_PACK, 1).is_err());
        // 288 GiB is more than the device holds, whatever else; and eight
        // GPUs do not widen one node's device.
        assert!(fits(288 << 30, 0, 8).is_err());
        // The node refuses a budget not less than its device's memory; this
        // rule refuses one less than that too, as the reserve is never zero.
        assert!(fits(SUPPORTED_GPU_MEMORY_BYTES, 0, 8).is_err());
        assert!(fits(SUPPORTED_GPU_MEMORY_BYTES - 1, 0, 8).is_err());
    }

    #[test]
    fn an_artifact_ref_gives_its_data_size() {
        let root = "d".repeat(64);
        let uuid = "3892cd2f-a06e-5aee-8276-93140b9f06ec";
        assert_eq!(
            artifact_data_bytes(&format!("{root}_17419419648_{uuid}")),
            Some(17_419_419_648)
        );
        assert_eq!(artifact_data_bytes(&format!("{root}_+5_{uuid}")), None);
        assert_eq!(artifact_data_bytes(&format!("{root}_5_{uuid}x")), None);
    }

    #[test]
    fn kernels_come_from_the_image() {
        assert!(check_kernels_dir("/opt/eidola/kernels").is_ok());
        assert!(check_kernels_dir("/tinfoilx/kernels").is_ok());
        for bad in [
            "/tinfoil",
            "/tinfoil/models/weights/kernels",
            "/tinfoil/kernels",
            "/",
            "",
            "kernels",
            "/opt/../tinfoil/kernels",
            "/opt//kernels",
            "/opt/./kernels",
            "/opt/kernels/",
        ] {
            assert!(check_kernels_dir(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn an_artifact_ref_is_modelwraps() {
        let root = "d".repeat(64);
        let uuid = "3892cd2f-a06e-5aee-8276-93140b9f06ec";
        assert!(is_artifact_ref(&format!("{root}_17419419648_{uuid}")));
        assert!(is_artifact_ref(&format!("{root}_0_{uuid}")));
        for bad in [
            root.clone(),
            format!("{root}_garbage"),
            format!("{root}_x_{uuid}"),
            format!("{root}__{uuid}"),
            format!("{root}_99999999999999999999_{uuid}"),
            format!("{root}_1_{}", uuid.to_uppercase()),
            format!("{root}_1_{uuid}_extra"),
            format!("{}_1_{uuid}", "D".repeat(64)),
            format!("{root}_1_3892cd2fa06e5aee827693140b9f06ec"),
        ] {
            assert!(!is_artifact_ref(&bad), "{bad}");
        }
    }

    #[test]
    fn path_components_are_safe() {
        for good in ["mimo-v2", "tdx-8x.h200", "0a_b"] {
            assert!(is_safe_component(good), "{good}");
        }
        for bad in [
            "",
            "Upper",
            "has space",
            ".hidden",
            "-dash",
            "a/b",
            "..",
            "é",
        ] {
            assert!(!is_safe_component(bad), "{bad:?}");
        }
    }

    #[test]
    fn container_gpu_access_follows_the_executor() {
        use Executor::{Cpu, Cuda};
        assert!(check_container_gpu_access(Cuda, Some("nvidia"), Some("all")).is_ok());
        assert!(check_container_gpu_access(Cpu, None, None).is_ok());
        for (executor, runtime, gpus) in [
            (Cuda, None, None),
            (Cuda, Some("nvidia"), None),
            (Cuda, Some("nvidia"), Some("1")),
            (Cuda, Some("nvidia"), Some("0,1")),
            (Cuda, Some("runc"), Some("all")),
            (Cpu, Some("nvidia"), None),
            (Cpu, None, Some("all")),
        ] {
            assert!(check_container_gpu_access(executor, runtime, gpus).is_err());
        }
    }

    #[test]
    fn the_env_names_are_exactly_the_measured_ones() {
        let prefix = Env::with_prefix("ENGINE_").unwrap();
        let names: Vec<String> = env::MEASURED.iter().map(|n| prefix.name(n)).collect();
        let named = || names.iter().map(String::as_str);
        assert!(check_env_names(&prefix, named()).is_ok());
        assert!(check_env_names(&prefix, named().chain([crate::env::PREFIX_VAR])).is_ok());
        for extra in [
            "TOKIO_WORKER_THREADS",
            "RUST_MIN_STACK",
            "CUDA_VISIBLE_DEVICES",
            "LD_PRELOAD",
            "GATEWAY_TOKEN",
            "ENGINE_GATEWAY_TOKEN",
            "ENGINE_RUST_LOG",
            "ENGINE_EIDOLA_ENV_PREFIX",
            // A measured name without the prefix.
            "MODEL_ID",
            "OTHER_MODEL_ID",
        ] {
            assert!(
                check_env_names(&prefix, ["ENGINE_MODEL_ID", extra]).is_err(),
                "{extra}"
            );
        }
    }

    /// A deployment declares its prefix: set, not empty, and of the accepted
    /// form.
    #[test]
    fn a_deployment_declares_its_prefix() {
        let env_of = |value: Option<&'static str>| {
            move |name: &str| {
                value
                    .filter(|_| name == crate::env::PREFIX_VAR)
                    .map(String::from)
            }
        };
        assert_eq!(
            deployment_env(&env_of(Some("ENGINE_"))).unwrap().prefix(),
            "ENGINE_"
        );
        assert_eq!(
            deployment_env(&env_of(Some("ENGINE_B300_")))
                .unwrap()
                .prefix(),
            "ENGINE_B300_"
        );
        for missing in [None, Some("")] {
            let err = deployment_env(&env_of(missing)).unwrap_err();
            assert!(err.contains("must set EIDOLA_ENV_PREFIX"), "{err}");
        }
        for bad in ["ENGINE", "engine_", "_ENGINE_", "ENGINE-"] {
            let err = deployment_env(&env_of(Some(bad))).unwrap_err();
            assert!(err.contains("EIDOLA_ENV_PREFIX must be"), "{bad}: {err}");
        }
    }

    #[test]
    fn the_gateway_token_shape() {
        assert!(is_gateway_token("dev-gateway-token"));
        assert!(is_gateway_token(&"a".repeat(GATEWAY_TOKEN_MAX_LEN)));
        for bad in [
            "short".to_string(),
            "has a space in it".to_string(),
            "line\nbreak-token-xx".to_string(),
            "non-ascii-tøken-xx".to_string(),
            "a".repeat(GATEWAY_TOKEN_MAX_LEN + 1),
        ] {
            assert!(!is_gateway_token(&bad), "{bad:?}");
        }
    }

    #[test]
    fn the_secrets_are_the_gateway_token_and_the_telemetry_endpoint() {
        let prefix = Env::with_prefix("ENGINE_").unwrap();
        let all = [
            "ENGINE_GATEWAY_TOKEN",
            "ENGINE_OTEL_EXPORTER_OTLP_ENDPOINT",
            "ENGINE_OTEL_EXPORTER_OTLP_HEADERS",
        ];
        assert!(check_secrets(&prefix, all).is_ok());
        assert!(check_secrets(&prefix, []).is_err());
        assert!(check_secrets(&prefix, ["ENGINE_GATEWAY_TOKEN"]).is_err());
        assert!(check_secrets(&prefix, all.map(|s| &s["ENGINE_".len()..])).is_err());
        assert!(check_secrets(&prefix, all.iter().copied().chain(["ENGINE_RUST_LOG"])).is_err());
        assert!(check_secrets(&prefix, all.iter().copied().chain([all[0]])).is_err());
        let err = check_secrets(&prefix, []).unwrap_err();
        assert!(err.contains(&format!("{all:?}")), "{err}");
    }

    #[test]
    fn shim_paths_match_as_the_shim_matches() {
        assert!(shim_path_matches(
            "/v1/chat/completions",
            "/v1/chat/completions"
        ));
        assert!(!shim_path_matches(
            "/v1/chat/completions",
            "/v1/chat/completions/x"
        ));
        assert!(shim_path_matches("/*", "/healthz"));
        assert!(shim_path_matches("/v1/*", "/v1/engine/info"));
        assert!(!shim_path_matches("/v1/*", "/v1"));
        assert!(shim_path_matches("/v1*", "/v1"));
        assert!(shim_path_matches("/v1*", "/v1/x"));
        assert!(!shim_path_matches("/v1*", "/v10"));

        assert!(check_shim_paths(&["/*"]).is_ok());
        assert!(check_shim_paths(&["/v1/*", "/healthz", "/health/*"]).is_ok());
        for route in NODE_ROUTES {
            let partial: Vec<_> = NODE_ROUTES.iter().copied().filter(|r| r != route).collect();
            assert_eq!(
                check_shim_paths(&partial).unwrap_err(),
                format!("shim.paths must expose {route}")
            );
        }
        assert!(check_shim_paths(NODE_ROUTES).is_ok());
        assert!(check_shim_paths(&[]).is_err());
        assert!(check_shim_paths(&["/v1/chat/completions"]).is_err());
        assert!(check_shim_paths(&["/*", "/admin"]).is_err());
        assert!(check_shim_paths(&["v1/*", "/healthz", "/health/*"]).is_err());
    }

    #[test]
    fn the_weights_are_the_granted_pinned_pack() {
        let mpk = format!(
            "{}_17419419648_3892cd2f-a06e-5aee-8276-93140b9f06ec",
            "d".repeat(64)
        );
        let pack = ModelPack {
            name: "weights",
            repo: Some("o/m@4444"),
            mpk: Some(&mpk),
        };
        let ok = |packs: &[ModelPack<'_>], granted: &[&str], dir: &str| {
            check_weights_pack(packs, granted, dir, "o/m", "4444")
        };
        assert!(ok(&[pack], &["weights"], "/tinfoil/models/weights").is_ok());
        assert!(ok(&[pack], &["weights"], "/tinfoil/models/weights/original").is_ok());
        assert!(ok(&[], &[], "/tinfoil/models/weights").is_err());
        assert!(ok(&[pack, pack], &["weights"], "/tinfoil/models/weights").is_err());
        assert!(ok(&[pack], &[], "/tinfoil/models/weights").is_err());
        assert!(ok(&[pack], &["other"], "/tinfoil/models/weights").is_err());
        for dir in [
            "/weights",
            "/tinfoil/models/weightsx",
            "/tinfoil/models/weights/../x",
            "/tinfoil/models/weights//x",
        ] {
            assert!(ok(&[pack], &["weights"], dir).is_err(), "{dir}");
        }
        let other_repo = ModelPack {
            repo: Some("o/m@5555"),
            ..pack
        };
        assert!(ok(&[other_repo], &["weights"], "/tinfoil/models/weights").is_err());
        let unpinned = ModelPack { mpk: None, ..pack };
        assert!(ok(&[unpinned], &["weights"], "/tinfoil/models/weights").is_err());
    }

    #[test]
    fn the_prefix_cache_switch_is_exact() {
        assert_eq!(parse_prefix_cache("true"), Some(true));
        assert_eq!(parse_prefix_cache("false"), Some(false));
        for bad in ["True", "1", "yes", ""] {
            assert_eq!(parse_prefix_cache(bad), None);
        }
    }

    #[test]
    fn cvm_version_is_bare_with_at_most_one_inline_pin() {
        let pin = "ab".repeat(32);
        assert_eq!(
            parse_cvm_version("0.15.0"),
            Ok(CvmVersion {
                version: "0.15.0",
                manifest_sha256: None
            })
        );
        assert_eq!(
            parse_cvm_version(&format!("0.15.0@sha256:{pin}"))
                .unwrap()
                .manifest_sha256,
            Some(pin.as_str())
        );
        for (bad, error) in [
            ("".to_string(), CvmVersionError::NotBare),
            ("v0.15.0".to_string(), CvmVersionError::NotBare),
            (format!("@sha256:{pin}"), CvmVersionError::NotBare),
            (
                "0.15.0@sha256:AB".to_string(),
                CvmVersionError::MalformedPin,
            ),
            (
                format!("0.15.0@sha256:{}", pin.to_uppercase()),
                CvmVersionError::MalformedPin,
            ),
            (
                format!("0.15.0@sha512:{pin}"),
                CvmVersionError::MalformedPin,
            ),
            (
                format!("0.15.0@sha256:{pin}@sha256:{pin}"),
                CvmVersionError::MalformedPin,
            ),
            (
                format!("0.15.0@sha256:{pin}x"),
                CvmVersionError::MalformedPin,
            ),
        ] {
            assert_eq!(parse_cvm_version(&bad), Err(error), "{bad:?}");
        }
    }

    fn cuda_env() -> std::collections::BTreeMap<&'static str, String> {
        [
            (env::MODEL_ID, "m"),
            (env::WEIGHTS_DIR, "/tinfoil/models/weights"),
            (env::WEIGHTS_SHA256, &"ab".repeat(32)),
            (env::WEIGHTS_STORAGE, "verified-readonly"),
            (env::EXECUTOR, "cuda"),
            (env::BIND_ADDR, "0.0.0.0:8080"),
            (env::KV_BLOCK_SIZE, "16"),
            (env::KV_DEVICE_BYTES, "68719476736"),
            (env::KERNELS_DIR, "/opt/eidola/kernels"),
            (env::CUDA_GRAPHS, "on"),
            (env::GPU_CC, "required"),
            (env::MAX_MODEL_LEN, "131072"),
            (env::MAX_SEQS, "64"),
            (env::MAX_BATCHED_TOKENS, "8192"),
            (env::MAX_PREFILL_CHUNK, "4096"),
            (env::DRAFT_TOKENS, "3"),
            (env::MAX_REQUESTS, "8"),
            (env::PREFIX_CACHE, "true"),
            (env::CACHE_IDLE_TTL_SECS, "900"),
            (env::CACHE_MAX_AGE_SECS, "3600"),
            (env::KV_HOST_BYTES, "34359738368"),
        ]
        .into_iter()
        .map(|(k, v)| (k, v.to_string()))
        .collect()
    }

    /// With the prefix cache on, the block size divides the declared-prefix
    /// quantum (every divisor of 256 is accepted, nothing else); with it off,
    /// any block size within its cap is.
    #[test]
    fn a_cached_block_size_divides_the_declared_prefix_quantum() {
        let base = cuda_env();
        for block in 1..=caps::KV_BLOCK_SIZE {
            let mut map = base.clone();
            map.insert(env::KV_BLOCK_SIZE, block.to_string());
            let parsed = parse_map(&map);
            if 256 % block == 0 {
                assert!(parsed.is_ok(), "{block}: {parsed:?}");
            } else {
                assert!(
                    parsed.as_ref().unwrap_err().contains(env::KV_BLOCK_SIZE),
                    "{block}: {parsed:?}"
                );
            }
        }
        let mut map = base.clone();
        map.insert(env::PREFIX_CACHE, "false".into());
        map.insert(env::KV_HOST_BYTES, "0".into());
        map.insert(env::KV_BLOCK_SIZE, "24".into());
        assert!(parse_map(&map).is_ok());
    }

    /// The host tier's size is required, a number of bytes up to its cap,
    /// bound into the measured configuration as given, refused with the
    /// prefix cache off unless 0, and charged to the VM's memory.
    #[test]
    fn the_host_tier_size_is_measured_and_charged_to_the_vm() {
        let base = cuda_env();
        assert_eq!(parse_map(&base).unwrap().kv_host_bytes, 32 << 30);
        let mut map = base.clone();
        map.remove(env::KV_HOST_BYTES);
        assert!(parse_map(&map).unwrap_err().contains(env::KV_HOST_BYTES));
        for bad in ["", "-1", "1.5", "32GiB", " 1", "0x10"] {
            let mut map = base.clone();
            map.insert(env::KV_HOST_BYTES, bad.into());
            assert!(
                parse_map(&map).unwrap_err().contains(env::KV_HOST_BYTES),
                "{bad:?}"
            );
        }
        let mut map = base.clone();
        map.insert(env::KV_HOST_BYTES, caps::KV_HOST_BYTES.to_string());
        assert_eq!(parse_map(&map).unwrap().kv_host_bytes, caps::KV_HOST_BYTES);
        map.insert(env::KV_HOST_BYTES, (caps::KV_HOST_BYTES + 1).to_string());
        assert!(parse_map(&map).unwrap_err().contains(env::KV_HOST_BYTES));
        // Without the prefix cache only 0 parses.
        let mut map = base.clone();
        map.insert(env::PREFIX_CACHE, "false".into());
        let err = parse_map(&map).unwrap_err();
        assert!(
            err.contains(env::KV_HOST_BYTES) && err.contains(env::PREFIX_CACHE),
            "{err}"
        );
        map.insert(env::KV_HOST_BYTES, "0".into());
        assert_eq!(parse_map(&map).unwrap().kv_host_bytes, 0);
        assert!(env::MEASURED.contains(&env::KV_HOST_BYTES));

        // The VM must hold the tier besides everything else: exactly.
        let m = parse_map(&base).unwrap();
        let rest = host_memory_bytes(FLASH, &m.sizing);
        let mib = |bytes: u64| bytes.div_ceil(1 << 20);
        let fits = |host: u64, memory: u64| {
            check_fits(
                core::slice::from_ref(FLASH),
                &measured(&m.sizing, &m.cache, &m.executor, host),
                &vm(memory, 8, SupportedGpu::B300),
                FIXTURE_PACK,
            )
        };
        let room = 65_536u64 << 20;
        assert!(fits(room - rest, mib(room)).is_ok());
        let err = fits(room - rest + 1, mib(room)).unwrap_err();
        assert!(err.contains(env::KV_HOST_BYTES), "{err}");

        // A tier is none (0) or holds two blocks of every pool: the node
        // refuses to boot with less.
        let least = cuda_kv_host_min_bytes(
            FLASH,
            &m.sizing,
            &m.cache,
            m.executor.kv_device_budgets()[0],
        );
        assert!(least > 1 && least < 32 << 30, "{least}");
        assert!(fits(0, mib(room)).is_ok());
        assert!(fits(least, mib(room)).is_ok());
        for short in [1, least - 1] {
            let err = fits(short, mib(room)).unwrap_err();
            assert!(
                err.contains(env::KV_HOST_BYTES) && err.contains("two host blocks"),
                "{err}"
            );
        }
    }
    /// The settings only the cuda executor takes.
    const CUDA_SETTINGS: [&str; 4] = [
        env::KV_DEVICE_BYTES,
        env::KERNELS_DIR,
        env::CUDA_GRAPHS,
        env::GPU_CC,
    ];

    fn parse_map(
        map: &std::collections::BTreeMap<&'static str, String>,
    ) -> Result<MeasuredConfig, String> {
        parse_measured(&Env::default(), &|name| map.get(name).cloned()).map_err(|e| e.0)
    }

    /// Under a prefix every variable is read by its prefixed name, never the
    /// bare one, and an error names the variable as read.
    #[test]
    fn a_prefixed_environment_is_read_under_its_prefix() {
        let bare = cuda_env();
        let prefix = Env::with_prefix("ENGINE_").unwrap();
        let prefixed: std::collections::BTreeMap<String, String> = bare
            .iter()
            .map(|(name, value)| (prefix.name(name), value.clone()))
            .collect();
        let read = |map: &std::collections::BTreeMap<String, String>| {
            parse_measured(&prefix, &|name| map.get(name).cloned()).map_err(|e| e.0)
        };
        assert_eq!(read(&prefixed).unwrap(), parse_map(&bare).unwrap());
        let bare_only: std::collections::BTreeMap<String, String> = bare
            .iter()
            .map(|(name, value)| (name.to_string(), value.clone()))
            .collect();
        assert_eq!(read(&bare_only).unwrap_err(), "ENGINE_MODEL_ID is not set");
        let mut bad = prefixed.clone();
        bad.insert("ENGINE_MAX_SEQS".into(), "0".into());
        assert_eq!(
            read(&bad).unwrap_err(),
            "ENGINE_MAX_SEQS must be a positive integer"
        );
    }

    #[test]
    fn each_executor_takes_its_own_settings_and_refuses_the_others() {
        let cuda = cuda_env();
        assert_eq!(
            parse_map(&cuda).unwrap().executor,
            ExecutorSettings::Cuda {
                kernels_dir: "/opt/eidola/kernels".into(),
                kv_device_bytes: DeviceBudgets(vec![64 << 30]),
                graphs: CudaGraphs::On,
                gpu_cc: GpuCc::Required,
            }
        );
        // Two devices' budgets.
        let mut two = cuda.clone();
        two.insert(
            env::KV_DEVICE_BYTES,
            format!("{},{}", 64u64 << 30, 32u64 << 30),
        );
        let two = parse_map(&two).unwrap().executor;
        assert_eq!(two.kv_device_budgets(), [64 << 30, 32 << 30]);
        // Every cuda setting is required with cuda.
        for name in CUDA_SETTINGS {
            let mut map = cuda.clone();
            map.remove(name);
            assert!(parse_map(&map).unwrap_err().contains(name), "{name}");
        }
        // The cpu executor's block count is refused with cuda, not ignored.
        let mut map = cuda.clone();
        map.insert(env::KV_BLOCKS, "256".into());
        let err = parse_map(&map).unwrap_err();
        assert!(err.contains(env::KV_BLOCKS) && err.contains("cpu"), "{err}");
        // The cuda executor drafts up to the model's three MTP layers.
        for k in 1..=caps::CUDA_DRAFT_TOKENS {
            let mut map = cuda.clone();
            map.insert(env::DRAFT_TOKENS, k.to_string());
            assert_eq!(parse_map(&map).unwrap().sizing.draft_tokens, k);
        }
        let mut map = cuda.clone();
        map.insert(env::DRAFT_TOKENS, (caps::CUDA_DRAFT_TOKENS + 1).to_string());
        let err = parse_map(&map).unwrap_err();
        assert!(
            err.contains(env::DRAFT_TOKENS) && err.contains("cuda") && err.contains("at most 3"),
            "{err}"
        );

        // The cpu executor: its block count required, every cuda setting refused.
        let mut cpu = cuda.clone();
        cpu.insert(env::EXECUTOR, "cpu".into());
        for name in CUDA_SETTINGS {
            cpu.remove(name);
        }
        cpu.insert(env::KV_BLOCKS, "256".into());
        cpu.insert(env::DRAFT_TOKENS, "2".into());
        assert_eq!(
            parse_map(&cpu).unwrap().executor,
            ExecutorSettings::Cpu { kv_blocks: 256 }
        );
        for name in CUDA_SETTINGS {
            let mut map = cpu.clone();
            map.insert(name, cuda[name].clone());
            let err = parse_map(&map).unwrap_err();
            assert!(err.contains(name) && err.contains("cuda"), "{err}");
        }
        let mut map = cpu.clone();
        map.remove(env::KV_BLOCKS);
        assert!(parse_map(&map).unwrap_err().contains(env::KV_BLOCKS));
        for bad in ["1", "0", &(u64::from(caps::KV_BLOCKS) + 1).to_string()] {
            let mut map = cpu.clone();
            map.insert(env::KV_BLOCKS, bad.into());
            assert!(
                parse_map(&map).unwrap_err().contains(env::KV_BLOCKS),
                "{bad}"
            );
        }
    }

    /// A step that cannot hold every seat's decode row is refused: the
    /// scheduler would leave the rows it cannot afford out of each step.
    #[test]
    fn a_step_holds_every_seats_decode_row() {
        let mut cpu = cuda_env();
        cpu.insert(env::EXECUTOR, "cpu".into());
        for name in CUDA_SETTINGS {
            cpu.remove(name);
        }
        cpu.insert(env::KV_BLOCKS, "256".into());
        cpu.insert(env::MAX_PREFILL_CHUNK, "2".into());
        // (seats, drafts): the fewest slots are seats × (1 + drafts).
        for (seats, drafts, least) in [(1u32, 2u32, 3u32), (1, 0, 1), (64, 0, 64), (64, 2, 192)] {
            cpu.insert(env::MAX_SEQS, seats.to_string());
            cpu.insert(env::DRAFT_TOKENS, drafts.to_string());
            cpu.insert(env::MAX_BATCHED_TOKENS, least.to_string());
            let m = parse_map(&cpu).unwrap_or_else(|e| panic!("{seats} x (1 + {drafts}): {e}"));
            assert_eq!(decode_step_tokens(&m.sizing), u64::from(least));
            if least > 1 {
                cpu.insert(env::MAX_BATCHED_TOKENS, (least - 1).to_string());
                let err = parse_map(&cpu).unwrap_err();
                assert!(
                    err.contains(
                        "MAX_BATCHED_TOKENS must be at least MAX_SEQS x (1 + DRAFT_TOKENS)"
                    ),
                    "{err}"
                );
            }
        }
        // The pinned shape, and the cuda executor's widest draft.
        let mut cuda = cuda_env();
        parse_map(&cuda).expect("64 seats x 4 slots fit 8192");
        cuda.insert(env::MAX_BATCHED_TOKENS, "255".into());
        assert!(
            parse_map(&cuda)
                .unwrap_err()
                .contains(env::MAX_BATCHED_TOKENS)
        );
        cuda.insert(env::MAX_BATCHED_TOKENS, "256".into());
        parse_map(&cuda).expect("64 seats x 4 slots are 256");
    }

    #[test]
    fn the_cuda_settings_are_exact() {
        let cuda = cuda_env();
        let refused = |name: &'static str, value: &str| {
            let mut map = cuda.clone();
            map.insert(name, value.into());
            parse_map(&map).unwrap_err().contains(name)
        };
        for bad in [
            "0",
            "-1",
            "8GiB",
            " 1024",
            "18446744073709551616",
            &(caps::KV_DEVICE_BYTES + 1).to_string(),
        ] {
            assert!(refused(env::KV_DEVICE_BYTES, bad), "{bad:?}");
        }
        for bad in [
            "kernels",
            "/",
            "/opt/../kernels",
            "/opt/./kernels",
            "/opt//kernels",
            "/opt/kernels/",
        ] {
            assert!(refused(env::KERNELS_DIR, bad), "{bad:?}");
        }
        for bad in ["ON", "true", "1", "auto", "on "] {
            assert!(refused(env::CUDA_GRAPHS, bad), "{bad:?}");
        }
        for bad in [
            "Required",
            "true",
            "off",
            "not_required",
            "notrequired",
            "required ",
            "optional",
        ] {
            assert!(refused(env::GPU_CC, bad), "{bad:?}");
        }
        for (value, gpu_cc) in [
            ("required", GpuCc::Required),
            ("not-required", GpuCc::NotRequired),
        ] {
            let mut map = cuda.clone();
            map.insert(env::GPU_CC, value.into());
            assert!(matches!(
                parse_map(&map).unwrap().executor,
                ExecutorSettings::Cuda { gpu_cc: g, .. } if g == gpu_cc
            ));
            assert_eq!(gpu_cc.as_str(), value);
        }
        let mut off = cuda.clone();
        off.insert(env::CUDA_GRAPHS, "off".into());
        assert!(matches!(
            parse_map(&off).unwrap().executor,
            ExecutorSettings::Cuda {
                graphs: CudaGraphs::Off,
                ..
            }
        ));
        let mut most = cuda.clone();
        most.insert(env::KV_DEVICE_BYTES, caps::KV_DEVICE_BYTES.to_string());
        assert!(parse_map(&most).is_ok());
    }

    /// What every device of every architecture is counted at: its least device
    /// and host pools, reserve, loaded weights, host memory and CPU pools, across block sizes,
    /// context lengths, seats, draft widths and the cache switch, folded into
    /// one digest a device. A digest moves only with a deliberate change to
    /// that device's sizing.
    #[test]
    fn every_device_keeps_its_sizing() {
        let digest = |shape: &Shape| {
            let mut digest = 0xcbf2_9ce4_8422_2325u64;
            let mut fold = |v: u64| {
                for b in v.to_le_bytes() {
                    digest = (digest ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
                }
            };
            for block in [16u32, 64, 256] {
                for len in [4096u32, 262_144] {
                    for seats in [1u32, 64, 256] {
                        for draft in [0u32, 1, 3] {
                            for enabled in [false, true] {
                                let sizing = Sizing {
                                    kv_block_size: block,
                                    max_model_len: len,
                                    max_seqs: seats,
                                    max_batched_tokens: 2048,
                                    max_prefill_chunk: 256,
                                    draft_tokens: draft,
                                    max_requests: seats,
                                };
                                let cache = CacheConfig {
                                    enabled,
                                    ..DS_CACHE
                                };
                                let least = cuda_kv_min_bytes(shape, &sizing, &cache);
                                fold(least);
                                for budget in [least, least * 3 + 12_345] {
                                    fold(cuda_kv_host_min_bytes(shape, &sizing, &cache, budget));
                                }
                                fold(cuda_device_reserve_bytes(shape, &sizing));
                                fold(device_weights_bytes(shape, &sizing).unwrap_or(0));
                                fold(host_memory_bytes(shape, &sizing));
                                fold(cpu_kv_bytes(shape, &sizing, &cache, 4097));
                            }
                        }
                    }
                }
            }
            digest
        };
        let digests: Vec<(&str, usize, u64)> = Architecture::ALL
            .into_iter()
            .filter(|a| a.is_implemented())
            .flat_map(|a| {
                let devices = a.devices().iter().enumerate();
                devices.map(move |(d, shape)| (a.name(), d, digest(shape)))
            })
            .collect();
        assert_eq!(
            digests,
            [
                ("MimoV26Flash", 0, 14_252_883_489_116_761_269),
                ("DeepSeekV41Flash", 0, 28_014_894_849_381_882),
                ("DeepSeekV41Flash", 1, 18_189_816_342_129_413_187),
                ("Qwen38Dense27B", 0, 11_475_553_423_679_137_001),
                ("Qwen35Dense2B", 0, 14_232_060_059_303_803_942),
                ("Qwen35Dense08B", 0, 15_392_188_348_466_886_750),
                ("Qwen4Moe35BA3B", 0, 6_602_027_281_626_060_649),
            ]
        );
    }
}
