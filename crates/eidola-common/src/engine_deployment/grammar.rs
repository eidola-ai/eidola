//! The node's measured environment: its variables, their caps, and
//! [`parse_measured`], the one reading of them.

use super::*;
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
    /// The widths drafting steps down through as more sequences run
    /// ([`super::DraftSteps`]'s spelling), the widest of them `DRAFT_TOKENS`.
    /// Optional: unset, every step drafts `DRAFT_TOKENS`. Refused for an
    /// architecture whose width does not follow the load
    /// (`crate::architecture::Architecture::draft_follows_load`).
    pub const DRAFT_STEPS: &str = "DRAFT_STEPS";
    /// Directory holding the weights of a drafter that is a model of its own, and the
    /// weights hash it must have (64 hex digits), on the same kind of storage as the
    /// model's. Optional, set together, and only with `DRAFT_TOKENS` > 0: a drafter
    /// changes how fast a model answers and never what, so its hash is measured here and
    /// is no part of the model's. Needed by an architecture whose drafter is a pack
    /// (`crate::architecture::Architecture::drafter_is_a_pack`) and refused for any other.
    pub const DRAFTER_DIR: &str = "DRAFTER_DIR";
    pub const DRAFTER_SHA256: &str = "DRAFTER_SHA256";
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
        DRAFT_STEPS,
        DRAFTER_DIR,
        DRAFTER_SHA256,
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

/// Which executor the configuration selects. Whether a given node build can
/// run it is the node's concern (a `cuda` node build), not the grammar's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Executor {
    /// The f32 reference executor.
    Cpu,
    /// The CUDA executor.
    Cuda,
}

impl Executor {
    /// The configuration spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Executor::Cpu => "cpu",
            Executor::Cuda => "cuda",
        }
    }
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

/// Whether the CUDA executors replay captured graphs for decode steps: their kill switch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaGraphs {
    /// Every step runs eagerly; nothing is captured.
    Off,
    /// Decode graphs are captured at boot, one per rung, and every pure-decode step that
    /// fits a rung replays one.
    On,
}

impl CudaGraphs {
    /// The configuration spelling: exactly `on` or `off`; anything else is refused.
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "on" => Ok(CudaGraphs::On),
            "off" => Ok(CudaGraphs::Off),
            _ => Err("expected `on` or `off`".into()),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            CudaGraphs::On => "on",
            CudaGraphs::Off => "off",
        }
    }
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
    /// The widths drafting steps through with the load; none for `draft_tokens` always.
    pub draft_steps: Option<DraftSteps>,
    /// The drafter's weights, where it is a model of its own.
    pub drafter: Option<DrafterWeights>,
    pub cache: CacheConfig,
    /// Host memory for the prefix cache's host tier, in bytes (0: none).
    pub kv_host_bytes: u64,
}

/// The weights of a drafter that is a model of its own.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DrafterWeights {
    pub dir: String,
    /// Lowercase hex.
    pub sha256: String,
}

/// Holds a configuration to what `architecture` drafts with: a deployment that drafts
/// names a drafter's weights if and only if the drafter is a pack of its own
/// ([`Architecture::drafter_is_a_pack`]). `setting` names [`env::DRAFTER_DIR`] in errors.
pub fn check_drafter(
    setting: &str,
    architecture: Architecture,
    draft_tokens: u32,
    drafter: Option<&DrafterWeights>,
) -> Result<(), String> {
    drafter_as_needed(
        setting,
        architecture.name(),
        architecture.drafter_is_a_pack() && draft_tokens > 0,
        drafter.is_some(),
    )
}

fn drafter_as_needed(setting: &str, name: &str, needs: bool, has: bool) -> Result<(), String> {
    match (needs, has) {
        (true, false) => Err(format!(
            "{setting} is not set, but {name} drafts with a model of its own"
        )),
        (false, true) => Err(format!(
            "{setting} is set, but {name} takes no drafter's weights beside its own"
        )),
        _ => Ok(()),
    }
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

/// Query slots a step of decode rows takes when every seat has one:
/// `MAX_SEQS × (1 + DRAFT_TOKENS)`, a row's token and its drafts. The
/// grammar holds `MAX_BATCHED_TOKENS` to at least this ([`parse_measured`]).
pub fn decode_step_tokens(sizing: &Sizing) -> u64 {
    u64::from(sizing.max_seqs) * (u64::from(sizing.draft_tokens) + 1)
}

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
    let sha256 = |name: &str| -> Result<String, ConfigError> {
        let hash = get(name)?.to_ascii_lowercase();
        if hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            Ok(hash)
        } else {
            Err(ConfigError(format!(
                "{} must be 64 hexadecimal digits",
                n(name)
            )))
        }
    };
    let weights_sha256 = sha256(env::WEIGHTS_SHA256)?;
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
            let graphs = CudaGraphs::parse(&get(env::CUDA_GRAPHS)?)
                .map_err(|e| ConfigError(format!("{}: {e}", n(env::CUDA_GRAPHS))))?;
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
    // to its own architecture's width by `deployment::check_deployment`,
    // and the node to its checkpoint's when it loads).
    if kind == Executor::Cuda && sizing.draft_tokens > caps::CUDA_DRAFT_TOKENS {
        return Err(ConfigError(format!(
            "{} must be at most {} with the cuda executor (the model's MTP layers)",
            n(env::DRAFT_TOKENS),
            caps::CUDA_DRAFT_TOKENS
        )));
    }

    let draft_steps = (lookup(&n(env::DRAFT_STEPS)).filter(|v| !v.is_empty()))
        .map(|v| DraftSteps::parse(&v))
        .transpose()
        .map_err(|e| ConfigError(format!("{}: {e}", n(env::DRAFT_STEPS))))?;
    // The KV, the step and the scratch are sized from the one width.
    if let Some(steps) = &draft_steps
        && steps.widest() != sizing.draft_tokens
    {
        return Err(ConfigError(format!(
            "{} must start at the width {} names",
            n(env::DRAFT_STEPS),
            n(env::DRAFT_TOKENS)
        )));
    }

    let set = |name: &str| lookup(&n(name)).is_some_and(|v| !v.is_empty());
    let drafter = match (set(env::DRAFTER_DIR), set(env::DRAFTER_SHA256)) {
        (false, false) => None,
        _ if sizing.draft_tokens == 0 => {
            return Err(ConfigError(format!(
                "{} and {} apply only when {} is not 0",
                n(env::DRAFTER_DIR),
                n(env::DRAFTER_SHA256),
                n(env::DRAFT_TOKENS)
            )));
        }
        _ => Some(DrafterWeights {
            dir: get(env::DRAFTER_DIR)?,
            sha256: sha256(env::DRAFTER_SHA256)?,
        }),
    };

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
        draft_steps,
        drafter,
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

#[cfg(test)]
pub(super) mod tests {
    use super::*;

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
    fn the_prefix_cache_switch_is_exact() {
        assert_eq!(parse_prefix_cache("true"), Some(true));
        assert_eq!(parse_prefix_cache("false"), Some(false));
        for bad in ["True", "1", "yes", ""] {
            assert_eq!(parse_prefix_cache(bad), None);
        }
    }

    pub(in crate::engine_deployment) fn cuda_env()
    -> std::collections::BTreeMap<&'static str, String> {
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

    /// The settings only the cuda executor takes.
    const CUDA_SETTINGS: [&str; 4] = [
        env::KV_DEVICE_BYTES,
        env::KERNELS_DIR,
        env::CUDA_GRAPHS,
        env::GPU_CC,
    ];

    pub(in crate::engine_deployment) fn parse_map(
        map: &std::collections::BTreeMap<&'static str, String>,
    ) -> Result<MeasuredConfig, String> {
        parse_measured(&Env::default(), &|name| map.get(name).cloned()).map_err(|e| e.0)
    }

    /// Steps are optional, start at `DRAFT_TOKENS`, and change nothing else
    /// of a configuration.
    #[test]
    fn draft_steps_start_at_the_draft_width() {
        let mut map = cuda_env();
        let fixed = parse_map(&map).unwrap();
        assert_eq!(fixed.draft_steps, None);
        map.insert(env::DRAFT_STEPS, String::new());
        assert_eq!(parse_map(&map).unwrap(), fixed);
        map.insert(env::DRAFT_STEPS, "3:48-64,0".into());
        let stepped = parse_map(&map).unwrap();
        let steps = Some(DraftSteps::parse("3:48-64,0").unwrap());
        assert_eq!(stepped.draft_steps, steps);
        assert_eq!(
            MeasuredConfig {
                draft_steps: None,
                ..stepped
            },
            fixed
        );
        for (text, why) in [
            ("2:48-64,0", "must start at the width DRAFT_TOKENS names"),
            (
                "7:6-8,3:48-64,0",
                "must start at the width DRAFT_TOKENS names",
            ),
            ("3:64-48,0", "DRAFT_STEPS: a width must return at fewer"),
            ("3:48-64", "DRAFT_STEPS: the last width"),
        ] {
            map.insert(env::DRAFT_STEPS, text.into());
            let err = parse_map(&map).unwrap_err();
            assert!(err.contains(why), "{text}: {err}");
        }
    }

    /// A drafter's weights are a directory and a hash together, for a node that
    /// drafts, and change nothing else of a configuration.
    #[test]
    fn a_drafters_weights_are_a_directory_and_their_hash() {
        let mut map = cuda_env();
        let plain = parse_map(&map).unwrap();
        assert_eq!(plain.drafter, None);
        map.insert(env::DRAFTER_DIR, "/tinfoil/models/drafter".into());
        let err = parse_map(&map).unwrap_err();
        assert_eq!(err, "DRAFTER_SHA256 is not set");
        for bad in ["ab".repeat(31), "xy".repeat(32)] {
            map.insert(env::DRAFTER_SHA256, bad);
            let err = parse_map(&map).unwrap_err();
            assert_eq!(err, "DRAFTER_SHA256 must be 64 hexadecimal digits");
        }
        map.insert(env::DRAFTER_SHA256, "CD".repeat(32));
        let with = parse_map(&map).unwrap();
        let drafter = Some(DrafterWeights {
            dir: "/tinfoil/models/drafter".into(),
            sha256: "cd".repeat(32),
        });
        assert_eq!(with.drafter, drafter);
        assert_eq!(
            MeasuredConfig {
                drafter: None,
                ..with
            },
            plain
        );
        let mut undrafted = map.clone();
        undrafted.insert(env::DRAFT_TOKENS, "0".into());
        let err = parse_map(&undrafted).unwrap_err();
        assert!(err.contains("only when DRAFT_TOKENS is not 0"), "{err}");
        map.remove(env::DRAFTER_DIR);
        let err = parse_map(&map).unwrap_err();
        assert_eq!(err, "DRAFTER_DIR is not set");
    }

    /// A drafter's weights are named exactly where the model drafts with a model of
    /// its own, as Muse Glimmer 1.5 does.
    #[test]
    fn a_drafters_weights_are_named_exactly_where_needed() {
        let check = |needs, has| drafter_as_needed("DRAFTER_DIR", "M", needs, has);
        assert!(check(true, true).is_ok() && check(false, false).is_ok());
        assert!(check(true, false).unwrap_err().contains("is not set"));
        assert!(check(false, true).unwrap_err().contains("takes no drafter"));
        let mut map = cuda_env();
        let plain = parse_map(&map).unwrap();
        map.insert(env::DRAFTER_DIR, "/drafter".into());
        map.insert(env::DRAFTER_SHA256, "cd".repeat(32));
        let with = parse_map(&map).unwrap();
        for architecture in Architecture::ALL {
            let own = architecture == Architecture::MuseGlimmer15Dense30B;
            assert_eq!(architecture.drafter_is_a_pack(), own);
            for drafts in [0, 3] {
                let needs = own && drafts > 0;
                let taken = |drafter: Option<&DrafterWeights>| {
                    check_drafter("DRAFTER_DIR", architecture, drafts, drafter).is_ok()
                };
                assert_eq!(taken(plain.drafter.as_ref()), !needs, "{architecture}");
                assert_eq!(taken(with.drafter.as_ref()), needs, "{architecture}");
            }
        }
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
    fn the_graphs_switch_parses_exactly_on_and_off() {
        assert_eq!(CudaGraphs::parse("on"), Ok(CudaGraphs::On));
        assert_eq!(CudaGraphs::parse("off"), Ok(CudaGraphs::Off));
        for bad in ["", "ON", "Off", "true", "1", "on ", " off", "yes", "auto"] {
            assert!(CudaGraphs::parse(bad).is_err(), "{bad:?}");
        }
        for g in [CudaGraphs::On, CudaGraphs::Off] {
            assert_eq!(CudaGraphs::parse(g.as_str()), Ok(g));
        }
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
}
