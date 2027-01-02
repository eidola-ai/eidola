//! The node's configuration, read once from the environment at boot.
//!
//! Every value here would sit in the node's measured configuration, so none has a
//! default: a missing or malformed variable refuses the boot rather than letting code
//! choose a value the measurement does not show. What the node derives (the CUDA
//! executor's per-group KV block counts) it derives from measured values alone, by a
//! fixed rule, never from the device it finds. The one secret (the gateway token) is
//! delivered as an environment variable beside them and is not measured (see
//! [`crate::auth`]).
//!
//! Every variable is read under the environment's prefix (`eidola_common::env`):
//! `EIDOLA_ENV_PREFIX`, read bare, names it, and each variable is then read as
//! `{prefix}{NAME}` with no fallback to the bare name. A deployment's config sets
//! `ENGINE_`; unset, as in development, names are read as written.

use std::net::SocketAddr;
use std::path::PathBuf;

use eidola_common::engine_deployment::ExecutorSettings;
use eidola_common::env::Env;

use crate::auth::CallerTokens;

/// Environment variable names, and the measured-configuration types: the grammar lives in
/// `eidola_common::engine_deployment`, which the gateway's build also runs every pinned
/// deployment's env through, so a pin can only name a configuration this node boots with.
pub use eidola_common::engine_deployment::{
    CacheConfig, DeviceBudgets, DraftSteps, DrafterWeights, GpuCc, Sizing, WeightsStorage, env,
};

/// Which executor runs the model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecutorKind {
    /// The f32 reference executor (`eidola-engine-cpu`).
    Cpu,
    /// The CUDA executor (`eidola-engine-cuda`). Parses only in a build with the `cuda`
    /// feature.
    #[cfg(feature = "cuda")]
    Cuda,
}

/// The executor and the settings only it takes. A setting of the other executor is
/// refused rather than ignored, so the measured configuration never shows a value that
/// does nothing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExecutorConfig {
    Cpu {
        /// Physical blocks per KV group, including the null block.
        kv_blocks: u32,
    },
    #[cfg(feature = "cuda")]
    Cuda {
        /// The kernel build output (images checked against the compiled-in manifest).
        kernels_dir: PathBuf,
        /// Device memory for each device's KV pools; the node derives the per-group block
        /// counts from it (`crate::cuda::derive_kv_blocks`), and holds the number of
        /// budgets to the model's devices ([`crate::device_budgets`]).
        kv_device_bytes: DeviceBudgets,
        /// Whether decode steps replay captured graphs.
        graphs: eidola_common::engine_deployment::CudaGraphs,
        /// Whether the GPUs must be in confidential-computing mode before the device opens
        /// (`crate::gpu_cc`).
        gpu_cc: GpuCc,
    },
}

impl ExecutorConfig {
    pub fn kind(&self) -> ExecutorKind {
        match self {
            ExecutorConfig::Cpu { .. } => ExecutorKind::Cpu,
            #[cfg(feature = "cuda")]
            ExecutorConfig::Cuda { .. } => ExecutorKind::Cuda,
        }
    }
}

impl From<ExecutorKind> for eidola_common::engine_deployment::Executor {
    fn from(kind: ExecutorKind) -> Self {
        match kind {
            ExecutorKind::Cpu => Self::Cpu,
            #[cfg(feature = "cuda")]
            ExecutorKind::Cuda => Self::Cuda,
        }
    }
}

impl ExecutorKind {
    /// The configuration spelling, also reported by the info endpoint.
    pub fn as_str(self) -> &'static str {
        match self {
            ExecutorKind::Cpu => "cpu",
            #[cfg(feature = "cuda")]
            ExecutorKind::Cuda => "cuda",
        }
    }
}

/// Everything the node is configured with.
#[derive(Debug)]
pub struct Config {
    /// The prefix every variable was read under.
    pub env: Env,
    pub model_id: String,
    pub weights_dir: PathBuf,
    /// Lowercase hex.
    pub expected_weights_sha256: String,
    pub weights_storage: WeightsStorage,
    pub caller_tokens: CallerTokens,
    pub executor: ExecutorConfig,
    pub bind_addr: SocketAddr,
    pub sizing: Sizing,
    /// The widths drafting steps through with the load, for an architecture that has it
    /// follow the load; none for `sizing.draft_tokens` always.
    pub draft_steps: Option<DraftSteps>,
    /// The drafter's weights, for an architecture whose drafter is a model of its own, on
    /// the same kind of storage as the model's.
    pub drafter: Option<DrafterWeights>,
    pub cache: CacheConfig,
    /// Host memory for the prefix cache's host tier, in bytes (0: none); each executor
    /// derives its host block counts from it.
    pub kv_host_bytes: u64,
    /// How long a request's body may take to arrive once its preparation slot is held
    /// ([`crate::http::BODY_READ_DEADLINE`]; not read from the environment).
    pub body_read_deadline: std::time::Duration,
    /// The graceful shutdown's timing ([`crate::drain::DrainConfig::DEFAULT`]; not read
    /// from the environment).
    pub drain: crate::drain::DrainConfig,
}

/// A refused configuration. Names the variable and the problem, never its value (one of
/// them is a secret).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigError(pub String);

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "configuration refused: {}", self.0)
    }
}

impl std::error::Error for ConfigError {}

impl Config {
    /// Reads the process environment.
    pub fn from_env() -> Result<Self, ConfigError> {
        Self::from_lookup(|name| std::env::var(name).ok())
    }

    /// Reads configuration through `lookup` (the environment, or a map in tests), which
    /// answers for one variable name as read: the prefix first, then every other
    /// variable under it. An empty value counts as missing.
    pub fn from_lookup(lookup: impl Fn(&str) -> Option<String>) -> Result<Self, ConfigError> {
        let prefix = Env::from_lookup(&lookup).map_err(|e| ConfigError(e.to_string()))?;
        // A build without the CUDA executor says so, rather than naming whichever cuda
        // setting it would otherwise find missing.
        #[cfg(not(feature = "cuda"))]
        if lookup(&prefix.name(env::EXECUTOR)).as_deref() == Some("cuda") {
            return Err(no_cuda_executor(&prefix));
        }
        let measured = eidola_common::engine_deployment::parse_measured(&prefix, &lookup)
            .map_err(|e| ConfigError(e.0))?;
        let token_var = prefix.name(env::GATEWAY_TOKEN);
        let token = lookup(&token_var)
            .filter(|v| !v.is_empty())
            .ok_or_else(|| ConfigError(format!("{token_var} is not set")))?;
        let caller_tokens = CallerTokens::new(token, &token_var).map_err(ConfigError)?;
        let executor = match measured.executor {
            ExecutorSettings::Cpu { kv_blocks } => ExecutorConfig::Cpu { kv_blocks },
            #[cfg(feature = "cuda")]
            ExecutorSettings::Cuda {
                kernels_dir,
                kv_device_bytes,
                graphs,
                gpu_cc,
            } => ExecutorConfig::Cuda {
                kernels_dir: PathBuf::from(kernels_dir),
                kv_device_bytes,
                graphs,
                gpu_cc,
            },
            #[cfg(not(feature = "cuda"))]
            ExecutorSettings::Cuda { .. } => return Err(no_cuda_executor(&prefix)),
        };

        Ok(Config {
            env: prefix,
            model_id: measured.model_id,
            weights_dir: PathBuf::from(measured.weights_dir),
            expected_weights_sha256: measured.weights_sha256,
            weights_storage: measured.weights_storage,
            caller_tokens,
            executor,
            bind_addr: measured.bind_addr,
            sizing: measured.sizing,
            draft_steps: measured.draft_steps,
            drafter: measured.drafter,
            cache: measured.cache,
            kv_host_bytes: measured.kv_host_bytes,
            body_read_deadline: crate::http::BODY_READ_DEADLINE,
            drain: crate::drain::DrainConfig::DEFAULT,
        })
    }
}

/// The refusal of a build without the CUDA executor.
#[cfg(not(feature = "cuda"))]
fn no_cuda_executor(prefix: &Env) -> ConfigError {
    ConfigError(format!(
        "{}: this build has no cuda executor (built without the `cuda` feature)",
        prefix.name(env::EXECUTOR)
    ))
}
