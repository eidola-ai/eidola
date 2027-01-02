//! `eidola-server-engine`: the process on each GPU inference node. It serves exactly one
//! model through Eidola's own engine crates, in process, behind a narrow HTTP API that
//! only Eidola's gateway calls.
//!
//! * [`config`] — the node's configuration, from the environment; nothing defaulted.
//! * `cuda` (the `cuda` feature) — the CUDA executor's refusals, KV sizing and device.
//! * [`auth`] — the gateway token (measured Argon2id hash, constant-time per request).
//! * [`model`] — the weights hash, checked before loading, and the loaded model.
//! * [`storage`] — the `verified-readonly` storage check (mount and superblock read-only).
//! * [`swap`] — the boot refusal of a guest with active swap.
//! * [`items`] — the wire contract; [`error`] — refusals, with log-safe `Display`.
//! * [`pipeline`] — template, tokens, sampling and cache scope in; detokenizer, stop
//!   sequences, reasoning and tool calls out.
//! * [`worker`] — the engine's step loop on its own thread, and the bridge to it.
//! * [`http`] — the routes.
//! * [`drain`] — the graceful shutdown: placement withdrawn, requests drained, the rest
//!   ended with their usage.
//! * [`zeroing`] — the binary's global allocator, which zeroes every heap block before it
//!   is freed.
//!
//! Doctrine lives in this crate's `AGENTS.md`.

pub mod auth;
pub mod config;
#[cfg(feature = "cuda")]
pub mod cuda;
pub mod drain;
pub mod error;
pub mod gpu_cc;
pub mod http;
pub mod items;
pub mod model;
mod muse;
pub mod pipeline;
pub mod replay;
pub mod storage;
pub mod swap;
pub mod telemetry;
pub mod worker;
pub mod zeroing;

use std::sync::Arc;
use std::time::Duration;

use eidola_engine::engine::SchedulerConfig;
use eidola_engine::kv::CachePolicy;
use eidola_engine::secret::SaltDeriver;
use eidola_engine::spec::Bucket;
use eidola_engine_cpu::deepseek::{DsCpuExecutor, DsCpuExecutorConfig};
use eidola_engine_cpu::mimo::{MimoCpuExecutor, MimoCpuExecutorConfig, MtpHidden};
use eidola_engine_cpu::muse::{MuseCpuExecutor, MuseCpuExecutorConfig};
use eidola_engine_cpu::qwen::{QwenCpuExecutor, QwenCpuExecutorConfig};
use eidola_engine_cpu::qwen4::{Qwen4CpuExecutor, Qwen4CpuExecutorConfig};
use tokio::sync::oneshot;

use crate::config::{Config, ExecutorConfig};
use crate::drain::Drain;
use crate::http::AppState;
use crate::model::{DrafterPack, LoadedModel, Served};
use crate::worker::{Admission, EngineHandle};

/// How often an idle engine sweeps the prefix cache for expired entries.
pub const SWEEP_INTERVAL: Duration = Duration::from_secs(1);

/// Why the node did not start. Content-free: the messages name variables, files and
/// limits only.
#[derive(Debug)]
pub struct BootError(pub String);

impl std::fmt::Display for BootError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for BootError {}

/// A started node: its router, its engine, and a signal that fires if the engine stops.
pub struct Node {
    pub router: axum::Router,
    pub engine: EngineHandle,
    /// The admission bound (its count is content-free).
    pub admission: Arc<Admission>,
    /// The preparation slots (their count is content-free).
    pub preparing: Arc<tokio::sync::Semaphore>,
    /// The slots answers are checked in (their count is content-free).
    pub checks: Arc<tokio::sync::Semaphore>,
    /// The graceful shutdown's state, over [`Node::admission`].
    pub drain: Arc<Drain>,
    pub weights_hash: String,
    /// Resolves when the engine thread stops, however it stops.
    pub engine_stopped: oneshot::Receiver<()>,
    /// What the node's telemetry instruments read ([`telemetry::Source::register`]).
    pub telemetry: telemetry::Source,
}

impl std::fmt::Debug for Node {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Node")
            .field("weights_hash", &self.weights_hash)
            .finish_non_exhaustive()
    }
}

/// How long the runtime may take to wind down remaining tasks (open connections, a
/// preparation still running on the blocking pool) once serving has ended.
pub const TEARDOWN_LIMIT: Duration = Duration::from_secs(2);

/// How long a graceful shutdown waits, after the runtime is down, for the engine thread
/// to release what the cancelled requests held (their KV zeroed or left encrypted, their
/// keys dropped) and stop.
pub const ENGINE_SETTLE_LIMIT: Duration = Duration::from_secs(2);

/// The time the platform gives the node's container between `SIGTERM` and `SIGKILL`:
/// Docker's default `stop_timeout`, which no engine deployment changes. The graceful
/// shutdown ends inside it.
pub const STOP_TIMEOUT: Duration = Duration::from_secs(10);

const _: () = {
    let d = drain::DrainConfig::DEFAULT;
    assert!(d.withdrawal.as_millis() <= d.deadline.as_millis());
    assert!(
        d.deadline.as_millis()
            + d.flush.as_millis()
            + TEARDOWN_LIMIT.as_millis()
            + ENGINE_SETTLE_LIMIT.as_millis()
            < STOP_TIMEOUT.as_millis()
    );
};

/// Serves `router` on `listener` until `shutdown` resolves and `drain` has run
/// ([`Drain::run`]: admission closed, the requests in flight drained or cut), then stops
/// taking connections and gives the open ones [`drain::DrainConfig::flush`] to finish
/// their responses (`Ok`); or until the engine thread stops for any reason (`Err`, at
/// once): `engine_stopped` resolving, by its signal or by its sender going away, is fatal,
/// and nothing waits for open connections, however stalled. Connection tasks still open
/// either way are left to the runtime's bounded teardown ([`run`]), which drops them:
/// each request's guard then cancels it in the engine.
pub async fn serve(
    listener: tokio::net::TcpListener,
    router: axum::Router,
    mut engine_stopped: oneshot::Receiver<()>,
    drain: Arc<Drain>,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
) -> Result<(), BootError> {
    serve_until(listener, router, &mut engine_stopped, drain, shutdown).await
}

/// [`serve`], leaving `engine_stopped` with the caller when serving ends without it.
async fn serve_until(
    listener: tokio::net::TcpListener,
    router: axum::Router,
    engine_stopped: &mut oneshot::Receiver<()>,
    drain: Arc<Drain>,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
) -> Result<(), BootError> {
    let (stop, stopped) = oneshot::channel::<()>();
    let listener = http::Listener::new(listener, http::WRITE_STALL_DEADLINE);
    let server = axum::serve(listener, router).with_graceful_shutdown(async move {
        let _ = stopped.await;
    });
    let mut server = std::pin::pin!(std::future::IntoFuture::into_future(server));
    let served = |served: std::io::Result<()>| {
        served.map_err(|e| BootError(format!("serving failed: {}", e.kind())))
    };
    let drained = async {
        shutdown.await;
        drain.run().await;
    };
    tokio::select! {
        result = &mut server => return served(result),
        () = drained => {}
        _ = &mut *engine_stopped => return Err(engine_stop()),
    }
    // No new connection from here on; the open ones finish their responses.
    let _ = stop.send(());
    tokio::select! {
        result = &mut server => served(result),
        () = tokio::time::sleep(drain.config().flush) => {
            tracing::info!("open connections outlasted the drain; dropping them");
            Ok(())
        }
        _ = engine_stopped => Err(engine_stop()),
    }
}

fn engine_stop() -> BootError {
    tracing::error!("the engine thread stopped");
    BootError("the engine stopped".into())
}

/// Runs the node's HTTP side to completion on its own runtime: binds `bind`, reports the
/// bound address to `on_listening`, serves and drains (see [`serve`]), and then tears the runtime
/// down within [`TEARDOWN_LIMIT`], so a fatal engine stop ends the process promptly even
/// with requests stalled mid-upload. `main` maps `Err` to a non-zero exit.
///
/// After a graceful shutdown the teardown drops every request still open, whose guards
/// cancel them in the engine, and with the router gone the engine thread stops once it
/// has run the maintenance they left. This waits for that, up to
/// [`ENGINE_SETTLE_LIMIT`], so the process does not exit under the engine while it zeroes
/// freed KV. The caller must hold no [`EngineHandle`] of its own by then: the engine
/// thread runs for as long as one exists.
pub fn run(
    bind: std::net::SocketAddr,
    router: axum::Router,
    mut engine_stopped: oneshot::Receiver<()>,
    drain: Arc<Drain>,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
    on_listening: impl FnOnce(std::net::SocketAddr),
) -> Result<(), BootError> {
    // An explicit worker count, so the runtime never reads `TOKIO_WORKER_THREADS`
    // (or any other ambient variable): one worker per vCPU the measured VM shape
    // gives, at least one.
    let workers = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(workers)
        .enable_all()
        .build()
        .map_err(|e| BootError(format!("cannot start the runtime: {}", e.kind())))?;
    let result = runtime.block_on(async {
        let listener = tokio::net::TcpListener::bind(bind)
            .await
            .map_err(|e| BootError(format!("cannot bind: {}", e.kind())))?;
        on_listening(
            listener
                .local_addr()
                .map_err(|e| BootError(format!("cannot bind: {}", e.kind())))?,
        );
        serve_until(listener, router, &mut engine_stopped, drain, shutdown).await
    });
    runtime.shutdown_timeout(TEARDOWN_LIMIT);
    if result.is_ok() {
        let settle = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .map_err(|e| BootError(format!("cannot start the runtime: {}", e.kind())))?;
        let settled = settle
            .block_on(async { tokio::time::timeout(ENGINE_SETTLE_LIMIT, engine_stopped).await });
        if settled.is_err() {
            tracing::warn!("the engine did not stop within its limit");
        }
    }
    result
}

/// Resolves on SIGINT or SIGTERM: the graceful shutdown.
pub async fn os_shutdown_signal() {
    let ctrl_c = tokio::signal::ctrl_c();
    #[cfg(unix)]
    {
        let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("install the SIGTERM handler");
        tokio::select! {
            _ = ctrl_c => {}
            _ = term.recv() => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = ctrl_c.await;
    }
    tracing::info!("shutting down");
}

/// Verifies and loads the configured weights, then starts the node. In order: no active
/// swap ([`swap::check_guest`]), the weights storage, the weights hash, the model's files
/// (and, for the CPU executor, the reference model), the same of a drafter's own weights
/// where it has some, then the executor ([`start`]); a
/// refusal at any step ends the boot with nothing served.
pub fn boot(config: Config) -> Result<Node, BootError> {
    boot_with_swap_list(config, std::path::Path::new(swap::PROC_SWAPS))
}

/// [`boot`] with the swap check reading the list at `swaps` instead of
/// [`swap::PROC_SWAPS`]: for tests whose machine has swap (CI runners do) and that check
/// what boot does after it. The node itself only ever calls [`boot`].
pub fn boot_with_swap_list(config: Config, swaps: &std::path::Path) -> Result<Node, BootError> {
    swap::check_guest_at(config.weights_storage, config.kv_host_bytes, swaps)?;
    let model = LoadedModel::load(
        &config.weights_dir,
        &config.expected_weights_sha256,
        config.weights_storage,
        config.executor.kind(),
    )
    .map_err(|e| BootError(e.to_string()))?;
    check_drafter(&config, &model)?;
    let drafter = (config.drafter.as_ref())
        .map(|weights| DrafterPack::open(weights, config.weights_storage))
        .transpose()
        .map_err(|e| BootError(e.to_string()))?;
    start(config, Arc::new(model.with_drafter(drafter)))
}

/// Refuses a drafter's weights the model's architecture does not draft with, or drafting
/// without those it does (`eidola_common::engine_deployment::check_drafter`).
fn check_drafter(config: &Config, model: &LoadedModel) -> Result<(), BootError> {
    eidola_common::engine_deployment::check_drafter(
        &config.env.name(config::env::DRAFTER_DIR),
        model.architecture(),
        config.sizing.draft_tokens,
        config.drafter.as_ref(),
    )
    .map_err(BootError)
}

/// The CPU executor's host-tier block count from `kv_host_bytes`: as many blocks of every
/// group together as the budget holds (one count for every group, as its pools have; the
/// null block among them). 0 is none; a budget under two blocks is refused.
fn cpu_host_blocks(
    model: &Arc<eidola_engine_model::mimo::MimoModel>,
    cfg: &MimoCpuExecutorConfig,
    kv_host_bytes: u64,
) -> Result<u32, BootError> {
    if kv_host_bytes == 0 {
        return Ok(0);
    }
    let per_block = MimoCpuExecutor::kv_block_bytes(model, cfg).max(1);
    let blocks = (kv_host_bytes / per_block).min(i32::MAX as u64);
    if blocks < 2 {
        return Err(BootError(format!(
            "{} ({kv_host_bytes}) holds fewer than two host blocks of {per_block} bytes",
            config::env::KV_HOST_BYTES
        )));
    }
    Ok(blocks as u32)
}

/// The KV budget of each of the `N` devices the served architecture runs on
/// (`eidola_common::architecture::Architecture::devices`), refused unless
/// `KV_DEVICE_BYTES` names exactly that many: the node opens exactly the devices its
/// configuration names, device `d` on GPU `d`.
pub fn device_budgets<const N: usize>(
    architecture: eidola_common::architecture::Architecture,
    budgets: &config::DeviceBudgets,
) -> Result<[u64; N], BootError> {
    budgets
        .for_devices()
        .filter(|_| architecture.devices().len() == N)
        .ok_or_else(|| {
            BootError(format!(
                "{} names {} device budgets; {architecture} runs on {}",
                config::env::KV_DEVICE_BYTES,
                budgets.as_slice().len(),
                architecture.devices().len()
            ))
        })
}

/// The engine core's scheduler configuration for `sizing` and `cache` over `model`: the
/// node's, whichever executor runs it.
pub fn scheduler_config(
    sizing: &config::Sizing,
    cache: &config::CacheConfig,
    model: &LoadedModel,
) -> SchedulerConfig {
    SchedulerConfig {
        max_batched_tokens: sizing.max_batched_tokens,
        max_seqs: sizing.max_seqs,
        max_prefill_chunk: sizing.max_prefill_chunk,
        eos_token_ids: model.codec().eos_token_ids().to_vec(),
        speculative: sizing.draft_tokens > 0,
        cache: CachePolicy {
            enabled: cache.enabled,
            idle_ttl_ms: cache.idle_ttl_secs * 1000,
            max_age_ms: cache.max_age_secs * 1000,
        },
        sweep_interval_ms: SWEEP_INTERVAL.as_millis() as u64,
    }
}

/// The DeepSeek-V4.1 CPU executor's configuration: one captured shape, as for MiMo; every
/// group `kv_blocks` blocks. Refuses what the executor would panic on: a block size the
/// pooling ratios do not divide, or more drafts than the drafter's slots (or any, without
/// a drafter). A host tier is not offered for this executor.
pub fn deepseek_cpu_config(
    ds: &eidola_engine_model::deepseek::DsConfig,
    sizing: &config::Sizing,
    kv_blocks: u32,
    kv_host_bytes: u64,
    sampleable_vocab_size: u32,
) -> Result<DsCpuExecutorConfig, BootError> {
    if let Some(ratio) = ds
        .layers
        .iter()
        .map(|l| l.compress_ratio as u32)
        .find(|&r| r > 1 && !sizing.kv_block_size.is_multiple_of(r))
    {
        return Err(BootError(format!(
            "{} ({}) must be a multiple of the model's pooling ratio {ratio}",
            config::env::KV_BLOCK_SIZE,
            sizing.kv_block_size
        )));
    }
    let slots = ds.drafter.as_ref().map_or(0, |d| d.slots as u32);
    if sizing.draft_tokens > slots {
        return Err(BootError(format!(
            "{} ({}) exceeds the model's {slots} draft slots",
            config::env::DRAFT_TOKENS,
            sizing.draft_tokens
        )));
    }
    if kv_host_bytes > 0 {
        return Err(BootError(format!(
            "{} must be 0: the DeepSeek-V4.1 cpu executor takes no host tier",
            config::env::KV_HOST_BYTES
        )));
    }
    Ok(DsCpuExecutorConfig {
        block_size: sizing.kv_block_size,
        num_blocks: kv_blocks,
        window_blocks: kv_blocks,
        host_blocks: 0,
        num_state_slots: sizing.max_seqs,
        max_model_len: sizing.max_model_len,
        buckets: vec![Bucket {
            max_seqs: sizing.max_seqs,
            max_tokens: sizing.max_batched_tokens,
        }],
        draft_width: sizing.draft_tokens,
        sampleable_vocab_size,
        record: false,
    })
}

/// Qwen3.5, Qwen3.8 and Qwen4 reuse layer zero at every draft depth.
/// Target-only execution never uses the drafting layers.
fn check_qwen_drafter(sizing: &config::Sizing, mtp_layers: usize) -> Result<(), BootError> {
    let k = sizing.draft_tokens;
    if k == 0 || mtp_layers == 1 {
        return Ok(());
    }
    let setting = config::env::DRAFT_TOKENS;
    if mtp_layers == 0 {
        return Err(BootError(format!(
            "{setting} ({k}) needs the model's MTP layer, and it has none"
        )));
    }
    Err(BootError(format!(
        "{setting} ({k}) requires exactly one MTP layer, but the model has {mtp_layers}"
    )))
}

/// The Qwen CPU executor's configuration (Qwen3.8 and Qwen3.5): one captured shape, as for the others; both
/// KV groups `kv_blocks` blocks; a state pool of
/// `eidola_common::engine_deployment::recurrent_state_buffers` buffers (the CUDA
/// executor's rule: per seat its base, a fresh buffer and, with the prefix cache, its
/// retention points). Refuses what the executor would panic on: drafting without exactly
/// one MTP layer. A host tier is not offered for this executor.
pub fn qwen_cpu_config(
    qwen: &eidola_engine_model::qwen::QwenConfig,
    sizing: &config::Sizing,
    cache: &config::CacheConfig,
    kv_blocks: u32,
    kv_host_bytes: u64,
    sampleable_vocab_size: u32,
) -> Result<QwenCpuExecutorConfig, BootError> {
    check_qwen_drafter(sizing, qwen.mtp_layers)?;
    if kv_host_bytes > 0 {
        return Err(BootError(format!(
            "{} must be 0: the Qwen cpu executor takes no host tier",
            config::env::KV_HOST_BYTES
        )));
    }
    let state_buffers = eidola_common::engine_deployment::recurrent_state_buffers(sizing, cache);
    let state_buffers = u32::try_from(state_buffers).map_err(|_| {
        BootError(format!(
            "{} overflows the state pool",
            config::env::MAX_SEQS
        ))
    })?;
    Ok(QwenCpuExecutorConfig {
        block_size: sizing.kv_block_size,
        num_blocks: kv_blocks,
        host_blocks: 0,
        state_buffers,
        host_state_buffers: 0,
        num_state_slots: sizing.max_seqs,
        max_model_len: sizing.max_model_len,
        buckets: vec![Bucket {
            max_seqs: sizing.max_seqs,
            max_tokens: sizing.max_batched_tokens,
        }],
        draft_tokens: sizing.draft_tokens,
        sampleable_vocab_size,
        record: false,
    })
}

/// The Qwen4 CPU executor's configuration: one captured shape, as for the others; both KV
/// groups `kv_blocks` blocks; a state pool of
/// `eidola_common::engine_deployment::sparse_moe_state_buffers` buffers beside them (the
/// CUDA executor's rule: a base per seat and a margin shared by every seat, growing with the
/// KV). Refuses what the executor would panic on: drafting without exactly one MTP
/// layer, a block size that is not a whole number of the
/// indexer's groups. A host tier is not offered for this executor, as for Qwen3.8's.
pub fn qwen4_cpu_config(
    qwen4: &eidola_engine_model::qwen4::Qwen4Config,
    sizing: &config::Sizing,
    kv_blocks: u32,
    kv_host_bytes: u64,
    sampleable_vocab_size: u32,
) -> Result<Qwen4CpuExecutorConfig, BootError> {
    check_qwen_drafter(sizing, qwen4.mtp_layers)?;
    let group = qwen4.indexer.group as u32;
    if !sizing.kv_block_size.is_multiple_of(group) {
        return Err(BootError(format!(
            "{} ({}) must be a multiple of the indexer's group {group}",
            config::env::KV_BLOCK_SIZE,
            sizing.kv_block_size
        )));
    }
    if kv_host_bytes > 0 {
        return Err(BootError(format!(
            "{} must be 0: the Qwen4 cpu executor takes no host tier",
            config::env::KV_HOST_BYTES
        )));
    }
    let state_buffers =
        eidola_common::engine_deployment::sparse_moe_state_buffers(sizing, u64::from(kv_blocks));
    let state_buffers = u32::try_from(state_buffers).map_err(|_| {
        BootError(format!(
            "{} overflows the state pool",
            config::env::MAX_SEQS
        ))
    })?;
    Ok(Qwen4CpuExecutorConfig {
        block_size: sizing.kv_block_size,
        num_blocks: kv_blocks,
        host_blocks: 0,
        state_buffers,
        host_state_buffers: 0,
        num_state_slots: sizing.max_seqs,
        max_model_len: sizing.max_model_len,
        buckets: vec![Bucket {
            max_seqs: sizing.max_seqs,
            max_tokens: sizing.max_batched_tokens,
        }],
        draft_tokens: sizing.draft_tokens,
        sampleable_vocab_size,
        record: false,
    })
}

/// The Muse Glimmer 1.5 CPU executor's configuration: one captured shape, as for the
/// others; a global group of `kv_blocks` blocks, and beside it the windowed groups and the
/// host tier the shared sizing rules give this model's dimensions, whose blocks are f32
/// here. Refuses what the executor would panic on: more drafts than the drafter's block
/// holds, or any without a drafter.
#[allow(clippy::too_many_arguments)]
pub fn muse_cpu_config(
    muse: &eidola_engine_model::muse::MuseConfig,
    drafter: Option<&eidola_engine_model::muse::DrafterConfig>,
    sizing: &config::Sizing,
    cache: &config::CacheConfig,
    draft_steps: Option<eidola_engine::spec::DraftSteps>,
    kv_blocks: u32,
    kv_host_bytes: u64,
    sampleable_vocab_size: u32,
) -> Result<MuseCpuExecutorConfig, BootError> {
    use eidola_common::engine_deployment::{
        SharedWindowBlockBytes, shared_window_blocks, shared_windows_host_pools,
    };
    let widest = drafter.map_or(0, |d| d.block_size.saturating_sub(1) as u32);
    if sizing.draft_tokens > widest {
        return Err(BootError(format!(
            "{} ({}) exceeds the {widest} drafts of the model's drafter",
            config::env::DRAFT_TOKENS,
            sizing.draft_tokens
        )));
    }
    let dims = model::muse_dims(muse, drafter);
    let blocks = |blocks: u64| {
        u32::try_from(blocks).map_err(|_| BootError("the window pools overflow".to_string()))
    };
    let window_blocks = shared_window_blocks(&dims, sizing, cache, u64::from(kv_blocks));
    let (host_blocks, window_host_blocks) = if kv_host_bytes == 0 {
        (0, 0)
    } else {
        // Two bytes a value on a device, four here.
        let SharedWindowBlockBytes {
            global,
            sliding,
            drafter,
        } = SharedWindowBlockBytes::of(&dims, sizing);
        let block = SharedWindowBlockBytes {
            global: 2 * global,
            sliding: 2 * sliding,
            drafter: 2 * drafter,
        };
        shared_windows_host_pools(&dims, sizing, block, kv_host_bytes).ok_or_else(|| {
            BootError(format!(
                "{} ({kv_host_bytes}) does not hold one conversation",
                config::env::KV_HOST_BYTES
            ))
        })?
    };
    Ok(MuseCpuExecutorConfig {
        block_size: sizing.kv_block_size,
        num_blocks: kv_blocks,
        window_blocks: blocks(window_blocks)?,
        host_blocks: blocks(host_blocks)?,
        window_host_blocks: blocks(window_host_blocks)?,
        num_state_slots: sizing.max_seqs,
        max_model_len: sizing.max_model_len,
        buckets: vec![Bucket {
            max_seqs: sizing.max_seqs,
            max_tokens: sizing.max_batched_tokens,
        }],
        draft_tokens: sizing.draft_tokens,
        draft_steps,
        sampleable_vocab_size,
        record: false,
    })
}

/// The MiMo-V2.6-Flash CPU executor's configuration: one captured shape, within which the
/// executor runs any batch unpadded; every KV group `kv_blocks` blocks; the host tier's from
/// `kv_host_bytes` ([`cpu_host_blocks`]). Refuses more drafts than the model has MTP layers.
fn mimo_cpu_config(
    reference: &Arc<eidola_engine_model::mimo::MimoModel>,
    sizing: &config::Sizing,
    kv_blocks: u32,
    kv_host_bytes: u64,
    sampleable_vocab_size: u32,
) -> Result<MimoCpuExecutorConfig, BootError> {
    let mtp_layers = reference.weights.mtp.len() as u32;
    if sizing.draft_tokens > mtp_layers {
        return Err(BootError(format!(
            "{} ({}) exceeds the model's {mtp_layers} MTP layers",
            config::env::DRAFT_TOKENS,
            sizing.draft_tokens
        )));
    }
    let mut exec_config = MimoCpuExecutorConfig {
        block_size: sizing.kv_block_size,
        num_blocks: kv_blocks,
        host_blocks: 0,
        num_state_slots: sizing.max_seqs,
        max_model_len: sizing.max_model_len,
        buckets: vec![Bucket {
            max_seqs: sizing.max_seqs,
            max_tokens: sizing.max_batched_tokens,
        }],
        mtp_depths: (0..sizing.draft_tokens as usize).collect(),
        mtp_hidden: MtpHidden::Normed,
        sampleable_vocab_size,
        pad_batches: false,
        record: false,
    };
    exec_config.host_blocks = cpu_host_blocks(reference, &exec_config, kv_host_bytes)?;
    Ok(exec_config)
}

/// Prepares `B`'s executor ([`cuda::boot::prepare`]) and starts the engine thread, which
/// builds it.
#[cfg(feature = "cuda")]
fn start_cuda<B: cuda::boot::CudaBoot>(
    model: &LoadedModel,
    sizing: &config::Sizing,
    cache: &config::CacheConfig,
    settings: &cuda::boot::CudaSettings,
    scheduler: SchedulerConfig,
    stopped: oneshot::Sender<()>,
) -> Result<(Result<EngineHandle, String>, Option<http::DeviceReport>), BootError> {
    let prepared = cuda::boot::prepare::<B>(model, sizing, cache, settings)?;
    prepared.log();
    let report = prepared.report().clone();
    let engine = worker::spawn(move || prepared.build(), scheduler, SWEEP_INTERVAL, stopped);
    Ok((engine, Some(report)))
}

/// Starts the node over an already verified model. Refuses unless the model's verified
/// weights hash is the one `config` expects.
pub fn start(config: Config, model: Arc<LoadedModel>) -> Result<Node, BootError> {
    if model.weights_hash() != config.expected_weights_sha256 {
        return Err(BootError(
            "the loaded model's weights hash is not the configured one".into(),
        ));
    }
    if model.storage() != config.weights_storage {
        return Err(BootError(
            "the loaded model's weights storage is not the configured one".into(),
        ));
    }
    check_drafter(&config, &model)?;
    if model.drafter().map(DrafterPack::weights_hash)
        != config.drafter.as_ref().map(|d| d.sha256.as_str())
    {
        return Err(BootError(
            "the loaded drafter's weights hash is not the configured one".into(),
        ));
    }
    let sizing = config.sizing;
    let max_positions = model.max_positions();
    if sizing.max_model_len > max_positions {
        return Err(BootError(format!(
            "{} ({}) exceeds the model's max_position_embeddings ({max_positions})",
            config::env::MAX_MODEL_LEN,
            sizing.max_model_len
        )));
    }
    if config.draft_steps.is_some() && !model.architecture().draft_follows_load() {
        return Err(BootError(format!(
            "{} is set, but {} drafts one width whatever the load",
            config.env.name(config::env::DRAFT_STEPS),
            model.architecture()
        )));
    }
    let sampleable_vocab_size = model.sampleable_vocab_size();
    let scheduler = scheduler_config(&sizing, &config.cache, &model);

    let (stopped_tx, stopped_rx) = oneshot::channel();
    let (engine, device) = match (&config.executor, model.served()) {
        (
            ExecutorConfig::Cpu { kv_blocks },
            Served::DeepSeek {
                config: ds,
                model: reference,
                ..
            },
        ) => {
            let reference = reference.clone().ok_or_else(|| {
                BootError("the loaded model has no reference weights for the cpu executor".into())
            })?;
            let exec_config = deepseek_cpu_config(
                ds,
                &sizing,
                *kv_blocks,
                config.kv_host_bytes,
                sampleable_vocab_size,
            )?;
            let engine = worker::spawn(
                move || {
                    // The executor panics on a shape it does not run; the checks above
                    // refuse every configuration the node can be given that would.
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        DsCpuExecutor::new(reference, exec_config)
                    }))
                    .map_err(|_| "the DeepSeek-V4.1 executor refused this model".to_string())
                },
                scheduler,
                SWEEP_INTERVAL,
                stopped_tx,
            );
            (engine, None)
        }
        (
            ExecutorConfig::Cpu { kv_blocks },
            Served::Qwen {
                model: reference, ..
            },
        ) => {
            let exec_config = qwen_cpu_config(
                reference.config(),
                &sizing,
                &config.cache,
                *kv_blocks,
                config.kv_host_bytes,
                sampleable_vocab_size,
            )?;
            let reference = reference.clone();
            let engine = worker::spawn(
                move || {
                    // The executor panics on a configuration it does not run; the checks
                    // above refuse every one the node can be given that would.
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        QwenCpuExecutor::new(reference, exec_config)
                    }))
                    .map_err(|_| "the Qwen executor refused this model".to_string())
                },
                scheduler,
                SWEEP_INTERVAL,
                stopped_tx,
            );
            (engine, None)
        }
        (
            ExecutorConfig::Cpu { kv_blocks },
            Served::Qwen4 {
                model: reference, ..
            },
        ) => {
            let exec_config = qwen4_cpu_config(
                reference.config(),
                &sizing,
                *kv_blocks,
                config.kv_host_bytes,
                sampleable_vocab_size,
            )?;
            let reference = reference.clone();
            let engine = worker::spawn(
                move || {
                    // The executor panics on a configuration it does not run; the checks
                    // above refuse every one the node can be given that would.
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        Qwen4CpuExecutor::new(reference, exec_config)
                    }))
                    .map_err(|_| "the Qwen4 executor refused this model".to_string())
                },
                scheduler,
                SWEEP_INTERVAL,
                stopped_tx,
            );
            (engine, None)
        }
        (ExecutorConfig::Cpu { kv_blocks }, Served::Muse { model: reference }) => {
            let drafter = model
                .drafter()
                .map(|pack| {
                    eidola_engine_model::muse::drafter_of(pack.store().clone(), reference.config())
                })
                .transpose()
                .map_err(|e| BootError(format!("cannot load the drafter: {e}")))?
                .map(Arc::new);
            let exec_config = muse_cpu_config(
                reference.config(),
                drafter.as_ref().map(|d| d.config()),
                &sizing,
                &config.cache,
                config.draft_steps.clone(),
                *kv_blocks,
                config.kv_host_bytes,
                sampleable_vocab_size,
            )?;
            let reference = reference.clone();
            let engine = worker::spawn(
                move || {
                    // The executor panics on a configuration it does not run; the checks
                    // above refuse every one the node can be given that would.
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        MuseCpuExecutor::new(reference, drafter, exec_config)
                    }))
                    .map_err(|_| "the Muse executor refused this model".to_string())
                },
                scheduler,
                SWEEP_INTERVAL,
                stopped_tx,
            );
            (engine, None)
        }
        (ExecutorConfig::Cpu { kv_blocks }, Served::Mimo { .. }) => {
            let reference = model.reference().cloned().ok_or_else(|| {
                BootError("the loaded model has no reference weights for the cpu executor".into())
            })?;
            let exec_config = mimo_cpu_config(
                &reference,
                &sizing,
                *kv_blocks,
                config.kv_host_bytes,
                sampleable_vocab_size,
            )?;
            let engine = worker::spawn(
                move || Ok(MimoCpuExecutor::new(reference, exec_config)),
                scheduler,
                SWEEP_INTERVAL,
                stopped_tx,
            );
            (engine, None)
        }
        // Never a fallback: a refusal here ends the boot.
        #[cfg(feature = "cuda")]
        (
            ExecutorConfig::Cuda {
                kernels_dir,
                kv_device_bytes,
                graphs,
                gpu_cc,
            },
            served,
        ) => {
            let settings = cuda::boot::CudaSettings {
                kernels_dir,
                kv_device_bytes,
                kv_host_bytes: config.kv_host_bytes,
                graphs: *graphs,
                gpu_cc: *gpu_cc,
            };
            let start = match served {
                Served::Mimo { .. } => start_cuda::<cuda::boot::Mimo>,
                Served::DeepSeek { .. } => start_cuda::<cuda::boot::DeepSeek>,
                Served::Qwen { .. } => start_cuda::<cuda::boot::Qwen>,
                Served::Qwen4 { .. } => start_cuda::<cuda::boot::Qwen4>,
                Served::Muse { .. } => {
                    return Err(BootError(
                        "Muse Glimmer 1.5 is served on the cpu executor only".into(),
                    ));
                }
            };
            start(
                &model,
                &sizing,
                &config.cache,
                &settings,
                scheduler,
                stopped_tx,
            )?
        }
    };
    let engine =
        engine.map_err(|e| BootError(format!("the engine refused its configuration: {e}")))?;

    let weights_hash = model.weights_hash().to_string();
    let admission = Admission::new(sizing.max_requests);
    let drain = Drain::new(admission.clone(), config.drain);
    let preparing = Arc::new(tokio::sync::Semaphore::new(
        eidola_common::engine_deployment::preparation_slots(&sizing) as usize,
    ));
    let checks = Arc::new(tokio::sync::Semaphore::new(
        crate::replay::CONCURRENT_CHECKS,
    ));
    let state = Arc::new(AppState {
        model_id: config.model_id,
        executor: config.executor.kind().as_str(),
        device,
        max_model_len: sizing.max_model_len,
        model,
        token: config.caller_tokens,
        salts: SaltDeriver::new(),
        engine: engine.clone(),
        admission: admission.clone(),
        preparing: preparing.clone(),
        checks: checks.clone(),
        drain: drain.clone(),
        body_read_deadline: config.body_read_deadline,
        overloaded: Default::default(),
        failed: Default::default(),
        streams_failed: Default::default(),
    });
    let telemetry = telemetry::Source::new(&state);
    Ok(Node {
        telemetry,
        router: http::router(state),
        engine,
        admission,
        preparing,
        checks,
        drain,
        weights_hash,
        engine_stopped: stopped_rx,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use eidola_common::architecture::Architecture;

    fn config_at<T>(rel: &str, parse: fn(&[u8], &str) -> eidola_engine_model::Result<T>) -> T {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
        parse(&std::fs::read(path).expect("a config"), rel).unwrap()
    }

    /// Every Qwen drafter runs MTP layer 0 at every draft depth, so drafting is refused at
    /// boot for any MTP layer count but one, whatever the draft width; without drafting
    /// every count is served. The released checkpoints have one layer and draft at any
    /// width.
    #[test]
    fn qwen_drafting_needs_exactly_one_mtp_layer() {
        use eidola_engine_model::qwen::QwenConfig;
        use eidola_engine_model::qwen4::Qwen4Config;
        let sizing = |draft_tokens| config::Sizing {
            kv_block_size: 16,
            max_model_len: 4096,
            max_seqs: 8,
            max_batched_tokens: 512,
            max_prefill_chunk: 512,
            draft_tokens,
            max_requests: 16,
        };
        let cache = config::CacheConfig {
            enabled: true,
            idle_ttl_secs: 900,
            max_age_secs: 7200,
        };
        let model = "../eidola-engine-model/tests";
        let qwen = [
            "data/qwen3.5-0.8b.config.json",
            "data/qwen3.5-2b.config.json",
            "data/qwen3.8-27b.config.json",
            "fixtures/qwen_tiny/config.json",
        ]
        .map(|f| config_at(&format!("{model}/{f}"), QwenConfig::from_json_bytes));
        let qwen4 = [
            "data/qwen4-35b-a3b.config.json",
            "fixtures/qwen4_tiny/config.json",
        ]
        .map(|f| config_at(&format!("{model}/{f}"), Qwen4Config::from_json_bytes));
        let qwen_at = |c: &QwenConfig, k| qwen_cpu_config(c, &sizing(k), &cache, 64, 0, 512);
        let qwen4_at = |c: &Qwen4Config, k| qwen4_cpu_config(c, &sizing(k), 64, 0, 512);
        for c in &qwen {
            assert_eq!(c.mtp_layers, 1);
            for k in [0, 1, 3] {
                assert_eq!(qwen_at(c, k).unwrap().draft_tokens, k);
            }
        }
        for c in &qwen4 {
            assert_eq!(c.mtp_layers, 1);
            for k in [0, 1, 3] {
                assert_eq!(qwen4_at(c, k).unwrap().draft_tokens, k);
            }
        }
        for layers in [0, 2, 3] {
            let mut q = qwen[3].clone();
            q.mtp_layers = layers;
            let mut q4 = qwen4[1].clone();
            q4.mtp_layers = layers;
            assert_eq!(qwen_at(&q, 0).unwrap().draft_tokens, 0);
            assert_eq!(qwen4_at(&q4, 0).unwrap().draft_tokens, 0);
            for k in [1, 2, 3] {
                for e in [qwen_at(&q, k).unwrap_err(), qwen4_at(&q4, k).unwrap_err()] {
                    assert!(e.0.contains("MTP layer"), "{layers} layers, {k}: {e}");
                    let has = if layers == 0 {
                        "has none".to_string()
                    } else {
                        format!("has {layers}")
                    };
                    assert!(e.0.contains(&has), "{layers} layers, {k}: {e}");
                }
            }
        }
    }

    #[test]
    fn a_node_names_one_budget_per_device() {
        let budgets = |n: u64| config::DeviceBudgets::new((1..=n).collect()).unwrap();
        // The counts are the ones the boot's arms destructure.
        for arch in [
            Architecture::MimoV26Flash,
            Architecture::Qwen38Dense27B,
            Architecture::Qwen4Moe35BA3B,
        ] {
            assert_eq!(device_budgets(arch, &budgets(1)).unwrap(), [1], "{arch}");
            let e = device_budgets::<1>(arch, &budgets(2)).unwrap_err();
            assert!(e.0.contains("names 2 device budgets"), "{e}");
        }
        let ds = Architecture::DeepSeekV41Flash;
        assert_eq!(device_budgets(ds, &budgets(2)).unwrap(), [1, 2]);
        for n in [1, 3] {
            let e = device_budgets::<2>(ds, &budgets(n)).unwrap_err();
            assert!(e.0.contains(&format!("names {n} device budgets")), "{e}");
        }
        // A budget read for another count than the architecture's.
        assert!(device_budgets::<1>(ds, &budgets(1)).is_err());
    }
}
