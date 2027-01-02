//! One boot for every CUDA executor: [`prepare`] owns the order, and [`CudaBoot`] is what
//! a model adds to it.
//!
//! 1. The refusals that need no device ([`CudaBoot::configure`]).
//! 2. With `GPU_CC=required`, the driver's confidential-computing state, over as many GPUs
//!    as the model runs on ([`crate::gpu_cc`]). No device is opened, and nothing reaches
//!    one, before this.
//! 3. The model's devices, device `d` on GPU `d`, each KV budget less than its GPU's
//!    memory, then what the model checks against an open device ([`CudaBoot::admit`]).
//!
//! The executor itself is built on the engine thread ([`Prepared::build`]); nothing is
//! allocated on a device before that.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use eidola_engine::executor::Executor;
use eidola_engine_cuda::deepseek::{DsCudaExecutor, DsCudaExecutorConfig};
use eidola_engine_cuda::mimo::{CudaExecutor, CudaExecutorConfig, CudaGraphs};
use eidola_engine_cuda::muse::{MuseCudaExecutor, MuseCudaExecutorConfig};
use eidola_engine_cuda::qwen::{QwenCudaExecutor, QwenCudaExecutorConfig};
use eidola_engine_cuda::qwen4::executor::{Qwen4CudaExecutor, Qwen4CudaExecutorConfig};
use eidola_engine_cuda::{Gpu, KernelDir};
use eidola_engine_model::deepseek::DsConfig;
use eidola_engine_model::muse::{MuseDrafter, MuseModel};
use eidola_engine_model::qwen::QwenModel;
use eidola_engine_model::qwen4::Qwen4Model;
use eidola_engine_model::safetensors::WeightSet;

use super::{
    DEEPSEEK_DEVICES, DEVICE_ORDINAL, MUSE_PROFILE, QWEN_PROFILE, QWEN4_PROFILE, check_muse_device,
    check_qwen4_scratch, deepseek_config, mimo_config, muse_config, muse_dims, open_qwen4,
    qwen_config, qwen4_config, qwen4_scratch_bound, refused,
};
use crate::BootError;
use crate::config::{
    CacheConfig, Config, DeviceBudgets, DraftSteps, ExecutorConfig, GpuCc, Sizing, env,
};
use crate::gpu_cc::CcState;
use crate::http::DeviceReport;
use crate::model::{LoadedModel, Served};

/// The node's settings that only a CUDA executor takes, and its host tier.
#[derive(Clone, Copy, Debug)]
pub struct CudaSettings<'a> {
    /// The kernel build output.
    pub kernels_dir: &'a Path,
    /// One KV budget per device.
    pub kv_device_bytes: &'a DeviceBudgets,
    pub kv_host_bytes: u64,
    /// Whether decode steps replay captured graphs.
    pub graphs: CudaGraphs,
    pub gpu_cc: GpuCc,
    /// The draft widths that follow the load, for a model whose width does.
    pub draft_steps: Option<&'a DraftSteps>,
}

impl<'a> CudaSettings<'a> {
    /// The node's, where it runs the CUDA executor.
    pub fn of(config: &'a Config) -> Option<Self> {
        let ExecutorConfig::Cuda {
            kernels_dir,
            kv_device_bytes,
            graphs,
            gpu_cc,
        } = &config.executor
        else {
            return None;
        };
        Some(Self {
            kernels_dir,
            kv_device_bytes,
            kv_host_bytes: config.kv_host_bytes,
            graphs: *graphs,
            gpu_cc: *gpu_cc,
            draft_steps: config.draft_steps.as_ref(),
        })
    }
}

/// One model's part of the boot.
pub trait CudaBoot: Sized + Send + 'static {
    type Executor: Executor + 'static;

    /// The GPU of each device the model runs on.
    const DEVICES: &'static [usize];

    /// Every refusal that needs no device, and the executor's configuration.
    fn configure(
        model: &LoadedModel,
        sizing: &Sizing,
        cache: &CacheConfig,
        settings: &CudaSettings,
    ) -> Result<Self, BootError>;

    /// What can only be checked against the open devices, whose budgets already fit their
    /// memory.
    fn admit(&self, _gpus: &[Gpu], _settings: &CudaSettings) -> Result<(), BootError> {
        Ok(())
    }

    /// Logs what is about to be loaded.
    fn log(&self, device: &DeviceReport);

    /// Builds the executor: the kernel images (each checked against the compiled-in
    /// manifest), then the weights and every pool. Runs on the engine thread. `gpus` are
    /// [`Self::DEVICES`], open; an executor that opens its own handles drops these after,
    /// so the devices' primary contexts stay retained in between.
    fn build(self, gpus: Vec<Gpu>, kernels: &KernelDir) -> Result<Self::Executor, String>;
}

/// Everything checked and the devices open: what the engine thread builds the executor
/// from.
pub struct Prepared<B> {
    boot: B,
    gpus: Vec<Gpu>,
    kernels_dir: PathBuf,
    report: DeviceReport,
}

impl<B: CudaBoot> Prepared<B> {
    /// Device 0's, for `/v1/engine/info`.
    pub fn report(&self) -> &DeviceReport {
        &self.report
    }

    /// Logs what [`Self::build`] is about to load.
    pub fn log(&self) {
        self.boot.log(&self.report);
    }

    /// Builds the executor. Runs on the engine thread.
    pub fn build(self) -> Result<B::Executor, String> {
        self.boot
            .build(self.gpus, &KernelDir::new(self.kernels_dir))
    }
}

/// The boot up to the engine thread, in the module's order.
pub fn prepare<B: CudaBoot>(
    model: &LoadedModel,
    sizing: &Sizing,
    cache: &CacheConfig,
    settings: &CudaSettings,
) -> Result<Prepared<B>, BootError> {
    let boot = B::configure(model, sizing, cache, settings)?;
    require_gpu_cc(
        settings.gpu_cc,
        B::DEVICES.len() as u32,
        crate::gpu_cc::query_devices,
    )?;
    let budgets = settings.kv_device_bytes.as_slice();
    assert_eq!(
        budgets.len(),
        B::DEVICES.len(),
        "`configure` holds the budgets to the devices"
    );
    let mut gpus = Vec::with_capacity(B::DEVICES.len());
    let mut report = None;
    for (device, (&ordinal, &budget)) in B::DEVICES.iter().zip(budgets).enumerate() {
        let gpu = Gpu::open(ordinal).map_err(refused)?;
        let opened = device_report(&gpu);
        tracing::info!(
            device,
            gpu = ordinal,
            name = %opened.name,
            compute_capability = %opened.compute_capability,
            memory_bytes = opened.memory_bytes,
            "opened the GPU"
        );
        if budget >= opened.memory_bytes {
            return Err(BootError(format!(
                "{} ({budget}, device {device}) is not less than its GPU's memory ({} bytes)",
                env::KV_DEVICE_BYTES,
                opened.memory_bytes
            )));
        }
        gpus.push(gpu);
        report.get_or_insert(opened);
    }
    boot.admit(&gpus, settings)?;
    Ok(Prepared {
        boot,
        gpus,
        kernels_dir: settings.kernels_dir.to_path_buf(),
        report: report.expect("a model runs on at least one device"),
    })
}

/// With `gpu_cc` required, refuses unless `query` (the driver's system state and how many
/// GPUs it reports) shows at least `devices` GPUs in production confidential-computing
/// mode and accepting work ([`crate::gpu_cc::check_devices`]); otherwise warns that it is
/// unchecked.
fn require_gpu_cc(
    gpu_cc: GpuCc,
    devices: u32,
    query: impl FnOnce() -> Result<(CcState, u32), String>,
) -> Result<(), BootError> {
    match gpu_cc {
        GpuCc::Required => query()
            .and_then(|(state, reported)| crate::gpu_cc::check_devices(&state, reported, devices))
            .map_err(|e| {
                BootError(format!(
                    "{} is required, but the driver does not report the model's {devices} \
                     GPU(s) in production confidential-computing mode: {e}",
                    env::GPU_CC
                ))
            }),
        GpuCc::NotRequired => {
            tracing::warn!(
                "{} is not-required: the GPUs' confidential-computing mode is not checked \
                 (development only; no gateway pins this configuration)",
                env::GPU_CC
            );
            Ok(())
        }
    }
}

fn device_report(gpu: &Gpu) -> DeviceReport {
    let info = gpu.info();
    let (major, minor) = info.compute_capability;
    DeviceReport {
        name: info.name.clone(),
        compute_capability: format!("{major}.{minor}"),
        image: gpu.image_arch().map(|a| a.as_str()),
        sm_count: info.sm_count,
        memory_bytes: info.total_mem_bytes as u64,
    }
}

/// MiMo-V2.6-Flash on one GPU.
pub struct Mimo {
    store: Arc<WeightSet>,
    config: CudaExecutorConfig,
}

impl CudaBoot for Mimo {
    type Executor = CudaExecutor;
    const DEVICES: &'static [usize] = &[DEVICE_ORDINAL];

    fn configure(
        model: &LoadedModel,
        sizing: &Sizing,
        cache: &CacheConfig,
        settings: &CudaSettings,
    ) -> Result<Self, BootError> {
        let [budget] = crate::device_budgets(model.architecture(), settings.kv_device_bytes)?;
        let config = mimo_config(
            model,
            sizing,
            cache,
            budget,
            settings.kv_host_bytes,
            settings.graphs,
        )?;
        Ok(Mimo {
            store: model.store().clone(),
            config,
        })
    }

    fn log(&self, device: &DeviceReport) {
        let c = &self.config;
        tracing::info!(
            device = %device.name,
            compute_capability = %device.compute_capability,
            image = device.image.unwrap_or("none"),
            global_kv_blocks = c.num_blocks.global,
            sliding_kv_blocks = c.num_blocks.sliding,
            drafter_kv_blocks = c.num_blocks.drafter,
            global_host_kv_blocks = c.host_blocks.global,
            sliding_host_kv_blocks = c.host_blocks.sliding,
            drafter_host_kv_blocks = c.host_blocks.drafter,
            draft_tokens = c.draft_tokens,
            cuda_graphs = c.graphs.as_str(),
            "loading the model onto the device"
        );
    }

    fn build(self, gpus: Vec<Gpu>, kernels: &KernelDir) -> Result<CudaExecutor, String> {
        let [gpu]: [Gpu; 1] = gpus
            .try_into()
            .map_err(|_| "MiMo runs on one GPU".to_string())?;
        CudaExecutor::new(gpu, kernels, self.store, None, self.config).map_err(|e| e.to_string())
    }
}

/// DeepSeek-V4.1 on two GPUs.
pub struct DeepSeek {
    store: Arc<WeightSet>,
    ds: DsConfig,
    token_map: Option<Vec<u32>>,
    config: DsCudaExecutorConfig,
}

impl CudaBoot for DeepSeek {
    type Executor = DsCudaExecutor;
    const DEVICES: &'static [usize] = &DEEPSEEK_DEVICES;

    fn configure(
        model: &LoadedModel,
        sizing: &Sizing,
        cache: &CacheConfig,
        settings: &CudaSettings,
    ) -> Result<Self, BootError> {
        let budgets = crate::device_budgets(model.architecture(), settings.kv_device_bytes)?;
        let Served::DeepSeek {
            config: ds,
            token_map,
            ..
        } = model.served()
        else {
            return Err(BootError("the loaded model is not DeepSeek-V4.1".into()));
        };
        let config = deepseek_config(
            ds,
            sizing,
            cache,
            budgets,
            settings.kv_host_bytes,
            settings.graphs,
            model.sampleable_vocab_size(),
        )?;
        Ok(DeepSeek {
            store: model.store().clone(),
            ds: ds.clone(),
            token_map: token_map.clone(),
            config,
        })
    }

    fn log(&self, _device: &DeviceReport) {
        let c = &self.config;
        tracing::info!(
            devices = ?c.devices,
            bank_kv_blocks = c.num_blocks,
            window_kv_blocks = c.window_blocks,
            host_kv_blocks = c.host_blocks,
            draft_tokens = c.draft_width,
            "loading the model onto the devices"
        );
    }

    fn build(self, gpus: Vec<Gpu>, kernels: &KernelDir) -> Result<DsCudaExecutor, String> {
        let exec =
            DsCudaExecutor::new(kernels, &self.store, &self.ds, self.token_map, &self.config)
                .map_err(|e| e.to_string());
        drop(gpus);
        exec
    }
}

/// Qwen3.8 on one GPU, in [`QWEN_PROFILE`].
pub struct Qwen {
    model: Arc<QwenModel>,
    config: QwenCudaExecutorConfig,
}

impl CudaBoot for Qwen {
    type Executor = QwenCudaExecutor<eidola_engine_cuda::qwen::cuda::CudaDevice>;
    const DEVICES: &'static [usize] = &[DEVICE_ORDINAL];

    fn configure(
        model: &LoadedModel,
        sizing: &Sizing,
        cache: &CacheConfig,
        settings: &CudaSettings,
    ) -> Result<Self, BootError> {
        let [budget] = crate::device_budgets(model.architecture(), settings.kv_device_bytes)?;
        let Served::Qwen { model: qwen, .. } = model.served() else {
            return Err(BootError("the loaded model is not a Qwen model".into()));
        };
        let config = qwen_config(
            qwen.config(),
            sizing,
            cache,
            budget,
            settings.kv_host_bytes,
            settings.graphs,
            model.sampleable_vocab_size(),
        )?;
        Ok(Qwen {
            model: qwen.clone(),
            config,
        })
    }

    fn log(&self, device: &DeviceReport) {
        let c = &self.config;
        tracing::info!(
            device = %device.name,
            compute_capability = %device.compute_capability,
            kv_blocks = c.num_blocks,
            state_buffers = c.state_buffers,
            host_kv_blocks = c.host_blocks,
            host_state_buffers = c.host_state_buffers,
            draft_tokens = c.draft_tokens,
            cuda_graphs = c.graphs.as_str(),
            profile = QWEN_PROFILE.name(),
            "loading the model onto the device"
        );
    }

    fn build(self, gpus: Vec<Gpu>, kernels: &KernelDir) -> Result<Self::Executor, String> {
        let dev = eidola_engine_cuda::qwen::cuda::CudaDevice::open(
            Self::DEVICES[0],
            kernels,
            QWEN_PROFILE,
        )
        .map_err(|e| e.to_string())?;
        let exec = QwenCudaExecutor::new(dev, &self.model, self.config).map_err(|e| e.to_string());
        drop(gpus);
        exec
    }
}

/// Qwen4 on one GPU, in [`QWEN4_PROFILE`].
pub struct Qwen4 {
    model: Arc<Qwen4Model>,
    config: Qwen4CudaExecutorConfig,
}

impl CudaBoot for Qwen4 {
    type Executor = Qwen4CudaExecutor<eidola_engine_cuda::qwen4::cuda::CudaDevice>;
    const DEVICES: &'static [usize] = &[DEVICE_ORDINAL];

    fn configure(
        model: &LoadedModel,
        sizing: &Sizing,
        _cache: &CacheConfig,
        settings: &CudaSettings,
    ) -> Result<Self, BootError> {
        let [budget] = crate::device_budgets(model.architecture(), settings.kv_device_bytes)?;
        let Served::Qwen4 { model: qwen4, .. } = model.served() else {
            return Err(BootError("the loaded model is not a Qwen4 model".into()));
        };
        let config = qwen4_config(
            qwen4.config(),
            sizing,
            budget,
            settings.kv_host_bytes,
            settings.graphs,
            model.sampleable_vocab_size(),
        )?;
        Ok(Qwen4 {
            model: qwen4.clone(),
            config,
        })
    }

    /// The budget beside the executor's step scratch at its bound, which depends on the
    /// device's SM count.
    fn admit(&self, gpus: &[Gpu], settings: &CudaSettings) -> Result<(), BootError> {
        for (gpu, &budget) in gpus.iter().zip(settings.kv_device_bytes.as_slice()) {
            let info = gpu.info();
            let scratch =
                qwen4_scratch_bound(self.model.config(), &self.config, info.sm_count)?.total();
            check_qwen4_scratch(budget, scratch, info.total_mem_bytes as u64)?;
            tracing::info!(scratch, "the Qwen4 executor's step scratch bound");
        }
        Ok(())
    }

    fn log(&self, device: &DeviceReport) {
        let c = &self.config;
        tracing::info!(
            device = %device.name,
            compute_capability = %device.compute_capability,
            kv_blocks = c.num_blocks,
            state_buffers = c.state_buffers,
            host_kv_blocks = c.host_blocks,
            host_state_buffers = c.host_state_buffers,
            draft_tokens = c.draft_tokens,
            cuda_graphs = c.graphs.as_str(),
            profile = QWEN4_PROFILE.name(),
            "loading the model onto the device"
        );
    }

    fn build(self, gpus: Vec<Gpu>, kernels: &KernelDir) -> Result<Self::Executor, String> {
        let dev = open_qwen4(Self::DEVICES[0], kernels, QWEN4_PROFILE)?;
        let exec = Qwen4CudaExecutor::new(dev, &self.model, self.config).map_err(|e| e.to_string());
        drop(gpus);
        exec
    }
}

/// Muse Glimmer 1.5 on one GPU, in [`MUSE_PROFILE`], with its drafter if it drafts.
pub struct Muse {
    model: Arc<MuseModel>,
    drafter: Option<MuseDrafter>,
    sizing: Sizing,
    config: MuseCudaExecutorConfig,
}

impl Muse {
    /// What the executor is built with.
    pub fn config(&self) -> &MuseCudaExecutorConfig {
        &self.config
    }
}

impl CudaBoot for Muse {
    type Executor = MuseCudaExecutor<eidola_engine_cuda::muse::cuda::CudaDevice>;
    const DEVICES: &'static [usize] = &[DEVICE_ORDINAL];

    fn configure(
        model: &LoadedModel,
        sizing: &Sizing,
        cache: &CacheConfig,
        settings: &CudaSettings,
    ) -> Result<Self, BootError> {
        let [budget] = crate::device_budgets(model.architecture(), settings.kv_device_bytes)?;
        let Served::Muse { model: muse } = model.served() else {
            return Err(BootError("the loaded model is not a Muse model".into()));
        };
        eidola_engine_cuda::muse::executor::check_supported(muse).map_err(refused)?;
        let drafter = model.muse_drafter(muse)?;
        let config = muse_config(
            muse.config(),
            drafter.as_ref().map(MuseDrafter::config),
            sizing,
            settings.draft_steps,
            cache,
            budget,
            settings.kv_host_bytes,
            settings.graphs,
            model.sampleable_vocab_size(),
        )?;
        Ok(Muse {
            model: muse.clone(),
            drafter,
            sizing: *sizing,
            config,
        })
    }

    /// The budget beside the weights and the executor's working memory.
    fn admit(&self, gpus: &[Gpu], settings: &CudaSettings) -> Result<(), BootError> {
        let drafter = self.drafter.as_ref().map(MuseDrafter::config);
        let dims = muse_dims(self.model.config(), drafter);
        for (gpu, &budget) in gpus.iter().zip(settings.kv_device_bytes.as_slice()) {
            check_muse_device(
                &dims,
                &self.sizing,
                budget,
                gpu.info().total_mem_bytes as u64,
            )?;
        }
        Ok(())
    }

    fn log(&self, device: &DeviceReport) {
        let c = &self.config;
        tracing::info!(
            device = %device.name,
            compute_capability = %device.compute_capability,
            kv_blocks = c.num_blocks,
            window_kv_blocks = c.window_blocks,
            host_kv_blocks = c.host_blocks,
            window_host_kv_blocks = c.window_host_blocks,
            draft_tokens = c.draft_tokens,
            draft_steps = c.draft_steps.is_some(),
            cuda_graphs = c.graphs.as_str(),
            profile = MUSE_PROFILE.name(),
            "loading the model onto the device"
        );
    }

    fn build(self, gpus: Vec<Gpu>, kernels: &KernelDir) -> Result<Self::Executor, String> {
        let dev = eidola_engine_cuda::muse::cuda::CudaDevice::open(
            Self::DEVICES[0],
            kernels,
            MUSE_PROFILE,
        )
        .map_err(|e| e.to_string())?;
        let exec = MuseCudaExecutor::new(dev, &self.model, self.drafter.as_ref(), self.config)
            .map_err(|e| e.to_string());
        drop(gpus);
        exec
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every model's boot asks the driver for its own number of GPUs, one-GPU models
    /// included, and a state other than production is refused whatever the count.
    #[test]
    fn a_required_cc_state_covers_every_device_of_the_model() {
        let on = CcState::REQUIRED;
        let ask = |devices, state, reported| {
            require_gpu_cc(GpuCc::Required, devices, || Ok((state, reported)))
        };
        for devices in [
            Mimo::DEVICES,
            DeepSeek::DEVICES,
            Qwen::DEVICES,
            Qwen4::DEVICES,
            Muse::DEVICES,
        ] {
            let n = devices.len() as u32;
            assert_eq!(ask(n, on, n).map_err(|e| e.0), Ok(()));
            assert_eq!(ask(n, on, n + 1).map_err(|e| e.0), Ok(()));
            let e = ask(n, on, n - 1).unwrap_err().0;
            assert!(
                e.contains(env::GPU_CC)
                    && e.contains(&format!(
                        "runs on {n} GPUs, and the driver reports {}",
                        n - 1
                    )),
                "{e}"
            );
            for off in [
                CcState {
                    cc_feature: 0,
                    ..on
                },
                CcState {
                    devtools_mode: 1,
                    ..on
                },
                CcState {
                    environment: 1,
                    ..on
                },
                CcState {
                    ready_state: 0,
                    ..on
                },
            ] {
                assert!(ask(n, off, n).is_err(), "{off:?}");
            }
        }
    }

    /// A driver that cannot be asked is a refusal; `not-required` does not ask it.
    #[test]
    fn an_unanswered_cc_query_is_refused_only_where_it_is_required() {
        let e = require_gpu_cc(GpuCc::Required, 1, || Err("no NVML".into())).unwrap_err();
        assert!(e.0.contains("no NVML"), "{}", e.0);
        assert!(require_gpu_cc(GpuCc::NotRequired, 1, || panic!("the driver was asked")).is_ok());
    }
}
