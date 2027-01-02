//! What a configuration allocates on its device and in host memory, and
//! whether a machine holds it ([`check_fits`]). A sizing aid: no pin check
//! reads it. The formulas are the engine's own allocations, bounded from
//! above, which `eidola-server-engine`'s tests hold them to; each memory model
//! has its own module.

use super::*;

mod hybrid;
mod pooled;
mod shared_windows;
mod sparse_moe;
mod windowed;

pub use hybrid::*;
pub use pooled::*;
pub use shared_windows::*;
pub use sparse_moe::*;
pub use windowed::*;

#[cfg(test)]
mod tests;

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

/// Device memory the CUDA executor takes beside its weights and KV pools,
/// bounded from above, for a model of shape `shape`:
/// [`DEVICE_FIXED_RESERVE_BYTES`], and by its memory model the step's scratch,
/// what each seat keeps, the device block tables and the RoPE tables
/// (`windowed_reserve_bytes`, `pooled_reserve_bytes`, `recurrent_reserve_bytes`,
/// `sparse_moe_reserve_bytes`, `shared_windows_reserve_bytes`). Saturates.
pub fn cuda_device_reserve_bytes(shape: &Shape, sizing: &Sizing) -> u64 {
    DEVICE_FIXED_RESERVE_BYTES.saturating_add(match &shape.memory {
        MemoryModel::Windowed(dims) => windowed_reserve_bytes(dims, sizing),
        MemoryModel::Pooled(dims) => pooled_reserve_bytes(dims, sizing),
        MemoryModel::Hybrid(dims) => recurrent_reserve_bytes(dims, sizing),
        MemoryModel::SparseMoe(dims) => sparse_moe_reserve_bytes(dims, sizing),
        MemoryModel::SharedWindows(dims) => shared_windows_reserve_bytes(dims, sizing),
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

/// The weights a device holds as its executor loads them for `sizing`, where
/// its shape bounds them: [`PooledDims::weights_bytes`], less
/// [`PooledDims::drafter_weights_bytes`] when the executor does not draft, or
/// [`SharedWindowDims::weights_bytes`]. `None` for a model whose pack is all its one device holds
/// ([`artifact_data_bytes`]).
pub fn device_weights_bytes(shape: &Shape, sizing: &Sizing) -> Option<u64> {
    match &shape.memory {
        MemoryModel::Pooled(dims) => Some(if sizing.draft_tokens > 0 {
            dims.weights_bytes
        } else {
            dims.weights_bytes
                .saturating_sub(dims.drafter_weights_bytes)
        }),
        MemoryModel::SharedWindows(dims) => Some(dims.weights_bytes(sizing.draft_tokens > 0)),
        MemoryModel::Windowed(_) | MemoryModel::Hybrid(_) | MemoryModel::SparseMoe(_) => None,
    }
}

/// KV groups an executor keeps block tables for, host mirror and device
/// copy alike: MiMo's global and sliding target groups, and with
/// `DRAFT_TOKENS` > 0 the drafter's. The node refuses to boot an executor
/// that reports another count (`cuda::derive_kv_blocks` in
/// `eidola-server-engine`), so the memory bounds below cannot undercount it.
pub fn kv_groups(draft_tokens: u32) -> u64 {
    if draft_tokens > 0 { 3 } else { 2 }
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
/// - **Shared windows** (`cuda::derive_muse_pools`, [`shared_windows_device_pools`]):
///   the [`shared_windows_pools_bytes`] of ⌈`MAX_MODEL_LEN` / `B`⌉ + 1 global blocks.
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
        MemoryModel::SharedWindows(dims) => shared_windows_pools_bytes(dims, sizing, cache, blocks),
    }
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
/// - **Shared windows**: the tier is split by conversation too
///   ([`shared_windows_host_pools`]): its least is one conversation of
///   [`POSITIONS_PER_WINDOW_SET`] positions.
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
        MemoryModel::SharedWindows(dims) => shared_windows_host_bytes(
            SharedWindowBlockBytes::of(dims, sizing),
            dims,
            sizing,
            shared_windows_least_host_blocks(sizing),
        ),
    }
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
        MemoryModel::SharedWindows(dims) => {
            let block = SharedWindowBlockBytes::of(dims, sizing);
            blocks
                .saturating_mul(block.global)
                .saturating_add(
                    shared_window_blocks(dims, sizing, cache, blocks)
                        .saturating_mul(block.windows()),
                )
                .saturating_mul(2)
        }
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
/// - A split device's weights are bounded by its [`PooledDims::weights_bytes`],
///   which together must cover the pack. A model on one device counts what
///   [`device_weights_bytes`] says, or, where its shape does not say, the whole
///   pack, whether the node loads every file of it or not.
/// - A non-zero host tier holds the least host pools of every device
///   ([`cuda_kv_host_min_bytes`]).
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
            _ if n == 1 => (
                pack_bytes,
                device_weights_bytes(shape, sizing).unwrap_or(pack_bytes),
            ),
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
            "{} ({kv_host_bytes}) is less than the {host_needed} bytes its host pools need at \
             their smallest; 0 is no host tier",
            env::KV_HOST_BYTES
        ));
    }
    Ok(())
}
