//! The model architectures the engine knows, and the numbers each one fixes.
//!
//! A model in the catalog (`models/` at the workspace root) names one
//! [`Architecture`], and an engine deployment's `deployment.json` names the
//! architecture of the weights it serves. Everything about a deployment that
//! depends on the model's shape (KV bytes per position, the sliding window,
//! the drafter's layers, the executor's per-token scratch) is read through
//! [`Architecture::devices`], never from a free constant, so adding a model
//! family is adding a variant and the [`Shape`] of each device it runs on.
//!
//! An architecture runs on one GPU or is split across several, each device
//! holding its own layers, KV pools and weights: [`Architecture::devices`]
//! lists one [`Shape`] per device, in device order.
//!
//! An architecture is **implemented** when the engine can serve it: its
//! shapes are known here and the engine crates load and run it. A variant
//! that is not implemented is a deliberate stub: [`Architecture::devices`]
//! panics for it, and the gateway's build refuses any catalog row or engine
//! deployment that names it, so a stub can be written down before its engine
//! work lands without anything being able to serve it.
//!
//! Adding a model family:
//!
//! 1. add the variant, with its [`name`](Architecture::name) (the spelling
//!    the catalog and `deployment.json` use) and a stub `devices` arm;
//! 2. implement it in the engine crates (`eidola-engine-model`'s config and
//!    loader, the CUDA executor's support check and kernels);
//! 3. replace the stub with its devices' [`Shape`]s, derived from the
//!    engine's own layouts (a [`MemoryModel`] of its own when none of these
//!    is how its executors lay memory out), and return `true` from [`is_implemented`]
//!    (Architecture::is_implemented).

use crate::engine_deployment::Executor;

/// The widest draft a deployment on the `cpu` executor may configure.
const CPU_DRAFT_TOKENS: u32 = 8;

/// A model architecture, as the catalog and deployments name it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Architecture {
    /// MiMo-V2.6-Flash: 9 global and 39 sliding attention layers, three MTP
    /// layers, the architecture the engine serves.
    MimoV26Flash,
    /// MiMo-V2.6-Pro. **Not implemented**: a stub, so the pattern for adding
    /// a model family is in the tree. Its shapes, loader and kernels do not
    /// exist yet, and nothing may name it in a catalog row or a deployment.
    MimoV26Pro,
    /// DeepSeek-V4.1-Flash, text only: 40 layers split across two GPUs, the
    /// first 20 with the embedding on device 0 and the rest with the head and
    /// the drafter on device 1.
    DeepSeekV41Flash,
    /// Qwen3.8-27B, text only: a dense model of 48 Gated DeltaNet and 16
    /// gated full-attention layers, with one MTP layer, on one GPU.
    Qwen38Dense27B,
    /// Qwen3.5-2B, text only: Qwen3.8-27B's architecture at 24 layers (18
    /// Gated DeltaNet, 6 gated full attention) of hidden size 2,048, with one
    /// MTP layer; BF16 weights and a head tied to the embedding. Served by the
    /// CPU executor.
    Qwen35Dense2B,
    /// Qwen3.5-0.8B: Qwen3.5-2B's layers at hidden size 1,024.
    Qwen35Dense08B,
    /// Qwen4-35B-A3B, text only: 30 Gated DeltaNet and 10 sparse-attention
    /// layers, each with a mixture of 256 experts, four residual streams, a
    /// hashed n-gram embedding and one MTP layer, on one GPU.
    Qwen4Moe35BA3B,
    /// Muse Glimmer 1.5 30B, text only: a dense model of 13 global and 39
    /// sliding attention layers, with a drafter that is a model of its own.
    MuseGlimmer15Dense30B,
}

impl Architecture {
    /// Every architecture, implemented or not.
    pub const ALL: [Architecture; 8] = [
        Architecture::MimoV26Flash,
        Architecture::MimoV26Pro,
        Architecture::DeepSeekV41Flash,
        Architecture::Qwen38Dense27B,
        Architecture::Qwen35Dense2B,
        Architecture::Qwen35Dense08B,
        Architecture::Qwen4Moe35BA3B,
        Architecture::MuseGlimmer15Dense30B,
    ];

    /// The spelling the catalog and `deployment.json` use.
    pub const fn name(self) -> &'static str {
        match self {
            Architecture::MimoV26Flash => "MimoV26Flash",
            Architecture::MimoV26Pro => "MimoV26Pro",
            Architecture::DeepSeekV41Flash => "DeepSeekV41Flash",
            Architecture::Qwen38Dense27B => "Qwen38Dense27B",
            Architecture::Qwen35Dense2B => "Qwen35Dense2B",
            Architecture::Qwen35Dense08B => "Qwen35Dense08B",
            Architecture::Qwen4Moe35BA3B => "Qwen4Moe35BA3B",
            Architecture::MuseGlimmer15Dense30B => "MuseGlimmer15Dense30B",
        }
    }

    /// The architecture spelled `name`, if there is one.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|a| a.name() == name)
    }

    /// Whether the engine can serve this architecture: its [`Shape`] is
    /// known and the engine crates run it.
    pub const fn is_implemented(self) -> bool {
        match self {
            Architecture::MimoV26Flash => true,
            Architecture::MimoV26Pro => false,
            Architecture::DeepSeekV41Flash => true,
            Architecture::Qwen38Dense27B => true,
            Architecture::Qwen35Dense2B => true,
            Architecture::Qwen35Dense08B => true,
            Architecture::Qwen4Moe35BA3B => true,
            Architecture::MuseGlimmer15Dense30B => true,
        }
    }

    /// The numbers this architecture fixes on each device it runs on, in
    /// device order: one [`Shape`] for a model on one GPU, one per GPU for a
    /// model split across several.
    ///
    /// # Panics
    ///
    /// For an architecture that is not [implemented](Self::is_implemented).
    /// Every reader of a configuration checks that first and refuses, so
    /// reaching the panic is a missing check.
    pub fn devices(self) -> &'static [Shape] {
        match self {
            Architecture::MimoV26Flash => core::slice::from_ref(&MIMO_V26_FLASH),
            Architecture::MimoV26Pro => unimplemented!(
                "MiMo-V2.6-Pro: its KV layout, drafter, executor scratch and kernels are not \
                 implemented; nothing may name this architecture yet"
            ),
            Architecture::DeepSeekV41Flash => &DEEPSEEK_V41_FLASH,
            Architecture::Qwen38Dense27B => core::slice::from_ref(&QWEN38_DENSE_27B),
            Architecture::Qwen35Dense2B => core::slice::from_ref(&QWEN35_DENSE_2B),
            Architecture::Qwen35Dense08B => core::slice::from_ref(&QWEN35_DENSE_08B),
            Architecture::Qwen4Moe35BA3B => core::slice::from_ref(&QWEN4_MOE_35B_A3B),
            Architecture::MuseGlimmer15Dense30B => {
                core::slice::from_ref(&MUSE_GLIMMER_15_DENSE_30B)
            }
        }
    }

    /// The widest draft the CUDA executor can run for this architecture: the
    /// most [`Shape::mtp_layers`] any of its devices holds.
    pub fn mtp_layers(self) -> u32 {
        self.devices()
            .iter()
            .map(|d| d.mtp_layers)
            .max()
            .unwrap_or(0)
    }

    /// The widest draft a deployment of this architecture may configure on
    /// `executor`: on `cuda` what its [`Shape::mtp_layers`] draft, on `cpu` 8
    /// for every one (the node refuses more than the loaded model can draft).
    pub fn max_draft_tokens(self, executor: Executor) -> u32 {
        match executor {
            Executor::Cpu => CPU_DRAFT_TOKENS,
            Executor::Cuda => self.mtp_layers(),
        }
    }

    /// Whether a deployment of this architecture may have its draft width
    /// follow the load (`engine_deployment::env::DRAFT_STEPS`): only where its
    /// executor runs every width of the steps and is tested across them.
    pub const fn draft_follows_load(self) -> bool {
        match self {
            Architecture::MimoV26Flash
            | Architecture::MimoV26Pro
            | Architecture::DeepSeekV41Flash
            | Architecture::Qwen38Dense27B
            | Architecture::Qwen35Dense2B
            | Architecture::Qwen35Dense08B
            | Architecture::Qwen4Moe35BA3B => false,
            Architecture::MuseGlimmer15Dense30B => true,
        }
    }

    /// Whether this architecture's drafter is a model of its own, whose weights a
    /// deployment that drafts mounts as a second pack and names beside the model's
    /// (`engine_deployment::env::DRAFTER_DIR`), rather than layers of the model's
    /// checkpoint.
    pub const fn drafter_is_a_pack(self) -> bool {
        match self {
            Architecture::MimoV26Flash
            | Architecture::MimoV26Pro
            | Architecture::DeepSeekV41Flash
            | Architecture::Qwen38Dense27B
            | Architecture::Qwen35Dense2B
            | Architecture::Qwen35Dense08B
            | Architecture::Qwen4Moe35BA3B => false,
            Architecture::MuseGlimmer15Dense30B => true,
        }
    }
}

impl core::fmt::Display for Architecture {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.name())
    }
}

/// The numbers an architecture fixes for what a deployment allocates on one
/// device (`engine_deployment::check_fits` and the bounds it is built from).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    /// The widest draft the CUDA executor serves: the MTP layers the
    /// checkpoint ships where each serves one draft depth (MiMo-V2.6's), or
    /// the width chosen for a drafter that runs more (DeepSeek-V4.1's slots,
    /// Qwen3.8's one layer run on its own output, Muse Glimmer 1.5's block).
    pub mtp_layers: u32,
    /// The most host bytes a live response's output keeps per token of output:
    /// its reading (`eidola-server-engine`'s `pipeline::Decoder` over this
    /// architecture's chat format and tokenizer: a tool call's text until the
    /// call closes, and the texts a continuation is checked against) and the
    /// events that give it out, every copy counted while it is made (a closed
    /// call's text, its arguments and the chunk queued for its frames), with
    /// buffers' growth. Measured by that crate's `tests/live_memory.rs` over
    /// the costliest tokens of the tokenizer in plain text, reasoning, a call
    /// closed and a call cut off, at a buffer's doubling: every architecture's
    /// worst is a closed call of its 128-byte token, 896.9 bytes a token, and
    /// 992 leaves over 10% margin.
    pub output_bytes_per_token: u64,
    /// How its executors lay memory out, and the dimensions they count from.
    pub memory: MemoryModel,
}

/// How an architecture's executors lay out a device's KV, states and scratch.
/// Each has its own rules in `engine_deployment`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryModel {
    /// A global and a sliding KV pool, each sized by its own rule (MiMo-V2.6).
    Windowed(WindowedDims),
    /// One block count for every bank group and one for every window group
    /// (DeepSeek-V4.1).
    Pooled(PooledDims),
    /// Full-attention KV beside a pool of DeltaNet states (Qwen3.8, Qwen3.5).
    Hybrid(HybridDims),
    /// Sparse-attention KV beside a pool of DeltaNet states (Qwen4).
    SparseMoe(SparseMoeDims),
    /// A global KV pool beside pools of wide windows, which hold what running sequences
    /// need and share the rest among cached conversations (Muse Glimmer 1.5).
    SharedWindows(SharedWindowDims),
}

/// The dimensions of a dense model of global and sliding attention layers whose drafter
/// drafts a block at a time from the target's streams (Muse Glimmer 1.5 with its
/// DFlash2 drafter), as the CUDA executor (`eidola-engine-cuda`'s `MuseCudaExecutor`)
/// lays its memory out from them. `eidola-server-engine`'s `cuda::tests` hold the byte
/// counts to that executor's allocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SharedWindowDims {
    pub hidden: u64,
    pub intermediate: u64,
    /// Rows of the embedding and the head.
    pub vocab: u64,
    pub global_layers: u64,
    pub sliding_layers: u64,
    /// Positions a windowed query sees, its own included; the drafter's layers the same.
    pub window: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub drafter: BlockDrafterDims,
}

/// The dimensions of a drafter that drafts a block at a time, of its target's hidden
/// size, vocabulary, head width and window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockDrafterDims {
    pub intermediate: u64,
    pub layers: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    /// The target layers whose streams its context is made from.
    pub target_layers: u64,
    /// Rows its convolutions read, and the channels that share a coefficient.
    pub conv_taps: u64,
    pub conv_group: u64,
    /// The width of its candidates' path scores, and the candidates a row.
    pub rank: u64,
    pub top: u64,
    /// Rows of a block, the anchor's among them.
    pub block: u64,
}

impl BlockDrafterDims {
    /// No drafter: for a model that runs without one.
    pub const NONE: BlockDrafterDims = BlockDrafterDims {
        intermediate: 0,
        layers: 0,
        q_heads: 0,
        kv_heads: 0,
        target_layers: 0,
        conv_taps: 0,
        conv_group: 1,
        rank: 0,
        top: 0,
        block: 0,
    };
}

impl SharedWindowDims {
    /// KV bytes of one position of `layers` layers of `heads` KV heads, BF16.
    const fn kv_bytes(&self, layers: u64, heads: u64) -> u64 {
        layers * 2 * heads * self.head_dim * 2
    }

    /// The global layers' KV bytes per position.
    pub const fn global_kv_bytes_per_position(&self) -> u64 {
        self.kv_bytes(self.global_layers, self.kv_heads)
    }

    /// The sliding layers' KV bytes per position.
    pub const fn sliding_kv_bytes_per_position(&self) -> u64 {
        self.kv_bytes(self.sliding_layers, self.kv_heads)
    }

    /// The drafter's KV bytes per position.
    pub const fn drafter_kv_bytes_per_position(&self) -> u64 {
        self.kv_bytes(self.drafter.layers, self.drafter.kv_heads)
    }

    /// Rotation table bytes per position: BF16 cosines and sines of half a head.
    pub const fn rope_bytes_per_position(&self) -> u64 {
        2 * (self.head_dim / 2) * 2
    }

    /// Coefficients a row of the drafter's convolutions takes.
    pub const fn drafter_coefficients(&self) -> u64 {
        2 * self.drafter.conv_taps * (self.hidden / self.drafter.conv_group)
    }

    /// Device bytes of the weights, and of the drafter's when `drafting`. They are more
    /// than the packs hold: the attention of both models and all of the drafter's
    /// projections are stored in NVFP4 and widened to BF16 on the device.
    pub const fn weights_bytes(&self, drafting: bool) -> u64 {
        let (h, v) = (self.hidden, self.vocab);
        let (qw, kw) = (self.q_heads * self.head_dim, self.kv_heads * self.head_dim);
        let layer = 4 * h * 4
            + (2 * qw + 2 * kw) * h * 2
            + qw * h * 2
            + nvfp4_bytes(2 * self.intermediate, h)
            + nvfp4_bytes(h, self.intermediate);
        // The embedding with its two placeholders' rows, the head, the last norm and a
        // norm of ones.
        let target = (self.global_layers + self.sliding_layers) * layer
            + (v + 2) * h * 2
            + v * h * 2
            + 2 * h * 4;
        if !drafting {
            return target;
        }
        let d = &self.drafter;
        let (qw, kw) = (d.q_heads * self.head_dim, d.kv_heads * self.head_dim);
        let conv = 2 * d.conv_taps * h * 4 + self.drafter_coefficients() * h * 2;
        let layer = 2 * h * 4
            + 2 * self.head_dim * 4
            + (2 * qw + 2 * kw) * h * 2
            + 3 * d.intermediate * h * 2
            + 2 * conv;
        target
            + d.layers * layer
            + d.target_layers * h * h * 2
            + 2 * h * 4
            + d.rank * h * 2
            + 2 * v * d.rank * 2
    }
}

/// Device bytes of an NVFP4 matrix: half a byte a value, and a byte of scale for each 16,
/// in chunks of 512 that hold 128 rows by 64 columns.
pub(crate) const fn nvfp4_bytes(rows: u64, cols: u64) -> u64 {
    rows * cols / 2 + nvfp4_scale_bytes(rows, cols)
}

/// The scales' part of [`nvfp4_bytes`].
pub(crate) const fn nvfp4_scale_bytes(rows: u64, cols: u64) -> u64 {
    rows.div_ceil(128) * cols.div_ceil(64) * 512
}

/// The sizes of a model with global and sliding attention layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowedDims {
    /// KV-cache bytes per position of the global attention layers.
    pub global_kv_bytes_per_position: u64,
    /// KV-cache bytes per position of the sliding attention layers.
    pub sliding_kv_bytes_per_position: u64,
    /// Positions a sliding layer sees.
    pub sliding_window: u64,
    /// Drafter KV bytes per position for each draft depth (one MTP layer).
    pub drafter_kv_bytes_per_position_per_depth: u64,
    /// Drafter boundary-tap bytes per block for each draft depth: one chain
    /// level of the hidden size, in f32.
    pub drafter_tap_bytes_per_depth: u64,
    /// Bytes of one row of the hidden size in f32 (the drafter's per-seat
    /// state rows).
    pub hidden_row_bytes: u64,
    /// Device scratch per token a step may hold (`MAX_BATCHED_TOKENS`).
    pub step_token_device_bytes: u64,
    /// The expert scratch held whatever the step.
    pub expert_floor_device_bytes: u64,
    /// Device memory per sampler row.
    pub sampler_row_device_bytes: u64,
    /// Device bytes of one split-attention partial row.
    pub split_partial_row_bytes: u64,
    /// RoPE table bytes per position (`MAX_MODEL_LEN`).
    pub rope_bytes_per_position: u64,
}

/// The sizes of one device of a model whose executor gives every bank group of
/// every device one block count and every window group another.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PooledDims {
    /// This device's groups, in the executor's block layout.
    pub kv_groups: &'static [UniformKvGroup],
    /// The most positions before a row's own that a window group holds for it.
    pub sliding_window: u64,
    pub step_scratch: StepScratch,
    /// RoPE table bytes per position (`MAX_MODEL_LEN`).
    pub rope_bytes_per_position: u64,
    /// The weights this device holds, bounded from above.
    pub weights_bytes: u64,
    /// Of [`PooledDims::weights_bytes`], the drafter's, which an executor that
    /// does not draft never loads (bounded from below, so the weights without
    /// it stay bounded from above); 0 where the drafter is elsewhere.
    pub drafter_weights_bytes: u64,
}

/// f32 values a row of a recurrent model's split FP8 GEMMs' partial sums takes at
/// most (`eidola-engine-cuda`'s `qwen::kernels::split_width`): a GEMM splits K into
/// `s` ranges only while its `s` ranges' 128-output tiles fit 148 CTAs, so `s · n`
/// is at most 148 · 128.
pub const SPLIT_PARTIAL_FLOATS: u64 = 148 * 128;

/// The dimensions of a dense hybrid of Gated DeltaNet and gated
/// full-attention layers with one MTP layer (Qwen3.8's), as the CUDA
/// executor (`eidola-engine-cuda`'s `QwenCudaExecutor`) lays its memory out
/// from them. Every byte count below is that executor's own, which
/// `eidola-server-engine`'s `cuda::tests` hold to its allocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HybridDims {
    pub hidden: u64,
    pub intermediate: u64,
    /// Rows of the embedding and the head.
    pub vocab: u64,
    pub attention_layers: u64,
    pub deltanet_layers: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    /// Dimensions of each head that carry the rotary position.
    pub rotary: u64,
    pub k_heads: u64,
    pub v_heads: u64,
    pub k_dim: u64,
    pub v_dim: u64,
}

impl HybridDims {
    const fn key_dim(&self) -> u64 {
        self.k_heads * self.k_dim
    }

    const fn value_dim(&self) -> u64 {
        self.v_heads * self.v_dim
    }

    /// The DeltaNet's convolved width: queries, keys and values.
    const fn conv_dim(&self) -> u64 {
        2 * self.key_dim() + self.value_dim()
    }

    const fn q_width(&self) -> u64 {
        self.q_heads * self.head_dim
    }

    const fn kv_width(&self) -> u64 {
        self.kv_heads * self.head_dim
    }

    /// Target KV bytes per position: BF16 K and V of every attention layer.
    pub const fn kv_bytes_per_position(&self) -> u64 {
        self.attention_layers * 2 * self.kv_width() * 2
    }

    /// The drafter's KV bytes per position: its one attention layer.
    pub const fn drafter_kv_bytes_per_position(&self) -> u64 {
        2 * self.kv_width() * 2
    }

    /// A drafter block's boundary tap: one BF16 row of the hidden size.
    pub const fn tap_bytes(&self) -> u64 {
        self.hidden * 2
    }

    /// Device bytes of one state buffer: every DeltaNet layer's convolution
    /// history (three inputs of the convolved width) and state matrix, f32,
    /// then a 4-byte tag, padded to a whole number of convolution rows
    /// (`4 × conv_dim` bytes) at a multiple of 256, as the executor strides
    /// its images. A seat's live image is one more of the same.
    pub const fn state_image_bytes(&self) -> u64 {
        let data =
            self.deltanet_layers * (3 * self.conv_dim() + self.v_heads * self.k_dim * self.v_dim);
        let row = self.conv_dim() * 4;
        let stride = lcm(256, row);
        (data * 4 + 4).div_ceil(stride) * stride
    }

    /// Device bytes one position of a seat's tail takes: every DeltaNet
    /// layer's convolved inputs, decay and write strength, f32.
    pub const fn tail_bytes_per_position(&self) -> u64 {
        self.deltanet_layers * (self.conv_dim() + 2 * self.v_heads) * 4
    }

    /// One kept normed state of a seat: a BF16 row of the hidden size.
    pub const fn kept_row_bytes(&self) -> u64 {
        self.hidden * 2
    }

    /// RoPE table bytes per position: f32 cosines and sines of the rotary
    /// dimensions.
    pub const fn rope_bytes_per_position(&self) -> u64 {
        2 * self.rotary * 4
    }

    /// The widest input of an FP8 linear: the quantiser's scratch width.
    pub const fn widest_input(&self) -> u64 {
        let mut k = self.hidden;
        if self.intermediate > k {
            k = self.intermediate;
        }
        if self.q_width() > k {
            k = self.q_width();
        }
        if self.value_dim() > k {
            k = self.value_dim();
        }
        k
    }

    /// The step program's scratch per row of its widest forward (the
    /// executor's `program::alloc_scratch`): the residual stream and its
    /// three working rows; the quantised input and its scales; the split FP8
    /// GEMMs' partial sums ([`SPLIT_PARTIAL_FLOATS`], a bound); the MLP's
    /// gate, up and gated rows; the DeltaNet's projections, gated norm,
    /// widened inputs, decay and write rows and output rows; the attention's
    /// gated query, K, V, normed query and key, output and gated output; and
    /// the drafter's embedding, hidden, concatenation, residual and normed
    /// rows.
    pub const fn program_row_bytes(&self) -> u64 {
        let (h, cd, vd, vh) = (self.hidden, self.conv_dim(), self.value_dim(), self.v_heads);
        let (qw, kvw) = (self.q_width(), self.kv_width());
        let k = self.widest_input();
        4 * h * 2
            + k
            + k / 128 * 4
            + SPLIT_PARTIAL_FLOATS * 4
            + 3 * self.intermediate * 2
            + cd * 2
            + vd * 2
            + 2 * vh * 2
            + vd * 2
            + cd * 4
            + 2 * vh * 4
            + vd * 4
            + 2 * qw * 2
            + 3 * kvw * 2
            + 3 * qw * 2
            + 4 * h * 2
            + 2 * h * 2
    }

    /// The DeltaNet's staging per staged position (a row's new positions and
    /// the kept ones it folds first): decay and write inputs, queries, keys,
    /// values, both gates and the output, f32.
    pub const fn staged_position_bytes(&self) -> u64 {
        let v = self.value_dim();
        2 * self.v_heads * 4 + 2 * self.key_dim() * 4 + v * 4 + 2 * self.v_heads * 4 + v * 4
    }

    /// One convolution input row of the staging, f32.
    pub const fn conv_row_bytes(&self) -> u64 {
        self.conv_dim() * 4
    }

    /// One FA2 partial row: every query head's BF16 output and f32
    /// log-sum-exp.
    pub const fn partial_row_bytes(&self) -> u64 {
        self.q_heads * (self.head_dim * 2 + 4)
    }

    /// The rows of the stacked DeltaNet `a` and `b` weight: `2 × v_heads`,
    /// to a multiple of 8.
    pub const fn ab_rows(&self) -> u64 {
        (2 * self.v_heads).next_multiple_of(8)
    }

    /// The decay and write rows' bytes, f32.
    pub const fn ab_row_bytes(&self) -> u64 {
        2 * self.v_heads * 4
    }

    pub const fn value_row_bytes(&self) -> u64 {
        self.value_dim() * 4
    }
}

/// The least common multiple of two positive numbers.
const fn lcm(a: u64, b: u64) -> u64 {
    let (mut x, mut y) = (a, b);
    while y != 0 {
        let t = x % y;
        x = y;
        y = t;
    }
    a / x * b
}

/// A device's step scratch, as an executor sizes it beside its weights and KV
/// (`eidola-engine-cuda`'s `deepseek::model::Scratch` and `DraftScratch`, the
/// pooled sources' open entries): `engine_deployment::cuda_device_reserve_bytes`
/// reads it. The byte counts are the executor's own,
/// held to its allocations by `eidola-server-engine`'s `cuda::tests`.
///
/// A step's **rows** are `MAX_BATCHED_TOKENS`, or with drafting
/// `MAX_SEQS × draft_slots` when that is more (a draft pass computes every
/// slot of every drafting row). The scratch is then:
/// - per row, `row_bytes`, with drafting `draft_row_bytes` more, and the
///   indexer's scores and candidate mask over every visible entry of a
///   `MAX_MODEL_LEN` sequence: `2 × (MAX_MODEL_LEN / index_ratio + 1)` bytes
///   of scores and a mask word per 32 candidate blocks of `candidate_entries`
///   entries (`engine_deployment::index_scratch_row_bytes`), which is what
///   grows with step tokens × context;
/// - per seat, `seat_bytes`, `per_draft_seat_bytes` per drafted token and,
///   with drafting, `drafting_seat_bytes`;
/// - `fixed_bytes`, which bounds the few allocations of no row or seat.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepScratch {
    pub row_bytes: u64,
    pub draft_row_bytes: u64,
    /// Positions per index-score entry: the pooling ratio of the bank this
    /// device's indexer scores.
    pub index_ratio: u64,
    /// Entries per candidate block the mask has a bit for.
    pub candidate_entries: u64,
    pub seat_bytes: u64,
    pub per_draft_seat_bytes: u64,
    pub drafting_seat_bytes: u64,
    /// The drafter's slots, every one computed for every drafting row.
    pub draft_slots: u64,
    pub fixed_bytes: u64,
}

/// One KV group of an executor whose bank groups all hold one number of
/// blocks and whose window groups all hold another
/// ([`PooledDims::kv_groups`]). A block of it is `layers` layers of
/// `KV_BLOCK_SIZE / ratio` entries of `entry_bytes` each, padded to 16 bytes
/// (`eidola-engine-cuda`'s `deepseek::kv::GroupGeometry::block_bytes`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UniformKvGroup {
    pub layers: u64,
    /// Positions per entry (the pooling ratio; 1 for a group of one entry
    /// per position).
    pub ratio: u64,
    /// Bytes of one entry of one layer.
    pub entry_bytes: u64,
    /// A sliding-window group, whose pool holds running sequences' live
    /// windows and the windows retained at hit points
    /// (`engine_deployment::uniform_kv_window_blocks`); otherwise a bank
    /// (full attention), whose pool holds whole sequences.
    pub window: bool,
    /// The drafter's group: present only when drafting (`DRAFT_TOKENS` > 0),
    /// and the same size at every draft width.
    pub drafter: bool,
}

/// MiMo-V2.6-Flash's sizes (`eidola-engine-cuda` `support`, `kv`,
/// `model::ScratchSizes`, `attention`, the sampler).
pub const MIMO_V26_FLASH_DIMS: WindowedDims = WindowedDims {
    // 9 global layers of 4 KV heads, each head 192 K + 128 V dims, bf16.
    global_kv_bytes_per_position: 9 * 4 * (192 + 128) * 2,
    // 39 sliding layers of 8 KV heads, each head 192 K + 128 V dims, bf16.
    sliding_kv_bytes_per_position: 39 * 8 * (192 + 128) * 2,
    // `support::WINDOW`.
    sliding_window: 128,
    // One MTP layer: 8 KV heads of 192 K + 128 V dims, bf16
    // (`kv::GroupGeometry`, planar layout).
    drafter_kv_bytes_per_position_per_depth: 8 * (192 + 128) * 2,
    // One chain level of the hidden size (4,096) in f32.
    drafter_tap_bytes_per_depth: 4096 * 4,
    hidden_row_bytes: 4096 * 4,
    // The f32 logits row (152,576 × 4 bytes), the residual stream and its
    // projections, the quantized activations, Q, K, V and attention output,
    // the dense FFN, and eight expert rows of 22,580 bytes each, about
    // 1.03 MB in all, rounded up to 1.25 MiB.
    step_token_device_bytes: 5 << 18,
    // The expert layout's padding (up to 127 rows for each of the 256
    // experts, and a block's rounding), bounded by 65,536 rows of at most
    // 24 KiB.
    expert_floor_device_bytes: 65_536 * (24 << 10),
    // The f64 distribution over at most the head's 152,576 ids (1,220,608
    // bytes) and the row's buffers, rounded up to 1.25 MiB.
    sampler_row_device_bytes: 5 << 18,
    // 64 query heads, each a BF16 output of 128 and an f32 log-sum-exp
    // (`attention::PARTIAL_BYTES_PER_HEAD`).
    split_partial_row_bytes: 64 * (128 * 2 + 4),
    // 64 f32 for each distinct θ, at most three.
    rope_bytes_per_position: 3 * 64 * 4,
};

/// MiMo-V2.6-Flash's numbers on its one GPU.
pub const MIMO_V26_FLASH: Shape = Shape {
    // `num_nextn_predict_layers`, `support::MTP_LAYERS`.
    mtp_layers: 3,
    output_bytes_per_token: 992,
    memory: MemoryModel::Windowed(MIMO_V26_FLASH_DIMS),
};

/// Qwen3.8-27B's dimensions (the released `config.json`'s `text_config`):
/// 64 layers, every fourth gated full attention.
pub const QWEN38_DIMS: HybridDims = HybridDims {
    hidden: 5120,
    intermediate: 17_408,
    vocab: 248_320,
    attention_layers: 16,
    deltanet_layers: 48,
    q_heads: 24,
    kv_heads: 4,
    head_dim: 256,
    // `partial_rotary_factor` 0.25 of the 256.
    rotary: 64,
    k_heads: 16,
    v_heads: 48,
    k_dim: 128,
    v_dim: 128,
};

/// Qwen3.8-27B's numbers on its one GPU.
pub const QWEN38_DENSE_27B: Shape = hybrid_shape(QWEN38_DIMS);

/// A hybrid model's numbers on one device.
const fn hybrid_shape(dims: HybridDims) -> Shape {
    Shape {
        // One MTP layer, run again on its own output for each further depth: the
        // executor drafts at any width, and is tested and sized at three.
        mtp_layers: 3,
        output_bytes_per_token: 992,
        memory: MemoryModel::Hybrid(dims),
    }
}

/// Qwen3.5-2B's dimensions (the released `config.json`'s `text_config`): 24
/// layers, every fourth gated full attention, Qwen3.8-27B's heads but 8 query
/// and 2 KV heads and 16 DeltaNet value heads.
pub const QWEN35_2B_DIMS: HybridDims = HybridDims {
    hidden: 2048,
    intermediate: 6144,
    vocab: 248_320,
    attention_layers: 6,
    deltanet_layers: 18,
    q_heads: 8,
    kv_heads: 2,
    head_dim: 256,
    // `partial_rotary_factor` 0.25 of the 256.
    rotary: 64,
    k_heads: 16,
    v_heads: 16,
    k_dim: 128,
    v_dim: 128,
};

/// Qwen3.5-0.8B's dimensions: Qwen3.5-2B's at hidden size 1,024 and
/// intermediate size 3,584.
pub const QWEN35_08B_DIMS: HybridDims = HybridDims {
    hidden: 1024,
    intermediate: 3584,
    ..QWEN35_2B_DIMS
};

/// Qwen3.5-2B's numbers on one device. Qwen3.5's BF16 weights and tied head
/// have no CUDA executor (`eidola-server-engine` refuses a `cuda` node on
/// them before opening a device); the shape is what the shared deployment
/// rules read for the architecture.
pub const QWEN35_DENSE_2B: Shape = hybrid_shape(QWEN35_2B_DIMS);

/// Qwen3.5-0.8B's numbers on one device, as Qwen3.5-2B's.
pub const QWEN35_DENSE_08B: Shape = hybrid_shape(QWEN35_08B_DIMS);

/// The dimensions of a hybrid of Gated DeltaNet and sparse-attention layers
/// with a mixture of experts, several residual streams and a hashed n-gram
/// embedding (Qwen4's), as the CUDA executor (`eidola-engine-cuda`'s
/// `Qwen4CudaExecutor`) lays its memory out from them. The byte counts below
/// are that executor's own: its KV blocks (each attention layer's K and V,
/// then its indexer keys), its state images, its seats' tails and kept
/// streams, and the scratch its step program grows to
/// (`engine_deployment`'s sparse-MoE rules).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SparseMoeDims {
    pub hidden: u64,
    /// Residual streams, each of the hidden size.
    pub streams: u64,
    /// Width of the residual mixer's bottleneck.
    pub mixer_rank: u64,
    /// Rows of the embedding and the head.
    pub vocab: u64,
    pub attention_layers: u64,
    pub deltanet_layers: u64,
    /// Layers the n-gram embedding is injected at.
    pub ngram_injections: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    /// Dimensions of each head that carry the rotary position.
    pub rotary: u64,
    pub k_heads: u64,
    pub v_heads: u64,
    pub k_dim: u64,
    pub v_dim: u64,
    pub index_heads: u64,
    pub index_dim: u64,
    /// Positions each compressed indexer key covers.
    pub index_group: u64,
    /// Groups a query selects.
    pub index_budget: u64,
    pub experts: u64,
    /// Experts each token is routed to.
    pub top_k: u64,
    pub expert_width: u64,
    pub shared_width: u64,
    /// Width of the n-gram embedding's rows.
    pub ngram_width: u64,
    /// Past positions the injection's convolution keeps.
    pub ngram_history: u64,
    /// The widest of a layer's stacked BF16 projections (the DeltaNet's,
    /// the attention's, the router's with the shared expert's).
    pub projection: u64,
}

impl SparseMoeDims {
    /// One row of every residual stream.
    pub const fn stream_width(&self) -> u64 {
        self.streams * self.hidden
    }

    pub const fn kv_width(&self) -> u64 {
        self.kv_heads * self.head_dim
    }

    pub const fn value_dim(&self) -> u64 {
        self.v_heads * self.v_dim
    }

    /// The DeltaNet's convolved width: queries, keys and values.
    pub const fn conv_dim(&self) -> u64 {
        2 * self.k_heads * self.k_dim + self.value_dim()
    }

    /// Target KV bytes per position on the device: BF16 K and V of every
    /// attention layer.
    pub const fn kv_bytes_per_position(&self) -> u64 {
        self.attention_layers * 2 * self.kv_width() * 2
    }

    /// Bytes of the indexer keys `layers` attention layers keep for a block of
    /// `block` positions: per group of positions and layer, its raw keys and
    /// its compressed key, BF16.
    pub const fn index_block_bytes(&self, layers: u64, block: u64) -> u64 {
        block / self.index_group * layers * (self.index_group + 1) * self.index_dim * 2
    }

    /// KV bytes per position of the CPU executor, which keeps each row's
    /// raw and compressed indexer keys after its K and V in every attention
    /// layer: an upper bound of the device's too.
    pub const fn row_kv_bytes_per_position(&self) -> u64 {
        self.attention_layers * (2 * self.kv_width() + 2 * self.index_dim) * 2
    }

    /// A drafter block's boundary tap: one BF16 row of every stream.
    pub const fn tap_bytes(&self) -> u64 {
        self.stream_width() * 2
    }

    /// Bytes of a state image's data: every DeltaNet layer's convolution
    /// history (three inputs of the convolved width) and state matrix, then
    /// every injection's convolution history (`ngram_history` rows of every
    /// stream), f32.
    pub const fn state_data_bytes(&self) -> u64 {
        let dn =
            self.deltanet_layers * (3 * self.conv_dim() + self.v_heads * self.k_dim * self.v_dim);
        let ng = self.ngram_injections * self.ngram_history * self.stream_width();
        (dn + ng) * 4
    }

    /// Device bytes of one state buffer: its data and a 4-byte tag, padded
    /// to a whole number of convolution rows and of n-gram rows at a multiple
    /// of 256, as the executor strides its images. A seat's live image is
    /// one more of the same.
    pub const fn state_image_bytes(&self) -> u64 {
        let stride = lcm(lcm(256, self.conv_dim() * 4), self.stream_width() * 4);
        (self.state_data_bytes() + 4).div_ceil(stride) * stride
    }

    /// Device bytes one position of a seat's tail takes: every DeltaNet
    /// layer's convolved inputs, decay and write strength, and every
    /// injection's convolution input, f32.
    pub const fn tail_bytes_per_position(&self) -> u64 {
        self.deltanet_layers * (self.conv_dim() + 2 * self.v_heads) * 4
            + self.ngram_injections * self.stream_width() * 4
    }

    /// One kept row of a seat's streams, BF16.
    pub const fn kept_row_bytes(&self) -> u64 {
        self.stream_width() * 2
    }

    /// RoPE table bytes per position: f32 cosines and sines of the rotary
    /// dimensions.
    pub const fn rope_bytes_per_position(&self) -> u64 {
        2 * self.rotary * 4
    }

    /// Positions one selection covers: the budget's groups and the open one.
    pub const fn selection_positions(&self) -> u64 {
        (self.index_budget + 1) * self.index_group
    }
}

/// Qwen4-35B-A3B's dimensions (the released `config.json`'s `text_config`):
/// 40 layers, every fourth sparse attention, every one with 256 experts of
/// 512 and a shared expert of 512; four streams; the n-gram embedding
/// injected once, its convolution of width 4 dilated by 3.
pub const QWEN4_35B_A3B_DIMS: SparseMoeDims = SparseMoeDims {
    hidden: 2048,
    streams: 4,
    mixer_rank: 256,
    vocab: 248_320,
    attention_layers: 10,
    deltanet_layers: 30,
    ngram_injections: 1,
    q_heads: 16,
    kv_heads: 2,
    head_dim: 256,
    // `partial_rotary_factor` 0.25 of the 256.
    rotary: 64,
    k_heads: 16,
    v_heads: 32,
    k_dim: 128,
    v_dim: 128,
    index_heads: 4,
    index_dim: 128,
    index_group: 4,
    // `indexer_budget` 2,048 positions in groups of 4.
    index_budget: 512,
    experts: 256,
    top_k: 8,
    expert_width: 512,
    shared_width: 512,
    ngram_width: 2048,
    // (`ple_conv_kernel_size` − 1) × `ngram_size`.
    ngram_history: 9,
    // The DeltaNet's: 8,192 convolved, 4,096 gate and 2 × 32 decay and
    // write rows.
    projection: 12_352,
};

/// Qwen4-35B-A3B's numbers on its one GPU.
pub const QWEN4_MOE_35B_A3B: Shape = Shape {
    // One MTP layer, run again on its own output for each further depth: the
    // executor drafts at any width, and is tested and sized at three.
    mtp_layers: 3,
    output_bytes_per_token: 992,
    memory: MemoryModel::SparseMoe(QWEN4_35B_A3B_DIMS),
};

/// Muse Glimmer 1.5 30B's dimensions, and its DFlash2 drafter's (the released
/// `config.json`s): 52 layers, every fourth global, and 5 drafter layers.
pub const MUSE_GLIMMER_DIMS: SharedWindowDims = SharedWindowDims {
    hidden: 6656,
    intermediate: 19_968,
    vocab: 202_048,
    global_layers: 13,
    sliding_layers: 39,
    window: 2048,
    q_heads: 32,
    kv_heads: 2,
    head_dim: 128,
    drafter: BlockDrafterDims {
        intermediate: 19_968,
        layers: 5,
        q_heads: 32,
        kv_heads: 8,
        target_layers: 5,
        conv_taps: 2,
        conv_group: 16,
        rank: 256,
        top: 16,
        block: 16,
    },
};

/// Muse Glimmer 1.5 30B's numbers on its one GPU.
pub const MUSE_GLIMMER_15_DENSE_30B: Shape = Shape {
    // Its drafter's block holds 15 drafts; past seven a step costs more than the
    // further drafts save.
    mtp_layers: 7,
    output_bytes_per_token: 992,
    memory: MemoryModel::SharedWindows(MUSE_GLIMMER_DIMS),
};

/// One window-KV cell of DeepSeek-V4.1: 512 FP8 codes and an E8M0 scale per
/// 32 (`eidola-engine-cpu` → DeepSeek-V4.1 → Memory images).
const DS_WINDOW_CELL: u64 = 512 + 512 / 32;
/// One global-KV entry of DeepSeek-V4.1: the FP4 KV with an E4M3 scale per
/// 16, then the FP4 index key with an E8M0 scale per 32.
const DS_GLOBAL_CELL: u64 = (256 + 512 / 16) + (64 + 128 / 32);
/// Layers per device: the model splits before layer 20, its first
/// per-position KV source.
const DS_LAYERS_PER_DEVICE: u64 = 20;

/// DeepSeek-V4.1-Flash's numbers, device 0 then device 1 (the model crate's
/// `DsConfig` of the released `config.json`; the KV groups and cells of
/// `eidola-engine-cpu`'s DeepSeek executor, whose packed forms are the bytes
/// a device executor holds).
///
/// The executor's step scratch is its own count ([`StepScratch`]):
/// `eidola-server-engine`'s `cuda::tests` hold it to the
/// executor's allocations (the index scratch exactly, the rest within its
/// `fixed_bytes`) and lay the released model out wherever the shared check
/// admits it. The KV groups are that executor's (its block layouts, which
/// the same tests hold these equal to).
pub const DEEPSEEK_V41_FLASH: [Shape; 2] = [
    // The drafter is on device 1.
    Shape {
        mtp_layers: 0,
        output_bytes_per_token: 992,
        memory: MemoryModel::Pooled(DEEPSEEK_V41_FLASH_DIMS[0]),
    },
    // `num_nextn_predict_layers`; the drafter has five slots, and is
    // tested and sized at three.
    Shape {
        mtp_layers: 3,
        output_bytes_per_token: 992,
        memory: MemoryModel::Pooled(DEEPSEEK_V41_FLASH_DIMS[1]),
    },
];

/// [`DEEPSEEK_V41_FLASH`]'s sizes on each device.
pub const DEEPSEEK_V41_FLASH_DIMS: [PooledDims; 2] = [
    // Device 0: the embedding, layers 0-19 with the first Engram table, and
    // layer 20's bank stub.
    PooledDims {
        // `sliding_window`.
        sliding_window: 128,
        rope_bytes_per_position: DS_ROPE_BYTES_PER_POSITION,
        // 250.86 GB in the released checkpoint's headers, rounded up.
        weights_bytes: 250_870_000_000,
        drafter_weights_bytes: 0,
        step_scratch: StepScratch {
            row_bytes: 602_248,
            draft_row_bytes: 0,
            // The encoder's indexers score the pooled bank.
            index_ratio: 2,
            candidate_entries: 8,
            // The pooled sources' open entries: 2 × 3 sources × 512 f32 for
            // each of `ratio + 1` kept positions, one more per draft.
            seat_bytes: 36_864,
            per_draft_seat_bytes: 12_288,
            drafting_seat_bytes: 0,
            draft_slots: 5,
            fixed_bytes: DS_SCRATCH_FIXED_BYTES,
        },
        // The executor's encoder groups: the bank of the three pooled sources
        // (layers 2, 8, 14), one entry per two positions, and layers 0-19's
        // window.
        kv_groups: &[
            UniformKvGroup {
                layers: 3,
                ratio: 2,
                entry_bytes: DS_GLOBAL_CELL,
                window: false,
                drafter: false,
            },
            UniformKvGroup {
                layers: DS_LAYERS_PER_DEVICE,
                ratio: 1,
                entry_bytes: DS_WINDOW_CELL,
                window: true,
                drafter: false,
            },
        ],
    },
    // Device 1: layers 20-39, the norm and head, the second Engram table
    // (layer 14's), and the drafter with its own embedding copy.
    PooledDims {
        sliding_window: 128,
        rope_bytes_per_position: DS_ROPE_BYTES_PER_POSITION,
        // 259.78 GB in the released checkpoint's headers, rounded up.
        weights_bytes: 259_790_000_000,
        // The drafter with its own embedding copy: 9,257,832,840 bytes on
        // the device, rounded down.
        drafter_weights_bytes: 9_257_000_000,
        step_scratch: StepScratch {
            row_bytes: 538_964,
            // The draft pass's taps and the main model's rows.
            draft_row_bytes: 56_804,
            // The split layer's per-position source.
            index_ratio: 1,
            candidate_entries: 8,
            // A sampling row: the f32 logits over the head's 129,280 rows,
            // the f64 distribution over the 129,264 sampleable ids, and 36
            // bytes of row state; one per drafted token more.
            seat_bytes: 1_551_268,
            per_draft_seat_bytes: 1_551_268,
            // The draft pass of every slot (its KV, lists, base logits and
            // distributions) and the drafter's own logits row.
            drafting_seat_bytes: 8_278_158,
            draft_slots: 5,
            fixed_bytes: DS_SCRATCH_FIXED_BYTES,
        },
        // The executor's decoder groups: layer 20's bank, layers 20-39's
        // window, and when drafting the drafter's three blocks' window.
        kv_groups: &[
            UniformKvGroup {
                layers: 1,
                ratio: 1,
                entry_bytes: DS_GLOBAL_CELL,
                window: false,
                drafter: false,
            },
            UniformKvGroup {
                layers: DS_LAYERS_PER_DEVICE,
                ratio: 1,
                entry_bytes: DS_WINDOW_CELL,
                window: true,
                drafter: false,
            },
            UniformKvGroup {
                layers: 3,
                ratio: 1,
                entry_bytes: DS_WINDOW_CELL,
                window: true,
                drafter: true,
            },
        ],
    },
];

/// Bounds a device's scratch allocations of no row or seat (the status
/// words, the expert groups' ends, the drafter's per-step words) and what the
/// expert layout's rounding adds: at most 37,768 bytes over the released
/// configuration's sizings, rounded up to 40 KiB.
const DS_SCRATCH_FIXED_BYTES: u64 = 40 << 10;

/// 64 f32 for each of the two θ (the plain table and the compressed one).
const DS_ROPE_BYTES_PER_POSITION: u64 = 2 * 64 * 4;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_architecture_round_trips_its_name() {
        for arch in Architecture::ALL {
            assert_eq!(Architecture::from_name(arch.name()), Some(arch));
        }
        assert_eq!(Architecture::from_name("mimo-v2.6-flash"), None);
        assert_eq!(Architecture::from_name(""), None);
    }

    #[test]
    fn flash_is_the_implemented_architecture() {
        assert!(Architecture::MimoV26Flash.is_implemented());
        assert_eq!(Architecture::MimoV26Flash.devices(), [MIMO_V26_FLASH]);
        let dims = MIMO_V26_FLASH_DIMS;
        assert_eq!(
            dims.global_kv_bytes_per_position + dims.sliding_kv_bytes_per_position,
            (9 * 4 + 39 * 8) * (192 + 128) * 2
        );
        assert_eq!(Architecture::MimoV26Flash.mtp_layers(), 3);
    }

    #[test]
    fn every_implemented_architecture_drafts_within_the_nodes_cap() {
        for arch in Architecture::ALL.into_iter().filter(|a| a.is_implemented()) {
            assert!(arch.mtp_layers() <= crate::engine_deployment::caps::CUDA_DRAFT_TOKENS);
        }
    }

    /// What a deployment may ask for, by architecture.
    #[test]
    fn every_implemented_architecture_drafts_8_on_the_cpu_and_its_own_width_on_cuda() {
        for arch in Architecture::ALL.into_iter().filter(|a| a.is_implemented()) {
            let widest = [Executor::Cpu, Executor::Cuda].map(|e| arch.max_draft_tokens(e));
            let cuda = if arch == Architecture::MuseGlimmer15Dense30B {
                7
            } else {
                3
            };
            assert_eq!(widest, [8, cuda], "{arch}");
        }
    }

    /// DeepSeek-V4.1-Flash on two devices, at the released checkpoint's
    /// cell sizes: 534 bytes of global KV per position on device 0 (three
    /// sources at ratio 2), 356 on device 1, 528 bytes of window KV per layer
    /// and position, the drafter's three blocks on device 1.
    #[test]
    fn deepseek_is_split_across_two_devices() {
        let ds = Architecture::DeepSeekV41Flash;
        assert!(ds.is_implemented());
        let [d0, d1] = ds.devices() else {
            panic!("two devices")
        };
        assert_eq!((DS_WINDOW_CELL, DS_GLOBAL_CELL), (528, 356));
        assert_eq!((d0.mtp_layers, d1.mtp_layers, ds.mtp_layers()), (0, 3, 3));
        // Bytes a position of a device's bank, window and drafter groups.
        let per_position = |dims: PooledDims| {
            let of = |window, drafter| {
                dims.kv_groups
                    .iter()
                    .filter(|g| (g.window, g.drafter) == (window, drafter))
                    .map(|g| g.layers * g.entry_bytes / g.ratio)
                    .sum::<u64>()
            };
            (of(false, false), of(true, false), of(true, true))
        };
        let [d0, d1] = DEEPSEEK_V41_FLASH_DIMS;
        assert_eq!(per_position(d0), (534, 20 * 528, 0));
        assert_eq!(per_position(d1), (356, 20 * 528, 3 * 528));
        assert_eq!(d0.weights_bytes, 250_870_000_000);
        assert_eq!(d1.weights_bytes, 259_790_000_000);
        // Every split device states its weights; a one-device architecture
        // leaves them to its pack.
        for arch in Architecture::ALL.into_iter().filter(|a| a.is_implemented()) {
            let devices = arch.devices();
            assert!(
                devices
                    .iter()
                    .all(|d| matches!(d.memory, MemoryModel::Pooled(_)) == (devices.len() > 1)),
                "{arch}"
            );
        }
    }

    /// The stub stays a stub until its engine work lands: asking for its
    /// shape is a missing `is_implemented` check, and panics.
    #[test]
    #[should_panic(expected = "MiMo-V2.6-Pro")]
    fn the_pro_stub_has_no_shape() {
        assert!(!Architecture::MimoV26Pro.is_implemented());
        let _ = Architecture::MimoV26Pro.devices();
    }

    /// Qwen4-35B-A3B on one device, at the released configuration's sizes:
    /// 20 KiB of target KV a position on the device over its 10 attention
    /// layers and 3,200 bytes of their indexer keys (25,600 together in the
    /// CPU executor's rows), a 32 KiB boundary tap, a state image of the 30
    /// DeltaNet layers and the injection's history (about 66 MB, the
    /// executor's padded stride) and about 1 MB of tail a position.
    #[test]
    fn qwen4_is_one_device_with_a_recurrent_state() {
        let qwen4 = Architecture::Qwen4Moe35BA3B;
        assert!(qwen4.is_implemented());
        let [shape] = qwen4.devices() else {
            panic!("one device")
        };
        let MemoryModel::SparseMoe(dims) = shape.memory else {
            panic!("a sparse-MoE model")
        };
        assert_eq!(dims.kv_bytes_per_position(), 20_480);
        assert_eq!(dims.index_block_bytes(10, 16), 16 * 3_200);
        assert_eq!(dims.row_kv_bytes_per_position(), 25_600);
        assert_eq!(dims.tap_bytes(), 16_384);
        // 30 × (3 × 8,192 + 32 × 128 × 128) f32, 9 × 8,192 f32 and a tag, to
        // whole rows of 32,768 bytes.
        assert_eq!(dims.state_data_bytes(), 66_158_592);
        assert_eq!(dims.state_image_bytes(), 2_020 * 32_768);
        assert_eq!(dims.tail_bytes_per_position(), 30 * 8_256 * 4 + 8_192 * 4);
        assert_eq!(dims.rope_bytes_per_position(), 512);
        assert_eq!(dims.selection_positions(), 2_052);
        assert_eq!(qwen4.mtp_layers(), 3);
    }

    /// Qwen3.8-27B on one device, at the released configuration's sizes: 64
    /// KiB of target KV a position over its 16 attention layers, 4 KiB of
    /// the drafter's, a 10 KiB boundary tap, a state image of the 48 DeltaNet
    /// layers (about 157 MB, the executor's padded stride) and about 2 MB of
    /// tail a position.
    #[test]
    fn qwen_is_one_device_with_a_recurrent_state() {
        let qwen = Architecture::Qwen38Dense27B;
        assert!(qwen.is_implemented());
        assert_eq!(qwen.devices(), [QWEN38_DENSE_27B]);
        let dims = QWEN38_DIMS;
        assert_eq!(QWEN38_DENSE_27B.memory, MemoryModel::Hybrid(dims));
        assert_eq!(dims.kv_bytes_per_position(), 65_536);
        assert_eq!(dims.drafter_kv_bytes_per_position(), 4096);
        assert_eq!(dims.tap_bytes(), 10_240);
        // 48 × (3 × 10,240 + 48 × 128 × 128) f32 and a tag, to whole conv rows of
        // 40,960 bytes.
        assert_eq!(dims.state_image_bytes(), 156_917_760);
        assert_eq!(dims.tail_bytes_per_position(), 48 * 10_336 * 4);
        assert_eq!(dims.rope_bytes_per_position(), 512);
        assert_eq!(qwen.mtp_layers(), 3);
    }

    /// Qwen3.5-2B and -0.8B on one device, at the released configurations'
    /// sizes: 6 attention layers of 2 KV heads (12 KiB of target KV a
    /// position), the drafter's 2 KiB, and 18 DeltaNet layers of 16 value
    /// heads in the state image.
    #[test]
    fn qwen35_is_one_device_with_a_recurrent_state() {
        for (arch, hidden) in [
            (Architecture::Qwen35Dense2B, 2048),
            (Architecture::Qwen35Dense08B, 1024),
        ] {
            assert!(arch.is_implemented());
            let [shape] = arch.devices() else {
                panic!("one device")
            };
            let MemoryModel::Hybrid(dims) = shape.memory else {
                panic!("a hybrid model")
            };
            assert_eq!(dims.hidden, hidden);
            assert_eq!(dims.kv_bytes_per_position(), 6 * 2 * 512 * 2);
            assert_eq!(dims.drafter_kv_bytes_per_position(), 2048);
            assert_eq!(dims.tap_bytes(), hidden * 2);
            assert_eq!(dims.tail_bytes_per_position(), 18 * (6144 + 32) * 4);
            assert_eq!(arch.mtp_layers(), 3);
        }
    }
}
