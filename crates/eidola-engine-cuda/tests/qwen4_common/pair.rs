//! The Qwen4 CUDA executor beside the CPU reference executor, driven by the real engine:
//! every step goes to both, and must agree in its tokens, in every produced token's
//! logits bit for bit, in every state buffer's image byte for byte (plaintext and
//! ciphertext alike: both executors lay a state image out the same way) and in which
//! blocks and buffers are encrypted. After every step the memory scan runs on the device
//! executor: free blocks and buffers zero, free slots empty, idle blocks ciphertext and
//! mapped ones plaintext, the host tier holding only ciphertext.
//!
//! The model is the committed `qwen4_tiny` fixture with two changes the kernels need or
//! the comparison wants ([`fixture`]).
#![allow(dead_code)]

use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use eidola_engine::engine::{CacheScope, Engine, FinishReason, Request, SchedulerConfig};
use eidola_engine::executor::{Executor, ExecutorError, StepInput, StepOutput};
use eidola_engine::kv::{CachePolicy, KvManager};
use eidola_engine::sampling::SamplingParams;
use eidola_engine::secret::{BootKey, CacheKey, Lineage, SaltDeriver};
use eidola_engine::spec::{Bucket, ModelSpec};
use eidola_engine_cpu::qwen4::{Qwen4CpuExecutor, Qwen4CpuExecutorConfig};
use eidola_engine_cuda::qwen::host::{HostDevice, HostLaunch};
use eidola_engine_cuda::qwen4::device::Qwen4Device;
use eidola_engine_cuda::qwen4::executor::{
    CudaGraphs, DecodePath, Qwen4CudaExecutor, Qwen4CudaExecutorConfig, ScratchBound,
    StateStrategy, scratch_bound,
};
use eidola_engine_model::qwen4::{Qwen4Model, load_reference};

pub const VOCAB: u32 = 500;
pub const SAMPLEABLE: u32 = 508;

/// The DeltaNet key head width the kernels take.
const KEY_DIM: usize = 128;

/// The `qwen4_tiny` fixture as the executor's tests run it, derived once per process:
///
/// - the DeltaNet's key heads widened to the kernels' 128 (`in_proj_qkv`'s query and key
///   rows and their `conv1d` taps repeated from the fixture's own, each copy's columns
///   rotated, so the heads differ; the value rows as they were);
/// - in every layer, expert 0's first 128 gate rows set to zero, so its SwiGLU output
///   holds an all-zero 128-wide block (zeros of both signs) whenever expert 0 is chosen,
///   and the down projection quantises it.
pub fn fixture() -> Arc<Qwen4Model> {
    static MODEL: OnceLock<Arc<Qwen4Model>> = OnceLock::new();
    MODEL
        .get_or_init(|| {
            let dir = derive_fixture(None, None);
            Arc::new(load_reference(&dir, Ok).expect("the derived fixture"))
        })
        .clone()
}

/// The attention head width of the fast profile's attention (FA2 d256).
pub const FAST_HEAD_DIM: usize = 256;

/// [`fixture`] with its attention heads (target and drafter) widened to
/// [`FAST_HEAD_DIM`], the width the fast profile attends at: each head's query, gate,
/// key and value rows and its norms repeated from the fixture's own, each copy's columns
/// rotated so the copies differ; each head's `o_proj` columns repeated the same way and
/// scaled by 1/4 (exact), so the block output keeps its scale; the rotary width as it
/// was, which the indexer's keys share.
pub fn fixture_d256() -> Arc<Qwen4Model> {
    static MODEL: OnceLock<Arc<Qwen4Model>> = OnceLock::new();
    MODEL
        .get_or_init(|| {
            let dir = derive_fixture(Some(FAST_HEAD_DIM), None);
            Arc::new(load_reference(&dir, Ok).expect("the derived fixture"))
        })
        .clone()
}

/// `t`'s rows (each `row` bytes of BF16) taken in blocks of `old` (a head's part),
/// each block widened to `new` rows: row `r` is the block's row `r % old` with its
/// columns rotated by `r / old`.
fn widen_rows(t: &[u8], row: usize, old: usize, new: usize) -> Vec<u8> {
    let cols = row / 2;
    let blocks = t.len() / row / old;
    let mut w = Vec::with_capacity(blocks * new * row);
    for b in 0..blocks {
        for r in 0..new {
            let s = &t[(b * old + r % old) * row..(b * old + r % old + 1) * row];
            let rot = (r / old) % cols;
            for c in 0..cols {
                let cc = (c + rot) % cols;
                w.extend_from_slice(&s[cc * 2..cc * 2 + 2]);
            }
        }
    }
    w
}

/// `t`'s columns of every row (`cols` BF16) in blocks of `old`, each widened to `new`:
/// column `c` is the block's column `(c % old + c / old) % old`, scaled by `old / new`
/// (a power of two).
fn widen_cols(t: &[u8], cols: usize, old: usize, new: usize) -> Vec<u8> {
    let scale = old as f32 / new as f32;
    let mut w = Vec::with_capacity(t.len() / old * new);
    for s in t.chunks_exact(cols * 2) {
        for b in 0..cols / old {
            for c in 0..new {
                let src = b * old + (c % old + c / old) % old;
                let v = f32::from_bits(
                    u32::from(u16::from_le_bytes([s[src * 2], s[src * 2 + 1]])) << 16,
                );
                let bits = u16::try_from((v * scale).to_bits() >> 16).expect("a BF16");
                w.extend_from_slice(&bits.to_le_bytes());
            }
        }
    }
    w
}

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../eidola-engine-model/tests/fixtures/qwen4_tiny")
}

/// The DeltaNet widths the chunked forward takes: key heads, value heads, value head width
/// (the key head width is [`KEY_DIM`]).
pub const KERNEL_DN: (usize, usize, usize) = (16, 32, 128);

/// [`fixture_d256`] with its DeltaNet widened to the chunked forward's widths
/// ([`KERNEL_DN`]), for the chunked spans: each key head's query and key rows, each value
/// head's value and `z` rows, `a` and `b` rows (and their `conv1d` taps) repeated from the
/// fixture's own, each copy's columns rotated so the copies differ; `A_log`, `dt_bias` and
/// the norm repeated; `out_proj`'s columns repeated the same way and scaled by the
/// widening's inverse (a power of two, exact), so the block output keeps its scale.
pub fn fixture_hybrid() -> Arc<Qwen4Model> {
    static MODEL: OnceLock<Arc<Qwen4Model>> = OnceLock::new();
    MODEL
        .get_or_init(|| {
            let dir = derive(Some(FAST_HEAD_DIM), None, true);
            Arc::new(load_reference(&dir, Ok).expect("the derived fixture"))
        })
        .clone()
}

/// A model with an odd indexer width and matching projection and norm tensors.
pub fn odd_indexer_fixture() -> Qwen4Model {
    load_reference(&derive_fixture(None, Some(65)), Ok).expect("the odd-width fixture")
}

/// The derived fixture's directory (`config.json`, `model.safetensors`): [`fixture`]'s,
/// or with `head_dim` [`fixture_d256`]'s widening to it, and an optional indexer width.
pub fn derive_fixture(head_dim: Option<usize>, index_dim: Option<usize>) -> PathBuf {
    derive(head_dim, index_dim, false)
}

/// [`derive_fixture`], with `kernel_dn` the DeltaNet widened as [`fixture_hybrid`] says.
fn derive(head_dim: Option<usize>, index_dim: Option<usize>, kernel_dn: bool) -> PathBuf {
    let src = fixture_dir();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let out = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "qwen4_tiny_k128_d{}{}-{}-{nanos}",
        head_dim.unwrap_or(0),
        if kernel_dn { "_dn" } else { "" },
        std::process::id()
    ));
    std::fs::create_dir_all(&out).expect("the derived fixture's directory");
    let mut cfg: serde_json::Value =
        serde_json::from_slice(&std::fs::read(src.join("config.json")).expect("config.json"))
            .expect("the fixture's config");
    let text = &mut cfg["text_config"];
    let old_k =
        usize::try_from(text["linear_key_head_dim"].as_u64().expect("a key dim")).expect("small");
    let kh =
        usize::try_from(text["linear_num_key_heads"].as_u64().expect("key heads")).expect("small");
    text["linear_key_head_dim"] = KEY_DIM.into();
    let old_vh = usize::try_from(
        text["linear_num_value_heads"]
            .as_u64()
            .expect("value heads"),
    )
    .expect("small");
    let old_vd = usize::try_from(text["linear_value_head_dim"].as_u64().expect("a value dim"))
        .expect("small");
    let (new_kh, new_vh, new_vd) = if kernel_dn {
        KERNEL_DN
    } else {
        (kh, old_vh, old_vd)
    };
    text["linear_num_key_heads"] = new_kh.into();
    text["linear_num_value_heads"] = new_vh.into();
    text["linear_value_head_dim"] = new_vd.into();
    let old_hd = usize::try_from(text["head_dim"].as_u64().expect("a head dim")).expect("small");
    let hd = head_dim.unwrap_or(old_hd);
    if hd != old_hd {
        // The rotary width as it was (the indexer's keys share it, and are no wider).
        let factor = text["partial_rotary_factor"]
            .as_f64()
            .expect("a rotary factor");
        let factor = factor * old_hd as f64 / hd as f64;
        text["head_dim"] = hd.into();
        text["partial_rotary_factor"] = factor.into();
        text["rope_parameters"]["partial_rotary_factor"] = factor.into();
    }
    let old_index_dim =
        usize::try_from(text["indexer_head_dim"].as_u64().expect("index dim")).expect("small");
    if let Some(dim) = index_dim {
        text["indexer_head_dim"] = dim.into();
    }
    std::fs::write(
        out.join("config.json"),
        serde_json::to_vec_pretty(&cfg).expect("the config"),
    )
    .expect("write the config");

    let bytes = std::fs::read(src.join("model.safetensors")).expect("the fixture's weights");
    let n = usize::try_from(u64::from_le_bytes(
        bytes[..8].try_into().expect("a header length"),
    ))
    .expect("a small header");
    let header: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&bytes[8..8 + n]).expect("the header");
    let data = &bytes[8 + n..];
    let mut tensors: Vec<(String, serde_json::Value, Vec<u8>)> = Vec::new();
    for (name, meta) in &header {
        if name == "__metadata__" {
            continue;
        }
        let off = meta["data_offsets"].as_array().expect("offsets");
        let (a, b) = (
            usize::try_from(off[0].as_u64().expect("offset")).expect("small"),
            usize::try_from(off[1].as_u64().expect("offset")).expect("small"),
        );
        let mut meta = meta.clone();
        let mut t = data[a..b].to_vec();
        let shape: Vec<usize> = meta["shape"]
            .as_array()
            .expect("a shape")
            .iter()
            .map(|d| usize::try_from(d.as_u64().expect("a dim")).expect("small"))
            .collect();
        if name.ends_with("linear_attn.in_proj_qkv.weight")
            || name.ends_with("linear_attn.conv1d.weight")
        {
            let row = t.len() / shape[0];
            let elem = 2;
            let cols = row / elem;
            let old_qk = kh * old_k;
            let new_qk = new_kh * KEY_DIM;
            let (old_v, new_v) = (old_vh * old_vd, new_vh * new_vd);
            let mut w = Vec::with_capacity((2 * new_qk + new_v) * row);
            for (from, old, new) in [
                (0, old_qk, new_qk),
                (old_qk, old_qk, new_qk),
                (2 * old_qk, old_v, new_v),
            ] {
                for r in 0..new {
                    let src_row = from + r % old;
                    let rot = (r / old) % cols;
                    let s = &t[src_row * row..(src_row + 1) * row];
                    for c in 0..cols {
                        let cc = (c + rot) % cols;
                        w.extend_from_slice(&s[cc * elem..(cc + 1) * elem]);
                    }
                }
            }
            let mut new_shape = shape.clone();
            new_shape[0] = 2 * new_qk + new_v;
            meta["shape"] = serde_json::json!(new_shape);
            t = w;
        }
        if kernel_dn {
            let mut new_shape = shape.clone();
            let la = |p: &str| name.ends_with(&format!("linear_attn.{p}"));
            if la("in_proj_z.weight") || la("in_proj_a.weight") || la("in_proj_b.weight") {
                let (old, new) = if la("in_proj_z.weight") {
                    (old_vh * old_vd, new_vh * new_vd)
                } else {
                    (old_vh, new_vh)
                };
                t = widen_rows(&t, t.len() / shape[0], old, new);
                new_shape[0] = new;
            } else if la("A_log") || la("dt_bias") || la("norm.weight") {
                let new = if la("norm.weight") { new_vd } else { new_vh };
                t = (0..new)
                    .flat_map(|i| {
                        let j = i % shape[0];
                        [t[2 * j], t[2 * j + 1]]
                    })
                    .collect();
                new_shape[0] = new;
            } else if la("out_proj.weight") {
                t = widen_cols(&t, shape[1], old_vh * old_vd, new_vh * new_vd);
                new_shape[1] = new_vh * new_vd;
            }
            if new_shape != shape {
                meta["shape"] = serde_json::json!(new_shape);
            }
        }
        if hd != old_hd {
            let row = t.len() / shape[0];
            let mut new_shape = shape.clone();
            if ["q_proj", "k_proj", "v_proj", "q_norm", "k_norm"]
                .iter()
                .any(|p| name.ends_with(&format!("self_attn.{p}.weight")))
            {
                t = widen_rows(&t, row, old_hd, hd);
                new_shape[0] = shape[0] / old_hd * hd;
                meta["shape"] = serde_json::json!(new_shape);
            } else if name.ends_with("self_attn.o_proj.weight") {
                t = widen_cols(&t, shape[1], old_hd, hd);
                new_shape[1] = shape[1] / old_hd * hd;
                meta["shape"] = serde_json::json!(new_shape);
            }
        }
        if name.ends_with("mlp.experts.0.gate_proj.weight") {
            let row = t.len() / shape[0];
            t[..128 * row].fill(0);
        }
        if let Some(dim) = index_dim
            && (name.ends_with("indexer.index_qk_proj.weight")
                || name.ends_with("indexer.q_layernorm.weight")
                || name.ends_with("indexer.k_layernorm.weight"))
        {
            let row = t.len() / shape[0];
            let heads = shape[0] / old_index_dim;
            let mut w = Vec::with_capacity(heads * dim * row);
            for head in 0..heads {
                for i in 0..dim {
                    let r = head * old_index_dim + i % old_index_dim;
                    w.extend_from_slice(&t[r * row..(r + 1) * row]);
                }
            }
            let mut new_shape = shape.clone();
            new_shape[0] = heads * dim;
            meta["shape"] = serde_json::json!(new_shape);
            t = w;
        }
        tensors.push((name.clone(), meta, t));
    }
    let mut out_header = serde_json::Map::new();
    if let Some(m) = header.get("__metadata__") {
        out_header.insert("__metadata__".into(), m.clone());
    }
    let mut at = 0usize;
    let mut body = Vec::new();
    let sorted: BTreeMap<_, _> = tensors.into_iter().map(|(n, m, t)| (n, (m, t))).collect();
    for (name, (mut meta, t)) in sorted {
        meta["data_offsets"] = serde_json::json!([at, at + t.len()]);
        at += t.len();
        body.extend_from_slice(&t);
        out_header.insert(name, meta);
    }
    let mut h = serde_json::to_vec(&serde_json::Value::Object(out_header)).expect("a header");
    while !h.len().is_multiple_of(8) {
        h.push(b' ');
    }
    let mut file = (h.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(&h);
    file.extend_from_slice(&body);
    std::fs::write(out.join("model.safetensors"), file).expect("write the weights");
    out
}

/// A [`HostDevice`] whose launches run the kernels' bodies compiled for the host: the
/// Qwen4 families (`qwen4_<family>`) through `qwen4_host_<family>`, the rest through
/// `qwen_host_<family>`.
pub fn host_device(lib: Arc<libloading::Library>) -> HostDevice {
    HostDevice::new(host_launch(lib))
}

/// [`host_device`] planning as the fast profile does
/// ([`HostDevice::planning_fast`]): every fast form computes the exact profile's values.
pub fn host_device_fast(lib: Arc<libloading::Library>) -> HostDevice {
    HostDevice::planning_fast(host_launch(lib))
}

fn host_launch(lib: Arc<libloading::Library>) -> Box<HostLaunch> {
    type HostFn = unsafe extern "C" fn(*const c_void, u32, u32);
    Box::new(move |family, params, gx, gy| {
        let name = match family.strip_prefix("qwen4_") {
            Some(f) => format!("qwen4_host_{f}\0"),
            None => format!("qwen_host_{family}\0"),
        };
        // SAFETY: every host symbol has this signature and takes its family's parameter
        // struct, which the device built for it.
        unsafe {
            let f: libloading::Symbol<HostFn> =
                lib.get(name.as_bytes()).expect("a host body per family");
            f(params, gx, gy);
        }
    })
}

/// Deterministic test RNG (SplitMix64).
pub struct TestRng(pub u64);

impl TestRng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        eidola_engine::sampling::mix64(self.0)
    }
    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    pub fn tokens(&mut self, n: usize, vocab: u32) -> Vec<u32> {
        (0..n)
            .map(|_| u32::try_from(self.below(u64::from(vocab))).expect("a token"))
            .collect()
    }
}

pub struct Geometry {
    pub blocks: u32,
    pub buffers: u32,
    pub host: u32,
    pub host_buffers: u32,
    pub k: u32,
    pub strategy: StateStrategy,
}

impl Geometry {
    pub fn plain(k: u32) -> Self {
        Geometry {
            blocks: 512,
            buffers: 128,
            host: 0,
            host_buffers: 0,
            k,
            strategy: StateStrategy::Live,
        }
    }
}

fn buckets() -> Vec<Bucket> {
    vec![
        Bucket {
            max_seqs: 1,
            max_tokens: 16,
        },
        Bucket {
            max_seqs: 8,
            max_tokens: 64,
        },
        Bucket {
            max_seqs: 32,
            max_tokens: 256,
        },
    ]
}

pub fn cpu_config(g: &Geometry) -> Qwen4CpuExecutorConfig {
    Qwen4CpuExecutorConfig {
        block_size: 4,
        num_blocks: g.blocks,
        host_blocks: g.host,
        state_buffers: g.buffers,
        host_state_buffers: g.host_buffers,
        num_state_slots: 32,
        max_model_len: 512,
        buckets: buckets(),
        draft_tokens: g.k,
        sampleable_vocab_size: SAMPLEABLE,
        record: true,
    }
}

pub fn cuda_config(g: &Geometry) -> Qwen4CudaExecutorConfig {
    cuda_config_for(g, &fixture())
}

/// [`cuda_config`] for `model`'s widths.
pub fn cuda_config_for(g: &Geometry, model: &Qwen4Model) -> Qwen4CudaExecutorConfig {
    Qwen4CudaExecutorConfig {
        block_size: 4,
        num_blocks: g.blocks,
        host_blocks: g.host,
        state_buffers: g.buffers,
        host_state_buffers: g.host_buffers,
        num_state_slots: 32,
        max_model_len: 512,
        buckets: buckets(),
        draft_tokens: g.k,
        sampleable_vocab_size: SAMPLEABLE,
        strategy: g.strategy,
        bf16_splits: splits_of(model),
        graphs: CudaGraphs::Off,
        record: true,
        span_hybrid: false,
        dn_overlap: false,
    }
}

thread_local! {
    static PATH: std::cell::Cell<DecodePath> = const { std::cell::Cell::new(DecodePath::Eager) };
    static RUNG_STEPS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static OVERLAP: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    static IDLE_CLOCK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with every device executor this thread's harnesses build taking uniform
/// decode steps by `path`, and every step that fits a rung held to running on it; the
/// steps that ran on a rung.
pub fn on_path(path: DecodePath, f: impl FnOnce()) -> u64 {
    PATH.set(path);
    RUNG_STEPS.set(0);
    f();
    PATH.set(DecodePath::Eager);
    RUNG_STEPS.get()
}

/// This thread's decode path ([`on_path`]).
pub fn thread_path() -> DecodePath {
    PATH.get()
}

/// Runs `f` with every executor it builds launching each eager pass as its table is
/// built (`on`, the default) or after every table is built.
pub fn with_overlap(on: bool, f: impl FnOnce()) {
    OVERLAP.set(on);
    f();
    OVERLAP.set(true);
}

/// Runs `f` with every executor it builds running the device's idle clock.
pub fn with_idle_clock(f: impl FnOnce()) {
    IDLE_CLOCK.set(true);
    f();
    IDLE_CLOCK.set(false);
}

/// The executor on this thread's decode path ([`on_path`]), overlap ([`with_overlap`])
/// and idle clock ([`with_idle_clock`]).
pub fn on_thread_path<D: Qwen4Device>(ex: &mut Qwen4CudaExecutor<D>) {
    ex.set_decode_path(PATH.get()).expect("the decode path");
    ex.set_overlap(OVERLAP.get());
    if IDLE_CLOCK.get() {
        ex.set_idle_clock(true).expect("the idle clock");
    }
}

/// After a step of `ex`: no step that fit a rung ran eagerly, and the rung steps counted.
pub fn count_rung_steps<D: Qwen4Device>(ex: &Qwen4CudaExecutor<D>, before: u64) {
    assert_eq!(ex.rung_misfits(), 0, "a step fit a rung but ran eagerly");
    let s = ex.decode_stats();
    RUNG_STEPS.set(RUNG_STEPS.get() + s.direct + s.replay - before);
}

/// Steps `ex` ran on a rung so far.
pub fn rung_steps<D: Qwen4Device>(ex: &Qwen4CudaExecutor<D>) -> u64 {
    let s = ex.decode_stats();
    s.direct + s.replay
}

/// Split shapes for the tiny model's projections, so that its fast plans read split
/// products as the released model's do: each block's output projection in 2 parts, each
/// mixer's `down`‖injection in 4.
pub fn tiny_splits() -> Vec<((u32, u32), u32)> {
    splits_of(&fixture())
}

/// [`tiny_splits`] for `m`'s widths.
pub fn splits_of(m: &Qwen4Model) -> Vec<((u32, u32), u32)> {
    let c = m.config();
    let u = |x: usize| u32::try_from(x).expect("a small width");
    let hidden = u(c.hidden_size);
    vec![
        (
            (hidden, u(c.deltanet.num_v_heads * c.deltanet.v_head_dim)),
            2,
        ),
        (
            (hidden, u(c.attention.num_q_heads * c.attention.head_dim)),
            2,
        ),
        (
            (u(c.mixer_rank + c.streams), u(c.streams * c.hidden_size)),
            4,
        ),
    ]
}

pub fn sched(chunk: u32, speculative: bool) -> SchedulerConfig {
    SchedulerConfig {
        max_batched_tokens: 256,
        max_seqs: 32,
        max_prefill_chunk: chunk,
        eos_token_ids: Vec::new(),
        speculative,
        cache: CachePolicy::default(),
        sweep_interval_ms: 1000,
    }
}

pub fn salt(n: u8) -> Lineage {
    SaltDeriver::with_boot_key(BootKey::from_bytes([0; 32])).lineage(&CacheKey::from_bytes([n; 32]))
}

pub fn keyed(n: u8) -> CacheScope {
    CacheScope::Keyed(salt(n))
}

pub fn request(
    id: u64,
    prompt: Vec<u32>,
    sampling: SamplingParams,
    max_tokens: u32,
    cache: CacheScope,
) -> Request {
    Request {
        id,
        prompt,
        sampling,
        max_tokens,
        required_cached_tokens: 0,
        generated_spans: Vec::new(),
        resumed_prompt_tokens: 0,
        stop_token_ids: Vec::new(),
        cache,
    }
}

pub fn params(i: u64) -> SamplingParams {
    match i % 3 {
        0 => SamplingParams::greedy(),
        1 => SamplingParams::random(1.0, 1000 + i).expect("params"),
        _ => SamplingParams::new(0.7, 8, 0.9, 0.05, 2000 + i).expect("params"),
    }
}

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

/// Both executors, step for step.
pub struct Pair<D: Qwen4Device> {
    pub cpu: Qwen4CpuExecutor,
    pub cuda: Qwen4CudaExecutor<D>,
    pub steps: u64,
    pub compared_logits: u64,
    pub compared_images: u64,
    /// Drafts compared with the reference executor's, each with the drafter's logits it
    /// was drawn from.
    pub compared_drafts: u64,
    /// Drafting rows by the tokens they produced (index 1 to `k + 1`).
    pub accepted: [u64; 8],
    /// Uniform decode steps of a drafting executor that drafted nothing.
    pub plain_steps: u64,
    /// Those of [`Pair::plain_steps`] that ran on a rung.
    pub plain_rung_steps: u64,
}

impl<D: Qwen4Device> Executor for Pair<D> {
    fn spec(&self) -> &ModelSpec {
        self.cpu.spec()
    }

    fn execute(&mut self, step: &StepInput) -> Result<StepOutput, ExecutorError> {
        self.steps += 1;
        let mut s = step.clone();
        s.return_logits = true;
        let a = self.cpu.execute(&s)?;
        let before = rung_steps(&self.cuda);
        let b = self.cuda.execute(&s)?;
        count_rung_steps(&self.cuda, before);
        let plain = self.cpu.spec().max_draft_tokens > 0
            && !step.seqs.is_empty()
            && step
                .seqs
                .iter()
                .all(|e| e.num_tokens == 1 && e.sample && e.num_drafts == 0 && e.context_len >= 1);
        if plain {
            self.plain_steps += 1;
            self.plain_rung_steps += rung_steps(&self.cuda) - before;
        }
        let n = self.steps;
        assert_eq!(a.num_tokens, b.num_tokens, "step {n}: token counts");
        assert_eq!(a.tokens, b.tokens, "step {n}: tokens");
        for (e, &m) in step.seqs.iter().zip(&a.num_tokens) {
            if e.sample && e.num_drafts > 0 {
                self.accepted[m as usize] += 1;
            }
        }
        let (la, lb) = (
            a.logits.as_ref().expect("logits"),
            b.logits.as_ref().expect("logits"),
        );
        for (r, (x, y)) in la.iter().zip(lb).enumerate() {
            for (j, (u, v)) in x.iter().zip(y).enumerate() {
                assert_eq!(
                    bits(u),
                    bits(v),
                    "step {n} row {r}: logits of produced token {j}"
                );
                self.compared_logits += 1;
            }
        }
        // The drafter's work, which acceptance alone would hide (a rejected draft leaves
        // the tokens as they were): every drafting row's drafts and the logits each was
        // drawn from.
        let want: Vec<_> = self
            .cpu
            .take_records()
            .into_iter()
            .filter(|r| !r.drafts.is_empty())
            .collect();
        let got = self.cuda.take_records();
        assert_eq!(want.len(), got.len(), "step {n}: drafting rows");
        for (w, g) in want.iter().zip(&got) {
            let slot = w.slot;
            assert_eq!(w.slot, g.slot, "step {n}: drafting rows' order");
            assert_eq!(w.drafts, g.drafts, "step {n} slot {slot}: drafts");
            assert_eq!(w.chain_logits.len(), g.chain_logits.len());
            for (j, (u, v)) in w.chain_logits.iter().zip(&g.chain_logits).enumerate() {
                assert_eq!(
                    bits(u),
                    bits(v),
                    "step {n} slot {slot}: the drafter's logits for draft {j}"
                );
                self.compared_drafts += 1;
            }
        }
        let pool = self.cuda.state_pool_index();
        for buf in 1..self.cpu.spec().state.as_ref().expect("state").num_buffers {
            assert_eq!(
                self.cpu.block_is_encrypted(pool, buf),
                self.cuda.block_is_encrypted(pool, buf),
                "step {n}: state buffer {buf} encryption"
            );
            let (ia, ib) = (self.cpu.block_image(pool, buf), self.cuda.state_image(buf));
            if ia.iter().any(|&w| w != 0) || ib.iter().any(|&w| w != 0) {
                assert!(
                    ia == ib,
                    "step {n}: state buffer {buf} image differs from the reference executor's"
                );
                self.compared_images += 1;
            }
        }
        for g in 0..u32::try_from(self.cpu.spec().kv_groups.len()).expect("groups") {
            for b in 1..self.cpu.spec().kv_groups[g as usize].num_blocks {
                assert_eq!(
                    self.cpu.block_is_encrypted(g, b),
                    self.cuda.block_is_encrypted(g, b),
                    "step {n}: group {g} block {b} encryption"
                );
            }
        }
        let mut out = a;
        if !step.return_logits {
            out.logits = None;
        }
        Ok(out)
    }
}

pub struct Harness<D: Qwen4Device> {
    pub eng: Engine<Pair<D>>,
    /// The device executor's scratch bound, computed from its configuration alone.
    pub scratch_bound: ScratchBound,
    pub now: u64,
    pub outputs: HashMap<u64, Vec<u32>>,
    pub finished: HashMap<u64, FinishReason>,
    /// Each finished request's prompt tokens served from the prefix cache.
    pub cached: HashMap<u64, u32>,
}

impl<D: Qwen4Device> Harness<D> {
    pub fn new(dev: D, g: &Geometry, sched: SchedulerConfig) -> Self {
        Self::with_configs(dev, cpu_config(g), cuda_config(g), sched)
    }

    /// Both executors from configurations of their own, which must describe one geometry.
    pub fn with_configs(
        dev: D,
        cpu: Qwen4CpuExecutorConfig,
        cuda: Qwen4CudaExecutorConfig,
        sched: SchedulerConfig,
    ) -> Self {
        Self::with_model(fixture(), dev, cpu, cuda, sched)
    }

    /// [`Harness::with_configs`] over `model`.
    pub fn with_model(
        model: Arc<Qwen4Model>,
        dev: D,
        cpu: Qwen4CpuExecutorConfig,
        cuda: Qwen4CudaExecutorConfig,
        sched: SchedulerConfig,
    ) -> Self {
        let cpu = Qwen4CpuExecutor::new(model.clone(), cpu);
        let scratch_bound = scratch_bound(
            model.config(),
            &cuda,
            dev.profile(),
            dev.q4_grouped_workspace(),
        )
        .expect("the scratch bound");
        let mut cuda = Qwen4CudaExecutor::new(dev, &model, cuda).expect("the executor");
        on_thread_path(&mut cuda);
        assert_eq!(
            cpu.spec(),
            cuda.spec(),
            "both executors give the engine one spec"
        );
        let pair = Pair {
            cpu,
            cuda,
            steps: 0,
            compared_logits: 0,
            compared_images: 0,
            compared_drafts: 0,
            accepted: [0; 8],
            plain_steps: 0,
            plain_rung_steps: 0,
        };
        Harness {
            eng: Engine::new(pair, sched).expect("a valid configuration"),
            scratch_bound,
            now: 0,
            outputs: HashMap::new(),
            finished: HashMap::new(),
            cached: HashMap::new(),
        }
    }

    pub fn submit(&mut self, req: Request) {
        self.outputs.insert(req.id, Vec::new());
        self.eng.submit(req).expect("submit");
    }

    /// The memory scan, on the device executor; and its scratch, part by part, within the
    /// bound its configuration gives.
    pub fn check(&self) {
        let cuda = &self.eng.executor().cuda;
        scan(self.eng.kv(), cuda);
        let held = cuda.scratch_held();
        assert!(
            held.within(&self.scratch_bound),
            "the scratch holds {held:?}, past its bound {:?}",
            self.scratch_bound
        );
    }

    pub fn step(&mut self) {
        let events = self.eng.step(self.now).expect("step");
        for e in events {
            self.outputs.entry(e.id).or_default().extend(&e.tokens);
            if let Some(f) = e.finish {
                assert!(self.finished.insert(e.id, f).is_none(), "finished twice");
                self.cached.insert(e.id, e.cached_prompt_tokens);
            }
        }
        self.check();
    }

    pub fn run(&mut self) {
        let mut guard = 0;
        while self.eng.unfinished() > 0 {
            self.step();
            self.now += 1;
            guard += 1;
            assert!(guard < 100_000, "no progress");
        }
    }

    pub fn flush(&mut self) {
        self.eng.flush().expect("flush");
        self.check();
    }

    pub fn run_one(&mut self, req: Request) -> Vec<u32> {
        let id = req.id;
        self.submit(req);
        self.run();
        self.flush();
        self.outputs[&id].clone()
    }

    pub fn pair(&self) -> &Pair<D> {
        self.eng.executor()
    }
}

/// The memory scan of `ex` against the engine's KV manager: every seat's resident page
/// and KV tables its block tables', free blocks, slots and host blocks zero unless a zero
/// is pending, held host blocks ciphertext.
pub fn scan<D: Qwen4Device>(kv: &KvManager, ex: &Qwen4CudaExecutor<D>) {
    kv.check_invariants();
    assert!(
        ex.seat_tables_are_the_block_tables(),
        "a seat's resident tables differ from its block tables"
    );

    let pending = kv.pending_zeros();
    for (g, b) in kv.free_block_set() {
        if !pending.contains(&(g, b)) {
            assert!(
                ex.block_is_zero(g, b),
                "free block {g}/{b} holds data with no zero pending"
            );
        }
    }
    let resets = kv.pending_slot_resets();
    for slot in kv.free_slot_set() {
        if !resets.contains(&slot) {
            assert!(
                ex.slot_state_is_zero(slot),
                "free slot {slot} holds state with no reset pending"
            );
        }
    }
    let host_zeros = kv.pending_host_zeros();
    for (g, hb) in kv.free_host_set() {
        if !host_zeros.contains(&(g, hb)) {
            assert!(
                ex.host_block_is_zero(g, hb),
                "free host block {g}/{hb} holds data"
            );
        }
    }
    let demoting: std::collections::BTreeSet<(u32, u32)> = kv
        .pending_transfers()
        .iter()
        .filter(|t| t.3)
        .map(|t| (t.0, t.2))
        .collect();
    for (g, hb) in kv.host_cache_blocks() {
        if !demoting.contains(&(g, hb)) {
            assert!(
                ex.host_block_is_encrypted(g, hb),
                "held host block {g}/{hb} holds no ciphertext"
            );
        }
    }
}
