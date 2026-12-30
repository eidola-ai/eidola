//! A deterministic mock executor: a hash-based fake language model that really stores and
//! reads paged KV through the block tables it is given, plus a fake drafter whose agreement
//! with the target is controllable.
//!
//! The "KV" of position `p` holding token `t` in group `g` is `mix(t, p, g) | 1`, stored in
//! the physical slot the tables select, together with `p`. A target query at `q` folds the
//! KV values its groups' attention can see (all of `0..=q` for full attention, the window
//! for sliding groups) into a state that seeds the logits. Every read asserts that the slot
//! is mapped, non-zero, and holds position `q`'s data — so a wrong block table, a missing
//! sliding window, a premature free, an unexecuted zero, or a stale prefix hit panics or
//! changes the output, while correct paging reproduces [`reference_logits`] exactly.
//!
//! Writes assert that the target block is mapped by exactly one (slot, index) pair: blocks
//! shared through the prefix cache are immutable.
//!
//! `Encrypt` and `Decrypt` really XOR a block's image (each entry's value as two
//! little-endian words, then its position) with the [`crate::kv_cipher`] keystream, so a
//! read of a block left encrypted fails like a read of a zeroed one. The mock also records
//! which key encrypted each block (as a keystream fingerprint, not the key) and fails a
//! step that decrypts under another key, decrypts a plaintext block or encrypts twice.
//!
//! With a host tier ([`KvGroupSpec::host_blocks`], see [`with_host_tier`]) the mock keeps
//! a second memory per group. `Demote` copies a block and its key fingerprint there and
//! fails on a block that is not encrypted; `Promote` copies back and fails unless the host
//! block holds ciphertext and the device block is zero (its zero ran first); `ZeroHost`
//! scrubs. So a plaintext block can never reach the host tier through a passing step.
//!
//! A spec with a recurrent state ([`qwen_like_spec`]) adds the state model of
//! [`recurrent`]: its pool takes the same maintenance, under the state pool's index. A
//! spec with a token history and no window chain ([`qwen4_like_spec`]) mixes the ids
//! before each query into its logits, from the row's history, host tokens and drafts.

use std::collections::HashMap;

mod chain;
pub mod recurrent;

pub use chain::Reference;
pub use recurrent::{RecState, recurrent_state, recurrent_state_with};

use crate::executor::{
    Executor, ExecutorError, Maintenance, SeqEntry, StateWrite, StepInput, StepOutput,
};
use crate::kv_cipher::{KvKeystream, KvNonce};
use crate::sampling::{self, SamplingParams, mix64};
use crate::secret::KvKey;
use crate::span::MethodMap;
use crate::spec::{
    AttentionKind, Bucket, Coverage, KvGroupSpec, KvRole, ModelSpec, NULL_BLOCK, NULL_STATE,
    StateGroupSpec, StateSpec, WindowChain,
};

/// Mock model parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MockConfig {
    /// Model identity: different seeds are different "models".
    pub model_seed: u64,
    /// Logits are uniform in `[-spread / 2, spread / 2]`.
    pub logit_spread: f32,
    /// Drafter mixture weight on the target distribution, in `[0, 1]`: 1 drafts exactly
    /// from the target (everything accepted), 0 drafts from unrelated noise.
    pub draft_agreement: f64,
}

impl Default for MockConfig {
    fn default() -> Self {
        Self {
            model_seed: 0x5eed,
            logit_spread: 4.0,
            draft_agreement: 0.7,
        }
    }
}

/// The sizes a mock spec is built to; everything else is the model's own shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub vocab: u32,
    pub block_size: u32,
    /// Blocks of every KV group, the null block included.
    pub num_blocks: u32,
    pub slots: u32,
    /// Drafts per step.
    pub drafts: u32,
}

impl Default for Geometry {
    fn default() -> Self {
        Self {
            vocab: 32,
            block_size: 4,
            num_blocks: 64,
            slots: 4,
            drafts: 0,
        }
    }
}

impl Geometry {
    pub fn vocab(self, vocab: u32) -> Self {
        Self { vocab, ..self }
    }

    pub fn block_size(self, block_size: u32) -> Self {
        Self { block_size, ..self }
    }

    pub fn num_blocks(self, num_blocks: u32) -> Self {
        Self { num_blocks, ..self }
    }

    pub fn slots(self, slots: u32) -> Self {
        Self { slots, ..self }
    }

    pub fn drafts(self, drafts: u32) -> Self {
        Self { drafts, ..self }
    }

    /// A spec of these sizes with no KV group and no feature of any model.
    fn spec(&self) -> ModelSpec {
        let bucket = |max_seqs, max_tokens| Bucket {
            max_seqs,
            max_tokens,
        };
        ModelSpec {
            vocab_size: self.vocab,
            sampleable_vocab_size: self.vocab,
            block_size: self.block_size,
            max_model_len: 4096,
            kv_groups: Vec::new(),
            max_draft_tokens: self.drafts,
            num_state_slots: self.slots,
            buckets: vec![bucket(1, 16), bucket(8, 64), bucket(32, 256)],
            window_chain: None,
            token_history: 0,
            state: None,
        }
    }

    /// A one-layer KV group of `heads` heads whose keys and values are `qk` and `v` wide,
    /// holding an entry per position on device 0.
    fn group(
        &self,
        name: &str,
        role: KvRole,
        attention: AttentionKind,
        heads: u32,
        (qk, v): (u32, u32),
    ) -> KvGroupSpec {
        KvGroupSpec {
            name: name.into(),
            role,
            attention,
            num_layers: 1,
            num_kv_heads: heads,
            head_dim_qk: qk,
            head_dim_v: v,
            num_blocks: self.num_blocks,
            host_blocks: 0,
            ratio: 1,
            device: 0,
            coverage: Coverage::All,
        }
    }
}

/// A small MiMo-shaped spec: one full-attention group, one target group sliding over
/// `window` positions, and one drafter-context group sliding over `drafter_window`.
pub fn mimo_like_spec(geometry: Geometry, window: u32, drafter_window: u32) -> ModelSpec {
    let group =
        |name, role, attention, heads| geometry.group(name, role, attention, heads, (192, 128));
    let sliding = |window| AttentionKind::Sliding { window };
    ModelSpec {
        kv_groups: vec![
            group("global", KvRole::Target, AttentionKind::Full, 4),
            group("sliding", KvRole::Target, sliding(window), 8),
            group("drafter", KvRole::Drafter, sliding(drafter_window), 8),
        ],
        ..geometry.spec()
    }
}

/// The attention shape of a [`deepseek_like_spec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecoderChain {
    /// Positions per entry of the encoder's bank.
    pub ratio: u32,
    pub window: u32,
    /// Layers of the decoder's window chain.
    pub depth: u32,
}

/// A small DeepSeek-V4.1-shaped spec, on two logical devices: the encoder's pooled
/// global bank (`ratio` positions per entry) and its sliding window on device 0; on
/// device 1 the decoder's per-position bank, its window chain of `depth` layers of
/// `window`, and a drafter whose context window is `window + 1` (the `window` positions
/// before a drafting row's own). Three token ids of history.
pub fn deepseek_like_spec(geometry: Geometry, chain: DecoderChain) -> ModelSpec {
    let DecoderChain {
        ratio,
        window,
        depth,
    } = chain;
    let group = |name, role, attention| geometry.group(name, role, attention, 1, (512, 512));
    let (target, drafter) = (KvRole::Target, KvRole::Drafter);
    let sliding = |window| AttentionKind::Sliding { window };
    ModelSpec {
        kv_groups: vec![
            KvGroupSpec {
                ratio,
                ..group("encoder-bank", target, AttentionKind::Full)
            },
            group("encoder-window", target, sliding(window)),
            KvGroupSpec {
                device: 1,
                ..group("decoder-bank", target, AttentionKind::Full)
            },
            KvGroupSpec {
                num_layers: depth,
                device: 1,
                coverage: Coverage::Chain,
                ..group("decoder-window", target, sliding(window))
            },
            KvGroupSpec {
                device: 1,
                coverage: Coverage::Chain,
                ..group("drafter", drafter, sliding(window + 1))
            },
        ],
        window_chain: Some(WindowChain { depth, window }),
        token_history: 3,
        max_model_len: 16384,
        ..geometry.spec()
    }
}

/// A small Qwen3.8-shaped spec: one full-attention target group and a full-attention
/// drafter group (an MTP layer), beside a recurrent state of `state_buffers` buffers (the
/// null buffer included) whose slots keep the tail the seam requires.
pub fn qwen_like_spec(geometry: Geometry, state_buffers: u32) -> ModelSpec {
    let group = |name, role| geometry.group(name, role, AttentionKind::Full, 4, (256, 256));
    ModelSpec {
        kv_groups: vec![
            group("attention", KvRole::Target),
            group("mtp", KvRole::Drafter),
        ],
        state: Some(StateSpec {
            groups: vec![StateGroupSpec {
                name: "deltanet".into(),
                num_layers: 3,
                device: 0,
                image_bytes: (recurrent::IMAGE_WORDS * 8) as u64,
            }],
            num_buffers: state_buffers,
            host_buffers: 0,
            tail_positions: geometry.block_size - 1 + geometry.drafts,
        }),
        ..geometry.spec()
    }
}

/// A small Qwen4-shaped spec: Qwen3.8's ([`qwen_like_spec`]) with a state of two parts
/// (the recurrence, and an injection's convolution history beside it) and the two token
/// ids before each row (the n-gram hash's context). The mock's logits read the history.
pub fn qwen4_like_spec(geometry: Geometry, state_buffers: u32) -> ModelSpec {
    let mut spec = qwen_like_spec(geometry, state_buffers);
    let state = spec.state.as_mut().expect("a state");
    state.groups.push(StateGroupSpec {
        name: "ngram".into(),
        num_layers: 1,
        device: 0,
        image_bytes: 9 * 8,
    });
    spec.token_history = 2;
    spec
}

/// `spec` with a host tier of `host_blocks` blocks (the null block included) in every
/// group, and as many buffers for its state pool if it has one.
pub fn with_host_tier(mut spec: ModelSpec, host_blocks: u32) -> ModelSpec {
    for g in &mut spec.kv_groups {
        g.host_blocks = host_blocks;
    }
    if let Some(state) = &mut spec.state {
        state.host_buffers = host_blocks;
    }
    spec
}

/// KV value for `token` at `pos` in `group` (never zero).
pub fn kv_value(cfg: &MockConfig, token: u32, pos: u32, group: u32) -> u64 {
    mix64(cfg.model_seed ^ mix64(((token as u64) << 32) ^ ((pos as u64) << 4) ^ group as u64)) | 1
}

fn fold_state(
    spec: &ModelSpec,
    role: KvRole,
    q: u32,
    mut read: impl FnMut(u32, u32) -> u64,
) -> u64 {
    let mut acc = 0x9e37_79b9_7f4a_7c15u64;
    for (g, gs) in spec.kv_groups.iter().enumerate() {
        if gs.role != role {
            continue;
        }
        for pos in gs.attention.first_visible(q)..=q {
            acc = mix64(acc ^ read(g as u32, pos) ^ ((g as u64) << 56));
        }
    }
    acc
}

fn logits_from_state(cfg: &MockConfig, vocab: u32, state: u64) -> Vec<f32> {
    (0..vocab as u64)
        .map(|i| {
            let r = (mix64(state ^ (i + 1).wrapping_mul(0xd6e8_feb8_6659_fd93)) >> 40) as f32
                / (1u32 << 24) as f32;
            (r - 0.5) * cfg.logit_spread
        })
        .collect()
}

/// The target logits for the token after position `q` given the full token history — the
/// dense oracle the paged mock must reproduce.
pub fn reference_logits(spec: &ModelSpec, cfg: &MockConfig, tokens: &[u32], q: u32) -> Vec<f32> {
    reference_logits_with(spec, cfg, tokens, q, None)
}

/// [`reference_logits`] for a request with a method map ([`crate::span`]).
pub fn reference_logits_with(
    spec: &ModelSpec,
    cfg: &MockConfig,
    tokens: &[u32],
    q: u32,
    methods: Option<&MethodMap>,
) -> Vec<f32> {
    if spec.window_chain.is_some() {
        let mut dense = Reference::new(spec, cfg);
        for &t in &tokens[..=q as usize] {
            dense.push(t);
        }
        return dense.logits(q);
    }
    let state = fold_state(spec, KvRole::Target, q, |g, p| {
        kv_value(cfg, tokens[p as usize], p, g)
    });
    let recurrent = match spec.state {
        Some(_) => recurrent_state_with(cfg, &tokens[..=q as usize], methods).output(),
        None => 0,
    };
    let h = spec.token_history as usize;
    let before: Vec<u32> = (q as usize..q as usize + h)
        .map(|i| i.checked_sub(h).map_or(0, |p| tokens[p]))
        .collect();
    logits_from_state(
        cfg,
        spec.vocab_size,
        state ^ recurrent ^ history_word(cfg, &before),
    )
}

/// What the token ids before a query contribute to its logits, for a model with a token
/// history and no window chain (whose history feeds its chain instead): 0 for none.
fn history_word(cfg: &MockConfig, before: &[u32]) -> u64 {
    if before.is_empty() {
        return 0;
    }
    let fold = before
        .iter()
        .fold(0x4849_5354u64, |a, &t| mix64(a ^ u64::from(t)));
    mix64(cfg.model_seed ^ fold)
}

/// Non-speculative generation straight from [`reference_logits`]: what every engine run must
/// reproduce exactly, with or without drafting.
pub fn reference_generate(
    spec: &ModelSpec,
    cfg: &MockConfig,
    prompt: &[u32],
    params: &SamplingParams,
    max_tokens: u32,
    stop: &[u32],
) -> Vec<u32> {
    reference_generate_with(spec, cfg, prompt, params, max_tokens, stop, None)
}

/// [`reference_generate`] for a request with a method map ([`crate::span`]).
pub fn reference_generate_with(
    spec: &ModelSpec,
    cfg: &MockConfig,
    prompt: &[u32],
    params: &SamplingParams,
    max_tokens: u32,
    stop: &[u32],
    methods: Option<&MethodMap>,
) -> Vec<u32> {
    let mut tokens = prompt.to_vec();
    let mut out = Vec::new();
    let mut dense = spec.window_chain.map(|_| {
        let mut dense = Reference::new(spec, cfg);
        for &t in prompt {
            dense.push(t);
        }
        dense
    });
    while (out.len() as u32) < max_tokens && (tokens.len() as u32) < spec.max_model_len {
        let q = tokens.len() as u32 - 1;
        let logits = match &dense {
            Some(dense) => dense.logits(q),
            None => reference_logits_with(spec, cfg, &tokens, q, methods),
        };
        let t = sampling::sample(spec.logits(&logits), params, q as u64 + 1);
        if let Some(dense) = &mut dense {
            dense.push(t);
        }
        tokens.push(t);
        out.push(t);
        if stop.contains(&t) {
            break;
        }
    }
    out
}

/// A stand-in for "which key": the first keystream words under a fixed nonce no block
/// hash yields in practice. Test instrumentation only.
pub(crate) fn fingerprint(key: &KvKey) -> u64 {
    let mut w = [0u32; 2];
    KvKeystream::new(key, &KvNonce::from_words([u32::MAX; 3])).apply_words(&mut w);
    u64::from(w[0]) | (u64::from(w[1]) << 32)
}

/// The mock executor.
#[derive(Debug)]
pub struct MockExecutor {
    spec: ModelSpec,
    cfg: MockConfig,
    /// `[group][block * cells + cell] = (value, position)`; value 0 means zeroed or never
    /// written. A block has one cell per entry and layer ([`MockExecutor::cells`]).
    memory: Vec<Vec<(u64, u32)>>,
    /// `[group]`: cells per block.
    cells: Vec<usize>,
    /// The window-chain model's shape, when the spec has a chain.
    chain: Option<chain::Shape>,
    /// `[slot]`: the chain model's open pooled entries, as `(position, value)`.
    pairs: Vec<Vec<(u32, u64)>>,
    /// Every executed encrypt's nonce words as `(step, group, block, words)`.
    nonce_log: Vec<(u64, u32, u32, [u32; 3])>,
    /// Window KV cells the chain's layers wrote (layer-positions computed).
    chain_writes: u64,
    /// `[slot][group][index]`.
    tables: Vec<Vec<Vec<u32>>>,
    /// `[group]`: block -> number of (slot, index) mappings.
    mapped: Vec<HashMap<u32, u32>>,
    zero_log: Vec<(u64, u32, u32)>,
    /// `[group][block]`: the fingerprint of the key the block is encrypted under.
    encrypted: Vec<Vec<Option<u64>>>,
    /// Every executed encrypt (`true`) or decrypt as `(step, group, block, encrypt)`.
    crypt_log: Vec<(u64, u32, u32, bool)>,
    /// `[group][host * block_size + offset]`: the host tier, like `memory`.
    host_memory: Vec<Vec<(u64, u32)>>,
    /// `[group][host]`: the fingerprint of the key a host block's ciphertext is under.
    host_encrypted: Vec<Vec<Option<u64>>>,
    /// Every executed demote (`true`) or promote as `(step, group, block, host, demote)`.
    transfer_log: Vec<(u64, u32, u32, u32, bool)>,
    /// Every executed host zero as `(step, group, host)`.
    host_zero_log: Vec<(u64, u32, u32)>,
    steps: u64,
    buckets_used: Vec<Bucket>,
    rows_used: Vec<Vec<SeqEntry>>,
    /// Per step, each row's method (`true`: chunked), with a chunk grid.
    chunked_used: Vec<Vec<bool>>,
    /// The recurrent state, when the spec has one.
    recurrent: Option<recurrent::Pool>,
    /// The chunk grid it declares ([`MockExecutor::with_chunk_grid`]).
    grid: Option<u32>,
}

impl MockExecutor {
    /// A mock over `spec`.
    pub fn new(spec: ModelSpec, cfg: MockConfig) -> Self {
        let width = spec.max_blocks_per_seq() as usize;
        let groups = spec.kv_groups.len();
        let cells: Vec<usize> = spec
            .kv_groups
            .iter()
            .map(|g| {
                let layers = match (g.coverage, g.role) {
                    (Coverage::Chain, KvRole::Target) => g.num_layers,
                    _ => 1,
                };
                (spec.block_size / g.ratio * layers) as usize
            })
            .collect();
        Self {
            memory: spec
                .kv_groups
                .iter()
                .zip(&cells)
                .map(|(g, c)| vec![(0, 0); g.num_blocks as usize * c])
                .collect(),
            chain: spec.window_chain.map(|_| chain::Shape::of(&spec)),
            pairs: vec![Vec::new(); spec.num_state_slots as usize],
            nonce_log: Vec::new(),
            chain_writes: 0,
            tables: vec![vec![vec![NULL_BLOCK; width]; groups]; spec.num_state_slots as usize],
            mapped: vec![HashMap::new(); groups],
            zero_log: Vec::new(),
            encrypted: spec
                .kv_groups
                .iter()
                .map(|g| vec![None; g.num_blocks as usize])
                .collect(),
            crypt_log: Vec::new(),
            host_memory: spec
                .kv_groups
                .iter()
                .zip(&cells)
                .map(|(g, c)| vec![(0, 0); g.host_blocks as usize * c])
                .collect(),
            cells,
            host_encrypted: spec
                .kv_groups
                .iter()
                .map(|g| vec![None; g.host_blocks as usize])
                .collect(),
            transfer_log: Vec::new(),
            host_zero_log: Vec::new(),
            steps: 0,
            buckets_used: Vec::new(),
            rows_used: Vec::new(),
            chunked_used: Vec::new(),
            recurrent: recurrent::Pool::new(&spec),
            grid: None,
            spec,
            cfg,
        }
    }

    /// The mock declaring chunk grid `grid`: rows marked chunked run their state a chunk
    /// at a time ([`recurrent`]).
    pub fn with_chunk_grid(mut self, grid: u32) -> Self {
        assert!(
            self.recurrent.is_some(),
            "a chunk grid needs a recurrent state"
        );
        self.grid = Some(grid);
        self
    }

    /// The recurrent state pool, if `group` names it.
    fn state_pool(&self, group: u32) -> Option<&recurrent::Pool> {
        self.recurrent.as_ref().filter(|p| p.index == group)
    }

    /// A state buffer's stored image, as it is.
    pub fn state_image(&self, buffer: u32) -> recurrent::Image {
        self.recurrent.as_ref().expect("a state pool").buffers[buffer as usize]
    }

    /// A host-tier state buffer's stored image, as it is.
    pub fn host_state_image(&self, host: u32) -> recurrent::Image {
        self.recurrent.as_ref().expect("a state pool").host[host as usize]
    }

    /// Every state image stored by a row or by `SaveState` so far, in order.
    pub fn stored_states(&self) -> &[recurrent::Image] {
        self.recurrent.as_ref().map_or(&[], |p| &p.stored)
    }

    /// Every executed zero as `(step, group, block)`.
    pub fn zero_log(&self) -> &[(u64, u32, u32)] {
        &self.zero_log
    }

    /// Every executed encrypt (`true`) or decrypt as `(step, group, block, encrypt)`.
    pub fn crypt_log(&self) -> &[(u64, u32, u32, bool)] {
        &self.crypt_log
    }

    /// Whether a block (or state buffer) is held encrypted.
    pub fn block_is_encrypted(&self, group: u32, block: u32) -> bool {
        self.encrypted_under(group, block).is_some()
    }

    /// The keystream fingerprint of the key a block (or state buffer) is encrypted under
    /// (`None`: plaintext). Equal fingerprints mean the same key.
    pub fn encrypted_under(&self, group: u32, block: u32) -> Option<u64> {
        match self.state_pool(group) {
            Some(p) => p.encrypted[block as usize],
            None => self.encrypted[group as usize][block as usize],
        }
    }

    /// Every executed encrypt's nonce words as `(step, group, block, words)`.
    pub fn nonce_log(&self) -> &[(u64, u32, u32, [u32; 3])] {
        &self.nonce_log
    }

    /// Layer-positions the window chain computed so far.
    pub fn chain_writes(&self) -> u64 {
        self.chain_writes
    }

    /// Whether the slot holds no per-sequence state: no open pooled entry of the chain
    /// model, and no recurrent base or tail.
    pub fn slot_state_is_clear(&self, slot: u32) -> bool {
        self.pairs[slot as usize].is_empty()
            && self
                .recurrent
                .as_ref()
                .is_none_or(|p| p.slot_is_clear(slot))
    }

    /// Every executed demote (`true`) or promote as `(step, group, block, host, demote)`.
    pub fn transfer_log(&self) -> &[(u64, u32, u32, u32, bool)] {
        &self.transfer_log
    }

    /// Every executed host zero as `(step, group, host)`.
    pub fn host_zero_log(&self) -> &[(u64, u32, u32)] {
        &self.host_zero_log
    }

    /// Whether every byte of a host block (or host state buffer) is zero.
    pub fn host_block_is_zero(&self, group: u32, host: u32) -> bool {
        if let Some(p) = self.state_pool(group) {
            return p.host_is_zero(host);
        }
        self.host_block(group, host)
            .iter()
            .all(|&(v, p)| v == 0 && p == 0)
    }

    /// The keystream fingerprint a host block's (or host state buffer's) ciphertext is
    /// under (`None`: it holds none).
    pub fn host_encrypted_under(&self, group: u32, host: u32) -> Option<u64> {
        match self.state_pool(group) {
            Some(p) => p.host_encrypted[host as usize],
            None => self.host_encrypted[group as usize][host as usize],
        }
    }

    /// A host block's stored entries, `(value, position)` per offset, as they are.
    pub fn host_block(&self, group: u32, host: u32) -> &[(u64, u32)] {
        let bs = self.cells[group as usize];
        let start = host as usize * bs;
        &self.host_memory[group as usize][start..start + bs]
    }

    /// A device block's stored entries, `(value, position)` per offset, as they are.
    pub fn device_block(&self, group: u32, block: u32) -> &[(u64, u32)] {
        let bs = self.cells[group as usize];
        let start = block as usize * bs;
        &self.memory[group as usize][start..start + bs]
    }

    /// Steps executed.
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Buckets of the executed steps, in order.
    pub fn buckets_used(&self) -> &[Bucket] {
        &self.buckets_used
    }

    /// Rows of the executed steps, in order.
    pub fn rows_used(&self) -> &[Vec<SeqEntry>] {
        &self.rows_used
    }

    /// Per step, which rows ran chunked ([`StepAux::chunked`](crate::executor::StepAux));
    /// kept only under a chunk grid, so a mock without one records nothing a step.
    pub fn chunked_used(&self) -> &[Vec<bool>] {
        &self.chunked_used
    }

    /// Whether every byte of a block (or state buffer) is zero.
    pub fn block_is_zero(&self, group: u32, block: u32) -> bool {
        if let Some(p) = self.state_pool(group) {
            return p.is_zero(block);
        }
        self.device_block(group, block)
            .iter()
            .all(|&(v, p)| v == 0 && p == 0)
    }

    /// XORs block `block` of `group` with its keystream, and checks and records its state.
    fn crypt(
        &mut self,
        group: u32,
        block: u32,
        key: &KvKey,
        nonce: &KvNonce,
        encrypt: bool,
    ) -> Result<(), ExecutorError> {
        let print = fingerprint(key);
        let state = &mut self.encrypted[group as usize][block as usize];
        match (encrypt, *state) {
            (true, None) => *state = Some(print),
            (false, Some(p)) if p == print => *state = None,
            (false, Some(_)) => {
                return Err(ExecutorError(format!(
                    "group {group} block {block}: decrypt under another key"
                )));
            }
            (true, Some(_)) => {
                return Err(ExecutorError(format!(
                    "group {group} block {block}: encrypted twice"
                )));
            }
            (false, None) => {
                return Err(ExecutorError(format!(
                    "group {group} block {block}: decrypt of a plaintext block"
                )));
            }
        }
        let bs = self.cells[group as usize];
        let start = block as usize * bs;
        let cells = &mut self.memory[group as usize][start..start + bs];
        if encrypt {
            self.nonce_log
                .push((self.steps, group, block, nonce.words()));
        }
        KvKeystream::new(key, nonce).range(3 * bs, |i, k| {
            let (v, p) = &mut cells[i / 3];
            match i % 3 {
                0 => *v ^= u64::from(k),
                1 => *v ^= u64::from(k) << 32,
                _ => *p ^= k,
            }
        });
        self.crypt_log.push((self.steps, group, block, encrypt));
        Ok(())
    }

    fn set_table(&mut self, slot: u32, group: u32, index: u32, block: u32) {
        let cur = &mut self.tables[slot as usize][group as usize][index as usize];
        let old = *cur;
        *cur = block;
        let mapped = &mut self.mapped[group as usize];
        if old != NULL_BLOCK {
            let c = mapped.get_mut(&old).expect("mapped block counted");
            *c -= 1;
            if *c == 0 {
                mapped.remove(&old);
            }
        }
        if block != NULL_BLOCK {
            *mapped.entry(block).or_default() += 1;
        }
    }

    fn locate(&self, slot: u32, group: u32, pos: u32) -> Result<usize, ExecutorError> {
        let bs = self.spec.block_size;
        let block = self.tables[slot as usize][group as usize][(pos / bs) as usize];
        if block == NULL_BLOCK {
            return Err(ExecutorError(format!(
                "slot {slot} group {group} position {pos}: unmapped block"
            )));
        }
        Ok((block * bs + pos % bs) as usize)
    }

    fn write(&mut self, slot: u32, pos: u32, token: u32) -> Result<(), ExecutorError> {
        let bs = self.spec.block_size;
        for g in 0..self.spec.kv_groups.len() as u32 {
            let block = self.tables[slot as usize][g as usize][(pos / bs) as usize];
            if self.mapped[g as usize].get(&block).copied().unwrap_or(0) != 1 {
                return Err(ExecutorError(format!(
                    "slot {slot} group {g} position {pos}: write to an unmapped or shared block"
                )));
            }
            let at = self.locate(slot, g, pos)?;
            self.memory[g as usize][at] = (kv_value(&self.cfg, token, pos, g), pos);
        }
        Ok(())
    }

    fn read(&self, slot: u32, group: u32, pos: u32) -> Result<u64, ExecutorError> {
        let at = self.locate(slot, group, pos)?;
        let (v, p) = self.memory[group as usize][at];
        if v == 0 || p != pos {
            return Err(ExecutorError(format!(
                "slot {slot} group {group} position {pos}: read of zeroed or foreign KV"
            )));
        }
        Ok(v)
    }

    /// The cell of `layer` of the entry covering `pos` in the block `slot` maps there.
    fn cell(&self, slot: u32, group: u32, layer: u32, pos: u32) -> Result<usize, ExecutorError> {
        let gs = &self.spec.kv_groups[group as usize];
        let bs = self.spec.block_size;
        let block = self.tables[slot as usize][group as usize][(pos / bs) as usize];
        if block == NULL_BLOCK {
            return Err(ExecutorError(format!(
                "slot {slot} group {group} position {pos}: unmapped block"
            )));
        }
        let cells = self.cells[group as usize];
        let layers = cells / (bs / gs.ratio) as usize;
        Ok(block as usize * cells + (pos % bs / gs.ratio) as usize * layers + layer as usize)
    }

    /// Writes `layer`'s value for the entry completed at `pos`, from logical device `dev`.
    fn put(
        &mut self,
        slot: u32,
        group: u32,
        layer: u32,
        pos: u32,
        value: u64,
        dev: u32,
    ) -> Result<(), ExecutorError> {
        if self.spec.kv_groups[group as usize].device != dev {
            return Err(ExecutorError(format!(
                "group {group} written from device {dev}"
            )));
        }
        let at = self.cell(slot, group, layer, pos)?;
        let block =
            self.tables[slot as usize][group as usize][(pos / self.spec.block_size) as usize];
        if self.mapped[group as usize]
            .get(&block)
            .copied()
            .unwrap_or(0)
            != 1
        {
            return Err(ExecutorError(format!(
                "slot {slot} group {group} position {pos}: write to a shared block"
            )));
        }
        self.memory[group as usize][at] = (value, pos);
        Ok(())
    }

    /// Reads `layer`'s value for the entry completed at `pos`, from logical device `dev`;
    /// fails where that layer never wrote it.
    fn get(
        &self,
        slot: u32,
        group: u32,
        layer: u32,
        pos: u32,
        dev: u32,
    ) -> Result<u64, ExecutorError> {
        if self.spec.kv_groups[group as usize].device != dev {
            return Err(ExecutorError(format!(
                "group {group} read from device {dev}"
            )));
        }
        let at = self.cell(slot, group, layer, pos)?;
        let (v, p) = self.memory[group as usize][at];
        if v == 0 || p != pos {
            return Err(ExecutorError(format!(
                "slot {slot} group {group} layer {layer} position {pos}: read of KV that \
                 was never computed, zeroed or foreign"
            )));
        }
        Ok(v)
    }

    fn state(&self, slot: u32, role: KvRole, q: u32) -> Result<u64, ExecutorError> {
        let mut err = None;
        let s = fold_state(&self.spec, role, q, |g, p| match self.read(slot, g, p) {
            Ok(v) => v,
            Err(e) => {
                err.get_or_insert(e);
                0
            }
        });
        match err {
            Some(e) => Err(e),
            None => Ok(s),
        }
    }

    /// The target's distribution at `q`; `recurrent` is what a recurrent state at `q + 1`
    /// contributes (0 without one).
    fn target_probs(
        &self,
        slot: u32,
        q: u32,
        recurrent: u64,
        params: &SamplingParams,
    ) -> Result<(Vec<f32>, Vec<f64>), ExecutorError> {
        let logits = logits_from_state(
            &self.cfg,
            self.spec.vocab_size,
            self.state(slot, KvRole::Target, q)? ^ recurrent,
        );
        let probs = sampling::processed_probs(self.spec.logits(&logits), params);
        Ok((logits, probs))
    }

    fn draft_probs(
        &self,
        slot: u32,
        q: u32,
        target: &[f64],
        params: &SamplingParams,
    ) -> Result<Vec<f64>, ExecutorError> {
        let has_drafter = self
            .spec
            .kv_groups
            .iter()
            .any(|g| g.role == KvRole::Drafter);
        let noise_state = if has_drafter {
            self.state(slot, KvRole::Drafter, q)?
        } else {
            mix64(q as u64 ^ 0xabcdef)
        };
        Ok(self.mix_draft(noise_state, target, params))
    }

    /// The drafter's distribution: the target's mixed with noise seeded by `noise_state`,
    /// by the configured agreement; its argmax, one-hot, for a greedy row.
    fn mix_draft(&self, noise_state: u64, target: &[f64], params: &SamplingParams) -> Vec<f64> {
        let noise_logits = logits_from_state(&self.cfg, self.spec.vocab_size, noise_state ^ 0x77);
        let noise = sampling::processed_probs(
            self.spec.logits(&noise_logits),
            &SamplingParams::random(1.0, 0).expect("valid constant"),
        );
        let a = self.cfg.draft_agreement;
        let mix: Vec<f64> = target
            .iter()
            .zip(&noise)
            .map(|(p, r)| a * p + (1.0 - a) * r)
            .collect();
        if params.is_greedy() {
            let mut best = 0;
            for (i, &v) in mix.iter().enumerate() {
                if v > mix[best] {
                    best = i;
                }
            }
            let mut one_hot = vec![0.0; mix.len()];
            one_hot[best] = 1.0;
            one_hot
        } else {
            mix
        }
    }
}

impl MockExecutor {
    /// Runs `m` if it names the state pool or saves a state; `false` if it is the KV's.
    fn state_maintenance(
        &mut self,
        step: &StepInput,
        m: &Maintenance,
    ) -> Result<bool, ExecutorError> {
        let Some(index) = self.recurrent.as_ref().map(|p| p.index) else {
            return Ok(false);
        };
        let (cfg, bs, steps) = (self.cfg, self.spec.block_size, self.steps);
        let pool = self.recurrent.as_mut().expect("a state pool");
        match *m {
            Maintenance::SaveState { slot, len, buffer } => {
                pool.save(&cfg, bs, slot, len, buffer)?
            }
            Maintenance::Zero { group, block } if group == index => {
                pool.zero(block);
                self.zero_log.push((steps, group, block));
            }
            Maintenance::Encrypt {
                group,
                block,
                key,
                nonce,
            }
            | Maintenance::Decrypt {
                group,
                block,
                key,
                nonce,
            } if group == index => {
                let encrypt = matches!(m, Maintenance::Encrypt { .. });
                let key = step.kv_keys.get(key as usize).ok_or_else(|| {
                    ExecutorError(format!("maintenance names key {key}, not in the step"))
                })?;
                pool.crypt(block, key, &nonce, encrypt)?;
                if encrypt {
                    self.nonce_log.push((steps, group, block, nonce.words()));
                }
                self.crypt_log.push((steps, group, block, encrypt));
            }
            Maintenance::Demote { group, block, host } if group == index => {
                pool.demote(block, host)?;
                self.transfer_log.push((steps, group, block, host, true));
            }
            Maintenance::Promote { group, host, block } if group == index => {
                pool.promote(host, block)?;
                self.transfer_log.push((steps, group, block, host, false));
            }
            Maintenance::ZeroHost { group, host } if group == index => {
                pool.zero_host(host);
                self.host_zero_log.push((steps, group, host));
            }
            Maintenance::Copy { group, .. } if group == index => {
                return Err(ExecutorError("a copy names the state pool".into()));
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Checks a step's state rows and writes as a whole: one base per row, and no buffer
    /// written twice.
    fn check_state_step(&self, step: &StepInput) -> Result<(), ExecutorError> {
        let aux = &step.aux;
        if self.recurrent.is_none() {
            if !aux.state_rows.is_empty() || !aux.state_writes.is_empty() {
                return Err(ExecutorError("state rows for a model without state".into()));
            }
            return Ok(());
        }
        if aux.state_rows.len() != step.seqs.len() {
            return Err(ExecutorError("every row needs its state base".into()));
        }
        let mut written = std::collections::HashSet::new();
        for w in &aux.state_writes {
            if w.row as usize >= step.seqs.len() {
                return Err(ExecutorError(format!("a state write names row {}", w.row)));
            }
            if !written.insert(w.buffer) {
                return Err(ExecutorError(format!(
                    "state buffer {} written twice in a step",
                    w.buffer
                )));
            }
        }
        Ok(())
    }

    /// Checks and folds a row's state up to its `context_len`, when the model has one.
    fn begin_state_row(
        &mut self,
        step: &StepInput,
        row: usize,
        e: &SeqEntry,
    ) -> Result<Option<recurrent::RowState>, ExecutorError> {
        let cfg = self.cfg;
        let bs = self.spec.block_size;
        let Some(pool) = self.recurrent.as_mut() else {
            return Ok(None);
        };
        let writes: Vec<StateWrite> = step
            .aux
            .state_writes
            .iter()
            .filter(|w| w.row as usize == row)
            .copied()
            .collect();
        let others: Vec<u32> = step
            .aux
            .state_rows
            .iter()
            .enumerate()
            .filter(|&(i, r)| i != row && r.base != NULL_STATE)
            .map(|(_, r)| r.base)
            .collect();
        pool.begin_row(
            &cfg,
            bs,
            e.slot,
            row,
            e.context_len,
            e.num_tokens,
            step.aux.state_rows[row],
            writes,
            &others,
        )
        .map(Some)
    }
}

impl Executor for MockExecutor {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    fn chunk_grid(&self) -> Option<u32> {
        self.grid
    }

    fn execute(&mut self, step: &StepInput) -> Result<StepOutput, ExecutorError> {
        self.steps += 1;
        if step.seqs.len() as u32 > step.bucket.max_seqs
            || step.query_tokens() > step.bucket.max_tokens
        {
            return Err(ExecutorError("batch exceeds its bucket".into()));
        }
        self.buckets_used.push(step.bucket);
        self.rows_used.push(step.seqs.clone());
        if self.grid.is_some() {
            self.chunked_used.push(step.aux.chunked.clone());
        }
        for m in &step.maintenance {
            if self.state_maintenance(step, m)? {
                continue;
            }
            let bs = match *m {
                Maintenance::Copy { group, .. }
                | Maintenance::Zero { group, .. }
                | Maintenance::Encrypt { group, .. }
                | Maintenance::Decrypt { group, .. }
                | Maintenance::Demote { group, .. }
                | Maintenance::Promote { group, .. }
                | Maintenance::ZeroHost { group, .. } => self.cells[group as usize],
                Maintenance::ResetSlot { .. } | Maintenance::SaveState { .. } => 0,
            };
            match *m {
                Maintenance::Zero { group, block } => {
                    let start = block as usize * bs;
                    self.memory[group as usize][start..start + bs].fill((0, 0));
                    self.encrypted[group as usize][block as usize] = None;
                    self.zero_log.push((self.steps, group, block));
                }
                Maintenance::Encrypt {
                    group,
                    block,
                    key,
                    nonce,
                }
                | Maintenance::Decrypt {
                    group,
                    block,
                    key,
                    nonce,
                } => {
                    let encrypt = matches!(m, Maintenance::Encrypt { .. });
                    let key = step.kv_keys.get(key as usize).ok_or_else(|| {
                        ExecutorError(format!("maintenance names key {key}, not in the step"))
                    })?;
                    self.crypt(group, block, key, &nonce, encrypt)?;
                }
                Maintenance::Copy { group, src, dst } => {
                    let g = &mut self.memory[group as usize];
                    g.copy_within(
                        src as usize * bs..(src as usize + 1) * bs,
                        dst as usize * bs,
                    );
                    let e = &mut self.encrypted[group as usize];
                    e[dst as usize] = e[src as usize];
                }
                Maintenance::Demote { group, block, host } => {
                    let (g, b, h) = (group as usize, block as usize, host as usize);
                    let Some(print) = self.encrypted[g][b] else {
                        return Err(ExecutorError(format!(
                            "group {group} block {block}: demote of a plaintext block"
                        )));
                    };
                    let cells = self.memory[g][b * bs..(b + 1) * bs].to_vec();
                    self.host_memory[g][h * bs..(h + 1) * bs].copy_from_slice(&cells);
                    self.host_encrypted[g][h] = Some(print);
                    self.transfer_log
                        .push((self.steps, group, block, host, true));
                }
                Maintenance::Promote { group, host, block } => {
                    let (g, b, h) = (group as usize, block as usize, host as usize);
                    let Some(print) = self.host_encrypted[g][h] else {
                        return Err(ExecutorError(format!(
                            "group {group} host block {host}: promote of a block holding no ciphertext"
                        )));
                    };
                    if !self.block_is_zero(group, block) || self.encrypted[g][b].is_some() {
                        return Err(ExecutorError(format!(
                            "group {group} block {block}: promote into a block that is not zero"
                        )));
                    }
                    let cells = self.host_memory[g][h * bs..(h + 1) * bs].to_vec();
                    self.memory[g][b * bs..(b + 1) * bs].copy_from_slice(&cells);
                    self.encrypted[g][b] = Some(print);
                    self.transfer_log
                        .push((self.steps, group, block, host, false));
                }
                Maintenance::ZeroHost { group, host } => {
                    let (g, h) = (group as usize, host as usize);
                    self.host_memory[g][h * bs..(h + 1) * bs].fill((0, 0));
                    self.host_encrypted[g][h] = None;
                    self.host_zero_log.push((self.steps, group, host));
                }
                Maintenance::SaveState { .. } => {
                    return Err(ExecutorError("a state saved without a state pool".into()));
                }
                Maintenance::ResetSlot { slot } => {
                    self.pairs[slot as usize].clear();
                    if let Some(p) = self.recurrent.as_mut() {
                        p.reset(slot);
                    }
                    for g in 0..self.spec.kv_groups.len() {
                        for idx in 0..self.tables[slot as usize][g].len() {
                            if self.tables[slot as usize][g][idx] != NULL_BLOCK {
                                self.set_table(slot, g as u32, idx as u32, NULL_BLOCK);
                            }
                        }
                    }
                }
            }
        }
        for u in &step.table_updates {
            if self.state_pool(u.group).is_some() {
                return Err(ExecutorError("a table update names the state pool".into()));
            }
            self.set_table(u.slot, u.group, u.index, u.block);
        }
        self.check_state_step(step)?;
        let chunked_rows = match self.grid {
            Some(_) if step.aux.chunked.len() != step.seqs.len() => {
                return Err(ExecutorError("every row needs its method".into()));
            }
            None if !step.aux.chunked.is_empty() => {
                return Err(ExecutorError("chunked rows without a chunk grid".into()));
            }
            _ => step.aux.chunked.clone(),
        };

        let stride = self.spec.max_draft_tokens + 1;
        let mut out = StepOutput {
            tokens: vec![0; step.seqs.len() * stride as usize],
            stride,
            num_tokens: vec![0; step.seqs.len()],
            logits: step.return_logits.then(Vec::new),
        };
        for (row, e) in step.seqs.iter().enumerate() {
            if self.chain.is_some() {
                let (produced, row_logits) = self.chain_row(step, row, e)?;
                let base = row * stride as usize;
                out.tokens[base..base + produced.len()].copy_from_slice(&produced);
                out.num_tokens[row] = produced.len() as u32;
                if let Some(l) = out.logits.as_mut() {
                    l.push(row_logits);
                }
                continue;
            }
            let toks =
                &step.token_ids[e.token_start as usize..(e.token_start + e.num_tokens) as usize];
            // The row's tokens from `context_len - h` on: its history, its host tokens,
            // then its drafts as they are drawn; `hist(q)` is what the ids before `q` add.
            let h = self.spec.token_history as usize;
            let mut known = step
                .aux
                .history_ids
                .get(row * h..(row + 1) * h)
                .ok_or_else(|| ExecutorError("a row without its token history".into()))?
                .to_vec();
            known.extend_from_slice(toks);
            let (cfg, context_len) = (self.cfg, e.context_len);
            let hist = move |known: &[u32], q: u32| {
                let i = (q - context_len) as usize;
                history_word(&cfg, &known[i..i + h])
            };
            let mut rec = self.begin_state_row(step, row, e)?;
            let chunked = chunked_rows.get(row).copied().unwrap_or(false);
            if chunked && e.num_drafts > 0 {
                return Err(ExecutorError(format!("row {row}: a chunked row drafts")));
            }
            for (i, &t) in toks.iter().enumerate() {
                let pos = e.context_len + i as u32;
                if step.positions[e.token_start as usize + i] != pos {
                    return Err(ExecutorError("positions disagree with context_len".into()));
                }
                self.write(e.slot, pos, t)?;
                if chunked {
                    continue;
                }
                if let (Some(pool), Some(rs)) = (self.recurrent.as_mut(), rec.as_mut()) {
                    pool.advance(&self.cfg, rs, t);
                }
            }
            if chunked
                && let (Some(pool), Some(rs), Some(g)) =
                    (self.recurrent.as_mut(), rec.as_mut(), self.grid)
            {
                pool.chunk_row(&self.cfg, rs, toks, g)?;
            }
            // What the state at `last + 1` contributes, and the state the drafts run on.
            let mut spec_state = rec.as_ref().map(|rs| rs.state);
            let recurrent = spec_state.map_or(0, |st| st.output());
            // Every query must see a complete window (validates the tables).
            for i in 0..e.num_tokens {
                self.state(e.slot, KvRole::Target, e.context_len + i)?;
            }
            let mut row_logits = Vec::new();
            if !e.sample {
                if let (Some(pool), Some(rs)) = (self.recurrent.as_mut(), rec) {
                    pool.end_row(rs, &[])?;
                }
                if let Some(l) = out.logits.as_mut() {
                    l.push(row_logits);
                }
                continue;
            }
            let last = e.context_len + e.num_tokens - 1;
            if last == 0 && e.num_drafts > 0 {
                return Err(ExecutorError(
                    "drafts requested at position 0, where none can exist".into(),
                ));
            }
            let params = e.sampling;
            let mut drafts = Vec::new();
            let produced = if e.num_drafts == 0 {
                let (logits, _) =
                    self.target_probs(e.slot, last, recurrent ^ hist(&known, last), &params)?;
                let t = sampling::sample(self.spec.logits(&logits), &params, last as u64 + 1);
                row_logits.push(logits);
                vec![t]
            } else {
                let k = e.num_drafts as usize;
                // What the state contributes at each verified position: speculative,
                // never stored.
                let mut recurrents = vec![recurrent];
                for j in 0..k {
                    let q = last + j as u32;
                    let (_, p) =
                        self.target_probs(e.slot, q, recurrents[j] ^ hist(&known, q), &params)?;
                    let qd = self.draft_probs(e.slot, q, &p, &params)?;
                    let d = chain::draw_draft(&qd);
                    self.write(e.slot, q + 1, d)?;
                    if let Some(st) = spec_state.as_mut() {
                        *st = st.step(&self.cfg, d, q + 1);
                    }
                    recurrents.push(spec_state.map_or(0, |st| st.output()));
                    known.push(d);
                    drafts.push(d);
                }
                let mut p_rows = Vec::with_capacity(k + 1);
                for (j, &recurrent) in recurrents.iter().enumerate() {
                    let q = last + j as u32;
                    let (logits, p) =
                        self.target_probs(e.slot, q, recurrent ^ hist(&known, q), &params)?;
                    row_logits.push(logits);
                    p_rows.push(p);
                }
                let accepted = sampling::chain_accept(&p_rows, &drafts, &params, last as u64 + 1);
                row_logits.truncate(accepted.len());
                accepted
            };
            if let (Some(pool), Some(rs)) = (self.recurrent.as_mut(), rec) {
                pool.end_row(rs, &drafts)?;
            }
            let base = row * stride as usize;
            out.tokens[base..base + produced.len()].copy_from_slice(&produced);
            out.num_tokens[row] = produced.len() as u32;
            if let Some(l) = out.logits.as_mut() {
                l.push(row_logits);
            }
        }
        Ok(out)
    }
}
