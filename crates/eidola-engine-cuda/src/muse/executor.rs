//! [`MuseCudaExecutor`]: the serving core's [`Executor`] for Muse Glimmer 1.5 on a
//! [`MuseDevice`].
//!
//! It reproduces `eidola-engine-cpu`'s `MuseCpuExecutor` step for step: in the exact
//! profile the same logits bit for bit, in the fast one within measured noise of them; in
//! both, a row's own numbers whatever else its step runs, however its prompt was cut, and
//! wherever its cached prefix came from.
//!
//! A step is its maintenance and table updates, then one launch sequence over fixed
//! scratch ([`program`]) that reads every per-step value from one table ([`super::plan`]),
//! then one read-back: the status word and a token for every row that chooses one. The
//! model keeps nothing of a sequence but its KV, in a group of the global layers, which
//! holds every position, and one of the sliding layers, which holds their window.
//!
//! With a drafter ([`drafting`]) a third group holds its context, and a drafting row's
//! drafts are more rows of the one target pass. Each position's token is then chosen from
//! its own logits under its own seed, as without drafts, and a draft is kept while it is
//! that token: what a request emits does not depend on what was drafted.
//!
//! A uniform decode step runs a rung's padded launch sequence, replayed from its captured
//! graph or directly; any other step runs the sequence laid out for itself.

#[path = "drafting.rs"]
mod drafting;
#[path = "program.rs"]
mod program;

use eidola_engine::executor::{Executor, ExecutorError, SeqEntry, Slot, StepInput, StepOutput};
use eidola_engine::sampling::SamplingParams;
use eidola_engine::spec::{
    AttentionKind, Bucket, Coverage, DraftSteps, KvGroupSpec, KvRole, ModelSpec, NULL_BLOCK,
};
use eidola_engine_model::muse::{
    DrafterConfig, LayerKind, MuseConfig, MuseDrafter, MuseModel, WeightFormat,
};

use super::HEAD_DIM;
use super::abi::PathSeq;
use super::device::MuseDevice;
use super::plan::{self, AttnGeometry, AttnRows, Layout, StepPlan};
use super::weights::DevWeights;
use crate::fa2::d128::{BLOCK_ROWS, SPLIT_KEYS};
use crate::fa2::plan::PassCaps;
use crate::fa2::plan::{KV_TILE, most_window_chunks};
use crate::memory::Alloc;
use crate::pools::{KvPool, Maintained, Pools, StatePool};
use crate::profile::QwenProfile;
use crate::qwen::rungs::{Rung, StepTable, pick_rung};
pub use crate::rungs::{CudaGraphs, DecodePath};
use crate::rungs::{DecodeStats, PAD_TOKEN};
use crate::sampler::SampleRow;
use crate::{CudaError, Result, narrow};
use drafting::{DraftDims, DraftScratch};
use program::{AttendOf, Caps, HEAD_ROWS, HeadsOf, Scratch};

/// Decoding rows whose attention is worth a launch of its own beside a prefill's: below
/// about this many, a second launch takes as long as the blocks it saves.
pub const DECODE_LAUNCH: u32 = 96;

/// The global layers' KV group, which holds every position.
const GLOBAL: usize = 0;
/// The sliding layers' KV group.
const SLIDING: usize = 1;
/// The drafter's context.
const DRAFTER: usize = 2;
/// Candidates a draft is chosen among.
const TOP: u32 = 16;

/// Blocks a draft block may reach past those its step maps, which cover its first two
/// rows at least.
fn own_blocks(block_size: u32) -> u32 {
    (BLOCK_ROWS - 2).div_ceil(block_size)
}

/// Executor configuration: the reference executor's memory geometry, and whether decode
/// steps replay graphs.
#[derive(Clone, Debug, PartialEq)]
pub struct MuseCudaExecutorConfig {
    /// Positions per KV block (every group).
    pub block_size: u32,
    /// Physical blocks of the global group, including the null block 0.
    pub num_blocks: u32,
    /// Physical blocks of the sliding group, and of the drafter's when drafting, including
    /// the null block 0.
    pub window_blocks: u32,
    /// Host-tier blocks of the global group, including the null block 0; 0 for none.
    pub host_blocks: u32,
    /// Host-tier blocks of the sliding group, and of the drafter's when drafting, including
    /// the null block 0; 0 for none.
    pub window_host_blocks: u32,
    pub num_state_slots: u32,
    pub max_model_len: u32,
    pub buckets: Vec<Bucket>,
    /// Drafted tokens a speculative step, fewer than the rows of the drafter's block; 0
    /// for no drafting and no drafter group.
    pub draft_tokens: u32,
    /// The widths drafting steps through with the load, `draft_tokens` the first; none for
    /// that one always. Decode steps of each have rungs for as many rows as run at it.
    pub draft_steps: Option<DraftSteps>,
    pub sampleable_vocab_size: u32,
    /// Fast: keys the target's sliding layers split their windows at, whole blocks and a
    /// multiple of 64; none for one reduction over the whole window. The two round
    /// differently, so it is one choice for an executor's life.
    pub window_split: Option<u32>,
    /// Fast: in a step that also prefills, the decoding rows' attention is a launch of its
    /// own where there are at least this many of them; none for one launch always. Only
    /// speed depends on it ([`DECODE_LAUNCH`]).
    pub decode_launch: Option<u32>,
    /// Whether uniform decode steps replay graphs captured at construction.
    pub graphs: CudaGraphs,
}

/// The model's dimensions and constants, as the kernels take them.
#[derive(Clone, Debug)]
struct Dims {
    hidden: u32,
    inner: u32,
    vocab: u32,
    q_heads: u32,
    kv_heads: u32,
    eps: f32,
    post_eps: f32,
    qk_scale: f32,
    /// The attention's softmax scale.
    scale: f32,
    output_multiplier: f32,
    logit_cap: f32,
    /// Per layer: its group and its index there.
    layer_kv: Vec<(usize, u32)>,
}

impl Dims {
    fn of(c: &MuseConfig) -> Result<Dims> {
        let a = &c.attention;
        let of = |x: usize| narrow(x, "a model dimension");
        let mut layers = [0u32; 2];
        let layer_kv = (c.layers.iter())
            .map(|l| {
                let g = match l.kind {
                    LayerKind::Global => GLOBAL,
                    LayerKind::Sliding => SLIDING,
                };
                layers[g] += 1;
                (g, layers[g] - 1)
            })
            .collect();
        Ok(Dims {
            hidden: of(c.hidden_size)?,
            inner: of(c.intermediate_size)?,
            vocab: of(c.vocab_size)?,
            q_heads: of(a.num_q_heads)?,
            kv_heads: of(a.num_kv_heads)?,
            eps: c.rms_norm_eps,
            post_eps: c.post_norm_eps,
            qk_scale: c.qk_scale,
            scale: a.softmax_scale,
            output_multiplier: c.output_multiplier,
            logit_cap: c.logit_cap,
            layer_kv,
        })
    }

    /// Layers whose KV is in group `g`.
    fn layers_in(&self, g: usize) -> usize {
        self.layer_kv.iter().filter(|(of, _)| *of == g).count()
    }

    fn q_width(&self) -> u32 {
        self.q_heads * HEAD_DIM
    }
    fn kv_width(&self) -> u32 {
        self.kv_heads * HEAD_DIM
    }
}

/// The CUDA executor for Muse Glimmer 1.5.
pub struct MuseCudaExecutor<D: MuseDevice> {
    dev: D,
    cfg: MuseCudaExecutorConfig,
    spec: ModelSpec,
    dims: Dims,
    draft_dims: Option<DraftDims>,
    weights: DevWeights,
    pools: Pools,
    /// Each group's attention.
    geometry: Vec<AttnGeometry>,
    /// `[slot][group][logical block]`.
    tables: Vec<Vec<Vec<u32>>>,
    scratch: Scratch,
    /// The table the program reads: the rungs' fixed one, or the eager one.
    table: StepTable,
    rungs: Vec<Rung<Vec<PassCaps>, Layout>>,
    path: DecodePath,
    stats: DecodeStats,
    /// Steps whose decoding rows had an attention launch of their own.
    apart: u64,
    had_rows: bool,
    idle_scrubs: u64,
    steps: u64,
    /// The last drafting step's drafts, lane by lane, once asked for.
    drafts: Option<Vec<Vec<u32>>>,
}

/// A count the configuration bounds far below 2^32.
fn n32(x: usize) -> u32 {
    u32::try_from(x).expect("a count within the kernels' 32-bit range")
}

fn refuse(what: impl Into<String>) -> CudaError {
    CudaError::new(what)
}

/// Whether the executor runs the model: its kernels take NVFP4 projections and the
/// released head width. Needs no device.
pub fn check_supported(model: &MuseModel) -> Result<()> {
    let c = model.config();
    let a = &c.attention;
    if c.format != WeightFormat::Nvfp4 {
        return Err(refuse(
            "the Muse CUDA executor runs NVFP4 projections; this checkpoint stores BF16 ones, \
             which the cpu executor serves",
        ));
    }
    if a.head_dim != HEAD_DIM as usize {
        return Err(refuse("the attention kernels take heads 128 wide"));
    }
    if !c.hidden_size.is_multiple_of(64)
        || !c.intermediate_size.is_multiple_of(64)
        || c.hidden_size > super::abi::NORMS_WIDTH as usize
        || !c.vocab_size.is_multiple_of(8)
    {
        return Err(refuse("the model's widths are not the kernels'"));
    }
    if [LayerKind::Global, LayerKind::Sliding]
        .iter()
        .any(|k| !c.layers.iter().any(|l| l.kind == *k))
    {
        return Err(refuse("the executor runs a model with both layer kinds"));
    }
    Ok(())
}

/// A row of a step: a real one, or a rung's padding.
#[derive(Clone, Debug)]
struct Row {
    /// `None` for padding, which reads and writes the groups' pad blocks.
    slot: Option<Slot>,
    /// Its first position, and its tokens from there.
    from: u32,
    tokens: Vec<u32>,
    /// The last of its tokens, which the drafter fills in.
    drafts: u32,
    /// How its next token is chosen, if it is.
    sampling: Option<SamplingParams>,
}

impl Row {
    fn pad(drafts: u32) -> Row {
        Row {
            slot: None,
            from: 0,
            tokens: vec![PAD_TOKEN; 1 + drafts as usize],
            drafts,
            sampling: Some(SamplingParams::greedy()),
        }
    }
}

// ---- construction ----

/// Device bytes of a step's working memory for the configuration, which needs no device:
/// what [`MuseCudaExecutor::new`] allocates beside the weights, the KV pools and the steps'
/// tables. `drafter` is read if the configuration drafts.
pub fn scratch_bytes(
    model: &MuseConfig,
    drafter: Option<&DrafterConfig>,
    cfg: &MuseCudaExecutorConfig,
    profile: QwenProfile,
) -> Result<u64> {
    let window = narrow(model.attention.window, "the window")?;
    let drafter = (drafter.filter(|_| cfg.draft_tokens > 0))
        .map(|d| DraftDims::of(d, model, cfg.sampleable_vocab_size))
        .transpose()?;
    Scratch::bytes(
        &Dims::of(model)?,
        drafter.as_ref(),
        cfg.sampleable_vocab_size,
        capacities(cfg, window, profile),
    )
}

impl<D: MuseDevice> MuseCudaExecutor<D> {
    /// An executor over `model` on `dev`, and over `drafter` if the configuration drafts.
    /// Refuses a configuration the kernels cannot run.
    pub fn new(
        dev: D,
        model: &MuseModel,
        drafter: Option<&MuseDrafter>,
        cfg: MuseCudaExecutorConfig,
    ) -> Result<Self> {
        check_supported(model)?;
        let k = cfg.draft_tokens;
        let drafter = drafter.filter(|_| k > 0);
        if k >= BLOCK_ROWS || (k > 0 && drafter.is_none()) {
            return Err(refuse(format!("{k} drafts a step without a block of them")));
        }
        let draft_dims = drafter
            .map(|d| DraftDims::of(d.config(), model.config(), cfg.sampleable_vocab_size))
            .transpose()?;
        let c = model.config();
        let a = &c.attention;
        let of = |x: usize| narrow(x, "a model dimension");
        let dims = Dims::of(c)?;
        let layers = [GLOBAL, SLIDING].map(|g| n32(dims.layers_in(g)));
        let window = of(a.window)?;
        if let Some(keys) = cfg.window_split
            && (keys == 0
                || !keys.is_multiple_of(KV_TILE)
                || !keys.is_multiple_of(cfg.block_size.max(1)))
        {
            return Err(refuse(format!(
                "a window split at {keys} keys over blocks of {}",
                cfg.block_size
            )));
        }
        let a_kv_heads = dims.kv_heads;
        let group = |name: String, attention, layers: u32| KvGroupSpec {
            name,
            role: KvRole::Target,
            attention,
            num_layers: layers,
            num_kv_heads: a_kv_heads,
            head_dim_qk: HEAD_DIM,
            head_dim_v: HEAD_DIM,
            num_blocks: match attention {
                AttentionKind::Full => cfg.num_blocks,
                AttentionKind::Sliding { .. } => cfg.window_blocks,
            },
            host_blocks: match attention {
                AttentionKind::Full => cfg.host_blocks,
                AttentionKind::Sliding { .. } => cfg.window_host_blocks,
            },
            ratio: 1,
            device: 0,
            coverage: Coverage::All,
        };
        let sliding = AttentionKind::Sliding { window };
        let mut kv_groups = vec![
            group("global".into(), AttentionKind::Full, layers[GLOBAL]),
            group(format!("sliding-{window}"), sliding, layers[SLIDING]),
        ];
        if let Some(d) = drafter {
            let d = d.config();
            let window = of(d.attention.window)?;
            let of_layers = of(d.layers)?;
            let kind = AttentionKind::Sliding { window };
            kv_groups.push(KvGroupSpec {
                role: KvRole::Drafter,
                num_kv_heads: of(d.attention.num_kv_heads)?,
                ..group("drafter".into(), kind, of_layers)
            });
        }
        let spec = ModelSpec {
            vocab_size: dims.vocab,
            sampleable_vocab_size: cfg.sampleable_vocab_size,
            block_size: cfg.block_size,
            max_model_len: cfg.max_model_len,
            kv_groups,
            max_draft_tokens: k,
            draft_steps: cfg.draft_steps.clone(),
            num_state_slots: cfg.num_state_slots,
            buckets: cfg.buckets.clone(),
            window_chain: None,
            token_history: 0,
            state: None,
        };
        (spec.validate()).map_err(|e| refuse(format!("spec: {e:?}")))?;
        // A draft block runs up to 15 positions past the sequence.
        let positions = cfg.max_model_len + BLOCK_ROWS;
        let weights = DevWeights::load(&dev, model, drafter, positions)?;
        let caps = capacities(&cfg, window, dev.profile());
        let (mut kv, mut geometry) = (Vec::new(), Vec::new());
        for (i, g) in spec.kv_groups.iter().enumerate() {
            let plane = cfg.block_size * g.num_kv_heads * HEAD_DIM;
            let block_bytes = g.num_layers as usize * 2 * plane as usize * 2;
            // Past the seam's ids, one pad block for padding rows, and the drafter's
            // lanes' own.
            let lanes = caps.lanes * own_blocks(cfg.block_size) as usize;
            let blocks = g.num_blocks as usize + 1 + if i == DRAFTER { lanes } else { 0 };
            kv.push(KvPool {
                data: Alloc::new(&dev, blocks * block_bytes)?,
                block_bytes,
                planes: Vec::new(),
                layers: g.num_layers,
                num_blocks: g.num_blocks,
                host_blocks: g.host_blocks,
            });
            geometry.push(AttnGeometry {
                kind: g.attention,
                kv_heads: g.num_kv_heads,
                group_size: match &draft_dims {
                    Some(d) if i == DRAFTER => d.q_heads / d.kv_heads,
                    _ => dims.q_heads / dims.kv_heads,
                },
                page_size: cfg.block_size,
                window_split: cfg.window_split.filter(|_| i != DRAFTER),
                partial_rows: n32(caps.partial_rows),
                short_launch: cfg.decode_launch.filter(|_| i != DRAFTER),
            });
        }
        let pools = Pools::new(&dev, kv, StatePool::default())?;
        let scratch = Scratch::new(
            &dev,
            &dims,
            draft_dims.as_ref(),
            cfg.sampleable_vocab_size,
            caps,
        )?;
        let width = spec.max_blocks_per_seq() as usize;
        let tables =
            vec![vec![vec![NULL_BLOCK; width]; geometry.len()]; cfg.num_state_slots as usize];
        let (table, graphs) = (StepTable::new(&dev)?, cfg.graphs);
        let mut ex = Self {
            dev,
            cfg,
            spec,
            dims,
            draft_dims,
            weights,
            pools,
            geometry,
            tables,
            scratch,
            table,
            rungs: Vec::new(),
            path: DecodePath::Eager,
            stats: DecodeStats::default(),
            apart: 0,
            had_rows: false,
            idle_scrubs: 0,
            steps: 0,
            drafts: None,
        };
        ex.prepare_rungs(graphs == CudaGraphs::On)?;
        Ok(ex)
    }

    /// Lays out every rung and, with graphs on, captures each: run directly over an
    /// all-padding step, captured, and replayed once over it.
    fn prepare_rungs(&mut self, capture: bool) -> Result<()> {
        let fast = self.dev.profile() == QwenProfile::Fast;
        let mut tables = Vec::new();
        let ladders = match &self.cfg.draft_steps {
            None => crate::rungs::draft_ladders(&self.cfg.buckets, self.cfg.draft_tokens),
            Some(steps) => crate::rungs::stepped_ladders(&self.cfg.buckets, steps),
        };
        let rungs = (ladders.iter()).flat_map(|(w, rows)| rows.iter().map(|&r| (*w, r)));
        for (width, rows) in rungs {
            let max_len = self.cfg.max_model_len;
            let reserve = |(i, g): (usize, &AttnGeometry)| match i {
                DRAFTER => g.reserve_blocks(rows, max_len),
                _ => g.reserve(rows, 1 + width, max_len),
            };
            let shape = if fast {
                (self.geometry.iter().enumerate())
                    .map(reserve)
                    .collect::<Result<_>>()?
            } else {
                Vec::new()
            };
            let pads = vec![Row::pad(width); rows as usize];
            let (words, layout) = self.pack(&pads, fast.then_some(&shape))?;
            tables.push(words);
            self.rungs.push(Rung {
                width,
                rows,
                shape,
                layout,
                graph: None,
            });
        }
        let words = tables.iter().map(Vec::len).max().unwrap_or(64);
        self.table.size_fixed(&self.dev, words)?;
        if !capture {
            return Ok(());
        }
        // The next step without rows scrubs what the padding steps leave.
        self.had_rows = true;
        for (g, words) in tables.iter().enumerate() {
            let layout = self.rungs[g].layout.clone();
            self.send(words, true)?;
            self.program(&layout)?;
            self.readback(&layout)?;
            let this = &*self;
            let graph = this.dev.capture(&mut || this.program(&layout))?;
            self.dev.replay(graph.as_ref())?;
            self.readback(&layout)?;
            self.rungs[g].graph = Some(graph);
        }
        self.path = DecodePath::Replay;
        Ok(())
    }

    pub fn device(&self) -> &D {
        &self.dev
    }

    pub fn config(&self) -> &MuseCudaExecutorConfig {
        &self.cfg
    }

    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Device bytes of every KV pool, pad blocks included.
    pub fn pool_bytes(&self) -> u64 {
        self.pools.kv.iter().map(|p| p.data.bytes as u64).sum()
    }

    /// Device bytes of the weights and the rotation tables.
    pub fn weight_bytes(&self) -> u64 {
        self.weights.bytes as u64
    }

    /// Steps run by each path so far.
    pub fn decode_stats(&self) -> DecodeStats {
        self.stats
    }

    /// Steps so far whose decoding rows attended in a launch of their own, beside a
    /// prefill's.
    pub fn apart_steps(&self) -> u64 {
        self.apart
    }

    /// How decode steps that fit a rung run: `Replay` needs the graphs captured.
    pub fn set_decode_path(&mut self, path: DecodePath) -> Result<()> {
        if path == DecodePath::Replay && self.rungs.iter().any(|r| r.graph.is_none()) {
            return Err(refuse("replay needs the graphs captured"));
        }
        self.path = path;
        Ok(())
    }

    /// Keeps every later step's drafts in host memory for [`Self::take_drafts`]. Drafts are
    /// request data: for checks, never for serving.
    pub fn record_drafts(&mut self) {
        self.drafts = Some(Vec::new());
    }

    /// The drafts of each row of the last step that drafted, in the step's order; none
    /// since they were last taken.
    pub fn take_drafts(&mut self) -> Vec<Vec<u32>> {
        self.drafts.as_mut().map_or_else(Vec::new, std::mem::take)
    }

    /// The rungs: `(draft width, rows)`.
    pub fn rungs(&self) -> Vec<(u32, u32)> {
        self.rungs.iter().map(|r| (r.width, r.rows)).collect()
    }
}

/// Partial rows the fast profile's scratch holds at least.
const MIN_PARTIAL_ROWS: usize = 16_384;

/// What the scratch holds: the largest bucket's tokens, its rows' logits, and with
/// drafting a block a row.
fn capacities(cfg: &MuseCudaExecutorConfig, window: u32, profile: QwenProfile) -> Caps {
    let most = |f: fn(&Bucket) -> u32| cfg.buckets.iter().map(f).max().unwrap_or(1) as usize;
    let (seqs, tokens) = (most(|b| b.max_seqs), most(|b| b.max_tokens));
    let fast = profile == QwenProfile::Fast;
    let mut chunks = cfg.max_model_len.div_ceil(SPLIT_KEYS);
    if let Some(keys) = cfg.window_split {
        chunks = chunks.max(most_window_chunks(window, keys));
    }
    let chunks = chunks as usize;
    let width = cfg.draft_tokens as usize;
    let lanes = if width > 0 { seqs } else { 0 };
    // A row's drafts are tokens of its step.
    let heads = (seqs * (1 + width)).min(tokens).max(seqs);
    Caps {
        rows: tokens.max(seqs).max(lanes * BLOCK_ROWS as usize),
        heads,
        lanes,
        width,
        // A decode rung's rows at the longest position go in one pass; a prefill's
        // in as many as they need.
        partial_rows: if fast {
            (heads * chunks).max(MIN_PARTIAL_ROWS)
        } else {
            0
        },
        keys: if fast {
            0
        } else {
            cfg.max_model_len as usize + lanes.min(1) * BLOCK_ROWS as usize
        },
    }
}

// ---- a step ----

impl<D: MuseDevice> MuseCudaExecutor<D> {
    /// The block holding `pos` for a row: the group's pad block for padding.
    fn block(&self, slot: Option<Slot>, group: usize, pos: u32) -> u32 {
        let Some(slot) = slot else {
            return self.spec.kv_groups[group].num_blocks;
        };
        let b = self.tables[slot as usize][group][(pos / self.cfg.block_size) as usize];
        assert_ne!(
            b, NULL_BLOCK,
            "slot {slot} group {group} position {pos}: unmapped block"
        );
        b
    }

    /// [`MuseCudaExecutor::block`] for a write: mapped by no other slot, and plaintext.
    fn writable(&self, slot: Option<Slot>, group: usize, pos: u32) -> u32 {
        let b = self.block(slot, group, pos);
        if let Some(slot) = slot {
            let at = (pos / self.cfg.block_size) as usize;
            let shared = (self.tables.iter().enumerate())
                .any(|(s, t)| s != slot as usize && t[group][at] == b);
            assert!(
                !shared,
                "slot {slot} group {group} position {pos}: write to a shared block"
            );
            assert!(
                !self.pools.is_encrypted(n32(group), b),
                "slot {slot} group {group} position {pos}: write to an encrypted block"
            );
        }
        b
    }

    /// The attention of `rows` over a group, their positions consecutive query rows.
    fn attention_rows(&self, rows: &[Row], group: usize) -> AttnRows {
        let bs = self.cfg.block_size;
        let fast = self.dev.profile() == QwenProfile::Fast;
        let g = &self.geometry[group];
        let mut a = AttnRows::default();
        for r in rows {
            let (q_start, n) = (n32(a.targets.len()), n32(r.tokens.len()));
            for pos in r.from..r.from + n {
                let block = self.writable(r.slot, group, pos);
                a.targets.push(block * bs + pos % bs);
                if !fast {
                    a.first.push(g.kind.first_visible(pos));
                    match r.slot {
                        Some(s) => a.tables.extend(&self.tables[s as usize][group]),
                        None => {
                            let width = self.spec.max_blocks_per_seq() as usize;
                            a.tables.extend(vec![block; width]);
                        }
                    }
                }
            }
            if fast {
                let page = |j: u32| self.block(r.slot, group, j * bs);
                a.requests
                    .push(g.request(q_start, n, r.from, r.from + n, page));
            }
        }
        a
    }

    fn plan(&self, rows: &[Row]) -> StepPlan {
        let mut p = StepPlan::default();
        for r in rows {
            p.positions.extend(r.from..r.from + n32(r.tokens.len()));
            p.tokens.extend(&r.tokens);
            // The last host token's logits choose a token, and each draft's.
            for i in 0..r.sampling.as_ref().map_or(0, |_| 1 + r.drafts) {
                let past = r.drafts - i;
                let params = r.sampling.as_ref().expect("a row that samples");
                let at = n32(p.head.len()) % HEAD_ROWS;
                let next = r.from + n32(r.tokens.len()) - past;
                p.draws.push(SampleRow::new(params, next, at));
                p.head.push(n32(p.tokens.len()) - 1 - past);
            }
        }
        p.groups = [GLOBAL, SLIDING]
            .map(|g| self.attention_rows(rows, g))
            .into();
        if let Some(d) = &self.draft_dims {
            let bs = self.cfg.block_size;
            for r in rows {
                for pos in r.from..r.from + n32(r.tokens.len()) {
                    let block = self.writable(r.slot, DRAFTER, pos);
                    p.context.push(block * bs + pos % bs);
                }
            }
            p.spread = (0..n32(p.tokens.len()))
                .map(|r| r * n32(d.layers.len()))
                .collect();
            p.draft = self.draft_plan(rows);
        }
        p
    }

    fn pack(&self, rows: &[Row], reserved: Option<&Vec<PassCaps>>) -> Result<(Vec<u32>, Layout)> {
        plan::pack(
            &self.plan(rows),
            &self.geometry,
            reserved.map(Vec::as_slice),
        )
    }

    /// Uploads a step's table, a rung's at the fixed address its graph reads, and clears
    /// the status its launches report to.
    fn send(&mut self, words: &[u32], fixed: bool) -> Result<()> {
        self.table.upload(&self.dev, words, fixed)?;
        // SAFETY: the status word.
        unsafe { self.dev.zero(self.scratch.readback, 4) }
    }

    /// Runs `rows` padded to a rung, where they are a decode step one holds: its layout.
    fn run_rung(&mut self, rows: &[Row]) -> Result<Option<Layout>> {
        let width = rows[0].drafts;
        let uniform = (rows.iter())
            .all(|r| r.drafts == width && n32(r.tokens.len()) == 1 + width && r.sampling.is_some());
        if self.path == DecodePath::Eager || !uniform {
            return Ok(None);
        }
        let Some(g) = pick_rung(&self.rungs, width, rows.len()) else {
            return Ok(None);
        };
        let mut padded = rows.to_vec();
        padded.resize(self.rungs[g].rows as usize, Row::pad(width));
        let rung = &self.rungs[g];
        let reserved = (!rung.shape.is_empty()).then_some(&rung.shape);
        let Ok((words, layout)) = self.pack(&padded, reserved) else {
            return Ok(None);
        };
        if layout != rung.layout {
            return Ok(None);
        }
        self.send(&words, true)?;
        if self.path == DecodePath::Replay {
            let graph = (self.rungs[g].graph.as_ref())
                .ok_or_else(|| refuse("no graph captured for this rung"))?;
            self.dev.replay(graph.as_ref())?;
            self.stats.replay += 1;
        } else {
            self.program(&layout)?;
            self.stats.direct += 1;
        }
        Ok(Some(layout))
    }

    /// Runs `rows` as they are: their layout.
    fn run_eager(&mut self, rows: &[Row]) -> Result<Layout> {
        let (words, layout) = self.pack(rows, None)?;
        self.send(&words, false)?;
        self.program(&layout)?;
        self.stats.eager += 1;
        self.apart += u64::from(layout.groups.iter().any(|g| g.is_apart()));
        Ok(layout)
    }

    /// The step's tokens, a head row each, and its blocks' drafts, lane by lane, once its
    /// status is checked.
    fn readback(&self, l: &Layout) -> Result<(Vec<u32>, Vec<u32>)> {
        let drafts = l.draft.as_ref().map_or(0, |d| d.lanes * d.width);
        let mut out = vec![0u8; (1 + l.heads + drafts) as usize * 4];
        // SAFETY: the read-back holds the status, a word a head row, and a word a draft.
        unsafe { self.dev.download(self.scratch.readback, &mut out)? };
        let mut words = (out.chunks_exact(4)).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        let status = words.next().expect("the status word");
        if status != 0 {
            return Err(refuse(format!("step status {status:#x}")));
        }
        let tokens = words.by_ref().take(l.heads as usize).collect();
        Ok((tokens, words.collect()))
    }

    /// The logits of the step's head rows `wanted`, computed again from the rows the step
    /// left in the scratch: a launch's logits are written over by the next one's.
    fn read_logits(&self, l: &Layout, wanted: std::ops::Range<u32>) -> Result<Vec<Vec<f32>>> {
        let vocab = self.dims.vocab as usize;
        let mut out = Vec::new();
        let mut held = None;
        for row in wanted {
            let first = row - row % HEAD_ROWS;
            if held != Some(first) {
                self.logits(first, (l.heads - first).min(HEAD_ROWS))?;
                held = Some(first);
            }
            let mut bytes = vec![0u8; vocab * 4];
            let at = self.scratch.wide + (row - first) as u64 * vocab as u64 * 4;
            // SAFETY: a logits row of the launch above.
            unsafe { self.dev.download(at, &mut bytes)? };
            out.push(
                (bytes.chunks_exact(4))
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect(),
            );
        }
        Ok(out)
    }

    fn row_of(step: &StepInput, e: &SeqEntry) -> Row {
        let start = e.token_start as usize;
        let drafts = if e.sample { e.num_drafts } else { 0 };
        assert!(drafts == 0 || e.num_tokens == 1, "a drafting row's tokens");
        let mut tokens = step.token_ids[start..start + e.num_tokens as usize].to_vec();
        tokens.resize(tokens.len() + drafts as usize, PAD_TOKEN);
        Row {
            slot: Some(e.slot),
            from: e.context_len,
            tokens,
            drafts,
            sampling: e.sample.then_some(e.sampling),
        }
    }

    fn step(&mut self, step: &StepInput) -> Result<StepOutput> {
        crate::pools::maintain(self, step)?;
        for u in &step.table_updates {
            self.tables[u.slot as usize][u.group as usize][u.index as usize] = u.block;
        }
        let stride = self.spec.max_draft_tokens + 1;
        let mut out = StepOutput {
            tokens: vec![0; step.seqs.len() * stride as usize],
            stride,
            num_tokens: vec![0; step.seqs.len()],
            logits: step.return_logits.then(Vec::new),
        };
        if step.seqs.is_empty() {
            if std::mem::take(&mut self.had_rows) {
                self.idle_scrub()?;
            }
            return Ok(out);
        }
        self.had_rows = true;
        let rows: Vec<Row> = step.seqs.iter().map(|e| Self::row_of(step, e)).collect();
        let layout = match self.run_rung(&rows)? {
            Some(l) => l,
            None => self.run_eager(&rows)?,
        };
        let (tokens, drafts) = self.readback(&layout)?;
        let width = layout.draft.as_ref().map_or(0, |d| d.width);
        if let Some(kept) = self.drafts.as_mut().filter(|_| width > 0) {
            let drafting = rows.iter().filter(|r| r.drafts > 0);
            *kept = (drafting.zip(drafts.chunks(width as usize)))
                .map(|(r, d)| d[..r.drafts as usize].to_vec())
                .collect();
        }
        let (mut head, mut lane) = (0, 0);
        for (i, r) in rows.iter().enumerate() {
            let heads = r.sampling.as_ref().map_or(0, |_| 1 + r.drafts);
            let chosen = &tokens[head as usize..][..heads as usize];
            let drafted = &drafts[(lane * width) as usize..][..r.drafts as usize];
            // The drafts that are the tokens chosen where they stand, then one token more.
            let kept = (chosen.iter().zip(drafted)).take_while(|(t, d)| t == d);
            let produced = heads.min(1 + n32(kept.count()));
            let at = i * stride as usize;
            out.tokens[at..at + produced as usize].copy_from_slice(&chosen[..produced as usize]);
            out.num_tokens[i] = produced;
            if step.return_logits {
                let l = self.read_logits(&layout, head..head + produced)?;
                out.logits.as_mut().expect("asked for").push(l);
            }
            head += heads;
            lane += u32::from(r.drafts > 0);
        }
        Ok(out)
    }

    /// Zeroes every buffer a step leaves its working data in, in place: the program's
    /// scratch and tables, and each pool's blocks past the seam's ids. Nothing a step computes reads their
    /// earlier contents. Run by the first rowless step after a step with rows.
    fn idle_scrub(&mut self) -> Result<()> {
        for (at, bytes) in self.idle_ranges() {
            // SAFETY: ranges of live allocations of this executor.
            unsafe { self.dev.zero(at, bytes)? };
        }
        self.idle_scrubs += 1;
        self.dev.synchronize()
    }

    /// What the idle scrub zeroes.
    fn idle_ranges(&self) -> Vec<(u64, usize)> {
        let mut ranges = self.scratch.ranges();
        ranges.extend(self.table.ranges());
        for p in &self.pools.kv {
            // The blocks past the seam's ids.
            let end = p.num_blocks as usize * p.block_bytes;
            ranges.push((p.data.addr + end as u64, p.data.bytes - end));
        }
        ranges
    }

    /// Zeroes every allocation that can hold request data, whole, and waits for it: what
    /// the idle scrub covers, the KV pools and the host tier, every block and slot left as
    /// a new executor's. Dropping the executor runs it. On a device error the host tier is
    /// still zeroed, and the first error is returned.
    pub fn scrub_all(&mut self) -> Result<()> {
        let mut ranges = self.idle_ranges();
        ranges.extend(self.pools.device_ranges());
        let mut device = Ok(());
        for (at, bytes) in ranges {
            // SAFETY: ranges of live allocations of this executor.
            device = device.and(unsafe { self.dev.zero(at, bytes) });
        }
        // The host tier is zeroed even when the device failed (a failed device runs no
        // copy): nothing else can zero this memory before it is freed.
        let drained = self.dev.synchronize();
        // SAFETY: the queue has drained, or the device failed and runs nothing.
        unsafe { self.pools.scrub_host() };
        device.and(drained)?;
        self.tables
            .iter_mut()
            .flatten()
            .for_each(|g| g.fill(NULL_BLOCK));
        self.pools.forget_device();
        self.had_rows = false;
        Ok(())
    }

    /// Idle scrubs run so far.
    pub fn idle_scrubs(&self) -> u64 {
        self.idle_scrubs
    }
}

impl<D: MuseDevice> Maintained for MuseCudaExecutor<D> {
    type Dev = D;

    fn parts(&mut self) -> (&D, &mut Pools) {
        (&self.dev, &mut self.pools)
    }

    fn save_state(&mut self, slot: Slot, _: u32, _: u32) -> Result<()> {
        Err(refuse(format!(
            "slot {slot}: the model keeps no state to save"
        )))
    }

    fn reset_slot(&mut self, slot: Slot) -> Result<()> {
        for g in &mut self.tables[slot as usize] {
            g.fill(NULL_BLOCK);
        }
        Ok(())
    }
}

/// Best effort: on a failed device the device writes fail too, and device memory is freed
/// as it is; the host tier is zeroed all the same.
impl<D: MuseDevice> Drop for MuseCudaExecutor<D> {
    fn drop(&mut self) {
        let _ = self.scrub_all();
    }
}

impl<D: MuseDevice> Executor for MuseCudaExecutor<D> {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    fn clear(&mut self) -> std::result::Result<bool, ExecutorError> {
        self.scrub_all().map_err(|e| ExecutorError(e.to_string()))?;
        Ok(true)
    }

    fn execute(&mut self, step: &StepInput) -> std::result::Result<StepOutput, ExecutorError> {
        self.steps += 1;
        step.check(&self.spec)?;
        self.step(step).map_err(|e| ExecutorError(e.to_string()))
    }
}

// ---- what the tests read back ----

impl<D: MuseDevice> MuseCudaExecutor<D> {
    fn is_zero(&self, (at, bytes): (u64, usize)) -> bool {
        let mut out = vec![0u8; bytes];
        // SAFETY: a range of a live allocation of this executor.
        unsafe { self.dev.download(at, &mut out) }.expect("download");
        out.iter().all(|&b| b == 0)
    }

    /// Whether a block is all zero bytes and not encrypted.
    pub fn block_is_zero(&self, group: u32, b: u32) -> bool {
        !self.block_is_encrypted(group, b)
            && (self.pools.block_ranges(group, b).into_iter()).all(|r| self.is_zero(r))
    }

    pub fn block_is_encrypted(&self, group: u32, b: u32) -> bool {
        self.pools.is_encrypted(group, b)
    }

    pub fn host_block_is_zero(&self, group: u32, host: u32) -> bool {
        self.pools.host_block_is_zero(group, host)
    }

    pub fn host_block_is_encrypted(&self, group: u32, host: u32) -> bool {
        self.pools.host_is_encrypted(group, host)
    }

    /// Whether every buffer the idle scrub covers reads back zero.
    pub fn scratch_is_zero(&self) -> bool {
        self.idle_ranges().into_iter().all(|r| self.is_zero(r))
    }

    /// Whether `slot` maps nothing; it has no memory of its own.
    pub fn slot_state_is_zero(&self, slot: Slot) -> bool {
        let t = &self.tables[slot as usize];
        t.iter().flatten().all(|&b| b == NULL_BLOCK)
    }
}
