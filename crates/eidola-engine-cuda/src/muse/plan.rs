//! A step as data: every per-step value its launches read, in one table of 32-bit words
//! that one host-to-device copy fills ([`pack`]), and where each array lies ([`Layout`]).
//!
//! A step's layout follows from its counts. A uniform decode step padded to a rung has the
//! rung's counts, so it packs to the rung's layout, whose addresses the rung's graph
//! holds; the executor compares the two and runs any step that differs by itself. Only an
//! attention pass has lists that grow with a sequence: a rung reserves their longest
//! ([`AttnGeometry::reserve`]), and each pass is padded to its reservation.
//!
//! Nothing here touches a device.

use eidola_engine::spec::AttentionKind;

use crate::fa2::d128::{BLOCK_ROWS, MAX_TILE, SPLIT_KEYS};
use crate::fa2::d256::own_passes;
use crate::fa2::plan::{
    AttnRequest, HostPlan, MASKED_PAGE, PERSISTENT_CTAS, PaddedPass, PassCaps, Reduction,
};
use crate::muse::abi::PathSeq;
use crate::sampler::SampleRow;
use crate::{CudaError, Result, narrow};

/// How a group's layers attend: their window, heads and pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttnGeometry {
    pub kind: AttentionKind,
    pub kv_heads: u32,
    /// Query heads a KV head.
    pub group_size: u32,
    pub page_size: u32,
    /// Keys a window's split cuts at; none for one reduction over the whole window.
    pub window_split: Option<u32>,
    /// Partial rows the scratch holds.
    pub partial_rows: u32,
}

impl AttnGeometry {
    fn reduction(&self) -> Reduction {
        match (self.kind, self.window_split) {
            (AttentionKind::Sliding { window }, Some(keys)) => {
                Reduction::WindowSplit { window, keys }
            }
            _ => Reduction::target(self.kind),
        }
    }

    /// Keys a split pass's chunks hold.
    fn split_keys(&self) -> u32 {
        match self.reduction() {
            Reduction::WindowSplit { keys, .. } => keys,
            _ => SPLIT_KEYS,
        }
    }

    /// Keys a query sees besides its own (`-1`: every one before it).
    pub fn window_left(&self) -> i32 {
        match self.kind {
            AttentionKind::Full => -1,
            AttentionKind::Sliding { window } => {
                i32::try_from(window).expect("a window below 2^31") - 1
            }
        }
    }

    /// The request of `rows` query rows from `q_start`, the first at position `from`, over
    /// the keys before `end`, whose page `j` is `page(j)`. Pages wholly before the first
    /// row's window are never asked for.
    pub fn request(
        &self,
        q_start: u32,
        rows: u32,
        from: u32,
        end: u32,
        mut page: impl FnMut(u32) -> u32,
    ) -> AttnRequest {
        let first = self.kind.first_visible(from);
        let kv_start = self.reduction().kv_start(first, self.page_size);
        let seen = first / self.page_size;
        AttnRequest {
            q_start,
            qo_len: rows,
            pages: (kv_start / self.page_size..end.div_ceil(self.page_size))
                .map(|j| if j < seen { MASKED_PAGE } else { page(j) })
                .collect(),
            kv_start,
            kv_len: end - kv_start,
        }
    }

    fn plan(&self, requests: &[AttnRequest]) -> Result<HostPlan> {
        HostPlan::new(
            requests,
            self.group_size,
            self.page_size,
            self.reduction(),
            self.partial_rows,
            MAX_TILE,
            self.split_keys(),
        )
    }

    /// What a rung of `lanes` draft blocks reserves, each row a request whose keys run to
    /// its block's end, at most 16 positions past `max_len`.
    pub fn reserve_blocks(&self, lanes: u32, max_len: u32) -> Result<PassCaps> {
        let AttentionKind::Sliding { window } = self.kind else {
            return Err(CudaError::new("a draft block attends over a window"));
        };
        let (end, red) = (max_len + BLOCK_ROWS, self.reduction());
        let blocks = end.div_ceil(self.page_size);
        PassCaps::new(
            red,
            lanes * BLOCK_ROWS,
            1,
            self.group_size,
            self.page_size,
            red.max_pages(Some(window), BLOCK_ROWS, self.page_size, blocks),
            end,
            MAX_TILE,
            self.split_keys(),
        )
    }

    /// What a rung of `rows` requests of `queries` queries each reserves, for sequences up
    /// to `max_len` positions.
    pub fn reserve(&self, rows: u32, queries: u32, max_len: u32) -> Result<PassCaps> {
        let window = match self.kind {
            AttentionKind::Full => None,
            AttentionKind::Sliding { window } => Some(window),
        };
        let blocks = max_len.div_ceil(self.page_size);
        let mut caps = PassCaps::new(
            self.reduction(),
            rows,
            queries,
            self.group_size,
            self.page_size,
            self.reduction()
                .max_pages(window, queries, self.page_size, blocks),
            max_len,
            MAX_TILE,
            self.split_keys(),
        )?;
        if caps.shape.split {
            // Four blocks an SM over the group's KV heads.
            let grid = (4 * PERSISTENT_CTAS).div_ceil(self.kv_heads);
            caps.shape.grid = caps.work_items.min(grid);
        }
        Ok(caps)
    }
}

/// The attention of a step's rows over one group: where each row's keys go, and what it
/// reads, as the exact kernel takes it or as FA2 does.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AttnRows {
    /// Each row's entry of the pool (block · block size + offset).
    pub targets: Vec<u32>,
    /// Exact: each row's first visible position, and its block table.
    pub first: Vec<u32>,
    pub tables: Vec<u32>,
    /// Fast: the requests covering the rows in order.
    pub requests: Vec<AttnRequest>,
}

/// The draft blocks of a step, a lane each: 16 rows from the drafting row's position.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DraftPlan {
    /// Drafts computed a lane: the most any of them asks for.
    pub width: u32,
    /// Each block row's token and position.
    pub tokens: Vec<u32>,
    pub positions: Vec<u32>,
    pub rows: AttnRows,
    /// Exact: the last position each row sees, its block's.
    pub last: Vec<u32>,
    /// Each lane's anchor, and how its path is chosen.
    pub anchors: Vec<u32>,
    pub paths: Vec<PathSeq>,
    /// The block rows that propose a draft, lane by lane.
    pub picks: Vec<u32>,
    /// The drafts the step takes, and the target rows they become.
    pub from: Vec<u32>,
    pub onto: Vec<u32>,
}

/// A step's values.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StepPlan {
    /// Each row's token and position.
    pub tokens: Vec<u32>,
    pub positions: Vec<u32>,
    /// A target group's attention each.
    pub groups: Vec<AttnRows>,
    /// The rows whose logits choose a token, and how each is chosen from.
    pub head: Vec<u32>,
    pub draws: Vec<SampleRow>,
    /// With a drafter: each row's entry of its group's pool, and its row among the
    /// streams its context is made from.
    pub context: Vec<u32>,
    pub spread: Vec<u32>,
    pub draft: Option<DraftPlan>,
}

// ---- the table ----

/// An array of the table: its first word and its length.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Arr {
    pub at: usize,
    pub len: usize,
}

/// An FA2 pass's arrays, its reservation, and the first query row its merge writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fa2At {
    pub caps: PassCaps,
    pub out_row: u32,
    pub q_indptr: Arr,
    pub indptr: Arr,
    pub last_page_len: Arr,
    pub o_indptr: Arr,
    pub merge_indptr: Arr,
    pub request_indices: Arr,
    pub qo_tile_indices: Arr,
    pub kv_tile_indices: Arr,
    pub indices: Arr,
    /// The work-item count, then the keys a chunk.
    pub counts: Arr,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AttnAt {
    pub targets: Arr,
    pub first: Arr,
    pub tables: Arr,
    pub fa2: Vec<Fa2At>,
}

/// A step's draft blocks ([`DraftPlan`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DraftAt {
    pub lanes: u32,
    pub width: u32,
    pub tokens: Arr,
    pub positions: Arr,
    pub rows: AttnAt,
    pub last: Arr,
    pub anchors: Arr,
    pub paths: Arr,
    pub picks: Arr,
    pub from: Arr,
    pub onto: Arr,
}

/// Where a step's arrays lie.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Layout {
    pub rows: u32,
    pub tokens: Arr,
    pub positions: Arr,
    pub groups: Vec<AttnAt>,
    pub heads: u32,
    pub head: Arr,
    pub draws: Arr,
    /// `0, 1, 2, …`, zeros and ones, as long as the step's longest row copy: the copies'
    /// rows in order, their source buffer and their destination buffer.
    pub iota: Arr,
    pub zeros: Arr,
    pub ones: Arr,
    pub context: Arr,
    pub spread: Arr,
    pub draft: Option<DraftAt>,
}

/// Words of a [`SampleRow`].
const SAMPLE_WORDS: usize = 8;

#[derive(Default)]
struct Table(Vec<u32>);

impl Table {
    /// `v` at an even word, and zeros up to `len`.
    fn padded(&mut self, v: &[u32], len: usize, what: &str) -> Result<Arr> {
        if v.len() > len {
            return Err(CudaError::new(format!(
                "step table: {} words of {what}, past {len}",
                v.len()
            )));
        }
        let at = self.0.len().next_multiple_of(2);
        self.0.resize(at, 0);
        self.0.extend_from_slice(v);
        self.0.resize(at + len, 0);
        Ok(Arr { at, len })
    }

    fn put(&mut self, v: &[u32]) -> Arr {
        self.padded(v, v.len(), "").expect("as long as it is")
    }

    fn attention(
        &mut self,
        a: &AttnRows,
        g: &AttnGeometry,
        reserved: Option<&PassCaps>,
    ) -> Result<AttnAt> {
        let mut at = AttnAt {
            targets: self.put(&a.targets),
            first: self.put(&a.first),
            tables: self.put(&a.tables),
            fa2: Vec::new(),
        };
        if a.requests.is_empty() {
            return Ok(at);
        }
        let plan = g.plan(&a.requests)?;
        match reserved {
            Some(caps) => at.fa2.push(self.pass(plan.padded(caps)?, *caps)?),
            None => {
                for (i, pass) in own_passes(&plan)?.iter().enumerate() {
                    let p = plan.padded_pass(i, &pass.caps)?;
                    at.fa2.push(self.pass(p, pass.caps)?);
                }
            }
        }
        Ok(at)
    }

    fn pass(&mut self, p: PaddedPass, caps: PassCaps) -> Result<Fa2At> {
        let (work, pages) = (caps.work_items as usize, caps.pages as usize);
        Ok(Fa2At {
            caps,
            out_row: p.out_row,
            q_indptr: self.put(&p.q_indptr),
            indptr: self.put(&p.indptr),
            last_page_len: self.put(&p.last_page_len),
            o_indptr: self.put(&p.o_indptr),
            merge_indptr: self.put(&p.merge_indptr),
            request_indices: self.padded(&p.request_indices, work, "work items")?,
            qo_tile_indices: self.padded(&p.qo_tile_indices, work, "work items")?,
            kv_tile_indices: self.padded(&p.kv_tile_indices, work, "work items")?,
            indices: self.padded(&p.indices, pages, "pages")?,
            counts: self.put(&[p.work_items, caps.shape.split_keys]),
        })
    }
}

/// The low word, then the high one.
fn halves(x: u64) -> [u32; 2] {
    let b = x.to_le_bytes();
    [0, 4].map(|i| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]))
}

fn path_words(paths: &[PathSeq]) -> Vec<u32> {
    let of = |p: &PathSeq| {
        let ([s0, s1], [f0, f1]) = (halves(p.seed), halves(p.first));
        let [t, top_p, min_p] = [p.temperature, p.top_p, p.min_p].map(f32::to_bits);
        [s0, s1, f0, f1, t, p.top_k, top_p, min_p]
    };
    paths.iter().flat_map(of).collect()
}

fn sample_words(rows: &[SampleRow]) -> Vec<u32> {
    let mut w = Vec::with_capacity(rows.len() * SAMPLE_WORDS);
    for r in rows {
        let [lo, hi] = halves(r.seed);
        w.extend([
            r.temperature.to_bits(),
            r.top_k,
            r.top_p.to_bits(),
            r.min_p.to_bits(),
            lo,
            hi,
            r.position,
            r.logit_row,
        ]);
    }
    w
}

/// `p`'s table and its layout: an attention pass a group, and one of the draft blocks over
/// the drafter's, the group after the target's, at a rung's `reserved` shapes, or
/// without one as many as its rows need.
pub fn pack(
    p: &StepPlan,
    geometry: &[AttnGeometry],
    reserved: Option<&[PassCaps]>,
) -> Result<(Vec<u32>, Layout)> {
    let mut t = Table::default();
    let mut l = Layout {
        rows: narrow(p.tokens.len(), "rows")?,
        heads: narrow(p.head.len(), "logit rows")?,
        tokens: t.put(&p.tokens),
        positions: t.put(&p.positions),
        head: t.put(&p.head),
        draws: t.put(&sample_words(&p.draws)),
        ..Layout::default()
    };
    let picks = p.draft.as_ref().map_or(0, |d| d.picks.len());
    let longest = l.rows.max(l.heads).max(narrow(picks, "drafts")?);
    l.iota = t.put(&(0..longest).collect::<Vec<_>>());
    l.zeros = t.put(&vec![0; longest as usize]);
    l.ones = t.put(&vec![1; longest as usize]);
    for (i, (a, g)) in p.groups.iter().zip(geometry).enumerate() {
        l.groups.push(t.attention(a, g, reserved.map(|r| &r[i]))?);
    }
    l.context = t.put(&p.context);
    l.spread = t.put(&p.spread);
    if let Some(d) = &p.draft {
        let i = p.groups.len();
        l.draft = Some(DraftAt {
            lanes: narrow(d.anchors.len(), "draft blocks")?,
            width: d.width,
            tokens: t.put(&d.tokens),
            positions: t.put(&d.positions),
            rows: t.attention(&d.rows, &geometry[i], reserved.map(|r| &r[i]))?,
            last: t.put(&d.last),
            anchors: t.put(&d.anchors),
            paths: t.put(&path_words(&d.paths)),
            picks: t.put(&d.picks),
            from: t.put(&d.from),
            onto: t.put(&d.onto),
        });
    }
    Ok((t.0, l))
}
