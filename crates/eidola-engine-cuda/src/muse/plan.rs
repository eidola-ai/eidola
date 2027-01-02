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
    tile_for_max,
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
    /// The fewest requests with a launch of their own ([`Self::launches`]); none for one
    /// launch over every request.
    pub short_launch: Option<u32>,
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

    /// How a step's `requests`, in order, divide into launches: one of them all, or the
    /// leading ones whose rows fit a smaller query tile than the longest request's, where
    /// there are at least [`Self::short_launch`] of them, and then the rest.
    ///
    /// A launch has one query tile, and a request fills whole ones: beside a prefill chunk
    /// each decoding row, which a step lists first, takes a block that computes eight. Only
    /// speed depends on the division ([`crate::fa2::plan`]), and the division only on how
    /// many rows each request has.
    fn launches<'a>(&self, requests: &'a [AttnRequest]) -> Vec<&'a [AttnRequest]> {
        let tile = |r: &AttnRequest| {
            let packed = u64::from(r.qo_len) * u64::from(self.group_size);
            tile_for_max(packed, MAX_TILE)
        };
        let widest = requests.iter().map(tile).max().unwrap_or(0);
        let short = requests.iter().take_while(|r| tile(r) < widest).count();
        match self.short_launch {
            Some(fewest) if short > 0 && short >= fewest as usize => {
                let (short, rest) = requests.split_at(short);
                vec![short, rest]
            }
            _ => vec![requests],
        }
    }

    /// The passes of a step's `requests`, each with exactly what it needs.
    fn passes(&self, requests: &[AttnRequest]) -> Result<Vec<(PaddedPass, PassCaps)>> {
        let mut all = Vec::new();
        for launch in self.launches(requests) {
            // A plan's rows count from its own first one.
            let first = launch.first().map_or(0, |r| r.q_start);
            let own: Vec<AttnRequest> = (launch.iter().cloned())
                .map(|r| AttnRequest {
                    q_start: r.q_start - first,
                    ..r
                })
                .collect();
            let plan = self.plan(&own)?;
            for (i, pass) in own_passes(&plan)?.iter().enumerate() {
                let mut p = plan.padded_pass(i, &pass.caps)?;
                p.out_row += first;
                p.q_indptr.iter_mut().for_each(|q| *q += first);
                if !pass.caps.shape.split {
                    // An anchored pass writes the output's rows, not partial ones.
                    p.o_indptr.iter_mut().for_each(|q| *q += first);
                }
                all.push((p, pass.caps));
            }
        }
        Ok(all)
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

impl AttnAt {
    /// Whether the rows divide into launches of two query tiles.
    pub fn is_apart(&self) -> bool {
        let tile = |f: &Fa2At| f.caps.shape.tile;
        (self.fa2.windows(2)).any(|f| tile(&f[0]) != tile(&f[1]))
    }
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
        let passes = match reserved {
            Some(caps) => vec![(g.plan(&a.requests)?.padded(caps)?, *caps)],
            None => g.passes(&a.requests)?,
        };
        for (pass, caps) in passes {
            at.fa2.push(self.pass(pass, caps)?);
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    const WINDOW: u32 = 2048;
    const PAGE: u32 = 16;
    const GROUP: u32 = 16;

    fn n32(x: usize) -> u32 {
        u32::try_from(x).expect("a small count")
    }

    /// The model's sliding layers in one reduction and split, and its global ones.
    fn kinds() -> [(AttentionKind, Option<u32>); 3] {
        let sliding = AttentionKind::Sliding { window: WINDOW };
        [
            (sliding, None),
            (sliding, Some(512)),
            (AttentionKind::Full, None),
        ]
    }

    fn geometry((kind, window_split): (AttentionKind, Option<u32>)) -> AttnGeometry {
        AttnGeometry {
            kind,
            kv_heads: 2,
            group_size: GROUP,
            page_size: PAGE,
            window_split,
            partial_rows: 4096,
            short_launch: None,
        }
    }

    /// The largest step a node is sized for, 128 sequences of a million positions that
    /// fill 2,048 rows, has tables within what the shared sizing counts for them: the
    /// fixed one's and the eager one's, each grown to a power of two beside the one it
    /// replaces.
    #[test]
    fn the_largest_steps_tables_are_within_the_sizings_bound() {
        use eidola_common::engine_deployment::SHARED_WINDOWS_TABLE_BYTES;
        let (seats, rows, len) = (128, 16, 1 << 20);
        let mut t = Table::default();
        for (kind, pages) in [
            (AttentionKind::Full, len / 128),
            (AttentionKind::Sliding { window: WINDOW }, len / 128),
            // The drafter's, whose rows see what the sliding layers' do.
            (AttentionKind::Sliding { window: WINDOW }, len / 128),
        ] {
            let g = AttnGeometry {
                page_size: 128,
                partial_rows: u32::MAX,
                ..geometry((kind, None))
            };
            let requests = (0..seats)
                .map(|i| g.request(i * rows, rows, len - rows, len, |p| 1 + i * pages + p))
                .collect();
            let a = AttnRows {
                requests,
                ..AttnRows::default()
            };
            let _ = t.attention(&a, &g, None).expect("a table");
        }
        let words = t.0.len();
        assert!(words > (seats * len / 128) as usize, "every page is listed");
        let grown = 4 * words.next_power_of_two() as u64;
        assert!(3 * grown < SHARED_WINDOWS_TABLE_BYTES, "{words} words");
    }

    /// Requests of `(rows, first position)` each, every one with pages of its own.
    fn requests(g: &AttnGeometry, of: &[(u32, u32)]) -> Vec<AttnRequest> {
        let mut q = 0;
        (0..)
            .zip(of)
            .map(|(i, &(rows, from))| {
                let r = g.request(q, rows, from, from + rows, |p| 1 + i * 1000 + p);
                q += rows;
                r
            })
            .collect()
    }

    /// What the kernels compute of every query row, read from the table as they read it:
    /// the keys of each of its chunks, as the pages they are in and where they start and
    /// end, and how many query heads each is computed for. And each pass's tile.
    type Rows = BTreeMap<u32, Vec<(Vec<u32>, u32, u32)>>;
    fn rows(g: &AttnGeometry, requests: &[AttnRequest]) -> (Rows, Vec<u32>) {
        let mut t = Table::default();
        let a = AttnRows {
            requests: requests.to_vec(),
            ..AttnRows::default()
        };
        let at = t.attention(&a, g, None).expect("a table");
        let of = |a: Arr| &t.0[a.at..a.at + a.len];
        let mut all = Rows::new();
        for f in &at.fa2 {
            let s = &f.caps.shape;
            let (q, pages) = (of(f.q_indptr), of(f.indptr));
            let (o, merge) = (of(f.o_indptr), of(f.merge_indptr));
            let work: Vec<_> = (0..of(f.counts)[0] as usize)
                .map(|i| {
                    [f.request_indices, f.qo_tile_indices, f.kv_tile_indices].map(|a| of(a)[i])
                })
                .collect();
            for r in 0..s.num_requests as usize {
                let (rows, mine) = (q[r]..q[r + 1], &of(f.indices)[pages[r] as usize..]);
                let mine = &mine[..(pages[r + 1] - pages[r]) as usize];
                let keys = (n32(mine.len()) - 1) * PAGE + of(f.last_page_len)[r];
                let chunks = match s.split {
                    true => keys.div_ceil(s.split_keys),
                    false => 1,
                };
                for (i, row) in rows.clone().enumerate() {
                    let i = n32(i);
                    // Its own position is the last key it sees.
                    let end = keys - (rows.end - rows.start) + i + 1;
                    let mut seen = Vec::new();
                    for c in 0..chunks {
                        let heads = (0..GROUP)
                            .filter(|h| {
                                let tile = (i * GROUP + h) / s.tile;
                                let one = [n32(r), tile, c];
                                work.iter().filter(|w| **w == one).count() == 1
                            })
                            .count();
                        assert_eq!(n32(heads), GROUP, "row {row}, chunk {c}");
                        let (from, to) = match s.split {
                            true => (c * s.split_keys, ((c + 1) * s.split_keys).min(end)),
                            false => (0, end),
                        };
                        let held = &mine[(from / PAGE) as usize..to.div_ceil(PAGE) as usize];
                        seen.push((held.to_vec(), from, to));
                    }
                    if s.split {
                        // Its partial rows are its own, and the merge reads them into it.
                        let first = o[r] + i * chunks;
                        let merged = (row - f.out_row) as usize;
                        assert_eq!(merge[merged..merged + 2], [first, first + chunks]);
                    } else {
                        assert_eq!(o[r] + i, row, "the output's row");
                    }
                    assert!(all.insert(row, seen).is_none(), "row {row} twice");
                }
            }
        }
        (all, at.fa2.iter().map(|f| f.caps.shape.tile).collect())
    }

    /// Every row reads the same keys in the same chunks and writes the same row whether
    /// its step's decoding rows have a launch of their own or not.
    #[test]
    fn launches_apart_compute_the_same_rows() {
        let singles = |n: u32| (0..n).map(|i| (1, 37 * i + 5)).collect::<Vec<_>>();
        let drafted = |n: u32, rows| (0..n).map(|i| (rows, 61 * i)).collect::<Vec<_>>();
        let long = [
            (1, 2046),
            (1, 2047),
            (1, 2048),
            (1, 6000),
            (1, 1023),
            (1, 1024),
        ];
        for kind in kinds() {
            let mut g = geometry(kind);
            for (short, tile) in [
                (singles(40), 16),
                (long.to_vec(), 16),
                (drafted(20, 4), 64),
                ([singles(5), drafted(7, 4)].concat(), 64),
            ] {
                for rest in [
                    vec![(512, 0)],
                    vec![(700, 1500)],
                    // After a hit, past a split and past the window.
                    vec![(300, 896), (5, 5000), (200, 4096)],
                    // A decoding row behind a prefill chunk stays beside it.
                    vec![(64, 64), (1, 3000), (9, 1020)],
                ] {
                    let all = requests(&g, &[short.clone(), rest].concat());
                    g.short_launch = None;
                    let (one, tiles) = rows(&g, &all);
                    assert!(tiles.iter().all(|&t| t == 128), "{tiles:?}");
                    for fewest in [1, n32(short.len())] {
                        g.short_launch = Some(fewest);
                        let (two, tiles) = rows(&g, &all);
                        assert_eq!(one, two, "{kind:?}");
                        assert_eq!(tiles[0], tile);
                        assert_eq!(tiles.last(), Some(&128));
                        assert!(tiles.is_sorted(), "{tiles:?}");
                    }
                    // One fewer than asks for a launch.
                    g.short_launch = Some(n32(short.len()) + 1);
                    let (_, tiles) = rows(&g, &all);
                    assert!(tiles.iter().all(|&t| t == 128), "{tiles:?}");
                }
            }
        }
    }

    /// A step whose requests all fit one tile has one launch, and so has one that begins
    /// with its longest.
    #[test]
    fn like_rows_share_a_launch() {
        let mut g = geometry(kinds()[0]);
        g.short_launch = Some(1);
        for of in [
            vec![(1, 9); 50],
            vec![(4, 9); 50],
            vec![(8, 9); 50],
            vec![(512, 0), (1, 9), (1, 9)],
            vec![],
        ] {
            let all = requests(&g, &of);
            assert_eq!(g.launches(&all), [&all[..]], "{of:?}");
        }
    }
}
