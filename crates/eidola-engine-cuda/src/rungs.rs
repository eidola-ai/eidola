//! Decode rungs, for every executor: the ladders of row counts a uniform decode step is
//! padded to ([`draft_ladder`]), how such a step runs ([`CudaGraphs`], [`DecodePath`]) and
//! the token its padding rows embed.

pub use eidola_common::engine_deployment::CudaGraphs;
use eidola_engine::spec::{Bucket, DraftSteps};

/// How the executor runs a decode step that fits a rung. Serving uses
/// `Replay` with graphs on and `Eager` with them off; the other choices are
/// for tests and measurement on one executor (its `set_decode_path`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodePath {
    /// The eager path, unpadded (every step, as with graphs off).
    Eager,
    /// The padded launch sequence, launched directly rather than replayed.
    Direct,
    /// The captured graph.
    Replay,
}

/// The token a padding row embeds.
pub const PAD_TOKEN: u32 = 0;

/// The smallest rung holding `rows` rows (ladder ascending), if any.
pub fn rung_for(ladder: &[u32], rows: usize) -> Option<usize> {
    if rows == 0 {
        return None;
    }
    ladder.iter().position(|&r| r as usize >= rows)
}

/// The rungs of decode steps of draft width `width` (0: no drafts): powers of two below
/// the largest bucket's row capacity (`min(max_seqs, max_tokens / (1 + width))`, each row
/// one host token and its drafts), each configured bucket's row capacity, and that largest
/// capacity itself; ascending, without repeats.
///
/// Powers of two bound the padding at under half the rung, and padding is
/// cheap where small rungs sit: a decode step is bound by reading weights,
/// a GEMM's M tile is 128 rows, and padding rows are identical, so together
/// they route to the same `top_k` experts.
pub fn draft_ladder(buckets: &[Bucket], width: u32) -> Vec<u32> {
    let rows = |b: &Bucket| b.max_seqs.min(b.max_tokens / (width + 1));
    let cap = buckets.last().map_or(0, rows);
    let mut rungs: Vec<u32> = (0..32)
        .map(|i| 1u32 << i)
        .take_while(|&r| r < cap)
        .collect();
    rungs.extend(buckets.iter().map(rows).filter(|&r| r > 0));
    rungs.sort_unstable();
    rungs.dedup();
    rungs
}

/// The drafted ladders an executor of `depths` draft depths captures: the
/// widths the serving core gives a whole step, `depths` and 0 (every row
/// without drafts, as a step that ran short of KV is). A narrower uniform
/// width arises only when every row is trimmed alike near the model length,
/// and runs eagerly.
pub fn draft_ladders(buckets: &[Bucket], depths: u32) -> Vec<(u32, Vec<u32>)> {
    let mut widths = vec![0, depths];
    widths.dedup();
    widths
        .into_iter()
        .map(|w| (w, draft_ladder(buckets, w)))
        .collect()
}

/// The ladders of an executor whose draft width steps with the load: each width's own, up
/// to the smallest rung that holds the most sequences that run at it, and the whole one for
/// no drafts, which any step that ran short of KV has.
pub fn stepped_ladders(buckets: &[Bucket], steps: &DraftSteps) -> Vec<(u32, Vec<u32>)> {
    let mut ladders: Vec<(u32, Vec<u32>)> = (steps.widths().filter(|(w, _)| *w > 0))
        .map(|(width, most)| {
            let mut ladder = draft_ladder(buckets, width);
            if let Some(last) = most.and_then(|m| rung_for(&ladder, m as usize)) {
                ladder.truncate(last + 1);
            }
            (width, ladder)
        })
        .collect();
    ladders.push((0, draft_ladder(buckets, 0)));
    ladders
}

/// Steps by how they ran.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DecodeStats {
    /// Steps launched eagerly (prefill, mixed, or any step with graphs off).
    pub eager: u64,
    /// Decode steps run as the padded launch sequence without its graph.
    pub direct: u64,
    /// Decode steps that replayed a captured graph.
    pub replay: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bucket(max_seqs: u32, max_tokens: u32) -> Bucket {
        Bucket {
            max_seqs,
            max_tokens,
        }
    }

    #[test]
    fn the_ladder_is_powers_of_two_and_the_buckets() {
        assert_eq!(
            draft_ladder(&[bucket(64, 8192)], 0),
            vec![1, 2, 4, 8, 16, 32, 64]
        );
        assert_eq!(
            draft_ladder(&[bucket(48, 8192)], 0),
            vec![1, 2, 4, 8, 16, 32, 48]
        );
        // Rows are bounded by tokens too: one host token per decode row.
        assert_eq!(draft_ladder(&[bucket(64, 12)], 0), vec![1, 2, 4, 8, 12]);
        assert_eq!(
            draft_ladder(&[bucket(1, 16), bucket(6, 256), bucket(8, 256)], 0),
            vec![1, 2, 4, 6, 8]
        );
        assert_eq!(draft_ladder(&[bucket(1, 1)], 0), vec![1]);
        assert_eq!(draft_ladder(&[], 0), Vec::<u32>::new());
    }

    /// A rung for every number of rows that runs at a width, and none past it.
    #[test]
    fn stepped_ladders_reach_as_many_rows_as_run_at_each_width() {
        let steps = DraftSteps::parse("7:6-9,3:48-64,0").unwrap();
        let of = |seats| stepped_ladders(&[bucket(8, 2048), bucket(seats, 2048)], &steps);
        assert_eq!(
            of(256),
            vec![
                (7, vec![1, 2, 4, 8, 16]),
                (3, vec![1, 2, 4, 8, 16, 32, 64]),
                (0, vec![1, 2, 4, 8, 16, 32, 64, 128, 256]),
            ]
        );
        // Fewer seats than a width's most: its whole ladder.
        assert_eq!(of(48)[1], (3, vec![1, 2, 4, 8, 16, 32, 48]));
        // The narrowest width may draft; no drafts has its ladder still.
        let drafts = DraftSteps::parse("3:4-8,1").unwrap();
        let widths: Vec<_> = (stepped_ladders(&[bucket(16, 256)], &drafts).into_iter())
            .map(|(w, l)| (w, *l.last().unwrap()))
            .collect();
        assert_eq!(widths, [(3, 8), (1, 16), (0, 16)]);
    }

    /// Every row count up to the capacity has a rung: the smallest that
    /// fits, padded by under half past the first rungs.
    #[test]
    fn every_row_count_gets_the_smallest_rung() {
        for cap in 1..=600u32 {
            let ladder = draft_ladder(&[bucket(cap, 4096)], 0);
            assert!(ladder.windows(2).all(|w| w[0] < w[1]), "{ladder:?}");
            assert_eq!(*ladder.last().unwrap(), cap);
            for rows in 1..=cap as usize {
                let rung = ladder[rung_for(&ladder, rows).unwrap()] as usize;
                assert!(rung >= rows, "cap {cap}: {rows} rows in rung {rung}");
                // The smallest rung that fits.
                assert!(
                    ladder
                        .iter()
                        .all(|&r| r as usize >= rung || (r as usize) < rows)
                );
                // Padding stays under half the rung past the first rungs.
                if rung.is_power_of_two() && rung > 1 {
                    assert!(rows > rung / 2, "cap {cap}: {rows} rows in rung {rung}");
                }
            }
            assert_eq!(rung_for(&ladder, cap as usize + 1), None);
            assert_eq!(rung_for(&ladder, 0), None);
        }
    }

    /// Rows of a drafted rung cost `1 + D` tokens each; the rungs are the
    /// decode ladder's over that row capacity, and the smallest rung holding
    /// a step pads it by under half.
    #[test]
    fn the_drafted_ladder_covers_every_row_count() {
        assert_eq!(
            draft_ladder(&[bucket(64, 8192)], 3),
            vec![1, 2, 4, 8, 16, 32, 64]
        );
        assert_eq!(
            draft_ladder(&[bucket(64, 8192)], 2),
            vec![1, 2, 4, 8, 16, 32, 64]
        );
        // Tokens bound the rows: 100 tokens hold 25 rows of 1 + 3.
        assert_eq!(
            draft_ladder(&[bucket(64, 100)], 3),
            vec![1, 2, 4, 8, 16, 25]
        );
        assert_eq!(draft_ladder(&[bucket(64, 3)], 3), Vec::<u32>::new());
        for depths in 1..=3u32 {
            for cap in 1..=300u32 {
                let ladder = draft_ladder(&[bucket(cap, 8192)], depths);
                assert!(ladder.windows(2).all(|w| w[0] < w[1]));
                let rows_cap = cap.min(8192 / (depths + 1));
                assert_eq!(*ladder.last().unwrap(), rows_cap);
                for rows in 1..=rows_cap {
                    let rung = *ladder.iter().find(|&&r| r >= rows).unwrap();
                    if rung.is_power_of_two() && rung > 1 {
                        assert!(
                            rows > rung / 2,
                            "D {depths} cap {cap}: {rows} rows in rung {rung}"
                        );
                    }
                }
            }
        }
        // The widths the serving core gives a whole step.
        let widths = |depths| -> Vec<u32> {
            draft_ladders(&[bucket(64, 8192)], depths)
                .into_iter()
                .map(|(w, _)| w)
                .collect()
        };
        assert_eq!(widths(3), vec![0, 3]);
        assert_eq!(widths(1), vec![0, 1]);
    }
}
