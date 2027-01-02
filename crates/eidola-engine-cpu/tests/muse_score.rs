//! The reference's own probabilities for given token sequences, on the released model
//! (ignored: needs the checkpoint and a file of sequences). Another engine that scores the
//! same tokens can be compared position by position, with no sampling in between.
//!
//!     EIDOLA_MUSE_DIR=<dir> EIDOLA_MUSE_SEQUENCES=<json> EIDOLA_MUSE_SCORES=<json> \
//!         cargo test --release -p eidola-engine-cpu --test muse_score -- --ignored --nocapture
//!
//! Sequences are `[{"name", "tokens", "start", "seed"}]`: `start` is where the sampled reply
//! begins, and `seed` the one it was sampled under, or null. For each reply token the output
//! has its log-probability and rank, the [`TOP`] best logits with their ids, the log of the
//! whole row's sum of exponentials, and the uniform the sampler draws there, if seeded. With
//! the released defaults (temperature 1, top-k 64) that is enough to work out the sampling
//! distribution without this crate's sampler. A name already in the output is not run again.

#[allow(dead_code)]
#[path = "../../eidola-engine-model/tests/muse_upstream/mod.rs"]
mod muse_upstream;

use std::path::PathBuf;
use std::time::Instant;

use eidola_engine::sampling::{Stream, uniform};
use eidola_engine_model::muse::{LogitRows, MuseOptions};
use serde_json::{Map, Value, json};

/// Logits kept a row: more than the default top-k, so a tie at its edge is visible.
const TOP: usize = 80;

fn setting(name: &str) -> PathBuf {
    PathBuf::from(std::env::var(name).unwrap_or_else(|_| panic!("set {name}")))
}

/// One reply position: `row` are the logits that chose `token`.
fn score(row: &[f32], token: u32, drawn: Option<f64>) -> Value {
    let mut ids: Vec<u32> = (0..row.len() as u32).collect();
    let by_rank = |a: &u32, b: &u32| {
        let (x, y) = (row[*a as usize], row[*b as usize]);
        y.total_cmp(&x).then(a.cmp(b))
    };
    let own = row[token as usize];
    let rank = ids
        .iter()
        .filter(|i| by_rank(i, &token) == std::cmp::Ordering::Less)
        .count();
    ids.select_nth_unstable_by(TOP, by_rank);
    ids.truncate(TOP);
    ids.sort_by(by_rank);
    let max = f64::from(row[ids[0] as usize]);
    let log_sum = max
        + row
            .iter()
            .map(|l| (f64::from(*l) - max).exp())
            .sum::<f64>()
            .ln();
    json!({
        "token": token,
        "logprob": f64::from(own) - log_sum,
        "rank": rank + 1,
        "log_sum": log_sum,
        "top_ids": ids,
        "top_logits": ids.iter().map(|i| row[*i as usize]).collect::<Vec<_>>(),
        "uniform": drawn,
    })
}

#[test]
#[ignore = "needs the released checkpoint and a file of sequences"]
fn the_reference_scores_given_tokens() {
    let sequences: Value =
        serde_json::from_slice(&std::fs::read(setting("EIDOLA_MUSE_SEQUENCES")).unwrap()).unwrap();
    let to = setting("EIDOLA_MUSE_SCORES");
    let mut done: Map<String, Value> = match std::fs::read(&to) {
        Ok(bytes) => serde_json::from_slice(&bytes).unwrap(),
        Err(_) => Map::new(),
    };
    let m = muse_upstream::model(52);
    for s in sequences.as_array().unwrap() {
        let name = s["name"].as_str().unwrap();
        if done.contains_key(name) {
            continue;
        }
        let tokens: Vec<u32> = (s["tokens"].as_array().unwrap().iter())
            .map(|t| u32::try_from(t.as_u64().unwrap()).unwrap())
            .collect();
        let start = usize::try_from(s["start"].as_u64().unwrap()).unwrap();
        assert!(0 < start && start < tokens.len(), "{name}: start {start}");
        let began = Instant::now();
        let opts = MuseOptions {
            logits: LogitRows::At((start - 1..tokens.len() - 1).collect()),
            streams: vec![],
        };
        let out = m.forward(&mut m.new_state(), &tokens, &opts).unwrap();
        let rows: Vec<Value> = (start..tokens.len())
            .map(|p| {
                let drawn = s["seed"]
                    .as_u64()
                    .map(|seed| uniform(seed, p as u64, Stream::Sample));
                score(out.logits.row(p - start), tokens[p], drawn)
            })
            .collect();
        println!(
            "{name}: {} positions in {:.0} s",
            rows.len(),
            began.elapsed().as_secs_f64()
        );
        done.insert(
            name.to_owned(),
            json!({"start": start, "seed": s["seed"], "positions": rows}),
        );
        let partial = to.with_extension("partial");
        std::fs::write(&partial, serde_json::to_vec(&done).unwrap()).unwrap();
        std::fs::rename(partial, &to).unwrap();
    }
}
