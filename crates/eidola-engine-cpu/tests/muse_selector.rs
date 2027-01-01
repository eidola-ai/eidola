//! How many drafts two ways of choosing the block drafter's path keep, on the released
//! model's own sampled replies (ignored: needs the checkpoint and its drafter, and a file
//! of prompts).
//!
//!     EIDOLA_MUSE_DIR=<dir> EIDOLA_MUSE_DRAFTER_DIR=<dir> EIDOLA_MUSE_PROMPTS=<json> \
//!         cargo test -p eidola-engine-cpu --test muse_selector -- --ignored --nocapture
//!
//! The prompts are `[{"kind", "name", "tokens"}]`; `EIDOLA_MUSE_REPLY` tokens (default 96)
//! are sampled after each at the model's released defaults (temperature 1, top-p 0.95,
//! top-k 64) under seed `EIDOLA_MUSE_SEED` (default 1). Both paths come of one block, the
//! same candidates and scores:
//!
//! - **best**: the best-scored candidate each step, the reference's;
//! - **seeded**: the executor's, each step's scores sampled with the request's own
//!   parameters and the uniform the target uses at that position ([`seeded_path`]).
//!
//! What a request emits is the target's own sample either way, so one reply serves both.
//! For each position of it, as if a step began there, the test prints how many drafts each
//! path keeps; then, a width at a time, the tokens a step a whole reply would have taken.

#[allow(dead_code)]
#[path = "../../eidola-engine-model/tests/muse_upstream/mod.rs"]
mod muse_upstream;

use std::time::Instant;

use eidola_engine::sampling::{self, Logits, SamplingParams};
use eidola_engine_cpu::muse::seeded_path;
use eidola_engine_model::muse::{LogitRows, MuseOptions};

const DRAFTS: usize = 15;

fn kept(path: &[u32], actual: &[u32]) -> usize {
    (path.iter().zip(actual))
        .take_while(|(a, b)| a == b)
        .count()
}

/// Tokens a step, stepping through a reply that keeps `kept[p]` of `width` drafts at `p`.
fn per_step(kept: &[usize], width: usize) -> f64 {
    let (mut at, mut steps) = (0, 0);
    while at < kept.len() {
        at += 1 + kept[at].min(width);
        steps += 1;
    }
    at as f64 / steps as f64
}

fn setting(name: &str, default: usize) -> usize {
    std::env::var(name).map_or(default, |v| v.parse().unwrap())
}

#[test]
#[ignore = "needs the released checkpoint, its drafter and prompts"]
fn drafts_kept_by_each_path() {
    let m = muse_upstream::model(52);
    let d = muse_upstream::drafter(&m);
    let vocab = m.config().vocab_size as u32;
    let file = std::env::var("EIDOLA_MUSE_PROMPTS").expect("set EIDOLA_MUSE_PROMPTS");
    let prompts: serde_json::Value = serde_json::from_slice(&std::fs::read(file).unwrap()).unwrap();
    let (reply, seed) = (
        setting("EIDOLA_MUSE_REPLY", 96),
        setting("EIDOLA_MUSE_SEED", 1) as u64,
    );
    let only = std::env::var("EIDOLA_MUSE_ONLY").ok();
    let params = SamplingParams::new(1.0, 64, 0.95, 0.0, seed).unwrap();
    let opts = MuseOptions {
        logits: LogitRows::Last,
        streams: d.config().target_layers.clone(),
    };
    for prompt in prompts.as_array().unwrap() {
        let (kind, name) = (&prompt["kind"], prompt["name"].as_str().unwrap());
        if only
            .as_ref()
            .is_some_and(|o| !o.split(',').any(|n| n == name))
        {
            continue;
        }
        let mut tokens: Vec<u32> = (prompt["tokens"].as_array().unwrap().iter())
            .map(|t| t.as_u64().unwrap() as u32)
            .collect();
        let start = tokens.len();
        let began = Instant::now();
        let (mut state, mut context) = (m.new_state(), d.new_context());
        let mut out = m.forward(&mut state, &tokens, &opts).unwrap();
        d.extend_context(&mut context, &out.streams).unwrap();
        let mut paths = Vec::new();
        for _ in 0..reply {
            let p = tokens.len() as u64;
            let t = sampling::sample(Logits::new(out.logits.row(0), vocab), &params, p);
            tokens.push(t);
            let block = d.draft(&m, &context, t, DRAFTS, vocab).unwrap();
            paths.push([seeded_path(&block, &params, p + 1), block.drafts]);
            out = m.forward(&mut state, &[t], &opts).unwrap();
            d.extend_context(&mut context, &out.streams).unwrap();
        }
        println!(
            "reply {kind} \"{name}\" seed {seed} in {:.0} s: {:?}",
            began.elapsed().as_secs_f64(),
            &tokens[start..]
        );
        // Only positions whose whole block is inside the reply.
        let scored = reply.saturating_sub(DRAFTS);
        let count = |which: usize| -> Vec<usize> {
            (paths[..scored].iter().enumerate())
                .map(|(i, both)| kept(&both[which], &tokens[start + i + 1..]))
                .collect()
        };
        let (seeded, best) = (count(0), count(1));
        println!("kept {kind} \"{name}\" best {best:?}");
        println!("kept {kind} \"{name}\" seeded {seeded:?}");
        for width in [3, 7, 15] {
            println!(
                "width {width} {kind} \"{name}\": best {:.3} seeded {:.3} tokens a step",
                per_step(&best, width),
                per_step(&seeded, width)
            );
        }
    }
}
