//! The reference drafter's blocks at given places of given texts, on the released model
//! and its drafter (ignored: needs both), for a comparison with another engine's.
//!
//!     EIDOLA_MUSE_DIR=<dir> EIDOLA_MUSE_DRAFTER_DIR=<dir> EIDOLA_MUSE_BLOCKS=<json> \
//!     EIDOLA_MUSE_BLOCKS_OUT=<out.safetensors> \
//!         cargo test --release -p eidola-engine-cpu --test muse_blocks -- --ignored --nocapture
//!
//! Texts are `[{"name", "tokens", "anchors"}]`. For each anchor `p` of a text, the block
//! drafted after `tokens[..= p]`: `{name}.ids` (`[anchors, drafts, 16]`, best first),
//! `{name}.logits` (the same shape), `{name}.scores` (`[anchors, drafts, 16, 16]`, by the
//! candidate before; in a block's first row the anchor is every one of them),
//! `{name}.normed` (`[anchors, drafts, hidden]`) and `{name}.drafts`.

#[allow(dead_code)]
#[path = "../../eidola-engine-model/tests/muse_upstream/mod.rs"]
mod muse_upstream;

use std::collections::BTreeMap;
use std::io::Write;
use std::time::Instant;

use eidola_engine_model::muse::{LogitRows, MuseOptions};
use serde_json::{Value, json};

const DRAFTS: usize = 15;

fn setting(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| panic!("set {name}"))
}

/// Tensors as they come, and their header.
#[derive(Default)]
struct Out {
    data: Vec<u8>,
    header: BTreeMap<String, Value>,
}

impl Out {
    fn keep(&mut self, name: String, dtype: &str, shape: &[usize], bytes: Vec<u8>) {
        assert_eq!(bytes.len(), shape.iter().product::<usize>() * 4, "{name}");
        let at = self.data.len();
        self.data.extend(bytes);
        let entry = json!({"dtype": dtype, "shape": shape, "data_offsets": [at, self.data.len()]});
        assert!(self.header.insert(name, entry).is_none());
    }

    fn write(&self, to: &str) {
        let mut header = serde_json::to_vec(&self.header).unwrap();
        header.resize(header.len().next_multiple_of(8), b' ');
        let mut f = std::fs::File::create(to).unwrap();
        f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&header).unwrap();
        f.write_all(&self.data).unwrap();
    }
}

fn numbers(v: &Value) -> Vec<u32> {
    (v.as_array().unwrap().iter())
        .map(|t| u32::try_from(t.as_u64().unwrap()).unwrap())
        .collect()
}

#[test]
#[ignore = "needs the released checkpoint, its drafter and texts"]
fn the_references_blocks() {
    let texts: Value =
        serde_json::from_slice(&std::fs::read(setting("EIDOLA_MUSE_BLOCKS")).unwrap()).unwrap();
    let to = setting("EIDOLA_MUSE_BLOCKS_OUT");
    let m = muse_upstream::model(52);
    let d = muse_upstream::drafter(&m);
    let (vocab, k) = (m.config().vocab_size as u32, d.config().top_k);
    let (width, hidden) = (d.config().attention.kv_width(), d.config().hidden_size);
    let opts = MuseOptions {
        logits: LogitRows::Last,
        streams: d.config().target_layers.clone(),
    };
    let mut out = Out::default();
    for text in texts.as_array().unwrap() {
        let name = text["name"].as_str().unwrap();
        let (tokens, anchors) = (numbers(&text["tokens"]), numbers(&text["anchors"]));
        let began = Instant::now();
        let run = m.forward(&mut m.new_state(), &tokens, &opts).unwrap();
        let mut context = d.new_context();
        d.extend_context(&mut context, &run.streams).unwrap();
        // A block sees the context before its anchor only.
        let rows = |layer: usize, pos: usize| {
            let (at, c) = (pos * width..(pos + 1) * width, &context[layer]);
            (&c.keys[at.clone()], &c.values[at])
        };
        let (mut ids, mut drafts) = (Vec::new(), Vec::new());
        let (mut logits, mut scores, mut normed) = (Vec::new(), Vec::new(), Vec::new());
        for &p in &anchors {
            let p = p as usize;
            let b = d.draft_at(&m, p, &rows, tokens[p], DRAFTS, vocab).unwrap();
            ids.extend(b.candidates.concat().iter().flat_map(|v| v.to_le_bytes()));
            drafts.extend(b.drafts.iter().flat_map(|v| v.to_le_bytes()));
            logits.extend(b.logits.data.iter().flat_map(|v| v.to_le_bytes()));
            normed.extend(b.normed.data.iter().flat_map(|v| v.to_le_bytes()));
            for s in &b.scores {
                scores.extend(s.data.iter().flat_map(|v| v.to_le_bytes()));
            }
        }
        let n = anchors.len();
        out.keep(format!("{name}.ids"), "U32", &[n, DRAFTS, k], ids);
        out.keep(format!("{name}.drafts"), "U32", &[n, DRAFTS], drafts);
        out.keep(format!("{name}.logits"), "F32", &[n, DRAFTS, k], logits);
        out.keep(format!("{name}.scores"), "F32", &[n, DRAFTS, k, k], scores);
        out.keep(
            format!("{name}.normed"),
            "F32",
            &[n, DRAFTS, hidden],
            normed,
        );
        println!(
            "{name}: {n} blocks over {} tokens in {:.0} s",
            tokens.len(),
            began.elapsed().as_secs_f64()
        );
    }
    out.write(&to);
}
