//! The reference's own state after every step of every layer, on the released model
//! (ignored: needs the checkpoint and a file of sequences), for a comparison with another
//! engine's.
//!
//!     EIDOLA_MUSE_DIR=<dir> EIDOLA_MUSE_SEQUENCES=<json> EIDOLA_MUSE_SEQUENCE=<name> \
//!     EIDOLA_MUSE_TOKENS=<count> EIDOLA_MUSE_STATES=<out.safetensors> \
//!         cargo test --release -p eidola-engine-cpu --test muse_states -- --ignored --nocapture
//!
//! With `EIDOLA_MUSE_STREAMS=<safetensors>` every layer `i` starts from that file's `L{i}.in`
//! in place of the layer before it: a difference is then that layer's own, and none is
//! carried from one layer to the next.

#[allow(dead_code)]
#[path = "../../eidola-engine-model/tests/muse_upstream/mod.rs"]
mod muse_upstream;

use std::collections::BTreeMap;
use std::io::Write;
use std::path::PathBuf;

use eidola_engine_model::WeightSet;
use eidola_engine_model::attention::attend;
use eidola_engine_model::muse::forward::{residual_add, rms_norm_rows};
use eidola_engine_model::muse::weights::LayerWeights;
use eidola_engine_model::muse::{LayerKind, MuseModel};
use eidola_engine_model::rounding::{bf16_round, sigmoid32, silu32};
use eidola_engine_model::tensor::Matrix;
use serde_json::{Value, json};

fn setting(name: &str) -> PathBuf {
    PathBuf::from(std::env::var(name).unwrap_or_else(|_| panic!("set {name}")))
}

/// Writes BF16 matrices as they come and the header last, beside the data.
struct Out {
    data: Vec<u8>,
    header: BTreeMap<String, Value>,
}

impl Out {
    fn keep(&mut self, name: String, m: &Matrix) {
        let at = self.data.len();
        for v in &m.data {
            let bits = (v.to_bits() >> 16) as u16;
            assert_eq!(
                u32::from(bits) << 16,
                v.to_bits(),
                "{name}: not a BF16 value"
            );
            self.data.extend_from_slice(&bits.to_le_bytes());
        }
        let entry = json!({"dtype": "BF16", "shape": [m.rows, m.cols],
                           "data_offsets": [at, self.data.len()]});
        assert!(self.header.insert(name, entry).is_none());
    }

    fn write(&self, to: &PathBuf) {
        let mut header = serde_json::to_vec(&self.header).unwrap();
        header.resize(header.len().next_multiple_of(8), b' ');
        let mut f = std::fs::File::create(to).unwrap();
        f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&header).unwrap();
        f.write_all(&self.data).unwrap();
    }
}

fn matrix(set: &WeightSet, name: &str, cols: usize) -> Matrix {
    let data = set.get(name).unwrap().to_f32(name).unwrap();
    assert!(data.len().is_multiple_of(cols), "{name}");
    let mut m = Matrix::zeros(data.len() / cols, cols);
    m.data.copy_from_slice(&data);
    m
}

/// One layer from its first position, every step kept; gives its output stream.
fn layer(m: &MuseModel, w: &LayerWeights, i: usize, mut h: Matrix, out: &mut Out) -> Matrix {
    let c = m.config();
    let a = &c.attention;
    let d = a.head_dim;
    let mut keep = |name: &str, x: &Matrix| out.keep(format!("L{i}.{name}"), x);
    keep("in", &h);
    let x = rms_norm_rows(h.clone(), Some(&w.input_norm), c.rms_norm_eps);
    keep("attn_norm", &x);
    keep("q_proj", &w.attention.q_proj.apply(&x));
    keep("k_proj", &w.attention.k_proj.apply(&x));
    let positions: Vec<usize> = (0..x.rows).collect();
    let rows = m.attention_rows(&w.attention, w.kind, &x, &positions);
    keep("v_proj", &rows.v);
    keep("g_proj", &rows.gate);
    keep("q", &rows.q);
    keep("k", &rows.k);
    let mut y = Matrix::zeros(x.rows, a.num_q_heads * d);
    for r in 0..x.rows {
        let first: usize = match w.kind {
            LayerKind::Global => 0,
            LayerKind::Sliding => (r + 1).saturating_sub(a.window),
        };
        for head in 0..a.num_q_heads {
            let g = head / a.group() * d;
            let keys: Vec<&[f32]> = (first..=r).map(|p| &rows.k.row(p)[g..g + d]).collect();
            let values: Vec<&[f32]> = (first..=r).map(|p| &rows.v.row(p)[g..g + d]).collect();
            let at = head * d..(head + 1) * d;
            attend(
                &rows.q.row(r)[at.clone()],
                &keys,
                &values,
                a.softmax_scale,
                &mut y.row_mut(r)[at],
            );
        }
    }
    keep("attn", &y);
    for (o, &g) in y.data.iter_mut().zip(&rows.gate.data) {
        *o = bf16_round(*o * bf16_round(sigmoid32(g)));
    }
    keep("gated", &y);
    let o = w.attention.o_proj.apply(&y);
    keep("o_proj", &o);
    residual_add(
        &mut h,
        &rms_norm_rows(o, Some(&w.post_attention_norm), c.post_norm_eps),
    );
    let x = rms_norm_rows(h.clone(), Some(&w.pre_feedforward_norm), c.rms_norm_eps);
    keep("mlp_norm", &x);
    let g = w.mlp.gate_proj.apply(&x);
    let mut u = w.mlp.up_proj.apply(&x);
    keep("gate_proj", &g);
    keep("up_proj", &u);
    for (u, &g) in u.data.iter_mut().zip(&g.data) {
        *u = bf16_round(bf16_round(silu32(g)) * *u);
    }
    keep("act", &u);
    let y = w.mlp.down_proj.apply(&u);
    keep("down_proj", &y);
    residual_add(
        &mut h,
        &rms_norm_rows(y, Some(&w.post_feedforward_norm), c.post_norm_eps),
    );
    keep("out", &h);
    h
}

#[test]
#[ignore = "needs the released checkpoint and a file of sequences"]
fn the_reference_keeps_every_step() {
    let sequences: Value =
        serde_json::from_slice(&std::fs::read(setting("EIDOLA_MUSE_SEQUENCES")).unwrap()).unwrap();
    let name = std::env::var("EIDOLA_MUSE_SEQUENCE").expect("set EIDOLA_MUSE_SEQUENCE");
    let count: usize = (std::env::var("EIDOLA_MUSE_TOKENS").expect("set EIDOLA_MUSE_TOKENS"))
        .parse()
        .unwrap();
    let to = setting("EIDOLA_MUSE_STATES");
    let given = std::env::var("EIDOLA_MUSE_STREAMS")
        .ok()
        .map(|p| WeightSet::open_files(&[PathBuf::from(p)]).unwrap());
    let sequence = (sequences.as_array().unwrap().iter())
        .find(|s| s["name"] == name.as_str())
        .expect("no such sequence");
    let tokens: Vec<u32> = (sequence["tokens"].as_array().unwrap().iter())
        .take(count)
        .map(|t| u32::try_from(t.as_u64().unwrap()).unwrap())
        .collect();
    let m = muse_upstream::model(52);
    let mut out = Out {
        data: Vec::new(),
        header: BTreeMap::new(),
    };
    let mut h = m.first_stream(&tokens).unwrap();
    for (i, w) in m.weights.layers.iter().enumerate() {
        if let Some(set) = &given {
            h = matrix(set, &format!("L{i}.in"), m.config().hidden_size);
        }
        h = layer(&m, w, i, h, &mut out);
        println!("layer {i}");
    }
    if let Some(set) = &given {
        h = matrix(set, "last", m.config().hidden_size);
    }
    let normed = m.final_norm(h);
    out.keep("norm".into(), &normed);
    let rows: Vec<usize> = (normed.rows.saturating_sub(2)..normed.rows).collect();
    out.keep("logits".into(), &m.logits(&normed.select_rows(&rows)));
    out.write(&to);
}
