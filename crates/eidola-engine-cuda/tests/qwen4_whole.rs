//! The whole-model checks the GPU session runs on the released checkpoint
//! (`examples/qwen4_whole.rs`), on the host device over the fixture written in the
//! released layout: the weights in shards beside `model.safetensors.index.json`, and under
//! `golden/` the health check's token sequences and a pinned golden of the passage. The
//! exact profile equals the model crate's forward at every position walked and every
//! prefill's end, the drafter equals the reference executor's, and greedy tokens are the
//! same at every draft width, on each decode path; the health phase runs (its floors are
//! the released model's, which the fixture's random weights do not reach).

mod qwen4_common;

#[path = "../examples/qwen4_checks/mod.rs"]
mod qwen4_checks;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use eidola_engine_cuda::qwen::QwenProfile;
use eidola_engine_cuda::qwen::host::HostDevice;
use eidola_engine_cuda::qwen4::executor::DecodePath;
use eidola_engine_model::WeightSet;
use eidola_engine_model::qwen4::{
    LogitRows, Qwen4ForwardOptions, Qwen4Model, Qwen4Weights, config_of,
};
use qwen4_checks::{Geometry, Setup, TAIL};
use qwen4_common::pair;
use serde_json::{Value, json};

/// The fixture's sparse threshold: its indexer budget (8) and compression ratio (4).
const SPARSE_FROM: usize = 12;

/// The end-of-text token the passage holds between its two copies of the licence.
const EOT: u32 = 500;

/// One tensor of a safetensors file: name, dtype, shape, little-endian bytes.
type Tensor = (String, &'static str, Vec<usize>, Vec<u8>);

fn write_safetensors(path: &Path, mut tensors: Vec<Tensor>) {
    tensors.sort_by(|a, b| a.0.cmp(&b.0));
    let mut header = serde_json::Map::new();
    let (mut at, mut body) = (0usize, Vec::new());
    for (name, dtype, shape, bytes) in tensors {
        header.insert(
            name,
            json!({"dtype": dtype, "shape": shape, "data_offsets": [at, at + bytes.len()]}),
        );
        at += bytes.len();
        body.extend(bytes);
    }
    let mut h = serde_json::to_vec(&Value::Object(header)).expect("a header");
    while !h.len().is_multiple_of(8) {
        h.push(b' ');
    }
    let mut file = (h.len() as u64).to_le_bytes().to_vec();
    file.extend(h);
    file.extend(body);
    std::fs::write(path, file).expect("write a safetensors file");
}

fn ints(name: &str, v: &[u32]) -> Tensor {
    let bytes = v.iter().flat_map(|&x| i64::from(x).to_le_bytes()).collect();
    (name.into(), "I64", vec![v.len()], bytes)
}

/// The derived fixture rewritten as the released checkpoint is laid out: its tensors in
/// three shards and the index naming each one's.
fn released_layout(src: &Path) -> PathBuf {
    let out = src.with_file_name(format!(
        "{}-released",
        src.file_name().expect("a name").to_string_lossy()
    ));
    std::fs::create_dir_all(out.join("golden")).expect("the directory");
    std::fs::copy(src.join("config.json"), out.join("config.json")).expect("the config");
    let bytes = std::fs::read(src.join("model.safetensors")).expect("the weights");
    let n = usize::try_from(u64::from_le_bytes(bytes[..8].try_into().expect("a length")))
        .expect("a small header");
    let header: serde_json::Map<String, Value> =
        serde_json::from_slice(&bytes[8..8 + n]).expect("the header");
    let data = &bytes[8 + n..];
    let mut shards: Vec<Vec<Tensor>> = vec![Vec::new(); 3];
    let mut map = serde_json::Map::new();
    let names: Vec<&String> = header.keys().filter(|k| *k != "__metadata__").collect();
    for (i, name) in names.iter().enumerate() {
        let meta = &header[*name];
        let off = meta["data_offsets"].as_array().expect("offsets");
        let at = |j: usize| usize::try_from(off[j].as_u64().expect("an offset")).expect("small");
        let dtype: &'static str = match meta["dtype"].as_str().expect("a dtype") {
            "BF16" => "BF16",
            "F32" => "F32",
            "F8_E4M3" => "F8_E4M3",
            "I64" => "I64",
            "I32" => "I32",
            "U8" => "U8",
            d => panic!("a dtype the fixture does not hold: {d}"),
        };
        let shape = meta["shape"]
            .as_array()
            .expect("a shape")
            .iter()
            .map(|d| usize::try_from(d.as_u64().expect("a dim")).expect("small"))
            .collect();
        let shard = i * 3 / names.len();
        map.insert(
            (*name).clone(),
            json!(format!("model-{:05}-of-00003.safetensors", shard + 1)),
        );
        shards[shard].push(((*name).clone(), dtype, shape, data[at(0)..at(1)].to_vec()));
    }
    for (i, s) in shards.into_iter().enumerate() {
        write_safetensors(
            &out.join(format!("model-{:05}-of-00003.safetensors", i + 1)),
            s,
        );
    }
    std::fs::write(
        out.join("model.safetensors.index.json"),
        serde_json::to_vec_pretty(
            &json!({"metadata": {"total_size": data.len()}, "weight_map": map}),
        )
        .expect("the index"),
    )
    .expect("write the index");
    out
}

/// The health check's sequences over the fixture's vocabulary: a "licence" of 30 tokens,
/// the passage (the licence, the end-of-text token, the licence again, then on past the
/// sparse threshold), a prompt, its stops and an answer.
fn health_tokens(dir: &Path) -> Vec<u32> {
    let mut rng = pair::TestRng(41);
    let lic = rng.tokens(30, pair::VOCAB);
    let mut long = lic.clone();
    long.push(EOT);
    long.extend(&lic);
    long.extend(rng.tokens(12, pair::VOCAB));
    let prompt = rng.tokens(6, pair::VOCAB);
    write_safetensors(
        &dir.join("golden/health-tokens.safetensors"),
        vec![
            ints("license.tokens", &lic),
            ints("long.tokens", &long),
            ints("long.reset", &[30]),
            ints("capital.prompt", &prompt),
            ints("capital.stop", &[EOT]),
            ints("capital.answer", &[7]),
        ],
    );
    long
}

/// A pinned golden of the passage as the reference tooling writes it: the passage, its
/// most likely tokens and its last positions' logits (here the model crate's own).
fn pinned_golden(dir: &Path, model: &Qwen4Model, passage: &[u32]) {
    let out = model
        .forward(
            &mut model.new_state(),
            passage,
            &Qwen4ForwardOptions {
                logits: LogitRows::All,
                ..Default::default()
            },
        )
        .expect("the forward");
    let v = model.config().vocab_size;
    let rows: Vec<&[f32]> = out.logits.data.chunks_exact(v).collect();
    let top1: Vec<u32> = rows.iter().map(|r| qwen4_checks::argmax(r)).collect();
    let tail: Vec<u8> = rows[passage.len() - TAIL..]
        .iter()
        .flat_map(|r| r.iter().flat_map(|x| x.to_le_bytes()))
        .collect();
    write_safetensors(
        &dir.join("golden/reference-pinned-call-L40.safetensors"),
        vec![
            ints("tokens", passage),
            ints("top1", &top1),
            ("logits".into(), "F32", vec![TAIL, v], tail),
        ],
    );
}

#[test]
fn the_whole_model_checks_pass_on_the_host() {
    let Some(lib) = qwen4_common::library() else {
        return;
    };
    let dir = released_layout(&pair::derive_fixture(Some(pair::FAST_HEAD_DIM), None));
    let store = Arc::new(WeightSet::open_dir(&dir).expect("the released layout"));
    assert_eq!(store.file_names().len(), 3, "three shards");
    let cfg = config_of(&store).expect("the config");
    let model = Arc::new(Qwen4Model::new(
        Qwen4Weights::load(store, cfg).expect("the weights"),
    ));
    let passage = health_tokens(&dir);
    pinned_golden(&dir, &model, &passage);
    let health =
        WeightSet::open_files(&[dir.join("golden/health-tokens.safetensors")]).expect("the tokens");
    let golden = WeightSet::open_files(&[dir.join("golden/reference-pinned-call-L40.safetensors")])
        .expect("the golden");

    let open = |profile: QwenProfile| -> qwen4_checks::Res<HostDevice> {
        Ok(match profile {
            QwenProfile::Exact => pair::host_device(lib.clone()),
            QwenProfile::Fast => pair::host_device_fast(lib.clone()),
        })
    };
    for path in [DecodePath::Eager, DecodePath::Direct, DecodePath::Replay] {
        let setup = Setup {
            model: model.clone(),
            open: &open,
            geometry: Geometry {
                block_size: 4,
                num_blocks: 512,
                state_buffers: 64,
                num_state_slots: 16,
                max_model_len: 512,
                max_seqs: 16,
                max_tokens: 64,
                prefill_chunk: 16,
            },
            path,
            bf16_splits: pair::splits_of(&model),
            sampleable: pair::SAMPLEABLE,
            sparse_from: SPARSE_FROM,
            floor: 0.99,
            span_hybrid: false,
            dn_overlap: false,
        };
        let (r, fails) = setup.compare(&health, Some(&golden)).expect("compare");
        eprintln!("{path:?}: compare {r}");
        assert!(fails.is_empty(), "{path:?}: compare: {fails:?}\n{r}");
        assert_eq!(r["pinned_golden"]["tail_logits_equal"], json!(true));
        assert_eq!(r["exact"]["walked_positions_differing"], json!(0));
        assert!(r["drafter"]["drafts_compared"].as_u64() > Some(0), "{r}");
        assert_eq!(
            r["fast"]["against_exact"]["positions"],
            json!(passage.len())
        );
        if path != DecodePath::Eager {
            let s = &r["exact"]["decode_steps"];
            let key = if path == DecodePath::Direct {
                "direct"
            } else {
                "replay"
            };
            assert!(
                s[key].as_u64() > Some(passage.len() as u64 / 2),
                "{path:?}: {s}"
            );
        }

        let (r, fails) = setup.generate(&health).expect("generate");
        assert!(fails.is_empty(), "{path:?}: generate: {fails:?}");
        assert!(r["fast_k3"]["tokens"].as_u64() > Some(0));
        assert_eq!(r["fast_k3"]["chunk_grid"], Value::Null);
        assert_eq!(r["fast_k3"]["chunked_rows"], json!(0));
        assert_eq!(r["fast_k3"]["dn_overlap_eligible_steps"], json!(0));

        let (r, _) = setup.health(&health).expect("health");
        for profile in ["exact", "fast"] {
            for score in ["licence", "long", "long_sparse"] {
                let a = r[profile][score].as_f64().expect("a score");
                assert!((0.0..=1.0).contains(&a), "{profile} {score}: {a}");
            }
        }
    }
}
