//! Qwen4 configuration: the released `config.json`, its per-layer table,
//! truncation, and refusals.
//!
//! `tests/data/qwen4-35b-a3b.config.json` is the file of
//! `Qwen/Qwen4-35B-A3B-FP8` at the revision `golden/qwen4/upstream-sha256.json`
//! records, byte for byte (its SHA-256 is checked against the record).

use eidola_engine_model::qwen4::{LayerKind, Qwen4Config};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const RELEASED: &[u8] = include_bytes!("data/qwen4-35b-a3b.config.json");
const RECORDED: &str = include_str!("../golden/qwen4/upstream-sha256.json");

fn released() -> Value {
    serde_json::from_slice(RELEASED).unwrap()
}

fn parse(v: &Value) -> Result<Qwen4Config, String> {
    Qwen4Config::from_json_bytes(&serde_json::to_vec(v).unwrap(), "test").map_err(|e| e.to_string())
}

#[test]
fn the_file_is_the_released_one() {
    let recorded: Value = serde_json::from_str(RECORDED).unwrap();
    assert_eq!(
        hex::encode(Sha256::digest(RELEASED)),
        recorded["files"]["config.json"]["sha256"].as_str().unwrap()
    );
}

#[test]
fn released_config() {
    let c = Qwen4Config::from_json_bytes(RELEASED, "config.json").unwrap();
    assert_eq!((c.vocab_size, c.hidden_size), (248320, 2048));
    assert_eq!((c.streams, c.mixer_rank), (4, 256));
    assert_eq!(c.rms_norm_eps, 1e-6f64 as f32);
    assert_eq!((c.layers.len(), c.checkpoint_layers), (40, 40));
    for (i, l) in c.layers.iter().enumerate() {
        assert_eq!(l.checkpoint_index, i);
        let kind = if i % 4 == 3 {
            LayerKind::Attention
        } else {
            LayerKind::DeltaNet
        };
        assert_eq!(l.kind, kind, "layer {i}");
        assert_eq!(l.ngram, (i == 1).then_some(0), "layer {i}");
    }
    let a = &c.attention;
    assert_eq!(
        (a.num_q_heads, a.num_kv_heads, a.head_dim, a.rotary_dim),
        (16, 2, 256, 64)
    );
    assert_eq!(a.rope_theta, 1e7);
    assert_eq!(a.softmax_scale, 1.0 / 16.0);
    let ix = &c.indexer;
    assert_eq!(
        (ix.num_heads, ix.head_dim, ix.group, ix.budget_groups),
        (4, 128, 4, 512)
    );
    let d = &c.deltanet;
    assert_eq!(
        (d.num_k_heads, d.num_v_heads, d.k_head_dim, d.v_head_dim),
        (16, 32, 128, 128)
    );
    assert_eq!((d.conv_kernel, d.conv_dim(), d.group()), (4, 8192, 2));
    let m = &c.moe;
    assert_eq!(
        (
            m.num_experts,
            m.top_k,
            m.intermediate,
            m.shared_intermediate
        ),
        (256, 8, 512, 512)
    );
    assert!(m.norm_topk_prob);
    let n = &c.ngram;
    assert_eq!(
        (n.ngram_size, n.heads(), n.head_dim(), n.embed_dim),
        (3, 16, 128, 2048)
    );
    assert_eq!(
        (n.vocab_base, n.divisible_by, n.split_parts),
        (10_000_000, 512, 128)
    );
    assert_eq!((n.seed, n.conv_kernel, n.conv_history()), (1234, 4, 9));
    assert_eq!(n.reset_token, 248044);
    assert_eq!(c.eos_token_id, 248044);
    assert_eq!(c.mtp_layers, 1);
    assert_eq!(c.vision_token_ids, [248056, 248057]);
}

#[test]
fn truncation_keeps_a_prefix() {
    let c = Qwen4Config::from_json_bytes(RELEASED, "config.json").unwrap();
    let t = c.clone().truncated(4).unwrap();
    assert_eq!(t.layers, c.layers[..4]);
    assert_eq!(t.checkpoint_layers, 40);
    assert!(c.clone().truncated(0).is_err());
    assert!(c.clone().truncated(41).is_err());
    assert_eq!(c.without_mtp().mtp_layers, 0);
}

#[test]
fn unknown_keys_and_unsupported_values_are_refused() {
    let mut v = released();
    v["text_config"]["surprise"] = json!(1);
    assert!(parse(&v).unwrap_err().contains("surprise"));

    let cases: Vec<(&str, Value)> = vec![
        ("output_gate_type", json!("swish")),
        ("hidden_act", json!("gelu")),
        ("attention_bias", json!(true)),
        ("indexer_kv_heads", json!(2)),
        ("indexer_budget", json!(2047)),
        ("full_attention_interval", json!(3)),
        ("moe_intermediate_size", json!(500)),
        ("mtp_use_dedicated_embeddings", json!(true)),
        ("ple_layer_ids", json!([0])),
        ("mamba_ssm_dtype", json!("bfloat16")),
    ];
    for (key, value) in cases {
        let mut v = released();
        v["text_config"][key] = value;
        assert!(parse(&v).is_err(), "{key} accepted");
    }
    let mut v = released();
    v["text_config"]["rope_parameters"]["mrope_section"] = json!([11, 11, 11]);
    assert!(parse(&v).is_err());
    let mut v = released();
    v["quantization_config"]["weight_block_size"] = json!([64, 64]);
    assert!(parse(&v).is_err());
    let mut v = released();
    v["text_config"]["layer_types"][3] = json!("sliding_attention");
    assert!(parse(&v).is_err());
}

#[test]
fn the_defaults_the_released_file_leaves_out() {
    let mut v = released();
    v["text_config"]["norm_topk_prob"] = json!(false);
    v["text_config"]["seed"] = json!(7);
    let c = parse(&v).unwrap();
    assert!(!c.moe.norm_topk_prob);
    assert_eq!(c.ngram.seed, 7);
    // `indexed_attention` names the sparse-attention layer too.
    let mut v = released();
    v["text_config"]["layer_types"][3] = json!("indexed_attention");
    assert_eq!(parse(&v).unwrap().layers[3].kind, LayerKind::Attention);
}
