//! Muse Glimmer 1.5 configurations: the released files, truncation, and
//! refusals.
//!
//! The files under `tests/data/` are the released ones at the revisions
//! `golden/muse/upstream-sha256.json` records, byte for byte (their SHA-256s
//! are checked against the record).

use eidola_engine_model::muse::{DrafterConfig, LayerKind, MuseConfig, WeightFormat};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const NVFP4: &[u8] = include_bytes!("data/muse-glimmer-1.5-30b-nvfp4.config.json");
const BF16: &[u8] = include_bytes!("data/muse-glimmer-1.5-30b.config.json");
const DRAFTER: &[u8] = include_bytes!("data/muse-glimmer-1.5-30b-nvfp4-dflash2.config.json");
const RECORDED: &str = include_str!("../golden/muse/upstream-sha256.json");

fn parse(v: &Value) -> Result<MuseConfig, String> {
    MuseConfig::from_json_bytes(&serde_json::to_vec(v).unwrap(), "test").map_err(|e| e.to_string())
}

fn parse_drafter(v: &Value) -> Result<DrafterConfig, String> {
    DrafterConfig::from_json_bytes(&serde_json::to_vec(v).unwrap(), "test")
        .map_err(|e| e.to_string())
}

#[test]
fn the_files_are_the_released_ones() {
    let recorded: Value = serde_json::from_str(RECORDED).unwrap();
    for (key, bytes) in [("nvfp4", NVFP4), ("bf16", BF16), ("drafter", DRAFTER)] {
        assert_eq!(
            hex::encode(Sha256::digest(bytes)),
            recorded[key]["files"]["config.json"]["sha256"]
                .as_str()
                .unwrap(),
            "{key}"
        );
    }
}

#[test]
fn released_configs() {
    let c = MuseConfig::from_json_bytes(NVFP4, "config.json").unwrap();
    assert_eq!(
        (c.vocab_size, c.hidden_size, c.intermediate_size),
        (202_048, 6656, 19_968)
    );
    assert_eq!(c.max_position_embeddings, 1 << 20);
    assert_eq!((c.layers.len(), c.checkpoint_layers), (52, 52));
    for (i, l) in c.layers.iter().enumerate() {
        assert_eq!(l.checkpoint_index, i);
        let kind = if i % 4 == 3 {
            LayerKind::Global
        } else {
            LayerKind::Sliding
        };
        assert_eq!(l.kind, kind, "layer {i}");
    }
    let a = &c.attention;
    assert_eq!((a.num_q_heads, a.num_kv_heads, a.head_dim), (32, 2, 128));
    assert_eq!((a.rope_theta, a.window, a.group()), (5e5, 2048, 16));
    assert_eq!(a.softmax_scale, 128f64.powf(-0.5) as f32);
    assert_eq!((c.rms_norm_eps, c.post_norm_eps), (1e-5, 1e-8));
    assert_eq!((c.qk_scale, c.logit_cap), (3.87, 20.0));
    assert_eq!(c.output_multiplier, (1.0 / 26f64.sqrt()) as f32);
    assert_eq!((c.bos_token_id, c.eos_token_id), (200_000, 200_001));
    assert_eq!(c.vision_token_ids, [200_092, 200_091]);
    assert_eq!(c.format, WeightFormat::Nvfp4);

    // The BF16 release is the same network.
    let mut b = MuseConfig::from_json_bytes(BF16, "config.json").unwrap();
    assert_eq!(b.format, WeightFormat::Bf16);
    b.format = WeightFormat::Nvfp4;
    assert_eq!(b, c);
}

#[test]
fn released_drafter_config() {
    let d = DrafterConfig::from_json_bytes(DRAFTER, "config.json").unwrap();
    assert_eq!((d.layers, d.block_size, d.top_k), (5, 16, 16));
    assert_eq!((d.conv_taps, d.conv_group, d.selector_rank), (2, 16, 256));
    assert_eq!(d.target_layers, [1, 13, 25, 37, 49]);
    assert_eq!(d.mask_token_id, 201_818);
    let a = &d.attention;
    assert_eq!((a.num_q_heads, a.num_kv_heads, a.head_dim), (32, 8, 128));
    assert_eq!((a.rope_theta, a.window), (5e5, 2048));
    assert_eq!(d.format, WeightFormat::Nvfp4);

    let target = MuseConfig::from_json_bytes(NVFP4, "config.json").unwrap();
    d.check_target(&target).unwrap();
    assert!(d.check_target(&target.truncated(51).unwrap()).is_err());
}

#[test]
fn truncation_keeps_a_prefix() {
    let c = MuseConfig::from_json_bytes(NVFP4, "config.json").unwrap();
    let t = c.clone().truncated(4).unwrap();
    assert_eq!(t.layers, c.layers[..4]);
    assert_eq!(t.checkpoint_layers, 52);
    assert!(c.clone().truncated(0).is_err());
    assert!(c.truncated(53).is_err());
}

#[test]
fn unknown_keys_and_unsupported_values_are_refused() {
    let released: Value = serde_json::from_slice(NVFP4).unwrap();
    parse(&released).unwrap();
    let cases: Vec<(&str, Value)> = vec![
        ("surprise", json!(1)),
        ("hidden_activation", json!("gelu")),
        ("attention_bias", json!(true)),
        ("attention_dropout", json!(0.1)),
        ("tie_word_embeddings", json!(true)),
        ("num_key_value_heads", json!(3)),
        ("num_hidden_layers", json!(51)),
        ("sliding_window", json!(0)),
        ("max_position_embeddings", json!(0)),
        ("bos_token_id", json!(202_048)),
        ("final_logit_softcapping", json!(0.0)),
        ("model_type", json!("muse")),
    ];
    for (key, value) in cases {
        let mut v = released.clone();
        v["text_config"][key] = value;
        assert!(parse(&v).is_err(), "{key} accepted");
    }
    for (at, value) in [
        ("/text_config/rope_parameters/rope_type", json!("yarn")),
        ("/text_config/layer_types/3", json!("linear_attention")),
        // A layer's kind and its rotary position must agree.
        ("/text_config/layer_types/2", json!("full_attention")),
        ("/text_config/layer_rope_theta/3", json!(500_000.0)),
        ("/quantization_config/quant_algo", json!("NVFP4")),
        ("/quantization_config/kv_cache_quant_algo", json!("NVFP4")),
    ] {
        let mut v = released.clone();
        *v.pointer_mut(at).unwrap() = value;
        assert!(parse(&v).is_err(), "{at} accepted");
    }
    let quantised = |name: &str, value: Option<Value>| {
        let mut v = released.clone();
        let q = v["quantization_config"]["quantized_layers"]
            .as_object_mut()
            .unwrap();
        match value {
            Some(value) => q.insert(name.into(), value),
            None => q.remove(name),
        };
        parse(&v)
    };
    let w4a4 = json!({"quant_algo": "NVFP4", "group_size": 16});
    assert!(quantised("lm_head", None).is_err());
    assert!(quantised("lm_head", Some(w4a4.clone())).is_err());
    assert!(quantised("model.language_model.norm", Some(w4a4)).is_err());
}

#[test]
fn unsupported_drafters_are_refused() {
    let released: Value = serde_json::from_slice(DRAFTER).unwrap();
    parse_drafter(&released).unwrap();
    for (at, value) in [
        ("/is_causal", json!(true)),
        ("/hidden_size", json!(0)),
        ("/intermediate_size", json!(0)),
        ("/layer_types/0", json!("full_attention")),
        ("/attention_bias", json!(true)),
        ("/dflash_config/block_size", json!(1)),
        ("/dflash_config/conv_group_size", json!(7)),
        ("/dflash_config/target_layer_ids/4", json!(52)),
        ("/dflash_config/selector_top_k", json!(0)),
        ("/dflash_config/mask_token_id", json!(202_048)),
        ("/quantization_config/group_size", json!(32)),
    ] {
        let mut v = released.clone();
        *v.pointer_mut(at).unwrap() = value;
        assert!(parse_drafter(&v).is_err(), "{at} accepted");
    }
    let mut v = released.clone();
    v["num_hidden_layers"] = json!(0);
    v["layer_types"] = json!([]);
    assert!(parse_drafter(&v).is_err(), "no layers accepted");
    let mut v = released;
    v["dflash_config"]["surprise"] = json!(1);
    assert!(parse_drafter(&v).is_err());
}
