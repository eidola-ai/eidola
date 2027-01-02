use super::config::{self, Limits};
use crate::{ChatError, tokenizer::Tokenizer};
use serde_json::{Value, json};

fn build(value: &serde_json::Value) -> Result<Tokenizer, ChatError> {
    Tokenizer::build(
        value.to_string().as_bytes(),
        vec![262],
        "generation_config.json",
        String::new(),
        true,
    )
}

fn synthetic() -> serde_json::Value {
    serde_json::from_str(&crate::tokenizer::tests::synthetic_tokenizer_json()).unwrap()
}

#[test]
fn loading_refuses_a_non_sequence_pre_tokenizer() {
    let mut value = synthetic();
    value["pre_tokenizer"]["type"] = "Whitespace".into();
    let err = build(&value).unwrap_err();
    assert!(err.to_string().contains("pre_tokenizer.type"), "{err}");
}

#[test]
fn loading_refuses_an_added_token_reachable_by_bpe() {
    let mut value = synthetic();
    value["added_tokens"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({
            "id": 256, "content": "he", "single_word": false,
            "lstrip": false, "rstrip": false, "normalized": false, "special": true
        }));
    let err = build(&value).unwrap_err();
    assert!(err.to_string().contains("added_tokens.id"), "{err}");
}

fn validate(value: &Value, limits: Limits) -> Result<(), ChatError> {
    config::validate(&crate::json::parse(&value.to_string()).unwrap(), limits)
}

fn refusal(value: &Value, property: &str, limits: Limits) {
    let err = validate(value, limits).unwrap_err();
    let ChatError::InvalidArtifact(message) = err else {
        panic!("{err}")
    };
    assert!(
        message.starts_with("tokenizer.json: unsupported IDs-only "),
        "{message}"
    );
    assert!(message.contains(&format!("{property}:")), "{message}");
    if limits.merge_count == Limits::ENCODER.merge_count
        && limits.token_bytes == Limits::ENCODER.token_bytes
    {
        assert_eq!(
            build(value).unwrap_err(),
            ChatError::InvalidArtifact(message)
        );
    }
}

macro_rules! rejects {
    ($name:ident, $property:literal, |$v:ident| $change:expr) => {
        #[test]
        fn $name() {
            let mut $v = synthetic();
            $change;
            refusal(&$v, $property, Limits::ENCODER);
        }
    };
}

rejects!(version, "version", |v| v["version"] = json!("2.0"));
rejects!(unknown_configuration, "model.new_option", |v| v["model"]
    ["new_option"] =
    json!(true));
rejects!(truncation, "truncation", |v| v["truncation"] =
    json!({"max_length": 2}));
rejects!(padding, "padding", |v| v["padding"] =
    json!({"strategy": "BatchLongest"}));
rejects!(normalizer_type, "normalizer.type", |v| v["normalizer"] =
    json!({"type": "NFKC"}));
rejects!(
    normalizer_sequence,
    "normalizer.normalizers",
    |v| v["normalizer"] = json!({"type": "Sequence", "normalizers": [{"type": "NFC"}]})
);
rejects!(
    normalizer_extra_fields,
    "normalizer.normalizers",
    |v| v["normalizer"]["normalizers"] = json!([])
);
rejects!(
    pre_type,
    "pre_tokenizer.type",
    |v| v["pre_tokenizer"]["type"] = json!("Whitespace")
);
rejects!(
    pre_stages_type,
    "pre_tokenizer.pretokenizers",
    |v| v["pre_tokenizer"]["pretokenizers"] = Value::Null
);
rejects!(
    pre_stages_empty,
    "pre_tokenizer.pretokenizers",
    |v| v["pre_tokenizer"]["pretokenizers"] = json!([])
);
rejects!(pre_last_stage, "pre_tokenizer.pretokenizers[1].type", |v| {
    v["pre_tokenizer"]["pretokenizers"][1]["type"] = json!("Whitespace")
});
rejects!(
    pre_prefix_space,
    "pre_tokenizer.pretokenizers[1].add_prefix_space",
    |v| v["pre_tokenizer"]["pretokenizers"][1]["add_prefix_space"] = json!(true)
);
rejects!(pre_regex, "pre_tokenizer.pretokenizers[1].use_regex", |v| {
    v["pre_tokenizer"]["pretokenizers"][1]["use_regex"] = json!(true)
});
rejects!(
    split_type,
    "pre_tokenizer.pretokenizers[0].type",
    |v| v["pre_tokenizer"]["pretokenizers"][0]["type"] = json!("ByteLevel")
);
rejects!(
    split_behavior,
    "pre_tokenizer.pretokenizers[0].behavior",
    |v| v["pre_tokenizer"]["pretokenizers"][0]["behavior"] = json!("Removed")
);
rejects!(split_invert, "pre_tokenizer.pretokenizers[0].invert", |v| {
    v["pre_tokenizer"]["pretokenizers"][0]["invert"] = json!(true)
});
rejects!(
    split_pattern,
    "pre_tokenizer.pretokenizers[0].pattern.String",
    |v| v["pre_tokenizer"]["pretokenizers"][0]["pattern"] = json!({"String": "a"})
);
rejects!(
    invalid_regex,
    "pre_tokenizer.pretokenizers[0].pattern",
    |v| v["pre_tokenizer"]["pretokenizers"][0]["pattern"] = json!({"Regex": "("})
);
rejects!(
    post_processor,
    "post_processor.type",
    |v| v["post_processor"] = json!({"type": "BertProcessing"})
);
rejects!(decoder, "decoder.type", |v| v["decoder"]["type"] =
    json!("WordPiece"));
rejects!(model_type, "model.type", |v| v["model"]["type"] =
    json!("WordPiece"));
rejects!(dropout, "model.dropout", |v| v["model"]["dropout"] =
    json!(0.1));
rejects!(
    unknown_token,
    "model.unk_token",
    |v| v["model"]["unk_token"] = json!("h")
);
rejects!(
    ignore_merges,
    "model.ignore_merges",
    |v| v["model"]["ignore_merges"] = json!("yes")
);
rejects!(
    byte_fallback,
    "model.byte_fallback",
    |v| v["model"]["byte_fallback"] = json!(true)
);
rejects!(
    word_prefix,
    "model.continuing_subword_prefix",
    |v| v["model"]["continuing_subword_prefix"] = json!("##")
);
rejects!(
    word_suffix,
    "model.end_of_word_suffix",
    |v| v["model"]["end_of_word_suffix"] = json!("</w>")
);
rejects!(
    affix_type,
    "model.end_of_word_suffix",
    |v| v["model"]["end_of_word_suffix"] = json!(false)
);
rejects!(
    fuse_unknown_type,
    "model.fuse_unk",
    |v| v["model"]["fuse_unk"] = json!("false")
);
rejects!(vocab_type, "model.vocab", |v| v["model"]["vocab"] =
    json!([]));
rejects!(duplicate_base_id, "model.vocab.id", |v| v["model"]["vocab"]
    ["h"] =
    v["model"]["vocab"]["e"].clone());
rejects!(base_id_marker, "model.vocab.id", |v| v["model"]["vocab"]
    ["h"] =
    json!(super::REMOVED));
rejects!(base_id_overflow, "model.vocab.id", |v| v["model"]["vocab"]
    ["h"] =
    json!(u64::MAX));
rejects!(base_id_fraction, "model.vocab.id", |v| v["model"]["vocab"]
    ["h"] =
    json!(1.5));
rejects!(base_id_negative, "model.vocab.id", |v| v["model"]["vocab"]
    ["h"] =
    json!(-1));
rejects!(
    base_id_hole,
    "model.vocab.id",
    |v| v["model"]["vocab"]["h"] = json!(300)
);
rejects!(empty_base_token, "model.vocab.token", |v| {
    let id = v["model"]["vocab"]
        .as_object_mut()
        .unwrap()
        .remove("!")
        .unwrap();
    v["model"]["vocab"][""] = id;
});
rejects!(missing_byte, "model.vocab.byte_alphabet", |v| {
    let id = v["model"]["vocab"]
        .as_object_mut()
        .unwrap()
        .remove("!")
        .unwrap();
    v["model"]["vocab"]["!!"] = id;
});
rejects!(non_byte_token, "model.vocab.byte_alphabet", |v| {
    v["model"]["vocab"]["😀"] = json!(260);
    v["added_tokens"] = json!([]);
});
rejects!(merges_type, "model.merges", |v| v["model"]["merges"] =
    Value::Null);
rejects!(
    merge_short_pair,
    "model.merges.pair",
    |v| v["model"]["merges"][0] = json!(["h"])
);
rejects!(
    merge_long_pair,
    "model.merges.pair",
    |v| v["model"]["merges"][0] = json!(["h", "e", "l"])
);
rejects!(
    merge_non_string,
    "model.merges.pair",
    |v| v["model"]["merges"][0] = json!(["h", 1])
);
rejects!(
    merge_legacy_header,
    "model.merges.pair",
    |v| v["model"]["merges"][0] = json!("#version: 0.2")
);
rejects!(
    merge_legacy_extra_operand,
    "model.merges.pair",
    |v| v["model"]["merges"][0] = json!("h e l")
);
rejects!(
    merge_empty_operand,
    "model.merges.pair",
    |v| v["model"]["merges"][0] = json!(["", "he"])
);
rejects!(
    merge_missing_operand,
    "model.merges.operands",
    |v| v["model"]["merges"][0] = json!(["hh", "e"])
);
rejects!(merge_missing_result, "model.merges.result", |v| v["model"]
    ["merges"][0] =
    json!(["h", "h"]));
rejects!(merge_non_byte_operand, "model.merges.byte_alphabet", |v| {
    v["model"]["merges"][0] = json!(["😀", "h"])
});
rejects!(added_empty, "added_tokens.content", |v| v["added_tokens"]
    [0]["content"] =
    json!(""));
rejects!(
    added_duplicate_content,
    "added_tokens.content",
    |v| v["added_tokens"][1]["content"] = v["added_tokens"][0]["content"].clone()
);
rejects!(added_duplicate_id, "added_tokens.id", |v| v["added_tokens"]
    [1]["id"] =
    v["added_tokens"][0]["id"].clone());
rejects!(
    added_id_assignment,
    "added_tokens.id",
    |v| v["added_tokens"][0]["id"] = json!(300)
);
rejects!(added_id_overflow, "added_tokens.id", |v| v["added_tokens"]
    [0]["id"] =
    json!(u64::MAX));
rejects!(
    added_single_word,
    "added_tokens.single_word",
    |v| v["added_tokens"][0]["single_word"] = json!(true)
);
rejects!(added_lstrip, "added_tokens.lstrip", |v| v["added_tokens"]
    [0]["lstrip"] =
    json!(true));
rejects!(added_rstrip, "added_tokens.rstrip", |v| v["added_tokens"]
    [0]["rstrip"] =
    json!(true));
rejects!(
    added_normalized_nfc,
    "added_tokens.normalized",
    |v| v["added_tokens"][0]["normalized"] = json!(true)
);
rejects!(
    added_special_type,
    "added_tokens.special",
    |v| v["added_tokens"][0]["special"] = json!("true")
);
rejects!(added_byte_id, "added_tokens.id", |v| {
    v["added_tokens"][0]["content"] = json!("h");
    v["added_tokens"][0]["id"] = json!(104);
});
rejects!(added_merge_id, "added_tokens.id", |v| {
    v["added_tokens"][0]["content"] = json!("he");
    v["added_tokens"][0]["id"] = json!(256);
});
rejects!(
    added_containment,
    "added_tokens.overlap",
    |v| v["added_tokens"][0]["content"] = json!("<think")
);
rejects!(added_overlap, "added_tokens.overlap", |v| {
    v["added_tokens"][0]["content"] = json!("abc");
    v["added_tokens"][1]["content"] = json!("cde");
});

#[test]
fn rank_bound() {
    let mut value = synthetic();
    let count = value["model"]["merges"].as_array().unwrap().len();
    let limits = Limits {
        merge_count: count,
        ..Limits::ENCODER
    };
    validate(&value, limits).unwrap();
    let pair = value["model"]["merges"][0].clone();
    value["model"]["merges"].as_array_mut().unwrap().push(pair);
    refusal(&value, "model.merges.rank", limits);
    assert_eq!(Limits::ENCODER.merge_count, u32::MAX as usize);
}

#[test]
fn link_distance_bound() {
    let mut value = synthetic();
    let limits = Limits {
        token_bytes: 3,
        ..Limits::ENCODER
    };
    validate(&value, limits).unwrap();
    let id = value["model"]["vocab"]
        .as_object_mut()
        .unwrap()
        .remove("hel")
        .unwrap();
    value["model"]["vocab"]["hell"] = id;
    refusal(&value, "model.vocab.token_length", limits);
    assert_eq!(Limits::ENCODER.token_bytes, super::REMOVED as usize);
    let last = Limits::ENCODER.token_bytes - 1;
    assert_eq!(super::symbol_start(last, super::removed_link(0, last)), 0);
}

#[test]
fn all_pinned_files_satisfy_the_contract() {
    assert_eq!(super::tests::tokenizers().len(), 5);
    for tokenizer in super::tests::tokenizers() {
        assert!(tokenizer.ids.is_some());
    }
}

#[test]
fn supported_variants_match_the_backend() {
    for normalizer in [
        Value::Null,
        json!({"type": "Sequence", "normalizers": []}),
        json!({"type": "NFC"}),
    ] {
        let mut value = synthetic();
        value["normalizer"] = normalizer.clone();
        value["model"]["fuse_unk"] = json!(true);
        for key in [
            "ignore_merges",
            "byte_fallback",
            "continuing_subword_prefix",
            "end_of_word_suffix",
        ] {
            value["model"].as_object_mut().unwrap().remove(key);
        }
        if normalizer["type"] != "NFC" {
            value["added_tokens"][0]["normalized"] = json!(true);
        }
        for pair in value["model"]["merges"].as_array_mut().unwrap() {
            *pair = json!(format!(
                "{} {}",
                pair[0].as_str().unwrap(),
                pair[1].as_str().unwrap()
            ));
        }
        for post in [
            Value::Null,
            json!({"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true}),
            json!({
                "type": "TemplateProcessing",
                "single": [
                    {"SpecialToken": {"id": "<|im_start|>", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}}
                ],
                "pair": [{"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}],
                "special_tokens": {"<|im_start|>": {
                    "id": "<|im_start|>", "ids": [261], "tokens": ["<|im_start|>"]
                }}
            }),
        ] {
            value["post_processor"] = post;
            let tokenizer = build(&value).unwrap();
            for text in ["hello world", "e\u{301}\n123", "<|endoftext|> hello"] {
                assert_eq!(
                    tokenizer.encode(text),
                    tokenizer.encode_with_data_reference(text, &[])
                );
            }
        }
    }
}

/// With `ignore_merges`, a word that is a token is that token though its merges come to
/// others; any other word is merged as ever.
#[test]
fn a_whole_word_is_its_own_token() {
    let mut value = synthetic();
    // `hel` is merged from `he` and `l`; `elh` has no merge at all.
    let vocab = value["model"]["vocab"].as_object_mut().unwrap();
    let id = vocab.len() as u32;
    vocab.insert("elh".into(), id.into());
    for token in value["added_tokens"].as_array_mut().unwrap() {
        token["id"] = (token["id"].as_u64().unwrap() + 1).into();
    }
    for whole in [false, true] {
        value["model"]["ignore_merges"] = whole.into();
        let tokenizer = build(&value).unwrap();
        let encoded = tokenizer.encode("elh").unwrap();
        assert_eq!(encoded == [id], whole, "{encoded:?}");
        for text in ["elh", "elhh", "hel", "h", "elh<|im_end|>elh", "elh helh 1"] {
            assert_eq!(
                tokenizer.encode(text),
                tokenizer.encode_with_data_reference(text, &[]),
                "{text}"
            );
        }
    }
}

/// With `ignore_merges` a base token no merge comes to is reachable, so it is no added
/// token's.
#[test]
fn loading_refuses_an_added_token_that_is_a_whole_word() {
    let mut value = synthetic();
    let vocab = value["model"]["vocab"].as_object_mut().unwrap();
    let id = vocab.len();
    vocab.insert("elh".into(), id.into());
    let added = value["added_tokens"].as_array_mut().unwrap();
    for token in added.iter_mut() {
        token["id"] = (token["id"].as_u64().unwrap() + 1).into();
    }
    added.push(json!({
        "id": id, "content": "elh", "single_word": false,
        "lstrip": false, "rstrip": false, "normalized": false, "special": true
    }));
    assert!(build(&value).is_ok());
    value["model"]["ignore_merges"] = json!(true);
    refusal(&value, "added_tokens.id", Limits::ENCODER);
}
