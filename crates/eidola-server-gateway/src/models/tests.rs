//! The model catalog's format and its build-time checks
//! (`eidola_common::model_catalog`, the reader `build.rs` runs) over fixture
//! files, and the gateway's resolution of references.

use eidola_common::architecture::Architecture;
use eidola_common::test_fixtures::{edit, edit_all};

use super::{CatalogRow, ModelRefError, ModelReference};
use eidola_common::model_catalog::{self as file, Lifecycle, PinView, Row};

const FIXTURE_PATH: &str = "models/fixture-family/flash.toml";
const FIXTURE: &str = include_str!("../../tests/fixtures/models/fixture-family/flash.toml");
const FIXTURE_SHA: &str = "a13d92b1d4bdf20dcffe052429ac50ca86b8423b8cea5682ae55f90b286072cf";

fn parse(text: &str) -> Result<Row, String> {
    file::parse(FIXTURE_PATH, text.as_bytes())
}

/// The cached-input rate a row sells, if it sells one.
fn cached_rate(row: &Row) -> Option<f64> {
    match row.price {
        file::Price::PerToken {
            cached_input_per_m, ..
        } => cached_input_per_m,
        file::Price::PerRequest { .. } => None,
    }
}

fn prompt_tiers(row: &Row) -> &[file::PromptTier] {
    match &row.price {
        file::Price::PerToken { prompt_tiers, .. } => prompt_tiers,
        file::Price::PerRequest { .. } => &[],
    }
}

fn fixture() -> Row {
    parse(FIXTURE).unwrap()
}

/// A second, distinct row: the fixture with one shard's hash changed and the
/// aggregate recomputed.
fn other_row(tags: &[&str]) -> Row {
    let mut row = fixture();
    row.sha256 = "b".repeat(64);
    row.path = "models/fixture-family/other.toml".into();
    row.tags = tags.iter().map(|t| (*t).to_string()).collect();
    row
}

#[test]
fn the_fixture_parses_whole() {
    let row = fixture();
    assert_eq!(row.sha256, FIXTURE_SHA);
    assert_eq!(row.architecture, Architecture::MimoV26Flash);
    assert_eq!(row.tags, ["fixture-flash", "fixture-latest"]);
    assert_eq!(row.repo, "example/fixture-flash");
    assert_eq!(row.files.len(), 7);
    assert!(
        row.files
            .windows(2)
            .all(|w| w[0].path.as_bytes() < w[1].path.as_bytes())
    );
    assert_eq!(row.context_length, 1_048_576);
    assert_eq!(row.max_output_tokens, Some(32_768));
    assert_eq!(
        row.price,
        file::Price::PerToken {
            input_per_m: 1.80,
            output_per_m: 5.75,
            cached_input_per_m: Some(0.45),
            prompt_tiers: vec![],
        }
    );
    assert_eq!(row.lifecycle, Lifecycle::Current);
}

/// The manifest's aggregate is the row's hash: the SHA-256 of
/// `<sha256>␠␠<path>\n` over the files sorted by path, exactly what the
/// engine computes over its weights directory and `sha256sum | sha256sum`
/// reproduces.
#[test]
fn the_hash_is_the_manifests_aggregate() {
    use sha2::{Digest, Sha256};
    let row = fixture();
    let manifest: String = row
        .files
        .iter()
        .map(|f| format!("{}  {}\n", f.sha256, f.path))
        .collect();
    let aggregate: String = Sha256::digest(manifest.as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(aggregate, row.sha256);

    // Change one file's hash, or its name, and the aggregate no longer
    // matches; the build refuses.
    let first_file_sha = &row.files[0].sha256;
    let edited = edit(FIXTURE, first_file_sha, &"0".repeat(64));
    assert!(
        parse(&edited)
            .unwrap_err()
            .contains("manifest of files hashes to")
    );
    let wrong = edit(FIXTURE, FIXTURE_SHA, &"0".repeat(64));
    assert!(
        parse(&wrong)
            .unwrap_err()
            .contains("manifest of files hashes to")
    );
    // Sizes are published for checking a download, and are not hashed.
    let resized = edit_all(FIXTURE, "size = 9\n", "size = 10\n");
    assert!(parse(&resized).is_ok());
}

/// The fixture's files exist (`tests/fixtures/models/fixture-family/weights/`)
/// and hash, one by one and in aggregate, to what the row says: the same
/// directory `scripts/test-weights-hash.sh` runs the standalone recompute
/// script over, so the script and this code are held to one hash.
#[test]
fn the_fixtures_weights_directory_hashes_to_its_row() {
    use sha2::{Digest, Sha256};
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/models/fixture-family/weights");
    let row = fixture();
    let mut on_disk: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    on_disk.sort();
    let mut listed: Vec<String> = row.files.iter().map(|f| f.path.clone()).collect();
    listed.sort();
    assert_eq!(on_disk, listed);
    let hex = |bytes: &[u8]| -> String { bytes.iter().map(|b| format!("{b:02x}")).collect() };
    let mut manifest = String::new();
    for file in &row.files {
        let bytes = std::fs::read(dir.join(&file.path)).unwrap();
        assert_eq!(bytes.len() as u64, file.size, "{}", file.path);
        assert_eq!(hex(&Sha256::digest(&bytes)), file.sha256, "{}", file.path);
        manifest.push_str(&format!("{}  {}\n", file.sha256, file.path));
    }
    assert_eq!(hex(&Sha256::digest(manifest.as_bytes())), FIXTURE_SHA);
}

#[test]
fn the_file_set_is_what_the_engine_hashes() {
    // A file the engine does not read.
    let readme = format!(
        "{FIXTURE}\n[[files]]\npath = \"README.md\"\nsize = 1\nsha256 = \"{}\"\n",
        "1".repeat(64)
    );
    assert!(parse(&readme).unwrap_err().contains("README.md"));
    // A required file missing.
    let start = FIXTURE
        .find("[[files]]\npath = \"tokenizer.json\"")
        .unwrap();
    let end = start + FIXTURE[start..].find("\n\n").unwrap();
    let without = format!("{}{}", &FIXTURE[..start], &FIXTURE[end + 2..]);
    assert!(
        parse(&without)
            .unwrap_err()
            .contains("tokenizer.json is missing")
    );
}

#[test]
fn only_an_implemented_architecture_may_be_named() {
    let pro = edit(FIXTURE, "\"MimoV26Flash\"", "\"MimoV26Pro\"");
    assert!(parse(&pro).unwrap_err().contains("not implemented"));
    let unknown = edit(FIXTURE, "\"MimoV26Flash\"", "\"Llama\"");
    assert!(
        parse(&unknown)
            .unwrap_err()
            .contains("not one the engine knows")
    );
}

#[test]
fn tags_are_plain_names() {
    for bad in [
        "has@at",
        "has:colon",
        "has space",
        "",
        "a/b",
        &"x".repeat(65),
    ] {
        let text = edit(FIXTURE, "\"fixture-latest\"", &format!("{bad:?}"));
        assert!(parse(&text).unwrap_err().contains("tag"), "{bad:?}");
    }
    for good in ["A.b_c-9", "mimo-v2.6-flash", &"x".repeat(64)] {
        let text = edit(FIXTURE, "\"fixture-latest\"", &format!("{good:?}"));
        assert!(parse(&text).is_ok(), "{good:?}");
    }
    let twice = edit(FIXTURE, "\"fixture-latest\"", "\"fixture-flash\"");
    assert!(parse(&twice).unwrap_err().contains("listed twice"));
}

#[test]
fn the_shape_is_strict() {
    let unknown_top = format!("extra = 1\n{FIXTURE}");
    assert!(parse(&unknown_top).is_err());
    let unknown_nested = edit(FIXTURE, "[price]\n", "[price]\ndiscount = 0.5\n");
    assert!(parse(&unknown_nested).is_err());
    let repeated = edit(FIXTURE, "[price]\n", "[price]\ninput_per_m = 2.0\n");
    assert!(parse(&repeated).is_err());
    // TOML integers only, as sizes and limits are.
    let float_size = edit_all(FIXTURE, "size = 9\n", "size = 9.0\n");
    assert!(parse(&float_size).is_err());
}

#[test]
fn display_capabilities_and_price_are_complete() {
    let no_name = edit(FIXTURE, "name = \"Fixture Flash\"", "name = \" \"");
    assert!(parse(&no_name).is_err());
    let no_window = edit(FIXTURE, "context_length = 1048576", "context_length = 0");
    assert!(parse(&no_window).is_err());
    let ceiling = edit(
        FIXTURE,
        "max_output_tokens = 32768",
        "max_output_tokens = 1048576",
    );
    assert!(parse(&ceiling).unwrap_err().contains("max_output_tokens"));
    // No higher than a node generates for one request, so a held request is served whole.
    let most = eidola_common::engine_protocol::MAX_COMPLETION_TOKENS;
    let at_most = edit(
        FIXTURE,
        "max_output_tokens = 32768",
        &format!("max_output_tokens = {most}"),
    );
    assert!(parse(&at_most).is_ok());
    let past = edit(
        FIXTURE,
        "max_output_tokens = 32768",
        &format!("max_output_tokens = {}", most + 1),
    );
    assert!(
        parse(&past)
            .unwrap_err()
            .contains("the most a node generates")
    );
    // A token-priced row's completion is held at a ceiling no higher than
    // the one it declares, so it must declare one; a per-request row's price
    // does not depend on it.
    let undeclared = edit(FIXTURE, "max_output_tokens = 32768\n", "");
    assert_ne!(undeclared, FIXTURE);
    assert!(
        parse(&undeclared)
            .unwrap_err()
            .contains("token-priced row declares capabilities.max_output_tokens")
    );
    let flat_undeclared = edit(
        &undeclared,
        "input_per_m = 1.80\noutput_per_m = 5.75\ncached_input_per_m = 0.45",
        "per_request = 0.01",
    );
    assert_ne!(flat_undeclared, undeclared);
    assert_eq!(parse(&flat_undeclared).unwrap().max_output_tokens, None);
    let no_text = edit(
        FIXTURE,
        "input_modalities = [\"text\"]",
        "input_modalities = [\"image\"]",
    );
    assert!(parse(&no_text).unwrap_err().contains("must include text"));
    let unknown_modality = edit(
        FIXTURE,
        "input_modalities = [\"text\"]",
        "input_modalities = [\"text\", \"video\"]",
    );
    assert!(parse(&unknown_modality).is_err());
    let class = edit(FIXTURE, "\"reasoning\"\n", "\"extended\"\n");
    assert!(parse(&class).unwrap_err().contains("output_budget_class"));
    let negative = edit(FIXTURE, "input_per_m = 1.80", "input_per_m = -1.0");
    assert!(parse(&negative).unwrap_err().contains("price"));
    let both = edit(FIXTURE, "[price]\n", "[price]\nper_request = 0.01\n");
    assert!(parse(&both).unwrap_err().contains("price"));
    let per_request = edit(
        FIXTURE,
        "input_per_m = 1.80\noutput_per_m = 5.75\ncached_input_per_m = 0.45",
        "per_request = 0.01",
    );
    assert_eq!(
        parse(&per_request).unwrap().price,
        file::Price::PerRequest { usd: 0.01 }
    );
    // A cached rate sits beside a per-token price, at most its input price.
    let uncached = edit(FIXTURE, "cached_input_per_m = 0.45\n", "");
    assert_eq!(cached_rate(&parse(&uncached).unwrap()), None);
    let above = edit(
        FIXTURE,
        "cached_input_per_m = 0.45",
        "cached_input_per_m = 1.81",
    );
    assert!(parse(&above).unwrap_err().contains("cached_input_per_m"));
    let at_input = edit(
        FIXTURE,
        "cached_input_per_m = 0.45",
        "cached_input_per_m = 1.80",
    );
    assert_eq!(cached_rate(&parse(&at_input).unwrap()), Some(1.80));
    let negative_cached = edit(
        FIXTURE,
        "cached_input_per_m = 0.45",
        "cached_input_per_m = -0.1",
    );
    assert!(parse(&negative_cached).is_err());
    let cached_per_request = edit(
        FIXTURE,
        "input_per_m = 1.80\noutput_per_m = 5.75",
        "per_request = 0.01",
    );
    assert!(
        parse(&cached_per_request)
            .unwrap_err()
            .contains("cached_input_per_m")
    );
    let bad_repo = edit(FIXTURE, "example/fixture-flash", "fixture-flash");
    assert!(parse(&bad_repo).unwrap_err().contains("source.repo"));
    let bad_revision = edit(FIXTURE, &"4".repeat(40), &"4".repeat(39));
    assert!(
        parse(&bad_revision)
            .unwrap_err()
            .contains("source.revision")
    );
}

#[test]
fn the_lifecycle_is_consistent() {
    let status = |s: &str| edit(FIXTURE, "status = \"current\"", s);
    assert_eq!(
        parse(&status(
            "status = \"deprecated\"\nretire_after = \"2027-02-28\""
        ))
        .unwrap()
        .lifecycle,
        Lifecycle::Deprecated {
            retire_after: "2027-02-28".into()
        }
    );
    assert!(parse(&status("status = \"deprecated\"")).is_err());
    assert!(
        parse(&status(
            "status = \"deprecated\"\nretire_after = \"2027-02-29\""
        ))
        .is_err()
    );
    assert!(
        parse(&status(
            "status = \"deprecated\"\nretire_after = \"2028-02-29\""
        ))
        .is_ok()
    );
    assert!(
        parse(&status(
            "status = \"current\"\nretire_after = \"2027-01-01\""
        ))
        .is_err()
    );
    assert_eq!(
        parse(&status("status = \"retired\"")).unwrap().lifecycle,
        Lifecycle::Retired { retire_after: None }
    );
    assert!(parse(&status("status = \"sunset\"")).is_err());
    for bad in [
        "2027-1-01",
        "2027-13-01",
        "2027-00-10",
        "27-01-01",
        "2027/01/01",
    ] {
        assert!(!file::is_date(bad), "{bad}");
    }
}

#[test]
fn a_catalog_file_lives_at_family_and_label() {
    assert!(file::is_catalog_path("models/mimo-v2.6-flash/base.toml"));
    for bad in [
        "models/flash.toml",
        "models/Mimo/base.toml",
        "models/mimo/base.json",
        "models/mimo/sub/base.toml",
        "other/mimo/base.toml",
        "models/mimo/.toml",
    ] {
        assert!(!file::is_catalog_path(bad), "{bad}");
        assert!(file::parse(bad, FIXTURE.as_bytes()).is_err(), "{bad}");
    }
}

/// Across files: a hash is described once, and a tag names exactly one hash.
#[test]
fn each_tag_names_one_hash_and_each_hash_one_row() {
    let row = fixture();
    assert!(file::check_catalog(&[row.clone(), other_row(&["other"])]).is_ok());
    let err =
        file::check_catalog(&[row.clone(), other_row(&["other", "fixture-latest"])]).unwrap_err();
    assert!(
        err.contains("fixture-latest") && err.contains("exactly one hash"),
        "{err}"
    );
    let mut same_hash = other_row(&["other"]);
    same_hash.sha256 = row.sha256.clone();
    assert!(
        file::check_catalog(&[row, same_hash])
            .unwrap_err()
            .contains("listed once")
    );
}

/// Rows and engine pins bind one to one by hash.
#[test]
fn rows_and_pins_bind_one_to_one() {
    let row = fixture();
    let pin = PinView {
        sha256: FIXTURE_SHA,
        architecture: Some(Architecture::MimoV26Flash),
        repo: "example/fixture-flash",
        revision: "4444444444444444444444444444444444444444",
        prompt_cache: true,
    };
    assert!(file::check_binding(&[], &[]).is_ok());
    assert!(file::check_binding(std::slice::from_ref(&row), &[pin]).is_ok());

    // A served row without its pin; a pin without a row.
    assert!(
        file::check_binding(std::slice::from_ref(&row), &[])
            .unwrap_err()
            .contains("pins no deployment")
    );
    assert!(
        file::check_binding(&[], &[pin])
            .unwrap_err()
            .contains("no served row")
    );
    // A retired row is not pinned, and a pin cannot be for one.
    let mut retired = row.clone();
    retired.lifecycle = Lifecycle::Retired { retire_after: None };
    assert!(file::check_binding(std::slice::from_ref(&retired), &[]).is_ok());
    assert!(
        file::check_binding(std::slice::from_ref(&retired), &[pin])
            .unwrap_err()
            .contains("retired")
    );
    // The pin's sidecar and the row agree on architecture and source.
    let other_arch = PinView {
        architecture: Some(Architecture::MimoV26Pro),
        ..pin
    };
    assert!(
        file::check_binding(std::slice::from_ref(&row), &[other_arch])
            .unwrap_err()
            .contains("deployment.json")
    );
    // A reader whose pins state no architecture binds the hash and source.
    let unstated = PinView {
        architecture: None,
        ..pin
    };
    assert!(file::check_binding(std::slice::from_ref(&row), &[unstated]).is_ok());
    let other_source = PinView {
        revision: "5555555555555555555555555555555555555555",
        ..pin
    };
    assert!(
        file::check_binding(std::slice::from_ref(&row), &[other_source])
            .unwrap_err()
            .contains("source")
    );
    // A cached-input price on weights whose deployments keep no prompt
    // cache; without the price, such weights bind.
    let uncached = PinView {
        prompt_cache: false,
        ..pin
    };
    assert!(cached_rate(&row).is_some());
    assert!(
        file::check_binding(std::slice::from_ref(&row), &[uncached])
            .unwrap_err()
            .contains("no prompt cache")
    );
    let mut unpriced = row.clone();
    let file::Price::PerToken {
        cached_input_per_m, ..
    } = &mut unpriced.price
    else {
        panic!("the fixture is priced per token")
    };
    *cached_input_per_m = None;
    assert!(file::check_binding(std::slice::from_ref(&unpriced), &[uncached]).is_ok());
}

/// The committed catalog is what `build.rs` checked: every row's hash is
/// its manifest's aggregate, and its tags parse as references.
#[test]
fn the_compiled_catalog_holds_its_invariants() {
    use eidola_common::prompt_rules::{Thinks, default_thinking};
    for row in super::MODEL_CATALOG {
        assert!(row.architecture.is_implemented(), "{}", row.sha256);
        for tag in row.tags {
            assert_eq!(
                ModelReference::parse(tag),
                Ok(ModelReference::Follow { tag })
            );
        }
    }
    let qwen35 = super::MODEL_CATALOG
        .iter()
        .find(|row| row.tags.contains(&"qwen3.5-2b"))
        .expect("qwen3.5-2b is in the compiled catalog");
    assert!(qwen35.reasoning);
    assert_eq!(
        qwen35.output_budget_class,
        crate::types::OutputBudgetClass::Standard
    );
    assert_eq!(
        default_thinking(qwen35.architecture.prompt_format()),
        Thinks::Off
    );
}

/// The typed refusals: a fixed message each, never the reference.
#[test]
fn refusals_are_typed_and_say_nothing_of_the_reference() {
    for (e, status, kind) in [
        (ModelRefError::Malformed, 400, "invalid_model_reference"),
        (ModelRefError::Unknown, 404, "model_not_found"),
        (ModelRefError::Retired, 410, "model_retired"),
    ] {
        assert_eq!((e.status(), e.error_type()), (status, kind));
        let server = crate::error::ServerError::ModelReference(e);
        assert_eq!(server.status_code().as_u16(), status);
        assert_eq!(server.to_error_response().error.error_type, kind);
    }
}

const ROWS: &[CatalogRow] = &[
    CatalogRow {
        tags: &["flash", "flash-latest"],
        ..crate::backend::tests::FIXTURE_CATALOG[0]
    },
    CatalogRow {
        tags: &["flash-previous"],
        ..crate::backend::tests::FIXTURE_CATALOG[1]
    },
    CatalogRow {
        tags: &["gone"],
        ..crate::backend::tests::FIXTURE_CATALOG[2]
    },
];

/// The resolution rule: a bare tag follows; in a reference with a digest
/// the digest is authoritative and the tag only a label; a retired row is
/// refused however it is named.
#[test]
fn references_resolve_by_the_documented_rule() {
    let current = ROWS[0].sha256;
    let previous = ROWS[1].sha256;
    let gone = ROWS[2].sha256;
    let resolve = |r: &str| super::resolve(ROWS, r).map(|(row, echo)| (row.sha256, echo));

    assert_eq!(
        resolve("flash-latest"),
        Ok((current, format!("flash-latest@sha256:{current}")))
    );
    assert_eq!(
        resolve(&format!("flash@sha256:{current}")),
        Ok((current, format!("flash@sha256:{current}")))
    );
    // The tag resolves elsewhere now, or never named that hash at all: the
    // digest decides, and the tag is echoed as the client sent it.
    assert_eq!(
        resolve(&format!("flash@sha256:{previous}")),
        Ok((previous, format!("flash@sha256:{previous}")))
    );
    assert_eq!(
        resolve(&format!("nothing@sha256:{current}")),
        Ok((current, format!("nothing@sha256:{current}")))
    );
    assert_eq!(
        resolve(&format!("sha256:{previous}")),
        Ok((previous, format!("sha256:{previous}")))
    );
    // Retired, by tag, pin or hash.
    assert_eq!(resolve("gone"), Err(ModelRefError::Retired));
    assert_eq!(
        resolve(&format!("gone@sha256:{gone}")),
        Err(ModelRefError::Retired)
    );
    assert_eq!(
        resolve(&format!("sha256:{gone}")),
        Err(ModelRefError::Retired)
    );
    // Unknown.
    assert_eq!(resolve("nothing"), Err(ModelRefError::Unknown));
    assert_eq!(
        resolve(&format!("flash@sha256:{}", "e".repeat(64))),
        Err(ModelRefError::Unknown)
    );
    // A label past the tag bound is malformed, so an echo stays bounded.
    assert_eq!(
        resolve(&format!("{}@sha256:{current}", "x".repeat(65))),
        Err(ModelRefError::Malformed)
    );
    assert_eq!(
        resolve(&format!("sha256:{}", "e".repeat(64))),
        Err(ModelRefError::Unknown)
    );
    assert_eq!(resolve("bad@ref"), Err(ModelRefError::Malformed));
}

#[test]
fn a_listed_id_never_holds_an_at_sign() {
    for row in ROWS {
        assert!(!row.list_id().contains('@'));
        assert!(row.pinned_reference().ends_with(row.sha256));
    }
    let untagged = CatalogRow {
        tags: &[],
        ..ROWS[0]
    };
    assert_eq!(untagged.list_id(), format!("sha256:{}", ROWS[0].sha256));
    assert_eq!(
        untagged.pinned_reference(),
        format!("sha256:{}", ROWS[0].sha256)
    );
}

/// Catalog ceilings fit the node's per-request generation cap, even in a larger window.
#[test]
fn output_ceiling_fits_the_node_generation_cap() {
    let most = eidola_common::engine_protocol::MAX_COMPLETION_TOKENS;
    let at_most = edit(
        FIXTURE,
        "max_output_tokens = 32768",
        &format!("max_output_tokens = {most}"),
    );
    assert!(parse(&at_most).is_ok());
    let past = edit(
        FIXTURE,
        "max_output_tokens = 32768",
        &format!("max_output_tokens = {}", most + 1),
    );
    assert!(
        parse(&past)
            .unwrap_err()
            .contains("the most a node generates")
    );
}

fn with_tiers(thresholds: &[u64]) -> String {
    let tiers: String = thresholds.iter().map(|threshold| format!(
        "\n[[price.prompt_tiers]]\nprompt_tokens_gte = {threshold}\ninput_per_m = 3.6\ncached_input_per_m = 0.9\noutput_per_m = 11.5\n"
    )).collect();
    edit(FIXTURE, "[lifecycle]", &format!("{tiers}\n[lifecycle]"))
}

#[test]
fn prompt_tiers_are_complete_bounded_and_strictly_ordered() {
    assert!(prompt_tiers(&fixture()).is_empty());
    for thresholds in [vec![1], vec![200_001, 1_048_576]] {
        let row = parse(&with_tiers(&thresholds)).unwrap();
        assert_eq!(
            prompt_tiers(&row)
                .iter()
                .map(|t| t.prompt_tokens_gte)
                .collect::<Vec<_>>(),
            thresholds
        );
        assert_eq!(prompt_tiers(&row)[0].cached_input_per_m, Some(0.9));
    }
    for thresholds in [&[0][..], &[1_048_577], &[100, 100], &[200, 100], &[1, 2, 3]] {
        assert!(
            parse(&with_tiers(thresholds))
                .unwrap_err()
                .contains("prompt_tiers")
        );
    }
    let valid = with_tiers(&[200_001, 262_145]);
    for field in [
        "input_per_m = 3.6",
        "cached_input_per_m = 0.9",
        "output_per_m = 11.5",
    ] {
        let key = field.split(" = ").next().unwrap();
        for invalid in ["-0.1", "nan", "inf", "-inf"] {
            assert!(parse(&edit_all(&valid, field, &format!("{key} = {invalid}"))).is_err());
        }
        assert!(parse(&edit_all(&valid, &format!("{field}\n"), "")).is_err());
    }
    assert!(
        parse(&edit_all(
            &valid,
            "cached_input_per_m = 0.9",
            "cached_input_per_m = 3.7"
        ))
        .is_err()
    );
    assert!(
        parse(&edit(
            &valid,
            "prompt_tokens_gte = 200001",
            "prompt_tokens_gte = -1"
        ))
        .is_err()
    );
    assert!(
        parse(&edit(
            &valid,
            "prompt_tokens_gte = 200001",
            "prompt_tokens_gte = 1.5"
        ))
        .is_err()
    );
    assert!(
        parse(&edit_all(
            &valid,
            "input_per_m = 3.6",
            "input_per_m = 3.6\nunknown = 1"
        ))
        .is_err()
    );
    assert!(
        parse(&edit(
            &valid,
            "input_per_m = 1.80\noutput_per_m = 5.75\ncached_input_per_m = 0.45",
            "per_request = 1.0"
        ))
        .is_err()
    );
    // A model without cached pricing has none in any tier.
    let uncached = edit(&valid, "cached_input_per_m = 0.45\n", "");
    let uncached = edit_all(&uncached, "cached_input_per_m = 0.9\n", "");
    assert!(parse(&uncached).is_ok());
    assert!(parse(&edit(&valid, "cached_input_per_m = 0.45\n", "")).is_err());
    let mut zero = valid;
    for price in [
        "input_per_m = 3.6",
        "cached_input_per_m = 0.9",
        "output_per_m = 11.5",
    ] {
        let key = price.split(" = ").next().unwrap();
        zero = edit_all(&zero, price, &format!("{key} = 0.0"));
    }
    assert!(parse(&zero).is_ok());
}
