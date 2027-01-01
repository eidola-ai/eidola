//! A direct engine over real attestation, on the production route: an
//! `AppCore::new` core (no plain-HTTP override, so the pipe client over the
//! direct dialer, verifying every handshake), an in-process
//! `tinfoil-shim-mock` in front of the node, and only the shim's TLS root
//! added by a test seam (`AppCore::test_trust_tls_root`).
//!
//! - **The real node**: `eidola-server-engine` in process, serving its
//!   synthetic Qwen3.5 dev model (random weights, gibberish output) on the
//!   CPU executor under a model id equal to its weights hash, as a pinned
//!   node is named. The engine's pins are overridden to the shim's launch
//!   identity (as a person pointing the client at their own deployment
//!   would), and the dev model's weights are made servable by the engine
//!   catalog's test seam: they are in no catalog.
//! - **The binding of the weights to the pin a handshake satisfied**, on the
//!   default (here: the test catalog's) pins, against the fake node of
//!   `chat_harness::engine`: weights whose pin the shim's identity is, and
//!   weights it is not.

mod chat_harness;

use std::sync::Arc;

use chat_harness::engine::{self as fake_engine, ENGINE_ID, FAKE_WEIGHTS, NodeConfig};
use eidola_app_core::AppCore;
use eidola_app_core::error::AppError;

#[path = "../../eidola-server-engine/tests/common/fixture.rs"]
mod node_fixture;

/// A shim with launch identity `(measurement, host_data)` in front of
/// `upstream_url`.
fn shim(
    core: &AppCore,
    upstream_url: &str,
    measurement: u8,
    host_data: u8,
) -> tinfoil_shim_mock::RunningShim {
    core.runtime()
        .block_on(tinfoil_shim_mock::start(tinfoil_shim_mock::ShimConfig {
            upstream_url: upstream_url.to_string(),
            listen_addr: "127.0.0.1:0".parse().expect("listen address"),
            measurement: vec![measurement; 48],
            host_data: [host_data; 32],
            cert_dir: chat_harness::shim_roots(),
            gpus: 0,
            extra_tls_names: Vec::new(),
            misbind: None,
        }))
        .expect("start the attestation shim")
}

/// A production-route core with a direct engine at `shim`, trusting the
/// shim's mock roots, its token set.
fn core_for_shim(
    dir: &tempfile::TempDir,
    catalog: eidola_app_core::direct_engine::EngineCatalog,
    rows: &'static [eidola_app_core::model_catalog::CatalogRow],
) -> AppCore {
    let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
    let core = AppCore::new(dir.path().to_path_buf(), dir.path().join("data")).expect("open core");
    core.test_set_engine_catalog(catalog);
    core.test_set_model_catalog(rows);
    core
}

fn point_at(core: &AppCore, shim: &tinfoil_shim_mock::RunningShim, token: &str) {
    core.test_trust_tls_root(shim.tls_ca_der.clone());
    fake_engine::add_engine(
        core,
        &format!("https://127.0.0.1:{}", shim.local_addr.port()),
    );
    let rt = core.runtime();
    rt.block_on(core.set_engine_token(ENGINE_ID, token.to_string()))
        .expect("set the token");
    rt.block_on(core.set_hardware_root_ca(ENGINE_ID, chat_harness::pem_certificate(&shim.ark_der)))
        .expect("trust the mock ARK");
    rt.block_on(
        core.set_hardware_intermediate_ca(ENGINE_ID, chat_harness::pem_certificate(&shim.ask_der)),
    )
    .expect("trust the mock ASK");
}

/// The JSON pin of a shim's launch identity.
fn shim_pin(measurement: u8, host_data: u8) -> String {
    serde_json::to_string(&tinfoil_verifier::AllowedMeasurement::sev_snp(
        tinfoil_verifier::SevSnpPin {
            measurement: hex::encode([measurement; 48]),
            host_data: hex::encode([host_data; 32]),
            guest_policy: format!("{:#x}", tinfoil_shim_mock::MOCK_GUEST_POLICY),
        },
    ))
    .unwrap()
}

/// **On the compiled pins, the weights a node serves must be bound to the pin
/// its handshake satisfied.** A node whose attestation is the pin of other
/// weights is refused before anything of the conversation is sent; one whose
/// attestation is its own weights' pin is answered.
#[test]
fn a_handshake_satisfying_a_pin_of_other_weights_is_refused() {
    let other: &'static str = "c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3";
    // The fake catalog binds FAKE_WEIGHTS to (0x5a, 0x6b) and `other` to
    // (0x7c, 0x8d).
    for (measurement, host_data, bound) in [(0x7c, 0x8d, false), (0x5a, 0x6b, true)] {
        let dir = tempfile::tempdir().expect("tempdir");
        let core = core_for_shim(
            &dir,
            fake_engine::engine_catalog(None, Some(other)),
            fake_engine::fake_model_catalog(),
        );
        let node = core
            .runtime()
            .block_on(fake_engine::start(NodeConfig::default()));
        let shim = shim(&core, &node.base_url, measurement, host_data);
        point_at(&core, &shim, fake_engine::FAKE_TOKEN);
        let result =
            core.runtime()
                .block_on(core.chat("hi".into(), fake_engine::engine_model(), None));
        if bound {
            let result = result.expect("its own weights' pin: answered");
            assert!(!result.content.is_empty());
            assert_eq!(node.asked().len(), 1);
        } else {
            match result {
                Err(AppError::EngineRefused {
                    refusal: eidola_app_core::EngineRefusal::UnboundPin { sha256 },
                    ..
                }) => assert_eq!(sha256, FAKE_WEIGHTS),
                other => panic!("{other:?}"),
            }
            assert!(
                node.asked().is_empty(),
                "nothing of the conversation is sent"
            );
        }
        assert!(shim.attestations() >= 1, "every connection was attested");
    }
}

/// A handshake that satisfies no pin at all is an attestation failure.
#[test]
fn a_handshake_satisfying_no_pin_is_an_attestation_failure() {
    let dir = tempfile::tempdir().expect("tempdir");
    let core = core_for_shim(
        &dir,
        fake_engine::engine_catalog(None, None),
        fake_engine::fake_model_catalog(),
    );
    let node = core
        .runtime()
        .block_on(fake_engine::start(NodeConfig::default()));
    let shim = shim(&core, &node.base_url, 0x11, 0x22);
    point_at(&core, &shim, fake_engine::FAKE_TOKEN);
    let err = core
        .runtime()
        .block_on(core.chat("hi".into(), fake_engine::engine_model(), None))
        .expect_err("refused");
    assert!(matches!(err, AppError::Attestation { .. }), "{err:?}");
    assert!(node.received().is_empty());
}

/// A dev model the real node serves, built under the target directory as the
/// node's own tests build it.
struct DevModel {
    tag: &'static str,
    /// As the engine catalog spells it.
    architecture: &'static str,
    build: fn(&std::path::Path) -> std::io::Result<()>,
}

const QWEN35: DevModel = DevModel {
    tag: "qwen35-dev",
    architecture: "Qwen35Dense2B",
    build: node_fixture::ensure_qwen35_dev_model,
};

/// One whose prompt format continues an answer.
const DEEPSEEK: DevModel = DevModel {
    tag: "deepseek-dev",
    architecture: "DeepSeekV41Flash",
    build: node_fixture::ensure_deepseek_dev_model,
};

/// The real node, serving a dev model under its weights hash, in process.
struct RealNode {
    hash: &'static str,
    base_url: String,
    _engine: eidola_server_engine::worker::EngineHandle,
    task: tokio::task::JoinHandle<()>,
}

impl Drop for RealNode {
    fn drop(&mut self) {
        self.task.abort();
    }
}

const NODE_TOKEN: &str = "direct-engine-test-token";

/// `model` on the real node behind an attesting shim, and a core that reaches it
/// as its direct engine and trusts the shim's launch identity.
fn served(
    model: &DevModel,
) -> (
    AppCore,
    RealNode,
    tinfoil_shim_mock::RunningShim,
    tempfile::TempDir,
) {
    let weights =
        std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("direct-{}", model.tag));
    (model.build)(&weights).expect("build the dev model");
    let hash: &'static str = Box::leak(node_fixture::weights_hash_of(&weights).into_boxed_str());
    let rows: &'static [eidola_app_core::model_catalog::CatalogRow] =
        Box::leak(Box::new([eidola_app_core::model_catalog::CatalogRow {
            sha256: hash,
            tags: Box::leak(Box::new([model.tag])),
            name: "A dev model",
            repo: "dev/dev",
            revision: "0000000000000000000000000000000000000000",
            files: &[],
            lifecycle: eidola_app_core::model_catalog::Lifecycle::Current,
        }]));
    let catalog = eidola_app_core::direct_engine::EngineCatalog {
        models: vec![eidola_app_core::direct_engine::EngineModel {
            sha256: hash,
            architecture: model.architecture,
            context_length: 1_024,
            max_output_tokens: Some(16),
            output_budget_class: "standard",
            tool_calling: false,
            reasoning: false,
            input_modalities: &["text"],
            output_modalities: &["text"],
            prompt_cache: Some(eidola_app_core::direct_engine::EnginePromptCache {
                idle_ttl_secs: 900,
                max_age_secs: 7_200,
            }),
        }],
        pins: Vec::new(),
    };
    let dir = tempfile::tempdir().expect("tempdir");
    let core = core_for_shim(&dir, catalog, rows);
    let node = real_node(&core, &weights, hash);
    let shim = shim(&core, &node.base_url, 0x31, 0x42);
    point_at(&core, &shim, NODE_TOKEN);
    let added = core
        .runtime()
        .block_on(core.trust_engine_pin(ENGINE_ID, shim_pin(0x31, 0x42)))
        .expect("trust the deployment's own pin");
    assert!(added);
    (core, node, shim, dir)
}

fn real_node(core: &AppCore, dir: &std::path::Path, hash: &'static str) -> RealNode {
    use eidola_server_engine::config::{Config, ExecutorKind, WeightsStorage, env};
    let map: std::collections::HashMap<&str, String> = std::collections::HashMap::from([
        (env::MODEL_ID, hash.to_string()),
        (env::WEIGHTS_DIR, dir.display().to_string()),
        (env::WEIGHTS_SHA256, hash.to_string()),
        (env::WEIGHTS_STORAGE, "dev-writable".into()),
        (env::GATEWAY_TOKEN, NODE_TOKEN.to_string()),
        (env::EXECUTOR, "cpu".into()),
        (env::BIND_ADDR, "127.0.0.1:0".into()),
        (env::KV_BLOCK_SIZE, "16".into()),
        (env::KV_BLOCKS, "256".into()),
        (env::MAX_MODEL_LEN, "1024".into()),
        (env::MAX_SEQS, "4".into()),
        (env::MAX_BATCHED_TOKENS, "256".into()),
        (env::MAX_PREFILL_CHUNK, "256".into()),
        (env::DRAFT_TOKENS, "2".into()),
        (env::MAX_REQUESTS, "8".into()),
        (env::PREFIX_CACHE, "true".into()),
        (env::CACHE_IDLE_TTL_SECS, "900".into()),
        (env::CACHE_MAX_AGE_SECS, "7200".into()),
        (env::KV_HOST_BYTES, "0".into()),
    ]);
    let config = Config::from_lookup(|k| map.get(k).cloned()).expect("a valid node config");
    let model = eidola_server_engine::model::LoadedModel::load(
        dir,
        hash,
        WeightsStorage::DevWritable,
        ExecutorKind::Cpu,
    )
    .expect("load the dev model");
    let node = eidola_server_engine::start(config, Arc::new(model)).expect("start the node");
    let listener = core
        .runtime()
        .block_on(tokio::net::TcpListener::bind("127.0.0.1:0"))
        .expect("bind");
    let base_url = format!("http://{}", listener.local_addr().unwrap());
    let router = node.router;
    let stopped = node.engine_stopped;
    let drain = node.drain;
    let task = core.runtime().spawn(async move {
        let _ =
            eidola_server_engine::serve(listener, router, stopped, drain, std::future::pending())
                .await;
    });
    RealNode {
        hash,
        base_url,
        _engine: node.engine,
        task,
    }
}

/// **The real node, directly, over real attestation**: a turn is discovered,
/// sent and read end to end against `eidola-server-engine` itself (its
/// strict parser, its framed stream, its bearer and weights checks), its
/// weights recorded, and every connection it rode attested by the shim.
#[test]
fn a_turn_on_the_real_node_is_answered_directly() {
    let (core, node, shim, _dir) = served(&QWEN35);
    let hash = node.hash;

    let models = core
        .runtime()
        .block_on(core.backend_models(ENGINE_ID.into()))
        .expect("the node's model");
    assert_eq!(models.len(), 1);
    assert_eq!(models[0].id, format!("qwen35-dev@{ENGINE_ID}"));
    assert_eq!(models[0].sha256.as_deref(), Some(hash));

    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    let (result, streamed) = core.runtime().block_on(async {
        let chat = core.chat_stream("hello".into(), models[0].id.clone(), None, tx);
        let collect = async {
            let mut rx = rx;
            let mut content = String::new();
            while let Some(ev) = rx.recv().await {
                if let eidola_app_core::ChatStreamEvent::ContentDelta(t) = ev {
                    content.push_str(&t);
                }
            }
            content
        };
        tokio::join!(chat, collect)
    });
    let result = result.expect("the real node answers");
    assert_eq!(result.content, streamed);
    assert!(result.output_tokens.is_some_and(|t| t > 0));
    assert_eq!(result.credits_charged, 0);
    let actions = core
        .runtime()
        .block_on(core.test_space_actions(result.space_id.clone()))
        .expect("actions");
    assert!(
        actions
            .iter()
            .filter(|a| a.action_type == eidola_app_core::ActionType::Inference)
            .all(|a| a.model_sha256.as_deref() == Some(hash)),
        "the answer records the weights it came from"
    );
    // A second turn of the lineage, under the key the pin's prefix cache
    // allows, is answered too.
    core.runtime()
        .block_on(core.chat(
            "again".into(),
            models[0].id.clone(),
            Some(result.space_id.clone()),
        ))
        .expect("the second turn");
    assert!(shim.attestations() >= 1);
    let requests = core
        .runtime()
        .block_on(core.list_requests(10, 0))
        .expect("the Record");
    let path = chat_harness::items::PATH;
    assert_eq!(requests.iter().filter(|r| r.path == path).count(), 2);
    assert!(
        requests
            .iter()
            .filter(|r| r.path == path)
            .all(|r| r.attestation_hash.is_some() && r.response_status == Some(200)),
        "every chat request rode an attested connection: {requests:?}"
    );
}

/// **A cut-off answer is gone on with by the node that wrote it**: the second
/// request sends its item back `incomplete`, and the node's answer is the rest
/// of it, its text before kept as it was.
#[test]
fn the_real_node_continues_its_own_answer() {
    let (core, node, _shim, _dir) = served(&DEEPSEEK);
    let model = format!("{}@{ENGINE_ID}", DEEPSEEK.tag);
    // What random weights say is arbitrary, and where it stopped is not always
    // a place its text comes back to: ask until it is.
    let cut = (0..40)
        .map(|n| {
            core.runtime()
                .block_on(core.chat(format!("question {n}"), model.clone(), None))
                .expect("the real node answers")
        })
        .find(|answer| answer.truncated && answer.continuable)
        .expect("an answer that stopped where it can be continued");
    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
    let id = cut.response_action_id.clone().unwrap();
    let whole = core
        .runtime()
        .block_on(core.continue_stream(id, tx))
        .expect("the same node goes on with it");
    assert!(
        whole.content.starts_with(&cut.content),
        "{:?} then {:?}",
        cut.content,
        whole.content
    );
    let rows = core
        .runtime()
        .block_on(core.list_requests(1, 0))
        .expect("the Record");
    assert_eq!(rows[0].path, chat_harness::items::PATH);
    assert_eq!(rows[0].response_status, Some(200));
    let detail = core
        .runtime()
        .block_on(core.request_detail(rows[0].id.clone()))
        .unwrap()
        .expect("the row");
    let body: serde_json::Value =
        serde_json::from_slice(&detail.request_body.expect("a body")).unwrap();
    assert_eq!(body["model"], node.hash);
    // The prompt opened the reasoning, and random weights never close it.
    let last = body["input"].as_array().unwrap().last().unwrap();
    assert_eq!(last["type"], "reasoning", "{body}");
    assert_eq!(last["status"], "incomplete", "{body}");
    assert!(!last["content"].as_str().unwrap().is_empty(), "{body}");
    assert!(whole.output_tokens.is_some_and(|n| n > 0), "{whole:?}");
}
