//! The complete local development path, on an isolated disposable profile.
use eidola_app_core::tools::EchoTool;
use eidola_app_core::{ActionType, AppCore, changes::Change};
use rustls::pki_types::{CertificateDer, pem::PemObject};

pub fn paid_turn() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let certs = root.join(".dev-certs");
    let dir = tempfile::tempdir().unwrap();
    let core = AppCore::new(dir.path().join("config"), dir.path().join("data")).unwrap();
    core.test_trust_tls_root(
        CertificateDer::from_pem_file(certs.join("tls-ca.pem"))
            .unwrap()
            .to_vec(),
    );
    let rt = core.runtime();
    rt.block_on(core.set_base_url("eidola", "https://localhost:8443".into()))
        .unwrap();
    rt.block_on(core.trust_measurement(
        "eidola",
        std::env::var("DEV_MEASUREMENT").unwrap_or_else(|_| "00".repeat(48)),
        "00".repeat(32),
        "0x30133".into(),
    ))
    .unwrap();
    rt.block_on(core.set_hardware_root_ca(
        "eidola",
        std::fs::read_to_string(certs.join("ark.pem")).unwrap(),
    ))
    .unwrap();
    rt.block_on(core.set_hardware_intermediate_ca(
        "eidola",
        std::fs::read_to_string(certs.join("ask.pem")).unwrap(),
    ))
    .unwrap();
    let terms = rt.block_on(core.current_terms("eidola")).unwrap();
    assert!(
        terms.is_empty(),
        "this test is only for the disposable local stack"
    );
    let account = rt.block_on(core.account_create("eidola", vec![])).unwrap();
    let funded = std::process::Command::new(root.join("scripts/dev-credit.sh"))
        .args([&account.id, "1000000"])
        .output()
        .unwrap();
    assert!(
        funded.status.success(),
        "{}",
        String::from_utf8_lossy(&funded.stderr)
    );
    assert_eq!(
        rt.block_on(core.account_balances("eidola"))
            .unwrap()
            .available,
        1_000_000
    );
    let mut changes = core.subscribe_changes();
    let answer = rt
        .block_on(core.chat(
            "Reply with just the word hello, without punctuation.".into(),
            "qwen3.5-2b@eidola".into(),
            None,
        ))
        .expect("a paid turn through client, gateway and CPU engine");
    eprintln!("CPU stack answer: {}", answer.content);
    assert!(!answer.content.trim().is_empty());
    assert!(answer.output_tokens.is_some_and(|n| n > 0));
    assert!(answer.credits_charged > 0);
    assert!(answer.response_action_id.is_some());
    assert!(
        rt.block_on(core.wallet_spending_credentials("eidola"))
            .unwrap()
            .is_empty(),
        "the refund settled the hold"
    );
    let changes = super::drain(&mut changes);
    assert!(changes.contains(&Change::Wallet("eidola".into())));
    assert!(changes.contains(&Change::Record));
    assert!(changes.contains(&Change::Space(answer.space_id.clone())));

    // A round that calls a tool, in a conversation that sends the first answer
    // back, and a turn that sends the call and its result back.
    core.register_tool(std::sync::Arc::new(EchoTool)).unwrap();
    for prompt in [
        "Call the echo tool with the text \"high tide\", then tell me what it returned.",
        "Which text did the tool return? Answer without calling a tool.",
    ] {
        let turn = rt
            .block_on(core.chat(
                prompt.into(),
                "qwen3.5-2b@eidola".into(),
                Some(answer.space_id.clone()),
            ))
            .expect("a further paid turn");
        eprintln!("CPU stack answer: {}", turn.content);
        assert!(!turn.content.trim().is_empty());
        assert!(turn.credits_charged > 0);
    }
    let actions = rt
        .block_on(core.test_space_actions(answer.space_id))
        .unwrap();
    for kind in [ActionType::ToolCall, ActionType::ToolResult] {
        assert!(actions.iter().any(|a| a.action_type == kind), "{kind:?}");
    }
    assert!(
        rt.block_on(core.wallet_spending_credentials("eidola"))
            .unwrap()
            .is_empty(),
        "every refund settled its hold"
    );
    let asked: Vec<_> = rt
        .block_on(core.list_requests(50, 0))
        .unwrap()
        .into_iter()
        .filter(|r| r.path == super::chat_harness::items::PATH)
        .collect();
    assert!(asked.len() >= 4, "{asked:?}");
    assert!(asked.iter().all(|r| r.response_status == Some(200)));
}
