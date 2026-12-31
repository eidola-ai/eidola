//! Fixtures and small helpers the suites share.
#![allow(dead_code)] // each test binary uses its own part of this

use eidola_gui::stores::{Stores, StoresStub};
use gpui::TestAppContext;

/// Stub stores holding the scene `setup` describes.
pub fn stub_stores(cx: &mut TestAppContext, setup: impl FnOnce(&mut StoresStub)) -> Stores {
    cx.update(|cx| {
        let mut fixture = StoresStub::default();
        setup(&mut fixture);
        Stores::stub_with(fixture, cx)
    })
}

/// Poll `run_until_parked` until `pred` holds — a write-then-relist round-trips
/// through the tokio runtime, which `run_until_parked` alone can return before.
///
/// The predicate must observe the **gpui** side of that round-trip when the
/// next step is a store call that depends on it. `backed_stores` allows
/// parking, so a `block_on` of the core can see the durable write while the
/// store's continuation is still queued. The reopen-before-verdict
/// regression is the one that caught that window.
pub fn wait_until(
    cx: &mut TestAppContext,
    what: &str,
    mut pred: impl FnMut(&mut TestAppContext) -> bool,
) {
    for _ in 0..400 {
        cx.run_until_parked();
        if pred(cx) {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(25));
    }
    panic!("timed out waiting until {what}");
}

/// The registry the Network scenes share: the Eidola service following the
/// default, one OpenAI-compatible server reached directly, and the on-device
/// engine (which offers no choice).
pub fn network_backends_fixture() -> Vec<eidola_app_core::BackendInfo> {
    use eidola_app_core::{BackendInfo, BackendKind, BackendTransport, TransportSetting};
    let row = |id: &str, kind, name: &str, url: Option<&str>, transport| BackendInfo {
        id: id.into(),
        kind,
        role: (kind == eidola_app_core::BackendKind::Eidola)
            .then_some(eidola_app_core::EidolaRole::Gateway),
        display_name: name.into(),
        enabled: true,
        base_url: url.map(Into::into),
        has_api_key: false,
        model_overrides: None,
        transport,
        resolved_transport: BackendTransport::Direct,
        created_at: 0,
    };
    vec![
        row(
            "eidola",
            BackendKind::Eidola,
            "Eidola",
            None,
            TransportSetting::Default,
        ),
        row(
            "local",
            BackendKind::Local,
            "Local",
            None,
            TransportSetting::DIRECT,
        ),
        row(
            "my-server",
            BackendKind::OpenAi,
            "My server",
            Some("https://llm.example.com/v1"),
            TransportSetting::DIRECT,
        ),
    ]
}

/// A stub space-owned agent participant (the separator Ask menus, streaming
/// bylines, and the cascade notice read the space's agent set).
pub fn agent_participant(id: &str, label: &str) -> eidola_app_core::ParticipantInfo {
    eidola_app_core::ParticipantInfo {
        id: id.into(),
        scope: "space".into(),
        source: eidola_app_core::ParticipantSource::Owned,
        kind: eidola_app_core::ParticipantKind::Agent,
        label: label.into(),
        model_ref: Some("kimi-k2-6".into()),
        model_notices: Vec::new(),
        system_prompt: None,
        notify_policy: "human".into(),
        role: "member".into(),
        seed: None,
        reference: None,
        reasoning_effort: None,
    }
}
