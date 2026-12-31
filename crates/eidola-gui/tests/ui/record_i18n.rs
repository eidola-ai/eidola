//! The Record and the Library: what they say in every language, what assistive
//! technology is given, and the keyboard's way through them.

use crate::panes;
use crate::tab;

use eidola_app_core::{
    AttestationDetail, AttestationInfo, RequestDetail, RequestInfo, SpaceInfo, SpendTrailEntry,
};
use eidola_gui::library::LibraryView;
use eidola_gui::record::{RecordDetail, RecordError, RecordSection, RecordView};
use gpui::{AnyWindowHandle, AppContext as _, Entity, Role, TestAppContext};
use gpui_markdown_editor::accessibility::roles::HEADING;

use panes::*;

const DAY: i64 = 24 * 60 * 60 * 1000;
const HASH: &str = "1122334455667788112233445566778811223344556677881122334455667788";

fn record(cx: &mut TestAppContext) -> (AnyWindowHandle, Entity<RecordView>) {
    let stores = stub_stores(cx, |_| {});
    open_view(cx, |window, cx| {
        cx.new(|cx| RecordView::new(stores, window, cx))
    })
}

fn request(id: &str) -> RequestInfo {
    RequestInfo {
        id: id.into(),
        method: "POST".into(),
        path: "/v1/chat/completions".into(),
        response_status: None,
        duration_ms: Some(1_742),
        request_at: 1_781_013_753_000,
        error: None,
        attempt_number: 2,
        credential_nonce: Some("nonce-1".into()),
        transport: Some("tor".into()),
        base_url: None,
        attestation_hash: Some(HASH.into()),
    }
}

fn spend() -> SpendTrailEntry {
    SpendTrailEntry {
        credential_nonce: "nonce-1".into(),
        spend_amount: Some(1_000),
        credential_state: "spending".into(),
        request_id: "req-1".into(),
        method: "POST".into(),
        path: "/v1/chat/completions".into(),
        request_at: 1_781_013_753_000,
        duration_ms: None,
        attempt_number: 1,
        action_id: None,
        action_type: Some(eidola_app_core::ActionType::Inference),
        model: Some("gemma4-31b".into()),
        credits_consumed: Some(950),
        intent: None,
        space_id: Some("space-1".into()),
        space_title: None,
        linkability: None,
    }
}

fn request_detail() -> RequestDetail {
    RequestDetail {
        id: "req-1".into(),
        method: "POST".into(),
        path: "/v1/chat/completions".into(),
        request_headers: Some("accept: */*".into()),
        request_body: Some(Vec::new()),
        response_status: None,
        response_headers: None,
        response_body: Some(vec![b'x'; 70 * 1024]),
        request_at: 1_781_013_753_000,
        response_at: None,
        duration_ms: Some(1_742),
        error: Some("connection reset".into()),
        retry_of_id: Some("req-0".into()),
        attempt_number: 2,
        credential_nonce: Some("nonce-1".into()),
        action_id: None,
        transport: Some("tor".into()),
        base_url: Some("https://eidola.example".into()),
        attestation_hash: Some(HASH.into()),
        space_id: Some("space-1".into()),
        space_title: Some("Tides".into()),
        backend_id: None,
        backend_display_name: None,
    }
}

#[gpui::test]
fn record_rows_carry_their_whole_line(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view) = record(cx);
    view.update(cx, |v, cx| {
        v.select_section(RecordSection::Requests, cx);
        v.set_requests_for_test(vec![request("req-1")], true);
    });
    assert_node(
        &painted(cx, window, "en"),
        "record/request/0",
        Role::ListItem,
        "POST /v1/chat/completions — no response",
        Some("tor · 1,742 ms · attempt 2 · credential nonce-1 · attested · 2026-06-09 14:02 UTC"),
    );
    // The words move; the evidence — transport, identifier, UTC time — does not.
    let zh = painted(cx, window, "zh-Hans");
    assert_node(
        &zh,
        "record/request/0",
        Role::ListItem,
        "POST /v1/chat/completions — 无响应",
        Some("tor · 1,742 毫秒 · 第 2 次尝试 · 凭据 nonce-1 · 已证明 · 2026-06-09 14:02 UTC"),
    );
    assert_node(&zh, "record/load-more", Role::Button, "加载更多…", None);

    view.update(cx, |v, cx| {
        v.select_section(RecordSection::Spending, cx);
        v.set_spending_for_test(vec![spend()], false);
    });
    let fr = painted(cx, window, "fr");
    assert_node(
        &fr,
        "record/spend/header/0",
        Role::Label,
        "identifiant de dépense nonce-1 · en cours",
        Some("1\u{a0}000 crédits retenus"),
    );
    assert_node(
        &fr,
        "record/spend/0",
        Role::ListItem,
        "POST /v1/chat/completions — 950 crédits",
        Some("gemma4-31b · inference · dans un espace sans titre · 2026-06-09 14:02 UTC"),
    );
}

#[gpui::test]
fn an_open_entry_reads_as_labels_and_values(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view) = record(cx);
    view.update(cx, |v, _| {
        v.set_detail_for_test(Some(RecordDetail::Request(Box::new(request_detail()))))
    });
    let es = painted(cx, window, "es");
    for (field, label, value) in [
        ("request", "Solicitud", "POST /v1/chat/completions"),
        ("transport", "Transporte", "tor"),
        ("status", "Estado", "sin respuesta — connection reset"),
        ("sent", "Enviada", "2026-06-09 14:02:33 UTC · 1742 ms"),
        ("retry", "Reintento", "intento 2 — reintento de req-0"),
    ] {
        assert_node(
            &es,
            &format!("record/detail/field/{field}"),
            Role::Label,
            label,
            Some(value),
        );
    }
    assert_node(
        &es,
        "record/detail/payload/req-headers",
        Role::Group,
        "Encabezados de la solicitud",
        None,
    );
    // Recorded with nothing in it, and not recorded, are two things.
    assert_node(
        &es,
        "record/detail/payload/req-body",
        Role::Label,
        "Cuerpo de la solicitud",
        Some("(vacío)"),
    );
    assert_node(
        &es,
        "record/detail/payload/resp-headers",
        Role::Label,
        "Encabezados de la respuesta",
        Some("(nada registrado)"),
    );
    assert!(
        !has(&es, "record/detail/copy/resp-headers"),
        "there is nothing to copy"
    );
    assert_node(
        &es,
        "record/detail/capped/resp-body",
        Role::Label,
        "Se muestran los primeros 64 KiB de 70,0\u{a0}KiB; Copiar incluye todos los datos.",
        None,
    );
}

#[gpui::test]
fn copying_a_payload_says_which(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view) = record(cx);
    view.update(cx, |v, _| {
        v.set_detail_for_test(Some(RecordDetail::Attestation(AttestationDetail {
            hash: HASH.into(),
            pcr_digest: None,
            created_at: 1_781_013_753_000,
            doc: b"the document".to_vec(),
        })))
    });
    painted(cx, window, "fr");
    click(cx, window, "record/detail/copy/attestation-doc");
    assert_says(
        &painted(cx, window, "fr"),
        "record/detail/copied/attestation-doc",
        Role::Status,
        "Document copié",
    );
    assert_eq!(
        cx.read_from_clipboard().and_then(|c| c.text()).as_deref(),
        Some("the document")
    );
}

#[gpui::test]
fn arrow_keys_move_between_the_sections(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view) = record(cx);
    painted(cx, window, "en");
    let tab =
        |cx: &mut TestAppContext, section| view.read_with(cx, |v, _| v.focus_for_test(section).0);
    let first = tab(cx, RecordSection::Attestations);
    cx.update_window(window, |_, window, cx| window.focus(&first, cx))
        .unwrap();
    for (key, section) in [
        ("right", RecordSection::Requests),
        ("right", RecordSection::Spending),
        ("right", RecordSection::Attestations),
        ("left", RecordSection::Spending),
        ("home", RecordSection::Attestations),
        ("end", RecordSection::Spending),
    ] {
        press(cx, window, key);
        painted(cx, window, "en");
        assert_eq!(view.read_with(cx, |v, _| v.section()), section, "{key}");
        let handle = tab(cx, section);
        assert!(is_focused(cx, window, &handle), "{key}");
    }
}

/// Opening an entry takes the listing away, and closing or refreshing brings
/// one back. The keyboard is always on whatever the body is.
#[gpui::test]
fn the_keyboard_follows_the_body(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view) = record(cx);
    let rows = |v: &mut RecordView| {
        v.set_attestations_for_test(
            vec![AttestationInfo {
                hash: HASH.into(),
                pcr_digest: None,
                created_at: 1_000,
                doc_bytes: 2_048,
                connection_count: 1,
            }],
            false,
        )
    };
    view.update(cx, |v, _| rows(v));
    painted(cx, window, "en");
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.focus_listing_for_test(window, cx))
    })
    .unwrap();
    painted(cx, window, "en");
    press(cx, window, "enter");
    let entries = painted(cx, window, "en");
    assert_node(&entries, "record/body", Role::Region, "Loading entry", None);
    let (_, page) = view.read_with(cx, |v, _| v.focus_for_test(RecordSection::Attestations));
    assert!(is_focused(cx, window, &page), "on the entry");

    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.close_detail(window, cx))
    })
    .unwrap();
    painted(cx, window, "en");
    let on_listing = |cx: &mut TestAppContext| {
        cx.update_window(window, |_, window, cx| {
            view.read(cx).listing_is_focused_for_test(window)
        })
        .unwrap()
    };
    assert!(on_listing(cx), "back on the listing");

    view.update(cx, |v, cx| v.refresh(cx));
    painted(cx, window, "en");
    assert!(is_focused(cx, window, &page), "while it is read again");
    view.update(cx, |v, _| rows(v));
    painted(cx, window, "en");
    assert!(on_listing(cx), "and on the rows when they return");
}

/// A read that failed over rows already there leaves them, and says so.
#[gpui::test]
fn a_failure_is_announced_over_the_rows_it_left(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view) = record(cx);
    let missing = || RecordError::NoRequest { id: "req-9".into() };
    view.update(cx, |v, cx| v.set_error_for_test(missing(), cx));
    let entries = painted(cx, window, "en");
    assert!(
        !has(&entries, "record/empty"),
        "a read that failed did not find that there is nothing"
    );
    view.update(cx, |v, cx| {
        v.select_section(RecordSection::Requests, cx);
        v.set_requests_for_test(vec![request("req-1")], false);
        v.set_error_for_test(missing(), cx);
    });
    let entries = painted(cx, window, "en");
    assert!(has(&entries, "record/request/0"));
    assert_says(
        &entries,
        "record/error",
        Role::Alert,
        "The Record has no request req-9.",
    );
}

fn space(id: &str, title: Option<&str>, ago: i64) -> SpaceInfo {
    let at = eidola_app_core::now_ms() - ago;
    SpaceInfo {
        id: id.into(),
        title: title.map(String::from),
        snippet: None,
        created_at: at,
        last_activity_at: at,
        message_count: 1,
        archived_at: None,
        parent: None,
    }
}

fn library(
    cx: &mut TestAppContext,
    spaces: Vec<SpaceInfo>,
) -> (AnyWindowHandle, Entity<LibraryView>) {
    let stores = stub_stores(cx, |s| s.spaces = spaces);
    open_view(cx, |window, cx| {
        cx.new(|cx| LibraryView::new(stores, window, cx))
    })
}

/// The Library's terms notice names the pane it leads to by the name that pane
/// has in the reader's language, and writes the date as that language does.
#[gpui::test]
fn the_librarys_terms_notice_reads_in_the_readers_language(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let gateway = eidola_app_core::BackendInfo {
        id: "eidola".into(),
        role: Some(eidola_app_core::EidolaRole::Gateway),
        kind: eidola_app_core::BackendKind::Eidola,
        display_name: "Eidola".into(),
        enabled: true,
        base_url: None,
        has_api_key: false,
        model_overrides: None,
        transport: eidola_app_core::TransportSetting::DIRECT,
        resolved_transport: eidola_app_core::BackendTransport::Direct,
        created_at: 0,
    };
    let stores = stub_stores(cx, |s| s.backends = vec![gateway]);
    stores.account.update(cx, |s, cx| {
        let terms = eidola_app_core::AccountTerms {
            required: false,
            upcoming: vec![eidola_app_core::UpcomingTerms {
                document: "terms_of_service".into(),
                version: 2,
                required_at: eidola_app_core::iso_to_ms("2027-01-15T12:00:00Z").unwrap(),
            }],
        };
        s.set_account_terms_for_test("eidola", terms, cx)
    });
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| LibraryView::new(stores, window, cx))
    });
    for (tag, date) in [
        ("en", "Jan 15, 2027"),
        ("es", "15 ene 2027"),
        ("fr", "15 janv. 2027"),
        ("zh-Hans", "2027年1月15日"),
        ("zh-Hant", "2027年1月15日"),
    ] {
        let entries = painted(cx, window, tag);
        let label = |name: &str| {
            let (_, e) = entries.iter().find(|(n, _)| n == name).unwrap();
            e.label.to_string()
        };
        let notice = label("library/terms");
        assert!(notice.contains(date), "{tag}: {notice}");
        let pane = cx.update(|cx| {
            let settings = eidola_gui::i18n::msg::window_title_settings(cx);
            let account = eidola_gui::i18n::msg::settings_account(cx);
            format!("{settings} ▸ {account}")
        });
        let review = label("library/terms/review");
        assert!(review.contains(&pane), "{tag}: {review}, not {pane}");
    }
}

#[gpui::test]
fn library_rows_say_when_and_their_verbs_say_which(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view) = library(
        cx,
        vec![
            space("s1", Some("Tides"), 3 * DAY + DAY / 2),
            space("s2", None, 0),
        ],
    );
    view.update(cx, |v, cx| v.set_row_hover(1, true, cx));
    let en = painted(cx, window, "en");
    assert_node(
        &en,
        "library/row/0",
        Role::ListItem,
        "Tides",
        Some("3d ago"),
    );
    assert_node(
        &en,
        "library/row/1/archive",
        Role::Button,
        "Archive Untitled space",
        None,
    );
    let fr = painted(cx, window, "fr");
    assert_node(&fr, "library/title", HEADING, "Bibliothèque", None);
    assert_node(
        &fr,
        "library/row/1",
        Role::ListItem,
        "Espace sans titre",
        Some("aujourd’hui"),
    );
    assert_node(
        &fr,
        "library/row/1/rename",
        Role::Button,
        "Renommer Espace sans titre",
        None,
    );
}

/// The row below an archived one takes its place, and would take its Archive
/// button's focus with it: a second press would archive a second space.
#[gpui::test]
fn archiving_puts_the_keyboard_back_on_the_listing(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view) = library(
        cx,
        vec![
            space("s1", Some("Tides"), 0),
            space("s2", Some("Moons"), 0),
            space("s3", Some("Stars"), 0),
        ],
    );
    view.update(cx, |v, cx| v.set_row_hover(1, true, cx));
    click(cx, window, "library/row/1/archive");
    painted(cx, window, "en");
    assert!(
        cx.update_window(window, |_, window, cx| {
            view.read(cx).list_is_focused_for_test(window)
        })
        .unwrap()
    );
    assert_eq!(
        view.read_with(cx, |v, cx| v.focused_row_for_test(cx)),
        Some(1)
    );
}

#[gpui::test]
fn an_empty_library_says_so_in_the_readers_language(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let stores = stub_stores(cx, |_| {});
    let spaces = stores.spaces.clone();
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| LibraryView::new(stores, window, cx))
    });
    // "Nothing here" is an answer, so it waits for the read that gives it.
    assert_node(
        &painted(cx, window, "zh-Hant"),
        "library/empty",
        Role::Label,
        "正在載入你的空間…",
        None,
    );
    spaces.update(cx, |s, cx| {
        s.settle_for_test(None, Ok(Vec::new()), None, cx)
    });
    let entries = painted(cx, window, "zh-Hant");
    let empty = entry(&entries, "library/empty");
    assert_eq!(empty.role, Role::Label);
    assert!(
        empty.label.starts_with("這裡還沒有內容——按 "),
        "{}",
        empty.label
    );
}

/// What a screen reader is given of the Record, listing and entry.
#[gpui::test]
fn the_record_reads_whole(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view) = record(cx);
    view.update(cx, |v, cx| {
        v.select_section(RecordSection::Requests, cx);
        v.set_requests_for_test(vec![request("req-1"), request("req-2")], true);
    });
    let tree = assert_reads(cx, window, "en", &["The Record", "Requests", "Load more…"]);
    let tabs: Vec<_> = tree
        .root
        .walk()
        .into_iter()
        .filter(|n| n.is(Role::Tab))
        .map(|n| {
            (
                n.aria["selected"].as_bool(),
                n.aria["position_in_set"].as_u64(),
                n.aria["size_of_set"].as_u64(),
            )
        })
        .collect();
    assert_eq!(
        tabs,
        [
            (Some(false), Some(0), Some(3)),
            (Some(true), Some(1), Some(3)),
            (Some(false), Some(2), Some(3)),
        ]
    );
    let row = tree.probed("record/request/1");
    assert_eq!(row.aria["position_in_set"].as_u64(), Some(1));
    assert_reads(cx, window, "fr", &["Charger la suite…"]);

    view.update(cx, |v, _| {
        v.set_detail_for_test(Some(RecordDetail::Request(Box::new(request_detail()))))
    });
    let tree = assert_reads(
        cx,
        window,
        "es",
        &[
            "Solicitud",
            "sin respuesta — connection reset",
            "Atestación",
            "Espacio",
            "Cuerpo de la solicitud",
            "(vacío)",
        ],
    );
    let payload = tree.probed("record/detail/payload/req-headers");
    let text: String = payload
        .walk()
        .iter()
        .filter_map(|n| n.value.as_deref())
        .collect();
    assert_eq!(text.trim(), "accept: */*", "read once, from its document");
}

/// And of the Library.
#[gpui::test]
fn the_library_reads_whole(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view) = library(
        cx,
        vec![space("s1", Some("Tides"), 0), space("s2", None, 0)],
    );
    view.update(cx, |v, cx| v.set_row_hover(0, true, cx));
    assert_reads(
        cx,
        window,
        "en",
        &["Library", "Tides", "today", "Archive Tides"],
    );
    let tree = assert_reads(
        cx,
        window,
        "fr",
        &["Bibliothèque", "Espace sans titre", "aujourd’hui"],
    );
    let archive = tree.named(Role::Button, "Archiver Tides").clone();
    a11y::click(cx, window, &archive);
    a11y::tree(cx, window);
    assert_eq!(
        view.read_with(cx, |v, cx| v.focused_row_for_test(cx)),
        Some(0)
    );
}

/// A first read that failed is announced once, in the reader's language.
#[gpui::test]
fn a_library_that_would_not_load_is_announced_once(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let stores = stub_stores(cx, |_| {});
    stores.spaces.update(cx, |s, cx| {
        s.settle_for_test(None, Err("database is locked"), None, cx)
    });
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| LibraryView::new(stores, window, cx))
    });
    let mut said = Vec::new();
    for tag in ["en", "zh-Hans"] {
        let tree = assert_reads(cx, window, tag, &[]);
        let alerts: Vec<_> = tree
            .root
            .walk()
            .into_iter()
            .filter(|n| n.is(Role::Alert))
            .cloned()
            .collect();
        let [alert] = &alerts[..] else {
            panic!("{} alerts, not one:\n{tree}", alerts.len());
        };
        assert!(
            alert
                .label
                .as_deref()
                .unwrap()
                .contains("database is locked")
        );
        said.push(alert.label.clone());
    }
    assert_ne!(said[0], said[1]);
}

/// A refresh that failed over a list still on screen says what failed and why.
#[gpui::test]
fn a_failed_refresh_is_said_in_full(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let stores = stub_stores(cx, |s| s.spaces = vec![space("s1", Some("Tides"), 0)]);
    stores.spaces.update(cx, |s, cx| {
        s.settle_for_test(None, Err("database is locked"), None, cx)
    });
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| LibraryView::new(stores, window, cx))
    });
    for (tag, starts) in [
        ("en", "Couldn't refresh your spaces. "),
        ("es", "No se pudieron actualizar tus espacios. "),
    ] {
        let entries = painted(cx, window, tag);
        let said = entry(&entries, "library/refresh-error");
        assert_eq!(said.role, Role::Alert);
        assert!(said.label.starts_with(starts), "{}", said.label);
        assert!(said.label.contains("database is locked"), "{}", said.label);
    }
}

/// An entry longer than the window scrolls to where the keyboard goes.
#[gpui::test]
fn an_open_entry_scrolls_to_where_the_keyboard_goes(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view) = record(cx);
    view.update(cx, |v, _| {
        let mut detail = request_detail();
        detail.request_body = Some(vec![b'x'; 200]);
        detail.response_headers = Some("content-type: text/plain".into());
        v.set_detail_for_test(Some(RecordDetail::Request(Box::new(detail))))
    });
    let height = gpui::px(300.);
    cx.simulate_window_resize(window, gpui::size(gpui::px(760.), height));
    let seen = tab::tab_through(cx, window, "record/", &["record/tab/"], |_, bounds| {
        bounds.top() >= gpui::px(0.) && bounds.bottom() <= height
    });
    for payload in ["req-headers", "req-body", "resp-headers", "resp-body"] {
        let copy = format!("record/detail/copy/{payload}");
        assert!(seen.contains(&copy), "{copy} was not reached: {seen:?}");
    }
}

/// The Library's title is its heading, on whatever platform it is read.
#[gpui::test]
fn the_librarys_title_is_a_heading(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, _view) = library(cx, vec![space("s1", Some("Tides"), 0)]);
    assert_heading(&a11y::tree(cx, window), "library/title", "Library");
}

/// What went wrong stands above the rows, not among them: a list holds rows.
#[gpui::test]
fn a_failure_is_no_item_of_the_listing(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view) = record(cx);
    view.update(cx, |v, cx| {
        v.select_section(RecordSection::Requests, cx);
        v.set_requests_for_test(vec![request("req-1")], true);
        v.set_error_for_test(RecordError::NoRequest { id: "req-9".into() }, cx);
    });
    let tree = a11y::tree(cx, window);
    tree.probed("record/error");
    let list = tree.probed("record/body");
    assert!(list.is(Role::List));
    assert!(
        !list.walk().iter().any(|n| n.is(Role::Alert)),
        "the alert is inside the list:\n{tree}"
    );
}
