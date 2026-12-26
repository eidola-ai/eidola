//! Settings ▸ Account and Settings ▸ Wallet: what they say in every language,
//! what assistive technology is given, and where the keyboard goes when a
//! control takes itself away.

use crate::panes;

use eidola_app_core::error::AppError;
use eidola_app_core::{
    BackendInfo, BackendKind, BackendTransport, BalancePoolInfo, BalancesResult, CheckoutMint,
    ConfigState, CredentialLifecycleInfo, EidolaRole, PriceAmount, PriceCadence, PriceInfo,
    SubscriptionInfo, SubscriptionState, TransportSetting,
};
use eidola_gui::account::AccountView;
use eidola_gui::i18n;
use eidola_gui::loadable::Loadable;
use eidola_gui::stores::Stores;
use eidola_gui::wallet::{WalletView, recovery_notice};
use gpui::{AnyWindowHandle, AppContext as _, Entity, Role, TestAppContext};
use gpui_component::WindowExt as _;

use panes::*;

const DAY: i64 = 24 * 60 * 60 * 1000;
const TAGS: [&str; 5] = ["en", "es", "fr", "zh-Hans", "zh-Hant"];

fn config() -> ConfigState {
    ConfigState {
        default_template: "00000000-0000-7000-8000-000000000010".into(),
        has_account: true,
        has_account_secret: true,
        account_id: Some("00000000-0000-7000-8000-000000000111".into()),
        account_secret: Some("a-secret".into()),
        domain_separator: "ACT-v1:eidola:inference:production:2026-03-05".into(),
        appearance: eidola_app_core::config::AppearanceSetting::System,
        time_of_day_tint: eidola_app_core::config::TimeOfDayTint::On,
        light_character: eidola_app_core::config::LightCharacter::Neutral,
        font_scale: 1.0,
        language: None,
    }
}

fn funded(cx: &mut TestAppContext) -> Stores {
    let now = eidola_app_core::now_ms();
    stub_stores(cx, |s| {
        s.config_state = Some(config());
        s.balances = Some(BalancesResult {
            available: 1_250_000,
            pools: vec![
                BalancePoolInfo {
                    amount: 1_000_000,
                    source: "purchase".into(),
                    expires_at: Some(now + 5 * DAY + DAY / 2),
                },
                BalancePoolInfo {
                    amount: 250_000,
                    source: "subscription".into(),
                    expires_at: None,
                },
            ],
            terms_outstanding: Vec::new(),
            terms_upcoming: Vec::new(),
        });
        s.subscription = Some(SubscriptionInfo {
            state: SubscriptionState::Active,
            status: Some("past_due".into()),
            current_period_end: Some(now + 12 * DAY + DAY / 2),
        });
        s.prices = vec![PriceInfo {
            id: "price_once".into(),
            product_name: "One-time".into(),
            product_description: None,
            amount_display: "$5".into(),
            recurrence: String::new(),
            amount: Some(PriceAmount {
                minor_units: 500,
                currency: "USD".into(),
            }),
            cadence: PriceCadence::OneTime,
            credits: 5_000_000,
        }];
    })
}

fn account(cx: &mut TestAppContext, stores: Stores) -> (AnyWindowHandle, Entity<AccountView>) {
    let (window, view) = open_view(cx, |window, cx| {
        cx.new(|cx| AccountView::new(stores, window, cx))
    });
    view.update(cx, |v, cx| v.pane_activated(cx));
    (window, view)
}

#[gpui::test]
fn the_account_page_reads_in_the_readers_language(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let stores = funded(cx);
    let (window, _view) = account(cx, stores);

    let en = painted(cx, window, "en");
    assert_node(
        &en,
        "settings/account/balance",
        Role::Label,
        "Balance",
        Some("1,250,000 credits available"),
    );
    assert_node(
        &en,
        "settings/account/pool/0",
        Role::Label,
        "Credit pool 1",
        Some("purchase — 1,000,000 credits · expires in 5d"),
    );
    assert_node(
        &en,
        "settings/account/pool/1",
        Role::Label,
        "Credit pool 2",
        Some("subscription — 250,000 credits"),
    );
    assert_node(
        &en,
        "settings/account/subscription",
        Role::Label,
        "Subscription",
        Some(
            "Your subscription is active, but a payment did not go through. Update your payment \
             method to keep it. The current billing period ends in 12d.",
        ),
    );

    let zh = painted(cx, window, "zh-Hans");
    assert_node(
        &zh,
        "settings/account/pool/0",
        Role::Label,
        "额度组成 1",
        Some("购买——1,000,000 点额度 · 5 天后过期"),
    );
    assert_node(
        &zh,
        "settings/account/subscription",
        Role::Label,
        "订阅",
        Some(
            "你的订阅有效，但有一笔付款未成功。请更新付款方式以保留订阅。当前计费周期将在 12 天后结束。",
        ),
    );
    assert_node(
        &zh,
        "settings/account/plan/0",
        Role::ListBoxOption,
        "One-time — $5",
        Some("5,000,000 点额度，自购买之日起一年后过期"),
    );
}

/// Nothing on either page is left in English: every node the pages paint reads
/// differently in every other language, except what is not language.
#[gpui::test]
fn no_node_of_either_page_stays_english(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let stores = funded(cx);
    let (account, _view) = account(cx, stores);
    let stores = wallet_stores(cx);
    let (wallet, _wallet) = open_view(cx, |window, cx| {
        cx.new(|cx| WalletView::new(stores, window, cx))
    });
    for window in [account, wallet] {
        let en = painted(cx, window, "en");
        assert!(en.len() > 5, "the page painted");
        for tag in &TAGS[1..] {
            let other = painted(cx, window, tag);
            for (name, entry) in &en {
                // A plan's name and price are the seller's own.
                if name.contains("/plan/") {
                    continue;
                }
                assert_ne!(
                    self::entry(&other, name).label,
                    entry.label,
                    "{name} in {tag}"
                );
            }
        }
    }
}

#[gpui::test]
fn a_reset_is_confirmed_and_kept_from_the_keyboard(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let stores = funded(cx);
    let (window, view) = account(cx, stores);
    cx.update(|cx| i18n::apply("fr", cx));

    click(cx, window, "settings/account/reset");
    assert!(view.read_with(cx, |v, _| v.reset_armed()));
    let entries = painted(cx, window, "fr");
    assert_says(
        &entries,
        "settings/account/reset-warning",
        Role::Alert,
        "Cet appareil oubliera les clés du compte. Le solde restant deviendra inaccessible\u{a0}; \
         l’historique local de ce qui a été dépensé restera dans le Registre.",
    );

    // The keyboard is on the answer that keeps the account, and answering puts
    // it back on the door the confirmation replaced.
    press(cx, window, "enter");
    assert!(!view.read_with(cx, |v, _| v.reset_armed()), "kept");
    painted(cx, window, "fr");
    press(cx, window, "enter");
    assert!(view.read_with(cx, |v, _| v.reset_armed()), "and back again");
}

/// The confirmation can also be taken away from under the keyboard. It goes to
/// the page then, never nowhere.
#[gpui::test]
fn a_control_that_goes_away_leaves_the_keyboard_on_the_page(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let stores = funded(cx);
    let (window, view) = account(cx, stores);
    click(cx, window, "settings/account/reset");
    painted(cx, window, "en");

    view.update(cx, |v, cx| v.cancel_reset(cx));
    painted(cx, window, "en");
    let (page, _) = view.read_with(cx, |v, _| v.focus_for_test("eidola"));
    assert!(is_focused(cx, window, &page));
}

#[gpui::test]
fn copying_a_credential_says_so_and_then_stops(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let stores = funded(cx);
    let (window, _view) = account(cx, stores);
    cx.update(|cx| i18n::apply("es", cx));

    assert!(!has(
        &painted(cx, window, "es"),
        "settings/account/secret/copied"
    ));
    click(cx, window, "settings/account/secret/copy");
    let entries = painted(cx, window, "es");
    assert_says(
        &entries,
        "settings/account/secret/copied",
        Role::Status,
        "Secreto de la cuenta copiado",
    );
    assert!(
        !has(&entries, "settings/account/id/copied"),
        "only the field that was copied"
    );
    assert_eq!(
        cx.read_from_clipboard().and_then(|c| c.text()).as_deref(),
        Some("a-secret")
    );

    cx.executor()
        .advance_clock(std::time::Duration::from_secs(4));
    assert!(!has(
        &painted(cx, window, "es"),
        "settings/account/secret/copied"
    ));
}

#[gpui::test]
fn a_checkout_under_way_and_a_stale_one_are_both_announced(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let stores = funded(cx);
    let (window, view) = account(cx, stores);

    view.update(cx, |v, cx| v.begin_checkout("price_once".into(), cx));
    let entries = painted(cx, window, "fr");
    assert_says(
        &entries,
        "settings/account/plan/0/opening",
        Role::Status,
        "Ouverture du paiement…",
    );

    view.update(cx, |v, cx| {
        v.finish_checkout(
            Ok(CheckoutMint {
                url: "https://pay.example".into(),
                minted_for: "another account".into(),
            }),
            cx,
        )
    });
    let en = painted(cx, window, "en");
    assert_says(
        &en,
        "settings/account/checkout-error",
        Role::Alert,
        "The account changed while that was being prepared, so nothing was opened. Try again.",
    );
    let fr = painted(cx, window, "fr");
    assert_ne!(
        entry(&en, "settings/account/checkout-error").label,
        entry(&fr, "settings/account/checkout-error").label,
        "one already on screen follows the reader"
    );
    assert!(!has(&fr, "settings/account/plan/0/opening"));
}

fn credential(nonce: &str, state: &str, spend: Option<i64>) -> CredentialLifecycleInfo {
    CredentialLifecycleInfo {
        nonce: nonce.into(),
        credits: 2_500,
        generation: 3,
        created_at: 1_000,
        state: state.into(),
        spend_amount: spend,
    }
}

fn wallet_stores(cx: &mut TestAppContext) -> Stores {
    stub_stores(cx, |s| {
        s.config_state = Some(config());
        s.credential_lifecycle = vec![
            credential("aaaaaaaaaaaaaaaaaaaa", "active", None),
            credential("bbbbbbbbbbbbbbbbbbbb", "spending", Some(1)),
            credential("cccccccccccccccccccc", "spent", Some(1_200)),
            credential("dddddddddddddddddddd", "expired", None),
        ];
    })
}

#[gpui::test]
fn every_credential_is_a_row_with_its_worth_and_state(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let stores = wallet_stores(cx);
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| WalletView::new(stores, window, cx))
    });
    let en = painted(cx, window, "en");
    assert_node(
        &en,
        "settings/wallet/credentials",
        Role::List,
        "Credentials",
        None,
    );
    for (idx, value) in [
        "2,500 credits · active · generation 3",
        "2,500 credits · in flight — 1 credit held",
        "2,500 credits · spent — 1,200 credits charged",
        "2,500 credits · expired",
    ]
    .into_iter()
    .enumerate()
    {
        let row = entry(&en, &format!("settings/wallet/credential/{idx}"));
        assert_eq!(row.role, Role::ListItem);
        assert_eq!(row.value.as_deref(), Some(value));
    }
    assert_node(
        &painted(cx, window, "es"),
        "settings/wallet/credential/1",
        Role::ListItem,
        "Credencial bbbbbbbbbbbbbbbb…",
        Some("2500 créditos · en curso: 1 crédito retenido"),
    );
}

/// Deadlines, amounts and what was lost follow the reader's language, and each
/// is read whole: its qualifications come with it.
#[gpui::test]
fn what_expires_is_told_in_the_readers_language(cx: &mut TestAppContext) {
    use eidola_app_core::wallet_expiry::{KeyValue, WalletExpiry};
    let _guard = probes_on();
    let stores = wallet_stores(cx);
    let now = eidola_app_core::now_ms();
    let (soon, lost) = (now + 2 * DAY + DAY / 2, now - DAY);
    let key = |id: &str, spend_until, unspent, settling| KeyValue {
        issuer_key_id: id.into(),
        spend_until,
        unspent,
        settling,
        converting: 0,
    };
    stores.wallet.update(cx, |s, cx| {
        let keys = vec![
            key("lost", lost, 120_000, 0),
            key("soon", soon, 700_000, 150_000),
        ];
        s.set_expiry_for_test("eidola", Loadable::loaded(WalletExpiry { keys }), cx)
    });
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| WalletView::new(stores, window, cx))
    });
    let fr = painted(cx, window, "fr");
    let (soon, lost) = cx.update(|cx| {
        (
            i18n::fmt::date_time_utc(cx, soon),
            i18n::fmt::date_time_utc(cx, lost),
        )
    });
    for (name, role, words) in [
        (
            "settings/wallet/expiry/notice",
            Role::Alert,
            format!(
                "850\u{a0}000 crédits expirent dans les 3 prochains jours, le premier le {soon}. \
                 Le crédit non dépensé à son échéance est perdu."
            ),
        ),
        (
            "settings/wallet/expiry/0",
            Role::Label,
            format!(
                "850\u{a0}000 crédits · à dépenser avant le {soon} (dans 2 jours)\n\
                 dont au moins 150\u{a0}000 crédits en cours de règlement"
            ),
        ),
        (
            "settings/wallet/expired",
            Role::Label,
            format!(
                "120\u{a0}000 crédits ont expiré sans être dépensés, le plus récent le {lost}."
            ),
        ),
    ] {
        assert_node(&fr, name, role, &words, None);
    }
}

#[gpui::test]
fn an_empty_wallet_says_so_in_the_readers_language(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let stores = stub_stores(cx, |s| s.config_state = Some(config()));
    let wallet = stores.wallet.clone();
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| WalletView::new(stores, window, cx))
    });
    // "None" is an answer, so it waits for the read that gives it.
    assert_node(
        &painted(cx, window, "zh-Hant"),
        "settings/wallet/empty",
        Role::Label,
        "正在載入…",
        None,
    );
    wallet.update(cx, |s, cx| {
        s.set_lifecycle_for_test("eidola", Loadable::loaded(Vec::new()), cx)
    });
    assert_node(
        &painted(cx, window, "zh-Hant"),
        "settings/wallet/empty",
        Role::Label,
        "還沒有憑證——開始對話後便會出現。",
        None,
    );
}

/// The refusal is held as what happened, so one already on screen follows the
/// reader too.
#[gpui::test]
fn a_refused_portal_is_worded_when_it_is_painted(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let stores = funded(cx);
    let (window, view) = account(cx, stores);
    view.update(cx, |v, cx| {
        v.finish_manage(
            Err(AppError::Network {
                message: "connection reset".into(),
            }),
            cx,
        )
    });
    let labels: Vec<String> = TAGS
        .iter()
        .map(|tag| {
            entry(&painted(cx, window, tag), "settings/account/manage-error")
                .label
                .to_string()
        })
        .collect();
    for (i, label) in labels.iter().enumerate() {
        assert!(label.contains("connection reset"), "{label}");
        assert!(!labels[..i].contains(label), "{label}");
    }
}

/// What a screen reader is given of the two pages, headings included.
#[gpui::test]
fn both_pages_read_whole(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let stores = funded(cx);
    let (window, _view) = account(cx, stores);
    let tree = assert_reads(
        cx,
        window,
        "en",
        &[
            "Account",
            "Balance",
            "1,250,000 credits available",
            "purchase — 1,000,000 credits · expires in 5d",
            "Subscription",
            "Opens our payment processor's billing portal in your browser.",
        ],
    );
    let plan = tree.probed("settings/account/plan/0");
    assert_eq!(plan.aria["position_in_set"].as_u64(), Some(0));
    assert_eq!(plan.aria["size_of_set"].as_u64(), Some(1));
    let secret = tree.named(Role::Button, "Copy Account Secret").clone();
    a11y::click(cx, window, &secret);
    assert_reads(cx, window, "en", &["Account Secret copied"]);
    assert_reads(
        cx,
        window,
        "zh-Hans",
        &[
            "余额",
            "购买——1,000,000 点额度 · 5 天后过期",
            "订阅",
            "你的订阅有效，但有一笔付款未成功。请更新付款方式以保留订阅。当前计费周期将在 12 天后结束。",
        ],
    );

    let stores = wallet_stores(cx);
    let (window, _view) = open_view(cx, |window, cx| {
        cx.new(|cx| WalletView::new(stores, window, cx))
    });
    let tree = assert_reads(
        cx,
        window,
        "en",
        &["Credentials", "2,500 credits · active · generation 3"],
    );
    let rows = &tree.named(Role::List, "Credentials").children;
    let places: Vec<_> = rows
        .iter()
        .map(|row| row.aria["position_in_set"].as_u64())
        .collect();
    assert_eq!(places, [Some(0), Some(1), Some(2), Some(3)]);
    assert_reads(
        cx,
        window,
        "es",
        &["2500 créditos · en curso: 1 crédito retenido"],
    );
}

/// Every standing a subscription can be in, and every distance to an expiry,
/// says exactly what it is. An unfamiliar status is reported, not dressed up.
#[gpui::test]
fn each_standing_and_each_expiry_says_what_it_is(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let now = eidola_app_core::now_ms();
    // Half a day over each boundary, so the test's own time does not cross one.
    let half = DAY / 2;
    for (status, end, expires, summary, pool) in [
        (
            Some("active"),
            None,
            now - DAY,
            "Your subscription is active.",
            "expired",
        ),
        (
            Some("trialing"),
            Some(now + half),
            now + half,
            "Your subscription is in its trial period. The current billing period ends today.",
            "expires today",
        ),
        (
            Some("grace"),
            Some(now + DAY + half),
            now + DAY + half,
            "Your subscription is in force, reported as “grace”. \
             The current billing period ends tomorrow.",
            "expires tomorrow",
        ),
        (
            None,
            Some(now - DAY),
            now + 21 * DAY + half,
            "Your subscription is in force. The current billing period has ended.",
            "expires in 3w",
        ),
        (
            Some("active"),
            Some(now + 90 * DAY + half),
            now + 90 * DAY + half,
            "Your subscription is active. The current billing period ends in 3mo.",
            "expires in 3mo",
        ),
        (
            Some("active"),
            Some(now + 400 * DAY),
            now + 400 * DAY,
            "Your subscription is active. The current billing period ends in 1y.",
            "expires in 1y",
        ),
    ] {
        let stores = stub_stores(cx, |s| {
            s.config_state = Some(config());
            s.balances = Some(BalancesResult {
                available: 1,
                pools: vec![BalancePoolInfo {
                    amount: 1,
                    source: "purchase".into(),
                    expires_at: Some(expires),
                }],
                terms_outstanding: Vec::new(),
                terms_upcoming: Vec::new(),
            });
            s.subscription = Some(SubscriptionInfo {
                state: SubscriptionState::Active,
                status: status.map(String::from),
                current_period_end: end,
            });
        });
        let (window, _view) = account(cx, stores);
        let en = painted(cx, window, "en");
        assert_eq!(
            entry(&en, "settings/account/subscription").value.as_deref(),
            Some(summary)
        );
        assert_eq!(
            entry(&en, "settings/account/pool/0").value.as_deref(),
            Some(format!("purchase — 1 credit · {pool}").as_str())
        );
    }
}

/// Copying again is said again, though the words are the same: the line is a
/// node of its own each time.
#[gpui::test]
fn a_second_copy_is_a_second_announcement(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let stores = funded(cx);
    let (window, _view) = account(cx, stores);
    // The painted id tells the copies apart, and probes would name it instead.
    eidola_gui::probe::set_probes_enabled(false);
    let mut lines = Vec::new();
    for _ in 0..2 {
        let tree = a11y::tree(cx, window);
        let copy = tree.named(Role::Button, "Copy Account Secret").clone();
        a11y::click(cx, window, &copy);
        let tree = a11y::tree(cx, window);
        lines.push(tree.named(Role::Status, "Account Secret copied").id);
    }
    assert_ne!(lines[0], lines[1]);
}

/// A result waits its turn and a failure does not. Each says all of it.
#[gpui::test]
fn a_recovery_says_what_it_came_to(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let failed = || AppError::Network {
        message: "connection reset".into(),
    };
    for (outcome, role, en, fr) in [
        (
            Ok(vec!["nonce".to_string()]),
            Role::Status,
            "Recovered 1 credential.",
            "1 identifiant récupéré.",
        ),
        (
            Err(failed()),
            Role::Alert,
            "Couldn't recover the credentials in flight.",
            "Impossible de récupérer",
        ),
    ] {
        for (tag, expected) in [("en", en), ("fr", fr)] {
            let stores = wallet_stores(cx);
            let (window, _view) = open_view(cx, |window, cx| {
                cx.new(|cx| WalletView::new(stores, window, cx))
            });
            cx.update(|cx| i18n::apply(tag, cx));
            cx.update_window(window, |_, window, cx| {
                let notice = recovery_notice(&outcome, cx);
                window.push_notification(notice, cx);
            })
            .unwrap();
            let entries = painted(cx, window, tag);
            let said = entry(&entries, "settings/wallet/recovery");
            assert_eq!(said.role, role);
            assert!(said.label.starts_with(expected), "{}", said.label);
        }
    }
}

/// Terms that changed are owed for as long as the notice stands, so it is said
/// without interrupting.
#[gpui::test]
fn owed_terms_are_a_standing_notice(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(config());
        s.balances = Some(BalancesResult {
            available: 1,
            pools: Vec::new(),
            terms_outstanding: vec!["terms_of_service".into()],
            terms_upcoming: Vec::new(),
        });
    });
    let (window, _view) = account(cx, stores);
    for tag in TAGS {
        let entries = painted(cx, window, tag);
        let notice = entry(&entries, "settings/account/terms");
        assert_eq!(notice.role, Role::Status);
        assert!(!notice.label.is_empty());
    }
}

/// Terms not required yet are a quiet line each, dated as the reader's language
/// writes a date.
#[gpui::test]
fn upcoming_terms_are_dated_in_the_readers_language(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(config());
        s.balances = Some(BalancesResult {
            available: 1,
            pools: Vec::new(),
            terms_outstanding: Vec::new(),
            terms_upcoming: vec![eidola_app_core::UpcomingTerms {
                document: "terms_of_service".into(),
                version: 2,
                required_at: eidola_app_core::iso_to_ms("2027-01-15T12:00:00Z").unwrap(),
            }],
        });
    });
    let (window, _view) = account(cx, stores);
    let mut notes = Vec::new();
    for (tag, date) in TAGS.into_iter().zip([
        "Jan 15, 2027",
        "15 ene 2027",
        "15 janv. 2027",
        "2027年1月15日",
        "2027年1月15日",
    ]) {
        let entries = painted(cx, window, tag);
        let note = entry(&entries, "settings/account/terms/upcoming");
        assert_eq!(note.role, Role::Label);
        notes.push(note.label.to_string());
        let line = entry(&entries, "settings/account/terms/upcoming/terms-of-service");
        assert!(
            line.label.starts_with("Terms of Service") && line.label.contains(date),
            "{tag}: {}",
            line.label
        );
    }
    notes.sort();
    notes.dedup();
    assert_eq!(notes.len(), TAGS.len(), "each language has its own words");
}

/// Which gateway a pane shows is a state of its choice, as in every other row
/// of choices.
#[gpui::test]
fn the_chosen_gateway_is_the_one_switched_on(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let gateway = |id: &str| BackendInfo {
        id: id.into(),
        role: Some(EidolaRole::Gateway),
        kind: BackendKind::Eidola,
        display_name: id.into(),
        enabled: true,
        base_url: None,
        has_api_key: false,
        model_overrides: None,
        transport: TransportSetting::DIRECT,
        resolved_transport: BackendTransport::Direct,
        created_at: 0,
    };
    let stores = stub_stores(cx, |s| {
        s.config_state = Some(config());
        s.backends = vec![gateway("eidola"), gateway("staging")];
    });
    let (window, _view) = account(cx, stores);
    let tree = a11y::tree(cx, window);
    for (id, on) in [("eidola", "True"), ("staging", "False")] {
        let chip = tree.probed(&format!("settings/account/gateway/{id}"));
        assert!(chip.is(Role::Button));
        assert_eq!(chip.aria["toggled"].as_str(), Some(on), "{:?}", chip.aria);
        assert!(chip.aria["selected"].is_null());
    }
}
