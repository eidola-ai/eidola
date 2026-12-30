//! Updates: the desktop's verified update flow (`crates/eidola-gui/src/updates.rs`)
//! on the phone, with the step the desktop leaves to its installer made here
//! and only by the reader: **Install update** approves the verified release,
//! which is downloaded, checked byte for byte, staged in the shell and
//! activated; the app then restarts into it, and the new bundle confirms
//! itself once it has drawn.
//!
//! Honest states, as on the desktop: "Checking…" only while a check runs; a
//! release that does not verify is a security warning and is never offered;
//! one whose claims changed shows the side-by-side and is offered only after
//! the reader's explicit "Treat as update". Below the check, what the shell
//! reports about the running bundle: its version and digest, whether it is on
//! trial, the last update that failed its trial (the app is then back on the
//! version it fell back to), and the way back to the bundle built into the
//! app.

use eidola_app_core::updater::mobile::EMBEDDED;
use gpui::{
    Context, EventEmitter, InteractiveElement as _, IntoElement, ParentElement as _, Render, Role,
    ScrollHandle, SharedString, StatefulInteractiveElement as _, Styled as _, Window, div, px,
};
use gpui_component::ActiveTheme as _;

use super::i18n::{fmt, msg, shared};
use super::nav::NavEvent;
use super::shell_copy;
use super::stores::Stores;
use super::update_store::{Offer, UpdateDisplay};
use super::widgets::{
    Pill, error_note, grouped_digest, header, note, pill, section, spoken_status, status_note,
    value_row,
};
use super::{GUTTER, scaled};
use eidola_gui_common::probe::Probe as _;

fn note_text(note: Option<&str>, cx: &gpui::App) -> String {
    match note {
        Some(text) => format!("{}\n{text}", shared::updates_signed_note(cx)),
        None => shared::updates_no_note(cx).to_string(),
    }
}

fn omission_signer(fingerprint: &str) -> String {
    eidola_app_core::trust_root::attestant_label(fingerprint)
        .map(str::to_owned)
        .unwrap_or_else(|| grouped_digest(fingerprint).to_string())
}

fn omission_warning(
    attestations: &[eidola_app_core::updater::VerifiedAttestation],
    cx: &gpui::App,
) -> Option<impl IntoElement> {
    let mut warnings = Vec::new();
    for att in attestations {
        for claim in &att.unaffirmed {
            let title = msg::updates_unaffirmed(cx, omission_signer(&att.fingerprint_hex));
            warnings.push(format!(
                // not localized: only the transparency log's name is written here
                "{title}\n{} · Rekor #{}\n{}\n\n{}",
                claim.claim_id,
                att.rekor_log_index,
                claim.statement,
                note_text(claim.note.as_deref(), cx)
            ));
        }
    }
    (!warnings.is_empty())
        .then(|| error_note("updates/omissions", warnings.join("\n\n").into(), cx))
}

#[test]
fn an_unlisted_name_uses_the_full_key_fingerprint() {
    let key = "ab".repeat(32);
    assert_eq!(omission_signer(&key).replace(' ', ""), key);
}

#[cfg(test)]
#[gpui::test]
fn silence_is_localized_and_separate_from_signed_text(cx: &mut gpui::TestAppContext) {
    cx.update(|cx| {
        for locale in ["en", "es", "fr", "zh-Hans", "zh-Hant"] {
            super::i18n::apply(locale, cx);
            let fallback = note_text(None, cx);
            assert!(!fallback.is_empty());
            assert_eq!(fallback == "No note provided.", locale == "en");
            let signed = note_text(Some(&fallback), cx);
            assert_ne!(signed, fallback);
            assert!(signed.ends_with(&fallback));
        }
    });
}

pub struct UpdatesView {
    stores: Stores,
    scroll: ScrollHandle,
}

impl EventEmitter<NavEvent> for UpdatesView {}

impl UpdatesView {
    pub fn new(stores: Stores, cx: &mut Context<Self>) -> Self {
        cx.observe(&stores.updates, |_, _, cx| cx.notify()).detach();
        // Opening the screen is the check, as opening the desktop's window is.
        stores.updates.update(cx, |u, cx| {
            u.refresh_report(cx);
            u.check_now(cx);
        });
        Self {
            stores,
            scroll: ScrollHandle::new(),
        }
    }
}

/// A line naming who attested a release and where it was logged.
fn attested_by(offer: &Offer, cx: &gpui::App) -> SharedString {
    let names: Vec<&str> = offer
        .summary
        .attestations
        .iter()
        .filter(|a| a.unaffirmed.is_empty())
        .map(|a| {
            eidola_app_core::trust_root::attestant_label(&a.fingerprint_hex)
                .unwrap_or(&a.attestant_name)
        })
        .collect();
    if names.is_empty() {
        return msg::updates_attested_by_none(cx);
    }
    let logs: Vec<String> = offer
        .summary
        .attestations
        .iter()
        .filter(|a| a.unaffirmed.is_empty())
        .map(|a| format!("#{}", a.rekor_log_index))
        .collect();
    msg::updates_attested_by(
        cx,
        fmt::enumeration(cx, &names),
        fmt::enumeration(cx, &logs),
    )
}

/// The check's outcome, which takes the place of "Checking…" by itself.
fn status(name: &'static str, text: SharedString, cx: &gpui::App) -> impl IntoElement {
    div()
        .id(name)
        .probe(name, Role::Status, text.clone())
        .px(GUTTER)
        .pt(px(14.))
        .pb(px(4.))
        .font_family(eidola_theme::FONT_FAMILY)
        .text_size(scaled(cx, 20.))
        .line_height(scaled(cx, 26.))
        .text_color(cx.theme().foreground)
        .child(text)
}

impl UpdatesView {
    fn render_offer(
        &self,
        offer: &Offer,
        installing: bool,
        cx: &mut Context<Self>,
    ) -> gpui::AnyElement {
        let accepted = self.stores.updates.read(cx).claims_accepted_for(offer);
        let version = offer.summary.version.clone();
        let mut col = div().flex().flex_col();
        if !offer.summary.skipped_versions.is_empty() {
            let text = shared::updates_skipped_versions(
                cx,
                fmt::enumeration(cx, &offer.summary.skipped_versions),
            );
            col = col.child(status_note("updates/skipped-versions", text, cx));
        }
        if offer.summary.checkpoint {
            col = col.child(status_note(
                "updates/checkpoint",
                shared::updates_checkpoint(cx),
                cx,
            ));
        }
        // Keep each omission visible even after the user accepts it.
        col = col.children(omission_warning(&offer.summary.attestations, cx));
        let shown = offer.approval_digest().to_owned();
        if offer.claims_changed() && !accepted {
            let structural = offer
                .claims
                .deltas
                .iter()
                .filter(|d| !d.key.starts_with("unaffirmed/"));
            let matching = offer
                .claims
                .expected
                .len()
                .saturating_sub(structural.clone().filter(|d| d.expected.is_some()).count());
            col = col
                .child(status(
                    "updates/claims-changed",
                    msg::updates_claims_changed(cx, version),
                    cx,
                ))
                .child(note(msg::updates_claims_changed_note(cx), cx))
                .child(note(
                    msg::updates_claims_matching(
                        cx,
                        matching as i64,
                        offer.claims.expected.len() as i64,
                    ),
                    cx,
                ));
            let theme = cx.theme().clone();
            for (ix, delta) in structural.enumerate() {
                let expected = delta
                    .expected
                    .clone()
                    .unwrap_or_else(|| shared::updates_difference_absent(cx).to_string());
                let attested = delta
                    .attested
                    .clone()
                    .unwrap_or_else(|| shared::updates_difference_absent(cx).to_string());
                col = col.child(
                    div()
                        .id(("updates-delta", ix))
                        .probe(
                            format!("updates/delta/{ix}"),
                            Role::Label,
                            fmt::enumeration(
                                cx,
                                &[
                                    delta.key.as_str(),
                                    &msg::updates_claim_expected(cx, expected.clone()),
                                    &msg::updates_claim_attested(cx, attested.clone()),
                                ],
                            ),
                        )
                        .mx(GUTTER)
                        .my(px(4.))
                        .p(px(10.))
                        .rounded_lg()
                        .border_1()
                        .border_color(theme.border)
                        .flex()
                        .flex_col()
                        .gap_1()
                        .child(div().text_size(scaled(cx, 14.)).child(delta.key.clone()))
                        .child(
                            div()
                                .text_size(scaled(cx, 13.))
                                .text_color(theme.muted_foreground)
                                .child(msg::updates_claim_expected(cx, expected)),
                        )
                        .child(
                            div()
                                .text_size(scaled(cx, 13.))
                                .text_color(theme.warning)
                                .child(msg::updates_claim_attested(cx, attested)),
                        ),
                );
            }
            return col
                .child(div().px(GUTTER).pt(px(10.)).child(pill(
                    "updates/accept-claims",
                    msg::updates_accept_claims(cx),
                    Pill::Secondary,
                    self.stores.updates.read(cx).can_approve(),
                    Box::new(cx.listener(move |this, _, _, cx| {
                        this.stores.updates.update(cx, |u, cx| {
                            if u.still_showing(&shown) {
                                u.accept_claims(cx)
                            }
                        })
                    })),
                    cx,
                )))
                .into_any_element();
        }
        col = col
            .child(status(
                "updates/available",
                msg::updates_available(cx, version),
                cx,
            ))
            .child(note(msg::updates_verified(cx), cx));
        if offer.claims_changed() {
            col = col.child(note(msg::updates_claims_accepted(cx), cx));
        }
        col = col
            .child(note(attested_by(offer, cx), cx))
            .child(value_row(
                "updates/released",
                msg::updates_released(cx),
                offer.summary.released_at.clone().into(),
                false,
                cx,
            ))
            .child(value_row(
                "updates/next-digest",
                msg::updates_next_digest(cx),
                grouped_digest(&offer.bundle_digest),
                true,
                cx,
            ))
            .child(note(msg::updates_install_note(cx), cx))
            .child(div().px(GUTTER).pt(px(8.)).child(pill(
                "updates/approve",
                if installing {
                    msg::updates_installing(cx)
                } else {
                    msg::updates_install(cx)
                },
                Pill::Primary,
                // Off while installing, and while a re-check is out whose
                // answer could replace this offer.
                !installing && self.stores.updates.read(cx).can_approve(),
                // The approval: the one call that stages anything.
                Box::new(cx.listener(move |this, _, _, cx| {
                    this.stores.updates.update(cx, |u, cx| {
                        if u.still_showing(&shown) {
                            u.approve(cx)
                        }
                    })
                })),
                cx,
            )));
        if installing {
            col = col.child(spoken_status(
                "updates/installing",
                msg::updates_installing(cx),
            ));
        }
        col.into_any_element()
    }
}

impl Render for UpdatesView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let store = self.stores.updates.read(cx);
        let display = store.display().clone();
        let checking = store.checking();
        let busy = checking || store.installing() || store.reverting();
        let report = store.report().cloned();
        let can_revert = store.can_revert();
        let revert_error = store
            .revert_error()
            .map(|e| eidola_gui_common::error_copy::text(e, cx).to_string());
        let reverting = store.reverting();
        let back = Box::new(cx.listener(|_, _, _, cx| cx.emit(NavEvent::Back)));

        let check: gpui::AnyElement = match &display {
            UpdateDisplay::NotChecked | UpdateDisplay::Checking => {
                status("updates/checking", shared::updates_checking(cx), cx).into_any_element()
            }
            UpdateDisplay::UpToDate { latest_version } => div()
                .child(status(
                    "updates/up-to-date",
                    shared::updates_up_to_date(cx),
                    cx,
                ))
                .child(note(
                    match latest_version {
                        Some(v) => shared::updates_latest_release(cx, v.clone()),
                        None => shared::updates_latest_none(cx),
                    },
                    cx,
                ))
                .into_any_element(),
            UpdateDisplay::Unbundled { version } => div()
                .child(status(
                    "updates/unbundled",
                    msg::updates_unbundled(cx, version.clone()),
                    cx,
                ))
                .child(note(msg::updates_unbundled_note(cx), cx))
                .into_any_element(),
            UpdateDisplay::Available(offer) => self.render_offer(offer, false, cx),
            UpdateDisplay::Installing(offer) => self.render_offer(offer, true, cx),
            UpdateDisplay::Activated { version } => status(
                "updates/activated",
                msg::updates_restarting(cx, version.clone()),
                cx,
            )
            .into_any_element(),
            UpdateDisplay::InstallFailed { offer, error } => div()
                .child(error_note(
                    "updates/install-failed",
                    msg::updates_install_failed(
                        cx,
                        offer.summary.version.clone(),
                        eidola_gui_common::error_copy::text(error, cx).to_string(),
                    ),
                    cx,
                ))
                .into_any_element(),
            UpdateDisplay::Insufficient { review } => div()
                .child(error_note(
                    "updates/insufficient",
                    msg::updates_insufficient(
                        cx,
                        review.complete() as i64,
                        i64::from(review.required),
                    ),
                    cx,
                ))
                // The release's own notes, as its signers wrote them.
                .children(
                    (!review.notes.trim().is_empty())
                        .then(|| note(review.notes.clone().into(), cx)),
                )
                .children(omission_warning(&review.attestations, cx))
                .into_any_element(),
            UpdateDisplay::Unverifiable { reason } => div()
                .child(error_note(
                    "updates/security-warning",
                    shell_copy::quoting(msg::updates_unverifiable(cx), reason, cx),
                    cx,
                ))
                .child(note(msg::updates_unverifiable_note(cx), cx))
                .into_any_element(),
            UpdateDisplay::CheckFailed { cause, reason } => div()
                .child(status(
                    "updates/check-failed",
                    shared::updates_check_failed(cx),
                    cx,
                ))
                .children(
                    eidola_gui_common::error_copy::update_check_failure(cause, cx)
                        .or_else(|| {
                            (!reason.trim().is_empty())
                                .then(|| msg::updates_check_detail(cx, reason.clone()))
                        })
                        .map(|why| note(why, cx)),
                )
                .into_any_element(),
        };

        // The last update that did not start comes first: it is the news.
        let fell_back = match &report {
            Some(Ok(report)) => report.failed.clone().map(|failed| {
                // What the shell fell back to: an earlier update by its
                // release, or the built-in bundle by this app's version.
                let back_on = if report.serving.version == EMBEDDED {
                    env!("CARGO_PKG_VERSION").to_string()
                } else {
                    report.serving.version.clone()
                };
                error_note(
                    "updates/fell-back",
                    msg::updates_fell_back(cx, failed, back_on),
                    cx,
                )
            }),
            _ => None,
        };
        let mut running = div().flex().flex_col();
        match &report {
            Some(Ok(report)) => {
                let serving: SharedString = if report.serving.version == EMBEDDED {
                    msg::updates_embedded(cx)
                } else {
                    report.serving.version.clone().into()
                };
                // The probe names the version (data, not words), so a test
                // can tell which bundle the shell says it served.
                let serving_probe: &'static str = match report.serving.version.as_str() {
                    EMBEDDED => "updates/serving/embedded",
                    _ if report.serving.confirmed => "updates/serving/update-confirmed",
                    _ => "updates/serving/update-on-trial",
                };
                running = running
                    .child(value_row(
                        serving_probe,
                        msg::updates_serving(cx),
                        serving,
                        false,
                        cx,
                    ))
                    .child(note(
                        if report.on_trial {
                            msg::updates_on_trial(cx)
                        } else {
                            msg::updates_confirmed(cx)
                        },
                        cx,
                    ));
                if let Some(digest) = &report.serving.digest {
                    running = running.child(value_row(
                        "updates/serving-digest",
                        msg::updates_serving_digest(cx),
                        grouped_digest(digest),
                        true,
                        cx,
                    ));
                }
                if let Some(next) = &report.awaiting_reload {
                    running =
                        running.child(note(msg::updates_awaiting_reload(cx, next.clone()), cx));
                }
            }
            Some(Err(e)) => {
                running = running.child(error_note(
                    "updates/report-error",
                    msg::updates_report_failed(cx, shell_copy::text(e, cx).to_string()),
                    cx,
                ));
            }
            None => {}
        }
        if can_revert {
            running = running.child(note(msg::updates_revert_note(cx), cx)).child(
                div().px(GUTTER).child(pill(
                    "updates/revert",
                    msg::updates_revert(cx),
                    Pill::Secondary,
                    !busy,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.stores.updates.update(cx, |u, cx| u.revert(cx))
                    })),
                    cx,
                )),
            );
        }
        if reverting {
            running = running.child(status_note(
                "updates/reverting",
                msg::updates_reverting(cx),
                cx,
            ));
        }
        if let Some(e) = revert_error {
            running = running.child(error_note(
                "updates/revert-error",
                msg::updates_revert_failed(cx, e),
                cx,
            ));
        }

        div()
            .size_full()
            .flex()
            .flex_col()
            .child(header(
                "updates",
                shared::window_title_updates(cx),
                Some(back),
                None,
                cx,
            ))
            .child(
                eidola_gui_common::reveal::follow_focus(div(), &self.scroll, px(0.), |_, _| {})
                    .id("updates-body")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .track_scroll(&self.scroll)
                    .pb(px(32.))
                    .children(fell_back.map(|note| div().pt(px(10.)).child(note)))
                    .child(check)
                    .child(div().px(GUTTER).pt(px(10.)).child(pill(
                        "updates/check",
                        if checking {
                            shared::updates_check_running(cx)
                        } else {
                            msg::updates_check(cx)
                        },
                        Pill::Secondary,
                        !busy,
                        Box::new(cx.listener(|this, _, _, cx| {
                            this.stores.updates.update(cx, |u, cx| u.check_now(cx))
                        })),
                        cx,
                    )))
                    // A check over a standing result shows only in the button.
                    .children(
                        (checking && !matches!(display, UpdateDisplay::Checking)).then(|| {
                            spoken_status("updates/rechecking", shared::updates_checking(cx))
                        }),
                    )
                    .child(section(msg::updates_section_running(cx), cx))
                    .child(value_row(
                        "updates/version",
                        msg::updates_app_version(cx),
                        format!("v{}", env!("CARGO_PKG_VERSION")).into(),
                        false,
                        cx,
                    ))
                    .child(running),
            )
    }
}
