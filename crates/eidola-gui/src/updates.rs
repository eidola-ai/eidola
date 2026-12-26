//! Updates window — a singleton (≈520×520, Eidola menu → "Check for
//! Updates…") that renders the live update-check state machine from
//! `eidola_app_core::updates`:
//!
//! checking / up-to-date (with last-checked time) / verified-update /
//! security-warning / claims-changed (expected and attested values).
//!
//! The view reads `Core.update_check` + `Core.update_checking` reactively;
//! a background-poll result that landed while the window was closed is
//! pulled in by `Core::load_last_update_check` on construction. Honest
//! states only: "Checking…" renders solely while a real check is in
//! flight, the security warning never links to the artifact, and the
//! claims-changed state defaults to NOT trusted — "Treat as Update" is the
//! explicit recorded choice.

mod details;

use std::collections::BTreeSet;

use details::{Section, UpdateDetails, selectable};
use eidola_app_core::updates::{
    CheckFailure, ClaimsComparison, InstallFailure, InstallRefusal, InstallStatus, ReleaseReview,
    UpdateCheckResult, VerifiedRelease,
};
use gpui::{
    Context, Entity, FocusHandle, InteractiveElement, IntoElement, ParentElement, Render,
    ScrollHandle, SharedString, StatefulInteractiveElement, Styled, Subscription, Window, div,
    prelude::FluentBuilder as _,
};
use gpui_base::SelectableText;
use gpui_component::RoleOverride;
use gpui_component::{
    ActiveTheme, Disableable, Sizable, StyledExt,
    button::{Button, ButtonVariants},
    h_flex, v_flex,
};

use crate::actions::CloseWindow;
use crate::i18n::fmt::{Grain, Past};
use crate::i18n::{active_locale, msg};
use crate::probe::Probe as _;
use crate::stores::{Stores, UpdateStore};

/// Vertical reserve under the transparent titlebar so the traffic lights
/// (macOS) / CSD window controls (Linux) don't land on content (same
/// rationale as `space_view::TITLE_BAR_RESERVE`).
const TITLE_BAR_RESERVE: gpui::Pixels = crate::titlebar::DRAG_BAND_HEIGHT;

/// What the window shows right now — derived from `Core`'s cached update
/// state, never stored. Public so behavior tests assert the derivation
/// for every matrix row.
#[derive(Debug, Clone, PartialEq)]
pub enum UpdatesDisplay {
    /// A check is in flight and there's no completed result to show.
    Checking,
    /// No check has completed yet (and none is running).
    NoneYet,
    UpToDate {
        latest_version: Option<String>,
        checked_at_ms: i64,
    },
    UpdateAvailable {
        release: VerifiedRelease,
    },
    Unverifiable {
        version: String,
        tag: String,
        reason: String,
        review: Option<Box<ReleaseReview>>,
    },
    ClaimsChanged {
        release: VerifiedRelease,
        comparison: ClaimsComparison,
    },
    CheckFailed {
        message: String,
        cause: CheckFailure,
        checked_at_ms: i64,
    },
}

pub struct UpdatesView {
    update: Entity<UpdateStore>,
    focus_handle: FocusHandle,
    /// Tracks the body scroll so the right-edge overlay indicator can bind to
    /// it (shown only while scrolling).
    body_scroll: ScrollHandle,
    expanded: BTreeSet<&'static str>,
    _subscriptions: Vec<Subscription>,
}

impl UpdatesView {
    pub fn new(stores: Stores, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let update = stores.update.clone();
        let focus_handle = cx.focus_handle();
        focus_handle.focus(window, cx);

        // Keep an existing result readable through an in-flight refresh.
        // A newly completed check must put any new warnings back in view.
        let mut last_check = update.read(cx).snapshot().map(|s| s.checked_at_ms);
        let _subscriptions = vec![cx.observe(&update, move |this, store, cx| {
            let checked = store.read(cx).snapshot().map(|s| s.checked_at_ms);
            if checked != last_check {
                last_check = checked;
                this.expanded.clear();
                this.body_scroll.set_offset(Default::default());
            }
            cx.notify();
        })];

        // Reflect any background-poll result that landed while no window
        // was open, then run a fresh check — opening this window *is* the
        // manual check gesture. Both are no-ops on stub stores.
        update.update(cx, |s, cx| {
            s.load_last(cx);
            s.check_now(cx);
        });

        Self {
            update,
            focus_handle,
            body_scroll: ScrollHandle::new(),
            expanded: BTreeSet::new(),
            _subscriptions,
        }
    }

    /// Derive the display state from the store's cached update state. An
    /// in-flight check only masks the page when there is nothing else to
    /// show; otherwise the last result stays up with a "Checking…" hint.
    pub fn derive_display(store: &UpdateStore) -> UpdatesDisplay {
        let Some(snapshot) = store.snapshot() else {
            return if store.checking() {
                UpdatesDisplay::Checking
            } else {
                UpdatesDisplay::NoneYet
            };
        };
        match &snapshot.result {
            UpdateCheckResult::UpToDate { latest_version } => UpdatesDisplay::UpToDate {
                latest_version: latest_version.clone(),
                checked_at_ms: snapshot.checked_at_ms,
            },
            UpdateCheckResult::UpdateAvailable { release } => UpdatesDisplay::UpdateAvailable {
                release: release.clone(),
            },
            UpdateCheckResult::Unverifiable {
                version,
                tag,
                reason,
                review,
            } => UpdatesDisplay::Unverifiable {
                version: version.clone(),
                tag: tag.clone(),
                reason: reason.clone(),
                review: review.clone(),
            },
            UpdateCheckResult::ClaimsChanged {
                release,
                comparison,
            } => UpdatesDisplay::ClaimsChanged {
                release: release.clone(),
                comparison: comparison.clone(),
            },
            UpdateCheckResult::CheckFailed { message, cause } => UpdatesDisplay::CheckFailed {
                message: message.clone(),
                cause: cause.clone(),
                checked_at_ms: snapshot.checked_at_ms,
            },
        }
    }

    /// Current display state — what behavior tests assert against.
    pub fn display(&self, cx: &gpui::App) -> UpdatesDisplay {
        Self::derive_display(self.update.read(cx))
    }

    /// Run a manual check now. Public so tests drive it directly.
    pub fn check_now(&mut self, cx: &mut Context<Self>) {
        self.update.update(cx, |s, cx| s.check_now(cx));
    }

    /// The explicit "treat as update" action for a claims-changed release:
    /// records the user's choice (version + statement digest) in app-core.
    /// Public so tests drive it directly.
    pub fn accept_claims(&mut self, cx: &mut Context<Self>) {
        let UpdatesDisplay::ClaimsChanged { release, .. } = self.display(cx) else {
            return;
        };
        self.approve(&approval_for(&release), cx);
    }

    fn approve(&mut self, shown: &(String, String), cx: &mut Context<Self>) {
        self.update.update(cx, |store, cx| {
            if let Some(UpdateCheckResult::ClaimsChanged { release, .. }) =
                store.snapshot().map(|s| &s.result)
                && approval_for(release) == *shown
            {
                store.accept_changed_claims(shown.0.clone(), shown.1.clone(), cx);
            }
        });
    }

    fn open_release_page(&mut self, cx: &mut Context<Self>) {
        if let UpdatesDisplay::UpdateAvailable { release } = self.display(cx)
            && let Some(url) = release.release_url
        {
            cx.open_url(&url);
        }
    }
}

/// How long ago, as the unit and count the sentences about a check select on.
fn elapsed(then_ms: i64) -> (&'static str, i64) {
    match Past::since(then_ms, eidola_app_core::now_ms(), Grain::Minute) {
        Past::Minutes(n) => ("minutes", n),
        Past::Hours(n) => ("hours", n),
        Past::Days(n) => ("days", n),
        _ => ("now", 0),
    }
}

/// What stopped the install, in the reader's language, with what the system or
/// the verifier reported quoted after it. `message` is that report, for the
/// failures whose sentence does not already say it all.
fn install_failure(cause: &InstallFailure, message: &str, cx: &gpui::App) -> SharedString {
    let because = |sentence: SharedString, detail: &str| {
        msg::error_with_detail(cx, sentence.to_string(), detail)
    };
    let or_run = |sentence: SharedString, command: &str| {
        let manual = msg::updates_failed_command(cx, command);
        SharedString::from(format!("{sentence}\n{manual}"))
    };
    match cause {
        InstallFailure::NothingOffered => msg::updates_failed_nothing_offered(cx),
        InstallFailure::OfferChanged { found, offered } => {
            msg::updates_failed_offer_changed(cx, found.as_str(), offered.as_str())
        }
        InstallFailure::Refused { refusal } => install_refusal(refusal, message, cx),
        InstallFailure::Unreachable => because(msg::updates_failed_unreachable(cx), message),
        InstallFailure::Rejected => because(msg::updates_failed_rejected(cx), message),
        InstallFailure::Download => because(msg::updates_failed_download(cx), message),
        InstallFailure::Unsound => because(msg::updates_failed_unsound(cx), message),
        InstallFailure::Storage => because(msg::updates_failed_storage(cx), message),
        InstallFailure::Declined { command: None } => msg::updates_failed_declined(cx),
        InstallFailure::Declined {
            command: Some(command),
        } => or_run(msg::updates_failed_declined(cx), command),
        InstallFailure::NoAuthorizer { command } => {
            or_run(msg::updates_failed_no_authorizer(cx), command)
        }
        InstallFailure::NotWritable { directory, url } => {
            msg::updates_failed_not_writable(cx, directory.as_str(), url.as_str())
        }
        InstallFailure::TorSetup { reason } => because(msg::updates_failed_tor_setup(cx), reason),
        InstallFailure::NoProxies => msg::updates_failed_no_proxies(cx),
        InstallFailure::Setup { reason } => because(msg::updates_failed_setup(cx), reason),
        InstallFailure::Missing { path } => msg::updates_failed_missing(cx, path.as_str()),
        InstallFailure::WrongPlatform => msg::updates_failed_wrong_platform(cx),
        InstallFailure::NotReplaced { reason, command } => {
            let failed = because(msg::updates_failed_not_replaced(cx), reason);
            match command {
                Some(command) => or_run(failed, command),
                None => failed,
            }
        }
        InstallFailure::Interrupted => because(msg::updates_failed_interrupted(cx), message),
        InstallFailure::Restart => because(msg::updates_failed_restart(cx), message),
        InstallFailure::Other => because(msg::updates_failed_other(cx), message),
    }
}

/// Why this install cannot update itself, in the reader's language.
fn install_refusal(refusal: &InstallRefusal, reason: &str, cx: &gpui::App) -> SharedString {
    match refusal {
        InstallRefusal::Translocated => msg::updates_refused_translocated(cx),
        InstallRefusal::Nix => msg::updates_refused_nix(cx),
        InstallRefusal::MobileBundle => msg::updates_refused_mobile(cx),
        InstallRefusal::Unmanaged => msg::updates_refused_unmanaged(cx),
        InstallRefusal::Architecture { arch } => {
            msg::updates_refused_architecture(cx, arch.as_str())
        }
        InstallRefusal::Unpublished { version } => {
            msg::updates_refused_unpublished(cx, version.as_str())
        }
        InstallRefusal::Other => {
            msg::error_with_detail(cx, msg::updates_refused_other(cx).to_string(), reason)
        }
    }
}

impl Render for UpdatesView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let display = self.display(cx);
        let checking = self.update.read(cx).checking();
        let check_label = if checking {
            msg::updates_check_running(cx)
        } else {
            msg::updates_check(cx)
        };

        let body: gpui::AnyElement = match &display {
            UpdatesDisplay::Checking => render_checking(cx).into_any_element(),
            UpdatesDisplay::NoneYet => render_none_yet(cx).into_any_element(),
            UpdatesDisplay::UpToDate {
                latest_version,
                checked_at_ms,
            } => {
                render_up_to_date(latest_version.as_deref(), *checked_at_ms, cx).into_any_element()
            }
            UpdatesDisplay::UpdateAvailable { release } => {
                render_update_available(release, self, cx).into_any_element()
            }
            UpdatesDisplay::Unverifiable {
                version,
                reason,
                review,
                ..
            } => {
                let details = review.as_deref().map(UpdateDetails::from_review);
                render_unverifiable(version, reason, details.as_ref(), self, cx).into_any_element()
            }
            UpdatesDisplay::ClaimsChanged {
                release,
                comparison,
            } => render_claims_changed(release, comparison, self, cx).into_any_element(),
            UpdatesDisplay::CheckFailed {
                message,
                cause,
                checked_at_ms,
            } => render_check_failed(message, cause, *checked_at_ms, cx).into_any_element(),
        };

        // Footer: re-check affordance + in-flight hint when a standing
        // result is shown while a re-check runs.
        let footer = h_flex()
            .w_full()
            .px_4()
            .py_3()
            .border_t_1()
            .border_color(theme.border)
            .gap_3()
            .child(
                // The probed wrapper carries the a11y role/label (the
                // Button is presentational via `.role(RoleOverride::Presentational)` so AT sees one
                // control, not two); it shrink-wraps the button so its
                // bounds are an honest click target.
                div()
                    .id("check-now-wrap")
                    .probe("updates/check", gpui::Role::Button, check_label.clone())
                    // **One predicate decides both** whether the wrapper is a
                    // tab stop and whether it carries the activation.
                    // `tab_stop(false)` alone only removes it from the *Tab
                    // order*; a wrapper already focused when the control
                    // disables itself keeps its `on_click`, so a second Enter
                    // re-invokes the action that is still running. (The pointer
                    // is refused inside `Button`, which stops propagation on
                    // mouse-down while disabled, so the wrapper never arms a
                    // click either way.)
                    .map(|d| {
                        if checking {
                            d.probe_disabled(true)
                        } else {
                            d.on_click(cx.listener(|this, _, _, cx| this.check_now(cx)))
                        }
                    })
                    .child(
                        Button::new("check-now")
                            .role(RoleOverride::Presentational)
                            .label(check_label)
                            .small()
                            .disabled(checking)
                            .tab_stop(false),
                    ),
            )
            .child(div().flex_1())
            .child(
                // The build this window is comparing against — the one
                // value on the pane that answers "newer than what?".
                div()
                    .id("updates-version")
                    .probe_value(
                        "updates/version",
                        gpui::Role::Label,
                        msg::updates_this_build(cx),
                        SharedString::from(format!("Eidola {}", env!("CARGO_PKG_VERSION"))),
                    )
                    .text_xs()
                    .text_color(theme.muted_foreground)
                    .child(SharedString::from(format!(
                        "Eidola {}",
                        env!("CARGO_PKG_VERSION")
                    ))),
            );

        crate::chrome::round_client_corners(v_flex(), window)
            .track_focus(&self.focus_handle)
            .on_action(cx.listener(|_, _: &CloseWindow, window, _| {
                window.remove_window();
            }))
            .size_full()
            .bg(theme.background)
            .text_color(theme.foreground)
            .child(crate::titlebar::make_draggable(
                div().id("updates-titlebar").h(TITLE_BAR_RESERVE).w_full(),
                "updates-titlebar",
                window,
                cx,
            ))
            .child(
                v_flex()
                    .relative()
                    .flex_1()
                    .w_full()
                    .min_h_0()
                    .child(
                        crate::reveal::follow_focus(
                            div(),
                            &self.body_scroll,
                            gpui::px(0.),
                            |_, _| {},
                        )
                        .id("updates-body")
                        .flex_1()
                        .w_full()
                        .overflow_y_scroll()
                        .track_scroll(&self.body_scroll)
                        .child(body),
                    )
                    // Overlay indicator — sibling of the scroll container.
                    .child(crate::scrollbar::vertical(
                        "updates-scrollbar",
                        &self.body_scroll,
                        window,
                    )),
            )
            .child(footer)
    }
}

/// A line under a check's outcome.
enum OutcomeLine {
    /// What the check found or is doing.
    Note(SharedString),
    /// When it ran, or what went wrong underneath: smaller.
    Aside(SharedString),
}

/// A check's outcome that is not about a release: what happened, announced as
/// it changes, and lines about it. The time in a line is not part of what is
/// announced, so a passing minute says nothing.
fn render_outcome(
    sentence: SharedString,
    quiet: bool,
    lines: impl IntoIterator<Item = OutcomeLine>,
    cx: &gpui::App,
) -> impl IntoElement {
    let muted = cx.theme().muted_foreground;
    v_flex()
        .px_5()
        .py_4()
        .gap_2()
        .w_full()
        .items_center()
        .pt_8()
        .child(
            div()
                .id("updates-status")
                .probe("updates/status", gpui::Role::Status, sentence.clone())
                .map(|d| {
                    if quiet {
                        d.text_color(muted)
                    } else {
                        d.font_medium()
                    }
                })
                .child(sentence),
        )
        .children(lines.into_iter().enumerate().map(|(i, line)| {
            let (line, size) = match line {
                OutcomeLine::Note(line) => (line, div().text_sm()),
                OutcomeLine::Aside(line) => (line, div().text_xs()),
            };
            size.text_center()
                .text_color(muted)
                .child(gpui::text!(id = ("updates-status-line", i), line))
        }))
}

fn render_checking(cx: &gpui::App) -> impl IntoElement {
    render_outcome(
        msg::updates_checking(cx),
        false,
        [OutcomeLine::Note(msg::updates_checking_note(cx))],
        cx,
    )
}

fn render_none_yet(cx: &gpui::App) -> impl IntoElement {
    render_outcome(msg::updates_none_yet(cx), true, [], cx)
}

fn render_up_to_date(
    latest_version: Option<&str>,
    checked_at_ms: i64,
    cx: &gpui::App,
) -> impl IntoElement {
    let latest = match latest_version {
        Some(v) => msg::updates_latest_release(cx, v),
        None => msg::updates_latest_none(cx),
    };
    let (unit, count) = elapsed(checked_at_ms);
    render_outcome(
        msg::updates_up_to_date(cx),
        false,
        [
            OutcomeLine::Note(latest),
            OutcomeLine::Aside(msg::updates_last_checked(cx, unit, count)),
        ],
        cx,
    )
}

/// Quiet by design: an offline blip is not a security signal.
fn render_check_failed(
    message: &str,
    cause: &CheckFailure,
    checked_at_ms: i64,
    cx: &gpui::App,
) -> impl IntoElement {
    let why = crate::error_copy::update_check_failure(cause, cx)
        .unwrap_or_else(|| msg::updates_reported(cx, message));
    let (unit, count) = elapsed(checked_at_ms);
    render_outcome(
        msg::updates_check_failed(cx),
        true,
        [
            OutcomeLine::Aside(why),
            OutcomeLine::Aside(msg::updates_last_attempt(cx, unit, count)),
        ],
        cx,
    )
}

fn render_update_available(
    release: &VerifiedRelease,
    view: &UpdatesView,
    cx: &Context<UpdatesView>,
) -> impl IntoElement {
    let theme = cx.theme();
    let details = UpdateDetails::from_release(release);
    let mut col = v_flex().w_full().px_5().py_4().gap_3().child({
        let available = msg::updates_available(cx, release.version.as_str());
        div()
            .id("updates-status")
            .probe("updates/status", gpui::Role::Status, available.clone())
            .font_semibold()
            .child(available)
    });
    col = col.children(render_omissions(&details, cx));
    if release.claims_accepted {
        col = col.child(
            div()
                .text_sm()
                .text_color(theme.danger)
                .child(gpui::text!(msg::updates_accepted(cx))),
        );
    }

    let status = view.update.read(cx).install_status().clone();
    let (install_label, install_enabled) = match &status {
        InstallStatus::Idle | InstallStatus::NotInstallable { .. } => {
            (msg::updates_install(cx), true)
        }
        InstallStatus::Downloading { .. } => (msg::updates_downloading(cx), false),
        InstallStatus::Ready { .. } => (msg::updates_restart(cx), true),
        InstallStatus::Installing { .. } => (msg::updates_installing(cx), false),
        InstallStatus::Installed { .. } => (msg::updates_restarting(cx), false),
        InstallStatus::Failed { .. } => (msg::updates_try_again(cx), true),
    };
    // Said once as each step begins, with no figure that keeps changing.
    let note = match &status {
        InstallStatus::Idle => None,
        InstallStatus::Downloading { version } => {
            Some(msg::updates_progress_downloading(cx, version.as_str()))
        }
        InstallStatus::Ready { version } => Some(msg::updates_progress_ready(cx, version.as_str())),
        InstallStatus::Installing { version } => {
            Some(msg::updates_progress_installing(cx, version.as_str()))
        }
        InstallStatus::Installed { version, .. } => {
            Some(msg::updates_progress_installed(cx, version.as_str()))
        }
        InstallStatus::Failed { cause, message, .. } => Some(install_failure(cause, message, cx)),
        InstallStatus::NotInstallable { refusal, reason } => {
            Some(install_refusal(refusal, reason, cx))
        }
    };
    if let Some(note) = note {
        let role = if matches!(status, InstallStatus::Failed { .. }) {
            gpui::Role::Alert
        } else {
            gpui::Role::Status
        };
        col = col.child(
            div()
                .id("install-note")
                .text_xs()
                .text_color(theme.muted_foreground)
                .probe("updates/install-note", role, note.clone())
                .child(SelectableText::new("install-note-text", note)),
        );
    }
    let mut buttons = h_flex().gap_3();
    if !matches!(status, InstallStatus::NotInstallable { .. }) {
        // One predicate decides whether the wrapper is a tab stop and
        // whether it carries the activation, as for Check Now.
        let mut wrap = div().id("install-update-wrap").probe(
            "updates/install",
            gpui::Role::Button,
            install_label.clone(),
        );
        if install_enabled {
            wrap = wrap.on_click(cx.listener(|this, _, _, cx| {
                this.update.update(cx, |store, cx| store.install(cx));
            }));
        } else {
            wrap = wrap.probe_disabled(true);
        }
        buttons = buttons.child(
            wrap.child(
                Button::new("install-update")
                    .role(RoleOverride::Presentational)
                    .primary()
                    .disabled(!install_enabled)
                    .child(crate::theme::button_label(install_label))
                    .tab_stop(false),
            ),
        );
    }
    if release.release_url.is_some() {
        let view_release = msg::updates_view_release(cx);
        buttons = buttons.child(
            // Probed wrapper for the a11y role/label — shrink-wraps the button so
            // its bounds are an honest click target.
            div()
                .id("open-release-wrap")
                .probe(
                    "updates/view-release",
                    gpui::Role::Button,
                    view_release.clone(),
                )
                .on_click(cx.listener(|this, _, _, cx| this.open_release_page(cx)))
                .child(
                    Button::new("open-release")
                        .role(RoleOverride::Presentational)
                        .child(crate::theme::button_label(view_release))
                        .tab_stop(false),
                ),
        );
    }
    let summary = msg::updates_verified(cx, details.summary(active_locale(cx)).to_string());
    col.child(buttons)
        .child(
            div()
                .id("update-summary")
                .probe("updates/verification", gpui::Role::Label, summary.clone())
                .text_sm()
                .text_color(theme.muted_foreground)
                .child(summary),
        )
        .child(render_chain(release, cx))
        .child(render_sections(&details, Some(release), view, cx))
}

fn render_sections(
    details: &UpdateDetails<'_>,
    release: Option<&VerifiedRelease>,
    view: &UpdatesView,
    cx: &Context<UpdatesView>,
) -> impl IntoElement {
    v_flex().w_full().flex_none().children(
        details
            .sections(release, active_locale(cx))
            .into_iter()
            .map(|section| section.render(view, cx)),
    )
}

fn render_omissions(details: &UpdateDetails<'_>, cx: &gpui::App) -> Option<impl IntoElement> {
    let omissions = details.omissions(active_locale(cx));
    if omissions.is_empty() {
        return None;
    }
    let title = msg::updates_omissions(cx);
    Some(
        v_flex()
            .id("update-omissions")
            .probe("updates/omissions", gpui::Role::Alert, title.clone())
            .w_full()
            .gap_3()
            .p_3()
            .rounded_md()
            .bg(cx.theme().danger.opacity(0.08))
            .child(
                div()
                    .font_semibold()
                    .text_color(cx.theme().danger)
                    .child(title),
            )
            .children(
                omissions
                    .into_iter()
                    .enumerate()
                    .map(|(i, text)| selectable(format!("omission/{i}"), text, cx)),
            ),
    )
}

fn render_unverifiable(
    version: &str,
    reason: &str,
    details: Option<&UpdateDetails<'_>>,
    view: &UpdatesView,
    cx: &Context<UpdatesView>,
) -> impl IntoElement {
    let theme = cx.theme();
    let (message, consequence) = if let Some(d) = details {
        (
            msg::updates_insufficient(cx, version, d.summary(active_locale(cx)).to_string()),
            msg::updates_insufficient_consequence(cx),
        )
    } else {
        (
            msg::updates_unverifiable(cx, version),
            msg::updates_unverifiable_consequence(cx),
        )
    };
    let title = msg::updates_warning(cx);
    let name = crate::error_copy::about(
        title.clone(),
        msg::error_with_detail(cx, message.to_string(), reason),
        cx,
    );
    v_flex()
        .px_5()
        .py_4()
        .gap_3()
        .w_full()
        .child(
            v_flex()
                .id("updates-security-warning")
                .probe("updates/security-warning", gpui::Role::Alert, name)
                .w_full()
                .px_3()
                .py_3()
                .gap_2()
                .rounded_md()
                .bg(theme.danger.opacity(0.08))
                .child(div().font_semibold().text_color(theme.danger).child(title))
                .child(div().text_sm().text_color(theme.danger).child(message)),
        )
        .child(div().text_sm().child(gpui::text!(consequence)))
        .children(details.and_then(|d| render_omissions(d, cx)))
        .children(details.is_none().then(|| {
            Section::new("diagnostic", msg::updates_diagnostic(cx))
                .row(reason)
                .render(view, cx)
        }))
        .children(details.map(|d| render_sections(d, None, view, cx)))
}

/// A refresh can replace the offered release between rendering and a
/// click. Key both the control and its action to the evidence on screen.
fn approval_for(release: &VerifiedRelease) -> (String, String) {
    (
        release.version.clone(),
        release.approval_digest().to_owned(),
    )
}

fn render_claims_changed(
    release: &VerifiedRelease,
    comparison: &ClaimsComparison,
    view: &UpdatesView,
    cx: &Context<UpdatesView>,
) -> impl IntoElement {
    let theme = cx.theme();
    let details = UpdateDetails::from_release(release);
    let shown = approval_for(release);
    let mut table = v_flex().w_full().gap_2().text_sm();
    for (i, delta) in comparison.deltas.iter().enumerate() {
        if details.explains(delta) {
            continue;
        }
        let side = |value: &Option<String>| match value {
            Some(value) => value.clone(),
            None => msg::updates_difference_absent(cx).to_string(),
        };
        let text = format!(
            "{}\n{}\n{}",
            delta.key,
            msg::updates_difference_expected(cx, side(&delta.expected)),
            msg::updates_difference_attested(cx, side(&delta.attested)),
        );
        table = table.child(selectable(format!("difference/{i}"), text, cx));
    }

    v_flex()
        .px_5()
        .py_4()
        .gap_3()
        .w_full()
        .child({
            let warning = msg::updates_review_version(cx, release.version.as_str());
            div()
                .id("update-warning")
                .probe("updates/review-warning", gpui::Role::Alert, warning.clone())
                .font_semibold()
                .text_color(theme.danger)
                .child(warning)
        })
        .child(
            div()
                .text_sm()
                .child(gpui::text!(msg::updates_review_note(cx))),
        )
        .children(render_omissions(&details, cx))
        .child(render_chain(release, cx))
        .child(table)
        .child(render_sections(&details, Some(release), view, cx))
        .child(
            h_flex().w_full().gap_2().child(
                // Probed wrapper for the a11y role/label — shrink-wraps the
                // button so its bounds are an honest click target.
                div()
                    .id(SharedString::from(format!(
                        "approve-{}-{}",
                        shown.0, shown.1
                    )))
                    .probe(
                        "updates/accept-claims",
                        gpui::Role::Button,
                        msg::updates_treat_as_update(cx),
                    )
                    .on_click(cx.listener(move |this, _, _, cx| this.approve(&shown, cx)))
                    .child(
                        Button::new("treat-as-update")
                            .role(RoleOverride::Presentational)
                            .outline()
                            .label(msg::updates_treat_as_update(cx))
                            .small()
                            .tab_stop(false),
                    ),
            ),
        )
}

fn render_chain(release: &VerifiedRelease, cx: &gpui::App) -> impl IntoElement {
    let mut col = v_flex().w_full().gap_2().text_sm();
    if !release.skipped_versions.is_empty() {
        let text = crate::i18n::msg::updates_skipped_versions(
            cx,
            crate::i18n::fmt::enumeration(cx, &release.skipped_versions),
        );
        col = col.child(
            div()
                .id("updates-skipped-versions")
                .probe("updates/skipped-versions", gpui::Role::Label, text.clone())
                .child(text),
        );
    }
    if release.checkpoint {
        let text = crate::i18n::msg::updates_checkpoint(cx);
        col = col.child(
            div()
                .id("updates-checkpoint")
                .probe("updates/checkpoint", gpui::Role::Label, text.clone())
                .child(text),
        );
    }
    col
}
