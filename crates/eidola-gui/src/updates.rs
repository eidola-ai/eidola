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
    ClaimsComparison, InstallStatus, ReleaseReview, UpdateCheckResult, VerifiedRelease,
};
use gpui::{
    Context, Entity, FocusHandle, InteractiveElement, IntoElement, ParentElement, Render,
    ScrollHandle, SharedString, StatefulInteractiveElement, Styled, Subscription, Window, div,
    prelude::FluentBuilder as _,
};
use gpui_component::RoleOverride;
use gpui_component::{
    ActiveTheme, Disableable, Sizable, StyledExt,
    button::{Button, ButtonVariants},
    h_flex, v_flex,
};

use crate::actions::CloseWindow;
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
            UpdateCheckResult::CheckFailed { message } => UpdatesDisplay::CheckFailed {
                message: message.clone(),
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

/// "just now" / "5m ago" / "3h ago" / "2d ago" — coarse on purpose.
pub fn relative_time(then_ms: i64, now_ms: i64) -> String {
    let delta_s = (now_ms - then_ms).max(0) / 1000;
    match delta_s {
        0..=59 => "just now".into(),
        60..=3599 => format!("{}m ago", delta_s / 60),
        3600..=86_399 => format!("{}h ago", delta_s / 3600),
        _ => format!("{}d ago", delta_s / 86_400),
    }
}

impl Render for UpdatesView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let display = self.display(cx);
        let checking = self.update.read(cx).checking();
        let check_label = if checking { "Checking…" } else { "Check Now" };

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
                checked_at_ms,
            } => render_check_failed(message, *checked_at_ms, cx).into_any_element(),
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
                    .probe("updates/check", gpui::Role::Button, check_label)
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
                            d.tab_stop(false)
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
                        "This build",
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
                        div()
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

fn render_checking(cx: &gpui::App) -> impl IntoElement {
    let theme = cx.theme();
    centered_col()
        .child(div().font_medium().child("Checking for updates…"))
        .child(
            div()
                .text_sm()
                .text_color(theme.muted_foreground)
                .child("Contacting the release feed."),
        )
}

fn render_none_yet(cx: &gpui::App) -> impl IntoElement {
    let theme = cx.theme();
    centered_col().child(
        div()
            .text_color(theme.muted_foreground)
            .child("No update check has completed yet."),
    )
}

fn render_up_to_date(
    latest_version: Option<&str>,
    checked_at_ms: i64,
    cx: &gpui::App,
) -> impl IntoElement {
    let theme = cx.theme();
    let latest_line = match latest_version {
        Some(v) => format!("Latest release: v{v}"),
        None => "No release is marked latest yet.".to_string(),
    };
    centered_col()
        .child(div().font_medium().child("Eidola is up to date."))
        .child(
            div()
                .text_sm()
                .text_color(theme.muted_foreground)
                .child(SharedString::from(latest_line)),
        )
        .child(
            div()
                .text_xs()
                .text_color(theme.muted_foreground)
                .child(SharedString::from(format!(
                    "Last checked {}",
                    relative_time(checked_at_ms, eidola_app_core::now_ms())
                ))),
        )
}

fn render_check_failed(message: &str, checked_at_ms: i64, cx: &gpui::App) -> impl IntoElement {
    // Quiet by design: an offline blip is not a security signal.
    let theme = cx.theme();
    centered_col()
        .child(
            div()
                .text_color(theme.muted_foreground)
                .child("Couldn't check for updates (offline?)."),
        )
        .child(
            div()
                .text_xs()
                .text_color(theme.muted_foreground)
                .child(SharedString::from(message.to_string())),
        )
        .child(
            div()
                .text_xs()
                .text_color(theme.muted_foreground)
                .child(SharedString::from(format!(
                    "Last attempt {}",
                    relative_time(checked_at_ms, eidola_app_core::now_ms())
                ))),
        )
}

fn render_update_available(
    release: &VerifiedRelease,
    view: &UpdatesView,
    cx: &Context<UpdatesView>,
) -> impl IntoElement {
    let theme = cx.theme();
    let details = UpdateDetails::from_release(release);
    let mut col = v_flex()
        .w_full()
        .px_5()
        .py_4()
        .gap_3()
        .child(div().font_semibold().child(SharedString::from(format!(
            "Eidola v{} is available",
            release.version
        ))));
    col = col.children(render_reservations(&details, cx));
    if release.claims_accepted {
        col = col.child(
            div()
                .text_sm()
                .text_color(theme.danger)
                .child("You accepted this release’s changes after reviewing the warning."),
        );
    }

    let status = view.update.read(cx).install_status().clone();
    let (install_label, install_enabled, note): (&str, bool, Option<String>) = match &status {
        InstallStatus::Idle => ("Install and Restart", true, None),
        InstallStatus::Downloading { .. } => ("Downloading…", false, None),
        InstallStatus::Ready { .. } => ("Restart to Update", true, None),
        InstallStatus::Installing { .. } => ("Installing…", false, None),
        InstallStatus::Installed { .. } => ("Restarting…", false, None),
        InstallStatus::Failed { message, .. } => (
            "Try Again",
            true,
            Some(format!("The update was not installed: {message}")),
        ),
        InstallStatus::NotInstallable { reason } => ("", false, Some(reason.clone())),
    };
    if let Some(note) = note {
        col = col.child(
            div()
                .id("install-note")
                .text_xs()
                .text_color(theme.muted_foreground)
                .probe("updates/install-note", gpui::Role::Label, note.clone())
                .child(selectable("install-error".into(), note)),
        );
    }
    let mut buttons = h_flex().gap_3();
    if !matches!(status, InstallStatus::NotInstallable { .. }) {
        // One predicate decides whether the wrapper is a tab stop and
        // whether it carries the activation, as for Check Now.
        let mut wrap = div().id("install-update-wrap").probe(
            "updates/install",
            gpui::Role::Button,
            install_label,
        );
        if install_enabled {
            wrap = wrap.on_click(cx.listener(|this, _, _, cx| {
                this.update.update(cx, |store, cx| store.install(cx));
            }));
        } else {
            wrap = wrap.tab_stop(false);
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
        buttons = buttons.child(
            // Probed wrapper for the a11y role/label — shrink-wraps the button so
            // its bounds are an honest click target.
            div()
                .id("open-release-wrap")
                .probe("updates/view-release", gpui::Role::Button, "View Release…")
                .on_click(cx.listener(|this, _, _, cx| this.open_release_page(cx)))
                .child(
                    Button::new("open-release")
                        .role(RoleOverride::Presentational)
                        .child(crate::theme::button_label("View Release…"))
                        .tab_stop(false),
                ),
        );
    }
    let summary = format!("Verified · {}", details.summary());
    col.child(buttons)
        .child(
            div()
                .id("update-summary")
                .probe("updates/verification", gpui::Role::Label, summary.clone())
                .text_sm()
                .text_color(theme.muted_foreground)
                .child(SharedString::from(summary)),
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
            .sections(release)
            .into_iter()
            .map(|section| section.render(view, cx)),
    )
}

fn render_reservations(details: &UpdateDetails<'_>, cx: &gpui::App) -> Option<impl IntoElement> {
    let reservations = details.reservations();
    if reservations.is_empty() {
        return None;
    }
    let title = "An attestant withheld a claim";
    Some(
        v_flex()
            .id("update-reservations")
            .probe("updates/reservations", gpui::Role::Alert, title)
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
                reservations
                    .into_iter()
                    .enumerate()
                    .map(|(i, text)| selectable(format!("reservation/{i}"), text)),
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
            format!("Self-update blocked for Eidola v{version}. {}", d.summary()),
            "The signatures verified. Too few people affirmed all required claims. Eidola cannot install this release.",
        )
    } else {
        (
            format!("The release marked latest (v{version}) could not be verified."),
            "Eidola has blocked this update. The release could be unsafe. Check the verification details before taking further action.",
        )
    };
    v_flex()
        .px_5()
        .py_4()
        .gap_3()
        .w_full()
        .child(
            v_flex()
                .id("updates-security-warning")
                .probe(
                    "updates/security-warning",
                    gpui::Role::Alert,
                    format!("Security warning. {message} {reason}"),
                )
                .w_full()
                .px_3()
                .py_3()
                .gap_2()
                .rounded_md()
                .bg(theme.danger.opacity(0.08))
                .child(
                    div()
                        .font_semibold()
                        .text_color(theme.danger)
                        .child("Security warning"),
                )
                .child(
                    div()
                        .text_sm()
                        .text_color(theme.danger)
                        .child(SharedString::from(message)),
                ),
        )
        .child(div().text_sm().child(consequence))
        .children(details.and_then(|d| render_reservations(d, cx)))
        .children(details.is_none().then(|| {
            Section::new("diagnostic", "Verification failure")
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
        let text = format!(
            "{}\nExpected    {}\nAttested    {}",
            delta.key,
            delta.expected.as_deref().unwrap_or("absent"),
            delta.attested.as_deref().unwrap_or("absent"),
        );
        table = table.child(selectable(format!("difference/{i}"), text));
    }

    v_flex()
        .px_5()
        .py_4()
        .gap_3()
        .w_full()
        .child(div().id("update-warning")
            .probe("updates/review-warning", gpui::Role::Alert, "Review required")
            .font_semibold().text_color(theme.danger)
            .child(SharedString::from(format!("Review required for Eidola v{}", release.version))))
        .child(div().text_sm().child(
            "The signatures verified. Review the differences before allowing this update. Installation requires a separate action.",
        ))
        .children(render_reservations(&details, cx))
        .child(render_chain(release, cx))
        .child(table)
        .child(render_sections(&details, Some(release), view, cx))
        .child(
            h_flex().w_full().gap_2().child(
                // Probed wrapper for the a11y role/label — shrink-wraps the
                // button so its bounds are an honest click target.
                div()
                    .id(SharedString::from(format!("approve-{}-{}", shown.0, shown.1)))
                    .probe(
                        "updates/accept-claims",
                        gpui::Role::Button,
                        "Treat as Update",
                    )
                    .on_click(cx.listener(move |this, _, _, cx| this.approve(&shown, cx)))
                    .child(
                        Button::new("treat-as-update")
                            .role(RoleOverride::Presentational)
                            .outline()
                            .label("Treat as Update")
                            .small()
                            .tab_stop(false),
                    ),
            ),
        )
}

fn render_chain(release: &VerifiedRelease, cx: &gpui::App) -> impl IntoElement {
    let mut col = v_flex().w_full().gap_2().text_sm();
    if !release.skipped_versions.is_empty() {
        let text =
            crate::i18n::msg::updates_skipped_versions(cx, release.skipped_versions.join(", "));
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

fn centered_col() -> gpui::Div {
    v_flex()
        .px_5()
        .py_4()
        .gap_2()
        .w_full()
        .items_center()
        .pt_8()
}
