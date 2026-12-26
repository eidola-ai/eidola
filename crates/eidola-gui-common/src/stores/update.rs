//! `UpdateStore` — the verified update-notification state. Migrated almost
//! verbatim from the old `Core`'s update fields; this flow was already
//! doctrine-shaped (its own per-operation in-flight flag, never the shared
//! busy gate), so it is the pattern everything else converges to.

use std::sync::Arc;

use eidola_app_core::AppCore;
use eidola_app_core::updates::{InstallFailure, InstallStatus, UpdateCheckSnapshot};
use gpui::{Context, Task};

pub struct UpdateStore {
    app_core: Option<Arc<AppCore>>,
    /// Outcome of the most recent completed check (manual or background poll).
    snapshot: Option<UpdateCheckSnapshot>,
    /// True while a manual check is in flight. This is a *per-operation*
    /// in-flight flag, not a shared busy gate — it gates only this store's
    /// own re-entry.
    checking: bool,
    /// Supersede slot for a manual check.
    task: Option<Task<()>>,
    /// Where installing the offered update stands in this process.
    install_status: InstallStatus,
    /// The install the user asked for, while it runs.
    install_task: Option<Task<()>>,
    /// Set once this process has begun handing off to the updated app, so a
    /// second notice cannot start it twice.
    relaunching: bool,
    /// The save that comes before the hand-off.
    restart_task: Option<Task<()>>,
}

impl UpdateStore {
    pub fn new(app_core: Option<Arc<AppCore>>) -> Self {
        Self {
            app_core,
            snapshot: None,
            checking: false,
            task: None,
            install_status: InstallStatus::Idle,
            install_task: None,
            relaunching: false,
            restart_task: None,
        }
    }

    /// A stub store with a fixture snapshot / in-flight flag (tests).
    pub fn stub(snapshot: Option<UpdateCheckSnapshot>, checking: bool) -> Self {
        Self {
            app_core: None,
            snapshot,
            checking,
            task: None,
            install_status: InstallStatus::Idle,
            install_task: None,
            relaunching: false,
            restart_task: None,
        }
    }

    pub fn install_status(&self) -> &InstallStatus {
        &self.install_status
    }

    /// Install the offered update, then restart into it.
    ///
    /// **The restart follows whoever asked for the install.** Started here,
    /// it follows this call's own result. Started by `eidola update install`
    /// over the control socket, it waits for that command's separate
    /// `update.restart` ([`Self::refresh`]), which it sends only once the
    /// install's response has reached it: quitting on the status change
    /// alone would close the socket under a response still being written.
    pub fn install(&mut self, cx: &mut Context<Self>) {
        if self.install_task.is_some() {
            return;
        }
        let Some(core) = self.app_core.clone() else {
            return;
        };
        self.install_task = Some(cx.spawn(async move |this, cx| {
            let status = core.update_install().await;
            let _ = this.update(cx, |this, cx| {
                this.install_task = None;
                this.install_status = status;
                // This window asked, so its own answer is the cue.
                this.restart_if_installed(cx);
                cx.notify();
            });
        }));
        cx.notify();
    }

    /// Test seam: where installing stands.
    #[doc(hidden)]
    pub fn set_install_status_for_test(&mut self, status: InstallStatus, cx: &mut Context<Self>) {
        self.install_status = status;
        cx.notify();
    }

    /// Test seam: the install has finished, and this window asked for it.
    #[doc(hidden)]
    pub fn installed_for_test(&mut self, cx: &mut Context<Self>) {
        self.install_status = InstallStatus::Installed {
            version: "9.9.9".into(),
            restart: true,
        };
        self.restart_if_installed(cx);
        cx.notify();
    }

    /// Save what is unsaved, then hand off to the installed app: start it once
    /// this process exits, and quit. If the save fails this process stays, and
    /// says why: what is on screen is then the only copy.
    fn restart_if_installed(&mut self, cx: &mut Context<Self>) {
        if self.relaunching {
            return;
        }
        let InstallStatus::Installed { restart: true, .. } = self.install_status else {
            return;
        };
        let Some(core) = self.app_core.clone() else {
            return;
        };
        self.relaunching = true;
        // The new process starts in the mode this one was launched in.
        let args = crate::host::relaunch_args(cx);
        let saving = crate::host::save_all(cx);
        self.restart_task = Some(cx.spawn(async move |this, cx| {
            let saved = saving.await;
            let _ = this.update(cx, |this, cx| {
                match saved.and_then(|()| core.update_relaunch(&args)) {
                    Ok(()) => cx.quit(),
                    Err(e) => {
                        this.relaunching = false;
                        this.install_status = InstallStatus::Failed {
                            version: None,
                            cause: InstallFailure::Restart,
                            message: e.to_string(),
                        };
                        cx.notify();
                    }
                }
            });
        }));
    }

    pub fn snapshot(&self) -> Option<&UpdateCheckSnapshot> {
        self.snapshot.as_ref()
    }

    pub fn checking(&self) -> bool {
        self.checking
    }

    /// Re-read the persisted last-check snapshot (bus-driven on
    /// `Change::UpdateState`, and on construction so a poll result that landed
    /// while no window was open is reflected on next open).
    pub fn refresh(&mut self, cx: &mut Context<Self>) {
        if let Some(core) = self.app_core.as_ref() {
            self.snapshot = core.last_update_check();
            self.install_status = core.update_install_status();
            if core.update_restart_requested() {
                self.restart_if_installed(cx);
            }
            cx.notify();
        }
    }

    /// Pull the persisted last-check snapshot into the cache (alias of
    /// `refresh`, kept for the view's construction-time call).
    pub fn load_last(&mut self, cx: &mut Context<Self>) {
        self.refresh(cx);
    }

    /// Run a manual update check. Its own `checking` flag makes re-entry a
    /// no-op while one is in flight (so the constructor-triggered check and a
    /// menu re-check are naturally idempotent).
    pub fn check_now(&mut self, cx: &mut Context<Self>) {
        if self.checking {
            return;
        }
        let Some(core) = self.app_core.clone() else {
            return;
        };
        self.checking = true;
        cx.notify();
        self.task = Some(cx.spawn(async move |this, cx| {
            let snapshot = core.update_check().await;
            let _ = this.update(cx, |this, cx| {
                this.checking = false;
                this.snapshot = Some(snapshot);
                this.task = None;
                cx.notify();
            });
        }));
    }

    /// Record the user's explicit "treat as update" decision for a
    /// claims-changed release, then refresh the cached snapshot.
    pub fn accept_changed_claims(
        &mut self,
        version: String,
        manifest_sha256: String,
        cx: &mut Context<Self>,
    ) {
        let Some(core) = self.app_core.as_ref() else {
            return;
        };
        if core.accept_changed_claims(version, manifest_sha256).is_ok() {
            self.snapshot = core.last_update_check();
        }
        cx.notify();
    }

    /// Start the app-core background poll loop (launch + every ~6h).
    /// Idempotent; no-op on a stub.
    pub fn start_polling(&self) {
        if let Some(core) = self.app_core.as_ref() {
            core.start_update_polling();
        }
    }
}
