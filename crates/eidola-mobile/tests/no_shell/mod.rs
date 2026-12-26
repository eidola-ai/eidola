//! A host for the interface tests that reach no shell.

use std::sync::Arc;

use eidola_app_core::AppCore;

/// A host with no shell behind it: these tests reach none of its calls.
pub struct NoShell {
    hello: eidola_mobile::protocol::Hello,
}

impl NoShell {
    pub fn new() -> Self {
        Self {
            hello: eidola_mobile::protocol::Hello {
                contract: 2,
                platform: "test".into(),
                shell: "none".into(),
                methods: vec![],
            },
        }
    }
}

impl eidola_mobile::ui::host::Host for NoShell {
    fn hello(&self) -> &eidola_mobile::protocol::Hello {
        &self.hello
    }
    fn open_external(&self, _: String) -> Unanswered<()> {
        Box::pin(async { Err(no_shell()) })
    }
    fn bundle_state(&self) -> Unanswered<eidola_app_core::updater::mobile::BundleState> {
        Box::pin(async { Err(no_shell()) })
    }
    fn check_update(
        &self,
        _: Arc<AppCore>,
    ) -> futures_util::future::LocalBoxFuture<
        'static,
        Result<
            eidola_app_core::updater::mobile::BundleUpdate,
            eidola_app_core::updater::ReleaseCheckError,
        >,
    > {
        Box::pin(async {
            Err(eidola_app_core::updater::ReleaseCheckError::Unreachable(
                "no shell".into(),
            ))
        })
    }
    fn install(
        &self,
        _: Arc<AppCore>,
        _: eidola_app_core::updater::mobile::PendingBundleUpdate,
    ) -> futures_util::future::LocalBoxFuture<
        'static,
        Result<eidola_app_core::updater::mobile::ActivatedBundle, eidola_app_core::error::AppError>,
    > {
        unreachable!("no update is offered")
    }
    fn revert(
        &self,
    ) -> futures_util::future::LocalBoxFuture<
        'static,
        Result<eidola_app_core::updater::mobile::BundleState, eidola_app_core::error::AppError>,
    > {
        unreachable!("nothing reverts")
    }
    fn reload(&self) {}
    fn bundle_text(
        &self,
        _: &'static str,
    ) -> futures_util::future::LocalBoxFuture<'static, Result<String, String>> {
        Box::pin(async { Err("no shell".into()) })
    }
}

type Unanswered<T> =
    futures_util::future::LocalBoxFuture<'static, Result<T, eidola_mobile::protocol::ShellError>>;

fn no_shell() -> eidola_mobile::protocol::ShellError {
    eidola_mobile::protocol::ShellError::Bridge {
        method: "test",
        message: "no shell".into(),
    }
}
