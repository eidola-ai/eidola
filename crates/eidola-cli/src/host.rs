//! Foreground profile owner for a shell, service manager, or container.
use std::path::PathBuf;
use std::sync::Arc;

use eidola_app_core::AppCore;
use eidola_app_core::error::AppError;
use eidola_app_core::ipc::listener;
use eidola_app_core::proxy::ProxySettingsUpdate;
use tokio::signal::unix::{SignalKind, signal};

pub fn run(config: PathBuf, data: PathBuf, enable_proxy: bool) -> Result<(), AppError> {
    let core = Arc::new(AppCore::new(config, data)?);
    core.start_profile_host()?;
    let proxy = &core.proxy_listener;
    let result = core.runtime().block_on(async {
        let io_failure = |error: std::io::Error| AppError::Internal {
            message: error.to_string(),
        };
        let mut term = signal(SignalKind::terminate()).map_err(io_failure)?;
        let mut interrupt = signal(SignalKind::interrupt()).map_err(io_failure)?;
        let update = enable_proxy.then(|| ProxySettingsUpdate {
            enabled: Some(true),
            ..Default::default()
        });
        let (_, bound) = proxy.reconcile(&core, update).await?;
        if enable_proxy {
            bound?;
        } else if let Err(error) = bound {
            // Keep the control socket available to repair an unusable saved binding.
            eprintln!("could not start the saved inference listener: {error}");
        }
        if let Some(address) = proxy.address() {
            eprintln!("inference proxy listening on {address}");
            if !address.ip().is_loopback() {
                eprintln!("warning: non-loopback inference is plaintext HTTP");
            }
        }
        let socket = listener::serve(&core).map_err(io_failure)?;
        eprintln!("serving profile on {:?}", socket.path());
        tokio::select! { _ = term.recv() => (), _ = interrupt.recv() => () }
        socket.close();
        Ok(())
    });
    proxy.retire();
    core.shutdown_engines();
    result
}
