//! Foreground profile owner for a shell, service manager, or container.
use std::path::PathBuf;
use std::sync::Arc;

use eidola_app_core::AppCore;
use eidola_app_core::error::AppError;
use eidola_app_core::ipc::listener;
use eidola_app_core::proxy::ProxySettingsUpdate;
use eidola_app_core::proxy::listener::SHUTDOWN_DRAIN;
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
        // Stop admitting proxied work and give what was admitted a bounded
        // time to finish and settle, with the engines still up to serve it.
        // A second signal stops waiting. Whatever is left keeps its hold for
        // the next start's stranded-hold recovery.
        let running = core.proxy_work().running();
        if running > 0 {
            eprintln!(
                "finishing {running} proxied completion(s), for up to {}s; signal again to stop now",
                SHUTDOWN_DRAIN.as_secs()
            );
        }
        let (left, cut) = tokio::select! {
            drained = core.drain_proxy(SHUTDOWN_DRAIN) => {
                (drained.completions_running, drained.connections_cut)
            }
            _ = term.recv() => (core.proxy_work().running(), true),
            _ = interrupt.recv() => (core.proxy_work().running(), true),
        };
        if left > 0 {
            eprintln!(
                "left {left} proxied completion(s) running; their credits are recovered after the next start"
            );
        } else if cut {
            eprintln!("closed proxy connections still sending an answer");
        }
        Ok(())
    });
    proxy.retire();
    proxy.cut_retired_connections();
    core.shutdown_engines();
    result
}
