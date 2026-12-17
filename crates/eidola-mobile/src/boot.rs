//! Booting the app on its shell, and the provisional-activation handshake.
//!
//! 1. `shell.hello`: a shell without the contract this app needs is refused
//!    ([`ShellError::Contract`]) before anything else is asked of it.
//! 2. The profile is loaded whole from the shell's files
//!    ([`HostProfile::load`]) and [`AppCore::on_host`] opens it, with every
//!    request going out through the shell's pipe ([`ShellDialer`]).
//! 3. [`AppCore::open_database`]: the database opens and its schema is one
//!    this build accepts (on a first launch, it is created).
//! 4. [`AppCore::flush_storage`]: everything that wrote has reached the shell
//!    and is synced.
//! 5. `bundle.confirm`.
//!
//! **A bundle on trial holds its migration.** The bundle before it, which the
//! shell falls back to, cannot read a database this one has migrated. So when
//! the serving bundle is unconfirmed and opening the database migrates it, the
//! writes stay in memory ([`ProfileImage::hold_migration`]), step 4 waits, and
//! [`confirm`] writes them once the shell has confirmed the bundle. A trial
//! that ends before then leaves the profile as the earlier bundle left it.
//!
//! **Boot health is judged here, and only here**: a bundle is healthy once it
//! runs, speaks to its shell, and has the profile open and durable — the
//! whole path from a tap on the icon to a core that can serve the user. The
//! network is no part of it, so a bundle booted offline (or against a
//! gateway that is down) still confirms; a bundle that cannot open the
//! profile never confirms, and the shell falls back at the next launch.
//!
//! **The interface confirms after it has drawn.** [`prepare`] is steps 1–4 and
//! [`confirm`] is step 5, so the app (`crate::ui`) can open its window between
//! them and confirm only once the first frame showing the booted app has been
//! drawn: a bundle that boots but cannot draw never confirms either, and falls
//! back the same way. [`boot`] is the two in a row, for a host with nothing to
//! draw (the self-test, the native tests).

use std::path::PathBuf;
use std::sync::Arc;

use eidola_app_core::AppCore;
use eidola_app_core::error::AppError;
use eidola_app_core::storage::{HostProfile, ProfileImage};
use eidola_app_core::transport::HostNetwork;
use rustls::pki_types::CertificateDer;

use crate::client::{ShellClient, Transport};
use crate::files::ShellFiles;
use crate::protocol::{BundleState, Hello, ShellError};
use crate::socket::ShellDialer;

/// The profile's name: the key of its single-writer lock (held in process on
/// wasm32). Its files are the shell's file directory; nothing is read from
/// this path.
pub const PROFILE: &str = "eidola";

/// What a boot is given beyond the shell.
#[derive(Default)]
pub struct BootOptions {
    /// Overrides [`PROFILE`]: natively the lock is a real file lock, so a
    /// native test names a directory of its own.
    pub profile: Option<PathBuf>,
    /// TLS roots trusted beside the built-in ones (a development server's
    /// CA); attestation is unaffected.
    pub extra_tls_roots: Vec<CertificateDer<'static>>,
    /// Overrides [`crate::socket::RECEIVE_MAX`].
    pub receive_max: Option<usize>,
}

/// Why a boot failed, by step.
#[derive(Debug, thiserror::Error)]
pub enum BootError {
    #[error("the shell: {0}")]
    Shell(#[from] ShellError),
    #[error("the profile: {0}")]
    Profile(#[from] AppError),
    #[error("confirming the bundle: {0}")]
    Confirm(ShellError),
}

impl BootError {
    /// Whether this failure of [`confirm`] means nothing more can be kept in
    /// `profile`: its held migration stays held, or could not be written. Any
    /// other leaves a session that works; the shell judges the bundle at the
    /// next launch.
    pub fn ends_session(&self, profile: &ProfileImage) -> bool {
        !matches!(self, Self::Confirm(_)) || profile.held()
    }
}

/// A booted app.
pub struct Booted<T> {
    pub core: AppCore,
    pub hello: Hello,
    pub client: ShellClient<T>,
    /// The bundle state after `bundle.confirm`.
    pub bundle: BundleState,
}

/// A prepared app: the shell checked, the profile open, and durable unless a
/// migration is held; the bundle not yet confirmed.
pub struct Prepared<T> {
    pub core: AppCore,
    pub hello: Hello,
    pub client: ShellClient<T>,
    /// The profile `core` runs on, for [`confirm`].
    pub profile: ProfileImage,
}

/// Boot on `client`'s shell, and confirm the bundle once healthy.
pub async fn boot<T: Transport>(
    client: ShellClient<T>,
    options: BootOptions,
) -> Result<Booted<T>, BootError> {
    let prepared = prepare(client, options).await?;
    let bundle = confirm(&prepared.client, &prepared.profile).await?;
    Ok(Booted {
        core: prepared.core,
        hello: prepared.hello,
        client: prepared.client,
        bundle,
    })
}

/// Steps 1–4: the shell's contract, the profile, the database, and a flush
/// of whatever opening it wrote. Everything boot health asks but the
/// confirmation.
pub async fn prepare<T: Transport>(
    client: ShellClient<T>,
    options: BootOptions,
) -> Result<Prepared<T>, BootError> {
    let hello = client.hello().await?;
    hello.check()?;
    let on_trial = !client.bundle_state().await?.serving.confirmed;
    let (core, profile) = open(&client, options, on_trial).await?;
    core.open_database().await?;
    settle(&profile).await?;
    Ok(Prepared {
        core,
        hello,
        client,
        profile,
    })
}

/// Wait until everything written to `profile` is durable, unless a migration
/// holds it all back until [`confirm`].
pub async fn settle(profile: &ProfileImage) -> Result<(), AppError> {
    if profile.held() {
        return Ok(());
    }
    profile.flush().await
}

/// Step 5: tell the shell this bundle is healthy (`bundle.confirm`), then
/// write the migration it held, if any. One the shell did not confirm stays
/// held ([`ProfileImage::held`]): nothing made in this session will be kept.
pub async fn confirm<T: Transport>(
    client: &ShellClient<T>,
    profile: &ProfileImage,
) -> Result<BundleState, BootError> {
    let state = client.bundle_confirm().await.map_err(BootError::Confirm)?;
    if profile.held() {
        profile.release();
        profile.flush().await?;
    }
    Ok(state)
}

/// Load the profile from the shell's files and open a core on it, its
/// network the shell's pipe. `on_trial` holds a migration's writes.
pub async fn open<T: Transport>(
    client: &ShellClient<T>,
    options: BootOptions,
    on_trial: bool,
) -> Result<(AppCore, ProfileImage), AppError> {
    let files = Arc::new(ShellFiles::new(client.clone()));
    let name = options.profile.unwrap_or_else(|| PathBuf::from(PROFILE));
    let profile = HostProfile::load(name, files).await?;
    let image = profile.image().clone();
    if on_trial {
        image.hold_migration();
    }
    let mut dialer = ShellDialer::new(client.clone());
    if let Some(max) = options.receive_max {
        dialer = dialer.receive_max(max);
    }
    let core = AppCore::on_host(
        profile,
        Some(HostNetwork {
            dialer: Arc::new(dialer),
            extra_tls_roots: options.extra_tls_roots,
        }),
    )?;
    Ok((core, image))
}
