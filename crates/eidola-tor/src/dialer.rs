//! [`TorDialer`]: `tinfoil_verifier`'s dialer seam, over Tor.

use std::io;
use std::sync::Arc;
use std::time::Duration;

use arti_client::{ErrorKind, HasKind, StreamPrefs};
use tinfoil_verifier::pipe::{BoxFuture, Dialer, PipeStream};

use crate::tor::Shared;

/// How long a dial waits for the client to bootstrap, by default.
///
/// A cold bootstrap takes seconds on a working network; this bounds the wait
/// on one that does not work, after which the dial fails with
/// [`DialError::BootstrapTimedOut`] (and the bootstrap carries on).
pub const DEFAULT_BOOTSTRAP_TIMEOUT: Duration = Duration::from_secs(120);

/// Opens byte streams over Tor, for TLS and attestation to run over
/// (`tinfoil_verifier::pipe`).
///
/// One dialer is one isolation group: every stream it opens may share
/// circuits with its other streams, and never with another dialer's (each
/// carries its own Arti `IsolationToken`). Create one per identity that must
/// not be linkable to another, from [`crate::Tor::dialer`].
///
/// A dial connects by hostname, so the name is resolved by the exit relay,
/// never locally, and an IP literal is passed to the exit as it is. There is
/// no fallback: a dial Tor cannot complete fails.
///
/// The stream buffers writes until it is flushed or a cell fills, as Arti's
/// streams do; TLS flushes after each record it writes.
pub struct TorDialer {
    shared: Arc<Shared>,
    prefs: StreamPrefs,
    bootstrap_timeout: Duration,
}

impl TorDialer {
    pub(crate) fn new(shared: Arc<Shared>, prefs: StreamPrefs) -> Self {
        Self {
            shared,
            prefs,
            bootstrap_timeout: DEFAULT_BOOTSTRAP_TIMEOUT,
        }
    }

    /// This dialer, waiting at most `timeout` for the client to bootstrap.
    pub fn with_bootstrap_timeout(mut self, timeout: Duration) -> Self {
        self.bootstrap_timeout = timeout;
        self
    }

    /// Open a stream to `host:port` through the Tor network.
    ///
    /// As [`Dialer::dial`], but with the typed error.
    pub async fn connect(
        &self,
        host: &str,
        port: u16,
    ) -> Result<arti_client::DataStream, DialError> {
        // An IPv6 literal arrives bracketed, as a URL authority writes it.
        let host = host.trim_start_matches('[').trim_end_matches(']');
        match tokio::time::timeout(self.bootstrap_timeout, self.shared.bootstrap()).await {
            Ok(result) => result?,
            Err(_) => return Err(DialError::BootstrapTimedOut(self.bootstrap_timeout)),
        }
        self.shared
            .client
            .connect_with_prefs((host, port), &self.prefs)
            .await
            .map_err(DialError::from_connect)
    }
}

impl Dialer for TorDialer {
    fn dial<'a>(&'a self, host: &'a str, port: u16) -> BoxFuture<'a, io::Result<PipeStream>> {
        Box::pin(async move {
            let stream = self.connect(host, port).await?;
            Ok(Box::new(stream) as PipeStream)
        })
    }
}

/// Why a dial (or [`crate::Tor::bootstrap`]) failed.
///
/// A dial's `io::Error` carries this as its source:
/// `err.get_ref().and_then(|e| e.downcast_ref::<DialError>())`.
#[derive(Debug, Clone, thiserror::Error)]
#[non_exhaustive]
pub enum DialError {
    /// The Tor network no longer supports this version of the software.
    #[error("the Tor network no longer supports this version of Eidola; update it to use Tor")]
    UpdateRequired,
    /// The client could not bootstrap.
    #[error("Tor could not start: {0}")]
    NotBootstrapped(#[source] arti_client::Error),
    /// The client did not finish bootstrapping in time.
    #[error("Tor did not start within {} seconds", .0.as_secs())]
    BootstrapTimedOut(Duration),
    /// Building a circuit, or the exit's connection, took too long.
    #[error("the connection over Tor timed out: {0}")]
    TimedOut(#[source] arti_client::Error),
    /// The exit relay refused the connection, or the destination refused the
    /// exit.
    #[error("the connection over Tor was refused: {0}")]
    Refused(#[source] arti_client::Error),
    /// The exit relay could not resolve the hostname.
    #[error("the Tor exit could not find the host: {0}")]
    HostNotFound(#[source] arti_client::Error),
    /// The destination is one Tor will not connect to (a local address, a
    /// malformed name).
    #[error("Tor will not connect to that address: {0}")]
    InvalidTarget(#[source] arti_client::Error),
    /// Any other failure on the Tor network.
    #[error("the connection over Tor failed: {0}")]
    Network(#[source] arti_client::Error),
}

/// The class of failure an Arti error kind belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Class {
    UpdateRequired,
    NotBootstrapped,
    TimedOut,
    Refused,
    HostNotFound,
    InvalidTarget,
    Network,
}

fn class_of(kind: ErrorKind) -> Class {
    use ErrorKind as K;
    match kind {
        K::SoftwareDeprecated => Class::UpdateRequired,
        K::BootstrapRequired | K::TorDirectoryUnusable | K::DirectoryExpired => {
            Class::NotBootstrapped
        }
        K::TorNetworkTimeout | K::ExitTimeout | K::RemoteNetworkTimeout => Class::TimedOut,
        K::RemoteConnectionRefused | K::ExitPolicyRejected => Class::Refused,
        K::RemoteHostNotFound | K::RemoteHostResolutionFailed => Class::HostNotFound,
        K::InvalidStreamTarget | K::ForbiddenStreamTarget => Class::InvalidTarget,
        _ => Class::Network,
    }
}

impl DialError {
    /// A failure to bootstrap.
    pub(crate) fn from_bootstrap(e: arti_client::Error) -> Self {
        match class_of(e.kind()) {
            Class::UpdateRequired => DialError::UpdateRequired,
            _ => DialError::NotBootstrapped(e),
        }
    }

    /// A failure to open a stream.
    fn from_connect(e: arti_client::Error) -> Self {
        match class_of(e.kind()) {
            Class::UpdateRequired => DialError::UpdateRequired,
            Class::NotBootstrapped => DialError::NotBootstrapped(e),
            Class::TimedOut => DialError::TimedOut(e),
            Class::Refused => DialError::Refused(e),
            Class::HostNotFound => DialError::HostNotFound(e),
            Class::InvalidTarget => DialError::InvalidTarget(e),
            Class::Network => DialError::Network(e),
        }
    }

    /// The `io::ErrorKind` a dial reports this as.
    pub fn io_kind(&self) -> io::ErrorKind {
        match self {
            DialError::UpdateRequired => io::ErrorKind::Unsupported,
            DialError::NotBootstrapped(_) => io::ErrorKind::NotConnected,
            DialError::BootstrapTimedOut(_) | DialError::TimedOut(_) => io::ErrorKind::TimedOut,
            DialError::Refused(_) => io::ErrorKind::ConnectionRefused,
            DialError::HostNotFound(_) => io::ErrorKind::NotFound,
            DialError::InvalidTarget(_) => io::ErrorKind::InvalidInput,
            DialError::Network(_) => io::ErrorKind::Other,
        }
    }
}

impl From<DialError> for io::Error {
    fn from(e: DialError) -> Self {
        io::Error::new(e.io_kind(), e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_kinds_classify() {
        use ErrorKind as K;
        let table = [
            (K::SoftwareDeprecated, Class::UpdateRequired),
            (K::BootstrapRequired, Class::NotBootstrapped),
            (K::TorDirectoryUnusable, Class::NotBootstrapped),
            (K::DirectoryExpired, Class::NotBootstrapped),
            (K::TorNetworkTimeout, Class::TimedOut),
            (K::ExitTimeout, Class::TimedOut),
            (K::RemoteNetworkTimeout, Class::TimedOut),
            (K::RemoteConnectionRefused, Class::Refused),
            (K::ExitPolicyRejected, Class::Refused),
            (K::RemoteHostNotFound, Class::HostNotFound),
            (K::RemoteHostResolutionFailed, Class::HostNotFound),
            (K::InvalidStreamTarget, Class::InvalidTarget),
            (K::ForbiddenStreamTarget, Class::InvalidTarget),
            (K::NoExit, Class::Network),
            (K::CircuitCollapse, Class::Network),
            (K::Other, Class::Network),
        ];
        for (kind, class) in table {
            assert_eq!(class_of(kind), class, "{kind:?}");
        }
    }

    #[test]
    fn io_errors_carry_the_typed_error() {
        let e: io::Error = DialError::BootstrapTimedOut(Duration::from_secs(3)).into();
        assert_eq!(e.kind(), io::ErrorKind::TimedOut);
        let inner = e.get_ref().and_then(|e| e.downcast_ref::<DialError>());
        assert!(matches!(inner, Some(DialError::BootstrapTimedOut(_))));
        let e: io::Error = DialError::UpdateRequired.into();
        assert_eq!(e.kind(), io::ErrorKind::Unsupported);
    }
}
