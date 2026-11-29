//! Tor as a transport for Eidola's client.
//!
//! Eidola runs TLS and per-handshake enclave attestation in its own code,
//! over whatever byte stream a [`tinfoil_verifier::pipe::Dialer`] opens. This
//! crate supplies the Tor one:
//!
//! - [`Tor`]: one Arti client (from Eidola's fork), keeping its state and its
//!   directory cache in the profile, with the cache in a Turso database. It
//!   bootstraps on first use, reports a [`TorStatus`], can be put in soft
//!   dormancy, and on a Tor network that no longer supports it stops (and
//!   says [`TorStatus::UpdateRequired`]) instead of exiting the process.
//! - [`TorDialer`]: a `Dialer` that opens streams over Tor, one isolation
//!   group per dialer, resolving names at the exit, with no fallback.
//!
//! Native only: on wasm32 this crate is empty.

#![cfg(not(target_family = "wasm"))]

mod block;
mod dialer;
mod provider;
mod store;
mod tor;

pub use dialer::{DEFAULT_BOOTSTRAP_TIMEOUT, DialError, TorDialer};
pub use tor::{BlockReason, Tor, TorError, TorStatus};
