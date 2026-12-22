//! Account billing operations shared by the account service, the billing worker
//! and the private support CLI.
//!
//! No account credentials, ACT proofs, nullifiers or inference data belong here.
//! Database transactions own credit effects; Stripe observations reconcile them.

pub mod balance;
pub mod connection;
mod debt;
#[cfg(test)]
mod equivalence;
pub mod error;
pub mod issuance;
pub mod metrics;
pub mod runtime;
pub mod service;
pub mod store;
pub mod stripe;
pub mod webhook;
pub use error::BillingError;

pub fn tls_config() -> rustls::ClientConfig {
    let mut roots = rustls::RootCertStore::empty();
    roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    rustls::ClientConfig::builder()
        .with_root_certificates(roots)
        .with_no_client_auth()
}
