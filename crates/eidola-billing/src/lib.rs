//! Account billing operations shared by the account service, the billing worker
//! and the private support CLI.
//!
//! No account credentials, ACT proofs, nullifiers or inference data belong here.
//! Database transactions own credit effects; Stripe observations reconcile them.

pub mod balance;
mod debt;
#[cfg(test)]
mod equivalence;
pub mod error;
pub mod inbox;
pub mod issuance;
pub mod metrics;
pub mod observation;
pub mod runtime;
pub mod service;
pub mod store;
pub mod stripe;
pub mod webhook;
pub use error::BillingError;
