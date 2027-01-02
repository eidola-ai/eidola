//! The grammar of an engine deployment's measured configuration, shared by
//! everything that reads one.
//!
//! An Eidola-hosted engine deployment is a `tinfoil-config.yml` whose
//! `eidola-server-engine` container boots from its environment. Three parties
//! read that config and must agree on what it means, so each rule here is the
//! one function they all call:
//!
//! - the node (`eidola-server-engine`), which boots from the values or
//!   refuses to;
//! - the gateway's build (`engine_trust/manifest.rs`), which refuses a pin
//!   for a config the node would refuse, or that it reads differently;
//! - `measure-enclave`, which turns the config into that pin.
//!
//! The node reads every variable under its environment's prefix
//! ([`crate::env`]: `EIDOLA_ENV_PREFIX`, read bare), and a deployment's config
//! declares the prefix it is read under ([`deployment_env`]), so the names
//! here are bare: `MODEL_ID` is `ENGINE_MODEL_ID` in a config that sets
//! `EIDOLA_ENV_PREFIX: "ENGINE_"`, and `MODEL_ID` in an unprefixed
//! development boot.

#[cfg(feature = "deployment")]
pub mod deployment;
mod draft_steps;
mod grammar;
mod host_memory;
mod sizing;
mod tinfoil;
#[cfg(feature = "deployment")]
pub(crate) mod yaml_events;

pub use crate::architecture::{
    Architecture, HybridDims, MemoryModel, PooledDims, Shape, SparseMoeDims, WindowedDims,
};
pub use draft_steps::*;
pub use grammar::*;
pub use host_memory::*;
pub use sizing::*;
pub use tinfoil::*;
