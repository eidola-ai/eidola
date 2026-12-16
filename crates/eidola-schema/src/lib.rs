//! The PostgreSQL schema the gateway, the account service and the billing
//! worker share, and the migrations that bring the live database to it.
//!
//! [`SCHEMA`] is the fresh-start baseline: what a new database is created
//! from, and what tests apply. It always equals the frozen anchor
//! (`migrations/0000_v0.1.0.sql`) with every numbered migration applied in
//! order; `tests/migrations.rs` holds the two to the same catalog. Steps that
//! must wait for older binaries to retire sit in `migrations/deferred/` until
//! they are applied. See `README.md` for the doctrine and how to apply a
//! migration by hand.

/// The whole schema, for a fresh database.
pub const SCHEMA: &str = include_str!("../schema.sql");
