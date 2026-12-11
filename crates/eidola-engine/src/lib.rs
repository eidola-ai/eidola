//! Serving core: executor interface, scheduler, paged KV cache, prefix cache, and speculative decoding.
//!
//! * [`executor`] — the seam between the host engine and whatever runs the model.
//! * [`spec`] — the model/memory description an executor reports.
//! * [`kv`] — paged KV manager and salted prefix cache.
//! * [`kv_cipher`] — the cipher idle prefix-cache KV is held under.
//! * [`engine`] — the scheduler and request lifecycle.
//! * [`sampling`] — CPU reference sampling and speculative acceptance.
//! * [`secret`], [`hash`] — cache keys, salts, and the block-hash chain.
//! * [`span`] — which positions an executor with a chunk grid runs chunked.
//! * [`mock`] — a deterministic mock executor for tests and simulation.
//!
//! Doctrine lives in this crate's `AGENTS.md`.

pub mod engine;
pub mod executor;
pub mod hash;
pub mod kv;
pub mod kv_cipher;
pub mod mock;
pub mod sampling;
pub mod secret;
pub mod span;
pub mod spec;
