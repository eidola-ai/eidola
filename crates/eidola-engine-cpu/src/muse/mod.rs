//! [`MuseCpuExecutor`]: the serving core's executor for Muse Glimmer 1.5 over the model
//! crate's reference numerics, with f32 KV paged per group, without drafting. Doctrine:
//! this crate's `AGENTS.md`.
//!
//! * [`executor`] — [`MuseCpuExecutor`], the [`eidola_engine::executor::Executor`] over
//!   [`eidola_engine_model::muse::MuseModel`].
//! * [`oracle`] — the dense oracle it is diffed against: the reference forward over a
//!   whole sequence.

pub mod executor;
pub mod oracle;

pub use executor::{MuseCpuExecutor, MuseCpuExecutorConfig, RowRecord};
pub use oracle::{MuseDenseOracle, MuseDenseRun};
