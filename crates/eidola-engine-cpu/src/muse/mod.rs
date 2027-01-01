//! [`MuseCpuExecutor`]: the serving core's executor for Muse Glimmer 1.5 over the model
//! crate's reference numerics, with f32 KV paged per group, drafting with its DFlash-2
//! drafter. Doctrine: this crate's `AGENTS.md`.
//!
//! * [`executor`] — [`MuseCpuExecutor`], the [`eidola_engine::executor::Executor`] over
//!   [`eidola_engine_model::muse::MuseModel`] and
//!   [`eidola_engine_model::muse::MuseDrafter`].
//! * [`selector`] — the path a request takes through a drafted block: its own sampling over
//!   the selector's scores.
//! * [`oracle`] — the dense oracle it is diffed against: the reference forward over a
//!   whole sequence, and the drafter over that forward's streams.

pub mod executor;
pub mod oracle;
pub mod selector;

pub use executor::{MuseCpuExecutor, MuseCpuExecutorConfig, ReplaceDrafts, RowRecord};
pub use oracle::{MuseDenseOracle, MuseDenseRun};
pub use selector::seeded_path;
