//! [`Qwen4CpuExecutor`]: the serving core's executor for Qwen4 over the model crate's
//! reference numerics: the attention layers' KV, indexer keys and the drafter's paged per
//! group, the DeltaNet layers' recurrent state and the n-gram injections' convolution
//! history kept together as buffers at block boundaries with a per-slot tail of inputs,
//! and MTP drafting. Doctrine: this crate's `AGENTS.md`.
//!
//! * [`executor`] — [`Qwen4CpuExecutor`], the [`eidola_engine::executor::Executor`] over
//!   [`eidola_engine_model::qwen4::Qwen4Model`].
//! * [`oracle`] — the dense oracle it is diffed against: the reference forward over a
//!   whole sequence, the drafter's rows, and the draft chain.

pub mod executor;
pub mod oracle;
mod state;

pub use executor::{Qwen4CpuExecutor, Qwen4CpuExecutorConfig, Qwen4RowRecord, Qwen4StoredState};
pub use oracle::{Qwen4DenseOracle, Qwen4DenseRun, qwen4_check_generation};
pub use state::Qwen4State;
