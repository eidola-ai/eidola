//! CPU reference executor: runs the serving core's steps with the model crate's f32
//! reference numerics, over paged KV, with drafting and on-"device" sampling, one module
//! per architecture.
//!
//! * [`mimo`] — [`mimo::MimoCpuExecutor`], the executor for MiMo-V2.6 over
//!   [`eidola_engine_model::mimo::MimoModel`], with MTP drafting, and its dense
//!   oracle.
//! * [`deepseek`] — [`deepseek::DsCpuExecutor`], the executor for DeepSeek-V4.1 over
//!   [`eidola_engine_model::deepseek::DsModel`]: KV paged in the model's packed formats,
//!   the model split across two logical devices, and its own dense oracle.
//! * [`qwen`] — [`qwen::QwenCpuExecutor`], for Qwen3.8 and Qwen3.5 over
//!   [`eidola_engine_model::qwen::QwenModel`].
//! * [`qwen4`] — [`qwen4::Qwen4CpuExecutor`], for Qwen4 over
//!   [`eidola_engine_model::qwen4::Qwen4Model`].
//! * [`muse`] — [`muse::MuseCpuExecutor`], for Muse Glimmer 1.5 over
//!   [`eidola_engine_model::muse::MuseModel`] and its block drafter, and its dense oracle.
//! * [`recurrent`] — the executor and dense oracle those two share: full-attention KV
//!   paged per group beside a recurrent state kept as buffers at block boundaries and a
//!   per-slot tail of inputs, with MTP drafting.
//!
//! Shared: `page`, the page-owned memory every pool is built from; `maintenance`, a KV
//! group's blocks, host tier and tables, and what a step's maintenance does to them;
//! `rows`, a row's sampling and the step's output; `pool`, the per-layer
//! K|V block pool MiMo-V2.6, Muse and the recurrent models page their KV in; and `state`, the
//! recurrent executor's state buffers and slot tails.
//!
//! Doctrine lives in this crate's `AGENTS.md`.

pub mod deepseek;
mod maintenance;
pub mod mimo;
pub mod muse;
mod page;
mod pool;
pub mod qwen;
pub mod qwen4;
pub mod recurrent;
mod rows;
mod state;
