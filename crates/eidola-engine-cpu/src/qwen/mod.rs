//! Qwen3.8 and Qwen3.5 on [`crate::recurrent`]'s executor and dense oracle.

pub mod executor;
pub mod oracle;

pub use executor::{QwenCpuExecutor, QwenCpuExecutorConfig};
pub use oracle::{QwenDenseOracle, QwenDenseRun};
