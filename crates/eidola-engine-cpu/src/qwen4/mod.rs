//! Qwen4 on [`crate::recurrent`]'s executor and dense oracle.

pub mod executor;
pub mod oracle;

pub use executor::{Qwen4CpuExecutor, Qwen4CpuExecutorConfig};
pub use oracle::{Qwen4DenseOracle, Qwen4DenseRun};
