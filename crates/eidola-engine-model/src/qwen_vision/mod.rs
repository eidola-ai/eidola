//! The vision encoder of Qwen3.5, Qwen3.8 and Qwen4: an image's patches to the
//! embeddings its tokens take in the text model.
//!
//! The three checkpoints hold the same encoder at different sizes, in BF16 even where
//! the text model is FP8 ([`config`]).
//!
//! - [`weights`] opens its tensors (`model.visual.*`), the large ones left in the
//!   mapped checkpoint.
//! - [`forward`] runs it, in slices of whole layers ([`Encoding`]): an image cannot be
//!   cut by position, since every patch attends to every other.
//! - [`gelu`] holds the two activations.
//! - [`positions`] gives a prompt's tokens their three-axis rotary positions.
//!
//! The reference is Transformers' `Qwen3_5VisionModel`, whose Qwen4 counterpart is the
//! same code. Its rounding points are followed as written; what it leaves to PyTorch is
//! fixed as `golden/qwen/qwen_golden/pinned_vision.py` lists, and the forward equals
//! the reference so pinned bit for bit. Not read by the text forwards, which embed a
//! vision placeholder from its own row.

pub mod config;
pub mod forward;
pub mod gelu;
pub mod positions;
pub mod weights;

pub use config::VisionConfig;
pub use forward::{Encoding, VisionModel};
pub use positions::{RopePositions, rope_positions};
pub use weights::VisionWeights;
