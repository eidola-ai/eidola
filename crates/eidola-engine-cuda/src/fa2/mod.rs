//! FlashInfer's FA2 paged attention, shared by the executors that run it: the kernels'
//! parameter structs and the batch-invariant work lists ([`plan`]), and the image at head
//! dimension 256 ([`d256`]). MiMo's image, at head dimensions 192 and 128 with sinks, is
//! [`crate::mimo::attention`].

pub mod d256;
pub mod plan;
