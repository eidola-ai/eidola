//! FlashInfer's FA2 paged attention, shared by the executors that run it: the kernels'
//! parameter structs and the batch-invariant work lists ([`plan`]), and the images at head
//! dimensions 256 ([`d256`]) and 128 ([`d128`]). MiMo's image, at head dimensions 192 and
//! 128 with sinks, is [`crate::mimo::attention`].

pub mod d128;
pub mod d256;
pub mod plan;
