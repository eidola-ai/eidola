//! From the image file a request carries to the patches a vision encoder reads.
//!
//! [`decode`] is the one place for reading a request's image bytes. It accepts one
//! form of JPEG ([`jpeg`]) whose header is fixed but for the image's size and the
//! quantisation tables, so nothing in a file chooses a table, a layout or an amount
//! of memory beyond the pixels its size names. Everything after it is arithmetic on
//! pixels: [`resize`](Image::resize) to the grid of a model's encoder, and
//! [`Patches`] in the order that encoder takes them.
//!
//! # What holds for any bytes
//!
//! - A file decodes to exactly the size its header declares, or is refused with a
//!   [`Refusal`]; there is no partial image. Nothing panics.
//! - The one allocation is the pixels, [`Size::bytes`], made only once the header is
//!   accepted and the file is long enough to hold that many blocks.
//! - The same file gives the same pixels and the same patches everywhere: the decoder
//!   is integer arithmetic, and a filter's weights are computed in `f64` and rounded to
//!   16 bits, which hides a maths library's last bit.
//!
//! # Agreement with the references
//!
//! Pixels are libjpeg-turbo's default (`islow`) decoding of what an encoder writes
//! (coefficients no image has may clamp differently), and a resize is PyTorch's
//! antialiased one for 8-bit images on a CPU, which is what `torchvision` runs for the
//! released models' processors. Both are exact: `tests/fixtures.rs` holds the patches,
//! bit for bit, to those of the released Qwen and Muse processors (`dev/README.md`).

#![forbid(unsafe_code)]

pub mod jpeg;
mod patches;
mod resize;

pub use jpeg::Refusal;
pub use patches::{Encoder, Grid, Patches};
pub use resize::Filter;

/// The longest side of an accepted image, in pixels.
pub const MAX_SIDE: u32 = 8192;

/// The most pixels of an accepted image.
pub const MAX_PIXELS: u32 = 4_194_304;

/// The most an accepted image's longer side is of its shorter one.
pub const MAX_ASPECT: u32 = 200;

/// Decodes the image file of a request. The accepted format is this line's.
pub fn decode(file: &[u8]) -> Result<Image, Refusal> {
    jpeg::decode(file)
}

/// An image's size in pixels, within the limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Size {
    width: u32,
    height: u32,
}

impl Size {
    /// A size, if an image of it is accepted: [`MAX_SIDE`], [`MAX_PIXELS`] and
    /// [`MAX_ASPECT`], and no empty side.
    pub fn new(width: u32, height: u32) -> Option<Size> {
        let (short, long) = (width.min(height), width.max(height));
        let accepted = short > 0
            && long <= MAX_SIDE
            && width * height <= MAX_PIXELS
            && long <= short * MAX_ASPECT;
        accepted.then_some(Size { width, height })
    }

    pub fn width(self) -> u32 {
        self.width
    }

    pub fn height(self) -> u32 {
        self.height
    }

    /// The bytes an image of this size takes decoded: three a pixel.
    pub fn bytes(self) -> usize {
        self.width as usize * self.height as usize * 3
    }
}

/// 8-bit RGB pixels, interleaved, row by row.
#[derive(Clone, PartialEq, Eq)]
pub struct Image {
    width: usize,
    height: usize,
    rgb: Vec<u8>,
}

impl Image {
    /// An image of pixels already decoded: `height` rows of `width` RGB triples. `None`
    /// if that is not how many there are, or there are none.
    pub fn from_rgb(width: usize, height: usize, rgb: Vec<u8>) -> Option<Image> {
        let bytes = width.checked_mul(height)?.checked_mul(3)?;
        (bytes > 0 && bytes == rgb.len()).then_some(Image { width, height, rgb })
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    /// The pixels: `height` rows of `width` RGB triples.
    pub fn rgb(&self) -> &[u8] {
        &self.rgb
    }
}

/// Its size alone: an image is a request's content.
impl std::fmt::Debug for Image {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Image({}x{})", self.width, self.height)
    }
}
