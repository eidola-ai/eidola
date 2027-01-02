//! An image cut into the patches a vision encoder reads.

use crate::{Filter, Image};

/// A vision encoder's input format, by model family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoder {
    /// Qwen3.5, Qwen3.8 and Qwen4: 16-pixel patches, resized bicubically. The four
    /// patches of an image token are consecutive, and a patch has its channels in turn,
    /// each with both frames.
    Qwen,
    /// Muse Glimmer 1.5: 14-pixel patches, resized by Lanczos. Patches are in reading
    /// order, and a patch has its two frames in turn, each with every channel.
    Muse,
}

/// Patches along each side of an image token's cell.
const MERGE: usize = 2;

/// An encoder reads video two frames at a time, and an image as both of them.
const FRAMES: usize = 2;

const CHANNELS: usize = 3;

impl Encoder {
    /// A patch's side in pixels.
    pub const fn patch(self) -> usize {
        match self {
            Encoder::Qwen => 16,
            Encoder::Muse => 14,
        }
    }

    /// The side in pixels of the cell one image token stands for.
    pub const fn cell(self) -> usize {
        self.patch() * MERGE
    }

    pub const fn filter(self) -> Filter {
        match self {
            Encoder::Qwen => Filter::Bicubic,
            Encoder::Muse => Filter::Lanczos,
        }
    }

    /// The values the encoder takes for a patch.
    pub const fn patch_values(self) -> usize {
        FRAMES * CHANNELS * self.patch() * self.patch()
    }
}

/// The image tokens an image becomes: rows by columns, neither zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    rows: usize,
    columns: usize,
}

impl Grid {
    pub fn new(rows: u32, columns: u32) -> Option<Grid> {
        (rows > 0 && columns > 0).then_some(Grid {
            rows: rows as usize,
            columns: columns as usize,
        })
    }

    pub fn rows(self) -> usize {
        self.rows
    }

    pub fn columns(self) -> usize {
        self.columns
    }

    pub fn tokens(self) -> usize {
        self.rows * self.columns
    }
}

/// An image's patches in its encoder's order, as 8-bit samples of one frame: a patch's
/// channels in turn, each row by row. [`Patches::write`] gives a patch as the encoder
/// takes it.
#[derive(Clone, PartialEq, Eq)]
pub struct Patches {
    encoder: Encoder,
    grid: Grid,
    samples: Vec<u8>,
}

impl Patches {
    /// `image` resized to `grid` and cut up for `encoder`. It holds the image, and no
    /// more than two of the image, its half-resized form, the resized one and the
    /// patches at a time; each of the last two is three bytes a pixel of the grid.
    pub fn new(image: Image, encoder: Encoder, grid: Grid) -> Patches {
        let (patch, cell) = (encoder.patch(), encoder.cell());
        let (width, height) = (grid.columns * cell, grid.rows * cell);
        let image = image.resize(width, height, encoder.filter());
        let mut samples = Vec::with_capacity(image.rgb.len());
        let mut cut = |row: usize, column: usize| {
            for channel in 0..CHANNELS {
                for y in row * patch..(row + 1) * patch {
                    let start = (y * width + column * patch) * CHANNELS;
                    let line = &image.rgb[start..start + patch * CHANNELS];
                    samples.extend(line.chunks_exact(CHANNELS).map(|pixel| pixel[channel]));
                }
            }
        };
        let (rows, columns) = (grid.rows * MERGE, grid.columns * MERGE);
        match encoder {
            Encoder::Qwen => {
                for row in (0..rows).step_by(MERGE) {
                    for column in (0..columns).step_by(MERGE) {
                        for y in 0..MERGE {
                            for x in 0..MERGE {
                                cut(row + y, column + x);
                            }
                        }
                    }
                }
            }
            Encoder::Muse => {
                for row in 0..rows {
                    for column in 0..columns {
                        cut(row, column);
                    }
                }
            }
        }
        Patches {
            encoder,
            grid,
            samples,
        }
    }

    pub fn encoder(&self) -> Encoder {
        self.encoder
    }

    pub fn grid(&self) -> Grid {
        self.grid
    }

    /// How many patches there are: four an image token.
    pub fn count(&self) -> usize {
        self.grid.tokens() * MERGE * MERGE
    }

    /// Every patch's samples, patch after patch.
    pub fn samples(&self) -> &[u8] {
        &self.samples
    }

    /// Writes patch `index` as its encoder takes it, [`Encoder::patch_values`] values
    /// from -1 to 1. Panics if there is no such patch or `out` is another length.
    pub fn write(&self, index: usize, out: &mut [f32]) {
        assert_eq!(out.len(), self.encoder.patch_values(), "a patch's values");
        let frame = CHANNELS * self.encoder.patch() * self.encoder.patch();
        let samples = &self.samples[index * frame..(index + 1) * frame];
        // What both frames repeat in turn: a channel, or the whole frame.
        let run = match self.encoder {
            Encoder::Qwen => frame / CHANNELS,
            Encoder::Muse => frame,
        };
        for (samples, out) in samples
            .chunks_exact(run)
            .zip(out.chunks_exact_mut(run * FRAMES))
        {
            for out in out.chunks_exact_mut(run) {
                for (out, &sample) in out.iter_mut().zip(samples) {
                    *out = (f32::from(sample) - 127.5) / 127.5;
                }
            }
        }
    }
}

/// Its shape alone: an image is a request's content.
impl std::fmt::Debug for Patches {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Patches { encoder, grid, .. } = self;
        write!(f, "Patches({encoder:?}, {}x{})", grid.rows, grid.columns)
    }
}
