//! The text model's three-axis rotary positions (M-RoPE) for a prompt with images.
//!
//! Every token has a time, a row and a column. Text advances all three together. An
//! image that starts at position `p` gives each of its tokens time `p`, row `p` plus its
//! row in the grid, and column `p` plus its column; what follows starts at
//! `p + max(rows, columns)`. So after an image a token's rotary position is no more than
//! its index in the sequence, and generated tokens go on from [`RopePositions::next`].
//!
//! The text model's rotary frequencies take the axes in turn ([`axis_of`]), and where the
//! three are equal the rotation is [`rope_cos_sin`]'s of that one position.

use eidola_engine_image::Grid;

use crate::attention::rope_cos_sin;
use crate::error::{Error, Result};

/// A token's time, row and column.
pub type Position = [u32; 3];

/// The rotary positions of a sequence's tokens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RopePositions {
    pub tokens: Vec<Position>,
    /// The position of the token after them, on every axis, and one more for each
    /// text token after that.
    pub next: u32,
}

/// The positions of `tokens`, whose images are runs of `image_token`, one token for each
/// cell of its grid in `grids`. Refuses tokens and grids that do not fit each other.
///
/// The reference marks an image by where its run of tokens ends, so it cannot place two
/// images with nothing between them. Here the grid says where the first ends.
pub fn rope_positions(tokens: &[u32], image_token: u32, grids: &[Grid]) -> Result<RopePositions> {
    let mut out = Vec::with_capacity(tokens.len());
    let mut next = 0u32;
    let mut grids = grids.iter();
    while let Some(&token) = tokens.get(out.len()) {
        if token != image_token {
            out.push([next; 3]);
            next += 1;
            continue;
        }
        let refuse = |what: &str| Error::Input(format!("{what} at token {}", out.len()));
        let grid = grids
            .next()
            .ok_or_else(|| refuse("an image with no grid"))?;
        let run = tokens[out.len()..].iter().take(grid.tokens());
        if run.filter(|&&t| t == image_token).count() != grid.tokens() {
            return Err(refuse("an image shorter than its grid"));
        }
        for row in 0..grid.rows() as u32 {
            out.extend((0..grid.columns() as u32).map(|column| [next, next + row, next + column]));
        }
        next += grid.rows().max(grid.columns()) as u32;
    }
    match grids.next() {
        None => Ok(RopePositions { tokens: out, next }),
        Some(_) => Err(Error::Input("a grid with no image".into())),
    }
}

/// The axis that rotary frequency `i` turns by: time, row and column in turn, until an
/// axis has its share of `section`, and time after that. The released models' section is
/// `[11, 11, 10]`.
pub fn axis_of(section: [usize; 3], i: usize) -> usize {
    let axis = i % 3;
    if i / 3 < section[axis] { axis } else { 0 }
}

/// The text model's `(cos, sin)` at `position`, as [`rope_cos_sin`] lays them out.
pub fn mrope_cos_sin(
    inv_freq: &[f32],
    section: [usize; 3],
    position: Position,
) -> (Vec<f32>, Vec<f32>) {
    let by_axis = position.map(|p| rope_cos_sin(inv_freq, p as usize));
    let half = inv_freq.len();
    let pick = |i: usize| &by_axis[axis_of(section, i % half)];
    (0..2 * half).map(|i| (pick(i).0[i], pick(i).1[i])).unzip()
}
