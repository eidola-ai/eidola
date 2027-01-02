//! The vision encoder's reference forward.
//!
//! Every value between two operations is BF16, as in the reference. An image's patches
//! are embedded, given their place in the learned table (blended between its four
//! nearest entries) and run through the layers, where a patch attends to every other and
//! is rotated by its row and column. Each four patches of an image token are then merged
//! into its embedding.
//!
//! Patches stay in the order [`Patches`] has them, which puts an image token's four
//! together.

use std::path::Path;
use std::sync::Arc;

use eidola_engine_image::{Encoder, Grid, Patches};
use rayon::prelude::*;

use super::config::{MERGE, NORM_EPS, ROPE_THETA, VisionConfig};
use super::gelu::{GELU, GELU_TANH};
use super::weights::{LayerWeights, Linear, Norm, VisionWeights, files};
use crate::attention::{attend, inv_freq_of};
use crate::error::{Error, Result};
use crate::linear::linear_bf16_bias_rows;
use crate::rounding::{bf16_round, bf16_round_slice, det_sin_cos, pinned_sum};
use crate::safetensors::WeightSet;
use crate::tensor::{Matrix, dot};

/// The encoder, ready to run.
pub struct VisionModel {
    weights: VisionWeights,
}

/// An image part of the way through the encoder, for [`VisionModel::advance`]. It holds
/// one row of the encoder's width per patch and the patches' rotation, and is the same
/// however the layers before it were sliced.
pub struct Encoding {
    hidden: Matrix,
    /// By patch: the cosines of its rotation, then the sines, each a head wide.
    rotation: Matrix,
    layer: usize,
}

impl Encoding {
    /// The layers that have run.
    pub fn layers_done(&self) -> usize {
        self.layer
    }

    /// The patches' rows as the next layer reads them.
    pub fn hidden(&self) -> &Matrix {
        &self.hidden
    }
}

impl VisionModel {
    pub fn new(weights: VisionWeights) -> Self {
        VisionModel { weights }
    }

    /// The encoder of the checkpoint in `dir`, opening only the files that hold it.
    pub fn open(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let config = std::fs::read(&path).map_err(|e| Error::io(&path, e))?;
        let config = VisionConfig::from_json_bytes(&config, "config.json")?;
        let store = Arc::new(WeightSet::open_files(&files(dir)?)?);
        Ok(Self::new(VisionWeights::load(&store, config)?))
    }

    pub fn config(&self) -> &VisionConfig {
        &self.weights.config
    }

    /// Embeds an image's patches, before any layer. Refuses patches cut for another
    /// family's encoder.
    pub fn begin(&self, patches: &Patches) -> Result<Encoding> {
        if patches.encoder() != Encoder::Qwen {
            return Err(Error::Input(format!("{patches:?} are not Qwen's")));
        }
        let mut pixels = Matrix::zeros(patches.count(), Encoder::Qwen.patch_values());
        pixels
            .data
            .par_chunks_mut(pixels.cols)
            .enumerate()
            .for_each(|(i, out)| {
                patches.write(i, out);
                bf16_round_slice(out);
            });
        let w = &self.weights;
        let mut hidden = linear(&pixels, &w.patch_embed);
        let places = places(patches.grid());
        let grid = patches.grid();
        let side = w.config.position_side;
        let inv_freq = inv_freq_of(ROPE_THETA, w.config.head_dim() / 2);
        let mut rotation = Matrix::zeros(hidden.rows, 2 * w.config.head_dim());
        (hidden.data.par_chunks_mut(hidden.cols))
            .zip(rotation.data.par_chunks_mut(rotation.cols))
            .zip(&places)
            .for_each(|((hidden, rotation), &[row, column])| {
                let rows = nearest(row, grid.rows() * MERGE, side);
                let columns = nearest(column, grid.columns() * MERGE, side);
                let mut place = vec![0.0f32; hidden.len()];
                for (r, by_row) in rows {
                    for (c, by_column) in columns {
                        let weight = by_row * by_column;
                        for (p, v) in place.iter_mut().zip(w.positions.row(r * side + c)) {
                            *p += v * weight;
                        }
                    }
                }
                for (h, p) in hidden.iter_mut().zip(place) {
                    *h = bf16_round(*h + bf16_round(p));
                }
                rotate_by(&inv_freq, [row, column], rotation);
            });
        Ok(Encoding {
            hidden,
            rotation,
            layer: 0,
        })
    }

    /// Runs the next `layers` layers, or those that are left, and says how many are left
    /// after them.
    pub fn advance(&self, encoding: &mut Encoding, layers: usize) -> usize {
        let all = &self.weights.layers;
        let end = encoding.layer.saturating_add(layers).min(all.len());
        for layer in &all[encoding.layer..end] {
            self.layer(layer, &mut encoding.hidden, &encoding.rotation);
        }
        encoding.layer = end;
        all.len() - end
    }

    /// Merges the patches into one embedding per image token, in the reading order of its
    /// grid. Refuses an encoding with layers left.
    pub fn finish(&self, encoding: Encoding) -> Result<Matrix> {
        let w = &self.weights;
        if encoding.layer != w.layers.len() {
            return Err(Error::Input(format!(
                "{} of {} vision layers have run",
                encoding.layer,
                w.layers.len()
            )));
        }
        let normed = layer_norm(&encoding.hidden, &w.merger_norm);
        let cell = MERGE * MERGE;
        let merged = Matrix::from_vec(normed.rows / cell, normed.cols * cell, normed.data);
        let mut inner = linear(&merged, &w.merger_fc1);
        GELU.apply(&mut inner.data);
        Ok(linear(&inner, &w.merger_fc2))
    }

    /// An image's embeddings, all at once.
    pub fn encode(&self, patches: &Patches) -> Result<Matrix> {
        let mut encoding = self.begin(patches)?;
        self.advance(&mut encoding, usize::MAX);
        self.finish(encoding)
    }

    fn layer(&self, w: &LayerWeights, hidden: &mut Matrix, rotation: &Matrix) {
        let attended = self.attention(w, &layer_norm(hidden, &w.norm1), rotation);
        add(hidden, &attended);
        let mut inner = linear(&layer_norm(hidden, &w.norm2), &w.fc1);
        GELU_TANH.apply(&mut inner.data);
        add(hidden, &linear(&inner, &w.fc2));
    }

    fn attention(&self, w: &LayerWeights, x: &Matrix, rotation: &Matrix) -> Matrix {
        let d = self.weights.config.head_dim();
        let (n, width) = (x.rows, x.cols);
        let qkv = linear(x, &w.qkv);
        // One head's queries, keys or values, patch after patch.
        let split = |part: usize, head: usize| {
            let mut out = Vec::with_capacity(n * d);
            for i in 0..n {
                let at = part * width + head * d;
                out.extend_from_slice(&qkv.row(i)[at..at + d]);
                if part < 2 {
                    let start = out.len() - d;
                    rotate(&mut out[start..], rotation.row(i));
                }
            }
            out
        };
        let scale = (d as f64).powf(-0.5) as f32;
        // By head and then patch, so that a head's keys and values are read in place.
        let mut by_head = vec![0.0f32; n * width];
        for (head, out) in by_head.chunks_exact_mut(n * d).enumerate() {
            let (queries, keys, values) = (split(0, head), split(1, head), split(2, head));
            let keys: Vec<&[f32]> = keys.chunks_exact(d).collect();
            let values: Vec<&[f32]> = values.chunks_exact(d).collect();
            (out.par_chunks_exact_mut(d).zip(queries.par_chunks_exact(d)))
                .for_each(|(out, query)| attend(query, &keys, &values, scale, out));
        }
        let mut joined = Matrix::zeros(n, width);
        for i in 0..n {
            for (head, out) in joined.row_mut(i).chunks_exact_mut(d).enumerate() {
                let at = (head * n + i) * d;
                out.copy_from_slice(&by_head[at..at + d]);
            }
        }
        linear(&joined, &w.proj)
    }
}

/// Each patch's row and column in the image, in the patches' order.
fn places(grid: Grid) -> Vec<[usize; 2]> {
    let mut out = Vec::with_capacity(grid.tokens() * MERGE * MERGE);
    for row in 0..grid.rows() {
        for column in 0..grid.columns() {
            for y in 0..MERGE {
                out.extend((0..MERGE).map(|x| [row * MERGE + y, column * MERGE + x]));
            }
        }
    }
    out
}

/// The two entries of a `side`-long table either side of place `index` among `size`
/// places spread over its whole length, and the share of each.
fn nearest(index: usize, size: usize, side: usize) -> [(usize, f32); 2] {
    let at = index as f32 * (side - 1) as f32 / (size - 1).max(1) as f32;
    let low = at.floor();
    let share = |entry: usize, offset: f32| {
        let distance = ((at - low) - offset).abs();
        (entry.min(side - 1), (1.0 - distance).max(0.0))
    };
    [share(low as usize, 0.0), share(low as usize + 1, 1.0)]
}

/// The cosines and then the sines of a patch's rotation: a quarter of a head by its row, a
/// quarter by its column, and both again. In f32.
fn rotate_by(inv_freq: &[f32], place: [usize; 2], out: &mut [f32]) {
    let quarter = inv_freq.len();
    let (cos, sin) = out.split_at_mut(4 * quarter);
    for (axis, place) in place.into_iter().enumerate() {
        for (i, &f) in inv_freq.iter().enumerate() {
            let (s, c) = det_sin_cos(f64::from(place as f32 * f));
            for half in [0, 2 * quarter] {
                cos[half + axis * quarter + i] = c as f32;
                sin[half + axis * quarter + i] = s as f32;
            }
        }
    }
}

/// Rotates one head of a query or key, in f32 with one rounding.
fn rotate(head: &mut [f32], rotation: &[f32]) {
    let (cos, sin) = rotation.split_at(head.len());
    let half = head.len() / 2;
    for j in 0..half {
        let (a, b) = (head[j], head[j + half]);
        head[j] = bf16_round(a * cos[j] + -b * sin[j]);
        head[j + half] = bf16_round(b * cos[j + half] + a * sin[j + half]);
    }
}

fn linear(x: &Matrix, w: &Linear) -> Matrix {
    linear_bf16_bias_rows(x, &w.weight, &w.bias)
}

/// Each row less its mean, over its deviation, scaled and shifted: in f32 with one
/// rounding, sums in the crate's pinned order.
fn layer_norm(x: &Matrix, w: &Norm) -> Matrix {
    let mut out = x.clone();
    out.data.par_chunks_mut(x.cols).for_each(|row| {
        let n = row.len() as f32;
        let mean = pinned_sum(row) / n;
        for v in row.iter_mut() {
            *v -= mean;
        }
        let inverse = 1.0 / (dot(row, row) / n + NORM_EPS).sqrt();
        for ((v, weight), bias) in row.iter_mut().zip(&w.weight).zip(&w.bias) {
            *v = bf16_round((*v * inverse) * weight + bias);
        }
    });
    out
}

/// `a += b`, each sum rounded.
fn add(a: &mut Matrix, b: &Matrix) {
    for (a, b) in a.data.iter_mut().zip(&b.data) {
        *a = bf16_round(*a + b);
    }
}
