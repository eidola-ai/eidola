//! Resizing as PyTorch does it for 8-bit images on a CPU with antialiasing, which is
//! what Pillow does too: along the rows, then down the columns, each pass rounding to
//! 8 bits, with a filter widened by the scale when shrinking and its weights rounded to
//! 16-bit fixed point.

use crate::Image;

/// A resampling filter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filter {
    /// Cubic convolution with a = -1/2.
    Bicubic,
    /// Lanczos with three lobes.
    Lanczos,
}

impl Filter {
    /// How far from its centre the filter reaches, in source pixels at full scale.
    fn reach(self) -> f64 {
        match self {
            Filter::Bicubic => 2.0,
            Filter::Lanczos => 3.0,
        }
    }

    fn at(self, x: f64) -> f64 {
        match self {
            Filter::Bicubic => {
                const A: f64 = -0.5;
                let x = x.abs();
                if x < 1.0 {
                    ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
                } else if x < 2.0 {
                    (((x - 5.0) * x + 8.0) * x - 4.0) * A
                } else {
                    0.0
                }
            }
            Filter::Lanczos => {
                let sinc = |x: f64| {
                    if x == 0.0 {
                        return 1.0;
                    }
                    let x = x * std::f64::consts::PI;
                    x.sin() / x
                };
                if (-3.0..3.0).contains(&x) {
                    sinc(x) * sinc(x / 3.0)
                } else {
                    0.0
                }
            }
        }
    }
}

/// What each pixel of a resized line is made of.
struct Weights {
    /// By output pixel: its first source pixel, and where its weights end.
    spans: Vec<(usize, usize)>,
    weights: Vec<i16>,
    /// The weights' fraction bits.
    precision: u32,
}

impl Weights {
    fn new(from: usize, to: usize, filter: Filter) -> Weights {
        let scale = from as f64 / to as f64;
        let widen = scale.max(1.0);
        let reach = filter.reach() * widen;
        let mut spans = Vec::with_capacity(to);
        let mut exact = Vec::with_capacity(to * (2.0 * reach + 2.0) as usize);
        let mut largest = 0.0f64;
        for i in 0..to {
            let centre = scale * (i as f64 + 0.5);
            // Casts saturate, so a span starts no earlier than the line.
            let first = (centre - reach + 0.5) as usize;
            let end = ((centre + reach + 0.5) as usize).min(from);
            let start = exact.len();
            exact.extend((first..end).map(|j| {
                let offset = j as f64 - centre + 0.5;
                filter.at(offset * (1.0 / widen))
            }));
            let sum: f64 = exact[start..].iter().sum();
            for w in &mut exact[start..] {
                *w /= sum;
                largest = largest.max(*w);
            }
            spans.push((first, exact.len()));
        }
        // As many fraction bits as leave the largest weight within 16 bits.
        let fits = |bits: u32| (0.5 + largest * f64::from(1u32 << bits)) < 32768.0;
        let precision = (0..22).find(|p| !fits(p + 1)).unwrap_or(22);
        let one = f64::from(1u32 << precision);
        let weights = (exact.iter())
            .map(|w| (w * one + 0.5f64.copysign(*w)) as i16)
            .collect();
        Weights {
            spans,
            weights,
            precision,
        }
    }

    /// By output pixel: its first source pixel, and its weights.
    fn spans(&self) -> impl Iterator<Item = (usize, &[i16])> {
        let mut start = 0;
        self.spans.iter().map(move |&(first, end)| {
            let weights = &self.weights[start..end];
            start = end;
            (first, weights)
        })
    }

    fn round(&self, sum: i32) -> u8 {
        // `sum` starts at half a unit, so this rounds to nearest.
        (sum >> self.precision).clamp(0, 255) as u8
    }

    fn half(&self) -> i32 {
        1 << (self.precision - 1)
    }
}

impl Image {
    /// The image at `width` by `height` pixels, neither zero. Its own pixels are freed
    /// once the first pass has read them, so at most two images are held at a time.
    pub fn resize(self, width: usize, height: usize, filter: Filter) -> Image {
        assert!(width > 0 && height > 0, "an image has no empty side");
        self.along(width, filter).down(height, filter)
    }

    fn along(self, width: usize, filter: Filter) -> Image {
        if width == self.width {
            return self;
        }
        let weights = Weights::new(self.width, width, filter);
        let mut rgb = vec![0u8; width * self.height * 3];
        let rows = self.rgb.chunks_exact(self.width * 3);
        for (from, to) in rows.zip(rgb.chunks_exact_mut(width * 3)) {
            for ((first, span), pixel) in weights.spans().zip(to.chunks_exact_mut(3)) {
                let mut sums = [weights.half(); 3];
                for (source, &w) in from[first * 3..].chunks_exact(3).zip(span) {
                    for (sum, &v) in sums.iter_mut().zip(source) {
                        *sum += i32::from(w) * i32::from(v);
                    }
                }
                for (out, sum) in pixel.iter_mut().zip(sums) {
                    *out = weights.round(sum);
                }
            }
        }
        Image {
            width,
            height: self.height,
            rgb,
        }
    }

    fn down(self, height: usize, filter: Filter) -> Image {
        if height == self.height {
            return self;
        }
        let weights = Weights::new(self.height, height, filter);
        let stride = self.width * 3;
        let mut rgb = vec![0u8; height * stride];
        let mut sums = vec![0i32; stride];
        for ((first, span), to) in weights.spans().zip(rgb.chunks_exact_mut(stride)) {
            sums.fill(weights.half());
            for (from, &w) in self.rgb[first * stride..].chunks_exact(stride).zip(span) {
                for (sum, &v) in sums.iter_mut().zip(from) {
                    *sum += i32::from(w) * i32::from(v);
                }
            }
            for (out, &sum) in to.iter_mut().zip(&sums) {
                *out = weights.round(sum);
            }
        }
        Image {
            width: self.width,
            height,
            rgb,
        }
    }
}
