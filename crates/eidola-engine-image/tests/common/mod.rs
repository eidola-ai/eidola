//! What the suites share: fixture files, and files made by hand.
#![allow(dead_code)]

use eidola_engine_image::{Encoder, Grid, jpeg};

pub const IMAGES: [&str; 10] = [
    "one", "block", "noise", "coarse", "tall", "wide", "square", "odd", "exact", "screen",
];

pub fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!("tests/fixtures/{name}")).unwrap()
}

/// A file of the accepted form with every quantisation value 1.
pub fn file(width: u16, height: u16, scan: &[u8]) -> Vec<u8> {
    let mut file = jpeg::HEADER.to_vec();
    file[jpeg::SIZE_AT..][..2].copy_from_slice(&height.to_be_bytes());
    file[jpeg::SIZE_AT + 2..][..2].copy_from_slice(&width.to_be_bytes());
    for at in jpeg::QUANTISATION_AT {
        file[at..at + 64].fill(1);
    }
    file.extend(scan);
    file.extend([0xff, 0xd9]);
    file
}

/// A scan from its bits, `0`, `1` and spaces: filled up with ones, and stuffed.
pub fn scan(bits: &str) -> Vec<u8> {
    let bits: Vec<u8> = bits.bytes().filter(|b| *b != b' ').collect();
    let mut out = vec![];
    for byte in bits.chunks(8) {
        let value = (0..8).fold(0, |v, i| v << 1 | u8::from(byte.get(i) != Some(&b'0')));
        out.push(value);
        if value == 0xff {
            out.push(0);
        }
    }
    out
}

/// A grid of about the image's shape.
pub fn grid(encoder: Encoder, width: usize, height: usize) -> Grid {
    let cells = |side: usize| side.div_ceil(encoder.cell()) as u32;
    Grid::new(cells(height), cells(width)).unwrap()
}

/// The generator of `dev/gen_fixtures.py`.
pub struct Noise(pub u32);

impl Noise {
    pub fn byte(&mut self) -> u8 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 24) as u8
    }

    pub fn below(&mut self, end: usize) -> usize {
        let wide = (0..4).fold(0, |v, _| v << 8 | usize::from(self.byte()));
        wide % end
    }
}
