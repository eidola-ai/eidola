//! The one accepted form of JPEG, and its decoder.
//!
//! # The form
//!
//! Baseline, 8-bit, YCbCr at full resolution (4:4:4), one interleaved scan, no restart
//! markers, the standard's example Huffman tables, and no application, comment or
//! other segment. The segments come in one order: start, frame, the two quantisation
//! tables (luma, then chroma), the four Huffman tables, scan, end. So the header is
//! [`HEADER_BYTES`] long in every file, and all of it is fixed but the size and the
//! 128 quantisation values. A file is compared with [`HEADER`], not parsed.
//!
//! What `image`'s encoder writes is this form with a JFIF segment after the start
//! marker.
//!
//! The scan must hold exactly the blocks the size calls for: every coefficient in
//! range, one-bits filling the last byte, then the end marker as the file's last two
//! bytes.

use crate::{Image, Size};

/// Why a file is refused. It names a rule and nothing of the file's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// The header is not the accepted form's.
    Header,
    /// The declared size is outside the limits ([`Size::new`]).
    Size,
    /// A quantisation value is zero.
    Quantisation,
    /// The file does not end with the end marker.
    End,
    /// A marker stands inside the scan.
    Marker,
    /// The scan ends before the image does.
    Short,
    /// The scan goes on after the image, or its last byte is not filled with ones.
    Long,
    /// Bits that are no code of their Huffman table.
    Code,
    /// A coefficient past the block's last, or a DC value out of range.
    Coefficient,
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Refusal::Header => "the image is not in the accepted form of JPEG",
            Refusal::Size => "the image's size is outside the limits",
            Refusal::Quantisation => "the image has a quantisation value of zero",
            Refusal::End => "the image does not end with the end marker",
            Refusal::Marker => "the image has a marker inside its scan",
            Refusal::Short => "the image's data ends before the image does",
            Refusal::Long => "the image's data goes on after the image",
            Refusal::Code => "the image's data has an unknown code",
            Refusal::Coefficient => "the image's data has a coefficient out of range",
        })
    }
}

impl std::error::Error for Refusal {}

/// How many of each length (1 to 16 bits) a Huffman table's codes are, and the values
/// they stand for in order (ITU-T T.81, Annex K.3.3).
struct Spec<const N: usize> {
    lengths: [u8; 16],
    values: [u8; N],
}

const LUMA_DC: Spec<12> = Spec {
    lengths: [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
    values: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
};

const CHROMA_DC: Spec<12> = Spec {
    lengths: [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
    values: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
};

#[rustfmt::skip]
const LUMA_AC: Spec<162> = Spec {
    lengths: [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d],
    values: [
        0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
        0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
        0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
        0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
        0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
        0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
        0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
        0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
        0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
        0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
        0xf9, 0xfa,
    ],
};

#[rustfmt::skip]
const CHROMA_AC: Spec<162> = Spec {
    lengths: [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77],
    values: [
        0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
        0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0,
        0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26,
        0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
        0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
        0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
        0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5,
        0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
        0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
        0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
        0xf9, 0xfa,
    ],
};

/// The header's length in every accepted file.
pub const HEADER_BYTES: usize = 605;

/// Where the header has the image's height and width, two bytes each, high byte first.
pub const SIZE_AT: usize = 7;

/// Where the header has the 64 luma and the 64 chroma quantisation values, each in
/// zigzag order.
pub const QUANTISATION_AT: [usize; 2] = [26, 95];

/// The header of every accepted file, with zeros for the size and the quantisation
/// values.
pub const HEADER: [u8; HEADER_BYTES] = header();

const fn header() -> [u8; HEADER_BYTES] {
    let mut out = [0; HEADER_BYTES];
    // Start of image; then a baseline frame of 8-bit samples and three components,
    // each of one sample a pixel: luma by table 0, both chromas by table 1.
    let at = put(&mut out, 0, &[0xff, 0xd8, 0xff, 0xc0, 0, 17, 8]);
    let at = put(&mut out, at + 4, &[3, 1, 0x11, 0, 2, 0x11, 1, 3, 0x11, 1]);
    let at = put(&mut out, at, &[0xff, 0xdb, 0, 67, 0]) + 64;
    let at = put(&mut out, at, &[0xff, 0xdb, 0, 67, 1]) + 64;
    let at = put_table(&mut out, at, 0x00, &LUMA_DC);
    let at = put_table(&mut out, at, 0x10, &LUMA_AC);
    let at = put_table(&mut out, at, 0x01, &CHROMA_DC);
    let at = put_table(&mut out, at, 0x11, &CHROMA_AC);
    // The scan: every component whole, by its own tables.
    let scan = [0xff, 0xda, 0, 12, 3, 1, 0x00, 2, 0x11, 3, 0x11, 0, 63, 0];
    assert!(put(&mut out, at, &scan) == HEADER_BYTES);
    out
}

const fn put(out: &mut [u8; HEADER_BYTES], at: usize, bytes: &[u8]) -> usize {
    let mut i = 0;
    while i < bytes.len() {
        out[at + i] = bytes[i];
        i += 1;
    }
    at + i
}

const fn put_table<const N: usize>(
    out: &mut [u8; HEADER_BYTES],
    at: usize,
    class_and_id: u8,
    spec: &Spec<N>,
) -> usize {
    let at = put(out, at, &[0xff, 0xc4, 0, 19 + N as u8, class_and_id]);
    let at = put(out, at, &spec.lengths);
    put(out, at, &spec.values)
}

/// Codes of up to this many bits are found by one look-up.
const SHORT: u32 = 9;

/// A Huffman table as the decoder reads it.
struct Table {
    /// By the next [`SHORT`] bits: a code's length over its value, or 0 where the code
    /// is longer.
    short: [u16; 1 << SHORT],
    /// By length: one past the last code of it, in the high bits of 16; and the index
    /// of its first value less its first code.
    ends: [u32; 17],
    offsets: [i32; 17],
    values: [u8; 162],
}

impl Table {
    const fn new<const N: usize>(spec: &Spec<N>) -> Table {
        let mut table = Table {
            short: [0; 1 << SHORT],
            ends: [0; 17],
            offsets: [0; 17],
            values: [0; 162],
        };
        let (mut code, mut index, mut length) = (0u32, 0usize, 1u32);
        while length <= 16 {
            table.offsets[length as usize] = index as i32 - code as i32;
            let mut n = 0;
            while n < spec.lengths[length as usize - 1] {
                table.values[index] = spec.values[index];
                if length <= SHORT {
                    let entry = (length as u16) << 8 | spec.values[index] as u16;
                    let (mut i, spare) = (0, SHORT - length);
                    while i < 1 << spare {
                        table.short[(code << spare) as usize + i] = entry;
                        i += 1;
                    }
                }
                code += 1;
                index += 1;
                n += 1;
            }
            table.ends[length as usize] = code << (16 - length);
            code <<= 1;
            length += 1;
        }
        table
    }
}

/// Luma's and chroma's DC and AC tables.
static TABLES: [[Table; 2]; 2] = [
    [Table::new(&LUMA_DC), Table::new(&LUMA_AC)],
    [Table::new(&CHROMA_DC), Table::new(&CHROMA_AC)],
];

/// The fewest bits a pixel block takes: luma's shortest DC code and its end of block,
/// then both chromas'.
const LEAST_BLOCK_BITS: usize = (2 + 4) + 2 * (2 + 2);

/// The largest DC value, either way: a block of one extreme colour is half of it.
const MAX_DC: i32 = 2047;

/// Where in a block, row by row, each coefficient of the zigzag order is.
#[rustfmt::skip]
const ZIGZAG: [u8; 64] = [
     0,  1,  8, 16,  9,  2,  3, 10, 17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// The size of `file`'s image: its header is the accepted form's, and the size is
/// within the limits. [`Size::bytes`] is what [`decode`] then allocates.
pub fn size(file: &[u8]) -> Result<Size, Refusal> {
    let header = file.first_chunk::<HEADER_BYTES>().ok_or(Refusal::Header)?;
    let free = |i: usize| {
        (SIZE_AT..SIZE_AT + 4).contains(&i)
            || QUANTISATION_AT.iter().any(|&at| (at..at + 64).contains(&i))
    };
    let fixed = (header.iter().zip(&HEADER).enumerate()).all(|(i, (a, b))| free(i) || a == b);
    if !fixed {
        return Err(Refusal::Header);
    }
    let side = |at: usize| u32::from(u16::from_be_bytes([header[at], header[at + 1]]));
    Size::new(side(SIZE_AT + 2), side(SIZE_AT)).ok_or(Refusal::Size)
}

/// Decodes `file`, or refuses it whole.
pub fn decode(file: &[u8]) -> Result<Image, Refusal> {
    let size = size(file)?;
    let mut quantisation = [[0i32; 64]; 2];
    for (table, at) in quantisation.iter_mut().zip(QUANTISATION_AT) {
        for (value, &byte) in table.iter_mut().zip(&file[at..at + 64]) {
            if byte == 0 {
                return Err(Refusal::Quantisation);
            }
            *value = i32::from(byte);
        }
    }
    let scan = (file[HEADER_BYTES..].strip_suffix(&[0xff, 0xd9])).ok_or(Refusal::End)?;
    let mut bytes = scan.iter();
    while let Some(&byte) = bytes.next() {
        if byte == 0xff && bytes.next() != Some(&0) {
            return Err(Refusal::Marker);
        }
    }

    let (width, height) = (size.width() as usize, size.height() as usize);
    let blocks = width.div_ceil(8) * height.div_ceil(8);
    if scan.len() * 8 < blocks * LEAST_BLOCK_BITS {
        return Err(Refusal::Short);
    }
    let mut rgb = vec![0u8; size.bytes()];
    let mut bits = Bits::new(scan);
    let mut dc = [0i32; 3];
    let mut samples = [[0u8; 64]; 3];
    for rows in rgb.chunks_mut(8 * width * 3) {
        for x in (0..width).step_by(8) {
            for (c, samples) in samples.iter_mut().enumerate() {
                let kind = c.min(1);
                let mut block = [0i32; 64];
                let last =
                    bits.block(&TABLES[kind], &quantisation[kind], &mut dc[c], &mut block)?;
                inverse_dct(&block, last, samples);
            }
            let across = (width - x).min(8);
            for (y, row) in rows.chunks_exact_mut(width * 3).enumerate() {
                let row = &mut row[x * 3..(x + across) * 3];
                for (i, pixel) in row.chunks_exact_mut(3).enumerate() {
                    let at = y * 8 + i;
                    let [luma, blue, red] = [0, 1, 2].map(|c| i32::from(samples[c][at]));
                    pixel.copy_from_slice(&to_rgb(luma, blue - 128, red - 128));
                }
            }
        }
    }
    bits.finish()?;
    Ok(Image { width, height, rgb })
}

/// BT.601 full range, in 16-bit fixed point as libjpeg rounds it.
fn to_rgb(luma: i32, blue: i32, red: i32) -> [u8; 3] {
    const HALF: i32 = 1 << 15;
    [
        luma + ((91_881 * red + HALF) >> 16),
        luma + ((-22_554 * blue - 46_802 * red + HALF) >> 16),
        luma + ((116_130 * blue + HALF) >> 16),
    ]
    .map(|v| v.clamp(0, 255) as u8)
}

/// The scan's bits. Every `0xff` in it is known to be followed by a stuffed zero.
struct Bits<'a> {
    scan: &'a [u8],
    at: usize,
    /// The next bits, highest first, zeros after the `held` there are.
    next: u64,
    held: u32,
}

impl<'a> Bits<'a> {
    fn new(scan: &'a [u8]) -> Self {
        Bits {
            scan,
            at: 0,
            next: 0,
            held: 0,
        }
    }

    fn fill(&mut self) {
        while self.held <= 56
            && let Some(&byte) = self.scan.get(self.at)
        {
            self.at += 1 + usize::from(byte == 0xff);
            self.next |= u64::from(byte) << (56 - self.held);
            self.held += 8;
        }
    }

    fn skip(&mut self, n: u32) -> Result<(), Refusal> {
        self.held = self.held.checked_sub(n).ok_or(Refusal::Short)?;
        self.next <<= n;
        Ok(())
    }

    /// The value of the next code of `table`. The bits held must be 16, or all there are.
    fn code(&mut self, table: &Table) -> Result<u8, Refusal> {
        let short = table.short[(self.next >> (64 - SHORT)) as usize];
        if short != 0 {
            self.skip(u32::from(short >> 8))?;
            return Ok(short as u8);
        }
        let next = (self.next >> 48) as u32;
        let length = (SHORT as usize + 1..=16).find(|&n| next < table.ends[n]);
        let length = length.ok_or(Refusal::Code)?;
        self.skip(length as u32)?;
        let index = (next >> (16 - length)) as i32 + table.offsets[length];
        Ok(table.values[index as usize])
    }

    /// The signed value `n` bits stand for, `n` at most 15 and held or all there are.
    fn value(&mut self, n: u32) -> Result<i32, Refusal> {
        if n == 0 {
            return Ok(0);
        }
        let raw = (self.next >> (64 - n)) as i32;
        self.skip(n)?;
        Ok(if raw < 1 << (n - 1) {
            raw - (1 << n) + 1
        } else {
            raw
        })
    }

    /// Reads one block into `out`, dequantised and row by row, and returns the zigzag
    /// index of its last coefficient. `dc` is the component's DC value so far.
    fn block(
        &mut self,
        [dc_table, ac_table]: &[Table; 2],
        quantisation: &[i32; 64],
        dc: &mut i32,
        out: &mut [i32; 64],
    ) -> Result<usize, Refusal> {
        // A code and its value take at most 16 + 11 bits.
        self.fill();
        let bits = u32::from(self.code(dc_table)?);
        *dc += self.value(bits)?;
        if dc.abs() > MAX_DC {
            return Err(Refusal::Coefficient);
        }
        out[0] = *dc * quantisation[0];
        let (mut at, mut last) = (1, 0);
        while at < 64 {
            if self.held < 32 {
                self.fill();
            }
            let code = self.code(ac_table)?;
            let (zeros, bits) = (usize::from(code >> 4), u32::from(code & 15));
            at += zeros;
            if bits == 0 {
                if zeros == 0 {
                    break;
                }
                // Sixteen zeros, which must leave room for a coefficient.
                at += 1;
                if at > 63 {
                    return Err(Refusal::Coefficient);
                }
                continue;
            }
            if at > 63 {
                return Err(Refusal::Coefficient);
            }
            out[usize::from(ZIGZAG[at])] = self.value(bits)? * quantisation[at];
            last = at;
            at += 1;
        }
        Ok(last)
    }

    /// The image is whole: what is left must be less than a byte, and ones.
    fn finish(mut self) -> Result<(), Refusal> {
        self.fill();
        let whole = self.held < 8 && self.next.leading_ones() == self.held;
        if whole { Ok(()) } else { Err(Refusal::Long) }
    }
}

/// The accurate integer inverse DCT of libjpeg (`jidctint`): Loeffler, Ligtenberg and
/// Moschytz's, with 13-bit constants, down the columns and then along the rows. `last`
/// is the zigzag index of the last coefficient that may not be zero.
///
/// In 64 bits, which no file's coefficients overflow.
fn inverse_dct(block: &[i32; 64], last: usize, out: &mut [u8; 64]) {
    if last == 0 {
        out.fill((((block[0] + 4) >> 3) + 128).clamp(0, 255) as u8);
        return;
    }
    let mut half = [0i64; 64];
    for x in 0..8 {
        let column = std::array::from_fn(|y| i64::from(block[y * 8 + x]));
        for (y, v) in butterfly(column, 11).into_iter().enumerate() {
            half[y * 8 + x] = v;
        }
    }
    for (row, out) in half.chunks_exact(8).zip(out.chunks_exact_mut(8)) {
        let row = std::array::from_fn(|x| row[x]);
        for (v, out) in butterfly(row, 18).into_iter().zip(out) {
            *out = (v + 128).clamp(0, 255) as u8;
        }
    }
}

/// One line of the transform, its results rounded off by `shift` bits.
#[inline(always)]
fn butterfly(v: [i64; 8], shift: u32) -> [i64; 8] {
    let turn = (v[2] + v[6]) * 4433;
    let (low, high) = (turn - v[6] * 15137, turn + v[2] * 6270);
    let (sum, difference) = ((v[0] + v[4]) << 13, (v[0] - v[4]) << 13);
    let even = [sum + high, difference + low, difference - low, sum - high];

    let turn = (v[7] + v[3] + v[5] + v[1]) * 9633;
    let (a, b) = ((v[7] + v[1]) * -7373, (v[5] + v[3]) * -20995);
    let (c, d) = ((v[7] + v[3]) * -16069 + turn, (v[5] + v[1]) * -3196 + turn);
    let odd = [
        v[1] * 12299 + a + d,
        v[3] * 25172 + b + c,
        v[5] * 16819 + b + d,
        v[7] * 2446 + a + c,
    ];

    let round = 1 << (shift - 1);
    std::array::from_fn(|i| {
        let sum = if i < 4 {
            even[i] + odd[i]
        } else {
            even[7 - i] - odd[7 - i]
        };
        (sum + round) >> shift
    })
}
