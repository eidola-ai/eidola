//! A file made for each refusal, and the limits' edges.

mod common;

use common::{file, fixture, scan};
use eidola_engine_image::jpeg::{self, HEADER_BYTES, QUANTISATION_AT, SIZE_AT};
use eidola_engine_image::{MAX_PIXELS, MAX_SIDE, Refusal, Size, decode};

/// A block of each component with nothing in it: luma's codes for no change of the DC
/// value and for the end of the block, then both chromas'.
const GREY: &str = "00 1010  00 00  00 00";

/// Luma's code for sixteen zeros.
const SIXTEEN: &str = "11111111001";

fn refused(file: &[u8], with: Refusal) {
    assert_eq!(decode(file).err(), Some(with));
}

/// `file` with `bytes` in place of `remove` bytes at `at`.
fn splice(file: &[u8], at: usize, remove: usize, bytes: &[u8]) -> Vec<u8> {
    [&file[..at], bytes, &file[at + remove..]].concat()
}

#[test]
fn a_file_made_by_hand_decodes() {
    let image = decode(&file(8, 8, &scan(GREY))).unwrap();
    assert_eq!(image.rgb(), [128; 192]);
    // One AC coefficient at the block's very end: three runs of sixteen, one of
    // fourteen and a value of 1.
    let last = format!("00 {SIXTEEN}{SIXTEEN}{SIXTEEN} 1111111111110101 1 0000 0000");
    assert!(decode(&file(8, 8, &scan(&last))).is_err());
    let last = format!("00 {SIXTEEN}{SIXTEEN}{SIXTEEN} 1111111111101011 1 00 00 00 00");
    assert!(decode(&file(8, 8, &scan(&last))).is_ok());
}

#[test]
fn any_other_header_is_refused() {
    let good = fixture("square.jpg");
    assert!(decode(&good).is_ok());
    for length in 0..HEADER_BYTES {
        refused(&good[..length], Refusal::Header);
    }
    for at in 0..HEADER_BYTES {
        let free = (SIZE_AT..SIZE_AT + 4).contains(&at)
            || QUANTISATION_AT.iter().any(|q| (*q..q + 64).contains(&at));
        for flip in [1, 0x80, 0xff] {
            let mut file = good.clone();
            file[at] ^= flip;
            assert_eq!(decode(&file).err() == Some(Refusal::Header), !free, "{at}");
        }
    }
}

#[test]
fn other_kinds_of_jpeg_are_refused() {
    let good = fixture("square.jpg");
    let (frame, tables) = (2, 21);
    for (what, file) in [
        ("extended", splice(&good, frame + 1, 1, &[0xc1])),
        ("progressive", splice(&good, frame + 1, 1, &[0xc2])),
        ("lossless", splice(&good, frame + 1, 1, &[0xc3])),
        ("arithmetic", splice(&good, frame + 1, 1, &[0xc9])),
        ("12-bit", splice(&good, frame + 4, 1, &[12])),
        ("one component", splice(&good, frame + 9, 1, &[1])),
        ("four components", splice(&good, frame + 9, 1, &[4])),
        ("halved chroma", splice(&good, frame + 11, 1, &[0x22])),
        ("16-bit quantisation", splice(&good, tables + 4, 1, &[0x10])),
        ("partial scan", splice(&good, HEADER_BYTES - 2, 1, &[5])),
        (
            "JFIF",
            splice(
                &good,
                2,
                0,
                b"\xff\xe0\0\x10JFIF\0\x01\x02\0\0\x01\0\x01\0\0",
            ),
        ),
        ("Exif", splice(&good, 2, 0, b"\xff\xe1\0\x08Exif\0\0")),
        ("comment", splice(&good, tables, 0, b"\xff\xfe\0\x04hi")),
        (
            "restarts",
            splice(&good, tables, 0, b"\xff\xdd\0\x04\0\x01"),
        ),
        ("fill byte", splice(&good, tables, 0, b"\xff")),
        ("two frames", splice(&good, tables, 0, &good[frame..tables])),
        (
            "tables first",
            [
                &good[..2],
                &good[tables..159],
                &good[2..tables],
                &good[159..],
            ]
            .concat(),
        ),
        ("PNG", splice(&good, 0, 8, b"\x89PNG\r\n\x1a\n")),
    ] {
        assert_eq!(decode(&file).err(), Some(Refusal::Header), "{what}");
    }
}

#[test]
fn sizes_outside_the_limits_are_refused() {
    let header = |w: u32, h: u32| jpeg::size(&file(w as u16, h as u16, &[]));
    for (w, h) in [
        (1, 1),
        (200, 1),
        (1, 200),
        (2048, 2048),
        (8192, 512),
        (512, 8192),
    ] {
        let size = header(w, h).unwrap();
        assert_eq!((size.width(), size.height()), (w, h));
        assert_eq!(size.bytes(), (w * h * 3) as usize);
    }
    for (w, h) in [
        (0, 1),
        (1, 0),
        (0, 0),
        (201, 1),
        (1, 201),
        (2049, 2048),
        (2048, 2049),
        (8193, 100),
        (100, 8193),
        (8192, 40),
        (65535, 65535),
    ] {
        assert_eq!(header(w, h), Err(Refusal::Size), "{w}x{h}");
        refused(&file(w as u16, h as u16, &scan(GREY)), Refusal::Size);
    }
    assert_eq!(Size::new(u32::MAX, u32::MAX), None);
    assert_eq!(MAX_SIDE * 512, MAX_PIXELS);
}

#[test]
fn a_quantisation_value_of_zero_is_refused() {
    for at in QUANTISATION_AT.iter().flat_map(|q| *q..q + 64) {
        let mut file = file(8, 8, &scan(GREY));
        file[at] = 0;
        refused(&file, Refusal::Quantisation);
    }
}

#[test]
fn bytes_after_the_end_are_refused() {
    let good = fixture("square.jpg");
    for extra in [&b"\0"[..], b"\n", b"\xff", b"PK\x03\x04"] {
        refused(&[&good, extra].concat(), Refusal::End);
    }
    refused(&good[..good.len() - 2], Refusal::End);
    refused(&good[..good.len() - 1], Refusal::End);
    // A second image, or a second end, leaves the first end inside the scan.
    refused(&[&good[..], &good].concat(), Refusal::Marker);
    refused(&[&good[..], b"\xff\xd9"].concat(), Refusal::Marker);
}

#[test]
fn a_marker_in_the_scan_is_refused() {
    let good = fixture("square.jpg");
    let middle = (HEADER_BYTES + good.len()) / 2;
    assert!(good[middle - 1..middle + 1].iter().all(|b| *b != 0xff));
    for marker in [0xd0, 0xd7, 0xdc, 0xda, 0xc4, 0xfe, 0xff, 0x01] {
        refused(&splice(&good, middle, 0, &[0xff, marker]), Refusal::Marker);
    }
    // Nothing between the last `0xff` and the end marker.
    refused(&splice(&good, good.len() - 2, 0, &[0xff]), Refusal::Marker);
}

#[test]
fn a_scan_of_another_length_is_refused() {
    let good = fixture("square.jpg");
    for length in HEADER_BYTES..good.len() - 2 {
        let cut = splice(&good, length, good.len() - 2 - length, &[]);
        let refusal = decode(&cut).unwrap_err();
        let split = good[length - 1] == 0xff && length > HEADER_BYTES;
        assert_eq!(
            refusal,
            if split {
                Refusal::Marker
            } else {
                Refusal::Short
            },
            "{length}"
        );
    }
    // Long enough by its bytes, and a block short by its bits.
    refused(
        &file(16, 8, &scan(&format!("{GREY} 110 1 1010"))),
        Refusal::Short,
    );
    for extra in [&[0u8][..], &[0x55], &[0xff, 0], &[0; 100]] {
        refused(&splice(&good, good.len() - 2, 0, extra), Refusal::Long);
    }
    // The last byte filled with a zero.
    refused(&file(8, 8, &scan(&format!("{GREY} 01"))), Refusal::Long);
    refused(&file(8, 8, &scan(&format!("{GREY} 10"))), Refusal::Long);
}

#[test]
fn unknown_codes_are_refused() {
    let ones = "1111111111111111";
    refused(&file(8, 8, &scan(&format!("{ones} {ones}"))), Refusal::Code);
    refused(
        &file(8, 8, &scan(&format!("00 {ones} {ones}"))),
        Refusal::Code,
    );
    refused(
        &file(8, 8, &scan(&format!("00 1010 {ones} {ones}"))),
        Refusal::Code,
    );
    refused(
        &file(8, 8, &scan(&format!("00 1010 00 {ones} {ones}"))),
        Refusal::Code,
    );
}

#[test]
fn coefficients_out_of_range_are_refused() {
    let runs = SIXTEEN.repeat(4);
    refused(
        &file(8, 8, &scan(&format!("00 {runs} 1010 0000 0000"))),
        Refusal::Coefficient,
    );
    // Forty-eight zeros, then fifteen and a value of 1: one place too far.
    let runs = SIXTEEN.repeat(3);
    let far = format!("00 {runs} 1111111111110101 1 0000 0000");
    refused(&file(8, 8, &scan(&far)), Refusal::Coefficient);
    // A DC value of 2047, then one more.
    let high = "111111110 11111111111 1010 0000 0000";
    let image = decode(&file(8, 8, &scan(high))).unwrap();
    assert_eq!(image.rgb(), [255; 192]);
    let higher = format!("{high} 010 1 1010 0000 0000");
    refused(&file(16, 8, &scan(&higher)), Refusal::Coefficient);
}

/// The file `image`'s encoder writes is the accepted form once its JFIF segment is cut
/// out, and decodes close to what was encoded.
#[test]
fn the_image_crates_files_are_accepted_without_jfif() {
    let (width, height) = (45u32, 30u32);
    let rgb: Vec<u8> = (0..width * height)
        .flat_map(|i| [i % width * 5, i / width * 8, 90].map(|v| v as u8))
        .collect();
    let mut file = vec![];
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut file, 90)
        .encode(&rgb, width, height, image::ExtendedColorType::Rgb8)
        .unwrap();
    refused(&file, Refusal::Header);
    let image = decode(&splice(&file, 2, 18, &[])).unwrap();
    assert_eq!((image.width(), image.height()), (45, 30));
    let far = (image.rgb().iter().zip(&rgb))
        .map(|(a, b)| a.abs_diff(*b))
        .max();
    assert!(far.unwrap() <= 12, "{far:?}");
}
