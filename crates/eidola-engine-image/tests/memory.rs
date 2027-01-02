//! Any bytes at all: no panic, no partial image, and no memory but what the header's
//! size allows. Valid files are damaged at random, from fixed seeds, under an allocator
//! that counts.

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use common::{Noise, fixture, grid};
use eidola_engine_image::jpeg::{self, HEADER_BYTES, QUANTISATION_AT, SIZE_AT};
use eidola_engine_image::{Encoder, Patches, decode};

struct Counting;

thread_local! {
    static HELD: Cell<isize> = const { Cell::new(0) };
    static PEAK: Cell<isize> = const { Cell::new(0) };
}

fn count(bytes: isize) {
    HELD.set(HELD.get() + bytes);
    PEAK.set(PEAK.get().max(HELD.get()));
}

// SAFETY: every call is passed on to the system allocator as it came.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size() as isize);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        count(-(layout.size() as isize));
        unsafe { System.dealloc(at, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// The most `f` holds on this thread beyond what was held before it.
fn peak<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let before = HELD.get();
    PEAK.set(before);
    let out = f();
    (out, (PEAK.get() - before) as usize)
}

/// Checks everything that holds for any bytes, and says whether they are an image.
fn check(file: &[u8]) -> bool {
    let allowed = jpeg::size(file).map_or(0, |size| size.bytes());
    let (image, held) = peak(|| decode(file));
    assert!(held <= allowed, "{held} bytes held of {allowed}");
    let Ok(image) = image else { return false };
    let size = jpeg::size(file).unwrap();
    let (width, height) = (size.width() as usize, size.height() as usize);
    assert_eq!((image.width(), image.height()), (width, height));
    assert_eq!(image.rgb().len(), size.bytes());
    true
}

#[test]
fn damaged_files_neither_panic_nor_allocate_more() {
    let names = ["one", "block", "noise", "coarse", "tall", "wide", "square"];
    let files = names.map(|name| fixture(&format!("{name}.jpg")));
    let mut noise = Noise(20_270_102);
    let (mut accepted, mut reached) = (0, 0);
    const ROUNDS: usize = 60_000;
    for round in 0..ROUNDS {
        let mut file = files[round % files.len()].clone();
        for _ in 0..1 + noise.below(3) {
            // Mostly in the scan, which is all a file chooses but 132 bytes.
            let at = match noise.below(8) {
                0 => noise.below(file.len()),
                1 => SIZE_AT + noise.below(4),
                2 => QUANTISATION_AT[noise.below(2)] + noise.below(64),
                _ => {
                    HEADER_BYTES.min(file.len() - 1)
                        + noise.below(file.len().saturating_sub(HEADER_BYTES).max(1))
                }
            };
            let at = at.min(file.len() - 1);
            match noise.below(6) {
                0 => file[at] ^= 1 << noise.below(8),
                1 => file[at] = noise.byte(),
                2 => file[at] = [0, 0xff, 0x7f, 0x80][noise.below(4)],
                3 => drop(file.remove(at)),
                4 => file.insert(at, noise.byte()),
                _ => {
                    let length = noise.below(16).min(file.len() - at);
                    let from = noise.below(file.len() - length + 1);
                    file.copy_within(from..from + length, at);
                }
            }
        }
        reached += usize::from(jpeg::size(&file).is_ok());
        accepted += usize::from(check(&file));
    }
    // The damage reaches past the header, and into pixels.
    assert!(reached > ROUNDS / 2, "{reached} past the header");
    assert!(accepted > ROUNDS / 20, "{accepted} accepted");
    assert!(accepted < reached);
}

#[test]
fn random_scans_neither_panic_nor_allocate_more() {
    let mut noise = Noise(3);
    for round in 0..20_000 {
        let (width, height) = (1 + noise.below(40), 1 + noise.below(40));
        let length = noise.below(400);
        let mut scan: Vec<u8> = (0..length).map(|_| noise.byte() & noise.byte()).collect();
        if round % 2 == 0 {
            scan.iter_mut().for_each(|b| *b |= noise.byte());
        }
        let scan: Vec<u8> = scan
            .into_iter()
            .flat_map(|b| [b, 0].into_iter().take(1 + usize::from(b == 0xff)))
            .collect();
        let mut file = common::file(width as u16, height as u16, &scan);
        for at in QUANTISATION_AT {
            file[at..at + 64]
                .iter_mut()
                .for_each(|q| *q = noise.byte() | 1);
        }
        check(&file);
    }
}

/// A short file that declares the largest size is refused before anything is allocated.
#[test]
fn a_short_file_of_a_large_size_allocates_nothing() {
    for length in [0, 100, 100_000] {
        let file = common::file(2048, 2048, &vec![0x28; length]);
        let (image, held) = peak(|| decode(&file));
        assert!(image.is_err());
        assert_eq!(held, 0);
    }
}

/// Decoding and cutting up hold at most two images at a time, and the filters' weights.
#[test]
fn patches_hold_two_images() {
    for name in ["odd", "exact", "screen", "tall"] {
        for encoder in [Encoder::Qwen, Encoder::Muse] {
            let file = fixture(&format!("{name}.jpg"));
            let size = jpeg::size(&file).unwrap();
            let source = size.bytes();
            let grid = grid(encoder, size.width() as usize, size.height() as usize);
            let target = grid.tokens() * encoder.cell() * encoder.cell() * 3;
            let half = target.max(source);
            let (patches, held) = peak(|| Patches::new(decode(&file).unwrap(), encoder, grid));
            assert_eq!(patches.samples().len(), target);
            let small = 256 * 1024;
            assert!(held <= 2 * half + small, "{name} {encoder:?}: {held}");
        }
    }
}
