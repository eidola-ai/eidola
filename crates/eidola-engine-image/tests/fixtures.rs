//! The references' own pixels, resizes and patches, bit for bit, and the same results on
//! every run and thread. `dev/gen_fixtures.py` records them.

mod common;

use std::collections::BTreeMap;

use common::{IMAGES, Noise, fixture};
use eidola_engine_image::{Encoder, Filter, Grid, Image, Patches, decode};
use serde::Deserialize;
use sha2::{Digest, Sha256};

#[derive(Deserialize)]
struct Recorded<T> {
    cases: Vec<T>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    width: usize,
    height: usize,
    pixels: String,
    patches: BTreeMap<String, Expected>,
}

#[derive(Deserialize)]
struct Expected {
    rows: u32,
    columns: u32,
    values: String,
}

#[derive(Deserialize)]
struct Resize {
    from: [usize; 2],
    to: [usize; 2],
    bicubic: String,
    lanczos: String,
}

fn recorded<T: serde::de::DeserializeOwned>(name: &str) -> Vec<T> {
    let recorded: Recorded<T> = serde_json::from_slice(&fixture(name)).unwrap();
    recorded.cases
}

fn sha(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn values(patches: &Patches) -> String {
    let mut hash = Sha256::new();
    let mut patch = vec![0f32; patches.encoder().patch_values()];
    for i in 0..patches.count() {
        patches.write(i, &mut patch);
        for v in &patch {
            hash.update(v.to_le_bytes());
        }
    }
    hex::encode(hash.finalize())
}

#[test]
fn pixels_and_patches_are_the_references() {
    let cases: Vec<Case> = recorded("images.json");
    assert_eq!(cases.len(), IMAGES.len());
    for case in cases {
        let name = &case.name;
        let image = decode(&fixture(&format!("{name}.jpg"))).unwrap();
        assert_eq!((image.width(), image.height()), (case.width, case.height));
        assert_eq!(sha(image.rgb()), case.pixels, "{name}: pixels");
        assert_eq!(case.patches.len(), 2);
        for (family, expected) in &case.patches {
            let encoder = match family.as_str() {
                "qwen" => Encoder::Qwen,
                "muse" => Encoder::Muse,
                other => panic!("no encoder {other}"),
            };
            let grid = Grid::new(expected.rows, expected.columns).unwrap();
            let patches = Patches::new(image.clone(), encoder, grid);
            assert_eq!(values(&patches), expected.values, "{name}: {family}");
        }
    }
}

fn noise(width: usize, height: usize, seed: u32) -> Image {
    let mut noise = Noise(seed);
    let rgb: Vec<u8> = (0..width * height * 3).map(|_| noise.byte()).collect();
    Image::from_rgb(width, height, rgb).unwrap()
}

#[test]
fn resizes_are_torchvisions() {
    let cases: Vec<Resize> = recorded("resizes.json");
    assert_eq!(cases.len(), 49);
    for (seed, case) in cases.iter().enumerate() {
        let image = noise(case.from[0], case.from[1], seed as u32);
        for (filter, expected) in [
            (Filter::Bicubic, &case.bicubic),
            (Filter::Lanczos, &case.lanczos),
        ] {
            let resized = image.clone().resize(case.to[0], case.to[1], filter);
            let (from, to) = (case.from, case.to);
            assert_eq!(&sha(resized.rgb()), expected, "{filter:?} {from:?} {to:?}");
        }
    }
}

#[test]
fn every_run_and_thread_agrees() {
    let file = fixture("odd.jpg");
    let run = || {
        let image = decode(&file).unwrap();
        let grid = Grid::new(8, 11).unwrap();
        [Encoder::Qwen, Encoder::Muse].map(|e| values(&Patches::new(image.clone(), e, grid)))
    };
    let first = run();
    std::thread::scope(|scope| {
        let threads: Vec<_> = (0..8)
            .map(|_| scope.spawn(|| [run(), run(), run()]))
            .collect();
        for thread in threads {
            assert!(thread.join().unwrap().iter().all(|r| *r == first));
        }
    });
}
