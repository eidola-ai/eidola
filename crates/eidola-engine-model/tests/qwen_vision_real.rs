//! The vision encoder on a released checkpoint (ignored: needs its files and goldens).
//!
//!     EIDOLA_QWEN_VISION_DIR=<dir> cargo test --release -p eidola-engine-model \
//!         --test qwen_vision_real -- --ignored --nocapture
//!
//! The directory holds the released checkpoint's `config.json`, its index and the files
//! with its vision encoder, each checked against the recorded upstream hash first, and
//! `golden/vision-*.safetensors` from `golden/qwen/real_vision_golden.py`. Against
//! `vision-pinned` every comparison is exact; the others are reported.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use eidola_engine_image::{Encoder, Grid, Image, Patches};
use eidola_engine_model::qwen_vision::{VisionModel, weights};
use eidola_engine_model::{Matrix, WeightSet};
use sha2::{Digest, Sha256};

const RECORDED: [&str; 4] = [
    include_str!("../golden/qwen/upstream-sha256.json"),
    include_str!("../golden/qwen/upstream-qwen3.5-2b-sha256.json"),
    include_str!("../golden/qwen/upstream-qwen3.5-0.8b-sha256.json"),
    include_str!("../golden/qwen4/upstream-sha256.json"),
];

fn dir() -> PathBuf {
    PathBuf::from(std::env::var("EIDOLA_QWEN_VISION_DIR").expect("EIDOLA_QWEN_VISION_DIR"))
}

/// Refuses the encoder's files unless each is the recorded upstream one.
fn verify(dir: &Path) {
    let digest = |name: &str| hex::encode(Sha256::digest(std::fs::read(dir.join(name)).unwrap()));
    let config = digest("config.json");
    let recorded = (RECORDED.iter())
        .map(|text| serde_json::from_str::<serde_json::Value>(text).unwrap())
        .find(|list| list["files"]["config.json"]["sha256"] == config.as_str())
        .expect("config.json is a recorded checkpoint's");
    let of = |name: &str| {
        recorded["files"][name]["sha256"]
            .as_str()
            .unwrap()
            .to_owned()
    };
    let index = "model.safetensors.index.json";
    assert_eq!(digest(index), of(index));
    let files = weights::files(dir).unwrap();
    let manifest: BTreeMap<String, String> = (files.iter())
        .map(|f| f.file_name().unwrap().to_str().unwrap().to_owned())
        .map(|name| (name.clone(), of(&name)))
        .collect();
    let store = WeightSet::open_files(&files).unwrap();
    store.verify_sha256(&manifest).unwrap();
    println!("{}: {manifest:?}", recorded["repository"]);
}

fn f32s(set: &WeightSet, name: &str) -> Vec<f32> {
    set.get(name).unwrap().to_f32(name).unwrap()
}

/// `‖a − b‖ / ‖b‖` over everything, and the largest of it for one row.
fn error(a: &[f32], b: &[f32], cols: usize) -> (f64, f64) {
    let parts = |a: &[f32], b: &[f32]| {
        let pairs = a.iter().zip(b);
        pairs.fold((0.0, 0.0), |(num, den), (&x, &y)| {
            let (x, y) = (f64::from(x), f64::from(y));
            (num + (x - y).powi(2), den + y * y)
        })
    };
    let ratio = |(num, den): (f64, f64)| (num / den).sqrt();
    let rows = a.chunks_exact(cols).zip(b.chunks_exact(cols));
    let worst = rows.map(|(a, b)| ratio(parts(a, b))).fold(0.0, f64::max);
    (ratio(parts(a, b)), worst)
}

#[test]
#[ignore = "needs a released checkpoint"]
fn the_released_encoder_is_the_references() {
    let dir = dir();
    verify(&dir);
    let golden = |mode: &str| {
        let path = dir.join(format!("golden/vision-{mode}.safetensors"));
        path.exists()
            .then(|| WeightSet::open_files(&[path]).unwrap())
    };
    let pinned = golden("pinned").expect("the pinned golden");
    let model = VisionModel::open(&dir).unwrap();
    let rgb = pinned.get("rgb").unwrap();
    let (height, width) = (rgb.shape[0], rgb.shape[1]);
    let image = Image::from_rgb(width, height, rgb.data.to_vec()).unwrap();
    let grid = Grid::new(height as u32 / 32, width as u32 / 32).unwrap();
    let mut encoding = model
        .begin(&Patches::new(image, Encoder::Qwen, grid))
        .unwrap();
    let depth = model.config().depth;
    let mut ours: Vec<(String, Matrix)> = vec![];
    loop {
        let name = format!("stream.{}", encoding.layers_done());
        ours.push((name, encoding.hidden().clone()));
        if encoding.layers_done() == depth {
            break;
        }
        model.advance(&mut encoding, 1);
    }
    ours.push(("embeddings".into(), model.finish(encoding).unwrap()));

    for mode in ["native", "native-f32"] {
        let Some(other) = golden(mode) else { continue };
        assert!(other.get("rgb").unwrap().data == rgb.data, "another image");
        for (name, got) in &ours {
            let (all, worst) = error(&got.data, &f32s(&other, name), got.cols);
            println!("{mode} {name}: relative error {all:.2e}, worst row {worst:.2e}");
        }
    }
    if let (Some(a), Some(b)) = (golden("native"), golden("native-f32")) {
        let cols = model.config().out_hidden_size;
        let (all, worst) = error(&f32s(&a, "embeddings"), &f32s(&b, "embeddings"), cols);
        println!("native against native-f32, embeddings: {all:.2e}, worst row {worst:.2e}");
    }
    for (name, got) in &ours {
        let want = f32s(&pinned, name);
        let differ = (got.data.iter().zip(&want)).filter(|(a, b)| a.to_bits() != b.to_bits());
        assert_eq!((got.data.len(), differ.count()), (want.len(), 0), "{name}");
    }
    println!(
        "{} tensors equal the pinned reference's bit for bit",
        ours.len()
    );
}

/// How long each part takes, at the sizes the design plans for.
#[test]
#[ignore = "needs a released checkpoint"]
fn time_of_an_image() {
    let model = VisionModel::open(&dir()).unwrap();
    for (rows, columns) in [(15, 20), (34, 60), (64, 64)] {
        let (height, width) = (rows as usize * 32, columns as usize * 32);
        let rgb = (0..width * height * 3).map(|i| (i * i / 977 % 256) as u8);
        let image = Image::from_rgb(width, height, rgb.collect()).unwrap();
        let patches = Patches::new(image, Encoder::Qwen, Grid::new(rows, columns).unwrap());
        let start = Instant::now();
        let mut encoding = model.begin(&patches).unwrap();
        let began = start.elapsed();
        model.advance(&mut encoding, 2);
        let two = start.elapsed() - began;
        let layer = two.as_secs_f64() / 2.0;
        println!(
            "{width}x{height}, {} patches: embedding {began:.1?}, a layer {layer:.2} s, all {} about {:.0} s",
            patches.count(),
            model.config().depth,
            layer * model.config().depth as f64
        );
    }
}
