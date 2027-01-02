//! The vision encoder and the three-axis positions against the committed fixture, whose
//! goldens are Transformers' code run with its unspecified operations pinned
//! (`golden/qwen/make_vision_synthetic.py`). Every comparison is exact.

use std::path::{Path, PathBuf};

use eidola_engine_image::{Encoder, Grid, Image, Patches};
use eidola_engine_model::attention::{inv_freq_of, rope_cos_sin};
use eidola_engine_model::qwen_vision::positions::{axis_of, mrope_cos_sin};
use eidola_engine_model::qwen_vision::{
    RopePositions, VisionConfig, VisionModel, VisionWeights, rope_positions, weights,
};
use eidola_engine_model::{Matrix, WeightSet};

const SECTION: [usize; 3] = [11, 11, 10];
const IMAGES: usize = 4;

fn dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen_vision_tiny")
}

fn golden() -> WeightSet {
    WeightSet::open_files(&[dir().join("golden.safetensors")]).unwrap()
}

fn f32s(set: &WeightSet, name: &str) -> Vec<f32> {
    set.get(name).unwrap().to_f32(name).unwrap()
}

/// Image `i`, whose sides are already its grid's.
fn patches(golden: &WeightSet, i: usize) -> Patches {
    let rgb = golden.get(&format!("image.{i}.rgb")).unwrap();
    let (height, width) = (rgb.shape[0], rgb.shape[1]);
    let image = Image::from_rgb(width, height, rgb.data.to_vec()).unwrap();
    let grid = Grid::new(height as u32 / 32, width as u32 / 32).unwrap();
    Patches::new(image, Encoder::Qwen, grid)
}

#[track_caller]
fn assert_bits(what: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let differ = |(a, b): (&f32, &f32)| a.to_bits() != b.to_bits();
    let count = got.iter().zip(want).filter(|&p| differ(p)).count();
    if let Some(i) = got.iter().zip(want).position(differ) {
        panic!("{what}: {count} differ, first {i}: {} {}", got[i], want[i]);
    }
}

#[test]
fn every_layer_and_the_embeddings_are_the_references() {
    let (golden, model) = (golden(), VisionModel::open(&dir()).unwrap());
    for i in 0..IMAGES {
        let mut encoding = model.begin(&patches(&golden, i)).unwrap();
        loop {
            let stream = f32s(
                &golden,
                &format!("image.{i}.stream.{}", encoding.layers_done()),
            );
            let what = format!("image {i} after {} layers", encoding.layers_done());
            assert_bits(&what, &encoding.hidden().data, &stream);
            if encoding.layers_done() == model.config().depth {
                break;
            }
            model.advance(&mut encoding, 1);
        }
        let embeddings = model.finish(encoding).unwrap();
        assert_eq!(embeddings.cols, model.config().out_hidden_size);
        let want = f32s(&golden, &format!("image.{i}.embeddings"));
        assert_bits(&format!("image {i} embeddings"), &embeddings.data, &want);
    }
}

/// Every way to cut three layers, and slices past the end, give the same bytes.
#[test]
fn slices_do_not_change_a_byte() {
    let (golden, model) = (golden(), VisionModel::open(&dir()).unwrap());
    let patches = patches(&golden, 1);
    let whole = model.encode(&patches).unwrap();
    for slices in [
        &[1, 1, 1][..],
        &[1, 2],
        &[2, 1],
        &[3],
        &[0, 2, 0, 9],
        &[usize::MAX],
        &[1, usize::MAX],
    ] {
        let mut encoding = model.begin(&patches).unwrap();
        let mut done = 0usize;
        for &slice in slices {
            let left = model.advance(&mut encoding, slice);
            done = done.saturating_add(slice).min(3);
            assert_eq!((encoding.layers_done(), left), (done, 3 - done));
        }
        let sliced = model.finish(encoding).unwrap();
        assert_bits(&format!("{slices:?}"), &sliced.data, &whole.data);
    }
}

/// Two images sliced in turn do not touch each other.
#[test]
fn encodings_are_independent() {
    let (golden, model) = (golden(), VisionModel::open(&dir()).unwrap());
    let images = [1, 2].map(|i| patches(&golden, i));
    let mut encodings = images.each_ref().map(|p| model.begin(p).unwrap());
    for _ in 0..3 {
        for encoding in &mut encodings {
            model.advance(encoding, 1);
        }
    }
    for (image, encoding) in images.iter().zip(encodings) {
        let (together, alone) = (
            model.finish(encoding).unwrap(),
            model.encode(image).unwrap(),
        );
        assert_bits("in turn", &together.data, &alone.data);
    }
}

#[test]
fn threads_and_runs_do_not_change_a_byte() {
    let (golden, model) = (golden(), VisionModel::open(&dir()).unwrap());
    let patches = patches(&golden, 3);
    let run = |threads: usize| -> Matrix {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
        let pool = pool.build().unwrap();
        pool.install(|| model.encode(&patches).unwrap())
    };
    let first = run(1);
    for threads in [1, 2, 3, 7, 16] {
        let again = run(threads);
        assert_bits(&format!("{threads} threads"), &again.data, &first.data);
    }
}

#[test]
fn an_unfinished_image_and_another_familys_patches_are_refused() {
    let (golden, model) = (golden(), VisionModel::open(&dir()).unwrap());
    let mut encoding = model.begin(&patches(&golden, 0)).unwrap();
    model.advance(&mut encoding, 2);
    assert!(model.finish(encoding).is_err());
    let image = Image::from_rgb(28, 28, vec![0; 28 * 28 * 3]).unwrap();
    let muse = Patches::new(image, Encoder::Muse, Grid::new(1, 1).unwrap());
    assert!(model.begin(&muse).is_err());
}

fn config(edit: impl FnOnce(&mut serde_json::Value)) -> Result<VisionConfig, String> {
    let mut c: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir().join("config.json")).unwrap()).unwrap();
    edit(&mut c);
    let bytes = serde_json::to_vec(&c).unwrap();
    VisionConfig::from_json_bytes(&bytes, "config.json").map_err(|e| e.to_string())
}

#[test]
fn another_encoder_is_refused() {
    assert!(config(|_| ()).is_ok());
    for (key, value) in [
        ("deepstack_visual_indexes", serde_json::json!([1])),
        ("depth", 0.into()),
        ("hidden_act", "silu".into()),
        ("in_channels", 1.into()),
        ("intermediate_size", 0.into()),
        ("model_type", "qwen2_vl".into()),
        ("num_heads", 5.into()),
        ("num_heads", 0.into()),
        ("num_heads", 24.into()),
        ("num_position_embeddings", 26.into()),
        ("num_position_embeddings", 0.into()),
        ("out_hidden_size", 64.into()),
        ("patch_size", 14.into()),
        ("spatial_merge_size", 1.into()),
        ("temporal_patch_size", 1.into()),
        ("window_size", 8.into()),
    ] {
        let edited = config(|c| c["vision_config"][key] = value.clone());
        assert!(edited.is_err(), "{key} = {value}");
    }
    assert!(config(|c| c["language_model_only"] = true.into()).is_err());
    assert!(config(|c| drop(c.as_object_mut().unwrap().remove("vision_config"))).is_err());
    assert!(config(|c| drop(c.as_object_mut().unwrap().remove("image_token_id"))).is_err());
}

/// A configuration that leaves some of the checkpoint's vision tensors unread.
#[test]
fn a_tensor_left_over_is_refused() {
    let store = WeightSet::open_files(&weights::files(&dir()).unwrap()).unwrap();
    let store = std::sync::Arc::new(store);
    let config = |depth: u64| config(|c| c["vision_config"]["depth"] = depth.into()).unwrap();
    assert!(VisionWeights::load(&store, config(3)).is_ok());
    assert!(VisionWeights::load(&store, config(2)).is_err());
    assert!(VisionWeights::load(&store, config(4)).is_err());
}

#[test]
fn the_released_configurations_are_read() {
    for (file, expected) in [
        ("qwen3.5-0.8b", [12, 768, 3072, 12, 1024]),
        ("qwen3.5-2b", [24, 1024, 4096, 16, 2048]),
        ("qwen3.8-27b", [27, 1152, 4304, 16, 5120]),
        ("qwen4-35b-a3b", [27, 1152, 4304, 16, 2048]),
    ] {
        let path = format!("tests/data/{file}.config.json");
        let c = VisionConfig::from_json_bytes(&std::fs::read(&path).unwrap(), &path).unwrap();
        let read = [
            c.depth,
            c.hidden_size,
            c.intermediate_size,
            c.num_heads,
            c.out_hidden_size,
        ];
        assert_eq!(read, expected, "{file}");
        assert_eq!((c.position_side, c.image_token_id), (48, 248056), "{file}");
    }
}

#[derive(serde::Deserialize)]
struct Prompt {
    name: String,
    grids: Vec<[u32; 2]>,
    tokens: Vec<u32>,
    /// By axis, then token.
    positions: [Vec<u32>; 3],
    next: u32,
}

const IMAGE: u32 = 510;

fn place(tokens: &[u32], grids: &[[u32; 2]]) -> Result<RopePositions, String> {
    let grids: Vec<Grid> = (grids.iter())
        .map(|&[r, c]| Grid::new(r, c).unwrap())
        .collect();
    rope_positions(tokens, IMAGE, &grids).map_err(|e| e.to_string())
}

#[test]
fn positions_are_the_references() {
    let prompts: Vec<Prompt> =
        serde_json::from_slice(&std::fs::read(dir().join("positions.json")).unwrap()).unwrap();
    assert_eq!(prompts.len(), 8);
    for p in prompts {
        let got = place(&p.tokens, &p.grids).unwrap();
        for axis in 0..3 {
            let along: Vec<u32> = got.tokens.iter().map(|t| t[axis]).collect();
            assert_eq!(along, p.positions[axis], "{}: axis {axis}", p.name);
        }
        assert_eq!(got.next, p.next, "{}: next", p.name);
    }
}

/// Without an image a token's position is its index on every axis, and its rotation the
/// text forward's own.
#[test]
fn text_alone_keeps_its_positions() {
    let tokens: Vec<u32> = (0..500).map(|i| i % IMAGE).collect();
    let got = place(&tokens, &[]).unwrap();
    assert_eq!(got.next, 500);
    let inv_freq = inv_freq_of(1e7, 64);
    for (i, position) in got.tokens.into_iter().enumerate() {
        assert_eq!(position, [i as u32; 3]);
        let (today, three) = (
            rope_cos_sin(&inv_freq, i),
            mrope_cos_sin(&inv_freq, SECTION, position),
        );
        assert_bits("cos", &three.0, &today.0);
        assert_bits("sin", &three.1, &today.1);
    }
    assert_eq!(place(&[], &[]).unwrap().next, 0);
}

#[test]
fn tokens_and_grids_that_do_not_fit_are_refused() {
    let i = IMAGE;
    for (tokens, grids) in [
        (&[1, i, i, 2][..], &[][..]),
        (&[1, 2], &[[1, 1]]),
        (&[1, i, i, 2], &[[1, 3]]),
        (&[1, i, i], &[[1, 3]]),
        (&[1, i, 2, i], &[[1, 2]]),
        (&[1, i, i, 2], &[[1, 1]]),
        (&[1, i, 2], &[[1, 1], [1, 1]]),
    ] {
        assert!(place(tokens, grids).is_err(), "{tokens:?} {grids:?}");
    }
    // Two images with nothing between them.
    let touching = place(&[i, i, i, i, 1], &[[1, 2], [2, 1]]).unwrap();
    let want = [[0, 0, 0], [0, 0, 1], [2, 2, 2], [2, 3, 2], [4, 4, 4]];
    assert_eq!((&touching.tokens[..], touching.next), (&want[..], 5));
}

#[test]
fn the_text_models_rotation_takes_the_axes_in_turn() {
    let axes: Vec<usize> = (0..32).map(|i| axis_of(SECTION, i)).collect();
    assert!((0..32).all(|i| axes[i] == i % 3));
    // A section that runs out early leaves its frequencies to time.
    assert_eq!(axis_of([6, 5, 5], 15), 0);
    assert_eq!(axis_of([14, 1, 1], 4), 0);

    let golden = golden();
    let at = golden.get("rope.positions").unwrap();
    let at = at.to_i64("rope.positions").unwrap();
    let n = at.len() / 3;
    let (cos, sin) = (f32s(&golden, "rope.cos"), f32s(&golden, "rope.sin"));
    let inv_freq = inv_freq_of(1e7, 64);
    for i in 0..n {
        let position = [0, 1, 2].map(|axis| at[axis * n + i] as u32);
        let got = mrope_cos_sin(&inv_freq, SECTION, position);
        assert_bits(&format!("cos {position:?}"), &got.0, &cos[i * 64..][..64]);
        assert_bits(&format!("sin {position:?}"), &got.1, &sin[i * 64..][..64]);
    }
}
