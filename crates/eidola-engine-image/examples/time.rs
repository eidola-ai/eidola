//! Times decoding and cutting up, at 1080p and at the largest size, on one thread.
//!
//!     cargo run --release -p eidola-engine-image --example time

use std::time::{Duration, Instant};

use eidola_engine_image::{Encoder, Grid, Image, Patches, decode};

const ROUNDS: usize = 11;

fn median(mut run: impl FnMut() -> Duration) -> f64 {
    let mut times: Vec<_> = (0..ROUNDS).map(|_| run()).collect();
    times.sort();
    times[ROUNDS / 2].as_secs_f64() * 1e3
}

fn main() {
    // Each image's image tokens, as rows and columns, by the references' formulas.
    for (width, height, qwen, muse) in [
        (1920u32, 1080u32, (34, 60), (39, 69)),
        (2048, 2048, (64, 64), (64, 64)),
    ] {
        // Waves under grain as strong as a photograph's, and noise alone: the most data.
        for (what, grain, quality) in [("grained", 24u32, 90), ("noise", 256, 100)] {
            let mut state = 1u32;
            let rgb: Vec<u8> = (0..width * height * 3)
                .map(|i| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let (x, y) = (i / 3 % width, i / 3 / width);
                    let wave = (x as f32 / 37.0).sin() + (y as f32 / 23.0).cos();
                    let base = (128.0 + wave * 50.0) * (1.0 - grain as f32 / 256.0);
                    (base + ((state >> 24) * grain / 256) as f32) as u8
                })
                .collect();
            let mut file = vec![];
            image::codecs::jpeg::JpegEncoder::new_with_quality(&mut file, quality)
                .encode(&rgb, width, height, image::ExtendedColorType::Rgb8)
                .expect("encodes");
            // Its JFIF segment is not of the accepted form.
            file.drain(2..20);

            let decoding = median(|| {
                let start = Instant::now();
                std::hint::black_box(decode(&file).expect("accepted"));
                start.elapsed()
            });
            let image = decode(&file).expect("accepted");
            let cutting = |encoder: Encoder, (rows, columns)| {
                let grid = Grid::new(rows, columns).expect("not empty");
                median(|| {
                    let image: Image = image.clone();
                    let start = Instant::now();
                    std::hint::black_box(Patches::new(image, encoder, grid));
                    start.elapsed()
                })
            };
            println!(
                "{width}x{height} {what}, {:.2} MB: decode {decoding:.1} ms, \
                 Qwen {:.1} ms, Muse {:.1} ms",
                file.len() as f64 / 1e6,
                cutting(Encoder::Qwen, qwen),
                cutting(Encoder::Muse, muse),
            );
        }
    }
}
