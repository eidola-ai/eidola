//! Tokenization latency with the node's production zero-on-free allocator.
use std::{alloc::System, hint::black_box, io::Read, path::PathBuf, time::Instant};

use eidola_engine_chat::{ChatFormat, Tokenizer};
use eidola_server_engine::zeroing::ZeroOnFree;

#[global_allocator]
static ALLOCATOR: ZeroOnFree<System> = ZeroOnFree(System);

#[test]
#[ignore = "tokenization latency measurement"]
fn encode_time_with_zero_on_free() {
    for (name, format) in [
        ("mimo", ChatFormat::MimoV2_6),
        ("deepseek", ChatFormat::DeepSeekV4_1),
        ("qwen", ChatFormat::Qwen3_8),
        ("qwen35", ChatFormat::Qwen3_5),
    ] {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../eidola-engine-chat/tests/fixtures")
            .join(name);
        let mut json = Vec::new();
        flate2::read::GzDecoder::new(std::fs::File::open(dir.join("tokenizer.json.gz")).unwrap())
            .read_to_end(&mut json)
            .unwrap();
        let tokenizer = Tokenizer::for_format(
            format,
            &json,
            &std::fs::read(dir.join(format.eos_config_file())).unwrap(),
        )
        .unwrap();
        for (shape, pattern) in [
            ("english", "The quick brown fox jumps over the lazy dog. "),
            ("digits", "1234567890"),
        ] {
            for size in [4 << 10, 256 << 10, 4 << 20] {
                let text = pattern.repeat(size / pattern.len() + 1)[..size].to_owned();
                drop(tokenizer.encode(&text).unwrap());
                let mut elapsed = [0.0; 5];
                for time in &mut elapsed {
                    let start = Instant::now();
                    let ids = black_box(tokenizer.encode(black_box(&text)).unwrap());
                    *time = start.elapsed().as_secs_f64() * 1000.0;
                    black_box(ids.len());
                }
                elapsed.sort_by(f64::total_cmp);
                println!("TIMING {name} {shape} {size} {:.3}", elapsed[2]);
            }
        }
    }
}
