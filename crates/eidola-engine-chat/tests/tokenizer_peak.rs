//! Encoding peak and elapsed time over pinned tokenizers and adversarial text.
#[path = "support/counting.rs"]
mod counting;
use counting::{CURRENT, PEAK};
use eidola_engine_chat::{ChatFormat, Tokenizer};
use std::{io::Read, path::PathBuf, sync::atomic::Ordering, time::Instant};

#[test]
fn encoding_measurements() {
    let mut over = Vec::new();
    for (name, format) in [
        ("mimo", ChatFormat::MimoV2_6),
        ("deepseek", ChatFormat::DeepSeekV4_1),
        ("qwen", ChatFormat::Qwen3_8),
        ("qwen35", ChatFormat::Qwen3_5),
    ] {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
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
            drop(tokenizer.encode(pattern).unwrap());
            for size in [4 << 10, 256 << 10, 4 << 20] {
                let text = pattern.repeat(size / pattern.len() + 1)[..size].to_owned();
                let mut elapsed = Vec::new();
                let mut peak = 0;
                let mut count = 0;
                for _ in 0..3 {
                    let before = CURRENT.load(Ordering::SeqCst);
                    PEAK.store(before, Ordering::SeqCst);
                    let start = Instant::now();
                    let ids = tokenizer.encode(&text).unwrap();
                    elapsed.push(start.elapsed().as_secs_f64() * 1000.0);
                    peak = peak.max(PEAK.load(Ordering::SeqCst) - before);
                    count = ids.len();
                }
                if peak > size * 10 {
                    over.push(format!(
                        "{name}/{shape}/{size}: {peak} exceeds {}",
                        size * 10
                    ));
                }
                elapsed.sort_by(f64::total_cmp);
                println!(
                    "ENCODE {name} {shape} {size} {count} {peak} {:.3}",
                    elapsed[1]
                );
            }
        }
    }
    assert!(over.is_empty(), "{}", over.join("\n"));
}
