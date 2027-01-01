//! Encoding peak and elapsed time over pinned tokenizers and adversarial text.
#[path = "support/counting.rs"]
mod counting;
#[path = "support/qwen4.rs"]
mod pinned;
use counting::{CURRENT, PEAK};
use eidola_engine_chat::replay::TurnLengths;
use eidola_engine_chat::{ChatFormat, ChatInput, Tokenizer, deepseek, qwen4};
use std::{io::Read, path::PathBuf, sync::atomic::Ordering, time::Instant};

/// One measurement at a time: every test shares the allocator's counters.
static MEASUREMENT: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// A long answer's token lengths say more ids than a window has, and no more of them than
/// it has are held, whether they turn out to be the text's or not.
#[test]
fn ids_past_the_limit_are_not_held() {
    let _measurement = MEASUREMENT.lock().unwrap();
    let limit = 1 << 15;
    let held = |encode: &dyn Fn() -> bool| {
        let before = CURRENT.load(Ordering::SeqCst);
        PEAK.store(before, Ordering::SeqCst);
        assert!(!encode(), "the prompt is past the window");
        PEAK.load(Ordering::SeqCst) - before
    };
    let size = 15 << 20;
    let answered = serde_json::json!([
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a".repeat(size)},
        {"role": "user", "content": "q"},
    ]);
    let input = ChatInput::from_json(&answered.to_string(), None).unwrap();
    let turns = [TurnLengths {
        content: Some(vec![1; size]),
        ..TurnLengths::default()
    }];
    // The ids' vector, and its growth's allocate-before-free.
    let most = 12 * limit + (64 << 10);

    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/deepseek");
    let mut json = Vec::new();
    flate2::read::GzDecoder::new(std::fs::File::open(dir.join("tokenizer.json.gz")).unwrap())
        .read_to_end(&mut json)
        .unwrap();
    let format = ChatFormat::DeepSeekV4_1;
    let eos = std::fs::read(dir.join(format.eos_config_file())).unwrap();
    let tokenizer = Tokenizer::for_format(format, &json, &eos).unwrap();
    let prompt = deepseek::encode(&input, deepseek::EncodeOptions::new(true)).unwrap();
    let peak = held(&|| {
        let ids = tokenizer.encode_prompt_as_sampled(&prompt, &turns, limit);
        ids.unwrap().is_some()
    });
    assert!(peak <= most, "deepseek: {peak} > {most}");

    let tokenizer = pinned::tokenizer();
    let prompt = qwen4::encode(&input, &qwen4::EncodeOptions::default()).unwrap();
    let peak = held(&|| {
        let ids = tokenizer.encode_prompt_as_sampled(&prompt, &turns, limit);
        ids.unwrap().is_some()
    });
    assert!(peak <= most, "qwen4: {peak} > {most}");
}

#[test]
fn encoding_measurements() {
    let _measurement = MEASUREMENT.lock().unwrap();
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
