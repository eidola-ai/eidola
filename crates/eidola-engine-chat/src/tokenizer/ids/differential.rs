//! Deterministic comparisons against the complete backend pipeline.

use super::{Tokenizer, tests::tokenizers};
use crate::Prompt;
use std::{ops::Range, path::PathBuf, process::Command};

struct Random(u64);
impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut n = self.0;
        n = (n ^ (n >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        n = (n ^ (n >> 27)).wrapping_mul(0x94d049bb133111eb);
        n ^ (n >> 31)
    }
    fn index(&mut self, len: usize) -> usize {
        self.next() as usize % len
    }
    fn boundary(&mut self, text: &str) -> usize {
        let mut at = self.index(text.len() + 1);
        while !text.is_char_boundary(at) {
            at -= 1;
        }
        at
    }
}

fn corpus() -> Vec<(PathBuf, String)> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let output = Command::new("git")
        .args([
            "ls-files",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
        ])
        .current_dir(&root)
        .output()
        .unwrap();
    assert!(output.status.success());
    let mut files = Vec::new();
    for name in output.stdout.split(|b| *b == 0).filter(|s| !s.is_empty()) {
        let path = PathBuf::from(std::str::from_utf8(name).unwrap());
        if let Ok(text) = std::fs::read_to_string(root.join(&path))
            && !text.contains('\0')
            && !text.is_empty()
        {
            files.push((path, text));
        }
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    files.dedup_by(|a, b| a.0 == b.0);
    assert!(
        files
            .iter()
            .any(|(p, _)| p.extension().is_some_and(|s| s == "ftl"))
    );
    files
}

const HARD: &[&str] = &[
    "",
    "a",
    "Z",
    "0",
    "1234567890",
    "'RE",
    "'s",
    " ",
    "\t",
    "\r\n",
    "\r",
    "\n",
    "\0",
    "\u{301}",
    "\u{315}\u{300}\u{327}",
    "\u{344}",
    "\u{1d160}",
    "\u{0340}",
    "\u{212a}",
    "\u{212b}",
    "\u{037e}",
    "\u{1100}\u{1161}\u{11a8}",
    "\u{ac00}\u{11a8}",
    "\u{fffD}",
    "\u{0378}",
    "\u{10ffff}",
    "\u{feff}",
    "\u{200b}",
    "\u{200d}",
    "\u{202e}",
    "\u{2066}",
    "👩🏽‍💻",
    "🏳️‍🌈",
    "你好",
    "龥龦",
    "あア",
    "١२３",
    "\u{e000}",
    "\u{f0000}",
    "<|im_start|>",
    "<think>",
    "｜DSML｜DSML｜",
    "<dsml:",
    "</dsml:",
    "\u{a0}",
    "\u{2028}",
    "\u{2029}",
];

fn unicode(rng: &mut Random) -> String {
    let mut text = String::new();
    for _ in 0..rng.index(48) {
        match rng.index(5) {
            0 => {
                if let Some(c) = char::from_u32(rng.index(0x110000) as u32) {
                    text.push(c);
                }
            }
            1 => {
                // Long runs exercise both sides of the 64-byte BPE boundary.
                let part = HARD[rng.index(HARD.len())];
                text.push_str(&part.repeat(rng.index(100)));
            }
            _ => text.push_str(HARD[rng.index(HARD.len())]),
        }
    }
    text
}

fn spans(rng: &mut Random, text: &str, case: usize) -> Vec<Range<usize>> {
    if case.is_multiple_of(4) {
        return Vec::new();
    }
    if case % 4 == 1 {
        return if text.is_empty() {
            Vec::new()
        } else {
            std::iter::once(0..text.len()).collect()
        };
    }
    let mut points: Vec<_> = (0..2 + rng.index(8)).map(|_| rng.boundary(text)).collect();
    points.sort_unstable();
    points.dedup();
    points.chunks_exact(2).map(|p| p[0]..p[1]).collect()
}

fn mismatch(tokenizer: &Tokenizer, text: &str, data: &[Range<usize>]) -> bool {
    tokenizer.encode_with_data(text, data) != tokenizer.encode_with_data_reference(text, data)
}

fn minimize(
    tokenizer: &Tokenizer,
    text: &str,
    data: &[Range<usize>],
) -> (String, Vec<Range<usize>>) {
    let mut text = text.to_owned();
    let mut data = data.to_vec();
    let mut width = text.chars().count().div_ceil(2);
    while width > 0 {
        let mut start = 0;
        while start < text.len() {
            let end = text[start..]
                .char_indices()
                .nth(width)
                .map_or(text.len(), |(n, _)| start + n);
            let map = |p: usize| {
                if p <= start {
                    p
                } else {
                    start + p.saturating_sub(end)
                }
            };
            let next_data: Vec<_> = data
                .iter()
                .map(|s| map(s.start)..map(s.end))
                .filter(|s| !s.is_empty())
                .collect();
            let mut next = text.clone();
            next.replace_range(start..end, "");
            if mismatch(tokenizer, &next, &next_data) {
                text = next;
                data = next_data;
            } else {
                start = end;
            }
        }
        width /= 2;
    }
    (text, data)
}

fn run(cases: usize, repository: bool) {
    let files = if repository {
        corpus()
    } else {
        [
            ("tokenizer.rs", include_str!("../../tokenizer.rs")),
            ("README.md", include_str!("../../../../../README.md")),
            ("compose.yaml", include_str!("../../../../../compose.yaml")),
            (
                "template_cases.json",
                include_str!("../../../tests/fixtures/qwen/template_cases.json"),
            ),
            (
                "onboarding.ftl",
                include_str!("../../../../eidola-mobile/locales/en/onboarding.ftl"),
            ),
        ]
        .into_iter()
        .map(|(path, text)| (PathBuf::from(path), text.to_owned()))
        .collect()
    };
    if repository {
        assert!(cases / 3 >= files.len(), "each text file must be sampled");
    }
    let mut total_mismatches = 0;
    for (name, tokenizer) in ["mimo", "deepseek", "qwen", "qwen35", "muse"]
        .into_iter()
        .zip(tokenizers())
    {
        let mut rng = Random(0xd01a_5eed_a11c_0de5);
        let mut added: Vec<_> = tokenizer
            .inner
            .get_added_tokens_decoder()
            .into_iter()
            .collect();
        added.sort_by_key(|(id, _)| *id);
        let mut mismatches = 0;
        for case in 0..cases {
            let text = match case % 3 {
                0 => unicode(&mut rng),
                1 => {
                    let (_, text) = &files[(case / 3) % files.len()];
                    let start = rng.boundary(text);
                    let mut end = (start + rng.index(512)).min(text.len());
                    while !text.is_char_boundary(end) {
                        end -= 1;
                    }
                    text[start..end].to_owned()
                }
                _ => {
                    let mut text = String::new();
                    for k in 0..1 + rng.index(12) {
                        let token = &added[(case / 3 + k) % added.len()].1.content;
                        text.push_str(token);
                        if rng.index(3) != 0 {
                            text.push_str(HARD[rng.index(HARD.len())]);
                        }
                    }
                    text
                }
            };
            let data = spans(&mut rng, &text, case);
            let expected = tokenizer.encode_with_data_reference(&text, &data);
            let got = tokenizer.encode_with_data(&text, &data);
            let bare = tokenizer
                .inner
                .encode(text.as_str(), false)
                .map(|e| e.get_ids().to_vec())
                .map_err(super::tokenization_failed);
            let raw_got = tokenizer.encode(&text);
            let len = expected.as_ref().map_or(text.len(), Vec::len);
            let limit = match case % 4 {
                0 => 0,
                1 => len,
                2 => len + 1,
                _ => rng.index(len + 5),
            };
            let prompt = Prompt::from_parts(text.clone(), data.clone());
            let bounded = tokenizer.encode_prompt_with_limit(&prompt, limit);
            let limit_matches = match (&expected, &bounded) {
                (Ok(ids), Ok(result)) => *result == (ids.len() < limit).then(|| ids.clone()),
                (Err(_), Ok(None)) | (Err(_), Err(_)) => true,
                _ => false,
            };
            if expected != got || bare != raw_got || !limit_matches {
                mismatches += 1;
                if mismatches <= 10 {
                    let (small, spans) = minimize(tokenizer, &text, &data);
                    eprintln!(
                        "DIFFERENCE {name} case={case} limit={limit} text={small:?} data={spans:?} expected={:?} got={:?}; bounded={bounded:?}",
                        tokenizer.encode_with_data_reference(&small, &spans),
                        tokenizer.encode_with_data(&small, &spans)
                    );
                }
            }
            if repository && (case + 1).is_multiple_of(25_000) {
                eprintln!(
                    "DIFFERENTIAL {name}: {} cases, {mismatches} mismatches",
                    case + 1
                );
            }
        }
        eprintln!(
            "DIFFERENTIAL {name}: {cases} cases, {} repository files, {mismatches} mismatches",
            files.len()
        );
        total_mismatches += mismatches;
    }
    assert_eq!(total_mismatches, 0);
}

#[test]
fn deterministic_differential() {
    run(128, false);
}

#[test]
#[ignore = "200,000 deterministic cases per tokenizer, including every repository text file"]
fn heavy_differential() {
    run(200_000, true);
}
