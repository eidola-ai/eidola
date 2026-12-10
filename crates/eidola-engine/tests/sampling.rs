//! Sampling compatibility and coupling at absolute token positions.

use eidola_engine::sampling::{self, Logits, SamplingParams};

fn logits() -> Vec<f32> {
    (0..2053)
        .map(|i| {
            if i % 13 == 0 {
                f32::NEG_INFINITY
            } else {
                ((i * 37 % 101) as f32 - 50.0) / 16.0
            }
        })
        .collect()
}

#[test]
fn undrafted_samples_are_pinned() {
    let row = logits();
    // Pinned ordinary target samples. Rows span
    // three sum chunks and include ties and masked ids.
    let expected = [
        [
            1, 575, 1646, 987, 458, 363, 8, 1064, 177, 1220, 958, 262, 1785, 423, 1026, 1867,
        ],
        [
            8, 573, 1646, 969, 453, 363, 8, 1059, 161, 1201, 939, 262, 1777, 412, 1018, 1856,
        ],
        [
            1225, 1100, 1841, 679, 1146, 191, 1943, 851, 360, 1839, 209, 1905, 434, 1572, 1916,
            1113,
        ],
        [
            1220, 1100, 1837, 666, 1141, 191, 1938, 846, 352, 1837, 199, 1897, 423, 1564, 1908,
            1108,
        ],
        [
            605, 1927, 5, 409, 1037, 933, 434, 1883, 586, 1427, 2017, 1364, 1184, 638, 1119, 207,
        ],
        [
            603, 1908, 8, 393, 1029, 928, 434, 1878, 584, 1422, 2009, 1362, 1171, 636, 1119, 199,
        ],
    ];
    let mut expected = expected.iter();
    for seed in [0, 42, u64::MAX] {
        for (t, k, p, m) in [(1.0, 0, 1.0, 0.0), (0.7, 257, 0.83, 0.1)] {
            let params = SamplingParams::new(t, k, p, m, seed).unwrap();
            let got: Vec<_> = (0..16)
                .map(|pos| sampling::sample(Logits::new(&row, 2053), &params, pos))
                .collect();
            assert_eq!(
                &got,
                expected.next().unwrap(),
                "seed {seed}, temperature {t}"
            );
        }
    }
}

/// A uniform target at seed 0 and position 7 selects id 2. A mismatching
/// proposal at id 0 must leave that target sample unchanged.
#[test]
fn mismatch_uses_the_plain_sample() {
    let params = SamplingParams::random(1.0, 0).unwrap();
    let p = vec![0.25; 4];
    assert_eq!(sampling::sample(Logits::new(&[0.0; 4], 4), &params, 7), 2);
    assert_eq!(
        sampling::chain_accept(&[p.clone(), p], &[0], &params, 7),
        [2]
    );
}

/// Every possible matching-prefix length, including a bonus, under every
/// filter combination. Comparisons are against plain sampling, independently
/// of chain_accept, so a different acceptance/resampling stream fails.
#[test]
fn accepted_prefix_is_exactly_the_plain_samples() {
    let row = logits();
    for seed in [0, 42, u64::MAX] {
        for params in [
            SamplingParams::greedy(),
            SamplingParams::random(1.3, seed).unwrap(),
            SamplingParams::new(0.7, 257, 0.83, 0.1, seed).unwrap(),
        ] {
            let p = sampling::processed_probs(Logits::new(&row, 2053), &params);
            for first in [0, 7, 1023, u64::from(u32::MAX)] {
                let plain: Vec<_> = (0..6)
                    .map(|i| sampling::sample(Logits::new(&row, 2053), &params, first + i))
                    .collect();
                for k in 0..=5 {
                    for matched in 0..=k {
                        let mut drafts = plain[..k].to_vec();
                        if matched < k {
                            drafts[matched] = (drafts[matched] + 1) % 2053;
                        }
                        assert_eq!(
                            sampling::chain_accept(
                                &vec![p.clone(); k + 1],
                                &drafts,
                                &params,
                                first
                            ),
                            plain[..=matched],
                            "seed {seed}, first {first}, width {k}, matched {matched}"
                        );
                    }
                }
            }
        }
    }
}
