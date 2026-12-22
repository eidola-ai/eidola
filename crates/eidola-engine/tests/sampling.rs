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

/// A draft the `top_k` or `min_p` filter excludes is never accepted: whatever the
/// drafter proposed, every emitted token has nonzero probability in the filtered target
/// distribution, and a draft outside it ends the chain with the plain sample there.
#[test]
fn a_draft_the_filters_exclude_is_never_accepted() {
    let row = logits();
    for seed in [0, 42, u64::MAX] {
        for params in [
            SamplingParams::new(1.0, 3, 1.0, 0.0, seed).unwrap(),
            SamplingParams::new(1.0, 0, 1.0, 0.5, seed).unwrap(),
            SamplingParams::new(1.5, 40, 1.0, 0.2, seed).unwrap(),
        ] {
            let p = sampling::processed_probs(Logits::new(&row, 2053), &params);
            let support = p.iter().filter(|&&q| q > 0.0).count();
            assert!(support > 1 && support < 2053, "{params:?}: {support}");
            let excluded: Vec<u32> = (0..2053u32)
                .filter(|&t| p[t as usize] == 0.0)
                .step_by(37)
                .collect();
            for first in [1, 7, 1023] {
                for &draft in &excluded {
                    let out =
                        sampling::chain_accept(&[p.clone(), p.clone()], &[draft], &params, first);
                    assert_eq!(out.len(), 1, "{params:?}: draft {draft} accepted");
                    assert_ne!(out[0], draft);
                    assert!(p[out[0] as usize] > 0.0);
                    assert_eq!(
                        out[0],
                        sampling::sample(Logits::new(&row, 2053), &params, first)
                    );
                }
            }
        }
    }
}

/// Rows of logits that differ position to position: a shift of the pinned row.
fn shifted(shift: usize) -> Vec<f32> {
    let row = logits();
    (0..row.len())
        .map(|i| row[(i + shift) % row.len()])
        .collect()
}

/// A drafter whose rows equal the target's proposes the target's own sample at every
/// position, so every shared-draw draft is accepted and the bonus follows, under every
/// filter combination and at any first position.
#[test]
fn shared_draw_proposals_from_the_target_are_always_accepted() {
    for seed in [0, 42, u64::MAX] {
        for params in [
            SamplingParams::greedy(),
            SamplingParams::random(1.0, seed).unwrap(),
            SamplingParams::random(1.3, seed).unwrap(),
            SamplingParams::new(0.7, 257, 0.83, 0.1, seed).unwrap(),
            SamplingParams::new(1.0, 20, 0.95, 0.0, seed).unwrap(),
        ] {
            for first in [1, 7, 1023, u64::from(u32::MAX)] {
                let rows: Vec<Vec<f32>> = (0..4).map(|i| shifted(97 * i)).collect();
                let target: Vec<Vec<f64>> = rows
                    .iter()
                    .map(|r| sampling::processed_probs(Logits::new(r, 2053), &params))
                    .collect();
                let drafts: Vec<u32> = (0..3)
                    .map(|i| {
                        sampling::propose(Logits::new(&rows[i], 2053), &params, first + i as u64)
                    })
                    .collect();
                let out = sampling::chain_accept(&target, &drafts, &params, first);
                assert_eq!(out.len(), 4, "seed {seed}, first {first}: {params:?}");
                assert_eq!(out[..3], drafts[..], "seed {seed}, first {first}");
            }
        }
    }
}

/// A greedy request's proposal is the draft head's argmax, whatever its seed.
#[test]
fn greedy_proposals_are_the_argmax() {
    for shift in [0, 5, 1000] {
        let row = shifted(shift);
        let l = Logits::new(&row, 2053);
        for position in [1, 9, 4096] {
            assert_eq!(
                sampling::propose(l, &SamplingParams::greedy(), position),
                sampling::argmax(l)
            );
        }
    }
}

/// The overlap of two distributions' vocabulary-order cumulative intervals: the
/// probability that one uniform draws the same id from both.
fn interval_overlap(p: &[f64], q: &[f64]) -> f64 {
    let (mut fp, mut fq, mut both) = (0.0f64, 0.0f64, 0.0f64);
    for (a, b) in p.iter().zip(q) {
        let lo = fp.max(fq);
        fp += a;
        fq += b;
        both += (fp.min(fq) - lo).max(0.0);
    }
    both
}

/// Shared-draw proposals are accepted as often as the two distributions' cumulative
/// intervals overlap (at most `Σ min(p, q)`), and here more often than the argmax
/// proposal: over 4,000 seeded positions, a draft head with one logit offset from the
/// target's, under plain and filtered sampling.
#[test]
fn shared_draw_acceptance_is_the_interval_overlap() {
    let row = logits();
    let mut near = row.clone();
    near[1500] += 0.3;
    near[2001] -= 0.2;
    for params in [
        SamplingParams::random(0.5, 3).unwrap(),
        SamplingParams::new(1.0, 20, 0.95, 0.0, 3).unwrap(),
    ] {
        let p = sampling::processed_probs(Logits::new(&row, 2053), &params);
        let q = sampling::processed_probs(Logits::new(&near, 2053), &params);
        let overlap = interval_overlap(&p, &q);
        let mass: f64 = p.iter().zip(&q).map(|(a, b)| a.min(*b)).sum();
        assert!(overlap <= mass + 1e-12);
        let argmax = sampling::argmax(Logits::new(&near, 2053));
        let n = 4000u64;
        let (mut shared, mut greedy) = (0u64, 0u64);
        for pos in 1..=n {
            let t = sampling::sample(Logits::new(&row, 2053), &params, pos);
            shared += u64::from(sampling::propose(Logits::new(&near, 2053), &params, pos) == t);
            greedy += u64::from(argmax == t);
        }
        let shared = shared as f64 / n as f64;
        let greedy = greedy as f64 / n as f64;
        assert!(
            (shared - overlap).abs() < 0.03,
            "shared draw {shared:.3}, interval overlap {overlap:.3}, mass {mass:.3}"
        );
        assert!(shared > greedy, "shared {shared:.3}, argmax {greedy:.3}");
    }
}

/// A request's seed never prints: `Debug` redacts it, whatever the seed.
#[test]
fn sampling_params_print_the_seed_redacted() {
    for seed in [8_675_309, u64::MAX] {
        let printed = format!("{:?}", SamplingParams::new(0.7, 3, 0.9, 0.1, seed).unwrap());
        assert!(!printed.contains(&seed.to_string()), "{printed}");
        assert!(printed.contains("seed: <redacted>"), "{printed}");
    }
}
