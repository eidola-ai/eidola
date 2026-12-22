// Copyright 2026 Eidola, Inc. and contributors
// SPDX-License-Identifier: Apache-2.0

//! Times every protocol step and prints message sizes, per suite, at the
//! deployment's `L = 32`:
//!
//! ```text
//! cargo run --release -p anonymous-credits --features ristretto255 --example measure
//! ```

use std::time::{Duration, Instant};

use anonymous_credits::{
    Ciphersuite, Params, PreIssuance, PrivateKey, SpendProof, credit_to_scalar,
};
use rand_core::OsRng;

const L: usize = 32;
const RUNS: usize = 25;

fn median(mut f: impl FnMut()) -> Duration {
    let mut times: Vec<Duration> = (0..RUNS)
        .map(|_| {
            let start = Instant::now();
            f();
            start.elapsed()
        })
        .collect();
    times.sort();
    times[RUNS / 2]
}

fn measure<G: Ciphersuite>(name: &str) {
    let ctx = G::Scalar::from(0xE5ADu64);
    let credits = credit_to_scalar::<G, L>(1_000_000).unwrap();
    let charge = credit_to_scalar::<G, L>(123_456).unwrap();
    let back = credit_to_scalar::<G, L>(6_000).unwrap();

    let t_params = median(|| {
        Params::<G>::new("eidola", "inference", "production", "2026-12-04");
    });
    let params = Params::<G>::new("eidola", "inference", "production", "2026-12-04");
    let sk = PrivateKey::<G>::random(OsRng);
    let pre = PreIssuance::<G>::random(OsRng);
    let t_request = median(|| {
        pre.request(&params, OsRng);
    });
    let request = pre.request(&params, OsRng);
    let t_check = median(|| {
        request.verify::<L>(&params, credits).unwrap();
    });
    let t_issue = median(|| {
        sk.issue::<L>(&params, &request, credits, ctx, OsRng)
            .unwrap();
    });
    let response = sk
        .issue::<L>(&params, &request, credits, ctx, OsRng)
        .unwrap();
    let t_finalize = median(|| {
        pre.to_credit_token::<L>(&params, sk.public(), &request, &response)
            .unwrap();
    });
    let token = pre
        .to_credit_token::<L>(&params, sk.public(), &request, &response)
        .unwrap();
    let t_prove = median(|| {
        token.prove_spend::<L>(&params, charge, OsRng).unwrap();
    });
    let (proof, prerefund) = token.prove_spend::<L>(&params, charge, OsRng).unwrap();
    let proof_cbor = proof.to_cbor().unwrap();
    let t_decode = median(|| {
        SpendProof::<G, L>::from_cbor(&proof_cbor).unwrap();
    });
    let t_verify = median(|| {
        sk.refund::<L>(&params, &proof, back, OsRng).unwrap();
    });
    let refund = sk.refund::<L>(&params, &proof, back, OsRng).unwrap();
    let t_refund_finalize = median(|| {
        prerefund
            .to_credit_token(&params, &proof, &refund, sk.public())
            .unwrap();
    });

    println!("## {name}, L = {L} (median of {RUNS})");
    println!();
    println!("| Step | Time |");
    println!("|---|---|");
    for (step, t) in [
        ("Params::new", t_params),
        ("client: issuance request", t_request),
        ("anyone: verify issuance request", t_check),
        ("issuer: issue", t_issue),
        ("client: verify issuance, make token", t_finalize),
        ("client: prove_spend", t_prove),
        ("issuer: decode spend proof (CBOR)", t_decode),
        ("issuer: verify spend + sign refund", t_verify),
        ("client: verify refund, make token", t_refund_finalize),
    ] {
        println!("| {step} | {:.2} ms |", t.as_secs_f64() * 1e3);
    }
    println!();
    println!("| Message | CBOR bytes |");
    println!("|---|---|");
    for (msg, len) in [
        ("public key", sk.public().to_cbor().unwrap().len()),
        ("issuance request", request.to_cbor().unwrap().len()),
        ("issuance response", response.to_cbor().unwrap().len()),
        ("spend proof", proof_cbor.len()),
        ("refund", refund.to_cbor().unwrap().len()),
        (
            "credit token (client storage)",
            token.to_cbor().unwrap().len(),
        ),
        (
            "pre-refund (client storage)",
            prerefund.to_cbor().unwrap().len(),
        ),
    ] {
        println!("| {msg} | {len} |");
    }
    println!();
}

fn primitives<G: Ciphersuite>(name: &str) {
    use group::Group;
    let a = G::random_scalar(&mut OsRng);
    let b = G::random_scalar(&mut OsRng);
    let p = G::Point::random(&mut OsRng);
    let q = G::Point::random(&mut OsRng);
    let table = G::table(&p);
    let encoded = G::encode_point(&p);
    println!("## {name} primitives (median of {RUNS})");
    println!();
    println!("| Operation | Time |");
    println!("|---|---|");
    for (op, t) in [
        (
            "variable-base mul (constant time)",
            median(|| {
                std::hint::black_box(G::mul(&p, &a));
            }),
        ),
        (
            "fixed-base table mul (constant time)",
            median(|| {
                std::hint::black_box(G::table_mul(&table, &a));
            }),
        ),
        (
            "two-term multiscalar mul (variable time)",
            median(|| {
                std::hint::black_box(G::vartime_multiscalar_mul(&[a, b], &[p, q]));
            }),
        ),
        (
            "point encode",
            median(|| {
                std::hint::black_box(G::encode_point(&p));
            }),
        ),
        (
            "point decode",
            median(|| {
                std::hint::black_box(G::decode_point(encoded.as_ref()));
            }),
        ),
        (
            "point add",
            median(|| {
                std::hint::black_box(p + q);
            }),
        ),
    ] {
        println!("| {op} | {:.1} µs |", t.as_secs_f64() * 1e6);
    }
    println!();
}

fn main() {
    primitives::<anonymous_credits::p384::P384>("P-384");
    #[cfg(feature = "ristretto255")]
    primitives::<anonymous_credits::ristretto255::Ristretto255>("ristretto255");
    measure::<anonymous_credits::p384::P384>("P-384");
    #[cfg(feature = "ristretto255")]
    measure::<anonymous_credits::ristretto255::Ristretto255>("ristretto255");
}
