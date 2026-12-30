// Copyright 2026 Eidola, Inc. and contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Known-answer tests of the P-384 suite's operations one at a time, from
//! inputs that involve no RNG: the generators, the challenge reduction, the
//! scalar and point arithmetic, and which encodings are accepted.
//!
//! The values were recorded with `p384` 0.13.1. Issued credentials, stored
//! wallet entries and live issuer keys depend on them, so a dependency update
//! that moves one of them is not an update.

use anonymous_credits::{Ciphersuite, p384::P384};
use group::Group;

type Scalar = <P384 as Ciphersuite>::Scalar;
type Point = <P384 as Ciphersuite>::Point;

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn point_hex(point: &Point) -> String {
    hex(P384::encode_point(point).as_ref())
}

fn scalar_hex(scalar: &Scalar) -> String {
    hex(P384::encode_scalar(scalar).as_ref())
}

fn xof(label: &str, i: u32) -> blake3::OutputReader {
    let mut hasher = blake3::Hasher::new();
    hasher.update(label.as_bytes());
    hasher.update(&i.to_be_bytes());
    hasher.finalize_xof()
}

fn challenge(label: &str, i: u32) -> Scalar {
    P384::challenge(&mut xof(label, i))
}

fn check(label: &str, actual: &[String], expected: &[&str]) {
    assert_eq!(actual, expected, "{label}: {actual:#?}");
}

#[test]
fn generators() {
    let actual: Vec<String> = ["ACT-v1:test:vectors:v0:2025-01-01", ""]
        .iter()
        .flat_map(|ds| (0..4).map(|i| point_hex(&P384::hash_to_generator(ds, i))))
        .collect();
    check("generators", &actual, GENERATORS);
}

#[test]
fn many_generators() {
    let mut hasher = blake3::Hasher::new();
    for i in 0..256u32 {
        let domain_separator = "x".repeat(i as usize);
        hasher.update(P384::encode_point(&P384::hash_to_generator(&domain_separator, i)).as_ref());
    }
    assert_eq!(hasher.finalize().to_hex().as_str(), MANY_GENERATORS);
}

#[test]
fn challenges() {
    let actual: Vec<String> = (0..4)
        .map(|i| scalar_hex(&challenge("challenge", i)))
        .collect();
    check("challenges", &actual, CHALLENGES);
}

/// Every operation the protocol uses, over inputs derived from BLAKE3.
#[test]
fn arithmetic() {
    let mut hasher = blake3::Hasher::new();
    let mut scalar = |s: &Scalar| {
        hasher.update(P384::encode_scalar(s).as_ref());
        hasher.update(P384::scalar_le_bytes(s).as_ref());
    };
    let minus_one = -Scalar::ONE;
    let mut scalars = vec![Scalar::ZERO, Scalar::ONE, minus_one, Scalar::from(u64::MAX)];
    scalars.extend((0..60).map(|i| challenge("arithmetic", i)));
    for (i, a) in scalars.iter().enumerate() {
        let b = &scalars[(i + 1) % scalars.len()];
        scalar(&(*a + b));
        scalar(&(*a - b));
        scalar(&(*a * b));
        scalar(&-*a);
        scalar(&a.double());
        scalar(&a.square());
        scalar(&a.invert().unwrap_or(Scalar::ZERO));
    }
    let mut point = |p: &Point| {
        hasher.update(P384::encode_point(p).as_ref());
    };
    for (i, a) in scalars.iter().enumerate() {
        let b = &scalars[(i + 1) % scalars.len()];
        let p = P384::mul_generator(a);
        let q = P384::hash_to_generator("arithmetic", i as u32);
        point(&p);
        point(&(p + q));
        point(&(p - q));
        point(&-q);
        point(&q.double());
        point(&P384::mul(&q, b));
        point(&P384::table_mul(&P384::table(&q), a));
        point(&P384::vartime_double_mul_generator(a, &q, b));
        point(&P384::vartime_multiscalar_mul(&[*a, *b], &[p, q]));
    }
    assert_eq!(hasher.finalize().to_hex().as_str(), ARITHMETIC);
}

/// Which candidate encodings decode, and to what: arbitrary ones, and ones on
/// both sides of the field prime and of the group order.
#[test]
fn decoding() {
    let mut hasher = blake3::Hasher::new();
    let mut accepted = [0u32; 2];
    for i in 0..2048u32 {
        let mut bytes = [0u8; 49];
        xof("decoding", i).fill(&mut bytes);
        // Tags 0 to 7: every SEC1 tag, and some that are none.
        bytes[0] &= 0x07;
        let last = bytes[48];
        match i % 8 {
            // p with its last byte and the bit worth 2^32 replaced.
            0 => {
                bytes[1..].copy_from_slice(&FIELD_PRIME);
                bytes[48] = last;
                bytes[44] = last & 1;
            }
            // n with its last byte replaced.
            1 => {
                let minus_one = P384::encode_scalar(&-Scalar::ONE);
                bytes[1..].copy_from_slice(minus_one.as_ref());
                bytes[48] = last;
            }
            _ => {}
        }
        for (kind, decoded) in [
            P384::decode_point(&bytes).map(|p| point_hex(&p)),
            P384::decode_scalar(&bytes[1..]).map(|s| scalar_hex(&s)),
        ]
        .into_iter()
        .enumerate()
        {
            accepted[kind] += u32::from(decoded.is_some());
            hasher.update(decoded.as_deref().unwrap_or("refused").as_bytes());
        }
    }
    assert_eq!((accepted, hasher.finalize().to_hex().as_str()), DECODING);
}

/// 2^384 - 2^128 - 2^96 + 2^32 - 1.
const FIELD_PRIME: [u8; 48] = {
    let mut p = [0xff; 48];
    p[31] = 0xfe;
    let mut i = 36;
    while i < 44 {
        p[i] = 0;
        i += 1;
    }
    p
};

const GENERATORS: &[&str] = &[
    "02037ed51c374fbc636f65fae184ac5e032926f581d1d7d8ffda14e76e06efc54c64c46c13aa71f33ba74c124c3b1a7b35",
    "0224a1821497d6f190923e9042d6f262467bff6106cb0ec5a47ad0f426aea523f18dee9bc882304f9f351625edab96af50",
    "035c5150e71990176eba06eabd75b3ac302c2427818fcf49ce9091eeba4f20b8be3d836ca77a87d9f6826cd8bab7801ae7",
    "020ad59b15e359b8f640d5f05408a93e6071268cf9a7f2a385d80121a24a5d84c37da855e87dd899994a8bdaa54d95d623",
    "02183ef03d2276e2c775ae0c56955f7ac852f198fd1195fb9ed0289eb32a557e0a535bc5c112da90511836e0d7867da4ba",
    "022439020fc7694ab99e01ab3575e1dc3c44e37ac1cdfd3c2c9b425108ec84549a60f3e453af8abd0fe7461ed3b038e956",
    "022dd20b75472c5bc1468c423fa9e48b54c14e9a5f854ef85f55f55c2de8b66cfc771082c4cc6c9983acaec8125c609223",
    "0350fa0a98e5868ef76e318a921ad457556a653e7dcd45503297d3cc42a6b884cef9eb284dd089bde3068eec30901414ff",
];
const MANY_GENERATORS: &str = "d3d49e3b8d8d0cd46a560024d950c127e252b1418812c363fc461e0f205790f4";
const CHALLENGES: &[&str] = &[
    "1dac2edb13895b1fa5a2f2671115b65d1aa4df98f222bee11adaa7f870b08490711fbac8768f8a3925dc5f0d73eed968",
    "839c52263b09033ca9c740a3bbacc10c7989d8b99363fd1a7940f9b3fd5fa1c7d16a171eff37c7d530f61a619c3dd28f",
    "332ebbba8090098d07644cb95a20ad803b4ea15dff4818003339b11ea50d6b917f2d0e66b2fc6320f691ff11d683fb1c",
    "d863b41b7fcec3858d0c178026d3392e3436197bbd5d39ad8c5bc5c795445e0fe92a8348bf9d5a9bf545a229bdd98dee",
];
const ARITHMETIC: &str = "dd4459ec48c25ef4706bf683eaf468f9138d44fbc2afc254dfd4eac3f0f76dc9";
const DECODING: ([u32; 2], &str) = (
    [208, 1649],
    "70886b7e52a26226702a18d299d9ff86bd3230ee89c3c7f6085d706ff681d3ed",
);
