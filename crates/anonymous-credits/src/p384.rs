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

//! The P-384 suite, and the protocol's types instantiated with it.
//!
//! - **Group:** NIST P-384 (secp384r1), prime order, cofactor 1.
//! - **Encodings:** a scalar is 48 bytes big-endian and must be below the
//!   group order; a point is its 49-byte SEC1 compressed form, the identity
//!   49 zero bytes (as for every `group::GroupEncoding` of a Weierstrass
//!   curve).
//! - **Generators:** RFC 9380 `hash_to_curve` with the suite
//!   `P384_XMD:SHA-384_SSWU_RO_` under [`GENERATOR_DST`], of the
//!   length-prefixed domain separator and the generator's index.
//! - **Challenges:** 72 bytes of the transcript's BLAKE3 output reduced as
//!   RFC 9380 `hash_to_field` reduces them (bias below 2^-190).
//! - **Transcripts** begin with [`P384::PROTOCOL_VERSION`].
//!
//! Multiplication of a fixed point uses a radix-16 table of 96 windows read
//! by constant-time selection; of any other point, `p384`'s constant-time
//! fixed-window ladder. Variable-time multiscalar multiplication (for public
//! scalars only) interleaves width-5 NAFs.

use std::sync::{Arc, OnceLock};

use p384::elliptic_curve::{
    Field, Group, PrimeField,
    group::GroupEncoding,
    hash2curve::{ExpandMsgXmd, FromOkm, GroupDigest},
};
use p384::{CompressedPoint, FieldBytes, NistP384, ProjectivePoint};
use rand_core::CryptoRngCore;
use subtle::{ConditionallySelectable, ConstantTimeEq};

use crate::Ciphersuite;

pub use p384::Scalar;

pub use crate::ErrorCode;
pub use crate::cbor::CborError;

/// The RFC 9380 domain separation tag the four generators are hashed under.
pub const GENERATOR_DST: &[u8] = b"ACT-P384-V1-generators-P384_XMD:SHA-384_SSWU_RO_";

/// Windows of a fixed-base table: one per four bits of a 384-bit scalar.
const WINDOWS: usize = 96;

/// The P-384 suite.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct P384;

/// A constant-time multiplication table for one fixed point: entry
/// `[i][j]` is `j * 16^i * P`, the identity at `j = 0`.
#[derive(Clone)]
pub struct Table(Arc<TableInner>);

struct TableInner {
    point: ProjectivePoint,
    windows: Vec<[ProjectivePoint; 16]>,
}

impl Table {
    fn new(point: &ProjectivePoint) -> Self {
        let mut windows = Vec::with_capacity(WINDOWS);
        let mut base = *point;
        for _ in 0..WINDOWS {
            let mut window = [ProjectivePoint::IDENTITY; 16];
            for j in 1..16 {
                window[j] = window[j - 1] + base;
            }
            windows.push(window);
            base = base.double().double().double().double();
        }
        Table(Arc::new(TableInner {
            point: *point,
            windows,
        }))
    }

    fn mul(&self, scalar: &Scalar) -> ProjectivePoint {
        let bytes = zeroize::Zeroizing::new(le_bytes(scalar));
        let mut acc = ProjectivePoint::IDENTITY;
        for (i, window) in self.0.windows.iter().enumerate() {
            let digit = (bytes[i / 2] >> (4 * (i % 2))) & 0x0f;
            let mut entry = ProjectivePoint::IDENTITY;
            for (j, candidate) in window.iter().enumerate().skip(1) {
                entry.conditional_assign(candidate, digit.ct_eq(&(j as u8)));
            }
            acc += entry;
        }
        acc
    }
}

fn generator_table() -> &'static Table {
    static TABLE: OnceLock<Table> = OnceLock::new();
    TABLE.get_or_init(|| Table::new(&ProjectivePoint::GENERATOR))
}

fn le_bytes(scalar: &Scalar) -> [u8; 48] {
    let mut bytes: [u8; 48] = scalar.to_repr().into();
    bytes.reverse();
    bytes
}

/// The width-`w` non-adjacent form of a scalar given as little-endian bytes:
/// digits `d[i]` odd or zero, `|d[i]| < 2^(w-1)`, with `Σ d[i] * 2^i` equal to
/// the scalar. Variable time.
fn non_adjacent_form(le: &[u8], w: usize) -> Vec<i8> {
    debug_assert!((2..=8).contains(&w));
    let bits = le.len() * 8;
    let mut limbs = vec![0u64; le.len().div_ceil(8) + 1];
    for (i, byte) in le.iter().enumerate() {
        limbs[i / 8] |= u64::from(*byte) << (8 * (i % 8));
    }
    let width = 1u64 << w;
    let mask = width - 1;
    let mut naf = vec![0i8; bits + w + 1];
    let mut pos = 0;
    let mut carry = 0u64;
    while pos < bits {
        let index = pos / 64;
        let offset = pos % 64;
        let buffer = if offset + w <= 64 {
            limbs[index] >> offset
        } else {
            (limbs[index] >> offset) | (limbs[index + 1] << (64 - offset))
        };
        let window = carry + (buffer & mask);
        if window & 1 == 0 {
            pos += 1;
            continue;
        }
        if window < width / 2 {
            carry = 0;
            naf[pos] = window as i8;
        } else {
            carry = 1;
            naf[pos] = (window as i64 - width as i64) as i8;
        }
        pos += w;
    }
    if carry == 1 {
        naf[pos] = 1;
    }
    naf
}

/// `Σ scalars[i] * points[i]` by interleaved width-5 NAFs. Variable time.
fn straus(scalars: &[Scalar], points: &[ProjectivePoint]) -> ProjectivePoint {
    const W: usize = 5;
    assert_eq!(scalars.len(), points.len());
    let nafs: Vec<Vec<i8>> = scalars
        .iter()
        .map(|s| non_adjacent_form(&le_bytes(s), W))
        .collect();
    // Odd multiples P, 3P, …, 15P of every point.
    let odd: Vec<[ProjectivePoint; 1 << (W - 2)]> = points
        .iter()
        .map(|p| {
            let double = p.double();
            let mut multiples = [*p; 1 << (W - 2)];
            for k in 1..multiples.len() {
                multiples[k] = multiples[k - 1] + double;
            }
            multiples
        })
        .collect();
    let top = nafs
        .iter()
        .filter_map(|naf| naf.iter().rposition(|d| *d != 0))
        .max();
    let Some(top) = top else {
        return ProjectivePoint::IDENTITY;
    };
    let mut acc = ProjectivePoint::IDENTITY;
    for i in (0..=top).rev() {
        acc = acc.double();
        for (naf, multiples) in nafs.iter().zip(&odd) {
            let digit = naf[i];
            if digit > 0 {
                acc += multiples[(digit as usize) / 2];
            } else if digit < 0 {
                acc -= multiples[(-digit as usize) / 2];
            }
        }
    }
    acc
}

impl Ciphersuite for P384 {
    type Scalar = Scalar;
    type Point = ProjectivePoint;
    type Table = Table;
    type ScalarRepr = FieldBytes;
    type PointRepr = CompressedPoint;
    type ScalarLeBytes = [u8; 48];

    const PROTOCOL_VERSION: &'static [u8] = b"P-384 anonymous-credits v1.0";
    const SCALAR_LEN: usize = 48;
    const POINT_LEN: usize = 49;

    fn random_scalar(rng: &mut impl CryptoRngCore) -> Scalar {
        Scalar::random(rng)
    }

    fn hash_to_generator(domain_separator: &str, counter: u32) -> ProjectivePoint {
        let domain_separator = domain_separator.as_bytes();
        let ds_len = (domain_separator.len() as u64).to_be_bytes();
        let counter_len = 4u64.to_be_bytes();
        let counter = counter.to_le_bytes();
        NistP384::hash_from_bytes::<ExpandMsgXmd<sha2::Sha384>>(
            &[&ds_len, domain_separator, &counter_len, &counter],
            &[GENERATOR_DST],
        )
        .expect("a fixed DST and a short message are within RFC 9380's bounds")
    }

    fn challenge(output: &mut blake3::OutputReader) -> Scalar {
        let mut okm = p384::elliptic_curve::generic_array::GenericArray::default();
        output.fill(&mut okm);
        Scalar::from_okm(&okm)
    }

    fn table(point: &ProjectivePoint) -> Table {
        Table::new(point)
    }

    fn table_point(table: &Table) -> ProjectivePoint {
        table.0.point
    }

    fn table_mul(table: &Table, scalar: &Scalar) -> ProjectivePoint {
        table.mul(scalar)
    }

    fn mul_generator(scalar: &Scalar) -> ProjectivePoint {
        generator_table().mul(scalar)
    }

    fn mul(point: &ProjectivePoint, scalar: &Scalar) -> ProjectivePoint {
        point * scalar
    }

    fn vartime_multiscalar_mul(scalars: &[Scalar], points: &[ProjectivePoint]) -> ProjectivePoint {
        straus(scalars, points)
    }

    fn vartime_double_mul_generator(
        a: &Scalar,
        point: &ProjectivePoint,
        b: &Scalar,
    ) -> ProjectivePoint {
        straus(&[*a, *b], &[*point, ProjectivePoint::GENERATOR])
    }

    fn encode_scalar(scalar: &Scalar) -> FieldBytes {
        scalar.to_repr()
    }

    fn decode_scalar(bytes: &[u8]) -> Option<Scalar> {
        if bytes.len() != 48 {
            return None;
        }
        Scalar::from_repr(*FieldBytes::from_slice(bytes)).into()
    }

    fn encode_point(point: &ProjectivePoint) -> CompressedPoint {
        point.to_bytes()
    }

    fn decode_point(bytes: &[u8]) -> Option<ProjectivePoint> {
        if bytes.len() != 49 {
            return None;
        }
        let repr = CompressedPoint::clone_from_slice(bytes);
        let point: Option<ProjectivePoint> = ProjectivePoint::from_bytes(&repr).into();
        point.filter(|p| p.to_affine().to_bytes() == repr)
    }

    fn scalar_le_bytes(scalar: &Scalar) -> [u8; 48] {
        le_bytes(scalar)
    }
}

/// The issuer's private key, over P-384.
pub type PrivateKey = crate::PrivateKey<P384>;
/// The issuer's public key, over P-384.
pub type PublicKey = crate::PublicKey<P384>;
/// The system parameters, over P-384.
pub type Params = crate::Params<P384>;
/// The client's issuance state, over P-384.
pub type PreIssuance = crate::PreIssuance<P384>;
/// An issuance request, over P-384.
pub type IssuanceRequest = crate::IssuanceRequest<P384>;
/// An issuance response, over P-384.
pub type IssuanceResponse = crate::IssuanceResponse<P384>;
/// A credit token, over P-384.
pub type CreditToken = crate::CreditToken<P384>;
/// A spend proof, over P-384.
pub type SpendProof<const L: usize> = crate::SpendProof<P384, L>;
/// The client's refund state, over P-384.
pub type PreRefund = crate::PreRefund<P384>;
/// A refund, over P-384.
pub type Refund = crate::Refund<P384>;

/// [`crate::credit_to_scalar`] over P-384.
pub fn credit_to_scalar<const L: usize>(amount: u128) -> Result<Scalar, crate::ErrorCode> {
    crate::credit_to_scalar::<P384, L>(amount)
}

/// [`crate::scalar_to_credit`] over P-384.
pub fn scalar_to_credit<const L: usize>(scalar: &Scalar) -> Result<u128, crate::ErrorCode> {
    crate::scalar_to_credit::<P384, L>(scalar)
}

/// A scalar's canonical encoding: 48 bytes, big-endian.
pub fn scalar_bytes(scalar: &Scalar) -> [u8; 48] {
    scalar.to_repr().into()
}

/// The scalar a 256-bit digest denotes, read big-endian. Every such value is
/// below the group order, so the mapping is injective.
pub fn scalar_from_digest(digest: &[u8; 32]) -> Scalar {
    let mut repr = FieldBytes::default();
    repr[16..].copy_from_slice(digest);
    Option::from(Scalar::from_repr(repr)).expect("2^256 is below the P-384 group order")
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use rand_chacha::ChaCha20Rng;
    use rand_core::SeedableRng;

    fn scalar(seed: [u8; 32]) -> Scalar {
        Scalar::random(&mut ChaCha20Rng::from_seed(seed))
    }

    fn naive(scalars: &[Scalar], points: &[ProjectivePoint]) -> ProjectivePoint {
        scalars.iter().zip(points).map(|(s, p)| p * s).sum()
    }

    #[test]
    fn edge_scalars_multiply_correctly() {
        let minus_one = -Scalar::ONE;
        let point = ProjectivePoint::GENERATOR * scalar([7; 32]);
        let table = Table::new(&point);
        for s in [
            Scalar::ZERO,
            Scalar::ONE,
            minus_one,
            Scalar::from(16u64),
            Scalar::from(15u64),
        ] {
            assert_eq!(table.mul(&s), point * s);
            assert_eq!(P384::mul_generator(&s), ProjectivePoint::GENERATOR * s);
            assert_eq!(straus(&[s], &[point]), point * s);
            assert_eq!(
                straus(&[s, minus_one], &[point, point]),
                point * (s - Scalar::ONE)
            );
        }
        assert_eq!(straus(&[], &[]), ProjectivePoint::IDENTITY);
    }

    #[test]
    fn generators_are_fixed_and_distinct() {
        let gens: Vec<_> = (0..4)
            .map(|i| P384::hash_to_generator("ACT-v1:a:b:c:d", i))
            .collect();
        for (i, g) in gens.iter().enumerate() {
            assert!(!bool::from(g.is_identity()));
            assert_ne!(*g, ProjectivePoint::GENERATOR);
            for h in &gens[i + 1..] {
                assert_ne!(g, h);
            }
        }
        assert_ne!(gens[0], P384::hash_to_generator("ACT-v1:a:b:c:e", 0));
    }

    #[test]
    fn digests_map_to_their_big_endian_value() {
        let mut digest = [0u8; 32];
        digest[31] = 5;
        assert_eq!(scalar_from_digest(&digest), Scalar::from(5u64));
        assert_eq!(scalar_from_digest(&[0xff; 32]).to_repr()[..16], [0u8; 16]);
    }

    #[test]
    fn non_canonical_encodings_are_refused() {
        // The group order itself, and all-ones: both at or above it.
        let order = Scalar::ZERO - Scalar::ONE;
        let mut at_order: [u8; 48] = order.to_repr().into();
        at_order[47] += 1;
        assert!(P384::decode_scalar(&at_order).is_none());
        assert!(P384::decode_scalar(&[0xff; 48]).is_none());
        assert!(P384::decode_scalar(&[0; 47]).is_none());
        // A point with x at or above the field prime, and bad tags.
        let mut bad = [0xffu8; 49];
        bad[0] = 0x02;
        assert!(P384::decode_point(&bad).is_none());
        let mut good: [u8; 49] = P384::encode_point(&ProjectivePoint::GENERATOR).into();
        assert!(P384::decode_point(&good).is_some());
        good[0] = 0x04;
        assert!(P384::decode_point(&good).is_none());
        assert_eq!(
            P384::decode_point(&[0; 49]),
            Some(ProjectivePoint::IDENTITY)
        );
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(48))]

        #[test]
        fn table_mul_matches_the_ladder(a in any::<[u8; 32]>(), b in any::<[u8; 32]>()) {
            let point = ProjectivePoint::GENERATOR * scalar(a);
            let s = scalar(b);
            prop_assert_eq!(Table::new(&point).mul(&s), point * s);
            prop_assert_eq!(P384::mul_generator(&s), ProjectivePoint::GENERATOR * s);
        }

        #[test]
        fn straus_matches_the_naive_sum(seeds in proptest::collection::vec(any::<[u8; 32]>(), 1..5)) {
            let scalars: Vec<Scalar> = seeds.iter().map(|s| scalar(*s)).collect();
            let points: Vec<ProjectivePoint> =
                seeds.iter().map(|s| ProjectivePoint::GENERATOR * scalar([s[0] ^ 0x5a; 32])).collect();
            prop_assert_eq!(straus(&scalars, &points), naive(&scalars, &points));
        }

        #[test]
        fn naf_reconstructs_the_scalar(seed in any::<[u8; 32]>()) {
            let s = scalar(seed);
            let naf = non_adjacent_form(&le_bytes(&s), 5);
            let mut acc = Scalar::ZERO;
            for digit in naf.iter().rev() {
                acc = acc.double();
                let magnitude = Scalar::from(digit.unsigned_abs() as u64);
                acc = if *digit < 0 { acc - magnitude } else { acc + magnitude };
                prop_assert!(*digit == 0 || (digit % 2 != 0 && digit.abs() < 16));
            }
            prop_assert_eq!(acc, s);
        }

        #[test]
        fn batch_encoding_matches_single(seeds in proptest::collection::vec(any::<[u8; 32]>(), 0..6)) {
            let mut points: Vec<ProjectivePoint> =
                seeds.iter().map(|s| ProjectivePoint::GENERATOR * scalar(*s)).collect();
            points.push(ProjectivePoint::IDENTITY);
            let single: Vec<CompressedPoint> = points.iter().map(P384::encode_point).collect();
            prop_assert_eq!(P384::encode_points(&points), single);
        }
    }
}
