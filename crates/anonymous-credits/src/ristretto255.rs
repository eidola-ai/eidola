// Copyright 2025 Google LLC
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

//! The ristretto255 suite: byte-for-byte the protocol of
//! `anonymous-credit-tokens` 0.4.2 (its generators, transcripts and CBOR
//! messages), so the generic protocol is checked against that crate's own
//! outputs.

use curve25519_dalek::{
    RistrettoPoint, Scalar, constants::RISTRETTO_BASEPOINT_TABLE,
    ristretto::RistrettoBasepointTable, traits::VartimeMultiscalarMul,
};
use rand_core::CryptoRngCore;

use crate::Ciphersuite;

/// The ristretto255 group (RFC 9496) with the upstream crate's encodings.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Ristretto255;

impl Ciphersuite for Ristretto255 {
    type Scalar = Scalar;
    type Point = RistrettoPoint;
    type Table = RistrettoBasepointTable;
    type ScalarRepr = [u8; 32];
    type PointRepr = [u8; 32];
    type ScalarLeBytes = [u8; 32];

    const PROTOCOL_VERSION: &'static [u8] = b"curve25519-ristretto anonymous-credits v1.0";
    const SCALAR_LEN: usize = 32;
    const POINT_LEN: usize = 32;

    fn random_scalar(rng: &mut impl CryptoRngCore) -> Scalar {
        Scalar::random(rng)
    }

    fn hash_to_generator(domain_separator: &str, counter: u32) -> RistrettoPoint {
        // The seed is the length-prefixed domain separator's BLAKE3 hash.
        let domain_separator_bytes = domain_separator.as_bytes();
        let mut hasher = blake3::Hasher::new();
        hasher.update(&(domain_separator_bytes.len() as u64).to_be_bytes());
        hasher.update(domain_separator_bytes);
        let seed = hasher.finalize();
        let seed = seed.as_bytes();

        let mut hasher = blake3::Hasher::new();
        hasher.update(&(domain_separator_bytes.len() as u64).to_be_bytes());
        hasher.update(domain_separator_bytes);
        hasher.update(&(seed.len() as u64).to_be_bytes());
        hasher.update(seed);
        hasher.update(&(4u64).to_be_bytes());
        hasher.update(&counter.to_le_bytes());

        let mut uniform_bytes = [0u8; 64];
        hasher.finalize_xof().fill(&mut uniform_bytes);
        RistrettoPoint::from_uniform_bytes(&uniform_bytes)
    }

    fn challenge(output: &mut blake3::OutputReader) -> Scalar {
        let mut wide = [0u8; 64];
        output.fill(&mut wide);
        Scalar::from_bytes_mod_order_wide(&wide)
    }

    fn table(point: &RistrettoPoint) -> RistrettoBasepointTable {
        RistrettoBasepointTable::create(point)
    }

    fn table_point(table: &RistrettoBasepointTable) -> RistrettoPoint {
        table.basepoint()
    }

    fn table_mul(table: &RistrettoBasepointTable, scalar: &Scalar) -> RistrettoPoint {
        table * scalar
    }

    fn mul_generator(scalar: &Scalar) -> RistrettoPoint {
        RISTRETTO_BASEPOINT_TABLE * scalar
    }

    fn mul(point: &RistrettoPoint, scalar: &Scalar) -> RistrettoPoint {
        point * scalar
    }

    fn vartime_multiscalar_mul(scalars: &[Scalar], points: &[RistrettoPoint]) -> RistrettoPoint {
        debug_assert_eq!(scalars.len(), points.len());
        RistrettoPoint::vartime_multiscalar_mul(scalars, points)
    }

    fn vartime_double_mul_generator(
        a: &Scalar,
        point: &RistrettoPoint,
        b: &Scalar,
    ) -> RistrettoPoint {
        RistrettoPoint::vartime_double_scalar_mul_basepoint(a, point, b)
    }

    fn encode_scalar(scalar: &Scalar) -> [u8; 32] {
        scalar.to_bytes()
    }

    fn decode_scalar(bytes: &[u8]) -> Option<Scalar> {
        let bytes: [u8; 32] = bytes.try_into().ok()?;
        Scalar::from_canonical_bytes(bytes).into()
    }

    fn encode_point(point: &RistrettoPoint) -> [u8; 32] {
        point.compress().to_bytes()
    }

    fn decode_point(bytes: &[u8]) -> Option<RistrettoPoint> {
        curve25519_dalek::ristretto::CompressedRistretto::from_slice(bytes)
            .ok()?
            .decompress()
    }

    fn scalar_le_bytes(scalar: &Scalar) -> [u8; 32] {
        scalar.to_bytes()
    }
}
