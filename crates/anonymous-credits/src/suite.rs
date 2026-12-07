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

//! The prime-order group the protocol runs in, and every encoding and hash
//! that depends on it.
//!
//! The protocol (`lib.rs`) is written once against [`Ciphersuite`]. A suite
//! supplies the group, its canonical encodings, how the four generators and
//! every Fiat-Shamir challenge are derived, and its scalar multiplications.
//! Two suites never share a transcript: each has its own protocol version
//! string and its own generator derivation.

use group::{Group, ff::PrimeField};
use rand_core::CryptoRngCore;
use subtle::ConditionallySelectable;
use zeroize::Zeroize;

/// A prime-order group with the encodings and hashes the protocol needs.
///
/// # Contract
///
/// - The group has prime order: every non-identity element generates it.
/// - [`Ciphersuite::mul`], [`Ciphersuite::table_mul`] and
///   [`Ciphersuite::mul_generator`] run in time independent of the scalar.
/// - The `vartime_*` multiplications may branch on their scalars; the
///   protocol calls them only with public scalars.
/// - [`Ciphersuite::decode_scalar`] accepts exactly the outputs of
///   [`Ciphersuite::encode_scalar`]; [`Ciphersuite::decode_point`] accepts the
///   outputs of [`Ciphersuite::encode_point`] and nothing that does not
///   re-encode to itself.
pub trait Ciphersuite: Copy + Clone + Default + core::fmt::Debug + Send + Sync + 'static {
    /// The scalar field.
    type Scalar: PrimeField + Zeroize;
    /// The group.
    type Point: Group<Scalar = Self::Scalar> + ConditionallySelectable + Zeroize;
    /// A precomputed table for constant-time multiplication of one fixed
    /// point.
    type Table: Clone + Send + Sync;
    /// A scalar's canonical encoding.
    type ScalarRepr: AsRef<[u8]>;
    /// A point's canonical encoding.
    type PointRepr: AsRef<[u8]>;
    /// A scalar's value as little-endian bytes, for bit tests.
    type ScalarLeBytes: AsRef<[u8]> + Zeroize;

    /// The first input of every transcript; distinct for every suite.
    const PROTOCOL_VERSION: &'static [u8];
    /// The length of [`Ciphersuite::ScalarRepr`].
    const SCALAR_LEN: usize;
    /// The length of [`Ciphersuite::PointRepr`].
    const POINT_LEN: usize;

    /// A uniformly random scalar.
    fn random_scalar(rng: &mut impl CryptoRngCore) -> Self::Scalar;

    /// The `counter`-th generator for `domain_separator`, with no known
    /// discrete logarithm relative to any other.
    fn hash_to_generator(domain_separator: &str, counter: u32) -> Self::Point;

    /// A challenge scalar read from a transcript's extendable output, with
    /// negligible bias.
    fn challenge(output: &mut blake3::OutputReader) -> Self::Scalar;

    /// The table for `point`.
    fn table(point: &Self::Point) -> Self::Table;
    /// The point a table was built for.
    fn table_point(table: &Self::Table) -> Self::Point;
    /// `scalar * point` for the table's point, in constant time.
    fn table_mul(table: &Self::Table, scalar: &Self::Scalar) -> Self::Point;
    /// `scalar * G` for the group's generator, in constant time.
    fn mul_generator(scalar: &Self::Scalar) -> Self::Point;
    /// `scalar * point`, in constant time.
    fn mul(point: &Self::Point, scalar: &Self::Scalar) -> Self::Point;
    /// `Σ scalars[i] * points[i]`, in variable time. The slices have equal
    /// lengths.
    fn vartime_multiscalar_mul(scalars: &[Self::Scalar], points: &[Self::Point]) -> Self::Point;
    /// `a * point + b * G`, in variable time.
    fn vartime_double_mul_generator(
        a: &Self::Scalar,
        point: &Self::Point,
        b: &Self::Scalar,
    ) -> Self::Point;

    /// The canonical encoding of `scalar`.
    fn encode_scalar(scalar: &Self::Scalar) -> Self::ScalarRepr;
    /// The scalar `bytes` canonically encodes, if any.
    fn decode_scalar(bytes: &[u8]) -> Option<Self::Scalar>;
    /// The canonical encoding of `point`.
    fn encode_point(point: &Self::Point) -> Self::PointRepr;
    /// The canonical encodings of `points`, in order. A suite whose encoding
    /// needs a field inversion per point may share one across the batch.
    fn encode_points(points: &[Self::Point]) -> Vec<Self::PointRepr> {
        points.iter().map(Self::encode_point).collect()
    }
    /// The point `bytes` canonically encodes, if any.
    fn decode_point(bytes: &[u8]) -> Option<Self::Point>;
    /// `scalar`'s value as little-endian bytes.
    fn scalar_le_bytes(scalar: &Self::Scalar) -> Self::ScalarLeBytes;
}
