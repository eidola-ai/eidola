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

//! The Fiat-Shamir transcript: BLAKE3 over length-prefixed inputs, starting
//! from the suite's protocol version and the four generators, then a label,
//! then the proof's scalars and points in their canonical encodings. The
//! challenge is read from BLAKE3's extendable output by the suite.

use std::marker::PhantomData;

use crate::{Ciphersuite, Params};

pub(crate) struct Transcript<G: Ciphersuite> {
    hasher: blake3::Hasher,
    suite: PhantomData<G>,
}

fn update(hasher: &mut blake3::Hasher, bytes: &[u8]) {
    hasher.update(&(bytes.len() as u64).to_be_bytes());
    hasher.update(bytes);
}

impl<G: Ciphersuite> Transcript<G> {
    /// The state after the protocol version and the generators (spec Section
    /// 3.6, CreateTranscript steps 1–6), cached in [`Params`].
    pub(crate) fn base_hasher(generators: &[G::Point; 4]) -> blake3::Hasher {
        let mut hasher = blake3::Hasher::new();
        update(&mut hasher, G::PROTOCOL_VERSION);
        for encoded in G::encode_points(generators) {
            update(&mut hasher, encoded.as_ref());
        }
        hasher
    }

    pub(crate) fn new(params: &Params<G>, label: &[u8]) -> Self {
        let mut hasher = params.transcript_base.clone();
        update(&mut hasher, label);
        Transcript {
            hasher,
            suite: PhantomData,
        }
    }

    /// The challenge of a transcript `f` fills after `label`.
    pub(crate) fn with(
        params: &Params<G>,
        label: &[u8],
        f: impl FnOnce(&mut Transcript<G>),
    ) -> G::Scalar {
        let mut transcript = Transcript::new(params, label);
        f(&mut transcript);
        transcript.challenge()
    }

    pub(crate) fn add_elements(&mut self, elements: &[G::Point]) {
        for encoded in G::encode_points(elements) {
            update(&mut self.hasher, encoded.as_ref());
        }
    }

    pub(crate) fn add_scalars(&mut self, scalars: &[G::Scalar]) {
        for scalar in scalars {
            update(&mut self.hasher, G::encode_scalar(scalar).as_ref());
        }
    }

    pub(crate) fn challenge(self) -> G::Scalar {
        G::challenge(&mut self.hasher.finalize_xof())
    }
}
