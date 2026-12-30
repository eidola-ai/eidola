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
//
// Modified by Eidola, Inc. from anonymous-credit-tokens 0.4.2: the protocol is
// generic over a prime-order group (`Ciphersuite`), with P-384 and
// ristretto255 suites. See NOTICE.

#![deny(missing_docs)]
#![forbid(unsafe_code)]

//! # Anonymous Credit Tokens over any prime-order group
//!
//! The Anonymous Credit Scheme of Jonathan Katz and Samuel Schlesinger
//! ([draft-schlesinger-cfrg-act]), as implemented by the
//! `anonymous-credit-tokens` crate, written once against a [`Ciphersuite`]:
//!
//! - [`p384::P384`]: NIST P-384, with RFC 9380 hash-to-curve generators.
//! - `ristretto255::Ristretto255` (feature `ristretto255`): byte-for-byte the
//!   upstream crate's protocol.
//!
//! ## WARNING
//!
//! This cryptography is experimental and unaudited.
//!
//! ## Security
//!
//! - **Unlinkability** of a spend to its issuance, and of spends to one
//!   another, holds against an issuer of unbounded computing power: every
//!   commitment a client sends is perfectly hiding, and every signature it
//!   shows is re-randomized. It rests on no hardness assumption.
//! - **Unforgeability** (no credits beyond those issued, no double spends
//!   past the nullifier check) rests on the discrete logarithm problem in the
//!   suite's group, and on the q-strong Diffie-Hellman assumption there, which
//!   BBS signatures rely on and which is at least as strong.
//!
//! ## Protocol sequence
//!
//! ```text
//! Client                                   Issuer
//!   1. PreIssuance (r, k)          [kept]
//!   2. IssuanceRequest            ────────▶  3. verify, 4. IssuanceResponse
//!   5. CreditToken                ◀────────
//!   6. SpendProof + PreRefund     ────────▶  7. verify, 8. check nullifier,
//!                                            9. Refund
//!  10. new CreditToken            ◀────────
//! ```
//!
//! ## Privacy considerations
//!
//! - **Request context (`ctx`)** is revealed in every spend and persists
//!   across the whole issuance-spend-refund chain. A per-client `ctx` makes
//!   every spend linkable; give every client of one context the same value.
//! - **Nullifier storage**: the issuer must record every nullifier from a
//!   verified spend proof, atomically with the refund, and refuse a proof
//!   whose nullifier it has seen.
//!
//! ## Quick start
//!
//! ```
//! use anonymous_credits::OsRng;
//! use anonymous_credits::p384::{Params, PreIssuance, PrivateKey, Scalar, credit_to_scalar};
//! use group::ff::Field;
//!
//! let params = Params::new("example-org", "payment-api", "production", "2024-01-15");
//! let private_key = PrivateKey::random(OsRng);
//!
//! let preissuance = PreIssuance::random(OsRng);
//! let request = preissuance.request(&params, OsRng);
//! let response = private_key
//!     .issue::<32>(&params, &request, credit_to_scalar::<32>(100).unwrap(), Scalar::ZERO, OsRng)
//!     .unwrap();
//! let token = preissuance
//!     .to_credit_token::<32>(&params, private_key.public(), &request, &response)
//!     .unwrap();
//!
//! let (spend_proof, prerefund) = token
//!     .prove_spend::<32>(&params, credit_to_scalar::<32>(30).unwrap(), OsRng)
//!     .unwrap();
//! let refund = private_key.refund(&params, &spend_proof, Scalar::ZERO, OsRng).unwrap();
//! let new_token = prerefund
//!     .to_credit_token(&params, &spend_proof, &refund, private_key.public())
//!     .unwrap();
//! assert_eq!(new_token.credits(), credit_to_scalar::<32>(70).unwrap());
//! ```
//!
//! [draft-schlesinger-cfrg-act]: https://datatracker.ietf.org/doc/draft-schlesinger-cfrg-act/

use group::Group;
use group::ff::{Field, PrimeField};
use subtle::{Choice, ConditionallySelectable, ConstantTimeEq};
use zeroize::{ZeroizeOnDrop, Zeroizing};

mod os_rng;
mod suite;
mod transcript;
use transcript::Transcript;

pub mod cbor;
pub mod p384;
#[cfg(feature = "ristretto255")]
pub mod ristretto255;

pub use os_rng::OsRng;
pub use rand_core::{self, CryptoRng};
pub use suite::Ciphersuite;

/// `scalar`'s value, if it is below 2^128.
pub fn scalar_to_u128<G: Ciphersuite>(scalar: &G::Scalar) -> Option<u128> {
    let bytes = Zeroizing::new(G::scalar_le_bytes(scalar));
    let bytes = bytes.as_ref();
    let value = u128::from_le_bytes(bytes[..16].try_into().expect("16 bytes"));
    bytes[16..].iter().all(|&b| b == 0).then_some(value)
}

/// The private key of the issuer, used to issue and refund credit tokens.
#[derive(ZeroizeOnDrop, Debug, Clone)]
pub struct PrivateKey<G: Ciphersuite> {
    /// The secret scalar.
    x: G::Scalar,
    /// The corresponding public key.
    #[zeroize(skip)]
    public: PublicKey<G>,
}

impl<G: Ciphersuite> PrivateKey<G> {
    /// A new random private key.
    pub fn random(mut rng: impl CryptoRng) -> Self {
        let x = G::random_scalar(&mut rng);
        let public = PublicKey {
            w: G::mul_generator(&x),
        };
        PrivateKey { x, public }
    }

    /// The public key of this private key.
    pub fn public(&self) -> &PublicKey<G> {
        &self.public
    }
}

/// The public key of the issuer, used to verify credit tokens.
#[derive(Debug, Clone)]
pub struct PublicKey<G: Ciphersuite> {
    /// `w = x * G`.
    w: G::Point,
}

/// System parameters: four generators derived from a domain separator that
/// identifies the deployment, and the transcript state they fix.
#[derive(Clone)]
pub struct Params<G: Ciphersuite> {
    /// Generator for the credit amount.
    h1: G::Table,
    /// Generator for the nullifier.
    h2: G::Table,
    /// Generator for the blinding factor.
    h3: G::Table,
    /// Generator for the request context.
    h4: G::Table,
    /// BLAKE3 state after the protocol version and the four generators:
    /// every transcript begins from it.
    transcript_base: blake3::Hasher,
}

impl<G: Ciphersuite> std::fmt::Debug for Params<G> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Params").finish_non_exhaustive()
    }
}

impl<G: Ciphersuite> Params<G> {
    /// Random parameters, for tests. Use [`Params::new`] in a deployment.
    pub fn random(mut rng: impl CryptoRng) -> Self {
        Self::from_points(
            G::Point::random(&mut rng),
            G::Point::random(&mut rng),
            G::Point::random(&mut rng),
            G::Point::random(&mut rng),
        )
    }

    /// Deterministic parameters for the domain separator
    /// `ACT-v1:{organization}:{service}:{deployment_id}:{version}`.
    ///
    /// # Panics
    ///
    /// If a component contains `:`, which would make two deployments'
    /// separators ambiguous.
    pub fn new(organization: &str, service: &str, deployment_id: &str, version: &str) -> Self {
        assert!(
            !organization.contains(':'),
            "organization must not contain ':'"
        );
        assert!(!service.contains(':'), "service must not contain ':'");
        assert!(
            !deployment_id.contains(':'),
            "deployment_id must not contain ':'"
        );
        assert!(!version.contains(':'), "version must not contain ':'");

        let domain_separator = format!("ACT-v1:{organization}:{service}:{deployment_id}:{version}");
        Self::from_points(
            G::hash_to_generator(&domain_separator, 0),
            G::hash_to_generator(&domain_separator, 1),
            G::hash_to_generator(&domain_separator, 2),
            G::hash_to_generator(&domain_separator, 3),
        )
    }

    /// The parameters [`Params::new`] makes for a whole domain separator, if
    /// it has the form `ACT-v1:{organization}:{service}:{deployment_id}:{version}`:
    /// that prefix and exactly four components, none containing `:`.
    pub fn from_domain_separator(domain_separator: &str) -> Option<Self> {
        let mut parts = domain_separator.strip_prefix("ACT-v1:")?.split(':');
        match (
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
        ) {
            (Some(organization), Some(service), Some(deployment_id), Some(version), None) => {
                Some(Self::new(organization, service, deployment_id, version))
            }
            _ => None,
        }
    }

    fn from_points(h1: G::Point, h2: G::Point, h3: G::Point, h4: G::Point) -> Self {
        let transcript_base = Transcript::<G>::base_hasher(&[h1, h2, h3, h4]);
        Params {
            h1: G::table(&h1),
            h2: G::table(&h2),
            h3: G::table(&h3),
            h4: G::table(&h4),
            transcript_base,
        }
    }

    fn h1(&self, s: &G::Scalar) -> G::Point {
        G::table_mul(&self.h1, s)
    }

    fn h2(&self, s: &G::Scalar) -> G::Point {
        G::table_mul(&self.h2, s)
    }

    fn h3(&self, s: &G::Scalar) -> G::Point {
        G::table_mul(&self.h3, s)
    }

    fn h4(&self, s: &G::Scalar) -> G::Point {
        G::table_mul(&self.h4, s)
    }
}

/// Client state kept during issuance.
#[derive(ZeroizeOnDrop, Debug, Clone)]
pub struct PreIssuance<G: Ciphersuite> {
    /// The blinding factor.
    r: G::Scalar,
    /// The token's nullifier.
    k: G::Scalar,
}

/// A request for a credit token, sent by the client to the issuer.
#[derive(ZeroizeOnDrop, Debug, Clone)]
pub struct IssuanceRequest<G: Ciphersuite> {
    /// `K = H2*k + H3*r`, a perfectly hiding commitment.
    big_k: G::Point,
    /// The proof's challenge.
    gamma: G::Scalar,
    /// The proof's response for `k`.
    k_bar: G::Scalar,
    /// The proof's response for `r`.
    r_bar: G::Scalar,
}

/// A credit token: the client's anonymous credits.
#[derive(ZeroizeOnDrop, Debug, Clone)]
pub struct CreditToken<G: Ciphersuite> {
    /// The BBS+ signature point.
    a: G::Point,
    /// The BBS+ signature scalar.
    e: G::Scalar,
    /// The nullifier.
    k: G::Scalar,
    /// The blinding factor.
    r: G::Scalar,
    /// The balance.
    c: G::Scalar,
    /// The request context. It is revealed in every spend and persists across
    /// refunds: a per-client value makes the whole chain linkable.
    ctx: G::Scalar,
}

impl<G: Ciphersuite> PreIssuance<G> {
    /// Fresh issuance state. The nullifier `k` is random: a collision with a
    /// spent one makes the token unspendable.
    pub fn random(mut rng: impl CryptoRng) -> Self {
        PreIssuance {
            r: G::random_scalar(&mut rng),
            k: G::random_scalar(&mut rng),
        }
    }

    /// The issuance request: a commitment to `k` and `r` and a proof of
    /// knowledge of its opening.
    pub fn request(&self, params: &Params<G>, mut rng: impl CryptoRng) -> IssuanceRequest<G> {
        let big_k = params.h2(&self.k) + params.h3(&self.r);

        let k_prime = G::random_scalar(&mut rng);
        let r_prime = G::random_scalar(&mut rng);
        let k1 = params.h2(&k_prime) + params.h3(&r_prime);

        let gamma = Transcript::with(params, b"request", |transcript| {
            transcript.add_elements(&[big_k, k1]);
        });

        let k_bar = k_prime + self.k * gamma;
        let r_bar = r_prime + self.r * gamma;

        IssuanceRequest {
            big_k,
            gamma,
            k_bar,
            r_bar,
        }
    }

    /// The credit token the issuer's `response` signs, once its proof
    /// verifies.
    ///
    /// # Errors
    ///
    /// [`ErrorCode::InvalidProof`] if the response does not verify,
    /// [`ErrorCode::InvalidAmount`] if its amount does not fit `L` bits.
    pub fn to_credit_token<const L: usize>(
        &self,
        params: &Params<G>,
        public: &PublicKey<G>,
        request: &IssuanceRequest<G>,
        response: &IssuanceResponse<G>,
    ) -> Result<CreditToken<G>, ErrorCode> {
        const { assert!(L > 0 && L <= 128, "L must be in 1..=128") };

        // Spec Section 5.2: a received point must not be the identity.
        if bool::from(response.a.is_identity()) {
            return Err(ErrorCode::InvalidProof);
        }
        if !scalar_fits_in_bits::<G, L>(&response.c) {
            return Err(ErrorCode::InvalidAmount);
        }

        let x_a = G::Point::generator()
            + params.h1(&response.c)
            + params.h4(&response.ctx)
            + request.big_k;
        let x_g = G::mul_generator(&response.e) + public.w;

        // Every scalar here is from the issuer's response (public).
        let y_a = G::vartime_multiscalar_mul(&[response.z, -response.gamma], &[response.a, x_a]);
        let y_g = G::vartime_double_mul_generator(&-response.gamma, &x_g, &response.z);

        let gamma = Transcript::with(params, b"respond", |transcript| {
            transcript.add_scalars(&[response.c, response.ctx, response.e]);
            transcript.add_elements(&[response.a, x_a, x_g, y_a, y_g]);
        });
        if gamma != response.gamma {
            return Err(ErrorCode::InvalidProof);
        }

        Ok(CreditToken {
            a: response.a,
            e: response.e,
            r: self.r,
            k: self.k,
            c: response.c,
            ctx: response.ctx,
        })
    }
}

/// The issuer's response to an issuance request.
#[derive(ZeroizeOnDrop, Debug, Clone)]
pub struct IssuanceResponse<G: Ciphersuite> {
    /// The BBS+ signature point.
    a: G::Point,
    /// The BBS+ signature scalar.
    e: G::Scalar,
    /// The proof's challenge.
    gamma: G::Scalar,
    /// The proof's response.
    z: G::Scalar,
    /// The issued amount.
    c: G::Scalar,
    /// The request context.
    ctx: G::Scalar,
}

impl<G: Ciphersuite> IssuanceRequest<G> {
    /// Whether an issuer would sign this request for `c` credits: every check
    /// [`PrivateKey::issue`] makes, in its order and with its errors, and
    /// nothing it does after them. `issue` signs exactly when this returns
    /// `Ok`, under any issuer key: neither the amount nor the request's proof
    /// depends on one.
    ///
    /// # Errors
    ///
    /// [`ErrorCode::InvalidAmount`] if `c` is zero or does not fit `L` bits,
    /// else [`ErrorCode::InvalidProof`] if the request does not verify under
    /// `params`.
    pub fn verify<const L: usize>(
        &self,
        params: &Params<G>,
        c: G::Scalar,
    ) -> Result<(), ErrorCode> {
        const { assert!(L > 0 && L <= 128, "L must be in 1..=128") };

        if bool::from(c.is_zero()) || !scalar_fits_in_bits::<G, L>(&c) {
            return Err(ErrorCode::InvalidAmount);
        }
        if bool::from(self.big_k.is_identity()) {
            return Err(ErrorCode::InvalidProof);
        }

        let k1 = params.h2(&self.k_bar) + params.h3(&self.r_bar) - G::mul(&self.big_k, &self.gamma);
        let gamma = Transcript::with(params, b"request", |transcript| {
            transcript.add_elements(&[self.big_k, k1]);
        });
        if gamma != self.gamma {
            return Err(ErrorCode::InvalidProof);
        }
        Ok(())
    }
}

impl<G: Ciphersuite> PrivateKey<G> {
    /// Signs `c` credits under context `ctx` on the client's commitment, once
    /// [`IssuanceRequest::verify`] accepts the request for `c`.
    ///
    /// `ctx` is revealed in every spend and persists across refunds: give
    /// every client of one context the same value.
    ///
    /// # Errors
    ///
    /// [`IssuanceRequest::verify`]'s: [`ErrorCode::InvalidAmount`] if `c` is
    /// zero or does not fit `L` bits, [`ErrorCode::InvalidProof`] if the
    /// request does not verify.
    pub fn issue<const L: usize>(
        &self,
        params: &Params<G>,
        request: &IssuanceRequest<G>,
        c: G::Scalar,
        ctx: G::Scalar,
        mut rng: impl CryptoRng,
    ) -> Result<IssuanceResponse<G>, ErrorCode> {
        request.verify::<L>(params, c)?;

        // e + x == 0 has negligible probability; inversion of zero yields
        // zero and an unverifiable response, never a panic.
        let e = G::random_scalar(&mut rng);
        let x_a = G::Point::generator() + params.h1(&c) + params.h4(&ctx) + request.big_k;
        let a = G::mul(&x_a, &invert(&(e + self.x)));
        let x_g = G::mul_generator(&e) + self.public.w;

        let alpha = G::random_scalar(&mut rng);
        let y_a = G::mul(&a, &alpha);
        let y_g = G::mul_generator(&alpha);

        let gamma = Transcript::with(params, b"respond", |transcript| {
            transcript.add_scalars(&[c, ctx, e]);
            transcript.add_elements(&[a, x_a, x_g, y_a, y_g]);
        });
        let z = gamma * (self.x + e) + alpha;

        Ok(IssuanceResponse {
            a,
            e,
            gamma,
            z,
            c,
            ctx,
        })
    }
}

/// A zero-knowledge proof that the client holds a valid token with at least
/// the spent amount, revealing its nullifier.
#[derive(ZeroizeOnDrop, Debug, Clone)]
pub struct SpendProof<G: Ciphersuite, const L: usize> {
    /// The nullifier.
    k: G::Scalar,
    /// The request context.
    ctx: G::Scalar,
    /// The amount spent.
    s: G::Scalar,
    /// The re-randomized signature point.
    a_prime: G::Point,
    /// The re-randomized message commitment.
    b_bar: G::Point,
    /// Commitments to the bits of the remaining balance.
    com: [G::Point; L],
    /// The proof's challenge.
    gamma: G::Scalar,
    /// Response for `e`.
    e_bar: G::Scalar,
    /// Response for `r2`.
    r2_bar: G::Scalar,
    /// Response for `r3`.
    r3_bar: G::Scalar,
    /// Response for the balance.
    c_bar: G::Scalar,
    /// Response for the blinding factor.
    r_bar: G::Scalar,
    /// Range proof response (bit 0, value 0).
    w00: G::Scalar,
    /// Range proof response (bit 0, value 1).
    w01: G::Scalar,
    /// Range proof challenges, one per bit.
    gamma0: [G::Scalar; L],
    /// Range proof responses, two per bit.
    z: [[G::Scalar; 2]; L],
    /// Response for the successor's nullifier.
    k_bar: G::Scalar,
    /// Response for the bit commitments' blinding sum.
    s_bar: G::Scalar,
}

impl<G: Ciphersuite, const L: usize> SpendProof<G, L> {
    const _ASSERT: () = assert!(L > 0 && L <= 128, "L must be in 1..=128");

    /// The nullifier: the issuer records it and refuses a proof whose
    /// nullifier it has seen.
    #[allow(clippy::let_unit_value)]
    pub fn nullifier(&self) -> G::Scalar {
        let _ = Self::_ASSERT;
        self.k
    }

    /// The request context.
    pub fn context(&self) -> G::Scalar {
        self.ctx
    }

    /// The amount spent.
    pub fn charge(&self) -> G::Scalar {
        self.s
    }
}

impl<G: Ciphersuite> PrivateKey<G> {
    /// Verifies a spend proof and signs its successor, returning `t` of the
    /// `s` credits spent (`0 <= t <= s`): the successor holds `c - s + t`.
    ///
    /// This is only the verification and signing half of the spec's
    /// `VerifyAndRefund`. The caller MUST also refuse a nullifier it has
    /// recorded, record the nullifier atomically before returning the refund,
    /// and keep the refund retrievable if the client's connection drops.
    ///
    /// # Errors
    ///
    /// [`ErrorCode::InvalidProof`] if the proof does not verify,
    /// [`ErrorCode::InvalidAmount`] if `t > s` or either does not fit `L`
    /// bits.
    pub fn refund<const L: usize>(
        &self,
        params: &Params<G>,
        spend_proof: &SpendProof<G, L>,
        t: G::Scalar,
        mut rng: impl CryptoRng,
    ) -> Result<Refund<G>, ErrorCode> {
        const { assert!(L > 0 && L <= 128, "L must be in 1..=128") };

        // Spec Section 3.5.2, step 3.
        if bool::from(spend_proof.a_prime.is_identity()) {
            return Err(ErrorCode::InvalidProof);
        }

        // Constant time: the scalar is the private key.
        let a_bar = G::mul(&spend_proof.a_prime, &self.x);

        // Spec Section 3.5.2, steps 6–10. Every scalar below is public (from
        // the proof or the parameters), so variable-time multiplication is
        // safe.
        let h1_point = G::table_point(&params.h1);
        let h2_point = G::table_point(&params.h2);
        let h3_point = G::table_point(&params.h3);
        let h4_point = G::table_point(&params.h4);
        let big_h1 =
            G::vartime_multiscalar_mul(&[spend_proof.k, spend_proof.ctx], &[h2_point, h4_point])
                + G::Point::generator();
        // Step 9: A1 = A'*e_bar + B_bar*r2_bar - A_bar*gamma
        let a1 = G::vartime_multiscalar_mul(
            &[spend_proof.e_bar, spend_proof.r2_bar, -spend_proof.gamma],
            &[spend_proof.a_prime, spend_proof.b_bar, a_bar],
        );
        // Step 10: A2 = B_bar*r3_bar + H1*c_bar + H3*r_bar - H1'*gamma
        let a2 = G::vartime_multiscalar_mul(
            &[
                spend_proof.r3_bar,
                -spend_proof.gamma,
                spend_proof.c_bar,
                spend_proof.r_bar,
            ],
            &[spend_proof.b_bar, big_h1, h1_point, h3_point],
        );

        // Steps 15–27: C'[j][0] and C'[j][1] of the range proof, with
        // C[j][0] = Com[j] and C[j][1] = Com[j] - H1.
        let com0 = spend_proof.com[0];
        let gamma01_0 = spend_proof.gamma - spend_proof.gamma0[0];
        let mut big_c_prime = [[G::Point::identity(); 2]; L];
        // Step 19: C'[0][0] = H2*w00 + H3*z[0][0] - C[0][0]*gamma0[0]
        big_c_prime[0][0] = G::vartime_multiscalar_mul(
            &[spend_proof.w00, spend_proof.z[0][0], -spend_proof.gamma0[0]],
            &[h2_point, h3_point, com0],
        );
        // Step 20: C'[0][1] = H2*w01 + H3*z[0][1] - C[0][1]*gamma1[0]
        big_c_prime[0][1] = G::vartime_multiscalar_mul(
            &[spend_proof.w01, spend_proof.z[0][1], -gamma01_0],
            &[h2_point, h3_point, com0 - h1_point],
        );
        // Steps 22–27, bits 1..L-1.
        #[allow(clippy::needless_range_loop)] // indexes big_c_prime, com, gamma0, z together
        for j in 1..L {
            let com_j = spend_proof.com[j];
            let gamma01_j = spend_proof.gamma - spend_proof.gamma0[j];
            // Step 26: C'[j][0] = H3*z[j][0] - C[j][0]*gamma0[j]
            big_c_prime[j][0] = G::vartime_multiscalar_mul(
                &[spend_proof.z[j][0], -spend_proof.gamma0[j]],
                &[h3_point, com_j],
            );
            // Step 27: C'[j][1] = H3*z[j][1] - C[j][1]*gamma1[j]
            big_c_prime[j][1] = G::vartime_multiscalar_mul(
                &[spend_proof.z[j][1], -gamma01_j],
                &[h3_point, com_j - h1_point],
            );
        }

        let k_prime = pow2_weighted_sum::<G>(&spend_proof.com);
        let com_ = G::vartime_multiscalar_mul(&[spend_proof.s], &[h1_point]) + k_prime;
        let big_c = G::vartime_multiscalar_mul(
            &[
                -spend_proof.c_bar,
                spend_proof.k_bar,
                spend_proof.s_bar,
                -spend_proof.gamma,
            ],
            &[h1_point, h2_point, h3_point, com_],
        );

        let gamma = Transcript::with(params, b"spend", |transcript| {
            spend_transcript::<G, L>(
                transcript,
                &spend_proof.k,
                &spend_proof.ctx,
                [spend_proof.a_prime, spend_proof.b_bar, a1, a2],
                &spend_proof.com,
                &big_c_prime,
                big_c,
            );
        });
        if gamma != spend_proof.gamma {
            return Err(ErrorCode::InvalidProof);
        }

        if !scalar_fits_in_bits::<G, L>(&t) || !scalar_fits_in_bits::<G, L>(&spend_proof.s) {
            return Err(ErrorCode::InvalidAmount);
        }
        let t_val = scalar_to_u128::<G>(&t).ok_or(ErrorCode::InvalidAmount)?;
        let s_val = scalar_to_u128::<G>(&spend_proof.s).ok_or(ErrorCode::InvalidAmount)?;
        if t_val > s_val {
            return Err(ErrorCode::InvalidAmount);
        }

        // As in `issue`: e + x == 0 has negligible probability.
        let e = G::random_scalar(&mut rng);
        let x_a = G::Point::generator() + k_prime + params.h1(&t) + params.h4(&spend_proof.ctx);
        let a = G::mul(&x_a, &invert(&(e + self.x)));
        let x_g = G::mul_generator(&e) + self.public.w;
        let alpha = G::random_scalar(&mut rng);
        let y_a = G::mul(&a, &alpha);
        let y_g = G::mul_generator(&alpha);

        let refund_gamma = Transcript::with(params, b"refund", |transcript| {
            transcript.add_scalars(&[e, t, spend_proof.ctx]);
            transcript.add_elements(&[a, x_a, x_g, y_a, y_g]);
        });
        let z = refund_gamma * (self.x + e) + alpha;

        Ok(Refund {
            a,
            e,
            gamma: refund_gamma,
            z,
            t,
        })
    }
}

/// The spend transcript's inputs after its label, in the spec's order.
fn spend_transcript<G: Ciphersuite, const L: usize>(
    transcript: &mut Transcript<G>,
    k: &G::Scalar,
    ctx: &G::Scalar,
    head: [G::Point; 4],
    com: &[G::Point; L],
    big_c_prime: &[[G::Point; 2]; L],
    big_c: G::Point,
) {
    transcript.add_scalars(&[*k, *ctx]);
    let mut points = Vec::with_capacity(4 + 3 * L + 1);
    points.extend_from_slice(&head);
    points.extend_from_slice(com);
    points.extend(big_c_prime.iter().flatten());
    points.push(big_c);
    transcript.add_elements(&points);
}

/// Client state kept between a spend and its refund.
#[derive(ZeroizeOnDrop, Debug, Clone)]
pub struct PreRefund<G: Ciphersuite> {
    /// The successor's blinding factor.
    r: G::Scalar,
    /// The successor's nullifier.
    k: G::Scalar,
    /// The balance remaining after the spend.
    m: G::Scalar,
    /// The request context, carried over.
    ctx: G::Scalar,
}

/// `points[0] + 2*points[1] + ... + 2^(n-1)*points[n-1]` by Horner's
/// method: the spec's `Sum(Com[j] * 2^j for j in [L])`.
fn pow2_weighted_sum<G: Ciphersuite>(points: &[G::Point]) -> G::Point {
    let n = points.len();
    debug_assert!(n > 0);
    let mut result = points[n - 1];
    for j in (0..n - 1).rev() {
        result = result.double() + points[j];
    }
    result
}

/// `scalars[0] + 2*scalars[1] + ... + 2^(n-1)*scalars[n-1]` by Horner's
/// method: the spec's `Sum(s[j] * 2^j for j in [L])`.
fn pow2_weighted_scalar_sum<G: Ciphersuite>(scalars: &[G::Scalar]) -> G::Scalar {
    let n = scalars.len();
    debug_assert!(n > 0);
    let mut result = scalars[n - 1];
    for j in (0..n - 1).rev() {
        result = result + result + scalars[j];
    }
    result
}

/// `1 / s`, or zero for zero, in constant time.
fn invert<S: Field>(s: &S) -> S {
    s.invert().unwrap_or(S::ZERO)
}

/// Whether every bit of `s` at position `L` or above is zero: the spec's
/// `value >= 2^L` guard, computed without branching on the value.
fn scalar_fits_in_bits<G: Ciphersuite, const L: usize>(s: &G::Scalar) -> bool {
    let bytes = Zeroizing::new(G::scalar_le_bytes(s));
    let bytes = bytes.as_ref();
    let full_byte = L / 8;
    let rem_bits = L % 8;
    let mut any_high = 0u8;
    if rem_bits != 0 {
        any_high |= bytes[full_byte] >> rem_bits;
    }
    let start = full_byte + usize::from(rem_bits != 0);
    for &b in &bytes[start..] {
        any_high |= b;
    }
    bool::from(any_high.ct_eq(&0))
}

/// The low `L` bits of `s` as `Choice`s (spec Section 3.7, BitDecompose), so
/// the prover selects on them in constant time.
fn bits_of<G: Ciphersuite, const L: usize>(s: G::Scalar) -> [Choice; L] {
    let bytes = Zeroizing::new(G::scalar_le_bytes(&s));
    let bytes = bytes.as_ref();
    let mut result = [Choice::from(0u8); L];
    result.iter_mut().enumerate().for_each(|(i, bit)| {
        *bit = Choice::from((bytes[i / 8] >> (i % 8)) & 1);
    });
    result
}

impl<G: Ciphersuite> CreditToken<G> {
    /// The token's nullifier.
    pub fn nullifier(&self) -> G::Scalar {
        self.k
    }

    /// The token's balance.
    pub fn credits(&self) -> G::Scalar {
        self.c
    }

    /// A proof that this token holds at least `s` credits (zero re-anonymizes
    /// it), and the state to keep for its refund.
    ///
    /// # Errors
    ///
    /// [`ErrorCode::InvalidAmount`] if `s` does not fit `L` bits or exceeds
    /// the balance.
    pub fn prove_spend<const L: usize>(
        &self,
        params: &Params<G>,
        s: G::Scalar,
        mut rng: impl CryptoRng,
    ) -> Result<(SpendProof<G, L>, PreRefund<G>), ErrorCode> {
        const { assert!(L > 0 && L <= 128, "L must be in 1..=128") };

        if !scalar_fits_in_bits::<G, L>(&s) || !scalar_fits_in_bits::<G, L>(&self.c) {
            return Err(ErrorCode::InvalidAmount);
        }
        // s <= c iff c - s fits in L bits: otherwise it wraps modulo the
        // group order to a value of about its full width.
        if !scalar_fits_in_bits::<G, L>(&(self.c - s)) {
            return Err(ErrorCode::InvalidAmount);
        }

        let r1 = G::random_scalar(&mut rng);
        let r2 = G::random_scalar(&mut rng);
        let c_prime = G::random_scalar(&mut rng);
        let r_prime = G::random_scalar(&mut rng);
        let e_prime = G::random_scalar(&mut rng);
        let r2_prime = G::random_scalar(&mut rng);
        let r3_prime = G::random_scalar(&mut rng);

        let b = G::Point::generator()
            + params.h1(&self.c)
            + params.h2(&self.k)
            + params.h3(&self.r)
            + params.h4(&self.ctx);
        let a_prime = G::mul(&self.a, &(r1 * r2));
        let b_bar = G::mul(&b, &r1);
        // r1 is fresh and random: zero has negligible probability.
        let r3 = invert(&r1);
        let a1 = G::mul(&a_prime, &e_prime) + G::mul(&b_bar, &r2_prime);
        let a2 = G::mul(&b_bar, &r3_prime) + params.h1(&c_prime) + params.h3(&r_prime);

        let i = bits_of::<G, L>(self.c - s);

        let k_star = G::random_scalar(&mut rng);
        let mut s_i = [G::Scalar::ZERO; L];
        for s_val in s_i.iter_mut() {
            *s_val = G::random_scalar(&mut rng);
        }
        // Spec steps 26–32: Com[j] = H1*i[j] (+ H2*k* for j = 0) + H3*s[j],
        // with H1*i[j] chosen between the identity and H1 in constant time.
        let identity = G::Point::identity();
        let h1_point = G::table_point(&params.h1);
        let mut com = [identity; L];
        com[0] = G::Point::conditional_select(&identity, &h1_point, i[0])
            + params.h2(&k_star)
            + params.h3(&s_i[0]);
        for j in 1..L {
            com[j] = G::Point::conditional_select(&identity, &h1_point, i[j]) + params.h3(&s_i[j]);
        }
        let mut big_c_prime = [[identity; 2]; L];

        let k0_prime = G::random_scalar(&mut rng);
        let mut s_i_prime = [G::Scalar::ZERO; L];
        for s_prime in s_i_prime.iter_mut() {
            *s_prime = G::random_scalar(&mut rng);
        }
        let mut gamma_i = [G::Scalar::ZERO; L];
        for gamma in gamma_i.iter_mut() {
            *gamma = G::random_scalar(&mut rng);
        }
        let w0 = G::random_scalar(&mut rng);
        let mut z = [G::Scalar::ZERO; L];
        for z_val in z.iter_mut() {
            *z_val = G::random_scalar(&mut rng);
        }

        // Spec steps 38–52: C'[0][0] and C'[0][1], the real branch and the
        // simulated one selected on i[0] in constant time. For the simulated
        // branch,
        //   diff0 = H2*w0 + H3*z[0] - Com[0]*γ₀
        //         = H2*(w0 - k*γ₀) + H3*(z[0] - s[0]*γ₀) - H1*(i[0]*γ₀)
        let h2_k0_h3_s0 = params.h2(&k0_prime) + params.h3(&s_i_prime[0]);
        let h1_gamma0 = params.h1(&gamma_i[0]);
        let h1_i0_gamma = G::Point::conditional_select(&identity, &h1_gamma0, i[0]);
        let h2_diff0 = params.h2(&(w0 - k_star * gamma_i[0]));
        let h3_diff0 = params.h3(&(z[0] - s_i[0] * gamma_i[0]));
        let diff0 = h2_diff0 + h3_diff0 - h1_i0_gamma;
        big_c_prime[0][0] = G::Point::conditional_select(&diff0, &h2_k0_h3_s0, !i[0]);
        big_c_prime[0][1] = G::Point::conditional_select(&h2_k0_h3_s0, &(diff0 + h1_gamma0), !i[0]);

        // Spec steps 53–66: the same for bits 1..L-1, where
        //   diff = H3*(z[j] - s[j]*γ_j) - H1*(i[j]*γ_j).
        for j in 1..L {
            let h3_s_j = params.h3(&s_i_prime[j]);
            let h1_gamma = params.h1(&gamma_i[j]);
            let h3_diff = params.h3(&(z[j] - s_i[j] * gamma_i[j]));
            let h1_i_gamma = G::Point::conditional_select(&identity, &h1_gamma, i[j]);
            let diff = h3_diff - h1_i_gamma;
            big_c_prime[j][0] = G::Point::conditional_select(&diff, &h3_s_j, !i[j]);
            big_c_prime[j][1] = G::Point::conditional_select(&h3_s_j, &(diff + h1_gamma), !i[j]);
        }
        let r_star = pow2_weighted_scalar_sum::<G>(&s_i);
        let k_prime = G::random_scalar(&mut rng);
        let s_prime = G::random_scalar(&mut rng);
        let c_ = params.h1(&-c_prime) + params.h2(&k_prime) + params.h3(&s_prime);

        let gamma = Transcript::with(params, b"spend", |transcript| {
            spend_transcript::<G, L>(
                transcript,
                &self.k,
                &self.ctx,
                [a_prime, b_bar, a1, a2],
                &com,
                &big_c_prime,
                c_,
            );
        });

        let e_bar = -gamma * self.e + e_prime;
        let r2_bar = gamma * r2 + r2_prime;
        let r3_bar = gamma * r3 + r3_prime;
        let c_bar = -gamma * self.c + c_prime;
        let r_bar = -gamma * self.r + r_prime;
        let mut gamma00 = [G::Scalar::ZERO; L];
        gamma00[0] = G::Scalar::conditional_select(&gamma_i[0], &(gamma - gamma_i[0]), !i[0]);
        let w00 = G::Scalar::conditional_select(&w0, &(gamma00[0] * k_star + k0_prime), !i[0]);
        let w01 =
            G::Scalar::conditional_select(&((gamma - gamma00[0]) * k_star + k0_prime), &w0, !i[0]);
        let mut z00 = [[G::Scalar::ZERO; 2]; L];
        z00[0][0] =
            G::Scalar::conditional_select(&z[0], &(gamma00[0] * s_i[0] + s_i_prime[0]), !i[0]);
        z00[0][1] = G::Scalar::conditional_select(
            &((gamma - gamma00[0]) * s_i[0] + s_i_prime[0]),
            &z[0],
            !i[0],
        );
        for j in 1..L {
            gamma00[j] = G::Scalar::conditional_select(&gamma_i[j], &(gamma - gamma_i[j]), !i[j]);
            z00[j][0] =
                G::Scalar::conditional_select(&z[j], &(gamma00[j] * s_i[j] + s_i_prime[j]), !i[j]);
            z00[j][1] = G::Scalar::conditional_select(
                &((gamma - gamma00[j]) * s_i[j] + s_i_prime[j]),
                &z[j],
                !i[j],
            );
        }
        let k_bar = gamma * k_star + k_prime;
        let s_bar = gamma * r_star + s_prime;

        let prerefund = PreRefund {
            k: k_star,
            r: r_star,
            m: self.c - s,
            ctx: self.ctx,
        };

        Ok((
            SpendProof {
                k: self.k,
                ctx: self.ctx,
                s,
                a_prime,
                b_bar,
                com,
                gamma,
                e_bar,
                r2_bar,
                r3_bar,
                c_bar,
                r_bar,
                w00,
                w01,
                gamma0: gamma00,
                z: z00,
                k_bar,
                s_bar,
            },
            prerefund,
        ))
    }
}

/// The issuer's answer to a spend: a signature on the successor token.
#[derive(ZeroizeOnDrop, Debug, Clone)]
pub struct Refund<G: Ciphersuite> {
    /// The successor's BBS+ signature point.
    a: G::Point,
    /// The successor's BBS+ signature scalar.
    e: G::Scalar,
    /// The proof's challenge.
    gamma: G::Scalar,
    /// The proof's response.
    z: G::Scalar,
    /// Credits returned (`0 <= t <= s`).
    t: G::Scalar,
}

impl<G: Ciphersuite> Refund<G> {
    /// The credits the issuer returned of the `s` spent: the successor holds
    /// `c - s + t`.
    pub fn partial_return(&self) -> G::Scalar {
        self.t
    }
}

impl<G: Ciphersuite> PreRefund<G> {
    /// The successor token `refund` signs, once its proof verifies.
    ///
    /// # Errors
    ///
    /// [`ErrorCode::InvalidProof`] if the refund does not verify,
    /// [`ErrorCode::InvalidAmount`] if `t` or the new balance does not fit
    /// `L` bits.
    pub fn to_credit_token<const L: usize>(
        &self,
        params: &Params<G>,
        spend_proof: &SpendProof<G, L>,
        refund: &Refund<G>,
        public_key: &PublicKey<G>,
    ) -> Result<CreditToken<G>, ErrorCode> {
        const { assert!(L > 0 && L <= 128, "L must be in 1..=128") };

        if bool::from(refund.a.is_identity()) {
            return Err(ErrorCode::InvalidProof);
        }

        // Every scalar here is public: constants, the issuer's, or `ctx`,
        // which every spend reveals.
        let x_a = G::Point::generator()
            + pow2_weighted_sum::<G>(&spend_proof.com)
            + G::vartime_multiscalar_mul(
                &[refund.t, self.ctx],
                &[G::table_point(&params.h1), G::table_point(&params.h4)],
            );
        let x_g = G::mul_generator(&refund.e) + public_key.w;
        let y_a = G::vartime_multiscalar_mul(&[refund.z, -refund.gamma], &[refund.a, x_a]);
        let y_g = G::vartime_double_mul_generator(&-refund.gamma, &x_g, &refund.z);

        let gamma = Transcript::with(params, b"refund", |transcript| {
            transcript.add_scalars(&[refund.e, refund.t, self.ctx]);
            transcript.add_elements(&[refund.a, x_a, x_g, y_a, y_g]);
        });
        if gamma != refund.gamma {
            return Err(ErrorCode::InvalidProof);
        }

        if !scalar_fits_in_bits::<G, L>(&refund.t) {
            return Err(ErrorCode::InvalidAmount);
        }
        let new_balance = self.m + refund.t;
        if !scalar_fits_in_bits::<G, L>(&new_balance) {
            return Err(ErrorCode::InvalidAmount);
        }

        Ok(CreditToken {
            a: refund.a,
            e: refund.e,
            k: self.k,
            r: self.r,
            c: new_balance,
            ctx: self.ctx,
        })
    }
}

/// A credit amount from its scalar (spec Section 3.8, `ScalarToCredit`).
///
/// # Errors
///
/// [`ErrorCode::InvalidAmount`] if the scalar is not below `2^L`.
pub fn scalar_to_credit<G: Ciphersuite, const L: usize>(
    scalar: &G::Scalar,
) -> Result<u128, ErrorCode> {
    const { assert!(L > 0 && L <= 128, "L must be in 1..=128") };
    if !scalar_fits_in_bits::<G, L>(scalar) {
        return Err(ErrorCode::InvalidAmount);
    }
    scalar_to_u128::<G>(scalar).ok_or(ErrorCode::InvalidAmount)
}

/// The scalar of a credit amount (spec Section 3.8, `CreditToScalar`). Zero
/// is a valid spend; `issue` separately refuses to issue it.
///
/// # Errors
///
/// [`ErrorCode::InvalidAmount`] if `amount >= 2^L`.
pub fn credit_to_scalar<G: Ciphersuite, const L: usize>(
    amount: u128,
) -> Result<G::Scalar, ErrorCode> {
    const { assert!(L > 0 && L <= 128, "L must be in 1..=128") };
    if L < 128 && amount >= (1u128 << L) {
        return Err(ErrorCode::InvalidAmount);
    }
    Ok(G::Scalar::from_u128(amount))
}

/// Error codes of the protocol (spec Section 5.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum ErrorCode {
    /// Proof verification failed
    InvalidProof = 1,
    /// Double-spend attempt detected
    NullifierReuse = 2,
    /// Request format is invalid
    MalformedRequest = 3,
    /// Credit amount exceeds maximum (2^L - 1)
    InvalidAmount = 4,
}

impl ErrorCode {
    /// The code `value` names, if any.
    pub fn from_u32(value: u32) -> Option<Self> {
        match value {
            1 => Some(ErrorCode::InvalidProof),
            2 => Some(ErrorCode::NullifierReuse),
            3 => Some(ErrorCode::MalformedRequest),
            4 => Some(ErrorCode::InvalidAmount),
            _ => None,
        }
    }
}

impl std::fmt::Display for ErrorCode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ErrorCode::InvalidProof => write!(f, "proof verification failed"),
            ErrorCode::NullifierReuse => write!(f, "double-spend attempt detected"),
            ErrorCode::MalformedRequest => write!(f, "request format is invalid"),
            ErrorCode::InvalidAmount => write!(f, "credit amount exceeds maximum"),
        }
    }
}

impl std::error::Error for ErrorCode {}

/// An error message (spec Section 4.2).
///
/// ```text
/// ErrorMsg = {
///     1: uint,   ; error_code
///     2: tstr    ; error_message (for debugging only)
/// }
/// ```
#[derive(Debug, Clone)]
pub struct ErrorMsg {
    /// The error code.
    pub error_code: ErrorCode,
    /// A human-readable message, for debugging.
    pub error_message: String,
}

impl std::fmt::Display for ErrorMsg {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.error_code, self.error_message)
    }
}

impl std::error::Error for ErrorMsg {}

#[cfg(test)]
mod tests;
