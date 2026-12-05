//! The attestant's ML-DSA-87 signing key on disk, and signing with it.
//!
//! cosign cannot sign ML-DSA, so this tool holds the key itself. The key
//! file (`release-tool ml-dsa keygen`) is JSON. It carries the public key in
//! the clear, so it can be pinned and matched without the passphrase, and
//! the 32-byte FIPS 204 key-generation seed sealed under a passphrase:
//!
//! - **KDF:** Argon2id (v1.3) over the passphrase and a random 32-byte salt,
//!   to a 256-bit key. The cost parameters are recorded in the file.
//! - **AEAD:** XChaCha20-Poly1305 under a random 24-byte nonce. The
//!   associated data binds the format, the public key, the KDF parameters
//!   and the salt, so changing any of them makes the seed unrecoverable
//!   rather than silently weaker.
//!
//! Unsealing re-derives the key pair from the seed and requires its public
//! key to equal the recorded one. Signatures are hedged (randomized) pure
//! ML-DSA-87 under the context the caller names.

use anyhow::{Context, Result, bail, ensure};
use base64::Engine;
use chacha20poly1305::aead::{Aead, KeyInit, Payload};
use chacha20poly1305::{XChaCha20Poly1305, XNonce};
use ml_dsa::MlDsa87;
use serde::{Deserialize, Serialize};
use zeroize::Zeroizing;

pub const FORMAT: &str = "eidola-ml-dsa-87-key/1";
const KDF: &str = "argon2id";
const KDF_VERSION: u32 = 0x13;
const CIPHER: &str = "xchacha20poly1305";

/// Argon2id cost. [`KdfCost::DEFAULT`] is what `keygen` writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KdfCost {
    pub memory_kib: u32,
    pub iterations: u32,
    pub parallelism: u32,
}

impl KdfCost {
    /// 1 GiB, three passes, four lanes: a few seconds per unseal on a
    /// laptop, paid once per signing session.
    pub const DEFAULT: Self = Self {
        memory_kib: 1 << 20,
        iterations: 3,
        parallelism: 4,
    };
    /// Most memory an unseal will spend, whatever a file asks for.
    const MAX_MEMORY_KIB: u32 = 4 << 20;
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct KeyFile {
    format: String,
    /// Standard-base64 SubjectPublicKeyInfo DER: the value pinned as
    /// `ml_dsa_87_spki`.
    public_key: String,
    kdf: Kdf,
    cipher: Cipher,
    sealed_seed: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Kdf {
    algorithm: String,
    version: u32,
    memory_kib: u32,
    iterations: u32,
    parallelism: u32,
    salt: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Cipher {
    algorithm: String,
    nonce: String,
}

/// An unsealed attestant ML-DSA-87 key.
pub struct MlDsaSigner {
    key: ml_dsa::SigningKey<MlDsa87>,
}

impl MlDsaSigner {
    /// SubjectPublicKeyInfo DER of the public key.
    pub fn spki_der(&self) -> Vec<u8> {
        spki_der(&self.key)
    }

    /// A hedged pure ML-DSA-87 signature over `message` under `context`.
    pub fn sign(&self, message: &[u8], context: &[u8]) -> Result<Vec<u8>> {
        let signature = self
            .key
            .expanded_key()
            .sign_randomized(message, context, &mut ml_dsa::common::getrandom::SysRng)
            .map_err(|_| anyhow::anyhow!("ML-DSA-87 signing failed"))?;
        Ok(signature.encode().to_vec())
    }
}

/// Generate a fresh key and seal it under `passphrase`. Returns the key
/// file's contents.
pub fn generate(passphrase: &str, cost: KdfCost) -> Result<String> {
    let mut seed = Zeroizing::new([0u8; 32]);
    let mut salt = [0u8; 32];
    let mut nonce = [0u8; 24];
    for buf in [&mut seed[..], &mut salt[..], &mut nonce[..]] {
        ml_dsa::common::getrandom::fill(buf)
            .map_err(|e| anyhow::anyhow!("reading the system RNG: {e}"))?;
    }
    seal(&seed, passphrase, cost, &salt, &nonce)
}

/// Seal a seed under `passphrase` with the given salt and nonce. Callers
/// other than [`generate`] are tests pinning the format.
fn seal(
    seed: &[u8; 32],
    passphrase: &str,
    cost: KdfCost,
    salt: &[u8; 32],
    nonce: &[u8; 24],
) -> Result<String> {
    let b64 = base64::engine::general_purpose::STANDARD;
    let key = ml_dsa::SigningKey::<MlDsa87>::from_seed(&(*seed).into());
    let spki = spki_der(&key);
    let kek = derive_key(passphrase, cost, salt)?;
    let aad = associated_data(&spki, cost, salt);
    let sealed = XChaCha20Poly1305::new((&*kek).into())
        .encrypt(
            &XNonce::from(*nonce),
            Payload {
                msg: seed,
                aad: &aad,
            },
        )
        .map_err(|_| anyhow::anyhow!("sealing the seed"))?;
    let file = KeyFile {
        format: FORMAT.into(),
        public_key: b64.encode(&spki),
        kdf: Kdf {
            algorithm: KDF.into(),
            version: KDF_VERSION,
            memory_kib: cost.memory_kib,
            iterations: cost.iterations,
            parallelism: cost.parallelism,
            salt: b64.encode(salt),
        },
        cipher: Cipher {
            algorithm: CIPHER.into(),
            nonce: b64.encode(nonce),
        },
        sealed_seed: b64.encode(sealed),
    };
    Ok(serde_json::to_string_pretty(&file)? + "\n")
}

/// The public key a key file records, without unsealing it.
pub fn public_key(file: &str) -> Result<Vec<u8>> {
    let file = parse(file)?;
    base64::engine::general_purpose::STANDARD
        .decode(&file.public_key)
        .context("public_key is not base64")
}

/// Unseal a key file with `passphrase`.
pub fn unseal(file: &str, passphrase: &str) -> Result<MlDsaSigner> {
    let b64 = base64::engine::general_purpose::STANDARD;
    let file = parse(file)?;
    let spki = b64
        .decode(&file.public_key)
        .context("public_key is not base64")?;
    let salt = b64
        .decode(&file.kdf.salt)
        .context("kdf.salt is not base64")?;
    let nonce: [u8; 24] = b64
        .decode(&file.cipher.nonce)
        .context("cipher.nonce is not base64")?
        .try_into()
        .map_err(|_| anyhow::anyhow!("cipher.nonce is not 24 bytes"))?;
    let sealed = b64
        .decode(&file.sealed_seed)
        .context("sealed_seed is not base64")?;
    let cost = KdfCost {
        memory_kib: file.kdf.memory_kib,
        iterations: file.kdf.iterations,
        parallelism: file.kdf.parallelism,
    };
    ensure!(
        cost.memory_kib <= KdfCost::MAX_MEMORY_KIB,
        "the key file asks for {} KiB of KDF memory, more than {}",
        cost.memory_kib,
        KdfCost::MAX_MEMORY_KIB
    );
    let kek = derive_key(passphrase, cost, &salt)?;
    let seed = Zeroizing::new(
        XChaCha20Poly1305::new((&*kek).into())
            .decrypt(
                &XNonce::from(nonce),
                Payload {
                    msg: &sealed,
                    aad: &associated_data(&spki, cost, &salt),
                },
            )
            .map_err(|_| anyhow::anyhow!("wrong passphrase, or the key file has been altered"))?,
    );
    let seed: [u8; 32] = seed
        .as_slice()
        .try_into()
        .map_err(|_| anyhow::anyhow!("the sealed seed is not 32 bytes"))?;
    let key = ml_dsa::SigningKey::<MlDsa87>::from_seed(&seed.into());
    ensure!(
        spki_der(&key) == spki,
        "the unsealed seed does not derive the key file's public key"
    );
    Ok(MlDsaSigner { key })
}

fn parse(file: &str) -> Result<KeyFile> {
    let file: KeyFile = serde_json::from_str(file).context("parsing the ML-DSA key file")?;
    if file.format != FORMAT || file.kdf.algorithm != KDF || file.kdf.version != KDF_VERSION {
        bail!(
            "not a `{FORMAT}` key file (format `{}`, KDF `{}` v{})",
            file.format,
            file.kdf.algorithm,
            file.kdf.version
        );
    }
    ensure!(
        file.cipher.algorithm == CIPHER,
        "unsupported cipher `{}`",
        file.cipher.algorithm
    );
    Ok(file)
}

fn derive_key(passphrase: &str, cost: KdfCost, salt: &[u8]) -> Result<Zeroizing<[u8; 32]>> {
    let params = argon2::Params::new(cost.memory_kib, cost.iterations, cost.parallelism, Some(32))
        .map_err(|e| anyhow::anyhow!("Argon2id parameters: {e}"))?;
    let mut key = Zeroizing::new([0u8; 32]);
    argon2::Argon2::new(argon2::Algorithm::Argon2id, argon2::Version::V0x13, params)
        .hash_password_into(passphrase.as_bytes(), salt, &mut key[..])
        .map_err(|e| anyhow::anyhow!("Argon2id: {e}"))?;
    Ok(key)
}

/// Everything in the file but the nonce and the sealed seed, length-framed.
fn associated_data(spki: &[u8], cost: KdfCost, salt: &[u8]) -> Vec<u8> {
    let mut aad = Vec::new();
    for field in [
        FORMAT.as_bytes(),
        spki,
        KDF.as_bytes(),
        &KDF_VERSION.to_be_bytes(),
        &cost.memory_kib.to_be_bytes(),
        &cost.iterations.to_be_bytes(),
        &cost.parallelism.to_be_bytes(),
        salt,
        CIPHER.as_bytes(),
    ] {
        aad.extend_from_slice(&(field.len() as u32).to_be_bytes());
        aad.extend_from_slice(field);
    }
    aad
}

fn spki_der(key: &ml_dsa::SigningKey<MlDsa87>) -> Vec<u8> {
    use ml_dsa::Keypair as _;
    use ml_dsa::pkcs8::EncodePublicKey as _;
    key.verifying_key()
        .to_public_key_der()
        .expect("an ML-DSA-87 public key encodes")
        .as_bytes()
        .to_vec()
}

/// Shortest passphrase `keygen` accepts.
const MIN_PASSPHRASE_CHARS: usize = 16;

/// `release-tool ml-dsa keygen`: generate a key, seal it under a passphrase
/// typed twice, and write it to a new file readable only by its owner.
pub fn keygen(out: &std::path::Path) -> Result<()> {
    use std::io::Write as _;
    let passphrase = Zeroizing::new(rpassword::prompt_password(
        "Passphrase for the new ML-DSA-87 attestant key (will not echo): ",
    )?);
    ensure!(
        passphrase.chars().count() >= MIN_PASSPHRASE_CHARS,
        "use a passphrase of at least {MIN_PASSPHRASE_CHARS} characters"
    );
    let again = Zeroizing::new(rpassword::prompt_password("Repeat the passphrase: ")?);
    ensure!(*passphrase == *again, "the passphrases differ");
    println!(
        "Sealing (Argon2id, {} MiB)…",
        KdfCost::DEFAULT.memory_kib / 1024
    );
    let file = generate(&passphrase, KdfCost::DEFAULT)?;
    // The seal must open with the passphrase just typed before anything is
    // written: a key file no one can open is worse than none.
    unseal(&file, &passphrase)?;

    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let mut handle = options
        .open(out)
        .with_context(|| format!("creating {} (it must not exist yet)", out.display()))?;
    handle.write_all(file.as_bytes())?;
    handle.sync_all()?;
    println!("Wrote {}", out.display());
    print_public_key(&public_key(&file)?);
    Ok(())
}

/// `release-tool ml-dsa public-key`: print a key file's public key without
/// unsealing it.
pub fn print_public_key_of(path: &std::path::Path) -> Result<()> {
    let file =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    print_public_key(&public_key(&file)?);
    Ok(())
}

fn print_public_key(spki: &[u8]) {
    println!();
    println!(
        "  ml_dsa_87_spki : {}",
        base64::engine::general_purpose::STANDARD.encode(spki)
    );
    println!("  fingerprint    : {}", crate::sha256_hex(spki));
}

/// Read and unseal the attestant's key, prompting for its passphrase.
pub fn unseal_interactively(path: &std::path::Path) -> Result<MlDsaSigner> {
    let file =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let passphrase = Zeroizing::new(rpassword::prompt_password(format!(
        "Passphrase for ML-DSA-87 attestant key {} (will not echo): ",
        path.display()
    ))?);
    unseal(&file, &passphrase).with_context(|| format!("unsealing {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eidola_attestation::attestant_keys::{ATTESTATION_CONTEXT, AttestantKeys};

    /// Small enough to run in a test; the format is the same at any cost.
    const TEST_COST: KdfCost = KdfCost {
        memory_kib: 64,
        iterations: 1,
        parallelism: 1,
    };

    /// A key file sealed by this format's first implementation. Every later
    /// build must open it: a key made at a ceremony outlives the tool.
    const FIXTURE: &str = include_str!("../tests/fixtures/ml-dsa-87-key-v1.json");
    const FIXTURE_PASSPHRASE: &str = "correct horse battery staple";
    const FIXTURE_SEED: [u8; 32] = [7; 32];

    #[test]
    fn a_sealed_key_signs_what_its_pinned_public_key_verifies() {
        let file = generate("a long test passphrase", TEST_COST).unwrap();
        let signer = unseal(&file, "a long test passphrase").unwrap();
        assert_eq!(signer.spki_der(), public_key(&file).unwrap());

        // Pinned beside any P-384 key, the public key verifies the signature.
        let signature = signer.sign(b"statement", ATTESTATION_CONTEXT).unwrap();
        let keys = AttestantKeys::from_spki_der(&fixture_p384_spki(), &public_key(&file).unwrap())
            .unwrap();
        keys.verify_ml_dsa_87(b"statement", ATTESTATION_CONTEXT, &signature)
            .unwrap();
        // Hedged: two signatures over the same statement differ.
        assert_ne!(
            signature,
            signer.sign(b"statement", ATTESTATION_CONTEXT).unwrap()
        );
    }

    #[test]
    fn the_wrong_passphrase_or_an_edited_file_unseals_nothing() {
        let file = generate("a long test passphrase", TEST_COST).unwrap();
        let err = unseal(&file, "another passphrase").err().unwrap();
        assert!(format!("{err}").contains("wrong passphrase"), "{err}");

        // Lowering the recorded cost, swapping the public key or the salt,
        // or flipping a sealed bit each break the seal.
        let other = generate("x", TEST_COST).unwrap();
        let other: serde_json::Value = serde_json::from_str(&other).unwrap();
        for (pointer, value) in [
            ("/kdf/iterations", serde_json::json!(2)),
            ("/public_key", other["public_key"].clone()),
            ("/kdf/salt", other["kdf"]["salt"].clone()),
            ("/sealed_seed", other["sealed_seed"].clone()),
        ] {
            let mut edited: serde_json::Value = serde_json::from_str(&file).unwrap();
            *edited.pointer_mut(pointer).unwrap() = value;
            assert!(
                unseal(&edited.to_string(), "a long test passphrase").is_err(),
                "{pointer}"
            );
        }
    }

    #[test]
    fn the_first_format_still_opens() {
        let signer = unseal(FIXTURE, FIXTURE_PASSPHRASE).unwrap();
        let expected = ml_dsa::SigningKey::<MlDsa87>::from_seed(&FIXTURE_SEED.into());
        assert_eq!(signer.spki_der(), spki_der(&expected));
        // Sealing is deterministic given its inputs, so the fixture pins the
        // KDF, the AEAD and the associated-data framing byte for byte.
        assert_eq!(
            seal(
                &FIXTURE_SEED,
                FIXTURE_PASSPHRASE,
                TEST_COST,
                &[1; 32],
                &[2; 24]
            )
            .unwrap(),
            FIXTURE
        );
    }

    fn fixture_p384_spki() -> Vec<u8> {
        // A throwaway secp384r1 public key, SPKI DER.
        base64::engine::general_purpose::STANDARD
            .decode(
                "MHYwEAYHKoZIzj0CAQYFK4EEACIDYgAEsg6/yRZmkv/4Fe5bJc8B9f2uyBEuCnSJu21rvEAjCZ9730680IoMBu78EUMaCyYpB89rrlAqtTFR+k8LG69k1RiGEMB9wRnPLejSXRSTEuK4zUrwhdoDDT5Hl2vDwVXf",
            )
            .unwrap()
    }
}
