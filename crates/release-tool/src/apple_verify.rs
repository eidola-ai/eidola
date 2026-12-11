//! The macOS signing outputs, checked as a client will check them.
//!
//! A signed macOS release is three published objects: the reproducible
//! unsigned container, whose hash `artifact-manifest.json` records; the
//! detached signature material; and the signed container a browser
//! downloads. [`verify_reconstruction`] applies the material to the
//! unsigned build and requires the result to be the shipped container's
//! app, entry for entry; [`check_policy`] holds the reconstructed app's
//! signature to the pinned policy the desktop updater applies
//! ([`eidola_app_core::updater::install::check_signature_fields`]). The
//! updater additionally has macOS authenticate the signature; that check
//! needs Security.framework and is not repeated here.
//!
//! `release-tool apple check-signed` runs both where the signing job
//! produces the outputs, and `release-tool publish` runs both again on
//! what was published before indexing it in `release.json`.
//!
//! Containers are unpacked with the *installer's* extractor
//! ([`eidola_app_core::updater::install::unpack_zip`]) rather than a second
//! one written here: what is proven to reconstruct must be unpacked under
//! exactly the rules a user's client will apply.
//!
//! What is compared is the reconstructed tree against the shipped
//! container's contents, entry for entry — bytes and the executable bit.
//! The container is transport; the tree is what a user installs and what
//! macOS validates, and comparing trees also means this check needs no
//! zip *writer* and therefore cannot disagree with the shipping recipe
//! (`scripts/pack-shipping-zip.sh`) about how a directory becomes a file.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use sha2::{Digest, Sha256};

/// The manifest row recording the reproducible unsigned macOS container.
pub const MACOS_UNSIGNED_ZIP_KEY: &str = "eidola-gui-macos-universal-zip";

/// The three published objects this check composes.
pub struct AppleAssets {
    /// The reproducible unsigned container, whose hash the manifest records.
    pub unsigned_artifact: PathBuf,
    /// The detached signature material.
    pub signature_bundle: PathBuf,
    /// The signed container a browser downloads.
    pub shipped_artifact: PathBuf,
}

/// What the reconstruction established, and about which bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppleReconstruction {
    pub unsigned_artifact_sha256: String,
    pub signature_bundle_sha256: String,
    pub shipped_artifact_sha256: String,
    /// The bundle directory both containers hold, e.g. `Eidola.app`.
    pub bundle_name: String,
    /// What the reconstructed app's signature says about itself.
    pub facts: eidola_apple::SignatureFacts,
}

/// Reconstruct the signed bundle from the unsigned build plus the detached
/// material, and require it to equal the shipped artifact's contents.
///
/// `scratch` must be an empty directory the caller owns; this leaves its
/// working trees there.
pub fn verify_reconstruction(assets: &AppleAssets, scratch: &Path) -> Result<AppleReconstruction> {
    // The two containers a client fetches are bounded on the wire by the
    // installer's own ceiling, so a release published above it verifies
    // here and is refused by every client: publishable in a shape clients
    // reject. Checked against the installer's constant rather than a
    // number repeated here. The shipped artifact is deliberately not
    // bounded: no client fetches it, and inventing a limit a browser
    // download does not have would refuse a release nothing would reject.
    let unsigned_bytes = read_bounded(&assets.unsigned_artifact, "the unsigned build")?;
    let bundle_bytes = read_bounded(&assets.signature_bundle, "the signature bundle")?;
    let shipped_bytes = read_file(&assets.shipped_artifact)?;

    let reconstructed_root = scratch.join("reconstructed");
    let shipped_root = scratch.join("shipped");
    let envelope_root = scratch.join("envelope");
    for root in [&reconstructed_root, &shipped_root, &envelope_root] {
        std::fs::create_dir_all(root).with_context(|| format!("creating {}", root.display()))?;
    }

    unpack(&unsigned_bytes, &reconstructed_root, "the unsigned build")?;
    unpack(&shipped_bytes, &shipped_root, "the shipped artifact")?;
    unpack(&bundle_bytes, &envelope_root, "the signature bundle")?;

    let bundle_name = sole_bundle_name(&reconstructed_root, "the unsigned build")?;
    let shipped_bundle_name = sole_bundle_name(&shipped_root, "the shipped artifact")?;
    if bundle_name != shipped_bundle_name {
        bail!(
            "the unsigned build holds `{bundle_name}` but the shipped artifact holds \
             `{shipped_bundle_name}` — these are not two forms of one application"
        );
    }

    let reconstructed = reconstructed_root.join(&bundle_name);
    eidola_apple::apply(&reconstructed, &envelope_root).with_context(|| {
        format!(
            "applying {} to {}",
            assets.signature_bundle.display(),
            assets.unsigned_artifact.display()
        )
    })?;

    compare_trees(&reconstructed, &shipped_root.join(&bundle_name))?;

    let facts = eidola_apple::inspect(&reconstructed)
        .context("reading back what the reconstructed bundle claims about its signature")?;

    Ok(AppleReconstruction {
        unsigned_artifact_sha256: sha256_hex(&unsigned_bytes),
        signature_bundle_sha256: sha256_hex(&bundle_bytes),
        shipped_artifact_sha256: sha256_hex(&shipped_bytes),
        bundle_name,
        facts,
    })
}

/// Hold a reconstructed app's signature to `expected` with the desktop
/// updater's own field checks: a release that fails here is one every
/// installed client refuses at staging.
pub fn check_policy(
    reconstruction: &AppleReconstruction,
    expected: &eidola_app_core::updater::install::ExpectedSignature,
) -> Result<()> {
    eidola_app_core::updater::install::check_signature_fields(expected, &reconstruction.facts)
        .context("the reconstructed app's signature is not the one the desktop updater accepts")
}

/// `release-tool apple check-signed`: reconstruct, print what the signature
/// says, and hold it to the manifest row (when given) and the pinned policy.
pub fn check_signed(assets: &AppleAssets, manifest: Option<&Path>) -> Result<()> {
    let scratch = tempfile::tempdir().context("creating a scratch directory")?;
    let reconstruction = verify_reconstruction(assets, scratch.path())?;
    print_facts(&reconstruction);
    println!("  ✓ the signature material reconstructs the signed zip");
    if let Some(manifest) = manifest {
        let bytes =
            std::fs::read(manifest).with_context(|| format!("reading {}", manifest.display()))?;
        check_manifest_row(&reconstruction, &bytes)?;
        println!(
            "  ✓ the unsigned zip is the one {} records",
            manifest.display()
        );
    }
    check_policy(
        &reconstruction,
        &eidola_app_core::updater::install::ExpectedSignature::embedded(),
    )?;
    println!("  ✓ the signature is the one the desktop updater pins");
    Ok(())
}

/// Require the unsigned container to be the one the manifest measured.
pub fn check_manifest_row(reconstruction: &AppleReconstruction, manifest: &[u8]) -> Result<()> {
    let recorded =
        manifest_recorded_sha256(manifest, MACOS_UNSIGNED_ZIP_KEY)?.ok_or_else(|| {
            anyhow::anyhow!("artifact-manifest.json records no `{MACOS_UNSIGNED_ZIP_KEY}`")
        })?;
    if reconstruction.unsigned_artifact_sha256 != recorded {
        bail!(
            "the unsigned build hashes to {}, but artifact-manifest.json records {recorded} \
             for `{MACOS_UNSIGNED_ZIP_KEY}`: it is not the build this release measured",
            reconstruction.unsigned_artifact_sha256,
        );
    }
    Ok(())
}

/// The facts a run prints, one per line.
pub fn print_facts(reconstruction: &AppleReconstruction) {
    let facts = &reconstruction.facts;
    println!("  bundle:                 {}", reconstruction.bundle_name);
    println!("  signing identifier:     {}", facts.identifier);
    println!(
        "  Team ID:                {}",
        facts.team_id.as_deref().unwrap_or("none (ad-hoc)")
    );
    println!("  hardened runtime:       {}", facts.hardened_runtime);
    println!(
        "  entitlements:           {}",
        serde_json::Value::Object(facts.entitlements.clone())
    );
    println!(
        "  designated requirement: {}",
        facts.designated_requirement.as_deref().unwrap_or("none")
    );
    println!(
        "  unsigned sha256:        {}",
        reconstruction.unsigned_artifact_sha256
    );
    println!(
        "  signature sha256:       {}",
        reconstruction.signature_bundle_sha256
    );
    println!(
        "  shipped sha256:         {}",
        reconstruction.shipped_artifact_sha256
    );
}

/// The `sha256:`-prefixed hash a manifest records for one artifact key, as
/// a bare lowercase hex string.
///
/// `Ok(None)` means the manifest records no such row, a decision for the
/// caller. `Err` is reserved for a row that exists and cannot be used, which is
/// wrong under every schema.
pub fn manifest_recorded_sha256(manifest_bytes: &[u8], key: &str) -> Result<Option<String>> {
    let manifest: serde_json::Value =
        serde_json::from_slice(manifest_bytes).context("parsing artifact-manifest.json")?;
    let Some(recorded) = manifest
        .get("artifacts")
        .and_then(|artifacts| artifacts.get(key))
        .and_then(|entry| entry.get("sha256"))
    else {
        return Ok(None);
    };
    let recorded = recorded.as_str().ok_or_else(|| {
        anyhow::anyhow!("artifact-manifest.json records `{key}`'s `sha256` as a non-string")
    })?;
    recorded
        .strip_prefix("sha256:")
        .map(|hex| Some(hex.to_ascii_lowercase()))
        .ok_or_else(|| {
            anyhow::anyhow!(
                "artifact-manifest.json records `{key}` as `{recorded}`, not `sha256:…`"
            )
        })
}

fn read_file(path: &Path) -> Result<Vec<u8>> {
    std::fs::read(path).with_context(|| format!("reading {}", path.display()))
}

/// Read a file the installer will later fetch over the wire, refusing one
/// larger than the installer's own ceiling.
fn read_bounded(path: &Path, label: &str) -> Result<Vec<u8>> {
    read_within(
        path,
        label,
        eidola_app_core::updater::install::MAX_CONTAINER_BYTES,
    )
}

/// The ceiling, applied the way the installer applies it: in two tiers,
/// with the authoritative one over the bytes actually in hand.
///
/// The installer refuses an oversized `Content-Length` early and *then*
/// bounds the body with a running count, because a claimed length is a
/// claim and the bytes are the fact. A stat is this side's claimed length:
/// it is sampled before the read, and the read is what gets checked.
/// Trusting it would leave the two sides applying the same
/// number under different rules, which is exactly what sharing the
/// constant was meant to prevent.
///
/// The difference is reachable without anyone being adversarial — the
/// operator owns this filesystem and races nobody. A file another process
/// is still writing (a signing job's artifact download that has not
/// finished) reports one length and yields another; a stream-like path
/// reports zero and yields everything it is fed. Refusing on a number that
/// is not a property of the release is the defect, not the race.
///
/// So the stat stays as the cheap early refusal it is good at, and the
/// count of bytes returned is what decides. One byte past the ceiling is
/// enough to know a file is over it, and is also the most this will ever
/// hold.
fn read_within(path: &Path, label: &str, max: u64) -> Result<Vec<u8>> {
    use std::io::Read as _;

    let mut file =
        std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;

    if let Ok(metadata) = file.metadata()
        && metadata.len() > max
    {
        bail!(oversized(label, max));
    }

    let mut bytes = Vec::new();
    file.by_ref()
        .take(max.saturating_add(1))
        .read_to_end(&mut bytes)
        .with_context(|| format!("reading {}", path.display()))?;
    if bytes.len() as u64 > max {
        bail!(oversized(label, max));
    }
    Ok(bytes)
}

fn oversized(label: &str, max: u64) -> String {
    format!(
        "{label} is larger than the {max} bytes an installed client will download — \
         publishing it would produce a release every client refuses before it \
         reconstructs anything"
    )
}

fn unpack(bytes: &[u8], dest: &Path, label: &str) -> Result<()> {
    eidola_app_core::updater::install::unpack_zip(bytes, dest, label)
        .with_context(|| format!("unpacking {label}"))?;
    Ok(())
}

/// The one top-level directory a shipping container holds.
///
/// Derived rather than assumed, and required to be *sole*: a container
/// with a second top-level entry is not the shape the packer produces, and
/// picking one of them would be choosing which application to verify.
fn sole_bundle_name(root: &Path, label: &str) -> Result<String> {
    let mut names: Vec<String> = Vec::new();
    for entry in
        std::fs::read_dir(root).with_context(|| format!("reading {} in {label}", root.display()))?
    {
        let entry = entry?;
        let name = entry
            .file_name()
            .into_string()
            .map_err(|name| anyhow::anyhow!("{label} holds a non-UTF-8 entry `{name:?}`"))?;
        if !entry.file_type()?.is_dir() {
            bail!("{label} holds `{name}` at its top level, which is not a directory");
        }
        names.push(name);
    }
    match names.len() {
        1 => Ok(names.remove(0)),
        0 => bail!("{label} is empty"),
        n => {
            names.sort();
            bail!("{label} holds {n} top-level entries ({names:?}), expected exactly one bundle")
        }
    }
}

/// What a tree comparison records per path. Symbolic links never appear:
/// the extractor refuses them, and reconstruction creates none.
#[derive(Debug, PartialEq, Eq)]
enum Entry {
    Directory,
    File { sha256: String, executable: bool },
}

fn compare_trees(reconstructed: &Path, shipped: &Path) -> Result<()> {
    let left = collect_tree(reconstructed)?;
    let right = collect_tree(shipped)?;

    for (path, entry) in &left {
        match right.get(path) {
            None => bail!(
                "reconstruction produced `{}`, which the shipped artifact does not contain",
                path.display()
            ),
            Some(other) if other != entry => bail!(
                "reconstruction and the shipped artifact disagree about `{}`: {entry:?} vs {other:?}",
                path.display()
            ),
            Some(_) => {}
        }
    }
    if let Some(path) = right.keys().find(|path| !left.contains_key(*path)) {
        bail!(
            "the shipped artifact contains `{}`, which reconstruction did not produce",
            path.display()
        );
    }
    Ok(())
}

fn collect_tree(root: &Path) -> Result<BTreeMap<PathBuf, Entry>> {
    let mut out = BTreeMap::new();
    collect_into(root, Path::new(""), &mut out)?;
    Ok(out)
}

fn collect_into(
    absolute: &Path,
    relative: &Path,
    out: &mut BTreeMap<PathBuf, Entry>,
) -> Result<()> {
    for entry in std::fs::read_dir(absolute)
        .with_context(|| format!("reading directory {}", absolute.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        let child = relative.join(entry.file_name());
        // `symlink_metadata` answers what the entry *is*, not what it
        // resolves to: a comparison that followed links would compare the
        // same target twice and call two different trees equal.
        let metadata = std::fs::symlink_metadata(&path)
            .with_context(|| format!("reading metadata for {}", path.display()))?;
        if metadata.is_symlink() {
            bail!(
                "`{}` is a symbolic link; neither the extractor nor reconstruction produces one",
                child.display()
            );
        }
        if metadata.is_dir() {
            out.insert(child.clone(), Entry::Directory);
            collect_into(&path, &child, out)?;
        } else {
            use std::os::unix::fs::PermissionsExt;
            let bytes = read_file(&path)?;
            out.insert(
                child,
                Entry::File {
                    sha256: sha256_hex(&bytes),
                    executable: metadata.permissions().mode() & 0o111 != 0,
                },
            );
        }
    }
    Ok(())
}

fn sha256_hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        write!(out, "{byte:02x}").expect("writing to a String cannot fail");
    }
    out
}

#[cfg(test)]
mod tests {
    //! Exercised against the committed **ad-hoc**-signed round-trip
    //! fixture: `settled/` is the reproducible unsigned input, `detached/`
    //! the signature material, `signed/` the golden output. Nothing in the
    //! reconstruction mentions Developer ID — an ad-hoc signature walks the
    //! identical three-step chain, and only the identity inside the
    //! signature changes when a certificate exists. That is what makes the
    //! reconstruction testable without any key; the policy check refuses
    //! the fixture, as it must.

    use super::*;

    use std::io::Write as _;

    fn fixtures() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../scripts/fixtures/apple-roundtrip/synthetic-universal")
    }

    /// Zip a tree the way a shipping container holds one: entries begin at
    /// the tree's children, so a tree holding `Fixture.app` produces
    /// `Fixture.app/…`.
    fn zip_tree(root: &Path) -> Vec<u8> {
        let mut writer = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
        add_tree(&mut writer, root, Path::new(""));
        writer.finish().unwrap().into_inner()
    }

    fn add_tree(
        writer: &mut zip::ZipWriter<std::io::Cursor<Vec<u8>>>,
        absolute: &Path,
        relative: &Path,
    ) {
        use std::os::unix::fs::PermissionsExt;

        let mut entries: Vec<_> = std::fs::read_dir(absolute)
            .unwrap()
            .map(|entry| entry.unwrap())
            .collect();
        entries.sort_by_key(std::fs::DirEntry::file_name);
        for entry in entries {
            let child = relative.join(entry.file_name());
            let name = child.to_str().unwrap().to_string();
            let metadata = entry.metadata().unwrap();
            let options = zip::write::SimpleFileOptions::default()
                .unix_permissions(metadata.permissions().mode());
            if metadata.is_dir() {
                writer.add_directory(name, options).unwrap();
                add_tree(writer, &entry.path(), &child);
            } else {
                writer.start_file(name, options).unwrap();
                writer
                    .write_all(&std::fs::read(entry.path()).unwrap())
                    .unwrap();
            }
        }
    }

    struct Case {
        _scratch: tempfile::TempDir,
        assets: AppleAssets,
        work: PathBuf,
    }

    /// The three containers, written to disk, with each tree free to be
    /// perturbed first.
    fn case(mutate: impl FnOnce(&Path, &Path, &Path)) -> Case {
        let scratch = tempfile::tempdir().unwrap();
        let root = scratch.path();
        let unsigned = root.join("unsigned-tree");
        let signed = root.join("signed-tree");
        let detached = root.join("detached-tree");
        copy_tree(&fixtures().join("settled"), &unsigned);
        copy_tree(&fixtures().join("signed"), &signed);
        copy_tree(&fixtures().join("detached"), &detached);
        mutate(&unsigned, &signed, &detached);

        let assets = AppleAssets {
            unsigned_artifact: root.join("unsigned.zip"),
            signature_bundle: root.join("sigbundle.zip"),
            shipped_artifact: root.join("shipped.zip"),
        };
        std::fs::write(&assets.unsigned_artifact, zip_tree(&unsigned)).unwrap();
        std::fs::write(&assets.signature_bundle, zip_tree(&detached)).unwrap();
        std::fs::write(&assets.shipped_artifact, zip_tree(&signed)).unwrap();

        let work = root.join("work");
        std::fs::create_dir(&work).unwrap();
        Case {
            _scratch: scratch,
            assets,
            work,
        }
    }

    fn copy_tree(source: &Path, destination: &Path) {
        std::fs::create_dir_all(destination).unwrap();
        for entry in std::fs::read_dir(source).unwrap() {
            let entry = entry.unwrap();
            let target = destination.join(entry.file_name());
            if entry.file_type().unwrap().is_dir() {
                copy_tree(&entry.path(), &target);
            } else {
                std::fs::copy(entry.path(), target).unwrap();
            }
        }
    }

    #[test]
    fn reconstruction_matches_the_shipped_artifact() {
        let case = case(|_, _, _| {});
        let result = verify_reconstruction(&case.assets, &case.work).unwrap();

        assert_eq!(result.bundle_name, "Fixture.app");
        assert_eq!(result.facts.identifier, "ai.eidola.fixture");
        assert_eq!(
            result.facts.team_id, None,
            "an ad-hoc signature names no team"
        );
        assert!(result.facts.hardened_runtime);
        assert_eq!(
            result.shipped_artifact_sha256,
            sha256_hex(&std::fs::read(&case.assets.shipped_artifact).unwrap()),
            "the hash is the published file's own, not a rehash of anything"
        );
    }

    #[test]
    fn a_shipped_artifact_that_is_not_the_reconstruction_is_refused() {
        // One byte of the sealed resource file — nothing the signature
        // material would produce.
        let case = case(|_, signed, _| {
            let seal = signed.join("Fixture.app/Contents/_CodeSignature/CodeResources");
            let mut bytes = std::fs::read(&seal).unwrap();
            bytes[0] ^= 0xff;
            std::fs::write(&seal, bytes).unwrap();
        });
        let error = verify_reconstruction(&case.assets, &case.work)
            .expect_err("a shipped artifact the material does not produce must be refused");
        let message = format!("{error:?}");
        assert!(
            message.contains("disagree about") && message.contains("CodeResources"),
            "got: {message}"
        );
    }

    #[test]
    fn a_shipped_artifact_with_an_extra_file_is_refused() {
        let case = case(|_, signed, _| {
            std::fs::write(signed.join("Fixture.app/Contents/extra"), b"rider").unwrap();
        });
        let error = verify_reconstruction(&case.assets, &case.work)
            .expect_err("an unreconstructed file rides along unsigned unless this refuses");
        let message = format!("{error:?}");
        assert!(
            message.contains("which reconstruction did not produce"),
            "got: {message}"
        );
    }

    #[test]
    fn the_wrong_unsigned_build_is_refused_rather_than_corrupted() {
        let case = case(|unsigned, _, _| {
            std::fs::write(unsigned.join("Fixture.app/Contents/Info.plist"), b"other").unwrap();
        });
        let error = verify_reconstruction(&case.assets, &case.work)
            .expect_err("signature material pins the build it was detached from");
        let message = format!("{error:?}");
        assert!(message.contains("Info.plist"), "got: {message}");
    }

    #[test]
    fn a_container_holding_more_than_one_bundle_is_refused() {
        let case = case(|unsigned, _, _| {
            std::fs::create_dir(unsigned.join("Second.app")).unwrap();
        });
        let error = verify_reconstruction(&case.assets, &case.work)
            .expect_err("choosing between two bundles is not this check's decision");
        let message = format!("{error:?}");
        assert!(
            message.contains("expected exactly one bundle"),
            "got: {message}"
        );
    }

    #[test]
    fn an_unrecorded_row_is_a_fact_about_the_manifest_not_an_error() {
        let manifest = br#"{"schema_version": 2, "artifacts": {}}"#;
        assert_eq!(
            manifest_recorded_sha256(manifest, MACOS_UNSIGNED_ZIP_KEY).unwrap(),
            None
        );
    }

    #[test]
    fn a_schema_6_manifest_reads_like_any_other() {
        // The tool reads a manifest by artifact key and is indifferent to
        // the rows it does not ask about, so the mobile rows schema 6 adds
        // (one of a type of its own, with a nested listing) change nothing
        // it does. The same accepted fixture the determinism gate and the
        // client both read.
        let manifest =
            include_bytes!("../../../scripts/fixtures/manifest-determinism/good-schema-6.json");
        assert_eq!(
            manifest_recorded_sha256(manifest, MACOS_UNSIGNED_ZIP_KEY).unwrap(),
            None
        );
        assert_eq!(
            manifest_recorded_sha256(manifest, "eidola-mobile-android-apk").unwrap(),
            Some("8".repeat(64))
        );
        assert_eq!(
            manifest_recorded_sha256(manifest, "eidola-mobile-bundle").unwrap(),
            Some("7".repeat(64))
        );
    }

    #[test]
    fn the_emitter_s_schema_6_manifest_records_what_publish_reads() {
        // What `scripts/artifact-manifest.sh` composes once it emits schema
        // 6 (`scripts/test-manifest-schema-flip.sh` holds this file to the
        // bytes its producers write): the unsigned macOS zip the signed app
        // is reconstructed from is recorded, and so is the unsigned APK.
        let manifest = include_bytes!(
            "../../../scripts/fixtures/manifest-determinism/good-schema-6-emitted.json"
        );
        assert_eq!(
            manifest_recorded_sha256(manifest, MACOS_UNSIGNED_ZIP_KEY).unwrap(),
            Some("5".repeat(64))
        );
        let apk = manifest_recorded_sha256(manifest, "eidola-mobile-android-apk")
            .unwrap()
            .expect("schema 6 records the unsigned APK");
        assert_eq!(apk.len(), 64);
        assert!(
            manifest_recorded_sha256(manifest, "eidola-mobile-bundle")
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn a_recorded_row_reads_back_as_bare_hex() {
        let manifest = br#"{
            "schema_version": 3,
            "artifacts": {
                "eidola-gui-macos-universal-zip": {
                    "type": "file",
                    "sha256": "sha256:ABCD"
                }
            }
        }"#;
        assert_eq!(
            manifest_recorded_sha256(manifest, MACOS_UNSIGNED_ZIP_KEY).unwrap(),
            Some("abcd".to_string())
        );
    }

    #[test]
    fn a_row_that_exists_and_cannot_be_used_is_loud() {
        // Wrong under every schema, so it must not read as "absent".
        for manifest in [
            br#"{"artifacts": {"eidola-gui-macos-universal-zip": {"sha256": "abcd"}}}"#.as_slice(),
            br#"{"artifacts": {"eidola-gui-macos-universal-zip": {"sha256": 7}}}"#.as_slice(),
        ] {
            assert!(manifest_recorded_sha256(manifest, MACOS_UNSIGNED_ZIP_KEY).is_err());
        }
    }

    // ── The manifest row and the pinned policy ───────────────────────

    #[test]
    fn the_unsigned_build_must_be_the_measured_one() {
        let case = case(|_, _, _| {});
        let result = verify_reconstruction(&case.assets, &case.work).unwrap();
        let manifest = |hash: &str| {
            serde_json::to_vec(&serde_json::json!({"artifacts": {
                MACOS_UNSIGNED_ZIP_KEY: {"type": "file", "sha256": format!("sha256:{hash}")}
            }}))
            .unwrap()
        };
        check_manifest_row(&result, &manifest(&result.unsigned_artifact_sha256)).unwrap();
        let error = check_manifest_row(&result, &manifest(&"0".repeat(64))).unwrap_err();
        assert!(format!("{error}").contains("not the build"), "{error}");
        assert!(check_manifest_row(&result, br#"{"artifacts":{}}"#).is_err());
    }

    /// The fixture reconstructs exactly and is still refused: it is
    /// ad-hoc signed under its own identifier, which is not the signature
    /// the updater accepts.
    #[test]
    fn a_reconstruction_that_is_not_the_pinned_signature_is_refused() {
        let case = case(|_, _, _| {});
        let result = verify_reconstruction(&case.assets, &case.work).unwrap();
        let error = check_policy(
            &result,
            &eidola_app_core::updater::install::ExpectedSignature::embedded(),
        )
        .unwrap_err();
        assert!(
            format!("{error:?}").contains("signing identifier"),
            "{error:?}"
        );

        let mut same_identifier = eidola_app_core::updater::install::ExpectedSignature::embedded();
        same_identifier.identifier = "ai.eidola.fixture".into();
        same_identifier.entitlements = result.facts.entitlements.clone();
        let error = check_policy(&result, &same_identifier).unwrap_err();
        assert!(format!("{error:?}").contains("Team ID"), "{error:?}");
    }

    // ── The two ceilings a client will later apply ───────────────────

    /// A container larger than the installer's wire bound would verify
    /// here and then be refused by every client before it reconstructed
    /// anything. Sparse: the refusal reads metadata, so no bytes are
    /// written or read.
    #[test]
    fn a_container_larger_than_a_client_will_fetch_is_refused() {
        let scratch = tempfile::tempdir().unwrap();
        let oversized = scratch.path().join("oversized.zip");
        let file = std::fs::File::create(&oversized).unwrap();
        file.set_len(eidola_app_core::updater::install::MAX_CONTAINER_BYTES + 1)
            .unwrap();
        drop(file);

        // Mapped to a length before unwrapping: a regression here means
        // the bytes *were* read, and the failure message must not be half
        // a gigabyte of them.
        let error = read_bounded(&oversized, "the unsigned build")
            .map(|bytes| bytes.len())
            .unwrap_err();
        let message = format!("{error}");
        assert!(
            message.contains("an installed client will download"),
            "got: {message}"
        );
    }

    /// The tier that matters: a path whose stat and whose bytes disagree.
    ///
    /// A named pipe reports a length of zero and yields whatever is
    /// written through it, so it is the disagreement without a race to
    /// arrange — the same shape as a file another process is still
    /// writing, which is the realistic case.
    #[cfg(unix)]
    #[test]
    fn the_ceiling_is_applied_to_the_bytes_not_to_a_sampled_length() {
        use std::io::Write as _;

        let scratch = tempfile::tempdir().unwrap();
        let pipe = scratch.path().join("pipe");
        assert!(
            std::process::Command::new("mkfifo")
                .arg(&pipe)
                .status()
                .unwrap()
                .success()
        );

        // Small enough to fit the pipe buffer, so the writer never blocks
        // and the reader's early exit cannot deadlock it.
        let writer = std::thread::spawn({
            let pipe = pipe.clone();
            move || {
                let mut handle = std::fs::OpenOptions::new().write(true).open(&pipe).unwrap();
                let _ = handle.write_all(&[0u8; 64]);
            }
        });

        assert_eq!(
            std::fs::metadata(&pipe).unwrap().len(),
            0,
            "the stat must understate, or this proves nothing"
        );
        let error = read_within(&pipe, "the unsigned build", 8)
            .map(|bytes| bytes.len())
            .unwrap_err();
        let _ = writer.join();

        let message = format!("{error}");
        assert!(
            message.contains("an installed client will download"),
            "got: {message}"
        );
    }

    /// The boundary the installer draws: it refuses only once a body has
    /// *exceeded* the ceiling, so exactly the ceiling is publishable.
    #[test]
    fn exactly_the_ceiling_is_allowed_and_one_byte_more_is_not() {
        let scratch = tempfile::tempdir().unwrap();
        let file = scratch.path().join("container");

        std::fs::write(&file, vec![0u8; 8]).unwrap();
        assert_eq!(
            read_within(&file, "the unsigned build", 8).unwrap().len(),
            8
        );

        std::fs::write(&file, vec![0u8; 9]).unwrap();
        assert!(
            read_within(&file, "the unsigned build", 8)
                .map(|bytes| bytes.len())
                .is_err()
        );
    }

    /// The signed container is not bounded: no client fetches it, so a
    /// limit here would refuse a release nothing would reject.
    #[test]
    fn the_browser_download_carries_no_client_ceiling() {
        let case = case(|_, _, _| {});
        let shipped = std::fs::metadata(&case.assets.shipped_artifact)
            .unwrap()
            .len();
        assert!(shipped > 0);
        // Nothing in the happy path consults a ceiling for it.
        verify_reconstruction(&case.assets, &case.work).unwrap();
    }
}
