//! What a deployment's `tinfoil-config.yml` may say around the node's
//! environment: its image, GPUs, mounts, secrets, shim and weights pack.

use super::*;
use crate::env::Env;

/// The trusted execution environment a deployment runs in. The platform
/// provider's IGVM releases publish every image for both (a release
/// manifest's `igvm.snp` and `igvm.tdx`, each with its own launch
/// measurement), so either may run the gateway or an engine; which one a
/// deployment is pinned on is its sidecar's statement
/// (`deployment::DeploymentPlatform`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Tee {
    /// AMD SEV-SNP.
    SevSnp,
    /// Intel TDX.
    Tdx,
}

impl Tee {
    /// The image-name spelling the platform provider publishes an IGVM image
    /// under (`tinfoil-<name>-v<version>.igvm`).
    pub fn image_name(self) -> &'static str {
        match self {
            Tee::SevSnp => "snp",
            Tee::Tdx => "tdx",
        }
    }
}

/// A deployment path component (a deployment's name, a variant):
/// `[a-z0-9][a-z0-9._-]*`. `deploy/engine/<name>/<variant>/` directories
/// are named this way; the gateway's build refuses a pin naming any other,
/// and `measure-enclave` refuses to measure one.
pub fn is_safe_component(s: &str) -> bool {
    let mut bytes = s.bytes();
    bytes
        .next()
        .is_some_and(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
        && bytes.all(|b| {
            b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'_' | b'-')
        })
}

/// Whether the engine container's GPU access matches its executor: the
/// `cuda` executor needs `runtime: nvidia` and every attested GPU
/// (`gpus: all`, so the GPUs the shim attests are the ones the node uses);
/// the `cpu` executor needs neither. `gpus` is the container's selection as
/// written (a number reads as its decimal text).
pub fn check_container_gpu_access(
    executor: Executor,
    runtime: Option<&str>,
    gpus: Option<&str>,
) -> Result<(), String> {
    match (executor, runtime, gpus) {
        (Executor::Cuda, Some("nvidia"), Some("all")) => Ok(()),
        (Executor::Cuda, _, _) => {
            Err("the cuda executor's container needs `runtime: nvidia` and `gpus: all`".into())
        }
        (Executor::Cpu, None, None) => Ok(()),
        (Executor::Cpu, _, _) => {
            Err("the cpu executor's container takes no `runtime` or `gpus`".into())
        }
    }
}

/// Shortest gateway token accepted, in bytes.
pub const GATEWAY_TOKEN_MIN_LEN: usize = 16;

/// Longest gateway token accepted, in bytes.
pub const GATEWAY_TOKEN_MAX_LEN: usize = 1024;

/// The shape of a bearer token the node accepts (each token `GATEWAY_TOKEN`
/// lists): visible ASCII (no space, no control character),
/// [`GATEWAY_TOKEN_MIN_LEN`] to [`GATEWAY_TOKEN_MAX_LEN`] bytes, so it travels
/// in an `Authorization` header unchanged and a node's whitespace-separated
/// list ([`crate::env::secret_list_entries`]) never splits one. The gateway
/// refuses to hold any other token and the node refuses to boot with one.
pub fn is_gateway_token(token: &str) -> bool {
    (GATEWAY_TOKEN_MIN_LEN..=GATEWAY_TOKEN_MAX_LEN).contains(&token.len())
        && token.bytes().all(|b| b.is_ascii_graphic())
}

/// The secrets an engine container takes, under its prefix: the callers'
/// tokens, and where its telemetry goes. Everything else it reads is in the
/// measured env. A secret is delivered outside the measurement, so any other
/// one (a log level, say) would change the node's behaviour unmeasured.
pub const SECRETS: &[&str] = &[
    env::GATEWAY_TOKEN,
    env::OTEL_EXPORTER_OTLP_ENDPOINT,
    env::OTEL_EXPORTER_OTLP_HEADERS,
];

/// Whether the engine container's `secrets` are exactly [`SECRETS`] under
/// `prefix`.
pub fn check_secrets<'a>(
    prefix: &Env,
    secrets: impl IntoIterator<Item = &'a str>,
) -> Result<(), String> {
    let expected: Vec<String> = SECRETS.iter().map(|name| prefix.name(name)).collect();
    if secrets.into_iter().eq(expected.iter().map(String::as_str)) {
        Ok(())
    } else {
        Err(format!(
            "the engine container's secrets must be exactly {expected:?}; any other secret \
             reaches the node outside the measurement"
        ))
    }
}

/// Where Tinfoil mounts a model pack granted to a container: read-only, at
/// `/tinfoil/models/<name>`, in the granted containers only (cvmimage
/// `docs/runtime-policy.md`; `ContainerModelsDir` in its boot paths).
pub const MODEL_MOUNT_ROOT: &str = "/tinfoil/models";

/// Where Tinfoil mounts what the deployment attaches (model packs and the
/// like) inside the container.
pub const TINFOIL_MOUNT_ROOT: &str = "/tinfoil";

/// Whether `kernels_dir` (`KERNELS_DIR`) names a directory of
/// the measured image: the kernels the CUDA executor loads ship in the image
/// the deployment pins, never in an attached mount.
pub fn check_kernels_dir(kernels_dir: &str) -> Result<(), String> {
    let under_mount = kernels_dir
        .strip_prefix(TINFOIL_MOUNT_ROOT)
        .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'));
    if under_mount || !is_clean_absolute_path(kernels_dir) {
        return Err(format!(
            "{} must be a clean absolute path inside the image, not under {TINFOIL_MOUNT_ROOT}",
            env::KERNELS_DIR
        ));
    }
    Ok(())
}

/// Whether `mpk` is a modelwrap artifact reference, `rootHash_hashOffset_uuid`
/// (tinfoilsh/modelwrap `modelwrap.go` `ParseRef` at e61ae511): a 64-hex
/// root hash, a decimal hash offset that fits a `u64` (`HashOffsetBytes`), and
/// a lowercase UUID (8-4-4-4-12 hex), joined by exactly two underscores.
pub fn is_artifact_ref(mpk: &str) -> bool {
    artifact_data_bytes(mpk).is_some()
}

/// The data size of a modelwrap artifact reference: its `hashOffset`, where
/// the dm-verity hash tree starts, which is the byte length of the EROFS
/// image before it (modelwrap `SPEC.md`: "the MWP data area is exactly the
/// bytes preceding the hash area"). The image is built uncompressed
/// (`wrap.go` runs `mkfs.erofs` without `-z`), so every file in the pack is
/// stored whole inside it, and this bounds the pack's file bytes from above.
/// `None` unless `mpk` is a whole reference ([`is_artifact_ref`]).
pub fn artifact_data_bytes(mpk: &str) -> Option<u64> {
    let hex = |s: &str, n: usize| {
        s.len() == n && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    };
    let parts: Vec<&str> = mpk.split('_').collect();
    let [root, offset, uuid] = parts.as_slice() else {
        return None;
    };
    let uuid_ok = {
        let groups: Vec<&str> = uuid.split('-').collect();
        groups.len() == 5 && groups.iter().zip([8, 4, 4, 4, 12]).all(|(g, n)| hex(g, n))
    };
    let ok = hex(root, 64)
        && !offset.is_empty()
        && offset.bytes().all(|b| b.is_ascii_digit())
        && uuid_ok;
    offset.parse::<u64>().ok().filter(|_| ok)
}

/// A model pack as an engine config declares it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelPack<'a> {
    pub name: &'a str,
    /// `<owner>/<name>@<revision>`.
    pub repo: Option<&'a str>,
    /// The pinned pack: `<root hash>_<size>_<id>`.
    pub mpk: Option<&'a str>,
}

/// A directory of weights the node reads, and where its files came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackUse<'a> {
    /// The variable that names `dir`, for errors.
    pub setting: &'a str,
    pub dir: &'a str,
    /// The recorded provenance: `<owner>/<name>` and a revision.
    pub repo: &'a str,
    pub revision: &'a str,
}

/// Whether the weights the node reads are verified model packs: exactly one pack for
/// each of `uses`, in their order (the model's weights, then its drafter's if it has its
/// own), each from that use's `<repo>@<revision>` and pinned by its root hash (`mpk`),
/// under a name of its own; exactly those granted to the engine container (and only it),
/// in the same order; and each use's directory inside its own pack's mount.
pub fn check_weights_packs(
    packs: &[ModelPack<'_>],
    granted: &[&str],
    uses: &[PackUse<'_>],
) -> Result<(), String> {
    if packs.len() != uses.len() {
        return Err(format!(
            "an engine deployment declares exactly one model pack for each of {:?}",
            uses.iter().map(|u| u.setting).collect::<Vec<_>>()
        ));
    }
    for (i, (pack, of)) in packs.iter().zip(uses).enumerate() {
        check_weights_pack(pack, of)?;
        if packs[..i].iter().any(|p| p.name == pack.name) {
            return Err(format!("two model packs are named {:?}", pack.name));
        }
    }
    let names: Vec<&str> = packs.iter().map(|p| p.name).collect();
    if granted != names {
        return Err(format!(
            "the engine container must be granted exactly the weights packs ({names:?})"
        ));
    }
    Ok(())
}

/// One pack of [`check_weights_packs`].
fn check_weights_pack(pack: &ModelPack<'_>, of: &PackUse<'_>) -> Result<(), String> {
    let name_ok = {
        let mut bytes = pack.name.bytes();
        bytes.next().is_some_and(|b| b.is_ascii_alphanumeric())
            && pack.name.len() <= 128
            && bytes.all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    };
    if !name_ok {
        return Err(format!(
            "model pack name {:?} is not a valid pack name",
            pack.name
        ));
    }
    let source = format!("{}@{}", of.repo, of.revision);
    if pack.repo != Some(source.as_str()) {
        return Err(format!(
            "the model pack's repo must be {source:?}, the weights' recorded provenance"
        ));
    }
    if !pack.mpk.is_some_and(is_artifact_ref) {
        return Err("the model pack must be pinned by its artifact reference \
             (`mpk: <64 hex root hash>_<offset>_<uuid>`)"
            .into());
    }
    let mount = format!("{MODEL_MOUNT_ROOT}/{}", pack.name);
    let inside = of.dir == mount
        || of
            .dir
            .strip_prefix(&format!("{mount}/"))
            .is_some_and(|rest| {
                rest.split('/')
                    .all(|part| !part.is_empty() && part != "." && part != "..")
            });
    if !inside {
        return Err(format!(
            "{} must be inside the weights pack's mount, {mount}",
            of.setting
        ));
    }
    Ok(())
}

/// The shim must expose the route that answers requests, both routes the
/// gateway probes before routing traffic, and the operator's liveness and
/// readiness probes.
pub const NODE_ROUTES: &[&str] = &[
    "/v1/responses",
    "/v1/engine/info",
    "/healthz",
    "/health/live",
    "/health/ready",
];

/// Whether a shim path pattern matches a request path, as the shim decides
/// it (cvmimage `tinfoil/cmd/shim/api.go`, `pathMatchesPattern`): an exact
/// path, or a trailing `*` matching on a segment boundary (`/v1/*` matches
/// `/v1/x`; `/v1*` matches `/v1` and `/v1/x`).
pub fn shim_path_matches(pattern: &str, path: &str) -> bool {
    match pattern.strip_suffix('*') {
        None => pattern == path,
        Some(prefix) if prefix.ends_with('/') => path.starts_with(prefix),
        Some(prefix) => {
            path == prefix
                || path
                    .strip_prefix(prefix)
                    .is_some_and(|rest| rest.starts_with('/'))
        }
    }
}

/// Whether the shim's `paths` expose exactly the node's routes: every route
/// in [`NODE_ROUTES`] matched, and every pattern matching at least one of
/// them (a wildcard such as `/*` does). An absent or empty list is refused
/// even though the shim would then forward every path: the exposure should
/// be stated, not defaulted.
pub fn check_shim_paths(paths: &[&str]) -> Result<(), String> {
    if paths.is_empty() {
        return Err("shim.paths must list the node's routes".into());
    }
    for pattern in paths {
        if !pattern.starts_with('/') || !NODE_ROUTES.iter().any(|r| shim_path_matches(pattern, r)) {
            return Err(format!(
                "shim.paths entry {pattern:?} exposes none of the node's routes {NODE_ROUTES:?}"
            ));
        }
    }
    for route in NODE_ROUTES {
        if !paths.iter().any(|p| shim_path_matches(p, route)) {
            return Err(format!("shim.paths must expose {route}"));
        }
    }
    Ok(())
}

/// The GPU counts a `cuda` deployment may attach (the config's top-level
/// `gpus`): one to eight, the range Tinfoil's validator accepts
/// (`tinfoil-config/validation.go`: `gpus must be between 0 and 8`) less the
/// zero that attaches none. The node computes on one GPU per device of its
/// architecture (device `d` on GPU `d`; [`check_fits`] holds the
/// count to at least that); any further GPU a host shape attaches is attested
/// like the others and left idle, so the count is the platform's shape to
/// choose, and what protects the deployment is that every attached GPU is
/// attested (below).
pub const CUDA_GPU_COUNTS: core::ops::RangeInclusive<u64> = 1..=8;

/// Whether a deployment's GPUs are attested on every handshake.
///
/// The attestation shim collects exactly the config's top-level `gpus` worth
/// of GPU evidence items (Tinfoil's `shimConfig.ExpectedGPUs = config.GPUs`),
/// and a pin's `expected_gpus` requires exactly that many. So:
///
/// - the `cuda` executor needs GPUs, a count in [`CUDA_GPU_COUNTS`], and a pin
///   requiring all of them, or its accelerators would go unattested (or, with
///   no `gpus`, every handshake would fail for want of evidence);
/// - the `cpu` executor attaches none and requires none: its pin asks for no
///   GPU evidence, and its image (the release's CPU image, [`check_cvm_image`])
///   refuses a config that attaches a GPU.
///
/// `gpus` and `expected_gpus` are `None` when absent; `0` reads as absent.
pub fn check_gpu_attestation(
    executor: Executor,
    gpus: Option<u64>,
    expected_gpus: Option<u64>,
) -> Result<(), String> {
    let gpus = gpus.filter(|n| *n > 0);
    let expected = expected_gpus.filter(|n| *n > 0);
    match executor {
        Executor::Cuda => match gpus {
            None => Err("the cuda executor needs the config to attach GPUs (`gpus`)".into()),
            Some(n) if !CUDA_GPU_COUNTS.contains(&n) => Err(format!(
                "`gpus: {n}` is out of range; it must be from {} to {}",
                CUDA_GPU_COUNTS.start(),
                CUDA_GPU_COUNTS.end()
            )),
            Some(n) if expected != Some(n) => Err(format!(
                "the config attaches {n} GPUs, so expected_gpus must be {n} (the shim collects \
                 exactly that many evidence items)"
            )),
            Some(_) => Ok(()),
        },
        Executor::Cpu => {
            if gpus.is_some() || expected.is_some() {
                Err(
                    "the cpu executor attaches no GPUs and requires no GPU evidence \
                     (`gpus` and expected_gpus absent or 0)"
                        .into(),
                )
            } else {
                Ok(())
            }
        }
    }
}

/// The platform release a config's `cvm-version` selects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CvmVersion<'a> {
    /// The bare version (`0.15.0`; no leading `v`).
    pub version: &'a str,
    /// The release manifest's SHA-256, lowercase hex, when the config pins it
    /// inline (`0.15.0@sha256:<hex>`).
    pub manifest_sha256: Option<&'a str>,
}

/// Why a `cvm-version` value is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CvmVersionError {
    /// The version is empty or starts with `v`.
    NotBare,
    /// Something follows `@` other than `sha256:` and 64 lowercase hex
    /// digits.
    MalformedPin,
}

impl core::fmt::Display for CvmVersionError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::NotBare => "cvm-version must be a bare version such as 0.15.0",
            Self::MalformedPin => {
                "malformed cvm-version pin: expected VERSION@sha256:<64 lowercase hex>"
            }
        })
    }
}

/// Parse a config's `cvm-version`: a bare version, optionally followed by
/// exactly one `@sha256:<64 lowercase hex>` release-manifest pin.
pub fn parse_cvm_version(raw: &str) -> Result<CvmVersion<'_>, CvmVersionError> {
    let (version, manifest_sha256) = match raw.split_once('@') {
        None => (raw, None),
        Some((version, pin)) => {
            let hex = pin
                .strip_prefix("sha256:")
                .filter(|h| {
                    h.len() == 64 && h.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
                })
                .ok_or(CvmVersionError::MalformedPin)?;
            (version, Some(hex))
        }
    };
    if version.is_empty() || version.starts_with('v') {
        return Err(CvmVersionError::NotBare);
    }
    Ok(CvmVersion {
        version,
        manifest_sha256,
    })
}

/// The build tag that names a platform release's GPU image
/// (`0.15.3-rc.1+gpu`).
pub const GPU_IMAGE_TAG: &str = "gpu";

/// Whether a `cvm-version` names the image its executor needs.
///
/// Each platform release publishes two images, the CPU image (`X`) and the
/// GPU image (`X+gpu`), each as one IGVM file per TEE ([`Tee`]) with its own
/// launch measurement. Only the GPU image carries the NVIDIA driver, and its
/// measured boot opens the GPUs to work only after it has checked their
/// device IDs and NVIDIA's local verifier has passed for exactly `gpus` of
/// them (cvmimage `tinfoil/cmd/boot/gpu.go`, `gpuattest.go`); the CPU image
/// refuses a config that attaches any (`tinfoil/cmd/boot/gpu_disabled.go`).
/// So the `cuda` executor needs `X+gpu`, and the `cpu` executor, which
/// attaches no GPUs ([`check_gpu_attestation`]), needs the plain `X`, with no
/// build tag, whichever TEE either runs in.
pub fn check_cvm_image(executor: Executor, release: &CvmVersion<'_>) -> Result<(), String> {
    let tag = release.version.split_once('+').map(|(_, tag)| tag);
    match (executor, tag) {
        (Executor::Cuda, Some(GPU_IMAGE_TAG)) | (Executor::Cpu, None) => Ok(()),
        (Executor::Cuda, _) => Err(format!(
            "cvm-version {:?} is not a GPU image; the cuda executor runs on the release's \
             `+{GPU_IMAGE_TAG}` image (VERSION+{GPU_IMAGE_TAG}@sha256:<its manifest>), whose \
             measured boot attests the GPUs before opening them",
            release.version
        )),
        (Executor::Cpu, Some(_)) => Err(format!(
            "cvm-version {:?} names a tagged image; the cpu executor runs on the release's \
             plain CPU image",
            release.version
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_deployments_gpus_are_attested_exactly() {
        use Executor::{Cpu, Cuda};
        for n in 1..=8 {
            assert!(check_gpu_attestation(Cuda, Some(n), Some(n)).is_ok(), "{n}");
        }
        assert!(check_gpu_attestation(Cpu, None, None).is_ok());
        assert!(check_gpu_attestation(Cpu, Some(0), Some(0)).is_ok());
        for (executor, gpus, expected) in [
            (Cuda, None, Some(4)),
            (Cuda, None, None),
            (Cuda, Some(0), Some(8)),
            (Cuda, Some(9), Some(9)),
            (Cuda, Some(8), Some(4)),
            (Cuda, Some(8), None),
            (Cuda, Some(8), Some(0)),
            (Cpu, Some(8), Some(8)),
            (Cpu, None, Some(1)),
        ] {
            assert!(
                check_gpu_attestation(executor, gpus, expected).is_err(),
                "{executor:?} gpus={gpus:?} expected={expected:?}"
            );
        }
    }

    #[test]
    fn each_executor_runs_on_its_own_image() {
        use Executor::{Cpu, Cuda};
        let pin = "ab".repeat(32);
        let check =
            |executor, raw: &str| check_cvm_image(executor, &parse_cvm_version(raw).unwrap());
        for raw in [
            "0.15.3-rc.1+gpu".to_string(),
            format!("0.15.3-rc.1+gpu@sha256:{pin}"),
            "0.16.0+gpu".to_string(),
        ] {
            assert!(check(Cuda, &raw).is_ok(), "{raw}");
            assert!(check(Cpu, &raw).unwrap_err().contains("cpu"), "{raw}");
        }
        for raw in [
            "0.15.3-rc.1".to_string(),
            format!("0.15.3-rc.1@sha256:{pin}"),
        ] {
            assert!(check(Cpu, &raw).is_ok(), "{raw}");
            assert!(check(Cuda, &raw).unwrap_err().contains("+gpu"), "{raw}");
        }
        // Only the exact tag names the GPU image.
        for raw in [
            "0.15.3-rc.1+GPU",
            "0.15.3-rc.1+gpu2",
            "0.15.3-rc.1+gpu+gpu",
            "0.15.3-rc.1+",
            "0.15.3-rc.1-gpu",
        ] {
            assert!(check(Cuda, raw).is_err(), "{raw}");
        }
        for raw in ["0.15.3-rc.1+GPU", "0.15.3-rc.1+", "0.15.3+cpu"] {
            assert!(check(Cpu, raw).is_err(), "{raw}");
        }
    }

    #[test]
    fn an_artifact_ref_gives_its_data_size() {
        let root = "d".repeat(64);
        let uuid = "3892cd2f-a06e-5aee-8276-93140b9f06ec";
        assert_eq!(
            artifact_data_bytes(&format!("{root}_17419419648_{uuid}")),
            Some(17_419_419_648)
        );
        assert_eq!(artifact_data_bytes(&format!("{root}_+5_{uuid}")), None);
        assert_eq!(artifact_data_bytes(&format!("{root}_5_{uuid}x")), None);
    }

    #[test]
    fn kernels_come_from_the_image() {
        assert!(check_kernels_dir("/opt/eidola/kernels").is_ok());
        assert!(check_kernels_dir("/tinfoilx/kernels").is_ok());
        for bad in [
            "/tinfoil",
            "/tinfoil/models/weights/kernels",
            "/tinfoil/kernels",
            "/",
            "",
            "kernels",
            "/opt/../tinfoil/kernels",
            "/opt//kernels",
            "/opt/./kernels",
            "/opt/kernels/",
        ] {
            assert!(check_kernels_dir(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn an_artifact_ref_is_modelwraps() {
        let root = "d".repeat(64);
        let uuid = "3892cd2f-a06e-5aee-8276-93140b9f06ec";
        assert!(is_artifact_ref(&format!("{root}_17419419648_{uuid}")));
        assert!(is_artifact_ref(&format!("{root}_0_{uuid}")));
        for bad in [
            root.clone(),
            format!("{root}_garbage"),
            format!("{root}_x_{uuid}"),
            format!("{root}__{uuid}"),
            format!("{root}_99999999999999999999_{uuid}"),
            format!("{root}_1_{}", uuid.to_uppercase()),
            format!("{root}_1_{uuid}_extra"),
            format!("{}_1_{uuid}", "D".repeat(64)),
            format!("{root}_1_3892cd2fa06e5aee827693140b9f06ec"),
        ] {
            assert!(!is_artifact_ref(&bad), "{bad}");
        }
    }

    #[test]
    fn path_components_are_safe() {
        for good in ["mimo-v2", "tdx-8x.h200", "0a_b"] {
            assert!(is_safe_component(good), "{good}");
        }
        for bad in [
            "",
            "Upper",
            "has space",
            ".hidden",
            "-dash",
            "a/b",
            "..",
            "é",
        ] {
            assert!(!is_safe_component(bad), "{bad:?}");
        }
    }

    #[test]
    fn container_gpu_access_follows_the_executor() {
        use Executor::{Cpu, Cuda};
        assert!(check_container_gpu_access(Cuda, Some("nvidia"), Some("all")).is_ok());
        assert!(check_container_gpu_access(Cpu, None, None).is_ok());
        for (executor, runtime, gpus) in [
            (Cuda, None, None),
            (Cuda, Some("nvidia"), None),
            (Cuda, Some("nvidia"), Some("1")),
            (Cuda, Some("nvidia"), Some("0,1")),
            (Cuda, Some("runc"), Some("all")),
            (Cpu, Some("nvidia"), None),
            (Cpu, None, Some("all")),
        ] {
            assert!(check_container_gpu_access(executor, runtime, gpus).is_err());
        }
    }

    #[test]
    fn the_gateway_token_shape() {
        assert!(is_gateway_token("dev-gateway-token"));
        assert!(is_gateway_token(&"a".repeat(GATEWAY_TOKEN_MAX_LEN)));
        for bad in [
            "short".to_string(),
            "has a space in it".to_string(),
            "line\nbreak-token-xx".to_string(),
            "non-ascii-tøken-xx".to_string(),
            "a".repeat(GATEWAY_TOKEN_MAX_LEN + 1),
        ] {
            assert!(!is_gateway_token(&bad), "{bad:?}");
        }
    }

    #[test]
    fn the_secrets_are_the_gateway_token_and_the_telemetry_endpoint() {
        let prefix = Env::with_prefix("ENGINE_").unwrap();
        let all = [
            "ENGINE_GATEWAY_TOKEN",
            "ENGINE_OTEL_EXPORTER_OTLP_ENDPOINT",
            "ENGINE_OTEL_EXPORTER_OTLP_HEADERS",
        ];
        assert!(check_secrets(&prefix, all).is_ok());
        assert!(check_secrets(&prefix, []).is_err());
        assert!(check_secrets(&prefix, ["ENGINE_GATEWAY_TOKEN"]).is_err());
        assert!(check_secrets(&prefix, all.map(|s| &s["ENGINE_".len()..])).is_err());
        assert!(check_secrets(&prefix, all.iter().copied().chain(["ENGINE_RUST_LOG"])).is_err());
        assert!(check_secrets(&prefix, all.iter().copied().chain([all[0]])).is_err());
        let err = check_secrets(&prefix, []).unwrap_err();
        assert!(err.contains(&format!("{all:?}")), "{err}");
    }

    #[test]
    fn shim_paths_match_as_the_shim_matches() {
        assert!(shim_path_matches("/v1/responses", "/v1/responses"));
        assert!(!shim_path_matches("/v1/responses", "/v1/responses/x"));
        assert!(shim_path_matches("/*", "/healthz"));
        assert!(shim_path_matches("/v1/*", "/v1/engine/info"));
        assert!(!shim_path_matches("/v1/*", "/v1"));
        assert!(shim_path_matches("/v1*", "/v1"));
        assert!(shim_path_matches("/v1*", "/v1/x"));
        assert!(!shim_path_matches("/v1*", "/v10"));

        assert!(check_shim_paths(&["/*"]).is_ok());
        assert!(check_shim_paths(&["/v1/*", "/healthz", "/health/*"]).is_ok());
        for route in NODE_ROUTES {
            let partial: Vec<_> = NODE_ROUTES.iter().copied().filter(|r| r != route).collect();
            assert_eq!(
                check_shim_paths(&partial).unwrap_err(),
                format!("shim.paths must expose {route}")
            );
        }
        assert!(check_shim_paths(NODE_ROUTES).is_ok());
        assert!(check_shim_paths(&[]).is_err());
        assert!(check_shim_paths(&["/v1/responses"]).is_err());
        assert!(check_shim_paths(&["/*", "/admin"]).is_err());
        assert!(check_shim_paths(&["v1/*", "/healthz", "/health/*"]).is_err());
    }

    #[test]
    fn the_weights_are_the_granted_pinned_pack() {
        let mpk = format!(
            "{}_17419419648_3892cd2f-a06e-5aee-8276-93140b9f06ec",
            "d".repeat(64)
        );
        let pack = ModelPack {
            name: "weights",
            repo: Some("o/m@4444"),
            mpk: Some(&mpk),
        };
        let ok = |packs: &[ModelPack<'_>], granted: &[&str], dir: &str| {
            let of = PackUse {
                setting: "WEIGHTS_DIR",
                dir,
                repo: "o/m",
                revision: "4444",
            };
            check_weights_packs(packs, granted, &[of])
        };
        assert!(ok(&[pack], &["weights"], "/tinfoil/models/weights").is_ok());
        assert!(ok(&[pack], &["weights"], "/tinfoil/models/weights/original").is_ok());
        assert!(ok(&[], &[], "/tinfoil/models/weights").is_err());
        assert!(ok(&[pack, pack], &["weights"], "/tinfoil/models/weights").is_err());
        assert!(ok(&[pack], &[], "/tinfoil/models/weights").is_err());
        assert!(ok(&[pack], &["other"], "/tinfoil/models/weights").is_err());
        for dir in [
            "/weights",
            "/tinfoil/models/weightsx",
            "/tinfoil/models/weights/../x",
            "/tinfoil/models/weights//x",
        ] {
            assert!(ok(&[pack], &["weights"], dir).is_err(), "{dir}");
        }
        let other_repo = ModelPack {
            repo: Some("o/m@5555"),
            ..pack
        };
        assert!(ok(&[other_repo], &["weights"], "/tinfoil/models/weights").is_err());
        let unpinned = ModelPack { mpk: None, ..pack };
        assert!(ok(&[unpinned], &["weights"], "/tinfoil/models/weights").is_err());
    }

    /// A drafter's pack stands beside the model's: its own name, source and mount, in
    /// the same order everywhere, and neither may stand in for the other.
    #[test]
    fn a_drafters_pack_stands_beside_the_models() {
        let mpk = format!(
            "{}_1000_3892cd2f-a06e-5aee-8276-93140b9f06ec",
            "d".repeat(64)
        );
        let pack = |name, repo| ModelPack {
            name,
            repo: Some(repo),
            mpk: Some(&mpk),
        };
        let (model, drafter) = (pack("weights", "o/m@4444"), pack("drafter", "o/d@5555"));
        let of = |setting, dir, repo, revision| PackUse {
            setting,
            dir,
            repo,
            revision,
        };
        let model_use = of("WEIGHTS_DIR", "/tinfoil/models/weights", "o/m", "4444");
        let drafter_use = of("DRAFTER_DIR", "/tinfoil/models/drafter", "o/d", "5555");
        let uses = [model_use, drafter_use];
        let both = ["weights", "drafter"];
        check_weights_packs(&[model, drafter], &both, &uses).unwrap();
        // A pack too few or too many, out of order, or granted otherwise.
        assert!(check_weights_packs(&[model], &both[..1], &uses).is_err());
        assert!(check_weights_packs(&[model, drafter], &both, &uses[..1]).is_err());
        assert!(check_weights_packs(&[drafter, model], &["drafter", "weights"], &uses).is_err());
        assert!(check_weights_packs(&[model, drafter], &both[..1], &uses).is_err());
        assert!(check_weights_packs(&[model, drafter], &["drafter", "weights"], &uses).is_err());
        // Read from the model's mount, or under its name.
        let inside = PackUse {
            dir: "/tinfoil/models/weights/drafter",
            ..drafter_use
        };
        let err = check_weights_packs(&[model, drafter], &both, &[model_use, inside]).unwrap_err();
        assert!(err.contains("DRAFTER_DIR must be inside"), "{err}");
        let same = pack("weights", "o/d@5555");
        let at = PackUse {
            dir: "/tinfoil/models/weights",
            ..drafter_use
        };
        let names = ["weights", "weights"];
        let err = check_weights_packs(&[model, same], &names, &[model_use, at]).unwrap_err();
        assert!(err.contains("two model packs are named"), "{err}");
    }

    #[test]
    fn cvm_version_is_bare_with_at_most_one_inline_pin() {
        let pin = "ab".repeat(32);
        assert_eq!(
            parse_cvm_version("0.15.0"),
            Ok(CvmVersion {
                version: "0.15.0",
                manifest_sha256: None
            })
        );
        assert_eq!(
            parse_cvm_version(&format!("0.15.0@sha256:{pin}"))
                .unwrap()
                .manifest_sha256,
            Some(pin.as_str())
        );
        for (bad, error) in [
            ("".to_string(), CvmVersionError::NotBare),
            ("v0.15.0".to_string(), CvmVersionError::NotBare),
            (format!("@sha256:{pin}"), CvmVersionError::NotBare),
            (
                "0.15.0@sha256:AB".to_string(),
                CvmVersionError::MalformedPin,
            ),
            (
                format!("0.15.0@sha256:{}", pin.to_uppercase()),
                CvmVersionError::MalformedPin,
            ),
            (
                format!("0.15.0@sha512:{pin}"),
                CvmVersionError::MalformedPin,
            ),
            (
                format!("0.15.0@sha256:{pin}@sha256:{pin}"),
                CvmVersionError::MalformedPin,
            ),
            (
                format!("0.15.0@sha256:{pin}x"),
                CvmVersionError::MalformedPin,
            ),
        ] {
            assert_eq!(parse_cvm_version(&bad), Err(error), "{bad:?}");
        }
    }
}
