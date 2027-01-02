//! One engine deployment, checked whole: its committed `tinfoil-config.yml`
//! and its `deployment.json` sidecar.
//!
//! [`check_deployment`] is the single check both readers of a deployment run:
//! the gateway's build, before it accepts a pin for the deployment, and
//! `measure-enclave`, before it emits one. Every rule this module states
//! (the key allow-list, the one digest-pinned container, the measured env,
//! the shim, the weights pack, the platform image, GPU attestation, the
//! node's own GPU confidential-computing check, and which TEE the pin is for)
//! is applied here and nowhere else, so the two cannot drift. What is left to
//! each caller is what only it has: the gateway compares the pin it is given
//! with the returned [`Deployment`], and the measurer computes the launch
//! identity from the platform release.
//!
//! Nothing here holds the deployment's sizing (the VM's `cpus` and `memory`,
//! the GPU it runs on, KV budgets against either) to anything: the platform
//! does not attest the machine's size, so a pin rule about it would assure
//! nothing, and a node sized wrongly refuses to boot or serves less, which is
//! a matter of liveness. The sizing aids beside this module
//! ([`super::check_fits`]) say whether a sizing fits, for whoever writes one.
//!
//! Behind this crate's `deployment` feature, which adds `serde_yaml` only to
//! the consumers that enable it.

use std::collections::BTreeMap;

use super::{
    Architecture, CacheConfig, Executor, ExecutorSettings, GpuCc, MeasuredConfig, ModelPack,
    PackUse, Tee, WeightsStorage, check_container_gpu_access, check_cvm_image, check_drafter,
    check_env_names, check_gpu_attestation, check_kernels_dir, check_secrets, check_shim_paths,
    check_weights_packs, deployment_env, env, is_safe_component, parse_cvm_version, parse_measured,
};
use crate::env::Env;

/// The image every engine deployment runs, pinned by digest.
pub const ENGINE_IMAGE_PREFIX: &str = "ghcr.io/eidola-ai/eidola-server-engine@sha256:";

/// The model-pack layouts (Tinfoil's `ModelSpec.Schema`) a weights pack may
/// declare: the pack's root hash depends on the layout it was built with, so
/// the layout is stated, never defaulted.
pub const PACK_SCHEMAS: &[u64] = &[1, 2];

/// A deployment that passed every rule.
#[derive(Clone, Debug, PartialEq)]
pub struct Deployment {
    /// The config's `cvm-version`, as written (with its inline manifest pin).
    pub cvm_version: String,
    /// The prefix the config's env declares, which every name in it carries.
    pub env: Env,
    /// The node's measured configuration.
    pub measured: MeasuredConfig,
    /// The architecture of the weights it serves (implemented, so its shape
    /// is known).
    pub architecture: Architecture,
    /// The weights' provenance: `<owner>/<name>` and a 40-hex revision.
    pub weights_repo: String,
    pub weights_revision: String,
    /// The same of a drafter that is a model of its own. It is no part of
    /// [`Deployment::model_identity`]: it changes how fast the model answers, never what.
    pub drafter: Option<Provenance>,
    /// The GPU evidence items a pin must require, if any.
    pub expected_gpus: Option<u64>,
    /// The TEE the deployment is pinned on, and what that pin needs beyond
    /// the release and the config.
    pub platform: DeploymentPlatform,
}

/// Where weight files came from: `<owner>/<name>` and a 40-hex revision.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Provenance {
    pub repo: String,
    pub revision: String,
}

/// The TEE a deployment is pinned on, as its sidecar states it. Both are
/// pinned in the IGVM launch model, from the image its `cvm-version` names
/// and the config's hash (HOST_DATA on SEV-SNP, MRCONFIGID on TDX); they
/// differ in what pins the machine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeploymentPlatform {
    /// AMD SEV-SNP: the launch digest, HOST_DATA and the image's guest
    /// policy, as the gateway itself is pinned for clients; the processor's
    /// generation, chain and TCB floor are the attesting client's
    /// (`tinfoil_verifier`'s SEV-SNP path), and no chip is named.
    SevSnp,
    /// Intel TDX: MRTD and MRCONFIGID, under the machine policy and PPID
    /// allowlist derived from the platform endorsements these name.
    Tdx(TdxMachines),
}

impl DeploymentPlatform {
    /// Which TEE this is.
    pub fn tee(&self) -> Tee {
        match self {
            DeploymentPlatform::SevSnp => Tee::SevSnp,
            DeploymentPlatform::Tdx(_) => Tee::Tdx,
        }
    }

    /// The TDX machines, for a TDX deployment.
    pub fn tdx(&self) -> Option<&TdxMachines> {
        match self {
            DeploymentPlatform::Tdx(machines) => Some(machines),
            DeploymentPlatform::SevSnp => None,
        }
    }
}

/// The machines a TDX deployment runs on: one policy of a platform
/// endorsements release, which gives the machine policy and the machines'
/// PPIDs, plus the PCK platform flags the endorsements do not carry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TdxMachines {
    /// The release tag, `platform-vX.Y.Z`.
    pub release: String,
    /// The SHA-256 of the release's endorsements file (lowercase hex).
    pub sha256: String,
    /// The endorsements' policy name, e.g. `tdx-b300-prod`.
    pub policy: String,
    pub dynamic_platform: PckFlag,
    pub cached_keys: PckFlag,
    pub smt_enabled: PckFlag,
}

/// Where the platform provider's platform endorsements are vendored,
/// relative to the workspace root: one directory per release tag.
pub const PLATFORM_ENDORSEMENTS_ROOT: &str = "releases/trust/platform-endorsements";

/// The committed Sigstore trusted root the endorsements' attestation is
/// verified against.
pub const SIGSTORE_TRUSTED_ROOT: &str = "releases/trust/sigstore-trusted-root.json";

/// The vendored files of release `tag`: `(endorsements, Sigstore bundle)`,
/// relative to the workspace root. `tag` must satisfy
/// [`crate::platform_release::is_tag`].
pub fn platform_endorsement_files(tag: &str) -> (String, String) {
    (
        format!("{PLATFORM_ENDORSEMENTS_ROOT}/{tag}/platform-endorsements.json"),
        format!("{PLATFORM_ENDORSEMENTS_ROOT}/{tag}/attestation.sigstore.json"),
    )
}

/// Where the platform provider's release manifests are vendored, relative to
/// the workspace root: one directory per release tag, holding the manifest of
/// each of its images that a committed engine config pins.
pub const CVM_RELEASES_ROOT: &str = "releases/trust/cvm-releases";

/// The vendored release manifest a config's `cvm-version` pins:
/// `releases/trust/cvm-releases/v<tag>/tinfoil-inference-v<version>-manifest.json`,
/// where `<version>` is the config's (`0.15.3-rc.1+gpu`) and `<tag>` the
/// release it belongs to (`0.15.3-rc.1`), as the provider names the asset.
pub fn release_manifest_file(cvm_version: &str) -> Result<String, String> {
    let release = parse_cvm_version(cvm_version).map_err(|e| e.to_string())?;
    let version = release.version;
    // The version becomes a path component: a release version's characters,
    // and nothing that could leave the directory.
    if !version.starts_with(|c: char| c.is_ascii_digit())
        || !version
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'+'))
    {
        return Err(format!(
            "cvm-version {version:?} is not a release version ([0-9][0-9A-Za-z.+-]*)"
        ));
    }
    let tag = version.split_once('+').map_or(version, |(tag, _)| tag);
    Ok(format!(
        "{CVM_RELEASES_ROOT}/v{tag}/tinfoil-inference-v{version}-manifest.json"
    ))
}

/// What a platform release manifest states about the images it publishes:
/// each release image comes as one IGVM file per TEE, each with its own
/// launch measurement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReleaseLaunch {
    /// The release the manifest describes, as it states it (`v0.15.3-rc.1+gpu`).
    pub version: String,
    /// The SEV-SNP image: `igvm.snp`, and its launch digest
    /// (`igvm.snp_launch.measurement`).
    pub sev_snp: ReleaseImage,
    /// The TDX image: `igvm.tdx`, and its MRTD (`igvm.tdx_launch.mrtd`).
    pub tdx: ReleaseImage,
}

/// One TEE's IGVM image of a release.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReleaseImage {
    /// SHA-256 of the IGVM image (lowercase hex).
    pub igvm_sha256: String,
    /// The launch measurement the release states for it (lowercase hex, 48
    /// bytes): the SEV-SNP launch digest, or the TDX MRTD.
    pub measurement: String,
}

impl ReleaseLaunch {
    /// The image of `tee`.
    pub fn image(&self, tee: Tee) -> &ReleaseImage {
        match tee {
            Tee::SevSnp => &self.sev_snp,
            Tee::Tdx => &self.tdx,
        }
    }
}

/// The members of a release manifest read here; the rest (the kernel
/// command line, disk hashes) is not.
#[derive(serde::Deserialize)]
struct ReleaseManifestFile {
    version: String,
    igvm: ReleaseIgvm,
}

#[derive(serde::Deserialize)]
struct ReleaseIgvm {
    format_version: u32,
    snp: String,
    tdx: String,
    snp_launch: ReleaseSnpLaunchFile,
    tdx_launch: ReleaseTdxLaunchFile,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ReleaseSnpLaunchFile {
    measurement: String,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ReleaseTdxLaunchFile {
    mrtd: String,
    rtmr0: String,
    rtmr1: String,
    rtmr2: String,
    rtmr3: String,
}

/// Read a release manifest's launch statements, in the launch model the
/// measurement implements: `igvm.format_version` 1, both images' hashes and
/// measurements lowercase hex at their widths, and RTMR0–RTMR3 zero (no
/// measured boot after launch).
pub fn read_release_manifest(manifest: &[u8]) -> Result<ReleaseLaunch, String> {
    let file: ReleaseManifestFile =
        serde_json::from_slice(manifest).map_err(|e| format!("parsing release manifest: {e}"))?;
    if file.igvm.format_version != 1 {
        return Err(format!(
            "release manifest igvm.format_version {} is not supported",
            file.igvm.format_version
        ));
    }
    let launch = &file.igvm.tdx_launch;
    let zero = "00".repeat(48);
    for (name, value) in [
        ("rtmr0", &launch.rtmr0),
        ("rtmr1", &launch.rtmr1),
        ("rtmr2", &launch.rtmr2),
        ("rtmr3", &launch.rtmr3),
    ] {
        if *value != zero {
            return Err(format!(
                "release states a non-zero TDX {name}; it is not an IGVM-model release"
            ));
        }
    }
    for (name, value, bytes) in [
        ("igvm.snp", &file.igvm.snp, 32),
        ("igvm.tdx", &file.igvm.tdx, 32),
        (
            "igvm.snp_launch.measurement",
            &file.igvm.snp_launch.measurement,
            48,
        ),
        ("igvm.tdx_launch.mrtd", &launch.mrtd, 48),
    ] {
        if !is_lower_hex(value, bytes) {
            return Err(format!(
                "release manifest {name} must be {} lowercase hex digits",
                bytes * 2
            ));
        }
    }
    Ok(ReleaseLaunch {
        version: file.version,
        sev_snp: ReleaseImage {
            igvm_sha256: file.igvm.snp,
            measurement: file.igvm.snp_launch.measurement,
        },
        tdx: ReleaseImage {
            igvm_sha256: file.igvm.tdx,
            measurement: launch.mrtd.clone(),
        },
    })
}

/// Check the vendored release manifest a config's `cvm-version` pins inline
/// (`manifest`, read from [`release_manifest_file`]): it hashes to that pin,
/// describes that release, and is read by [`read_release_manifest`].
pub fn check_release_manifest(cvm_version: &str, manifest: &[u8]) -> Result<ReleaseLaunch, String> {
    use sha2::Digest as _;
    let release = parse_cvm_version(cvm_version).map_err(|e| e.to_string())?;
    let pinned = release.manifest_sha256.ok_or_else(|| {
        format!("cvm-version {cvm_version:?} does not pin its release manifest inline")
    })?;
    let actual: String = sha2::Sha256::digest(manifest)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    if actual != pinned {
        return Err(format!(
            "release manifest SHA-256 is {actual}, not the pinned {pinned}"
        ));
    }
    let launch = read_release_manifest(manifest)?;
    if launch.version != format!("v{}", release.version) {
        return Err(format!(
            "config selects cvm-version {}, but the release manifest is {}",
            release.version, launch.version
        ));
    }
    Ok(launch)
}

/// Check one deployment: its config (`config_path`, read as `config`) and
/// its sidecar (`sidecar_path`, read as `sidecar`). Errors name the file and
/// the rule, never a secret.
///
/// The config's env declares the prefix the node reads it under
/// (`EIDOLA_ENV_PREFIX`, required: [`deployment_env`]), and every other name
/// in it, and its secret, is read under that prefix.
///
/// A deployment is identified by the weights it serves: its node's model id
/// (`MODEL_ID`) must be its weights hash (`WEIGHTS_SHA256`), so the name a
/// request reaches the node under is the hash the gateway resolved it to, and
/// nothing else.
pub fn check_deployment(
    config_path: &str,
    config: &[u8],
    sidecar_path: &str,
    sidecar: &[u8],
) -> Result<Deployment, String> {
    let c = EngineConfig::parse(config, config_path)?;
    let at = config_path;

    // The prefix the env is read under, then the whole measured environment,
    // read by the node's own boot grammar under it, and nothing else in it.
    let lookup = |name: &str| c.env.get(name).cloned();
    let prefix = deployment_env(&lookup).map_err(|e| format!("{at}: {e}"))?;
    let n = |name: &str| prefix.name(name);
    let measured = parse_measured(&prefix, &lookup)
        .map_err(|e| format!("{at}: the node would refuse this env: {e}"))?;
    for token in [n(env::GATEWAY_TOKEN), env::GATEWAY_TOKEN.to_string()] {
        if c.env.contains_key(&token) {
            return Err(format!(
                "{at}: {token} must not be a measured environment value"
            ));
        }
    }
    check_env_names(&prefix, c.env.keys().map(String::as_str)).map_err(|e| format!("{at}: {e}"))?;
    // Either executor may be pinned. The CUDA executor's kernels come from
    // the measured image, and the node's own check of its GPUs'
    // confidential-computing mode is on in every pinned deployment; skipping
    // it is for development boots only. The CPU executor attaches no GPU
    // (below), and the node scrubs the host memory it computes in as it
    // frees it (`eidola-server-engine`'s zeroing allocator).
    if let ExecutorSettings::Cuda {
        kernels_dir,
        gpu_cc,
        ..
    } = &measured.executor
    {
        check_kernels_dir(kernels_dir).map_err(|e| format!("{at}: {e}"))?;
        if *gpu_cc != GpuCc::Required {
            return Err(format!(
                "{at}: {} is {:?}, but a pinned deployment must be \"required\"",
                n(env::GPU_CC),
                gpu_cc.as_str()
            ));
        }
    }
    // The platform image the executor needs: the release's GPU image for
    // `cuda`, its plain image for `cpu`.
    let release = parse_cvm_version(&c.cvm_version).map_err(|e| format!("{at}: {e}"))?;
    check_cvm_image(measured.executor.kind(), &release).map_err(|e| format!("{at}: {e}"))?;
    if measured.model_id != measured.weights_sha256 {
        return Err(format!(
            "{at}: {} is {:?}, but a pinned node is named by its weights hash, {} ({})",
            n(env::MODEL_ID),
            measured.model_id,
            n(env::WEIGHTS_SHA256),
            measured.weights_sha256
        ));
    }
    if measured.weights_storage != WeightsStorage::VerifiedReadonly {
        return Err(format!(
            "{at}: {} is {:?}, but a pinned deployment must be \"verified-readonly\"",
            n(env::WEIGHTS_STORAGE),
            measured.weights_storage.as_str()
        ));
    }

    // The shim reaches the node and exposes exactly its routes.
    if u64::from(measured.bind_addr.port()) != c.shim_upstream_port {
        return Err(format!(
            "{at}: shim.upstream-port is {}, but {} listens on port {}",
            c.shim_upstream_port,
            n(env::BIND_ADDR),
            measured.bind_addr.port()
        ));
    }
    if !measured.bind_addr.ip().is_unspecified() {
        return Err(format!(
            "{at}: {} must listen on every interface (0.0.0.0 or [::]) for the shim to reach \
             it",
            n(env::BIND_ADDR)
        ));
    }
    check_shim_paths(&c.shim_paths.iter().map(String::as_str).collect::<Vec<_>>())
        .map_err(|e| format!("{at}: {e}"))?;

    // The secrets: the gateway's token and where telemetry goes.
    check_secrets(&prefix, c.secrets.iter().map(String::as_str))
        .map_err(|e| format!("{at}: {e}"))?;

    // The sidecar, and the weights it records.
    let side = Sidecar::parse(sidecar, sidecar_path)?;
    check_draft_width(
        &n(env::DRAFT_TOKENS),
        side.architecture,
        measured.executor.kind(),
        measured.sizing.draft_tokens,
    )
    .map_err(|e| format!("{at}: {e}"))?;
    if measured.draft_steps.is_some() && !side.architecture.draft_follows_load() {
        return Err(format!(
            "{at}: {} is set, but {} drafts one width whatever the load",
            n(env::DRAFT_STEPS),
            side.architecture
        ));
    }
    let drafter_dir = n(env::DRAFTER_DIR);
    check_drafter(
        &drafter_dir,
        side.architecture,
        measured.sizing.draft_tokens,
        measured.drafter.as_ref(),
    )
    .map_err(|e| format!("{at}: {e}"))?;
    let weights_dir = n(env::WEIGHTS_DIR);
    let uses = pack_uses(&weights_dir, &drafter_dir, &measured, &side)
        .map_err(|e| format!("{sidecar_path}: {e}"))?;
    let packs: Vec<ModelPack<'_>> = c
        .packs
        .iter()
        .map(|p| ModelPack {
            name: &p.name,
            repo: p.repo.as_deref(),
            mpk: p.mpk.as_deref(),
        })
        .collect();
    check_weights_packs(
        &packs,
        &c.granted.iter().map(String::as_str).collect::<Vec<_>>(),
        &uses,
    )
    .map_err(|e| format!("{at}: {e}"))?;

    // GPUs: attested exactly, and the container's access matching its executor.
    check_gpu_attestation(measured.executor.kind(), c.gpus, side.expected_gpus)
        .map_err(|e| format!("{at}: {e}"))?;
    check_container_gpu_access(
        measured.executor.kind(),
        c.runtime.as_deref(),
        c.container_gpus.as_deref(),
    )
    .map_err(|e| format!("{at}: {e}"))?;

    Ok(Deployment {
        cvm_version: c.cvm_version,
        env: prefix,
        measured,
        architecture: side.architecture,
        weights_repo: side.weights.repo,
        weights_revision: side.weights.revision,
        drafter: side.drafter,
        expected_gpus: side.expected_gpus,
        platform: side.platform,
    })
}

/// The directories of weights the node reads, each with its recorded provenance: the
/// model's, and its drafter's where the environment names one. The sidecar records a
/// drafter exactly then.
fn pack_uses<'a>(
    weights_dir: &'a str,
    drafter_dir: &'a str,
    measured: &'a MeasuredConfig,
    side: &'a Sidecar,
) -> Result<Vec<PackUse<'a>>, String> {
    let of = |setting: &'a str, dir: &'a str, from: &'a Provenance| PackUse {
        setting,
        dir,
        repo: &from.repo,
        revision: &from.revision,
    };
    let mut uses = vec![of(weights_dir, &measured.weights_dir, &side.weights)];
    match (&measured.drafter, &side.drafter) {
        (None, None) => {}
        (Some(drafter), Some(from)) => uses.push(of(drafter_dir, &drafter.dir, from)),
        (Some(_), None) => {
            return Err(format!(
                "records no `drafter`, but {drafter_dir} names a drafter's weights"
            ));
        }
        (None, Some(_)) => {
            return Err(format!(
                "records a `drafter`, but {drafter_dir} names no weights of one"
            ));
        }
    }
    Ok(uses)
}

/// A deployment drafts no wider than its own architecture can
/// ([`Architecture::max_draft_tokens`]): the boot grammar, which does not know
/// the architecture, holds `setting` only to the widest of any.
fn check_draft_width(
    setting: &str,
    architecture: Architecture,
    executor: Executor,
    draft_tokens: u32,
) -> Result<(), String> {
    let widest = architecture.max_draft_tokens(executor);
    if draft_tokens > widest {
        return Err(format!(
            "{setting} is {draft_tokens}, but {architecture} drafts at most {widest} with the \
             {} executor",
            executor.as_str()
        ));
    }
    Ok(())
}

impl Deployment {
    /// What this deployment shares with every other deployment of its model.
    pub fn model_identity(&self) -> ModelIdentity {
        ModelIdentity {
            weights_sha256: self.measured.weights_sha256.clone(),
            architecture: self.architecture,
            weights_repo: self.weights_repo.clone(),
            weights_revision: self.weights_revision.clone(),
            prompt_cache: self.measured.cache,
        }
    }
}

/// What every deployment of one model must agree on. A model is its weights
/// hash, and the gateway publishes one provenance, one architecture and one
/// prompt-cache retention policy per hash, so two deployments of a hash that
/// differ in any of them would make what a client is told depend on which
/// deployment serves it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelIdentity {
    /// The node's weights hash (lowercase hex).
    pub weights_sha256: String,
    pub architecture: Architecture,
    /// Where the weight files came from: `<owner>/<name>` and a revision.
    pub weights_repo: String,
    pub weights_revision: String,
    pub prompt_cache: CacheConfig,
}

/// Check the deployments of the model whose weights hash is `weights_sha256`,
/// each given as `(where, identity)` with `where` naming it in errors: the
/// hash is 64 lowercase hex digits, there is at least one deployment, every
/// deployment serves exactly those weights, and every deployment shares the
/// first one's provenance, architecture and prompt-cache policy. Returns that
/// shared identity.
///
/// The gateway's build runs this over the pinned file's models and
/// `measure-enclave` over the deployments it is about to render, so the
/// generator never emits a file the build refuses for disagreement.
pub fn check_model_agreement<'a>(
    weights_sha256: &str,
    deployments: impl IntoIterator<Item = (&'a str, &'a ModelIdentity)>,
) -> Result<ModelIdentity, String> {
    if !is_lower_hex(weights_sha256, 32) {
        return Err(format!(
            "model {weights_sha256:?}: a model is named by its weights hash, 64 lowercase hex \
             digits"
        ));
    }
    let mut first: Option<&ModelIdentity> = None;
    for (at, identity) in deployments {
        if identity.weights_sha256 != weights_sha256 {
            return Err(format!(
                "{at}: serves weights {}, not {weights_sha256}",
                identity.weights_sha256
            ));
        }
        let Some(first) = first else {
            first = Some(identity);
            continue;
        };
        if (
            &identity.weights_sha256,
            &identity.weights_repo,
            &identity.weights_revision,
        ) != (
            &first.weights_sha256,
            &first.weights_repo,
            &first.weights_revision,
        ) {
            return Err(format!(
                "{at}: weights provenance differs from the model's other deployments"
            ));
        }
        if identity.architecture != first.architecture {
            return Err(format!(
                "{at}: architecture differs from the model's other deployments"
            ));
        }
        if identity.prompt_cache != first.prompt_cache {
            return Err(format!(
                "{at}: prompt_cache differs from the model's other deployments; the gateway \
                 publishes one retention policy per model"
            ));
        }
    }
    first
        .cloned()
        .ok_or_else(|| format!("model {weights_sha256}: must have at least one deployment"))
}

/// Largest config Tinfoil decodes (`tinfoil-config/decode.go`:
/// `MaxConfigBytes = 1 << 20`, checked on the raw bytes before parsing).
pub const MAX_CONFIG_BYTES: usize = 1 << 20;

/// The engine container's name. Tinfoil's validator checks only that names
/// are unique; an engine deployment has one container, and it is this one.
pub const ENGINE_CONTAINER_NAME: &str = "eidola-server-engine";

// The typed mirror of Tinfoil's config schema (`tinfoil-config/types.go`),
// restricted to the fields an engine deployment needs. Every struct refuses
// unknown fields, so a field Tinfoil supports but we do not allow — a
// container's `entrypoint` or `command` (another executable from the pinned
// image), `volumes`, `devices`, `cap_add`, `privileged` (wider reach), a
// container's `ports` or the VM's `cvm-network` (inbound ports past the
// shim), the shim's `dummy-attestation` (no hardware evidence), a pack's
// `exec`, `emwp` or
// `key-secret` — fails the parse. Field types follow Tinfoil's: an `int`
// there is an integer here (a quoted number is refused, as yaml.v3 refuses
// it), a `string` a string. Widening the allow-list means adding the typed
// field here and its validation below together.

/// `Config` (types.go), top level.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct TinfoilConfig {
    /// The platform release, with its manifest pinned inline.
    #[serde(rename = "cvm-version")]
    cvm_version: String,
    /// VM resources (`int` in types.go). The platform launches the shape and
    /// the guest's boot holds the machine to it, but no report attests it,
    /// so nothing here holds it to a sizing; it is read for Tinfoil's own
    /// rule, that both are positive.
    cpus: u64,
    memory: u64,
    /// GPUs attached to the VM (`int`; validation.go: 0 to 8).
    #[serde(default)]
    gpus: Option<u64>,
    /// The read-only model packs that carry the weights to verified storage.
    #[serde(default)]
    models: Vec<TinfoilModel>,
    /// The networks a container may attach to, by name.
    #[serde(default)]
    networks: BTreeMap<String, TinfoilNetwork>,
    containers: Vec<TinfoilContainer>,
    shim: TinfoilShim,
}

/// `NetworkSpec` (types.go): its egress mode, and with `allowlist` the hosts
/// it may reach. Tinfoil also reads a `null` entry, or one without `egress`,
/// as `closed`; here the mode is stated.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct TinfoilNetwork {
    egress: String,
    #[serde(default)]
    allow: Vec<String>,
}

/// `ModelSpec` (types.go): its name, source (`repo`), the pack pinned by root
/// hash (`mpk`) and its layout (`schema`, required here).
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct TinfoilModel {
    name: String,
    #[serde(default)]
    repo: Option<String>,
    #[serde(default)]
    mpk: Option<String>,
    #[serde(default)]
    schema: Option<i64>,
}

/// `Container` (types.go): identity, the digest-pinned image, the measured
/// env and the one secret, the weights pack grant, and GPU access.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct TinfoilContainer {
    name: String,
    image: String,
    /// One-key `NAME: "value"` mappings. Tinfoil also accepts a bare `NAME`
    /// (inherit from the host) and non-string scalars; neither is measured
    /// text, so neither is accepted here.
    env: Vec<BTreeMap<String, QuotedString>>,
    #[serde(default)]
    secrets: Option<Vec<String>>,
    #[serde(default)]
    models: Vec<String>,
    #[serde(default)]
    runtime: Option<String>,
    #[serde(default)]
    gpus: Option<GpuSelection>,
    /// The declared networks it attaches to.
    #[serde(default)]
    networks: Vec<String>,
}

/// A YAML string scalar, and only that: `true`, `16` or `0.5` unquoted are
/// other types, which a plain `String` would silently coerce. An env value is
/// the text the node parses, so it is written as text.
struct QuotedString(String);

impl<'de> serde::Deserialize<'de> for QuotedString {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        match <serde_yaml::Value as serde::Deserialize>::deserialize(d)? {
            serde_yaml::Value::String(s) => Ok(Self(s)),
            _ => Err(serde::de::Error::custom(
                "each env entry must be one NAME: \"value\" pair with a quoted string value",
            )),
        }
    }
}

/// A container's `gpus` (`interface{}` in types.go): a count or a selection.
#[derive(serde::Deserialize)]
#[serde(untagged)]
enum GpuSelection {
    Count(u64),
    Selection(String),
}

/// `ShimConfig` (shim.go), restricted to where it forwards and what it serves.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct TinfoilShim {
    #[serde(rename = "upstream-port")]
    upstream_port: u64,
    #[serde(default)]
    paths: Vec<String>,
}

struct Pack {
    name: String,
    repo: Option<String>,
    mpk: Option<String>,
}

/// The parts of a deployment's `tinfoil-config.yml` the rules read.
struct EngineConfig {
    cvm_version: String,
    secrets: Vec<String>,
    env: BTreeMap<String, String>,
    shim_upstream_port: u64,
    shim_paths: Vec<String>,
    gpus: Option<u64>,
    runtime: Option<String>,
    container_gpus: Option<String>,
    packs: Vec<Pack>,
    granted: Vec<String>,
}

/// An environment name as Tinfoil's validator reads one
/// (validation.go `validEnvironmentName`): 1 to 256 bytes of `[A-Za-z_]`, and
/// digits after the first.
fn is_environment_name(name: &str) -> bool {
    (1..=256).contains(&name.len())
        && name
            .bytes()
            .enumerate()
            .all(|(i, b)| b == b'_' || b.is_ascii_alphabetic() || (i > 0 && b.is_ascii_digit()))
}

/// The networks a config declares (validation.go `validateNetworkEntry`,
/// and `validateConfigLimits` for the counts).
fn check_networks(networks: &BTreeMap<String, TinfoilNetwork>) -> Result<(), String> {
    if networks.len() > 32 {
        return Err("networks exceeds limit 32".into());
    }
    for (name, network) in networks {
        let named = name.len() <= 15
            && name
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
            && !name.starts_with('-')
            && !name.ends_with('-');
        if name.is_empty() || name == SHIM_NETWORK_NAME || !named {
            return Err(format!(
                "networks.{name}: a network is named by 1 to 15 lowercase letters, digits and \
                 inner hyphens, and not {SHIM_NETWORK_NAME:?}"
            ));
        }
        if !["closed", "allowlist", "open"].contains(&network.egress.as_str()) {
            return Err(format!(
                "networks.{name}.egress: {:?} is not one of closed | allowlist | open",
                network.egress
            ));
        }
        if network.egress != "allowlist" && !network.allow.is_empty() {
            return Err(format!(
                "networks.{name}.allow: only valid when egress: allowlist"
            ));
        }
        if network.allow.len() > 256 {
            return Err(format!("networks.{name}.allow exceeds limit 256"));
        }
        if let Some(host) = network.allow.iter().find(|h| !is_allowed_host(h)) {
            return Err(format!(
                "networks.{name}.allow: {host:?} is not a DNS hostname (no wildcard, no IP \
                 literal)"
            ));
        }
    }
    Ok(())
}

/// A container's attached networks (validation.go `validateNetwork`): each
/// declared, listed once, not the shim's, and at most one with egress.
fn check_attached_networks(
    attached: &[String],
    declared: &BTreeMap<String, TinfoilNetwork>,
) -> Result<(), String> {
    let mut with_egress = 0;
    for (i, name) in attached.iter().enumerate() {
        if attached[..i].contains(name) {
            return Err(format!("network {name:?} is listed twice"));
        }
        if name == SHIM_NETWORK_NAME {
            return Err(format!("network {name:?} is reserved"));
        }
        let Some(network) = declared.get(name) else {
            return Err(format!("network {name:?} is not declared"));
        };
        if network.egress != "closed" {
            with_egress += 1;
        }
    }
    if with_egress > 1 {
        return Err("networks: at most one attached network may have egress".into());
    }
    Ok(())
}

/// The shim's own network, which a config may neither declare nor attach.
const SHIM_NETWORK_NAME: &str = "shim-net";

/// An `allow` entry (validation.go `validateNetworkEntry`): an RFC 1123
/// hostname of at most 253 bytes, each label 1 to 63 letters, digits and
/// inner hyphens; never a wildcard or an IP literal.
fn is_allowed_host(host: &str) -> bool {
    host.len() <= 253
        && host.parse::<std::net::IpAddr>().is_err()
        && host.split('.').all(|label| {
            (1..=63).contains(&label.len())
                && label
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-')
                && !label.starts_with('-')
                && !label.ends_with('-')
        })
}

impl EngineConfig {
    fn parse(bytes: &[u8], path: &str) -> Result<Self, String> {
        // decode.go: `len(data) > MaxConfigBytes` is refused before parsing.
        if bytes.len() > MAX_CONFIG_BYTES {
            return Err(format!(
                "{path}: {} bytes exceeds Tinfoil's {MAX_CONFIG_BYTES}-byte config limit",
                bytes.len()
            ));
        }
        super::yaml_events::refuse_divergent_constructs(bytes, path)?;
        // One document, every struct strict (decode.go: `KnownFields(true)`,
        // a trailing document refused); the events above refused duplicate
        // keys and unquoted env values.
        let config: TinfoilConfig =
            serde_yaml::from_slice(bytes).map_err(|e| format!("{path}: {e}"))?;

        let release = parse_cvm_version(&config.cvm_version).map_err(|e| format!("{path}: {e}"))?;
        if release.manifest_sha256.is_none() {
            return Err(format!(
                "{path}: cvm-version must pin its release manifest inline, \
                 as VERSION@sha256:<64 lowercase hex>"
            ));
        }
        // Tinfoil's checks of the VM shape: positive values.
        if config.cpus == 0 || config.memory == 0 {
            return Err(format!("{path}: cpus and memory must be positive"));
        }
        // validation.go `Validate`: `gpus must be between 0 and 8`.
        if config.gpus.is_some_and(|n| n > 8) {
            return Err(format!("{path}: gpus must be between 0 and 8"));
        }
        // shim.go `Validate`: `upstream port is not set` (zero); a port fits
        // in sixteen bits.
        if !(1..=u64::from(u16::MAX)).contains(&config.shim.upstream_port) {
            return Err(format!("{path}: shim.upstream-port must be a port number"));
        }

        check_networks(&config.networks).map_err(|e| format!("{path}: {e}"))?;

        let mut packs = Vec::new();
        for (i, model) in config.models.into_iter().enumerate() {
            // validation.go `validateShape`: `schema must be a positive
            // integer`; our rule is stricter: stated, and a layout we know.
            if !model
                .schema
                .and_then(|n| u64::try_from(n).ok())
                .is_some_and(|n| PACK_SCHEMAS.contains(&n))
            {
                return Err(format!(
                    "{path}: models[{i}].schema must be one of {PACK_SCHEMAS:?}, the pack \
                     layouts whose root hash it pins"
                ));
            }
            packs.push(Pack {
                name: model.name,
                repo: model.repo,
                mpk: model.mpk,
            });
        }

        // Exactly one container, the engine, pinned by full digest: MRCONFIGID
        // covers this file's bytes, not what a tag resolves to (validation.go
        // `validateContainerImage` requires a digest; we require ours).
        let mut containers = config.containers;
        let engine = match containers.as_mut_slice() {
            [engine]
                if engine.name == ENGINE_CONTAINER_NAME
                    && engine
                        .image
                        .strip_prefix(ENGINE_IMAGE_PREFIX)
                        .is_some_and(|digest| is_lower_hex(digest, 32)) =>
            {
                containers.pop().expect("one container")
            }
            _ => {
                return Err(format!(
                    "{path}: an engine deployment runs exactly one container, named \
                     {ENGINE_CONTAINER_NAME:?}, its image {ENGINE_IMAGE_PREFIX}<64 lowercase \
                     hex>; every other container, and any image named by a tag or a short \
                     digest, escapes the measurement"
                ));
            }
        };

        // validation.go `validateContainer`: each env entry one key, each
        // name a valid environment name.
        let mut env = BTreeMap::new();
        for entry in engine.env {
            if entry.len() != 1 {
                return Err(format!(
                    "{path}: each env entry must be one NAME: \"value\" pair with a quoted \
                     string value"
                ));
            }
            let (key, value) = entry.into_iter().next().expect("one key");
            if !is_environment_name(&key) {
                return Err(format!(
                    "{path}: env has an invalid environment name {key:?}"
                ));
            }
            if env.contains_key(&key) {
                return Err(format!("{path}: env sets {key} twice"));
            }
            env.insert(key, value.0);
        }
        let secrets = engine.secrets.unwrap_or_default();
        // validation.go `validateContainer`: secrets are environment names.
        if let Some(bad) = secrets.iter().find(|s| !is_environment_name(s)) {
            return Err(format!(
                "{path}: secrets has an invalid environment name {bad:?}"
            ));
        }
        // validation.go `validateModelAccess`: a grant is listed once.
        for (i, name) in engine.models.iter().enumerate() {
            if engine.models[..i].contains(name) {
                return Err(format!(
                    "{path}: the engine container's models grant {name:?} twice"
                ));
            }
        }
        // validation.go `validateContainerPolicy`: runtime is empty or nvidia.
        if engine.runtime.as_deref().is_some_and(|r| r != "nvidia") {
            return Err(format!(
                "{path}: the engine container's runtime must be nvidia"
            ));
        }
        check_attached_networks(&engine.networks, &config.networks)
            .map_err(|e| format!("{path}: the engine container's {e}"))?;
        let container_gpus = engine.gpus.map(|g| match g {
            GpuSelection::Count(n) => n.to_string(),
            GpuSelection::Selection(s) => s,
        });

        Ok(Self {
            cvm_version: config.cvm_version,
            secrets,
            env,
            shim_upstream_port: config.shim.upstream_port,
            shim_paths: config.shim.paths,
            gpus: config.gpus,
            runtime: engine.runtime,
            container_gpus,
            packs,
            granted: engine.models,
        })
    }
}

/// A deployment's `deployment.json`: what a pin carries that the config does
/// not determine.
struct Sidecar {
    architecture: Architecture,
    weights: Provenance,
    drafter: Option<Provenance>,
    expected_gpus: Option<u64>,
    platform: DeploymentPlatform,
}

// The typed shape of `deployment.json`. Every level refuses unknown members,
// and serde's derived struct parse refuses a repeated member (`duplicate
// field`), so a file whose meaning depends on which of two equal keys a
// reader keeps never parses.

/// `deployment.json`, top level.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct SidecarFile {
    /// An [`Architecture`] name.
    architecture: String,
    weights: SidecarWeights,
    /// The same of a drafter that is a model of its own.
    #[serde(default, deserialize_with = "present")]
    drafter: Option<SidecarWeights>,
    #[serde(default, deserialize_with = "present")]
    expected_gpus: Option<u32>,
    /// The TEE: exactly one of `sev_snp` and `tdx`.
    #[serde(default, deserialize_with = "present")]
    sev_snp: Option<SidecarSevSnp>,
    #[serde(default, deserialize_with = "present")]
    tdx: Option<SidecarTdx>,
}

/// An SEV-SNP deployment: an empty object. Its pin is the launch identity
/// alone (the launch digest, HOST_DATA, the guest policy), as the gateway's
/// own is; nothing here selects chips or floors.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct SidecarSevSnp {}

/// An optional member that, when present, holds a value: absent is `None`,
/// and `null` is refused rather than read as absent.
fn present<'de, D, T>(d: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::Deserialize<'de>,
{
    T::deserialize(d).map(Some)
}

/// Where the weight files came from.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct SidecarWeights {
    repo: String,
    revision: String,
}

/// The TDX machines: a platform endorsements policy, and the PCK platform
/// flags. The machine policy itself (MR_SEAM, attributes, XFAM, TCB floors,
/// QE vendor, PPIDs) is derived from the signed endorsements by whoever
/// reads this (`tinfoil_verifier::platform_endorsements`), never written
/// here.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct SidecarTdx {
    platform_endorsements: SidecarEndorsements,
    dynamic_platform: PckFlag,
    cached_keys: PckFlag,
    smt_enabled: PckFlag,
}

/// One policy of one platform endorsements release, and the hash of the
/// release's endorsements file.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct SidecarEndorsements {
    release: String,
    sha256: String,
    policy: String,
}

/// A PCK certificate platform flag's expected value, which the pin states
/// (`tinfoil_verifier::PckFlag`, value for value).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PckFlag {
    /// The certificate asserts the flag.
    True,
    /// The certificate denies the flag.
    False,
    /// The certificate omits the flag (a single-package platform).
    Undefined,
}

impl Sidecar {
    fn parse(bytes: &[u8], path: &str) -> Result<Self, String> {
        let file: SidecarFile =
            serde_json::from_slice(bytes).map_err(|e| format!("{path}: {e}"))?;
        let architecture = Architecture::from_name(&file.architecture).ok_or_else(|| {
            format!(
                "{path}: architecture {:?} is not one the engine knows",
                file.architecture
            )
        })?;
        if !architecture.is_implemented() {
            return Err(format!(
                "{path}: architecture {architecture} is not implemented; nothing may be deployed \
                 on it"
            ));
        }
        let provenance = |member: &str, from: SidecarWeights| {
            if !is_repo(&from.repo) {
                return Err(format!(
                    "{path}: {member}.repo must be <owner>/<name> of [A-Za-z0-9._-]"
                ));
            }
            if !is_lower_hex(&from.revision, 20) {
                return Err(format!(
                    "{path}: {member}.revision must be 40 lowercase hex digits"
                ));
            }
            Ok(Provenance {
                repo: from.repo,
                revision: from.revision,
            })
        };
        let weights = provenance("weights", file.weights)?;
        let drafter = (file.drafter)
            .map(|from| provenance("drafter", from))
            .transpose()?;
        let tdx = file
            .tdx
            .map(|t| {
                let e = t.platform_endorsements;
                if !crate::platform_release::is_tag(&e.release) {
                    return Err(format!(
                        "{path}: tdx.platform_endorsements.release must be a platform-vX.Y.Z \
                         release tag"
                    ));
                }
                if !is_lower_hex(&e.sha256, 32) {
                    return Err(format!(
                        "{path}: tdx.platform_endorsements.sha256 must be 64 lowercase hex digits"
                    ));
                }
                if !is_safe_component(&e.policy) {
                    return Err(format!(
                        "{path}: tdx.platform_endorsements.policy must match \
                         [a-z0-9][a-z0-9._-]*"
                    ));
                }
                Ok(TdxMachines {
                    release: e.release,
                    sha256: e.sha256,
                    policy: e.policy,
                    dynamic_platform: t.dynamic_platform,
                    cached_keys: t.cached_keys,
                    smt_enabled: t.smt_enabled,
                })
            })
            .transpose()?;
        let platform = match (file.sev_snp, tdx) {
            (Some(SidecarSevSnp {}), None) => DeploymentPlatform::SevSnp,
            (None, Some(machines)) => DeploymentPlatform::Tdx(machines),
            _ => {
                return Err(format!(
                    "{path}: a deployment names exactly one TEE, `sev_snp` or `tdx`"
                ));
            }
        };
        Ok(Self {
            architecture,
            weights,
            drafter,
            expected_gpus: file.expected_gpus.map(u64::from),
            platform,
        })
    }
}

fn is_lower_hex(s: &str, bytes: usize) -> bool {
    s.len() == bytes * 2 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// `<owner>/<name>`, each non-empty `[A-Za-z0-9._-]` and not `.` or `..`.
fn is_repo(s: &str) -> bool {
    let part = |p: &str| {
        !p.is_empty()
            && p != "."
            && p != ".."
            && p.bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    };
    matches!(s.split_once('/'), Some((owner, name)) if part(owner) && part(name))
}

#[cfg(test)]
mod tests {
    use super::super::DeviceBudgets;
    use super::*;
    use crate::engine_deployment::env;
    use crate::test_fixtures::{DeploymentFixture, FixtureTee, FixtureWeights, edit, edit_all};

    const CONFIG: &str = "\
cvm-version: 0.15.3-rc.1+gpu@sha256:1111111111111111111111111111111111111111111111111111111111111111
cpus: 16
memory: 65536
containers:
  - name: \"eidola-server-engine\"
    image: \"ghcr.io/eidola-ai/eidola-server-engine@sha256:2222222222222222222222222222222222222222222222222222222222222222\"
    env:
      - ENGINE_KV_BLOCK_SIZE: \"16\"
      - ENGINE_EXECUTOR: \"cuda\"
shim:
  upstream-port: 8080
";

    fn env_of(config: &str) -> Result<BTreeMap<String, String>, String> {
        EngineConfig::parse(config.as_bytes(), "config").map(|c| c.env)
    }

    /// An env value reaches the node as the text between its quotes; a
    /// scalar another YAML reader could resolve to a different text, and an
    /// entry naming a variable twice, never parse.
    #[test]
    fn env_text_is_the_same_to_every_reader() {
        let env = env_of(CONFIG).unwrap();
        assert_eq!(env["ENGINE_KV_BLOCK_SIZE"], "16");
        let env = env_of(&edit(CONFIG, "\"16\"", "\"0100\"")).unwrap();
        assert_eq!(env["ENGINE_KV_BLOCK_SIZE"], "0100");
        for plain in ["0100", "1_000", "cuda8"] {
            let err = env_of(&edit(CONFIG, "\"16\"", plain)).unwrap_err();
            assert!(err.contains("with a quoted string value"), "{plain}: {err}");
        }
        let twice = edit(
            CONFIG,
            "      - ENGINE_EXECUTOR: \"cuda\"\n",
            "      - ENGINE_EXECUTOR: \"cuda\"\n        ENGINE_EXECUTOR: \"cpu\"\n",
        );
        let err = env_of(&twice).unwrap_err();
        assert!(err.contains("duplicate mapping key"), "{err}");
    }

    #[test]
    fn a_release_manifest_is_vendored_under_its_release() {
        let pin = format!("@sha256:{}", "ab".repeat(32));
        assert_eq!(
            release_manifest_file(&format!("0.15.3-rc.1+gpu{pin}")).unwrap(),
            "releases/trust/cvm-releases/v0.15.3-rc.1/tinfoil-inference-v0.15.3-rc.1+gpu-manifest.json"
        );
        assert_eq!(
            release_manifest_file("0.15.3").unwrap(),
            "releases/trust/cvm-releases/v0.15.3/tinfoil-inference-v0.15.3-manifest.json"
        );
        for bad in ["0.15/../../x", ".15", "0.15 3", "v0.15.3"] {
            assert!(release_manifest_file(bad).is_err(), "{bad}");
        }
    }

    fn release_manifest(mrtd: &str, rtmr0: &str) -> Vec<u8> {
        serde_json::to_vec(&serde_json::json!({
            "version": "v0.0.0-test+gpu",
            "root": "00",
            "igvm": {
                "format_version": 1,
                "snp": "11".repeat(32),
                "tdx": "22".repeat(32),
                "snp_launch": { "measurement": "44".repeat(48) },
                "tdx_launch": {
                    "mrtd": mrtd,
                    "rtmr0": rtmr0,
                    "rtmr1": "00".repeat(48),
                    "rtmr2": "00".repeat(48),
                    "rtmr3": "00".repeat(48),
                },
            },
        }))
        .unwrap()
    }

    fn sha256_hex(bytes: &[u8]) -> String {
        use sha2::Digest as _;
        sha2::Sha256::digest(bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }

    /// The manifest must be the one the config pins, describe the release
    /// the config selects, and state a launch in the model measured.
    #[test]
    fn a_release_manifest_is_the_pinned_one_and_in_the_measured_model() {
        let zero = "00".repeat(48);
        let good = release_manifest(&"33".repeat(48), &zero);
        let cvm = |m: &[u8], version: &str| format!("{version}@sha256:{}", sha256_hex(m));
        let launch = check_release_manifest(&cvm(&good, "0.0.0-test+gpu"), &good).unwrap();
        assert_eq!(
            launch,
            ReleaseLaunch {
                version: "v0.0.0-test+gpu".into(),
                sev_snp: ReleaseImage {
                    igvm_sha256: "11".repeat(32),
                    measurement: "44".repeat(48),
                },
                tdx: ReleaseImage {
                    igvm_sha256: "22".repeat(32),
                    measurement: "33".repeat(48),
                },
            }
        );
        assert_eq!(launch.image(Tee::SevSnp).measurement, "44".repeat(48));
        assert_eq!(launch.image(Tee::Tdx).measurement, "33".repeat(48));

        let err = |cvm_version: &str, m: &[u8]| check_release_manifest(cvm_version, m).unwrap_err();
        assert!(err("0.0.0-test+gpu", &good).contains("does not pin"));
        let other = format!("0.0.0-test+gpu@sha256:{}", "cd".repeat(32));
        assert!(err(&other, &good).contains("not the pinned"));
        assert!(err(&cvm(&good, "0.0.0-test"), &good).contains("config selects cvm-version"));
        let measured_boot = release_manifest(&"33".repeat(48), &"22".repeat(48));
        assert!(err(&cvm(&measured_boot, "0.0.0-test+gpu"), &measured_boot).contains("rtmr0"));
        let short = release_manifest(&"33".repeat(32), &zero);
        assert!(err(&cvm(&short, "0.0.0-test+gpu"), &short).contains("96 lowercase hex"));
        let upper = release_manifest(&"AA".repeat(48), &zero);
        assert!(err(&cvm(&upper, "0.0.0-test+gpu"), &upper).contains("96 lowercase hex"));
        let mut future: serde_json::Value = serde_json::from_slice(&good).unwrap();
        future["igvm"]["format_version"] = 2.into();
        let future = serde_json::to_vec(&future).unwrap();
        assert!(err(&cvm(&future, "0.0.0-test+gpu"), &future).contains("format_version"));
        let mut extra: serde_json::Value = serde_json::from_slice(&good).unwrap();
        extra["igvm"]["tdx_launch"]["rtmr4"] = zero.clone().into();
        let extra = serde_json::to_vec(&extra).unwrap();
        assert!(err(&cvm(&extra, "0.0.0-test+gpu"), &extra).contains("unknown field"));
        // The SEV-SNP statement is read as strictly as the TDX one.
        let mut snp: serde_json::Value = serde_json::from_slice(&good).unwrap();
        snp["igvm"]["snp_launch"]["measurement"] = "44".repeat(32).into();
        let snp = serde_json::to_vec(&snp).unwrap();
        assert!(err(&cvm(&snp, "0.0.0-test+gpu"), &snp).contains("snp_launch.measurement"));
        let mut snp: serde_json::Value = serde_json::from_slice(&good).unwrap();
        snp["igvm"]["snp_launch"]["policy"] = "0x30133".into();
        let snp = serde_json::to_vec(&snp).unwrap();
        assert!(err(&cvm(&snp, "0.0.0-test+gpu"), &snp).contains("unknown field"));
        let mut snp: serde_json::Value = serde_json::from_slice(&good).unwrap();
        snp["igvm"]["snp"] = "AB".repeat(32).into();
        let snp = serde_json::to_vec(&snp).unwrap();
        assert!(err(&cvm(&snp, "0.0.0-test+gpu"), &snp).contains("igvm.snp must be"));
    }

    const MIMO_CONFIG: &[u8] =
        include_bytes!("../../../../deploy/engine/mimo-v2.6-flash/b300x1/tinfoil-config.yml");
    const MIMO_SIDECAR: &[u8] =
        include_bytes!("../../../../deploy/engine/mimo-v2.6-flash/b300x1/deployment.json");

    /// The sidecar names the TEE the deployment is pinned on, exactly one:
    /// `sev_snp`, an empty object, or `tdx` with its machines.
    #[test]
    fn the_sidecar_names_exactly_one_tee() {
        let fixture = DeploymentFixture::cuda(Architecture::MimoV26Flash);
        let config = fixture.config_yaml();
        let check = |sidecar: &str| {
            check_deployment("config", config.as_bytes(), "sidecar", sidecar.as_bytes())
        };
        let refused = |sidecar: &str| check(sidecar).unwrap_err();
        let tdx = fixture.sidecar_json();
        assert_eq!(check(&tdx).unwrap().platform.tee(), Tee::Tdx);
        let snp = DeploymentFixture {
            tee: FixtureTee::SevSnp,
            ..fixture.clone()
        }
        .sidecar_json();
        let d = check(&snp).unwrap();
        assert_eq!(d.platform, DeploymentPlatform::SevSnp);
        assert_eq!(d.platform.tdx(), None);
        let neither = edit(&snp, ",\n  \"sev_snp\": {}", "");
        assert!(refused(&neither).contains("exactly one TEE"), "{neither}");
        let both = edit(&tdx, "  \"tdx\": {", "  \"sev_snp\": {},\n  \"tdx\": {");
        assert!(refused(&both).contains("exactly one TEE"));
        let err = refused(&edit(&snp, "{}", "{\"chips\": []}"));
        assert!(err.contains("unknown field"), "{err}");
        let err = refused(&edit(&snp, "{}", "null"));
        assert!(err.contains("invalid type"), "{err}");
        // A GPU name is not a member: nothing would read it.
        let gpu = edit(&tdx, "  \"tdx\"", "  \"gpu\": \"NVIDIA B200\",\n  \"tdx\"");
        let err = refused(&gpu);
        assert!(err.contains("unknown field"), "{err}");
    }

    /// Every architecture drafts at every width up to its own on either
    /// executor, and one wider is refused, by the boot grammar or by the
    /// architecture's own check, which is also held to it alone.
    #[test]
    fn a_deployment_drafts_no_wider_than_its_architecture() {
        for architecture in Architecture::ALL {
            if !architecture.is_implemented() {
                continue;
            }
            let cuda = match architecture {
                Architecture::MuseGlimmer15Dense30B => 7,
                _ => 3,
            };
            for (executor, widest) in [(Executor::Cpu, 8), (Executor::Cuda, cuda)] {
                let check = |k: u32| {
                    let fixture = match executor {
                        Executor::Cpu => DeploymentFixture::cpu(architecture),
                        Executor::Cuda => DeploymentFixture::cuda(architecture),
                    }
                    .with_drafts(k);
                    check_deployment(
                        "config",
                        fixture.config_yaml().as_bytes(),
                        "sidecar",
                        fixture.sidecar_json().as_bytes(),
                    )
                };
                for k in 0..=widest {
                    let d = check(k).unwrap_or_else(|e| panic!("{architecture} at {k}: {e}"));
                    assert_eq!(d.measured.sizing.draft_tokens, k);
                }
                let err = check(widest + 1).unwrap_err();
                let cap = format!("at most {widest}");
                assert!(
                    err.contains("ENGINE_DRAFT_TOKENS") && err.contains(&cap),
                    "{architecture}: {err}"
                );

                let own = |k| check_draft_width("DRAFT_TOKENS", architecture, executor, k);
                own(widest).unwrap();
                let err = own(widest + 1).unwrap_err();
                let named = format!("{architecture} drafts at most {widest}");
                assert!(
                    err.contains(&named) && err.contains(executor.as_str()),
                    "{err}"
                );
            }
        }
    }

    /// A deployment may set draft steps only where its architecture's width
    /// follows the load: Muse Glimmer 1.5's.
    #[test]
    fn draft_steps_are_refused_where_the_width_is_fixed() {
        for architecture in Architecture::ALL {
            if !architecture.is_implemented() {
                continue;
            }
            let mut fixture = DeploymentFixture::cuda(architecture);
            fixture.env.insert(env::DRAFT_TOKENS, "3".into());
            let check = |fixture: &DeploymentFixture| {
                check_deployment(
                    "config",
                    fixture.config_yaml().as_bytes(),
                    "sidecar",
                    fixture.sidecar_json().as_bytes(),
                )
            };
            assert_eq!(check(&fixture).unwrap().measured.draft_steps, None);
            fixture.env.insert(env::DRAFT_STEPS, "3:48-64,0".into());
            if architecture == Architecture::MuseGlimmer15Dense30B {
                assert!(check(&fixture).unwrap().measured.draft_steps.is_some());
                continue;
            }
            let err = check(&fixture).unwrap_err();
            let why = format!("ENGINE_DRAFT_STEPS is set, but {architecture} drafts one width");
            assert!(err.contains(&why), "{err}");
        }
    }

    /// The environment and the sidecar name a drafter's weights together, and the
    /// packs follow. An architecture whose drafter is among its own weights takes
    /// none.
    #[test]
    fn a_drafters_weights_are_recorded_where_the_environment_names_them() {
        let architecture = Architecture::Qwen38Dense27B;
        let fixture = DeploymentFixture::cuda(architecture);
        let with = (fixture.clone())
            .with_env(env::DRAFTER_DIR, "/tinfoil/models/drafter")
            .with_env(env::DRAFTER_SHA256, "ab".repeat(32));
        let plain = fixture.sidecar_json();
        let recorded = edit(
            &plain,
            "  \"weights\": {",
            &format!(
                "  \"drafter\": {{ \"repo\": \"o/d\", \"revision\": \"{}\" }},\n  \"weights\": {{",
                "5".repeat(40)
            ),
        );
        let check = |fixture: &DeploymentFixture, sidecar: &str| {
            check_deployment(
                "config",
                fixture.config_yaml().as_bytes(),
                "sidecar",
                sidecar.as_bytes(),
            )
        };
        assert_eq!(check(&fixture, &plain).unwrap().drafter, None);
        let err = check(&with, &recorded).unwrap_err();
        assert!(err.contains("ENGINE_DRAFTER_DIR is set, but"), "{err}");
        let err = check(&fixture, &recorded).unwrap_err();
        assert!(err.contains("sidecar: records a `drafter`"), "{err}");
        for (from, to, why) in [
            ("\"o/d\"", "\"d\"", "drafter.repo must be"),
            (&*"5".repeat(40), "5", "drafter.revision must be"),
        ] {
            let err = check(&fixture, &edit(&recorded, from, to)).unwrap_err();
            assert!(err.contains(why), "{err}");
        }

        // The uses of an architecture that takes one.
        let read = |fixture: &DeploymentFixture, sidecar: &str| {
            let map: BTreeMap<String, String> = (fixture.env.iter())
                .map(|(k, v)| (k.to_string(), v.clone()))
                .chain([
                    (env::MODEL_ID.to_string(), "m".to_string()),
                    (env::WEIGHTS_SHA256.to_string(), "ab".repeat(32)),
                ])
                .collect();
            let measured = parse_measured(&Env::default(), &|n| map.get(n).cloned()).unwrap();
            let side = Sidecar::parse(sidecar.as_bytes(), "sidecar").unwrap();
            pack_uses("WEIGHTS_DIR", "DRAFTER_DIR", &measured, &side).map(|uses| {
                (uses.iter())
                    .map(|u| format!("{} {} {}", u.setting, u.dir, u.repo))
                    .collect::<Vec<_>>()
            })
        };
        let model = "WEIGHTS_DIR /tinfoil/models/weights example/fixture-model";
        assert_eq!(read(&fixture, &plain).unwrap(), [model]);
        assert_eq!(
            read(&with, &recorded).unwrap(),
            [model, "DRAFTER_DIR /tinfoil/models/drafter o/d"]
        );
        assert!(read(&with, &plain).unwrap_err().contains("records no"));
        assert!(read(&fixture, &recorded).is_err());
    }

    /// What the platform does not attest is not pinned: the VM's shape, and
    /// whether the KV budgets and the host tier fit the machine, are liveness,
    /// so a deployment sized past any machine still checks (and its node
    /// refuses to boot or serves less). The sizing aids say so instead; the
    /// platform's own rule, positive values, stays.
    #[test]
    fn sizing_is_not_pinned() {
        let text = std::str::from_utf8(MIMO_CONFIG).unwrap();
        let unsized_config = [
            ("cpus: 24\n", "cpus: 1\n"),
            ("memory: 196608\n", "memory: 1\n"),
            ("\"85899345920\"", "\"1,1\""),
            ("\"68719476736\"", "\"1\""),
        ]
        .iter()
        .fold(text.to_string(), |text, (from, to)| edit(&text, from, to));
        let d =
            check_deployment("config", unsized_config.as_bytes(), "sidecar", MIMO_SIDECAR).unwrap();
        assert_eq!(d.measured.executor.kv_device_budgets(), [1, 1]);
        let fits = |kv: u64, memory_mib: u64| {
            let measured = MeasuredConfig {
                executor: ExecutorSettings::Cuda {
                    kernels_dir: "/opt/eidola/kernels".into(),
                    kv_device_bytes: DeviceBudgets::new(vec![kv]).unwrap(),
                    graphs: super::super::CudaGraphs::On,
                    gpu_cc: GpuCc::Required,
                },
                kv_host_bytes: 64 << 30,
                ..d.measured.clone()
            };
            super::super::check_fits(
                Architecture::MimoV26Flash.devices(),
                &measured,
                &super::super::Machine {
                    memory_mib,
                    gpus: 1,
                    gpu: super::super::SupportedGpu::B300,
                },
                177_765_052_416,
            )
        };
        assert!(fits(1, 196_608).unwrap_err().contains("smallest"));
        assert!(fits(85_899_345_920, 1).unwrap_err().contains("memory"));
        fits(85_899_345_920, 196_608).unwrap();
        for zero in [
            edit(text, "cpus: 24\n", "cpus: 0\n"),
            edit(text, "memory: 196608\n", "memory: 0\n"),
        ] {
            let err =
                check_deployment("config", zero.as_bytes(), "sidecar", MIMO_SIDECAR).unwrap_err();
            assert!(err.contains("must be positive"), "{err}");
        }
    }

    /// The committed MiMo-V2.6-Flash deployment reads as it always has: one
    /// device, its one KV budget, its pack and sidecar.
    #[test]
    fn the_committed_mimo_deployment_is_unchanged() {
        let d = check_deployment("config", MIMO_CONFIG, "sidecar", MIMO_SIDECAR).unwrap();
        let hash = "2a94a85c36b9d4d29ef733142091f88853fcce4d9f3ca4a1725dbfabab7f1dec";
        assert_eq!(d.architecture, Architecture::MimoV26Flash);
        assert!(d.cvm_version.contains("+gpu@sha256:"));
        assert_eq!(
            Some(d.cvm_version.as_str()),
            std::str::from_utf8(MIMO_CONFIG)
                .unwrap()
                .lines()
                .find_map(|line| line.strip_prefix("cvm-version: "))
        );
        assert_eq!(d.env.prefix(), "ENGINE_");
        let m = &d.measured;
        assert_eq!(
            (m.model_id.as_str(), m.weights_sha256.as_str()),
            (hash, hash)
        );
        assert_eq!(m.weights_dir, "/tinfoil/models/weights");
        assert_eq!(m.weights_storage, WeightsStorage::VerifiedReadonly);
        assert_eq!(
            m.executor,
            ExecutorSettings::Cuda {
                kernels_dir: "/opt/eidola/kernels".into(),
                kv_device_bytes: DeviceBudgets::new(vec![85_899_345_920]).unwrap(),
                graphs: super::super::CudaGraphs::On,
                gpu_cc: GpuCc::Required,
            }
        );
        assert_eq!(m.bind_addr, "0.0.0.0:8080".parse().unwrap());
        assert_eq!(
            m.sizing,
            super::super::Sizing {
                kv_block_size: 16,
                max_model_len: 1 << 20,
                max_seqs: 64,
                max_batched_tokens: 8192,
                max_prefill_chunk: 4096,
                draft_tokens: 3,
                max_requests: 64,
            }
        );
        assert_eq!(
            m.cache,
            CacheConfig {
                enabled: true,
                idle_ttl_secs: 900,
                max_age_secs: 7200
            }
        );
        assert_eq!(m.kv_host_bytes, 64 << 30);
        assert_eq!(d.weights_repo, "XiaomiMiMo/MiMo-V2.6-Flash-MOPD");
        assert_eq!(
            d.weights_revision,
            "2479e2d0029eca9a34cc7e7f55a121925f81908e"
        );
        assert_eq!(d.expected_gpus, Some(1));
        let tdx = d.platform.tdx().unwrap();
        assert_eq!(
            (tdx.release.as_str(), tdx.policy.as_str()),
            ("platform-v0.1.11", "tdx-b300-prod")
        );
    }

    /// A deployment's env is read under the prefix it declares, which it must
    /// declare: without it, or under another prefix than its names carry, the
    /// node would read none of them; and its one secret carries the prefix.
    #[test]
    fn a_deployment_is_read_under_the_prefix_it_declares() {
        let text = std::str::from_utf8(MIMO_CONFIG).unwrap();
        let check = |config: &str| {
            check_deployment("config", config.as_bytes(), "sidecar", MIMO_SIDECAR).unwrap_err()
        };
        let declared = "      - EIDOLA_ENV_PREFIX: \"ENGINE_\"\n";
        let err = check(&edit(text, declared, ""));
        assert!(err.contains("must set EIDOLA_ENV_PREFIX"), "{err}");
        let err = check(&edit(text, declared, "      - EIDOLA_ENV_PREFIX: \"\"\n"));
        assert!(err.contains("must set EIDOLA_ENV_PREFIX"), "{err}");
        let err = check(&edit(text, "\"ENGINE_\"", "\"engine_\""));
        assert!(err.contains("EIDOLA_ENV_PREFIX must be"), "{err}");
        let err = check(&edit(text, "\"ENGINE_\"", "\"NODE_\""));
        assert!(err.contains("NODE_MODEL_ID is not set"), "{err}");
        // Renamed whole, it reads the same.
        let node = edit_all(text, "ENGINE_", "NODE_");
        let d = check_deployment("config", node.as_bytes(), "sidecar", MIMO_SIDECAR).unwrap();
        let committed = check_deployment("config", MIMO_CONFIG, "sidecar", MIMO_SIDECAR).unwrap();
        assert_eq!(d.env.prefix(), "NODE_");
        assert_eq!(d.measured, committed.measured);
        // The secret without the prefix, or the token in the measured env.
        let err = check(&edit(
            text,
            "      - ENGINE_GATEWAY_TOKEN\n",
            "      - GATEWAY_TOKEN\n",
        ));
        assert!(
            err.contains("[\"ENGINE_GATEWAY_TOKEN\", \"ENGINE_OTEL_EXPORTER_OTLP_ENDPOINT\""),
            "{err}"
        );
        for token in ["ENGINE_GATEWAY_TOKEN", "GATEWAY_TOKEN"] {
            let err = check(&edit(
                text,
                declared,
                &format!("{declared}      - {token}: \"dev-gateway-token\"\n"),
            ));
            assert!(
                err.contains(&format!("{token} must not be a measured environment value")),
                "{err}"
            );
        }
    }

    /// DeepSeek-V4.1-Flash's published text-only pack on two B300s, a KV
    /// budget for each.
    fn deepseek() -> DeploymentFixture {
        DeploymentFixture {
            weights: FixtureWeights {
                sha256: "d".repeat(64),
                repo: "deepseek-ai/DeepSeek-V4.1-Flash-1214".into(),
                revision: "1589ebaad349c28fa53ee02584ff0b48c1728522".into(),
                pack_bytes: 510_300_000_000,
            },
            ..DeploymentFixture::cuda(Architecture::DeepSeekV41Flash)
        }
        .with_env(env::KV_BLOCK_SIZE, "16")
        .with_env(env::MAX_SEQS, "64")
        .with_env(env::MAX_REQUESTS, "64")
        .with_env(env::DRAFT_TOKENS, "3")
        .with_env(env::KV_HOST_BYTES, "68719476736")
    }

    /// [`deepseek`] on `gpus` GPUs with the KV budgets `kv`, a
    /// `max_model_len` context and steps of `step` tokens.
    fn deepseek_stepped(kv: &str, gpus: u64, max_model_len: u32, step: u32) -> (String, String) {
        let fixture = DeploymentFixture { gpus, ..deepseek() }
            .with_env(env::KV_DEVICE_BYTES, kv)
            .with_env(env::MAX_MODEL_LEN, max_model_len.to_string())
            .with_env(env::MAX_BATCHED_TOKENS, step.to_string());
        (fixture.config_yaml(), fixture.sidecar_json())
    }

    /// The DeepSeek deployment these tests read serves DeepSeek's weights:
    /// nothing that names a model in it is the committed MiMo deployment's,
    /// and either file of the one beside the other's is refused.
    #[test]
    fn the_deepseek_deployment_shares_no_weights_with_the_committed_one() {
        let (config, sidecar) = deepseek_stepped("16000000000,8000000000", 2, 1 << 17, 8192);
        let d = check_deployment("config", config.as_bytes(), "sidecar", sidecar.as_bytes())
            .expect("the fixture is valid");
        let mimo = check_deployment("config", MIMO_CONFIG, "sidecar", MIMO_SIDECAR).unwrap();
        let weights = deepseek().weights;
        assert_eq!(d.architecture, Architecture::DeepSeekV41Flash);
        assert_eq!(d.measured.model_id, weights.sha256);
        assert_eq!(d.measured.weights_sha256, weights.sha256);
        assert_eq!(d.weights_repo, weights.repo);
        assert_eq!(d.weights_revision, weights.revision);
        assert!(config.contains(&format!("_{}_", weights.pack_bytes)));
        let committed = std::str::from_utf8(MIMO_CONFIG).unwrap();
        let mpk = |config: &str| {
            let line = config.lines().find_map(|l| l.trim().strip_prefix("mpk: "));
            line.expect("a weights pack").to_string()
        };
        assert_ne!(mpk(&config), mpk(committed));
        for of_mimo in [
            &mimo.measured.weights_sha256,
            &mimo.weights_repo,
            &mimo.weights_revision,
        ] {
            assert!(!config.contains(of_mimo), "{of_mimo}");
            assert!(!sidecar.contains(of_mimo), "{of_mimo}");
        }
        for (config, sidecar) in [
            (MIMO_CONFIG, sidecar.as_bytes()),
            (config.as_bytes(), MIMO_SIDECAR),
        ] {
            let err = check_deployment("config", config, "sidecar", sidecar).unwrap_err();
            assert!(err.contains("weights"), "{err}");
        }
    }

    /// A DeepSeek-V4.1 deployment checks with a budget per device, and its
    /// sizing is the sizing aid's to judge, device by device.
    #[test]
    fn a_deepseek_deployment_names_a_budget_per_device_and_its_sizing_is_judged_by_the_aid() {
        let fits = |kv: &str, gpus: u64, max_model_len: u32, step: u32| {
            let (config, sidecar) = deepseek_stepped(kv, gpus, max_model_len, step);
            let d = check_deployment("config", config.as_bytes(), "sidecar", sidecar.as_bytes())
                .expect("sizing is not pinned");
            super::super::check_fits(
                d.architecture.devices(),
                &d.measured,
                &super::super::Machine {
                    memory_mib: 196_608,
                    gpus,
                    gpu: super::super::SupportedGpu::B300,
                },
                510_300_000_000,
            )
            .map(|()| d)
        };
        let check = |kv: &str, gpus: u64| fits(kv, gpus, 1 << 17, 8192);
        let d = check("16000000000,8000000000", 2).unwrap();
        // The whole 2^20 window with three drafts at 8,192-token steps: the
        // step's index scratch alone leaves device 1 no room, at any budget.
        let whole = |kv: &str, step: u32| fits(kv, 2, 1 << 20, step);
        let err = whole("16000000000,1000000000", 8192).unwrap_err();
        assert!(
            err.contains("device 1:") && err.contains("device memory"),
            "{err}"
        );
        // At 4,096-token steps it fits. In blocks of 16, device 1's least is
        // 65,537 bank blocks of 5,696 bytes beside 2,625 window blocks of
        // 194,304 (64 seats of four windows of nine blocks and one more, and a
        // step's 256).
        let least = 65_537 * 5_696 + 2_625 * 194_304;
        assert_eq!(least, 883_346_752);
        whole("16000000000,8000000000", 4096).unwrap();
        whole(&format!("16000000000,{least}"), 4096).unwrap();
        let err = whole(&format!("16000000000,{}", least - 1), 4096).unwrap_err();
        assert!(
            err.contains("device 1:") && err.contains("smallest"),
            "{err}"
        );
        assert_eq!(d.architecture, Architecture::DeepSeekV41Flash);
        assert_eq!(
            d.measured.executor.kv_device_budgets(),
            [16_000_000_000, 8_000_000_000]
        );
        assert_eq!(d.expected_gpus, Some(2));
        // One budget, or three, is the wrong device count.
        let err = check("16000000000", 2).unwrap_err();
        assert!(err.contains("names 1 budgets"), "{err}");
        let err = check("16000000000,8000000000,8000000000", 3).unwrap_err();
        assert!(err.contains("names 3 budgets"), "{err}");
        // One GPU for two devices.
        let err = check("16000000000,8000000000", 1).unwrap_err();
        assert!(err.contains("runs on 2 GPUs"), "{err}");
        // Device 1 holds more weights than device 0, so less KV.
        let err = check("16000000000,16000000000", 2).unwrap_err();
        assert!(err.contains("device 1:"), "{err}");
    }

    /// A pinned deployment may run the `cpu` executor, on the release's CPU
    /// image with no GPU, from verified read-only weights like any other; a
    /// GPU, GPU evidence, the GPU image or GPU access in the container is
    /// refused with it, and its env takes none of the CUDA executor's
    /// settings.
    #[test]
    fn a_cpu_deployment_is_pinned_without_gpus() {
        let fixture = DeploymentFixture::cpu(Architecture::MimoV26Flash);
        let (config, sidecar) = (fixture.config_yaml(), fixture.sidecar_json());
        let d =
            check_deployment("config", config.as_bytes(), "sidecar", sidecar.as_bytes()).unwrap();
        assert_eq!(
            d.measured.executor,
            ExecutorSettings::Cpu { kv_blocks: 4096 }
        );
        assert_eq!(d.expected_gpus, None);
        assert_eq!(d.platform, DeploymentPlatform::SevSnp);
        assert_eq!(d.measured.weights_storage, WeightsStorage::VerifiedReadonly);
        // On TDX too.
        let tdx = DeploymentFixture {
            tee: FixtureTee::Tdx,
            ..fixture.clone()
        }
        .sidecar_json();
        let d = check_deployment("config", config.as_bytes(), "sidecar", tdx.as_bytes()).unwrap();
        assert_eq!(d.platform.tee(), Tee::Tdx);

        let refused = |config: &str, sidecar: &str| {
            check_deployment("config", config.as_bytes(), "sidecar", sidecar.as_bytes())
                .unwrap_err()
        };
        let gpu_image = edit(
            &config,
            &fixture.cvm_version(),
            &DeploymentFixture::cuda(fixture.architecture).cvm_version(),
        );
        assert!(refused(&gpu_image, &sidecar).contains("plain CPU image"));
        let gpus = edit(&config, "shim:\n", "gpus: 1\nshim:\n");
        assert!(refused(&gpus, &sidecar).contains("attaches no GPUs"));
        let evidence = edit(
            &sidecar,
            "  \"sev_snp\"",
            "  \"expected_gpus\": 1,\n  \"sev_snp\"",
        );
        assert!(refused(&config, &evidence).contains("attaches no GPUs"));
        let runtime = edit(
            &config,
            "    models: [\"weights\"]\n",
            "    runtime: nvidia\n    models: [\"weights\"]\n",
        );
        assert!(refused(&runtime, &sidecar).contains("takes no `runtime` or `gpus`"));
        let writable = edit(&config, "\"verified-readonly\"", "\"dev-writable\"");
        assert!(refused(&writable, &sidecar).contains("verified-readonly"));
        let cc = edit(
            &config,
            "      - ENGINE_MAX_MODEL_LEN",
            "      - ENGINE_GPU_CC: \"required\"\n      - ENGINE_MAX_MODEL_LEN",
        );
        assert!(refused(&cc, &sidecar).contains("only to the cuda executor"));
    }
}
