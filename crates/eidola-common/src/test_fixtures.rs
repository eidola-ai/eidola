//! Fixtures for tests of engine deployments, here and in the crates that read
//! or measure one. Behind the `test-fixtures` feature, which only
//! dev-dependencies enable.
//!
//! A test that needs a valid deployment renders a [`DeploymentFixture`]; a
//! test of how the text itself is read makes its change with [`edit`]. The
//! fixture writes its YAML and JSON out by hand rather than through the
//! parser's types, so the two cannot share a mistake; the committed
//! deployments are checked beside it.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::architecture::Architecture;
use crate::engine_deployment::env;

/// `text` with its one `from` replaced by `to`.
///
/// # Panics
///
/// Unless `from` occurs exactly once: an edit that changes nothing would leave
/// a test passing on the text it meant to change.
#[track_caller]
pub fn edit(text: &str, from: &str, to: &str) -> String {
    let found = text.matches(from).count();
    assert_eq!(found, 1, "{from:?} occurs {found} times, not once");
    text.replacen(from, to, 1)
}

/// `text` with every `from` replaced by `to`, for a change that means to hit
/// several places.
///
/// # Panics
///
/// If `from` does not occur.
#[track_caller]
pub fn edit_all(text: &str, from: &str, to: &str) -> String {
    assert!(text.contains(from), "{from:?} does not occur");
    text.replace(from, to)
}

/// The weights a [`DeploymentFixture`] serves.
#[derive(Clone, Debug)]
pub struct FixtureWeights {
    pub sha256: String,
    /// `<owner>/<name>`.
    pub repo: String,
    pub revision: String,
    /// The modelwrap pack's data size.
    pub pack_bytes: u64,
}

/// The TEE a [`DeploymentFixture`] is pinned on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FixtureTee {
    /// On the machines of `tdx-b300-prod`, a policy of the platform
    /// endorsements release `platform-v0.1.11`.
    Tdx,
    SevSnp,
}

/// A valid engine deployment, to be changed field by field and rendered. What
/// follows from the executor (the image's `+gpu` tag, the container's GPU
/// access) and from the GPU count (the evidence asked for) is derived, so a
/// fixture cannot disagree with itself by accident.
#[derive(Clone, Debug)]
pub struct DeploymentFixture {
    pub architecture: Architecture,
    pub weights: FixtureWeights,
    /// The platform release, without the GPU image's tag.
    pub release: String,
    /// The SHA-256 of that release's manifest, pinned inline.
    pub manifest_sha256: String,
    pub cpus: u32,
    pub memory_mib: u64,
    /// GPUs attached and attested.
    pub gpus: u64,
    /// The measured environment by unprefixed name ([`env`]).
    pub env: BTreeMap<&'static str, String>,
    pub tee: FixtureTee,
}

impl DeploymentFixture {
    /// `architecture` on the `cuda` executor and TDX, a GPU and a KV budget
    /// for each device it runs on.
    pub fn cuda(architecture: Architecture) -> Self {
        let devices = architecture.devices().len();
        let mut fixture = Self::on_no_executor(architecture);
        fixture.gpus = devices as u64;
        fixture.env.extend([
            (env::EXECUTOR, "cuda".to_string()),
            (env::KV_DEVICE_BYTES, vec!["68719476736"; devices].join(",")),
            (env::KERNELS_DIR, "/opt/eidola/kernels".into()),
            (env::CUDA_GRAPHS, "on".into()),
            (env::GPU_CC, "required".into()),
        ]);
        fixture
    }

    /// `architecture` on the `cpu` executor and SEV-SNP, with no GPU.
    pub fn cpu(architecture: Architecture) -> Self {
        let mut fixture = Self::on_no_executor(architecture);
        fixture.tee = FixtureTee::SevSnp;
        fixture.env.extend([
            (env::EXECUTOR, "cpu".to_string()),
            (env::KV_BLOCKS, "4096".into()),
        ]);
        fixture
    }

    fn on_no_executor(architecture: Architecture) -> Self {
        let env = [
            (env::WEIGHTS_DIR, "/tinfoil/models/weights"),
            (env::WEIGHTS_STORAGE, "verified-readonly"),
            (env::BIND_ADDR, "0.0.0.0:8080"),
            (env::KV_BLOCK_SIZE, "16"),
            (env::MAX_MODEL_LEN, "131072"),
            (env::MAX_SEQS, "64"),
            (env::MAX_BATCHED_TOKENS, "8192"),
            (env::MAX_PREFILL_CHUNK, "4096"),
            (env::DRAFT_TOKENS, "3"),
            (env::MAX_REQUESTS, "8"),
            (env::PREFIX_CACHE, "true"),
            (env::CACHE_IDLE_TTL_SECS, "900"),
            (env::CACHE_MAX_AGE_SECS, "7200"),
            (env::KV_HOST_BYTES, "34359738368"),
        ];
        let mut env: BTreeMap<_, _> = env.map(|(k, v)| (k, v.to_string())).into();
        if architecture.drafter_is_a_pack() {
            env.insert(env::DRAFTER_DIR, "/tinfoil/models/drafter".into());
            env.insert(env::DRAFTER_SHA256, "6".repeat(64));
        }
        Self {
            architecture,
            weights: FixtureWeights {
                sha256: "3".repeat(64),
                repo: "example/fixture-model".into(),
                revision: "4".repeat(40),
                pack_bytes: 17_419_419_648,
            },
            release: "0.0.0-test".into(),
            manifest_sha256: "1".repeat(64),
            cpus: 16,
            memory_mib: 65_536,
            gpus: 0,
            env,
            tee: FixtureTee::Tdx,
        }
    }

    /// The fixture with one measured variable set.
    pub fn with_env(mut self, name: &'static str, value: impl Into<String>) -> Self {
        self.env.insert(name, value.into());
        self
    }

    /// The fixture drafting `k` tokens, without a drafter's weights if none.
    pub fn with_drafts(mut self, k: u32) -> Self {
        if k == 0 {
            self.env.remove(env::DRAFTER_DIR);
            self.env.remove(env::DRAFTER_SHA256);
        }
        self.with_env(env::DRAFT_TOKENS, k.to_string())
    }

    /// Its drafter's weights are a pack of their own.
    fn has_drafter(&self) -> bool {
        self.env.contains_key(env::DRAFTER_DIR)
    }

    fn on_gpus(&self) -> bool {
        self.env[env::EXECUTOR] == "cuda"
    }

    /// The config's `cvm-version`: the release's image for the executor, with
    /// its manifest's hash.
    pub fn cvm_version(&self) -> String {
        let tag = if self.on_gpus() { "+gpu" } else { "" };
        format!("{}{tag}@sha256:{}", self.release, self.manifest_sha256)
    }

    /// The deployment's `tinfoil-config.yml`.
    pub fn config_yaml(&self) -> String {
        let w = &self.weights;
        let gpus = match self.gpus {
            0 => String::new(),
            n => format!("gpus: {n}\n"),
        };
        let gpu_access = if self.on_gpus() {
            "    runtime: nvidia\n    gpus: all\n"
        } else {
            ""
        };
        let (drafter, mounts) = if self.has_drafter() {
            let pack = format!(
                r#"  - name: "drafter"
    repo: "example/fixture-drafter@{}"
    mpk: "{}_4096_3892cd2f-a06e-5aee-8276-93140b9f06ed"
    schema: 2
"#,
                "7".repeat(40),
                "8".repeat(64),
            );
            (pack, r#""weights", "drafter""#)
        } else {
            (String::new(), r#""weights""#)
        };
        let mut env = String::new();
        let served = [(env::MODEL_ID, &w.sha256), (env::WEIGHTS_SHA256, &w.sha256)];
        for (name, value) in served
            .into_iter()
            .chain(self.env.iter().map(|(k, v)| (*k, v)))
        {
            writeln!(env, "      - ENGINE_{name}: \"{value}\"").unwrap();
        }
        format!(
            r#"cvm-version: {cvm_version}
cpus: {cpus}
memory: {memory}
{gpus}models:
  - name: "weights"
    repo: "{repo}@{revision}"
    mpk: "{root}_{pack}_3892cd2f-a06e-5aee-8276-93140b9f06ec"
    schema: 2
{drafter}shim:
  upstream-port: 8080
  paths:
    - /*
containers:
  - name: "eidola-server-engine"
    image: "ghcr.io/eidola-ai/eidola-server-engine@sha256:{image}"
{gpu_access}    models: [{mounts}]
    secrets:
      - ENGINE_GATEWAY_TOKEN
      - ENGINE_OTEL_EXPORTER_OTLP_ENDPOINT
      - ENGINE_OTEL_EXPORTER_OTLP_HEADERS
    env:
      - EIDOLA_ENV_PREFIX: "ENGINE_"
{env}"#,
            cvm_version = self.cvm_version(),
            cpus = self.cpus,
            memory = self.memory_mib,
            repo = w.repo,
            revision = w.revision,
            root = "5".repeat(64),
            pack = w.pack_bytes,
            image = "2".repeat(64),
        )
    }

    /// The deployment's `deployment.json`.
    pub fn sidecar_json(&self) -> String {
        let expected_gpus = match self.gpus {
            0 => String::new(),
            n => format!("  \"expected_gpus\": {n},\n"),
        };
        let drafter = if self.has_drafter() {
            format!(
                "  \"drafter\": {{ \"repo\": \"example/fixture-drafter\", \"revision\": \"{}\" }},\n",
                "7".repeat(40)
            )
        } else {
            String::new()
        };
        let tee = match self.tee {
            FixtureTee::SevSnp => "  \"sev_snp\": {}",
            FixtureTee::Tdx => {
                r#"  "tdx": {
    "platform_endorsements": {
      "release": "platform-v0.1.11",
      "sha256": "ba0ccfbe8fb8a92d77a072ffeab362dc4b67faa0c88e7114eee7939ad9dd9548",
      "policy": "tdx-b300-prod"
    },
    "dynamic_platform": "true",
    "cached_keys": "true",
    "smt_enabled": "false"
  }"#
            }
        };
        format!(
            r#"{{
  "architecture": "{architecture}",
  "weights": {{
    "repo": "{repo}",
    "revision": "{revision}"
  }},
{drafter}{expected_gpus}{tee}
}}
"#,
            architecture = self.architecture,
            repo = self.weights.repo,
            revision = self.weights.revision,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_edit_changes_exactly_one_place() {
        assert_eq!(edit("a b c", "b", "x"), "a x c");
        assert_eq!(edit_all("a b b", "b", "x"), "a x x");
        for f in [
            || edit("a b c", "d", "x"),
            || edit("a b b", "b", "x"),
            || edit_all("a b c", "d", "x"),
        ] {
            assert!(std::panic::catch_unwind(f).is_err());
        }
    }

    /// Every architecture's fixture, on either executor and either TEE, is a
    /// deployment that checks, and reads back as what it was given.
    #[cfg(feature = "deployment")]
    #[test]
    fn every_architectures_fixture_is_a_deployment() {
        use crate::engine_deployment::Tee;
        use crate::engine_deployment::deployment::check_deployment;
        for architecture in Architecture::ALL {
            if !architecture.is_implemented() {
                continue;
            }
            for (fixture, budgets) in [
                (
                    DeploymentFixture::cuda(architecture),
                    architecture.devices().len(),
                ),
                (DeploymentFixture::cpu(architecture), 0),
            ] {
                for (tee, read) in [
                    (FixtureTee::Tdx, Tee::Tdx),
                    (FixtureTee::SevSnp, Tee::SevSnp),
                ] {
                    let fixture = DeploymentFixture {
                        tee,
                        ..fixture.clone()
                    };
                    let d = check_deployment(
                        "config",
                        fixture.config_yaml().as_bytes(),
                        "sidecar",
                        fixture.sidecar_json().as_bytes(),
                    )
                    .unwrap_or_else(|e| panic!("{architecture}: {e}"));
                    assert_eq!(d.architecture, architecture);
                    assert_eq!(d.cvm_version, fixture.cvm_version());
                    assert_eq!(d.measured.weights_sha256, fixture.weights.sha256);
                    assert_eq!(d.measured.executor.kv_device_budgets().len(), budgets);
                    assert_eq!(d.expected_gpus.unwrap_or(0), fixture.gpus);
                    assert_eq!(d.platform.tee(), read);
                }
            }
        }
    }
}
