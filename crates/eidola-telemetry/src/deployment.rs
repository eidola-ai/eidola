//! Tinfoil mounts the measured launch bytes read-only at /tinfoil/config.json.
//! Use it only for operational metadata. The deployment digest alone cannot
//! establish trust. Keep config contents and parsing errors out of logs.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use opentelemetry::{Array, KeyValue, Value};
use serde::Deserialize;
use sha2::{Digest, Sha256};

// The platform's limit (eidola_common::platform_config::MAX_CONFIG_BYTES).
const MAX_CONFIG_BYTES: u64 = 1 << 20;

#[derive(Deserialize)]
struct Config {
    containers: Vec<Container>,
}

#[derive(Deserialize)]
struct Container {
    name: String,
    image: String,
}

/// Identify the binary's own image even when it shares a VM with another
/// service. Emit all three fields together or leave the deployment unknown.
pub(super) fn attributes(path: &Path, container_name: &str) -> Option<[KeyValue; 3]> {
    if !path.is_file() {
        return None;
    }
    let mut bytes = Vec::new();
    File::open(path)
        .ok()?
        .take(MAX_CONFIG_BYTES + 1)
        .read_to_end(&mut bytes)
        .ok()?;
    if bytes.len() as u64 > MAX_CONFIG_BYTES {
        return None;
    }

    let config: Config = serde_json::from_slice(&bytes).ok()?;
    let mut matches = config
        .containers
        .into_iter()
        .filter(|c| c.name == container_name);
    let image = matches.next()?.image;
    if matches.next().is_some() {
        return None;
    }
    let digest = image.strip_prefix(&format!("ghcr.io/eidola-ai/{container_name}@sha256:"))?;
    if digest.len() != 64
        || !digest
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    {
        return None;
    }

    // Hash the original bytes. Even a semantically equivalent JSON encoding
    // could give a different launch digest.
    let deployment = hex::encode(Sha256::digest(&bytes));
    Some([
        KeyValue::new("service.version", format!("sha256:{digest}")),
        KeyValue::new(
            "container.image.repo_digests",
            Value::Array(Array::String(vec![image.into()])),
        ),
        KeyValue::new("eidola.deployment.digest", format!("sha256:{deployment}")),
    ])
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;
    use crate::OtlpConfig;
    use opentelemetry_sdk::Resource;
    use serde_json::json;

    const ACCOUNTS: &str = "eidola-server-accounts";
    const WORKER: &str = "eidola-billing-worker";

    fn resource(path: &Path, name: &str) -> Resource {
        let config = OtlpConfig::read_from(
            |key| match key {
                "OTEL_EXPORTER_OTLP_ENDPOINT" => Some("https://collector.example".into()),
                // Even a name override matching a sibling must not select its pin.
                "OTEL_SERVICE_NAME" => Some(WORKER.into()),
                _ => None,
            },
            name,
            path,
        )
        .unwrap();
        config.resource([KeyValue::new("service.instance.id", "this-process")])
    }

    #[test]
    fn each_process_exports_its_own_pin_and_the_shared_file_hash() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.json");
        let baseline = resource(&path, ACCOUNTS);
        let accounts = "a".repeat(64);
        let worker = "b".repeat(64);
        let config = json!({
            "containers": [
                {
                    "name": WORKER,
                    "image": format!("ghcr.io/eidola-ai/{WORKER}@sha256:{worker}")
                },
                {
                    "name": ACCOUNTS,
                    "image": format!("ghcr.io/eidola-ai/{ACCOUNTS}@sha256:{accounts}"),
                    "env": {"EXTRA": "must not be exported"}
                }
            ],
            "networks": {}
        });
        // Insignificant JSON whitespace is significant to the measurement.
        let bytes = format!("{config}\n");
        fs::write(&path, &bytes).unwrap();
        let deployment = format!("sha256:{}", hex::encode(Sha256::digest(bytes)));
        for (name, hash) in [(ACCOUNTS, accounts), (WORKER, worker)] {
            let resource = resource(&path, name);
            let get = |key: &'static str| resource.get(&key.into()).unwrap();
            assert_eq!(get("service.name"), Value::from(WORKER));
            assert_eq!(get("service.instance.id"), Value::from("this-process"));
            assert_eq!(
                get("service.version"),
                Value::from(format!("sha256:{hash}"))
            );
            assert_eq!(
                get("container.image.repo_digests"),
                Value::Array(Array::String(vec![
                    format!("ghcr.io/eidola-ai/{name}@sha256:{hash}").into()
                ]))
            );
            assert_eq!(
                get("eidola.deployment.digest"),
                Value::from(deployment.clone())
            );
            assert_eq!(resource.len(), baseline.len() + 3);
        }
    }

    #[test]
    fn omit_identity_on_missing_ambiguous_or_invalid_input() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.json");
        assert!(attributes(&path, ACCOUNTS).is_none());
        let hash = "a".repeat(64);
        let repo = format!("ghcr.io/eidola-ai/{ACCOUNTS}");
        let image = format!("{repo}@sha256:{hash}");
        let entry = json!({"name": ACCOUNTS, "image": image});
        for input in [
            "{".to_string(),
            json!({"containers": [{"name": WORKER, "image": image}]}).to_string(),
            json!({"containers": [entry, entry]}).to_string(),
            format!(r#"{{"containers":[{{"name":"{ACCOUNTS}","image":"x","image":"{image}"}}]}}"#),
        ] {
            fs::write(&path, input).unwrap();
            assert!(attributes(&path, ACCOUNTS).is_none());
        }
        for invalid in [
            format!("ghcr.io/eidola-ai/{WORKER}@sha256:{hash}"),
            format!("another.example/{ACCOUNTS}@sha256:{hash}"),
            format!("{repo}:latest"),
            format!("{repo}@sha256:{}", &hash[..63]),
            format!("{image}0"),
            format!("{repo}@sha256:{}", hash.to_uppercase()),
            format!("{repo}@sha256:{}", "g".repeat(64)),
        ] {
            let config = json!({"containers":[{"name": ACCOUNTS, "image": invalid}]});
            fs::write(&path, config.to_string()).unwrap();
            assert!(attributes(&path, ACCOUNTS).is_none());
        }
    }

    #[test]
    fn never_hash_a_truncated_config() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.json");
        let image = format!("ghcr.io/eidola-ai/{ACCOUNTS}@sha256:{}", "0".repeat(64));
        let mut bytes = json!({"containers":[{"name": ACCOUNTS, "image": image}]})
            .to_string()
            .into_bytes();
        bytes.resize(MAX_CONFIG_BYTES as usize, b' ');
        fs::write(&path, &bytes).unwrap();
        assert!(attributes(&path, ACCOUNTS).is_some());
        bytes.push(b' ');
        fs::write(&path, &bytes).unwrap();
        assert!(attributes(&path, ACCOUNTS).is_none());
    }
}
