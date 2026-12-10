//! Which of a CI job's Nix store paths go to the mirror through
//! `/nix/upload/` (`eidola-input-mirror nix-uploads`).
//!
//! A job's builds substitute what cache.nixos.org has through the proxy, which
//! mirrors it as it serves it. What they fetched themselves is what to upload:
//! the outputs of fixed-output derivations (sources, toolchains, crates) and
//! the flake's inputs. Both are content-addressed by a hash their source pins,
//! so Nix takes them from the mirror without a signature. Store paths Nix made
//! from the checkout itself are content-addressed too, but are neither: they
//! have no deriver and are not flake inputs, and stay out of the mirror.

use std::collections::BTreeSet;

use anyhow::Context as _;
use serde_json::Value;

/// The store paths to upload, sorted: from `path_info`, the output of
/// `nix path-info --all --json` (an object keyed by store path, or an array
/// of objects with a `path`), those that are content-addressed and either
/// have a deriver or are an input in `flake_archive`, the output of
/// `nix flake archive --json --dry-run`. Derivation files are not uploaded.
pub fn select(path_info: &Value, flake_archive: &Value) -> anyhow::Result<Vec<String>> {
    let mut inputs = BTreeSet::new();
    if let Some(top) = flake_archive.get("inputs") {
        collect_inputs(top, &mut inputs);
    }
    let infos: Vec<(&str, &Value)> = match path_info {
        Value::Object(map) => map
            .iter()
            .map(|(path, info)| (path.as_str(), info))
            .collect(),
        Value::Array(items) => items
            .iter()
            .map(|info| {
                let path = info
                    .get("path")
                    .and_then(Value::as_str)
                    .context("a path-info entry without a path")?;
                Ok((path, info))
            })
            .collect::<anyhow::Result<_>>()?,
        _ => anyhow::bail!("path-info is neither an object nor an array"),
    };
    let mut selected = BTreeSet::new();
    for (path, info) in infos {
        let present = |field: &str| info.get(field).is_some_and(|v| !v.is_null());
        if path.ends_with(".drv") || !present("ca") {
            continue;
        }
        if present("deriver") || inputs.contains(path) {
            selected.insert(path.to_owned());
        }
    }
    Ok(selected.into_iter().collect())
}

/// Every input's `path` under a flake archive's `inputs`, recursively.
fn collect_inputs(inputs: &Value, out: &mut BTreeSet<String>) {
    let Some(inputs) = inputs.as_object() else {
        return;
    };
    for input in inputs.values() {
        if let Some(path) = input.get("path").and_then(Value::as_str) {
            out.insert(path.to_owned());
        }
        if let Some(nested) = input.get("inputs") {
            collect_inputs(nested, out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn selects_fetched_content_addressed_paths() {
        let archive = json!({
            "path": "/nix/store/self-source",
            "inputs": {
                "nixpkgs": { "path": "/nix/store/nixpkgs-source", "inputs": {} },
                "crane": {
                    "path": "/nix/store/crane-source",
                    "inputs": { "systems": { "path": "/nix/store/systems-source", "inputs": {} } }
                }
            }
        });
        let ca = "fixed:r:sha256:0addczm9fjxkwraq3rf9z66ndy1w8scg7pi05xdyf4rjpl2h73gj";
        let info = json!({
            // A fixed-output derivation's output.
            "/nix/store/serde-1.0.crate": { "ca": ca, "deriver": "/nix/store/x.drv" },
            // Flake inputs, nested ones included.
            "/nix/store/nixpkgs-source": { "ca": ca, "deriver": null },
            "/nix/store/systems-source": { "ca": ca },
            // The checkout, and a source filtered from it.
            "/nix/store/self-source": { "ca": ca, "deriver": null },
            "/nix/store/filtered-source": { "ca": ca, "deriver": null },
            // Built here, or substituted signed.
            "/nix/store/eidola-gui": { "ca": null, "deriver": "/nix/store/y.drv" },
            // A derivation.
            "/nix/store/x.drv": { "ca": "text:sha256:abc", "deriver": null },
        });
        assert_eq!(
            select(&info, &archive).unwrap(),
            [
                "/nix/store/nixpkgs-source",
                "/nix/store/serde-1.0.crate",
                "/nix/store/systems-source",
            ]
        );
        let array = json!([
            { "path": "/nix/store/serde-1.0.crate", "ca": ca, "deriver": "/nix/store/x.drv" },
            { "path": "/nix/store/self-source", "ca": ca },
        ]);
        assert_eq!(
            select(&array, &archive).unwrap(),
            ["/nix/store/serde-1.0.crate"]
        );
        assert!(select(&json!("x"), &archive).is_err());
    }
}
