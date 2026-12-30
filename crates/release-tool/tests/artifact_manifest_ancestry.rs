//! No job that can hold a signing key feeds `artifact-manifest.json`.
//!
//! The manifest is the one document anyone can regenerate byte for byte from
//! source, on a machine that holds no key. `scripts/check-manifest-determinism.py`
//! holds the document to that; this holds the workflow that composes it: no
//! ancestor of the `artifact-manifest` job may be a signing job, and no job
//! computing part of the manifest may be granted the signing environment, so a
//! key-dependent value has no path into it.
//!
//! What cannot be known from the file is refused, never assumed harmless: an
//! environment computed by an expression, a call to another workflow, a merge
//! key.

use std::collections::BTreeMap;

use serde_yaml::Value;

const MANIFEST_JOB: &str = "artifact-manifest";
const SIGNING_ENVIRONMENT: &str = "apple-signing";

/// Expressions for `environment:` that have been read and shown to produce no
/// signing environment: write credentials for a cache and for the build-input
/// mirror, on `main` pushes only. Adding one is a review moment.
const PERMITTED_ENVIRONMENTS: [&str; 2] = [
    "${{ (github.event_name == 'push' && github.ref == 'refs/heads/main') && 'cachix-write' || '' }}",
    "${{ (github.event_name == 'push' && github.ref == 'refs/heads/main') && 'mirror-write' || '' }}",
];

#[derive(Debug)]
struct Job {
    needs: Vec<String>,
    environment: Option<String>,
    calls_a_workflow: bool,
    /// Runs the manifest script or exports a partial.
    produces_a_partial: bool,
}

impl Job {
    fn read(name: &str, body: &Value) -> Result<Self, String> {
        let body = body
            .as_mapping()
            .ok_or_else(|| format!("job `{name}` is not a mapping"))?;
        for key in body.keys() {
            match key.as_str() {
                Some("<<") => return Err(format!("job `{name}` uses a merge key")),
                Some(_) => {}
                None => return Err(format!("job `{name}` has a key that is not a string")),
            }
        }
        let needs = match body.get("needs") {
            None => Some(Vec::new()),
            Some(Value::String(one)) => Some(vec![one.clone()]),
            Some(Value::Sequence(all)) => {
                all.iter().map(|n| n.as_str().map(str::to_string)).collect()
            }
            Some(_) => None,
        }
        .ok_or_else(|| format!("job `{name}` has a `needs:` that is not job names"))?;
        let environment = match body.get("environment") {
            None => None,
            Some(value) => Some(
                value
                    .as_str()
                    .or_else(|| value.as_mapping()?.get("name")?.as_str())
                    .ok_or_else(|| format!("job `{name}` has an `environment:` without a name"))?
                    .to_string(),
            ),
        };
        Ok(Self {
            needs,
            environment,
            calls_a_workflow: body.contains_key("uses"),
            produces_a_partial: body.iter().any(|(key, value)| {
                [key, value].iter().any(|v| {
                    mentions(v, "artifact-manifest.sh") || mentions(v, "artifact_manifest")
                })
            }),
        })
    }

    /// Environment names are case-insensitive to GitHub.
    fn may_hold_a_signing_key(&self) -> bool {
        self.environment
            .as_ref()
            .is_some_and(|e| e.to_ascii_lowercase().contains(SIGNING_ENVIRONMENT))
    }

    fn has_an_unknown_environment(&self) -> bool {
        self.environment.as_ref().is_some_and(|e| {
            let e = e.split_whitespace().collect::<Vec<_>>().join(" ");
            e.contains("${{") && !PERMITTED_ENVIRONMENTS.contains(&e.as_str())
        })
    }
}

/// Whether any string in `value`, a mapping's keys included, contains `text`.
fn mentions(value: &Value, text: &str) -> bool {
    match value {
        Value::String(s) => s.contains(text),
        Value::Sequence(items) => items.iter().any(|v| mentions(v, text)),
        Value::Mapping(map) => map
            .iter()
            .any(|(k, v)| mentions(k, text) || mentions(v, text)),
        Value::Tagged(tagged) => mentions(&tagged.value, text),
        _ => false,
    }
}

/// Every way `workflow` could let a signing key reach the manifest.
fn violations(workflow: &str) -> Vec<String> {
    // The parser resolves aliases, as GitHub does, and refuses a repeated key.
    let document: Value = match serde_yaml::from_str(workflow) {
        Ok(document) => document,
        Err(e) => return vec![format!("not readable as one YAML document: {e}")],
    };
    let Some(bodies) = document.get("jobs").and_then(Value::as_mapping) else {
        return vec!["no `jobs:` mapping".into()];
    };
    let mut out = Vec::new();
    let mut jobs = BTreeMap::new();
    for (name, body) in bodies {
        let Some(name) = name.as_str() else {
            out.push(format!("a job whose name is not a string: {name:?}"));
            continue;
        };
        match Job::read(name, body) {
            Ok(job) => {
                jobs.insert(name, job);
            }
            Err(e) => out.push(e),
        }
    }

    // Every ancestor, not the direct `needs:` alone: a job in between is under
    // no obligation to drop what a signing job handed it.
    let mut path_to = BTreeMap::from([(MANIFEST_JOB, MANIFEST_JOB.to_string())]);
    let mut queue = vec![MANIFEST_JOB];
    while let Some(name) = queue.pop() {
        let path = path_to[name].clone();
        let Some(job) = jobs.get(name) else {
            out.push(format!("no readable job `{name}` ({path})"));
            continue;
        };
        // The name is a backstop for a signing job not yet given its environment.
        if job.may_hold_a_signing_key() || name.to_ascii_lowercase().contains("sign") {
            out.push(format!("signing job `{name}` feeds the manifest ({path})"));
        }
        if job.calls_a_workflow {
            out.push(format!("`{name}` calls another workflow ({path})"));
        }
        if job.has_an_unknown_environment() {
            out.push(format!("`{name}` computes its `environment:` ({path})"));
        }
        for need in &job.needs {
            if !path_to.contains_key(need.as_str()) {
                path_to.insert(need, format!("{path} -> {need}"));
                queue.push(need);
            }
        }
    }

    for (name, job) in jobs.iter().filter(|(name, _)| !path_to.contains_key(*name)) {
        if job.produces_a_partial
            && (job.may_hold_a_signing_key() || job.has_an_unknown_environment())
        {
            out.push(format!(
                "`{name}` runs the manifest script and may hold the signing key"
            ));
        }
    }
    out
}

#[test]
fn no_signing_job_feeds_the_manifest() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../.github/workflows/artifacts.yml"
    );
    let workflow = std::fs::read_to_string(path).unwrap();
    assert_eq!(violations(&workflow), [] as [String; 0]);
}

/// A workflow of `jobs` (indented by two), with the manifest job needing `apple`.
fn workflow(jobs: &str) -> String {
    format!(
        "on: push\njobs:\n{jobs}\n  artifact-manifest:\n    needs: [oci, apple]\n    steps:\n      \
         - run: ./scripts/artifact-manifest.sh verify-full\n  oci:\n    environment: {}\n    \
         steps: []\n",
        PERMITTED_ENVIRONMENTS[1]
    )
}

#[test]
fn a_workflow_without_a_signing_ancestor_passes() {
    // A signing job downstream of the manifest is where one belongs.
    let ok = workflow(
        "  apple:\n    environment: {name: release, url: x}\n    steps: []\n  \
         sign:\n    needs: artifact-manifest\n    environment: apple-signing\n    steps: []",
    );
    assert_eq!(violations(&ok), [] as [String; 0]);
}

#[test]
fn every_path_from_a_signing_key_to_the_manifest_is_refused() {
    let cases = [
        (
            "a signing ancestor",
            "  apple:\n    environment: apple-signing\n    steps: []",
            "signing job `apple`",
        ),
        (
            "environment names are case-insensitive",
            "  apple:\n    environment: Apple-Signing\n    steps: []",
            "signing job `apple`",
        ),
        (
            "the mapping form, escaped",
            "  apple:\n    environment:\n      name: \"apple\\u002dsigning\"\n    steps: []",
            "signing job `apple`",
        ),
        (
            "through an alias",
            "  other:\n    environment: &e apple-signing\n    steps: []\n  \
             apple:\n    environment: *e\n    steps: []",
            "signing job `apple`",
        ),
        (
            "two hops away",
            "  apple:\n    \"nee\\u0064s\": >-\n      wrap\n    steps: []\n  \
             wrap: {environment: apple-signing, steps: []}",
            "artifact-manifest -> apple -> wrap",
        ),
        (
            "named for signing, without its environment",
            "  apple:\n    needs: code-sign\n    steps: []\n  code-sign:\n    steps: []",
            "signing job `code-sign`",
        ),
        (
            "a computed environment",
            "  apple:\n    environment: ${{ format('{0}-{1}', 'apple', 'signing') }}\n    \
             steps: []",
            "`apple` computes its `environment:`",
        ),
        (
            "a called workflow",
            "  apple:\n    uses: ./.github/workflows/other.yml",
            "`apple` calls another workflow",
        ),
        (
            "a merge key",
            "  apple:\n    <<: {environment: apple-signing}\n    steps: []",
            "job `apple` uses a merge key",
        ),
        (
            "an environment without a name",
            "  apple:\n    environment: {url: x}\n    steps: []",
            "job `apple` has an `environment:` without a name",
        ),
        (
            "an undefined dependency",
            "  apple:\n    needs: elsewhere\n    steps: []",
            "no readable job `elsewhere`",
        ),
        (
            "a repeated key",
            "  apple:\n    needs: oci\n    needs: wrap\n    steps: []",
            "not readable as one YAML document",
        ),
        (
            "a partial computed beside the graph",
            "  apple:\n    steps: []\n  extra:\n    environment: apple-signing\n    steps:\n      \
             - run: ./scripts/artifact-manifest.sh print-oci",
            "`extra` runs the manifest script",
        ),
        (
            "a partial exported beside the graph",
            "  apple:\n    steps: []\n  extra:\n    environment: ${{ inputs.e }}\n    \
             outputs:\n      artifact_manifest: x\n    steps: []",
            "`extra` runs the manifest script",
        ),
    ];
    for (what, jobs, expected) in cases {
        let found = violations(&workflow(jobs));
        assert!(
            found.iter().any(|v| v.contains(expected)),
            "{what}: {found:?}"
        );
    }
    assert!(
        violations("on: push\njobs:\n  oci:\n    steps: []\n")[0].contains("artifact-manifest")
    );
}
