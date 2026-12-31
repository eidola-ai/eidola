//! `releases/trust/engine-enclaves.json` as typed data: the one parse every
//! reader of the file uses.
//!
//! The file names, per weights hash, the inference-engine deployments a build
//! accepts, each with its attestation pin in this crate's own shape
//! ([`AllowedMeasurement`]). The gateway's build checks it against the
//! committed deployment configs and the running gateway reads its pins with
//! this; the client's build reads it with this too, to pin the engines a
//! client may talk to directly. So a file one build accepts is a file every
//! reader can read. Every level is strict: unknown members and repeated
//! members are refused, the latter including a weights hash repeated in
//! `models` (which a plain map would silently collapse to its last value).
//!
//! Parsing authenticates nothing: what the file is worth is the build that
//! embedded it.

use std::collections::BTreeMap;

use crate::measurement::AllowedMeasurement;
use serde::{Deserialize, Deserializer, Serialize};

/// The whole file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EngineEnclaves {
    pub schema_version: u64,
    #[serde(deserialize_with = "unique_keys")]
    pub models: BTreeMap<String, Vec<Deployment>>,
}

/// One accepted deployment of a model.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Deployment {
    pub config: String,
    pub config_sha256: String,
    pub cvm_version: String,
    /// In the attesting client's own shape.
    pub pin: AllowedMeasurement,
    pub weights: Weights,
    pub prompt_cache: PromptCache,
}

/// A model's weights: the engine's weights hash and where the bytes came
/// from.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Weights {
    pub sha256: String,
    pub repo: String,
    pub revision: String,
}

/// A model's prompt-cache retention, as its deployments' configs set it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PromptCache {
    pub enabled: bool,
    pub idle_ttl_secs: u64,
    pub max_age_secs: u64,
}

/// Parse the file strictly.
pub fn parse(json: &[u8]) -> Result<EngineEnclaves, String> {
    serde_json::from_slice(json).map_err(|e| format!("engine-enclaves.json: {e}"))
}

/// A map whose keys must all differ.
fn unique_keys<'de, D, V>(d: D) -> Result<BTreeMap<String, V>, D::Error>
where
    D: Deserializer<'de>,
    V: Deserialize<'de>,
{
    struct Visitor<V>(std::marker::PhantomData<V>);
    impl<'de, V: Deserialize<'de>> serde::de::Visitor<'de> for Visitor<V> {
        type Value = BTreeMap<String, V>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("an object with distinct keys")
        }
        fn visit_map<A: serde::de::MapAccess<'de>>(
            self,
            mut map: A,
        ) -> Result<Self::Value, A::Error> {
            let mut out = BTreeMap::new();
            while let Some((key, value)) = map.next_entry::<String, V>()? {
                if out.contains_key(&key) {
                    return Err(serde::de::Error::custom(format!("duplicate key {key:?}")));
                }
                out.insert(key, value);
            }
            Ok(out)
        }
    }
    d.deserialize_map(Visitor(std::marker::PhantomData))
}
