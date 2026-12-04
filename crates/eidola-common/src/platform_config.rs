//! The bytes a platform config is measured as.
//!
//! A deployment's config reaches every report its enclave produces: the host
//! passes the SHA-256 of the config at launch (SEV-SNP HOST_DATA, the first
//! 32 bytes of TDX MRCONFIGID) and the guest refuses to boot unless the config
//! it was given hashes to it. Which bytes are hashed depends on the platform
//! release the config pins:
//!
//! - Before `cvm-version` [`JSON_CONFIG_MIN_VERSION`], the config file's own
//!   bytes, YAML as written.
//! - From that release on, the config's **JSON form**: the provider's CLI
//!   translates the YAML (`tinfoil container config <file>` prints the result
//!   and its digest), and the platform stores, measures and boots that.
//!
//! [`measured`] returns those bytes and [`measured_sha256`] their digest; every
//! reader that pins a config hash (the measurer, the gateway's build) computes
//! it here, so none can hash the other form.
//!
//! # The translation
//!
//! The JSON form is the provider's `tinfoil-config` `yamlconfig.ToJSON`
//! (v0.3.1, the version the provider's CLI and the platform's guest both
//! build with), and this module reproduces it for the configs it accepts:
//!
//! - RFC 8785 canonical JSON: no whitespace, object members sorted by UTF-16
//!   code units, minimal string escaping.
//! - The translation is driven by the schema's field types ([`CONFIG`], a
//!   copy of the provider's `Config` type): every member the YAML states
//!   appears under the same name, a member whose value is YAML null is left
//!   out, and nothing is added (defaults stay with the reader). Strings are
//!   the scalar's text; integers and booleans are JSON numbers and booleans;
//!   fractional quantities (`containers[].cpus`, `shim.rate-limit`) and the
//!   provenance `repository_id` and `commit` are strings of the text written.
//! - A network written with no settings (`egress:` alone) becomes `{}`.
//! - An environment entry's literal value becomes the text the container
//!   receives (`PORT: 8080` becomes `"8080"`).
//!
//! Where `yaml.v3`, the provider's YAML reader, gives a plain scalar a type by
//! rules of its own (`010` is octal 8 to it, `1_000` is 1000, `yes` is true
//! when read into a boolean), this module does not try to follow: it accepts
//! only the spellings whose reading is not in doubt (a decimal integer
//! without a sign or leading zero, `true` and `false`, a plain string that
//! cannot resolve to anything else) and refuses the rest with a message to
//! quote or respell the value. It also refuses anchors, aliases, explicit
//! tags, directives, merge keys, quoted or complex keys, keys set twice,
//! multiple documents, a flow-style root (a config written as JSON, which the
//! provider reads by another path) and the shim's `drain_timeout`, whose
//! duration spellings it does not reproduce, and it holds a config to the
//! provider's size limits. A refusal is never a different digest: the
//! provider's own tool is the cross-check (`artifacts.yml`'s provider
//! cross-check runs it over every committed config, and this crate's tests
//! compare with its output for each fixture).
//!
//! It does not reproduce the provider's validation of what a config says
//! (that an environment entry has one name, that a pin is present, that a
//! network's settings are known). A config the provider would refuse can
//! therefore still be given measured bytes here; no platform launches it, so
//! no report carries that digest, and the cross-check refuses it.
//!
//! The YAML is read with `unsafe-libyaml`, a port of libyaml, the same parser
//! `yaml.v3` is a port of, so scalar text (folding, escapes) is read alike.

use sha2::{Digest, Sha256};

use crate::engine_deployment::yaml_events::{Event, ScalarStyle, visit_events};

/// The first `cvm-version` whose config is measured as JSON
/// (`tinfoil-config`'s `JSONConfigMinVersion`).
pub const JSON_CONFIG_MIN_VERSION: &str = "0.15.5-rc.1";

/// The largest config the provider accepts, in bytes
/// (`tinfoil-config`'s `MaxConfigBytes`).
pub const MAX_CONFIG_BYTES: usize = 1 << 20;

/// The largest integer a JSON config carries, 2^53-1, which every JSON reader
/// reads exactly.
const MAX_JSON_INTEGER: i64 = (1 << 53) - 1;

/// Which form a config is measured in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    /// The file's own bytes, for releases before [`JSON_CONFIG_MIN_VERSION`].
    Yaml,
    /// The canonical JSON translation.
    Json,
}

/// The bytes a config is measured as, and which form they are.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Measured {
    pub form: Form,
    pub bytes: Vec<u8>,
}

/// The measured bytes of the config `config`, read from `path` (which only
/// labels errors).
pub fn measured(config: &[u8], path: &str) -> Result<Measured, String> {
    if config.is_empty() || config.len() > MAX_CONFIG_BYTES {
        return Err(format!(
            "{path}: a config must hold between 1 and {MAX_CONFIG_BYTES} bytes"
        ));
    }
    let root = parse(config, path)?;
    let cvm_version = match &root {
        Node::Mapping { entries, .. } => entries
            .iter()
            .find(|(key, _)| key == "cvm-version")
            .and_then(|(_, node)| match node {
                Node::Scalar { value, .. } if !is_null(node) => Some(value.as_str()),
                _ => None,
            }),
        _ => None,
    }
    .ok_or_else(|| format!("{path}: the config names no cvm-version"))?;
    if !requires_json(cvm_version).map_err(|e| format!("{path}: cvm-version: {e}"))? {
        return Ok(Measured {
            form: Form::Yaml,
            bytes: config.to_vec(),
        });
    }
    let json = convert(&root, &Ty::Struct(CONFIG), "config")
        .map_err(|e| format!("{path}: {e}"))?
        .ok_or_else(|| format!("{path}: the config is empty"))?;
    let mut bytes = Vec::new();
    json.write_canonical(&mut bytes);
    if bytes.len() > MAX_CONFIG_BYTES {
        return Err(format!(
            "{path}: the config's JSON form exceeds the platform's {MAX_CONFIG_BYTES}-byte limit"
        ));
    }
    Ok(Measured {
        form: Form::Json,
        bytes,
    })
}

/// The SHA-256 of a config's measured bytes: its HOST_DATA, and the first 32
/// bytes of its MRCONFIGID.
pub fn measured_sha256(config: &[u8], path: &str) -> Result<[u8; 32], String> {
    Ok(Sha256::digest(measured(config, path)?.bytes).into())
}

/// [`measured_sha256`] as lowercase hex.
pub fn measured_sha256_hex(config: &[u8], path: &str) -> Result<String, String> {
    let digest = measured_sha256(config, path)?;
    Ok(digest.iter().map(|b| format!("{b:02x}")).collect())
}

/// Whether a config that pins `cvm_version` (with or without its
/// `@sha256:` manifest pin) is measured as JSON: whether the version is
/// [`JSON_CONFIG_MIN_VERSION`] or later by semantic-version precedence. A
/// version that is not a full semantic version is refused rather than
/// ordered.
pub fn requires_json(cvm_version: &str) -> Result<bool, String> {
    let version = cvm_version
        .split_once("@sha256:")
        .map_or(cvm_version, |(version, _)| version);
    let version = version.strip_prefix('v').unwrap_or(version);
    let ours = SemVer::parse(version)
        .ok_or_else(|| format!("{version:?} is not a semantic version such as 0.15.6"))?;
    let gate = SemVer::parse(JSON_CONFIG_MIN_VERSION).expect("the gate is a semantic version");
    Ok(ours.cmp_precedence(&gate) != std::cmp::Ordering::Less)
}

// ── Semantic versions ─────────────────────────────────────────────────────

/// `MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]`, as `golang.org/x/mod/semver`
/// reads it (the build is ignored in ordering).
struct SemVer<'a> {
    core: [u64; 3],
    prerelease: Vec<&'a str>,
}

impl<'a> SemVer<'a> {
    fn parse(text: &'a str) -> Option<Self> {
        let (text, build) = match text.split_once('+') {
            Some((text, build)) => (text, Some(build)),
            None => (text, None),
        };
        if let Some(build) = build
            && !build.split('.').all(|part| is_identifier(part, false))
        {
            return None;
        }
        let (core, prerelease) = match text.split_once('-') {
            Some((core, pre)) => (core, Some(pre)),
            None => (text, None),
        };
        let mut numbers = core.split('.');
        let mut number = || {
            let part = numbers.next()?;
            is_numeric(part).then(|| part.parse().ok()).flatten()
        };
        let core = [number()?, number()?, number()?];
        if numbers.next().is_some() {
            return None;
        }
        let prerelease: Vec<&str> = match prerelease {
            Some(pre) => pre.split('.').collect(),
            None => Vec::new(),
        };
        prerelease
            .iter()
            .all(|part| is_identifier(part, true))
            .then_some(SemVer { core, prerelease })
    }

    fn cmp_precedence(&self, other: &Self) -> std::cmp::Ordering {
        use std::cmp::Ordering;
        self.core.cmp(&other.core).then_with(|| {
            match (self.prerelease.is_empty(), other.prerelease.is_empty()) {
                (true, true) => Ordering::Equal,
                (true, false) => Ordering::Greater,
                (false, true) => Ordering::Less,
                (false, false) => {
                    for (a, b) in self.prerelease.iter().zip(&other.prerelease) {
                        let order = match (is_numeric(a), is_numeric(b)) {
                            (true, true) => a.len().cmp(&b.len()).then_with(|| a.cmp(b)),
                            (true, false) => Ordering::Less,
                            (false, true) => Ordering::Greater,
                            (false, false) => a.cmp(b),
                        };
                        if order != Ordering::Equal {
                            return order;
                        }
                    }
                    self.prerelease.len().cmp(&other.prerelease.len())
                }
            }
        })
    }
}

/// A decimal number without a leading zero.
fn is_numeric(part: &str) -> bool {
    !part.is_empty()
        && part.bytes().all(|b| b.is_ascii_digit())
        && (part.len() == 1 || !part.starts_with('0'))
}

/// A non-empty `[0-9A-Za-z-]` identifier; in a prerelease, a numeric one
/// has no leading zero.
fn is_identifier(part: &str, prerelease: bool) -> bool {
    !part.is_empty()
        && part.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
        && (!prerelease || !part.bytes().all(|b| b.is_ascii_digit()) || is_numeric(part))
}

// ── The YAML tree ─────────────────────────────────────────────────────────

/// A YAML node, as the events build it.
enum Node {
    Scalar {
        value: String,
        style: ScalarStyle,
        line: u64,
    },
    Sequence {
        items: Vec<Node>,
        line: u64,
    },
    Mapping {
        entries: Vec<(String, Node)>,
        line: u64,
    },
}

impl Node {
    fn line(&self) -> u64 {
        match self {
            Node::Scalar { line, .. }
            | Node::Sequence { line, .. }
            | Node::Mapping { line, .. } => *line,
        }
    }
}

/// A collection still being read.
enum Open {
    Sequence(Vec<Node>, u64),
    Mapping {
        entries: Vec<(String, Node)>,
        key: Option<String>,
        line: u64,
    },
}

/// The provider's limits on a config's YAML tree (`yamlconfig`): nodes,
/// counting the document node, and nesting depth, the document being level 1.
const MAX_NODES: usize = 16384;
const MAX_DEPTH: usize = 64;
/// The longest tag `yaml.v3` resolves a node to (`!!timestamp`).
const LONGEST_TAG: usize = "!!timestamp".len();

/// Read `bytes` into one document's tree, refusing every construct the
/// translation does not reproduce.
fn parse(bytes: &[u8], path: &str) -> Result<Node, String> {
    let mut stack: Vec<Open> = Vec::new();
    let mut root: Option<Node> = None;
    let mut documents = 0;
    let (mut nodes, mut node_bytes) = (0usize, 0usize);
    visit_events(bytes, path, |event, line| {
        let refuse = |what: &str| Err(format!("{path}: line {line}: {what}"));
        // The provider's reader limits a config's shape. Counted as it
        // counts, with its document node: one more than the root's nodes,
        // and one more level than the root's nesting. Its byte budget is
        // each node's text and resolved tag; every node is charged the
        // longest tag, so the count here is never below the provider's.
        if let Event::Scalar { .. } | Event::SequenceStart { .. } | Event::MappingStart { .. } =
            &event
        {
            nodes += 1;
            if nodes + 1 > MAX_NODES {
                return refuse(&format!("a config has at most {MAX_NODES} YAML nodes"));
            }
            if stack.len() + 2 > MAX_DEPTH {
                return refuse(&format!("a config nests at most {MAX_DEPTH} levels"));
            }
            let text = match &event {
                Event::Scalar { value, .. } => value.len(),
                _ => 0,
            };
            node_bytes += text + LONGEST_TAG;
            if node_bytes + LONGEST_TAG > MAX_CONFIG_BYTES {
                return refuse(&format!(
                    "a config's values total at most {MAX_CONFIG_BYTES} bytes, \
                     with {LONGEST_TAG} counted for each YAML node"
                ));
            }
        }
        let node = match event {
            Event::DocumentStart { directives } => {
                documents += 1;
                return if directives {
                    refuse("YAML directives are refused")
                } else if documents > 1 {
                    refuse("a config is one YAML document")
                } else {
                    Ok(())
                };
            }
            Event::Alias => return refuse("YAML anchors and aliases are refused"),
            Event::Scalar { anchored: true, .. }
            | Event::SequenceStart { anchored: true, .. }
            | Event::MappingStart { anchored: true, .. } => {
                return refuse("YAML anchors and aliases are refused");
            }
            Event::Scalar { tagged: true, .. }
            | Event::SequenceStart { tagged: true, .. }
            | Event::MappingStart { tagged: true, .. } => {
                return refuse("explicit YAML tags are refused");
            }
            Event::SequenceStart { .. } | Event::MappingStart { .. }
                if matches!(stack.last(), Some(Open::Mapping { key: None, .. })) =>
            {
                return refuse("mapping keys must be plain scalars");
            }
            Event::SequenceStart { .. } => {
                stack.push(Open::Sequence(Vec::new(), line));
                return Ok(());
            }
            Event::MappingStart { flow, .. } => {
                if flow && stack.is_empty() {
                    return refuse("write the config as block YAML, not a flow mapping or JSON");
                }
                stack.push(Open::Mapping {
                    entries: Vec::new(),
                    key: None,
                    line,
                });
                return Ok(());
            }
            Event::Scalar { value, style, .. } => {
                let value = std::str::from_utf8(value)
                    .map_err(|_| format!("{path}: line {line}: not UTF-8"))?
                    .to_owned();
                if let Some(Open::Mapping { entries, key, .. }) = stack.last_mut()
                    && key.is_none()
                {
                    if style != ScalarStyle::Plain {
                        return refuse("mapping keys must be plain scalars");
                    }
                    if value == "<<" {
                        return refuse("YAML merge keys are refused");
                    }
                    if entries.iter().any(|(seen, _)| *seen == value) {
                        return refuse(&format!("duplicate mapping key {value:?}"));
                    }
                    *key = Some(value);
                    return Ok(());
                }
                Node::Scalar { value, style, line }
            }
            Event::SequenceEnd => match stack.pop() {
                Some(Open::Sequence(items, line)) => Node::Sequence { items, line },
                _ => return refuse("unbalanced YAML events"),
            },
            Event::MappingEnd => match stack.pop() {
                Some(Open::Mapping {
                    entries,
                    key: None,
                    line,
                }) => Node::Mapping { entries, line },
                _ => return refuse("unbalanced YAML events"),
            },
            Event::Other => return Ok(()),
        };
        match stack.last_mut() {
            Some(Open::Sequence(items, _)) => items.push(node),
            Some(Open::Mapping { entries, key, .. }) => {
                let key = key.take().expect("a value follows its key");
                entries.push((key, node));
            }
            None => root = Some(node),
        }
        Ok(())
    })?;
    match root {
        Some(root @ Node::Mapping { .. }) => Ok(root),
        Some(_) => Err(format!("{path}: a config is a mapping")),
        None => Err(format!("{path}: the config is empty")),
    }
}

/// A plain scalar `yaml.v3` reads as null.
fn is_null(node: &Node) -> bool {
    matches!(node, Node::Scalar { value, style: ScalarStyle::Plain, .. }
        if matches!(value.as_str(), "" | "~" | "null" | "Null" | "NULL"))
}

/// A plain scalar's integer, when it is written as decimal digits with no
/// sign but a leading `-`, no leading zero, and within ±(2^53-1): the one
/// spelling every YAML reader reads as that integer and nothing else.
fn plain_integer(text: &str) -> Option<i64> {
    let digits = text.strip_prefix('-').unwrap_or(text);
    if !is_numeric(digits) || text == "-0" || digits.len() > 16 {
        return None;
    }
    let value: i64 = text.parse().ok()?;
    (-MAX_JSON_INTEGER..=MAX_JSON_INTEGER)
        .contains(&value)
        .then_some(value)
}

/// Whether `yaml.v3` resolves the plain scalar `text` to a string: it
/// resolves one by its first byte, and only a scalar that starts with a sign,
/// a digit or `.` can be a number or a timestamp, and only the listed words
/// a boolean, a null, an infinity or not-a-number. Anything starting with a
/// sign, a digit or `.` is treated as in doubt.
fn plain_is_string(text: &str) -> bool {
    const RESOLVED: &[&str] = &[
        "true", "True", "TRUE", "false", "False", "FALSE", "~", "null", "Null", "NULL", ".nan",
        ".NaN", ".NAN", ".inf", ".Inf", ".INF", "+.inf", "+.Inf", "+.INF", "-.inf", "-.Inf",
        "-.INF", "<<",
    ];
    match text.as_bytes().first() {
        None => false,
        Some(b'+' | b'-' | b'.' | b'0'..=b'9') => false,
        Some(_) => !RESOLVED.contains(&text),
    }
}

/// A plain decimal such as `2` or `0.5`, how a fractional quantity is
/// written (`tinfoil-config`'s `decimalPattern`), that the provider can also
/// read as a finite `float64`, which it requires too. A value with at most
/// 308 integer digits is below 10^308 and so always finite; longer ones,
/// some of which would be, are refused rather than rounded here.
fn is_plain_decimal(text: &str) -> bool {
    let (whole, fraction) = match text.split_once('.') {
        Some((whole, fraction)) => (whole, Some(fraction)),
        None => (text, None),
    };
    is_numeric(whole)
        && whole.len() <= 308
        && fraction.is_none_or(|f| !f.is_empty() && f.bytes().all(|b| b.is_ascii_digit()))
}

// ── The schema ────────────────────────────────────────────────────────────

/// How a field's YAML value becomes JSON: the provider's field types.
enum Ty {
    /// A string: the scalar's text, whatever its style.
    Str,
    /// A boolean.
    Bool,
    /// An integer.
    Int,
    /// A fractional quantity (Go `float64`): the text of a plain decimal.
    Decimal,
    /// A duration, whose spellings this translation does not reproduce.
    Duration,
    /// A field that holds an integer or a string (`containers[].gpus`).
    IntOrString,
    /// The provenance ID and commit: the scalar's text, whatever it reads as.
    Text,
    /// A container's environment.
    Env,
    Seq(&'static Ty),
    /// A string-keyed map; `null_is_empty` for a map of struct pointers,
    /// where a null entry is a member with no settings.
    Map {
        elem: &'static Ty,
        null_is_empty: bool,
    },
    Struct(&'static [(&'static str, Ty)]),
}

/// `tinfoil-config`'s `Config`, by YAML name.
const CONFIG: &[(&str, Ty)] = &[
    ("cvm-version", Ty::Str),
    ("shim", Ty::Struct(SHIM)),
    ("cvm-network", Ty::Struct(CVM_NETWORK)),
    (
        "networks",
        Ty::Map {
            elem: &Ty::Struct(NETWORK_SPEC),
            null_is_empty: true,
        },
    ),
    ("cpus", Ty::Int),
    ("memory", Ty::Int),
    ("gpus", Ty::Int),
    ("security", Ty::Struct(SECURITY)),
    ("models", Ty::Seq(&Ty::Struct(MODEL))),
    ("volumes", Ty::Seq(&Ty::Struct(VOLUME))),
    ("attested-keys", Ty::Seq(&Ty::Struct(ATTESTED_KEY))),
    ("containers", Ty::Seq(&Ty::Struct(CONTAINER))),
    ("keyserver-url", Ty::Str),
];

const SECURITY: &[(&str, Ty)] = &[
    ("allow-unencrypted-nvlink", Ty::Bool),
    ("include-config-in-attestation", Ty::Bool),
];

const CVM_NETWORK: &[(&str, Ty)] = &[("inbound-ports", Ty::Seq(&Ty::Int))];

const NETWORK_SPEC: &[(&str, Ty)] = &[("egress", Ty::Str), ("allow", Ty::Seq(&Ty::Str))];

const VOLUME: &[(&str, Ty)] = &[
    ("name", Ty::Str),
    ("exec", Ty::Bool),
    ("owner", Ty::Str),
    ("key-secret", Ty::Str),
    ("overlays", Ty::Seq(&Ty::Struct(VOLUME_OVERLAY))),
    ("size", Ty::Str),
];

const VOLUME_OVERLAY: &[(&str, Ty)] =
    &[("model", Ty::Str), ("source", Ty::Str), ("target", Ty::Str)];

const MODEL: &[(&str, Ty)] = &[
    ("name", Ty::Str),
    ("repo", Ty::Str),
    ("mpk", Ty::Str),
    ("mwp", Ty::Str),
    ("emwp", Ty::Str),
    ("key-secret", Ty::Str),
    ("exec", Ty::Bool),
    ("schema", Ty::Int),
];

const ATTESTED_KEY: &[(&str, Ty)] = &[
    ("id", Ty::Str),
    ("key", Ty::Str),
    ("uid", Ty::Int),
    ("gid", Ty::Int),
];

const CONTAINER: &[(&str, Ty)] = &[
    ("name", Ty::Str),
    ("image", Ty::Str),
    ("provenance", Ty::Struct(PROVENANCE)),
    ("cvm_admin", Ty::Bool),
    ("seal_register", Ty::Bool),
    ("attestation", Ty::Bool),
    ("command", Ty::Seq(&Ty::Str)),
    ("entrypoint", Ty::Seq(&Ty::Str)),
    ("working_dir", Ty::Str),
    ("user", Ty::Str),
    ("env", Ty::Env),
    ("secrets", Ty::Seq(&Ty::Str)),
    ("models", Ty::Seq(&Ty::Str)),
    ("keys", Ty::Seq(&Ty::Str)),
    ("volumes", Ty::Seq(&Ty::Str)),
    ("persistent_volumes", Ty::Seq(&Ty::Str)),
    ("devices", Ty::Seq(&Ty::Str)),
    ("cap_add", Ty::Seq(&Ty::Str)),
    ("runtime", Ty::Str),
    ("networks", Ty::Seq(&Ty::Str)),
    ("ports", Ty::Seq(&Ty::Str)),
    ("ipc", Ty::Str),
    ("pid", Ty::Str),
    ("gpus", Ty::IntOrString),
    ("shm_size", Ty::Str),
    ("memory", Ty::Str),
    ("cpus", Ty::Decimal),
    (
        "tmpfs",
        Ty::Map {
            elem: &Ty::Str,
            null_is_empty: false,
        },
    ),
    ("read_only", Ty::Bool),
    ("pids_limit", Ty::Int),
    ("restart", Ty::Str),
    ("stop_signal", Ty::Str),
    ("stop_timeout", Ty::Int),
    ("healthcheck", Ty::Struct(HEALTHCHECK)),
];

const PROVENANCE: &[(&str, Ty)] = &[("github", Ty::Struct(GITHUB_PROVENANCE))];

const GITHUB_PROVENANCE: &[(&str, Ty)] = &[
    ("repository", Ty::Str),
    ("repository_id", Ty::Text),
    ("workflow", Ty::Str),
    ("ref", Ty::Str),
    ("commit", Ty::Text),
];

const HEALTHCHECK: &[(&str, Ty)] = &[
    ("test", Ty::Seq(&Ty::Str)),
    ("interval", Ty::Str),
    ("timeout", Ty::Str),
    ("retries", Ty::Int),
    ("start_period", Ty::Str),
];

const SHIM: &[(&str, Ty)] = &[
    ("upstream-port", Ty::Int),
    ("upstream-container", Ty::Str),
    ("paths", Ty::Seq(&Ty::Str)),
    ("origins", Ty::Seq(&Ty::Str)),
    ("tls-mode", Ty::Str),
    ("tls-env", Ty::Str),
    ("tls-challenge", Ty::Str),
    ("tls-wildcard", Ty::Bool),
    ("tls-own-san-domain", Ty::Bool),
    ("control-plane", Ty::Str),
    ("atc", Ty::Str),
    ("authenticated", Ty::Bool),
    ("authenticated-endpoints", Ty::Seq(&Ty::Str)),
    ("scoped-auth", Ty::Bool),
    ("rate-limit", Ty::Decimal),
    ("rate-burst", Ty::Int),
    ("drain_connections", Ty::Bool),
    ("drain_timeout", Ty::Duration),
    ("email", Ty::Str),
    ("publish-attestation", Ty::Bool),
    ("dummy-attestation", Ty::Bool),
    ("expected-gpus", Ty::Int),
];

// ── The translation ───────────────────────────────────────────────────────

/// A JSON value of the measured form.
#[derive(Debug, PartialEq)]
enum Json {
    Str(String),
    Int(i64),
    Bool(bool),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

/// Translate `node`, read as a field of type `ty` at `at`. `None` is a null
/// the caller leaves out (a struct member) or refuses (anywhere else).
fn convert(node: &Node, ty: &Ty, at: &str) -> Result<Option<Json>, String> {
    if is_null(node) {
        return Ok(None);
    }
    let line = node.line();
    let refuse = |what: &str| Err(format!("line {line}: {at} {what}"));
    let scalar = match node {
        Node::Scalar { value, style, .. } => Some((value.as_str(), *style)),
        _ => None,
    };
    let json = match ty {
        Ty::Str | Ty::Text => match scalar {
            Some((text, _)) => Json::Str(text.to_owned()),
            None => return refuse("must be a scalar"),
        },
        Ty::Bool => match scalar {
            Some(("true", ScalarStyle::Plain)) => Json::Bool(true),
            Some(("false", ScalarStyle::Plain)) => Json::Bool(false),
            _ => return refuse("must be true or false, unquoted"),
        },
        Ty::Int => match scalar {
            Some((text, ScalarStyle::Plain)) => match plain_integer(text) {
                Some(value) => Json::Int(value),
                None => {
                    return refuse(
                        "must be a decimal integer, unquoted, with no leading zero, sign or \
                         separator, between -(2^53-1) and 2^53-1",
                    );
                }
            },
            _ => return refuse("must be an unquoted integer"),
        },
        Ty::Decimal => match scalar {
            Some((text, ScalarStyle::Plain)) if is_plain_decimal(text) => {
                Json::Str(text.to_owned())
            }
            _ => return refuse("must be an unquoted plain decimal such as 2 or 0.5"),
        },
        Ty::Duration => {
            return refuse("is a duration, whose JSON form this translation does not reproduce");
        }
        Ty::IntOrString => match scalar {
            Some((text, ScalarStyle::Plain)) => match plain_integer(text) {
                Some(value) => Json::Int(value),
                None if plain_is_string(text) => Json::Str(text.to_owned()),
                None => return refuse("must be a decimal integer or a quoted string"),
            },
            Some((text, _)) => Json::Str(text.to_owned()),
            None => return refuse("must be an integer or a string"),
        },
        Ty::Env => convert_env(node, at)?,
        Ty::Seq(elem) => match node {
            Node::Sequence { items, .. } => {
                let mut out = Vec::with_capacity(items.len());
                for (index, item) in items.iter().enumerate() {
                    let item_at = format!("{at}[{index}]");
                    match convert(item, elem, &item_at)? {
                        Some(value) => out.push(value),
                        None => {
                            return Err(format!(
                                "line {}: {item_at} must not be null",
                                item.line()
                            ));
                        }
                    }
                }
                Json::Array(out)
            }
            _ => return refuse("must be a sequence"),
        },
        Ty::Map {
            elem,
            null_is_empty,
        } => match node {
            Node::Mapping { entries, .. } => {
                let mut out = Vec::with_capacity(entries.len());
                for (key, value) in entries {
                    let member_at = format!("{at}.{key}");
                    match convert(value, elem, &member_at)? {
                        Some(json) => out.push((key.clone(), json)),
                        None if *null_is_empty => out.push((key.clone(), Json::Object(Vec::new()))),
                        None => {
                            return Err(format!(
                                "line {}: {member_at} must not be null",
                                value.line()
                            ));
                        }
                    }
                }
                Json::Object(out)
            }
            _ => return refuse("must be a mapping"),
        },
        Ty::Struct(fields) => match node {
            Node::Mapping { entries, .. } => {
                let mut out = Vec::with_capacity(entries.len());
                for (key, value) in entries {
                    let member_at = format!("{at}.{key}");
                    let Some((_, field)) = fields.iter().find(|(name, _)| name == key) else {
                        return Err(format!(
                            "line {}: {member_at} is not a known field",
                            value.line()
                        ));
                    };
                    if let Some(json) = convert(value, field, &member_at)? {
                        out.push((key.clone(), json));
                    }
                }
                Json::Object(out)
            }
            _ => return refuse("must be a mapping"),
        },
    };
    Ok(Some(json))
}

/// A container's environment: a name alone stays a string, and each
/// `NAME: value` entry's value becomes the text the container receives.
fn convert_env(node: &Node, at: &str) -> Result<Json, String> {
    let Node::Sequence { items, .. } = node else {
        return Err(format!("line {}: {at} must be a sequence", node.line()));
    };
    let mut out = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        let item_at = format!("{at}[{index}]");
        let line = item.line();
        match item {
            _ if is_null(item) => return Err(format!("line {line}: {item_at} must not be null")),
            Node::Scalar { value, .. } => out.push(Json::Str(value.clone())),
            Node::Mapping { entries, .. } => {
                let mut entry = Vec::with_capacity(entries.len());
                for (name, value) in entries {
                    let text = match value {
                        Node::Scalar { .. } if is_null(value) => None,
                        Node::Scalar { value, style, .. } if *style != ScalarStyle::Plain => {
                            Some(value.clone())
                        }
                        Node::Scalar { value, .. }
                            if plain_is_string(value)
                                || plain_integer(value).is_some()
                                || value == "true"
                                || value == "false" =>
                        {
                            Some(value.clone())
                        }
                        _ => None,
                    };
                    match text {
                        Some(text) => entry.push((name.clone(), Json::Str(text))),
                        None => {
                            return Err(format!(
                                "line {}: {item_at}.{name} must be a string, an integer or a \
                                 boolean; quote it to say which text you mean",
                                value.line()
                            ));
                        }
                    }
                }
                out.push(Json::Object(entry));
            }
            Node::Sequence { .. } => {
                return Err(format!(
                    "line {line}: {item_at} must be a name or a NAME: value mapping"
                ));
            }
        }
    }
    Ok(Json::Array(out))
}

impl Json {
    /// RFC 8785 canonical JSON: no whitespace, members sorted by UTF-16 code
    /// units, strings escaped minimally.
    fn write_canonical(&self, out: &mut Vec<u8>) {
        match self {
            Json::Str(text) => write_string(text, out),
            Json::Int(value) => out.extend_from_slice(value.to_string().as_bytes()),
            Json::Bool(value) => out.extend_from_slice(if *value { b"true" } else { b"false" }),
            Json::Array(items) => {
                out.push(b'[');
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        out.push(b',');
                    }
                    item.write_canonical(out);
                }
                out.push(b']');
            }
            Json::Object(members) => {
                let mut sorted: Vec<&(String, Json)> = members.iter().collect();
                sorted.sort_by(|(a, _), (b, _)| a.encode_utf16().cmp(b.encode_utf16()));
                out.push(b'{');
                for (index, (key, value)) in sorted.into_iter().enumerate() {
                    if index > 0 {
                        out.push(b',');
                    }
                    write_string(key, out);
                    out.push(b':');
                    value.write_canonical(out);
                }
                out.push(b'}');
            }
        }
    }
}

/// A JSON string as RFC 8785 writes it (ECMAScript `JSON.stringify`).
fn write_string(text: &str, out: &mut Vec<u8>) {
    out.push(b'"');
    for c in text.chars() {
        match c {
            '"' => out.extend_from_slice(b"\\\""),
            '\\' => out.extend_from_slice(b"\\\\"),
            '\u{8}' => out.extend_from_slice(b"\\b"),
            '\t' => out.extend_from_slice(b"\\t"),
            '\n' => out.extend_from_slice(b"\\n"),
            '\u{c}' => out.extend_from_slice(b"\\f"),
            '\r' => out.extend_from_slice(b"\\r"),
            c if (c as u32) < 0x20 => {
                out.extend_from_slice(format!("\\u{:04x}", c as u32).as_bytes())
            }
            c => {
                let mut buffer = [0; 4];
                out.extend_from_slice(c.encode_utf8(&mut buffer).as_bytes());
            }
        }
    }
    out.push(b'"');
}

#[cfg(test)]
mod tests {
    use super::*;

    fn json(yaml: &str) -> Result<String, String> {
        let measured = measured(yaml.as_bytes(), "config")?;
        assert_eq!(measured.form, Form::Json);
        Ok(String::from_utf8(measured.bytes).unwrap())
    }

    const HEAD: &str = "cvm-version: 0.15.6@sha256:4cd5668429c44a411c7d5386f3ab02da41c058254c45565421328cb19cbaa72d\n";

    /// Each fixture's measured form is byte for byte what the provider's CLI
    /// prints for it (`tinfoil container config <name>.yml > <name>.json`,
    /// tinfoil-cli v0.19.28, which builds with tinfoil-config v0.3.1): the
    /// committed deployment configs as they stood when they moved to 0.15.6,
    /// and one config with every kind of value the translation writes.
    #[test]
    fn the_translation_is_the_providers() {
        macro_rules! fixture {
            ($name:literal) => {
                (
                    $name,
                    &include_bytes!(concat!("../tests/fixtures/platform-config/", $name, ".yml"))[..],
                    &include_bytes!(concat!("../tests/fixtures/platform-config/", $name, ".json"))[..],
                )
            };
        }
        for (name, yaml, provider) in [
            fixture!("coverage"),
            fixture!("gateway"),
            fixture!("qwen3.5-2b-cpu16"),
            fixture!("qwen3.8-27b-b200x1"),
            fixture!("mimo-v2.6-flash-b300x1"),
        ] {
            let ours = measured(yaml, name).unwrap();
            assert_eq!(ours.form, Form::Json, "{name}");
            assert_eq!(
                String::from_utf8_lossy(&ours.bytes),
                String::from_utf8_lossy(provider),
                "{name}"
            );
        }
    }

    /// The gate is the provider's: semantic-version precedence against
    /// 0.15.5-rc.1, the build tag and the manifest pin ignored.
    #[test]
    fn the_json_form_starts_at_its_release() {
        for (version, json) in [
            ("0.15.4-rc.2", false),
            ("0.15.4", false),
            ("0.15.5-rc.0", false),
            ("0.15.5-beta", false),
            ("0.15.5-rc.2", true),
            ("0.15.5-rc.1", true),
            ("0.15.5-rc.10", true),
            ("0.15.5", true),
            ("0.15.6+gpu", true),
            ("0.15.4-rc.2+gpu", false),
            ("v0.15.6", true),
            ("0.16.0-alpha", true),
            ("1.0.0", true),
            (
                "0.15.6@sha256:4cd5668429c44a411c7d5386f3ab02da41c058254c45565421328cb19cbaa72d",
                true,
            ),
        ] {
            assert_eq!(requires_json(version), Ok(json), "{version}");
        }
        for invalid in [
            "",
            "0.15",
            "0.15.06",
            "0.15.6-",
            "0.15.6-rc.01",
            "0.15.6+",
            "latest",
        ] {
            assert!(requires_json(invalid).is_err(), "{invalid:?}");
        }
    }

    /// A config for an earlier release is measured as its own bytes.
    #[test]
    fn an_earlier_release_measures_the_file() {
        let yaml = "# a comment\ncvm-version: 0.15.4-rc.2@sha256:689c945f62d8f8507d5051dfdc97abc019e7ea5c9cc153557fe8b6850db45dc2\ncpus: 2\n";
        let measured = measured(yaml.as_bytes(), "config").unwrap();
        assert_eq!(measured.form, Form::Yaml);
        assert_eq!(measured.bytes, yaml.as_bytes());
    }

    /// Members sorted, nulls left out, types by field.
    #[test]
    fn the_translation_follows_the_schema() {
        let yaml = format!(
            "{HEAD}memory: 8192\ncpus: 2\nsecurity:\nnetworks:\n  open:\n  egress:\n    egress: \
             open\ncontainers:\n  - name: \"a\"\n    gpus: all\n    cpus: 0.50\n    env:\n      \
             - NAME\n      - A: 8080\n      - B: 'x'\n      - C: true\n      - D: plain\n    \
             secrets: []\n    tmpfs: {{/run: size=64m}}\n    provenance:\n      github:\n        \
             repository_id: 123\n        commit: 0123\n  - name: b\n    gpus: 2\n    read_only: \
             false\nshim:\n  upstream-port: 8080\n  rate-limit: 1.10\n  paths: [\"/*\"]\n"
        );
        assert_eq!(
            json(&yaml).unwrap(),
            concat!(
                r#"{"containers":[{"cpus":"0.50","env":["NAME",{"A":"8080"},{"B":"x"},{"C":"true"},"#,
                r#"{"D":"plain"}],"gpus":"all","name":"a","provenance":{"github":{"commit":"0123","#,
                r#""repository_id":"123"}},"secrets":[],"tmpfs":{"/run":"size=64m"}},"#,
                r#"{"gpus":2,"name":"b","read_only":false}],"cpus":2,"#,
                r#""cvm-version":"0.15.6@sha256:4cd5668429c44a411c7d5386f3ab02da41c058254c45565421328cb19cbaa72d","#,
                r#""memory":8192,"networks":{"egress":{"egress":"open"},"open":{}},"#,
                r#""shim":{"paths":["/*"],"rate-limit":"1.10","upstream-port":8080}}"#,
            )
        );
    }

    /// Strings escape as RFC 8785 says; block scalars are their text.
    #[test]
    fn strings_are_canonical() {
        let yaml = format!(
            "{HEAD}keyserver-url: \"q\\\"b\\\\s\\t\\u0001\\u007f\u{e9}\\u2028/\"\ncontainers:\n  \
             - name: |\n      two\n      lines\n    image: >\n      folded\n      text\n"
        );
        assert_eq!(
            json(&yaml).unwrap(),
            "{\"containers\":[{\"image\":\"folded text\\n\",\"name\":\"two\\nlines\\n\"}],\
             \"cvm-version\":\"0.15.6@sha256:4cd5668429c44a411c7d5386f3ab02da41c058254c45565421328cb19cbaa72d\",\
             \"keyserver-url\":\"q\\\"b\\\\s\\t\\u0001\u{7f}\u{e9}\u{2028}/\"}"
        );
    }

    /// Members sort by UTF-16 code units, which differ from UTF-8 byte order
    /// above the basic plane.
    #[test]
    fn members_sort_by_utf16() {
        let yaml = format!(
            "{HEAD}containers:\n  - name: a\n    tmpfs:\n      \u{1f600}: x\n      \u{ff61}: y\n      b: z\n"
        );
        let out = json(&yaml).unwrap();
        let b = out.find("\"b\"").unwrap();
        let emoji = out.find('\u{1f600}').unwrap();
        let halfwidth = out.find('\u{ff61}').unwrap();
        assert!(b < emoji && emoji < halfwidth, "{out}");
    }

    /// What `yaml.v3` reads by rules of its own is refused, not guessed.
    #[test]
    fn doubtful_spellings_are_refused() {
        for (field, value) in [
            ("cpus", "010"),
            ("cpus", "1_000"),
            ("cpus", "0x10"),
            ("cpus", "+2"),
            ("cpus", "-0"),
            ("cpus", "\"2\""),
            ("cpus", "9007199254740992"),
            ("cpus", "2.0"),
        ] {
            let err = json(&format!("{HEAD}{field}: {value}\n")).unwrap_err();
            assert!(err.contains("config.cpus"), "{value}: {err}");
        }
        for value in ["yes", "True", "\"true\"", "1"] {
            let err = json(&format!(
                "{HEAD}security:\n  allow-unencrypted-nvlink: {value}\n"
            ))
            .unwrap_err();
            assert!(err.contains("true or false"), "{value}: {err}");
        }
        for value in ["010", "1e3", ".5", "2001-01-01", "-1_0", "true", "+.inf"] {
            let err = json(&format!(
                "{HEAD}containers:\n  - name: a\n    gpus: {value}\n"
            ))
            .unwrap_err();
            assert!(err.contains("gpus"), "{value}: {err}");
        }
        for value in ["010", "1.5", "True", "2001-01-01", "0x1"] {
            let err = json(&format!(
                "{HEAD}containers:\n  - name: a\n    env:\n      - A: {value}\n"
            ))
            .unwrap_err();
            assert!(err.contains("quote it"), "{value}: {err}");
        }
        let too_large = "9".repeat(309);
        for value in ["\"0.5\"", ".5", "1.", "01", too_large.as_str()] {
            let err = json(&format!(
                "{HEAD}containers:\n  - name: a\n    cpus: {value}\n"
            ))
            .unwrap_err();
            assert!(err.contains("plain decimal"), "{value}: {err}");
        }
        let err = json(&format!("{HEAD}shim:\n  drain_timeout: 5m\n")).unwrap_err();
        assert!(err.contains("duration"), "{err}");
    }

    /// The constructs where readers can disagree are refused.
    #[test]
    fn divergent_constructs_are_refused() {
        for (yaml, what) in [
            (format!("{HEAD}cpus: &a 2\nmemory: *a\n"), "anchors"),
            (format!("{HEAD}cpus: !!int 2\n"), "tags"),
            (format!("%YAML 1.2\n---\n{HEAD}"), "directives"),
            (format!("{HEAD}<<: {{cpus: 2}}\n"), "merge"),
            (format!("{HEAD}\"cpus\": 2\n"), "plain scalars"),
            (format!("{HEAD}cpus: 2\ncpus: 3\n"), "duplicate"),
            (format!("{HEAD}---\ncpus: 2\n"), "one YAML document"),
            (format!("{HEAD}unknown: 1\n"), "not a known field"),
            (format!("{HEAD}containers:\n  - ~\n"), "must not be null"),
            (
                format!("{HEAD}containers: [{{name: a, tmpfs: {{/x: }}}}]\n"),
                "must not be null",
            ),
            (
                format!("{HEAD}containers: [{{name: a, env: [[A]]}}]\n"),
                "NAME: value",
            ),
            ("{\"cvm-version\": \"0.15.6\"}\n".to_owned(), "block YAML"),
            ("cpus: 2\n".to_owned(), "no cvm-version"),
            ("- a\n".to_owned(), "a config is a mapping"),
        ] {
            let err = json(&yaml).unwrap_err();
            assert!(err.contains(what), "{yaml:?}: {err}");
        }
        assert!(measured(b"", "config").is_err());
        assert!(measured(&vec![b' '; MAX_CONFIG_BYTES + 1], "config").is_err());
    }

    /// The provider's limits, at their edges (each edge checked against
    /// tinfoil-cli v0.19.28): 16,384 YAML nodes counting the document, and a
    /// JSON form of at most 1 MiB.
    #[test]
    fn the_providers_limits_hold() {
        // Document, root, `cvm-version` and its value, `shim`, its mapping,
        // `paths` and its sequence: eight nodes before the paths.
        let paths = |n: usize| {
            let items: String = (0..n).map(|i| format!("    - /p{i}\n")).collect();
            format!("{HEAD}shim:\n  paths:\n{items}")
        };
        assert!(json(&paths(MAX_NODES - 8)).is_ok());
        let err = json(&paths(MAX_NODES - 7)).unwrap_err();
        assert!(err.contains("YAML nodes"), "{err}");

        // Each tab is two bytes of JSON (`\t`); the rest of the form,
        // `{"cvm-version":"…","keyserver-url":""}`, is 115, so the largest
        // form this config reaches is one byte short of the limit.
        let tabs = |n: usize| format!("{HEAD}keyserver-url: '{}'\n", "\t".repeat(n));
        let edge = (MAX_CONFIG_BYTES - 115) / 2;
        assert_eq!(json(&tabs(edge)).unwrap().len(), MAX_CONFIG_BYTES - 1);
        let err = json(&tabs(edge + 1)).unwrap_err();
        assert!(err.contains("byte limit"), "{err}");

        // The provider refuses this one for its text and tags, 1 MiB and a
        // byte, though its JSON form is under the limit.
        let long = format!(
            "{HEAD}shim:\n  upstream-port: 8080\nkeyserver-url: {}\n",
            "a".repeat(1_048_409)
        );
        let err = json(&long).unwrap_err();
        assert!(err.contains("counted for each YAML node"), "{err}");
    }
}
