//! Schema-typed conversion of tool-call parameter values.
//!
//! MiMo writes every parameter as text (`<parameter=K>V</parameter>`); the
//! JSON type is recovered from the tool's schema.
//!
//! # The rule: conversion inverts the chat template
//!
//! The template renders a string argument verbatim and every other value as
//! `json.dumps(value)`. The parser applies the exact inverse
//! ([`convert_parameter_round_trip`]), so for arguments that conform to the
//! tool schema:
//!
//! - `parse(render(arguments)) == arguments`: the tool receives exactly what
//!   the model wrote; and
//! - when the client sends the call back as history, the next turn's prompt
//!   renders byte for byte what the model generated, so the conversation
//!   stays on the trained distribution and its KV prefix stays reusable.
//!
//! Concretely:
//!
//! 1. The declared type is resolved from the parameter's property schema,
//!    following JSON Schema's composition ([`ToolSchemas::from_tools`]):
//!    the tool's `parameters` contribute their `properties`, and every
//!    `allOf` branch and local `$ref` beside them contributes its own (a
//!    property defined in several places takes every definition); `anyOf` /
//!    `oneOf` branches contribute the union of the definitions in the
//!    branches that define it. A property schema's types are those of its
//!    `type` (plus `null` with OpenAPI's `nullable: true`), narrowed by its
//!    `allOf` branches and `$ref` and by the union of its `anyOf` / `oneOf`
//!    branches. Type names are normalised: case-folded, `varchar(255)`
//!    style parameters dropped, database aliases mapped (`text`, `uuid`,
//!    `date`, … → `string`; `bigint`, `int32`, … → `integer`; `double`,
//!    `float64`, … → `number`; `bool` → `boolean`; `list[...]`, `tuple`,
//!    `set` → `array`; `dict[...]`, `map` → `object`). A set of types is
//!    `string` if it contains `string`, else its first non-`null` entry
//!    (`null` if it has none), *nullable* when it also contains `null`. A
//!    `$ref` that is not local, does not resolve, or leads back into itself
//!    adds no type. Undeclared parameters, and schemas whose types are
//!    unknown (no usable `type`, an `anyOf` / `oneOf` branch without one, or
//!    conflicting definitions), are `string`.
//! 2. A string-typed value is the text, verbatim — no unescaping, no
//!    trimming; the words `null` and `None` stay strings.
//! 3. Any other value is the text parsed as strict JSON when it is valid
//!    JSON (whatever JSON type results; validating it against the schema is
//!    the tool's job).
//! 4. Otherwise a lenient spelling for the declared type is accepted, as
//!    Python reads it: `int(text)` for integer types, `float(text)` for
//!    number types (finite only; integral values become integers), `true` /
//!    `false` in any case for booleans, and `ast.literal_eval(text)` (tuples
//!    become arrays) for anything else. These never apply to text the
//!    template could have produced, so they cannot break the round trip.
//!    For a nullable type the text `None` (Python's `str(None)`, which
//!    Qwen3.5's template writes for `null`) is also `null`.
//! 5. Otherwise the value is the text.
//!
//! The output is always a JSON object of finite values that parses back. A
//! JSON value nested as deep as a whole text may be (256 levels, one too many
//! inside the object) and literal nesting deeper than 200 are not decoded.
//!
//! # Why not SGLang's rule
//!
//! SGLang's MiMo detector (`function_call/mimo_detector.py`) also types by
//! schema, but its conversion is lossy and does not invert the template:
//!
//! - it runs `html.unescape` on text the template wrote verbatim, so a string
//!   `&amp;` arrives as `&`, a URL's `?a=1&copy=2` as `?a=1©=2` (HTML5 legacy
//!   entities need no `;`), and `&lt;div&gt;` in a file being written as
//!   `<div>`;
//! - `null` in any case becomes JSON `null`, even for a string parameter;
//! - any word other than `true` for a boolean becomes `false` (`yes` →
//!   `false`);
//! - a number written `4.0` becomes `4`;
//! - it fails the whole request on valid schemas and outputs (a list-valued
//!   `type`, a boolean property schema, `1e400`), and can emit the non-JSON
//!   tokens `NaN` / `Infinity`;
//! - its typing reads only the first definition of a property: top-level
//!   `properties` hide `allOf` siblings, composed property schemas
//!   (`anyOf: [{"type": "integer"}, {"type": "null"}]`) and `$ref`s are
//!   `string`, so an integer arrives as the string `"10"`.
//!
//! Every coercion above also makes the re-rendered history differ from what
//! the model generated. That rule is kept as [`convert_parameter_sglang`]
//! for one purpose: it is differentially tested against SGLang's own code,
//! which verifies the Python-semantics pieces (`int`, `float`,
//! `ast.literal_eval`, type normalisation) that rule 4 shares with it. The
//! parser itself uses it only when a test selects [`ArgumentTyping::Sglang`].

use std::collections::HashMap;

use crate::json::{self, BigInt, Json, ObjectBuilder, PY_MAX_STR_DIGITS};
use crate::pysem::{self, PyLit};
use crate::tool_call::UnparsedText;

/// The tools of a request, indexed for parameter typing.
#[derive(Clone, Debug, Default)]
pub struct ToolSchemas {
    /// By name: a call is typed by the first tool of its name.
    tools: HashMap<String, ToolEntry>,
    typing: ArgumentTyping,
    unparsed: UnparsedText,
}

/// How parameter text becomes a JSON value.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ArgumentTyping {
    /// The rule (module docs): the exact inverse of the template.
    #[default]
    RoundTrip,
    /// SGLang's lenient rule, for differential tests against SGLang only.
    Sglang,
}

#[derive(Clone, Debug)]
struct ToolEntry {
    /// The declared type of each parameter under the rule (module docs).
    types: HashMap<String, ParamType>,
    /// The type SGLang declares for each of `get_schema_properties(parameters)`.
    sglang_types: HashMap<String, String>,
}

/// A parameter's declared type under the rule: one type name, and whether
/// `null` is also declared.
#[derive(Clone, Debug, PartialEq, Eq)]
struct ParamType {
    name: String,
    nullable: bool,
}

impl ParamType {
    fn string() -> ParamType {
        ParamType {
            name: "string".to_string(),
            nullable: false,
        }
    }
}

impl ToolSchemas {
    /// Indexes the request's `tools` array. Entries that are not
    /// `{"function": {"name": "...", ...}}` objects are ignored. Each declared
    /// parameter's type is resolved here, once, in time linear in the schemas:
    /// `$ref`s are followed within a work budget proportional to the tool's
    /// schema and a nesting bound ([`MAX_SCHEMA_DEPTH`]); a tool whose
    /// resolution exceeds either is typed as SGLang types it.
    pub fn from_tools(tools: &Json) -> ToolSchemas {
        let mut out = HashMap::new();
        for tool in tools.as_array().unwrap_or_default() {
            let Some(function) = tool.get("function") else {
                continue;
            };
            let Some(name) = function.get("name").and_then(Json::as_str) else {
                continue;
            };
            if out.contains_key(name) {
                continue;
            }
            let mut sglang_types = HashMap::new();
            let mut types = HashMap::new();
            if let Some(parameters) = function.get("parameters") {
                schema_property_types(parameters, &mut sglang_types);
                types = round_trip_types(parameters).unwrap_or_else(|| {
                    sglang_types
                        .iter()
                        .map(|(k, name)| {
                            let param = ParamType {
                                name: name.clone(),
                                nullable: false,
                            };
                            (k.clone(), param)
                        })
                        .collect()
                });
            }
            out.insert(
                name.to_string(),
                ToolEntry {
                    types,
                    sglang_types,
                },
            );
        }
        ToolSchemas {
            tools: out,
            typing: ArgumentTyping::default(),
            unparsed: UnparsedText::default(),
        }
    }

    /// Selects the conversion rule.
    pub fn with_typing(mut self, typing: ArgumentTyping) -> ToolSchemas {
        self.typing = typing;
        self
    }

    pub fn typing(&self) -> ArgumentTyping {
        self.typing
    }

    /// Selects what becomes of output text that is not a call.
    pub fn with_unparsed_text(mut self, unparsed: UnparsedText) -> ToolSchemas {
        self.unparsed = unparsed;
        self
    }

    pub fn unparsed_text(&self) -> UnparsedText {
        self.unparsed
    }

    /// Converts the raw text of `param` in a call to `function`.
    ///
    /// Whatever the rule, the result is finite and shallow enough to be a member of the
    /// `arguments` object it goes into, so that object always serializes to JSON its
    /// readers (this crate's [`json::parse_strict`] among them) take back: a value with a
    /// non-finite float anywhere in it (which `dumps` would write as `NaN` or `Infinity`),
    /// or nested as deep as [`json::MAX_DEPTH`] allows a whole text, degrades to the raw
    /// text.
    pub fn convert(&self, function: &str, param: &str, raw: &str) -> Json {
        let value = match self.typing {
            ArgumentTyping::Sglang => {
                convert_parameter_sglang(raw, &self.param_type(function, param))
            }
            ArgumentTyping::RoundTrip => {
                let t = self.round_trip_type(function, param);
                convert_round_trip(raw, &t.name, t.nullable)
            }
        };
        if value.is_finite() && value.depth() + 1 < json::MAX_DEPTH {
            value
        } else {
            Json::Str(raw.to_string())
        }
    }

    /// Whether a tool of this name was declared.
    pub fn contains(&self, name: &str) -> bool {
        self.tools.contains_key(name)
    }

    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    /// The declared type of a parameter under the selected rule, resolved to
    /// one type name.
    pub fn param_type(&self, function: &str, param: &str) -> String {
        match self.typing {
            ArgumentTyping::RoundTrip => self.round_trip_type(function, param).name,
            ArgumentTyping::Sglang => self
                .tools
                .get(function)
                .and_then(|tool| tool.sglang_types.get(param))
                .cloned()
                .unwrap_or_else(|| "string".to_string()),
        }
    }

    fn round_trip_type(&self, function: &str, param: &str) -> ParamType {
        self.tools
            .get(function)
            .and_then(|tool| tool.types.get(param))
            .cloned()
            .unwrap_or_else(ParamType::string)
    }
}

/// How deep schema composition and `$ref`s may nest, together, while a
/// tool's parameter types are resolved under the rule.
pub const MAX_SCHEMA_DEPTH: usize = 64;

/// The types a schema allows: `Any` when unknown or unconstrained, else the
/// normalised type names, in order of declaration, without repeats.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Types {
    Any,
    Of(Vec<std::borrow::Cow<'static, str>>),
}

/// The parameter types of a tool under the rule (module docs), or `None`
/// when resolving them exceeds the work budget or [`MAX_SCHEMA_DEPTH`].
fn round_trip_types(parameters: &Json) -> Option<HashMap<String, ParamType>> {
    let mut resolver = Resolver {
        root: parameters,
        budget: 8 * node_count(parameters) + 4096,
        depth: 0,
        expanding: Vec::new(),
        exhausted: false,
        indexes: HashMap::new(),
        targets: HashMap::new(),
        target_types: HashMap::new(),
    };
    let props = resolver.properties(parameters);
    if resolver.exhausted {
        return None;
    }
    Some(
        props
            .into_iter()
            .map(|(name, types)| (name.to_string(), resolve(&types)))
            .collect(),
    )
}

/// The number of values in a JSON tree.
fn node_count(value: &Json) -> usize {
    1 + match value {
        Json::Array(items) => items.iter().map(node_count).sum(),
        Json::Object(members) => members.iter().map(|(_, v)| node_count(v)).sum(),
        _ => 0,
    }
}

/// One type name for a set of types: `string` if it has `string` (or is
/// unknown), else its first non-`null` type, nullable when it has `null`.
fn resolve(types: &Types) -> ParamType {
    let Types::Of(list) = types else {
        return ParamType::string();
    };
    if list.iter().any(|t| t == "string") {
        return ParamType::string();
    }
    let nullable = list.iter().any(|t| t == "null");
    match list.iter().find(|t| *t != "null") {
        Some(name) => ParamType {
            name: name.to_string(),
            nullable,
        },
        None => ParamType {
            name: "null".to_string(),
            nullable: false,
        },
    }
}

/// Resolves the types of one tool's parameters. Every schema object visited
/// spends its member count from `budget`, so `$ref`s that expand to more than
/// a small multiple of the schema itself stop the resolution (`exhausted`),
/// as does nesting deeper than [`MAX_SCHEMA_DEPTH`].
struct Resolver<'a> {
    /// The tool's `parameters`, which local `$ref`s point into.
    root: &'a Json,
    budget: usize,
    depth: usize,
    /// The targets of the `$ref`s being followed, to stop at a cycle.
    expanding: Vec<*const Json>,
    exhausted: bool,
    /// Member lookup for the objects `$ref`s have walked through.
    indexes: HashMap<*const Json, HashMap<&'a str, &'a Json>>,
    /// Each `$ref` text met, and its target.
    targets: HashMap<&'a str, Option<&'a Json>>,
    /// The types of each `$ref` target resolved.
    target_types: HashMap<*const Json, Types>,
}

impl<'a> Resolver<'a> {
    fn spend(&mut self, units: usize) -> bool {
        if self.exhausted || units > self.budget {
            self.exhausted = true;
            return false;
        }
        self.budget -= units;
        true
    }

    /// `f` one level deeper; `None` past the depth bound or the budget.
    fn nested<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> Option<T> {
        if self.depth >= MAX_SCHEMA_DEPTH || !self.spend(1) {
            self.exhausted = true;
            return None;
        }
        self.depth += 1;
        let out = f(self);
        self.depth -= 1;
        Some(out)
    }

    /// The target of `schema`'s `$ref` when it is local: `#` or a JSON
    /// Pointer fragment into the tool's `parameters`.
    fn target(&mut self, schema: &'a Json) -> Option<&'a Json> {
        let reference = schema.get("$ref")?.as_str()?;
        if let Some(target) = self.targets.get(reference) {
            return *target;
        }
        let target = self.deref(reference);
        self.targets.insert(reference, target);
        target
    }

    fn deref(&mut self, reference: &str) -> Option<&'a Json> {
        let pointer = reference.strip_prefix('#')?;
        let mut node = self.root;
        if pointer.is_empty() {
            return Some(node);
        }
        if !self.spend(pointer.len()) {
            return None;
        }
        for token in pointer.strip_prefix('/')?.split('/') {
            let token = token.replace("~1", "/").replace("~0", "~");
            node = match node {
                Json::Object(members) => {
                    let key = node as *const Json;
                    if !self.indexes.contains_key(&key) {
                        if !self.spend(members.len()) {
                            return None;
                        }
                        let index = members.iter().map(|(k, v)| (k.as_str(), v)).collect();
                        self.indexes.insert(key, index);
                    }
                    *self.indexes.get(&key)?.get(token.as_str())?
                }
                Json::Array(items) => {
                    let canonical = token == "0"
                        || (!token.starts_with('0') && token.bytes().all(|b| b.is_ascii_digit()));
                    if !canonical {
                        return None;
                    }
                    items.get(token.parse::<usize>().ok()?)?
                }
                _ => return None,
            };
        }
        Some(node)
    }

    /// `f` of a `$ref` target, one level deeper; `None` if the target is
    /// already being followed (a cycle contributes nothing).
    fn follow<T>(&mut self, target: &'a Json, f: impl FnOnce(&mut Self) -> T) -> Option<T> {
        let key = target as *const Json;
        if self.expanding.contains(&key) {
            return None;
        }
        self.expanding.push(key);
        let out = self.nested(f);
        self.expanding.pop();
        out
    }

    /// The types of a `$ref` target, resolved once.
    fn target_types(&mut self, target: &'a Json) -> Types {
        let key = target as *const Json;
        if let Some(types) = self.target_types.get(&key) {
            let types = types.clone();
            let len = match &types {
                Types::Any => 1,
                Types::Of(list) => list.len(),
            };
            return if self.spend(len) { types } else { Types::Any };
        }
        let Some(types) = self.follow(target, |s| s.types(target)) else {
            return Types::Any;
        };
        self.target_types.insert(key, types.clone());
        types
    }

    /// Both constraints: the types in each (an `integer` in one and a
    /// `number` in the other is an `integer`), `Any` when none are.
    fn intersect(&mut self, a: Types, b: Types) -> Types {
        let (a, b) = match (a, b) {
            (Types::Any, t) | (t, Types::Any) => return t,
            (Types::Of(a), Types::Of(b)) => (a, b),
        };
        if !self.spend(a.len() + b.len()) {
            return Types::Any;
        }
        let b: std::collections::HashSet<_> = b.into_iter().collect();
        let mut out = Vec::new();
        for t in a {
            let kept = if b.contains(&t) || (t == "integer" && b.contains("number")) {
                Some(t)
            } else if t == "number" && b.contains("integer") {
                Some(std::borrow::Cow::Borrowed("integer"))
            } else {
                None
            };
            if let Some(t) = kept
                && !out.contains(&t)
            {
                out.push(t);
            }
        }
        if out.is_empty() {
            Types::Any
        } else {
            Types::Of(out)
        }
    }

    /// Either constraint: `Any` if either is.
    fn union(&mut self, a: Types, b: Types) -> Types {
        let (Types::Of(mut a), Types::Of(b)) = (a, b) else {
            return Types::Any;
        };
        if !self.spend(a.len() + b.len()) {
            return Types::Any;
        }
        let mut seen: std::collections::HashSet<_> = a.iter().cloned().collect();
        for t in b {
            if seen.insert(t.clone()) {
                a.push(t);
            }
        }
        Types::Of(a)
    }

    /// The types a property schema allows.
    fn types(&mut self, schema: &'a Json) -> Types {
        let Json::Object(members) = schema else {
            return Types::Any;
        };
        if !self.spend(members.len()) {
            return Types::Any;
        }
        let mut acc = match schema.get("type") {
            Some(Json::Str(t)) => Types::Of(vec![normalized(t)]),
            Some(Json::Array(list)) => {
                if !self.spend(list.len()) {
                    return Types::Any;
                }
                let mut seen = std::collections::HashSet::new();
                let mut out = Vec::new();
                for t in list.iter().filter_map(Json::as_str) {
                    let t = normalized(t);
                    if seen.insert(t.clone()) {
                        out.push(t);
                    }
                }
                if out.is_empty() {
                    Types::Any
                } else {
                    Types::Of(out)
                }
            }
            _ => Types::Any,
        };
        if let (Some(Json::Bool(true)), Types::Of(list)) = (schema.get("nullable"), &mut acc)
            && !list.iter().any(|t| t == "null")
        {
            list.push(std::borrow::Cow::Borrowed("null"));
        }
        if let Some(target) = self.target(schema) {
            let t = self.target_types(target);
            acc = self.intersect(acc, t);
        }
        if let Some(Json::Array(branches)) = schema.get("allOf") {
            for branch in branches {
                let t = self.nested(|s| s.types(branch)).unwrap_or(Types::Any);
                acc = self.intersect(acc, t);
            }
        }
        for keyword in ["anyOf", "oneOf"] {
            let Some(Json::Array(branches)) = schema.get(keyword) else {
                continue;
            };
            let mut either: Option<Types> = None;
            for branch in branches {
                let t = self.nested(|s| s.types(branch)).unwrap_or(Types::Any);
                either = Some(match either {
                    None => t,
                    Some(e) => self.union(e, t),
                });
            }
            if let Some(either) = either {
                acc = self.intersect(acc, either);
            }
        }
        acc
    }

    /// The types of the properties an object schema declares (module docs,
    /// rule 1).
    fn properties(&mut self, schema: &'a Json) -> HashMap<&'a str, Types> {
        let mut acc = HashMap::new();
        let Json::Object(members) = schema else {
            return acc;
        };
        if !self.spend(members.len()) {
            return acc;
        }
        if let Some(Json::Object(props)) = schema.get("properties") {
            for (name, property) in props {
                let t = self.nested(|s| s.types(property)).unwrap_or(Types::Any);
                self.constrain(&mut acc, name, t);
            }
        }
        if let Some(target) = self.target(schema) {
            for (name, t) in self
                .follow(target, |s| s.properties(target))
                .unwrap_or_default()
            {
                self.constrain(&mut acc, name, t);
            }
        }
        if let Some(Json::Array(branches)) = schema.get("allOf") {
            for branch in branches {
                for (name, t) in self.nested(|s| s.properties(branch)).unwrap_or_default() {
                    self.constrain(&mut acc, name, t);
                }
            }
        }
        for keyword in ["anyOf", "oneOf"] {
            let Some(Json::Array(branches)) = schema.get(keyword) else {
                continue;
            };
            let mut either: HashMap<&'a str, Types> = HashMap::new();
            for branch in branches {
                for (name, t) in self.nested(|s| s.properties(branch)).unwrap_or_default() {
                    let t = match either.remove(name) {
                        Some(e) => self.union(e, t),
                        None => t,
                    };
                    either.insert(name, t);
                }
            }
            for (name, t) in either {
                self.constrain(&mut acc, name, t);
            }
        }
        acc
    }

    /// Adds a definition of `name` to those already in `acc`.
    fn constrain(&mut self, acc: &mut HashMap<&'a str, Types>, name: &'a str, t: Types) {
        let t = match acc.remove(name) {
            Some(previous) => self.intersect(previous, t),
            None => t,
        };
        acc.insert(name, t);
    }
}

/// [`normalize_type_name`], borrowing the standard names.
fn normalized(raw: &str) -> std::borrow::Cow<'static, str> {
    if let Some(t) = STANDARD_TYPES.iter().find(|t| **t == raw) {
        return std::borrow::Cow::Borrowed(t);
    }
    std::borrow::Cow::Owned(normalize_type_name(raw))
}

/// SGLang's `get_schema_properties`, each property resolved to its declared
/// type ([`declared_type`]) into `types`: top-level `properties`, else the
/// merged properties of `anyOf`/`oneOf`/`allOf` branches (first definition
/// wins). A name already in `types` keeps its type, so merging into one map
/// in the order the branches are visited is the merge at every level.
fn schema_property_types(schema: &Json, types: &mut HashMap<String, String>) {
    let Json::Object(_) = schema else {
        return;
    };
    if let Some(Json::Object(props)) = schema.get("properties") {
        for (name, property) in props {
            if !types.contains_key(name) {
                types.insert(name.clone(), declared_type(property));
            }
        }
        return;
    }
    for keyword in ["anyOf", "oneOf", "allOf"] {
        if let Some(Json::Array(branches)) = schema.get(keyword) {
            for branch in branches {
                schema_property_types(branch, types);
            }
        }
    }
}

/// A property schema's declared type, resolved to one type name: its `type`
/// normalised ([`normalize_type_name`]); for an array of types, `string` if any
/// is, else the first that is not `null`; `string` for anything else.
fn declared_type(schema: &Json) -> String {
    let Json::Object(_) = schema else {
        return "string".to_string();
    };
    match schema.get("type") {
        None => "string".to_string(),
        Some(Json::Str(t)) => normalize_type_name(t),
        Some(Json::Array(types)) => {
            let mut first = None;
            for t in types.iter().filter_map(Json::as_str) {
                let n = normalize_type_name(t);
                if n == "string" {
                    return n;
                }
                if first.is_none() && n != "null" {
                    first = Some(n);
                }
            }
            first.unwrap_or_else(|| "string".to_string())
        }
        Some(_) => "string".to_string(),
    }
}

const STANDARD_TYPES: &[&str] = &[
    "null", "boolean", "object", "array", "number", "string", "integer",
];

const TYPE_ALIASES: &[(&str, &str)] = &[
    ("str", "string"),
    ("text", "string"),
    ("varchar", "string"),
    ("char", "string"),
    ("enum", "string"),
    ("uuid", "string"),
    ("date", "string"),
    ("datetime", "string"),
    ("time", "string"),
    ("timestamp", "string"),
    ("binary", "string"),
    ("blob", "string"),
    ("bytea", "string"),
    ("bytes", "string"),
    ("varbinary", "string"),
    ("bool", "boolean"),
    ("bigint", "integer"),
    ("smallint", "integer"),
    ("tinyint", "integer"),
    ("double", "number"),
    ("decimal", "number"),
    ("real", "number"),
    ("numeric", "number"),
    ("arr", "array"),
    ("tuple", "array"),
    ("set", "array"),
    ("map", "object"),
];

const PREFIX_RULES: &[(&[&str], &str)] = &[
    (&["int", "uint", "long", "short", "unsigned"], "integer"),
    (&["num", "float"], "number"),
    (&["list"], "array"),
    (&["dict"], "object"),
];

/// SGLang's `_normalize_single_type`.
pub fn normalize_type_name(raw: &str) -> String {
    if STANDARD_TYPES.contains(&raw) {
        return raw.to_string();
    }
    let base = pysem::py_strip(raw.split('(').next().unwrap_or_default()).to_lowercase();
    if STANDARD_TYPES.contains(&base.as_str()) {
        return base;
    }
    if let Some((_, mapped)) = TYPE_ALIASES.iter().find(|(alias, _)| *alias == base) {
        return (*mapped).to_string();
    }
    for (prefixes, target) in PREFIX_RULES {
        for p in *prefixes {
            if base == *p
                || (base.len() > p.len()
                    && base.starts_with(p)
                    && base[p.len()..].starts_with([
                        '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '[', '<', '(', ' ', '\t',
                    ]))
            {
                return (*target).to_string();
            }
        }
    }
    raw.to_string()
}

fn starts_with_any(t: &str, prefixes: &[&str]) -> bool {
    prefixes.iter().any(|p| t.starts_with(p))
}

const STRING_TYPES: &[&str] = &["string", "str", "text", "varchar", "char", "enum"];
const INT_PREFIXES: &[&str] = &["int", "integer", "uint", "long", "short", "unsigned"];
const NUMBER_PREFIXES: &[&str] = &["num", "float"];
const BOOL_TYPES: &[&str] = &["boolean", "bool", "binary"];

fn is_json_container_type(t: &str) -> bool {
    ["object", "array", "arr"].contains(&t) || starts_with_any(t, &["dict", "list"])
}

/// Python `float(text)`, as SGLang emits it: integral values become
/// integers. `None` where SGLang falls back (or, for infinities, fails).
fn sglang_number(text: &str) -> Option<Json> {
    match pysem::py_float(text) {
        Ok(f) if f.is_finite() => Some(if f.fract() != 0.0 {
            Json::Float(f)
        } else {
            Json::Int(BigInt::from_integral_f64(f))
        }),
        // NaN: `f - int(f)` raises ValueError, which SGLang catches.
        // Infinity: `int(f)` raises OverflowError, which it does not.
        _ => None,
    }
}

/// `ast.literal_eval(text)` serialised by `json.dumps`, when both succeed
/// and the result is finite.
fn literal_value(text: &str) -> Option<Json> {
    pysem::literal_eval(text)
        .ok()
        .and_then(|lit| literal_to_json(&lit))
}

/// SGLang's conversion (see "Why not SGLang's rule"), with each of its
/// failures contained to the one parameter, which degrades to its unescaped
/// text (or, if unescaping itself fails, the raw text). Not used by the
/// parser; kept as the bridge to SGLang's differential corpus.
pub fn convert_parameter_sglang(raw: &str, param_type: &str) -> Json {
    let Ok(value) = pysem::html_unescape(raw) else {
        return Json::Str(raw.to_string());
    };
    if value.to_lowercase() == "null" {
        return Json::Null;
    }
    let text = || Json::Str(value.clone());
    let t = param_type;
    if STRING_TYPES.contains(&t) {
        return text();
    }
    if starts_with_any(t, INT_PREFIXES) {
        return pysem::py_int(&value)
            .map(Json::Int)
            .unwrap_or_else(|_| text());
    }
    if starts_with_any(t, NUMBER_PREFIXES) {
        return sglang_number(&value).unwrap_or_else(text);
    }
    if BOOL_TYPES.contains(&t) {
        return Json::Bool(value.to_lowercase() == "true");
    }
    if is_json_container_type(t)
        && let Ok(parsed) = json::parse_python_lenient(&value)
    {
        return if parsed.is_finite() { parsed } else { text() };
    }
    literal_value(&value).unwrap_or_else(text)
}

/// Converts one parameter's raw text by its declared type: the rule (module
/// docs).
pub fn convert_parameter_round_trip(raw: &str, param_type: &str) -> Json {
    convert_round_trip(raw, param_type, false)
}

/// [`convert_parameter_round_trip`], with `None` read as `null` for a
/// nullable type.
fn convert_round_trip(raw: &str, param_type: &str, nullable: bool) -> Json {
    let text = || Json::Str(raw.to_string());
    let t = param_type;
    if STRING_TYPES.contains(&t) {
        return text();
    }
    // Strict: a number that overflows (`1e400`) is not taken as JSON here, and falls
    // through to the typed fallbacks, which refuse non-finite values too.
    if let Ok(parsed) = json::parse_strict(raw) {
        return parsed;
    }
    if nullable && raw == "None" {
        return Json::Null;
    }
    if starts_with_any(t, INT_PREFIXES) {
        return pysem::py_int(raw).map(Json::Int).unwrap_or_else(|_| text());
    }
    if starts_with_any(t, NUMBER_PREFIXES) {
        return sglang_number(raw).unwrap_or_else(text);
    }
    if BOOL_TYPES.contains(&t) {
        return match raw.to_lowercase().as_str() {
            "true" => Json::Bool(true),
            "false" => Json::Bool(false),
            _ => text(),
        };
    }
    literal_value(raw).unwrap_or_else(text)
}

/// `json.dumps` of a literal value, as a [`Json`]; `None` where `json.dumps`
/// raises or would emit a non-finite float.
fn literal_to_json(lit: &PyLit) -> Option<Json> {
    Some(match lit {
        PyLit::None => Json::Null,
        PyLit::Bool(b) => Json::Bool(*b),
        PyLit::Int(i) => {
            if i.digits.len() > PY_MAX_STR_DIGITS {
                return None;
            }
            Json::Int(i.clone())
        }
        PyLit::OversizeInt { .. } => return None,
        PyLit::Float(f) => {
            if !f.is_finite() {
                return None;
            }
            Json::Float(*f)
        }
        PyLit::Str(s) => Json::Str(s.clone()),
        PyLit::List(items) | PyLit::Tuple(items) => {
            Json::Array(items.iter().map(literal_to_json).collect::<Option<_>>()?)
        }
        PyLit::Dict(entries) => {
            // Keys are already unique under Python equality; their JSON
            // spellings may still collide (`1` and `"1"`), and json.dumps
            // writes both, so no deduplication here.
            let mut members = Vec::with_capacity(entries.len());
            for (k, v) in entries {
                let key = match k {
                    PyLit::Str(s) => s.clone(),
                    PyLit::Int(i) => {
                        if i.digits.len() > PY_MAX_STR_DIGITS {
                            return None;
                        }
                        i.to_string()
                    }
                    PyLit::Float(f) => json::json_float(*f),
                    PyLit::Bool(b) => b.to_string(),
                    PyLit::None => "null".to_string(),
                    _ => return None,
                };
                members.push((key, literal_to_json(v)?));
            }
            Json::Object(members)
        }
    })
}

/// Builds the arguments object of one call: Python dict semantics for
/// repeated parameter names (first position, last value).
pub fn arguments_object(params: impl IntoIterator<Item = (String, Json)>) -> Json {
    let mut object = ObjectBuilder::default();
    for (name, value) in params {
        object.insert(name, value);
    }
    object.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu_time;

    fn conv(raw: &str, t: &str) -> String {
        json::dumps_default(&convert_parameter_sglang(raw, t))
    }

    /// A literal far past what `json.dumps` prints costs its length to read,
    /// and the parameter takes the outcome Python gives it: its text where
    /// the integer would be written, a value where a later equal key
    /// replaced it.
    #[test]
    fn an_integer_too_long_to_print_is_not_converted() {
        let big = format!("0x{}", "f".repeat(400_000));
        for t in [
            "object", "array", "integer", "number", "boolean", "anything",
        ] {
            assert_eq!(
                convert_parameter_round_trip(&big, t),
                Json::Str(big.clone()),
                "{t}"
            );
        }
        for literal in [
            format!("[1, {big}]"),
            format!("{{'a': -{big}}}"),
            format!("{{{big}: 1}}"),
        ] {
            assert_eq!(
                convert_parameter_round_trip(&literal, "object"),
                Json::Str(literal.clone())
            );
        }
        assert_eq!(
            json::dumps_default(&convert_parameter_round_trip(
                &format!("{{1: {big}, True: 'kept'}}"),
                "object"
            )),
            "{\"1\": \"kept\"}"
        );
        // Within the bound nothing changed: converted, then refused or
        // written by its decimal length.
        let printable = format!("0x{}", "f".repeat(3571));
        let Json::Int(value) = convert_parameter_round_trip(&printable, "object") else {
            panic!("an integer");
        };
        assert_eq!(value.digits.len(), 4300);
        let unprintable = format!("0x{}", "f".repeat(3572));
        assert_eq!(
            convert_parameter_round_trip(&unprintable, "object"),
            Json::Str(unprintable.clone())
        );
    }

    #[test]
    fn sglang_rule_matches_sglang() {
        assert_eq!(conv("hello &amp; bye", "string"), "\"hello & bye\"");
        assert_eq!(conv("NULL", "string"), "null");
        assert_eq!(conv(" 42 ", "integer"), "42");
        assert_eq!(conv("4.0", "integer"), "\"4.0\"");
        assert_eq!(conv("4.0", "number"), "4");
        assert_eq!(conv("4.5", "number"), "4.5");
        assert_eq!(conv("1e400", "number"), "\"1e400\"");
        assert_eq!(conv("nan", "number"), "\"nan\"");
        assert_eq!(conv("TRUE", "boolean"), "true");
        assert_eq!(conv("yes", "boolean"), "false");
        assert_eq!(conv("{\"a\": [1, 2.5]}", "object"), "{\"a\": [1, 2.5]}");
        assert_eq!(conv("5", "object"), "5");
        assert_eq!(
            conv("{'a': True, 'b': (1, 2)}", "object"),
            "{\"a\": true, \"b\": [1, 2]}"
        );
        assert_eq!(conv("[NaN]", "array"), "\"[NaN]\"");
        assert_eq!(conv("{1, 2}", "array"), "\"{1, 2}\"");
        assert_eq!(
            conv("{1: 'a', '1': 'b'}", "object"),
            "{\"1\": \"a\", \"1\": \"b\"}"
        );
        assert_eq!(conv("plain words", "object"), "\"plain words\"");
        assert_eq!(conv("12", "null"), "12");
        assert_eq!(conv("'x'", "custom_type"), "\"x\"");
    }

    #[test]
    fn normalizes_type_names() {
        for (raw, expected) in [
            ("VARCHAR(255)", "string"),
            ("int32", "integer"),
            ("internal", "internal"),
            ("list[str]", "array"),
            ("Dict[str, int]", "object"),
            ("float64", "number"),
            ("double", "number"),
            ("uuid", "string"),
            ("Integer", "integer"),
        ] {
            assert_eq!(normalize_type_name(raw), expected, "{raw}");
        }
    }

    #[test]
    fn resolves_declared_types() {
        let tools = json::parse(
            r#"[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{
                "a":{"type":"integer"},"b":{"type":["null","number"]},"c":{"type":["integer","string"]},
                "d":true,"e":{"anyOf":[{"type":"integer"}]},"g":{"type":"bigint"}}}}},
               {"type":"function","function":{"name":"u","parameters":{"anyOf":[{"properties":{"x":{"type":"boolean"}}}]}}}]"#,
        )
        .unwrap();
        for typing in [ArgumentTyping::RoundTrip, ArgumentTyping::Sglang] {
            let schemas = ToolSchemas::from_tools(&tools).with_typing(typing);
            assert_eq!(schemas.param_type("f", "a"), "integer");
            assert_eq!(schemas.param_type("f", "b"), "number");
            assert_eq!(schemas.param_type("f", "c"), "string");
            assert_eq!(schemas.param_type("f", "d"), "string");
            assert_eq!(schemas.param_type("f", "g"), "integer");
            assert_eq!(schemas.param_type("f", "zzz"), "string");
            assert_eq!(schemas.param_type("u", "x"), "boolean");
            assert_eq!(schemas.param_type("nope", "x"), "string");
        }
        // SGLang reads only a property's own `type`.
        let sglang = ToolSchemas::from_tools(&tools).with_typing(ArgumentTyping::Sglang);
        assert_eq!(sglang.param_type("f", "e"), "string");
        assert_eq!(
            ToolSchemas::from_tools(&tools).param_type("f", "e"),
            "integer"
        );
    }

    fn one_tool(parameters: &str) -> ToolSchemas {
        ToolSchemas::from_tools(
            &json::parse(&format!(
                r#"[{{"function":{{"name":"f","parameters":{parameters}}}}}]"#
            ))
            .unwrap(),
        )
    }

    /// `(name, nullable)` of each parameter under the rule.
    fn typed(schemas: &ToolSchemas, param: &str) -> (String, bool) {
        let t = schemas.round_trip_type("f", param);
        (t.name, t.nullable)
    }

    /// The converted value of `raw`, as JSON text.
    fn converted(schemas: &ToolSchemas, param: &str, raw: &str) -> String {
        json::dumps_default(&schemas.convert("f", param, raw))
    }

    /// A type with `null` beside one other type is that type, nullable, however it is
    /// spelled; with a string, untyped or second non-null branch it is not narrowed.
    #[test]
    fn nullable_types_resolve_to_their_one_type() {
        let schemas = one_tool(
            r##"{"type":"object","properties":{
                "any_of":{"anyOf":[{"type":"integer"},{"type":"null"}],"default":null},
                "one_of":{"oneOf":[{"type":"null"},{"type":"number"}]},
                "listed":{"type":["integer","null"]},
                "openapi":{"type":"integer","nullable":true},
                "nested":{"anyOf":[{"anyOf":[{"type":"boolean"}]},{"type":"null"}]},
                "only_null":{"anyOf":[{"type":"null"}]},
                "plain":{"type":"integer"},
                "str_or_null":{"anyOf":[{"type":"string"},{"type":"null"}]},
                "int_or_str":{"anyOf":[{"type":"integer"},{"type":"string"}]},
                "int_or_untyped":{"anyOf":[{"type":"integer"},{"description":"anything"}]},
                "int_or_bool":{"anyOf":[{"type":"integer"},{"type":"boolean"}]},
                "empty_any_of":{"type":"integer","anyOf":[]},
                "text_alias":{"anyOf":[{"type":"VARCHAR(8)"},{"type":"null"}]}
            }}"##,
        );
        for (param, expected) in [
            ("any_of", ("integer", true)),
            ("one_of", ("number", true)),
            ("listed", ("integer", true)),
            ("openapi", ("integer", true)),
            ("nested", ("boolean", true)),
            ("only_null", ("null", false)),
            ("plain", ("integer", false)),
            ("str_or_null", ("string", false)),
            ("int_or_str", ("string", false)),
            ("int_or_untyped", ("string", false)),
            ("int_or_bool", ("integer", false)),
            ("empty_any_of", ("integer", false)),
            ("text_alias", ("string", false)),
        ] {
            assert_eq!(
                typed(&schemas, param),
                (expected.0.to_string(), expected.1),
                "{param}"
            );
        }
        for (param, raw, expected) in [
            ("any_of", "10", "10"),
            ("any_of", "null", "null"),
            ("any_of", "None", "null"),
            ("any_of", " 12 ", "12"),
            ("any_of", "ten", "\"ten\""),
            ("any_of", "none", "\"none\""),
            ("any_of", " None", "\" None\""),
            ("listed", "None", "null"),
            ("listed", "7", "7"),
            ("openapi", "None", "null"),
            ("one_of", "2.5", "2.5"),
            ("nested", "True", "true"),
            ("nested", "None", "null"),
            ("only_null", "None", "null"),
            // Not nullable: `None` is not a spelling of an integer.
            ("plain", "None", "\"None\""),
            // Genuine strings and ambiguous unions keep the text.
            ("str_or_null", "None", "\"None\""),
            ("str_or_null", "null", "\"null\""),
            ("str_or_null", "10", "\"10\""),
            ("int_or_str", "10", "\"10\""),
            ("int_or_untyped", "10", "\"10\""),
            ("text_alias", "None", "\"None\""),
            ("int_or_bool", "true", "true"),
            ("int_or_bool", "10", "10"),
        ] {
            assert_eq!(converted(&schemas, param, raw), expected, "{param} {raw:?}");
        }
        // SGLang's typing and conversion are unchanged.
        let sglang = schemas.clone().with_typing(ArgumentTyping::Sglang);
        assert_eq!(sglang.param_type("f", "any_of"), "string");
        assert_eq!(sglang.convert("f", "any_of", "10"), Json::Str("10".into()));
        assert_eq!(sglang.param_type("f", "listed"), "integer");
        assert_eq!(
            sglang.convert("f", "listed", "None"),
            Json::Str("None".into())
        );
    }

    /// `allOf` branches and `$ref`s beside `properties` declare properties too,
    /// and a property defined in several places takes every definition.
    #[test]
    fn composed_properties_are_all_declared() {
        let schemas = one_tool(
            r##"{"type":"object",
                "properties":{"a":{"type":"string"},"shared":{"description":"x"},"clash":{"type":"string"},
                    "num":{"type":"number"}},
                "allOf":[
                    {"properties":{"b":{"type":"integer"},"shared":{"type":"integer"},"clash":{"type":"integer"},
                        "num":{"type":"integer"}}},
                    {"$ref":"#/$defs/More"}
                ],
                "anyOf":[
                    {"properties":{"kind":{"const":"x"},"x":{"type":"integer"},"either":{"type":"integer"}}},
                    {"properties":{"y":{"type":"boolean"},"either":{"type":"string"}}}
                ],
                "$defs":{"More":{"properties":{"c":{"type":"boolean"}},"allOf":[{"$ref":"#/$defs/Base"}]},
                    "Base":{"properties":{"d":{"type":"array"}}}}}"##,
        );
        for (param, expected) in [
            ("a", "string"),
            ("b", "integer"),
            ("c", "boolean"),
            ("d", "array"),
            ("shared", "integer"),
            ("clash", "string"),
            ("num", "integer"),
            ("kind", "string"),
            ("x", "integer"),
            ("y", "boolean"),
            ("either", "string"),
        ] {
            assert_eq!(schemas.param_type("f", param), expected, "{param}");
        }
        assert_eq!(converted(&schemas, "b", "10"), "10");
        assert_eq!(converted(&schemas, "clash", "10"), "\"10\"");
        assert_eq!(converted(&schemas, "either", "10"), "\"10\"");
        let sglang = schemas.clone().with_typing(ArgumentTyping::Sglang);
        for param in ["b", "c", "d", "x", "y"] {
            assert_eq!(sglang.param_type("f", param), "string", "{param}");
        }

        // The whole parameters object behind a `$ref`.
        let schemas = one_tool(
            r##"{"$ref":"#/$defs/Args","$defs":{"Args":{"type":"object","properties":{"n":{"type":"integer"}}}}}"##,
        );
        assert_eq!(schemas.param_type("f", "n"), "integer");
    }

    /// Local `$ref`s resolve by JSON Pointer within the tool's `parameters`; any other
    /// reference, a missing target, or a cycle adds no type.
    #[test]
    fn local_refs_resolve_and_others_add_nothing() {
        let schemas = one_tool(
            r##"{"type":"object","properties":{
                "count":{"anyOf":[{"$ref":"#/$defs/Count"},{"type":"null"}]},
                "described":{"$ref":"#/$defs/Count","description":"siblings apply too"},
                "chained":{"$ref":"#/$defs/Alias"},
                "escaped":{"$ref":"#/$defs/a~1b~0c"},
                "indexed":{"$ref":"#/$defs/Pair/prefixItems/1"},
                "leading_zero":{"$ref":"#/$defs/Pair/prefixItems/01"},
                "narrowed":{"type":"number","$ref":"#/$defs/Count"},
                "missing":{"$ref":"#/$defs/Nope"},
                "remote":{"$ref":"https://example.com/schema.json#/$defs/Count"},
                "relative":{"$ref":"other.json"},
                "typed_remote":{"type":"integer","$ref":"https://example.com/s.json"},
                "self_union":{"$ref":"#/$defs/Loop"},
                "self_typed":{"$ref":"#/$defs/Typed"},
                "mutual":{"$ref":"#/$defs/Ping"},
                "root":{"$ref":"#"}
            },
            "$defs":{
                "Count":{"type":"integer","minimum":0},
                "Alias":{"allOf":[{"$ref":"#/$defs/Count"}]},
                "a/b~c":{"type":"boolean"},
                "Pair":{"prefixItems":[{"type":"string"},{"type":"number"}]},
                "Loop":{"anyOf":[{"type":"integer"},{"$ref":"#/$defs/Loop"}]},
                "Typed":{"type":"integer","allOf":[{"$ref":"#/$defs/Typed"}]},
                "Ping":{"type":["integer","null"],"allOf":[{"$ref":"#/$defs/Pong"}]},
                "Pong":{"allOf":[{"$ref":"#/$defs/Ping"}]}
            }}"##,
        );
        for (param, expected) in [
            ("count", ("integer", true)),
            ("described", ("integer", false)),
            ("chained", ("integer", false)),
            ("escaped", ("boolean", false)),
            ("indexed", ("number", false)),
            ("leading_zero", ("string", false)),
            ("narrowed", ("integer", false)),
            ("missing", ("string", false)),
            ("remote", ("string", false)),
            ("relative", ("string", false)),
            ("typed_remote", ("integer", false)),
            ("self_union", ("string", false)),
            ("self_typed", ("integer", false)),
            ("mutual", ("integer", true)),
            ("root", ("object", false)),
        ] {
            assert_eq!(
                typed(&schemas, param),
                (expected.0.to_string(), expected.1),
                "{param}"
            );
        }
        assert_eq!(converted(&schemas, "count", "None"), "null");
        assert_eq!(converted(&schemas, "count", "3"), "3");
        assert_eq!(converted(&schemas, "missing", "3"), "\"3\"");
    }

    /// `$ref`s that expand past the budget, or nest past [`MAX_SCHEMA_DEPTH`], end
    /// the tool's resolution in a moment, and the tool is typed as SGLang types it.
    #[test]
    fn ref_expansion_is_bounded() {
        // Deep enough to double past any budget, shallow enough for the depth bound.
        const LEVELS: usize = 25;
        let defs = |levels: usize, make: &dyn Fn(usize) -> String| -> String {
            (0..levels)
                .map(|i| format!(r##""D{i}":{}"##, make(i)))
                .chain(std::iter::once(format!(
                    r##""D{levels}":{{"type":"integer","properties":{{"deep":{{"type":"integer"}}}}}}"##
                )))
                .collect::<Vec<_>>()
                .join(",")
        };
        // Each definition refers to the next twice: 2^60 expansions unbounded.
        let doubling = defs(LEVELS, &|i| {
            let next = i + 1;
            format!(r##"{{"allOf":[{{"$ref":"#/$defs/D{next}"}},{{"$ref":"#/$defs/D{next}"}}]}}"##)
        });
        let doubling_union = defs(LEVELS, &|i| {
            let next = i + 1;
            format!(r##"{{"anyOf":[{{"$ref":"#/$defs/D{next}"}},{{"$ref":"#/$defs/D{next}"}}]}}"##)
        });
        let (time, ()) = cpu_time::of(|| {
            // Property types are resolved once per target: linear, and resolved.
            let schemas = one_tool(&format!(
                r##"{{"properties":{{"n":{{"$ref":"#/$defs/D0"}},"m":{{"$ref":"#/$defs/D0"}}}},"$defs":{{{doubling_union}}}}}"##
            ));
            assert_eq!(typed(&schemas, "n"), ("integer".to_string(), false));
            assert_eq!(typed(&schemas, "m"), ("integer".to_string(), false));

            // Properties behind refs expand per use, until the budget ends it.
            let schemas = one_tool(&format!(
                r##"{{"properties":{{"n":{{"type":"integer"}},"o":{{"anyOf":[{{"type":"integer"}},{{"type":"null"}}]}}}},
                "allOf":[{{"$ref":"#/$defs/D0"}}],"$defs":{{{doubling}}}}}"##
            ));
            assert_eq!(typed(&schemas, "n"), ("integer".to_string(), false));
            assert_eq!(typed(&schemas, "o"), ("string".to_string(), false));
            assert_eq!(typed(&schemas, "deep"), ("string".to_string(), false));

            // A chain longer than the depth bound.
            let chain = defs(100, &|i| format!(r##"{{"$ref":"#/$defs/D{}"}}"##, i + 1));
            let schemas = one_tool(&format!(
                r##"{{"properties":{{"n":{{"type":"integer"}},"c":{{"$ref":"#/$defs/D0"}}}},"$defs":{{{chain}}}}}"##
            ));
            assert_eq!(typed(&schemas, "n"), ("integer".to_string(), false));
            assert_eq!(typed(&schemas, "c"), ("string".to_string(), false));
            // Within the bound the same chain resolves.
            let schemas = one_tool(&format!(
                r##"{{"properties":{{"c":{{"$ref":"#/$defs/D50"}}}},"$defs":{{{chain}}}}}"##
            ));
            assert_eq!(typed(&schemas, "c"), ("integer".to_string(), false));
        });
        assert!(time < std::time::Duration::from_secs(3), "{time:?}");
    }

    /// Many properties sharing a few definitions stay within the budget.
    #[test]
    fn shared_definitions_resolve_within_budget() {
        const PROPERTIES: usize = 5_000;
        let members: Vec<String> = (0..PROPERTIES)
            .map(|i| {
                format!(
                    r##""p{i}":{{"anyOf":[{{"$ref":"#/$defs/Id"}},{{"type":"null"}}],"description":"d"}}"##
                )
            })
            .collect();
        let schemas = one_tool(&format!(
            r##"{{"properties":{{{}}},"allOf":[{{"$ref":"#/$defs/Base"}},{{"$ref":"#/$defs/Base"}}],
                "$defs":{{"Id":{{"allOf":[{{"$ref":"#/$defs/Int"}}],"title":"Id"}},"Int":{{"type":"integer"}},
                    "Base":{{"properties":{{"base":{{"$ref":"#/$defs/Id"}}}}}}}}}}"##,
            members.join(",")
        ));
        for i in (0..PROPERTIES).step_by(499) {
            assert_eq!(
                typed(&schemas, &format!("p{i}")),
                ("integer".to_string(), true)
            );
        }
        assert_eq!(typed(&schemas, "base"), ("integer".to_string(), false));
    }

    /// `get_schema_properties` and the type resolution as SGLang writes them: the
    /// merge recomputed at every level, keys compared one by one, the type list
    /// deduplicated before it is read. The index must type every parameter the same.
    fn reference_param_type(tools: &Json, function: &str, param: &str) -> String {
        fn properties(schema: &Json) -> Vec<(String, Json)> {
            let Json::Object(_) = schema else {
                return Vec::new();
            };
            if let Some(Json::Object(props)) = schema.get("properties") {
                return props.clone();
            }
            let mut merged: Vec<(String, Json)> = Vec::new();
            for keyword in ["anyOf", "oneOf", "allOf"] {
                if let Some(Json::Array(branches)) = schema.get(keyword) {
                    for branch in branches {
                        for (k, v) in properties(branch) {
                            if !merged.iter().any(|(m, _)| *m == k) {
                                merged.push((k, v));
                            }
                        }
                    }
                }
            }
            merged
        }
        let string = || "string".to_string();
        let Some(tool) = tools.as_array().unwrap_or_default().iter().find(|tool| {
            tool.get("function")
                .and_then(|f| f.get("name"))
                .and_then(Json::as_str)
                == Some(function)
        }) else {
            return string();
        };
        let props = tool
            .get("function")
            .and_then(|f| f.get("parameters"))
            .map(properties)
            .unwrap_or_default();
        let Some((_, schema)) = props.iter().find(|(k, _)| k == param) else {
            return string();
        };
        let Json::Object(_) = schema else {
            return string();
        };
        match schema.get("type") {
            None => string(),
            Some(Json::Str(t)) => normalize_type_name(t),
            Some(Json::Array(types)) => {
                let mut normalized: Vec<String> = Vec::new();
                for t in types.iter().filter_map(Json::as_str) {
                    let n = normalize_type_name(t);
                    if !normalized.contains(&n) {
                        normalized.push(n);
                    }
                }
                if normalized.iter().any(|t| t == "string") {
                    string()
                } else {
                    normalized
                        .into_iter()
                        .find(|t| t != "null")
                        .unwrap_or_else(string)
                }
            }
            Some(_) => string(),
        }
    }

    /// A random schema over a few property names, types and combinators.
    fn schema() -> impl proptest::strategy::Strategy<Value = Json> {
        use proptest::prelude::*;
        let name = proptest::sample::select(vec!["a", "b", "c", "d"]);
        let type_name = proptest::sample::select(vec![
            "string",
            "integer",
            "null",
            "number",
            "bool",
            "VARCHAR(8)",
            "int64",
            "custom",
        ]);
        let declared = prop_oneof![
            Just(None),
            type_name
                .clone()
                .prop_map(|t| Some(Json::Str(t.to_string()))),
            proptest::collection::vec(type_name, 0..4).prop_map(|ts| {
                Some(Json::Array(
                    ts.into_iter().map(|t| Json::Str(t.to_string())).collect(),
                ))
            }),
            Just(Some(Json::Bool(true))),
        ];
        let property = declared.prop_map(|t| match t {
            None => Json::Object(Vec::new()),
            Some(Json::Bool(b)) => Json::Bool(b),
            Some(t) => Json::Object(vec![("type".to_string(), t)]),
        });
        let props = proptest::collection::vec((name, property), 0..4).prop_map(|members| {
            let mut object = ObjectBuilder::default();
            for (k, v) in members {
                object.insert(k.to_string(), v);
            }
            Json::Object(vec![("properties".to_string(), object.finish())])
        });
        props.prop_recursive(4, 32, 4, |inner| {
            let keyword = proptest::sample::select(vec!["anyOf", "oneOf", "allOf", "properties"]);
            proptest::collection::vec((keyword, proptest::collection::vec(inner, 0..4)), 0..4)
                .prop_map(|members| {
                    let mut object = ObjectBuilder::default();
                    for (k, branches) in members {
                        object.insert(k.to_string(), Json::Array(branches));
                    }
                    object.finish()
                })
        })
    }

    proptest::proptest! {
        #[test]
        fn the_index_types_parameters_as_the_merge_does(
            schemas in proptest::collection::vec(
                (proptest::sample::select(vec!["f", "g"]), schema()), 0..4,
            ),
        ) {
            let tools = Json::Array(
                schemas
                    .into_iter()
                    .map(|(name, parameters)| {
                        Json::Object(vec![(
                            "function".to_string(),
                            Json::Object(vec![
                                ("name".to_string(), Json::Str(name.to_string())),
                                ("parameters".to_string(), parameters),
                            ]),
                        )])
                    })
                    .collect(),
            );
            let index = ToolSchemas::from_tools(&tools).with_typing(ArgumentTyping::Sglang);
            for function in ["f", "g", "h"] {
                for param in ["a", "b", "c", "d", "e"] {
                    proptest::prop_assert_eq!(
                        index.param_type(function, param),
                        reference_param_type(&tools, function, param),
                        "{} {} in {}", function, param, json::dumps_default(&tools)
                    );
                }
            }
        }
    }

    /// Typing is linear in the schemas: many properties under many levels of
    /// `anyOf`, and a long list of types (merging and deduplicating by scanning is
    /// quadratic).
    #[test]
    fn large_schemas_index_in_linear_time() {
        const LEVELS: usize = 8;
        let typing = |mut schema: String, param: &str, expected: &str| {
            for _ in 0..LEVELS {
                schema = format!(r#"{{"anyOf":[{schema}]}}"#);
            }
            let tools = json::parse(&format!(
                r#"[{{"function":{{"name":"f","parameters":{schema}}}}}]"#
            ))
            .unwrap();
            let (time, schemas) = cpu_time::of(|| ToolSchemas::from_tools(&tools));
            assert_eq!(schemas.param_type("f", param), expected);
            time
        };
        cpu_time::assert_linear(1_000, |properties| {
            let members: Vec<String> = (0..properties)
                .map(|i| format!(r#""p{i}":{{"type":"integer"}}"#))
                .collect();
            let last = format!("p{}", properties - 1);
            let schema = format!(r#"{{"properties":{{{}}}}}"#, members.join(","));
            typing(schema, &last, "integer")
        });
        cpu_time::assert_linear(2_000, |types| {
            let types: Vec<String> = (0..types).map(|i| format!(r#""t{i}""#)).collect();
            let schema = format!(
                r#"{{"properties":{{"wide":{{"type":["null",{}]}}}}}}"#,
                types.join(",")
            );
            typing(schema, "wide", "t0")
        });
    }

    /// A number that overflows binary64 (`1e400`), at the top level or nested, never
    /// reaches `arguments` as `Infinity`: under either rule the converted value
    /// serializes to strict JSON (checked with serde_json too), and the round-trip rule
    /// keeps the model's text.
    #[test]
    fn overflowing_numbers_never_become_infinity() {
        let tools = json::parse(
            r#"[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{
                "n":{"type":"number"},"i":{"type":"integer"},"a":{"type":"array"},"o":{"type":"object"},
                "u":{"type":"custom"}}}}}]"#,
        )
        .unwrap();
        for typing in [ArgumentTyping::RoundTrip, ArgumentTyping::Sglang] {
            let schemas = ToolSchemas::from_tools(&tools).with_typing(typing);
            for (param, raw) in [
                ("n", "1e400"),
                ("n", "-1e400"),
                ("i", "1e400"),
                ("a", "[1, 1e400]"),
                ("o", r#"{"x": {"y": -1e999}}"#),
                ("u", "1e400"),
            ] {
                let value = schemas.convert("f", param, raw);
                let text = json::dumps_default(&value);
                assert!(
                    json::parse_strict(&text).is_ok(),
                    "{typing:?} {param}: {text}"
                );
                assert!(
                    serde_json::from_str::<serde_json::Value>(&text).is_ok(),
                    "{typing:?} {param}: {text}"
                );
                if typing == ArgumentTyping::RoundTrip {
                    assert_eq!(value, Json::Str(raw.to_string()), "{param}");
                }
            }
        }
    }

    proptest::proptest! {
        #[test]
        fn any_text_converts_to_valid_json(
            raw in proptest::prop_oneof![
                "-?[0-9]e[34][0-9]{2}",
                "\\[[0-9]e400(, -?1e[0-9]{3})*\\]",
                "\\PC{0,40}",
                "[\\[\\]{}(),:'\"\\\\#\n +\\-.0-9eEjxXbBoO_a-zA-Z&;]{0,40}",
            ],
            t in proptest::sample::select(vec![
                "string", "integer", "number", "boolean", "object", "array", "null", "custom",
            ]),
        ) {
            for value in [convert_parameter_sglang(&raw, t), convert_parameter_round_trip(&raw, t)] {
                let text = json::dumps_default(&value);
                proptest::prop_assert!(json::parse_strict(&text).is_ok(), "{text}");
            }
        }
    }
}
