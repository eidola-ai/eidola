//! Apple code requirements, read from their compiled form.
//!
//! A signature's requirement set (CodeDirectory special slot 2) holds the
//! designated requirement: the rule macOS uses to decide whether two pieces
//! of code are "the same app", which is what keychain access lists and
//! privacy (TCC) grants are keyed to. [`requirement_text`] renders a compiled
//! requirement in a canonical text form, so a designated requirement can be
//! compared with a pinned one on any platform.
//!
//! The canonical form follows Apple's requirement language with two rules
//! that make it a normal form rather than a spelling: every `and` and `or`
//! chain is flattened and its terms sorted, so two compilations of the same
//! conjunction read the same; and every string is quoted. A Developer ID
//! designated requirement reads
//!
//! ```text
//! anchor apple generic and certificate 1[field.1.2.840.113635.100.6.2.6] /* exists */ and certificate leaf[field.1.2.840.113635.100.6.1.13] /* exists */ and certificate leaf[subject.OU] = "TEAMID1234" and identifier "com.example.app"
//! ```
//!
//! which is also valid requirement-language source. Operators this does not
//! know, and date comparisons, are refused rather than rendered.

use std::fmt::Write as _;

/// Magic of one compiled requirement.
pub const CSMAGIC_REQUIREMENT: u32 = 0xfade_0c00;
/// Magic of a requirement set, the blob in special slot 2.
pub(crate) const CSMAGIC_REQUIREMENTS: u32 = 0xfade_0c01;
/// The requirement type of the designated requirement within a set.
const DESIGNATED_REQUIREMENT_TYPE: u32 = 3;
/// The only requirement kind: an expression.
const EXPRESSION_FORM: u32 = 1;
/// Deeper nesting than any real requirement, and shallow enough that a
/// hostile blob cannot exhaust the stack.
const MAX_DEPTH: usize = 64;

/// The designated requirement in a requirement-set blob, rendered
/// canonically. `None` when the set holds no designated requirement, as an
/// ad-hoc signature's empty set does.
pub(crate) fn designated_requirement(set: &[u8]) -> Result<Option<String>, String> {
    if read_u32(set, 0)? != CSMAGIC_REQUIREMENTS {
        return Err("requirements slot is not a requirement set".into());
    }
    let length = to_usize(read_u32(set, 4)?)?;
    let set = set
        .get(..length)
        .ok_or("requirement set length exceeds its slot")?;
    let count = to_usize(read_u32(set, 8)?)?;
    let mut designated = None;
    for index in 0..count {
        let entry = index
            .checked_mul(8)
            .and_then(|offset| offset.checked_add(12))
            .ok_or("requirement set index overflow")?;
        let kind = read_u32(set, entry)?;
        let offset = to_usize(read_u32(set, entry + 4)?)?;
        if kind != DESIGNATED_REQUIREMENT_TYPE {
            continue;
        }
        let blob_length = to_usize(read_u32(set, offset + 4)?)?;
        let end = offset
            .checked_add(blob_length)
            .ok_or("requirement range overflow")?;
        let blob = set
            .get(offset..end)
            .ok_or("designated requirement exceeds its set")?;
        if designated.replace(requirement_text(blob)?).is_some() {
            return Err("requirement set has more than one designated requirement".into());
        }
    }
    Ok(designated)
}

/// Render one compiled requirement (a blob with magic
/// [`CSMAGIC_REQUIREMENT`]) in the canonical text form.
pub fn requirement_text(blob: &[u8]) -> Result<String, String> {
    if read_u32(blob, 0)? != CSMAGIC_REQUIREMENT {
        return Err("blob is not a code requirement".into());
    }
    let length = to_usize(read_u32(blob, 4)?)?;
    let blob = blob
        .get(..length)
        .ok_or("requirement length exceeds the data holding it")?;
    if read_u32(blob, 8)? != EXPRESSION_FORM {
        return Err("requirement is not in expression form".into());
    }
    let mut reader = Reader { blob, at: 12 };
    let expression = reader.expression(0)?;
    // The compiler pads to a word; anything more is not part of the rule.
    if blob[reader.at..].len() >= 4 || blob[reader.at..].iter().any(|byte| *byte != 0) {
        return Err("requirement has bytes after its expression".into());
    }
    Ok(expression.render())
}

enum Node {
    And(Vec<Node>),
    Or(Vec<Node>),
    Not(Box<Node>),
    Atom(String),
}

impl Node {
    fn render(&self) -> String {
        match self {
            Node::Atom(text) => text.clone(),
            Node::Not(inner) => format!("! {}", inner.render_operand()),
            Node::And(terms) => Self::chain(terms, " and ", |n| matches!(n, Node::Or(_))),
            Node::Or(terms) => Self::chain(terms, " or ", |_| false),
        }
    }

    /// Terms of a flattened chain, each rendered, sorted, and joined.
    fn chain(terms: &[Node], joiner: &str, needs_parentheses: fn(&Node) -> bool) -> String {
        let mut rendered: Vec<String> = terms
            .iter()
            .map(|term| {
                if needs_parentheses(term) {
                    format!("({})", term.render())
                } else {
                    term.render()
                }
            })
            .collect();
        rendered.sort();
        rendered.join(joiner)
    }

    fn render_operand(&self) -> String {
        match self {
            Node::And(_) | Node::Or(_) => format!("({})", self.render()),
            _ => self.render(),
        }
    }
}

struct Reader<'a> {
    blob: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn u32(&mut self) -> Result<u32, String> {
        let value = read_u32(self.blob, self.at)?;
        self.at += 4;
        Ok(value)
    }

    /// A length-prefixed byte string, padded to a word.
    fn data(&mut self) -> Result<&[u8], String> {
        let length = to_usize(self.u32()?)?;
        let end = self
            .at
            .checked_add(length)
            .ok_or("requirement data overflow")?;
        let bytes = self
            .blob
            .get(self.at..end)
            .ok_or("requirement data exceeds the requirement")?;
        let padded = end
            .checked_add(3)
            .map(|n| n & !3)
            .ok_or("requirement data overflow")?;
        if padded > self.blob.len() {
            return Err("requirement data padding exceeds the requirement".into());
        }
        self.at = padded;
        Ok(bytes)
    }

    fn expression(&mut self, depth: usize) -> Result<Node, String> {
        if depth > MAX_DEPTH {
            return Err("requirement nests too deeply".into());
        }
        let op = self.u32()?;
        if op & 0xff00_0000 != 0 {
            return Err(format!("requirement operator {op:#x} carries flags"));
        }
        Ok(match op {
            0 => Node::Atom("never".into()),
            1 => Node::Atom("always".into()),
            2 => Node::Atom(format!("identifier {}", string(self.data()?))),
            3 => Node::Atom("anchor apple".into()),
            4 => {
                let slot = self.slot()?;
                Node::Atom(format!("certificate {slot} = {}", hex(self.data()?)))
            }
            6 | 7 => {
                let left = self.expression(depth + 1)?;
                let right = self.expression(depth + 1)?;
                let mut terms = Vec::new();
                for term in [left, right] {
                    match (op, term) {
                        (6, Node::And(inner)) | (7, Node::Or(inner)) => terms.extend(inner),
                        (_, term) => terms.push(term),
                    }
                }
                if op == 6 {
                    Node::And(terms)
                } else {
                    Node::Or(terms)
                }
            }
            8 => Node::Atom(format!("cdhash {}", hex(self.data()?))),
            9 => Node::Not(Box::new(self.expression(depth + 1)?)),
            10 => {
                let key = string(self.data()?);
                Node::Atom(format!("info[{key}]{}", self.match_suffix()?))
            }
            11 => {
                let slot = self.slot()?;
                let field = field_name(self.data()?)?;
                Node::Atom(format!(
                    "certificate {slot}[{field}]{}",
                    self.match_suffix()?
                ))
            }
            12 => Node::Atom(format!("certificate {} trusted", self.slot()?)),
            13 => Node::Atom("anchor trusted".into()),
            14 | 17 => {
                let slot = self.slot()?;
                let oid = oid(self.data()?)?;
                let kind = if op == 14 { "field" } else { "policy" };
                Node::Atom(format!(
                    "certificate {slot}[{kind}.{oid}]{}",
                    self.match_suffix()?
                ))
            }
            15 => Node::Atom("anchor apple generic".into()),
            16 => {
                let key = string(self.data()?);
                Node::Atom(format!("entitlement[{key}]{}", self.match_suffix()?))
            }
            20 => Node::Atom(format!("platform = {}", self.u32()?)),
            21 => Node::Atom("notarized".into()),
            23 => Node::Atom("legacy".into()),
            other => return Err(format!("requirement operator {other} is not supported")),
        })
    }

    fn slot(&mut self) -> Result<String, String> {
        Ok(match self.u32()? as i32 {
            0 => "leaf".into(),
            -1 => "root".into(),
            n if n > 0 => n.to_string(),
            n => return Err(format!("certificate slot {n} is not supported")),
        })
    }

    fn match_suffix(&mut self) -> Result<String, String> {
        let op = self.u32()?;
        let comparison = match op {
            0 => return Ok(" /* exists */".into()),
            14 => return Ok(" absent".into()),
            1 => "=",
            2 => "~",
            3 => "^=",
            4 => "$=",
            5 => "<",
            6 => ">",
            7 => "<=",
            8 => ">=",
            other => {
                return Err(format!(
                    "requirement match operator {other} is not supported"
                ));
            }
        };
        Ok(format!(" {comparison} {}", string(self.data()?)))
    }
}

/// A quoted string, or hex where the bytes are not printable UTF-8.
fn string(bytes: &[u8]) -> String {
    match std::str::from_utf8(bytes) {
        Ok(text) if !text.chars().any(char::is_control) => {
            let mut out = String::with_capacity(text.len() + 2);
            out.push('"');
            for c in text.chars() {
                if c == '"' || c == '\\' {
                    out.push('\\');
                }
                out.push(c);
            }
            out.push('"');
            out
        }
        _ => hex(bytes),
    }
}

fn hex(bytes: &[u8]) -> String {
    let mut out = String::from("H\"");
    for byte in bytes {
        write!(out, "{byte:02x}").expect("writing to a String cannot fail");
    }
    out.push('"');
    out
}

/// A certificate field name such as `subject.OU`, written bare.
fn field_name(bytes: &[u8]) -> Result<String, String> {
    std::str::from_utf8(bytes)
        .ok()
        .filter(|name| {
            !name.is_empty()
                && name
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '_' || c == '-')
        })
        .map(str::to_owned)
        .ok_or_else(|| "certificate field name is not a plain name".into())
}

/// An object identifier's DER content octets, in dotted form.
fn oid(bytes: &[u8]) -> Result<String, String> {
    let mut arcs: Vec<u64> = Vec::new();
    let mut value: u64 = 0;
    for (index, byte) in bytes.iter().enumerate() {
        if value == 0 && *byte == 0x80 {
            return Err("object identifier is not minimally encoded".into());
        }
        value = value
            .checked_mul(128)
            .and_then(|v| v.checked_add(u64::from(byte & 0x7f)))
            .ok_or("object identifier arc overflows")?;
        if byte & 0x80 == 0 {
            if arcs.is_empty() {
                let first = (value / 40).min(2);
                arcs.push(first);
                arcs.push(value - first * 40);
            } else {
                arcs.push(value);
            }
            value = 0;
        } else if index + 1 == bytes.len() {
            return Err("object identifier ends mid-arc".into());
        }
    }
    if arcs.is_empty() {
        return Err("object identifier is empty".into());
    }
    Ok(arcs
        .iter()
        .map(u64::to_string)
        .collect::<Vec<_>>()
        .join("."))
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, String> {
    let end = offset.checked_add(4).ok_or("integer range overflow")?;
    let encoded: [u8; 4] = bytes
        .get(offset..end)
        .ok_or("integer field exceeds blob")?
        .try_into()
        .map_err(|_| "integer width mismatch")?;
    Ok(u32::from_be_bytes(encoded))
}

fn to_usize(value: u32) -> Result<usize, String> {
    usize::try_from(value).map_err(|_| "blob offset does not fit memory".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A requirement compiler for the operators the tests need, so the
    /// expected bytes are built rather than pasted.
    #[derive(Default)]
    struct Compiler(Vec<u8>);

    impl Compiler {
        fn op(mut self, op: u32) -> Self {
            self.0.extend(op.to_be_bytes());
            self
        }
        fn data(mut self, bytes: &[u8]) -> Self {
            self.0.extend((bytes.len() as u32).to_be_bytes());
            self.0.extend(bytes);
            while !self.0.len().is_multiple_of(4) {
                self.0.push(0);
            }
            self
        }
        fn requirement(self) -> Vec<u8> {
            let mut blob = Vec::new();
            blob.extend(CSMAGIC_REQUIREMENT.to_be_bytes());
            blob.extend(((self.0.len() + 12) as u32).to_be_bytes());
            blob.extend(EXPRESSION_FORM.to_be_bytes());
            blob.extend(self.0);
            blob
        }
    }

    const DEVELOPER_ID_INTERMEDIATE: [u8; 10] =
        [0x2a, 0x86, 0x48, 0x86, 0xf7, 0x63, 0x64, 0x06, 0x02, 0x06];
    const DEVELOPER_ID_LEAF: [u8; 10] =
        [0x2a, 0x86, 0x48, 0x86, 0xf7, 0x63, 0x64, 0x06, 0x01, 0x0d];

    /// The designated requirement `codesign` derives for a Developer ID
    /// signature, in the operator order it writes.
    fn developer_id(identifier: &str, team: &str) -> Vec<u8> {
        Compiler::default()
            .op(6)
            .op(2)
            .data(identifier.as_bytes())
            .op(6)
            .op(15)
            .op(6)
            .op(14)
            .op(1)
            .data(&DEVELOPER_ID_INTERMEDIATE)
            .op(0)
            .op(6)
            .op(14)
            .op(0)
            .data(&DEVELOPER_ID_LEAF)
            .op(0)
            .op(11)
            .op(0)
            .data(b"subject.OU")
            .op(1)
            .data(team.as_bytes())
            .requirement()
    }

    fn set(requirements: &[(u32, Vec<u8>)]) -> Vec<u8> {
        let header = 12 + 8 * requirements.len();
        let mut index: Vec<u8> = Vec::new();
        let mut body: Vec<u8> = Vec::new();
        for (kind, blob) in requirements {
            index.extend(kind.to_be_bytes());
            index.extend(((header + body.len()) as u32).to_be_bytes());
            body.extend(blob);
        }
        let mut out = Vec::new();
        out.extend(CSMAGIC_REQUIREMENTS.to_be_bytes());
        out.extend(((header + body.len()) as u32).to_be_bytes());
        out.extend((requirements.len() as u32).to_be_bytes());
        out.extend(index);
        out.extend(body);
        out
    }

    const DEVELOPER_ID_TEXT: &str = "anchor apple generic and certificate 1[field.1.2.840.113635.100.6.2.6] /* exists */ and certificate leaf[field.1.2.840.113635.100.6.1.13] /* exists */ and certificate leaf[subject.OU] = \"TEAMID1234\" and identifier \"ai.eidola.example\"";

    #[test]
    fn a_developer_id_requirement_reads_in_canonical_form() {
        let blob = developer_id("ai.eidola.example", "TEAMID1234");
        assert_eq!(requirement_text(&blob).unwrap(), DEVELOPER_ID_TEXT);
        assert_eq!(
            designated_requirement(&set(&[(3, blob)]))
                .unwrap()
                .as_deref(),
            Some(DEVELOPER_ID_TEXT)
        );
    }

    #[test]
    fn the_same_conjunction_nested_another_way_reads_the_same() {
        // ((anchor and identifier) and OU) against (OU and (identifier and anchor)).
        let left = Compiler::default()
            .op(6)
            .op(6)
            .op(15)
            .op(2)
            .data(b"x")
            .op(11)
            .op(0)
            .data(b"subject.OU")
            .op(1)
            .data(b"T")
            .requirement();
        let right = Compiler::default()
            .op(6)
            .op(11)
            .op(0)
            .data(b"subject.OU")
            .op(1)
            .data(b"T")
            .op(6)
            .op(2)
            .data(b"x")
            .op(15)
            .requirement();
        assert_eq!(
            requirement_text(&left).unwrap(),
            requirement_text(&right).unwrap()
        );
    }

    #[test]
    fn a_disjunction_inside_a_conjunction_keeps_its_grouping() {
        let blob = Compiler::default()
            .op(6)
            .op(15)
            .op(7)
            .op(2)
            .data(b"b")
            .op(2)
            .data(b"a")
            .requirement();
        assert_eq!(
            requirement_text(&blob).unwrap(),
            "(identifier \"a\" or identifier \"b\") and anchor apple generic"
        );
    }

    #[test]
    fn an_ad_hoc_signature_s_empty_set_has_no_designated_requirement() {
        assert_eq!(designated_requirement(&set(&[])).unwrap(), None);
        // A host requirement alone is not a designated one.
        let host = Compiler::default().op(1).requirement();
        assert_eq!(designated_requirement(&set(&[(1, host)])).unwrap(), None);
    }

    #[test]
    fn strings_are_quoted_and_escaped() {
        let blob = Compiler::default().op(2).data(b"a\"b\\c").requirement();
        assert_eq!(requirement_text(&blob).unwrap(), r#"identifier "a\"b\\c""#);
        let binary = Compiler::default().op(8).data(&[0, 1, 0xfe]).requirement();
        assert_eq!(requirement_text(&binary).unwrap(), "cdhash H\"0001fe\"");
    }

    #[test]
    fn malformed_and_unknown_requirements_are_refused() {
        let unknown = Compiler::default().op(99).requirement();
        assert!(requirement_text(&unknown).is_err());
        let flagged = Compiler::default().op(0x8000_0001).requirement();
        assert!(requirement_text(&flagged).is_err());
        let truncated = {
            let mut blob = developer_id("x", "T");
            let length = blob.len() as u32 - 8;
            blob[4..8].copy_from_slice(&length.to_be_bytes());
            blob
        };
        assert!(requirement_text(&truncated).is_err());
        let trailing = Compiler::default().op(1).op(1).requirement();
        assert!(requirement_text(&trailing).is_err());
        let date = Compiler::default()
            .op(14)
            .op(0)
            .data(&DEVELOPER_ID_LEAF)
            .op(10)
            .requirement();
        assert!(requirement_text(&date).is_err());
        let mut deep = Compiler::default();
        for _ in 0..=MAX_DEPTH + 1 {
            deep = deep.op(9);
        }
        assert!(requirement_text(&deep.op(1).requirement()).is_err());
        let two = set(&[(3, developer_id("a", "T")), (3, developer_id("b", "T"))]);
        assert!(designated_requirement(&two).is_err());
    }
}
