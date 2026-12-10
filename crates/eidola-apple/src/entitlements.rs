//! A signature's entitlements, read as values.
//!
//! A signature carries its entitlements twice: as an XML property list
//! (special slot 5) and as DER (slot 7), which current macOS releases read.
//! Both are hashed into the CodeDirectory, so both are signed, and a signer
//! can make them disagree. Each form present is parsed into the same value
//! shape and the two must be equal; what [`crate::SignatureFacts`] reports is
//! that one value, so a policy compares meaning rather than bytes.
//!
//! Values are what entitlements hold: booleans, integers, strings, arrays
//! and dictionaries. Anything else (a date, data, a real number) has no DER
//! form and is refused.

use serde_json::{Map, Value};

pub(crate) const CSMAGIC_EMBEDDED_ENTITLEMENTS: u32 = 0xfade_7171;
pub(crate) const CSMAGIC_EMBEDDED_DER_ENTITLEMENTS: u32 = 0xfade_7172;
const MAX_DEPTH: usize = 32;

/// The XML form's payload, parsed.
pub(crate) fn from_xml(payload: &[u8]) -> Result<Map<String, Value>, String> {
    let value = plist::Value::from_reader_xml(payload)
        .map_err(|error| format!("entitlements are not an XML property list: {error}"))?;
    match plist_value(value, 0)? {
        Value::Object(map) => Ok(map),
        _ => Err("entitlements are not a dictionary".into()),
    }
}

fn plist_value(value: plist::Value, depth: usize) -> Result<Value, String> {
    if depth > MAX_DEPTH {
        return Err("entitlements nest too deeply".into());
    }
    Ok(match value {
        plist::Value::Boolean(b) => Value::Bool(b),
        plist::Value::Integer(i) => match (i.as_signed(), i.as_unsigned()) {
            (Some(n), _) => Value::from(n),
            (None, Some(n)) => Value::from(n),
            (None, None) => return Err("entitlement integer is out of range".into()),
        },
        plist::Value::String(s) => Value::String(s),
        plist::Value::Array(items) => Value::Array(
            items
                .into_iter()
                .map(|item| plist_value(item, depth + 1))
                .collect::<Result<_, _>>()?,
        ),
        plist::Value::Dictionary(dictionary) => Value::Object(
            dictionary
                .into_iter()
                .map(|(key, item)| Ok((key, plist_value(item, depth + 1)?)))
                .collect::<Result<_, String>>()?,
        ),
        _ => {
            return Err(
                "an entitlement value is not a boolean, integer, string, array or dictionary"
                    .into(),
            );
        }
    })
}

/// The DER form's payload, parsed: `[APPLICATION 16] { INTEGER 1,
/// [CONTEXT 16] dictionary }`, a dictionary being a sequence of
/// `SEQUENCE { UTF8String key, value }`.
pub(crate) fn from_der(payload: &[u8]) -> Result<Map<String, Value>, String> {
    let mut outer = Der::new(payload);
    let mut body = Der::new(outer.expect(0x70)?);
    if !outer.is_empty() {
        return Err("DER entitlements have bytes after their envelope".into());
    }
    if body.expect(0x02)? != [1] {
        return Err("DER entitlements are not version 1".into());
    }
    let dictionary = dictionary(body.expect(0xb0)?, 0)?;
    if !body.is_empty() {
        return Err("DER entitlements have bytes after their dictionary".into());
    }
    Ok(dictionary)
}

fn dictionary(contents: &[u8], depth: usize) -> Result<Map<String, Value>, String> {
    let mut entries = Der::new(contents);
    let mut map = Map::new();
    while !entries.is_empty() {
        let mut entry = Der::new(entries.expect(0x30)?);
        let key = std::str::from_utf8(entry.expect(0x0c)?)
            .map_err(|_| "DER entitlement key is not UTF-8")?
            .to_owned();
        let value = der_value(&mut entry, depth + 1)?;
        if !entry.is_empty() {
            return Err(format!("DER entitlement `{key}` has bytes after its value"));
        }
        if map.insert(key.clone(), value).is_some() {
            return Err(format!("DER entitlements repeat `{key}`"));
        }
    }
    Ok(map)
}

fn der_value(der: &mut Der<'_>, depth: usize) -> Result<Value, String> {
    if depth > MAX_DEPTH {
        return Err("entitlements nest too deeply".into());
    }
    let (tag, contents) = der.next()?;
    Ok(match tag {
        0x01 => match contents {
            [0x00] => Value::Bool(false),
            [0xff] => Value::Bool(true),
            _ => return Err("DER entitlement boolean is malformed".into()),
        },
        0x02 => Value::from(integer(contents)?),
        0x0c => Value::String(
            std::str::from_utf8(contents)
                .map_err(|_| "DER entitlement string is not UTF-8")?
                .to_owned(),
        ),
        0x30 => {
            let mut items = Der::new(contents);
            let mut array = Vec::new();
            while !items.is_empty() {
                array.push(der_value(&mut items, depth + 1)?);
            }
            Value::Array(array)
        }
        0xb0 => Value::Object(dictionary(contents, depth)?),
        other => {
            return Err(format!(
                "DER entitlement value has unsupported tag {other:#04x}"
            ));
        }
    })
}

fn integer(contents: &[u8]) -> Result<i64, String> {
    if contents.is_empty() || contents.len() > 8 {
        return Err("DER entitlement integer is out of range".into());
    }
    if contents.len() > 1
        && ((contents[0] == 0x00 && contents[1] & 0x80 == 0)
            || (contents[0] == 0xff && contents[1] & 0x80 != 0))
    {
        return Err("DER entitlement integer is not minimally encoded".into());
    }
    let mut value: i64 = if contents[0] & 0x80 != 0 { -1 } else { 0 };
    for byte in contents {
        value = (value << 8) | i64::from(*byte);
    }
    Ok(value)
}

/// A cursor over DER: definite lengths, single-byte tags.
struct Der<'a> {
    bytes: &'a [u8],
}

impl<'a> Der<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes }
    }

    fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    fn next(&mut self) -> Result<(u8, &'a [u8]), String> {
        let (&tag, rest) = self
            .bytes
            .split_first()
            .ok_or("DER entitlements end early")?;
        let (&first, rest) = rest.split_first().ok_or("DER entitlements end early")?;
        let (length, rest) = if first < 0x80 {
            (usize::from(first), rest)
        } else {
            let count = usize::from(first & 0x7f);
            if count == 0 || count > 4 || rest.len() < count {
                return Err("DER entitlement length is malformed".into());
            }
            let length = rest[..count]
                .iter()
                .fold(0usize, |n, byte| (n << 8) | usize::from(*byte));
            if length < 0x80 || rest[0] == 0 {
                return Err("DER entitlement length is not minimally encoded".into());
            }
            (length, &rest[count..])
        };
        if rest.len() < length {
            return Err("DER entitlement value exceeds its container".into());
        }
        let (contents, rest) = rest.split_at(length);
        self.bytes = rest;
        Ok((tag, contents))
    }

    fn expect(&mut self, tag: u8) -> Result<&'a [u8], String> {
        match self.next()? {
            (found, contents) if found == tag => Ok(contents),
            (found, _) => Err(format!(
                "DER entitlements hold tag {found:#04x} where {tag:#04x} belongs"
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tlv(tag: u8, contents: &[u8]) -> Vec<u8> {
        let mut out = vec![tag];
        if contents.len() < 0x80 {
            out.push(contents.len() as u8);
        } else {
            out.push(0x82);
            out.extend((contents.len() as u16).to_be_bytes());
        }
        out.extend(contents);
        out
    }

    fn entry(key: &str, value: Vec<u8>) -> Vec<u8> {
        let mut contents = tlv(0x0c, key.as_bytes());
        contents.extend(value);
        tlv(0x30, &contents)
    }

    fn envelope(entries: &[Vec<u8>]) -> Vec<u8> {
        let mut body = tlv(0x02, &[1]);
        body.extend(tlv(0xb0, &entries.concat()));
        tlv(0x70, &body)
    }

    #[test]
    fn both_forms_read_to_the_same_value() {
        let xml = br#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>com.apple.security.cs.allow-jit</key><true/>
<key>groups</key><array><string>a</string><string>b</string></array>
<key>level</key><integer>-2</integer>
<key>nested</key><dict><key>off</key><false/></dict>
</dict></plist>"#;
        let der = envelope(&[
            entry("com.apple.security.cs.allow-jit", tlv(0x01, &[0xff])),
            entry(
                "groups",
                tlv(0x30, &[tlv(0x0c, b"a"), tlv(0x0c, b"b")].concat()),
            ),
            entry("level", tlv(0x02, &[0xfe])),
            entry("nested", tlv(0xb0, &entry("off", tlv(0x01, &[0x00])))),
        ]);
        let expected = json!({
            "com.apple.security.cs.allow-jit": true,
            "groups": ["a", "b"],
            "level": -2,
            "nested": {"off": false},
        });
        assert_eq!(Value::Object(from_xml(xml).unwrap()), expected);
        assert_eq!(Value::Object(from_der(&der).unwrap()), expected);
    }

    #[test]
    fn the_der_codesign_writes_for_one_boolean_reads() {
        // The fixture app's slot 7 payload, as `codesign` wrote it.
        let der = [
            0x70, 0x2b, 0x02, 0x01, 0x01, 0xb0, 0x26, 0x30, 0x24, 0x0c, 0x1f, b'c', b'o', b'm',
            b'.', b'a', b'p', b'p', b'l', b'e', b'.', b's', b'e', b'c', b'u', b'r', b'i', b't',
            b'y', b'.', b'c', b's', b'.', b'a', b'l', b'l', b'o', b'w', b'-', b'j', b'i', b't',
            0x01, 0x01, 0xff,
        ];
        assert_eq!(
            Value::Object(from_der(&der).unwrap()),
            json!({"com.apple.security.cs.allow-jit": true})
        );
    }

    #[test]
    fn malformed_der_is_refused() {
        let good = envelope(&[entry("k", tlv(0x01, &[0xff]))]);
        let mut trailing = good.clone();
        trailing.push(0);
        assert!(from_der(&trailing).is_err());
        let mut short = good.clone();
        short.pop();
        assert!(from_der(&short).is_err());
        let repeated = envelope(&[entry("k", tlv(0x01, &[0xff])), entry("k", tlv(0x01, &[0]))]);
        assert!(from_der(&repeated).is_err());
        let unknown = envelope(&[entry("k", tlv(0x04, b"octets"))]);
        assert!(from_der(&unknown).is_err());
        let bad_bool = envelope(&[entry("k", tlv(0x01, &[0x01]))]);
        assert!(from_der(&bad_bool).is_err());
        let mut version_two = tlv(0x02, &[2]);
        version_two.extend(tlv(0xb0, &[]));
        assert!(from_der(&tlv(0x70, &version_two)).is_err());
    }

    #[test]
    fn xml_values_without_a_der_form_are_refused() {
        let xml = br#"<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict><key>k</key><real>1.5</real></dict></plist>"#;
        assert!(from_xml(xml).is_err());
        let not_a_dict = br#"<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><array/></plist>"#;
        assert!(from_xml(not_a_dict).is_err());
    }
}
