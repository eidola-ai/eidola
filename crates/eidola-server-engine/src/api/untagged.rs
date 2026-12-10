//! The request members whose JSON may take more than one shape (`content`, `stop`), read
//! by hand.
//!
//! A derived `#[serde(untagged)]` (or internally tagged) enum first copies its whole
//! value into serde's private buffer, every string with it, and then copies each string
//! again into the variant it matches. For a long text that is two copies beside
//! `serde_json`'s own decode buffer, where a preparation slot's read budget
//! (`eidola_common::engine_deployment::read_slot_bytes`) counts one. These deserializers
//! read the value once, straight from the deserializer, and behave as the derived enums
//! do:
//!
//! - they accept exactly the values the derived enums accept, the less obvious ones
//!   included: a content part's `type` may be the variant's index (`0` or `1`), and a
//!   part or an image URL may be an array of its members in order;
//! - a value that matches no variant is still read whole, and only then refused, with the
//!   derived enum's message from its own `deserialize`, so `serde_json` reports it at the
//!   same position;
//! - every value is read through `deserialize_any`, as the buffering reads it, so a
//!   malformed string (a lone surrogate) is refused where it would be.
//!
//! `tests` holds each to its derived enum over a corpus of shapes.

use std::fmt;
use std::marker::PhantomData;

use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};

use super::{ContentPart, ImageUrl, MessageContent, StopSequence};

/// A type read from a few JSON shapes. Each method reads one shape and gives `None` for a
/// value that matches none of the type's variants; a shape a type does not override
/// matches nothing, and is still read whole.
trait Shape<'de>: Sized {
    fn str(_: &str) -> Option<Self> {
        None
    }
    fn u64(_: u64) -> Option<Self> {
        None
    }
    fn null() -> Option<Self> {
        None
    }
    fn seq<A: SeqAccess<'de>>(seq: A) -> Result<Option<Self>, A::Error> {
        skip_seq(seq).map(|()| None)
    }
    fn map<A: MapAccess<'de>>(map: A) -> Result<Option<Self>, A::Error> {
        skip_map(map).map(|()| None)
    }
}

/// `T`, or `None` where the value matched none of its shapes; read whole either way.
struct Matched<T>(Option<T>);

impl<'de, T: Shape<'de>> Deserialize<'de> for Matched<T> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        d.deserialize_any(MatchedVisitor(PhantomData)).map(Matched)
    }
}

struct MatchedVisitor<T>(PhantomData<T>);

impl<'de, T: Shape<'de>> Visitor<'de> for MatchedVisitor<T> {
    type Value = Option<T>;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("any JSON value")
    }
    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
        Ok(T::u64(v))
    }
    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
        Ok(T::str(v))
    }
    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(T::null())
    }
    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
        T::seq(seq)
    }
    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
        T::map(map)
    }
}

/// Matches nothing: what reads a value only to get past it.
enum Skip {}

impl Shape<'_> for Skip {}

fn skip_seq<'de, A: SeqAccess<'de>>(mut seq: A) -> Result<(), A::Error> {
    while seq.next_element::<Matched<Skip>>()?.is_some() {}
    Ok(())
}

fn skip_map<'de, A: MapAccess<'de>>(mut map: A) -> Result<(), A::Error> {
    while map.next_entry::<Matched<Skip>, Matched<Skip>>()?.is_some() {}
    Ok(())
}

impl Shape<'_> for String {
    fn str(v: &str) -> Option<Self> {
        Some(v.to_owned())
    }
}

/// A member that may be `null` (`Option<String>` with `#[serde(default)]`).
impl Shape<'_> for Option<String> {
    fn str(v: &str) -> Option<Self> {
        Some(Some(v.to_owned()))
    }
    fn null() -> Option<Self> {
        Some(None)
    }
}

impl<'de> Shape<'de> for MessageContent {
    fn str(v: &str) -> Option<Self> {
        Some(MessageContent::Text(v.to_owned()))
    }
    fn seq<A: SeqAccess<'de>>(seq: A) -> Result<Option<Self>, A::Error> {
        Ok(all(seq)?.map(MessageContent::Parts))
    }
}

impl<'de> Deserialize<'de> for MessageContent {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Matched::deserialize(d)?.0.ok_or_else(|| {
            de::Error::custom("data did not match any variant of untagged enum MessageContent")
        })
    }
}

impl<'de> Shape<'de> for StopSequence {
    fn str(v: &str) -> Option<Self> {
        Some(StopSequence::Single(v.to_owned()))
    }
    fn seq<A: SeqAccess<'de>>(seq: A) -> Result<Option<Self>, A::Error> {
        Ok(all(seq)?.map(StopSequence::Multiple))
    }
}

impl<'de> Deserialize<'de> for StopSequence {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Matched::deserialize(d)?.0.ok_or_else(|| {
            de::Error::custom("data did not match any variant of untagged enum StopSequence")
        })
    }
}

/// Every element of `seq` as a `T`, or `None` if any is not one.
fn all<'de, T: Shape<'de>, A: SeqAccess<'de>>(mut seq: A) -> Result<Option<Vec<T>>, A::Error> {
    let mut items = Some(Vec::new());
    while let Some(Matched(item)) = seq.next_element::<Matched<T>>()? {
        items = items.zip(item).map(|(mut items, item)| {
            items.push(item);
            items
        });
    }
    Ok(items)
}

/// A content part's `type`: the variant's name or its index.
#[derive(Clone, Copy, PartialEq, Eq)]
enum PartKind {
    Text,
    ImageUrl,
}

impl Shape<'_> for PartKind {
    fn str(v: &str) -> Option<Self> {
        match v {
            "text" => Some(PartKind::Text),
            "image_url" => Some(PartKind::ImageUrl),
            _ => None,
        }
    }
    fn u64(v: u64) -> Option<Self> {
        match v {
            0 => Some(PartKind::Text),
            1 => Some(PartKind::ImageUrl),
            _ => None,
        }
    }
}

/// A content part's member name: its tag, its variants' fields, or another.
enum PartKey {
    Type,
    Text,
    ImageUrl,
    Other,
}

impl Shape<'_> for PartKey {
    fn str(v: &str) -> Option<Self> {
        Some(match v {
            "type" => PartKey::Type,
            "text" => PartKey::Text,
            "image_url" => PartKey::ImageUrl,
            _ => PartKey::Other,
        })
    }
}

/// An image URL's member name.
enum ImageUrlKey {
    Url,
    Detail,
    Other,
}

impl Shape<'_> for ImageUrlKey {
    fn str(v: &str) -> Option<Self> {
        Some(match v {
            "url" => ImageUrlKey::Url,
            "detail" => ImageUrlKey::Detail,
            _ => ImageUrlKey::Other,
        })
    }
}

/// A member's value into `slot`: `Some(None)` where it is not a `T`, or where the member
/// was already given (a repeated member matches no variant; its value is read only to get
/// past it).
fn once<'de, T: Shape<'de>, A: MapAccess<'de>>(
    map: &mut A,
    slot: &mut Option<Option<T>>,
) -> Result<(), A::Error> {
    if slot.is_some() {
        map.next_value::<Matched<Skip>>()?;
        *slot = Some(None);
    } else {
        *slot = Some(map.next_value::<Matched<T>>()?.0);
    }
    Ok(())
}

impl<'de> Shape<'de> for ContentPart {
    /// The members in any order: `type` once, and exactly the fields of the variant it
    /// names, each once, and nothing else.
    fn map<A: MapAccess<'de>>(mut map: A) -> Result<Option<Self>, A::Error> {
        let mut kind: Option<Option<PartKind>> = None;
        let mut text: Option<Option<String>> = None;
        let mut image_url: Option<Option<ImageUrl>> = None;
        let mut matches = true;
        while let Some(Matched(key)) = map.next_key::<Matched<PartKey>>()? {
            match key {
                Some(PartKey::Type) => once(&mut map, &mut kind)?,
                Some(PartKey::Text) => once(&mut map, &mut text)?,
                Some(PartKey::ImageUrl) => once(&mut map, &mut image_url)?,
                Some(PartKey::Other) | None => {
                    map.next_value::<Matched<Skip>>()?;
                    matches = false;
                }
            }
        }
        Ok(match (kind, text, image_url) {
            _ if !matches => None,
            (Some(Some(PartKind::Text)), Some(Some(text)), None) => {
                Some(ContentPart::Text { text })
            }
            (Some(Some(PartKind::ImageUrl)), None, Some(Some(image_url))) => {
                Some(ContentPart::ImageUrl { image_url })
            }
            _ => None,
        })
    }

    /// The tag, then the variant's one field.
    fn seq<A: SeqAccess<'de>>(mut seq: A) -> Result<Option<Self>, A::Error> {
        let part = match seq.next_element::<Matched<PartKind>>()? {
            None | Some(Matched(None)) => None,
            Some(Matched(Some(PartKind::Text))) => seq
                .next_element::<Matched<String>>()?
                .and_then(|m| m.0)
                .map(|text| ContentPart::Text { text }),
            Some(Matched(Some(PartKind::ImageUrl))) => seq
                .next_element::<Matched<ImageUrl>>()?
                .and_then(|m| m.0)
                .map(|image_url| ContentPart::ImageUrl { image_url }),
        };
        Ok(rest_empty(seq)?.then_some(part).flatten())
    }
}

impl<'de> Shape<'de> for ImageUrl {
    /// The members in any order: `url` once, `detail` at most once, and nothing else.
    fn map<A: MapAccess<'de>>(mut map: A) -> Result<Option<Self>, A::Error> {
        let mut url: Option<Option<String>> = None;
        let mut detail: Option<Option<Option<String>>> = None;
        let mut matches = true;
        while let Some(Matched(key)) = map.next_key::<Matched<ImageUrlKey>>()? {
            match key {
                Some(ImageUrlKey::Url) => once(&mut map, &mut url)?,
                Some(ImageUrlKey::Detail) => once(&mut map, &mut detail)?,
                Some(ImageUrlKey::Other) | None => {
                    map.next_value::<Matched<Skip>>()?;
                    matches = false;
                }
            }
        }
        Ok(match (url, detail) {
            _ if !matches => None,
            (Some(Some(url)), None) => Some(ImageUrl { url, detail: None }),
            (Some(Some(url)), Some(Some(detail))) => Some(ImageUrl { url, detail }),
            _ => None,
        })
    }

    /// `url`, then `detail` if it is given.
    fn seq<A: SeqAccess<'de>>(mut seq: A) -> Result<Option<Self>, A::Error> {
        let Some(Matched(url)) = seq.next_element::<Matched<String>>()? else {
            return Ok(None);
        };
        let detail = match seq.next_element::<Matched<Option<String>>>()? {
            None => Some(None),
            Some(Matched(detail)) => detail,
        };
        let image_url = url
            .zip(detail)
            .map(|(url, detail)| ImageUrl { url, detail });
        Ok(rest_empty(seq)?.then_some(image_url).flatten())
    }
}

/// Whether `seq` has no elements left; any it has are read to get past them.
fn rest_empty<'de, A: SeqAccess<'de>>(mut seq: A) -> Result<bool, A::Error> {
    let mut empty = true;
    while seq.next_element::<Matched<Skip>>()?.is_some() {
        empty = false;
    }
    Ok(empty)
}

#[cfg(test)]
mod tests {
    use serde::Deserialize;

    use super::*;

    /// The derived enums these deserializers stand in for.
    mod derived {
        use serde::Deserialize;

        #[derive(Debug, Deserialize)]
        #[serde(untagged)]
        pub enum MessageContent {
            Text(String),
            Parts(Vec<ContentPart>),
        }

        #[derive(Debug, Deserialize)]
        #[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
        pub enum ContentPart {
            Text { text: String },
            ImageUrl { image_url: ImageUrl },
        }

        #[derive(Debug, Deserialize)]
        #[serde(deny_unknown_fields)]
        pub struct ImageUrl {
            pub url: String,
            #[serde(default)]
            pub detail: Option<String>,
        }

        #[derive(Debug, Deserialize)]
        #[serde(untagged)]
        pub enum StopSequence {
            Single(String),
            Multiple(Vec<String>),
        }

        #[derive(Debug, Deserialize)]
        #[serde(deny_unknown_fields)]
        pub struct Member {
            #[serde(default)]
            pub content: Option<MessageContent>,
            #[serde(default)]
            pub stop: Option<StopSequence>,
            #[serde(default)]
            pub after: Option<u32>,
        }
    }

    /// The members read by hand, beside another, in the same place as the derived ones.
    #[derive(Debug, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Member {
        #[serde(default)]
        content: Option<MessageContent>,
        #[serde(default)]
        stop: Option<StopSequence>,
        #[serde(default)]
        after: Option<u32>,
    }

    fn content(c: &MessageContent) -> String {
        match c {
            MessageContent::Text(t) => format!("text {t:?}"),
            MessageContent::Parts(parts) => format!(
                "parts [{}]",
                parts
                    .iter()
                    .map(|p| match p {
                        ContentPart::Text { text } => format!("text {text:?}"),
                        ContentPart::ImageUrl { image_url } =>
                            format!("image {:?} {:?}", image_url.url, image_url.detail),
                    })
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        }
    }

    fn derived_content(c: &derived::MessageContent) -> String {
        match c {
            derived::MessageContent::Text(t) => format!("text {t:?}"),
            derived::MessageContent::Parts(parts) => format!(
                "parts [{}]",
                parts
                    .iter()
                    .map(|p| match p {
                        derived::ContentPart::Text { text } => format!("text {text:?}"),
                        derived::ContentPart::ImageUrl { image_url } =>
                            format!("image {:?} {:?}", image_url.url, image_url.detail),
                    })
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        }
    }

    fn stop(s: &StopSequence) -> String {
        match s {
            StopSequence::Single(s) => format!("single {s:?}"),
            StopSequence::Multiple(v) => format!("multiple {v:?}"),
        }
    }

    fn derived_stop(s: &derived::StopSequence) -> String {
        match s {
            derived::StopSequence::Single(s) => format!("single {s:?}"),
            derived::StopSequence::Multiple(v) => format!("multiple {v:?}"),
        }
    }

    /// What reading `body` gives: what was read, or the error's message (its position
    /// included).
    fn by_hand(body: &str) -> Result<String, String> {
        serde_json::from_str::<Member>(body)
            .map(|m| {
                format!(
                    "{:?} {:?} {:?}",
                    m.content.as_ref().map(content),
                    m.stop.as_ref().map(stop),
                    m.after
                )
            })
            .map_err(|e| e.to_string())
    }

    fn by_derive(body: &str) -> Result<String, String> {
        serde_json::from_str::<derived::Member>(body)
            .map(|m| {
                format!(
                    "{:?} {:?} {:?}",
                    m.content.as_ref().map(derived_content),
                    m.stop.as_ref().map(derived_stop),
                    m.after
                )
            })
            .map_err(|e| e.to_string())
    }

    const PARTS: &[&str] = &[
        r#"{"type":"text","text":"a"}"#,
        r#"{"text":"a","type":"text"}"#,
        r#"{"type":0,"text":"a"}"#,
        r#"{"type":1,"image_url":{"url":"u"}}"#,
        r#"{"type":2,"text":"a"}"#,
        r#"{"type":-0,"text":"a"}"#,
        r#"{"type":0.0,"text":"a"}"#,
        r#"{"type":"Text","text":"a"}"#,
        r#"{"type":"text","text":"a"}"#,
        r#"{"type":"text"}"#,
        r#"{"text":"a"}"#,
        r#"{}"#,
        r#"{"type":"text","text":1}"#,
        r#"{"type":"text","text":null}"#,
        r#"{"type":"text","text":["a"]}"#,
        r#"{"type":"text","text":"a","text":"b"}"#,
        r#"{"type":"text","type":"text","text":"a"}"#,
        r#"{"type":"text","text":"a","extra":1}"#,
        r#"{"type":"text","text":"a","image_url":{"url":"u"}}"#,
        r#"{"type":"text","image_url":{"url":"u"}}"#,
        r#"{"type":"image_url","image_url":{"url":"u"}}"#,
        r#"{"type":"image_url","image_url":{"url":"u","detail":"low"}}"#,
        r#"{"type":"image_url","image_url":{"url":"u","detail":null}}"#,
        r#"{"type":"image_url","image_url":{"detail":"low","url":"u"}}"#,
        r#"{"type":"image_url","image_url":{"url":"u","detail":1}}"#,
        r#"{"type":"image_url","image_url":{"url":"u","url":"v"}}"#,
        r#"{"type":"image_url","image_url":{"url":"u","detail":null,"detail":"x"}}"#,
        r#"{"type":"image_url","image_url":{"url":"u","other":1}}"#,
        r#"{"type":"image_url","image_url":{"detail":"low"}}"#,
        r#"{"type":"image_url","image_url":{}}"#,
        r#"{"type":"image_url","image_url":"u"}"#,
        r#"{"type":"image_url","image_url":["u"]}"#,
        r#"{"type":"image_url","image_url":["u",null]}"#,
        r#"{"type":"image_url","image_url":["u","low"]}"#,
        r#"{"type":"image_url","image_url":["u","low",1]}"#,
        r#"{"type":"image_url","image_url":[]}"#,
        r#"{"type":"image_url","image_url":[1]}"#,
        r#"{"type":"image_url","text":"a"}"#,
        r#"{"type":"image_url","image_url":{"url":"u"},"image_url":{"url":"u"}}"#,
        r#"["text","a"]"#,
        r#"[0,"a"]"#,
        r#"["text"]"#,
        r#"["text","a","b"]"#,
        r#"["text",1]"#,
        r#"["image_url",{"url":"u"}]"#,
        r#"["image_url",["u"]]"#,
        r#"[1,["u","low"]]"#,
        r#"["image_url"]"#,
        r#"["other","a"]"#,
        r#"[]"#,
        r#"[[]]"#,
        r#""text""#,
        r#"0"#,
        r#"null"#,
        r#"true"#,
    ];

    /// The other shapes a member may take, and strings a decoder refuses.
    const VALUES: &[&str] = &[
        r#""hello""#,
        r#""""#,
        r#""a\nb""#,
        r#""😀""#,
        r#""\ud83d""#,
        r#""\ude00x""#,
        r#""x\ud83dx""#,
        r#"[]"#,
        r#"["a","b"]"#,
        r#"["a",1]"#,
        r#"[["a"]]"#,
        r#"["a","\ud83d"]"#,
        r#"[{"a":"\ud83d"}]"#,
        r#"[{"\ud83d":1}]"#,
        r#"{}"#,
        r#"{"a":"b"}"#,
        r#"{"a":"\ud83d"}"#,
        r#"null"#,
        r#"true"#,
        r#"0"#,
        r#"-1"#,
        r#"1.5"#,
        r#"18446744073709551616"#,
        r#"[[[[[[]]]]]]"#,
    ];

    #[test]
    fn the_hand_reading_matches_the_derived_enums() {
        let mut values: Vec<String> = VALUES.iter().map(|v| v.to_string()).collect();
        for part in PARTS {
            values.push(format!("[{part}]"));
            values.push(format!(r#"[{{"type":"text","text":"a"}}, {part}]"#));
            values.push(format!(r#"[{part}, {{"type":"bad"}}, "\ud83d"]"#));
        }
        let mut accepted = 0;
        let mut refused = 0;
        for value in &values {
            for member in ["content", "stop"] {
                for body in [
                    format!(r#"{{"{member}":{value}}}"#),
                    format!(r#"{{ "{member}" : {value} , "after": 1 }}"#),
                    format!(r#"{{"{member}":{value},"after":"x"}}"#),
                ] {
                    let derived = by_derive(&body);
                    assert_eq!(by_hand(&body), derived, "{body}");
                    match derived {
                        Ok(_) => accepted += 1,
                        Err(_) => refused += 1,
                    }
                }
            }
        }
        // Both kinds are exercised, the less obvious accepted shapes among them.
        assert!(accepted > 50 && refused > 500, "{accepted} / {refused}");
        for odd in [
            r#"{"type":0,"text":"a"}"#,
            r#"["text","a"]"#,
            r#"[1,["u"]]"#,
        ] {
            let body = format!(r#"{{"content":[{odd}]}}"#);
            assert!(by_derive(&body).is_ok(), "{body}");
        }
    }
}
