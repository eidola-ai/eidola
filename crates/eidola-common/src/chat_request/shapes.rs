//! The request members whose JSON may take more than one shape (`content`,
//! `stop`), read by hand, and the deserializer [`super::members`] reads a
//! derived type's member list with.
//!
//! A derived `#[serde(untagged)]` (or internally tagged) enum first copies its
//! whole value into serde's private buffer, every string with it, and then
//! copies each string again into the variant it matches. These deserializers
//! read the value once, straight from the deserializer:
//!
//! - `content` is a string, or an array of parts; `stop` a string, or an array
//!   of strings;
//! - a part is an object with a string `type` naming its variant, and exactly
//!   that variant's members ([`super::TEXT_PART_MEMBERS`],
//!   [`super::IMAGE_PART_MEMBERS`]), each once; an image URL exactly its own
//!   ([`super::IMAGE_URL_MEMBERS`]). A member no list names is refused;
//! - a value that matches no variant is still read whole, and only then
//!   refused, so `serde_json` reports it at the position the derived enum
//!   would;
//! - every value is read through `deserialize_any`, so a malformed string (a
//!   lone surrogate) is refused where it would be.

use std::fmt;
use std::marker::PhantomData;

use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};

use super::{ContentPart, ImageUrl, MessageContent, StopSequence};

/// A type read from a few JSON shapes. Each method reads one shape and gives
/// `None` for a value that matches none of the type's; a shape a type does not
/// override matches nothing, and is still read whole.
trait Shape<'de>: Sized {
    fn str(_: &str) -> Option<Self> {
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

/// `T`, or `None` where the value matched none of its shapes; read whole either
/// way.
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
    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        Ok(None)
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

/// A member that may be `null`.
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
            de::Error::custom(
                "content must be a string, or a list of parts each exactly {\"type\": \"text\", \
                 \"text\"}",
            )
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
        Matched::deserialize(d)?
            .0
            .ok_or_else(|| de::Error::custom("stop must be a string or a list of strings"))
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

/// A content part's `type`.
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
}

/// A content part's member name: its tag, its variants' members, or another.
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

/// A member's value into `slot`: `Some(None)` where it is not a `T`, or where
/// the member was already given (a repeated member matches nothing; its value
/// is read only to get past it).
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
    /// The members in any order: `type` once, and exactly the members of the
    /// variant it names, each once, and nothing else.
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
}

impl<'de> Shape<'de> for ImageUrl {
    /// The members in any order: `url` once, `detail` at most once, and
    /// nothing else.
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
}

/// The deserializer [`super::members`] hands a derived type: it records the
/// member list the derive passes to `deserialize_struct`, and fails.
pub(super) struct Introspect<'a>(pub(super) &'a mut Option<&'static [&'static str]>);

impl<'de> Deserializer<'de> for Introspect<'_> {
    type Error = de::value::Error;

    fn deserialize_any<V: Visitor<'de>>(self, _: V) -> Result<V::Value, Self::Error> {
        Err(de::Error::custom("not a derived struct"))
    }

    fn deserialize_struct<V: Visitor<'de>>(
        self,
        _: &'static str,
        fields: &'static [&'static str],
        _: V,
    ) -> Result<V::Value, Self::Error> {
        *self.0 = Some(fields);
        Err(de::Error::custom("introspected"))
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
        bytes byte_buf option unit unit_struct newtype_struct seq tuple
        tuple_struct map enum identifier ignored_any
    }
}
