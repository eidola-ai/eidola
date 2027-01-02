//! How an answer's text was split into tokens: each token's length in bytes.
//!
//! A tokenizer encodes a text one way, and a model may have sampled the same
//! text split another way. Sent back beside the text, the lengths say which
//! tokens it was: no two ordinary tokens of a tokenizer a node serves have the
//! same bytes, so the text and the lengths determine the ids. They cannot name
//! a control token: where one stands is the model's format's to say, and the
//! lengths of an [`Item::Unfinished`](super::Item::Unfinished), whose text
//! spells its control tokens, count each as one token as long as its name.
//! Their number is read without a tokenizer, which is what
//! a request is priced by.
//!
//! The lengths are written in base64url digits, in order. A digit from 0 to 62
//! ends a token; 63 (`_`) adds 63 to the token's length and goes on to the next
//! digit. `"CDB"` is three tokens, of 2, 3 and 1 bytes. No token is empty or
//! longer than [`MAX_TOKEN_BYTES`], and every sequence has exactly one spelling.
//!
//! **Lengths are a hint about a text and never change it.** They cover the text
//! with whatever the model's format writes around it between two control
//! tokens. Where they do not add up to that, or a piece they cut is no token, a
//! node encodes the text as if it had been sent without them. That is no
//! refusal: only the node can tell, after the request was paid for. The
//! request is still priced by their number where that is the larger
//! ([`Item::priced_tokens`](super::Item::priced_tokens)).

use std::fmt;

use serde::de::{self, Deserializer};
use serde::{Deserialize, Serialize};

const DIGITS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

/// The digit that adds 63 and does not end a token.
const MORE: u8 = b'_';

/// The longest a token can be. No tokenizer a node serves has an ordinary token
/// over it, and it bounds what a request can write for a token it is priced one
/// for.
pub const MAX_TOKEN_BYTES: usize = 255;

/// The refusal of a `tokens` that is not one: fixed, quoting nothing.
pub const TOKEN_LENGTHS_SHAPE: &str = "tokens must be token lengths from 1 to 255 as base64url \
                                       digits, `_` adding 63 to the next";

/// The byte lengths of one or more tokens, in order, held as they are written.
#[derive(Clone, PartialEq, Eq, Serialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(
    feature = "openapi",
    schema(value_type = String, min_length = 1, pattern = "^([B-Za-z0-9-]|_{1,3}[A-Za-z0-9-]|_{4}[A-D])+$")
)]
#[serde(transparent)]
pub struct TokenLengths(String);

impl TokenLengths {
    /// `lengths` written out; `None` where there is none, or one is not from 1
    /// to [`MAX_TOKEN_BYTES`].
    pub fn from_lengths(lengths: impl IntoIterator<Item = usize>) -> Option<Self> {
        let mut text = String::new();
        for length in lengths {
            if !(1..=MAX_TOKEN_BYTES).contains(&length) {
                return None;
            }
            text.extend(std::iter::repeat_n(char::from(MORE), length / 63));
            text.push(char::from(DIGITS[length % 63]));
        }
        (!text.is_empty()).then_some(Self(text))
    }

    /// The lengths `text` writes, if it writes any.
    pub fn parse(text: String) -> Option<Self> {
        // Of the token being read.
        let mut length = 0;
        for digit in text.bytes() {
            length += DIGITS.iter().position(|d| *d == digit)?;
            if !(1..=MAX_TOKEN_BYTES).contains(&length) {
                return None;
            }
            if digit != MORE {
                length = 0;
            }
        }
        (!text.is_empty() && length == 0).then_some(Self(text))
    }

    /// As it is written.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// How many tokens there are.
    pub fn count(&self) -> u64 {
        self.0.bytes().filter(|digit| *digit != MORE).count() as u64
    }

    /// Each token's length in bytes.
    pub fn iter(&self) -> impl Iterator<Item = usize> {
        let mut long = 0;
        self.0.bytes().filter_map(move |digit| {
            if digit == MORE {
                long += 63;
                return None;
            }
            let value = DIGITS.iter().position(|d| *d == digit)?;
            Some(std::mem::take(&mut long) + value)
        })
    }
}

/// The lengths say how an answer was split, so they print as their number.
impl fmt::Debug for TokenLengths {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "TokenLengths(<{}>)", self.count())
    }
}

impl<'de> Deserialize<'de> for TokenLengths {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Self::parse(String::deserialize(d)?).ok_or_else(|| de::Error::custom(TOKEN_LENGTHS_SHAPE))
    }
}
