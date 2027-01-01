//! Merging adjacent events of a streamed answer that wait for the same frame.
//!
//! The client's stream goes out at a fixed rate ([`crate::padding`]), and
//! every event repeats its type and its item's index around a token or two
//! of text. When events arrive faster than frames take them, two that wait
//! together and give out more of the same item are written as one event
//! carrying both texts, joined. Frames keep their size and schedule; more of
//! the answer fits in them.
//!
//! A client reassembles exactly the same answer: it appends each
//! `item.delta`'s text to the item it names, and a merged event appends the
//! same text in the same order. Nothing else is merged, and nothing is merged
//! across an event of another kind or another item, so every event keeps its
//! place.

use std::io;

use eidola_common::items::events::Event;

/// The text `next` appends to `tail`, if it only gives out more of the same
/// item.
pub fn extension<'a>(tail: &Event, next: &'a Event) -> Option<&'a str> {
    match (tail, next) {
        (
            Event::ItemDelta {
                index: of,
                output_tokens: None,
                ..
            },
            Event::ItemDelta {
                index,
                delta,
                output_tokens: None,
            },
        ) if of == index => Some(delta),
        _ => None,
    }
}

/// The bytes `text` takes inside a JSON string: escaping is per character, so
/// a string's length is the sum of its parts'.
pub fn text_len(text: &str) -> usize {
    encoded_len(text) - 2
}

/// The length of `value`'s compact JSON serialization, written nowhere.
pub fn encoded_len<T: serde::Serialize + ?Sized>(value: &T) -> usize {
    struct Count(usize);
    impl io::Write for Count {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0 += buf.len();
            Ok(buf.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let mut count = Count(0);
    serde_json::to_writer(&mut count, value).expect("a chunk serializes");
    count.0
}

#[cfg(test)]
pub(crate) mod tests;
