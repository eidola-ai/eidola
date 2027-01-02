//! An answer as the ids it was sampled in: [`crate::replay`]'s check for the format that
//! is rendered from items.

use std::ops::Range;

use eidola_common::items::{Content, Item, Role, TokenLengths};

use super::encoding::{self, EncodeOptions};
use super::{ASSISTANT, EOM, EOT, START};
use crate::error::ChatError;
use crate::replay::{Codec, Piece};
use crate::tokenizer::Tokenizer;

/// The ids of an answer's messages, with those its prompt begins the first of them with.
#[derive(Clone, Debug)]
pub struct Answered {
    ids: Vec<u32>,
    /// Nothing of the same answer is before them.
    first: bool,
}

/// A piece of a rendered answer as it was sampled.
struct Sampled {
    range: Range<usize>,
    /// Its tokens' lengths.
    lengths: Vec<usize>,
    /// It is encoded in other ids without them.
    differs: bool,
}

impl Answered {
    /// For the answer to `prompt`: from the message it leaves open on, or from its end.
    pub fn to(tokenizer: &Tokenizer, prompt: &[u32]) -> Answered {
        let id = |name: &str| tokenizer.token_to_id(name);
        let (start, eom, eot) = (id(START), id(EOM), id(EOT));
        let at = prompt
            .iter()
            .rposition(|id| [start, eom, eot].contains(&Some(*id)))
            .map_or(0, |at| at + usize::from(Some(prompt[at]) != start));
        Answered {
            ids: prompt[at..].to_vec(),
            first: prompt[..at].last().copied() != eom,
        }
    }

    /// The next ids sampled, the end of the turn included.
    pub fn sampled(&mut self, ids: &[u32]) {
        self.ids.extend_from_slice(ids);
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// The token lengths to send back with each of `items`, the answer as it was given out
    /// and is sent back (its last item `incomplete` where it is to be continued), so that
    /// a prompt repeats these ids; none for an item that is encoded so without any. `None`
    /// where no lengths do, or once `cancelled`.
    pub fn lengths(
        &self,
        tokenizer: &Tokenizer,
        items: &[Item],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Option<Vec<Option<TokenLengths>>>, ChatError> {
        // A conversation in which the answer stands as it does in its own.
        let mut all = vec![Item::Message {
            role: Role::User,
            content: Content::Text("q".into()),
            phase: None,
            status: None,
            tokens: None,
        }];
        if !self.first {
            all.push(Item::Reasoning {
                content: "r".into(),
                status: None,
                tokens: None,
            });
        }
        let before = all.len();
        all.extend_from_slice(items);
        let options = EncodeOptions {
            add_generation_prompt: false,
            ..EncodeOptions::default()
        };
        let rendered = encoding::encode(&all, None, &options)?;
        drop(all);
        let places = &rendered.items[before..];
        let Some(&(from, _)) = places.first() else {
            return Ok(None);
        };
        let text = rendered.prompt.text();

        let mut found: Vec<Sampled> = Vec::new();
        let (mut at, mut end) = (0, 0);
        for piece in tokenizer.pieces(&rendered.prompt)?.0 {
            let start = end;
            end = match &piece {
                Piece::Added(id) => start + tokenizer.token_bytes(*id).map_or(0, <[u8]>::len),
                Piece::Run(range) => range.end,
            };
            // A message starts with a control token, so no piece is on both sides.
            if start < from {
                continue;
            }
            if at == self.ids.len() {
                break;
            }
            if cancelled() {
                return Ok(None);
            }
            let (lengths, differs) = match piece {
                Piece::Added(id) => {
                    if self.ids[at] != id {
                        return Ok(None);
                    }
                    at += 1;
                    (vec![end - start], false)
                }
                Piece::Run(range) => {
                    let Some(lengths) = self.run(tokenizer, at, &text.as_bytes()[range.clone()])
                    else {
                        return Ok(None);
                    };
                    let ids = at..at + lengths.len();
                    at = ids.end;
                    let differs = tokenizer.encode_run(&rendered.prompt, range)? != self.ids[ids];
                    (lengths, differs)
                }
            };
            found.push(Sampled {
                range: start..end,
                lengths,
                differs,
            });
        }
        if at < self.ids.len() {
            return Ok(None);
        }

        let mut out = Vec::with_capacity(items.len());
        let mut found = found.into_iter().peekable();
        for (item, &(_, start)) in items.iter().zip(places) {
            let unfinished = matches!(item, Item::Unfinished { .. });
            // The run an unfinished text goes on in starts with the prompt's own role.
            let own = |piece: &Sampled| {
                if unfinished {
                    piece.range.end > start
                } else {
                    piece.range.start == start
                }
            };
            let mut lengths = Vec::new();
            let mut differs = false;
            // What is before the item's text is no item's: nothing carries its lengths.
            while let Some(before) = found.next_if(|piece| piece.range.end <= start) {
                if before.differs {
                    return Ok(None);
                }
            }
            while let Some(piece) = found.next_if(own) {
                differs |= piece.differs;
                let role = usize::from(piece.range.start < start);
                if role > 0 && piece.lengths[0] != ASSISTANT.len() {
                    return Ok(None);
                }
                lengths.extend_from_slice(&piece.lengths[role..]);
            }
            let given = differs.then(|| TokenLengths::from_lengths(lengths));
            if given == Some(None) {
                return Ok(None);
            }
            out.push(given.flatten());
        }
        Ok(found.all(|piece| !piece.differs).then_some(out))
    }

    /// The lengths of the ordinary tokens from `at` on, if they are `text`.
    fn run(&self, tokenizer: &Tokenizer, at: usize, text: &[u8]) -> Option<Vec<usize>> {
        let mut left = text;
        let mut lengths = Vec::new();
        for id in &self.ids[at..] {
            let (token, false) = tokenizer.token(*id)? else {
                break;
            };
            left = left.strip_prefix(token)?;
            lengths.push(token.len());
        }
        left.is_empty().then_some(lengths)
    }
}
