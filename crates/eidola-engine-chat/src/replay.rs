//! An earlier answer as the tokens it was generated in.
//!
//! A tokenizer encodes a text one way, and a model may have sampled it split another
//! way. A prompt that holds an answer given before can encode it as it was sampled,
//! from the lengths of its tokens ([`TurnLengths`]), so that it repeats the sampled ids
//! and a prefix cache still holds them. [`sampled_lengths`] is the other half: whether
//! an answer, rendered back, is exactly the ids sampled, and with which lengths.
//!
//! # Runs
//!
//! Every format's added tokens (`<think>`, `<|im_end|>`, `｜DSML｜`, …) split a prompt
//! before anything is encoded, so the ordinary text between two of them, a **run**, is
//! encoded on its own. One run holds one text of an assistant message, with whatever
//! the format writes around it there (Qwen's newlines around the reasoning, the whole
//! markup of a call), and its lengths cover the whole run: a sampled token may span
//! both. Which text a run holds follows from the added token before it ([`Mark`]).
//! DeepSeek writes a call in many runs, and its calls have no lengths.
//!
//! # Raw text
//!
//! A prompt that ends in the raw text of an unfinished item has one list of lengths for
//! all of it, its added tokens included, each as long as its name. Where no added token
//! comes between it and the message's text, its first run is the end of that text's, and
//! that text's lengths cover the run: its own begin with its first added token.
//!
//! # Lengths never change a text
//!
//! They are used only where they add up to the run and every piece is an ordinary
//! token's bytes; anything else is encoded as if none had been given. So a prompt's
//! bytes and its added tokens are the same with any lengths as without.

use std::ops::Range;

use crate::error::ChatError;

/// One text of an assistant message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slot {
    Reasoning,
    Content,
    /// The call at this index.
    Call(usize),
    /// The raw text the prompt ends in.
    Unfinished,
}

/// The token lengths of one run, in bytes. No token is longer than a byte can say
/// (`tests/replay.rs`).
pub type Lengths = Vec<u8>;

/// `lengths` in the form a run's are kept in; `None` where no tokens have them.
pub fn run_lengths(lengths: impl IntoIterator<Item = usize>) -> Option<Lengths> {
    lengths
        .into_iter()
        .map(|length| u8::try_from(length).ok())
        .collect()
}

/// The lengths one assistant message's texts were sampled in, where they are known.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct TurnLengths {
    pub reasoning: Option<Lengths>,
    pub content: Option<Lengths>,
    /// By the call's index; a call past the end has none.
    pub calls: Vec<Option<Lengths>>,
    /// Of the raw text after the last message, its added tokens included.
    pub unfinished: Option<Lengths>,
}

/// They say how a text was split, so only how many there are is printed.
impl std::fmt::Debug for TurnLengths {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let given = self.reasoning.is_some() as usize
            + self.content.is_some() as usize
            + self.unfinished.is_some() as usize
            + self.calls.iter().flatten().count();
        write!(f, "TurnLengths(<{given}>)")
    }
}

impl TurnLengths {
    pub fn is_empty(&self) -> bool {
        self.reasoning.is_none()
            && self.content.is_none()
            && self.unfinished.is_none()
            && self.calls.iter().all(Option::is_none)
    }

    fn get(&self, slot: Slot) -> Option<&[u8]> {
        match slot {
            Slot::Reasoning => self.reasoning.as_deref(),
            Slot::Content => self.content.as_deref(),
            Slot::Call(call) => self.calls.get(call)?.as_deref(),
            Slot::Unfinished => self.unfinished.as_deref(),
        }
    }
}

/// What an added token says about the text after it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mark {
    /// Opens a turn whose author is the first line after it.
    Open,
    /// Opens an assistant's turn.
    OpenAssistant,
    /// Opens a turn that is not an assistant's.
    OpenOther,
    /// Ends a turn.
    End,
    /// Ends an assistant's turn; another may follow with nothing between.
    EndAssistant,
    ThinkStart,
    ThinkEnd,
    CallStart,
}

/// The added tokens that place a run, in every format's spelling.
const MARKS: [(&str, Mark); 10] = [
    ("<|im_start|>", Mark::Open),
    ("<|im_end|>", Mark::End),
    ("<｜Assistant｜>", Mark::OpenAssistant),
    ("<｜User｜>", Mark::OpenOther),
    ("<｜System｜>", Mark::OpenOther),
    ("<｜latest_reminder｜>", Mark::OpenOther),
    ("<｜end▁of▁sentence｜>", Mark::EndAssistant),
    ("<think>", Mark::ThinkStart),
    ("</think>", Mark::ThinkEnd),
    ("<tool_call>", Mark::CallStart),
];

/// The first line of an assistant's turn, where the turn names its author.
const ASSISTANT: &str = "assistant\n";

/// A tokenizer's [`MARKS`], by id.
#[derive(Debug, Default)]
pub(crate) struct Marks(Vec<(u32, Mark)>);

impl Marks {
    /// Those of a tokenizer whose added token of a name has the id `id` says.
    pub(crate) fn of(id: impl Fn(&str) -> Option<u32>) -> Marks {
        Marks(
            MARKS
                .iter()
                .filter_map(|(name, mark)| Some((id(name)?, *mark)))
                .collect(),
        )
    }

    fn get(&self, id: u32) -> Option<Mark> {
        self.0
            .iter()
            .find_map(|(marked, mark)| (*marked == id).then_some(*mark))
    }

    /// Where the last turn of `ids` starts: at the added token that opens it. Text
    /// spells no added token, so an id that opens a turn does.
    fn last_turn(
        &self,
        ids: impl DoubleEndedIterator<Item = Option<u32>> + ExactSizeIterator,
    ) -> Option<usize> {
        let mut ids = ids;
        ids.rposition(|id| {
            id.and_then(|id| self.get(id))
                .is_some_and(|mark| matches!(mark, Mark::Open | Mark::OpenAssistant))
        })
    }
}

/// A prompt as its tokenizer splits it before it encodes anything.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Piece {
    Added(u32),
    /// The ordinary text between two added tokens, by its range in the prompt; never
    /// empty.
    Run(Range<usize>),
}

/// Walks a prompt's pieces, saying which text of which assistant message each run
/// holds.
#[derive(Debug)]
pub(crate) struct Walk<'m> {
    marks: &'m Marks,
    /// The assistant turns ended so far: the index of the one being walked.
    turn: usize,
    /// In an assistant's turn.
    assistant: bool,
    /// A turn was opened whose author the next run names.
    opened: bool,
    calls: usize,
    slot: Option<Slot>,
}

impl<'m> Walk<'m> {
    pub(crate) fn new(marks: &'m Marks) -> Walk<'m> {
        Walk {
            marks,
            turn: 0,
            assistant: false,
            opened: false,
            calls: 0,
            slot: None,
        }
    }

    pub(crate) fn added(&mut self, id: u32) {
        let mark = self.marks.get(id);
        (self.slot, self.opened) = (None, mark == Some(Mark::Open));
        match mark {
            Some(Mark::Open | Mark::OpenOther) => self.assistant = false,
            Some(Mark::OpenAssistant) => self.assistant = true,
            Some(Mark::End | Mark::EndAssistant) => {
                self.turn += usize::from(self.assistant);
                self.calls = 0;
                self.assistant &= mark == Some(Mark::EndAssistant);
            }
            Some(Mark::ThinkStart) => self.slot = Some(Slot::Reasoning),
            Some(Mark::ThinkEnd) => self.slot = Some(Slot::Content),
            Some(Mark::CallStart) if self.assistant => {
                self.slot = Some(Slot::Call(self.calls));
                self.calls += 1;
            }
            Some(Mark::CallStart) | None => {}
        }
    }

    /// What the run `text` holds, and of which assistant message.
    pub(crate) fn run(&mut self, text: &str) -> Option<(usize, Slot)> {
        if std::mem::take(&mut self.opened) {
            self.assistant = text.starts_with(ASSISTANT);
        }
        let slot = self.slot.take()?;
        self.assistant.then_some((self.turn, slot))
    }
}

/// The token lengths of a prompt's runs, each by the byte of the prompt its run starts
/// at, ascending: for a format whose encoder knows where it wrote each text.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct RunLengths {
    runs: Vec<(usize, Lengths)>,
    /// Of the raw text the prompt ends in, its added tokens included.
    unfinished: Option<Lengths>,
}

impl RunLengths {
    /// The lengths of the run at `start`, which is after every one before it.
    pub(crate) fn push(&mut self, start: usize, lengths: Lengths) {
        debug_assert!(self.runs.last().is_none_or(|(last, _)| *last < start));
        self.runs.push((start, lengths));
    }

    /// The lengths of the raw text the prompt ends in.
    pub(crate) fn end_in(&mut self, lengths: Lengths) {
        self.unfinished = Some(lengths);
    }

    fn get(&self, start: usize) -> Option<&[u8]> {
        let at = self.runs.binary_search_by_key(&start, |(start, _)| *start);
        at.ok().map(|at| self.runs[at].1.as_slice())
    }
}

/// As [`TurnLengths`]': only how many there are is printed.
impl std::fmt::Debug for RunLengths {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let given = self.runs.len() + usize::from(self.unfinished.is_some());
        write!(f, "RunLengths(<{given}>)")
    }
}

/// The lengths to encode a prompt's runs with.
pub(crate) struct Given<'a> {
    of: Of<'a>,
    raw: Option<Raw<'a>>,
}

/// How a run finds its lengths.
enum Of<'a> {
    /// They are its assistant messages', in order.
    Turns {
        walk: Walk<'a>,
        turns: &'a [TurnLengths],
    },
    /// By where it starts.
    Runs(&'a RunLengths),
}

/// The lengths of the raw text a prompt ends in, as its pieces use them up.
struct Raw<'a> {
    /// Where it is in the prompt.
    text: Range<usize>,
    /// Those of what has not been reached; `None` where there are none, or they are not
    /// the text's.
    left: Option<&'a [u8]>,
    begun: bool,
}

impl<'a> Raw<'a> {
    fn new(text: Range<usize>, lengths: Option<&'a [u8]>) -> Raw<'a> {
        Raw {
            text,
            left: lengths,
            begun: false,
        }
    }

    /// The lengths of the next piece, at `at`, if they end where it does.
    fn take(&mut self, at: &Range<usize>) -> Option<&'a [u8]> {
        let left = self.left.take()?;
        let sum = |lengths: &[u8]| lengths.iter().map(|l| usize::from(*l)).sum::<usize>();
        if !std::mem::replace(&mut self.begun, true) && sum(left) != self.text.end - at.start {
            return None;
        }
        let mut reached = 0;
        let pieces = (left.iter())
            .take_while(|length| {
                let inside = reached < at.len();
                reached += usize::from(**length);
                inside
            })
            .count();
        let (piece, after) = left.split_at(pieces);
        if sum(piece) != at.len() {
            return None;
        }
        self.left = Some(after);
        Some(piece)
    }
}

impl<'a> Given<'a> {
    /// For a prompt whose `raw` is an unfinished call's. `None` where no message has any:
    /// the prompt is then encoded as its text alone.
    pub(crate) fn new(
        marks: &'a Marks,
        turns: &'a [TurnLengths],
        raw: Option<Range<usize>>,
    ) -> Option<Given<'a>> {
        turns.iter().any(|turn| !turn.is_empty()).then(|| Given {
            of: Of::Turns {
                walk: Walk::new(marks),
                turns,
            },
            raw: raw.map(|text| {
                Raw::new(
                    text,
                    turns.last().and_then(|turn| turn.get(Slot::Unfinished)),
                )
            }),
        })
    }

    /// For a prompt whose `raw` is an unfinished item's. `None` where nothing has any.
    pub(crate) fn of_runs(runs: &'a RunLengths, raw: Option<Range<usize>>) -> Option<Given<'a>> {
        (*runs != RunLengths::default()).then(|| Given {
            of: Of::Runs(runs),
            raw: raw.map(|text| Raw::new(text, runs.unfinished.as_deref())),
        })
    }

    /// The added token `id`, at `at` in the prompt.
    pub(crate) fn added(&mut self, id: u32, at: Range<usize>) {
        if let Of::Turns { walk, .. } = &mut self.of {
            walk.added(id);
        }
        if let Some(raw) = self.raw.as_mut().filter(|raw| raw.text.start <= at.start) {
            // One length, or the rest are not this text's.
            if raw.take(&at).is_some_and(|lengths| lengths.len() != 1) {
                raw.left = None;
            }
        }
    }

    /// Gives `push` the ids of the run `text`, at `at` in the prompt, and answers `true`,
    /// if lengths were given for it that are its tokens'. On `false` what was given is not
    /// the run's.
    ///
    /// Every piece is looked up, however few ids `push` keeps: whether the lengths are
    /// the run's does not depend on a limit.
    pub(crate) fn run(
        &mut self,
        text: &str,
        at: Range<usize>,
        token: impl Fn(&[u8]) -> Option<u32>,
        push: impl FnMut(u32),
    ) -> bool {
        let held = match &mut self.of {
            Of::Turns { walk, turns } => walk
                .run(text)
                .and_then(|(turn, slot)| turns.get(turn)?.get(slot)),
            Of::Runs(runs) => runs.get(at.start),
        };
        let lengths = match &mut self.raw {
            Some(raw) if raw.text.start <= at.start => raw.take(&at),
            _ => held,
        };
        lengths.is_some_and(|lengths| split(text.as_bytes(), lengths, token, push))
    }
}

/// Gives `push` the ordinary tokens `text` splits into at `lengths`; `false` where it
/// does not, when some may have been given.
fn split(
    text: &[u8],
    lengths: &[u8],
    token: impl Fn(&[u8]) -> Option<u32>,
    push: impl FnMut(u32),
) -> bool {
    let total: usize = lengths.iter().map(|length| usize::from(*length)).sum();
    let mut rest = text;
    total == text.len()
        && lengths
            .iter()
            .map_while(|length| {
                let (piece, after) = rest.split_at(usize::from(*length));
                rest = after;
                token(piece)
            })
            .map(push)
            .count()
            == lengths.len()
}

/// A tokenizer an answer is checked against, and the prompts it encodes.
pub trait Codec {
    type Prompt;
    /// The pieces of `prompt`.
    #[doc(hidden)]
    fn pieces(&self, prompt: &Self::Prompt) -> Result<Pieces, ChatError>;
    /// The ids the run at `range` of `prompt` encodes to by itself.
    #[doc(hidden)]
    fn encode_run(&self, prompt: &Self::Prompt, range: Range<usize>)
    -> Result<Vec<u32>, ChatError>;
    /// The ordinary token with these bytes.
    #[doc(hidden)]
    fn ordinary_token(&self, bytes: &[u8]) -> Option<u32>;
    /// The bytes of `id`, and whether it is an added token.
    #[doc(hidden)]
    fn token(&self, id: u32) -> Option<(&[u8], bool)>;
    #[doc(hidden)]
    fn text(prompt: &Self::Prompt) -> &str;
    /// Where the raw text of an unfinished call starts in it, if it ends in one.
    #[doc(hidden)]
    fn unfinished(prompt: &Self::Prompt) -> Option<usize>;
    #[doc(hidden)]
    fn marks(&self) -> &MarksOf;
}

/// Opaque outside this crate.
#[derive(Debug, Default)]
pub struct MarksOf(pub(crate) Marks);

/// Opaque outside this crate.
#[derive(Debug, Default)]
pub struct Pieces(pub(crate) Vec<Piece>);

/// Where the last turn of a prompt starts in its ids: the assistant's that the
/// generation prompt opens, or that the prompt continues.
pub fn last_turn<C: Codec>(codec: &C, prompt: &[u32]) -> Option<usize> {
    let ids = prompt
        .iter()
        .map(|&id| codec.token(id).filter(|(_, added)| *added).map(|_| id));
    codec.marks().0.last_turn(ids)
}

/// The length of the prompt that asked for an answer `prompt` holds: of its assistant
/// messages, the one at `answer`. That prompt ended where the answer's turn opens and the
/// template's header for a new answer follows, and `prompt` begins with it.
///
/// The header is the one `prompt` itself ends with, or, where it continues an answer and so
/// ends inside one, the tokens that open the assistant's turn and then `continued`: what the
/// format's template wrote after them for that answer, which depends on whether it was to
/// reason. Read from the ids, which no text can spell a turn's in. `None` if there is no such message, or it opens no turn of
/// its own.
pub fn asked_by<C: Codec>(
    codec: &C,
    prompt: &[u32],
    answer: usize,
    continued: Option<&str>,
) -> Option<usize> {
    let marks = &codec.marks().0;
    let mut answers = 0;
    let mut assistant = false;
    for (at, &id) in prompt.iter().enumerate() {
        let Some((_, true)) = codec.token(id) else {
            continue;
        };
        let begun = match marks.get(id) {
            Some(Mark::Open) => named_assistant(codec, &prompt[at + 1..]).map(|name| 1 + name),
            Some(Mark::OpenAssistant) => Some(1),
            Some(Mark::OpenOther) => None,
            Some(mark @ (Mark::End | Mark::EndAssistant)) => {
                answers += usize::from(assistant);
                assistant &= mark == Mark::EndAssistant;
                continue;
            }
            _ => continue,
        };
        assistant = begun.is_some();
        if let Some(begun) = begun.filter(|_| answers == answer) {
            let header = match continued {
                Some(text) => begun + spelled(codec, &prompt[at + begun..], text),
                None => prompt.len() - last_turn(codec, prompt)?,
            };
            return Some(at + header).filter(|&end| end <= prompt.len());
        }
    }
    None
}

/// How many of `ids` spell the start of `text`, control tokens by their names. One that
/// spells the end of it and more is counted: the last of `text` and what was written after it
/// may encode to one token, in the place of the one that ends `text` alone.
fn spelled<C: Codec>(codec: &C, ids: &[u32], text: &str) -> usize {
    let mut left = text.as_bytes();
    ids.iter()
        .take_while(|&&id| {
            let rest = codec
                .token(id)
                .filter(|_| !left.is_empty())
                .and_then(|(bytes, _)| {
                    let past = bytes.starts_with(left).then_some(&[][..]);
                    past.or_else(|| left.strip_prefix(bytes))
                });
            rest.inspect(|rest| left = rest).is_some()
        })
        .count()
}

/// The ids that name an assistant as the author of the turn `ids` begin, if they do.
fn named_assistant<C: Codec>(codec: &C, ids: &[u32]) -> Option<usize> {
    let mut left = ASSISTANT.as_bytes();
    for (n, &id) in ids.iter().enumerate() {
        if left.is_empty() {
            return Some(n);
        }
        let (bytes, added) = codec.token(id)?;
        left = left.strip_prefix(bytes).filter(|_| !added)?;
    }
    left.is_empty().then_some(ids.len())
}

/// An added token of a rendered turn, and the run after it.
struct Expected {
    id: u32,
    /// It is in the raw text the prompt ends in.
    raw: bool,
    run: Range<usize>,
    /// What the run holds.
    slot: Option<Slot>,
}

/// Whether the last turn of `rendered`, a conversation that ends with an answer sent
/// back, begins with exactly `turn`: the ids of the turn as the answer was generated,
/// from the one that opens it ([`last_turn`]) through the last one sampled, the first
/// `prompt` of them the prompt's.
///
/// `Some` holds the lengths to send with each text that would otherwise encode to other
/// ids; with them, the prompt `rendered` encodes to those ids. Runs wholly in the prompt
/// were encoded from what the request sent, and are not compared. `None` where the turn
/// differs in an added token or in a byte, where a run no text holds was not sampled as
/// it encodes, or once `cancelled` says so.
pub fn sampled_lengths<C: Codec>(
    codec: &C,
    rendered: &C::Prompt,
    turn: &[u32],
    prompt: usize,
    cancelled: &dyn Fn() -> bool,
) -> Result<Option<Vec<(Slot, Lengths)>>, ChatError> {
    let text = C::text(rendered);
    let pieces = codec.pieces(rendered)?.0;
    let marks = &codec.marks().0;
    let start = marks.last_turn(pieces.iter().map(|piece| match piece {
        Piece::Added(id) => Some(*id),
        Piece::Run(_) => None,
    }));
    let Some(start) = start else {
        return Ok(None);
    };
    // The rendered turn: each added token, and the run after it with what it holds.
    let mut walk = Walk::new(marks);
    let mut expected: Vec<Expected> = Vec::new();
    let raw = C::unfinished(rendered).unwrap_or(text.len());
    // Where each piece starts in the text.
    let mut from = 0;
    for (n, piece) in pieces.iter().enumerate() {
        let raw = from >= raw;
        from = match piece {
            Piece::Added(id) => from + codec.token(*id).map_or(0, |(name, _)| name.len()),
            Piece::Run(range) => range.end,
        };
        if n < start {
            continue;
        }
        match piece {
            Piece::Added(id) => {
                walk.added(*id);
                expected.push(Expected {
                    id: *id,
                    raw,
                    run: 0..0,
                    slot: None,
                });
            }
            Piece::Run(range) => {
                let held = walk.run(&text[range.clone()]).map(|(_, slot)| slot);
                if let Some(last) = expected.last_mut() {
                    last.run = range.clone();
                    last.slot = if raw { Some(Slot::Unfinished) } else { held };
                }
            }
        }
    }

    let mut lengths = Vec::new();
    // The raw text's, and whether it takes them to encode to what was sampled.
    let (mut raw_sizes, mut raw_differs) = (Vec::new(), false);
    let mut expected = expected.into_iter();
    let mut at = 0;
    while at < turn.len() {
        if cancelled() {
            return Ok(None);
        }
        let Some((name, true)) = codec.token(turn[at]) else {
            return Ok(None);
        };
        let Some(Expected {
            raw,
            run: range,
            slot,
            ..
        }) = expected.next().filter(|expected| expected.id == turn[at])
        else {
            return Ok(None);
        };
        if raw {
            raw_sizes.push(name.len());
        }
        let from = at + 1;
        let run = &text[range.clone()];
        // The run's bytes yet to be sampled; `None` once one differs.
        let mut left = Some(run.as_bytes());
        let mut sizes = Vec::new();
        at = from;
        while let Some(&id) = turn.get(at) {
            let Some((token, added)) = codec.token(id) else {
                return Ok(None);
            };
            if added {
                break;
            }
            left = left.and_then(|left| left.strip_prefix(token));
            sizes.push(token.len());
            at += 1;
        }
        // Wholly the prompt's, or nothing was sampled after the last added token.
        if at < prompt || (at == turn.len() && from == at) {
            continue;
        }
        if left != Some(&[]) {
            return Ok(None);
        }
        let sampled = &turn[from..at];
        let encoded = if range.is_empty() {
            Vec::new()
        } else {
            codec.encode_run(rendered, range.clone())?
        };
        if slot == Some(Slot::Unfinished) {
            raw_sizes.extend(&sizes);
        }
        if encoded == sampled {
            continue;
        }
        let Some(slot) = slot else {
            return Ok(None);
        };
        let Some(sizes) = run_lengths(sizes) else {
            return Ok(None);
        };
        let mut read_back = Vec::with_capacity(sampled.len());
        let token = |piece: &[u8]| codec.ordinary_token(piece);
        if !split(run.as_bytes(), &sizes, token, |id| read_back.push(id)) || read_back != sampled {
            return Ok(None);
        }
        if slot == Slot::Unfinished {
            raw_differs = true;
        } else {
            lengths.push((slot, sizes));
        }
    }
    if raw_differs {
        let Some(sizes) = run_lengths(raw_sizes) else {
            return Ok(None);
        };
        lengths.push((Slot::Unfinished, sizes));
    }
    Ok(Some(lengths))
}
