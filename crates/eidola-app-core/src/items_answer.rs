//! An answer read from the events of `/v1/responses`
//! ([`eidola_common::items::events`]), held to the order they are written in.

use eidola_common::items::events::{Event, IncompleteReason, StartedItem, Status, Usage};
use eidola_common::items::{Content, Item, Role};
use serde::Deserialize;
use serde_json::Value;

use crate::error::AppError;
use crate::turn_items::{
    canonical_call, message_text, reasoning_text, said, set_incomplete, set_tokens, take_unfinished,
};
use crate::whole_answer::AnswerHold;
use crate::{LeadingHeaderFilter, strip_leading_header, tools};

/// Text the caller is shown as it arrives.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Shown {
    Content(String),
    Reasoning(String),
}

/// How an answer ended.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Ending {
    /// A length stopped it.
    pub(crate) truncated: bool,
    /// Its items can be sent back to go on from, its unfinished one last, and
    /// there are some.
    pub(crate) resumable: bool,
    /// Its items, sent back as they are, its unfinished one last, render to the
    /// tokens generated.
    pub(crate) replays: bool,
    /// It was stopped in, or before, a segment that is none of its items. Only the
    /// proxy asks.
    #[cfg(any(test, feature = "desktop"))]
    pub(crate) unfinished: bool,
    pub(crate) usage: Usage,
}

impl Ending {
    /// Whether what stopped the answer stopped it within its last item.
    #[cfg(feature = "desktop")]
    pub(crate) fn cut_its_last_item(&self) -> bool {
        self.truncated && !self.unfinished
    }
}

/// An answer read to its end.
#[derive(Debug)]
pub(crate) struct ItemsAnswer {
    /// The whole answer: what the request continued, and what came. As the
    /// engine gave it, so it can be sent back; the last item is `incomplete`
    /// where the answer is `resumable` and no unfinished item follows it.
    pub(crate) items: Vec<Item>,
    /// The unfinished item after `items`, to be sent back with them and for
    /// nothing else: its text is the model's markup, not its answer. `None`
    /// from a [`Reader::verbatim`], which does not keep it.
    pub(crate) unfinished: Option<Item>,
    pub(crate) ending: Ending,
}

/// The live text of an answer, as its caller holds it.
#[derive(Debug, Default)]
pub(crate) struct Live {
    content: String,
    reasoning: String,
}

impl Live {
    pub(crate) fn show(&mut self, shown: &Shown) {
        match shown {
            Shown::Content(text) => self.content.push_str(text),
            Shown::Reasoning(text) => self.reasoning.push_str(text),
        }
    }

    /// What makes the caller's text that of `dropped`: what is taken back
    /// from its end, in bytes of content and of reasoning, and what was held
    /// back from it.
    pub(crate) fn correct(&self, dropped: &Dropped) -> ((usize, usize), [Option<Shown>; 2]) {
        let differ = |live: &str, kept: &str| {
            let mut same = live
                .bytes()
                .zip(kept.bytes())
                .take_while(|(a, b)| a == b)
                .count();
            while !live.is_char_boundary(same) || !kept.is_char_boundary(same) {
                same -= 1;
            }
            (live.len() - same, kept[same..].to_string())
        };
        let (content, more_content) = differ(&self.content, &dropped.content);
        let (reasoning, more_reasoning) = differ(&self.reasoning, &dropped.reasoning);
        (
            (content, reasoning),
            [
                Some(more_reasoning)
                    .filter(|text| !text.is_empty())
                    .map(Shown::Reasoning),
                Some(more_content)
                    .filter(|text| !text.is_empty())
                    .map(Shown::Content),
            ],
        )
    }
}

/// What is kept of an answer whose stream was lost before it said how it
/// ended.
#[derive(Debug)]
pub(crate) struct Dropped {
    /// The whole answer, what the request continued included, as far as it can
    /// be relied on: nothing from after it said that it can no longer be
    /// continued, no call after the last text it gave, and no last item
    /// without text.
    pub(crate) items: Vec<Item>,
    /// The unfinished item the request ended with, where nothing that can be
    /// relied on came in its place: the answer still goes on from it.
    pub(crate) unfinished: Option<Item>,
    /// The content and the reasoning of `items` that this request gave.
    pub(crate) content: String,
    pub(crate) reasoning: String,
    /// Whether `items` can be sent back to go on from: a header line taken out
    /// of them makes them another text than was generated.
    pub(crate) exact: bool,
    /// The prompt's length, as the answer said it.
    pub(crate) input_tokens: u32,
    /// Whether the prompt had been computed: an item had started.
    pub(crate) started: bool,
}

impl Dropped {
    /// The bytes of text this request added to the answer.
    pub(crate) fn gained(&self) -> usize {
        self.content.len() + self.reasoning.len()
    }
}

/// Where in `items` an answer stood: how many there were, and how much text
/// the last of them had.
#[derive(Clone, Copy, Debug)]
struct Mark {
    items: usize,
    text: usize,
}

#[derive(Debug, PartialEq, Eq)]
enum Stage {
    Opening,
    Between,
    /// Item `next - 1` has started.
    Within,
    Done,
}

/// The reader of one answer.
pub(crate) struct Reader {
    /// The model asked for, as the request named it.
    asked: String,
    items: Vec<Item>,
    /// Where output item 0 is, or goes, in `items`.
    base: usize,
    /// Whether output item 0 goes on with an item the request sent.
    resumes: bool,
    next: u32,
    stage: Stage,
    /// The last item that started is an unfinished one, which is not in `items`.
    unfinished: bool,
    /// That item, where its text is kept at all.
    raw: Option<Item>,
    keeps_raw: bool,
    /// The unfinished item the request ended with, which output item 0 takes
    /// the place of.
    replaced: Option<Item>,
    /// Where the answer said that it can no longer be continued.
    not_continuable: Option<Mark>,
    /// What the request continued, its items and the texts of them.
    begun: (usize, usize, usize),
    /// The prompt's length.
    input_tokens: u32,
    header: LeadingHeaderFilter,
    hold: AnswerHold,
    ending: Option<Ending>,
    failure: Option<AppError>,
}

fn unusable(what: &str) -> AppError {
    AppError::Network {
        message: format!("the model's answer could not be read: {what}"),
    }
}

/// An event of an answer's stream.
pub(crate) fn parse(json: &Value) -> Result<Event, AppError> {
    Event::deserialize(json).map_err(|_| unusable("it holds an event this app does not know"))
}

/// The weights a model reference names: `tag@sha256:<hex>`, `sha256:<hex>`, or
/// the bare hash a node goes by.
fn weights(model: &str) -> Option<&str> {
    let last = model.rsplit('@').next()?;
    let hash = last
        .strip_prefix(eidola_common::model_reference::DIGEST_PREFIX)
        .unwrap_or(last);
    eidola_common::model_reference::is_digest_hex(hash).then_some(hash)
}

/// Whether an answer from `model` is one to a request for `asked`: the same
/// weights, or the same name where the request named none.
fn answers_for(asked: &str, model: &str) -> bool {
    match weights(asked) {
        Some(asked) => weights(model) == Some(asked),
        None => model.split('@').next() == Some(asked),
    }
}

impl Reader {
    /// A reader of the answer to a request whose last items were `begun`, an
    /// answer it continues; empty for a new one. `asked` is the `model` the
    /// request named.
    pub(crate) fn new(begun: &[Item], asked: &str, ceiling: usize) -> Self {
        let mut items = begun.to_vec();
        let replaced = take_unfinished(&mut items);
        set_incomplete(&mut items, false);
        let resumes = replaced.is_none() && !items.is_empty();
        // The first line is judged where the answer's first message starts.
        let spoke = items.iter().any(|i| matches!(i, Item::Message { .. }));
        Self {
            asked: asked.to_string(),
            base: items.len() - usize::from(resumes),
            resumes,
            begun: (
                items.len(),
                message_text(&items).len(),
                reasoning_text(&items).len(),
            ),
            input_tokens: 0,
            items,
            next: 0,
            stage: Stage::Opening,
            unfinished: false,
            raw: None,
            keeps_raw: true,
            replaced,
            not_continuable: None,
            header: if spoke {
                LeadingHeaderFilter::passing()
            } else {
                LeadingHeaderFilter::default()
            },
            hold: AnswerHold::under(ceiling),
            ending: None,
            failure: None,
        }
    }

    /// Why the answer could not be read, where it could not. It comes before
    /// whatever then stopped its stream.
    pub(crate) fn failed(&mut self) -> Option<AppError> {
        self.failure.take()
    }

    /// [`Self::new`], for an answer passed on exactly as the model wrote it:
    /// no first line is held back or judged, and it is not gone on with here, so
    /// an unfinished item's text is not kept.
    #[cfg(feature = "desktop")]
    pub(crate) fn verbatim(begun: &[Item], asked: &str, ceiling: usize) -> Self {
        Self {
            header: LeadingHeaderFilter::passing(),
            keeps_raw: false,
            ..Self::new(begun, asked, ceiling)
        }
    }

    /// What has been read so far.
    #[cfg(feature = "desktop")]
    pub(crate) fn items(&self) -> &[Item] {
        &self.items
    }

    /// Whether the answer's text passed the ceiling.
    pub(crate) fn past_ceiling(&self) -> bool {
        self.hold.past_ceiling()
    }

    /// Whether the answer said how it ended.
    pub(crate) fn ended(&self) -> bool {
        self.ending.is_some()
    }

    /// Read one event; what of it the caller is shown. Nothing is read past
    /// the ceiling or a failure, and the stream goes on to its refunds.
    pub(crate) fn read(&mut self, json: &Value) -> Option<Shown> {
        if self.failure.is_some() || self.hold.past_ceiling() {
            return None;
        }
        // The API's error object, which ends the answer unfinished.
        json.get("type")?;
        parse(json)
            .and_then(|event| self.take(event))
            .unwrap_or_else(|e| {
                self.failure = Some(e);
                None
            })
    }

    /// Take in the answer's next event; what of it the caller is shown. An
    /// error ends the answer.
    pub(crate) fn take(&mut self, event: Event) -> Result<Option<Shown>, AppError> {
        let order = || unusable("its events are out of order");
        match event {
            Event::Created {
                model,
                input_tokens,
                ..
            } => {
                if self.stage != Stage::Opening {
                    return Err(order());
                }
                if !answers_for(&self.asked, &model) {
                    return Err(unusable("it came from another model than was asked"));
                }
                self.input_tokens = input_tokens;
                self.stage = Stage::Between;
                Ok(None)
            }
            Event::ItemStarted { index, item } => {
                if self.stage != Stage::Between || self.unfinished || index != self.next {
                    return Err(order());
                }
                if !self.hold.take(&item) {
                    return Ok(None);
                }
                let next = self.next.checked_add(1).ok_or_else(order)?;
                self.start(item, index)?;
                self.next = next;
                self.stage = Stage::Within;
                Ok(None)
            }
            Event::ItemDelta { index, delta, .. } => {
                if self.stage != Stage::Within || !self.is_last(index) {
                    return Err(order());
                }
                if !self.hold.take(&delta) {
                    return Ok(None);
                }
                if self.unfinished {
                    if let Some(Item::Unfinished { content, .. }) = &mut self.raw {
                        content.push_str(&delta);
                    }
                    return Ok(None);
                }
                Ok(match self.items.last_mut() {
                    Some(Item::Message {
                        content: Content::Text(text),
                        ..
                    }) => {
                        text.push_str(&delta);
                        Some(Shown::Content(self.header.feed(&delta)))
                    }
                    Some(Item::Reasoning { content, .. }) => {
                        content.push_str(&delta);
                        Some(Shown::Reasoning(delta))
                    }
                    Some(Item::FunctionCall { arguments, .. }) => {
                        arguments.push_str(&delta);
                        None
                    }
                    _ => return Err(order()),
                }
                .filter(|(Shown::Content(text) | Shown::Reasoning(text))| !text.is_empty()))
            }
            Event::ItemDone { index, phase: gave } => {
                if self.stage != Stage::Within || !self.is_last(index) {
                    return Err(order());
                }
                self.stage = Stage::Between;
                if self.unfinished {
                    return Ok(None);
                }
                let Some(Item::Message { phase, .. }) = self.items.last_mut() else {
                    return Ok(None);
                };
                if gave.is_some() {
                    *phase = gave;
                }
                // Only the first message's first line is judged.
                let held = self.header.finish();
                Ok((!held.is_empty()).then_some(Shown::Content(held)))
            }
            Event::NotContinuable => {
                let mark = Mark {
                    items: self.items.len(),
                    text: self.items.last().and_then(said).map_or(0, str::len),
                };
                if !self.is_under_way() || self.not_continuable.replace(mark).is_some() {
                    return Err(order());
                }
                Ok(None)
            }
            // Only a node says it, to a gateway; a direct engine's reader
            // has no use for it.
            Event::Usage { .. } => Ok(None),
            Event::Done {
                status,
                reason,
                usage,
                continuable,
                replay,
            } => {
                if self.stage != Stage::Between {
                    return Err(order());
                }
                let truncated = match (status, reason) {
                    (Status::Completed, None) => false,
                    (
                        Status::Incomplete,
                        Some(IncompleteReason::MaxOutputTokens | IncompleteReason::Context),
                    ) => true,
                    _ => return Err(unusable("it does not say how it ended")),
                };
                if self.unfinished && !truncated {
                    return Err(order());
                }
                self.stage = Stage::Done;
                let given = self.next as usize;
                if replay.as_ref().is_some_and(|r| r.tokens.len() != given) {
                    return Err(unusable("its token lengths are not its items'"));
                }
                // The lengths are of every item, the last one too.
                let whole = !self.unfinished || self.raw.is_some();
                // Lengths of nothing say nothing of what a request went on from.
                let mut replay = replay.filter(|_| whole && given > 0);
                let replays = replay.is_some();
                if let (Some(raw), Some(replay)) = (&mut self.raw, &mut replay) {
                    set_tokens(raw, replay.tokens.pop().flatten());
                }
                // The lengths of an item before an unfinished one can reach into
                // its text, which has changed.
                if self.replaced.take().is_some()
                    && !replays
                    && let Some(at) = self.base.checked_sub(1)
                {
                    set_tokens(&mut self.items[at], None);
                }
                if given > 0 {
                    let output = &mut self.items[self.base..];
                    match replay {
                        Some(replay) => {
                            for (item, tokens) in output.iter_mut().zip(replay.tokens) {
                                set_tokens(item, tokens);
                            }
                        }
                        // What the lengths sent with it covered has grown.
                        None if self.resumes => set_tokens(&mut output[0], None),
                        None => {}
                    }
                }
                // An answer goes on from a text or from an unfinished item.
                let open = match self.items.last() {
                    _ if self.unfinished => self.raw.is_some(),
                    last => matches!(last, Some(Item::Message { .. } | Item::Reasoning { .. })),
                };
                let resumable = truncated
                    && continuable == Some(true)
                    && self.not_continuable.is_none()
                    && open;
                set_incomplete(&mut self.items, resumable && !self.unfinished);
                self.ending = Some(Ending {
                    truncated,
                    resumable,
                    replays,
                    #[cfg(any(test, feature = "desktop"))]
                    unfinished: self.unfinished,
                    usage,
                });
                Ok(None)
            }
            Event::Refund { .. } => Ok(None),
        }
    }

    fn is_under_way(&self) -> bool {
        matches!(self.stage, Stage::Between | Stage::Within)
    }

    /// Whether a stream lost now leaves an answer to go on from, or to ask for
    /// again: it was begun, is not over, and was read without fault.
    pub(crate) fn can_drop(&self) -> bool {
        self.is_under_way() && self.failure.is_none() && !self.past_ceiling()
    }

    /// What is kept of the answer, its stream having been lost
    /// ([`Self::can_drop`]).
    pub(crate) fn dropped(mut self) -> Dropped {
        let (begun, begun_content, begun_reasoning) = self.begun;
        let items = &mut self.items;
        if let Some(mark) = self.not_continuable {
            items.truncate(mark.items);
            if let Some(
                Item::Message {
                    content: Content::Text(text),
                    ..
                }
                | Item::Reasoning { content: text, .. },
            ) = items.last_mut()
            {
                text.truncate(mark.text);
            }
        }
        // The first message's first line is judged where this request began
        // that message, and one cut off before it can be is no text yet.
        let judged = !items[..begun]
            .iter()
            .any(|i| matches!(i, Item::Message { .. }));
        let first = items.iter().position(|i| matches!(i, Item::Message { .. }));
        if let Some(at) = first.filter(|_| judged)
            && at + 1 == items.len()
            && said(&items[at]).is_some_and(crate::undecided_first_line)
        {
            items.truncate(at);
        }
        let stripped = judged && strip_header(items, begun);
        while items.len() > begun && items.last().and_then(said).is_none_or(str::is_empty) {
            items.pop();
        }
        // A header with nothing under it is gone with its message.
        let exact = !stripped || !items.iter().any(|i| matches!(i, Item::Message { .. }));
        let content = message_text(items).split_off(begun_content);
        let reasoning = reasoning_text(items).split_off(begun_reasoning);
        // The lengths sent with the last item the request continued are of
        // less than it holds now, whatever came after it.
        if content.len() + reasoning.len() > 0
            && let Some(last) = begun.checked_sub(1).and_then(|at| items.get_mut(at))
        {
            set_tokens(last, None);
        }
        let unfinished = self.replaced.take().filter(|_| items.len() == begun);
        Dropped {
            unfinished,
            items: self.items.into_iter().map(canonical_call).collect(),
            content,
            reasoning,
            exact,
            input_tokens: self.input_tokens,
            started: self.next > 0,
        }
    }

    /// Whether `index` is the last item that started.
    fn is_last(&self, index: u32) -> bool {
        index.checked_add(1) == Some(self.next)
    }

    fn start(&mut self, started: StartedItem, index: u32) -> Result<(), AppError> {
        if index == 0 && self.resumes {
            return match (self.items.last_mut(), started) {
                (Some(Item::Message { phase, .. }), StartedItem::Message { phase: gave }) => {
                    if gave.is_some() {
                        *phase = gave;
                    }
                    Ok(())
                }
                (Some(Item::Reasoning { .. }), StartedItem::Reasoning) => Ok(()),
                _ => Err(unusable(
                    "it does not go on from where the last one stopped",
                )),
            };
        }
        self.items.push(match started {
            StartedItem::Unfinished => {
                self.unfinished = true;
                self.raw = self.keeps_raw.then(|| Item::Unfinished {
                    content: String::new(),
                    tokens: None,
                });
                return Ok(());
            }
            // Kept from here on, so that a message whose stream is lost is sent
            // back as what it was.
            StartedItem::Message { phase } => Item::Message {
                role: Role::Assistant,
                content: Content::Text(String::new()),
                phase,
                status: None,
                tokens: None,
            },
            StartedItem::Reasoning => Item::Reasoning {
                content: String::new(),
                status: None,
                tokens: None,
            },
            StartedItem::FunctionCall {
                call_id,
                name,
                namespace,
            } => {
                if call_id.is_empty() {
                    return Err(AppError::ToolLoop {
                        message: "the model returned a tool call with no `id`".into(),
                    });
                }
                if name.is_empty() {
                    return Err(AppError::ToolLoop {
                        message: format!(
                            "the model returned a tool call (`{call_id}`) with no function name"
                        ),
                    });
                }
                let calls = self
                    .items
                    .iter()
                    .filter(|i| matches!(i, Item::FunctionCall { .. }))
                    .count();
                if calls == tools::MAX_CALLS_PER_ROUND {
                    return Err(crate::too_many_tool_calls());
                }
                Item::FunctionCall {
                    call_id,
                    name,
                    arguments: String::new(),
                    namespace,
                    tokens: None,
                }
            }
        });
        Ok(())
    }

    /// The answer, where the stream gave a whole one.
    pub(crate) fn finish(self) -> Result<ItemsAnswer, AppError> {
        if let Some(e) = self.failure {
            return Err(e);
        }
        let ending = self
            .ending
            .ok_or_else(crate::whole_answer::stream_ended_unfinished)?;
        Ok(ItemsAnswer {
            items: self.items,
            unfinished: self.raw,
            ending,
        })
    }
}

/// Take the header line a model wrote above its answer out of `items`'
/// message at `first`, as it was taken out of what the caller was shown;
/// whether there was one. The message's token lengths go with it.
pub(crate) fn strip_header(items: &mut [Item], first: usize) -> bool {
    let Some(item) = items
        .iter_mut()
        .skip(first)
        .find(|i| matches!(i, Item::Message { .. }))
    else {
        return false;
    };
    let Item::Message {
        content: Content::Text(text),
        tokens,
        ..
    } = item
    else {
        return false;
    };
    let stripped = strip_leading_header(text);
    if stripped.len() == text.len() {
        return false;
    }
    *text = stripped.to_string();
    *tokens = None;
    true
}

#[cfg(test)]
mod tests {
    use eidola_common::items::{Phase, TokenLengths};
    use serde_json::json;

    use super::*;
    use crate::turn_items;

    const W: &str = "a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1";

    fn created(model: &str) -> Value {
        json!({"type": "response.created", "id": "r", "model": model,
            "input_tokens": 9, "cached_tokens": 0})
    }

    fn started(index: u32, item: Value) -> Value {
        json!({"type": "item.started", "index": index, "item": item})
    }

    fn delta(index: u32, text: &str) -> Value {
        json!({"type": "item.delta", "index": index, "delta": text})
    }

    fn closed(index: u32) -> Value {
        json!({"type": "item.done", "index": index})
    }

    fn done(more: Value) -> Value {
        let mut done = json!({"type": "response.done", "status": "completed", "usage": {
            "input_tokens": 9, "cached_tokens": 0, "output_tokens": 4, "reasoning_tokens": 0}});
        for (name, value) in more.as_object().unwrap() {
            done[name] = value.clone();
        }
        done
    }

    fn cut(continuable: bool) -> Value {
        done(
            json!({"status": "incomplete", "reason": "max_output_tokens",
            "continuable": continuable}),
        )
    }

    /// The items `events` come to after `begun`, and how they end.
    fn read(begun: &[Item], events: &[Value]) -> Result<ItemsAnswer, String> {
        let mut reader = Reader::new(begun, "m", 100_000);
        for event in events {
            reader.read(event);
        }
        reader.finish().map_err(|e| e.to_string())
    }

    fn message() -> Value {
        json!({"type": "message"})
    }

    fn incomplete(mut item: Item) -> Item {
        set_incomplete(std::slice::from_mut(&mut item), true);
        item
    }

    #[test]
    fn an_answer_is_held_to_the_model_asked() {
        let other = W.replace('a', "b");
        let tagged = format!("m@sha256:{W}");
        for (asked, model, is) in [
            (tagged.as_str(), tagged.as_str(), true),
            (&tagged, &format!("sha256:{W}"), true),
            (&tagged, &format!("m@sha256:{other}"), false),
            (&tagged, "m", false),
            (W, W, true),
            (W, &other, false),
            ("m", "m", true),
            ("m", &tagged, true),
            ("m", "n", false),
            ("m", W, false),
        ] {
            assert_eq!(answers_for(asked, model), is, "{asked} by {model}");
        }
        let events = [created("n"), done(json!({}))];
        assert!(read(&[], &events).unwrap_err().contains("another model"));
    }

    /// **A message is what its start said it is**, its end not having come: where its
    /// stream is lost, where it goes on with one the request sent, and where the
    /// start says it of one sent without. An end that says it has the last word.
    #[test]
    fn a_message_keeps_the_phase_it_started_with() {
        let phase = |item: &Item| match item {
            Item::Message { phase, .. } => *phase,
            _ => panic!("{item:?}"),
        };
        let aside = || json!({"type": "message", "phase": "commentary"});
        let begun = |phase| {
            incomplete(Item::Message {
                role: Role::Assistant,
                content: Content::Text("So ".into()),
                phase,
                status: None,
                tokens: None,
            })
        };
        let said = Some(Phase::Commentary);
        for (sent, start, want) in [
            (vec![], aside(), said),
            (vec![], message(), None),
            (vec![begun(said)], message(), said),
            (vec![begun(None)], aside(), said),
        ] {
            let mut reader = Reader::new(&sent, "m", 100_000);
            for event in [created("m"), started(0, start), delta(0, "far")] {
                reader.read(&event);
            }
            let kept = reader.dropped();
            assert_eq!(kept.items.len(), 1);
            assert_eq!(phase(&kept.items[0]), want, "{sent:?}");
        }
        let mut last = closed(0);
        last["phase"] = "final_answer".into();
        let events = [
            created("m"),
            started(0, aside()),
            delta(0, "a"),
            last,
            done(json!({})),
        ];
        let answer = read(&[], &events).unwrap();
        assert_eq!(phase(&answer.items[0]), Some(Phase::FinalAnswer));
    }

    #[test]
    fn events_are_read_in_the_order_they_are_written() {
        let m = || created("m");
        let whole = [
            m(),
            started(0, message()),
            delta(0, "a"),
            closed(0),
            done(json!({})),
        ];
        assert_eq!(read(&[], &whole).unwrap().items.len(), 1);
        for (what, events) in [
            ("nothing opened it", whole[1..].to_vec()),
            ("opened twice", vec![m(), m(), done(json!({}))]),
            ("an item left open", [&whole[..3], &whole[4..]].concat()),
            ("another index", vec![m(), started(1, message())]),
            (
                "two open at once",
                vec![m(), started(0, message()), started(1, message())],
            ),
            (
                "text of an item that is not open",
                vec![m(), started(0, message()), delta(1, "a")],
            ),
            (
                "text after its item",
                [&whole[..4], &[delta(0, "b")]].concat(),
            ),
            ("more after the end", [&whole[..], &whole[1..4]].concat()),
            ("no end", whole[..4].to_vec()),
            (
                "no reason",
                vec![m(), done(json!({"status": "incomplete"}))],
            ),
            (
                "an event of another kind",
                vec![m(), json!({"type": "image.done"}), done(json!({}))],
            ),
            (
                "lengths of other items",
                [
                    &whole[..4],
                    &[done(json!({"replay": {"tokens": [null, null]}}))],
                ]
                .concat(),
            ),
        ] {
            let refused = read(&[], &events).expect_err(what);
            assert!(
                refused.contains("could not be read") || what == "no end",
                "{what}"
            );
        }
    }

    #[test]
    fn a_continuation_grows_the_item_it_was_sent() {
        let mut begun = turn_items::message(Role::Assistant, "The moon ");
        set_tokens(
            &mut begun,
            eidola_common::items::TokenLengths::parse("BH".into()),
        );
        let begun = [incomplete(begun)];
        let go_on = |last: Value| {
            let events = [
                created("m"),
                started(0, message()),
                delta(0, "pulls."),
                closed(0),
                last,
            ];
            read(&begun, &events).unwrap()
        };
        // Lengths are of the whole item, or none.
        let whole = go_on(done(json!({"replay": {"tokens": ["BHG"]}})));
        assert!(whole.ending.replays);
        assert_eq!(said(&whole.items[0]), "The moon pulls.");
        assert_eq!(whole.items[0].tokens().unwrap().as_str(), "BHG");
        assert!(!turn_items::is_incomplete(&whole.items[0]));
        let unsaid = go_on(done(json!({})));
        assert!(unsaid.items[0].tokens().is_none() && !unsaid.ending.replays);
        let again = go_on(cut(true));
        assert!(again.ending.resumable && turn_items::is_incomplete(&again.items[0]));
        // An answer that gives nothing more is what it was sent.
        let nothing = read(&begun, &[created("m"), done(json!({}))]).unwrap();
        assert_eq!(nothing.items[0].tokens(), begun[0].tokens());

        let other = [created("m"), started(0, json!({"type": "reasoning"}))];
        assert!(read(&begun, &other).unwrap_err().contains("go on"));
    }

    /// A `replay` gives a length for each item of the answer, so one of
    /// another number is refused, where the answer has none too; and one of
    /// nothing says nothing of the item a continuation was sent with.
    #[test]
    fn a_replay_is_of_the_items_that_came() {
        let begun = [incomplete(turn_items::message(
            Role::Assistant,
            "The moon ",
        ))];
        let replay = |tokens: Value| done(json!({"replay": {"tokens": tokens}}));
        for begun in [&[][..], &begun] {
            let none = read(begun, &[created("m"), replay(json!([]))]).unwrap();
            assert!(!none.ending.replays);
            assert_eq!(none.items.len(), begun.len());
            let of_one = read(begun, &[created("m"), replay(json!(["B"]))]);
            assert!(of_one.unwrap_err().contains("token lengths"));
        }
    }

    /// An index is the sender's number, and may be any.
    #[test]
    fn an_index_past_counting_is_out_of_order() {
        for event in [delta(u32::MAX, "a"), closed(u32::MAX)] {
            let events = [created("m"), started(0, message()), event];
            assert!(read(&[], &events).unwrap_err().contains("out of order"));
        }
        let mut reader = Reader::new(&[], "m", 1_000);
        reader.read(&created("m"));
        reader.next = u32::MAX;
        reader.read(&started(u32::MAX, message()));
        assert!(
            reader
                .failed()
                .unwrap()
                .to_string()
                .contains("out of order")
        );
    }

    fn said(item: &Item) -> &str {
        turn_items::said(item).unwrap()
    }

    #[test]
    fn only_text_the_engine_can_go_on_from_is_resumable() {
        let call = json!({"type": "function_call", "call_id": "c", "name": "n"});
        for (item, continuable, resumable) in [
            (message(), true, true),
            (json!({"type": "reasoning"}), true, true),
            (message(), false, false),
            (call, true, false),
        ] {
            let events = [
                created("m"),
                started(0, item),
                delta(0, "a"),
                closed(0),
                cut(continuable),
            ];
            let answer = read(&[], &events).unwrap();
            assert!(answer.ending.truncated);
            assert_eq!(answer.ending.resumable, resumable);
            assert_eq!(turn_items::is_incomplete(&answer.items[0]), resumable);
        }
    }

    /// The raw text a length left is no part of what is shown or of the items,
    /// which are whole. It is kept beside them as it came, to go on from, unless
    /// the answer is another app's.
    #[test]
    fn an_unfinished_item_is_not_part_of_the_answer() {
        const RAW: &str = "<tool_call>\n<function=f>";
        let call = json!({"type": "function_call", "call_id": "c", "name": "n"});
        for before in [vec![], vec![message()], vec![message(), call]] {
            let mut events = vec![created("m")];
            let at = before.len() as u32;
            for (i, item) in (0..).zip(&before) {
                events.extend([started(i, item.clone()), delta(i, "{}"), closed(i)]);
            }
            events.extend([
                started(at, json!({"type": "unfinished"})),
                delta(at, RAW),
                closed(at),
            ]);
            let mut lengths = vec![json!("C"); before.len()];
            lengths.push(json!("L"));
            let mut end = cut(true);
            end["replay"] = json!({"tokens": lengths});
            events.push(end);

            let mut reader = Reader::new(&[], "m", 1_000);
            for event in &events {
                if let Some(Shown::Content(text) | Shown::Reasoning(text)) = reader.read(event) {
                    assert_eq!(text, "{}");
                }
            }
            let answer = reader.finish().unwrap();
            assert_eq!(answer.items.len(), before.len());
            assert!(!format!("{:?}", answer.items).contains("tool_call"));
            assert!(!answer.items.iter().any(turn_items::is_incomplete));
            assert!(answer.items.iter().all(|item| item.tokens().is_some()));
            let ending = answer.ending;
            assert!(ending.truncated && ending.unfinished);
            assert!(ending.resumable && ending.replays);
            assert_eq!(answer.unfinished, Some(raw(RAW, Some("L"))));

            // Not where it says that it cannot be, or does not say.
            let mut unsaid = cut(true);
            unsaid.as_object_mut().unwrap().remove("continuable");
            for end in [cut(false), unsaid] {
                let events = [&events[..events.len() - 1], &[end]].concat();
                assert!(!read(&[], &events).unwrap().ending.resumable);
            }

            #[cfg(feature = "desktop")]
            {
                let mut reader = Reader::verbatim(&[], "m", 1_000);
                for event in &events {
                    reader.read(event);
                }
                let answer = reader.finish().unwrap();
                assert!(answer.unfinished.is_none());
                assert!(answer.items.iter().all(|item| item.tokens().is_none()));
                let ending = answer.ending;
                assert!(ending.unfinished && !ending.resumable && !ending.replays);
            }

            // It is the last item, of an answer a length ended.
            let end = events.len() - 1;
            let whole = [&events[..end], &[done(json!({}))]].concat();
            assert!(read(&[], &whole).is_err());
            let more = [&events[..end], &[started(at + 1, message())]].concat();
            assert!(read(&[], &more).unwrap_err().contains("out of order"));
        }
    }

    fn raw(content: &str, lengths: Option<&str>) -> Item {
        Item::Unfinished {
            content: content.into(),
            tokens: lengths.map(|l| TokenLengths::parse(l.into()).unwrap()),
        }
    }

    /// Whatever the first item of an answer is, it takes the place of the
    /// unfinished one the request ended with. The items before that are kept,
    /// and the lengths of the last of them, which can reach into its text, only
    /// where the whole answer comes with its own.
    #[test]
    fn an_answer_takes_the_place_of_an_unfinished_item() {
        let mut before = turn_items::message(Role::Assistant, "One.");
        set_tokens(&mut before, TokenLengths::parse("BH".into()));
        let begun = [before.clone(), raw("<tool_call>", Some("L"))];
        let call = json!({"type": "function_call", "call_id": "c", "name": "n"});
        for item in [message(), json!({"type": "reasoning"}), call] {
            for replays in [true, false] {
                let mut end = done(json!({}));
                if replays {
                    end["replay"] = json!({"tokens": ["C"]});
                }
                let events = [
                    created("m"),
                    started(0, item.clone()),
                    delta(0, "{}"),
                    closed(0),
                    end,
                ];
                let answer = read(&begun, &events).unwrap();
                assert_eq!(answer.items.len(), 2);
                assert_eq!(said(&answer.items[0]), "One.");
                assert_eq!(answer.items[0].tokens().is_some(), replays);
                assert_eq!(answer.items[1].tokens().is_some(), replays);
                assert_eq!(answer.unfinished, None);
                assert_eq!(answer.ending.replays, replays);
            }
        }
        // It can be cut off in turn.
        let events = [
            created("m"),
            started(0, json!({"type": "unfinished"})),
            delta(0, "<tool_call>\n"),
            closed(0),
            cut(true),
        ];
        let answer = read(&begun, &events).unwrap();
        assert_eq!(answer.items.len(), 1);
        assert_eq!(answer.unfinished, Some(raw("<tool_call>\n", None)));
        assert!(answer.ending.resumable);
    }

    /// An answer lost while it takes the place of an unfinished item goes on
    /// from that item until something that can be relied on has come, and then
    /// never again.
    #[test]
    fn a_lost_answer_gives_its_unfinished_item_up_for_text() {
        let call = |id: &str| json!({"type": "function_call", "call_id": id, "name": "n"});
        let calls = [
            Item::FunctionCall {
                call_id: "a".into(),
                name: "n".into(),
                arguments: "{}".into(),
                namespace: None,
                tokens: None,
            },
            raw("<tool_call>", None),
        ];
        // How many items are kept after each event, the calls before the cut
        // among them.
        let events = [
            (created("m"), 1),
            (started(0, call("b")), 1),
            (delta(0, "{}"), 1),
            (closed(0), 1),
            (started(1, message()), 1),
            (delta(1, "So then."), 3),
            (closed(1), 3),
            (started(2, call("c")), 3),
        ];
        for lost in 1..=events.len() {
            let mut reader = Reader::new(&calls, "m", 100_000);
            for (event, _) in &events[..lost] {
                reader.read(event);
            }
            let kept = reader.dropped();
            let expected = events[lost - 1].1;
            assert_eq!(kept.items.len(), expected, "lost after {lost}");
            assert_eq!(
                kept.unfinished.is_some(),
                expected == 1,
                "lost after {lost}"
            );
            assert!(kept.exact);
        }
    }

    /// An answer that said it can no longer be continued is not, whatever its
    /// end says; the event is one of an open answer, and comes once.
    #[test]
    fn a_notice_that_it_cannot_be_continued_holds_to_the_end() {
        let notice = || json!({"type": "response.not_continuable"});
        let whole = [
            created("m"),
            started(0, message()),
            delta(0, "a"),
            closed(0),
            cut(true),
        ];
        assert!(read(&[], &whole).unwrap().ending.resumable);
        for at in 1..whole.len() {
            let events = [&whole[..at], &[notice()], &whole[at..]].concat();
            let answer = read(&[], &events).unwrap();
            assert!(answer.ending.truncated && !answer.ending.resumable, "{at}");
            assert_eq!(said(&answer.items[0]), "a");
            let twice = [&events[..], &[notice()]].concat();
            assert!(read(&[], &twice).unwrap_err().contains("out of order"));
        }
        let first = [&[notice()], &whole[..]].concat();
        assert!(read(&[], &first).unwrap_err().contains("out of order"));
    }

    /// Wherever its stream is lost, an answer keeps its text up to there or up
    /// to where it said that it can no longer be continued, whichever is first,
    /// and nothing that no text came after; and what it went on from is kept
    /// whole, its lengths with it while it has not grown.
    #[test]
    fn a_lost_answer_keeps_the_text_that_can_be_relied_on() {
        let mut begun = turn_items::message(Role::Assistant, "The moon ");
        set_tokens(
            &mut begun,
            eidola_common::items::TokenLengths::parse("BH".into()),
        );
        let begun = [incomplete(begun)];
        let call = json!({"type": "function_call", "call_id": "c", "name": "n"});
        let events = [
            (created("m"), ""),
            (started(0, message()), ""),
            (delta(0, "pulls "), "pulls "),
            (delta(0, "the sea."), "pulls the sea."),
            (closed(0), "pulls the sea."),
            (started(1, call), "pulls the sea."),
            (delta(1, "{}"), "pulls the sea."),
            (closed(1), "pulls the sea."),
            (started(2, message()), "pulls the sea."),
            (delta(2, "So."), "pulls the sea.So."),
        ];
        let notice = json!({"type": "response.not_continuable"});
        for lost in 1..=events.len() {
            // `0` for an answer that never said so.
            for noticed in 0..=lost {
                let mut reader = Reader::new(&begun, "m", 100_000);
                let mut live = Live::default();
                for (i, (event, _)) in events[..lost].iter().enumerate() {
                    if let Some(shown) = reader.read(event) {
                        live.show(&shown);
                    }
                    if i + 1 == noticed {
                        assert_eq!(reader.read(&notice), None);
                    }
                }
                let at = format!("lost after {lost}, noticed after {noticed}");
                assert!(reader.can_drop(), "{at}");
                let kept = reader.dropped();
                let expected = events[if noticed == 0 { lost } else { noticed } - 1].1;
                assert_eq!(kept.content, expected, "{at}");
                assert_eq!((kept.exact, kept.input_tokens), (true, 9), "{at}");
                assert_eq!(kept.started, lost > 1, "{at}");
                assert_eq!(said(&kept.items[0]).find("The moon "), Some(0), "{at}");
                assert!(said(kept.items.last().unwrap()).len() > 2, "{at}");
                let grown = !expected.is_empty();
                assert_eq!(kept.items[0].tokens().is_none(), grown, "{at}");
                let ((content, reasoning), held_back) = live.correct(&kept);
                let mut shown = live.content.clone();
                shown.truncate(shown.len() - content);
                assert_eq!((shown.as_str(), reasoning), (expected, 0), "{at}");
                assert_eq!(held_back, [None, None], "{at}");
            }
        }
        // One that said nothing at all, or ended, was not lost under way.
        assert!(!Reader::new(&[], "m", 100).can_drop());
        let mut whole = Reader::new(&[], "m", 100);
        for event in [created("m"), done(json!({}))] {
            whole.read(&event);
        }
        assert!(!whole.can_drop());
    }

    #[test]
    fn a_round_of_more_calls_than_run_is_refused() {
        let calls = |n: usize| {
            let mut events = vec![created("m")];
            for i in 0..n {
                let item =
                    json!({"type": "function_call", "call_id": format!("c{i}"), "name": "n"});
                events.extend([started(i as u32, item), closed(i as u32)]);
            }
            events.push(done(json!({})));
            read(&[], &events)
        };
        assert!(calls(tools::MAX_CALLS_PER_ROUND).is_ok());
        assert!(calls(tools::MAX_CALLS_PER_ROUND + 1).is_err());
        for (id, name) in [("", "n"), ("c", "")] {
            let item = json!({"type": "function_call", "call_id": id, "name": name});
            assert!(read(&[], &[created("m"), started(0, item)]).is_err());
        }
    }

    /// The header line a model copies is taken from its first message only,
    /// from what is shown and what is kept alike, and that message's lengths
    /// with it.
    #[test]
    fn a_copied_header_goes_from_the_first_message() {
        let header = "#abcdefg · Gemma · 2026-01-02T03:04:05Z\n\n";
        let events = [
            created("m"),
            started(0, message()),
            delta(0, header),
            delta(0, "Hi."),
            closed(0),
            started(1, message()),
            delta(1, header),
            closed(1),
            done(json!({"replay": {"tokens": ["BC", "BD"]}})),
        ];
        let mut reader = Reader::new(&[], "m", 1_000);
        let mut shown = String::new();
        for event in &events {
            if let Some(Shown::Content(text)) = reader.read(event) {
                shown.push_str(&text);
            }
        }
        let mut items = reader.finish().unwrap().items;
        assert!(strip_header(&mut items, 0));
        assert_eq!(said(&items[0]), "Hi.");
        assert!(items[0].tokens().is_none() && items[1].tokens().is_some());
        assert_eq!(shown, format!("Hi.{header}"));
        assert!(!strip_header(&mut items, 0));
    }

    #[test]
    fn nothing_is_kept_past_the_ceiling() {
        let mut reader = Reader::new(&[], "m", 10);
        for event in [
            created("m"),
            started(0, message()),
            delta(0, &"a".repeat(64)),
        ] {
            assert_eq!(reader.read(&event), None);
        }
        assert!(reader.past_ceiling());
    }
}
