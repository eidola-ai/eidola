//! Whether an answer, sent back, is the tokens it was generated in.
//!
//! When an answer to `POST /v1/responses` ends, its items are rendered back as the one
//! assistant message they are and compared with the ids the engine computed
//! (`eidola_engine_chat::replay`). Where they match, `response.done` carries `replay`:
//! what to send back with the items so that the next prompt repeats those ids, and a
//! prefix cache that holds them still does. Where anything differs there is none, and
//! the client sends the answer as its text.
//!
//! An answer that can be continued is checked as it is sent back to be, its last item
//! open-ended ([`SentBack`]): a format may write a message that ended otherwise than the
//! model wrote it. So is one whose last item is unfinished, which is never sent back any
//! other way.
//!
//! An answer that went on from an unfinished item is checked with the items of its turn
//! before that one, which a later request has too: they must come back as well, in the
//! lengths this request sent them with.
//!
//! Muse Glimmer 1.5's answer is checked as the items it is
//! (`eidola_engine_chat::muse::Answered`), an unfinished one among them.
//!
//! **The check is never in the way.** It starts once the engine has finished the request,
//! whose seat and KV are then another's, and runs on the blocking pool, at most
//! [`CONCURRENT_CHECKS`] at once, while the answer's frames go on being written. The
//! request keeps its admission permit, which is what bounds its memory, until its
//! response ends, as every response does. An
//! answer that is not checked within [`CHECK_LIMIT`], or whose check is refused, fails
//! or panics, ends as it would have without `replay`. Dropping a [`Check`] (its client
//! has gone) ends the wait for a turn at once, and the work at the next run of text.
//!
//! **Nor does it outlive what it is counted by**: a check holds the request's permit with
//! the answer, and lets go of the answer first. So a check that its response no longer
//! waits for still counts against `MAX_REQUESTS`, for as long as it holds anything.
//!
//! Its work follows the answer's length and its tools', never the prompt's: what it
//! renders is a question of one letter, and the answer.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use eidola_common::engine_protocol::ContinueField;
use eidola_common::items::events::Replay;
use eidola_common::items::{Content, Item, TokenLengths};
use eidola_engine_chat::json::Json;
use eidola_engine_chat::muse::Answered;
use eidola_engine_chat::replay::{Codec, Lengths, Slot, last_turn, sampled_lengths};
use tokio::sync::{Semaphore, oneshot};
use tokio::time::Instant;

use crate::items::{AnswerOf, chat_messages, chat_tools, item_lengths, nothing_said, slots};
use crate::model::{Codec as ModelCodec, LoadedModel};
use crate::pipeline::{self, RenderedAnswer};
use crate::worker::Permit;

/// How long an answer that has ended waits for its check.
pub const CHECK_LIMIT: Duration = Duration::from_secs(1);

/// The most checks that run at once. The rest wait their turn within
/// [`CHECK_LIMIT`]: as many answers ending together take no more of the machine's
/// cores, which the engine's own thread and every stream's share.
pub const CONCURRENT_CHECKS: usize = 4;

/// The most text an answer that is checked has, per token it was generated in: what the
/// check holds is a few copies of it, within what a live request reserves for its
/// output (`engine_deployment::live_request_bytes`). Ordinary text is four or five bytes
/// a token.
pub const CHECKED_BYTES_PER_TOKEN: usize = 32;

/// How an answer's items are sent back in the request its `replay` is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SentBack {
    /// As an answer that ended, whatever ended it.
    Ended,
    /// The last one `incomplete`, for the request to continue.
    ToContinue,
}

impl SentBack {
    /// The field the prompt ends in, `None` where it ends after the answer. `Err` for an
    /// answer whose last item no request continues.
    fn continuation(self, items: &[Item]) -> Result<Option<ContinueField>, NotContinued> {
        match (self, items.last()) {
            (_, Some(Item::Unfinished { .. })) | (SentBack::Ended, _) => Ok(None),
            (SentBack::ToContinue, Some(Item::Message { .. })) => Ok(Some(ContinueField::Content)),
            (SentBack::ToContinue, Some(Item::Reasoning { .. })) => {
                Ok(Some(ContinueField::ReasoningContent))
            }
            (SentBack::ToContinue, _) => Err(NotContinued),
        }
    }
}

struct NotContinued;

/// What a request keeps for its answer's check.
pub struct Checked {
    request: AnswerOf,
    sampled: Sampled,
}

/// An answer as it was generated.
enum Sampled {
    /// As the one assistant message it is.
    Turn {
        /// The prompt's last turn, which the answer continues (its generation header, or
        /// for a continuation the message so far), and the ids sampled.
        turn: Vec<u32>,
        /// How many of them are the prompt's.
        prompt: usize,
    },
    /// As items.
    Items(Answered),
}

impl Checked {
    /// For an answer to `prompt`, the ids `request` was rendered to. `None` for one that
    /// will not be checked.
    pub fn new(model: &LoadedModel, request: AnswerOf, prompt: &[u32]) -> Option<Checked> {
        let start = match model.codec() {
            ModelCodec::Text { tokenizer, .. } => last_turn(&**tokenizer, prompt),
            ModelCodec::Qwen4(tokenizer) => last_turn(&**tokenizer, prompt),
            ModelCodec::Muse(tokenizer) => {
                return Some(Checked {
                    request,
                    sampled: Sampled::Items(Answered::to(tokenizer, prompt)),
                });
            }
        }?;
        request.tools.is_ok().then(|| Checked {
            request,
            sampled: Sampled::Turn {
                turn: prompt[start..].to_vec(),
                prompt: prompt.len() - start,
            },
        })
    }

    /// The next ids the answer was generated in, its end-of-sequence included.
    pub fn sampled(&mut self, ids: &[u32]) {
        match &mut self.sampled {
            Sampled::Turn { turn, .. } => turn.extend_from_slice(ids),
            Sampled::Items(answered) => answered.sampled(ids),
        }
    }

    /// The `replay` of the answer, given out as `items`, for the request that has them as
    /// `sent_back` says.
    pub fn replay(
        self,
        model: &LoadedModel,
        items: Vec<Item>,
        sent_back: SentBack,
        cancelled: &dyn Fn() -> bool,
    ) -> Option<Replay> {
        let Checked { request, sampled } = self;
        let text: usize = items.iter().map(text_bytes).sum();
        let tokens = match &sampled {
            Sampled::Turn { turn, .. } => turn.len(),
            Sampled::Items(answered) => answered.len(),
        };
        if text > CHECKED_BYTES_PER_TOKEN * (tokens + 1024) {
            return None;
        }
        let (turn, prompt) = match sampled {
            Sampled::Turn { turn, prompt } => (turn, prompt),
            Sampled::Items(answered) => {
                let ModelCodec::Muse(tokenizer) = model.codec() else {
                    return None;
                };
                let tokens = answered.lengths(tokenizer, &items, cancelled).ok()??;
                return Some(Replay { tokens });
            }
        };
        let continuation = sent_back.continuation(&items).ok()?;
        // A continued message's reasoning is not among them: it is the prompt's, which is
        // not compared. All of a turn with an unfinished item is.
        let (mut items, before, prompt) = match request.before {
            Some(mut turn) => {
                let count = turn.len();
                turn.extend(items);
                (turn, count, 0)
            }
            None => (items, 0, prompt),
        };
        let slots = slots(&items);
        let mut messages = chat_messages(&items);
        let unfinished = match items.pop_if(|item| matches!(item, Item::Unfinished { .. })) {
            Some(Item::Unfinished { content, .. }) => Some(content),
            _ => None,
        };
        if unfinished.is_some() && messages.is_empty() {
            messages.push(nothing_said());
        }
        // More than one message is an order no prompt format writes as one turn.
        if messages.len() != 1 {
            return None;
        }
        let sent: Vec<Option<TokenLengths>> = items[..before.min(items.len())]
            .iter()
            .map(|item| item.tokens().cloned())
            .collect();
        drop(items);
        let question = Json::Object(vec![
            ("role".to_string(), Json::Str("user".to_string())),
            ("content".to_string(), Json::Str("q".to_string())),
        ]);
        messages.insert(0, question);
        let tools = match request.tools.ok()? {
            Some(tools) => Some(chat_tools(&tools).ok()?),
            None => None,
        };
        let rendered = pipeline::render_answer(
            model,
            Json::Array(messages),
            tools,
            request.reasoning_effort,
            continuation,
            unfinished.as_deref(),
        )
        .ok()?;
        let lengths = match (model.codec(), rendered) {
            (ModelCodec::Text { tokenizer, .. }, RenderedAnswer::Text(rendered)) => {
                lengths(&**tokenizer, &rendered, &turn, prompt, cancelled)
            }
            (ModelCodec::Qwen4(tokenizer), RenderedAnswer::Qwen4(rendered)) => {
                lengths(&**tokenizer, &rendered, &turn, prompt, cancelled)
            }
            _ => None,
        }?;
        let mut tokens = item_lengths(&slots, lengths)?;
        // Nothing tells the client of lengths its own items lack.
        let differs = |(sent, found): (&Option<_>, &Option<_>)| found.is_some() && sent != found;
        if sent.iter().zip(&tokens).any(differs) {
            return None;
        }
        Some(Replay {
            tokens: tokens.split_off(before),
        })
    }
}

fn text_bytes(item: &Item) -> usize {
    match item {
        Item::Message { content, .. } => match content {
            Content::Text(text) => text.len(),
            Content::Parts(parts) => parts.iter().map(|part| part.text.len()).sum(),
        },
        Item::Reasoning { content, .. } | Item::Unfinished { content, .. } => content.len(),
        Item::FunctionCall {
            name, arguments, ..
        } => name.len() + arguments.len(),
        Item::FunctionCallOutput { .. } => 0,
    }
}

fn lengths<C: Codec>(
    codec: &C,
    rendered: &C::Prompt,
    turn: &[u32],
    prompt: usize,
    cancelled: &dyn Fn() -> bool,
) -> Option<Vec<(Slot, Lengths)>> {
    sampled_lengths(codec, rendered, turn, prompt, cancelled)
        .ok()
        .flatten()
}

/// A check under way.
pub struct Check {
    found: oneshot::Receiver<Option<Replay>>,
    until: Instant,
    cancelled: Arc<AtomicBool>,
}

impl Check {
    /// Runs `work`, which is told when nothing waits for it any more, on the blocking
    /// pool once one of `slots` is free. `permit` is the request's, held until `work` is
    /// over or dropped.
    pub fn start(
        slots: Arc<Semaphore>,
        permit: Arc<Permit>,
        work: impl FnOnce(&dyn Fn() -> bool) -> Option<Replay> + Send + 'static,
    ) -> Check {
        let (mut found, receiver) = oneshot::channel();
        let cancelled = Arc::new(AtomicBool::new(false));
        let until = Instant::now() + CHECK_LIMIT;
        let told = cancelled.clone();
        tokio::spawn(async move {
            // Locals are dropped last first: the answer, then the permit.
            let permit = permit;
            let work = work;
            // What is waiting for a slot holds the answer and nothing else, until then.
            let slot = tokio::select! {
                biased;
                () = found.closed() => return,
                slot = tokio::time::timeout_at(until, slots.acquire_owned()) => match slot {
                    Ok(Ok(slot)) => slot,
                    _ => return,
                },
            };
            tokio::task::spawn_blocking(move || {
                let _permit = permit;
                let _slot = slot;
                let work = work;
                let cancelled = || told.load(Ordering::Relaxed);
                if !cancelled() {
                    let _ = found.send(work(&cancelled));
                }
            });
        });
        Check {
            found: receiver,
            until,
            cancelled,
        }
    }

    /// The check's answer, or `None` while it still has time. A check that failed, or
    /// ran out of it, found no replay.
    pub fn poll(&mut self, now: Instant) -> Option<Option<Replay>> {
        use oneshot::error::TryRecvError;
        match self.found.try_recv() {
            Ok(found) => Some(found),
            Err(TryRecvError::Closed) => Some(None),
            Err(TryRecvError::Empty) if now < self.until => None,
            Err(TryRecvError::Empty) => {
                self.cancelled.store(true, Ordering::Relaxed);
                Some(None)
            }
        }
    }
}

impl Drop for Check {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::worker::{Admission, Refused};

    fn slots(free: usize) -> Arc<Semaphore> {
        Arc::new(Semaphore::new(free))
    }

    /// A permit of a node that admits one request.
    fn permit() -> Arc<Permit> {
        Arc::new(Admission::new(1).try_acquire().unwrap())
    }

    async fn found(check: &mut Check) -> Option<Replay> {
        loop {
            if let Some(found) = check.poll(Instant::now()) {
                return found;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    }

    #[tokio::test]
    async fn a_check_answers_once_it_has_run() {
        let replay = Replay { tokens: vec![None] };
        let given = replay.clone();
        let slots = slots(1);
        let mut check = Check::start(slots.clone(), permit(), move |_| Some(given));
        assert_eq!(found(&mut check).await, Some(replay));
        // The slot is the next check's.
        let mut next = Check::start(slots, permit(), |_| None);
        assert_eq!(found(&mut next).await, None);
    }

    /// A check that panics is one that found nothing, at once, and gives its slot back.
    #[tokio::test]
    async fn a_check_that_panics_finds_nothing() {
        let slots = slots(1);
        let start = Instant::now();
        let mut check = Check::start(slots.clone(), permit(), |_| panic!("a check's own"));
        assert_eq!(found(&mut check).await, None);
        assert!(start.elapsed() < CHECK_LIMIT);
        drop(slots.acquire().await.unwrap());
    }

    /// Past its limit a check is over, whatever it still does, and is told to stop.
    #[tokio::test]
    async fn a_check_past_its_limit_is_over_and_told() {
        let (told, stopped) = std::sync::mpsc::channel();
        let (starts, started) = oneshot::channel();
        let mut check = Check::start(slots(1), permit(), move |cancelled| {
            starts.send(()).unwrap();
            while !cancelled() {
                std::thread::sleep(Duration::from_millis(1));
            }
            told.send(()).unwrap();
            Some(Replay { tokens: Vec::new() })
        });
        started.await.unwrap();
        assert_eq!(check.poll(check.until - Duration::from_millis(1)), None);
        assert_eq!(check.poll(check.until), Some(None));
        stopped
            .recv_timeout(Duration::from_secs(5))
            .expect("the work ended");
    }

    /// A client that leaves while its answer is checked ends the work.
    #[tokio::test]
    async fn a_check_whose_client_leaves_is_told() {
        let (told, stopped) = std::sync::mpsc::channel();
        let (starts, started) = oneshot::channel();
        let check = Check::start(slots(1), permit(), move |cancelled| {
            starts.send(()).unwrap();
            let until = std::time::Instant::now() + Duration::from_secs(5);
            while !cancelled() && std::time::Instant::now() < until {
                std::thread::sleep(Duration::from_millis(1));
            }
            told.send(cancelled()).unwrap();
            None
        });
        started.await.unwrap();
        drop(check);
        assert_eq!(stopped.recv_timeout(Duration::from_secs(10)), Ok(true));
    }

    /// One that never had a slot, and one whose client left while it waited, do no work.
    #[tokio::test]
    async fn a_check_without_a_slot_does_nothing() {
        let slots = slots(1);
        let held = slots.clone().acquire_owned().await.unwrap();
        let mut waits = Check::start(slots.clone(), permit(), |_| unreachable!("it has no slot"));
        let left = Check::start(slots.clone(), permit(), |_| unreachable!("its client left"));
        drop(left);
        assert_eq!(found(&mut waits).await, None);
        drop(held);
        tokio::task::yield_now().await;
        drop(slots.acquire().await.unwrap());
    }

    /// An answer, and whether the node still counted its request when it was let go of.
    struct Answer(Arc<Admission>, std::sync::mpsc::Sender<u32>);

    impl Drop for Answer {
        fn drop(&mut self) {
            self.1.send(self.0.in_flight()).unwrap();
        }
    }

    /// Resolves once `node` admits a request, within `limit`.
    async fn admits(node: &Arc<Admission>, limit: Duration) {
        tokio::time::timeout(limit, async {
            while node.try_acquire().is_err() {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("the node admits another request");
    }

    /// **A node never holds more answers than it admits requests.** A check whose client
    /// has left while it waits for a turn lets go of the answer and then of the permit,
    /// at once and not at the limit.
    #[tokio::test]
    async fn a_waiting_check_whose_client_leaves_holds_the_permit_until_its_answer_is_gone() {
        let node = Admission::new(1);
        let permit = Arc::new(node.try_acquire().unwrap());
        let slots = slots(1);
        let _busy = slots.clone().acquire_owned().await.unwrap();
        let (gone, went) = std::sync::mpsc::channel();
        let answer = Answer(node.clone(), gone);
        let start = Instant::now();
        let check = Check::start(slots, permit, move |_| {
            let _answer = &answer;
            unreachable!("it has no slot")
        });
        tokio::task::yield_now().await;
        // Its response has let go of the permit; the check has not.
        assert_eq!(node.try_acquire().unwrap_err(), Refused::Full);
        drop(check);
        admits(&node, CHECK_LIMIT).await;
        assert!(start.elapsed() < CHECK_LIMIT, "{:?}", start.elapsed());
        assert_eq!(went.try_recv(), Ok(1), "the answer goes before the permit");
    }

    /// A check still running when its response has stopped waiting counts as the request
    /// until it ends, and no longer.
    #[tokio::test]
    async fn a_check_that_outlives_its_response_holds_the_permit_until_it_ends() {
        let node = Admission::new(1);
        let permit = Arc::new(node.try_acquire().unwrap());
        let (gone, went) = std::sync::mpsc::channel();
        let (finish, finished) = std::sync::mpsc::channel::<()>();
        let (starts, started) = oneshot::channel();
        let answer = Answer(node.clone(), gone);
        let mut check = Check::start(slots(1), permit, move |_| {
            let _answer = &answer;
            starts.send(()).unwrap();
            finished.recv().unwrap();
            None
        });
        started.await.unwrap();
        assert_eq!(check.poll(check.until), Some(None));
        drop(check);
        assert_eq!(node.try_acquire().unwrap_err(), Refused::Full);
        assert!(went.try_recv().is_err());
        finish.send(()).unwrap();
        admits(&node, Duration::from_secs(5)).await;
        assert_eq!(went.try_recv(), Ok(1), "the answer goes before the permit");
    }
}
