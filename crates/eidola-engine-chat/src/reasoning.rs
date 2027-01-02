//! Separates `<think>…</think>` reasoning from visible content, for the
//! formats that write it so (MiMo-V2.6 and Qwen3.8; DeepSeek-V4.1's splitter
//! is [`crate::deepseek::output`]'s), and the [`ReasoningDelta`] every
//! format's splitter yields.
//!
//! With thinking enabled the prompt ends inside the assistant turn's opening
//! (MiMo's `<|im_start|>assistant\n`, after which the model opens `<think>`
//! itself; Qwen3.8's `<|im_start|>assistant\n<think>\n`). The parser starts
//! in reasoning mode:
//!
//! - Leading `<think>` tags are removed (repeated ones too).
//! - Reasoning ends at the first `</think>` (dropped) or, with tools, the first
//!   `<tool_call>` (kept, as the start of the content), whichever comes
//!   first. A `<tool_call>` opening before `</think>` is how the model
//!   sometimes starts calling a tool without closing its reasoning.
//! - Everything after that is content, verbatim (including any later
//!   `<think>` or `</think>` text).
//! - If the output ends inside reasoning, all of it is reasoning.
//!
//! With thinking disabled (`enable_thinking=false`, where the prompt already
//! ends with an empty reasoning block), everything is content.
//!
//! A continued message's prompt ends where its generation stopped
//! ([`crate::mimo::ChatTemplate::render`]), so its output starts in the
//! same place ([`ReasoningParser::resuming`]): inside an open reasoning block,
//! where it is reasoning until `</think>` or `<tool_call>` exactly as above but
//! with no leading tag to remove, or inside the answer, where everything is
//! content.
//!
//! Streaming yields the same split for any chunking: only a suffix that could
//! still become `</think>` or `<tool_call>` (or, at the start, `<think>`) is
//! held back.
//!
//! Each splitter also says how far into its text the reasoning reaches
//! ([`ReasoningExtent`]), from which [`ReasoningTokens`] counts the completion
//! tokens spent reasoning: `usage.completion_tokens_details.reasoning_tokens`.

use std::collections::VecDeque;
use std::ops::Range;

use crate::tool_call::partial_suffix;

/// Reasoning and content produced by one step.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReasoningDelta {
    pub reasoning: String,
    pub content: String,
}

/// How far into the text fed to a splitter its reasoning reaches, in bytes of
/// that text: the delimiters it removes (`<think>`, `</think>`) are part of the
/// reasoning, and a tool-call opening that ends it is not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReasoningExtent {
    /// The reasoning is still open: at least the first `n` bytes are in it,
    /// and where it ends is not known yet. Once the stream has finished, all
    /// of it is.
    AtLeast(usize),
    /// The reasoning ended where byte `n` begins: the bytes before it are in
    /// it, and none after. `Ended(0)` when the output never reasons.
    Ended(usize),
}

/// **Counts the completion tokens spent reasoning.** A token counts when the
/// text it completes lies wholly inside the reasoning ([`ReasoningExtent`]),
/// its delimiters included; a token that completes no text (the first bytes of
/// a character, a skipped special token, the end-of-sequence token) counts
/// when the next byte of text is still inside it. So any token carrying a byte
/// of a tool-call opening, or of the answer, is never reasoning; and when the
/// output ends inside the reasoning (an end-of-sequence token, a stop
/// sequence, or a cut by the token limit or memory), every token is.
///
/// Fed each token's place in the text as it is sampled ([`Self::sampled`]) and
/// the splitter's extent as it moves ([`Self::settle`], [`Self::finish`]), it
/// counts a token as soon as its place is known: the running count never
/// decreases, never passes the tokens fed, and is exact once finished. Holds
/// one entry per distinct place still undecided, which only text a splitter or
/// a stop-sequence matcher is holding back can leave undecided.
#[derive(Clone, Debug, Default)]
pub struct ReasoningTokens {
    counted: u32,
    /// Undecided tokens: the byte each is placed at (the last of its text, or
    /// the next to come for one that completed none), and how many are placed
    /// there, in order.
    pending: VecDeque<(usize, u32)>,
    /// Where the reasoning ended, once it has.
    ended: Option<usize>,
}

impl ReasoningTokens {
    /// One more sampled token, which completed the bytes `text` of the text
    /// fed to the splitter (empty when it completed none, at the byte the next
    /// text will start).
    pub fn sampled(&mut self, text: Range<usize>) {
        let at = if text.is_empty() {
            text.start
        } else {
            text.end - 1
        };
        match self.ended {
            Some(end) => self.counted += u32::from(at < end),
            None => match self.pending.back_mut() {
                Some((last, n)) if *last == at => *n += 1,
                _ => self.pending.push_back((at, 1)),
            },
        }
    }

    /// Counts the tokens the splitter's `extent` now decides.
    pub fn settle(&mut self, extent: ReasoningExtent) {
        let (inside, ended) = match extent {
            ReasoningExtent::AtLeast(n) => (n, false),
            ReasoningExtent::Ended(n) => (n, true),
        };
        while let Some(&(at, n)) = self.pending.front()
            && at < inside
        {
            self.counted += n;
            self.pending.pop_front();
        }
        if ended {
            self.pending.clear();
            self.ended = Some(inside);
        }
    }

    /// The output has ended, with the splitter (itself finished) at `extent`:
    /// every token still undecided is inside the reasoning unless it ended.
    pub fn finish(&mut self, extent: ReasoningExtent) {
        self.settle(extent);
        self.counted += self.pending.drain(..).map(|(_, n)| n).sum::<u32>();
    }

    /// The tokens counted so far.
    pub fn count(&self) -> u32 {
        self.counted
    }
}

const THINK_START: &str = "<think>";
const THINK_END: &str = "</think>";
const TOOL_CALL_START: &str = "<tool_call>";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    /// Before the first non-`<think>` text.
    Start,
    Reasoning,
    Content,
}

/// Streaming reasoning splitter.
#[derive(Clone, Debug)]
pub struct ReasoningParser {
    mode: Mode,
    held: String,
    tools_enabled: bool,
    /// Bytes fed in.
    fed: usize,
    /// In content, where in the text fed the reasoning ended.
    ended: usize,
    /// Leading `<think>` tags removed.
    opened: usize,
}

impl ReasoningParser {
    pub fn new(thinking_enabled: bool) -> ReasoningParser {
        ReasoningParser {
            mode: if thinking_enabled {
                Mode::Start
            } else {
                Mode::Content
            },
            held: String::new(),
            tools_enabled: true,
            fed: 0,
            ended: 0,
            opened: 0,
        }
    }

    /// A splitter for the output of a continued message, which starts where
    /// the prompt left off: inside the reasoning block (`in_reasoning`), so a
    /// leading `<think>` is reasoning text rather than a tag and the first
    /// `</think>` ends the reasoning; or in the answer, where everything is
    /// content.
    pub fn resuming(in_reasoning: bool) -> ReasoningParser {
        ReasoningParser {
            mode: if in_reasoning {
                Mode::Reasoning
            } else {
                Mode::Content
            },
            held: String::new(),
            tools_enabled: true,
            fed: 0,
            ended: 0,
            opened: 0,
        }
    }

    /// How far into the text fed the reasoning reaches.
    pub fn extent(&self) -> ReasoningExtent {
        match self.mode {
            Mode::Content => ReasoningExtent::Ended(self.ended),
            Mode::Start | Mode::Reasoning => ReasoningExtent::AtLeast(self.fed - self.held.len()),
        }
    }

    /// How many leading `<think>` tags were removed.
    pub fn opened(&self) -> usize {
        self.opened
    }

    /// Whether the splitter is inside the reasoning — past any leading `<think>`
    /// and before its end: the mode [`ReasoningParser::resuming`] starts a
    /// continued reasoning in.
    pub fn in_reasoning(&self) -> bool {
        self.mode == Mode::Reasoning
    }

    /// Whether reasoning has ended (or never applied).
    pub fn in_content(&self) -> bool {
        self.mode == Mode::Content
    }

    /// Allow a tool opening to recover a missing think end only when the
    /// request has tools. Standalone splitters default to recovery.
    pub fn with_tools(mut self, enabled: bool) -> Self {
        self.tools_enabled = enabled;
        self
    }

    pub fn push(&mut self, text: &str) -> ReasoningDelta {
        let mut out = ReasoningDelta::default();
        self.fed += text.len();
        if self.mode == Mode::Content {
            out.content.push_str(text);
            return out;
        }
        self.held.push_str(text);
        if self.mode == Mode::Start {
            loop {
                if self.held.starts_with(THINK_START) {
                    self.held.drain(..THINK_START.len());
                    self.opened += 1;
                } else if THINK_START.starts_with(self.held.as_str()) {
                    // Empty, or a partial `<think>`: wait.
                    return out;
                } else {
                    self.mode = Mode::Reasoning;
                    break;
                }
            }
        }
        let end = self.held.find(THINK_END);
        let tool = if self.tools_enabled {
            self.held.find(TOOL_CALL_START)
        } else {
            None
        };
        let split = match (end, tool) {
            (Some(e), Some(t)) if t < e => Some((t, t)),
            (Some(e), _) => Some((e, e + THINK_END.len())),
            (None, Some(t)) => Some((t, t)),
            (None, None) => None,
        };
        match split {
            Some((reasoning_end, content_start)) => {
                out.reasoning.push_str(&self.held[..reasoning_end]);
                out.content.push_str(&self.held[content_start..]);
                self.ended = self.fed - self.held.len() + content_start;
                self.held.clear();
                self.mode = Mode::Content;
            }
            None => {
                let mut keep = partial_suffix(&self.held, THINK_END);
                if self.tools_enabled {
                    keep = keep.max(partial_suffix(&self.held, TOOL_CALL_START));
                }
                let emit = self.held.len() - keep;
                out.reasoning.push_str(&self.held[..emit]);
                self.held.drain(..emit);
            }
        }
        out
    }

    /// Ends the stream; held-back text is reasoning.
    pub fn finish(&mut self) -> ReasoningDelta {
        ReasoningDelta {
            reasoning: std::mem::take(&mut self.held),
            content: String::new(),
        }
    }
}

/// Splits a complete output with tool-call recovery enabled.
pub fn split_reasoning(text: &str, thinking_enabled: bool) -> ReasoningDelta {
    if !thinking_enabled {
        return ReasoningDelta {
            reasoning: String::new(),
            content: text.to_string(),
        };
    }
    let mut rest = text;
    while let Some(stripped) = rest.strip_prefix(THINK_START) {
        rest = stripped;
    }
    let end = rest.find(THINK_END);
    let tool = rest.find(TOOL_CALL_START);
    let (reasoning, content) = match (end, tool) {
        (Some(e), Some(t)) if t < e => (&rest[..t], &rest[t..]),
        (Some(e), _) => (&rest[..e], &rest[e + THINK_END.len()..]),
        (None, Some(t)) => (&rest[..t], &rest[t..]),
        (None, None) => (rest, ""),
    };
    ReasoningDelta {
        reasoning: reasoning.to_string(),
        content: content.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn split(text: &str) -> (String, String) {
        let d = split_reasoning(text, true);
        (d.reasoning, d.content)
    }

    #[test]
    fn splits_reasoning() {
        assert_eq!(split("<think>a</think>b"), ("a".into(), "b".into()));
        assert_eq!(
            split("<think><think>a</think>b</think>"),
            ("a".into(), "b</think>".into())
        );
        assert_eq!(split("no tag</think>b"), ("no tag".into(), "b".into()));
        assert_eq!(
            split("<think>r<tool_call>x</think>"),
            ("r".into(), "<tool_call>x</think>".into())
        );
        assert_eq!(split("<think>unfinished"), ("unfinished".into(), "".into()));
        assert_eq!(split("<thi"), ("<thi".into(), "".into()));
        assert_eq!(
            split("r <think> r</think>"),
            ("r <think> r".into(), "".into())
        );
        let off = split_reasoning("<think>a</think>b", false);
        assert_eq!(
            (off.reasoning.as_str(), off.content.as_str()),
            ("", "<think>a</think>b")
        );
    }

    const FRAGMENTS: &[&str] = &[
        "<think>",
        "</think>",
        "<tool_call>",
        "<",
        "/",
        "think",
        ">",
        "a",
        " ",
        "中",
        "😀",
        "</th",
        "ink>",
        "<tool",
        "_call>",
        "\n",
    ];

    proptest! {
        #[test]
        fn streaming_equals_complete(
            pieces in proptest::collection::vec(0..FRAGMENTS.len(), 0..30),
            cuts in proptest::collection::vec(0usize..200, 0..12),
            enabled: bool,
        ) {
            let text: String = pieces.iter().map(|&i| FRAGMENTS[i]).collect();
            let mut cuts = cuts;
            cuts.sort();
            let mut parser = ReasoningParser::new(enabled);
            let mut got = ReasoningDelta::default();
            let mut last = 0;
            for cut in cuts.into_iter().chain([text.len()]) {
                if cut >= last && cut <= text.len() && text.is_char_boundary(cut) {
                    let d = parser.push(&text[last..cut]);
                    got.reasoning.push_str(&d.reasoning);
                    got.content.push_str(&d.content);
                    last = cut;
                }
            }
            let d = parser.finish();
            got.reasoning.push_str(&d.reasoning);
            // The extent is where the content starts in the text: all of it
            // when the reasoning never ended.
            match parser.extent() {
                ReasoningExtent::Ended(b) => prop_assert_eq!(&text[b..], got.content.as_str()),
                ReasoningExtent::AtLeast(n) => {
                    prop_assert_eq!(n, text.len());
                    prop_assert!(got.content.is_empty());
                }
            }
            prop_assert_eq!(got, split_reasoning(&text, enabled));
        }

        /// **Each token is counted where its text lies**, however the stream
        /// is settled: inside the reasoning when its last byte is before where
        /// the content starts, never otherwise; and the running count never
        /// decreases nor passes the tokens fed.
        #[test]
        fn reasoning_tokens_count_the_tokens_inside_the_reasoning(
            pieces in proptest::collection::vec(0..FRAGMENTS.len(), 0..30),
            settles in proptest::collection::vec(any::<bool>(), 30),
            enabled: bool,
            tools: bool,
        ) {
            let text: String = pieces.iter().map(|&i| FRAGMENTS[i]).collect();
            let whole = ReasoningParser::new(enabled).with_tools(tools);
            let content_start = {
                let mut whole = whole.clone();
                let d = whole.push(&text);
                text.len() - d.content.len()
            };
            let mut parser = whole;
            let mut count = ReasoningTokens::default();
            let (mut at, mut expected, mut last) = (0, 0, 0);
            for (i, &p) in pieces.iter().enumerate() {
                let token = FRAGMENTS[p];
                count.sampled(at..at + token.len());
                expected += u32::from(at + token.len() - 1 < content_start);
                at += token.len();
                parser.push(token);
                if settles[i] {
                    count.settle(parser.extent());
                }
                prop_assert!(count.count() >= last);
                prop_assert!(count.count() as usize <= i + 1);
                last = count.count();
            }
            parser.finish();
            count.finish(parser.extent());
            prop_assert_eq!(count.count(), expected);
        }
    }

    /// The counter on fixed spans: an empty span (a token that completed no
    /// text) counts where the next byte is; tokens held undecided wait for
    /// the extent, and count only once decided.
    #[test]
    fn reasoning_tokens_wait_for_the_extent() {
        let mut count = ReasoningTokens::default();
        // `<think>` `abc` `</th` (held: possibly the end).
        count.sampled(0..7);
        count.sampled(7..10);
        count.sampled(10..14);
        count.settle(ReasoningExtent::AtLeast(10));
        assert_eq!(count.count(), 2);
        // `ink>` ends it at 18; then an incomplete character at 18 and the
        // character it completes, both after the end.
        count.sampled(14..18);
        count.sampled(18..18);
        count.settle(ReasoningExtent::Ended(18));
        assert_eq!(count.count(), 4);
        count.sampled(18..21);
        count.finish(ReasoningExtent::Ended(18));
        assert_eq!(count.count(), 4);

        // Thinking off: nothing is reasoning, an end-of-sequence included.
        let mut off = ReasoningTokens::default();
        off.sampled(0..3);
        off.sampled(3..3);
        off.finish(ReasoningExtent::Ended(0));
        assert_eq!(off.count(), 0);

        // Cut inside the reasoning: every token is reasoning, held ones and
        // ones that completed no text included.
        let mut cut = ReasoningTokens::default();
        cut.sampled(0..5);
        cut.sampled(5..9);
        cut.sampled(9..9);
        cut.sampled(9..9);
        cut.settle(ReasoningExtent::AtLeast(5));
        assert_eq!(cut.count(), 1);
        cut.finish(ReasoningExtent::AtLeast(9));
        assert_eq!(cut.count(), 4);
    }
}
