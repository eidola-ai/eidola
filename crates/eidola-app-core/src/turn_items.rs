//! A turn's conversation as items ([`eidola_common::items`]): what the client
//! assembles, sends, reads back and stores.
//!
//! Everything a turn sends is a list of [`Item`]s. An Eidola route takes them
//! as they are ([`Wire::Items`]) or, like every other backend, as the chat
//! messages they group into ([`Wire::Chat`], [`chat_messages`]): that grouping
//! is the one place a conversation becomes a chat completion.
//!
//! A turn's output is stored as one content block per item, in order
//! ([`to_block`], [`from_blocks`]).

use std::collections::BTreeMap;

use eidola_common::items::{self, Content, Incomplete, Item, Phase, Role, TokenLengths, Tool};
use serde_json::{Value, json};

use crate::db::ItemBlock;
use crate::error::AppError;

/// The API a request is written for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Wire {
    Chat,
    Items,
}

impl Wire {
    /// The path the request is posted to, under the backend's base URL.
    pub(crate) const fn path(self) -> &'static str {
        match self {
            Wire::Chat => "/v1/chat/completions",
            Wire::Items => items::ROUTE,
        }
    }
}

/// A message of `role` that says `text`.
pub(crate) fn message(role: Role, text: impl Into<String>) -> Item {
    Item::Message {
        role,
        content: Content::Text(text.into()),
        phase: None,
        status: None,
        tokens: None,
    }
}

/// A post of the participant a request is written for: its own words, and the
/// end of the turn they were written in.
pub(crate) fn own_post(text: impl Into<String>) -> Item {
    Item::Message {
        role: Role::Assistant,
        content: Content::Text(text.into()),
        phase: Some(Phase::FinalAnswer),
        status: None,
        tokens: None,
    }
}

/// What a call gave.
pub(crate) fn call_output(call_id: &str, output: &str) -> Item {
    Item::FunctionCallOutput {
        call_id: call_id.to_string(),
        output: Content::Text(output.to_string()),
    }
}

/// The text of a message or of reasoning; `None` for a call and its output.
pub(crate) fn said(item: &Item) -> Option<&str> {
    match item {
        Item::Message {
            content: Content::Text(text),
            ..
        } => Some(text),
        Item::Reasoning { content, .. } => Some(content),
        _ => None,
    }
}

fn is_message(item: &Item) -> bool {
    matches!(item, Item::Message { .. })
}

fn is_reasoning(item: &Item) -> bool {
    matches!(item, Item::Reasoning { .. })
}

/// The messages' text, joined: the post an answer is.
pub(crate) fn message_text(items: &[Item]) -> String {
    items
        .iter()
        .filter(|i| is_message(i))
        .filter_map(said)
        .collect()
}

/// The reasoning's text, joined.
pub(crate) fn reasoning_text(items: &[Item]) -> String {
    items
        .iter()
        .filter(|i| is_reasoning(i))
        .filter_map(said)
        .collect()
}

/// How much text `items` say.
pub(crate) fn text_len(items: &[Item]) -> usize {
    items.iter().filter_map(said).map(str::len).sum()
}

/// Mark the last item as cut off, to be continued, or clear the mark.
pub(crate) fn set_incomplete(items: &mut [Item], incomplete: bool) {
    if let Some(Item::Message { status, .. } | Item::Reasoning { status, .. }) = items.last_mut() {
        *status = incomplete.then_some(Incomplete::Incomplete);
    }
}

pub(crate) fn is_incomplete(item: &Item) -> bool {
    matches!(
        item,
        Item::Message {
            status: Some(_),
            ..
        } | Item::Reasoning {
            status: Some(_),
            ..
        }
    )
}

/// Take the unfinished item `items` end with out of them, if they do. The
/// lengths of the item before it can reach into its text, and are left as they
/// are.
pub(crate) fn take_unfinished(items: &mut Vec<Item>) -> Option<Item> {
    items.pop_if(|last| matches!(last, Item::Unfinished { .. }))
}

/// Leave of an answer what is written down: its text, without an unfinished item
/// or any call. Whether that is what the model first generated of it, so that it
/// can be gone on from: whether no text came after a call.
///
/// The lengths of the last item left are of more than it says where something
/// was taken off after it, and go with that.
pub(crate) fn back_to_text(items: &mut Vec<Item>) -> bool {
    let whole = items.len();
    while items.last().is_some_and(|item| said(item).is_none()) {
        items.pop();
    }
    let kept = items.len();
    if kept < whole
        && let Some(last) = items.last_mut()
    {
        set_tokens(last, None);
    }
    items.retain(|item| said(item).is_some());
    items.len() == kept
}

/// Set an item's token lengths; an output has none.
pub(crate) fn set_tokens(item: &mut Item, lengths: Option<TokenLengths>) {
    match item {
        Item::Message { tokens, .. }
        | Item::Reasoning { tokens, .. }
        | Item::FunctionCall { tokens, .. }
        | Item::Unfinished { tokens, .. } => *tokens = lengths,
        Item::FunctionCallOutput { .. } => {}
    }
}

/// A finished tool round as the rest of its turn sends it, with its calls'
/// arguments as they ran ([`crate::canonical_argument_text`]).
///
/// A backend that reads reasoning ([`crate::route::Route::reads_reasoning`]) is
/// given the round whole: a model goes on from what it was thinking when it
/// called, and the request extends what the engine has just generated. Any
/// other is given it without the reasoning ([`sent_back`]).
pub(crate) fn sent_on(round: &[Item], reads_reasoning: bool) -> Vec<Item> {
    if reads_reasoning {
        round.iter().cloned().map(canonical_call).collect()
    } else {
        sent_back(round)
    }
}

/// What a message takes in a prompt besides its text, at most: the markers a
/// model's template puts around it.
const MESSAGE_TOKENS: u64 = 32;

/// Leave out the turn's earliest reasoning, a whole item at a time, until what
/// `items` come to fits `room` tokens or none is left. The reasoning in `items`
/// is all this turn's own, since no other is ever in a prompt.
///
/// `held` is how many tokens the first `counted` of them came to, as the
/// engine reported them; the rest have not been counted and are taken at their
/// most, a token for each byte. What leaving out a counted item saves is taken
/// at its least, a token for every eight bytes. So what is kept fits, and the
/// same turn is always sent the same way; the engine's next count is exact
/// again.
///
/// `extensions` are the items' by index ([`chat_messages`]), and move with them.
pub(crate) fn fit_reasoning(
    items: &mut Vec<Item>,
    extensions: &mut BTreeMap<usize, Value>,
    held: u64,
    mut counted: usize,
    room: u64,
) {
    let mut tokens = items.iter().skip(counted).fold(held, |sum, item| {
        sum + MESSAGE_TOKENS + serde_json::to_string(item).map_or(0, |text| text.len() as u64)
    });
    while tokens > room
        && let Some(at) = items.iter().position(is_reasoning)
    {
        let item = items.remove(at);
        let bytes = said(&item).map_or(0, |text| text.len() as u64);
        let saved = if at < counted {
            counted -= 1;
            bytes / 8
        } else {
            bytes
        };
        tokens = tokens.saturating_sub(saved);
        *extensions = std::mem::take(extensions)
            .into_iter()
            .map(|(i, call)| (if i > at { i - 1 } else { i }, call))
            .collect();
    }
}

/// A finished tool round as later turns send it: without its reasoning, and
/// with its calls' arguments as they ran ([`crate::canonical_argument_text`]).
///
/// Token lengths say that the items render to the tokens that were generated,
/// which a round sent without its reasoning does not. They are left out with
/// it, and `db::TRACE_BLOCK_COLUMNS` reads a stored round by the same rule.
pub(crate) fn sent_back(round: &[Item]) -> Vec<Item> {
    let reasoned = round.iter().any(is_reasoning);
    let mut items: Vec<Item> = round
        .iter()
        .filter(|i| !is_reasoning(i))
        .cloned()
        .map(canonical_call)
        .collect();
    if reasoned {
        for item in &mut items {
            set_tokens(item, None);
        }
    }
    items
}

/// `item` with a call's arguments as they are executed, whose lengths are
/// dropped where that is another text.
pub(crate) fn canonical_call(mut item: Item) -> Item {
    if let Item::FunctionCall {
        arguments, tokens, ..
    } = &mut item
    {
        let canonical = crate::canonical_argument_text(arguments);
        if canonical != *arguments {
            *arguments = canonical;
            *tokens = None;
        }
    }
    item
}

// ---------------------------------------------------------------------------
// Storage
// ---------------------------------------------------------------------------

/// The content block `item` is stored as. Its `status` is not: the action says
/// whether the answer was cut off, and only the last item can have been. An
/// unfinished item is stored as none: its text is no answer's.
pub(crate) fn to_block(item: &Item) -> Option<ItemBlock> {
    let lengths = item.tokens().map(|t| t.as_str().to_string());
    Some(match item {
        Item::Message { content, phase, .. } => ItemBlock {
            block_type: "text".into(),
            text_content: Some(content.texts().collect()),
            phase: phase.map(|p| phase_text(p).to_string()),
            token_lengths: lengths,
            ..ItemBlock::default()
        },
        Item::Reasoning { content, .. } => ItemBlock {
            block_type: "thinking".into(),
            text_content: Some(content.clone()),
            token_lengths: lengths,
            ..ItemBlock::default()
        },
        Item::FunctionCall {
            call_id,
            name,
            arguments,
            namespace,
            ..
        } => ItemBlock {
            block_type: "tool_use".into(),
            data: Some(arguments.clone()),
            tool_name: Some(name.clone()),
            tool_call_id: Some(call_id.clone()),
            tool_namespace: namespace.clone(),
            token_lengths: lengths,
            ..ItemBlock::default()
        },
        Item::FunctionCallOutput { call_id, output } => ItemBlock {
            block_type: "tool_result".into(),
            text_content: Some(output.texts().collect()),
            tool_call_id: Some(call_id.clone()),
            ..ItemBlock::default()
        },
        Item::Unfinished { .. } => return None,
    })
}

/// The items `blocks` hold, in order. A block of no item's type, or a message
/// with no text at all, is none. Lengths that do not parse are none: the text
/// is then sent without them.
pub(crate) fn from_blocks(blocks: &[ItemBlock]) -> Vec<Item> {
    blocks.iter().filter_map(from_block).collect()
}

fn from_block(block: &ItemBlock) -> Option<Item> {
    let tokens = block.token_lengths.clone().and_then(TokenLengths::parse);
    match block.block_type.as_str() {
        "text" => Some(Item::Message {
            role: Role::Assistant,
            content: Content::Text(block.text_content.clone()?),
            phase: block.phase.as_deref().and_then(parse_phase),
            status: None,
            tokens,
        }),
        "thinking" => Some(Item::Reasoning {
            content: block.text_content.clone()?,
            status: None,
            tokens,
        }),
        "tool_use" => Some(Item::FunctionCall {
            call_id: block.tool_call_id.clone().unwrap_or_default(),
            name: block.tool_name.clone().unwrap_or_default(),
            arguments: block.data.clone().unwrap_or_default(),
            namespace: block.tool_namespace.clone(),
            tokens,
        }),
        "tool_result" => Some(call_output(
            block.tool_call_id.as_deref().unwrap_or_default(),
            block.text_content.as_deref().unwrap_or_default(),
        )),
        _ => None,
    }
}

const fn phase_text(phase: Phase) -> &'static str {
    match phase {
        Phase::Commentary => "commentary",
        Phase::FinalAnswer => "final_answer",
    }
}

fn parse_phase(text: &str) -> Option<Phase> {
    [Phase::Commentary, Phase::FinalAnswer]
        .into_iter()
        .find(|p| phase_text(*p) == text)
}

/// The items of an ended answer that are written down: all that say
/// something, and, where the answer can be continued, a last message that had
/// only begun, which is where the continuation goes on.
pub(crate) fn written(items: &[Item], resumable: bool) -> Vec<Item> {
    let last = items.len().saturating_sub(1);
    items
        .iter()
        .enumerate()
        .filter(|(i, item)| {
            said(item) != Some("") || (resumable && *i == last && *i > 0 && is_message(item))
        })
        .map(|(_, item)| item.clone())
        .collect()
}

// ---------------------------------------------------------------------------
// Chat completions
// ---------------------------------------------------------------------------

/// The `messages` of a chat completion that asks what `items` ask.
///
/// A call listed in `extensions`, by its item's index, is sent as the object
/// it came as: a backend's own members on its calls are given back to it.
///
/// A last message that is to be continued carries both its texts, each empty
/// where it has none, as `continue_final_message` takes it.
pub(crate) fn chat_messages(items: &[Item], extensions: &BTreeMap<usize, Value>) -> Vec<Value> {
    let mut messages: Vec<Value> = items::chat_messages(items)
        .iter()
        .map(|grouped| {
            let mut message = grouped.to_value();
            let first_call = grouped.first_item
                + usize::from(grouped.reasoning.is_some())
                + usize::from(grouped.content.is_some());
            if let Some(calls) = message.get_mut("tool_calls").and_then(Value::as_array_mut) {
                for (i, call) in calls.iter_mut().enumerate() {
                    if let Some(own) = extensions.get(&(first_call + i)) {
                        *call = own.clone();
                    }
                }
            }
            message
        })
        .collect();
    if items.last().is_some_and(is_incomplete)
        && let Some(last) = messages.last_mut()
    {
        for member in ["reasoning_content", "content"] {
            if last.get(member).is_none_or(Value::is_null) {
                last[member] = json!("");
            }
        }
    }
    messages
}

/// Refuse, naming it, what no chat completion can say: a call in a namespace,
/// and an item to be continued. For a backend that is not Eidola's.
pub(crate) fn check_chat(items: &[Item]) -> Result<(), AppError> {
    let refuse = |i: usize, what: &str| {
        Err(AppError::Config {
            message: format!(
                "input[{i}].{what}: this backend is asked with chat completions, which cannot \
                 say it"
            ),
        })
    };
    for (i, item) in items.iter().enumerate() {
        match item {
            Item::FunctionCall {
                namespace: Some(_), ..
            } => return refuse(i, "namespace"),
            item if is_incomplete(item) => return refuse(i, "status"),
            _ => {}
        }
    }
    Ok(())
}

/// The whole answer a chat completion's `reasoning`, `content` and `calls`
/// come to, continuing `begun` where the request continued an answer.
pub(crate) fn chat_answer(
    begun: &[Item],
    reasoning: &str,
    content: &str,
    calls: impl IntoIterator<Item = Item>,
) -> Vec<Item> {
    let reasoning = reasoning_text(begun) + reasoning;
    let content = message_text(begun) + content;
    let mut items = Vec::new();
    if !reasoning.is_empty() {
        items.push(Item::Reasoning {
            content: reasoning,
            status: None,
            tokens: None,
        });
    }
    if !content.is_empty() {
        items.push(message(Role::Assistant, content));
    }
    items.extend(calls);
    items
}

// ---------------------------------------------------------------------------
// Requests and tools
// ---------------------------------------------------------------------------

/// A registry's chat-shaped tool schemas as items requests list them.
pub(crate) fn flat_tools(schemas: &[Value]) -> Result<Vec<Tool>, AppError> {
    schemas
        .iter()
        .map(|schema| {
            let mut flat = schema.get("function").cloned().unwrap_or_default();
            if let Some(members) = flat.as_object_mut() {
                for (name, value) in schema.as_object().into_iter().flatten() {
                    if name != "function" {
                        members.insert(name.clone(), value.clone());
                    }
                }
            }
            Tool::new(flat).map_err(|_| AppError::Config {
                message: "a registered tool is not a function tool".into(),
            })
        })
        .collect()
}

/// `items` as the JSON values a request lists.
pub(crate) fn values(items: &[Item]) -> Vec<Value> {
    items
        .iter()
        .map(|item| serde_json::to_value(item).expect("an item serializes"))
        .collect()
}

/// A registry's schemas as the JSON values an items request lists.
pub(crate) fn tool_values(schemas: &[Value]) -> Result<Vec<Value>, AppError> {
    Ok(flat_tools(schemas)?
        .iter()
        .map(|tool| tool.as_value().clone())
        .collect())
}

/// The prompt of a request whose `input` ends with an answer it continued,
/// given the whole `answer` that came to: that answer's first items, the last
/// of them grown since, are what the request ended with. `None` where they are
/// not.
pub(crate) fn before_answer(mut input: Vec<Item>, answer: &[Item]) -> Option<Vec<Item>> {
    // Only what a model wrote is an answer's: a prompt may end with the same
    // words said by someone else.
    let text = |item: &Item| {
        let wrote = !matches!(item, Item::Message { role, .. } if *role != Role::Assistant);
        let text = said(item).filter(|_| wrote)?;
        Some((is_message(item), text.to_string()))
    };
    let begun = (1..=answer.len().min(input.len())).rev().find(|n| {
        let sent = &input[input.len() - n..];
        let (last, before) = (n - 1, sent.iter().zip(answer).take(n - 1));
        before
            .into_iter()
            .all(|(sent, kept)| text(sent).is_some() && text(sent) == text(kept))
            && matches!(
                (text(&sent[last]), text(&answer[last])),
                (Some((a, sent)), Some((b, kept))) if a == b && kept.starts_with(&sent)
            )
    })?;
    input.truncate(input.len() - begun);
    Some(input)
}

/// [`before_answer`], of an `input` that ended with an unfinished item, which
/// has been taken out. The answer was written without the calls it had before
/// that item, and no prompt ends with a call.
pub(crate) fn before_cut_answer(mut input: Vec<Item>, answer: &[Item]) -> Option<Vec<Item>> {
    while input
        .pop_if(|i| matches!(i, Item::FunctionCall { .. }))
        .is_some()
    {}
    let begun = match input.last() {
        Some(Item::Message { role, .. }) => *role == Role::Assistant,
        last => last.is_some_and(is_reasoning),
    };
    if begun {
        before_answer(input, answer)
    } else {
        Some(input)
    }
}

/// The body of a request for items.
pub(crate) fn request_body(
    model: &str,
    input: &[Item],
    max_output_tokens: u32,
    tools: &[Tool],
    cache_key: Option<&str>,
) -> Value {
    let mut body = json!({
        "model": model,
        "input": input,
        "max_output_tokens": max_output_tokens,
    });
    if !tools.is_empty() {
        body["tools"] = json!(tools);
    }
    if let Some(key) = cache_key {
        body["cache_key"] = json!(key);
    }
    body
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lengths(text: &str) -> Option<TokenLengths> {
        TokenLengths::parse(text.into())
    }

    fn reasoning(text: &str) -> Item {
        Item::Reasoning {
            content: text.into(),
            status: None,
            tokens: lengths("BC"),
        }
    }

    fn said_as(text: &str, phase: Option<Phase>) -> Item {
        Item::Message {
            role: Role::Assistant,
            content: Content::Text(text.into()),
            phase,
            status: None,
            tokens: lengths("D"),
        }
    }

    fn call(id: &str, arguments: &str, namespace: Option<&str>) -> Item {
        Item::FunctionCall {
            call_id: id.into(),
            name: "look".into(),
            arguments: arguments.into(),
            namespace: namespace.map(str::to_string),
            tokens: lengths("E"),
        }
    }

    /// Every item an answer can hold, in an order no chat message can say.
    fn interleaved() -> Vec<Item> {
        vec![
            reasoning("One."),
            said_as("First.", Some(Phase::Commentary)),
            call("c1", "{\"q\": 1 }", None),
            reasoning("Two."),
            call("c2", "  ", Some("sea")),
            said_as("Done.", Some(Phase::FinalAnswer)),
        ]
    }

    #[test]
    fn stored_items_are_read_back_as_they_were() {
        let mut items = interleaved();
        items.push(call_output("c1", "high"));
        let blocks: Vec<ItemBlock> = items.iter().filter_map(to_block).collect();
        assert_eq!(values(&from_blocks(&blocks)), values(&items));
        let mut broken = to_block(&items[1]).unwrap();
        broken.token_lengths = Some("not lengths".into());
        broken.phase = Some("aside".into());
        let read = from_blocks(&[broken]);
        assert_eq!(said(&read[0]), Some("First."));
        assert!(read[0].tokens().is_none());
        // The raw text a length left is no answer's, and is not written down.
        let unfinished = Item::Unfinished {
            content: "<tool_call>".into(),
            tokens: None,
        };
        assert!(to_block(&unfinished).is_none());
    }

    #[test]
    fn a_round_goes_back_without_its_reasoning_or_then_its_lengths() {
        let sent = sent_back(&interleaved());
        assert!(!sent.iter().any(is_reasoning));
        assert!(sent.iter().all(|i| i.tokens().is_none()));
        // A call given no arguments ran with an empty object.
        assert_eq!(values(&sent)[2]["arguments"], "{}");

        let plain = [
            said_as("First.", None),
            call("c1", "{}", None),
            call("c2", "", None),
        ];
        let sent = sent_back(&plain);
        assert_eq!(values(&sent[..2]), values(&plain[..2]));
        assert!(
            sent[2].tokens().is_none(),
            "another text than was generated"
        );
    }

    /// The rest of a turn sends a round whole to a backend that reads
    /// reasoning, and without it to any other.
    #[test]
    fn a_round_goes_on_whole_only_where_reasoning_is_read() {
        let round = interleaved();
        let whole = sent_on(&round, true);
        assert_eq!(values(&whole[..4]), values(&round[..4]));
        // The call given no arguments ran with an empty object.
        assert_eq!(values(&whole)[4]["arguments"], "{}");
        assert!(whole[4].tokens().is_none() && whole[5].tokens().is_some());
        let without = sent_on(&round, false);
        assert_eq!(values(&without), values(&sent_back(&round)));
    }

    /// Reasoning that does not fit goes, the earliest first, and no more of it
    /// than has to; nothing else does, and each call keeps its own members.
    #[test]
    fn the_earliest_reasoning_gives_way_to_what_has_to_fit() {
        let thought = |byte: &str| Item::Reasoning {
            content: byte.repeat(800),
            status: None,
            tokens: None,
        };
        let call = |id: &str| Item::FunctionCall {
            call_id: id.into(),
            name: "look".into(),
            arguments: "{}".into(),
            namespace: None,
            tokens: None,
        };
        let items = vec![
            message(Role::User, "hi"),
            thought("a"),
            call("c1"),
            call_output("c1", "one"),
            thought("b"),
            call("c2"),
            call_output("c2", &"x".repeat(1_000)),
        ];
        let extensions = BTreeMap::from([(2, json!("c1")), (5, json!("c2"))]);
        let fitted = |room: u64| {
            let (mut items, mut extensions) = (items.clone(), extensions.clone());
            fit_reasoning(&mut items, &mut extensions, 500, 6, room);
            let kept: Vec<String> = items
                .iter()
                .filter(|i| is_reasoning(i))
                .map(|i| said(i).unwrap()[..1].to_string())
                .collect();
            for (at, own) in &extensions {
                assert_eq!(values(&items)[*at]["call_id"], *own);
            }
            assert_eq!(extensions.len(), 2);
            assert_eq!(items.len(), 5 + kept.len());
            kept
        };
        let last = serde_json::to_string(&items[6]).unwrap().len() as u64;
        let whole = 500 + MESSAGE_TOKENS + last;
        assert_eq!(fitted(whole), ["a", "b"]);
        assert_eq!(fitted(whole - 1), ["b"]);
        assert_eq!(fitted(whole - 100), ["b"]);
        assert_eq!(fitted(whole - 101), Vec::<String>::new());
        assert_eq!(fitted(0), Vec::<String>::new());

        // Of items nobody has counted, each saves what it was taken for.
        let mut uncounted = vec![thought("a"), thought("b")];
        fit_reasoning(&mut uncounted, &mut BTreeMap::new(), 0, 0, 1_000);
        assert_eq!(uncounted.len(), 1);
    }

    /// Where the backend is not Eidola's, what a chat completion cannot say is
    /// refused by its name.
    #[test]
    fn what_chat_cannot_say_is_refused_by_name() {
        let refused = |items: &[Item]| check_chat(items).unwrap_err().to_string();
        assert!(refused(&interleaved()).contains("input[4].namespace"));
        let mut cut = vec![message(Role::User, "Hi"), said_as("The", None)];
        assert!(check_chat(&cut).is_ok());
        set_incomplete(&mut cut, true);
        assert!(refused(&cut).contains("input[1].status"));
    }

    #[test]
    fn a_backends_own_call_is_given_back_to_it() {
        let items = [
            message(Role::User, "u"),
            said_as("Looking.", None),
            call("c1", "{}", None),
            call("c2", "{}", None),
        ];
        let own = json!({"id": "c2", "type": "function", "signature": "s",
            "function": {"name": "look", "arguments": "{}"}});
        let messages = chat_messages(&items, &BTreeMap::from([(3, own.clone())]));
        assert_eq!(messages[1]["tool_calls"][1], own);
        assert_eq!(messages[1]["tool_calls"][0]["id"], "c1");
    }

    /// An ended answer is written without what it only began, but for the
    /// message a continuation goes on with.
    #[test]
    fn empty_items_are_written_only_to_go_on_from() {
        let items = [reasoning("One."), said_as("", None)];
        assert_eq!(written(&items, false).len(), 1);
        assert_eq!(written(&items, true).len(), 2);
        assert!(written(&items[1..], true).is_empty());
    }

    fn raw() -> Item {
        Item::Unfinished {
            content: "<tool_call>".into(),
            tokens: None,
        }
    }

    /// What is taken off the end of an answer takes the lengths of what it came
    /// after with it, and one taken from its middle leaves another text than was
    /// generated.
    #[test]
    fn an_answer_goes_back_to_its_text() {
        let told = said_as("One.", None);
        for (answer, left, exact, lengths) in [
            (vec![told.clone()], 1, true, true),
            (vec![told.clone(), raw()], 1, true, false),
            (
                vec![told.clone(), call("a", "{}", None), call("b", "{}", None)],
                1,
                true,
                false,
            ),
            (
                vec![told.clone(), call("a", "{}", None), raw()],
                1,
                true,
                false,
            ),
            (vec![call("a", "{}", None), raw()], 0, true, false),
            (
                vec![said_as("And.", None), call("a", "{}", None), told.clone()],
                2,
                false,
                true,
            ),
        ] {
            let mut items = answer;
            assert_eq!(back_to_text(&mut items), exact, "{items:?}");
            assert_eq!(items.len(), left);
            let has = items.last().is_some_and(|i| i.tokens().is_some());
            assert_eq!(has, lengths, "{items:?}");
        }
    }

    #[test]
    fn the_prompt_of_an_answer_cut_inside_a_call_is_what_came_before_it() {
        let prompt = || {
            vec![
                message(Role::User, "u"),
                call("a", "{}", None),
                call_output("a", "found"),
            ]
        };
        let answer = [reasoning("One."), said_as("The moon pulls.", None)];
        for begun in [
            vec![],
            vec![call("b", "{}", None)],
            vec![reasoning("One.")],
            vec![
                reasoning("One."),
                said_as("The moon pulls.", None),
                call("b", "{}", None),
            ],
        ] {
            let sent = [prompt(), begun].concat();
            let found = before_cut_answer(sent, &answer).unwrap();
            assert_eq!(values(&found), values(&prompt()));
        }
        let other = [prompt(), vec![reasoning("Another.")]].concat();
        assert!(before_cut_answer(other, &answer).is_none());
    }

    #[test]
    fn the_prompt_of_a_continued_answer_is_what_came_before_it() {
        let prompt = || vec![message(Role::System, "s"), message(Role::User, "u")];
        let sent = |begun: &[Item]| [prompt(), begun.to_vec()].concat();
        let answer = [reasoning("One."), said_as("The moon pulls.", None)];
        for begun in [
            vec![reasoning("On")],
            vec![reasoning("One."), said_as("The moon", None)],
            vec![reasoning("One."), said_as("", None)],
        ] {
            let found = before_answer(sent(&begun), &answer).unwrap();
            assert_eq!(values(&found), values(&prompt()));
        }
        for begun in [vec![reasoning("Another")], vec![said_as("The moon", None)]] {
            assert!(before_answer(sent(&begun), &answer).is_none());
        }
        // A question the answer happens to begin with is still the prompt's.
        let asked = message(Role::User, "x");
        let sent = [
            message(Role::System, "s"),
            asked.clone(),
            said_as("x", None),
        ];
        let answer = [said_as("x", None), said_as("xy", None)];
        let found = before_answer(sent.to_vec(), &answer).unwrap();
        assert_eq!(values(&found), values(&sent[..2]));
    }
}
