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
            Wire::Items => "/v1/responses",
        }
    }

    /// The API Eidola's own engines are asked through: items once every engine
    /// this build may be answered by has to serve them. The gateway refuses the
    /// route by the same list until then.
    pub(crate) fn of_eidola() -> Self {
        if eidola_common::engine_deployment::NODE_ROUTES.contains(&Wire::Items.path()) {
            Wire::Items
        } else {
            Wire::Chat
        }
    }

    /// The API a recorded request body was written for.
    pub(crate) fn of_body(body: &Value) -> Self {
        if body.get("input").is_some() {
            Wire::Items
        } else {
            Wire::Chat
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

/// Set an item's token lengths; an output has none.
pub(crate) fn set_tokens(item: &mut Item, lengths: Option<TokenLengths>) {
    match item {
        Item::Message { tokens, .. }
        | Item::Reasoning { tokens, .. }
        | Item::FunctionCall { tokens, .. } => *tokens = lengths,
        Item::FunctionCallOutput { .. } => {}
    }
}

/// A finished tool round as later requests carry it: without its reasoning,
/// and with its calls' arguments as they ran
/// ([`crate::canonical_argument_text`]).
///
/// Token lengths say that the items render to the tokens that were generated,
/// which a round sent without its reasoning does not. They are left out with
/// it, so what is sent is the same whether the round is this turn's or read
/// from storage (`db::TRACE_BLOCK_COLUMNS` applies the same rule).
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
/// whether the answer was cut off, and only the last item can have been.
pub(crate) fn to_block(item: &Item) -> ItemBlock {
    let lengths = item.tokens().map(|t| t.as_str().to_string());
    match item {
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
    }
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

/// A recorded chat request's `messages` as items, or `None` where they say
/// something the items do not: writing the items as messages again must give
/// exactly these.
pub(crate) fn from_chat(messages: &[Value]) -> Option<Vec<Item>> {
    let mut items = Vec::new();
    for m in messages {
        let text = |member: &str| m.get(member).and_then(Value::as_str);
        match text("role")? {
            "system" => items.push(message(Role::System, text("content")?)),
            "user" => items.push(message(Role::User, text("content")?)),
            "tool" => items.push(call_output(text("tool_call_id")?, text("content")?)),
            "assistant" => {
                let calls = m.get("tool_calls").and_then(Value::as_array);
                if let Some(reasoning) = text("reasoning_content") {
                    items.push(Item::Reasoning {
                        content: reasoning.to_string(),
                        status: None,
                        tokens: None,
                    });
                }
                if let Some(content) = text("content") {
                    items.push(match calls {
                        Some(_) => message(Role::Assistant, content),
                        None => own_post(content),
                    });
                }
                for call in calls.into_iter().flatten() {
                    let function = call.get("function")?;
                    items.push(Item::FunctionCall {
                        call_id: call.get("id")?.as_str()?.to_string(),
                        name: function.get("name")?.as_str()?.to_string(),
                        arguments: function.get("arguments")?.as_str()?.to_string(),
                        namespace: None,
                        tokens: None,
                    });
                }
            }
            _ => return None,
        }
    }
    (chat_messages(&items, &BTreeMap::new()) == messages).then_some(items)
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
        let blocks: Vec<ItemBlock> = items.iter().map(to_block).collect();
        assert_eq!(values(&from_blocks(&blocks)), values(&items));
        let mut broken = to_block(&items[1]);
        broken.token_lengths = Some("not lengths".into());
        broken.phase = Some("aside".into());
        let read = from_blocks(&[broken]);
        assert_eq!(said(&read[0]), Some("First."));
        assert!(read[0].tokens().is_none());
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
    fn recorded_messages_are_items_only_where_they_convert_back() {
        let messages = [
            json!({"role": "system", "content": "s"}),
            json!({"role": "user", "content": "u"}),
            json!({"role": "assistant", "content": "a"}),
            json!({"role": "assistant", "content": null, "tool_calls": [
                {"id": "c", "type": "function", "function": {"name": "n", "arguments": "{}"}}]}),
            json!({"role": "tool", "tool_call_id": "c", "content": "o"}),
        ];
        let items = from_chat(&messages).unwrap();
        assert_eq!(chat_messages(&items, &BTreeMap::new()), messages);
        for other in [
            json!({"role": "user", "content": [{"type": "text", "text": "parts"}]}),
            json!({"role": "user", "content": "u", "name": "someone"}),
            json!({"role": "developer", "content": "d"}),
            json!({"role": "assistant", "content": null, "tool_calls": [{"id": "c", "index": 0,
                "type": "function", "function": {"name": "n", "arguments": "{}"}}]}),
        ] {
            assert!(
                from_chat(&[messages[1].clone(), other.clone()]).is_none(),
                "{other}"
            );
        }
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
