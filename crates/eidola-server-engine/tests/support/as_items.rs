//! A conversation in the shape the chat templates take it in (`messages`, `tools`,
//! `continue_final_message`) as the items request that says the same.

#![allow(dead_code)]

use eidola_engine_chat::json::{self as chat_json, Json};

/// What a conversation can say and items cannot.
pub type Unsayable = &'static str;

pub const NAMESPACE_OBJECT: Unsayable = "a call whose namespace is an object";
pub const NAMESPACE_SCALAR: Unsayable = "a call whose namespace is a number";
pub const ARGUMENTS: Unsayable = "a call whose arguments are not a string";
pub const NO_CALL_ID: Unsayable = "a call without an id";
pub const NO_ANSWERED_CALL: Unsayable = "a tool message that names no call";
pub const NO_CONTENT: Unsayable = "a system, user or tool message without content";
pub const OTHERS_REASONING: Unsayable = "reasoning on a message that is not the assistant's";
pub const OTHERS_CALLS: Unsayable = "calls on a message that is not the assistant's";
pub const TOOL_ORDER: Unsayable = "a tool whose `function` does not come last, after its `type`";
pub const TOOL: Unsayable = "a tool that is no function";
pub const CALL: Unsayable = "a call that is no function's";
pub const CONTINUED_OTHERS: Unsayable = "another's message continued";
pub const CONTINUED_NOTHING: Unsayable = "a field continued that is not there";
pub const MEMBER: Unsayable = "a member or a part that is not a chat completion's";
pub const MESSAGES: Unsayable = "no list of messages";
pub const ROLE: Unsayable = "a message whose role is none of a chat's";
pub const CONTINUED_CALLS: Unsayable = "a continued message with calls";
pub const CONTINUED_ANSWERED: Unsayable = "reasoning continued beside an answer";
pub const CONTINUED_PARTS: Unsayable = "a continued message whose content is a list of parts";

fn json_object(members: Vec<(&str, Json)>) -> Json {
    let members = members.into_iter();
    Json::Object(
        members
            .map(|(name, value)| (name.to_string(), value))
            .collect(),
    )
}

pub fn string(text: &str) -> Json {
    Json::Str(text.to_string())
}

/// A member, where it is given and not `null`.
pub fn given<'a>(object: &'a Json, name: &str) -> Option<&'a Json> {
    object.get(name).filter(|value| **value != Json::Null)
}

/// Whether `object` is one, of no members but `names`.
fn only(object: &Json, names: &[&str]) -> bool {
    object
        .as_object()
        .is_some_and(|members| members.iter().all(|(n, _)| names.contains(&n.as_str())))
}

/// Whether `message` has a chat completion's members and no others, and its content is a
/// text or parts that are. The templates read more than that.
fn is_chat(message: &Json) -> bool {
    let members = [
        "role",
        "content",
        "name",
        "tool_calls",
        "tool_call_id",
        "reasoning_content",
    ];
    let text = |part: &Json| {
        only(part, &["type", "text"])
            && part.get("type").and_then(Json::as_str) == Some("text")
            && part.get("text").is_some_and(|text| text.as_str().is_some())
    };
    let calls = given(message, "tool_calls").and_then(Json::as_array);
    only(message, &members)
        && match given(message, "content") {
            None | Some(Json::Str(_)) => true,
            Some(content) => content
                .as_array()
                .is_some_and(|parts| parts.iter().all(text)),
        }
        && given(message, "reasoning_content").is_none_or(|text| text.as_str().is_some())
        && calls.unwrap_or_default().iter().all(|call| {
            only(call, &["id", "type", "function", "namespace"])
                && given(call, "type").is_none_or(|kind| kind.as_str() == Some("function"))
                && given(call, "id").is_none_or(|id| id.as_str().is_some())
                && given(call, "function").is_none_or(|f| {
                    only(f, &["name", "arguments"])
                        && given(f, "name").is_none_or(|name| name.as_str().is_some())
                })
        })
}

/// Chat messages as items that group back into them, the last left open where the
/// request continues it. `null` content is the empty text where a boundary must be
/// written out.
fn input(messages: &[Json], continues: Option<&str>) -> Result<Vec<Json>, Unsayable> {
    let mut items = Vec::new();
    let mut after_calls = false;
    for (m, message) in messages.iter().enumerate() {
        if !is_chat(message) {
            return Err(MEMBER);
        }
        let role = given(message, "role")
            .and_then(Json::as_str)
            .filter(|role| ["system", "user", "assistant", "tool"].contains(role))
            .ok_or(ROLE)?;
        let continued = continues.filter(|_| m + 1 == messages.len());
        let content = given(message, "content");
        let reasoning = given(message, "reasoning_content");
        let calls = match given(message, "tool_calls") {
            Some(calls) => calls.as_array().ok_or(CALL)?,
            None => &[],
        };
        if role != "assistant" {
            if continued.is_some() {
                return Err(CONTINUED_OTHERS);
            }
            if reasoning.is_some() {
                return Err(OTHERS_REASONING);
            }
            if !calls.is_empty() {
                return Err(OTHERS_CALLS);
            }
            let content = content.ok_or(NO_CONTENT)?.clone();
            items.push(if role == "tool" {
                let call = given(message, "tool_call_id").ok_or(NO_ANSWERED_CALL)?;
                json_object(vec![
                    ("type", string("function_call_output")),
                    ("call_id", call.clone()),
                    ("output", content),
                ])
            } else {
                json_object(vec![
                    ("type", string("message")),
                    ("role", string(role)),
                    ("content", content),
                ])
            });
            after_calls = false;
            continue;
        }
        if continued.is_some() && !calls.is_empty() {
            return Err(CONTINUED_CALLS);
        }
        let answered = matches!(content, Some(content) if content.as_str() != Some(""));
        if continued == Some("reasoning_content") && answered {
            return Err(CONTINUED_ANSWERED);
        }
        if continued.is_some_and(|field| given(message, field).is_none()) {
            return Err(CONTINUED_NOTHING);
        }
        if let Some(reasoning) = reasoning {
            let mut item = vec![
                ("type", string("reasoning")),
                ("content", reasoning.clone()),
            ];
            if continued == Some("reasoning_content") {
                item.push(("status", string("incomplete")));
                items.push(json_object(item));
                break;
            }
            items.push(json_object(item));
        }
        let boundary = calls.is_empty() || (after_calls && reasoning.is_none());
        if content.is_some() || boundary {
            let mut item = vec![
                ("type", string("message")),
                ("role", string("assistant")),
                ("content", content.cloned().unwrap_or(string(""))),
            ];
            if calls.is_empty() {
                item.push(("phase", string("final_answer")));
            }
            if continued.is_some() {
                if matches!(content, Some(Json::Array(_))) {
                    return Err(CONTINUED_PARTS);
                }
                item.push(("status", string("incomplete")));
            }
            items.push(json_object(item));
        }
        for call in calls {
            let function = given(call, "function")
                .filter(|f| f.as_object().is_some())
                .ok_or(CALL)?;
            let arguments = function
                .get("arguments")
                .filter(|a| matches!(a, Json::Str(_)));
            let mut item = vec![
                ("type", string("function_call")),
                ("call_id", given(call, "id").ok_or(NO_CALL_ID)?.clone()),
                ("name", given(function, "name").ok_or(CALL)?.clone()),
                ("arguments", arguments.ok_or(ARGUMENTS)?.clone()),
            ];
            match given(call, "namespace") {
                Some(Json::Object(_)) => return Err(NAMESPACE_OBJECT),
                Some(Json::Str(namespace)) => item.push(("namespace", string(namespace))),
                Some(_) => return Err(NAMESPACE_SCALAR),
                None => {}
            }
            items.push(json_object(item));
        }
        after_calls = !calls.is_empty();
    }
    Ok(items)
}

/// A chat format's tool as a flat one, its members in the order they came in.
fn flat_tool(tool: &Json) -> Result<Json, Unsayable> {
    let members = tool.as_object().ok_or(TOOL)?;
    let order: Vec<&str> = members.iter().map(|(name, _)| name.as_str()).collect();
    if !matches!(
        order[..],
        ["type", "function"] | ["type", "namespace", "function"]
    ) {
        return Err(TOOL_ORDER);
    }
    let defined = tool.get("function").ok_or(TOOL)?;
    let strict = given(defined, "strict");
    if !only(defined, &["name", "description", "parameters", "strict"])
        || defined.get("name").and_then(Json::as_str).is_none()
        || given(defined, "description").is_some_and(|text| text.as_str().is_none())
        || strict.is_some_and(|strict| !matches!(strict, Json::Bool(_)))
        || tool.get("type").and_then(Json::as_str) != Some("function")
    {
        return Err(TOOL);
    }
    let mut flat = vec![members[0].clone()];
    flat.extend(
        tool.get("function")
            .and_then(Json::as_object)
            .ok_or(TOOL)?
            .iter()
            .cloned(),
    );
    flat.extend(members[1..members.len() - 1].iter().cloned());
    Ok(Json::Object(flat))
}

/// The items request that asks what `body` asks: its conversation as items, its tools
/// flat, and every other member as it is.
pub fn items_request(body: &str) -> Result<String, Unsayable> {
    let asked = chat_json::parse(body).unwrap();
    let continues = match given(&asked, "continue_final_message") {
        None | Some(Json::Bool(false)) => None,
        Some(Json::Bool(true)) => Some("content"),
        Some(field) => field.as_str(),
    };
    let mut request = Vec::new();
    for (name, value) in asked.as_object().unwrap() {
        match name.as_str() {
            "messages" => {
                let messages = value.as_array().filter(|m| !m.is_empty()).ok_or(MESSAGES)?;
                request.push(("input", Json::Array(input(messages, continues)?)));
            }
            "tools" if *value != Json::Null => {
                let tools = value.as_array().ok_or(TOOL)?.iter().map(flat_tool);
                request.push(("tools", Json::Array(tools.collect::<Result<_, _>>()?)));
            }
            "continue_final_message" => {}
            name => request.push((name, value.clone())),
        }
    }
    Ok(chat_json::dumps_default(&json_object(request)))
}

/// Past calls' `arguments` given as objects, as the strings that encode them.
pub fn strings_for_arguments(messages: &mut Json) {
    let Json::Array(messages) = messages else {
        return;
    };
    for message in messages {
        let Json::Object(members) = message else {
            continue;
        };
        let calls = members.iter_mut().find(|(name, _)| name == "tool_calls");
        let Some((_, Json::Array(calls))) = calls else {
            continue;
        };
        for call in calls {
            let Json::Object(call) = call else {
                continue;
            };
            let function = call.iter_mut().find(|(name, _)| name == "function");
            let Some((_, Json::Object(function))) = function else {
                continue;
            };
            for (name, value) in function {
                if name == "arguments" && matches!(value, Json::Object(_)) {
                    *value = Json::Str(chat_json::dumps_default(value));
                }
            }
        }
    }
}
