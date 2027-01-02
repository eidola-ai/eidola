//! A node's answers from Muse Glimmer 1.5, a run of messages each to a recipient: any cut
//! of one goes on, by an unfinished item where no text is open.

use super::*;

fn tagged(model: &LoadedModel, text: &str) -> Vec<u32> {
    use common::ChatParts as _;
    model.muse_tokenizer().encode(text).unwrap()
}

const CALL: &str = "<atem:function_calls>\n<atem:invoke name=\"weather\">\n\
    <atem:parameter name=\"city\">Zürich</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";

/// The ids of an answer of `messages`, each to its recipient. What they say is ordinary
/// text, whatever it spells.
fn messages(model: &LoadedModel, messages: &[(&str, &str)]) -> Vec<u32> {
    let mut ids = Vec::new();
    for (at, (to, said)) in messages.iter().enumerate() {
        let start = if at == 0 { "" } else { "<|start|>assistant" };
        ids.extend(tagged(model, &format!("{start} to={to}<|message|>")));
        for part in said.split_inclusive("<|") {
            ids.extend(tagged(model, part));
        }
        let last = at + 1 == messages.len();
        ids.extend(tagged(model, if last { "<|eot|>" } else { "<|eom|>" }));
    }
    ids
}

/// The answer as its request continues it: a text by its status, anything else as it is.
fn to_go_on(answer: &Answer) -> Vec<Value> {
    let mut items = answer.sent_back();
    let last = items.last_mut().unwrap();
    assert_ne!(last["type"], "function_call", "{answer:?}");
    if last["type"] != "unfinished" {
        last["status"] = "incomplete".into();
    }
    items
}

/// What the items say, a call by its name and arguments.
fn told(items: &[Value]) -> Vec<[Value; 5]> {
    let members = ["type", "phase", "content", "name", "arguments"];
    items
        .iter()
        .map(|item| members.map(|member| item.get(member).cloned().unwrap_or_default()))
        .collect()
}

/// `first`, and then what the answer that goes on with its last item gave.
fn joined(first: &Answer, rest: &Answer) -> Vec<Value> {
    let mut items = first.items.clone();
    let begun = items.pop().unwrap();
    let mut more = rest.items.clone();
    if begun["type"] != "unfinished" {
        assert_eq!(more[0]["type"], begun["type"]);
        let text = |item: &Value| item["content"].as_str().unwrap().to_string();
        more[0]["content"] = (text(&begun) + &text(&more[0])).into();
    }
    items.extend(more);
    items
}

/// **An answer cut after any token goes on from the ids it had**, in its reasoning, its
/// commentary, a header, a call, between two messages and in its last, its ids the
/// tokenizer's own or not; the two halves are the answer that was not cut; and the second
/// is served from the first's cached prompt.
#[tokio::test(flavor = "multi_thread")]
async fn an_answer_cut_after_any_token_goes_on() {
    let model = MUSE.loaded();
    let node = scripted(&MUSE, Duration::ZERO, 1).await;
    let mut asked = request(&MUSE, vec![message("user", "What of the weather?")]);
    asked["cache_key"] = common::api_suite::key(9).into();
    let start = prompt(&model, &asked);
    let canonical = messages(
        &model,
        &[
            ("self", "\n The café <|eom|>, naïvely.  "),
            ("commentary", "Let me look — über quickly.\n"),
            ("weather", CALL),
            ("weather", CALL),
            ("self", "So."),
            ("user", " It is sunny.\n"),
        ],
    );
    let header = tagged(&model, " to=self<|message|>").len();
    // A message's tokens are its header's, its text's and its end's.
    let reasoning = {
        let ends = tagged(&model, "<|eom|>")[0];
        let messages: Vec<&[u32]> = canonical.split_inclusive(|id| *id == ends).collect();
        (messages[0].len() + messages[4].len()) as u32
    };
    let mut kinds: BTreeMap<String, usize> = BTreeMap::new();
    for every in [usize::MAX, 3] {
        let ids = match every {
            usize::MAX => canonical.clone(),
            // The first text: no item says how another message's header was sampled.
            every => in_bytes(&model, &canonical, |at| {
                (header..header + 9).contains(&at) && at % every == 0
            }),
        };
        asked["max_output_tokens"] = 2000.into();
        let whole = node.says(&ids, &asked).await;
        assert_eq!(whole.status, Status::Completed);
        assert_eq!(whole.severed, None, "{whole:?}");
        assert_eq!(whole.items.len(), 6, "{whole:?}");
        let split = (ids.len() - canonical.len()) as u32;
        assert_eq!(whole.usage.reasoning_tokens, reasoning + split);
        for cut in 1..ids.len() {
            let case = format!("{every} cut {cut}");
            asked["max_output_tokens"] = cut.into();
            let first = node.says(&ids, &asked).await;
            assert_eq!(first.reason, Some(IncompleteReason::MaxOutputTokens));
            // But inside a character, which no text given out has.
            let held = [&start[..], &ids[..cut]].concat();
            let bytes = ids[..cut].iter().flat_map(|id| token_of(&model, *id).0);
            let text = String::from_utf8(bytes.collect()).is_ok();
            assert_eq!(first.continuable, Some(text), "{case}: {first:?}");
            if !text {
                continue;
            }
            let last = first.items.last().unwrap();
            *kinds
                .entry(last["type"].as_str().unwrap().into())
                .or_default() += 1;
            let mut next = asked.clone();
            next["max_output_tokens"] = 2000.into();
            let input = next["input"].as_array_mut().unwrap();
            input.extend(to_go_on(&first));
            assert_eq!(prompt(&model, &next), held, "{case}: {first:?}");

            let rest = node.says(&ids[cut..], &next).await;
            assert_eq!(rest.status, Status::Completed, "{case}");
            assert_eq!(rest.severed, None, "{case}");
            assert_eq!(told(&joined(&first, &rest)), told(&whole.items), "{case}");
            assert_eq!(rest.usage.input_tokens as usize, held.len());
            let blocks = (held.len() as u32 - 1) / BLOCK * BLOCK;
            assert_eq!(rest.usage.cached_tokens, blocks, "{case}");
            // All but what a cut in the header of its reasoning left to no message.
            let reasoning = first.usage.reasoning_tokens + rest.usage.reasoning_tokens;
            let uncounted = whole.usage.reasoning_tokens - reasoning;
            let in_header = last["type"] == "unfinished";
            assert!(
                uncounted == 0 || in_header && uncounted <= 5,
                "{case}: {uncounted}"
            );
        }
    }
    assert!(kinds["unfinished"] > 60, "{kinds:?}");
    assert!(
        kinds["message"] > 20 && kinds["reasoning"] > 20,
        "{kinds:?}"
    );
}

/// A cut right after an item that is whole gives an unfinished one of no text, which says
/// that the answer goes on; out of room, where it would not, there is none, and what was
/// begun is still given out.
#[tokio::test(flavor = "multi_thread")]
async fn nothing_begun_is_an_empty_item_only_where_the_answer_goes_on() {
    let model = MUSE.loaded();
    let node = scripted(&MUSE, Duration::ZERO, 1).await;
    let call = tagged(&model, &format!(" to=weather<|message|>{CALL}<|eom|>"));
    let mut asked = request(&MUSE, vec![message("user", "What of the weather?")]);
    let whole = [&call[..], &tagged(&model, "<|start|>assistant to=user")].concat();
    asked["max_output_tokens"] = call.len().into();
    let answer = node.says(&whole, &asked).await;
    assert_eq!(answer.continuable, Some(true));
    let kinds = |answer: &Answer| -> Vec<(String, String)> {
        let text = |value: &Value| value.as_str().unwrap_or_default().to_string();
        let items = answer.items.iter();
        items
            .map(|i| (text(&i["type"]), text(&i["content"])))
            .collect()
    };
    let given = |kind: &str, text: &str| (kind.to_string(), text.to_string());
    let called = given("function_call", "");
    assert_eq!(kinds(&answer), [called.clone(), given("unfinished", "")]);

    // The window ends with the call, or just past it.
    for (past, more) in [(0, None), (2, Some("<|start|>assistant"))] {
        let window = prompt(&model, &asked).len() + call.len() + past;
        let small = scripted_within(&MUSE, Duration::ZERO, 1, window as u32).await;
        asked.as_object_mut().unwrap().remove("max_output_tokens");
        let answer = small.says(&whole, &asked).await;
        assert_eq!(answer.reason, Some(IncompleteReason::Context));
        assert_eq!(answer.continuable, Some(false));
        assert_eq!(answer.severed, None);
        let more = more.map(|text| given("unfinished", text));
        let expected: Vec<_> = std::iter::once(called.clone()).chain(more).collect();
        assert_eq!(kinds(&answer), expected, "{past}");
    }
}

/// A message says whether it is commentary or the answer **as it starts**, by its own
/// header and not by what follows it.
#[tokio::test(flavor = "multi_thread")]
async fn a_message_starts_with_its_phase() {
    let model = MUSE.loaded();
    let node = scripted(&MUSE, Duration::ZERO, 1).await;
    let asked = request(&MUSE, vec![message("user", "What of the weather?")]);
    let ids = messages(
        &model,
        &[
            ("commentary", "One."),
            ("commentary", "Two."),
            ("user", "Three."),
        ],
    );
    *node.script.lock().unwrap() = ids;
    let events = node.node.answer(&asked).await;
    let started: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            Event::ItemStarted { item, .. } => Some(item.clone()),
            _ => None,
        })
        .collect();
    let message = |phase| StartedItem::Message { phase: Some(phase) };
    assert_eq!(
        started,
        [
            message(Phase::Commentary),
            message(Phase::Commentary),
            message(Phase::FinalAnswer)
        ]
    );
    // And the whole answer says so again at each end.
    Answer::read(events);
}

/// A call of a tool in a namespace is given back as the tool was declared, and sent back so
/// it is the ids the model wrote.
#[tokio::test(flavor = "multi_thread")]
async fn a_call_names_its_tool_as_it_was_declared() {
    let model = MUSE.loaded();
    let node = scripted(&MUSE, Duration::ZERO, 1).await;
    let call = CALL.replace("weather", "sky.weather");
    let ids = messages(&model, &[("sky.weather", &call), ("user", "Sunny.")]);
    let within = json!({"type": "function", "namespace": "sky", "name": "weather"});
    let plain = json!({"type": "function", "name": "sky.weather"});
    for tool in [within, plain] {
        let mut asked = request(&MUSE, vec![message("user", "What of the weather?")]);
        asked["tools"] = json!([tool]);
        let whole = node.says(&ids, &asked).await;
        assert_eq!(whole.severed, None, "{whole:?}");
        let call = &whole.items[0];
        assert_eq!(call["type"], "function_call");
        assert_eq!(call["name"], tool["name"]);
        assert_eq!(call.get("namespace"), tool.get("namespace"));
        let mut next = asked.clone();
        let input = next["input"].as_array_mut().unwrap();
        input.extend(whole.sent_back());
        input.last_mut().unwrap()["status"] = "incomplete".into();
        let held = [&prompt(&model, &asked), &ids[..ids.len() - 1]].concat();
        assert_eq!(prompt(&model, &next), held);
    }
}

/// What an unfinished item already says is given out before the first token.
#[tokio::test(flavor = "multi_thread")]
async fn an_unfinished_items_own_text_begins_the_answer() {
    let model = MUSE.loaded();
    let node = scripted(&MUSE, Duration::ZERO, 1).await;
    let mut input = vec![message("user", "What of the weather?")];
    input.push(json!({"type": "unfinished", "content": " to=user<|message|>It is"}));
    let asked = request(&MUSE, input);
    let whole = node.says(&tagged(&model, " sunny.<|eot|>"), &asked).await;
    assert_eq!(whole.severed, None, "{whole:?}");
    assert_eq!(whole.items.len(), 1, "{whole:?}");
    assert_eq!(whole.items[0]["content"], "It is sunny.");
    assert_eq!(whole.items[0]["phase"], "final_answer");
}

/// A stop sequence ends the answer in the text it is in, and what is before it in a header
/// is no text; half of one that a length cut off is given out, and does not go on.
#[tokio::test(flavor = "multi_thread")]
async fn a_stop_sequence_ends_an_answer() {
    let model = MUSE.loaded();
    let node = scripted(&MUSE, Duration::ZERO, 1).await;
    let mut asked = request(&MUSE, vec![message("user", "What of the weather?")]);
    asked["stop"] = json!(["über quick"]);
    let ids = messages(
        &model,
        &[("self", "So."), ("user", "Let me look, über quickly.")],
    );
    let answer = node.says(&ids, &asked).await;
    assert_eq!(answer.status, Status::Completed);
    assert_eq!(answer.items[1]["content"], "Let me look, ");
    assert_eq!(answer.replay, None);

    let begun = tagged(&model, "Let me look, über").len();
    let header = tagged(
        &model,
        " to=self<|message|>So.<|eom|><|start|>assistant to=user<|message|>",
    );
    asked["max_output_tokens"] = (header.len() + begun).into();
    let answer = node.says(&ids, &asked).await;
    assert_eq!(answer.items[1]["content"], "Let me look, über");
    assert_eq!(answer.continuable, Some(false));
    assert_eq!(answer.severed, Some(2));
}

/// **What Muse's prompts cannot say is refused before the engine**: to go without
/// reasoning, a tool named as one of its own recipients, and a call whose arguments are no
/// object.
#[tokio::test(flavor = "multi_thread")]
async fn what_the_format_refuses_never_reaches_the_engine() {
    let node = MUSE.start(&[]).await;
    let asks = message("user", "Hi");
    let good = request(&MUSE, vec![asks.clone()]);
    let with = |name: &str, value: Value| {
        let mut body = good.clone();
        body[name] = value;
        body
    };
    let call =
        json!({"type": "function_call", "call_id": "c", "name": "weather", "arguments": "[1]"});
    let result = json!({"type": "function_call_output", "call_id": "c", "output": "x"});
    for (body, needle) in [
        (with("reasoning_effort", json!("none")), "reason"),
        (
            with("tools", json!([{"type": "function", "name": "self"}])),
            "its own",
        ),
        (
            with("tools", json!([{"type": "function", "name": "a b"}])),
            "one word",
        ),
        (with("input", json!([asks, call, result])), "arguments"),
    ] {
        let sent = node.respond(&body).send().await.unwrap();
        let status = sent.status().as_u16();
        let refusal: Value = sent.json().await.unwrap();
        common::api_suite::assert_invalid(status, &refusal, needle);
    }
    assert_eq!(node.stats().submitted, 0);
}

/// **Over the model's own executor a cut answer goes on as if it had not been cut**: the
/// ids of the two halves are the uncut answer's, greedy and under a seed.
#[tokio::test(flavor = "multi_thread")]
async fn a_cut_answer_ends_as_the_uncut_one() {
    const MAX: usize = 24;
    let node = MUSE.start(&[]).await;
    let mut went_on = 0;
    for temperature in [0.0, 1.0] {
        let mut asked = json!({
            "model": MUSE.id,
            "input": [message("user", "Tell me of the tides.")],
            "temperature": temperature,
            "seed": 7,
            "max_output_tokens": MAX,
        });
        let whole = Answer::read(node.answer(&asked).await);
        for cut in 1..whole.usage.output_tokens as usize {
            asked["max_output_tokens"] = cut.into();
            let first = Answer::read(node.answer(&asked).await);
            if first.continuable != Some(true) {
                continue;
            }
            let mut next = asked.clone();
            let input = next["input"].as_array_mut().unwrap();
            input.extend(to_go_on(&first));
            next["max_output_tokens"] = (MAX - cut).into();
            let rest = Answer::read(node.answer(&next).await);
            let case = format!("{temperature} cut {cut}");
            assert_eq!(told(&joined(&first, &rest)), told(&whole.items), "{case}");
            went_on += 1;
        }
    }
    assert!(went_on > 10, "{went_on}");
}
