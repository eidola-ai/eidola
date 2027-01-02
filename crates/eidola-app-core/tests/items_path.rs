//! Turns on an Eidola route, by the items they send and are answered with:
//! what only a scripted list of events says. The rest of a turn is
//! `chat_path.rs`'s.

mod chat_harness;

use std::sync::{Arc, Mutex};

use chat_harness::items::Script;
use chat_harness::{ChatBehavior, MODEL, MockConfig, MockServer, StreamEnd, with_account};
use eidola_app_core::error::AppError;
use eidola_app_core::{ActionType, AppCore, ChatResult, ChatStreamEvent};
use serde_json::{Value, json};

/// A tool that says what it was given, after doing something else.
struct Lookup(Box<dyn Fn() + Send + Sync>);

impl eidola_app_core::tools::Tool for Lookup {
    fn name(&self) -> &str {
        "lookup"
    }
    fn description(&self) -> &str {
        "Look something up."
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {"q": {"type": "string"}}})
    }
    fn call<'a>(&'a self, arguments: Value) -> eidola_app_core::tools::ToolFuture<'a> {
        (self.0)();
        Box::pin(async move { Ok(format!("found {}", arguments["q"])) })
    }
}

fn answers(scripts: &[Script]) -> Arc<Mutex<std::collections::VecDeque<Script>>> {
    Arc::new(Mutex::new(scripts.iter().cloned().collect()))
}

/// A core that asks for items, its account funded and [`Lookup`] registered.
fn setup(config: MockConfig) -> (MockServer, AppCore, tempfile::TempDir) {
    let (mock, core, dir) = chat_harness::core_for(config);
    with_account(&core);
    core.register_tool(Arc::new(Lookup(Box::new(|| ()))))
        .unwrap();
    (mock, core, dir)
}

/// On a thread with the stack a whole turn's future takes in a debug build.
fn run(f: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(32 * 1024 * 1024)
        .spawn(f)
        .unwrap()
        .join()
        .unwrap_or_else(|e| std::panic::resume_unwind(e));
}

/// A turn, and what its caller was shown of the answer.
fn turn(core: &AppCore, prompt: &str, space: Option<&str>) -> Result<ChatResult, AppError> {
    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
    let space = space.map(str::to_string);
    core.runtime()
        .block_on(core.chat_stream(prompt.into(), MODEL.into(), space, tx))
}

fn text(content: &str) -> Value {
    json!({"type": "message", "content": content})
}

fn reasoning(content: &str) -> Value {
    json!({"type": "reasoning", "content": content})
}

fn call(id: &str, arguments: &str) -> Value {
    json!({"type": "function_call", "call_id": id, "name": "lookup", "arguments": arguments})
}

fn with(mut item: Value, member: &str, value: &str) -> Value {
    item[member] = json!(value);
    item
}

fn output(id: &str, output: &str) -> Value {
    json!({"type": "function_call_output", "call_id": id, "output": output})
}

/// An answer's item as a request lists it.
fn sent(item: &Value) -> Value {
    let mut item = item.clone();
    if item["type"] == "message" {
        item["role"] = json!("assistant");
    }
    item
}

/// `input` as a later turn sends it: no reasoning, and no token lengths on a
/// round that had any.
fn without_reasoning(input: &[Value]) -> Vec<Value> {
    let reasoned = input.iter().any(|i| i["type"] == "reasoning");
    let mut kept = input.to_vec();
    kept.retain(|i| i["type"] != "reasoning");
    if reasoned {
        for item in &mut kept {
            item.as_object_mut().unwrap().remove("tokens");
        }
    }
    kept
}

/// What a space's actions of `kind` hold.
fn stored(core: &AppCore, space: &str, kind: ActionType) -> Vec<eidola_app_core::db::RawBlockRow> {
    let actions = core
        .runtime()
        .block_on(core.test_space_actions(space.into()));
    let actions = actions.unwrap().into_iter();
    actions
        .filter(|a| a.action_type == kind)
        .flat_map(|a| a.blocks)
        .collect()
}

/// **An interleaved turn is stored, read back and sent again item for item**:
/// what follows it in the same turn, in a later one, and after a restart is
/// the same items in the same order, each message its own, with its phase. Its
/// reasoning is among them in the same turn alone.
#[test]
fn an_interleaved_turn_is_sent_back_item_for_item() {
    run(|| {
        let round = [
            reasoning("Two sources."),
            with(text("First the almanac."), "phase", "commentary"),
            call("c1", "{\"q\": \"almanac\" }"),
            reasoning("Now the other."),
            with(text("Then the buoys."), "phase", "commentary"),
            with(call("c2", "{\"q\":\"buoys\"}"), "namespace", "sea"),
            text("Both asked."),
        ];
        let config = MockConfig {
            chat: ChatBehavior::StreamingWithMetadataRefund,
            items_script: answers(&[
                Script {
                    items: round.to_vec(),
                    output_tokens: 90,
                    cut: false,
                },
                Script {
                    items: vec![
                        reasoning("They agree."),
                        with(text("High at noon."), "phase", "final_answer"),
                    ],
                    output_tokens: 20,
                    cut: false,
                },
            ]),
            ..MockConfig::default()
        };
        // An upstream that outlives the core.
        let upstream = tokio::runtime::Runtime::new().unwrap();
        let mock = upstream.block_on(chat_harness::start(config.clone()));
        let (_, core, dir) = setup(config);
        let moved = core.set_base_url("eidola", mock.base_url.clone());
        core.runtime().block_on(moved).unwrap();
        let first = turn(&core, "When is high tide?", None).unwrap();
        assert_eq!(first.content, "High at noon.");
        let space = first.space_id;

        let whole: Vec<Value> = round
            .iter()
            .map(sent)
            .chain([
                output("c1", "found \"almanac\""),
                // No tool is registered in a namespace.
                output(
                    "c2",
                    "error: unknown tool `lookup` in namespace `sea` — available tools: lookup",
                ),
            ])
            .collect();
        let bodies = mock.items_bodies();
        assert_eq!(bodies.len(), 2);
        let live = bodies[1]["input"].as_array().unwrap();
        let prompt = bodies[0]["input"].as_array().unwrap();
        assert_eq!(live[..prompt.len()], prompt[..]);
        assert_eq!(live[prompt.len()..], whole[..]);
        let kept = without_reasoning(live);
        assert_eq!(kept.len(), live.len() - 2);

        // Everything it said is kept, in order.
        let member = |item: &Value, name: &str| item.get(name)?.as_str().map(str::to_string);
        let blocks = stored(&core, &space, ActionType::ToolCall);
        assert_eq!(blocks.len(), round.len());
        for (block, item) in blocks.iter().zip(&round) {
            assert_eq!(block.text_content, member(item, "content"));
            assert_eq!(block.phase, member(item, "phase"));
            assert_eq!(block.data, member(item, "arguments"));
            assert_eq!(block.tool_namespace, member(item, "namespace"));
        }
        let answer = stored(&core, &space, ActionType::Inference);
        assert_eq!(answer.len(), 2);
        assert_eq!(answer[0].text_content.as_deref(), Some("They agree."));
        assert_eq!(answer[1].phase.as_deref(), Some("final_answer"));

        turn(&core, "And low?", Some(&space)).unwrap();
        drop(core);
        let core = chat_harness::reopen_core(&dir, &mock.base_url);
        core.register_tool(Arc::new(Lookup(Box::new(|| ()))))
            .unwrap();
        turn(&core, "And tomorrow?", Some(&space)).unwrap();
        let bodies = mock.items_bodies();
        assert_eq!(bodies.len(), 4);
        for body in &bodies[2..] {
            let input = body["input"].as_array().unwrap();
            assert_eq!(input[..kept.len()], kept[..]);
            assert!(!body["input"].to_string().contains("reasoning"));
        }
        assert_eq!(mock.contract_refusals(), Vec::<String>::new());
        assert_eq!(mock.hold_mismatches(), 0);
    });
}

/// A flat tool whose name is spelled as one within a namespace could be.
struct Dotted(Arc<std::sync::atomic::AtomicUsize>);

impl eidola_app_core::tools::Tool for Dotted {
    fn name(&self) -> &str {
        "sea.lookup"
    }
    fn description(&self) -> &str {
        "Look something up."
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {}})
    }
    fn call<'a>(&'a self, _: Value) -> eidola_app_core::tools::ToolFuture<'a> {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Box::pin(async { Ok("ran".into()) })
    }
}

/// **A call within a namespace runs no tool of this app's**, which offers
/// none: not the one its name alone is, nor one whose name both would spell,
/// nor the one that ends a turn.
#[test]
fn a_call_within_a_namespace_runs_no_flat_tool() {
    run(|| {
        let decline = eidola_app_core::decline::DECLINE_TOOL_NAME;
        let mut declines = with(call("c2", "{}"), "namespace", "sea");
        declines["name"] = json!(decline);
        let script = [with(call("c1", "{}"), "namespace", "sea"), declines];
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::StreamingWithMetadataRefund,
            items_script: answers(&round_then_answer(&script)),
            ..MockConfig::default()
        });
        let ran = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counts = ran.clone();
        let count = move || {
            counts.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        };
        core.register_tool(Arc::new(Lookup(Box::new(count))))
            .unwrap();
        core.register_tool(Arc::new(Dotted(ran.clone()))).unwrap();
        core.register_tool(eidola_app_core::decline::decline_tool())
            .unwrap();
        let answer = turn(&core, "When is high tide?", None).unwrap();
        assert_eq!(answer.content, "Done.");
        assert!(answer.declined.is_none());
        assert_eq!(ran.load(std::sync::atomic::Ordering::SeqCst), 0);

        // Sent back as it was called, and told what it named.
        let bodies = mock.items_bodies();
        let input = bodies[1]["input"].as_array().unwrap();
        let round = &input[input.len() - 4..];
        assert_eq!(round[..2], script);
        for (output, name) in round[2..].iter().zip(["lookup", decline]) {
            let said = output["output"].as_str().unwrap();
            let unknown = format!("error: unknown tool `{name}` in namespace `sea` ");
            assert!(said.starts_with(&unknown), "{said}");
        }
    });
}

/// A tool round of `items` with its `tokens`, then its answer.
fn round_then_answer(items: &[Value]) -> Vec<Script> {
    vec![
        Script {
            items: items.to_vec(),
            output_tokens: 1_300,
            cut: false,
        },
        Script {
            items: vec![text("Done.")],
            output_tokens: 3,
            cut: false,
        },
    ]
}

fn declaring(format: Option<&'static str>, replays: bool, scripts: &[Script]) -> MockConfig {
    MockConfig {
        chat: ChatBehavior::StreamingWithMetadataRefund,
        declared_prompt_cache: Some(chat_harness::supported_prompt_cache()),
        cached_prompt_price: Some((1, 4)),
        engine_prompt_tokens: Some(0),
        declared_architecture: format,
        items_script: answers(scripts),
        replays,
        ..MockConfig::default()
    }
}

/// How many tokens each request declared, and the requests.
fn declared(mock: &MockServer) -> Vec<Option<u64>> {
    mock.items_bodies()
        .iter()
        .map(|b| b.get("cached_prefix")?["cached_tokens"].as_u64())
        .collect()
}

const MIMO: Option<&str> = Some("MimoV26Flash");

/// Long enough to pass a few quanta, so that its own prefix can be declared.
fn question() -> String {
    "the tide rises and falls twice a day. ".repeat(120)
}

fn narrated() -> [Value; 2] {
    [
        with(text("Looking it up."), "tokens", "BBH"),
        with(call("c1", "{\"q\":\"tide\"}"), "tokens", "CD"),
    ]
}

fn reasoned() -> Vec<Value> {
    let thought = with(reasoning("Hm."), "tokens", "CB");
    [&[thought][..], &narrated()].concat()
}

/// **Each round of a turn that reasons declares all of the round before it,
/// and the next turn what it repeats**: no later turn sends the reasoning, so
/// the lineage's resume point stays the turn's first request.
#[test]
fn rounds_that_reason_declare_each_other_and_leave_the_next_turn_its_own() {
    run(|| {
        let thought = "the moon pulls on the sea. ".repeat(200);
        let round = |id: &str| Script {
            items: vec![
                with(reasoning(&thought), "tokens", "CB"),
                with(call(id, "{\"q\":\"tide\"}"), "tokens", "CD"),
            ],
            output_tokens: 1_500,
            cut: false,
        };
        let done = || Script {
            items: vec![with(text("Done."), "tokens", "F")],
            output_tokens: 3,
            cut: false,
        };
        let scripts = [round("c1"), round("c2"), done(), done()];
        let mut config = declaring(MIMO, true, &scripts);
        config.context_length = Some(262_144);
        let (mock, core, _dir) = setup(config);
        let answer = turn(&core, &question(), None).unwrap();
        turn(&core, "And low?", Some(&answer.space_id)).unwrap();

        let declared = declared(&mock);
        assert_eq!(declared.len(), 4);
        assert_eq!(declared[0], None);
        let (second, third) = (declared[1].unwrap(), declared[2].unwrap());
        assert!(third >= second + 1_024, "{third} after {second}");
        let next = declared[3].expect("the next turn declares the first request");
        assert!(next < second, "{next} against {second}");

        let reasonings = |body: &Value| {
            let input = body["input"].as_array().unwrap();
            input.iter().filter(|i| i["type"] == "reasoning").count()
        };
        let bodies = mock.items_bodies();
        assert_eq!(
            bodies.iter().map(reasonings).collect::<Vec<_>>(),
            [0, 1, 2, 0]
        );
        assert_eq!(mock.declared_refusals(), 0);
        assert_eq!(mock.declaration_mismatches(), 0);
        assert_eq!(mock.hold_mismatches(), 0);
        assert_eq!(mock.contract_refusals(), Vec::<String>::new());
    });
}

/// **A refused declaration is not made again by the same turn**, where the
/// prefix held the turn's own reasoning: the requests that go on with the
/// answer declare nothing, so none is refused in its turn.
#[test]
fn a_refused_declaration_of_a_turns_own_reasoning_is_forgotten() {
    run(|| {
        let thought = with(
            reasoning(&"the moon pulls on the sea. ".repeat(200)),
            "tokens",
            "CB",
        );
        let script = |items: Vec<Value>, output_tokens, cut| Script {
            items,
            output_tokens,
            cut,
        };
        // A refused request takes its script with it.
        let refused = || script(vec![text("Refused.")], 1, false);
        let scripts = [
            script(
                vec![thought, with(call("c1", "{}"), "tokens", "CD")],
                1_500,
                false,
            ),
            refused(),
            script(vec![with(text("The moon "), "tokens", "BH")], 1_300, true),
            refused(),
            script(vec![with(text("pulls"), "tokens", "BHF")], 1, true),
            script(vec![with(text(" hard."), "tokens", "BHFG")], 1, false),
        ];
        let mut config = declaring(MIMO, true, &scripts);
        config.declared_max_output = Some(131_072);
        config.context_length = Some(262_144);
        config.token_rates = chat_harness::ONE_RUNG_RATES;
        let refuse_next = config.refuse_next_declared.clone();
        let (mock, core, _dir) = setup(config);
        // The round after the tool meets an emptied cache, and its
        // continuation, the first to declare the reasoning, the refusal.
        let evict = mock.evictor();
        core.register_tool(Arc::new(Lookup(Box::new(move || {
            evict();
            *refuse_next.lock().unwrap() = Some("prompt_budget_exceeded");
        }))))
        .unwrap();
        let answer = turn(&core, &question(), None).unwrap();
        assert_eq!(answer.content, "The moon pulls hard.");
        let declared = declared(&mock);
        let declares: Vec<bool> = declared.iter().map(Option::is_some).collect();
        assert_eq!(declares, [false, true, false, true, false, false]);
        assert!(declared[3] > declared[1], "the reasoning with it");
        assert_eq!(mock.declaration_mismatches(), 0);
    });
}

/// **A declared prefix passes an answer only where its tokens are known to
/// be the prompt's**: the engine said so (`replay`), its items are sent as
/// they were given, and the model's format renders them as they were
/// generated. Without any one of them the request declares the prompt before
/// the answer, as a chat request does, and is answered.
#[test]
fn a_declared_prefix_passes_an_answer_on_three_conditions() {
    let declares = |format, replays, items: &[Value]| {
        let config = declaring(format, replays, &round_then_answer(items));
        let (tx, rx) = std::sync::mpsc::channel();
        run(move || {
            let (mock, core, _dir) = setup(config);
            let answer = turn(&core, &question(), None).unwrap();
            assert_eq!(answer.content, "Done.");
            assert_eq!(mock.declared_refusals(), 0);
            assert_eq!(mock.declaration_mismatches(), 0);
            assert_eq!(mock.hold_mismatches(), 0);
            let bodies = mock.items_bodies();
            assert_eq!(bodies.len(), 2);
            tx.send((declared(&mock)[1].unwrap(), bodies.clone()))
                .unwrap();
            // Read from storage, the round is what it was live.
            turn(&core, "And low?", Some(&answer.space_id)).unwrap();
            let sent = |body: &Value| body["input"].as_array().unwrap().clone();
            let live = without_reasoning(&sent(&bodies[1]));
            let stored = sent(&mock.items_bodies()[2]);
            assert_eq!(stored[..live.len()], live[..]);
        });
        rx.recv().unwrap()
    };
    let (past, bodies) = declares(MIMO, true, &narrated());
    // The lengths go back with the items they are of.
    let input = bodies[1]["input"].as_array().unwrap();
    let round = &input[input.len() - 3..input.len() - 1];
    assert_eq!(round, narrated().iter().map(sent).collect::<Vec<_>>());

    let (before, bodies) = declares(MIMO, false, &narrated());
    assert!(
        past >= before + 1_300 - 256,
        "the round's 1,300 tokens are declared: {past} against {before}"
    );
    assert!(!bodies[1]["input"].to_string().contains("tokens"));

    // Blank arguments are sent back as the empty object they ran as.
    let edited = [narrated()[0].clone(), with(call("c1", ""), "tokens", "B")];
    assert_eq!(declares(MIMO, true, &edited).0, before);
    // A round that reasoned is sent back whole, and is declared whole.
    let (declared, bodies) = declares(MIMO, true, &reasoned());
    assert_eq!(declared, past);
    let input = bodies[1]["input"].as_array().unwrap();
    let round = &input[input.len() - 4..input.len() - 1];
    assert_eq!(round, reasoned().iter().map(sent).collect::<Vec<_>>());
    // A format the client does not know might drop something.
    assert_eq!(declares(None, true, &narrated()).0, before);
}

/// **A refused declaration costs no more than it does today**: the turn
/// goes on by one undeclared request, held at the whole prompt's price, and
/// the refusal cost the request fee.
#[test]
fn a_refused_declaration_past_an_answer_falls_back() {
    run(|| {
        let scripts = round_then_answer(&narrated());
        let (mock, core, _dir) = setup(declaring(MIMO, true, &scripts[..1]));
        core.register_tool(Arc::new(Lookup(Box::new(mock.evictor()))))
            .unwrap();
        turn(&core, &question(), None).unwrap();
        let declared = declared(&mock);
        assert_eq!(declared.len(), 3);
        assert!(declared[1].is_some());
        assert_eq!(declared[2], None);
        assert_eq!(mock.declared_refusals(), 1);

        let bodies = mock.items_bodies();
        assert_eq!(bodies[1]["input"], bodies[2]["input"]);
        let charges = mock.chat_charges();
        let whole = chat_harness::REQUEST_FEE
            + u128::from(
                chat_harness::items::prompt_tokens_of(&mock.chat_bodies()[2])
                    + bodies[2]["max_output_tokens"].as_u64().unwrap(),
            );
        assert_eq!(charges[2], Some(whole));
        assert!(charges[1].unwrap() < whole);
        assert_eq!(mock.hold_mismatches(), 0);
        let wallet = core.runtime().block_on(core.wallet_lifecycle("eidola"));
        assert!(wallet.unwrap().iter().all(|c| c.state != "spending"));
    });
}

/// **A continuation declares the answer it goes on from**, and the lengths
/// kept are the whole answer's.
#[test]
fn a_continuation_declares_the_answer_it_goes_on_from() {
    run(|| {
        let begun = with(text("The moon "), "tokens", "BH");
        let scripts = [
            Script {
                items: vec![begun.clone()],
                output_tokens: 1_300,
                cut: true,
            },
            Script {
                items: vec![with(text("pulls."), "tokens", "BHG")],
                output_tokens: 1,
                cut: false,
            },
        ];
        let mut config = declaring(MIMO, true, &scripts);
        config.declared_max_output = Some(131_072);
        config.context_length = Some(262_144);
        config.token_rates = chat_harness::ONE_RUNG_RATES;
        let (mock, core, _dir) = setup(config);
        let answer = turn(&core, &question(), None).unwrap();
        assert_eq!(answer.content, "The moon pulls.");
        let bodies = mock.items_bodies();
        assert_eq!(bodies.len(), 2);
        let last = bodies[1]["input"].as_array().unwrap().last().unwrap();
        assert_eq!(*last, with(sent(&begun), "status", "incomplete"));
        assert!(declared(&mock)[1].unwrap() > 1_300, "past the answer");
        assert_eq!(mock.declaration_mismatches(), 0);
        assert_eq!(mock.declared_refusals(), 0);
        let blocks = stored(&core, &answer.space_id, ActionType::Inference);
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].token_lengths.as_deref(), Some("BHG"));
    });
}

/// **An answer whose stream said it was over is whole**, though what follows
/// its end cannot be read: it is written, and its hold settles, by recovery
/// where no refund came before.
#[test]
fn an_answer_stays_whole_whatever_follows_its_end() {
    for (end, recovered) in [
        (StreamEnd::DoneThenAbort, 0),
        (StreamEnd::DoneThenEvent, 0),
        (StreamEnd::DoneThenFlood, 0),
        (StreamEnd::DoneThenFloodUnrefunded, 1),
    ] {
        run(move || {
            let (mock, core, _dir) = setup(MockConfig {
                chat: ChatBehavior::StreamingMetadataThen(end),
                ..MockConfig::default()
            });
            let answer = turn(&core, "When is high tide?", None).expect("a whole answer");
            assert_eq!(answer.content, chat_harness::STREAM_CONTENT, "{end:?}");
            assert!(answer.response_action_id.is_some());
            let wallet = core.runtime().block_on(core.wallet_lifecycle("eidola"));
            assert!(wallet.unwrap().iter().all(|c| c.state != "spending"));
            assert_eq!(mock.refund_hits(), recovered, "{end:?}");
        });
    }
}

/// **An answer from other weights than were asked is refused**, its text
/// kept from the conversation and its charge settled, and that is the reason
/// given however its stream then ends.
#[test]
fn an_answer_from_other_weights_is_refused() {
    for end in [StreamEnd::Done, StreamEnd::Eof, StreamEnd::Abort] {
        run(move || {
            let (mock, core, _dir) = setup(MockConfig {
                chat: ChatBehavior::StreamingMetadataThen(end),
                answers_as: Some(
                    "sha256:ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
                ),
                ..MockConfig::default()
            });
            let err = turn(&core, "Hello", None).unwrap_err();
            assert!(err.to_string().contains("another model"), "{end:?}: {err}");
            assert_eq!(mock.items_bodies().len(), 1, "and is not asked again");
            let spaces = core.runtime().block_on(core.list_spaces(false)).unwrap();
            assert!(stored(&core, &spaces[0].id, ActionType::Inference).is_empty());
            let wallet = core.runtime().block_on(core.wallet_lifecycle("eidola"));
            assert!(wallet.unwrap().iter().all(|c| c.state != "spending"));
        });
    }
}

/// **An answer cut inside a call goes on in the formats that take its raw text
/// back, and declares all of it**: the request is one such a model's node serves,
/// it declares the finished items and the raw text as what the engine holds, and
/// what comes after declares the whole answer. The raw text and its lengths go
/// with that one request: the lengths kept are the finished call's own.
#[test]
fn an_answer_cut_inside_a_call_declares_all_of_it() {
    const RAW: &str = "<tool_call>\n<function=lookup>";
    for format in ["Qwen4Moe35BA3B", "DeepSeekV41Flash"] {
        run(move || {
            let told = with(text("Looking it up."), "tokens", "BBH");
            let first = with(call("c1", "{\"q\":\"tide\"}"), "tokens", "CD");
            let raw = json!({"type": "unfinished", "content": RAW, "tokens": "L"});
            let second = with(call("c2", "{\"q\":\"tide\"}"), "tokens", "CE");
            let script = |items: &[&Value], output_tokens, cut| Script {
                items: items.iter().map(|i| (*i).clone()).collect(),
                output_tokens,
                cut,
            };
            let scripts = [
                script(&[&told, &first, &raw], 1_300, true),
                script(&[&second], 1_100, false),
                script(&[&text("Done.")], 3, false),
            ];
            let mut config = declaring(Some(format), true, &scripts);
            config.declared_max_output = Some(131_072);
            config.context_length = Some(262_144);
            config.token_rates = chat_harness::ONE_RUNG_RATES;
            let (mock, core, _dir) = setup(config);
            let answer = turn(&core, &question(), None).unwrap();
            assert_eq!(answer.content, "Done.");

            let bodies = mock.items_bodies();
            assert_eq!(bodies.len(), 3);
            let ends = |body: &Value, with: &[Value]| {
                let input = body["input"].as_array().unwrap();
                assert_eq!(input[input.len() - with.len()..], *with);
            };
            ends(&bodies[1], &[sent(&told), sent(&first), sent(&raw)]);
            let outputs = ["c1", "c2"].map(|id| output(id, "found \"tide\""));
            let round = [sent(&told), sent(&first), sent(&second)];
            ends(&bodies[2], &[&round[..], &outputs].concat());
            let declared = declared(&mock);
            assert!(declared[1].unwrap() > 1_300, "{declared:?}: past the cut");
            // The mock reports a prompt by its text, which for the first answer's
            // is far under the 1,300 tokens it says they were.
            let question = declared[1].unwrap() - 1_300;
            assert!(
                declared[2].unwrap() > question + 1_000,
                "{declared:?}: past the whole answer"
            );
            assert_eq!(mock.declaration_mismatches(), 0);
            assert_eq!(mock.declared_refusals(), 0);
            assert_eq!(mock.hold_mismatches(), 0);
            assert_eq!(mock.contract_refusals(), Vec::<String>::new());
            let blocks = stored(&core, &answer.space_id, ActionType::ToolCall);
            let lengths: Vec<_> = blocks.iter().map(|b| b.token_lengths.clone()).collect();
            assert_eq!(lengths, ["BBH", "CD", "CE"].map(|l| Some(l.to_string())));
        });
    }
}

/// **What a length left of a call is no part of an answer**: a turn whose answer
/// ends in an unfinished item, and can no longer be continued, shows, stores and sends on only what was finished,
/// runs a call that was, and is cut off without offering to be continued.
#[test]
fn an_unfinished_item_is_neither_stored_nor_sent() {
    const RAW: &str = "<tool_call>\n<function=lookup>";
    let unfinished = || json!({"type": "unfinished", "content": RAW, "tokens": "L"});
    let notice = chat_harness::items::not_continuable;
    run(move || {
        let scripts = [
            Script {
                items: vec![
                    with(text("Looking it up."), "tokens", "BBH"),
                    with(call("c1", "{\"q\":\"tide\"}"), "tokens", "CD"),
                    notice(),
                    unfinished(),
                ],
                output_tokens: 30,
                cut: true,
            },
            Script {
                items: vec![
                    with(text("High at noon."), "tokens", "BBH"),
                    notice(),
                    unfinished(),
                ],
                output_tokens: 20,
                cut: true,
            },
            Script {
                items: vec![text("Low at six.")],
                output_tokens: 5,
                cut: false,
            },
        ];
        let (mock, core, _dir) = setup(declaring(MIMO, true, &scripts));
        let answer = turn(&core, "When is high tide?", None).unwrap();
        assert_eq!(answer.content, "High at noon.");
        assert!(answer.truncated && !answer.continuable);
        turn(&core, "And low?", Some(&answer.space_id)).unwrap();

        let bodies = mock.items_bodies();
        assert_eq!(bodies.len(), 3);
        for body in &bodies {
            assert!(!body["input"].to_string().contains("tool_call>"), "{body}");
            assert!(!body["input"].to_string().contains("unfinished"), "{body}");
        }
        let input = bodies[1]["input"].as_array().unwrap();
        assert_eq!(input.last(), Some(&output("c1", "found \"tide\"")));
        // The lengths of the item before it can reach into its text.
        for (kind, lengths) in [
            (ActionType::ToolCall, &[Some("BBH"), None][..]),
            (ActionType::Inference, &[None]),
        ] {
            let blocks = stored(&core, &answer.space_id, kind);
            let held = blocks.iter().map(|b| b.token_lengths.as_deref());
            assert_eq!(held.take(lengths.len()).collect::<Vec<_>>(), lengths);
            for block in blocks {
                let held = [block.text_content, block.data, block.tool_name];
                assert!(!held.iter().flatten().any(|text| text.contains("<")));
            }
        }
        assert_eq!(mock.contract_refusals(), Vec::<String>::new());
        assert_eq!(mock.hold_mismatches(), 0);
    });
}
