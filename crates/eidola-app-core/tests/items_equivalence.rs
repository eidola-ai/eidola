//! A stored conversation is the same prompt asked for as items as it was asked
//! for as a chat completion: one profile, its next request written both ways,
//! and each rendered by the node's own code in every format, token for token.
//!
//! One thing can differ: a node writes an item's tool `type` first, and a chat
//! completion lists it as this client's JSON has it. That is `type` first too
//! in a build whose `serde_json` keeps the order of members (`preserve_order`,
//! which the desktop app's dependencies turn on), and `function` first in one
//! that sorts them. There, a turn that offers tools is a different prompt in
//! every format that shows the model the tool's whole JSON (all but DeepSeek),
//! and the same one once the chat completion's tools are turned round.

mod chat_harness;
#[path = "../../eidola-server-engine/tests/common/fixture.rs"]
mod node_fixture;

use std::path::Path;
use std::sync::{Arc, Mutex};

use chat_harness::items::Script;
use chat_harness::{ChatBehavior, Cut, MODEL, MockConfig, MockServer, with_account};
use eidola_app_core::{AppCore, ChatStreamEvent};
use eidola_engine::secret::SaltDeriver;
use eidola_server_engine::config::{ExecutorKind, WeightsStorage};
use eidola_server_engine::model::LoadedModel;
use eidola_server_engine::{api, items, pipeline};
use serde_json::{Value, json};

type Build = fn(&Path) -> std::io::Result<()>;

/// A model of each prompt format.
const MODELS: [(&str, Build); 5] = [
    ("mimo", node_fixture::ensure_dev_model),
    ("deepseek", node_fixture::ensure_deepseek_dev_model),
    ("qwen38", node_fixture::ensure_qwen_dev_model),
    ("qwen35", node_fixture::ensure_qwen35_dev_model),
    ("qwen4", node_fixture::ensure_qwen4_dev_model),
];

/// The bytes of `body`, its tools listed `type` first where `turned`.
fn bytes(body: &Value, turned: bool) -> Vec<u8> {
    let mut body = body.clone();
    body["model"] = json!("m");
    if body.get("messages").is_some() {
        // As the gateway asks a node.
        body["stream_options"] = json!({"include_usage": true});
    }
    let Some(tools) = body.get("tools").filter(|_| turned).cloned() else {
        return serde_json::to_vec(&body).unwrap();
    };
    body.as_object_mut().unwrap().remove("tools");
    let tools: Vec<String> = tools
        .as_array()
        .unwrap()
        .iter()
        .map(|tool| format!(r#"{{"type":"function","function":{}}}"#, tool["function"]))
        .collect();
    let rest = body.to_string();
    let rest = rest.strip_suffix('}').unwrap();
    format!(r#"{rest},"tools":[{}]}}"#, tools.join(",")).into_bytes()
}

/// What a request renders to, or why it is refused.
fn rendered(
    model: &LoadedModel,
    salts: &SaltDeriver,
    body: &Value,
    turned: bool,
) -> Result<Vec<u32>, String> {
    let request = if body.get("input").is_some() {
        items::parse_request(&bytes(body, false), "m").map(|(request, _)| request)
    } else {
        api::parse_request(&bytes(body, turned), "m")
    };
    request
        .and_then(|request| pipeline::prepare(model, salts, 1 << 24, 1, request))
        .map(|prepared| prepared.request.prompt)
        .map_err(|e| format!("{e:?}"))
}

/// A tool that says what it was given.
struct Echo;

impl eidola_app_core::tools::Tool for Echo {
    fn name(&self) -> &str {
        chat_harness::TOOL_NAME
    }
    fn description(&self) -> &str {
        "Echo."
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {"text": {"type": "string"}}})
    }
    fn call<'a>(&'a self, arguments: Value) -> eidola_app_core::tools::ToolFuture<'a> {
        Box::pin(async move { Ok(format!("echoed {arguments}")) })
    }
}

/// What is asked next of a profile.
enum Next {
    /// An answer to this post.
    Reply {
        space: String,
        participant: String,
        post: String,
    },
    /// The rest of this answer.
    Continue(String),
}

fn ask(core: &AppCore, next: &Next) {
    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
    let asked = match next {
        Next::Reply {
            space,
            participant,
            post,
        } => core.runtime().block_on(core.respond_stream_as(
            space.clone(),
            participant.clone(),
            post.clone(),
            tx,
        )),
        Next::Continue(answer) => core
            .runtime()
            .block_on(core.continue_stream(answer.clone(), tx)),
    };
    asked.expect("the next request is answered");
}

fn copy(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        if entry.file_type().unwrap().is_dir() {
            copy(&entry.path(), &to.join(entry.file_name()));
        } else if entry.file_type().unwrap().is_file() {
            std::fs::copy(entry.path(), to.join(entry.file_name())).unwrap();
        }
    }
}

/// The first request `next` sends from a copy of `profile`, by either API.
fn first_request(mock: &MockServer, profile: &Path, case: (&Next, bool), by_items: bool) -> Value {
    let (next, tools) = case;
    let dir = tempfile::tempdir().unwrap();
    copy(profile, dir.path());
    let core = chat_harness::reopen_core(&dir, &mock.base_url);
    if tools {
        core.register_tool(Arc::new(Echo)).unwrap();
    }
    if by_items {
        core.test_ask_for_items();
    }
    let (chats, items) = (mock.chat_bodies().len(), mock.items_bodies().len());
    ask(&core, next);
    if by_items {
        mock.items_bodies().swap_remove(items)
    } else {
        assert_eq!(mock.items_bodies().len(), items);
        mock.chat_bodies().swap_remove(chats)
    }
}

/// A stored conversation and what is asked of it next.
struct Case {
    name: &'static str,
    config: MockConfig,
    /// Whether its agent is offered a tool.
    tools: bool,
    /// Whether the conversation itself was had in items.
    by_items: bool,
    converse: fn(&AppCore) -> Next,
}

fn agent(core: &AppCore, space: &str) -> String {
    let all = core
        .runtime()
        .block_on(core.list_space_participants(space.to_string()));
    let mut all = all.unwrap().into_iter();
    all.find(|p| p.kind == eidola_app_core::ParticipantKind::Agent)
        .unwrap()
        .id
}

fn turn(core: &AppCore, prompt: &str, space: Option<&str>) -> eidola_app_core::ChatResult {
    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
    let space = space.map(str::to_string);
    core.runtime()
        .block_on(core.chat_stream(prompt.into(), MODEL.into(), space, tx))
        .unwrap()
}

/// A post in `space`, in reply to `to`, to be answered by its agent.
fn posted(core: &AppCore, space: &str, text: &str, to: Option<&str>) -> Next {
    let to = to.map(str::to_string);
    let post = core
        .runtime()
        .block_on(core.post_reply(text.into(), Some(space.into()), to))
        .unwrap();
    Next::Reply {
        space: space.into(),
        participant: agent(core, space),
        post: post.action_id,
    }
}

/// Two turns, then a third asked.
fn three_turns(core: &AppCore) -> Next {
    let first = turn(core, "When is high tide?\n\n  (here)", None);
    turn(core, "Why — and for how long?", Some(&first.space_id));
    posted(core, &first.space_id, "And tomorrow?", None)
}

/// Two branches under the first answer, one quoting nothing of the other.
fn branched(core: &AppCore) -> Next {
    let first = turn(core, "When is high tide?", None);
    turn(core, "Left branch.", Some(&first.space_id));
    let answer = first.response_action_id.unwrap();
    posted(core, &first.space_id, "Right branch.", Some(&answer))
}

/// A question edited after it was answered, and an answer written again.
fn edited(core: &AppCore) -> Next {
    let first = turn(core, "When is high tide?", None);
    let answer = first.response_action_id.unwrap();
    let rt = core.runtime();
    rt.block_on(core.regenerate(answer, MODEL.into())).unwrap();
    let asked = posted(core, &first.space_id, "And low tide?", None);
    let Next::Reply { post, .. } = &asked else {
        unreachable!()
    };
    let edit = rt.block_on(core.edit_post(post.clone(), "And low tide, here?".into()));
    Next::Reply {
        space: first.space_id.clone(),
        participant: agent(core, &first.space_id),
        post: edit.unwrap().action_id,
    }
}

/// Another agent's answers beside the one asked.
fn of_two_agents(core: &AppCore) -> Next {
    let first = turn(core, "When is high tide?", None);
    let space = first.space_id;
    let rt = core.runtime();
    let added = rt.block_on(core.add_space_participant(
        space.clone(),
        eidola_app_core::NewParticipant {
            label: "Ada".into(),
            model_ref: Some(MODEL.into()),
            system_prompt: Some("You are Ada.".into()),
            notify_policy: "explicit".into(),
            reasoning_effort: None,
        },
    ));
    let ada = added.unwrap().id;
    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
    let answer = first.response_action_id.unwrap();
    rt.block_on(core.respond_stream_as(space.clone(), ada, answer, tx))
        .unwrap();
    posted(core, &space, "And you?", None)
}

/// An answer cut off, its rest asked for.
fn cut_off(core: &AppCore) -> Next {
    let first = turn(core, "When is high tide?", None);
    Next::Continue(first.response_action_id.unwrap())
}

/// An answer cut off and left so, and another turn asked.
fn left_cut_off(core: &AppCore) -> Next {
    let first = turn(core, "When is high tide?", None);
    posted(core, &first.space_id, "Go on then.", None)
}

fn chat(name: &'static str, chat: ChatBehavior, converse: fn(&AppCore) -> Next) -> Case {
    Case {
        name,
        tools: name.contains("tool"),
        config: MockConfig {
            chat,
            ..MockConfig::default()
        },
        by_items: false,
        converse,
    }
}

fn cases() -> Vec<Case> {
    use ChatBehavior as B;
    let cut = |cut| B::ContinueAfterLength { cut, again: false };
    let call = |id: &str, arguments: &str, namespace: Option<&str>| {
        let mut call = json!({"type": "function_call", "call_id": id,
            "name": chat_harness::TOOL_NAME, "arguments": arguments});
        if let Some(namespace) = namespace {
            call["namespace"] = json!(namespace);
        }
        call
    };
    let reasoning = |text: &str| json!({"type": "reasoning", "content": text});
    let message =
        |text: &str, phase: &str| json!({"type": "message", "content": text, "phase": phase});
    let script = |items: Vec<Value>| Script {
        items,
        output_tokens: 40,
        cut: false,
    };
    let interleaved = [
        script(vec![
            reasoning("Two sources."),
            message("First one.", "commentary"),
            call("c1", "{\"text\": \"a\" }", None),
            reasoning("Then the other."),
            call("c2", "", None),
        ]),
        script(vec![
            message("", "commentary"),
            call("c3", "{\"text\":\"b\"}", None),
        ]),
        script(vec![
            reasoning("They agree."),
            message("High at noon.", "final_answer"),
        ]),
    ];
    let mut cases = vec![
        chat("answers that reasoned", B::OkStreaming, three_turns),
        chat(
            "a narrated, reasoned tool round",
            B::NarratedToolRound,
            three_turns,
        ),
        chat(
            "several tool rounds",
            B::ToolRoundsStreaming(3),
            three_turns,
        ),
        chat("two branches", B::OkStreaming, branched),
        chat("an edit and a regeneration", B::OkStreaming, edited),
        chat(
            "another agent's answers",
            B::ToolRoundsStreaming(1),
            of_two_agents,
        ),
        chat("reasoning cut off, continued", cut(Cut::Reasoning), cut_off),
        chat("an answer cut off, continued", cut(Cut::Answer), cut_off),
        chat("an answer cut off, left", cut(Cut::Answer), left_cut_off),
    ];
    cases.push(Case {
        name: "interleaved rounds",
        tools: true,
        config: MockConfig {
            chat: B::StreamingWithMetadataRefund,
            items_script: Arc::new(Mutex::new(interleaved.into())),
            ..MockConfig::default()
        },
        by_items: true,
        converse: three_turns,
    });
    cases
}

#[test]
fn a_stored_conversation_is_the_same_prompt_either_way() {
    let models: Vec<(&str, LoadedModel)> = MODELS
        .into_iter()
        .map(|(name, build)| {
            let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("equivalence-{name}"));
            build(&dir).unwrap();
            let hash = node_fixture::weights_hash_of(&dir);
            let storage = WeightsStorage::DevWritable;
            let model = LoadedModel::load(&dir, &hash, storage, ExecutorKind::Cpu).unwrap();
            (name, model)
        })
        .collect();
    let salts = SaltDeriver::new();
    let sorted = json!({"type": 0, "function": 0})
        .to_string()
        .starts_with(r#"{"f"#);
    let upstream = tokio::runtime::Runtime::new().unwrap();
    let mut differ = Vec::new();
    let mut same = 0;
    for case in cases() {
        let mock = upstream.block_on(chat_harness::start(case.config.clone()));
        let (_, core, dir) = chat_harness::core_for(case.config);
        let moved = core.set_base_url("eidola", mock.base_url.clone());
        core.runtime().block_on(moved).unwrap();
        with_account(&core);
        if case.tools {
            core.register_tool(Arc::new(Echo)).unwrap();
        }
        if case.by_items {
            core.test_ask_for_items();
        }
        let next = (case.converse)(&core);
        drop(core);

        let chat = first_request(&mock, dir.path(), (&next, case.tools), false);
        let items = first_request(&mock, dir.path(), (&next, case.tools), true);
        assert!(chat.get("messages").is_some() && items.get("input").is_some());
        // A branched space offers its own.
        let tools = items.get("tools").is_some();
        assert_eq!(chat.get("tools").is_some(), tools);
        assert!(tools || !case.tools);
        let mut renders = 0;
        for (format, model) in &models {
            let as_sent = rendered(model, &salts, &chat, false);
            let turned = rendered(model, &salts, &chat, true);
            match (turned, rendered(model, &salts, &items, false)) {
                (Ok(a), Ok(b)) if a == b => {
                    renders += 1;
                    let differs = sorted && tools && *format != "deepseek";
                    assert_eq!(as_sent == Ok(b), !differs, "{} in {format}", case.name);
                }
                // Neither API continues an answer in a format that cannot.
                (Err(a), Err(b)) if matches!(next, Next::Continue(_)) => {
                    assert!(a.contains("cannot continue") && b.contains("cannot continue"));
                }
                (a, b) => differ.push(format!(
                    "{} in {format}:\n{chat:#}\n{items:#}\n{:?}\n{:?}",
                    case.name,
                    a.map(|t| t.len()),
                    b.map(|t| t.len())
                )),
            }
        }
        println!("{}: {renders} formats", case.name);
        same += renders;
    }
    assert!(differ.is_empty(), "{}", differ.join("\n\n"));
    assert_eq!(same, 8 * 5 + 2 * 2);
}
