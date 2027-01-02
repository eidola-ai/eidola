//! The conversation in the reader's language, and what a screen reader is told
//! that the page shows by colour, position or arrival alone.

use crate::a11y;
use crate::panes::probes_on;

use eidola_app_core::{
    IncomingReference, ParticipantInfo, PostBlock, PostNode, PostParticipant, PostReference,
    PostTrace, TraceEntry,
};
use eidola_gui::probe::{self, ProbeEntry};
use eidola_gui::space::StreamingResponse;
use eidola_gui::space_view::SpaceView;
use eidola_gui::stores::{Stores, StoresStub};
use eidola_gui::window_input::WindowInput;
use gpui::{AnyWindowHandle, AppContext, Entity, Role, TestAppContext};
use gpui_component::Root;

fn agent(id: &str, label: &str) -> ParticipantInfo {
    ParticipantInfo {
        id: id.into(),
        kind: eidola_app_core::ParticipantKind::Agent,
        label: label.into(),
        ..human()
    }
}

fn human() -> ParticipantInfo {
    ParticipantInfo {
        id: eidola_app_core::HUMAN_PARTICIPANT_ID.into(),
        scope: "global".into(),
        source: eidola_app_core::ParticipantSource::Referenced,
        kind: eidola_app_core::ParticipantKind::Human,
        label: "user".into(),
        model_ref: None,
        model_notices: Vec::new(),
        system_prompt: None,
        notify_policy: "explicit".into(),
        reasoning_effort: None,
        role: "member".into(),
        seed: None,
        reference: None,
    }
}

/// A post by the reader, or by an agent when `agent` names one.
fn post(id: &str, parent: Option<&str>, agent: Option<&str>, text: &str) -> PostNode {
    PostNode {
        action_id: id.into(),
        item_id: format!("item-{id}"),
        parent_action_id: parent.map(Into::into),
        participant: PostParticipant {
            kind: if agent.is_some() {
                eidola_app_core::ParticipantKind::Agent
            } else {
                eidola_app_core::ParticipantKind::Human
            },
            label: agent.unwrap_or("user").into(),
        },
        action_type: if agent.is_some() {
            eidola_app_core::ActionType::Inference
        } else {
            eidola_app_core::ActionType::UserInput
        },
        generation: 0,
        generation_count: 1,
        is_current: true,
        model: None,
        credits_consumed: None,
        relation: None,
        depth: 0,
        is_branch: false,
        blocks: vec![PostBlock {
            id: format!("block-{id}"),
            block_type: "text".into(),
            text: Some(text.into()),
            tool_name: None,
            tool_call_id: None,
            data: None,
        }],
        references: Vec::new(),
        // 21:05 UTC, which the gutter shows without a time zone.
        created_at: 21 * 3_600_000 + 5 * 60_000,
        truncated: false,
        continuable: false,
    }
}

fn open(
    cx: &mut TestAppContext,
    posts: Vec<PostNode>,
) -> (AnyWindowHandle, Entity<SpaceView>, Stores) {
    let roster = vec![human(), agent("gemma", "Gemma"), agent("kimi", "Kimi")];
    open_among(cx, roster, posts)
}

fn open_among(
    cx: &mut TestAppContext,
    roster: Vec<ParticipantInfo>,
    posts: Vec<PostNode>,
) -> (AnyWindowHandle, Entity<SpaceView>, Stores) {
    let stores = cx.update(|cx| {
        gpui_component::init(cx);
        eidola_gui::theme::install(cx);
        eidola_gui::install_host_services(cx);
        Stores::stub_with(
            StoresStub {
                participants: Some(("s".to_string(), roster)),
                ..Default::default()
            },
            cx,
        )
    });
    let held = stores.clone();
    let mut inner = None;
    // The size a default window takes on the test display.
    let window: AnyWindowHandle = cx
        .open_window(
            gpui::size(gpui::px(1536.), gpui::px(1080.)),
            |window, cx| {
                let view = cx.new(|cx| {
                    SpaceView::new(held, Some("s".into()), WindowInput::new(cx), window, cx)
                });
                inner = Some(view.clone());
                Root::new(view, window, cx)
            },
        )
        .into();
    let view = inner.unwrap();
    let space = view.read_with(cx, |v, _| v.space().clone());
    cx.update(|cx| space.update(cx, |s, cx| s.set_post_tree_for_test(posts, cx)));
    draw(cx, window);
    (window, view, stores)
}

fn draw(cx: &mut TestAppContext, window: AnyWindowHandle) {
    cx.update_window(window, |_, window, _| window.refresh())
        .unwrap();
    cx.run_until_parked();
}

fn entries(cx: &mut TestAppContext, window: AnyWindowHandle) -> Vec<(String, ProbeEntry)> {
    probe::clear_window(window.window_id().as_u64());
    draw(cx, window);
    probe::window_entries(window.window_id().as_u64())
}

#[track_caller]
fn entry<'a>(entries: &'a [(String, ProbeEntry)], name: &str) -> &'a ProbeEntry {
    entries
        .iter()
        .find(|(n, _)| n == name)
        .map(|(_, e)| e)
        .unwrap_or_else(|| {
            panic!(
                "{name} missing from {:?}",
                entries.iter().map(|(n, _)| n).collect::<Vec<_>>()
            )
        })
}

#[track_caller]
fn assert_label(entries: &[(String, ProbeEntry)], name: &str, role: Role, label: &str) {
    let entry = entry(entries, name);
    assert_eq!(entry.role, role, "{name} role");
    assert_eq!(entry.label.as_ref(), label, "{name} label");
}

fn speak(cx: &mut TestAppContext, tag: &str) {
    cx.update(|cx| eidola_gui::i18n::apply(tag, cx));
    cx.run_until_parked();
}

fn press(cx: &mut TestAppContext, window: AnyWindowHandle, key: &'static str) {
    let key = gpui::Keystroke::parse(key).unwrap();
    cx.update_window(window, |_, window, cx| {
        window.dispatch_keystroke(key, cx);
    })
    .unwrap();
    cx.run_until_parked();
}

/// Bylines and times are kept in a snapshot and the title on the window, so an
/// open conversation is where a stale language would show.
#[gpui::test]
fn an_open_conversation_follows_a_change_of_language(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view, _) = open(cx, vec![post("a1", None, None, "bonjour")]);

    assert_label(
        &entries(cx, window),
        "space/post/0",
        Role::Article,
        "You · 9:05 PM",
    );

    speak(cx, "fr");
    let seen = entries(cx, window);
    assert_label(&seen, "space/post/0", Role::Article, "Vous · 21:05");
    assert_label(&seen, "space/conversation", Role::Main, "Conversation");
    assert_label(
        &seen,
        "space/minimap",
        Role::Navigation,
        "Carte de la conversation",
    );
    assert_label(
        &seen,
        "space/minimap/cell/0/0",
        Role::Button,
        "Vous\u{a0}: bonjour",
    );
    view.read_with(cx, |v, _| {
        assert_eq!(v.window_title_for_test(), Some("Nouvel espace"))
    });
}

#[gpui::test]
fn a_posts_verbs_and_the_composer_speak_the_readers_language(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view, _) = open(
        cx,
        vec![
            post("a1", None, None, "hola"),
            post("a2", Some("a1"), Some("Gemma"), "qué tal"),
        ],
    );
    speak(cx, "es");
    cx.update(|cx| view.update(cx, |v, cx| v.reveal_post_affordances_for_test("a1", cx)));
    let seen = entries(cx, window);
    assert_label(
        &seen,
        "space/post/0/edit",
        Role::Button,
        "Editar este mensaje",
    );
    cx.update(|cx| view.update(cx, |v, cx| v.reveal_post_affordances_for_test("a2", cx)));
    let seen = entries(cx, window);
    assert_label(
        &seen,
        "space/post/1/regenerate",
        Role::Button,
        "Regenerar esta respuesta",
    );
    cx.update(|cx| view.update(cx, |v, cx| v.set_band_menu_for_test(Some("a1"), cx)));
    let seen = entries(cx, window);
    assert_label(
        &seen,
        "space/band/menu/ask/0",
        Role::Button,
        "Pedir a Gemma que responda aquí",
    );
}

/// A turn's summary inflects with its count, and the figure is in the reader's
/// grouping.
#[gpui::test]
fn a_turns_summary_is_one_message_in_every_language(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view, _) = open(cx, vec![post("a1", None, None, "hi")]);
    let space = view.read_with(cx, |v, _| v.space().clone());
    let call = |n: usize| TraceEntry::Tool {
        action_id: format!("call-{n}"),
        request_id: None,
        call_id: format!("call-{n}"),
        name: String::new(),
        arguments: "{}".into(),
        result: None,
    };
    cx.update(|cx| {
        space.update(cx, |s, cx| {
            s.seed_traces_for_test(vec![PostTrace {
                id: "turn".into(),
                anchor_action_id: "a1".into(),
                participant_label: "Gemma".into(),
                unanswered: true,
                entries: vec![call(1), call(2)],
            }]);
            s.toggle_trace("turn", cx);
        })
    });
    for (tag, summary, round) in [
        (
            "en",
            "Gemma — 2 tool calls · no response",
            "Round 1: (unnamed tool) — not run",
        ),
        (
            "fr",
            "Gemma — 2 appels d’outils · aucune réponse",
            "Étape 1\u{a0}: (outil sans nom) — non exécuté",
        ),
        (
            "zh-Hant",
            "Gemma——2 次工具呼叫 · 沒有回覆",
            "第 1 輪：（未命名的工具）——未執行",
        ),
    ] {
        speak(cx, tag);
        let seen = entries(cx, window);
        let line = entry(&seen, "space/post/0/trace/0");
        assert_eq!(line.value.as_deref(), Some(summary), "{tag}");
        assert_eq!(
            entry(&seen, "space/post/0/trace/0/round/1").label.as_ref(),
            round,
            "{tag}"
        );
    }
}

/// The dots show which branch is open by strength and which is busy by colour,
/// so each says its place, its count and what is happening on it.
#[gpui::test]
fn a_branch_dot_says_its_place_and_what_is_happening_on_it(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view, _) = open(
        cx,
        vec![
            post("a1", None, None, "question"),
            post("a2", Some("a1"), Some("Gemma"), "one answer"),
        ],
    );
    let space = view.read_with(cx, |v, _| v.space().clone());
    cx.update(|cx| {
        space.update(cx, |s, cx| {
            s.push_streaming_turn_for_test(
                Some("kimi".into()),
                Some("a1".into()),
                StreamingResponse::default(),
                cx,
            )
        })
    });
    let seen = entries(cx, window);
    assert_label(&seen, "space/band/dot/0", Role::Button, "Branch 1 of 2");
    assert_label(
        &seen,
        "space/band/dot/1",
        Role::Button,
        "Branch 2 of 2, reply in progress",
    );

    speak(cx, "zh-Hans");
    assert_label(
        &entries(cx, window),
        "space/band/dot/1",
        Role::Button,
        "第 2 个分支，共 2 个，正在回复",
    );
}

fn spoken(entries: &[(String, ProbeEntry)]) -> Vec<String> {
    entries
        .iter()
        .filter(|(name, _)| name.starts_with("space/announcement/"))
        .map(|(_, e)| {
            assert_eq!(e.role, Role::Status);
            e.value
                .clone()
                .expect("the sentence is the value")
                .to_string()
        })
        .collect()
}

/// A reply whose connection was lost says so, on screen and aloud, until it
/// goes on, and in no ending of its turn is that left behind.
#[gpui::test]
fn a_reconnecting_reply_says_so_until_it_goes_on_or_ends(cx: &mut TestAppContext) {
    use eidola_app_core::{ChatStreamEvent, error::AppError};
    let _guard = probes_on();
    let (window, view, _) = open(cx, vec![post("a1", None, None, "question")]);
    let space = view.read_with(cx, |v, _| v.space().clone());
    let error = || AppError::Network {
        message: "stream read failed".into(),
    };
    for ending in ["goes on", "finished", "failed", "collided"] {
        for (locale, line) in [
            ("en", "Connection lost. Reconnecting…"),
            ("es", "Se perdió la conexión. Reconectando…"),
            ("fr", "Connexion perdue. Reconnexion…"),
            ("zh-Hans", "连接已断开。正在重新连接…"),
            ("zh-Hant", "連線已中斷。正在重新連線…"),
        ] {
            speak(cx, locale);
            let seq = cx.update(|cx| {
                space.update(cx, |s, cx| {
                    let response = StreamingResponse {
                        content: "The tide turns ".into(),
                        ..Default::default()
                    };
                    let seq = s.push_streaming_turn_for_test(
                        Some("kimi".into()),
                        Some("a1".into()),
                        response,
                        cx,
                    );
                    s.take_stream_event_for_test(seq, &ChatStreamEvent::Reconnecting(true), cx);
                    seq
                })
            });
            let shown = format!("space/streaming/{seq}/reconnecting");
            let said = format!("space/announcement/reconnecting/{seq}");
            let seen = entries(cx, window);
            assert_label(&seen, &shown, Role::Label, line);
            let announced = entry(&seen, &said);
            assert_eq!(announced.role, Role::Status);
            assert_eq!(announced.value.as_deref(), Some(line));

            cx.update(|cx| {
                space.update(cx, |s, cx| match ending {
                    "goes on" => {
                        s.take_stream_event_for_test(
                            seq,
                            &ChatStreamEvent::Reconnecting(false),
                            cx,
                        );
                        assert!(s.streams().iter().any(|t| t.seq == seq));
                    }
                    "finished" => s.finish_streaming_turn_for_test(seq, cx),
                    "failed" => s.fail_revision_for_test(seq, error(), cx),
                    _ => s.collide_revision_for_test(seq, cx),
                })
            });
            let left = entries(cx, window);
            assert!(
                !left.iter().any(|(name, _)| *name == shown || *name == said),
                "{ending}"
            );
            cx.update(|cx| space.update(cx, |s, cx| s.finish_streaming_turn_for_test(seq, cx)));
        }
    }
}

/// The notices are announced in full wherever the reader is, without their
/// buttons: a pause after what is being said, a failure at once.
#[gpui::test]
fn a_pause_and_a_failure_are_announced_in_full(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view, _) = open(cx, vec![post("a1", None, None, "question")]);
    let space = view.read_with(cx, |v, _| v.space().clone());

    cx.update(|cx| {
        space.update(cx, |s, cx| {
            s.emit_cascade_paused_for_test(4, 4, "a1".into(), cx)
        })
    });
    let tree = a11y::tree(cx, window);
    let pause = tree.probed("space/cascade");
    assert!(pause.is(Role::Alert));
    assert_eq!(pause.live(), Some("Polite"));
    assert_eq!(
        pause.label.as_deref(),
        Some(
            "Replies paused — the conversation reached its cascade limit (4). \
             Ask to continue."
        )
    );
    assert_eq!(tree.probed("space/cascade/dismiss").live(), Some("Off"));

    cx.update(|cx| {
        space.update(cx, |s, cx| {
            s.push_streaming_turn_for_test(
                Some("gemma".into()),
                Some("a1".into()),
                StreamingResponse::default(),
                cx,
            );
            s.apply_turn_failure_for_test(
                "gemma",
                "a1",
                eidola_app_core::error::AppError::Network {
                    message: "connection reset".into(),
                },
                cx,
            );
        })
    });
    let tree = a11y::tree(cx, window);
    let failure = tree.probed("space/error");
    assert_eq!(failure.live(), Some("Assertive"));
    assert_eq!(
        failure.label.as_deref(),
        Some("Request failed\nA network request failed. Details: “connection reset”")
    );
    assert_eq!(tree.probed("space/error/retry").live(), Some("Off"));

    probe::set_probes_enabled(false);
}

/// A reply is told once, when it ends: nothing while it streams, one sentence
/// after, and a second one for the next reply even by the same participant.
#[gpui::test]
fn a_reply_is_announced_once_when_it_ends(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let question = post("a1", None, None, "question");
    let first = post("a2", Some("a1"), Some("Gemma"), "one");
    let second = post("a3", Some("a2"), Some("Gemma"), "two");
    let (window, view, _) = open(cx, vec![question.clone()]);
    let space = view.read_with(cx, |v, _| v.space().clone());
    let start = |cx: &mut TestAppContext, target: &str| {
        cx.update(|cx| {
            space.update(cx, |s, cx| {
                s.push_streaming_turn_for_test(
                    Some("gemma".into()),
                    Some(target.into()),
                    StreamingResponse::default(),
                    cx,
                )
            })
        })
    };

    let seq = start(cx, "a1");
    for delta in ["on", "e"] {
        cx.update(|cx| space.update(cx, |s, cx| s.push_content_delta_for_test(seq, delta, cx)));
        cx.run_until_parked();
        assert!(spoken(&entries(cx, window)).is_empty());
    }
    let finish = |cx: &mut TestAppContext, seq, nodes: Vec<PostNode>, declined| {
        cx.update(|cx| {
            space.update(cx, |s, cx| {
                s.apply_turn_success_for_test(seq, nodes, declined, cx)
            })
        });
        cx.run_until_parked();
    };
    finish(cx, seq, vec![question.clone(), first.clone()], false);
    assert_eq!(spoken(&entries(cx, window)), ["Gemma replied."]);

    let seq = start(cx, "a2");
    finish(
        cx,
        seq,
        vec![question.clone(), first.clone(), second.clone()],
        false,
    );
    assert_eq!(
        spoken(&entries(cx, window)),
        ["Gemma replied.", "Gemma replied."]
    );

    let seq = start(cx, "a3");
    finish(cx, seq, vec![question, first, second], true);
    speak(cx, "es");
    assert_eq!(
        spoken(&entries(cx, window)).last().map(String::as_str),
        Some("No se escribió ninguna respuesta.")
    );
}

/// The menu holds the keyboard while it stands, its arrows move over the rows,
/// and closing it puts the reader back where they were.
#[gpui::test]
fn the_context_menu_takes_the_keyboard_and_gives_it_back(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view, _) = open(cx, vec![post("a1", None, None, "words to copy")]);
    let focused = |cx: &mut TestAppContext| {
        cx.update_window(window, |_, window, cx| window.focused(cx))
            .unwrap()
    };
    let before = focused(cx);
    let menu = |cx: &mut TestAppContext| {
        cx.update_window(window, |_, window, cx| {
            view.update(cx, |v, cx| v.open_context_menu_for_test("a1", window, cx))
        })
        .unwrap();
        draw(cx, window);
    };

    menu(cx);
    assert_ne!(focused(cx), before, "the menu holds the keyboard");
    speak(cx, "zh-Hant");
    let seen = entries(cx, window);
    assert_label(&seen, "space/context-menu", Role::Menu, "訊息選單");
    assert_label(
        &seen,
        "space/context-menu/select-all",
        Role::MenuItem,
        "全選",
    );
    press(cx, window, "escape");
    view.read_with(cx, |v, cx| {
        assert!(v.context_menu_items_for_test(cx).is_none())
    });
    assert_eq!(focused(cx), before, "Escape gives the keyboard back");

    menu(cx);
    press(cx, window, "down");
    press(cx, window, "enter");
    view.read_with(cx, |v, cx| {
        assert!(
            v.context_menu_items_for_test(cx).is_none(),
            "Enter runs the row and closes the menu"
        );
    });
    assert_eq!(
        view.read_with(cx, |v, cx| {
            v.post_body_editor_for_test("a1").map(|e| {
                let s = e.read(cx).selection();
                s.anchor().min(s.head())..s.anchor().max(s.head())
            })
        }),
        Some(0.."words to copy".len()),
        "Select All was the row under the cursor"
    );
}

/// "+" and the menu it opens replace each other, so the keyboard has to survive
/// both swaps.
#[gpui::test]
fn the_ask_menu_keeps_the_keyboard_through_opening_and_escape(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view, _) = open(
        cx,
        vec![
            post("a1", None, None, "question"),
            post("a2", Some("a1"), Some("Gemma"), "answer"),
        ],
    );
    let add = entry(&entries(cx, window), "space/band/add")
        .bounds
        .center();
    let mut vcx = gpui::VisualTestContext::from_window(window, cx);
    vcx.simulate_click(add, gpui::Modifiers::default());
    vcx.run_until_parked();
    let held = |vcx: &mut gpui::VisualTestContext| vcx.update(|window, cx| window.focused(cx));
    assert!(
        view.read_with(&vcx, |v, _| v.band_menu_for_test())
            .is_some()
    );
    let menu = held(&mut vcx);
    vcx.simulate_keystrokes("escape");
    vcx.run_until_parked();
    assert!(
        view.read_with(&vcx, |v, _| v.band_menu_for_test())
            .is_none()
    );
    assert_eq!(held(&mut vcx), menu, "the \"+\" has the keyboard again");
    // A button answers a whole press, the key coming up included.
    let enter = gpui::Keystroke::parse("enter").unwrap();
    vcx.simulate_event(gpui::KeyDownEvent {
        keystroke: enter.clone(),
        is_held: false,
        prefer_character_input: false,
    });
    vcx.simulate_event(gpui::KeyUpEvent { keystroke: enter });
    vcx.run_until_parked();
    assert!(
        view.read_with(&vcx, |v, _| v.band_menu_for_test())
            .is_some(),
        "and answers Enter"
    );
}

/// Leaving an edit takes its editor off the page, so a reader working from the
/// keyboard is put back on the post they were editing.
#[gpui::test]
fn leaving_an_edit_returns_the_keyboard_to_its_post(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view, _) = open(cx, vec![post("a1", None, None, "words")]);
    let mut vcx = gpui::VisualTestContext::from_window(window, cx);
    vcx.simulate_keystrokes("down enter");
    vcx.run_until_parked();
    let enter = gpui::Keystroke::parse("enter").unwrap();
    vcx.simulate_event(gpui::KeyDownEvent {
        keystroke: enter.clone(),
        is_held: false,
        prefer_character_input: false,
    });
    vcx.simulate_event(gpui::KeyUpEvent { keystroke: enter });
    vcx.run_until_parked();
    assert_eq!(
        view.read_with(&vcx, |v, _| v.editing_action_id_for_test()),
        Some("a1".to_string()),
        "Enter on Edit opens the post for editing"
    );
    vcx.simulate_keystrokes("escape");
    vcx.run_until_parked();
    view.read_with(&vcx, |v, _| {
        assert_eq!(v.editing_action_id_for_test(), None);
        assert_eq!(
            v.tree_focus_for_test().map(|(id, _)| id),
            Some("a1".to_string())
        );
    });
}

/// Every sentence on the page is in the tree a screen reader gets, every
/// control there has a name, and no control's text is a second stop inside it.
#[track_caller]
fn assert_readable(tree: &a11y::Tree, sentences: &[&str]) {
    let nodes = tree.root.walk();
    for sentence in sentences {
        assert!(
            nodes.iter().any(|n| {
                n.label.as_deref().is_some_and(|l| l.contains(sentence))
                    || n.value.as_deref().is_some_and(|v| v.contains(sentence))
            }),
            "{sentence:?} reaches no node:\n{tree}"
        );
    }
    for node in nodes {
        let control = [
            Role::Button,
            Role::MenuItem,
            Role::ListItem,
            Role::MultilineTextInput,
            Role::TextInput,
        ]
        .into_iter()
        .any(|role| node.is(role));
        if !control {
            continue;
        }
        let label = node.label.as_deref().unwrap_or_default();
        assert!(!label.is_empty(), "{node:?} has no name");
        for inner in &node.walk()[1..] {
            assert!(
                inner.label.as_deref() != Some(label) && inner.value.as_deref() != Some(label),
                "{label:?} is read twice:\n{tree}"
            );
        }
    }
}

#[gpui::test]
fn the_whole_conversation_is_readable(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let mut answer = post("a2", Some("a1"), Some("Gemma"), "the answer");
    answer.truncated = true;
    let (window, view, _) = open(cx, vec![post("a1", None, None, "the question"), answer]);
    let space = view.read_with(cx, |v, _| v.space().clone());
    cx.update(|cx| {
        space.update(cx, |s, cx| {
            s.set_reasoning_for_test(1, "weighing it up".into(), true, cx);
            s.seed_traces_for_test(vec![PostTrace {
                id: "turn".into(),
                anchor_action_id: "a2".into(),
                participant_label: "Gemma".into(),
                unanswered: false,
                entries: vec![TraceEntry::Tool {
                    action_id: "call".into(),
                    request_id: None,
                    call_id: "call".into(),
                    name: "web_search".into(),
                    arguments: "{\"q\":\"tides\"}".into(),
                    result: Some("two results".into()),
                }],
            }]);
            s.toggle_trace("turn", cx);
            s.emit_cascade_paused_for_test(4, 4, "a2".into(), cx);
        });
    });
    cx.run_until_parked();
    assert_readable(
        &a11y::tree(cx, window),
        &[
            "You · 9:05 PM",
            "the question",
            "the answer",
            "weighing it up",
            "1 tool call",
            "web_search",
            "two results",
            "Replies paused — the conversation reached its cascade limit (4).",
        ],
    );
    speak(cx, "es");
    assert_readable(
        &a11y::tree(cx, window),
        &[
            "Tú · 21:05",
            "the question",
            "the answer",
            "weighing it up",
            "1 llamada a herramientas",
            "two results",
        ],
    );
}

/// The menu and the "quote into" picker, each over the page it opens on.
#[gpui::test]
fn the_menus_over_a_conversation_are_readable(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view, stores) = open(cx, vec![post("a1", None, None, "words to quote")]);
    cx.update(|cx| {
        stores.spaces.update(cx, |spaces, cx| {
            spaces.settle_for_test(None, Ok(Vec::new()), None, cx)
        })
    });
    for (tag, menu, copy, picker, empty) in [
        (
            "en",
            "Post menu",
            "Copy",
            "Quote into another conversation",
            "No other conversations yet.",
        ),
        (
            "fr",
            "Menu du message",
            "Copier",
            "Citer dans une autre conversation",
            "Pas encore d’autre conversation.",
        ),
    ] {
        speak(cx, tag);
        cx.update_window(window, |_, window, cx| {
            view.update(cx, |v, cx| {
                v.select_in_post_for_test("a1", 0..5, cx);
                v.open_context_menu_for_test("a1", window, cx);
            })
        })
        .unwrap();
        cx.run_until_parked();
        let tree = a11y::tree(cx, window);
        assert_readable(&tree, &[copy]);
        let elsewhere = tree
            .named(Role::Menu, menu)
            .children
            .iter()
            .find(|n| n.label.as_deref().is_some_and(|l| l.ends_with('…')))
            .expect("a selection can be quoted elsewhere")
            .clone();
        a11y::click(cx, window, &elsewhere);
        assert_readable(&a11y::tree(cx, window), &[picker, empty]);
        press(cx, window, "escape");
    }
}

#[gpui::test]
fn find_and_its_results_are_readable(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view, _) = open(cx, vec![post("a1", None, None, "a kestrel, a kestrel")]);
    let focus = view.read_with(cx, |v, _| v.focus_handle());
    cx.update_window(window, |_, window, cx| {
        focus.dispatch_action(&eidola_gui::actions::FindInSpace, window, cx)
    })
    .unwrap();
    cx.run_until_parked();
    for key in ["k", "e", "s"] {
        press(cx, window, key);
    }
    let tree = a11y::tree(cx, window);
    assert_readable(&tree, &["1 of 2", "Close find"]);
    // Spoken as it changes, though the keyboard is in the field.
    assert_eq!(tree.probed("space/find/count").live(), Some("Polite"));
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.toggle_find_overlay(window, cx))
    })
    .unwrap();
    cx.run_until_parked();
    assert_readable(
        &a11y::tree(cx, window),
        &["Every result", "You: a kestrel, a kestrel"],
    );
    speak(cx, "fr");
    assert_readable(
        &a11y::tree(cx, window),
        &["1 sur 2", "Tous les résultats", "Vous\u{a0}: a kestrel"],
    );
}

/// The keys that open a post's menu on this platform.
const MENU_KEYS: &[&str] = if cfg!(target_os = "macos") {
    &["menu", "shift-f10", "ctrl-enter"]
} else {
    &["menu", "shift-f10"]
};

/// Press a key that types nothing, as a keyboard sends it: gpui's simulated
/// keystrokes give a key they have no name for its own name as text.
fn press_silent(cx: &mut TestAppContext, window: AnyWindowHandle, key: &'static str) {
    let keystroke = gpui::Keystroke::parse(key).unwrap();
    cx.update_window(window, |_, window, cx| {
        window.dispatch_event(
            gpui::PlatformInput::KeyDown(gpui::KeyDownEvent {
                keystroke,
                is_held: false,
                prefer_character_input: false,
            }),
            cx,
        );
    })
    .unwrap();
    cx.run_until_parked();
}

fn menu(cx: &mut TestAppContext, view: &Entity<SpaceView>) -> Option<Vec<String>> {
    view.read_with(cx, |v, cx| v.context_menu_items_for_test(cx))
}

/// Open the menu with the keyboard and run the row called `label` with it.
#[track_caller]
fn choose(cx: &mut TestAppContext, window: AnyWindowHandle, view: &Entity<SpaceView>, label: &str) {
    press(cx, window, "shift-f10");
    let items = menu(cx, view).expect("Shift+F10 opens the menu");
    let row = items
        .iter()
        .position(|item| item == label)
        .unwrap_or_else(|| panic!("{label:?} is not offered: {items:?}"));
    draw(cx, window);
    for _ in 0..row {
        press(cx, window, "down");
    }
    press(cx, window, "enter");
    assert!(menu(cx, view).is_none(), "{label:?} closes the menu");
    draw(cx, window);
}

fn clipboard(cx: &mut TestAppContext) -> Option<String> {
    cx.update(|cx| cx.read_from_clipboard().and_then(|item| item.text()))
}

/// Every row of a post's menu, reached and run without a pointer: the whole
/// post is selected first, and the rows that need a selection follow from it.
#[gpui::test]
fn a_posts_whole_menu_works_from_the_keyboard(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let quoting = |cx: &mut TestAppContext| {
        let (window, view, _) = open(
            cx,
            vec![
                post("a1", None, None, "words to quote"),
                post("a2", Some("a1"), Some("Gemma"), "an answer"),
            ],
        );
        press(cx, window, "down");
        draw(cx, window);
        choose(cx, window, &view, "Select All");
        view.read_with(cx, |v, _| {
            assert_eq!(
                v.tree_focus_for_test(),
                Some(("a1".to_string(), None)),
                "the post has the keyboard again"
            )
        });
        (window, view)
    };

    let (window, view) = quoting(cx);
    choose(cx, window, &view, "Copy");
    assert_eq!(clipboard(cx).as_deref(), Some("words to quote"));
    choose(cx, window, &view, "Quote Elsewhere…");
    assert_readable(
        &a11y::tree(cx, window),
        &["Quote into another conversation"],
    );

    for verb in ["Quote", "Quote in Reply"] {
        let (window, view) = quoting(cx);
        choose(cx, window, &view, verb);
        view.read_with(cx, |v, _| {
            assert_eq!(v.active_draft_references_for_test().len(), 1, "{verb}")
        });
    }
}

/// The same for the menu over the reader's own words.
#[gpui::test]
fn the_composers_whole_menu_works_from_the_keyboard(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view, _) = open(cx, vec![post("a1", None, None, "question")]);
    for key in ["h", "i"] {
        press(cx, window, key);
    }
    draw(cx, window);
    choose(cx, window, &view, "Select All");
    choose(cx, window, &view, "Copy");
    assert_eq!(clipboard(cx).as_deref(), Some("hi"));
    choose(cx, window, &view, "Cut");
    let draft = |cx: &mut TestAppContext| {
        cx.update_window(window, |_, _, cx| {
            view.read(cx)
                .draft_editor_at_for_test(0)
                .map(|e| e.read(cx).value().to_string())
        })
        .unwrap()
    };
    assert_eq!(draft(cx).as_deref(), Some(""));
    choose(cx, window, &view, "Paste");
    assert_eq!(
        draft(cx).as_deref(),
        Some("hi"),
        "the composer kept the keyboard"
    );
}

/// Each of the platform's keys opens it, on its first row, and Escape puts the
/// reader back on the post. A press with nothing under the keyboard does
/// nothing.
#[gpui::test]
fn the_platforms_menu_keys_open_the_focused_posts_menu(cx: &mut TestAppContext) {
    let _guard = probes_on();
    for &key in MENU_KEYS {
        let (window, view, _) = open(cx, vec![post("a1", None, None, "words")]);
        press_silent(cx, window, key);
        assert_eq!(menu(cx, &view), None);

        press(cx, window, "down");
        draw(cx, window);
        press_silent(cx, window, key);
        let tree = a11y::tree(cx, window);
        assert_eq!(
            tree.focused().and_then(|n| n.label.as_deref()),
            Some("Select All"),
            "a screen reader is on the first row:\n{tree}"
        );
        press(cx, window, "escape");
        draw(cx, window);
        assert_eq!(menu(cx, &view), None);
        let tree = a11y::tree(cx, window);
        assert_eq!(
            tree.focused().map(|n| n.role.as_str()),
            Some("Article"),
            "{tree}"
        );
    }
}

/// A screen reader's own "show menu" works on a post the keyboard is not on.
#[gpui::test]
fn a_screen_reader_can_show_a_posts_menu(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view, _) = open(cx, vec![post("a1", None, None, "words")]);
    let tree = a11y::tree(cx, window);
    let article = tree.named(Role::Article, "You · 9:05 PM").id;
    cx.simulate_accessibility_action(
        window,
        article,
        gpui::accesskit::Action::ShowContextMenu,
        None,
    );
    cx.run_until_parked();
    assert_eq!(menu(cx, &view), Some(vec!["Select All".to_string()]));
    a11y::tree(cx, window).named(Role::Menu, "Post menu");
}

/// A reader on a reply's "Thinking…" toggle is still on it when the reply
/// settles into a post, and on something when there is no toggle to be on.
#[gpui::test]
fn the_reasoning_toggle_keeps_the_keyboard_when_the_reply_settles(cx: &mut TestAppContext) {
    let _guard = probes_on();
    for declined in [false, true] {
        let question = post("a1", None, None, "question");
        let answer = post("a2", Some("a1"), Some("Gemma"), "answer");
        let (window, view, _) = open(cx, vec![question.clone()]);
        let space = view.read_with(cx, |v, _| v.space().clone());
        let seq = cx.update(|cx| {
            space.update(cx, |s, cx| {
                s.push_streaming_turn_for_test(
                    Some("gemma".into()),
                    Some("a1".into()),
                    StreamingResponse {
                        reasoning: "hmm".into(),
                        ..Default::default()
                    },
                    cx,
                )
            })
        });
        draw(cx, window);
        let tree = a11y::tree(cx, window);
        let toggle = tree.probed(&format!("space/reasoning/toggle/{seq}")).id;
        cx.simulate_accessibility_action(window, toggle, gpui::accesskit::Action::Focus, None);
        cx.run_until_parked();
        let tree = a11y::tree(cx, window);
        assert_eq!(tree.focused().map(|n| n.id), Some(toggle), "{tree}");

        let nodes = if declined {
            vec![question]
        } else {
            vec![question, answer]
        };
        cx.update(|cx| {
            space.update(cx, |s, cx| {
                s.apply_turn_success_for_test(seq, nodes, declined, cx)
            })
        });
        cx.run_until_parked();
        let tree = a11y::tree(cx, window);
        if declined {
            press(cx, window, "down");
            draw(cx, window);
            view.read_with(cx, |v, _| {
                assert!(v.tree_focus_for_test().is_some(), "the arrows still work")
            });
        } else {
            assert_eq!(
                tree.focused().and_then(|n| n.probe.as_deref()),
                Some("space/post/1/reasoning"),
                "{tree}"
            );
        }
    }
}

fn quote(ordinal: i64, snippet: Option<&str>) -> PostReference {
    PostReference {
        antecedent_action_id: "x1".into(),
        ordinal,
        content_block_id: Some("bx".into()),
        range_start: Some(0),
        range_end: Some(4),
        annotation: None,
        delegation_end: None,
        snippet: snippet.map(Into::into),
        antecedent_author_label: "Ada".into(),
        antecedent_author_kind: eidola_app_core::ParticipantKind::Agent,
    }
}

#[gpui::test]
fn a_posts_quotes_are_readable(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let mut quoting = post("a1", None, None, "see these");
    quoting.references = vec![quote(1, Some("an earlier passage")), quote(2, None)];
    let (window, _, _) = open(cx, vec![quoting]);
    for (tag, first, second) in [
        (
            "en",
            "Reference 1: Ada — an earlier passage",
            "Reference 2: Ada — quoted an earlier version",
        ),
        (
            "zh-Hans",
            "引用 1：Ada——an earlier passage",
            "引用 2：Ada——引用了较早的版本",
        ),
    ] {
        speak(cx, tag);
        let tree = a11y::tree(cx, window);
        assert_readable(&tree, &[first, second]);
        assert_eq!(
            tree.probed("space/post/0/footnote/1").label.as_deref(),
            Some(first)
        );
    }
}

#[gpui::test]
fn the_posts_quoting_a_passage_are_readable(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let mut quoted = post("a1", None, None, "the sentence everything hangs off");
    quoted.blocks[0].id = "b1".into();
    let (window, view, _) = open(cx, vec![quoted]);
    let space = view.read_with(cx, |v, _| v.space().clone());
    let incoming = |action: &str, author: &str, title: &str| IncomingReference {
        action_id: action.into(),
        item_id: format!("item-{action}"),
        space_id: format!("space-{action}"),
        ordinal: 1,
        content_block_id: Some("b1".into()),
        range_start: Some(4),
        range_end: Some(12),
        annotation: None,
        created_at: 0,
        author_label: author.into(),
        author_kind: eidola_app_core::ParticipantKind::Agent,
        space_title: Some(title.into()),
    };
    cx.update(|cx| {
        space.update(cx, |s, _| {
            s.seed_incoming_references_for_test(
                "a1",
                vec![
                    incoming("x1", "Sofia", "Spring tides"),
                    incoming("x2", "Mara", "The moon"),
                ],
            )
        })
    });
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| {
            v.click_highlight_for_test("a1", &[0, 1], window, cx)
        })
    })
    .unwrap();
    assert_readable(
        &a11y::tree(cx, window),
        &[
            "Posts quoting this passage",
            "Sofia, in Spring tides",
            "Mara, in The moon",
        ],
    );
    speak(cx, "es");
    let tree = a11y::tree(cx, window);
    assert_readable(&tree, &["Sofia, en Spring tides", "Mara, en The moon"]);
    assert!(
        !tree
            .probed("space/highlight/picker/0")
            .children
            .iter()
            .any(|n| n.label.is_some()),
        "{tree}"
    );
}

/// Opening a conversation puts a screen reader on it, by name, and its keys
/// work from there.
#[gpui::test]
fn an_opened_conversation_is_where_the_reader_lands(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view, stores) = open(cx, vec![post("a1", None, None, "words")]);
    let landed = |cx: &mut TestAppContext| {
        let tree = a11y::tree(cx, window);
        let node = tree.focused().unwrap_or_else(|| panic!("{tree}"));
        assert_eq!(node.probe.as_deref(), Some("space/view"), "{tree}");
        assert!(node.is(Role::Group));
        assert_eq!(node.value, None, "its posts are read as posts");
        node.label.clone().expect("a name")
    };
    assert_eq!(landed(cx), "New Space");
    speak(cx, "fr");
    assert_eq!(landed(cx), "Nouvel espace");

    let titled = eidola_app_core::SpaceInfo {
        id: "s".into(),
        title: Some("Tides and the moon".into()),
        snippet: None,
        created_at: 0,
        last_activity_at: 0,
        message_count: 1,
        archived_at: None,
        parent: None,
    };
    cx.update(|cx| {
        stores.spaces.update(cx, |spaces, cx| {
            spaces.settle_for_test(None, Ok(vec![titled]), None, cx)
        })
    });
    assert_eq!(landed(cx), "Tides and the moon");

    press(cx, window, "down");
    draw(cx, window);
    view.read_with(cx, |v, _| {
        assert_eq!(v.tree_focus_for_test(), Some(("a1".to_string(), None)))
    });
}

/// Why a conversation could not be read is said in the reader's language, on
/// the page and by the alert.
#[gpui::test]
fn an_unreadable_conversation_says_why_in_the_readers_language(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view, _) = open(cx, vec![]);
    speak(cx, "fr");
    let space = view.read_with(cx, |v, _| v.space().clone());
    cx.update(|cx| space.update(cx, |s, cx| s.fail_initial_transcript_load_for_test(cx)));
    let tree = a11y::tree(cx, window);
    let alert = tree.probed("space/transcript/retry/message");
    assert!(alert.is(Role::Alert), "{tree}");
    let said = alert.label.as_deref().unwrap();
    assert!(
        said.contains("La base de données locale a signalé une erreur."),
        "{said:?}"
    );
    assert!(!said.contains("database error"), "{said:?}");
}

/// A post reads as the document it shows, once, with the editor's own words in
/// the reader's language; a reply still arriving is not described.
#[gpui::test]
fn a_posts_text_is_read_once_as_what_it_shows(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, _, _) = open(
        cx,
        vec![post(
            "a1",
            None,
            None,
            "## A *plan*\n\nSee [the docs](https://example.com).\n\n\
             > [!NOTE]\n> careful\n\n```rust\nlet x = 1;\n```",
        )],
    );
    for (locale, body, title, code) in [
        ("en", "Message text", "NOTE", "Code, rust"),
        ("fr", "Texte du message", "REMARQUE", "Code, rust"),
        ("zh-Hans", "消息正文", "备注", "rust 代码"),
    ] {
        speak(cx, locale);
        let tree = a11y::tree(cx, window);
        let article = tree.probed("space/post/0");
        assert!(article.is(Role::Article));
        assert_eq!(article.value, None, "{locale}: the body says the text");
        let document = tree.named(Role::Document, body);
        assert!(article.walk().iter().any(|node| node.id == document.id));
        tree.named(Role::Link, "the docs");
        tree.named(Role::Code, code);
        let said: Vec<&str> = document
            .walk()
            .into_iter()
            .flat_map(|node| [node.label.as_deref(), node.value.as_deref()])
            .flatten()
            .collect();
        for text in ["A plan", title, "careful", "let x = 1;"] {
            let times = said.iter().filter(|said| **said == text).count();
            assert_eq!(times, 1, "{locale}: {text:?} in {said:?}");
        }
    }
    probe::set_probes_enabled(false);
}

/// The composer is one text field, holding the keyboard and the draft as it
/// is now.
#[gpui::test]
fn the_composer_is_a_text_field_holding_the_draft(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view, _) = open(cx, vec![post("a1", None, None, "question")]);
    press(cx, window, "h");
    let editor = view
        .read_with(cx, |v, _| v.composer_state_for_test())
        .expect("typing opens the draft");
    cx.update(|cx| editor.update(cx, |e, cx| e.set_value("hello **you**", cx)));
    for (locale, name) in [("en", "Message composer"), ("es", "Redactor de mensajes")] {
        speak(cx, locale);
        let tree = a11y::tree(cx, window);
        let field = tree.named(Role::MultilineTextInput, name);
        assert_eq!(tree.focused().map(|node| node.id), Some(field.id));
        let value = field.value.as_deref().unwrap();
        assert!(value.starts_with("hello "), "{value:?}");
        assert!(value.contains("you"), "{value:?}");
    }
    probe::set_probes_enabled(false);
}

/// A conversation whose first post is quoted: at bytes `4..12` by "Sofia" in
/// another conversation, and at `second` by the answer below it.
fn open_quoted(
    cx: &mut TestAppContext,
    second: std::ops::Range<i64>,
) -> (AnyWindowHandle, Entity<SpaceView>) {
    let mut quoted = post("a1", None, None, "the sentence everything hangs off");
    quoted.blocks[0].id = "b1".into();
    let answer = post("a2", Some("a1"), Some("Gemma"), "an answer");
    let (window, view, _) = open(cx, vec![quoted, answer]);
    let incoming = |action: &str, range: std::ops::Range<i64>| IncomingReference {
        action_id: action.into(),
        item_id: format!("item-{action}"),
        space_id: "elsewhere".into(),
        ordinal: 1,
        content_block_id: Some("b1".into()),
        range_start: Some(range.start),
        range_end: Some(range.end),
        annotation: None,
        created_at: 0,
        author_label: "Sofia".into(),
        author_kind: eidola_app_core::ParticipantKind::Agent,
        space_title: Some("Spring tides".into()),
    };
    let space = view.read_with(cx, |v, _| v.space().clone());
    cx.update(|cx| {
        space.update(cx, |s, _| {
            s.seed_incoming_references_for_test(
                "a1",
                vec![incoming("x1", 4..12), incoming("a2", second)],
            )
        })
    });
    draw(cx, window);
    (window, view)
}

#[track_caller]
fn focused_probe(cx: &mut TestAppContext, window: AnyWindowHandle) -> String {
    let tree = a11y::tree(cx, window);
    let node = tree.focused().unwrap_or_else(|| panic!("{tree}"));
    node.probe
        .clone()
        .unwrap_or_else(|| panic!("{node:?}\n{tree}"))
}

/// Every post quoting a post is reached from it with the keyboard, whichever
/// passage it quotes, and Escape goes back to the post.
#[gpui::test]
fn the_posts_quoting_a_post_are_reached_from_its_menu(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view) = open_quoted(cx, 13..23);
    press(cx, window, "down");
    draw(cx, window);
    choose(cx, window, &view, "Quoted By…");

    let tree = a11y::tree(cx, window);
    assert_readable(
        &tree,
        &[
            "Posts quoting passages in this post",
            "Sofia, in Spring tides",
        ],
    );
    let first = "space/highlight/picker/0";
    let second = "space/highlight/picker/1";
    assert!(tree.probed(first).is(Role::Button), "{tree}");
    assert!(tree.probed(second).is(Role::Button), "{tree}");
    assert_eq!(focused_probe(cx, window), first);
    for (key, row) in [
        ("down", second),
        ("down", first),
        ("up", second),
        ("home", first),
        ("end", second),
    ] {
        press(cx, window, key);
        assert_eq!(focused_probe(cx, window), row, "{key}");
    }

    press(cx, window, "escape");
    draw(cx, window);
    assert_eq!(focused_probe(cx, window), "space/post/0");
    assert!(
        cx.update_window(window, |_, window, cx| {
            view.read(cx)
                .highlight_picker_for_test(window, cx)
                .is_none()
        })
        .unwrap()
    );

    // Choosing one that is in this conversation lands on it.
    choose(cx, window, &view, "Quoted By…");
    press(cx, window, "end");
    let key = gpui::Keystroke::parse("enter").unwrap();
    cx.update_window(window, |_, window, cx| {
        window.dispatch_event(
            gpui::PlatformInput::KeyDown(gpui::KeyDownEvent {
                keystroke: key.clone(),
                is_held: false,
                prefer_character_input: false,
            }),
            cx,
        );
        window.dispatch_event(
            gpui::PlatformInput::KeyUp(gpui::KeyUpEvent { keystroke: key }),
            cx,
        );
    })
    .unwrap();
    cx.run_until_parked();
    draw(cx, window);
    view.read_with(cx, |v, _| {
        assert_eq!(v.tree_focus_for_test(), Some(("a2".to_string(), None)))
    });
}

/// The same from a screen reader's own "show menu", on a post the keyboard is
/// not on, in another language; and one passage quoted twice is one passage.
#[gpui::test]
fn a_screen_reader_reaches_the_posts_quoting_a_post(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view) = open_quoted(cx, 4..12);
    speak(cx, "fr");
    let show_menu = |cx: &mut TestAppContext, post: &str| {
        let article = a11y::tree(cx, window).probed(post).id;
        cx.simulate_accessibility_action(
            window,
            article,
            gpui::accesskit::Action::ShowContextMenu,
            None,
        );
        cx.run_until_parked();
    };

    show_menu(cx, "space/post/1");
    assert_eq!(
        menu(cx, &view),
        Some(vec!["Tout sélectionner".to_string()]),
        "nothing quotes the answer"
    );
    press(cx, window, "escape");
    draw(cx, window);

    show_menu(cx, "space/post/0");
    let tree = a11y::tree(cx, window);
    let row = tree.probed("space/context-menu/quoted-by");
    assert!(row.is(Role::MenuItem), "{tree}");
    assert_eq!(row.label.as_deref(), Some("Cité par…"));
    a11y::click(cx, window, row);
    cx.run_until_parked();
    assert_readable(
        &a11y::tree(cx, window),
        &["Messages citant ce passage", "Sofia, dans Spring tides"],
    );
    assert_eq!(focused_probe(cx, window), "space/highlight/picker/0");
    press(cx, window, "escape");
    draw(cx, window);
    assert_eq!(focused_probe(cx, window), "space/post/0");
}

/// A quote withdrawn while its row has the keyboard leaves it on a row that is
/// still there, and on the post when none is.
#[gpui::test]
fn a_withdrawn_quote_does_not_take_the_keyboard_with_it(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view) = open_quoted(cx, 13..23);
    press(cx, window, "down");
    draw(cx, window);
    choose(cx, window, &view, "Quoted By…");
    press(cx, window, "end");
    let space = view.read_with(cx, |v, _| v.space().clone());
    let mut left = space.read_with(cx, |s, _| s.incoming_references("a1").to_vec());
    left.pop();
    for (left, focused) in [(left, "space/highlight/picker/0"), (vec![], "space/post/0")] {
        cx.update(|cx| {
            space.update(cx, |s, cx| {
                s.seed_incoming_references_for_test("a1", left);
                cx.notify();
            })
        });
        cx.run_until_parked();
        draw(cx, window);
        assert_eq!(focused_probe(cx, window), focused);
    }
}

/// How many times the conversation says `text`, in a label or a value. The
/// map beside it, whose places are named by how each message opens, is not
/// counted.
fn times_said(tree: &a11y::Tree, text: &str) -> usize {
    let nodes = tree.root.walk();
    nodes
        .iter()
        .find(|node| node.is(Role::Main))
        .expect("the page has a conversation")
        .walk()
        .into_iter()
        .flat_map(|node| [node.label.as_deref(), node.value.as_deref()])
        .flatten()
        .map(|said| said.matches(text).count())
        .sum()
}

/// A found passage is read once, to its end, by the card the list points at.
#[gpui::test]
fn a_find_result_says_the_whole_passage_once(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let passage = format!("a kestrel {} at last", "over the field ".repeat(20).trim());
    let (window, view, _) = open(cx, vec![post("a1", None, None, &passage)]);
    let focus = view.read_with(cx, |v, _| v.focus_handle());
    cx.update_window(window, |_, window, cx| {
        focus.dispatch_action(&eidola_gui::actions::FindInSpace, window, cx)
    })
    .unwrap();
    cx.run_until_parked();
    for key in ["k", "e", "s"] {
        press(cx, window, key);
    }
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.toggle_find_overlay(window, cx))
    })
    .unwrap();
    cx.run_until_parked();
    for (locale, name) in [("en", "You: "), ("zh-Hans", "你：")] {
        speak(cx, locale);
        let tree = a11y::tree(cx, window);
        let results = tree.probed("space/find/results");
        let card = tree.probed("space/find/result/0");
        assert_eq!(card.label, Some(format!("{name}{passage}")));
        let said = results
            .walk()
            .into_iter()
            .flat_map(|node| [node.label.as_deref(), node.value.as_deref()])
            .flatten()
            .filter(|said| said.contains("at last"))
            .count();
        assert_eq!(said, 1, "{locale}:\n{tree}");
    }
    probe::set_probes_enabled(false);
}

/// A draft that is not being written is read once, by the control that opens
/// it.
#[gpui::test]
fn a_draft_left_on_a_branch_is_read_once(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view, _) = open(cx, vec![post("a1", None, None, "question")]);
    let editor = view
        .read_with(cx, |v, _| v.tail_draft_state_for_test())
        .expect("a draft stands at the end");
    cx.update(|cx| editor.update(cx, |e, cx| e.set_value("half a **thought**", cx)));
    let inactive = |tree: &a11y::Tree| {
        tree.root
            .walk()
            .into_iter()
            .find(|n| {
                n.probe
                    .as_deref()
                    .is_some_and(|p| p.starts_with("space/draft/inactive/"))
            })
            .cloned()
    };
    // Its place is on show once nothing is being written in it.
    cx.update(|cx| view.update(cx, |v, cx| v.retire_draft_for_test(cx)));
    for (locale, name) in [
        ("en", "Draft — open to edit: half a thought"),
        (
            "fr",
            "Brouillon, ouvrir pour modifier\u{a0}: half a thought",
        ),
    ] {
        speak(cx, locale);
        let tree = a11y::tree(cx, window);
        let draft = inactive(&tree).unwrap_or_else(|| panic!("no draft:\n{tree}"));
        assert!(draft.is(Role::Button));
        assert_eq!(draft.label.as_deref(), Some(name));
        assert_eq!(times_said(&tree, "half a thought"), 1, "{locale}:\n{tree}");
    }
    probe::set_probes_enabled(false);
}

/// A reply can be read while it is written, a finished paragraph at a time, and
/// every paragraph is said once: as it arrives, as it ends, and once it is a
/// message like the others.
#[gpui::test]
fn a_reply_is_readable_as_it_arrives_and_once_it_settles(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let question = post("a1", None, None, "question");
    let (window, view, _) = open(cx, vec![question.clone()]);
    let space = view.read_with(cx, |v, _| v.space().clone());
    let seq = cx.update(|cx| {
        space.update(cx, |s, cx| {
            s.push_streaming_turn_for_test(
                Some("gemma".into()),
                Some("a1".into()),
                StreamingResponse {
                    reasoning: "Weigh it.\nThen dec".into(),
                    expanded: true,
                    ..Default::default()
                },
                cx,
            )
        })
    });
    let reply = ["First thought.", "Second thought.", "Last thought."];
    let said = |cx: &mut TestAppContext| {
        let tree = a11y::tree(cx, window);
        reply.map(|text| times_said(&tree, text))
    };
    let streaming = format!("space/streaming/{seq}");

    assert_eq!(said(cx), [0, 0, 0]);
    let mut text = String::new();
    for (delta, expected) in [
        ("First ", [0, 0, 0]),
        ("thought.", [0, 0, 0]),
        ("\n\nSec", [1, 0, 0]),
        ("ond thought.\n\nLast", [1, 1, 0]),
        (" thought.", [1, 1, 0]),
    ] {
        text += delta;
        cx.update(|cx| space.update(cx, |s, cx| s.push_content_delta_for_test(seq, delta, cx)));
        cx.run_until_parked();
        assert_eq!(said(cx), expected, "after {text:?}");
        let tree = a11y::tree(cx, window);
        // Nothing of it is announced by itself.
        for node in tree.probed(&streaming).walk() {
            assert_eq!(node.live(), None, "{node:?}");
        }
        assert_eq!(times_said(&tree, "Weigh it."), 1, "{tree}");
        assert_eq!(times_said(&tree, "Then dec"), 0, "{tree}");
    }
    for (locale, body) in [("en", "Message text"), ("es", "Texto del mensaje")] {
        speak(cx, locale);
        a11y::tree(cx, window).probed(&streaming);
        let tree = a11y::tree(cx, window);
        assert!(
            tree.probed(&streaming)
                .walk()
                .iter()
                .any(|n| n.is(Role::Document) && n.label.as_deref() == Some(body)),
            "{tree}"
        );
    }

    let settled = post("a2", Some("a1"), Some("Gemma"), &text);
    cx.update(|cx| {
        space.update(cx, |s, cx| {
            s.apply_turn_success_for_test(seq, vec![question, settled], false, cx)
        })
    });
    // From the first frame that shows it.
    assert_eq!(said(cx), [1, 1, 1]);
    let tree = a11y::tree(cx, window);
    assert!(
        !tree
            .root
            .walk()
            .iter()
            .any(|n| n.probe.as_deref() == Some(&streaming)),
        "{tree}"
    );
    probe::set_probes_enabled(false);
}

/// Press Tab until the keyboard is on the element probed as `name`.
#[track_caller]
fn tab_to(cx: &mut TestAppContext, window: AnyWindowHandle, name: &str) {
    for _ in 0..60 {
        press(cx, window, "tab");
        draw(cx, window);
        let tree = a11y::tree(cx, window);
        if tree
            .focused()
            .is_some_and(|n| n.probe.as_deref() == Some(name))
        {
            return;
        }
    }
    panic!("Tab never reaches {name}:\n{}", a11y::tree(cx, window));
}

/// Press and release Enter: a button answers the release.
fn enter(cx: &mut TestAppContext, window: AnyWindowHandle) {
    let mut vcx = gpui::VisualTestContext::from_window(window, cx);
    let keystroke = gpui::Keystroke::parse("enter").unwrap();
    vcx.simulate_event(gpui::KeyDownEvent {
        keystroke: keystroke.clone(),
        is_held: false,
        prefer_character_input: false,
    });
    vcx.simulate_event(gpui::KeyUpEvent { keystroke });
    vcx.run_until_parked();
    draw(cx, window);
}

/// Escape from one of the ask menu's own buttons goes back to the "+".
#[gpui::test]
fn escape_from_an_ask_menu_button_returns_to_the_plus(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view, _) = open(
        cx,
        vec![
            post("a1", None, None, "question"),
            post("a2", Some("a1"), Some("Gemma"), "answer"),
        ],
    );
    tab_to(cx, window, "space/band/add");
    enter(cx, window);
    tab_to(cx, window, "space/band/menu/ask/1");
    press(cx, window, "escape");
    draw(cx, window);
    assert!(view.read_with(cx, |v, _| v.band_menu_for_test()).is_none());
    assert_eq!(focused_probe(cx, window), "space/band/add");
}

/// A list of quoting posts opened with the pointer leaves the keyboard on the
/// quoted post however it goes away, if the keyboard had moved into it.
#[gpui::test]
fn a_clicked_open_quote_list_leaves_the_keyboard_on_its_post(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view) = open_quoted(cx, 4..12);
    let space = view.read_with(cx, |v, _| v.space().clone());
    for way in ["escape", "choice elsewhere", "withdrawn"] {
        let root = view.read_with(cx, |v, _| v.focus_handle());
        cx.update_window(window, |_, window, cx| {
            window.focus(&root, cx);
        })
        .unwrap();
        draw(cx, window);
        cx.update_window(window, |_, window, cx| {
            view.update(cx, |v, cx| {
                v.click_highlight_for_test("a1", &[0, 1], window, cx)
            });
        })
        .unwrap();
        draw(cx, window);
        view.read_with(cx, |v, _| assert_eq!(v.tree_focus_for_test(), None));
        tab_to(cx, window, "space/highlight/picker/0");
        match way {
            "escape" => press(cx, window, "escape"),
            "choice elsewhere" => enter(cx, window),
            _ => cx.update(|cx| {
                space.update(cx, |s, cx| {
                    s.seed_incoming_references_for_test("a1", Vec::new());
                    cx.notify();
                })
            }),
        }
        cx.run_until_parked();
        draw(cx, window);
        cx.update_window(window, |_, window, cx| {
            assert!(
                view.read(cx)
                    .highlight_picker_for_test(window, cx)
                    .is_none(),
                "{way}"
            );
        })
        .unwrap();
        assert_eq!(focused_probe(cx, window), "space/post/0", "{way}");
    }
}

/// Saving or cancelling an edit from its own buttons, with a draft open too,
/// leaves the keyboard on the post that was edited.
#[gpui::test]
fn an_edits_own_buttons_leave_the_keyboard_on_its_post(cx: &mut TestAppContext) {
    let _guard = probes_on();
    for button in ["space/post/0/save", "space/post/0/cancel"] {
        let (window, view, _) = open(
            cx,
            vec![
                post("a1", None, None, "words"),
                post("a2", Some("a1"), Some("Gemma"), "answer"),
            ],
        );
        cx.update_window(window, |_, window, cx| {
            view.update(cx, |v, cx| {
                v.begin_edit("a1".into(), window, cx);
                v.activate_draft_for_test(0, cx);
            })
        })
        .unwrap();
        draw(cx, window);
        view.read_with(cx, |v, _| {
            assert!(v.has_active_draft_for_test());
            assert_eq!(v.editing_action_id_for_test().as_deref(), Some("a1"));
        });
        tab_to(cx, window, button);
        enter(cx, window);
        view.read_with(cx, |v, _| {
            assert_eq!(v.editing_action_id_for_test(), None, "{button}");
        });
        assert_eq!(focused_probe(cx, window), "space/post/0", "{button}");
    }
}

/// A notice can be taken away, or covered by a more urgent one, while the
/// keyboard is on its Dismiss.
#[gpui::test]
fn a_notice_that_goes_by_itself_gives_the_keyboard_back(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view, _) = open(cx, vec![post("a1", None, None, "question")]);
    let space = view.read_with(cx, |v, _| v.space().clone());
    let lost = || eidola_app_core::error::AppError::Network {
        message: "connection reset".into(),
    };

    cx.update(|cx| {
        space.update(cx, |s, cx| {
            s.emit_cascade_paused_for_test(4, 4, "a1".into(), cx)
        })
    });
    draw(cx, window);
    tab_to(cx, window, "space/cascade/dismiss");
    cx.update(|cx| space.update(cx, |s, cx| s.apply_chat_failure_for_test(lost(), cx)));
    draw(cx, window);
    assert_eq!(focused_probe(cx, window), "space/view", "covered");

    tab_to(cx, window, "space/error/dismiss");
    cx.update(|cx| space.update(cx, |s, cx| s.finish_save_for_test(cx)));
    draw(cx, window);
    assert_eq!(focused_probe(cx, window), "space/view", "recovered from");
}

/// The list of conversations to quote into can empty under the keyboard, and
/// what it then says is heard.
#[gpui::test]
fn an_emptied_destination_list_keeps_the_keyboard_and_says_so(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view, stores) = open(cx, vec![post("a1", None, None, "a sentence to quote")]);
    let elsewhere = eidola_app_core::SpaceInfo {
        id: "other".into(),
        title: Some("Spring tides".into()),
        snippet: None,
        created_at: 0,
        last_activity_at: 0,
        message_count: 1,
        archived_at: None,
        parent: None,
    };
    let list = |cx: &mut TestAppContext, listing: Result<Vec<_>, &str>| {
        cx.update(|cx| {
            stores
                .spaces
                .update(cx, |s, cx| s.settle_for_test(None, listing, None, cx))
        });
        draw(cx, window);
        draw(cx, window);
    };
    list(cx, Ok(vec![elsewhere]));
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.select_in_post_for_test("a1", 2..10, cx));
        view.update(cx, |v, cx| {
            v.quote_elsewhere(&eidola_gui::actions::QuoteElsewhere, window, cx)
        });
    })
    .unwrap();
    draw(cx, window);
    assert_eq!(focused_probe(cx, window), "space/quote-destination/0");
    list(cx, Ok(Vec::new()));
    assert_eq!(focused_probe(cx, window), "space/quote-destination");
    let tree = a11y::tree(cx, window);
    let line = tree.probed("space/quote-destination/empty");
    assert_eq!(line.live(), Some("Polite"));
    assert_eq!(
        line.label.as_deref(),
        Some("Conversations\nNo other conversations yet.")
    );
}

/// Thinking that has finished no line of words has nothing to read yet.
#[gpui::test]
fn thinking_without_a_finished_line_is_not_an_empty_stop(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view, _) = open(cx, vec![post("a1", None, None, "question")]);
    let space = view.read_with(cx, |v, _| v.space().clone());
    cx.update(|cx| {
        space.update(cx, |s, cx| {
            s.push_streaming_turn_for_test(
                Some("gemma".into()),
                Some("a1".into()),
                StreamingResponse {
                    reasoning: "\n Weigh".into(),
                    expanded: true,
                    ..Default::default()
                },
                cx,
            )
        })
    });
    let tree = a11y::tree(cx, window);
    for node in tree.root.walk() {
        assert_ne!(node.value.as_deref(), Some(""), "{node:?}");
    }
}

/// A name overridden to empty in this space leaves an agent with the name its
/// posts already carry, wherever the space says who it is.
#[gpui::test]
fn an_agent_without_a_name_here_is_named_the_same_everywhere(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let mut unnamed = agent("sofia", "");
    unnamed.scope = "global".into();
    unnamed.source = eidola_app_core::ParticipantSource::Referenced;
    let mut reader = human();
    reader.label = String::new();
    let mut question = post("a1", None, None, "a kestrel?");
    question.participant.label = String::new();
    let (window, view, _) = open_among(
        cx,
        vec![reader, unnamed],
        vec![question, post("a2", Some("a1"), Some(""), "a kestrel.")],
    );
    let space = view.read_with(cx, |v, _| v.space().clone());
    let said = |cx: &mut TestAppContext, probe: &str| {
        let tree = a11y::tree(cx, window);
        for node in tree.root.walk() {
            let must_name = [Role::Button, Role::Article, Role::ListItem, Role::Group]
                .into_iter()
                .any(|role| node.is(role));
            let label = node.label.as_deref().unwrap_or_default().trim();
            assert!(!must_name || !label.is_empty(), "{node:?} has no name");
        }
        tree.probed(probe).label.clone().unwrap_or_default()
    };

    for (locale, posts, ask, resume, responding, remove) in [
        (
            "en",
            ["You · 9:05 PM", "Eidola · 9:05 PM"],
            "Ask Eidola to respond here",
            "Ask Eidola to continue",
            "Eidola, responding",
            "Remove Eidola",
        ),
        (
            "es",
            ["Tú · 21:05", "Eidola · 21:05"],
            "Pedir a Eidola que responda aquí",
            "Pedir a Eidola que continúe",
            "Eidola, respondiendo",
            "Quitar Eidola",
        ),
    ] {
        speak(cx, locale);
        assert_eq!(said(cx, "space/post/0"), posts[0]);
        assert_eq!(said(cx, "space/post/1"), posts[1]);

        cx.update(|cx| view.update(cx, |v, cx| v.set_band_menu_for_test(Some("a1"), cx)));
        assert_eq!(said(cx, "space/band/menu/ask/0"), ask);
        cx.update(|cx| view.update(cx, |v, cx| v.set_band_menu_for_test(None, cx)));

        cx.update(|cx| {
            space.update(cx, |s, cx| {
                s.emit_cascade_paused_for_test(4, 4, "a2".into(), cx)
            })
        });
        cx.run_until_parked();
        assert_eq!(said(cx, "space/cascade/ask/0"), resume);

        let seq = cx.update(|cx| {
            space.update(cx, |s, cx| {
                s.push_streaming_turn_for_test(
                    Some("sofia".into()),
                    Some("a2".into()),
                    StreamingResponse::default(),
                    cx,
                )
            })
        });
        cx.run_until_parked();
        assert_eq!(said(cx, &format!("space/streaming/{seq}")), responding);
        cx.update(|cx| space.update(cx, |s, cx| s.finish_streaming_turn_for_test(seq, cx)));

        cx.update_window(window, |_, window, cx| {
            view.update(cx, |v, cx| {
                v.set_inspector_open_for_test(true, window, cx);
                v.inspector_toggle_participant("sofia", window, cx);
            })
        })
        .unwrap();
        assert_eq!(said(cx, "space/inspector/participants/sofia"), "Eidola");
        assert_eq!(
            said(cx, "space/inspector/participants/sofia/remove"),
            remove
        );
        cx.update_window(window, |_, window, cx| {
            view.update(cx, |v, cx| {
                v.inspector_toggle_participant("sofia", window, cx);
                v.set_inspector_open_for_test(false, window, cx);
            })
        })
        .unwrap();
    }

    let focus = view.read_with(cx, |v, _| v.focus_handle());
    cx.update_window(window, |_, window, cx| {
        focus.dispatch_action(&eidola_gui::actions::FindInSpace, window, cx)
    })
    .unwrap();
    cx.run_until_parked();
    for key in ["k", "e", "s"] {
        press(cx, window, key);
    }
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.toggle_find_overlay(window, cx))
    })
    .unwrap();
    cx.run_until_parked();
    assert!(said(cx, "space/find/result/0").starts_with("Tú: "));
    assert!(said(cx, "space/find/result/1").starts_with("Eidola: "));
    probe::set_probes_enabled(false);
}
