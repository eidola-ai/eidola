//! The surfaces that edit participants — the space inspector and the Agents and
//! Space Templates settings panes — in every locale the apps ship, and by
//! keyboard.

use crate::a11y;
use crate::panes::probes_on;
use crate::tab;

use eidola_app_core::{
    GlobalAgentInfo, HUMAN_PARTICIPANT_ID, ModelAvailability, ModelCapabilities, ModelInfo,
    ParticipantInfo, SpaceSettings, SpaceTemplateInfo, TemplateParticipantInfo,
    TemplateReferencedParticipant,
};
use eidola_gui::agents_settings::AgentsSettingsView;
use eidola_gui::i18n::{self, msg};
use eidola_gui::probe::{self, ProbeEntry};
use eidola_gui::settings::{SettingsPane, SettingsView};
use eidola_gui::space_view::SpaceView;
use eidola_gui::stores::{Stores, StoresStub};
use eidola_gui::templates_settings::TemplatesSettingsView;
use eidola_gui::window_input::WindowInput;
use gpui::{AnyWindowHandle, AppContext, Entity, Role, TestAppContext};
use gpui_component::Root;

type Entries = Vec<(String, ProbeEntry)>;

fn entries(cx: &mut TestAppContext, window: AnyWindowHandle) -> Entries {
    let id = window.window_id().as_u64();
    probe::clear_window(id);
    cx.update_window(window, |_, window, _| window.refresh())
        .unwrap();
    cx.run_until_parked();
    probe::window_entries(id)
}

#[track_caller]
fn entry<'a>(entries: &'a Entries, name: &str) -> &'a ProbeEntry {
    entries
        .iter()
        .find(|(n, _)| n == name)
        .map(|(_, e)| e)
        .unwrap_or_else(|| {
            let names: Vec<&String> = entries.iter().map(|(n, _)| n).collect();
            panic!("probe {name:?} missing; recorded: {names:?}")
        })
}

#[track_caller]
fn assert_entry(entries: &Entries, name: &str, role: Role, label: &str, value: Option<&str>) {
    let found = entry(entries, name);
    assert_eq!(found.role, role, "{name} role");
    assert_eq!(found.label.as_ref(), label, "{name} label");
    assert_eq!(found.value.as_deref(), value, "{name} value");
}

fn open<V: gpui::Render + 'static>(
    cx: &mut TestAppContext,
    locale: &str,
    build: impl FnOnce(Stores, &mut gpui::Window, &mut gpui::App) -> Entity<V>,
) -> (AnyWindowHandle, Entity<V>) {
    let stores = cx.update(|cx| {
        gpui_component::init(cx);
        eidola_gui::theme::install(cx);
        eidola_gui::install_host_services(cx);
        i18n::install(cx);
        i18n::apply(locale, cx);
        Stores::stub_with(fixture(), cx)
    });
    let mut inner = None;
    // The size a default window takes on the test display.
    let window = cx.open_window(
        gpui::size(gpui::px(1536.), gpui::px(1080.)),
        |window, cx| {
            let view = build(stores, window, cx);
            inner = Some(view.clone());
            Root::new(view, window, cx)
        },
    );
    (window.into(), inner.expect("a view"))
}

fn open_agents(
    cx: &mut TestAppContext,
    locale: &str,
) -> (AnyWindowHandle, Entity<AgentsSettingsView>) {
    open(cx, locale, |stores, window, cx| {
        cx.new(|cx| AgentsSettingsView::new(stores, window, cx))
    })
}

fn open_templates(
    cx: &mut TestAppContext,
    locale: &str,
) -> (AnyWindowHandle, Entity<TemplatesSettingsView>) {
    open(cx, locale, |stores, window, cx| {
        cx.new(|cx| TemplatesSettingsView::new(stores, window, cx))
    })
}

fn open_inspector(cx: &mut TestAppContext, locale: &str) -> (AnyWindowHandle, Entity<SpaceView>) {
    let (window, view) = open(cx, locale, |stores, window, cx| {
        cx.new(|cx| {
            SpaceView::new(
                stores,
                Some("demo".into()),
                WindowInput::new(cx),
                window,
                cx,
            )
        })
    });
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.set_inspector_open_for_test(true, window, cx))
    })
    .unwrap();
    cx.run_until_parked();
    (window, view)
}

/// Press the middle of the element recorded under `name`.
#[track_caller]
fn click(cx: &mut TestAppContext, window: AnyWindowHandle, name: &str) {
    let at = entry(&entries(cx, window), name).bounds.center();
    let mut vcx = gpui::VisualTestContext::from_window(window, cx);
    vcx.simulate_click(at, gpui::Modifiers::default());
    vcx.run_until_parked();
}

/// Press and release each key, on a freshly drawn frame: a control under the
/// keyboard is activated by the release.
fn press(cx: &mut TestAppContext, window: AnyWindowHandle, keys: &'static str) {
    for key in keys.split(' ') {
        entries(cx, window);
        let mut vcx = gpui::VisualTestContext::from_window(window, cx);
        vcx.simulate_keystrokes(key);
        let keystroke = gpui::Keystroke::parse(key).expect("a key");
        vcx.simulate_event(gpui::KeyUpEvent { keystroke });
        vcx.run_until_parked();
    }
}

fn model(id: &str) -> ModelInfo {
    ModelInfo {
        id: id.into(),
        sha256: None,
        tags: Vec::new(),
        context_length: 131_072,
        max_output_tokens: None,
        output_budget_class: None,
        capabilities: ModelCapabilities::default(),
        prompt_tiers: Vec::new(),
        prompt_credits_per_token: 0.5,
        completion_credits_per_token: 1.5,
        request_credits: None,
        availability: ModelAvailability::Available,
        architecture: None,
    }
}

fn participant(
    id: &str,
    kind: eidola_app_core::ParticipantKind,
    label: &str,
    model_ref: Option<&str>,
) -> ParticipantInfo {
    ParticipantInfo {
        id: id.into(),
        scope: "space".into(),
        source: eidola_app_core::ParticipantSource::Owned,
        kind,
        label: label.into(),
        model_ref: model_ref.map(str::to_string),
        model_notices: Vec::new(),
        system_prompt: None,
        notify_policy: "human".into(),
        role: "member".into(),
        seed: None,
        reference: None,
        reasoning_effort: None,
    }
}

/// Every piece of data here is a proper name or a figure, so any English word
/// a scene shows came from the interface.
fn fixture() -> StoresStub {
    let mut shared = participant(
        "p-sofia",
        eidola_app_core::ParticipantKind::Agent,
        "Sofia",
        None,
    );
    shared.source = eidola_app_core::ParticipantSource::Referenced;
    shared.scope = "global".into();
    StoresStub {
        models: vec![model("gemma4-31b"), model("kimi-k2-6")],
        participants: Some((
            "demo".into(),
            vec![
                participant(
                    "p-ada",
                    eidola_app_core::ParticipantKind::Agent,
                    "Ada",
                    Some("gemma4-31b"),
                ),
                shared,
            ],
        )),
        space_settings: Some((
            "demo".into(),
            SpaceSettings {
                cascade_limit: 4,
                router_model: Some("gemma4-31b".into()),
                ..Default::default()
            },
        )),
        agents: Some(vec![
            GlobalAgentInfo {
                id: "a-ada".into(),
                label: "Ada".into(),
                model_ref: Some("gemma4-31b".into()),
                system_prompt: None,
                notify_policy: "human".into(),
                notebook_space_id: Some("nb".into()),
                reasoning_effort: None,
                seed: None,
            },
            GlobalAgentInfo {
                id: "a-sofia".into(),
                label: "Sofia".into(),
                model_ref: None,
                system_prompt: None,
                notify_policy: "explicit".into(),
                notebook_space_id: None,
                reasoning_effort: None,
                seed: None,
            },
        ]),
        templates: vec![SpaceTemplateInfo {
            id: "t-kyoto".into(),
            title: "Kyoto".into(),
            cascade_limit: 6,
            router_model: Some("gemma4-31b".into()),
            participants: vec![TemplateParticipantInfo {
                id: "tp-ada".into(),
                label: "Ada".into(),
                model_ref: Some("gemma4-31b".into()),
                system_prompt: None,
                notify_policy: "human".into(),
                reasoning_effort: None,
            }],
            referenced: vec![TemplateReferencedParticipant {
                id: HUMAN_PARTICIPANT_ID.into(),
                kind: eidola_app_core::ParticipantKind::Agent,
                label: "Sofia".into(),
                model_ref: None,
                system_prompt: None,
                notify_policy: "all".into(),
                reasoning_effort: None,
            }],
        }],
        ..Default::default()
    }
}

/// The English words left in `text` once the fixture's own names are taken out.
fn latin_words(text: &str) -> Vec<String> {
    let mut text = text.to_string();
    for name in [
        "gemma4-31b",
        "kimi-k2-6",
        "qwen3.5-2b",
        "Ada",
        "Sofia",
        "Kyoto",
        "Eidola",
        "Assistant",
    ] {
        text = text.replace(name, " ");
    }
    text.split(|c: char| !c.is_ascii_alphabetic())
        .filter(|w| w.len() > 1)
        .map(str::to_string)
        .collect()
}

#[track_caller]
fn assert_no_english(entries: &Entries, prefix: &str) {
    let mut seen = 0;
    for (name, e) in entries.iter().filter(|(n, _)| n.starts_with(prefix)) {
        seen += 1;
        for text in std::iter::once(&e.label).chain(&e.value) {
            let words = latin_words(text);
            assert!(words.is_empty(), "{name} says {words:?} in {text:?}");
        }
    }
    assert!(seen > 5, "only {seen} elements under {prefix}");
}

/// In Chinese no Latin word can be a translation, so what assistive technology
/// hears of every form these surfaces have is checked whole.
#[gpui::test]
fn nothing_english_is_left_in_the_participant_surfaces(cx: &mut TestAppContext) {
    let _guard = probes_on();
    for locale in ["zh-Hans", "zh-Hant"] {
        let (window, view) = open_agents(cx, locale);
        assert_no_english(&entries(cx, window), "settings/agents/");
        cx.update_window(window, |_, window, cx| {
            view.update(cx, |v, cx| v.toggle_edit("a-ada", window, cx))
        })
        .unwrap();
        assert_no_english(&entries(cx, window), "settings/agents/");
        cx.update_window(window, |_, window, cx| {
            view.update(cx, |v, cx| v.arm_retire("a-ada", window, cx))
        })
        .unwrap();
        assert_no_english(&entries(cx, window), "settings/agents/");

        let (window, view) = open_templates(cx, locale);
        assert_no_english(&entries(cx, window), "settings/templates/");
        cx.update_window(window, |_, window, cx| {
            view.update(cx, |v, cx| {
                v.begin_edit("t-kyoto", window, cx);
                v.toggle_router_picker(cx);
            })
        })
        .unwrap();
        assert_no_english(&entries(cx, window), "settings/templates/");

        let (window, view) = open_inspector(cx, locale);
        assert_no_english(&entries(cx, window), "space/inspector");
        type Step = fn(&mut SpaceView, &mut gpui::Window, &mut gpui::Context<SpaceView>);
        let steps: [Step; 6] = [
            |v, w, cx| v.inspector_toggle_participant("p-ada", w, cx),
            |v, w, cx| v.inspector_begin_promote(w, cx),
            |v, w, cx| v.inspector_toggle_participant("p-sofia", w, cx),
            |v, w, cx| v.inspector_begin_add_participant(w, cx),
            |v, w, cx| v.inspector_begin_invite(w, cx),
            |v, w, cx| v.inspector_begin_template(w, cx),
        ];
        for step in steps {
            cx.update_window(window, |_, window, cx| {
                view.update(cx, |v, cx| step(v, window, cx))
            })
            .unwrap();
            assert_no_english(&entries(cx, window), "space/inspector");
        }
    }
    probe::set_probes_enabled(false);
}

/// The sentences that are assembled from data read as whole sentences.
#[gpui::test]
fn summaries_are_whole_sentences_in_the_readers_language(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, _) = open_agents(cx, "fr");
    let agents = entries(cx, window);
    assert_entry(
        &agents,
        "settings/agents/a-ada",
        Role::ListItem,
        "Ada",
        Some("gemma4-31b · Eidola · répond aux personnes"),
    );
    assert_entry(
        &agents,
        "settings/agents/a-sofia",
        Role::ListItem,
        "Sofia",
        Some("aucun modèle · répond quand on le sollicite"),
    );
    assert_entry(
        &agents,
        "settings/agents/list",
        Role::List,
        "Agents partagés",
        None,
    );

    let (window, _) = open_templates(cx, "es");
    assert_entry(
        &entries(cx, window),
        "settings/templates/t-kyoto",
        Role::ListItem,
        "Kyoto",
        Some(
            "respuestas seguidas: 6 · enrutamiento gemma4-31b · Eidola · \
             Sofia, Ada",
        ),
    );

    let (window, _) = open_inspector(cx, "es");
    let inspector = entries(cx, window);
    // What a row shows beside the name is said with it.
    assert_entry(
        &inspector,
        "space/inspector/participants/p-ada",
        Role::Button,
        "Ada",
        Some("gemma4-31b · Eidola"),
    );
    assert_entry(
        &inspector,
        "space/inspector/participants/p-sofia",
        Role::Button,
        "Sofia",
        Some("compartido · sin modelo"),
    );
    assert_entry(
        &inspector,
        "space/inspector/participants/p-sofia/item",
        Role::ListItem,
        "Sofia",
        None,
    );
    probe::set_probes_enabled(false);
}

/// Opening a model list moves the keyboard into it, the arrows walk it, and
/// leaving it — by a choice or by Escape — puts the keyboard back on the button.
#[gpui::test]
fn a_model_picker_works_by_keyboard(cx: &mut TestAppContext) {
    let _guard = probes_on();
    const BUTTON: &str = "settings/templates/editor/router";
    const MENU: &str = "settings/templates/editor/router/menu";
    let (window, view) = open_templates(cx, "en");
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| {
            v.begin_edit("t-kyoto", window, cx);
            v.set_router_model(None, cx);
        })
    })
    .unwrap();
    let is_open = |cx: &mut TestAppContext| entries(cx, window).iter().any(|(n, _)| n == MENU);
    let router = |cx: &mut TestAppContext| view.read_with(cx, |v, _| v.draft_router_model());

    click(cx, window, BUTTON);
    assert!(is_open(cx));
    assert_eq!(
        entry(
            &entries(cx, window),
            "settings/templates/editor/router/option/off"
        )
        .role,
        Role::ListBoxOption
    );
    // Off, then the two models; Up at the top and Down at the end stay put.
    press(cx, window, "up down down down enter");
    assert_eq!(router(cx), Some(Some("kimi-k2-6".into())));
    assert!(!is_open(cx), "a choice closes the list");

    // The button holds the keyboard again: Enter opens the list, at the choice.
    press(cx, window, "enter");
    assert!(is_open(cx), "focus came back to the button");
    press(cx, window, "up enter");
    assert_eq!(router(cx), Some(Some("gemma4-31b".into())));

    press(cx, window, "enter");
    press(cx, window, "home escape");
    assert!(!is_open(cx), "Escape closes the list");
    assert_eq!(
        router(cx),
        Some(Some("gemma4-31b".into())),
        "and chooses nothing"
    );
    press(cx, window, "enter");
    assert!(is_open(cx), "Escape gave the keyboard back too");
    probe::set_probes_enabled(false);
}

/// The same list in the inspector, where the space's own Escape chain closes it.
#[gpui::test]
fn the_inspectors_picker_gives_the_keyboard_back_on_escape(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view) = open_inspector(cx, "en");
    let is_open =
        |cx: &mut TestAppContext| view.read_with(cx, |v, _| v.inspector_picker_open_for_test());
    click(cx, window, "space/inspector/router");
    assert!(is_open(cx));
    entries(cx, window);
    press(cx, window, "down");
    press(cx, window, "escape");
    assert!(!is_open(cx));
    entries(cx, window);
    press(cx, window, "enter");
    assert!(is_open(cx), "Enter lands on the picker's button");
    probe::set_probes_enabled(false);
}

/// A list can shrink while the keyboard is in it: a backend is removed, or its
/// models are read again. The keyboard goes to the last option left, or to the
/// button when none is.
#[gpui::test]
fn a_shrinking_model_list_keeps_the_keyboard(cx: &mut TestAppContext) {
    let _guard = probes_on();
    const PICKER: &str = "settings/templates/editor/router";
    let mut held = None;
    let (window, view) = open(cx, "en", |stores, window, cx| {
        held = Some(stores.clone());
        cx.new(|cx| TemplatesSettingsView::new(stores, window, cx))
    });
    let stores = held.expect("the view was built");
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.begin_edit("t-kyoto", window, cx))
    })
    .unwrap();
    let focused = |cx: &mut TestAppContext| {
        entries(cx, window);
        a11y::tree(cx, window)
            .focused()
            .and_then(|n| n.probe.clone())
    };
    click(cx, window, PICKER);
    press(cx, window, "end");
    assert_eq!(
        focused(cx).as_deref(),
        Some("settings/templates/editor/router/option/0/1")
    );
    cx.update(|cx| {
        stores
            .models
            .update(cx, |s, cx| s.reconcile_for_test(Vec::new(), cx))
    });
    assert_eq!(
        focused(cx).as_deref(),
        Some("settings/templates/editor/router/option/off")
    );
    probe::set_probes_enabled(false);
}

/// A stepper button carries the value it moves, and one that has reached its
/// limit keeps the keyboard rather than dropping it.
#[gpui::test]
fn the_cascade_stepper_says_its_value_and_keeps_focus_at_a_limit(cx: &mut TestAppContext) {
    let _guard = probes_on();
    const DEC: &str = "settings/templates/editor/cascade/dec";
    let (window, view) = open_templates(cx, "zh-Hans");
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.begin_edit("t-kyoto", window, cx))
    })
    .unwrap();
    click(cx, window, DEC);
    let now = entries(cx, window);
    assert_entry(&now, DEC, Role::Button, "降低连续回复上限", Some("5"));
    assert_entry(
        &now,
        "settings/templates/editor/cascade",
        Role::Label,
        "连续回复上限",
        Some("5"),
    );
    press(cx, window, "enter enter enter enter enter enter");
    assert_eq!(view.read_with(cx, |v, _| v.draft_cascade()), Some(1));
    assert_entry(
        &entries(cx, window),
        DEC,
        Role::Button,
        "降低连续回复上限",
        Some("1"),
    );
    // Still on the button: it is a tab stop beside the other one.
    press(cx, window, "tab enter");
    assert_eq!(view.read_with(cx, |v, _| v.draft_cascade()), Some(2));
    probe::set_probes_enabled(false);
}

/// A name left blank is refused out loud, on the field and beside it, and the
/// refusal goes once there is a name.
#[gpui::test]
fn a_blank_name_is_refused_on_its_field(cx: &mut TestAppContext) {
    let _guard = probes_on();
    const NAME: &str = "settings/agents/editor/name";
    let (window, view) = open_agents(cx, "es");
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| {
            v.toggle_edit("a-ada", window, cx);
            let label = v.editing_label_state().expect("open");
            label.update(cx, |s, cx| s.set_value(" ", window, cx));
            v.save_edit(window, cx);
        })
    })
    .unwrap();
    let refused = entries(cx, window);
    assert_entry(
        &refused,
        NAME,
        Role::TextInput,
        "Nombre: Escribe un nombre.",
        None,
    );
    assert_entry(
        &refused,
        "settings/agents/editor/name/refused",
        Role::Alert,
        "Escribe un nombre.",
        None,
    );
    let label = view
        .read_with(cx, |v, _| v.editing_label_state())
        .expect("the editor stays open");
    cx.update_window(window, |_, window, cx| {
        label.update(cx, |s, cx| s.set_value("Ada", window, cx))
    })
    .unwrap();
    let fixed = entries(cx, window);
    assert_entry(&fixed, NAME, Role::TextInput, "Nombre", None);
    assert!(!fixed.iter().any(|(n, _)| n.ends_with("/name/refused")));
    probe::set_probes_enabled(false);
}

/// The inspector says so too, for a participant's own name; one overridden to
/// empty in this space is not a mistake to report.
#[gpui::test]
fn the_inspector_refuses_a_blank_name_only_on_the_participant_itself(cx: &mut TestAppContext) {
    let _guard = probes_on();
    const REFUSED: &str = "space/inspector/participants/editor/name/refused";
    let (window, view) = open_inspector(cx, "es");
    let save_blank = |cx: &mut TestAppContext, id: &str| {
        cx.update_window(window, |_, window, cx| {
            view.update(cx, |v, cx| {
                v.inspector_toggle_participant(id, window, cx);
                let name = v.inspector_editing_label_state().expect("open");
                name.update(cx, |s, cx| s.set_value("", window, cx));
                v.inspector_save_participant_edit(window, cx);
            })
        })
        .unwrap();
    };
    save_blank(cx, "p-ada");
    assert_entry(
        &entries(cx, window),
        REFUSED,
        Role::Alert,
        "Escribe un nombre.",
        None,
    );
    save_blank(cx, "p-sofia");
    assert!(!entries(cx, window).iter().any(|(n, _)| n == REFUSED));
    assert!(view.read_with(cx, |v, _| v.inspector_editing_participant().is_none()));
    probe::set_probes_enabled(false);
}

/// The controls of a template's members say whose they are.
#[gpui::test]
fn a_templates_members_are_named_in_their_controls(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view) = open_templates(cx, "en");
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.begin_edit("t-kyoto", window, cx))
    })
    .unwrap();
    let now = entries(cx, window);
    assert_entry(
        &now,
        "settings/templates/participant/0",
        Role::Group,
        "Ada",
        None,
    );
    assert_entry(
        &now,
        "settings/templates/participant/0/remove",
        Role::Button,
        "Remove Ada",
        None,
    );
    probe::set_probes_enabled(false);
}

/// An open form's placeholder follows the language with the rest of the pane.
#[gpui::test]
fn an_open_forms_placeholder_follows_the_language(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view) = open_templates(cx, "en");
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| v.begin_create(window, cx))
    })
    .unwrap();
    let shown = |cx: &mut TestAppContext| {
        let title = view.read_with(cx, |v, _| v.draft_title_state()).unwrap();
        title.read_with(cx, |s, _| s.presentation().placeholder().to_string())
    };
    entries(cx, window);
    assert_eq!(shown(cx), "Template name");
    cx.update(|cx| i18n::apply("fr", cx));
    entries(cx, window);
    assert_eq!(shown(cx), "Nom du modèle d’espace");
    probe::set_probes_enabled(false);
}

/// What a screen reader is given for one state of a screen: each of
/// `sentences` is there, everything it can act on has a name, and no element's
/// name is read a second time by a piece of text inside it.
#[track_caller]
fn assert_readable(cx: &mut TestAppContext, window: AnyWindowHandle, sentences: &[&str]) {
    let tree = a11y::tree(cx, window);
    let nodes = tree.root.walk();
    for sentence in sentences {
        assert!(
            nodes.iter().any(|n| {
                n.label.as_deref() == Some(sentence) || n.value.as_deref() == Some(sentence)
            }),
            "{sentence:?} is not in the tree:\n{tree}"
        );
    }
    for node in nodes {
        let named = node.label.as_deref().is_some_and(|l| !l.trim().is_empty());
        let actionable = [
            Role::Button,
            Role::ListBoxOption,
            Role::TextInput,
            Role::MultilineTextInput,
            Role::Switch,
        ]
        .into_iter()
        .any(|role| node.is(role));
        assert!(named || !actionable, "{node:?} has no name:\n{tree}");
        if !actionable && !node.is(Role::Alert) {
            continue;
        }
        for inner in node.walk().into_iter().skip(1) {
            let text = inner.label.as_deref().or(inner.value.as_deref());
            assert!(
                !inner.is(Role::Label) || text != node.label.as_deref(),
                "{:?} is said twice:\n{tree}",
                node.label
            );
        }
    }
}

#[gpui::test]
fn a_screen_reader_gets_every_sentence_of_the_agents_pane(cx: &mut TestAppContext) {
    let _guard = probes_on();
    for locale in ["en", "fr"] {
        let (window, view) = open_agents(cx, locale);
        let (title, lead) = cx.update(|cx| (msg::agents_title(cx), msg::agents_lead(cx)));
        assert_readable(cx, window, &[&title, &lead, "Ada", "Sofia"]);
        let places: Vec<_> = a11y::tree(cx, window)
            .probed("settings/agents/list")
            .walk()
            .into_iter()
            .filter(|n| n.is(Role::ListItem))
            .map(|n| {
                (
                    n.aria["position_in_set"].as_u64(),
                    n.aria["size_of_set"].as_u64(),
                )
            })
            .collect();
        assert_eq!(places, [(Some(0), Some(2)), (Some(1), Some(2))]);

        cx.update_window(window, |_, window, cx| {
            view.update(cx, |v, cx| v.toggle_edit("a-ada", window, cx))
        })
        .unwrap();
        let (lead, charter) =
            cx.update(|cx| (msg::agents_editor_lead(cx), msg::agents_charter(cx)));
        assert_readable(cx, window, &[&lead, &charter]);

        cx.update_window(window, |_, window, cx| {
            view.update(cx, |v, cx| v.arm_retire("a-ada", window, cx))
        })
        .unwrap();
        let note = cx.update(|cx| msg::agents_retire_note(cx));
        assert_readable(cx, window, &[&note]);
    }
    probe::set_probes_enabled(false);
}

#[gpui::test]
fn a_screen_reader_gets_every_sentence_of_the_templates_pane(cx: &mut TestAppContext) {
    let _guard = probes_on();
    for locale in ["en", "fr"] {
        let (window, view) = open_templates(cx, locale);
        let (title, lead) = cx.update(|cx| (msg::templates_title(cx), msg::templates_lead(cx)));
        assert_readable(cx, window, &[&title, &lead]);

        cx.update_window(window, |_, window, cx| {
            view.update(cx, |v, cx| {
                v.begin_edit("t-kyoto", window, cx);
                v.toggle_router_picker(cx);
            })
        })
        .unwrap();
        let said = cx.update(|cx| {
            [
                msg::templates_cascade_help(cx),
                msg::templates_router_cost(cx),
                msg::participants_router_help(cx),
                msg::templates_participants(cx),
            ]
        });
        assert_readable(cx, window, &said.each_ref().map(|s| s.as_ref()));
    }
    probe::set_probes_enabled(false);
}

#[gpui::test]
fn a_screen_reader_gets_every_sentence_of_the_inspector(cx: &mut TestAppContext) {
    let _guard = probes_on();
    for locale in ["en", "fr"] {
        let (window, view) = open_inspector(cx, locale);
        let said = cx.update(|cx| {
            [
                msg::inspector_space(cx),
                msg::inspector_participants(cx),
                msg::inspector_cascade_help(cx),
                msg::inspector_router_cost(cx),
                msg::participants_router_help(cx),
            ]
        });
        assert_readable(cx, window, &said.each_ref().map(|s| s.as_ref()));

        type Step = fn(&mut SpaceView, &mut gpui::Window, &mut gpui::Context<SpaceView>);
        type Said = fn(&gpui::App) -> gpui::SharedString;
        let steps: [(Step, Said); 4] = [
            (
                |v, w, cx| v.inspector_toggle_participant("p-ada", w, cx),
                |cx| msg::participants_seed_help(cx),
            ),
            (
                |v, w, cx| v.inspector_begin_promote(w, cx),
                |cx| msg::inspector_share_note(cx, "Ada"),
            ),
            (
                |v, w, cx| v.inspector_toggle_participant("p-sofia", w, cx),
                |cx| msg::inspector_scope_here_note(cx),
            ),
            (
                |v, w, cx| v.inspector_begin_add_participant(w, cx),
                |cx| msg::participants_prompt(cx),
            ),
        ];
        for (step, said) in steps {
            cx.update_window(window, |_, window, cx| {
                view.update(cx, |v, cx| step(v, window, cx))
            })
            .unwrap();
            let said = cx.update(|cx| said(cx));
            assert_readable(cx, window, &[&said]);
        }
    }
    probe::set_probes_enabled(false);
}

/// The Agents and Templates panes with an editor open, in a Settings window too
/// short for them.
#[gpui::test]
fn an_open_editor_scrolls_to_where_the_keyboard_goes(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let height = gpui::px(320.);
    let (window, view) = open(cx, "en", |stores, window, cx| {
        cx.new(|cx| SettingsView::new(stores, window, cx))
    });
    cx.simulate_window_resize(window, gpui::size(gpui::px(820.), height));
    let (agents, templates) = view.read_with(cx, |v, _| (v.agents_pane(), v.templates_pane()));
    for (pane, prefix) in [
        (SettingsPane::Agents, "settings/agents/"),
        (SettingsPane::Templates, "settings/templates/"),
    ] {
        cx.update_window(window, |_, window, cx| {
            view.update(cx, |v, cx| v.select(pane, cx));
            match pane {
                SettingsPane::Agents => {
                    agents.update(cx, |v, cx| v.toggle_edit("a-ada", window, cx))
                }
                _ => templates.update(cx, |v, cx| v.begin_edit("t-kyoto", window, cx)),
            }
        })
        .unwrap();
        let seen = tab::tab_through(cx, window, prefix, &[], |_, bounds| {
            bounds.top() >= eidola_gui::titlebar::DRAG_BAND_HEIGHT && bounds.bottom() <= height
        });
        assert!(seen.len() >= 6, "{prefix}: {seen:?}");
    }
}

/// In a window too short for the inspector, Tab reaches every control of it and
/// brings it into sight.
#[gpui::test]
fn the_inspector_scrolls_to_where_the_keyboard_goes(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let height = gpui::px(320.);
    let (window, _view) = open_inspector(cx, "en");
    cx.simulate_window_resize(window, gpui::size(gpui::px(1100.), height));
    let seen = tab::tab_through(cx, window, "space/inspector/", &[], |_, bounds| {
        bounds.top() >= gpui::px(0.) && bounds.bottom() <= height
    });
    assert!(seen.len() >= 5, "{seen:?}");
}

/// Escape with the keyboard inside an open list closes it and puts the keyboard
/// back on its button, for the pickers the Agents and Templates panes own.
#[gpui::test]
fn escape_in_a_panes_picker_gives_the_keyboard_back(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (agents, view) = open_agents(cx, "en");
    cx.update_window(agents, |_, window, cx| {
        view.update(cx, |v, cx| v.toggle_edit("a-ada", window, cx))
    })
    .unwrap();
    let (templates, view) = open_templates(cx, "en");
    cx.update_window(templates, |_, window, cx| {
        view.update(cx, |v, cx| v.begin_edit("t-kyoto", window, cx))
    })
    .unwrap();
    for (window, button) in [
        (agents, "settings/agents/editor/model"),
        (templates, "settings/templates/editor/router"),
    ] {
        let menu = format!("{button}/menu");
        let is_open = |cx: &mut TestAppContext| entries(cx, window).iter().any(|(n, _)| *n == menu);
        click(cx, window, button);
        assert!(is_open(cx), "{button}");
        let tree = a11y::tree(cx, window);
        assert!(
            tree.focused().is_some_and(|n| n.is(Role::ListBoxOption)),
            "{button}: the keyboard is in the list"
        );
        press(cx, window, "escape");
        assert!(!is_open(cx), "{button}: closed");
        let tree = a11y::tree(cx, window);
        assert_eq!(
            tree.focused().and_then(|n| n.probe.as_deref()),
            Some(button)
        );
    }
    probe::set_probes_enabled(false);
}

/// A name that has been given stops being refused, whatever else the same save
/// is refused for.
#[gpui::test]
fn a_given_name_is_not_refused_along_with_a_seed(cx: &mut TestAppContext) {
    let _guard = probes_on();
    let (window, view) = open_agents(cx, "en");
    let refusals = |cx: &mut TestAppContext| -> Vec<String> {
        entries(cx, window)
            .iter()
            .filter(|(_, e)| e.role == Role::Alert)
            .map(|(n, _)| n.clone())
            .collect()
    };
    let save_named = |cx: &mut TestAppContext, name: &'static str| {
        cx.update_window(window, |_, window, cx| {
            view.update(cx, |v, cx| {
                let label = v.editing_label_state().expect("open");
                label.update(cx, |s, cx| s.set_value(name, window, cx));
                v.save_edit(window, cx);
            })
        })
        .unwrap()
    };
    cx.update_window(window, |_, window, cx| {
        view.update(cx, |v, cx| {
            v.toggle_edit("a-ada", window, cx);
            let seed = v.editing_seed_state().expect("open");
            seed.update(cx, |s, cx| s.set_value("not a number", window, cx));
        })
    })
    .unwrap();
    save_named(cx, "");
    let refused = refusals(cx);
    assert!(refused.iter().any(|n| n.ends_with("/name/refused")));
    save_named(cx, "Ada");
    let refused = refusals(cx);
    assert!(view.read_with(cx, |v, _| v.editing_seed_refused()));
    assert!(
        !refused.iter().any(|n| n.ends_with("/name/refused")),
        "{refused:?}"
    );
    probe::set_probes_enabled(false);
}
