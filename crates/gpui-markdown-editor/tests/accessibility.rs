//! What a screen reader is given of an editor: the structure of a read-only
//! document, the text field of an editable one, and nothing of either until
//! it is asked for.

#[path = "../../eidola-gui/tests/support/a11y.rs"]
mod a11y;

use std::cell::RefCell;
use std::rc::Rc;

use a11y::{Node, Tree};
use gpui::accesskit::{Action, ActionData, TextPosition, TextSelection};
use gpui::{
    AnyWindowHandle, AppContext, Bounds, Entity, Focusable, Role, TestAppContext, WindowBounds,
    WindowOptions, point, px, size,
};
use gpui_markdown_editor::accessibility::roles;
use gpui_markdown_editor::{
    Accessibility, AccessibilityWords, AlertTitles, EditorState, EmbedMap, LinkTarget,
    MarkdownEditor, MarkdownEditorState, MarkdownStyle, Selection,
};

#[derive(Clone, Debug, PartialEq)]
enum Pressed {
    Link(LinkTarget),
    Embed(u64),
}

struct Harness {
    editor: Entity<MarkdownEditorState>,
    disabled: bool,
    accessibility: Option<Accessibility>,
    titles: AlertTitles,
    pressed: Option<Rc<RefCell<Vec<Pressed>>>>,
    /// Whether text described as growing still is.
    growing: Rc<std::cell::Cell<bool>>,
}

impl gpui::Render for Harness {
    fn render(
        &mut self,
        _: &mut gpui::Window,
        cx: &mut gpui::Context<Self>,
    ) -> impl gpui::IntoElement {
        let mut style = MarkdownStyle::from_theme(cx);
        style.alert_titles = self.titles.clone();
        let mut editor = MarkdownEditor::new(&self.editor)
            .disabled(self.disabled)
            .style(style);
        if let Some(mut accessibility) = self.accessibility.clone() {
            accessibility.growing &= self.growing.get();
            editor = editor.accessible(accessibility);
        }
        if let Some(pressed) = self.pressed.clone() {
            let embeds = pressed.clone();
            editor = editor
                .on_link_click(move |target, _, _| {
                    pressed.borrow_mut().push(Pressed::Link(target.clone()))
                })
                .on_embed_click(move |ordinal, _, _| {
                    embeds.borrow_mut().push(Pressed::Embed(ordinal))
                });
        }
        editor
    }
}

fn open(
    cx: &mut TestAppContext,
    state: EditorState,
    configure: impl FnOnce(&mut Harness),
) -> (AnyWindowHandle, Entity<MarkdownEditorState>) {
    cx.update(|cx| {
        gpui_component::init(cx);
        let mut inner = None;
        let window = cx
            .open_window(
                WindowOptions {
                    window_bounds: Some(WindowBounds::Windowed(Bounds {
                        origin: point(px(0.), px(0.)),
                        size: size(px(420.), px(900.)),
                    })),
                    ..Default::default()
                },
                |window, cx| {
                    let editor = cx.new(|cx| MarkdownEditorState::with_state(state, window, cx));
                    inner = Some(editor.clone());
                    let mut harness = Harness {
                        editor,
                        disabled: false,
                        accessibility: Some(Accessibility::new("Note").id("note")),
                        titles: AlertTitles::default(),
                        pressed: None,
                        growing: Rc::new(true.into()),
                    };
                    configure(&mut harness);
                    let harness = cx.new(|_| harness);
                    cx.new(|cx| gpui_component::Root::new(harness, window, cx))
                },
            )
            .expect("open window");
        (window.into(), inner.expect("editor built"))
    })
}

fn read(cx: &mut TestAppContext, markdown: &str) -> Tree {
    let (window, _) = open(cx, EditorState::with_markdown(markdown), |harness| {
        harness.disabled = true;
    });
    a11y::tree(cx, window)
}

/// A document's outline, one line a node: its role, its name, its text.
fn outline(node: &Node) -> Vec<String> {
    fn add(node: &Node, depth: usize, out: &mut Vec<String>) {
        let mut line = format!("{}{}", "  ".repeat(depth), node.role);
        if let Some(label) = &node.label {
            line += &format!(" [{label}]");
        }
        if let Some(value) = &node.value {
            line += &format!(" {value}");
        }
        out.push(line);
        for child in &node.children {
            add(child, depth + 1, out);
        }
    }
    let mut out = Vec::new();
    for child in &node.children {
        add(child, 0, &mut out);
    }
    out
}

#[track_caller]
fn assert_outline(tree: &Tree, expected: &[&str]) {
    assert_eq!(outline(tree.probed("note")), expected);
}

fn role(role: Role) -> String {
    format!("{role:?}")
}

#[gpui::test]
fn a_document_reads_as_its_structure_without_delimiters(cx: &mut TestAppContext) {
    let tree = read(
        cx,
        "# A **bold** title\n\n\
         Some *emphasis*, `code` &amp; a\nsoft break.\n\n\
         - one\n- two\n  1. nested\n\n\
         > said\n\n\
         ```rust\nfn main() {}\n```\n\n\
         ---\n\n\
         $$\nx^2\n$$\n",
    );
    let note = tree.probed("note");
    assert!(note.is(Role::Document));
    assert_eq!(note.label.as_deref(), Some("Note"));
    assert_eq!(note.value, None);
    let heading = format!("{} [A bold title]", role(roles::HEADING));
    assert_outline(
        &tree,
        &[
            &heading,
            "Label Some emphasis, code & a soft break.",
            "List",
            "  ListItem",
            "    Label • one",
            "  ListItem",
            "    Label • two",
            "    List",
            "      ListItem",
            "        Label 1. nested",
            "Blockquote [Quote]",
            "  Label said",
            "Code [Code, rust]",
            "  Label fn main() {}",
            "Splitter",
            "Math [x^2]",
        ],
    );
    let heading = tree.named(roles::HEADING, "A bold title");
    assert_eq!(heading.aria["level"].as_u64(), Some(1));
    let items: Vec<_> = tree
        .root
        .walk()
        .into_iter()
        .filter(|node| node.is(Role::ListItem))
        .map(|node| {
            (
                node.aria["position_in_set"].as_u64(),
                node.aria["size_of_set"].as_u64(),
            )
        })
        .collect();
    assert_eq!(
        items,
        [(Some(0), Some(2)), (Some(1), Some(2)), (Some(0), Some(1))]
    );
}

#[gpui::test]
fn links_and_images_stand_in_the_text_and_a_link_can_be_followed(cx: &mut TestAppContext) {
    let pressed: Rc<RefCell<Vec<Pressed>>> = Rc::default();
    let handler = pressed.clone();
    let (window, _) = open(
        cx,
        EditorState::with_markdown(
            "See [the **docs**](https://example.com) and ![a cat](cat.png) now.[^1]\n\n\
             [^1]: A note.\n",
        ),
        |harness| {
            harness.disabled = true;
            harness.pressed = Some(handler);
        },
    );
    let tree = a11y::tree(cx, window);
    assert_outline(
        &tree,
        &[
            "Paragraph",
            "  Label See",
            "  Link [the docs]",
            "  Label and",
            "  Image [a cat]",
            "  Label now.",
            "  Link [Footnote 1]",
            "Group",
            "  Label Footnote 1",
            "  Label A note.",
        ],
    );
    a11y::click(cx, window, tree.named(Role::Link, "the docs"));
    a11y::click(cx, window, tree.named(Role::Link, "Footnote 1"));
    let pressed = pressed.borrow();
    assert_eq!(
        pressed[0],
        Pressed::Link(LinkTarget::Url("https://example.com".into()))
    );
    assert!(matches!(pressed[1], Pressed::Link(LinkTarget::Offset(_))));
}

#[gpui::test]
fn a_link_nothing_follows_offers_no_action(cx: &mut TestAppContext) {
    let tree = read(cx, "[docs](https://example.com)");
    let link = tree.named(Role::Link, "docs");
    assert!(
        !link.aria["on_action"].to_string().contains("Click"),
        "{:?}",
        link.aria
    );
}

#[gpui::test]
fn a_task_is_a_checkbox_that_only_reports(cx: &mut TestAppContext) {
    let tree = read(cx, "- [x] buy [milk](https://m.example)\n- [ ] sleep\n");
    let done = tree.named(Role::CheckBox, "buy milk");
    assert_eq!(done.aria["toggled"].as_str(), Some("True"));
    assert!(done.disabled);
    let todo = tree.named(Role::CheckBox, "sleep");
    assert_eq!(todo.aria["toggled"].as_str(), Some("False"));
    tree.named(Role::Link, "milk");
}

#[gpui::test]
fn structure_within_structure_keeps_its_markers(cx: &mut TestAppContext) {
    let tree = read(
        cx,
        "> - quoted\n\n1. [link](https://a.example) first\n\n   > deep\n2. ![pic](p.png)\n\n\
         Noted.[^n]\n\n[^n]: See:\n\n    - listed\n",
    );
    assert_outline(
        &tree,
        &[
            "Blockquote [Quote]",
            "  List",
            "    ListItem",
            "      Label • quoted",
            "List",
            "  ListItem",
            "    Paragraph",
            "      Label 1.",
            "      Link [link]",
            "      Label first",
            "    Blockquote [Quote]",
            "      Label deep",
            "  ListItem",
            "    Paragraph",
            "      Label 2.",
            "      Image [pic]",
            "Paragraph",
            "  Label Noted.",
            "  Link [Footnote 1]",
            "Group",
            "  Label Footnote 1",
            "  Label See:",
            "  List",
            "    ListItem",
            "      Label • listed",
        ],
    );
}

#[gpui::test]
fn a_table_reads_by_rows_and_cells(cx: &mut TestAppContext) {
    let tree = read(cx, "| Name | Age |\n|---|--:|\n| *Ada* | 36 |\n| Bob | |\n");
    let table = tree
        .root
        .walk()
        .into_iter()
        .find(|node| node.is(roles::TABLE))
        .expect("a table");
    assert_eq!(table.children.len(), 3);
    let text: Vec<Vec<String>> = table
        .children
        .iter()
        .map(|row| {
            assert!(row.is(roles::ROW));
            row.children
                .iter()
                .map(|cell| {
                    cell.children
                        .iter()
                        .filter_map(|text| text.value.clone())
                        .collect()
                })
                .collect()
        })
        .collect();
    assert_eq!(text, [["Name", "Age"], ["Ada", "36"], ["Bob", ""]]);
    let ada = &table.children[1].children[0];
    assert_eq!(ada.aria["row_index"].as_u64(), Some(1));
    assert_eq!(ada.aria["column_index"].as_u64(), Some(0));
}

#[gpui::test]
fn the_words_an_editor_adds_are_the_hosts(cx: &mut TestAppContext) {
    let (window, _) = open(
        cx,
        EditorState::with_markdown(
            "> [!NOTE]\n> careful\n\n> dit\n\n```\nx\n```\n\n```sh\ny\n```\n\n![](a.png)\n",
        ),
        |harness| {
            harness.disabled = true;
            harness.titles.note = "REMARQUE".into();
            harness.accessibility = Some(Accessibility::new("Note").id("note").words(
                AccessibilityWords {
                    code: "Code".into(),
                    code_in: Rc::new(|language| format!("Code en {language}").into()),
                    quote: "Citation".into(),
                    table: "Tableau".into(),
                    image: "Une image".into(),
                    footnote: Rc::new(|number| format!("Note {number}").into()),
                },
            ));
        },
    );
    let tree = a11y::tree(cx, window);
    assert_outline(
        &tree,
        &[
            "Blockquote",
            "  Label REMARQUE",
            "  Label careful",
            "Blockquote [Citation]",
            "  Label dit",
            "Code [Code]",
            "  Label x",
            "Code [Code en sh]",
            "  Label y",
            "Image [Une image]",
        ],
    );
}

#[gpui::test]
fn an_embed_reads_as_the_quote_it_shows_and_opens(cx: &mut TestAppContext) {
    let pressed: Rc<RefCell<Vec<Pressed>>> = Rc::default();
    let handler = pressed.clone();
    let mut state = EditorState::with_markdown("Before\n\n{{ embed 7 }}\n");
    state.embeds = EmbedMap::new([(7, "The **quoted** words".to_owned())]);
    let (window, _) = open(cx, state, |harness| {
        harness.disabled = true;
        harness.pressed = Some(handler);
    });
    let tree = a11y::tree(cx, window);
    assert_outline(
        &tree,
        &[
            "Label Before",
            "Blockquote [Quote]",
            "  Label The quoted words",
        ],
    );
    a11y::click(cx, window, tree.named(Role::Blockquote, "Quote"));
    assert_eq!(*pressed.borrow(), [Pressed::Embed(7)]);
}

/// What one frame of a long document costs with and without a description,
/// for a person to read: `cargo test … -- --ignored --nocapture`.
/// Text still arriving is described by the block, each once it is finished, so
/// nothing described changes as more arrives, and the end brings the rest.
#[gpui::test]
fn a_growing_document_is_read_a_finished_block_at_a_time(cx: &mut TestAppContext) {
    let whole = "One *two* three.\n\n- a\n- b\n  - c\n- d\n\n> said\n>\n> more\n\n\
                 ```rust\nlet x = 1;\n\nlet y = 2;\n```\n\n---\n\nThe end.";
    let growing = Rc::new(std::cell::Cell::new(true));
    let (window, editor) = open(cx, EditorState::with_markdown(""), |harness| {
        harness.disabled = true;
        harness.accessibility = Some(Accessibility::new("Note").id("note").growing());
        harness.growing = growing.clone();
    });
    let mut last: Vec<String> = Vec::new();
    let mut grew = 0;
    for end in (0..=whole.len()).filter(|end| whole.is_char_boundary(*end)) {
        cx.update(|cx| editor.update(cx, |e, cx| e.set_value(&whole[..end], cx)));
        let now = outline(a11y::tree(cx, window).probed("note"));
        assert!(
            now.starts_with(&last),
            "after {:?}, {last:?} became {now:?}",
            &whole[..end]
        );
        grew += usize::from(now != last);
        last = now;
    }
    assert_eq!(
        last,
        [
            "Label One two three.",
            "List",
            "  ListItem",
            "    Label • a",
            "  ListItem",
            "    Label • b",
            "    List",
            "      ListItem",
            "        Label • c",
            "  ListItem",
            "    Label • d",
            "Blockquote [Quote]",
            "  Label said",
            "  Label more",
            "Code [Code, rust]",
            "  Label let x = 1;\n\nlet y = 2;",
            "Splitter",
        ]
    );
    // Each addition is a whole block, never a token.
    assert!(grew <= 9, "{grew} changes");

    growing.set(false);
    let settled = outline(a11y::tree(cx, window).probed("note"));
    assert_eq!(settled[..last.len()], last);
    assert_eq!(settled[last.len()..], ["Label The end."]);
}

#[gpui::test]
fn a_one_line_field_says_what_is_wrong_with_it(cx: &mut TestAppContext) {
    let (window, _) = open(cx, EditorState::with_markdown("x"), |harness| {
        harness.accessibility = Some(
            Accessibility::new("Account ID")
                .id("note")
                .single_line()
                .invalid(Some("Not an ID".into())),
        );
    });
    let tree = a11y::tree(cx, window);
    let field = tree.named(Role::TextInput, "Account ID");
    assert_eq!(field.value.as_deref(), Some("x"));
    assert_eq!(
        field.aria["invalid"].as_str(),
        Some("True"),
        "{:?}",
        field.aria
    );
    assert_eq!(field.aria["description"].as_str(), Some("Not an ID"));
}

#[gpui::test]
#[ignore = "a measurement, not a check"]
fn measure_a_long_document(cx: &mut TestAppContext) {
    let part = "## Heading\n\nSome *prose* with `code`, a [link](https://a.example) and \
                enough words that the paragraph wraps over several lines of the page.\n\n\
                - one\n- two\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n```rust\nlet x = 1;\n```\n\n";
    let markdown = part.repeat(100);
    for disabled in [true, false] {
        let (window, _) = open(cx, EditorState::with_markdown(&markdown), |harness| {
            harness.disabled = disabled;
        });
        let frames = |cx: &mut TestAppContext| {
            let started = std::time::Instant::now();
            for _ in 0..10 {
                cx.update_window(window, |_, window, cx| {
                    window.refresh();
                    window.draw(cx).clear(cx);
                })
                .unwrap();
            }
            started.elapsed() / 10
        };
        frames(cx);
        let without = frames(cx);
        cx.activate_accessibility(window);
        frames(cx);
        let with = frames(cx);
        println!(
            "{} bytes, disabled {disabled}: {without:?}, described {with:?}",
            markdown.len()
        );
    }
}

#[gpui::test]
fn an_editor_that_did_not_opt_in_is_not_described(cx: &mut TestAppContext) {
    let (window, _) = open(cx, EditorState::with_markdown("# Streaming"), |harness| {
        harness.disabled = true;
        harness.accessibility = None;
    });
    let tree = a11y::tree(cx, window);
    let said = tree.to_string();
    assert!(!said.contains("Streaming"), "{said}");
}

// ---------------------------------------------------------------------------
// The text field
// ---------------------------------------------------------------------------

struct Field {
    window: AnyWindowHandle,
    editor: Entity<MarkdownEditorState>,
}

impl Field {
    fn open(cx: &mut TestAppContext, markdown: &str, caret: usize) -> Self {
        let mut state = EditorState::with_markdown(markdown);
        state.selection = Selection::Cursor(caret);
        let (window, editor) = open(cx, state, |_| {});
        Self { window, editor }
    }

    fn tree(&self, cx: &mut TestAppContext) -> Tree {
        a11y::tree(cx, self.window)
    }

    fn value(&self, cx: &mut TestAppContext) -> String {
        let tree = self.tree(cx);
        tree.probed("note").value.clone().expect("a field has text")
    }

    /// Select by characters of the field's text.
    fn select(&self, cx: &mut TestAppContext, anchor: usize, focus: usize) {
        let tree = self.tree(cx);
        let note = tree.probed("note");
        let position = |mut character: usize| {
            for run in note.children.iter().filter(|n| n.is(Role::TextRun)) {
                let len = run.value.as_deref().unwrap_or_default().chars().count();
                if character < len {
                    return TextPosition {
                        node: run.id,
                        character_index: character,
                    };
                }
                character -= len;
            }
            let last = note.children.iter().rfind(|n| n.is(Role::TextRun)).unwrap();
            TextPosition {
                node: last.id,
                character_index: last.value.as_deref().unwrap_or_default().chars().count(),
            }
        };
        let selection = TextSelection {
            anchor: position(anchor),
            focus: position(focus),
        };
        self.act(
            cx,
            Action::SetTextSelection,
            ActionData::SetTextSelection(selection),
        );
    }

    fn act(&self, cx: &mut TestAppContext, action: Action, data: ActionData) {
        let tree = self.tree(cx);
        cx.simulate_accessibility_action(self.window, tree.probed("note").id, action, Some(data));
        cx.run_until_parked();
    }

    fn set_value(&self, cx: &mut TestAppContext, value: &str) {
        self.act(cx, Action::SetValue, ActionData::Value(value.into()));
    }

    fn markdown(&self, cx: &TestAppContext) -> String {
        self.editor
            .read_with(cx, |editor, _| editor.value().to_string())
    }

    fn selected(&self, cx: &TestAppContext) -> String {
        self.editor.read_with(cx, |editor, _| {
            let selection = editor.selection().selection_range();
            editor.value()[selection].to_owned()
        })
    }
}

#[gpui::test]
fn an_editable_editor_is_a_focused_field_holding_what_it_shows(cx: &mut TestAppContext) {
    let field = Field::open(
        cx,
        "caret\n\n# A **bold** title\n\n- one\n- [ml](https://m.example)\n",
        0,
    );
    cx.update_window(field.window, |_, window, cx| {
        let focus = field.editor.focus_handle(cx);
        window.focus(&focus, cx);
    })
    .unwrap();
    let tree = field.tree(cx);
    let note = tree.probed("note");
    assert!(note.is(Role::MultilineTextInput));
    assert_eq!(tree.focused().map(|node| node.id), Some(note.id));
    let value = note.value.as_deref().unwrap();
    assert!(
        value.starts_with("caret\n") && value.contains("A bold title\n"),
        "{value:?}"
    );
    assert!(value.contains("• one\n• ml"), "{value:?}");
    assert!(!value.contains(['*', '#', '[']), "{value:?}");
    let runs: String = note
        .children
        .iter()
        .filter(|node| node.is(Role::TextRun))
        .filter_map(|node| node.value.as_deref())
        .collect();
    assert_eq!(runs, value, "the runs are the value, piece by piece");
    tree.named(Role::Link, "ml");
}

#[gpui::test]
fn an_empty_field_can_still_hold_the_caret(cx: &mut TestAppContext) {
    let field = Field::open(cx, "", 0);
    assert_eq!(field.value(cx), "");
    field.set_value(cx, "hello");
    assert_eq!(field.markdown(cx), "hello");
}

#[gpui::test]
fn a_long_line_is_cut_where_it_wraps_and_none_of_it_is_lost(cx: &mut TestAppContext) {
    let words = "word ".repeat(200);
    let field = Field::open(cx, words.trim(), 0);
    let tree = field.tree(cx);
    let runs = tree.probed("note").children.len();
    assert!(runs > 3, "{runs} runs");
    assert_eq!(field.value(cx), words.trim());
}

#[gpui::test]
fn selecting_characters_selects_the_source_they_show(cx: &mut TestAppContext) {
    let field = Field::open(cx, "first\n\nsay **bold** now", 0);
    let value = field.value(cx);
    let at = value.find("bold").unwrap();
    field.select(cx, at, at + 4);
    assert_eq!(field.selected(cx), "bold");
    let at = value.find("say").unwrap();
    field.select(cx, at + 3, at);
    assert_eq!(field.selected(cx), "say");
}

#[gpui::test]
fn replacing_the_selected_text_edits_there(cx: &mut TestAppContext) {
    let field = Field::open(cx, "first\n\nsay **bold** now", 0);
    let at = field.value(cx).find("bold").unwrap();
    field.select(cx, at, at + 4);
    field.act(
        cx,
        Action::ReplaceSelectedText,
        ActionData::Value("brave".into()),
    );
    assert_eq!(field.markdown(cx), "first\n\nsay **brave** now");
}

#[gpui::test]
fn setting_the_value_changes_only_what_differs(cx: &mut TestAppContext) {
    let field = Field::open(cx, "first\n\nsay **bold** *now*", 0);
    let value = field.value(cx);
    field.set_value(cx, &value.replace("say", "shout"));
    assert_eq!(field.markdown(cx), "first\n\nshout **bold** *now*");
    let value = field.value(cx);
    field.set_value(cx, &value.replace("bold", "bolder"));
    assert_eq!(field.markdown(cx), "first\n\nshout **bolder** *now*");
    let value = field.value(cx);
    field.set_value(cx, &value);
    assert_eq!(field.markdown(cx), "first\n\nshout **bolder** *now*");
}

#[gpui::test]
fn a_formula_is_read_as_its_source_and_not_edited_in_part(cx: &mut TestAppContext) {
    let markdown = "first\n\nso $x^2$ holds";
    let field = Field::open(cx, markdown, 0);
    let value = field.value(cx);
    assert!(value.ends_with("so x^2 holds"), "{value:?}");
    field.set_value(cx, &value.replace("x^2", "x^3"));
    assert_eq!(field.markdown(cx), markdown);
    field.set_value(cx, &value.replace("holds", "ends"));
    assert_eq!(field.markdown(cx), "first\n\nso $x^2$ ends");
}

#[gpui::test]
fn a_tables_cells_are_told_apart(cx: &mut TestAppContext) {
    let table = "| a |  | c |\n| --- | --- | --- |\n| d | e |  |\n\nend";
    let field = Field::open(cx, table, table.len());
    assert_eq!(field.value(cx), "a\t\tc\nd\te\t\nend");
    for (asked, source) in [
        ("a\tX\tc\nd\te\t\nend", table.replace("|  | c", "| X | c")),
        ("a\t\tc\nd\te\tX\nend", table.replace("e |  |", "e | X |")),
        ("a\t\tXc\nd\te\t\nend", table.replace("| c |", "| Xc |")),
        // The bars between cells are not the reader's to delete.
        ("a\tc\nd\te\t\nend", table.to_owned()),
        ("a\t\tcd\te\t\nend", table.to_owned()),
        ("a\t\tc\nd\te\tend", table.to_owned()),
        // The whole of it is.
        ("end", "end".to_owned()),
        ("\nend", "end".to_owned()),
        ("", String::new()),
    ] {
        field.reset(cx, table);
        field.set_value(cx, asked);
        assert_eq!(
            field.markdown(cx).trim_start(),
            source.trim_start(),
            "{asked:?}"
        );
    }
}

#[gpui::test]
fn replacing_what_a_line_draws_keeps_the_lines_own_marker(cx: &mut TestAppContext) {
    for (source, asked, expected) in [
        ("- ![alt](a.png)\n\nend", "• new\nend", "- new\n\nend"),
        ("- - ![alt](a.png)\n\nend", "• • new\nend", "- - new\n\nend"),
        ("> ![alt](a.png)\n\nend", "new\nend", "> new\n\nend"),
        ("> $$x$$\n\nend", "new\nend", "> new\n\nend"),
    ] {
        let field = Field::open(cx, source, source.len());
        field.set_value(cx, asked);
        assert_eq!(field.markdown(cx), expected);
    }
}

#[gpui::test]
fn a_value_with_other_line_endings_is_compared_as_it_is_written(cx: &mut TestAppContext) {
    let source = "foo\n\n**bar**\n\n**baz**";
    let field = Field::open(cx, source, 0);
    field.set_value(cx, "foo\r\nbar\r\nbaz");
    assert_eq!(field.markdown(cx), source);
    field.set_value(cx, "foo!\r\nbar\r\nbaz");
    assert_eq!(field.markdown(cx), source.replace("foo", "foo!"));
}

#[gpui::test]
fn a_line_put_in_the_value_is_a_line_of_its_own(cx: &mut TestAppContext) {
    let field = Field::open(cx, "a **b**\n\nc", 0);
    field.set_value(cx, "a b\nmore\nlines\nc");
    assert_eq!(field.markdown(cx), "a **b**\n\nmore\n\nlines\n\nc");
    assert_eq!(field.value(cx), "a b\nmore\nlines\nc");
}

#[gpui::test]
fn an_embed_in_a_field_reads_as_it_is_drawn(cx: &mut TestAppContext) {
    let mut state = EditorState::with_markdown("{{ embed 1 }}\n\nend");
    state.selection = Selection::Cursor(15);
    let embed = "> [!NOTE]\n> careful\n\n$$\nx^2\n$$\n\n![a cat](c.png)";
    state.embeds = EmbedMap::new([(1, embed.to_owned())]);
    let (window, editor) = open(cx, state, |harness| {
        harness.titles.note = "Remarque".into();
    });
    let field = Field { window, editor };
    assert_eq!(field.value(cx), "Remarque careful x^2 a cat\nend");
}

#[gpui::test]
fn prose_beside_display_math_is_read(cx: &mut TestAppContext) {
    for (source, expected) in [
        ("$$x^2$$\nwhere it holds", "x^2 where it holds"),
        ("Consider:\n$$x^2$$", "Consider: x^2"),
        ("- $$x^2$$\n  second line", "• x^2 second line"),
        ("- $$x^2$$\n\n  second line", "• x^2 second line"),
        ("- $$x^2$$\n- ![cat](a.png)", "• x^2 • cat"),
    ] {
        let tree = read(cx, source);
        let said: Vec<_> = tree.probed("note").walk()[1..]
            .iter()
            .flat_map(|node| [node.label.clone(), node.value.clone()])
            .flatten()
            .flat_map(|said| {
                said.split_whitespace()
                    .map(str::to_owned)
                    .collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(
            said.join(" "),
            expected,
            "{source:?}:\n{:#?}",
            outline(tree.probed("note"))
        );
    }
}

/// Every construct that hides, replaces or draws over its source, with the
/// caret at each place in it: the runs are always the whole value, and the
/// text unchanged is no edit.
#[gpui::test]
fn the_field_holds_together_wherever_the_caret_is(cx: &mut TestAppContext) {
    let markdown = "# H **b** `c`\n\n\\*esc\\* &amp; -- \"q\" e\u{301} 👩‍👩‍👧 强调**加粗**\n\n\
                    > [!TIP]\n> \n> quoted\n>\n> - [x] done\n\n1. one $x^2$\n   - two ![alt](a.png)\n\n\
                    | a | *b* |\n| --- | --- |\n| c |  |\n\n```sh\nls\n\nls\n```\n\n$$\nx\n$$\n\n---\n\n\
                    {{ embed 3 }}\n\n[l](u)\n\nend";
    let mut state = EditorState::with_markdown(markdown);
    state.embeds = EmbedMap::new([(3, "an *embedded*\n\nnote".to_owned())]);
    let (window, editor) = open(cx, state, |_| {});
    let field = Field { window, editor };
    for caret in (0..=markdown.len()).filter(|&at| markdown.is_char_boundary(at)) {
        field.editor.update(cx, |editor, cx| {
            editor.begin_selection_for_test(caret, 1, false, cx)
        });
        let tree = field.tree(cx);
        let note = tree.probed("note");
        let value = note.value.clone().unwrap();
        let runs: String = note
            .children
            .iter()
            .filter(|node| node.is(Role::TextRun))
            .filter_map(|node| node.value.as_deref())
            .collect();
        assert_eq!(runs, value, "caret at {caret}");
        field.set_value(cx, &value);
        assert_eq!(field.markdown(cx), markdown, "caret at {caret}");
        if caret == 0 {
            assert!(value.contains("a\tb\nc\t\n"), "{value:?}");
            assert!(value.contains("TIP\nquoted\n"), "{value:?}");
            assert!(
                value.contains("one x^2\n• two ![alt](a.png)\n"),
                "{value:?}"
            );
            assert!(value.contains("an embedded note"), "{value:?}");
        }
    }
    // A letter dictated anywhere in it lands where it was asked for, or is
    // refused. In a marker or a formula it may read back differently.
    field
        .editor
        .update(cx, |editor, cx| editor.set_value(markdown, cx));
    let value = field.value(cx);
    let mut landed = 0;
    let places: Vec<usize> = value.char_indices().map(|(at, _)| at).collect();
    for &at in &places {
        let mut asked = value.clone();
        asked.insert(at, 'z');
        field.set_value(cx, &asked);
        landed += usize::from(field.markdown(cx).matches('z').count() == 1);
        field
            .editor
            .update(cx, |editor, cx| editor.set_value(markdown, cx));
    }
    assert!(
        landed * 10 > places.len() * 7,
        "{landed} of {}",
        places.len()
    );
}

/// What the editor hides or draws, in the forms its own rules leave alone, each
/// with what a caret elsewhere cannot see.
const CORPUS: &[&str] = &[
    "plain words, then a **bold** one and *it*.\n\nend",
    "**all of it**\n\n***both*** ~~gone~~ `co*de` [a **link**](https://a.example)\n\nend",
    "# A *head*\n\n## Another\n\nafter it\n\nend",
    "\\*escaped\\* &amp; &copy; -- \"quoted\" \\\\ it's...\n\nend",
    "- one\n- two\n  1. **deep**\n     - deeper\n- [x] done\n\nend",
    "> said\n> \n> > again *so*\n> \n> - in a list\n\nend",
    "> [!TIP]\n> \n> mind\n\nend",
    "| a | *b* |  |\n| --- | :-: | --- |\n|  | \u{5f37}\u{8abf} | `x` |\n| \u{1f642} |  |  |\n\nend",
    "before\n\n| a |\n| --- |\n|  |\n\nend",
    "| a cell of many words that goes on that goes on that goes on that goes on that goes on that goes on that goes on that goes on and *on* | b |\n| --: | --- |\n| c | d |\n\nend",
    "so $x^2$ holds, ![a cat](c.png) too\n\n![alone](d.png)\n\nend",
    "- ![in a list](d.png)\n\n> $$a+b$$\n\n- - $$c$$\n\nend",
    "$$\nx^2\n+y\n$$\n\n{{ embed 3 }}\n\nend",
    "```rust\nlet x = 1;\n\n\tx\n```\n\n---\n\nend",
    "\u{5f3a}\u{8c03}**\u{52a0}\u{7c97}**\u{4e0e}*\u{659c}\u{4f53}*\u{3002}\n\nend",
    "e\u{301}a\u{308} \u{1f469}\u{200d}\u{1f469}\u{200d}\u{1f467} \u{1f1eb}\u{1f1f7} **\u{1f642}** \u{915}\u{94d}\u{937}\n\nend",
    "a word[^1] here\n\n[^1]: the note\n\nend",
    "hard  \nbreak <!-- kept --> and <https://a.example>\n\nend",
];

impl Field {
    /// Take the markdown back to `source`, the caret at its end.
    fn reset(&self, cx: &mut TestAppContext, source: &str) {
        self.editor.update(cx, |editor, cx| {
            editor.set_value(source, cx);
            editor.begin_selection_for_test(source.len(), 1, false, cx);
        });
    }
}

fn open_with_embed(cx: &mut TestAppContext, source: &str) -> Field {
    let mut state = EditorState::with_markdown(source);
    state.selection = Selection::Cursor(source.len());
    state.embeds = EmbedMap::new([(3, "an *embedded*\n\nnote".to_owned())]);
    let (window, editor) = open(cx, state, |_| {});
    Field { window, editor }
}

/// The field's own checks run on each of these as it is built: every character
/// is in source order and on whole characters, and a caret given by place
/// comes back at that place.
#[gpui::test]
fn a_fields_own_value_is_no_edit(cx: &mut TestAppContext) {
    for source in CORPUS {
        for source in [source.to_string(), source.replace('\n', "\r\n")] {
            let field = open_with_embed(cx, &source);
            for caret in (0..=source.len()).filter(|&at| source.is_char_boundary(at)) {
                field.editor.update(cx, |editor, cx| {
                    editor.begin_selection_for_test(caret, 1, false, cx)
                });
                // The editor's own rules may have reworked it as the caret moved.
                let source = field.markdown(cx);
                let value = field.value(cx);
                assert!(!value.contains('\r'), "{value:?}");
                field.set_value(cx, &value);
                field.set_value(cx, &value.replace('\n', "\r\n"));
                assert_eq!(field.markdown(cx), source, "caret at {caret}");
            }
        }
    }
}

/// Replacing one character replaces it in the source and touches nothing
/// else, or is refused.
#[gpui::test]
fn replacing_a_character_changes_only_its_source(cx: &mut TestAppContext) {
    for source in CORPUS {
        let field = open_with_embed(cx, source);
        let value = field.value(cx);
        let mut landed = 0;
        for (at, old) in value.char_indices().filter(|(_, c)| !c.is_whitespace()) {
            let mut asked = value.clone();
            asked.replace_range(at..at + old.len_utf8(), "z");
            field.reset(cx, source);
            field.set_value(cx, &asked);
            let now = field.markdown(cx);
            if now == *source {
                continue;
            }
            landed += 1;
            let same = (source.chars().zip(now.chars())).take_while(|(a, b)| a == b);
            let same: usize = same.map(|(c, _)| c.len_utf8()).sum();
            let rest = &now[same..];
            let rest = rest.strip_prefix('z').unwrap_or_else(|| {
                panic!("{old:?} at {at} of {value:?}: {source:?} became {now:?}")
            });
            let gone = source[same..].strip_suffix(rest);
            assert!(
                gone.is_some_and(|gone| gone.chars().count() <= 8 && !gone.contains(['\n', '|'])),
                "{old:?} at {at} of {value:?}: {source:?} became {now:?}"
            );
        }
        assert!(landed > 2, "{landed} of {value:?}");
    }
}

/// What is read, but for the space and the markers that lay it out: a marker
/// cannot stand within a line.
fn words(value: &str) -> String {
    let laid_out = value
        .replace("[x]", "")
        .replace("1.", "")
        .replace("[^1]:", "¹");
    let straight = laid_out.replace(['\u{201c}', '\u{201d}'], "\"");
    straight.replace(|c: char| c.is_whitespace() || "•☑☐-".contains(c), "")
}

/// Deleting a stretch, or writing over it, reads back as asked or is refused.
#[gpui::test]
fn deleting_a_stretch_leaves_no_loose_delimiters(cx: &mut TestAppContext) {
    let mut wrong = Vec::new();
    let (mut asks, mut landed) = (0, 0);
    for source in CORPUS {
        let field = open_with_embed(cx, source);
        let value = field.value(cx);
        let places: Vec<usize> = (value.char_indices().map(|(at, _)| at))
            .chain([value.len()])
            .collect();
        for (i, &from) in places.iter().enumerate() {
            for &to in places[i + 1..].iter().take(3) {
                for with in ["", "zz"] {
                    let mut asked = value.clone();
                    asked.replace_range(from..to, with);
                    field.reset(cx, source);
                    field.set_value(cx, &asked);
                    let now = field.markdown(cx);
                    asks += 1;
                    if now == *source {
                        continue;
                    }
                    landed += 1;
                    // Read with the caret where it was, showing no delimiters.
                    field.reset(cx, &now);
                    let read = field.value(cx);
                    // An image given as its source may become a link.
                    let image = asked.contains("](") || read.contains("](");
                    if !image && words(&read) != words(&asked) {
                        wrong.push(format!(
                            "{source:?} -> {now:?}\n  asked {asked:?}\n  reads {read:?}"
                        ));
                    }
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}:\n{}", wrong.len(), wrong.join("\n"));
    assert!(landed * 2 > asks, "{landed} of {asks}");
}
