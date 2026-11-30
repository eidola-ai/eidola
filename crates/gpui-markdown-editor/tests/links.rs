//! Link clicks — real layout (the highlight click-test pattern): a plain
//! click on a link reports where it goes, a drag across one selects and
//! follows nothing, and an editor without the prop leaves links inert.

use std::cell::RefCell;
use std::rc::Rc;

use gpui::{
    AnyWindowHandle, AppContext, Bounds, Entity, Modifiers, MouseButton, MouseDownEvent,
    MouseMoveEvent, MouseUpEvent, TestAppContext, VisualTestContext, WindowBounds, WindowOptions,
    point, px, size,
};
use gpui_markdown_editor::{EditorState, LinkTarget, MarkdownEditor, MarkdownEditorState};

struct LinkHarness {
    state: Entity<MarkdownEditorState>,
    followed: Option<Rc<RefCell<Vec<LinkTarget>>>>,
}

impl gpui::Render for LinkHarness {
    fn render(
        &mut self,
        _: &mut gpui::Window,
        _: &mut gpui::Context<Self>,
    ) -> impl gpui::IntoElement {
        let editor = MarkdownEditor::new(&self.state).disabled(true);
        match self.followed.clone() {
            Some(followed) => {
                editor.on_link_click(move |target, _, _| followed.borrow_mut().push(target.clone()))
            }
            None => editor,
        }
    }
}

#[allow(clippy::type_complexity)]
fn open(
    cx: &mut TestAppContext,
    markdown: &str,
    handled: bool,
) -> (
    VisualTestContext,
    Entity<MarkdownEditorState>,
    Rc<RefCell<Vec<LinkTarget>>>,
) {
    let followed: Rc<RefCell<Vec<LinkTarget>>> = Rc::default();
    let followed_in = handled.then(|| followed.clone());
    let state = EditorState::with_markdown(markdown);
    let (handle, editor): (AnyWindowHandle, Entity<MarkdownEditorState>) = cx.update(|cx| {
        gpui_component::init(cx);
        let mut inner = None;
        let bounds = Bounds {
            origin: point(px(0.), px(0.)),
            size: size(px(560.), px(600.)),
        };
        let window = cx
            .open_window(
                WindowOptions {
                    window_bounds: Some(WindowBounds::Windowed(bounds)),
                    ..Default::default()
                },
                |window, cx| {
                    let editor = cx.new(|cx| MarkdownEditorState::with_state(state, window, cx));
                    inner = Some(editor.clone());
                    let harness = cx.new(|_| LinkHarness {
                        state: editor.clone(),
                        followed: followed_in,
                    });
                    cx.new(|cx| gpui_component::Root::new(harness, window, cx))
                },
            )
            .expect("open window");
        (window.into(), inner.expect("editor built"))
    });
    let vcx = VisualTestContext::from_window(handle, cx);
    vcx.run_until_parked();
    (vcx, editor, followed)
}

/// Just inside the first glyph of the first laid-out line.
fn first_glyph(
    vcx: &VisualTestContext,
    editor: &Entity<MarkdownEditorState>,
) -> gpui::Point<gpui::Pixels> {
    let (x, y) = editor
        .read_with(vcx, |e, _| {
            e.debug_line_source_geometry()
                .into_iter()
                .next()
                .map(|(_, _, x, y, ..)| (x, y))
        })
        .expect("a laid-out line");
    point(px(x + 2.0), px(y + 4.0))
}

fn click(
    vcx: &mut VisualTestContext,
    at: gpui::Point<gpui::Pixels>,
    to: gpui::Point<gpui::Pixels>,
) {
    vcx.simulate_event(MouseDownEvent {
        button: MouseButton::Left,
        position: at,
        modifiers: Modifiers::default(),
        click_count: 1,
        first_mouse: false,
    });
    if to != at {
        vcx.simulate_event(MouseMoveEvent {
            position: to,
            pressed_button: Some(MouseButton::Left),
            modifiers: Modifiers::default(),
        });
    }
    vcx.simulate_event(MouseUpEvent {
        button: MouseButton::Left,
        position: to,
        modifiers: Modifiers::default(),
        click_count: 1,
    });
    vcx.run_until_parked();
}

#[gpui::test]
fn a_plain_click_on_a_link_reports_its_url(cx: &mut TestAppContext) {
    let (mut vcx, editor, followed) = open(
        cx,
        "[the docs](https://example.com/docs) and more text after it",
        true,
    );
    let at = first_glyph(&vcx, &editor);
    click(&mut vcx, at, at);
    assert_eq!(
        *followed.borrow(),
        vec![LinkTarget::Url("https://example.com/docs".into())]
    );
}

#[gpui::test]
fn a_drag_across_a_link_selects_and_follows_nothing(cx: &mut TestAppContext) {
    let (mut vcx, editor, followed) = open(
        cx,
        "[the docs](https://example.com/docs) and more text after it",
        true,
    );
    let at = first_glyph(&vcx, &editor);
    click(&mut vcx, at, point(at.x + px(160.), at.y));
    assert!(followed.borrow().is_empty(), "a drag never follows a link");
    editor.read_with(&vcx, |e, _| assert!(!e.selection().is_collapsed()));
}

#[gpui::test]
fn without_the_prop_a_link_is_inert(cx: &mut TestAppContext) {
    let (mut vcx, editor, followed) =
        open(cx, "[the docs](https://example.com/docs) and more", false);
    let at = first_glyph(&vcx, &editor);
    click(&mut vcx, at, at);
    assert!(followed.borrow().is_empty());
}

#[gpui::test]
fn a_fragment_link_reports_the_heading_it_names(cx: &mut TestAppContext) {
    let markdown = "[jump](#the-end) to the end\n\nfiller\n\n## The end\n";
    let (mut vcx, editor, followed) = open(cx, markdown, true);
    let at = first_glyph(&vcx, &editor);
    click(&mut vcx, at, at);
    assert_eq!(
        *followed.borrow(),
        vec![LinkTarget::Offset(markdown.find("## The end").unwrap())]
    );
}

#[gpui::test]
fn a_click_beside_a_links_text_follows_nothing(cx: &mut TestAppContext) {
    // The link opens a list item: the bullet's gutter is left of it.
    let (mut vcx, editor, followed) = open(cx, "- [docs](https://example.com)\n", true);
    let (x, y) = editor
        .read_with(&vcx, |e, _| {
            e.debug_line_source_geometry()
                .into_iter()
                .next()
                .map(|(_, _, x, y, ..)| (x, y))
        })
        .expect("a laid-out line");
    click(
        &mut vcx,
        point(px(x - 6.0), px(y + 4.0)),
        point(px(x - 6.0), px(y + 4.0)),
    );
    assert!(followed.borrow().is_empty(), "the gutter is not the link");
    // Past the end of the line is not the link either.
    click(
        &mut vcx,
        point(px(x + 400.0), px(y + 4.0)),
        point(px(x + 400.0), px(y + 4.0)),
    );
    assert!(
        followed.borrow().is_empty(),
        "past the text is not the link"
    );
    // The text is.
    let at = first_glyph(&vcx, &editor);
    click(&mut vcx, at, at);
    assert_eq!(
        *followed.borrow(),
        vec![LinkTarget::Url("https://example.com".into())]
    );
}
