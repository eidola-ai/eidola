//! WYSIWYG markdown editor as a `gpui-component`-style widget.
//!
//! See `AGENTS.md` for the design rationale and target behavior. The
//! pipeline is:
//!
//! ```text
//! EditorState + EditorEvent  →  update()  →  new EditorState
//!                                                  ↓
//!                                              parse()  →  SyntaxTree
//!                                                  ↓
//!                                              render(state, tree) → RenderSpec
//!                                                  ↓
//!                                              BlockElement (gpui Element, one per block)
//! ```

pub mod accessibility;
pub mod analysis;
pub mod cjk;
pub mod editor;
pub mod edits;
pub mod element;
pub mod embed;
pub mod escapes;
pub mod event;
pub mod formatting;
pub mod highlight;
pub mod image;
pub mod link;
pub mod math;
pub mod parser;
pub mod render;
pub mod render_spec;
pub mod state;
pub mod style;
pub mod syntax;
pub mod table;
pub mod update;

pub use accessibility::{Accessibility, AccessibilityWords};
pub use editor::{
    Backspace, ContextMenuHandler, Copy, Cut, Delete, DeleteToLineEnd, DeleteToLineStart,
    DeleteWordBackward, DeleteWordForward, DocumentEnd, DocumentStart, Down, EditorCommand,
    EmbedChromeCounts, End, Enter, Home, Left, MarkdownEditor, MarkdownEditorState, Paste,
    PastePlain, Redo, Right, SelectAll, ShiftDocumentEnd, ShiftDocumentStart, ShiftDown, ShiftEnd,
    ShiftHome, ShiftLeft, ShiftRight, ShiftTab, ShiftUp, ShiftWordLeft, ShiftWordRight, Tab,
    ToggleBold, ToggleItalic, Undo, Up, WordLeft, WordRight, init, secondary_key_binding,
};
pub use element::math_overlay_typesets;
pub use embed::{EmbedMap, embed_marker, parse_embed_text};
pub use event::{EditorEvent, MarkdownEditorEvent};
pub use formatting::InlineFormat;
pub use highlight::{HighlightLayer, HighlightLayers, HighlightSet};
pub use link::LinkTarget;
pub use parser::parse;

/// Whether a [`Substitution`] showing `display` over `source` is smart
/// punctuation (a curled quote, a joined dash run, an ellipsis) rather
/// than a resolved escape or entity. A host projecting what the reader
/// sees for search wants the source there: a reader types ASCII.
pub fn is_typographic_substitution(source: &str, display: &str) -> bool {
    parser::typographic_display(source, display).is_some()
}
pub use render::render;
pub use render_spec::{
    BlockKind, Container, InlineRun, InlineStyle, ListItemKind, RenderBlock, RenderSpec,
    Substitution,
};
pub use state::{EditorState, Selection};
pub use style::{AlertTitles, MarkdownStyle};
pub use syntax::{Alert, AlertKind, NodeKind, SyntaxNode, TableAlignment};
pub use update::update;
