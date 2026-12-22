//! **No user-visible English is written into the apps' source.** Every string a
//! reader sees or hears comes from the locales through `i18n::msg`, so a literal
//! that reaches the screen, the accessibility tree or the operating system is a
//! string four of the five locales cannot translate.
//!
//! This parses the source of the desktop app, what it shares with the mobile
//! app, and the mobile interface, and looks at string literals in two ways:
//!
//! - **In a sink** — an argument of something that shows or speaks text
//!   ([`SINK_METHODS`], [`SINK_CALLS`], a probe's label or value) — any literal
//!   with a word in it is a finding.
//! - **Anywhere else**, a literal is a finding when it *reads* as text: several
//!   words, or one capitalized one. That is what catches a label chosen in a
//!   `let` or returned by a helper. What cannot reach a reader is not looked at:
//!   log and panic messages, the detail an `AppError` carries (a surface words
//!   an error by its kind), element ids, probe names, key contexts, patterns
//!   and comparisons, attributes, and test code.
//!
//! A literal that is right as it stands (a product name, a font family, text a
//! model reads) says so in a comment on its line, or directly above it or above
//! the item it is in:
//!
//! ```ignore
//! // not localized: a font family name
//! .font_family_for("Newsreader")
//! ```
//!
//! [`PENDING`] lists the files that still have findings. Converting one means
//! deleting its line: a listed file with nothing left to find fails too.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use proc_macro2::{TokenStream, TokenTree};
use syn::parse::Parser as _;
use syn::punctuated::Punctuated;
use syn::spanned::Spanned as _;
use syn::visit::{self, Visit};

/// The files not converted yet, relative to `crates/`, one per line, sorted.
const PENDING: &[&str] = &[
    "eidola-gui-common/src/actions.rs",
    "eidola-gui-common/src/participants.rs",
    "eidola-gui-common/src/space.rs",
    "eidola-gui-common/src/space_view/composer.rs",
    "eidola-gui-common/src/space_view/context_menu.rs",
    "eidola-gui-common/src/space_view/inspector.rs",
    "eidola-gui-common/src/space_view/inspector_participants.rs",
    "eidola-gui-common/src/space_view/minimap.rs",
    "eidola-gui-common/src/space_view/mod.rs",
    "eidola-gui-common/src/space_view/post.rs",
    "eidola-gui-common/src/space_view/references.rs",
    "eidola-gui-common/src/space_view/traces.rs",
    "eidola-gui-common/src/stores/spaces.rs",
    "eidola-gui/src/account.rs",
    "eidola-gui/src/agents_settings.rs",
    "eidola-gui/src/chrome.rs",
    "eidola-gui/src/general.rs",
    "eidola-gui/src/lib.rs",
    "eidola-gui/src/library.rs",
    "eidola-gui/src/proxy_settings.rs",
    "eidola-gui/src/record.rs",
    "eidola-gui/src/settings.rs",
    "eidola-gui/src/status_item/macos.rs",
    "eidola-gui/src/status_item/mod.rs",
    "eidola-gui/src/templates_settings.rs",
    "eidola-gui/src/updates.rs",
    "eidola-gui/src/updates/details.rs",
    "eidola-gui/src/wallet.rs",
];

/// What is scanned, relative to `crates/`.
const TREES: &[&str] = &[
    "eidola-gui/src",
    "eidola-gui-common/src",
    "eidola-mobile/src/ui",
];

/// The comment that exempts a literal or an item. The reason is required.
const MARKER: &str = "not localized:";

/// Methods whose arguments a reader sees or hears.
const SINK_METHODS: &[&str] = &[
    "accessibility_label",
    "aria_description",
    "aria_label",
    "aria_value",
    "child",
    "description",
    "label",
    "placeholder",
    "set_placeholder",
    "set_window_title",
    "title",
    "tooltip",
];

/// Probe methods: the name is a selector, everything after it is shown to
/// assistive technology.
const PROBE_METHODS: &[&str] = &["probe", "probe_bounds", "probe_delegating", "probe_value"];

/// Functions whose arguments a reader sees, by their last two path segments.
const SINK_CALLS: &[&str] = &[
    "MenuItem::action",
    "MenuItem::submenu",
    "SharedString::from",
    "SharedString::new",
    "SharedString::new_static",
    "Tooltip::new",
];

/// Methods that hand their arguments on as the value of the whole expression,
/// so a literal in one is still headed wherever the expression is.
const PASS_THROUGH_METHODS: &[&str] = &[
    "map",
    "map_or",
    "map_or_else",
    "then",
    "then_some",
    "unwrap_or",
    "unwrap_or_else",
];

/// Methods whose arguments are names, needles or programmer's messages, never
/// text a reader meets.
const SILENT_METHODS: &[&str] = &[
    "contains",
    "ends_with",
    "expect",
    "expect_err",
    "field",
    "find",
    "font_family",
    "group",
    "group_hover",
    "id",
    "key_context",
    "replace",
    "split",
    "split_once",
    "starts_with",
    "strip_prefix",
    "strip_suffix",
    "trim_end_matches",
    "trim_start_matches",
];

/// Functions whose arguments are the same, by their last two path segments.
const SILENT_CALLS: &[&str] = &["Command::new", "ElementId::from", "KeyBinding::new"];

/// Names that are the same in every language, where one is the whole literal.
const PROPER_NAMES: &[&str] = &["Eidola", "Tor"];

/// Macros whose message goes to a log or a programmer.
const SILENT_MACROS: &[&str] = &[
    "assert",
    "assert_eq",
    "assert_ne",
    "concat",
    "debug",
    "debug_assert",
    "debug_assert_eq",
    "debug_assert_ne",
    "env",
    "eprint",
    "eprintln",
    "error",
    "include",
    "include_bytes",
    "include_str",
    "info",
    "matches",
    "msg_send",
    "option_env",
    "panic",
    "print",
    "println",
    "selector",
    "todo",
    "trace",
    "unimplemented",
    "unreachable",
    "warn",
    "class",
];

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Finding {
    line: usize,
    text: String,
    sink: Option<String>,
}

/// What one file scan saw.
#[derive(Default)]
struct Scan {
    findings: Vec<Finding>,
    /// Sinks visited, whatever was in them. Converting a string leaves its sink
    /// where it is, so this does not shrink as the work gets done.
    sinks: usize,
    /// Marker problems: one without a reason, one that exempts nothing.
    marker_errors: Vec<String>,
}

struct Scanner<'a> {
    lines: Vec<&'a str>,
    /// The sink the expression being visited is headed for.
    sink: Option<String>,
    /// Set inside what cannot reach a reader.
    silent: bool,
    used_markers: RefCell<BTreeSet<usize>>,
    scan: Scan,
}

fn scan_source(source: &str) -> Result<Scan, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let mut scanner = Scanner {
        lines: source.lines().collect(),
        sink: None,
        silent: false,
        used_markers: RefCell::default(),
        scan: Scan::default(),
    };
    scanner.visit_file(&file);
    let Scanner {
        lines,
        used_markers,
        mut scan,
        ..
    } = scanner;
    let used = used_markers.into_inner();
    for (i, line) in lines.iter().enumerate() {
        let Some(reason) = marker_reason(line) else {
            continue;
        };
        if reason.is_empty() {
            scan.marker_errors
                .push(format!("{}: `{MARKER}` needs a reason after it", i + 1));
        } else if !used.contains(&i) {
            scan.marker_errors.push(format!(
                "{}: `{MARKER}` exempts nothing here — remove it, or move it onto or \
                 directly above the literal",
                i + 1
            ));
        }
    }
    scan.findings.sort();
    scan.findings.dedup();
    Ok(scan)
}

/// The reason in a line's marker comment, if it has one.
fn marker_reason(line: &str) -> Option<&str> {
    let (_, comment) = line.split_once("//")?;
    let (_, reason) = comment.split_once(MARKER)?;
    Some(reason.trim())
}

/// The literal's text without its `{…}` placeholders.
fn words(text: &str) -> String {
    let mut out = String::new();
    let mut depth = 0usize;
    for c in text.chars() {
        match c {
            '{' => depth += 1,
            '}' => depth = depth.saturating_sub(1),
            _ if depth == 0 => out.push(c),
            _ => {}
        }
    }
    out
}

/// Has a word at all: two letters in a row.
fn has_word(text: &str) -> bool {
    let chars: Vec<char> = text.chars().collect();
    chars
        .windows(2)
        .any(|w| w[0].is_alphabetic() && w[1].is_alphabetic())
}

/// A name rather than words: `wallet/row`, `space-post-3`, `ai.eidola.app`,
/// `https://…`.
fn is_token(text: &str) -> bool {
    !text.contains(char::is_whitespace)
        && text.contains(['-', '/', '_', ':', '.', '#'])
        && !text.ends_with(['.', ':'])
}

/// Reads as text on its own: several words, one capitalized word, or one that
/// trails off ("loading…").
fn reads_as_text(text: &str) -> bool {
    let text = text.trim();
    if is_token(text) {
        return false;
    }
    let mut spoken = text
        .split_whitespace()
        .filter(|w| w.chars().filter(|c| c.is_alphabetic()).count() >= 2);
    let (Some(first), second) = (spoken.next(), spoken.next()) else {
        return false;
    };
    second.is_some()
        || text.ends_with('…')
        || (first.starts_with(char::is_uppercase) && first.contains(char::is_lowercase))
}

fn last_segments(path: &syn::Path) -> String {
    let names: Vec<String> = path.segments.iter().map(|s| s.ident.to_string()).collect();
    names[names.len().saturating_sub(2)..].join("::")
}

fn is_test_only(attrs: &[syn::Attribute]) -> bool {
    attrs.iter().any(|attr| {
        let syn::Meta::List(list) = &attr.meta else {
            return attr
                .path()
                .segments
                .last()
                .is_some_and(|s| s.ident == "test");
        };
        let condition: String = list
            .tokens
            .to_string()
            .chars()
            .filter(|c| !c.is_whitespace())
            .collect();
        list.path.is_ident("cfg")
            && !condition.contains("not(test)")
            && condition
                .split(|c: char| !c.is_alphanumeric() && c != '_')
                .any(|word| word == "test")
    })
}

impl Scanner<'_> {
    /// Whether the comment lines directly above `line` (0-based), or `line`
    /// itself, carry a marker. Attributes may stand between.
    fn exempt(&self, line: usize) -> bool {
        let above = (0..line).rev().take_while(|i| {
            let text = self.lines[*i].trim_start();
            text.starts_with("//") || text.starts_with("#[")
        });
        let found = std::iter::once(line)
            .chain(above)
            .find(|i| marker_reason(self.lines[*i]).is_some_and(|r| !r.is_empty()));
        if let Some(found) = found {
            self.used_markers.borrow_mut().insert(found);
        }
        found.is_some()
    }

    fn literal(&mut self, value: &str, span: proc_macro2::Span) {
        if self.silent {
            return;
        }
        let text = words(value);
        if PROPER_NAMES.contains(&text.trim()) {
            return;
        }
        let found = match &self.sink {
            Some(_) => has_word(&text) && !is_token(&text),
            None => reads_as_text(&text),
        };
        if !found {
            return;
        }
        let (start, end) = (span.start().line - 1, span.end().line - 1);
        if self.exempt(start) || (end != start && self.exempt(end)) {
            return;
        }
        self.scan.findings.push(Finding {
            line: start + 1,
            text: value.chars().take(80).collect(),
            sink: self.sink.clone(),
        });
    }

    /// Visit with the literals headed for `sink`.
    fn toward(&mut self, sink: Option<String>, visit: impl FnOnce(&mut Self)) {
        let outer = std::mem::replace(&mut self.sink, sink);
        visit(self);
        self.sink = outer;
    }

    fn silently(&mut self, visit: impl FnOnce(&mut Self)) {
        let outer = std::mem::replace(&mut self.silent, true);
        visit(self);
        self.silent = outer;
    }

    /// Whether to skip an item: test code, or exempt as a whole.
    fn skips(&self, attrs: &[syn::Attribute], first: proc_macro2::Span) -> bool {
        is_test_only(attrs) || self.exempt(first.start().line - 1)
    }

    /// A macro's arguments, as the comma-separated expressions they usually are.
    /// One that is not (its own syntax) has its literals read bare.
    fn macro_arguments(&mut self, tokens: &TokenStream) {
        let parser = Punctuated::<syn::Expr, syn::Token![,]>::parse_terminated;
        if let Ok(arguments) = parser.parse2(tokens.clone()) {
            for argument in &arguments {
                self.visit_expr(argument);
            }
            return;
        }
        let mut after_pound = false;
        for token in tokens.clone() {
            // An attribute, which is what a doc comment is by now.
            let attribute = std::mem::replace(
                &mut after_pound,
                matches!(&token, TokenTree::Punct(p) if p.as_char() == '#'),
            );
            match token {
                TokenTree::Group(_) if attribute => {}
                TokenTree::Group(group) => self.macro_arguments(&group.stream()),
                TokenTree::Literal(literal) => {
                    if let syn::Lit::Str(s) = syn::Lit::new(literal) {
                        self.literal(&s.value(), s.span());
                    }
                }
                _ => {}
            }
        }
    }
}

impl<'ast> Visit<'ast> for Scanner<'_> {
    fn visit_attribute(&mut self, _: &'ast syn::Attribute) {}

    fn visit_pat(&mut self, _: &'ast syn::Pat) {}

    fn visit_item(&mut self, item: &'ast syn::Item) {
        let (attrs, first): (&[syn::Attribute], _) = match item {
            syn::Item::Const(i) => (&i.attrs, i.const_token.span),
            syn::Item::Fn(i) => (&i.attrs, i.sig.span()),
            syn::Item::Impl(i) => (&i.attrs, i.impl_token.span),
            syn::Item::Macro(i) => (&i.attrs, i.mac.span()),
            syn::Item::Mod(i) => (&i.attrs, i.mod_token.span),
            syn::Item::Static(i) => (&i.attrs, i.static_token.span),
            syn::Item::Trait(i) => (&i.attrs, i.trait_token.span),
            _ => return,
        };
        if !self.skips(attrs, first) {
            visit::visit_item(self, item);
        }
    }

    fn visit_impl_item(&mut self, item: &'ast syn::ImplItem) {
        let (attrs, first): (&[syn::Attribute], _) = match item {
            syn::ImplItem::Const(i) => (&i.attrs, i.const_token.span),
            // A test's seam into a view.
            syn::ImplItem::Fn(i) if i.sig.ident.to_string().ends_with("_for_test") => return,
            syn::ImplItem::Fn(i) => (&i.attrs, i.sig.span()),
            _ => return,
        };
        if !self.skips(attrs, first) {
            visit::visit_impl_item(self, item);
        }
    }

    fn visit_lit_str(&mut self, literal: &'ast syn::LitStr) {
        self.literal(&literal.value(), literal.span());
    }

    fn visit_macro(&mut self, mac: &'ast syn::Macro) {
        let name = mac
            .path
            .segments
            .last()
            .map(|s| s.ident.to_string())
            .unwrap_or_default();
        if !SILENT_MACROS.contains(&name.as_str()) {
            self.macro_arguments(&mac.tokens);
        }
    }

    fn visit_expr_method_call(&mut self, call: &'ast syn::ExprMethodCall) {
        self.visit_expr(&call.receiver);
        let method = call.method.to_string();
        let name = method.as_str();
        if PROBE_METHODS.contains(&name) {
            self.scan.sinks += 1;
            let mut arguments = call.args.iter();
            if let Some(probe_name) = arguments.next() {
                self.silently(|s| s.visit_expr(probe_name));
            }
            for argument in arguments {
                self.toward(Some(method.clone()), |s| s.visit_expr(argument));
            }
            return;
        }
        let sink = if SINK_METHODS.contains(&name) {
            self.scan.sinks += 1;
            Some(method.clone())
        } else if PASS_THROUGH_METHODS.contains(&name) {
            self.sink.clone()
        } else {
            None
        };
        for argument in &call.args {
            if SILENT_METHODS.contains(&name) {
                self.silently(|s| s.visit_expr(argument));
            } else {
                self.toward(sink.clone(), |s| s.visit_expr(argument));
            }
        }
    }

    fn visit_expr_call(&mut self, call: &'ast syn::ExprCall) {
        let name = match &*call.func {
            syn::Expr::Path(path) => last_segments(&path.path),
            other => {
                self.toward(None, |s| s.visit_expr(other));
                String::new()
            }
        };
        let sink = if SINK_CALLS.contains(&name.as_str()) {
            self.scan.sinks += 1;
            Some(name.clone())
        } else if matches!(
            name.as_str(),
            "Some" | "Ok" | "Cow::Borrowed" | "String::from"
        ) {
            self.sink.clone()
        } else {
            None
        };
        for argument in &call.args {
            if SILENT_CALLS.contains(&name.as_str()) {
                self.silently(|s| s.visit_expr(argument));
            } else {
                self.toward(sink.clone(), |s| s.visit_expr(argument));
            }
        }
    }

    fn visit_expr_struct(&mut self, value: &'ast syn::ExprStruct) {
        if last_segments(&value.path).starts_with("AppError::") {
            self.silently(|s| visit::visit_expr_struct(s, value));
        } else {
            visit::visit_expr_struct(self, value);
        }
    }

    fn visit_expr_binary(&mut self, binary: &'ast syn::ExprBinary) {
        use syn::BinOp::{Eq, Ge, Gt, Le, Lt, Ne};
        if matches!(binary.op, Eq(_) | Ge(_) | Gt(_) | Le(_) | Lt(_) | Ne(_)) {
            self.silently(|s| visit::visit_expr_binary(s, binary));
        } else {
            visit::visit_expr_binary(self, binary);
        }
    }

    fn visit_expr_if(&mut self, branch: &'ast syn::ExprIf) {
        self.toward(None, |s| s.visit_expr(&branch.cond));
        self.visit_block(&branch.then_branch);
        if let Some((_, other)) = &branch.else_branch {
            self.visit_expr(other);
        }
    }

    fn visit_expr_match(&mut self, choice: &'ast syn::ExprMatch) {
        self.toward(None, |s| s.visit_expr(&choice.expr));
        for arm in &choice.arms {
            if let Some((_, guard)) = &arm.guard {
                self.toward(None, |s| s.visit_expr(guard));
            }
            self.visit_expr(&arm.body);
        }
    }

    fn visit_expr_index(&mut self, index: &'ast syn::ExprIndex) {
        self.visit_expr(&index.expr);
        self.silently(|s| s.visit_expr(&index.index));
    }

    fn visit_local(&mut self, local: &'ast syn::Local) {
        self.toward(None, |s| visit::visit_local(s, local));
    }
}

fn crates_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
}

/// Every source file under [`TREES`], as `(path relative to crates/, text)`.
fn sources() -> BTreeMap<String, String> {
    let crates = crates_dir();
    let mut out = BTreeMap::new();
    let mut stack: Vec<PathBuf> = TREES.iter().map(|tree| crates.join(tree)).collect();
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())) {
            let path = entry.unwrap().path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|e| e == "rs") {
                let name = path.strip_prefix(&crates).unwrap();
                let name = name.to_str().unwrap().replace('\\', "/");
                out.insert(name, std::fs::read_to_string(&path).unwrap());
            }
        }
    }
    out
}

#[test]
fn no_user_visible_english_is_hard_coded() {
    let sources = sources();
    let mut sinks = 0;
    let mut offenders = Vec::new();
    let mut marker_errors = Vec::new();
    let mut converted = Vec::new();
    for (name, text) in &sources {
        let scan = scan_source(text).unwrap_or_else(|e| panic!("{name} does not parse: {e}"));
        sinks += scan.sinks;
        marker_errors.extend(scan.marker_errors.iter().map(|e| format!("{name}:{e}")));
        let pending = PENDING.contains(&name.as_str());
        if pending && scan.findings.is_empty() {
            converted.push(name.clone());
        }
        if !pending {
            offenders.extend(scan.findings.iter().map(|f| {
                let into = f
                    .sink
                    .as_deref()
                    .map(|s| format!(" → {s}"))
                    .unwrap_or_default();
                format!("{name}:{}: {:?}{into}", f.line, f.text)
            }));
        }
    }

    // A scan that looks at nothing passes everything.
    assert!(
        sources.len() >= 100 && sinks >= 2000,
        "the scan saw only {} files and {sinks} places text is shown — it has stopped \
         measuring anything",
        sources.len()
    );
    assert!(
        offenders.is_empty(),
        "English written into the source, which no locale can translate:\n  {}\n\n\
         Give it a message in crates/<app>/locales/*/ and call `i18n::msg::…(cx)`. If it is \
         not text a reader should see in their own language, say why on its line or directly \
         above it: `// {MARKER} <reason>`.",
        offenders.join("\n  ")
    );
    assert!(marker_errors.is_empty(), "{}", marker_errors.join("\n"));
    assert!(
        converted.is_empty(),
        "nothing is hard-coded in these any more — delete their lines from `PENDING`: {converted:#?}"
    );
}

#[test]
fn the_pending_list_is_sorted_and_names_real_files() {
    assert!(
        PENDING.is_sorted_by(|a, b| a < b),
        "`PENDING` is one path per line, sorted, without repeats"
    );
    let sources = sources();
    for name in PENDING {
        assert!(sources.contains_key(*name), "`{name}` does not exist");
    }
}

/// The literals a snippet of function body is caught for.
fn found(body: &str) -> Vec<String> {
    let scan = scan_source(&format!("fn f() {{\n{body}\n}}\n")).expect("the snippet parses");
    assert_eq!(scan.marker_errors, Vec::<String>::new());
    scan.findings.into_iter().map(|f| f.text).collect()
}

#[test]
fn text_reaching_a_reader_is_found() {
    for (body, expected) in [
        (r#"div().child("expired");"#, "expired"),
        (
            r#"div().child(if busy { "checking" } else { name });"#,
            "checking",
        ),
        (r#"div().child(name.unwrap_or("untitled"));"#, "untitled"),
        (
            r#"SharedString::from(format!("{n} credits"));"#,
            "{n} credits",
        ),
        (r#"el.probe("a/b", Role::Button, "close");"#, "close"),
        (
            r#"el.probe_value("a", Role::Label, label, "held");"#,
            "held",
        ),
        (
            r#"Button::new("x").tooltip("retry").id("Not This");"#,
            "retry",
        ),
        (r#"MenuItem::action("quit", Quit);"#, "quit"),
        (
            r#"Menu { name: "Window".into(), items: vec![] };"#,
            "Window",
        ),
        (
            r#"let label = if busy { "Checking…" } else { label };"#,
            "Checking…",
        ),
        (
            r#"return "could not be read".to_string();"#,
            "could not be read",
        ),
        (
            r#"let s = match n { 1 => "Not yet", _ => other };"#,
            "Not yet",
        ),
        (r#"let v = vec![("day", "Every day")];"#, "Every day"),
    ] {
        assert_eq!(found(body), [expected], "{body}");
    }
}

#[test]
fn what_no_reader_meets_is_not() {
    for body in [
        r#"div().id("A Name").child(msg::title(cx));"#,
        r#"el.probe(format!("Row {n}"), Role::Button, msg::close(cx));"#,
        r#"log::error!("failed to open the window: {e}");"#,
        r#"thing.expect("the window is open"); panic!("no such row");"#,
        r#"if kind == "Some Kind" { go() }"#,
        r#"Err(AppError::Internal { message: "the task was cancelled".into() });"#,
        r#"thread_local! { #[doc = "Not a sentence."] static A: u8 = 1; }"#,
        r#"div().child("Eidola").child(format!("Eidola {version}"));"#,
        r#"match kind { "Some Kind" => 1, _ => 2 };"#,
        r#"div().child(format!("{a} · {b}"));"#,
        r#"let id = SharedString::from("wallet/row"); let key = "space";"#,
        "div()\n// not localized: a proper name\n.child(\"Rekor\");",
        r#"let name = "Rekor"; // not localized: a proper name"#,
    ] {
        assert_eq!(found(body), Vec::<String>::new(), "{body}");
    }
    let tests = "#[cfg(test)]\nmod tests { fn f() { div().child(\"Hello there\"); } }\n\
                 // not localized: read by a model\nconst PROMPT: &str = \"You are kind.\";\n";
    let scan = scan_source(tests).unwrap();
    assert_eq!((scan.findings, scan.marker_errors), (vec![], vec![]));
}

#[test]
fn a_marker_needs_a_reason_and_something_to_exempt() {
    let scan = scan_source("// not localized:\nconst A: &str = \"Two words\";\n").unwrap();
    assert_eq!((scan.findings.len(), scan.marker_errors.len()), (1, 1));
    let scan = scan_source("fn f() {\n    // not localized: stale\n\n    go();\n}\n").unwrap();
    assert_eq!((scan.findings.len(), scan.marker_errors.len()), (0, 1));
}
