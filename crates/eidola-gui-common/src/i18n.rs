//! Localization — the app's user-facing strings and the locale they render in.
//!
//! **Every string ships inside the binary.** The FTL under `locales/` is turned
//! into string literals by `build.rs` and embedded in the generated module
//! below; nothing is ever read from disk at runtime. That is a security
//! property, not a packaging convenience: Eidola's artifact hash is its trust
//! root, and a translation file loaded at runtime would be an unmeasured input
//! able to rewrite security-critical UI text — "this connection could not be
//! verified" becomes "verified" with a text edit and no signature to break. The
//! cost is that adding a language is a release, which is the right trade.
//!
//! **Call sites use the generated accessors, never raw ids** — `msg::about_title(cx)`,
//! one function per message with one parameter per placeable variable. A
//! mistyped id is a missing function and a changed argument set is a changed
//! signature, so both are compile errors. The build-time rules (malformed FTL in
//! *any* locale, a translation reading a variable English never passes, a
//! translation inventing an id) live in `eidola-i18n`'s `codegen`, shared with
//! the mobile app, as are the runtime rules below ([`eidola_i18n::runtime`]).
//!
//! **A missing translation fails the tests, never the reader.** The generated
//! `MISSING_TRANSLATIONS` has to be empty (`eidola-gui`'s `tests/i18n.rs`), so
//! every message ships in every locale unless its English comment carries
//! `# untranslated: <reason>`. At runtime the fallback is structural: each
//! locale's bundle is built as the English resource *overridden by* that
//! locale's own, so an untranslated message is present as English rather than
//! absent — one bundle, no lookup chain, and no runtime error branch for the
//! promise to depend on. It has to be that way: Fluent resolves a message
//! reference against one bundle only, so a translated message reaching through
//! `{ another-message }` for something its locale never translated would render
//! the reference's error text and never consult a fallback bundle. Merging makes
//! the guarantee true by construction; see [`bundle_for`].
//!
//! **Figures, dates, relative times and lists go through [`fmt`]**, never
//! `format!`: how a number is grouped or a day is written is the locale's.
//!
//! **The active locale is one gpui [`Global`]** (per `STATE.md`), installed by
//! [`install`] and pointed at the user's real preference by [`wire_config`].
//! Without that global — a bare test `App`, a visual-snapshot context, the
//! driver before a `locale` command — every lookup answers from the English
//! source, so wording assertions are locale-independent by construction and no
//! test has to pin anything.
//!
//! **A crate with messages of its own holds them in a [`Catalog`]**: this one
//! ([`msg`]) and the phone app's. Every catalogue formats in the one active
//! locale. What both apps say belongs here; the phone's catalogue is for what
//! only the phone says.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use eidola_app_core::ConfigState;
use eidola_i18n::runtime::Locales;
use fluent_bundle::{FluentBundle, FluentResource};
use gpui::{App, Entity, Global, SharedString};

use crate::stores::ConfigStore;

include!(concat!(env!("OUT_DIR"), "/i18n_generated.rs"));

mod component;
pub mod fmt;

/// One argument of a localized message. Aliased so call sites and the generated
/// accessors never name the Fluent types directly.
pub type Arg<'a> = fluent_bundle::FluentValue<'a>;
/// The argument bag a generated accessor builds for its message.
pub type Args<'a> = fluent_bundle::FluentArgs<'a>;

pub use eidola_i18n::runtime::{SOURCE_LOCALE, ZH_HANS, ZH_HANT};

/// Every locale this binary ships, in tag order.
pub fn available_locales() -> impl Iterator<Item = &'static str> {
    LOCALES.iter().map(|(tag, _)| *tag)
}

/// The shipped locale matching `tag` exactly (case-insensitively), if any.
fn shipped(tag: &str) -> Option<&'static str> {
    eidola_i18n::runtime::shipped(LOCALES, tag)
}

// ---------------------------------------------------------------------------
// Catalogues and the active locale
// ---------------------------------------------------------------------------

/// The active locale's tag, held in a [`Global`] so any render pass can format
/// a message with only an `&App` in hand, and observers hear of a change.
pub struct Localization {
    tag: &'static str,
}

impl Global for Localization {}

/// **One** bundle per locale, built as the English resource *overridden by* the
/// locale's own. Fallback is a property of the bundle's contents rather than of
/// a lookup order: see [`eidola_i18n::runtime::bundle_for`].
type Bundle = FluentBundle<Arc<FluentResource>>;

thread_local! {
    /// Every bundle this thread has formatted from, by catalogue (its table's
    /// address) and locale, built on first use and **never invalidated**: the
    /// resources are constants embedded in the binary.
    ///
    /// Thread-local rather than a process-wide lock because gpui renders on one
    /// thread and each test worker owns its own `App`.
    static BUNDLES: RefCell<HashMap<(usize, &'static str), Rc<Bundle>>> =
        RefCell::new(HashMap::new());
}

/// One crate's embedded messages. The accessors its build generates format
/// through it.
pub struct Catalog {
    locales: Locales,
}

impl Catalog {
    pub const fn new(locales: Locales) -> Self {
        Self { locales }
    }

    /// Format a message in the active locale; in the source locale where none
    /// is installed.
    pub fn format(&self, cx: &App, id: &str, args: Option<&Args>) -> SharedString {
        self.format_in(active_locale(cx), id, args)
    }

    /// Format a message in a locale named explicitly. A tag this build does not
    /// ship answers in the source locale.
    pub fn format_in(&self, tag: &str, id: &str, args: Option<&Args>) -> SharedString {
        let tag = eidola_i18n::runtime::shipped(self.locales, tag).unwrap_or(SOURCE_LOCALE);
        SharedString::from(eidola_i18n::runtime::format(
            &self.bundle(tag),
            tag,
            id,
            args,
        ))
    }

    /// The bundle for a shipped tag. Building one parses the source locale and
    /// the requested one whole, so it is built once per thread.
    fn bundle(&self, tag: &'static str) -> Rc<Bundle> {
        BUNDLES.with(|bundles| {
            Rc::clone(
                bundles
                    .borrow_mut()
                    .entry((self.locales.as_ptr() as usize, tag))
                    .or_insert_with(|| {
                        BUNDLES_BUILT.with(|n| n.set(n.get() + 1));
                        Rc::new(eidola_i18n::runtime::bundle_for(self.locales, tag))
                    }),
            )
        })
    }
}

/// The messages both apps can say.
static CATALOG: Catalog = Catalog::new(LOCALES);

/// Format a message in a locale named explicitly, with **no `App`** — the entry
/// the generated `msg_in` accessors call.
///
/// Two kinds of caller name their locale rather than asking for the active one:
/// the surfaces that run before gpui does (the startup-failure alert, raised
/// before `Application::run`, which has no `cx`), and shared copy that read the
/// active tag once and formats several messages in it (`network_copy`).
/// Resolving the tag is pure — [`resolve`] over
/// [`system_preferred`] and the stored preference — so the whole path is
/// available that early either way.
pub fn format_in(tag: &str, id: &str, args: Option<&Args>) -> SharedString {
    CATALOG.format_in(tag, id, args)
}

/// Format a message in the active locale. The generated accessors are the only
/// intended callers — reaching for this directly gives up the compile-time id
/// and argument checking that is the point of the codegen.
pub fn format(cx: &App, id: &str, args: Option<&Args>) -> SharedString {
    CATALOG.format(cx, id, args)
}

thread_local! {
    /// How many bundles this thread has *built* — every construction, cached or
    /// not. Counted rather than inferred from the cache's size, because that is
    /// what a lost cache actually costs: the map would simply stay empty while
    /// the parses went on happening.
    static BUNDLES_BUILT: Cell<usize> = const { Cell::new(0) };
}

/// How many Fluent bundles this thread has built. A test seam for the cache:
/// building one re-parses every embedded resource, and that cost is invisible
/// to any assertion about *what* was rendered.
#[doc(hidden)]
pub fn bundles_built_for_test() -> usize {
    BUNDLES_BUILT.with(Cell::get)
}

/// The active locale's tag — the source locale when nothing was installed.
pub fn active_locale(cx: &App) -> &'static str {
    cx.try_global::<Localization>()
        .map(|l| l.tag)
        .unwrap_or(SOURCE_LOCALE)
}

// ---------------------------------------------------------------------------
// Negotiation
// ---------------------------------------------------------------------------

/// What the persisted `language` config key asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LanguagePreference {
    /// Follow the operating system's preferred languages.
    System,
    /// Always this locale, whatever the system says.
    Fixed(&'static str),
}

/// Read the stored `language` config value. Unset, `auto`/`system`, and a tag
/// naming no shipped locale all mean "follow the system" — a preference we
/// cannot honor is not a reason to render nothing, and app-core stores the key
/// verbatim precisely so this decision lives here.
pub fn preference(stored: Option<&str>) -> LanguagePreference {
    let Some(stored) = stored.map(str::trim).filter(|s| !s.is_empty()) else {
        return LanguagePreference::System;
    };
    if stored.eq_ignore_ascii_case("auto") || stored.eq_ignore_ascii_case("system") {
        return LanguagePreference::System;
    }
    match match_locale(stored) {
        Some(tag) => LanguagePreference::Fixed(tag),
        None => LanguagePreference::System,
    }
}

/// Pick a shipped locale for one OS-reported language tag (Chinese by script;
/// see [`eidola_i18n::runtime::match_locale`]).
fn match_locale(tag: &str) -> Option<&'static str> {
    eidola_i18n::runtime::match_locale(LOCALES, tag)
}

/// Choose a locale from the operating system's preferred-language list, in the
/// order the OS reports it. Nothing matching falls back to the source locale.
pub fn negotiate(preferred: &[String]) -> &'static str {
    eidola_i18n::runtime::negotiate(LOCALES, preferred)
}

/// The whole resolution, as one pure function: the stored override decides, and
/// only when it defers does the system list get a say.
pub fn resolve(stored: Option<&str>, system_preferred: &[String]) -> &'static str {
    match preference(stored) {
        LanguagePreference::Fixed(tag) => tag,
        LanguagePreference::System => negotiate(system_preferred),
    }
}

/// The OS-reported preferred languages, most-preferred first.
pub fn system_preferred() -> Vec<String> {
    sys_locale::get_locales().collect()
}

// ---------------------------------------------------------------------------
// Wiring
// ---------------------------------------------------------------------------

/// Install the source locale. Call once after `gpui_component::init`, beside
/// `theme::install`. Tests, the visual harness and the driver stop here — and
/// so does any context that never calls it at all, since a lookup with no
/// global installed answers from the source locale too.
pub fn install(cx: &mut App) {
    if !cx.has_global::<Localization>() {
        activate(SOURCE_LOCALE, cx);
    }
}

/// Point the app at the user's real locale: resolve the persisted `language`
/// preference against the OS's preferred languages, and re-resolve whenever the
/// config changes. Called once from `run()`; anything that skips it stays on the
/// source locale.
pub fn wire_config(config: &Entity<ConfigStore>, cx: &mut App) {
    let stored = |store: &ConfigStore| store.state().and_then(|s| s.language.clone());

    let initial = resolve(stored(config.read(cx)).as_deref(), &system_preferred());
    apply(initial, cx);

    // App-lifetime observation — nothing to cancel it against, so `.detach()`
    // is sanctioned here (the same rationale as `theme::wire_config`).
    cx.observe(config, move |config, cx| {
        let tag = resolve(stored(config.read(cx)).as_deref(), &system_preferred());
        apply(tag, cx);
    })
    .detach();
}

/// The language preference carried by a config snapshot — what Settings ▸
/// General shows as the current choice.
pub fn preference_of(state: &ConfigState) -> LanguagePreference {
    preference(state.language.as_deref())
}

/// Make `tag` the active locale, for our messages and for the component
/// library's own.
fn activate(tag: &'static str, cx: &mut App) {
    cx.set_global(Localization { tag });
    component::follow(tag);
}

/// Switch the active locale and repaint. The one path a locale ever changes
/// through; also the QA seam the driver's `locale` command uses, mirroring
/// `theme::apply_fixed`.
pub fn apply(tag: &str, cx: &mut App) {
    let Some(tag) = shipped(tag) else {
        return;
    };
    if active_locale(cx) == tag && cx.has_global::<Localization>() {
        return;
    }
    activate(tag, cx);
    for handle in cx.windows() {
        handle.update(cx, |_, window, _| window.refresh()).ok();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use unic_langid::LanguageIdentifier;

    #[test]
    fn the_source_locale_and_both_chinese_scripts_are_shipped() {
        assert!(shipped(SOURCE_LOCALE).is_some());
        assert!(shipped(ZH_HANS).is_some());
        assert!(shipped(ZH_HANT).is_some());
    }

    /// A locale nothing can negotiate to is a translation shipped inside the
    /// binary that no reader could ever see. The build refuses a directory whose
    /// name is not a canonical tag (`codegen::validate_locale_tag`); this is the
    /// same claim stated where it is actually observable — through negotiation.
    #[test]
    fn every_shipped_locale_is_reachable_by_negotiation() {
        for tag in available_locales() {
            assert_eq!(
                negotiate(&[tag.to_string()]),
                tag,
                "nothing negotiates to `{tag}`"
            );
            // Compared as *strings*, deliberately: `LanguageIdentifier`'s own
            // `PartialEq<&str>` re-parses the right-hand side, so it would call
            // `zh-hans` equal to `zh-Hans` and prove nothing about spelling.
            let canonical = tag
                .parse::<LanguageIdentifier>()
                .map(|id| id.to_string())
                .unwrap_or_default();
            assert_eq!(
                canonical.as_str(),
                tag,
                "`{tag}` is not a canonical language tag"
            );
        }
    }

    #[test]
    fn every_shipped_locale_carries_the_whole_source_locale() {
        // The merge is what makes fallback true, so each bundle must actually
        // hold every source message — a resource the runtime failed to load
        // would silently answer in English (or, for a reference, not at all),
        // which the build-time checks cannot see.
        for tag in available_locales() {
            let bundle = CATALOG.bundle(tag);
            for id in MESSAGE_IDS {
                assert!(
                    bundle.get_message(id).is_some(),
                    "the `{tag}` bundle is missing `{id}`"
                );
            }
        }
    }
}
