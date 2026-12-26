//! Eidola's shared GPUI space experience.
//!
//! The desktop's space renderer and observable stores live here so mobile uses
//! the same branch geometry, draft identities, editor, minimap, and interactions.
//! Hosts own navigation, application lifecycle, platform chrome and theme policy.
//! `SpaceView::new` preserves desktop presentation; `new_mobile` adapts only the
//! embedding viewport and touch affordances. The `desktop` feature adds services
//! such as the local inference proxy, never a second implementation of the view.
pub mod actions;
pub mod bridge;
pub mod chrome;
pub mod editor_words;
pub mod error_copy;
pub mod focus;
pub mod host;
pub mod i18n;
pub mod loadable;
pub mod network_copy;
pub mod overlay;
pub mod participants;
pub mod probe;
#[cfg(feature = "desktop")]
pub mod proxy;
pub mod reveal;
pub mod scrollbar;
pub mod space;
pub mod space_view;
pub mod stores;
pub mod theme;
pub mod titlebar;
mod touch;
pub mod window_input;
