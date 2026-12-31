//! What a reader sees and hears, in every shipped language. One test binary:
//! each links the whole app, and a binary per file would fill a CI disk.

#[path = "../support/a11y.rs"]
mod a11y;
#[path = "../support/backing.rs"]
mod backing;
#[path = "../support/fixtures.rs"]
mod fixtures;
#[path = "../support/panes.rs"]
mod panes;
#[path = "../support/tab.rs"]
mod tab;

mod account_i18n;
mod chat_i18n;
mod errors;
mod hardcoded_strings;
mod inspector_i18n;
mod platform_locales;
mod record_i18n;
mod shell_i18n;
mod tree;
