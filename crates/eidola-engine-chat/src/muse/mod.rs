//! The Muse Glimmer 1.5 chat format (30B, text only).
//!
//! [`encode`] renders a conversation's items to the prompt the model's released
//! `chat_template.jinja` renders them to (`meta-models/Muse-Glimmer-1.5-30B`, revision
//! `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`, Apache-2.0), but for what is listed
//! under [`encoding`]; [`crate::Tokenizer`] turns it into ids.
//!
//! # Prompt layout
//!
//! ```text
//! <|begin_of_text|><|start|>system<|message|>{preamble, instructions, tools, effort, recipients}<|eot|>
//! (<|start|>{system|user}<|message|>{content}<|eot|>
//!  | <|start|>assistant to=self<|message|>{reasoning}<|eom|>
//!  | <|start|>assistant to=commentary<|message|>{content}<|eom|>
//!  | <|start|>assistant to=user<|message|>{content}<|eot|>
//!  | <|start|>assistant to={tool}<|message|>{call}(<|eom|> | <|eot|>)
//!  | <|start|>tool {tool}<|message|><tool_output name="{tool}">\n{output}\n</tool_output><|eot|>)*
//! <|start|>assistant
//! ```
//!
//! An answer is a run of messages, each to a recipient: `self` is reasoning,
//! `commentary` is said on the way, `user` is the answer, and any other is the tool
//! called. `<|eom|>` ends a message after which the turn goes on, `<|eot|>` one that
//! ends it. A call's `<atem:…>` tags are ordinary text.
//!
//! # When the next turn extends this one
//!
//! Nothing is trimmed and no reasoning is dropped, so a prompt and its answer are the
//! start of the next prompt, which sends the answer back as items
//! (`tests/muse_encoding.rs`). Another effort, other tools or another first system
//! message change the first message, and then nothing past its beginning is shared.
//!
//! # Output
//!
//! [`OutputParser`] reads an answer's ids, and [`Answered`] finds the token lengths it is
//! sent back with. One that was cut off goes on from any token: in a text from its item,
//! left open, and elsewhere from an unfinished item's raw text, in which [`controls`]
//! says which control tokens were the model's. [`Begun`] tells the next answer's parser
//! where its prompt ended.

pub mod encoding;
mod grammar;
pub mod output;
pub mod replay;

pub use encoding::{EncodeOptions, MusePrompt, ReasoningEffort, Tools, encode, tool_schemas};
pub use grammar::controls;
pub use output::{Begun, Finished, OutputParser, Part};
pub use replay::Answered;

pub const BEGIN_OF_TEXT: &str = "<|begin_of_text|>";
/// Opens a message's header.
pub const START: &str = "<|start|>";
/// The role of what the model writes, which a recipient follows.
const ASSISTANT: &str = "assistant";
/// Ends a message's header.
pub const MESSAGE: &str = "<|message|>";
/// Ends a message after which the turn goes on.
pub const EOM: &str = "<|eom|>";
/// Ends a message and the turn; one of the end-of-sequence ids.
pub const EOT: &str = "<|eot|>";
