//! A downstream tool's request as the proxy handles it: items
//! ([`eidola_common::items`]), whichever API the tool spoke.
//!
//! One module per API a caller may speak reads its bodies into a
//! [`ProxyRequest`] and writes the answer back in that API's shape
//! ([`super::api`]). Everything between, from the
//! route to the record, reads only what is here, and every route is sent what
//! is built here: items for an Eidola route that takes them, and otherwise the
//! chat completion they group into ([`crate::turn_items::chat_messages`]).

use std::collections::BTreeMap;

use eidola_common::items::{self, Item, Role, Tool};
use eidola_common::pricing::Prompt;
use eidola_common::prompt_rules::{PromptFormat, ReasoningEffort};
use serde_json::{Value, json};

use super::api::{Api, Reply};
use super::contract::RequestRefusal;
use super::reading::Paths;
use crate::error::AppError;
use crate::turn_items::{self, Wire};

/// A downstream request, read by **allowlist**: every member here is one the
/// proxy decided to send or reads for itself, and what it is not is never
/// forwarded.
#[derive(Clone, Debug, Default)]
pub struct ProxyRequest {
    /// The model, as the caller named it.
    pub(crate) model: String,
    pub(crate) input: Vec<Item>,
    pub(crate) tools: Vec<Tool>,
    /// `"auto"`, `"none"`, `"required"`, or the object naming one tool
    /// (`{"type": "function", "name"}`).
    pub(crate) tool_choice: Option<Value>,
    pub(crate) max_output_tokens: Option<u32>,
    pub(crate) reasoning_effort: Option<Value>,
    /// Whether the effort is one a tool sends with every request rather than a
    /// choice of its user's: a flexible key's is then left out where the route
    /// takes none.
    pub(crate) effort_is_optional: bool,
    /// The sampling members, as sent: `temperature`, `top_p`, `top_k`, `min_p`,
    /// `seed` and `stop`. A local route holds them to what its `llama-server`
    /// takes, an Eidola one to the shared type's ranges, and an external
    /// backend judges its own.
    pub(crate) sampling: serde_json::Map<String, Value>,
    /// The caller's name for its prefix-cache lineage. **Never forwarded**: a
    /// keyed request carries the lineage's own random key
    /// ([`crate::proxy_cache::ProxyLineage`]).
    pub(crate) prompt_cache_key: Option<String>,
    pub(crate) stream: bool,
    /// The tool that sent the request, as its proxy key authenticated it. Not
    /// read from the body: the surface that authenticated the request sets it.
    /// A request with none is never keyed.
    pub(crate) caller: Option<super::ProxyCaller>,
    /// The first thing the request asked for that the proxy left out, if any:
    /// it refuses the request where the caller's key refuses what cannot be
    /// honored ([`super::ProxyCaller::strict_fields`]).
    pub(crate) left_out: Option<RequestRefusal>,
    /// Where its items and tools are in the caller's body.
    pub(crate) paths: Paths,
    /// How the answer is written back.
    pub(crate) reply: Reply,
}

impl ProxyRequest {
    /// Read a `/v1/responses` body.
    pub fn from_json(body: &Value) -> Result<Self, AppError> {
        Self::read(Api::Responses, body)
    }

    /// Read a body written for `api`.
    pub(crate) fn read(api: Api, body: &Value) -> Result<Self, AppError> {
        api.read(body)
            .map_err(|refusal| AppError::UnsupportedRequest { refusal })
    }

    /// The caller's own path to what this request calls `param`.
    pub(crate) fn param(&self, param: &str) -> String {
        self.paths
            .of(param)
            .unwrap_or_else(|| self.reply.member(param).to_string())
    }

    /// Whether the caller's key refuses what cannot be honored.
    pub(crate) fn is_strict(&self) -> bool {
        self.caller.as_ref().is_some_and(|c| c.strict_fields)
    }

    /// The last item, where the request asks to continue it.
    pub(crate) fn begun(&self) -> Option<&Item> {
        self.input
            .last()
            .filter(|item| turn_items::is_incomplete(item))
    }

    /// The tools the model is shown: none under `tool_choice: "none"`, which a
    /// node strips before it renders the prompt.
    pub(crate) fn shown_tools(&self) -> &[Tool] {
        if self.tool_choice.as_ref().and_then(Value::as_str) == Some("none") {
            &[]
        } else {
            &self.tools
        }
    }

    pub(crate) fn effort(&self) -> Option<ReasoningEffort> {
        ReasoningEffort::parse(self.reasoning_effort.as_ref()?.as_str()?)
    }

    /// Say a later system message as the user's, where `format` renders none
    /// there; `None` is a model whose format is not known.
    pub(crate) fn soften_later_system(&mut self, format: Option<PromptFormat>) {
        if format.is_some_and(|format| !format.system_only_first()) {
            return;
        }
        for item in self.input.iter_mut().skip(1) {
            if let Item::Message { role, .. } = item
                && *role == Role::System
            {
                *role = Role::User;
            }
        }
    }

    /// What an undeclared request's prompt is priced as.
    pub(crate) fn counted_prompt(&self, pricing: crate::ChargePricing) -> Prompt {
        pricing.prompt_of(items::prompt_tokens(&self.input, Some(&self.tools)))
    }

    fn messages(&self) -> Vec<Value> {
        turn_items::chat_messages(&self.input, &BTreeMap::new())
    }

    fn chat_tools(&self) -> Vec<Value> {
        self.tools.iter().map(Tool::to_chat).collect()
    }

    /// The body sent upstream through `wire`, for `model` as the route names
    /// it. `stream` is whether a chat completion is asked for as a stream,
    /// which an answer of items always is; its usage is asked for with it, and
    /// every answer reports it.
    pub(crate) fn body(
        &self,
        wire: Wire,
        model: &str,
        max_output_tokens: u32,
        stream: bool,
    ) -> Value {
        let mut body = match wire {
            Wire::Items => {
                turn_items::request_body(model, &self.input, max_output_tokens, &self.tools, None)
            }
            Wire::Chat => eidola_common::chat_completion_request_body(
                model,
                &self.messages(),
                max_output_tokens,
                &self.chat_tools(),
                stream,
                stream,
                self.begun().map(continued_field),
            ),
        };
        let object = body.as_object_mut().expect("a request body is an object");
        object.extend(self.sampling.clone());
        if let Some(effort) = &self.reasoning_effort {
            object.insert("reasoning_effort".into(), effort.clone());
        }
        if let Some(choice) = &self.tool_choice {
            let choice = match (wire, choice.get("name")) {
                (Wire::Chat, Some(name)) => {
                    json!({"type": "function", "function": {"name": name}})
                }
                _ => choice.clone(),
            };
            object.insert("tool_choice".into(), choice);
        }
        body
    }
}

/// The member of a chat message a continuation of `item` goes on with.
pub(crate) fn continued_field(item: &Item) -> eidola_common::engine_protocol::ContinueField {
    use eidola_common::engine_protocol::ContinueField;
    match item {
        Item::Reasoning { .. } => ContinueField::ReasoningContent,
        _ => ContinueField::Content,
    }
}
