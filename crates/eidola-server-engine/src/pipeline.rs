//! From a validated request to engine tokens, and from engine tokens to what an answer says.
//!
//! In: the chat crate renders the prompt in the served model's format (MiMo-V2.6 and
//! Qwen3.8 and Qwen3.5: the model's own template; DeepSeek-V4.1 and Qwen4: the compiled-in
//! encoder; byte-exact to the reference every way), tokenizes it (request data never as a control token), and the
//! request becomes an engine [`Request`] with checked
//! [`SamplingParams`] (the client's temperature, `top_p` and `top_k` over the model's
//! generation defaults, its `min_p` or none, seeded by the client's `seed` or by a fresh
//! random one per request, never carried to another) and a [`CacheScope`]: the client's key turned into its lineage (the
//! engine salt and the idle-KV key, by the per-boot HMAC) and dropped, or
//! [`CacheScope::Private`] without one.
//!
//! Out: engine tokens go through the chat crate's streaming detokenizer, then the stop
//! sequences (applied here, to the decoded text, since the core leaves them to its
//! caller), then the reasoning and tool-call parsers ([`OutputParser::push_text`]).
//! Qwen4's tokens go to its own parser as ids (`qwen4::OutputParser`), which splits at
//! the control tokens' ids, through the stop sequences matched over the ids' bytes
//! ([`TokenStopMatcher`]). So do Muse Glimmer 1.5's (`crate::muse`), whose parser
//! gives out items' parts, and whose prompt is rendered from the request's items.
//!
//! # Stop sequences
//!
//! Every format matches a request's `stop` against the whole text the model writes, in
//! order: reasoning, the tags around it and around tool calls, and the calls' markup as
//! the model writes them (not the JSON `arguments` they become), never the
//! end-of-sequence token that ends the response. The first occurrence to complete ends
//! the response there: what came before it is parsed as if the output ended there, a
//! tag cut by the match read as text and a call left open given out as content (the
//! parsers' rule for an unclosed block), and the sequence and anything after it are
//! dropped. The response ends complete, never cut at its length, so it is
//! never continuable; `usage` counts the completion tokens
//! through the one that completed the match.

use std::sync::Arc;

use eidola_common::engine_protocol::ContinueField;
use eidola_common::engine_protocol::DeclaredPrefixRefusal;
use eidola_common::engine_protocol::MAX_COMPLETION_TOKENS;
use eidola_common::items::Item;
use eidola_common::prompt_rules::{
    self, Conversation, PromptFormat, ReasoningEffort, Thinking, Thinks,
};
use eidola_engine::engine::{CacheScope, FinishReason as EngineFinish, Request, RequestId};
use eidola_engine::sampling::SamplingParams;
use eidola_engine::secret::SaltDeriver;
use eidola_engine_chat::deepseek::{self, EncodeOptions};
use eidola_engine_chat::json::Json;
use eidola_engine_chat::mimo::RenderOptions;
use eidola_engine_chat::muse::{Begun, Part, Tools};
use eidola_engine_chat::qwen;
use eidola_engine_chat::qwen4::{self, Qwen4Tokenizer};
use eidola_engine_chat::reasoning::ReasoningTokens;
use eidola_engine_chat::replay::asked_by;
use eidola_engine_chat::{
    ChatDelta, ChatInput, Detokenizer, FinishReason, OutputConfig, OutputParser, PrefixedCallIds,
    Prompt, StopCause, Tokenizer, ToolSchemas,
};

use crate::error::ApiError;
use crate::items::{Chat, ValidRequest, conversation};
use crate::model::{Codec, LoadedModel, TextPrompt};
use crate::muse;

/// How a response's tokens are read, by the tokenizer that encoded its prompt.
#[derive(Debug)]
pub enum Decoding {
    /// Decoded to text, through the stop sequences, into the format's text parser.
    Text {
        tokenizer: Arc<Tokenizer>,
        output: OutputConfig,
    },
    /// Qwen4: into its parser as ids, reasoning first when the prompt left the think
    /// block open (`thinks`), calls of the request's `tools` parsed.
    Qwen4 {
        tokenizer: Arc<Qwen4Tokenizer>,
        thinks: bool,
        tools: Option<ToolSchemas>,
    },
    /// Muse Glimmer 1.5: into its parser as ids, from where the prompt ended.
    Muse {
        tokenizer: Arc<Tokenizer>,
        begun: Begun,
        tools: Option<Tools>,
    },
}

/// What a [`Decoder`] can be told to read a response by.
pub trait IntoDecoding {
    fn into_decoding(self, model: &LoadedModel) -> Decoding;
}

/// A prepared request's.
impl IntoDecoding for Decoding {
    fn into_decoding(self, _: &LoadedModel) -> Decoding {
        self
    }
}

/// A text format's configuration, over the model's own tokenizer.
///
/// # Panics
///
/// For a Qwen4 or Muse model, whose responses are read as ids.
impl IntoDecoding for OutputConfig {
    fn into_decoding(self, model: &LoadedModel) -> Decoding {
        match model.codec() {
            Codec::Text { tokenizer, .. } => Decoding::Text {
                tokenizer: tokenizer.clone(),
                output: self,
            },
            Codec::Qwen4(_) | Codec::Muse(_) => panic!("the response is read as ids"),
        }
    }
}

/// The raw text of an unfinished item, whose answer starts by reading it
/// ([`Decoder::resuming`]).
pub struct Resumed {
    pub raw: String,
    /// The turn already has a finished call.
    pub after_calls: bool,
}

/// The engine request for `req`, plus what the output side needs.
pub struct Prepared {
    pub request: Request,
    pub prompt_tokens: u32,
    pub output: Decoding,
    /// What the prompt ends in the raw text of, for the decoder to go on from. Not Muse's,
    /// whose [`Begun`] has it.
    pub resumed: Option<Resumed>,
    /// The request's stop sequences, for every decoding.
    pub stop: Vec<String>,
    /// The completion limit is the room left in the context window rather than the
    /// request's own `max_output_tokens` or the node's `MAX_COMPLETION_TOKENS`: an
    /// ending there leaves no room for a continuation's prompt, so it is never reported
    /// continuable.
    pub window_bound: bool,
    /// The request declares a cached prefix: the engine admits or refuses it before
    /// anything is computed, and its response is opened only once it has been admitted.
    pub declared: bool,
}

/// Refuses a request its model's prompt format does not render, by the shared prompt
/// rules, then renders, tokenizes and builds the engine request. CPU work: run it off the
/// async runtime.
pub fn prepare(
    model: &LoadedModel,
    salts: &SaltDeriver,
    max_model_len: u32,
    id: RequestId,
    req: ValidRequest,
) -> Result<Prepared, ApiError> {
    check_format(model, &req)?;
    prepare_checked(model, salts, max_model_len, id, req)
}

/// The shared prompt rules over `req` for the model's format
/// (`eidola_common::prompt_rules::check`, then `prompt_rules::thinking`): the node's one
/// answer to a conversation or thinking setting its format does not render, the answer a
/// client reads before it pays. Its renderer never refuses what this accepts
/// (`tests/prompt_rules.rs` holds the two to one verdict both ways).
pub fn check_format(model: &LoadedModel, req: &ValidRequest) -> Result<(), ApiError> {
    check_messages(model, req, &crate::items::chat_messages(&req.items))
}

/// [`check_format`] of `messages`, which `req`'s items say.
fn check_messages(
    model: &LoadedModel,
    req: &ValidRequest,
    messages: &[Json],
) -> Result<(), ApiError> {
    let conversation = Conversation {
        messages,
        tools: req.tools.as_ref(),
        continuation: req.continuation,
        unfinished: req.ends_unfinished(),
    };
    let format = model.codec().format();
    prompt_rules::check(format, &conversation)
        .and_then(|()| prompt_rules::thinking(format, thinking_of(req)))
        .map(|_| ())
        .map_err(|refusal| ApiError::invalid(refusal.to_string()))
}

fn thinking_of(req: &ValidRequest) -> Thinking {
    Thinking {
        reasoning_effort: req.reasoning_effort,
        continuation: req.continuation,
    }
}

/// [`prepare`] after [`check_format`] has accepted `req`: renders, tokenizes and builds
/// the engine request. Public for the property tests that hold the renderer to the rules.
#[doc(hidden)]
pub fn prepare_checked(
    model: &LoadedModel,
    salts: &SaltDeriver,
    max_model_len: u32,
    id: RequestId,
    req: ValidRequest,
) -> Result<Prepared, ApiError> {
    prepare_as(model, salts, max_model_len, id, req, conversation)
}

/// [`prepare`], of chat `messages` in place of `req`'s items, for the formats written for
/// them. Public for the property test that holds the two to one prompt.
#[doc(hidden)]
pub fn prepare_messages(
    model: &LoadedModel,
    salts: &SaltDeriver,
    max_model_len: u32,
    id: RequestId,
    req: ValidRequest,
    messages: Json,
) -> Result<Prepared, ApiError> {
    check_messages(model, &req, messages.as_array().unwrap_or_default())?;
    prepare_as(model, salts, max_model_len, id, req, |items| Chat {
        messages,
        turns: Vec::new(),
        unfinished: conversation(items).unfinished,
    })
}

/// [`prepare_checked`], the items made the messages and lengths a chat format takes by
/// `conversation`.
fn prepare_as(
    model: &LoadedModel,
    salts: &SaltDeriver,
    max_model_len: u32,
    id: RequestId,
    req: ValidRequest,
    conversation: impl FnOnce(Vec<Item>) -> Chat,
) -> Result<Prepared, ApiError> {
    // The setting the format renders: what `check_format` accepted.
    let thinks = prompt_rules::thinking(model.codec().format(), thinking_of(&req))
        .map_err(|refusal| ApiError::invalid(refusal.to_string()))?;
    let ValidRequest {
        items,
        tools,
        parse_tools,
        max_output_tokens,
        temperature,
        top_p,
        top_k,
        min_p,
        seed,
        stop,
        cache_key,
        continuation,
        cached_prefix,
        ..
    } = req;
    let defaults = model.defaults();
    let sampling = SamplingParams::new(
        temperature.unwrap_or(defaults.temperature),
        top_k.unwrap_or(defaults.top_k),
        top_p.unwrap_or(defaults.top_p),
        min_p.unwrap_or(0.0),
        seed.unwrap_or_else(SamplingParams::random_seed),
    )
    .map_err(|e| ApiError::invalid(e.to_string()))?;
    let cache = match &cache_key {
        Some(key) => CacheScope::Keyed(salts.lineage(key)),
        None => CacheScope::Private,
    };
    drop(cache_key);

    // Only the template's own text becomes control tokens: one spelled by the
    // request's data is encoded as the text it is.
    let limit = max_model_len as usize;
    let invalid = |e: eidola_engine_chat::ChatError| ApiError::invalid(e.to_string());
    // Qwen4's prompts report the spans earlier turns generated, which an engine that
    // chunks prompt spans runs serially (`eidola_engine::span`).
    let fits = |tokens: Option<Vec<u32>>| {
        // The window refusal precedes any cached-prefix budget refusal. A caller
        // cannot make this prompt fit by retrying without its declaration.
        tokens.ok_or_else(|| ApiError::ContextLengthExceeded(format!(
            "the prompt needs at least {max_model_len} tokens; this model's limit is {max_model_len} including at least one completion token"
        )))
    };
    let (tokens, generated_spans, output, asked, resumed) = match model.codec() {
        Codec::Muse(tokenizer) => {
            let (prompt, tools) = muse::render(&items, tools.as_ref(), parse_tools, thinks)?;
            let continues =
                continuation.is_some() || matches!(items.last(), Some(Item::Unfinished { .. }));
            drop(items);
            let tokens = fits(
                tokenizer
                    .encode_runs_as_sampled(&prompt.prompt, &prompt.lengths, limit)
                    .map_err(invalid)?,
            )?;
            let output = Decoding::Muse {
                tokenizer: tokenizer.clone(),
                begun: Begun::after(tokenizer, &prompt, &tokens),
                tools,
            };
            let asked = muse::asked_by(tokenizer, &tokens, continues);
            (tokens, Vec::new(), output, asked, None)
        }
        Codec::Qwen4(tokenizer) => {
            let chat = conversation(items);
            let goes_on = GoesOn::from(PromptFormat::Qwen4, &chat, continuation, thinks);
            let raw = chat.unfinished.as_deref();
            let (prompt, tools) =
                render_qwen4(chat.messages, tools, parse_tools, continuation, raw, thinks)?;
            let output = Decoding::Qwen4 {
                tokenizer: tokenizer.clone(),
                // A continued answer's prompt has closed its reasoning.
                thinks: prompt.effort().thinks() && goes_on.within != Some(ContinueField::Content),
                tools,
            };
            let (tokens, spans) = tokenizer
                .encode_prompt_as_sampled(&prompt, &chat.turns, limit)
                .map_err(invalid)?
                .unzip();
            let tokens = fits(tokens)?;
            let asked = (goes_on.asked)
                .and_then(|(answer, continued)| asked_by(&**tokenizer, &tokens, answer, continued));
            let resumed = goes_on.resumed(chat.unfinished);
            (tokens, spans.unwrap_or_default(), output, asked, resumed)
        }
        Codec::Text { tokenizer, prompt } => {
            let chat = conversation(items);
            let goes_on = GoesOn::from(model.codec().format(), &chat, continuation, thinks);
            let raw = chat.unfinished.as_deref();
            let messages = chat.messages;
            let (prompt, output) = match prompt {
                TextPrompt::DeepSeek => {
                    render_deepseek(messages, tools, parse_tools, continuation, raw, thinks)?
                }
                _ if raw.is_some() => return Err(NOT_TAKEN),
                TextPrompt::Mimo(template) => {
                    render_mimo(template, messages, tools, parse_tools, continuation, thinks)?
                }
                TextPrompt::Qwen(template) => {
                    render_qwen(template, messages, tools, parse_tools, continuation, thinks)?
                }
            };
            let tokens = fits(
                tokenizer
                    .encode_prompt_as_sampled(&prompt, &chat.turns, limit)
                    .map_err(invalid)?,
            )?;
            let output = Decoding::Text {
                tokenizer: tokenizer.clone(),
                output,
            };
            let asked = (goes_on.asked)
                .and_then(|(answer, continued)| asked_by(&**tokenizer, &tokens, answer, continued));
            let resumed = goes_on.resumed(chat.unfinished);
            (tokens, Vec::new(), output, asked, resumed)
        }
    };
    let prompt_tokens = tokens.len() as u32;
    // The declaration prices the prompt at `cached_tokens + new_tokens` at most: a longer
    // one is refused here, before the engine sees it.
    if cached_prefix.is_some_and(|p| u64::from(prompt_tokens) > p.prompt_limit()) {
        return Err(ApiError::DeclaredPrefix(DeclaredPrefixRefusal::OverBudget));
    }
    let room = max_model_len - prompt_tokens;
    // A request asking for more than a node generates, or for no limit, is given that.
    let limit = max_output_tokens
        .unwrap_or(MAX_COMPLETION_TOKENS)
        .min(MAX_COMPLETION_TOKENS);
    let max_tokens = limit.min(room);
    // `>=`: a cut exactly at the room leaves a continuation prompt of the whole
    // window, which `prepare` refuses as well.
    let window_bound = limit >= room;
    Ok(Prepared {
        request: Request {
            id,
            prompt: tokens,
            sampling,
            max_tokens,
            stop_token_ids: Vec::new(),
            cache,
            required_cached_tokens: cached_prefix.map_or(0, |p| p.cached_tokens),
            generated_spans,
            resumed_prompt_tokens: asked.map_or(0, |tokens| tokens as u32),
        },
        prompt_tokens,
        output,
        resumed,
        stop,
        window_bound,
        declared: cached_prefix.is_some(),
    })
}

/// What a chat format's prompt goes on with, where its last message is not whole.
struct GoesOn {
    /// The field it ends inside or, for an unfinished item, after: an unfinished item
    /// follows the reasoning, as the content does.
    within: Option<ContinueField>,
    /// The answer a later request goes on from the prompt of ([`resumes_from`]).
    asked: Option<(usize, Option<&'static str>)>,
    /// The last message has a finished call.
    after_calls: bool,
}

impl GoesOn {
    fn from(
        format: PromptFormat,
        chat: &Chat,
        continuation: Option<ContinueField>,
        thinks: Option<Thinks>,
    ) -> GoesOn {
        let unfinished = chat.unfinished.as_ref().map(|_| ContinueField::Content);
        let within = continuation.or(unfinished);
        let last = chat.messages.as_array().and_then(|all| all.last());
        let calls = last.and_then(|last| last.get("tool_calls"));
        GoesOn {
            within,
            asked: resumes_from(format, &chat.messages, within, thinks),
            after_calls: (calls.and_then(Json::as_array)).is_some_and(|calls| !calls.is_empty()),
        }
    }

    fn resumed(&self, unfinished: Option<String>) -> Option<Resumed> {
        unfinished.map(|raw| Resumed {
            raw,
            after_calls: self.after_calls,
        })
    }
}

/// The answer whose prompt a later request goes on from instead of from this one, counted
/// among the assistant messages: the running turn's first that reasoned ([`first_reasoned`]),
/// else the one a `continuation` goes on with. A continuation's prompt ends inside a message,
/// so the next turn may not begin with it, and a client declares the prompt that asked for
/// the answer, however often that is continued. With it, for a continuation, the header that
/// prompt ended with.
fn resumes_from(
    format: PromptFormat,
    messages: &Json,
    continuation: Option<ContinueField>,
    thinks: Option<Thinks>,
) -> Option<(usize, Option<&'static str>)> {
    let reasoned = first_reasoned(format, messages);
    let Some(field) = continuation else {
        return Some((reasoned?, None));
    };
    let reasons = reasoned.is_some()
        || field == ContinueField::ReasoningContent
        || thinks
            .unwrap_or_else(|| prompt_rules::default_thinking(format))
            .thinks();
    let answer = reasoned.or_else(|| {
        let of_assistant = |m: &&Json| m.get("role").and_then(Json::as_str) == Some("assistant");
        let answers = messages.as_array()?.iter().filter(of_assistant).count();
        answers.checked_sub(1)
    })?;
    Some((answer, Some(answer_header(format, reasons))))
}

/// What the prompt for a new answer ends with in `format`, after the tokens that open the
/// assistant's turn, where the answer `reasons` or is to go without.
fn answer_header(format: PromptFormat, reasons: bool) -> &'static str {
    match (format, reasons) {
        // The model writes its own `<think>`.
        (PromptFormat::MimoV26, true) => "",
        (PromptFormat::DeepSeekV41 | PromptFormat::Qwen4, true) => "<think>",
        (PromptFormat::Qwen38 | PromptFormat::Qwen35, true) => "<think>\n",
        (PromptFormat::MimoV26 | PromptFormat::Qwen4, false) => "<think></think>",
        (PromptFormat::DeepSeekV41, false) => "</think>",
        (PromptFormat::Qwen38 | PromptFormat::Qwen35, false) => "<think>\n\n</think>\n\n",
        // Rendered from items, which `muse::asked_by` reads.
        (PromptFormat::MuseGlimmer15, _) => "",
    }
}

/// The first assistant message of the running turn whose reasoning the request sends,
/// counted among its assistant messages. A later turn goes without that reasoning, left out
/// by the client or dropped by the template once a user message follows, so it goes on from
/// the prompt that asked for this message and from none after it. Reasoning of earlier turns
/// says nothing of the kind: this request has it too.
///
/// A turn begins at the last user message; in DeepSeek's format a system message after the
/// first begins one too, as its encoder has it (`find_last_user_index`).
fn first_reasoned(format: PromptFormat, messages: &Json) -> Option<usize> {
    let Json::Array(messages) = messages else {
        return None;
    };
    let role = |message: &Json, is: &str| message.get("role").and_then(Json::as_str) == Some(is);
    let begins = (messages.iter().enumerate()).rposition(|(at, message)| {
        let system = format == PromptFormat::DeepSeekV41 && at > 0;
        role(message, "user") || (system && role(message, "system"))
    });
    (messages.iter().enumerate())
        .filter(|(_, message)| role(message, "assistant"))
        .enumerate()
        .find_map(|(answer, (at, message))| {
            let reasoning = message.get("reasoning_content").and_then(Json::as_str);
            let sent = reasoning.is_some_and(|text| !text.is_empty());
            (sent && begins.is_none_or(|begins| at > begins)).then_some(answer)
        })
}

/// The `enable_thinking` a template is rendered with for a request's setting: undefined
/// when it sets nothing, so the template's default holds.
fn enable_thinking(thinks: Option<Thinks>) -> Option<bool> {
    thinks.map(Thinks::thinks)
}

/// MiMo-V2.6: the model's template over the request, history tool-call arguments
/// normalized first; a continuation's prompt ends inside the final message, at the field
/// it continues, and its output is parsed from there. Its one thinking switch is
/// `enable_thinking`, which only the generation prompt reads, so a continuation renders
/// the same prompt whatever the setting.
fn render_mimo(
    template: &eidola_engine_chat::mimo::ChatTemplate,
    messages: Json,
    tools: Option<Json>,
    parse_tools: bool,
    continuation: Option<ContinueField>,
    thinks: Option<Thinks>,
) -> Result<(Prompt, OutputConfig), ApiError> {
    let schemas = if parse_tools {
        tools.as_ref().map(ToolSchemas::from_tools)
    } else {
        None
    };
    let mut input = ChatInput { messages, tools };
    input
        .normalize_tool_call_arguments()
        .map_err(|e| ApiError::invalid(e.to_string()))?;
    let continuing = continuation.map(|field| field.field());
    let options = RenderOptions {
        add_generation_prompt: continuing.is_none(),
        enable_thinking: enable_thinking(thinks),
        continue_final_message: continuing,
    };
    let prompt = template
        .render_prompt(&input, options)
        .map_err(|e| ApiError::invalid(e.to_string()))?;
    let output = OutputConfig::new(options.enable_thinking, schemas);
    let output = match continuing {
        // The template writes the continued field as it is.
        Some(field) => {
            let last = input.messages.as_array().and_then(|all| all.last());
            let existing = last.and_then(|last| last.get(field)).and_then(Json::as_str);
            output.continuing_after(field, existing.unwrap_or_default())
        }
        None => output,
    };
    Ok((prompt, output))
}

/// The DeepSeek-V4.1 encoder's options for a request's thinking setting: the format's
/// request defaults (`EncodeOptions::from_request`: thinking on, effort `high`) when it
/// sets nothing, chat mode for no reasoning, and otherwise thinking at the level the
/// shared rules name (one of the encoder's own: `low`, `high`).
///
/// `drop_thinking` stays at the reference's `true`. In thinking mode without tools, a new
/// user message drops the earlier turns' reasoning and reopens their answers with
/// `</think>` where their prompts ended `<think>`, so the next prompt is this prompt but
/// its final id, followed by more (`eidola-engine-chat`'s `tests/deepseek_prefix.rs`).
/// That is all a client declares cached: an anchor prompt up to a quantum strictly below
/// its last id, never the output (`engine_protocol::declarable_cached_tokens`). Keeping
/// the reasoning would add no declarable prefix, only past reasoning billed again and
/// held in the window on every later turn. Tools (which keep it all) and chat mode extend
/// this prompt and its whole output.
pub fn deepseek_options(thinks: Option<Thinks>) -> Result<EncodeOptions, ApiError> {
    Ok(match thinks {
        None => EncodeOptions::from_request(None, None).expect("the defaults are valid"),
        Some(Thinks::Off) => EncodeOptions::new(false),
        Some(Thinks::On(level)) => EncodeOptions {
            reasoning_effort: match level {
                None => deepseek::ReasoningEffort::default(),
                Some(name) => deepseek::ReasoningEffort::level(name)
                    .ok_or(ApiError::Internal("an effort the encoder has no level for"))?,
            },
            ..EncodeOptions::new(true)
        },
    })
}

/// DeepSeek-V4.1: the compiled-in encoder over the request (the request's tools on its
/// system message, history tool-call arguments as sent), opening a new assistant turn,
/// or for a continuation ending inside the final message, at the field it continues, with
/// its output parsed from there. The shared rules refuse a request whose last message the
/// format does not answer, and a continuation of a message that does not directly follow
/// a message the format answers, so the prompt ends with the encoder's own generation
/// header, followed for a continuation by the final message's data (and in thinking mode
/// the `</think>` before a continued answer) and nothing else of the encoder's, unless it
/// goes on in the raw text of an `unfinished` block of calls, which the encoder itself
/// writes only after that header; one that does not is a failure here, never sent to the
/// engine. The thinking setting renders on a continuation too: it picks the header, so it
/// must be the one the answer began under.
fn render_deepseek(
    messages: Json,
    tools: Option<Json>,
    parse_tools: bool,
    continuation: Option<ContinueField>,
    unfinished: Option<&str>,
    thinks: Option<Thinks>,
) -> Result<(Prompt, OutputConfig), ApiError> {
    let invalid = |e: eidola_engine_chat::ChatError| ApiError::invalid(e.to_string());
    let schemas = match (&tools, parse_tools) {
        (Some(tools), true) => Some(deepseek::tool_schemas(tools).map_err(invalid)?),
        _ => None,
    };
    let continuing = continuation.map(|field| field.field());
    let options = EncodeOptions {
        continue_final_message: continuing,
        ..deepseek_options(thinks)?
    };
    let input = ChatInput { messages, tools };
    if let Some(raw) = unfinished {
        let prompt = deepseek::encode_unfinished(&input, options, raw).map_err(invalid)?;
        let output = OutputConfig::deepseek_v4_1(options.thinking, schemas);
        let answer = ContinueField::Content.field();
        return Ok((prompt, output.continuing_in(Some(answer))));
    }
    let prompt = deepseek::encode(&input, options).map_err(invalid)?;
    let header = [
        deepseek::ASSISTANT_TOKEN,
        if options.thinking {
            deepseek::THINK_START
        } else {
            deepseek::THINK_END
        },
    ]
    .concat();
    // The encoder's own text after the header: none for a new turn or a continued
    // reasoning, the `</think>` that closes the reasoning before a continued answer.
    let after_header: &[&str] = match continuation {
        Some(ContinueField::Content) if options.thinking => &[deepseek::THINK_END],
        _ => &[],
    };
    let Some(continued_text) =
        ends_after_header(&prompt, &header, continuation.is_some(), after_header)
    else {
        return Err(ApiError::Internal(
            "the prompt does not open an assistant turn",
        ));
    };
    let output = OutputConfig::deepseek_v4_1(options.thinking, schemas);
    let output = match continuing {
        Some(field) => output.continuing_after(field, continued_text),
        None => output,
    };
    Ok((prompt, output))
}

/// Whether `prompt` ends with the encoder's `header`, its own text throughout, followed
/// by nothing for a new turn; for a continuation (`continued`), by the continued message:
/// request data, and the encoder's own `tags` between it, in order, each wholly its own.
/// Returns the text of the final continued field (`""` for a new turn or an empty field).
fn ends_after_header<'a>(
    prompt: &'a Prompt,
    header: &str,
    continued: bool,
    tags: &[&str],
) -> Option<&'a str> {
    let text = prompt.text();
    let mut spans = prompt.data_spans().iter().rev().peekable();
    let mut end = text.len();
    // The data written right before `end`, if any: adjacent data is one span.
    let mut skip_data = |end: &mut usize| {
        if continued && let Some(span) = spans.next_if(|span| span.end == *end) {
            *end = span.start;
        }
    };
    skip_data(&mut end);
    let tail = &text[end..];
    for tag in tags.iter().rev() {
        if !text[..end].ends_with(tag) {
            return None;
        }
        end -= tag.len();
        skip_data(&mut end);
    }
    (text[..end].ends_with(header)
        && spans
            .peek()
            .is_none_or(|data| data.end <= end - header.len()))
    .then_some(tail)
}

/// A Qwen model's template options for a request's thinking setting. One it does not
/// set leaves `enable_thinking` and `reasoning_effort` undefined, so the template's
/// defaults hold; `preserve_thinking` is always left undefined.
///
/// - **Qwen3.8**: thinking on, at its default effort (`xhigh`), and every past turn's
///   reasoning kept. Keeping it is what makes a new turn's prompt this turn's prompt and
///   output followed by more, the token prefix a client declares cached
///   (`eidola-engine-chat/AGENTS.md` → Qwen3.8 → Prefix across turns); with
///   `preserve_thinking` false the reasoning before the last user message is dropped, and
///   no later turn would extend an earlier one. A setting renders `enable_thinking`, and
///   when it reasons the effort the shared rules name (`low`, `medium` or `xhigh`).
/// - **Qwen3.5**: thinking off (its template thinks only when `enable_thinking` is true),
///   and no effort. Its template renders the reasoning only of turns after the last user
///   message, so a tool loop's next prompt extends this one and its output, and a new user
///   message's extends the user turn's first request only to its generation header, four
///   tokens before its end (`eidola-engine-chat/AGENTS.md` → Qwen3.5 → Prefix across
///   turns).
pub fn qwen_options(thinks: Option<Thinks>) -> qwen::RenderOptions {
    qwen::RenderOptions {
        add_generation_prompt: true,
        enable_thinking: enable_thinking(thinks),
        preserve_thinking: None,
        reasoning_effort: match thinks {
            Some(Thinks::On(Some(level))) => Some(level.to_string()),
            _ => None,
        },
    }
}

/// A Qwen model: its template over the request (string tool-call arguments decoded by
/// the template's own rule), opening a new assistant turn, or for a continuation going on
/// from that prompt with the final message's texts as they were sent, up to the field it
/// continues; and its output parsed in the template's format, from there. The thinking
/// setting renders on a continuation too, so it must be the one the answer began under.
fn render_qwen(
    template: &qwen::ChatTemplate,
    messages: Json,
    tools: Option<Json>,
    parse_tools: bool,
    continuation: Option<ContinueField>,
    thinks: Option<Thinks>,
) -> Result<(Prompt, OutputConfig), ApiError> {
    let invalid = |e: eidola_engine_chat::ChatError| ApiError::invalid(e.to_string());
    let schemas = if parse_tools {
        tools.as_ref().map(ToolSchemas::from_tools)
    } else {
        None
    };
    let options = qwen_options(thinks);
    let input = ChatInput { messages, tools };
    let output = match template.kind() {
        qwen::TemplateKind::Qwen3_8 => OutputConfig::qwen3_8(options.enable_thinking, schemas),
        qwen::TemplateKind::Qwen3_5 => OutputConfig::qwen3_5(options.enable_thinking, schemas),
    };
    Ok(match continuation {
        None => (
            template.render_prompt(&input, &options).map_err(invalid)?,
            output,
        ),
        Some(field) => {
            let continued = template
                .render_continued(&input, &options, field)
                .map_err(invalid)?;
            let existing = &continued.prompt.text()[continued.field];
            let output = output.continuing_after(field.field(), existing);
            (continued.prompt, output)
        }
    })
}

/// Qwen4's encoder options for a request's thinking setting: the format's request
/// defaults (`qwen4::EncodeOptions::from_request`: thinking at effort `high`, the
/// reference's default) when it sets nothing, effort `off` for no reasoning, and
/// otherwise the effort the shared rules name (`low`, `high` or `xhigh`).
/// `preserve_thinking` is always left at its default, every past turn's reasoning kept,
/// so a new turn's prompt extends the last one and its output (`eidola_engine_chat::qwen4`,
/// When the next turn extends this one).
pub fn qwen4_options(thinks: Option<Thinks>) -> Result<qwen4::EncodeOptions, ApiError> {
    let effort = match thinks {
        None => None,
        Some(Thinks::Off) => Some(qwen4::ReasoningEffort::Off),
        Some(Thinks::On(level)) => Some(
            level
                .and_then(qwen4::ReasoningEffort::level)
                .filter(|effort| effort.thinks())
                .ok_or(ApiError::Internal("an effort the encoder has no level for"))?,
        ),
    };
    Ok(qwen4::EncodeOptions {
        reasoning_effort: effort,
        ..qwen4::EncodeOptions::from_request(None, None, None).expect("the defaults are valid")
    })
}

/// Qwen4: the compiled-in encoder over the request (its tools on the first system turn),
/// opening a new assistant turn, or for a continuation ending inside the final message, at
/// the field it continues or after it in the raw text of an `unfinished` call, its texts as
/// they were sent; with the schemas its output's calls
/// are parsed by. The thinking setting renders on a continuation too, in the first system
/// turn, so it must be the one the answer began under.
fn render_qwen4(
    messages: Json,
    tools: Option<Json>,
    parse_tools: bool,
    continuation: Option<ContinueField>,
    unfinished: Option<&str>,
    thinks: Option<Thinks>,
) -> Result<(qwen4::Qwen4Prompt, Option<ToolSchemas>), ApiError> {
    let invalid = |e: eidola_engine_chat::ChatError| ApiError::invalid(e.to_string());
    let schemas = if parse_tools {
        Some(qwen4::tool_schemas(tools.as_ref()).map_err(invalid)?)
    } else {
        None
    };
    let input = ChatInput { messages, tools };
    let options = qwen4::EncodeOptions {
        continue_final_message: continuation,
        ..qwen4_options(thinks)?
    };
    let prompt = match unfinished {
        Some(raw) => qwen4::encode_unfinished(&input, &options, raw),
        None => qwen4::encode(&input, &options),
    }
    .map_err(invalid)?;
    Ok((prompt, schemas))
}

/// An answer rendered back after a question, by [`render_answer`].
pub enum RenderedAnswer {
    Text(Prompt),
    Qwen4(qwen4::Qwen4Prompt),
}

/// Renders a chat format's `messages`, which end with an answer, as a prompt of `model`'s
/// that holds the answer does, with the same `tools` and thinking setting: as an earlier
/// turn, nothing after it; or, with a `continuation`, as the last, open at the end of that
/// field, or with the raw text of an `unfinished` item after it, which is what [`prepare`]
/// renders for a request that continues it.
pub fn render_answer(
    model: &LoadedModel,
    messages: Json,
    tools: Option<Json>,
    reasoning_effort: Option<ReasoningEffort>,
    continuation: Option<ContinueField>,
    unfinished: Option<&str>,
) -> Result<RenderedAnswer, ApiError> {
    let invalid = |e: eidola_engine_chat::ChatError| ApiError::invalid(e.to_string());
    let thinking = Thinking {
        reasoning_effort,
        continuation,
    };
    let continuing = continuation.map(|field| field.field());
    let thinks = prompt_rules::thinking(model.codec().format(), thinking)
        .map_err(|refusal| ApiError::invalid(refusal.to_string()))?;
    let mut input = ChatInput { messages, tools };
    Ok(match model.codec() {
        Codec::Qwen4(_) => {
            let options = qwen4::EncodeOptions {
                add_generation_prompt: false,
                continue_final_message: continuation,
                ..qwen4_options(thinks)?
            };
            let prompt = match unfinished {
                Some(raw) => qwen4::encode_unfinished(&input, &options, raw),
                None => qwen4::encode(&input, &options),
            };
            RenderedAnswer::Qwen4(prompt.map_err(invalid)?)
        }
        Codec::Muse(_) => return Err(ApiError::Internal("an answer of items is no message")),
        Codec::Text { prompt, .. } => RenderedAnswer::Text(
            match prompt {
                TextPrompt::DeepSeek => {
                    let options = EncodeOptions {
                        continue_final_message: continuing,
                        ..deepseek_options(thinks)?
                    };
                    match unfinished {
                        Some(raw) => deepseek::encode_unfinished(&input, options, raw),
                        None => deepseek::encode(&input, options),
                    }
                }
                _ if unfinished.is_some() => return Err(NOT_TAKEN),
                TextPrompt::Mimo(template) => {
                    input.normalize_tool_call_arguments().map_err(invalid)?;
                    let options = RenderOptions {
                        add_generation_prompt: false,
                        enable_thinking: enable_thinking(thinks),
                        continue_final_message: continuing,
                    };
                    template.render_prompt(&input, options)
                }
                TextPrompt::Qwen(template) => {
                    let options = qwen::RenderOptions {
                        add_generation_prompt: false,
                        ..qwen_options(thinks)
                    };
                    match continuation {
                        None => template.render_prompt(&input, &options),
                        Some(field) => template
                            .render_continued(&input, &options, field)
                            .map(|continued| continued.prompt),
                    }
                }
            }
            .map_err(invalid)?,
        ),
    })
}

/// A per-response random hex id.
pub fn random_id(prefix: &str) -> String {
    let mut b = [0u8; 12];
    getrandom::fill(&mut b).expect("operating-system randomness unavailable");
    format!("{prefix}{}", hex::encode(b))
}

/// What one batch of engine tokens turned into.
#[derive(Debug, Default)]
pub struct Step {
    /// What a chat format's answer says.
    pub delta: ChatDelta,
    /// What an answer of items says, in order.
    pub parts: Vec<Part>,
    /// Set when the response is complete (by the engine, or by a stop sequence here).
    pub finish: Option<FinishReason>,
    /// A stop sequence matched: the caller must cancel the engine request.
    pub stopped_by_sequence: bool,
    /// The answer can no longer be continued exactly once `delta` is given out, or an
    /// ending has made it so: said once, and to be told before `delta`. What was given
    /// out before can be resumed from.
    pub not_continuable: bool,
    /// On a `length` finish, whether the response can be continued exactly from what
    /// it gave out: the same text and control tokens
    /// (`OutputParser::resumes_exactly`, `qwen4::OutputParser::resumes_exactly`), with
    /// room left to do so; `None` on any other ending.
    pub continuable: Option<bool>,
    /// On a `length` finish, the same but for whether there is room to continue: true
    /// exactly when no step has said `not_continuable`.
    pub resumes: bool,
    /// On a `length` finish, what the model had begun after everything given out: an
    /// unfinished item's raw text, to be given out last. Empty only where the item makes
    /// the answer continuable.
    pub unfinished: Option<String>,
    /// On a `length` finish, the room is what ran out: the context window's
    /// ([`Prepared::window_bound`]) or the node's KV memory.
    pub out_of_room: bool,
}

/// Turns one request's engine tokens into reasoning, text and calls.
pub struct Decoder {
    completion_tokens: u32,
    done: bool,
    window_bound: bool,
    /// A step has said [`Step::not_continuable`].
    severed: bool,
    /// What the raw text it goes on from gave out.
    opening: Step,
    reading: Reading,
}

/// How a [`Decoder`] reads its tokens.
enum Reading {
    Text(Box<TextReading>),
    Qwen4(Box<Qwen4Reading>),
    Muse(Box<muse::Reading>),
}

/// Qwen4's reading: its parser, fed ids through the stop sequences.
struct Qwen4Reading {
    parser: qwen4::OutputParser,
    tokenizer: Arc<Qwen4Tokenizer>,
    stop: TokenStopMatcher,
    /// Completion tokens the parser has read, each counted toward the reasoning by
    /// the parser's state as it reached it. The rest (held back, cut by a match, the
    /// ending EOS) end the output, so they count by the state it ends in.
    parsed: u32,
    /// The tokens spent reasoning.
    reasoning: u32,
}

/// The text formats' reading: detokenizer, stop sequences, parser.
struct TextReading {
    tokenizer: Arc<Tokenizer>,
    detok: Detokenizer,
    stop: StopMatcher,
    parser: OutputParser,
    /// Bytes of text the detokenizer has given out, after the raw text it goes on from.
    decoded: usize,
    /// Counts the tokens spent reasoning, placed by the text each completed.
    reasoning: ReasoningTokens,
}

const NOT_TAKEN: ApiError = ApiError::Internal("the format takes no unfinished item");
pub(crate) const UNKNOWN_TOKEN: ApiError =
    ApiError::Internal("the engine produced an unknown token");

impl Decoder {
    /// A decoder of `output`'s kind, ending the response at the first of `stop`
    /// (module docs, Stop sequences).
    ///
    /// `model` is the one served, which a bare [`OutputConfig`] takes its tokenizer from
    /// ([`IntoDecoding`]).
    pub fn new(
        model: Arc<LoadedModel>,
        output: impl IntoDecoding,
        stop: Vec<String>,
        call_prefix: String,
    ) -> Self {
        let ids = PrefixedCallIds(call_prefix);
        let mut opening = Step::default();
        let reading = match output.into_decoding(&model) {
            Decoding::Qwen4 {
                tokenizer,
                thinks,
                tools,
            } => Reading::Qwen4(Box::new(Qwen4Reading {
                parser: qwen4::OutputParser::new(&tokenizer, thinks, tools, ids)
                    .expect("the pinned tokenizer has every control token"),
                tokenizer,
                stop: TokenStopMatcher::new(stop),
                parsed: 0,
                reasoning: 0,
            })),
            Decoding::Muse {
                tokenizer,
                begun,
                tools,
            } => {
                let mut reading = muse::Reading::new(tokenizer, begun, tools, stop, ids);
                opening.parts = reading.opening();
                Reading::Muse(Box::new(reading))
            }
            Decoding::Text { tokenizer, output } => Reading::Text(Box::new(TextReading {
                tokenizer,
                decoded: 0,
                reasoning: ReasoningTokens::default(),
                detok: Detokenizer::new(true),
                stop: StopMatcher::new(stop),
                parser: OutputParser::of_tokens(output, ids),
            })),
        };
        Decoder {
            completion_tokens: 0,
            done: false,
            window_bound: false,
            severed: false,
            opening,
            reading,
        }
    }

    /// The answer goes on from `resumed`, which is read before anything new.
    pub fn resuming(mut self, resumed: Option<Resumed>) -> Self {
        if let Some(Resumed { raw, after_calls }) = resumed {
            self.opening.delta = match &mut self.reading {
                Reading::Text(text) => {
                    text.decoded = raw.len();
                    text.parser.resume(&raw, after_calls)
                }
                Reading::Qwen4(qwen4) => qwen4.parser.resume(&raw, after_calls),
                // Its `Begun` has the raw text.
                Reading::Muse(_) => return self,
            };
        }
        self
    }

    /// What the answer starts with, before its first step: of an unfinished item that is
    /// no beginning of a call, the text it is.
    pub fn opening(&mut self) -> Step {
        std::mem::take(&mut self.opening)
    }

    /// Whether the engine's limit for this request is the context window's room
    /// ([`Prepared::window_bound`]): a `length` ending there is reported not
    /// continuable, since no room is left for a continuation.
    pub fn window_bound(mut self, bound: bool) -> Self {
        self.window_bound = bound;
        self
    }

    /// The response is to end early, short of the engine's limit (the node's drain): a
    /// `length` ending there leaves the window's room, so the window does not decide
    /// whether it is continuable.
    pub fn cut_short(&mut self) {
        self.window_bound = false;
    }

    /// Whether the answer cannot be continued whatever it says, read before the first
    /// step: the one the request continues is itself no text that comes back. Said once,
    /// here or by a step.
    pub fn starts_severed(&mut self) -> bool {
        let severed = self.reading.is_severed();
        severed && !std::mem::replace(&mut self.severed, severed)
    }

    /// Completion tokens consumed so far (through the token that completed a stop
    /// sequence, if one did).
    pub fn completion_tokens(&self) -> u32 {
        self.completion_tokens
    }

    /// Of [`Self::completion_tokens`], those sampled inside the reasoning: its
    /// delimiters included, never a token of the answer or of a tool call
    /// (`eidola_engine_chat::reasoning::ReasoningTokens` for text formats,
    /// `qwen4::OutputParser::in_reasoning` for Qwen4,
    /// `muse::OutputParser::reasoning_tokens` for Muse). Every token when the
    /// output ends inside the reasoning. While the response runs, a token whose
    /// text is held back undecided (a possible delimiter, a possible stop
    /// sequence) is counted once decided; the count is exact once finished.
    /// Informational: nothing prices from it.
    pub fn reasoning_tokens(&self) -> u32 {
        match &self.reading {
            Reading::Text(text) => text.reasoning.count(),
            Reading::Qwen4(qwen4) => qwen4.reasoning,
            Reading::Muse(muse) => muse.reasoning_tokens(),
        }
    }

    /// Feeds one engine event's tokens and finish.
    pub fn push(&mut self, tokens: &[u32], finish: Option<EngineFinish>) -> Result<Step, ApiError> {
        if self.done {
            return Ok(Step::default());
        }
        let completion_tokens = &mut self.completion_tokens;
        let mut step = match &mut self.reading {
            Reading::Text(text) => text.push(completion_tokens, tokens, finish)?,
            Reading::Qwen4(qwen4) => qwen4.push(completion_tokens, tokens, finish)?,
            Reading::Muse(muse) => muse.push(completion_tokens, tokens, finish)?,
        };
        let severed = self.reading.is_severed();
        step.not_continuable = severed && !std::mem::replace(&mut self.severed, severed);
        if step.finish == Some(FinishReason::Length) {
            step.resumes = self.reading.resumes_exactly();
            step.out_of_room = self.window_bound || finish == Some(EngineFinish::KvExhausted);
            step.continuable = Some(step.resumes && !step.out_of_room);
            step.unfinished = self
                .reading
                .unfinished()
                .filter(|raw| !raw.is_empty() || step.continuable == Some(true))
                .map(str::to_string);
        }
        self.done = step.finish.is_some();
        Ok(step)
    }
}

impl Reading {
    fn is_severed(&self) -> bool {
        match self {
            Reading::Text(text) => text.parser.is_severed(),
            Reading::Qwen4(qwen4) => qwen4.parser.is_severed(),
            Reading::Muse(muse) => muse.is_severed(),
        }
    }

    /// After an ending at a length: whether it can be continued.
    fn resumes_exactly(&self) -> bool {
        match self {
            Reading::Text(text) => text.parser.resumes_exactly(),
            Reading::Qwen4(qwen4) => qwen4.parser.resumes_exactly(),
            Reading::Muse(muse) => muse.resumes_exactly(),
        }
    }

    /// After an ending at a length: what was begun and not given out.
    fn unfinished(&self) -> Option<&str> {
        match self {
            Reading::Text(text) => text.parser.unfinished(),
            Reading::Qwen4(qwen4) => qwen4.parser.unfinished(),
            Reading::Muse(muse) => muse.unfinished(),
        }
    }
}

/// The parser's ending for the engine's.
pub(crate) fn finish_cause(f: EngineFinish) -> Result<StopCause, ApiError> {
    Ok(match f {
        EngineFinish::Stop => StopCause::EndOfSequence,
        // Out of KV memory reads as `length` on the wire, never continuable: a
        // continuation's prompt is these same tokens and needs at least the memory this
        // one ran out of.
        EngineFinish::Length | EngineFinish::KvExhausted => StopCause::MaxTokens,
        EngineFinish::Cancelled => {
            return Err(ApiError::Internal("the request was cancelled"));
        }
        // Answered before the response opens (`http`), never as a stream's end.
        EngineFinish::CachedPrefixMissing => {
            return Err(ApiError::DeclaredPrefix(DeclaredPrefixRefusal::Missing));
        }
    })
}

impl Qwen4Reading {
    /// Parses one id.
    fn parse(&mut self, id: u32) -> Result<ChatDelta, ApiError> {
        self.reasoning += u32::from(self.parser.in_reasoning());
        self.parsed += 1;
        self.parser
            .push_token(&self.tokenizer, id)
            .map_err(|_| UNKNOWN_TOKEN)
    }

    fn push(
        &mut self,
        completion_tokens: &mut u32,
        tokens: &[u32],
        finish: Option<EngineFinish>,
    ) -> Result<Step, ApiError> {
        let tokenizer = self.tokenizer.clone();
        let mut step = Step::default();
        let mut ending = None;
        for (i, &t) in tokens.iter().enumerate() {
            *completion_tokens += 1;
            // The EOS that ends the response is not output.
            let last = i + 1 == tokens.len();
            if last && finish == Some(EngineFinish::Stop) && tokenizer.is_eos(t) {
                break;
            }
            let bytes = tokenizer.token_bytes(t).ok_or(UNKNOWN_TOKEN)?;
            let released = self.stop.push(t, bytes);
            for id in released.ids {
                append(&mut step.delta, self.parse(id)?);
            }
            if let Some((id, len)) = released.partial {
                let bytes = tokenizer.token_bytes(id).ok_or(UNKNOWN_TOKEN)?;
                if tokenizer.is_special(id) {
                    self.parser.sever();
                }
                append(&mut step.delta, self.parser.push_text_bytes(&bytes[..len]));
            }
            if released.matched {
                ending = Some(StopCause::StopSequence);
                break;
            }
        }
        if ending.is_none()
            && let Some(f) = finish
        {
            ending = Some(finish_cause(f)?);
            // Held back as a possible stop's beginning, and none came. A resumed
            // request's matcher starts with nothing held and would miss one spanning
            // the cut.
            let held = self.stop.flush();
            if !held.is_empty() {
                self.parser.sever();
            }
            for id in held {
                append(&mut step.delta, self.parse(id)?);
            }
        }
        if let Some(cause) = ending {
            if self.parser.in_reasoning() {
                self.reasoning += *completion_tokens - self.parsed;
            }
            let (tail, reason) = self.parser.finish(cause);
            append(&mut step.delta, tail);
            step.stopped_by_sequence = cause == StopCause::StopSequence;
            step.finish = Some(reason);
        }
        Ok(step)
    }
}

impl TextReading {
    fn push(
        &mut self,
        completion_tokens: &mut u32,
        tokens: &[u32],
        finish: Option<EngineFinish>,
    ) -> Result<Step, ApiError> {
        let mut step = Step::default();
        for (i, &t) in tokens.iter().enumerate() {
            *completion_tokens += 1;
            // The EOS that ends the response is not text (it is usually special anyway).
            let last = i + 1 == tokens.len();
            if last && finish == Some(EngineFinish::Stop) && self.tokenizer.is_eos(t) {
                self.reasoning.sampled(self.decoded..self.decoded);
                break;
            }
            let text = self
                .detok
                .push(&self.tokenizer, t)
                .map_err(|_| UNKNOWN_TOKEN)?;
            self.reasoning
                .sampled(self.decoded..self.decoded + text.len());
            if self.detok.is_lossy() {
                // Invalid UTF-8 became U+FFFD: the text is not the bytes sampled,
                // wherever in the stream that happened.
                self.parser.sever();
            }
            self.decoded += text.len();
            if self.tokenizer.is_special(t) {
                // The text does not show it, so nothing given out can render it back.
                self.parser.sever();
            } else if self.tokenizer.is_added(t) {
                // An added token's text is whole characters, so it ends the text
                // this push gave out.
                let len = self.tokenizer.token_bytes(t).map_or(0, <[u8]>::len);
                self.parser.added_token(self.decoded - len..self.decoded);
            }
            let (released, matched) = self.stop.push(&text);
            append(&mut step.delta, self.parser.push_text(&released));
            if matched {
                let (tail, reason) = self.parser.finish(StopCause::StopSequence);
                append(&mut step.delta, tail);
                self.reasoning.finish(self.parser.reasoning_extent());
                step.finish = Some(reason);
                step.stopped_by_sequence = true;
                return Ok(step);
            }
        }
        self.reasoning.settle(self.parser.reasoning_extent());
        if let Some(f) = finish {
            let cause = finish_cause(f)?;
            let rest = self.detok.finish();
            if self.detok.is_lossy() {
                // Lossy anywhere, a final character left incomplete included.
                self.parser.sever();
            }
            let (released, matched) = self.stop.push(&rest);
            append(&mut step.delta, self.parser.push_text(&released));
            let cause = if matched {
                StopCause::StopSequence
            } else {
                let held = self.stop.flush();
                // A possible partial stop sequence, given out as text: a resumed
                // request's matcher starts with nothing held and would miss one
                // spanning the cut.
                if !held.is_empty() {
                    self.parser.sever();
                }
                append(&mut step.delta, self.parser.push_text(&held));
                cause
            };
            let (tail, reason) = self.parser.finish(cause);
            append(&mut step.delta, tail);
            self.reasoning.finish(self.parser.reasoning_extent());
            step.finish = Some(reason);
        }
        Ok(step)
    }
}

fn append(into: &mut ChatDelta, d: ChatDelta) {
    into.reasoning_content.push_str(&d.reasoning_content);
    into.content.push_str(&d.content);
    into.tool_calls.extend(d.tool_calls);
}

/// Stop-sequence matching over streamed text.
///
/// Each stop sequence runs a KMP automaton over the text's bytes, whose state is the
/// length of the longest suffix of the text so far that is a prefix of that sequence.
/// Only that much is held back (the largest state over the sequences, which always starts
/// on a character boundary because the sequences are UTF-8); everything before it is
/// released at once, so text that cannot begin a stop sequence is never delayed, and the
/// work is linear in the text (times the at most four sequences) however long a sequence
/// is. The first occurrence to complete wins: the text before it is released, and the
/// sequence and everything after it are dropped (as OpenAI's APIs do: the stop sequence is
/// not part of the output).
#[derive(Debug, Default)]
pub struct StopMatcher {
    stops: Automata,
    /// Text not yet released: always a prefix of some sequence (the longest state).
    pending: String,
    matched: bool,
}

/// The stop sequences' automata over one stream of bytes.
#[derive(Debug, Default)]
struct Automata(Vec<Kmp>);

impl Automata {
    /// Empty sequences are skipped (the request validation refuses them).
    fn new(stops: &[String]) -> Self {
        Automata(
            stops
                .iter()
                .filter(|s| !s.is_empty())
                .map(|s| Kmp::new(s))
                .collect(),
        )
    }

    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Feeds `bytes` up to the first byte that completes a sequence: the offset in
    /// `bytes` just past that byte and the length of the sequence (with several
    /// completing on the same byte, the longest, which started first).
    fn feed(&mut self, bytes: &[u8]) -> Option<(usize, usize)> {
        for (i, &b) in bytes.iter().enumerate() {
            let mut hit = None;
            for stop in &mut self.0 {
                if stop.step(b) {
                    hit = hit.max(Some(stop.pattern.len()));
                }
            }
            if let Some(len) = hit {
                return Some((i + 1, len));
            }
        }
        None
    }

    /// The length of the longest suffix of the stream that begins a sequence: what
    /// must be held back.
    fn held(&self) -> usize {
        self.0.iter().map(|s| s.state).max().unwrap_or(0)
    }
}

#[derive(Debug)]
struct Kmp {
    pattern: Vec<u8>,
    /// `fail[i]`: length of the longest proper border of `pattern[..=i]`.
    fail: Vec<usize>,
    state: usize,
}

impl Kmp {
    fn new(pattern: &str) -> Self {
        let p = pattern.as_bytes().to_vec();
        let mut fail = vec![0; p.len()];
        let mut k = 0;
        for i in 1..p.len() {
            while k > 0 && p[i] != p[k] {
                k = fail[k - 1];
            }
            if p[i] == p[k] {
                k += 1;
            }
            fail[i] = k;
        }
        Kmp {
            pattern: p,
            fail,
            state: 0,
        }
    }

    /// Feeds one byte; true when the whole pattern has just matched.
    fn step(&mut self, b: u8) -> bool {
        if self.state == self.pattern.len() {
            self.state = self.fail[self.state - 1];
        }
        while self.state > 0 && self.pattern[self.state] != b {
            self.state = self.fail[self.state - 1];
        }
        if self.pattern[self.state] == b {
            self.state += 1;
        }
        self.state == self.pattern.len()
    }
}

impl StopMatcher {
    /// `stops` must be non-empty strings (the request validation guarantees it).
    pub fn new(stops: Vec<String>) -> Self {
        StopMatcher {
            stops: Automata::new(&stops),
            pending: String::new(),
            matched: false,
        }
    }

    /// Adds text; returns the text now safe to release and whether a stop sequence
    /// matched.
    pub fn push(&mut self, text: &str) -> (String, bool) {
        if self.matched {
            return (String::new(), true);
        }
        if self.stops.is_empty() {
            return (text.to_string(), false);
        }
        if let Some((end, len)) = self.stops.feed(text.as_bytes()) {
            let start = self.pending.len() + end - len;
            // `end` ends a character: the match's last byte ends one, since the
            // sequence is UTF-8. `start` begins one, likewise.
            self.pending.push_str(&text[..end]);
            let mut out = std::mem::take(&mut self.pending);
            out.truncate(start);
            self.matched = true;
            return (out, true);
        }
        self.pending.push_str(text);
        let hold = self.stops.held();
        let cut = self.pending.len() - hold;
        let out = self.pending[..cut].to_string();
        self.pending.drain(..cut);
        (out, false)
    }

    /// Releases whatever is held back (the response ended without a match).
    pub fn flush(&mut self) -> String {
        std::mem::take(&mut self.pending)
    }
}

/// Stop-sequence matching over generated ids, for an output parsed from ids (Qwen4).
///
/// The stream matched is the ids' bytes, a control token's being its name: the text the
/// model writes, tags included, as a text format's decoded text shows them. Matching is
/// [`StopMatcher`]'s, over bytes; ids are held back while their bytes could be the
/// beginning of a sequence and released whole once they cannot. A match that starts
/// inside an id releases that id's bytes before it ([`Released::partial`]), which the
/// parser reads as text, whatever the id. A sequence is UTF-8, so its first byte never
/// continues a character: it matches the bytes the model wrote, and never a U+FFFD that
/// decoding puts in place of invalid ones.
#[derive(Debug, Default)]
pub struct TokenStopMatcher {
    stops: Automata,
    /// Ids not yet released, with their bytes' lengths: together at least the held
    /// suffix of the stream.
    pending: std::collections::VecDeque<(u32, usize)>,
    /// The pending ids' bytes.
    pending_len: usize,
    matched: bool,
}

/// What [`TokenStopMatcher::push`] lets through.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Released {
    /// Ids now safe to parse, in order.
    pub ids: Vec<u32>,
    /// On a match that starts inside an id: that id, and how many of its leading bytes
    /// come before the match. They follow [`Self::ids`].
    pub partial: Option<(u32, usize)>,
    /// A stop sequence matched: nothing more is released.
    pub matched: bool,
}

impl TokenStopMatcher {
    pub fn new(stops: Vec<String>) -> Self {
        TokenStopMatcher {
            stops: Automata::new(&stops),
            ..TokenStopMatcher::default()
        }
    }

    /// Adds the id `id`, whose bytes are `bytes`.
    pub fn push(&mut self, id: u32, bytes: &[u8]) -> Released {
        if self.matched {
            return Released {
                matched: true,
                ..Released::default()
            };
        }
        if self.stops.is_empty() {
            return Released {
                ids: vec![id],
                ..Released::default()
            };
        }
        let hit = self.stops.feed(bytes);
        self.pending.push_back((id, bytes.len()));
        self.pending_len += bytes.len();
        let mut out = Released::default();
        match hit {
            Some((end, len)) => {
                // Where the match starts in the pending bytes: within them, since they
                // hold at least the suffix that began it.
                let start = self.pending_len - bytes.len() + end - len;
                let mut at = 0;
                for (id, n) in self.pending.drain(..) {
                    if at + n <= start {
                        out.ids.push(id);
                    } else if at < start {
                        out.partial = Some((id, start - at));
                    }
                    at += n;
                }
                self.pending_len = 0;
                self.matched = true;
                out.matched = true;
            }
            None => {
                let held = self.stops.held();
                while let Some(&(id, n)) = self.pending.front() {
                    if self.pending_len - n < held {
                        break;
                    }
                    self.pending.pop_front();
                    self.pending_len -= n;
                    out.ids.push(id);
                }
            }
        }
        out
    }

    /// Releases every id held back (the response ended without a match).
    pub fn flush(&mut self) -> Vec<u32> {
        self.pending_len = 0;
        self.pending.drain(..).map(|(id, _)| id).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(stops: &[&str], chunks: &[&str]) -> (String, bool) {
        let mut m = StopMatcher::new(stops.iter().map(|s| s.to_string()).collect());
        let mut out = String::new();
        for c in chunks {
            let (r, hit) = m.push(c);
            out.push_str(&r);
            if hit {
                return (out, true);
            }
        }
        out.push_str(&m.flush());
        (out, false)
    }

    #[test]
    fn matches_across_chunks_and_drops_the_sequence() {
        assert_eq!(
            run(&["END"], &["abc E", "N", "Dxyz"]),
            ("abc ".into(), true)
        );
        assert_eq!(run(&["END"], &["abc EN"]), ("abc EN".into(), false));
        assert_eq!(run(&["xy", "b"], &["abxy"]), ("a".into(), true));
        assert_eq!(run(&[], &["a", "b"]), ("ab".into(), false));
    }

    /// Naive reference: the earliest-ending occurrence (ties to the longest).
    fn naive(stops: &[&str], text: &str) -> (String, bool) {
        let mut best: Option<(usize, usize)> = None; // (end, start)
        for s in stops {
            if let Some(at) = text.find(s) {
                let cand = (at + s.len(), at);
                best = Some(match best {
                    Some(b) if (b.0, b.1) <= (cand.0, cand.1) => b,
                    _ => cand,
                });
            }
        }
        match best {
            Some((_, start)) => (text[..start].to_string(), true),
            None => (text.to_string(), false),
        }
    }

    #[test]
    fn matches_the_naive_rule_on_every_split() {
        let mut rng = 0x1234_5678u64;
        let mut next = || {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (rng >> 33) as usize
        };
        let alphabet = ['a', 'b', 'é'];
        for _ in 0..3000 {
            let word = |n: usize, next: &mut dyn FnMut() -> usize| -> String {
                (0..n).map(|_| alphabet[next() % 3]).collect()
            };
            let n_stops = 1 + next() % 3;
            let stops: Vec<String> = (0..n_stops)
                .map(|_| {
                    let n = 1 + next() % 4;
                    word(n, &mut next)
                })
                .collect();
            let n_text = next() % 14;
            let text = word(n_text, &mut next);
            let refs: Vec<&str> = stops.iter().map(String::as_str).collect();
            // Split at random character boundaries.
            let bounds: Vec<usize> = text
                .char_indices()
                .map(|(i, _)| i)
                .chain([text.len()])
                .collect();
            let mut chunks = Vec::new();
            let mut last = 0;
            for &b in &bounds[1..] {
                if next() % 2 == 0 || b == text.len() {
                    chunks.push(&text[last..b]);
                    last = b;
                }
            }
            assert_eq!(
                run(&refs, &chunks),
                naive(&refs, &text),
                "{stops:?} {chunks:?}"
            );
        }
    }

    #[test]
    fn releases_text_that_cannot_begin_a_stop() {
        let big = "Z".repeat(10_000);
        let mut m = StopMatcher::new(vec![big.clone()]);
        assert_eq!(m.push("hello "), ("hello ".to_string(), false));
        assert_eq!(
            m.push("ZZ"),
            (String::new(), false),
            "a possible start is held"
        );
        assert_eq!(
            m.push("y"),
            ("ZZy".to_string(), false),
            "and released when it cannot be"
        );
        // A long run of a stop's prefix is held only as long as it could still match.
        let (r, hit) = m.push(&big[..9_999]);
        assert!(r.is_empty() && !hit);
        let (r, hit) = m.push("Z!");
        assert!(hit);
        assert!(r.is_empty());
    }

    /// The ids `tokens` (each a byte string) through a [`TokenStopMatcher`], pushed one
    /// at a time: the bytes of the ids released, then of any partial id, and whether a
    /// sequence matched.
    fn run_ids(stops: &[&str], tokens: &[&[u8]]) -> (Vec<u8>, bool) {
        let mut m = TokenStopMatcher::new(stops.iter().map(|s| s.to_string()).collect());
        let mut out = Vec::new();
        for (id, bytes) in tokens.iter().enumerate() {
            let r = m.push(id as u32, bytes);
            for released in r.ids {
                out.extend_from_slice(tokens[released as usize]);
            }
            if let Some((partial, len)) = r.partial {
                out.extend_from_slice(&tokens[partial as usize][..len]);
            }
            if r.matched {
                assert_eq!(
                    m.push(99, b"more"),
                    Released {
                        matched: true,
                        ..Released::default()
                    }
                );
                return (out, true);
            }
        }
        for released in m.flush() {
            out.extend_from_slice(tokens[released as usize]);
        }
        (out, false)
    }

    /// Over ids, the matcher is the text rule on their bytes: the bytes released are
    /// the stream up to the first match, wherever ids split it, a match starting inside
    /// an id included.
    #[test]
    fn ids_match_the_naive_rule_over_their_bytes() {
        let mut rng = 0x9e37_79b9u64;
        let mut next = || {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (rng >> 33) as usize
        };
        // Pieces an id can be: one character, several, a control token's name, and
        // the halves of a two-byte character.
        let pieces: [&[u8]; 8] = [
            b"a",
            b"b",
            b"ab",
            b"<t>",
            "é".as_bytes(),
            b"\xc3",
            b"\xa9",
            b"ba",
        ];
        let alphabet = ['a', 'b', 'é', '<', 't', '>'];
        for _ in 0..5000 {
            let n = next() % 10;
            let tokens: Vec<&[u8]> = (0..n).map(|_| pieces[next() % pieces.len()]).collect();
            let stops: Vec<String> = (0..1 + next() % 3)
                .map(|_| {
                    (0..1 + next() % 4)
                        .map(|_| alphabet[next() % alphabet.len()])
                        .collect()
                })
                .collect();
            let refs: Vec<&str> = stops.iter().map(String::as_str).collect();
            let stream = tokens.concat();
            // The earliest-ending occurrence (ties to the longest), over bytes.
            let mut best: Option<(usize, usize)> = None;
            for s in &stops {
                let s = s.as_bytes();
                if let Some(at) = stream.windows(s.len()).position(|w| w == s) {
                    let cand = (at + s.len(), at);
                    best = Some(best.map_or(cand, |b| b.min(cand)));
                }
            }
            let expected = match best {
                Some((_, start)) => (stream[..start].to_vec(), true),
                None => (stream.clone(), false),
            };
            assert_eq!(run_ids(&refs, &tokens), expected, "{stops:?} {tokens:?}");
        }
    }

    /// An id is held back only while its bytes could begin a sequence: one that cannot
    /// is released as it arrives, and one that could is released once the stream departs
    /// from every sequence.
    #[test]
    fn ids_that_cannot_begin_a_stop_are_released_at_once() {
        let mut m = TokenStopMatcher::new(vec!["</think>".into()]);
        assert_eq!(m.push(1, b"hello").ids, [1]);
        assert!(m.push(2, b" <").ids.is_empty(), "a possible start is held");
        assert!(m.push(3, b"/th").ids.is_empty());
        assert_eq!(
            m.push(4, b"ing").ids,
            [2, 3, 4],
            "released when it cannot be"
        );
        // The id whose last byte could begin one is held with everything after it.
        assert_eq!(m.push(5, b"x <").ids, Vec::<u32>::new());
        assert_eq!(m.push(6, b"/think").ids, Vec::<u32>::new());
        let r = m.push(7, b">tail");
        assert_eq!(r.ids, Vec::<u32>::new());
        assert_eq!(r.partial, Some((5, 2)), "the match starts inside id 5");
        assert!(r.matched);
        // Without stop sequences every id passes straight through; empty ones are
        // skipped, and a repeated one is the same sequence.
        for stops in [vec![], vec![String::new()]] {
            let mut m = TokenStopMatcher::new(stops);
            assert_eq!(m.push(1, b"<").ids, [1]);
        }
        let mut m = TokenStopMatcher::new(vec!["ab".into(), "ab".into()]);
        assert!(m.push(1, b"xa").ids.is_empty());
        let r = m.push(2, b"b");
        assert_eq!((r.partial, r.matched), (Some((1, 1)), true));
    }

    #[test]
    fn holds_back_on_character_boundaries() {
        let mut m = StopMatcher::new(vec!["ééé".into()]);
        let (r, hit) = m.push("aéé");
        assert!(!hit);
        assert!(r.is_empty() || "aéé".starts_with(&r));
        let (r2, hit) = m.push("é!");
        assert!(hit);
        assert_eq!(format!("{r}{r2}"), "a");
    }
}
