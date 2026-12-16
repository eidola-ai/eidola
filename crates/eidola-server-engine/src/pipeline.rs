//! From a validated request to engine tokens, and from engine tokens to OpenAI output.
//!
//! In: the chat crate renders the prompt in the served model's format (MiMo-V2.6 and
//! Qwen3.8 and Qwen3.5: the model's own template; DeepSeek-V4.1 and Qwen4: the compiled-in
//! encoder; byte-exact to the reference every way), tokenizes it (request data never as a control token), and the
//! request becomes an engine [`Request`] with checked
//! [`SamplingParams`] and a [`CacheScope`]: the client's key turned into its lineage (the
//! engine salt and the idle-KV key, by the per-boot HMAC) and dropped, or
//! [`CacheScope::Private`] without one.
//!
//! Out: engine tokens go through the chat crate's streaming detokenizer, then the stop
//! sequences (applied here, to the decoded text, since the core leaves them to its
//! caller), then the reasoning and tool-call parsers ([`OutputParser::push_text`]).
//! Qwen4's tokens go to its own parser as ids (`qwen4::OutputParser`), which splits at
//! the control tokens' ids; its requests carry no stop sequences.

use std::ops::Range;
use std::sync::Arc;

use eidola_common::engine_protocol::ContinueField;
use eidola_common::engine_protocol::DeclaredPrefixRefusal;
use eidola_common::engine_protocol::MAX_COMPLETION_TOKENS;
use eidola_engine::engine::{CacheScope, FinishReason as EngineFinish, Request, RequestId};
use eidola_engine::sampling::SamplingParams;
use eidola_engine::secret::SaltDeriver;
use eidola_engine_chat::deepseek::{self, EncodeOptions};
use eidola_engine_chat::json::Json;
use eidola_engine_chat::mimo::RenderOptions;
use eidola_engine_chat::qwen;
use eidola_engine_chat::qwen4::{self, Qwen4Tokenizer};
use eidola_engine_chat::{
    ChatDelta, ChatInput, Detokenizer, FinishReason, OutputConfig, OutputParser, PrefixedCallIds,
    Prompt, StopCause, ToolSchemas,
};

use crate::api::ValidRequest;
use crate::error::ApiError;
use crate::model::{LoadedModel, Served};

/// How a response's tokens are read.
#[derive(Debug)]
pub enum Decoding {
    /// Decoded to text, through the stop sequences, into the format's text parser.
    Text(OutputConfig),
    /// Qwen4: into its parser as ids, reasoning first when the prompt left the think
    /// block open (`thinks`), calls of the request's `tools` parsed.
    Qwen4 {
        thinks: bool,
        tools: Option<ToolSchemas>,
    },
}

/// The engine request for `req`, plus what the output side needs.
pub struct Prepared {
    pub request: Request,
    pub prompt_tokens: u32,
    pub output: Decoding,
    pub stop: Vec<String>,
    /// The completion limit is the room left in the context window rather than the
    /// request's own `max_completion_tokens` or the node's `MAX_COMPLETION_TOKENS`: an
    /// ending there leaves no room for a continuation's prompt, so it is never reported
    /// continuable.
    pub window_bound: bool,
    /// The request declares a cached prefix: the engine admits or refuses it before
    /// anything is computed, and its response is opened only once it has been admitted.
    pub declared: bool,
}

/// Renders, tokenizes and builds the engine request. CPU work: run it off the async
/// runtime.
pub fn prepare(
    model: &LoadedModel,
    salts: &SaltDeriver,
    max_model_len: u32,
    id: RequestId,
    req: ValidRequest,
) -> Result<Prepared, ApiError> {
    let ValidRequest {
        messages,
        tools,
        parse_tools,
        max_completion_tokens,
        temperature,
        top_p,
        stop,
        cache_key,
        continuation,
        cached_prefix,
        ..
    } = req;
    let defaults = model.defaults();
    let sampling = SamplingParams::new(
        temperature.unwrap_or(defaults.temperature),
        defaults.top_k,
        top_p.unwrap_or(defaults.top_p),
        0.0,
        random_seed(),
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
    if !stop.is_empty() && !model.architecture().takes_stop_sequences() {
        return Err(ApiError::invalid(
            "this model takes no stop sequences: its output is parsed from token ids",
        ));
    }
    if continuation.is_some() && !model.architecture().continues_messages() {
        return Err(ApiError::invalid(
            "this model's format cannot continue a message: its answers are never continuable",
        ));
    }
    if !model.architecture().takes_later_system_messages() && has_later_system(&messages) {
        return Err(ApiError::invalid(
            "this model takes a system message only first: merge the instruction into the \
             leading system message",
        ));
    }
    if model.architecture().needs_a_user_query() && !has_user_query(&messages) {
        return Err(ApiError::invalid(
            "this model answers a user's query: send a user message that is not a tool \
             response",
        ));
    }
    // Qwen4's prompts report the spans earlier turns generated, which an engine that
    // chunks prompt spans runs serially (`eidola_engine::span`).
    let (tokens, generated_spans, output) = match model.served() {
        Served::Qwen4 { tokenizer, .. } => {
            let (prompt, output) = render_qwen4(messages, tools, parse_tools)?;
            match tokenizer
                .encode_prompt_spans(&prompt, limit)
                .map_err(invalid)?
            {
                Some((tokens, spans)) => (Some(tokens), spans, output),
                None => (None, Vec::new(), output),
            }
        }
        served => {
            let (prompt, output) = match served {
                Served::Mimo { template, .. } => {
                    render_mimo(template, messages, tools, parse_tools, continuation)?
                }
                Served::DeepSeek { .. } => render_deepseek(messages, tools, parse_tools)?,
                Served::Qwen { template, .. } => {
                    render_qwen(template, messages, tools, parse_tools)?
                }
                Served::Qwen4 { .. } => unreachable!("matched above"),
            };
            let tokens = model
                .tokenizer()
                .encode_prompt_with_limit(&prompt, limit)
                .map_err(invalid)?;
            (tokens, Vec::new(), Decoding::Text(output))
        }
    };
    // The window refusal precedes any cached-prefix budget refusal. A caller
    // cannot make this prompt fit by retrying without its declaration.
    let tokens = tokens
        .ok_or_else(|| ApiError::ContextLengthExceeded(format!(
            "the prompt needs at least {max_model_len} tokens; this model's limit is {max_model_len} including at least one completion token"
        )))?;
    let prompt_tokens = tokens.len() as u32;
    // The declaration prices the prompt at `cached_tokens + new_tokens` at most: a longer
    // one is refused here, before the engine sees it.
    if cached_prefix.is_some_and(|p| u64::from(prompt_tokens) > p.prompt_limit()) {
        return Err(ApiError::DeclaredPrefix(DeclaredPrefixRefusal::OverBudget));
    }
    let room = max_model_len - prompt_tokens;
    // A request asking for more than a node generates, or for no limit, is given that.
    let limit = max_completion_tokens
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
        },
        prompt_tokens,
        output,
        stop,
        window_bound,
        declared: cached_prefix.is_some(),
    })
}

/// MiMo-V2.6: the model's template over the request, history tool-call arguments
/// normalized first; a continuation's prompt ends inside the final message, at the field
/// it continues, and its output is parsed from there.
fn render_mimo(
    template: &eidola_engine_chat::mimo::ChatTemplate,
    messages: Json,
    tools: Option<Json>,
    parse_tools: bool,
    continuation: Option<ContinueField>,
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
        enable_thinking: None,
        continue_final_message: continuing,
    };
    let prompt = template
        .render_prompt(&input, options)
        .map_err(|e| ApiError::invalid(e.to_string()))?;
    let output = OutputConfig::new(options.enable_thinking, schemas).continuing_in(continuing);
    Ok((prompt, output))
}

/// Whether a `system` message follows the first message
/// (`Architecture::takes_later_system_messages`).
fn has_later_system(messages: &Json) -> bool {
    let Json::Array(messages) = messages else {
        return false;
    };
    messages.iter().skip(1).any(|message| match message {
        Json::Object(members) => members.iter().any(|(key, value)| {
            key == "role" && matches!(value, Json::Str(role) if role == "system")
        }),
        _ => false,
    })
}

/// Whether a `user` message is a query rather than a tool response
/// (`Architecture::needs_a_user_query`), its content read as the templates
/// read it: a string, or its text parts joined.
fn has_user_query(messages: &Json) -> bool {
    fn member<'a>(members: &'a [(String, Json)], name: &str) -> Option<&'a Json> {
        members
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value)
    }
    let Json::Array(messages) = messages else {
        return false;
    };
    messages.iter().any(|message| {
        let Json::Object(members) = message else {
            return false;
        };
        if !matches!(member(members, "role"), Some(Json::Str(role)) if role == "user") {
            return false;
        }
        let text: std::borrow::Cow<'_, str> = match member(members, "content") {
            Some(Json::Str(text)) => text.into(),
            Some(Json::Array(parts)) => parts
                .iter()
                .filter_map(|part| match part {
                    Json::Object(part) => match member(part, "text") {
                        Some(Json::Str(text)) => Some(text.as_str()),
                        _ => None,
                    },
                    _ => None,
                })
                .collect::<String>()
                .into(),
            _ => "".into(),
        };
        eidola_common::engine_protocol::is_user_query(&text)
    })
}

/// The DeepSeek-V4.1 encoder's options for a request: the format's request defaults
/// (`EncodeOptions::from_request`), since the node's request subset carries neither a
/// thinking switch nor a `reasoning_effort`: thinking on, effort `high`.
pub fn deepseek_options() -> EncodeOptions {
    EncodeOptions::from_request(None, None).expect("the defaults are valid")
}

/// DeepSeek-V4.1: the compiled-in encoder over the request (the request's tools on its
/// system message, history tool-call arguments as sent), opening a new assistant turn.
/// The format has no continuation (its answers are never continuable; refused in
/// [`prepare`] by `Architecture::continues_messages`), and a request whose last message
/// the format does not answer (an assistant message, or a system message that is the
/// only one) is refused rather than encoded without a generation header. The header must be the encoder's own text: request data
/// ending the prompt with the same characters is encoded as text, so it is no header.
fn render_deepseek(
    messages: Json,
    tools: Option<Json>,
    parse_tools: bool,
) -> Result<(Prompt, OutputConfig), ApiError> {
    let invalid = |e: eidola_engine_chat::ChatError| ApiError::invalid(e.to_string());
    let schemas = match (&tools, parse_tools) {
        (Some(tools), true) => Some(deepseek::tool_schemas(tools).map_err(invalid)?),
        _ => None,
    };
    let options = deepseek_options();
    let input = ChatInput { messages, tools };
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
    let text = prompt.text();
    let opens_a_turn = text.ends_with(&header)
        && prompt
            .data_spans()
            .last()
            .is_none_or(|data| data.end <= text.len() - header.len());
    if !opens_a_turn {
        return Err(ApiError::invalid(
            "this model answers a user, tool or mid-conversation system message: the last \
             message must be one",
        ));
    }
    Ok((
        prompt,
        OutputConfig::deepseek_v4_1(options.thinking, schemas),
    ))
}

/// A Qwen model's template options for a request. The node's subset carries no thinking
/// switch, `reasoning_effort` or `preserve_thinking`, so each is left undefined, as for
/// MiMo-V2.6, and the template's defaults hold.
///
/// - **Qwen3.8**: thinking on, at its default effort (`xhigh`), and every past turn's
///   reasoning kept. Keeping it is what makes a new turn's prompt this turn's prompt and
///   output followed by more, the token prefix a client declares cached
///   (`eidola-engine-chat/AGENTS.md` → Qwen3.8 → Prefix across turns); with
///   `preserve_thinking` false the reasoning before the last user message is dropped, and
///   no later turn would extend an earlier one.
/// - **Qwen3.5**: thinking off (its template thinks only when `enable_thinking` is true).
///   Its template renders the reasoning only of turns after the last user message, so a
///   tool loop's next prompt extends this one and its output, and a new user message's
///   extends the user turn's first request only to its generation header, four tokens
///   before its end (`eidola-engine-chat/AGENTS.md` → Qwen3.5 → Prefix across turns).
pub fn qwen_options() -> qwen::RenderOptions {
    qwen::RenderOptions {
        add_generation_prompt: true,
        enable_thinking: None,
        preserve_thinking: None,
        reasoning_effort: None,
    }
}

/// A Qwen model: its template over the request (string tool-call arguments decoded by
/// the template's own rule), opening a new assistant turn, and its output parsed in the
/// template's format. The template trims the field a continuation would continue, so none
/// of its answers is continuable (`Architecture::continues_messages`, checked in
/// [`prepare`]).
fn render_qwen(
    template: &qwen::ChatTemplate,
    messages: Json,
    tools: Option<Json>,
    parse_tools: bool,
) -> Result<(Prompt, OutputConfig), ApiError> {
    let schemas = if parse_tools {
        tools.as_ref().map(ToolSchemas::from_tools)
    } else {
        None
    };
    let options = qwen_options();
    let input = ChatInput { messages, tools };
    let prompt = template
        .render_prompt(&input, &options)
        .map_err(|e| ApiError::invalid(e.to_string()))?;
    let output = match template.kind() {
        qwen::TemplateKind::Qwen3_8 => OutputConfig::qwen3_8(options.enable_thinking, schemas),
        qwen::TemplateKind::Qwen3_5 => OutputConfig::qwen3_5(options.enable_thinking, schemas),
    };
    Ok((prompt, output))
}

/// Qwen4's encoder options for a request: the format's request defaults
/// (`qwen4::EncodeOptions::from_request`), since the node's request subset carries no
/// thinking switch, `reasoning_effort` or `preserve_thinking`: thinking at effort `high`
/// (the reference's default), and every past turn's reasoning kept, so a new turn's
/// prompt extends the last one and its output (`eidola_engine_chat::qwen4`, When the next
/// turn extends this one).
pub fn qwen4_options() -> qwen4::EncodeOptions {
    qwen4::EncodeOptions::from_request(None, None, None).expect("the defaults are valid")
}

/// Qwen4: the compiled-in encoder over the request (its tools on the first system turn),
/// opening a new assistant turn, and its output parsed from the ids. The encoder strips a
/// past answer's outer whitespace, so none of its answers is continuable; its
/// architecture neither continues a message nor takes stop sequences
/// (`Architecture::continues_messages`, `Architecture::takes_stop_sequences`, checked in
/// [`prepare`]).
fn render_qwen4(
    messages: Json,
    tools: Option<Json>,
    parse_tools: bool,
) -> Result<(qwen4::Qwen4Prompt, Decoding), ApiError> {
    let invalid = |e: eidola_engine_chat::ChatError| ApiError::invalid(e.to_string());
    let tools_schemas = if parse_tools {
        Some(qwen4::tool_schemas(tools.as_ref()).map_err(invalid)?)
    } else {
        None
    };
    let input = ChatInput { messages, tools };
    let prompt = qwen4::encode(&input, &qwen4_options()).map_err(invalid)?;
    let thinks = prompt.effort().thinks();
    Ok((
        prompt,
        Decoding::Qwen4 {
            thinks,
            tools: tools_schemas,
        },
    ))
}

fn random_seed() -> u64 {
    let mut b = [0u8; 8];
    getrandom::fill(&mut b).expect("operating-system randomness unavailable");
    u64::from_le_bytes(b)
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
    pub delta: ChatDelta,
    /// Set when the response is complete (by the engine, or by a stop sequence here).
    pub finish: Option<FinishReason>,
    /// A stop sequence matched: the caller must cancel the engine request.
    pub stopped_by_sequence: bool,
    /// On a `length` finish, whether the response can be continued exactly from what
    /// it gave out (`OutputParser::resumes_exactly`); `None` on any other ending.
    pub continuable: Option<bool>,
}

/// Turns one request's engine tokens into OpenAI deltas.
pub struct Decoder {
    model: Arc<LoadedModel>,
    completion_tokens: u32,
    done: bool,
    window_bound: bool,
    reading: Reading,
}

/// How a [`Decoder`] reads its tokens.
enum Reading {
    Text(Box<TextReading>),
    /// Qwen4's parser, fed ids.
    Qwen4 {
        parser: qwen4::OutputParser,
        tokenizer: Arc<Qwen4Tokenizer>,
    },
}

/// The text formats' reading: detokenizer, stop sequences, parser.
struct TextReading {
    detok: Detokenizer,
    stop: StopMatcher,
    parser: OutputParser,
    skip_special_tokens: bool,
    /// Bytes of text the detokenizer has given out.
    decoded: usize,
    /// Where in that text the model sampled an added token, for
    /// [`OutputParser::resumes_exactly_as_tokens`]. Holds no more than
    /// [`MAX_TRACKED_ADDED`]: a continuable ending has at most two.
    added: Vec<Range<usize>>,
    /// The model sampled a special token the text does not show, so nothing
    /// given out can render it back.
    dropped_token: bool,
}

const MAX_TRACKED_ADDED: usize = 3;

impl Decoder {
    /// A decoder of `output`'s kind. `stop` applies to text only: a Qwen4 request has
    /// none ([`Prepared`]).
    ///
    /// # Panics
    ///
    /// For [`Decoding::Qwen4`] over a model that is not Qwen4, or [`Decoding::Text`]
    /// over one that is.
    pub fn new(
        model: Arc<LoadedModel>,
        output: impl Into<Decoding>,
        stop: Vec<String>,
        call_prefix: String,
    ) -> Self {
        let ids = PrefixedCallIds(call_prefix);
        let reading = match (output.into(), model.served()) {
            (Decoding::Qwen4 { thinks, tools }, Served::Qwen4 { tokenizer, .. }) => {
                Reading::Qwen4 {
                    parser: qwen4::OutputParser::new(tokenizer, thinks, tools, ids)
                        .expect("the pinned tokenizer has every control token"),
                    tokenizer: tokenizer.clone(),
                }
            }
            (Decoding::Text(output), served) => {
                assert!(
                    !matches!(served, Served::Qwen4 { .. }),
                    "a Qwen4 response is read as ids"
                );
                Reading::Text(Box::new(TextReading {
                    skip_special_tokens: output.skip_special_tokens,
                    decoded: 0,
                    added: Vec::new(),
                    dropped_token: false,
                    detok: Detokenizer::new(output.skip_special_tokens),
                    stop: StopMatcher::new(stop),
                    parser: OutputParser::new(output, ids),
                }))
            }
            (Decoding::Qwen4 { .. }, _) => panic!("only a Qwen4 model's response is read as ids"),
        };
        Decoder {
            model,
            completion_tokens: 0,
            done: false,
            window_bound: false,
            reading,
        }
    }

    /// Whether the engine's limit for this request is the context window's room
    /// ([`Prepared::window_bound`]): a `length` ending there is reported not
    /// continuable, since no room is left for a continuation.
    pub fn window_bound(mut self, bound: bool) -> Self {
        self.window_bound = bound;
        self
    }

    /// Completion tokens consumed so far (through the token that completed a stop
    /// sequence, if one did).
    pub fn completion_tokens(&self) -> u32 {
        self.completion_tokens
    }

    /// Feeds one engine event's tokens and finish.
    pub fn push(&mut self, tokens: &[u32], finish: Option<EngineFinish>) -> Result<Step, ApiError> {
        if self.done {
            return Ok(Step::default());
        }
        match &mut self.reading {
            Reading::Text(text) => {
                let tokenizer = self.model.tokenizer();
                let step = text.push(
                    tokenizer,
                    &mut self.completion_tokens,
                    self.window_bound,
                    tokens,
                    finish,
                )?;
                self.done = step.finish.is_some();
                Ok(step)
            }
            Reading::Qwen4 { parser, tokenizer } => {
                let mut step = Step::default();
                for (i, &t) in tokens.iter().enumerate() {
                    self.completion_tokens += 1;
                    // The EOS that ends the response is not output.
                    let last = i + 1 == tokens.len();
                    if last && finish == Some(EngineFinish::Stop) && tokenizer.is_eos(t) {
                        break;
                    }
                    let delta = parser
                        .push_token(tokenizer, t)
                        .map_err(|_| ApiError::Internal("the engine produced an unknown token"))?;
                    append(&mut step.delta, delta);
                }
                if let Some(f) = finish {
                    let (tail, reason) = parser.finish(finish_cause(f)?);
                    append(&mut step.delta, tail);
                    if reason == FinishReason::Length {
                        // The encoder strips a past answer's outer whitespace: no
                        // continuation is exact.
                        step.continuable = Some(false);
                    }
                    step.finish = Some(reason);
                    self.done = true;
                }
                Ok(step)
            }
        }
    }
}

impl From<OutputConfig> for Decoding {
    fn from(output: OutputConfig) -> Decoding {
        Decoding::Text(output)
    }
}

/// The parser's ending for the engine's.
fn finish_cause(f: EngineFinish) -> Result<StopCause, ApiError> {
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

impl TextReading {
    fn push(
        &mut self,
        tokenizer: &eidola_engine_chat::Tokenizer,
        completion_tokens: &mut u32,
        window_bound: bool,
        tokens: &[u32],
        finish: Option<EngineFinish>,
    ) -> Result<Step, ApiError> {
        let mut step = Step::default();
        for (i, &t) in tokens.iter().enumerate() {
            *completion_tokens += 1;
            // The EOS that ends the response is not text (it is usually special anyway).
            let last = i + 1 == tokens.len();
            if last && finish == Some(EngineFinish::Stop) && tokenizer.is_eos(t) {
                break;
            }
            let text = self
                .detok
                .push(tokenizer, t)
                .map_err(|_| ApiError::Internal("the engine produced an unknown token"))?;
            self.decoded += text.len();
            if self.skip_special_tokens && tokenizer.is_special(t) {
                self.dropped_token = true;
            } else if tokenizer.is_added(t) && self.added.len() < MAX_TRACKED_ADDED {
                // An added token's text is whole characters, so it ends the text
                // this push gave out.
                let len = tokenizer.token_bytes(t).map_or(0, <[u8]>::len);
                self.added.push(self.decoded - len..self.decoded);
            }
            let (released, matched) = self.stop.push(&text);
            append(&mut step.delta, self.parser.push_text(&released));
            if matched {
                let (tail, reason) = self.parser.finish(StopCause::StopSequence);
                append(&mut step.delta, tail);
                step.finish = Some(reason);
                step.stopped_by_sequence = true;
                return Ok(step);
            }
        }
        if let Some(f) = finish {
            let memory_bound = f == EngineFinish::KvExhausted;
            let cause = finish_cause(f)?;
            if self.detok.pending_len() > 0 {
                // The final character is incomplete and flushes lossily.
                self.parser.mark_lossy();
            }
            let rest = self.detok.finish();
            let (released, matched) = self.stop.push(&rest);
            append(&mut step.delta, self.parser.push_text(&released));
            let mut stop_held = false;
            let cause = if matched {
                StopCause::StopSequence
            } else {
                let held = self.stop.flush();
                // A possible partial stop sequence, given out as text: a resumed
                // request's matcher starts with nothing held and would miss one
                // spanning the cut.
                stop_held = !held.is_empty();
                append(&mut step.delta, self.parser.push_text(&held));
                cause
            };
            let (tail, reason) = self.parser.finish(cause);
            append(&mut step.delta, tail);
            if reason == FinishReason::Length {
                // Continuable only where a continuation would be exact and could
                // run: not at the context window (no room is left for one), not out
                // of KV memory, not inside a held stop sequence, not after a sampled token the text
                // does not show, and only where the chat layer says what it gave
                // out renders the generated text, encodes to the added tokens the
                // model sampled, and resumes its parse.
                step.continuable = Some(
                    !window_bound
                        && !memory_bound
                        && !stop_held
                        && !self.dropped_token
                        && self.parser.resumes_exactly_as_tokens(&self.added),
                );
            }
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
/// sequence and everything after it are dropped (OpenAI semantics: the stop sequence is
/// not part of the output).
#[derive(Debug, Default)]
pub struct StopMatcher {
    stops: Vec<Kmp>,
    /// Text not yet released: always a prefix of some sequence (the longest state).
    pending: String,
    matched: bool,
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
            stops: stops
                .iter()
                .filter(|s| !s.is_empty())
                .map(|s| Kmp::new(s))
                .collect(),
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
        for (i, &b) in text.as_bytes().iter().enumerate() {
            let mut hit = None;
            for stop in &mut self.stops {
                if stop.step(b) {
                    hit = hit.max(Some(stop.pattern.len()));
                }
            }
            if let Some(len) = hit {
                // The match ends after byte `i`; with several completing on the same
                // byte, the longest started first.
                let end = self.pending.len() + i + 1;
                let start = end - len;
                // `i + 1` ends a character: the match's last byte ends one, since the
                // sequence is UTF-8. `start` begins one, likewise.
                self.pending.push_str(&text[..i + 1]);
                let mut out = std::mem::take(&mut self.pending);
                out.truncate(start);
                self.matched = true;
                return (out, true);
            }
        }
        self.pending.push_str(text);
        let hold = self.stops.iter().map(|s| s.state).max().unwrap_or(0);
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
