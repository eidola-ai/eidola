//! Muse Glimmer 1.5's side of the pipeline: its prompt is rendered from the request's
//! items, and its output read by ids into items ([`eidola_engine_chat::muse`]).

use std::sync::Arc;

use eidola_common::items::Item;
use eidola_common::prompt_rules::Thinks;
use eidola_engine::engine::FinishReason as EngineFinish;
use eidola_engine_chat::json::Json;
use eidola_engine_chat::muse::{
    self, Begun, EncodeOptions, MusePrompt, OutputParser, Part, ReasoningEffort, Tools,
};
use eidola_engine_chat::{ChatError, PrefixedCallIds, StopCause, Tokenizer};

use crate::error::ApiError;
use crate::pipeline::{Step, TokenStopMatcher, UNKNOWN_TOKEN, finish_cause};

fn invalid(e: ChatError) -> ApiError {
    ApiError::invalid(e.to_string())
}

/// The prompt for `items`, and the tools its output's calls are parsed by where
/// `parse_tools`.
pub(crate) fn render(
    items: &[Item],
    tools: Option<&Json>,
    parse_tools: bool,
    thinks: Option<Thinks>,
) -> Result<(MusePrompt, Option<Tools>), ApiError> {
    let options = EncodeOptions {
        reasoning_effort: effort(thinks)?,
        ..EncodeOptions::default()
    };
    let prompt = muse::encode(items, tools, &options).map_err(invalid)?;
    let tools = parse_tools
        .then(|| muse::tool_schemas(tools).map_err(invalid))
        .transpose()?;
    Ok((prompt, tools))
}

/// The encoder's effort for the setting the shared rules rendered.
pub fn effort(thinks: Option<Thinks>) -> Result<ReasoningEffort, ApiError> {
    match thinks {
        None => Some(ReasoningEffort::default()),
        Some(Thinks::On(Some(level))) => ReasoningEffort::level(level),
        Some(Thinks::On(None) | Thinks::Off) => None,
    }
    .ok_or(ApiError::Internal("an effort the encoder has no level for"))
}

/// The length of the prompt whose answer a later turn goes on from instead of from this
/// one: the one that asked for the running turn's first reasoning, which a client may
/// leave out of that turn, or else, where `prompt` `continues` an answer, for that answer.
/// A turn begins at the last user message.
pub(crate) fn asked_by(tokenizer: &Tokenizer, prompt: &[u32], continues: bool) -> Option<usize> {
    let start = tokenizer.token_to_id(muse::START)?;
    let message = tokenizer.token_to_id(muse::MESSAGE)?;
    // Each message's place after its `<|start|>`, and its header.
    let headers: Vec<(usize, String)> = prompt
        .iter()
        .enumerate()
        .filter(|(_, id)| **id == start)
        .map(|(at, _)| {
            let header = prompt[at + 1..].split(|id| *id == message).next();
            // A header cut short runs to the end of the prompt, and a text that is
            // answered is none: `assistant` and a recipient are a few ids.
            let header = header.unwrap_or_default();
            let header = &header[..header.len().min(HEADER_IDS)];
            (at + 1, tokenizer.decode(header, false).unwrap_or_default())
        })
        .collect();
    let is_answer = |(_, header): &&(usize, String)| header.starts_with("assistant");
    let turn = headers.iter().rposition(|(_, header)| header == "user");
    let turn = &headers[turn.map_or(0, |at| at + 1)..];
    let reasoned = turn
        .iter()
        .find(|(_, header)| header == "assistant to=self");
    let (at, _) = reasoned.or_else(|| {
        let answer = headers.iter().rev().take_while(is_answer).last();
        answer.filter(|_| continues)
    })?;
    // The prompt that asked for it ends with `<|start|>assistant`.
    let role = tokenizer.encode("assistant").ok()?.len();
    Some(at + role).filter(|&end| end <= prompt.len())
}

/// More ids than `assistant to=self` has.
const HEADER_IDS: usize = 16;

/// Reads an answer: the parser, fed ids through the stop sequences.
pub(crate) struct Reading {
    parser: OutputParser,
    tokenizer: Arc<Tokenizer>,
    stop: TokenStopMatcher,
    /// Tokens the parser has read. The rest, held back or cut by a match, end the output
    /// in the state it ends in.
    parsed: u32,
    reasoning: u32,
    /// What a length ended the output in, outside of a text.
    unfinished: Option<String>,
}

impl Reading {
    pub(crate) fn new(
        tokenizer: Arc<Tokenizer>,
        begun: Begun,
        tools: Option<Tools>,
        stop: Vec<String>,
        ids: PrefixedCallIds,
    ) -> Reading {
        Reading {
            parser: OutputParser::new(&tokenizer, begun, tools, ids)
                .expect("the pinned tokenizer has every control token"),
            tokenizer,
            stop: TokenStopMatcher::new(stop),
            parsed: 0,
            reasoning: 0,
            unfinished: None,
        }
    }

    /// What the prompt's own raw text says, before the first token.
    pub(crate) fn opening(&mut self) -> Vec<Part> {
        self.parser.opening()
    }

    pub(crate) fn unfinished(&self) -> Option<&str> {
        self.unfinished.as_deref()
    }

    pub(crate) fn is_severed(&self) -> bool {
        self.parser.is_severed()
    }

    pub(crate) fn resumes_exactly(&self) -> bool {
        self.parser.resumes_exactly()
    }

    pub(crate) fn reasoning_tokens(&self) -> u32 {
        self.reasoning
    }

    fn parse(&mut self, id: u32, step: &mut Step) -> Result<(), ApiError> {
        self.parsed += 1;
        let parts = self.parser.push_token(&self.tokenizer, id);
        step.parts.extend(parts.map_err(|_| UNKNOWN_TOKEN)?);
        Ok(())
    }

    pub(crate) fn push(
        &mut self,
        completion_tokens: &mut u32,
        tokens: &[u32],
        finish: Option<EngineFinish>,
    ) -> Result<Step, ApiError> {
        let tokenizer = self.tokenizer.clone();
        let mut step = Step::default();
        let mut ending = None;
        // The end of the sequence ends the answer's last message. It is no text that a
        // stop sequence is matched against.
        let mut end = None;
        for (i, &id) in tokens.iter().enumerate() {
            *completion_tokens += 1;
            let last = i + 1 == tokens.len();
            if last && finish == Some(EngineFinish::Stop) && tokenizer.is_eos(id) {
                end = Some(id);
                break;
            }
            let bytes = tokenizer.token_bytes(id).ok_or(UNKNOWN_TOKEN)?;
            let released = self.stop.push(id, bytes);
            for id in released.ids {
                self.parse(id, &mut step)?;
            }
            if let Some((id, len)) = released.partial {
                let bytes = tokenizer.token_bytes(id).ok_or(UNKNOWN_TOKEN)?;
                step.parts
                    .extend(self.parser.push_text_bytes(&bytes[..len]));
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
            for id in held.into_iter().chain(end) {
                self.parse(id, &mut step)?;
            }
        }
        self.reasoning = self.parser.reasoning_tokens();
        if let Some(cause) = ending {
            if self.parser.in_reasoning() {
                self.reasoning += *completion_tokens - self.parsed;
            }
            let finished = self.parser.finish(cause);
            step.parts.extend(finished.parts);
            self.unfinished = finished.unfinished;
            step.stopped_by_sequence = cause == StopCause::StopSequence;
            step.finish = Some(finished.reason);
        }
        Ok(step)
    }
}
