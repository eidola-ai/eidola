//! How many tokens of context an engine is started with, and the memory it
//! then takes.
//!
//! Both follow from what the model's header says it was built as and from how
//! much memory the machine has, and from nothing that changes while the app
//! runs: one model on one machine always gets the same context window, whatever
//! else is loaded.
//!
//! ## The rule ([`EngineRoom::plan`])
//!
//! An engine is given [`SMALLEST_CONTEXT`], and then more for as long as
//!
//! - the model was trained for it,
//! - what the window takes, with one conversation that fills it set aside, is
//!   at most an eighth of the machine's memory beyond its first 8 GiB, which
//!   are the system's and the reader's other apps', and
//! - the whole engine is at most five eighths of the machine's memory, a
//!   little less than the two thirds macOS lets the GPU of a small Mac hold.
//!
//! It answers up to [`MOST_SLOTS`] requests at once. What each slot keeps for
//! itself, whatever the window, can be gigabytes, so a model that keeps much
//! gets fewer, never below [`FEWEST_SLOTS`]: as many as an eighth of that same
//! memory has room for.
//!
//! ## What `llama-server` holds
//!
//! An engine's slots share one cache, so a single conversation can fill the
//! window. Besides the weights it holds, for
//! each token of the window, a key and a value of every attention layer
//! (16-bit floats), and for each slot the state of every recurrent layer
//! (32-bit). A layer with a sliding window keeps only the cells of that. One
//! that picks which tokens it attends to keeps another, smaller key of each
//! token to pick by (its indexer's).
//!
//! What a cache cannot be rolled back to, it keeps copies of: a recurrent
//! state and a sliding window are copied at points along a conversation
//! ([`CHECKPOINTS`]), so that the next turn, which leaves out the last one's
//! reasoning, starts from one. Each slot has its own, and may keep them when
//! its conversation has gone. A conversation that gives way to another is set
//! aside whole in memory, where there is room for it
//! ([`EngineRoom::saved_bytes`]).

use super::SMALLEST_CONTEXT;
use super::gguf::GgufInfo;

const GIB: u64 = 1 << 30;

/// The most requests an engine answers at once.
const MOST_SLOTS: u64 = 4;

/// The fewest: a second one, so that a short request of the app's own beside a
/// conversation does not take the conversation's place.
const FEWEST_SLOTS: u64 = 2;

/// The most copies of its state each slot keeps of its conversation
/// (`--ctx-checkpoints`): all that one turn makes, since the engine makes two
/// at the end of each request's prompt. The next turn leaves out this one's
/// reasoning, so it starts from one that the turn's first request made; with
/// fewer, a turn of many tool rounds would push that out, and the whole
/// conversation would be read again. Each can be hundreds of megabytes.
pub(super) const CHECKPOINTS: u64 = 2 * crate::MAX_TURN_ROUNDS as u64;

/// Tokens a request is read in at a time (`llama-server`'s own default).
const BATCH: u64 = 512;

/// The window grows by this many tokens at a time.
const STEP: u32 = 4096;

/// What an engine takes whatever its window: its compute buffers and the
/// process itself. They come to 150 to 300 MiB on models of 4 to 27 billion
/// parameters.
const BASE_BYTES: u64 = GIB / 2;

/// What the compute buffers grow by with each token of the window: a 16-bit
/// mask cell for each token of a batch, on the processor and on the GPU.
const COMPUTE_BYTES_PER_TOKEN: u64 = BATCH * 2 * 2;

/// What an engine takes besides its weights where the header does not say how
/// the model is built.
const UNKNOWN_BYTES: u64 = GIB;

/// The context an engine is started with and the memory to count for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct EngineRoom {
    /// The window (`-c`).
    pub(super) tokens: u32,
    /// How many requests it answers at once (`--parallel`), sharing the
    /// window.
    pub(super) slots: u64,
    /// The estimate of all it holds, weights and set-aside conversations
    /// included: what the eviction planner counts.
    pub(super) footprint: u64,
    /// The most that conversations set aside may take (`--cache-ram`): one
    /// that fills the window, or nothing where that does not fit. With
    /// nothing, conversations stay in the shared cache until it is full.
    pub(super) saved_bytes: u64,
}

impl EngineRoom {
    /// The room of an engine for a model of `weights` bytes whose header is
    /// `info`, on a machine with `machine` bytes of memory where that is
    /// known.
    pub(super) fn plan(info: Option<&GgufInfo>, weights: u64, machine: Option<u64>) -> Self {
        let trained = info
            .and_then(|info| info.number("context_length"))
            .and_then(|n| u32::try_from(n).ok())
            .filter(|n| *n > 0);
        let smallest = trained.map_or(SMALLEST_CONTEXT, |n| n.min(SMALLEST_CONTEXT));
        let Some((shape, trained)) = info.and_then(Shape::of).zip(trained) else {
            return Self {
                tokens: smallest,
                slots: FEWEST_SLOTS,
                footprint: weights.saturating_add(UNKNOWN_BYTES),
                saved_bytes: 0,
            };
        };
        let base = weights.saturating_add(BASE_BYTES);
        let machine = machine.unwrap_or(0);
        let most = machine / 8 * 5;
        let share = machine.saturating_sub(8 * GIB) / 8;
        let slots = (FEWEST_SLOTS + 1..=MOST_SLOTS)
            .rev()
            .find(|slots| shape.slot(trained).saturating_mul(*slots) <= share)
            .unwrap_or(FEWEST_SLOTS);
        let fits = |tokens: u32| {
            shape.window_share(tokens) <= share
                && base.saturating_add(shape.held(tokens, slots)) <= most
        };
        let mut tokens = smallest;
        while tokens < trained {
            let next = tokens.saturating_add(STEP).min(trained);
            if !fits(next) {
                break;
            }
            tokens = next;
        }
        let footprint = base.saturating_add(shape.held(tokens, slots));
        let saved = shape.saved(tokens);
        let saved_bytes = if footprint.saturating_add(saved) <= most {
            saved
        } else {
            0
        };
        Self {
            tokens,
            slots,
            footprint: footprint.saturating_add(saved_bytes),
            saved_bytes,
        }
    }
}

/// What a model's layers keep, in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Shape {
    /// For each token of the window.
    per_token: u64,
    /// For each token a sliding layer still sees.
    per_sliding_token: u64,
    /// How many tokens back a sliding layer sees.
    sliding_window: u64,
    /// For each slot, whatever its length.
    recurrent: u64,
}

impl Shape {
    /// Read from the header, or `None` where it does not say. Where it leaves
    /// open whether a layer keeps less than all of the window, the layer is
    /// counted as keeping all of it.
    fn of(info: &GgufInfo) -> Option<Self> {
        let all_layers = info.number("block_count").filter(|n| *n <= 4096)?;
        // The layers that only draft keep nothing here.
        let drafting = info.number("nextn_predict_layers").unwrap_or(0);
        let layers = all_layers.saturating_sub(drafting);
        // The last ones may read an earlier layer's.
        let shared = info.number("attention.shared_kv_layers").unwrap_or(0);

        let of_layer = |name: &str, layer: u64| match info.numbers(name)? {
            [one] => Some(*one),
            each => each.get(layer as usize).copied(),
        };
        let heads = |layer| of_layer("attention.head_count", layer).unwrap_or(0);
        let kept_heads =
            |layer| of_layer("attention.head_count_kv", layer).unwrap_or_else(|| heads(layer));
        let width = info
            .number("embedding_length")?
            .checked_div(heads(0))
            .unwrap_or(0);
        let length = |name: &str| info.number(&format!("attention.{name}"));
        let key = length("key_length").unwrap_or(width);
        // Keys and values are kept as one where they are kept compressed.
        let value = match length("key_length_mla") {
            Some(_) => 0,
            None => length("value_length").unwrap_or(width),
        };
        let sliding_key = length("key_length_swa").unwrap_or(key);
        let sliding_value = length("value_length_swa").unwrap_or(value);

        let sliding_window = length("sliding_window").unwrap_or(0);
        let mut shape = Self {
            sliding_window,
            ..Self::default()
        };
        let mut recurrent = 0u64;
        for layer in 0..layers {
            if is_recurrent(info, layer, kept_heads(layer)) {
                recurrent += 1;
            } else if layer >= all_layers.saturating_sub(shared) {
                continue;
            } else if sliding_window > 0 && slides(info, layer) {
                shape.per_sliding_token = kept_heads(layer)
                    .saturating_mul(sliding_key.saturating_add(sliding_value))
                    .saturating_mul(2)
                    .saturating_add(shape.per_sliding_token);
            } else {
                shape.per_token = kept_heads(layer)
                    .saturating_mul(key.saturating_add(value))
                    .saturating_add(indexer_width(info, layer, value))
                    .saturating_mul(2)
                    .saturating_add(shape.per_token);
            }
        }
        // A model may have both in every layer, which then reads as attention.
        let with_state = if recurrent == 0 { layers } else { recurrent };
        shape.recurrent = state_bytes(info)
            .saturating_mul(with_state)
            .saturating_add(phrase_bytes(info));
        Some(shape)
    }

    /// What grows with the window, and as much again for a conversation that
    /// fills it set aside.
    fn window_share(&self, tokens: u32) -> u64 {
        self.per_token
            .saturating_mul(2)
            .saturating_add(COMPUTE_BYTES_PER_TOKEN)
            .saturating_mul(u64::from(tokens))
    }

    /// What one conversation's copy of its state takes.
    fn checkpoint(&self, tokens: u32) -> u64 {
        let seen = u64::from(tokens).min(self.sliding_window.saturating_add(BATCH));
        self.per_sliding_token
            .saturating_mul(seen)
            .saturating_add(self.recurrent)
    }

    /// What a slot keeps for itself: its state, and the copies of it and of
    /// what the sliding layers see.
    fn slot(&self, tokens: u32) -> u64 {
        self.checkpoint(tokens)
            .saturating_mul(CHECKPOINTS)
            .saturating_add(self.recurrent)
    }

    /// The most an engine with `slots` slots holds for a window of `tokens`.
    fn held(&self, tokens: u32, slots: u64) -> u64 {
        let window = u64::from(tokens);
        // Every slot's sliding window, in whole blocks of 256 cells.
        let sliding = self
            .sliding_window
            .saturating_mul(slots)
            .saturating_add(BATCH)
            .min(window)
            .next_multiple_of(256);
        self.per_token
            .saturating_add(COMPUTE_BYTES_PER_TOKEN)
            .saturating_mul(window)
            .saturating_add(self.per_sliding_token.saturating_mul(sliding))
            .saturating_add(self.slot(tokens).saturating_mul(slots))
    }

    /// What one conversation that fills the window takes set aside, its
    /// copies with it.
    fn saved(&self, tokens: u32) -> u64 {
        self.per_token
            .saturating_mul(u64::from(tokens))
            .saturating_add(self.checkpoint(tokens).saturating_mul(CHECKPOINTS + 1))
    }
}

/// Whether `layer`, which keeps `heads` heads of keys and values, is a
/// recurrent one.
fn is_recurrent(info: &GgufInfo, layer: u64, heads: u64) -> bool {
    match info.numbers("attention.recurrent_layers") {
        Some([all]) => return *all != 0,
        Some(each) => return each.get(layer as usize).is_some_and(|flag| *flag != 0),
        None => {}
    }
    let alternates = matches!(
        info.architecture.as_deref(),
        Some("qwen3next" | "qwen35" | "qwen35moe")
    );
    match info.number("full_attention_interval") {
        Some(interval) if interval > 0 => !(layer + 1).is_multiple_of(interval),
        None if alternates => !(layer + 1).is_multiple_of(4),
        _ => heads == 0,
    }
}

/// Whether `layer` of a model with a sliding window slides. Models whose
/// header leaves out which do have it in `llama-server` by their architecture.
fn slides(info: &GgufInfo, layer: u64) -> bool {
    let every = match info.numbers("attention.sliding_window_pattern") {
        Some([every]) => *every,
        Some(each) => return each.get(layer as usize).is_some_and(|flag| *flag != 0),
        None => match info.architecture.as_deref() {
            Some("gemma2" | "gpt-oss") => 2,
            Some("gemma3") => 6,
            _ => return false,
        },
    };
    every == 0 || layer % every < every - 1
}

/// How many elements the indexer of an attention layer keeps for each token of
/// the window, where the layer's values are `value` wide: one head's key, and
/// for an indexer that picks tokens in pools what it makes the pool's key of.
/// None where the model has no indexer, or the header says that the layer
/// reads an earlier one's.
fn indexer_width(info: &GgufInfo, layer: u64, value: u64) -> u64 {
    let Some(key) = info.number("attention.indexer.key_length") else {
        return 0;
    };
    let owns = match info.numbers("attention.indexer.types") {
        None => true,
        Some([all]) => *all != 0,
        Some(each) => each.get(layer as usize).is_none_or(|flag| *flag != 0),
    };
    if !owns {
        return 0;
    }
    let pools = info.number("attention.indexer.kpool").unwrap_or(0) > 0;
    match info.architecture.as_deref() {
        // The key and the pool's, whose size is the compression ratio.
        Some("qwen4exp") => key.saturating_mul(2),
        // The key for every second token, but for each of the slots apart.
        Some("deepseek41") => key.saturating_mul(MOST_SLOTS / 2),
        // A value of one head is set aside with the key, and not used.
        Some("minimax-m3") => key.saturating_add(value),
        Some("hy_v4_flash") if pools => key.saturating_mul(2),
        // The key, its weight in the pool, and the pool's.
        _ if pools => key.saturating_mul(3),
        _ => key,
    }
}

/// The state one recurrent layer keeps for a conversation: its last inputs and
/// what it has made of all before them, in 32-bit floats.
fn state_bytes(info: &GgufInfo) -> u64 {
    let of = |name: &str| info.number(&format!("ssm.{name}")).unwrap_or(0);
    let (inner, state) = (of("inner_size"), of("state_size"));
    let inputs = of("group_count")
        .saturating_mul(state)
        .saturating_mul(2)
        .saturating_add(inner)
        .saturating_mul(of("conv_kernel").saturating_sub(1));
    state
        .saturating_mul(inner)
        .saturating_add(inputs)
        .saturating_mul(4)
}

/// What the layers that look up phrases keep for a conversation: their last
/// inputs, in 32-bit floats.
fn phrase_bytes(info: &GgufInfo) -> u64 {
    let of = |name: &str| info.number(name).unwrap_or(0);
    let layers = info.numbers("ple.layers").map_or(0, <[u64]>::len) as u64;
    of("ple.conv_kernel")
        .saturating_sub(1)
        .saturating_mul(of("ple.ngram_size"))
        .saturating_mul(of("hyper_connection.count"))
        .saturating_mul(of("embedding_length"))
        .saturating_mul(layers)
        .saturating_mul(4)
}

#[cfg(test)]
mod tests {
    use super::super::gguf::{TestValue, header_for_test, read_info};
    use super::*;
    use TestValue::{Flags, Str, U32};

    const MIB: u64 = 1 << 20;

    fn info(entries: &[(&str, TestValue)]) -> GgufInfo {
        read_info(&header_for_test(entries)[..]).unwrap()
    }

    /// Qwen3 4B: every layer attends to all of the window.
    fn dense() -> GgufInfo {
        info(&[
            ("general.architecture", Str("qwen3")),
            ("qwen3.block_count", U32(36)),
            ("qwen3.context_length", U32(262_144)),
            ("qwen3.embedding_length", U32(2560)),
            ("qwen3.attention.head_count", U32(32)),
            ("qwen3.attention.head_count_kv", U32(8)),
            ("qwen3.attention.key_length", U32(128)),
            ("qwen3.attention.value_length", U32(128)),
        ])
    }

    /// The Qwen3.5 family: three recurrent layers to each that attends, and
    /// `drafting` more.
    fn hybrid(
        layers: u32,
        drafting: u32,
        width: u32,
        heads: (u32, u32),
        inner: u32,
        trained: u32,
    ) -> GgufInfo {
        info(&[
            ("general.architecture", Str("qwen35")),
            ("qwen35.block_count", U32(layers)),
            ("qwen35.context_length", U32(trained)),
            ("qwen35.embedding_length", U32(width)),
            ("qwen35.attention.head_count", U32(heads.0)),
            ("qwen35.attention.head_count_kv", U32(heads.1)),
            ("qwen35.attention.key_length", U32(256)),
            ("qwen35.attention.value_length", U32(256)),
            ("qwen35.nextn_predict_layers", U32(drafting)),
            ("qwen35.ssm.conv_kernel", U32(4)),
            ("qwen35.ssm.state_size", U32(128)),
            ("qwen35.ssm.group_count", U32(16)),
            ("qwen35.ssm.inner_size", U32(inner)),
            ("qwen35.full_attention_interval", U32(4)),
        ])
    }

    fn hybrid_9b() -> GgufInfo {
        hybrid(32, 0, 4096, (16, 4), 4096, 262_144)
    }

    fn hybrid_27b() -> GgufInfo {
        hybrid(65, 1, 5120, (24, 4), 6144, 262_144)
    }

    fn hybrid_35b_a3b() -> GgufInfo {
        hybrid(41, 1, 2048, (16, 2), 4096, 1_048_576)
    }

    /// Qwen4 35B-A3B: its attention layers have an indexer.
    fn indexed() -> GgufInfo {
        const RECURRENT: [bool; 40] = {
            let mut recurrent = [true; 40];
            let mut layer = 3;
            while layer < 40 {
                recurrent[layer] = false;
                layer += 4;
            }
            recurrent
        };
        info(&[
            ("general.architecture", Str("qwen4exp")),
            ("qwen4exp.block_count", U32(40)),
            ("qwen4exp.context_length", U32(1_048_576)),
            ("qwen4exp.embedding_length", U32(2048)),
            ("qwen4exp.attention.head_count", U32(16)),
            ("qwen4exp.attention.head_count_kv", U32(2)),
            ("qwen4exp.attention.key_length", U32(256)),
            ("qwen4exp.attention.value_length", U32(256)),
            ("qwen4exp.ssm.conv_kernel", U32(4)),
            ("qwen4exp.ssm.state_size", U32(128)),
            ("qwen4exp.ssm.group_count", U32(16)),
            ("qwen4exp.ssm.inner_size", U32(4096)),
            ("qwen4exp.attention.recurrent_layers", Flags(&RECURRENT)),
            ("qwen4exp.attention.indexer.head_count", U32(4)),
            ("qwen4exp.attention.indexer.key_length", U32(128)),
            ("qwen4exp.hyper_connection.count", U32(4)),
            ("qwen4exp.ple.layers", U32(1)),
            ("qwen4exp.ple.ngram_size", U32(3)),
            ("qwen4exp.ple.conv_kernel", U32(4)),
        ])
    }

    /// Gemma 4 E2B: most layers slide, and the last twenty read earlier ones'.
    fn sliding() -> GgufInfo {
        const PATTERN: [bool; 35] = {
            let mut pattern = [true; 35];
            let mut layer = 4;
            while layer < 35 {
                pattern[layer] = false;
                layer += 5;
            }
            pattern
        };
        info(&[
            ("general.architecture", Str("gemma4")),
            ("gemma4.block_count", U32(35)),
            ("gemma4.context_length", U32(131_072)),
            ("gemma4.embedding_length", U32(1536)),
            ("gemma4.attention.head_count", U32(8)),
            ("gemma4.attention.head_count_kv", U32(1)),
            ("gemma4.attention.key_length", U32(512)),
            ("gemma4.attention.value_length", U32(512)),
            ("gemma4.attention.key_length_swa", U32(256)),
            ("gemma4.attention.value_length_swa", U32(256)),
            ("gemma4.attention.sliding_window", U32(512)),
            ("gemma4.attention.shared_kv_layers", U32(20)),
            ("gemma4.attention.sliding_window_pattern", Flags(&PATTERN)),
        ])
    }

    /// The buffers `llama-server` reports for these models' files.
    #[test]
    fn a_models_caches_are_the_size_the_engine_reports() {
        let of = |info: &GgufInfo| Shape::of(info).unwrap();
        assert_eq!(of(&dense()).per_token * 65_536, 9_216 * MIB);
        assert_eq!(of(&dense()).recurrent, 0);
        let nine = of(&hybrid_9b());
        assert_eq!(nine.per_token * 262_144, 8_192 * MIB);
        assert_eq!(nine.recurrent * 4, 201 * MIB);
        let twenty_seven = of(&hybrid_27b());
        assert_eq!(twenty_seven.per_token * 65_536, 4_096 * MIB);
        assert_eq!(twenty_seven.recurrent * 4, 598 * MIB + MIB / 2);
        // Keys and values, and the indexer's own cache.
        let indexed = of(&indexed());
        assert_eq!(indexed.per_token * 372_736, (7_280 + 1_820) * MIB);
        assert_eq!(indexed.per_token * 8_192, (160 + 40) * MIB);
        assert_eq!(indexed.recurrent * 4, 252 * MIB + MIB / 8 * 3);
        let gemma = of(&sliding());
        assert_eq!(gemma.per_token * 131_072, 768 * MIB);
        assert_eq!(gemma.per_sliding_token * 2_560, 30 * MIB);
    }

    /// Layers that only attend, whose headers say less: a period known by the
    /// architecture, a head size from the width, heads listed by layer, and
    /// keys kept compressed.
    #[test]
    fn a_header_that_says_less_is_read_by_its_architecture() {
        let of = |arch: &'static str, more: Vec<(&str, TestValue)>| {
            let mut entries = vec![("general.architecture", Str(arch))];
            entries.extend(more);
            Shape::of(&info(&entries)).unwrap()
        };
        let gemma3 = of(
            "gemma3",
            vec![
                ("gemma3.block_count", U32(12)),
                ("gemma3.embedding_length", U32(64)),
                ("gemma3.attention.head_count", U32(4)),
                ("gemma3.attention.sliding_window", U32(1024)),
            ],
        );
        // Four heads of a 16-wide key and value, two bytes each.
        let layer = 4 * (16 + 16) * 2;
        assert_eq!(gemma3.per_token, 2 * layer);
        assert_eq!(gemma3.per_sliding_token, 10 * layer);
        // An unknown one is counted as keeping all of the window.
        let unknown = of(
            "other",
            vec![
                ("other.block_count", U32(12)),
                ("other.embedding_length", U32(64)),
                ("other.attention.head_count", U32(4)),
                ("other.attention.sliding_window", U32(1024)),
            ],
        );
        assert_eq!(unknown.per_token, 12 * layer);
        let compressed = of(
            "deepseek2",
            vec![
                ("deepseek2.block_count", U32(2)),
                ("deepseek2.embedding_length", U32(64)),
                ("deepseek2.attention.head_count", U32(4)),
                ("deepseek2.attention.head_count_kv", U32(1)),
                ("deepseek2.attention.key_length", U32(576)),
                ("deepseek2.attention.value_length", U32(512)),
                ("deepseek2.attention.key_length_mla", U32(192)),
            ],
        );
        assert_eq!(compressed.per_token, 2 * 576 * 2);
    }

    /// What an indexer keeps beside a layer's keys and values, by the
    /// architectures that have one.
    #[test]
    fn an_indexer_is_counted_as_its_architecture_keeps_it() {
        // Two layers, each with one head of a 64-wide key and a 32-wide value.
        let extra = |arch: &'static str, pool: u32, owners: Option<&'static [bool]>| {
            let key = |name: &str| -> &'static str {
                Box::leak(format!("{arch}.{name}").into_boxed_str())
            };
            let mut entries = vec![
                ("general.architecture", Str(arch)),
                (key("block_count"), U32(2)),
                (key("embedding_length"), U32(64)),
                (key("attention.head_count"), U32(1)),
                (key("attention.key_length"), U32(64)),
                (key("attention.value_length"), U32(32)),
                (key("attention.indexer.key_length"), U32(16)),
                (key("attention.indexer.kpool"), U32(pool)),
            ];
            if let Some(owners) = owners {
                entries.push((key("attention.indexer.types"), Flags(owners)));
            }
            Shape::of(&info(&entries)).unwrap().per_token / 2 - 2 * (64 + 32)
        };
        assert_eq!(extra("deepseek32", 0, None), 2 * 16);
        assert_eq!(extra("glm-dsa", 0, Some(&[true, false])), 16);
        assert_eq!(extra("glm-dsa", 0, Some(&[false])), 0);
        assert_eq!(extra("qwen4exp", 0, None), 2 * 2 * 16);
        assert_eq!(extra("hy_v4_flash", 4, None), 2 * 2 * 16);
        assert_eq!(extra("glm5-next", 4, None), 2 * 3 * 16);
        assert_eq!(extra("minimax-m3", 0, None), 2 * (16 + 32));
        assert_eq!(extra("deepseek41", 0, None), 2 * 2 * 16);
    }

    fn plan(info: &GgufInfo, weights_mib: u64, machine_gib: u64) -> EngineRoom {
        EngineRoom::plan(Some(info), weights_mib * MIB, Some(machine_gib * GIB))
    }

    /// Small machines keep the smallest window, and it grows with the
    /// machine's memory and with how little a token of the model takes.
    #[test]
    fn the_window_fits_the_model_and_the_machine() {
        let windows = |info: &GgufInfo, weights_mib: u64| {
            [8, 16, 32, 128].map(|machine| plan(info, weights_mib, machine).tokens)
        };
        assert_eq!(
            windows(&sliding(), 3_194),
            [8_192, 73_728, 131_072, 131_072]
        );
        assert_eq!(windows(&dense(), 2_860), [8_192, 8_192, 8_192, 53_248]);
        assert_eq!(
            windows(&hybrid_9b(), 5_700),
            [8_192, 12_288, 45_056, 237_568]
        );
        assert_eq!(
            windows(&hybrid_27b(), 16_841),
            [8_192, 8_192, 8_192, 118_784]
        );
        assert_eq!(
            windows(&hybrid_35b_a3b(), 20_480),
            [8_192, 8_192, 8_192, 372_736]
        );
        assert_eq!(windows(&indexed(), 31_374), [8_192, 8_192, 8_192, 299_008]);
    }

    /// A model answers fewer requests at once where each of them keeps much.
    #[test]
    fn the_slots_fit_what_each_keeps() {
        let slots = |info: &GgufInfo, weights_mib: u64| {
            [8, 16, 32, 64, 128].map(|machine| plan(info, weights_mib, machine).slots)
        };
        assert_eq!(slots(&dense(), 2_860), [4, 4, 4, 4, 4]);
        assert_eq!(slots(&sliding(), 3_194), [2, 4, 4, 4, 4]);
        assert_eq!(slots(&hybrid_9b(), 5_700), [2, 2, 3, 4, 4]);
        assert_eq!(slots(&hybrid_27b(), 16_841), [2, 2, 2, 2, 4]);
        assert_eq!(slots(&indexed(), 31_374), [2, 2, 2, 4, 4]);
    }

    /// Every slot's copies are counted, and apart from them those of a
    /// conversation set aside.
    #[test]
    fn every_slots_checkpoints_are_counted() {
        let shape = Shape::of(&hybrid_27b()).unwrap();
        let copy = shape.recurrent;
        let window = 8_192 * (shape.per_token + COMPUTE_BYTES_PER_TOKEN);
        for slots in 2..=4 {
            // Each slot's state, and two copies for each of a turn's requests.
            assert_eq!(shape.held(8_192, slots), window + slots * 17 * copy);
        }
        assert_eq!(shape.saved(8_192), 8_192 * shape.per_token + 17 * copy);
        // A sliding window is copied as far as a layer sees, a batch included.
        let shape = Shape::of(&sliding()).unwrap();
        assert_eq!(shape.slot(131_072), 16 * 1_024 * shape.per_sliding_token);
    }

    /// Whatever the machine, a window past the smallest leaves the engine
    /// within its share, and the estimate counts all it may hold.
    #[test]
    fn a_grown_window_leaves_the_machine_room() {
        for info in [
            dense(),
            hybrid_9b(),
            hybrid_27b(),
            hybrid_35b_a3b(),
            indexed(),
            sliding(),
        ] {
            let shape = Shape::of(&info).unwrap();
            for machine in [8, 16, 24, 32, 48, 64, 96, 128, 192, 512] {
                for weights in [512, 4_096, 8_192, 16_384, 65_536] {
                    let room = plan(&info, weights, machine);
                    assert_eq!(
                        room.footprint,
                        weights * MIB
                            + BASE_BYTES
                            + shape.held(room.tokens, room.slots)
                            + room.saved_bytes
                    );
                    if room.tokens > SMALLEST_CONTEXT || room.saved_bytes > 0 {
                        assert!(room.footprint <= machine * GIB / 8 * 5, "{room:?}");
                    }
                    assert!([0, shape.saved(room.tokens)].contains(&room.saved_bytes));
                }
            }
        }
    }

    #[test]
    fn no_window_is_longer_than_the_model_was_trained_for() {
        let trained = |tokens| hybrid(32, 0, 4096, (16, 4), 4096, tokens);
        for tokens in [512, 2_048, 8_191, 8_192, 10_000, 40_960] {
            assert_eq!(plan(&trained(tokens), 64, 512).tokens, tokens);
            assert!(plan(&trained(tokens), 64, 8).tokens <= tokens);
        }
        // Even where nothing else is known of it.
        let short = info(&[
            ("general.architecture", Str("x")),
            ("x.context_length", U32(2_048)),
        ]);
        assert_eq!(plan(&short, 64, 512).tokens, 2_048);
    }

    #[test]
    fn a_header_or_a_machine_that_says_nothing_gets_the_smallest_window() {
        let unknown = EngineRoom {
            tokens: SMALLEST_CONTEXT,
            slots: 2,
            footprint: 5 * GIB,
            saved_bytes: 0,
        };
        let plan = |info| EngineRoom::plan(info, 4 * GIB, Some(128 * GIB));
        assert_eq!(plan(None), unknown);
        assert_eq!(plan(Some(&GgufInfo::default())), unknown);
        let room = EngineRoom::plan(Some(&hybrid_9b()), 4 * GIB, None);
        assert_eq!(room.tokens, SMALLEST_CONTEXT);
        assert_eq!(room.saved_bytes, 0);
    }

    /// A header is a file's own claim: one that makes no sense overflows
    /// nothing.
    #[test]
    fn a_senseless_header_is_planned_without_overflow() {
        let most = u32::MAX;
        let huge = hybrid(4_096, 0, most, (1, most), most, most);
        let room = plan(&huge, 1, 128);
        assert_eq!(room.tokens, SMALLEST_CONTEXT);
        let none = hybrid(4, 9, 0, (0, 0), 0, 8_192);
        assert_eq!(plan(&none, 1, 128).tokens, 8_192);
    }
}
