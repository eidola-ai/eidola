//! The host memory a node's requests take, whatever its executor: measured
//! costs of preparing and serving them, and their sum
//! ([`host_memory_bytes`]).

use super::*;

/// Bytes a request's parses take per JSON value it holds (object keys
/// included; `engine_protocol::check_request_json` counts them, and refuses
/// a body of more than `MAX_REQUEST_JSON_VALUES` before either parse runs),
/// for the strict `serde_json` tree and the chat crate's order-preserving
/// tree, which `api::parse_request` builds one after the other, dropping the
/// first before the second.
///
/// Measured by `eidola-server-engine`'s `tests/parse_memory.rs` with a
/// counting allocator, over the densest bodies at the value cap: the worst
/// peak is 314.3 bytes a value (one-member objects nested 30 deep,
/// `serde_json`'s default B-tree maps), and 287.4 with its `preserve_order`
/// feature, which a whole-workspace build unifies in (single-element arrays
/// nested 59 deep). 512 holds both trees at once with room.
pub const PARSE_PER_VALUE_BYTES: u64 = 512;

/// Bytes a request's parses take per byte of its body, beside the body
/// itself. The strict parse holds the most: `serde_json` decodes a string
/// with an escape into a buffer it grows by doubling and keeps for the whole
/// parse, so up to twice the longest string's text (a long run of text and
/// then one escape: the run, and the doubling the escape makes), and the
/// strict tree copies every string's text once more. Nothing else copies it:
/// the members a derived untagged enum would buffer and copy again
/// (`content`, `stop`) are read by hand (`api::untagged`). The
/// order-preserving tree, built once the strict one is dropped, holds the
/// text once (its strings sized to their escaped length, which an escape
/// only shortens). Measured as above: 32 MiB of text ending in one escape
/// peaks at four times the body, the body and three times its text.
pub const PARSE_PER_TEXT_BYTE: u64 = 3;

/// Bytes the order-preserving tree an admitted request keeps takes per JSON
/// value: measured as above, at most 126.9 (single-element arrays nested 59
/// deep), rounded up to 160.
pub const ORDERED_PER_VALUE_BYTES: u64 = 160;

/// Bytes that tree takes per byte of the body: its strings' text, once, each
/// string allocated at its escaped length in the body.
pub const ORDERED_PER_TEXT_BYTE: u64 = 1;

/// The most a request holds while `api::parse_request` runs, for a body of
/// `body` bytes and `values` JSON values: the body, the parses' copies of its
/// text ([`PARSE_PER_TEXT_BYTE`]) and both trees' nodes
/// ([`PARSE_PER_VALUE_BYTES`] a value).
pub fn read_slot_bytes(body: u64, values: u64) -> u64 {
    body.saturating_mul(1 + PARSE_PER_TEXT_BYTE)
        .saturating_add(values.saturating_mul(PARSE_PER_VALUE_BYTES))
}

/// The most an admitted request's order-preserving tree holds, for a body of
/// `body` bytes and `values` JSON values.
pub fn ordered_tree_bytes(body: u64, values: u64) -> u64 {
    body.saturating_mul(ORDERED_PER_TEXT_BYTE)
        .saturating_add(values.saturating_mul(ORDERED_PER_VALUE_BYTES))
}

/// Bytes reserved per body byte for prompt preparation, at the body cap.
/// IDs-only tokenization retains the rendered prompt, NFC text (up to three
/// UTF-8 bytes per source byte), a four-byte symbol per pre-token byte, and
/// a block-minimum tournament. Normalization scratch and BPE scratch are not
/// live together; the ID vector stops at `caps::MAX_MODEL_LEN`.
///
/// `eidola-server-engine/tests/prepare_memory.rs` measures retained parse,
/// rendering, normalization and merging with allocate-before-free growth.
/// At the body caps and tournament boundaries above 16 MiB, its largest peak
/// beyond the separate tree allowance is below 20 times the body; 22 leaves
/// over 10% margin. Small requests use the same capped-body slot reservation: their
/// fixed window-sized ID vector can dominate their per-byte allocation ratio.
/// The high-water shapes are a space followed by U+0344
/// (twofold NFC expansion, just above a tournament allocation boundary), and
/// U+1D160 (threefold expansion). Combining 120,000 parameters with an expanding
/// value takes 671 MB at a 32 MiB body; U+1D160 alone takes 604 MB. Both peaks
/// include the retained tree; schema, argument and many-value rendering is tested.
/// The tree's separate reservation covers retained text and per-value costs.
/// The BPE model retains no word cache.
pub const PREPARED_PER_BODY_BYTE: u64 = 22;

/// Bytes a live request's ids keep per position of `MAX_MODEL_LEN`: the prompt
/// ids preparation leaves (a window-sized vector), and the engine's record of
/// the request, its prompt and its tokens grown one step at a time to the
/// window, with the growth's allocate-before-free overlap.
/// `eidola-server-engine`'s `tests/live_memory.rs` measures at most 43 a
/// position over a 2^16-position window filled by its prompt, by its output
/// or by half of each, the mock executor's own step records included.
pub const LIVE_IDS_PER_POSITION: u64 = 48;

/// Bytes a prepared request keeps per byte of its body beside its prompt ids
/// until its last token, with [`LIVE_PER_VALUE_BYTES`] a JSON value: its tool
/// schemas (which its output's reading checks calls against), its stop
/// sequences and its sampling. A description is not kept; names, properties
/// and enumerations are, each a node of the schema. `eidola-server-engine`'s
/// `tests/live_memory.rs` measures it over bodies of tools and stop
/// sequences up to the gateway's body cap.
pub const LIVE_PER_BODY_BYTE: u64 = 2;

/// Bytes a prepared request keeps per JSON value of its body beside
/// [`LIVE_PER_BODY_BYTE`] a byte: a kept schema node's fixed size.
pub const LIVE_PER_VALUE_BYTES: u64 = 32;

/// The node process's own fixed footprint beside its pools (runtime, engine
/// state, the model's host-side metadata): 4 GiB.
pub const PROCESS_HEADROOM_BYTES: u64 = 4 << 30;

/// The most requests a node prepares at once: reads and parses their bodies,
/// and renders and tokenizes their prompts. Preparation is CPU work on the
/// node's blocking pool, and the most memory a request takes; a request past
/// these waits for a slot holding only its admission permit.
pub const PREPARATION_SLOTS: u32 = 8;

/// A node's preparation slots: [`PREPARATION_SLOTS`], at most `MAX_REQUESTS`.
pub fn preparation_slots(sizing: &Sizing) -> u64 {
    u64::from(sizing.max_requests.min(PREPARATION_SLOTS))
}

/// The most a preparation slot holds, for bodies of up to
/// `MAX_REQUEST_BODY_BYTES` and `MAX_REQUEST_JSON_VALUES`: its body with its
/// strict parse and its order-preserving parse while `api::parse_request`
/// runs ([`read_slot_bytes`]; the second built once the first is dropped,
/// their nodes counted as if live at once), and then that order-preserving
/// tree while the prompt is rendered and tokenized ([`ordered_tree_bytes`]
/// plus body × [`PREPARED_PER_BODY_BYTE`]), the two counted as if held at once.
/// At the caps that is 1,082,130,432 bytes (1,032 MiB): 268.4 MB read, 813.7
/// MB prepared.
pub fn preparation_slot_bytes() -> u64 {
    let body = crate::engine_protocol::MAX_REQUEST_BODY_BYTES as u64;
    let values = crate::engine_protocol::MAX_REQUEST_JSON_VALUES as u64;
    read_slot_bytes(body, values)
        .saturating_add(ordered_tree_bytes(body, values))
        .saturating_add(body * PREPARED_PER_BODY_BYTE)
}

/// What a live request holds beside its ids, prepared request and output
/// reading, whatever its size: its stream's backlog of small events (taken
/// while under 1 MiB, `http::STREAM_BACKLOG_BYTES`; an event that alone is
/// larger is counted with the output's reading), its event buffer, and its
/// response's and reading's fixed state: 2 MiB.
pub const LIVE_FIXED_BYTES: u64 = 2 << 20;

/// The most a prepared request keeps from its preparation to its last token,
/// at worst, for a model of shape `shape`: per position of `MAX_MODEL_LEN`,
/// its ids ([`LIVE_IDS_PER_POSITION`]); per token of the most it generates
/// (`MAX_COMPLETION_TOKENS`, at most the window), its output's reading and
/// the events that give it out ([`Shape::output_bytes_per_token`]); what it
/// keeps from a body at `MAX_REQUEST_BODY_BYTES` and
/// `MAX_REQUEST_JSON_VALUES` ([`LIVE_PER_BODY_BYTE`] a byte,
/// [`LIVE_PER_VALUE_BYTES`] a value); and [`LIVE_FIXED_BYTES`].
pub fn live_request_bytes(shape: &Shape, sizing: &Sizing) -> u64 {
    let body = crate::engine_protocol::MAX_REQUEST_BODY_BYTES as u64;
    let values = crate::engine_protocol::MAX_REQUEST_JSON_VALUES as u64;
    let window = u64::from(sizing.max_model_len);
    let output = window.min(u64::from(crate::engine_protocol::MAX_COMPLETION_TOKENS));
    window
        .saturating_mul(LIVE_IDS_PER_POSITION)
        .saturating_add(output.saturating_mul(shape.output_bytes_per_token))
        .saturating_add(body.saturating_mul(LIVE_PER_BODY_BYTE))
        .saturating_add(values.saturating_mul(LIVE_PER_VALUE_BYTES))
        .saturating_add(LIVE_FIXED_BYTES)
}

/// The host memory a node's configuration commits it to, at worst, from its
/// own code paths (`http::chat`, `api::parse_request`, `pipeline::prepare`,
/// the engine's record and the response's reading), for a model of shape
/// `shape` and bodies of up to `MAX_REQUEST_BODY_BYTES` and
/// `MAX_REQUEST_JSON_VALUES`:
///
/// - the **preparation slots** ([`preparation_slots`] of them), each a
///   request whose body is read and parsed and whose prompt is prepared:
///   [`preparation_slot_bytes`];
/// - the **live requests**: `MAX_REQUESTS` admitted requests, each from its
///   preparation to its last token: [`live_request_bytes`]. A request in a
///   preparation slot is admitted too, so both can be full at once;
/// - the block tables' host mirror: `MAX_SEQS` × ⌈`MAX_MODEL_LEN` /
///   `KV_BLOCK_SIZE`⌉ `i32` entries per KV group ([`kv_groups`]: two, three
///   with drafting);
/// - [`PROCESS_HEADROOM_BYTES`].
pub fn host_memory_bytes(shape: &Shape, sizing: &Sizing) -> u64 {
    let preparing = preparation_slots(sizing).saturating_mul(preparation_slot_bytes());
    let live = u64::from(sizing.max_requests).saturating_mul(live_request_bytes(shape, sizing));
    let blocks_per_seq = u64::from(sizing.max_model_len).div_ceil(u64::from(sizing.kv_block_size));
    let tables = u64::from(sizing.max_seqs) * blocks_per_seq * 4 * kv_groups(sizing.draft_tokens);
    preparing + live + tables + PROCESS_HEADROOM_BYTES
}
