//! What the Record **keeps** of an exchange: bounded, and honest about it.
//!
//! The transport writes a `request` row for every request it sends
//! ([`crate::transport::record`]), with the request body this app sent and
//! the response body it read. Neither may keep an unbounded copy: a prompt is
//! the reader's own and may be arbitrarily long, a response is whatever a peer
//! chose to send, and every row is durable — in the profile database and its
//! WAL, with nothing pruning `request` rows to take the bytes back. So the
//! retention is capped at [`RECORD_BODY_MAX_BYTES`] per column, enforced as the
//! bytes arrive, and **a partial says it is one**: the seal states both numbers
//! in the payload itself, and names which side of the exchange it truncated.
//!
//! This module is the retention policy and nothing else: how an exchange
//! ended is the row's `error`, and how much of a response was read is the
//! transport's note beside the seal.

use serde_json::Value;

/// The most of one body a `request` row keeps — per column.
///
/// **A bound the Record needs and the exchange does not.** The prompt still
/// travels upstream whole and a delivered answer still reaches its reader;
/// what is bounded is what is *retained*, which is held in memory until the
/// row is written and then kept on disk. A megabyte is far past any answer a
/// person reads and far short of a size worth holding: an SSE transcript of a
/// 4k-token completion is tens of kilobytes.
pub(crate) const RECORD_BODY_MAX_BYTES: usize = 1 << 20;

/// A body on its way to the Record, kept to [`RECORD_BODY_MAX_BYTES`].
///
/// **Truncation is recorded as truncation.** A Record row holding the first
/// megabyte of a larger body and saying nothing would be a partial claiming to
/// be whole, which is the one thing this trail may never be — a reader opens it
/// to see what left this machine. So the seal states both numbers, in the
/// payload itself, in a form no upstream could have sent by accident.
#[derive(Default)]
pub(crate) struct RecordedBody {
    pub(crate) kept: Vec<u8>,
    pub(crate) received: usize,
    /// Bytes of stream padding received and not kept (see
    /// [`RecordedBody::push_event`]); counted in `received` too.
    pub(crate) padding: usize,
}

impl RecordedBody {
    /// Take more of the body, keeping only what fits under the cap — enforced
    /// here, as the bytes arrive, because sealing alone would keep the row
    /// honest while the memory was already spent.
    pub(crate) fn push(&mut self, bytes: &[u8]) {
        self.received += bytes.len();
        let room = RECORD_BODY_MAX_BYTES.saturating_sub(self.kept.len());
        if room > 0 {
            self.kept.extend_from_slice(&bytes[..room.min(bytes.len())]);
        }
    }

    /// Take one server-sent event and the terminator that ended it (empty for
    /// the unterminated rest of a stream) — **unless it is padding**, which is
    /// counted and not kept.
    ///
    /// The Eidola server writes its streams as fixed-size frames on a fixed
    /// tick, filling each with comment events, so that a network observer
    /// cannot read token lengths or timing off the ciphertext. That padding
    /// runs at the frame rate for as long as the answer does, so kept
    /// byte for byte it would fill the retention cap within seconds and push
    /// the answer itself out of the Record. A padding event
    /// ([`crate::is_padding_event`]: nothing but comments and blank lines)
    /// dispatches nothing, so omitting it loses nothing a reader could use,
    /// and the seal states how much was omitted.
    pub(crate) fn push_event(&mut self, event: &[u8], terminator: &[u8]) {
        if crate::is_padding_event(event) {
            let len = event.len() + terminator.len();
            self.received += len;
            self.padding += len;
        } else {
            self.push(event);
            self.push(terminator);
        }
    }

    /// The bytes to record for a **response**, with the cap's note when they
    /// are not all of them, and nothing about how the response ended — that is
    /// the caller's ending to state (see the module doc).
    ///
    /// A body kept whole has its [`SECRET_MEMBERS`] withheld. One the cap cut
    /// cannot be parsed to find them, so it is withheld whole if it names any.
    ///
    /// `read_to_end` is whether the read ran to the upstream's own end, because
    /// only then is `received` the response's size rather than how far this app
    /// got.
    pub(crate) fn seal_response(self, read_to_end: bool) -> Vec<u8> {
        let received = self.received - self.padding;
        let (kept, received) = if received == self.kept.len() {
            let kept = withhold_from_body(self.kept);
            let len = kept.len();
            (kept, len)
        } else if names_a_secret_member(&self.kept) {
            (WITHHELD_BODY.as_bytes().to_vec(), WITHHELD_BODY.len())
        } else {
            (self.kept, received)
        };
        let mut out = seal_recorded_body(kept, received, RecordedSide::Response { read_to_end });
        if self.padding > 0 {
            out.extend_from_slice(
                format!(
                    "\n\n[eidola: {} bytes of stream padding (events carrying only comments \
                     or blank lines, which carry no data) were received and not kept.]\n",
                    self.padding
                )
                .as_bytes(),
            );
        }
        out
    }

    /// The bytes to record for a **request** body.
    ///
    /// **There is no ending to state here, and that is why this seal is its
    /// own.** A request body was constructed by this app and handed to the
    /// transport in one piece, so nothing about how it *ended* can be in
    /// question — only the retention cap can make the row a partial, and the
    /// cap's own note says exactly that. Every seal names its class, so the
    /// absence of an ending is a stated fact rather than a forgotten one.
    ///
    /// **And the cap's note is a request's note** ([`RecordedSide`]): a shared
    /// wording had this column saying it kept part of a "response" whose
    /// remainder "was delivered", which is the other side's story told about
    /// these bytes.
    pub(crate) fn seal_request(self) -> Vec<u8> {
        seal_recorded_body(self.kept, self.received, RecordedSide::Request)
    }
}

/// Which side of an exchange a recorded body is.
///
/// **The cap's note names the side it truncated, because the Record's whole
/// value is that it describes itself.** One wording for both columns had the
/// `request_body` column saying it kept part of a "response" whose remainder
/// "was delivered" — response words, on the bytes this app *sent*, so a reader
/// looking at a truncated exchange could not tell which half was cut. And each
/// side's note says exactly what it knows: a request's size is known, because
/// this app built it whole, while a response's remainder was **received**, and
/// whether it then reached anyone is the ending's to say, not this note's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RecordedSide {
    /// A body this app constructed in one piece.
    Request,
    /// A body an upstream sent to this app. `read_to_end` is whether the read
    /// ran to the upstream's own end — only then is the byte count read the
    /// response's size; otherwise it is a lower bound, and the note says so.
    Response { read_to_end: bool },
}

impl RecordedSide {
    fn cap_note(self, kept: usize, received: usize) -> String {
        match self {
            // The size is known — this app built the body whole — but not
            // whether it was sent: a row is also written for a request
            // refused before sending or one whose send failed, and the row's
            // status and error are what say which.
            RecordedSide::Request => format!(
                "\n\n[eidola: this Record entry keeps the first {kept} bytes of a {received}-byte \
                 request. The rest was not retained.]\n"
            ),
            // Received, never "delivered": whether these bytes reached a
            // reader is not this note's to say, and the endings that do say
            // it would be contradicted on the same row by a note that did.
            RecordedSide::Response { read_to_end: true } => format!(
                "\n\n[eidola: this Record entry keeps the first {kept} bytes of a {received}-byte \
                 response. The rest was received and not retained.]\n"
            ),
            // **A read this app stopped knows how far it got, not how large the
            // response was** — `received` is a prefix, so naming it as the
            // size would understate the body and contradict the ending's note
            // on the same row. Stated as the lower bound it is.
            RecordedSide::Response { read_to_end: false } => format!(
                "\n\n[eidola: this Record entry keeps the first {kept} of the {received} bytes \
                 this app read of the response before it stopped reading; the response was at \
                 least that large. The rest of what was read was not retained.]\n"
            ),
        }
    }
}

/// Take a whole body down to what the Record keeps, saying so — and saying
/// which side it is — if it did.
fn seal_recorded_body(mut kept: Vec<u8>, received: usize, side: RecordedSide) -> Vec<u8> {
    if kept.len() > RECORD_BODY_MAX_BYTES {
        kept.truncate(RECORD_BODY_MAX_BYTES);
    }
    if received <= kept.len() {
        return kept;
    }
    let note = side.cap_note(kept.len(), received);
    kept.extend_from_slice(note.as_bytes());
    kept
}

/// What the Record keeps of a request body this app sent — bounded, and
/// honest about it. See [`RecordedBody::seal_request`].
///
/// **The request still travels whole**; what is bounded is what is kept.
///
/// A JSON body is kept as it was sent, less what carries a secret or nothing:
///
/// - **Its spend credentials are not kept**
///   (`eidola_common::spend_credentials::CREDENTIALS_MEMBER`): a spend proof
///   may not land in a durable local log.
/// - **Its `cache_key` is withheld.** The prefix-cache key is secret
///   ([`crate::prefix_cache`]) and the Record is a surface people read, so the
///   row says a key was sent — its value replaced by [`WITHHELD_CACHE_KEY`],
///   which is a key's length, so withholding it changes no size — and never
///   which.
/// - **Its other [`SECRET_MEMBERS`] are withheld**, as in a response.
/// - **Its padding is not kept**: the trailing spaces an Eidola request is
///   padded with to its size bucket
///   (`eidola_common::stream_shape::pad_request_body`), which carry nothing.
///
/// What is kept parses as the JSON that was sent: a continuation is built
/// from the request its answer was written to, as the Record holds it. Any
/// other body is kept as it was sent.
pub(crate) fn recorded_request(sent: &[u8]) -> Vec<u8> {
    use eidola_common::spend_credentials::CREDENTIALS_MEMBER;
    let unpadded = eidola_common::stream_shape::unpadded(sent);
    let mut kept = RecordedBody::default();
    match serde_json::from_slice::<Value>(unpadded) {
        Ok(mut body) => {
            let mut changed = withhold_secret_members(&mut body);
            if body.get("cache_key").is_some() {
                crate::prefix_cache::scrub_body_key(&mut body);
                changed = true;
            }
            if let Some(object) = body.as_object_mut() {
                changed |= object.remove(CREDENTIALS_MEMBER).is_some();
                if let Some(key) = object.get_mut("cache_key") {
                    *key = Value::String(WITHHELD_CACHE_KEY.to_string());
                }
            }
            if changed {
                kept.push(body.to_string().as_bytes());
            } else {
                kept.push(unpadded);
            }
        }
        Err(_) => kept.push(sent),
    }
    kept.seal_request()
}

/// Top-level members of a JSON body, sent or received, whose value is a
/// secret the Record never keeps: an account's secret, an issuance's
/// idempotency key and authorization, the blinded request and signed
/// response that become credentials, and the billing portal's and
/// checkout's session links, each a way into the account while it lasts. A
/// new member that carries one belongs here. Only the top level is read: a chat body's tools may name a property
/// `secret`, and a continuation resends that body as the Record holds it.
pub(crate) const SECRET_MEMBERS: &[&str] = &[
    "secret",
    "idempotency_key",
    "authorization",
    "issuance_request",
    "issuance_response",
    "portal_url",
    "checkout_url",
];

/// What the Record shows in place of a secret member's value.
pub(crate) const WITHHELD_VALUE: &str = "<redacted>";

/// What the Record shows in place of a body the cap cut that names a secret
/// member: it cannot be parsed to withhold only the value.
pub(crate) const WITHHELD_BODY: &str = "[eidola: this body was cut at the Record's cap and names a secret member, so none of it \
     is kept.]";

/// Replace the value of each of `body`'s top-level [`SECRET_MEMBERS`] with
/// [`WITHHELD_VALUE`]. Returns whether there was one.
fn withhold_secret_members(body: &mut Value) -> bool {
    let Some(object) = body.as_object_mut() else {
        return false;
    };
    let mut withheld = false;
    for member in SECRET_MEMBERS {
        if let Some(value) = object.get_mut(*member) {
            *value = Value::String(WITHHELD_VALUE.to_string());
            withheld = true;
        }
    }
    withheld
}

/// A whole received body with its [`SECRET_MEMBERS`] withheld, or as it
/// came when it is not JSON, or names none, unless it names one where it
/// cannot be parsed (a stream's events, say), when none of it is kept.
fn withhold_from_body(kept: Vec<u8>) -> Vec<u8> {
    match serde_json::from_slice::<Value>(&kept) {
        Ok(mut body) => match withhold_secret_members(&mut body) {
            true => body.to_string().into_bytes(),
            false => kept,
        },
        Err(_) if names_a_secret_member(&kept) => WITHHELD_BODY.as_bytes().to_vec(),
        Err(_) => kept,
    }
}

/// Whether `bytes` hold one of [`SECRET_MEMBERS`] as a JSON member name:
/// quoted and followed by a colon. A model's text quoting the word is
/// escaped inside its string, so it is not one.
fn names_a_secret_member(bytes: &[u8]) -> bool {
    SECRET_MEMBERS.iter().any(|member| {
        let name = format!("\"{member}\"");
        bytes
            .windows(name.len())
            .enumerate()
            .filter(|(_, window)| *window == name.as_bytes())
            .any(|(at, _)| {
                bytes[at + name.len()..]
                    .iter()
                    .find(|b| !b.is_ascii_whitespace())
                    == Some(&b':')
            })
    })
}

/// What the Record shows in place of a request's prefix-cache key — exactly
/// as long as the key's text, so withholding it changes no size.
pub(crate) const WITHHELD_CACHE_KEY: &str = "[withheld: this request's prefix-cache key]";
const _: () =
    assert!(WITHHELD_CACHE_KEY.len() == eidola_common::engine_protocol::CACHE_KEY_TEXT_LEN);

#[cfg(test)]
mod tests {
    use super::*;

    /// The Record says a key was sent and never which; a keyless body is kept
    /// byte for byte.
    #[test]
    fn a_requests_cache_key_is_withheld_from_the_record() {
        let key = "AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8";
        let messages = [serde_json::json!({"role": "user", "content": "hi"})];
        let keyed = eidola_common::chat_completion_request_body(
            "m",
            &messages,
            16,
            &[],
            false,
            false,
            Some(key),
            None,
        );
        let kept = String::from_utf8(recorded_request(keyed.to_string().as_bytes())).unwrap();
        assert!(!kept.contains(key), "{kept}");
        let parsed: Value = serde_json::from_str(&kept).unwrap();
        assert_eq!(parsed["cache_key"], WITHHELD_CACHE_KEY);
        assert_eq!(parsed["messages"], keyed["messages"]);
        // The caller's body still carries the key it sends.
        assert_eq!(keyed["cache_key"], key);

        let keyless = eidola_common::chat_completion_request_body(
            "m",
            &messages,
            16,
            &[],
            false,
            false,
            None,
            None,
        );
        assert_eq!(
            recorded_request(keyless.to_string().as_bytes()),
            keyless.to_string().into_bytes()
        );
    }

    /// Past the retention cap, the seal states the size of the body that was
    /// **sent**, key and all — not the size of the copy the Record withheld it
    /// from.
    #[test]
    fn a_withheld_keys_request_past_the_cap_states_the_size_that_was_sent() {
        let key = "AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8";
        let messages = [serde_json::json!({
            "role": "user",
            "content": "x".repeat(RECORD_BODY_MAX_BYTES + 4096),
        })];
        let keyed = eidola_common::chat_completion_request_body(
            "m",
            &messages,
            16,
            &[],
            false,
            false,
            Some(key),
            None,
        );
        let sent = keyed.to_string().len();
        let kept =
            String::from_utf8_lossy(&recorded_request(keyed.to_string().as_bytes())).into_owned();
        assert!(!kept.contains(key));
        let tail = &kept[kept.len() - 300..];
        assert!(
            tail.contains(&format!(
                "first {RECORD_BODY_MAX_BYTES} bytes of a {sent}-byte request"
            )),
            "{tail}"
        );
    }

    /// Under the cap, withholding the key adds no truncation note: the kept
    /// copy is whole.
    #[test]
    fn a_withheld_key_is_not_a_truncation() {
        let key = "AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8";
        let messages = [serde_json::json!({"role": "user", "content": "hi"})];
        let keyed = eidola_common::chat_completion_request_body(
            "m",
            &messages,
            16,
            &[],
            false,
            false,
            Some(key),
            None,
        );
        let kept = String::from_utf8(recorded_request(keyed.to_string().as_bytes())).unwrap();
        assert_eq!(kept.len(), keyed.to_string().len());
        assert!(!kept.contains("[eidola:"), "{kept}");
    }

    /// A request's note is a request's: it states the size this app built and
    /// claims nothing about sending, delivering or receiving.
    #[test]
    fn a_truncated_request_says_it_is_a_request() {
        let body = serde_json::json!({ "prompt": "x".repeat(RECORD_BODY_MAX_BYTES + 4096) });
        let sealed = recorded_request(body.to_string().as_bytes());
        let text = String::from_utf8_lossy(&sealed);
        let tail = &text[text.len().saturating_sub(300)..];
        assert!(tail.contains("-byte request"), "{tail}");
        assert!(
            !tail.contains("response") && !tail.contains("delivered") && !tail.contains("sent"),
            "{tail}"
        );
        assert!(sealed.len() < RECORD_BODY_MAX_BYTES + 1024);
    }

    /// A body under the cap is kept byte-for-byte, with nothing appended.
    #[test]
    fn a_body_under_the_cap_is_kept_whole() {
        let body = serde_json::json!({ "prompt": "hi" });
        assert_eq!(
            recorded_request(body.to_string().as_bytes()),
            body.to_string().into_bytes()
        );
        let mut response = RecordedBody::default();
        response.push(b"data: hi\n\n");
        assert_eq!(response.seal_response(true), b"data: hi\n\n".to_vec());
    }

    /// **The cap bounds what is held, not only what is written**: a stream
    /// is kept to the cap as its bytes arrive, so the process never carries
    /// more of a long answer than the Record will keep, and the seal says
    /// how much arrived.
    #[test]
    fn a_recorded_body_never_holds_more_than_its_cap() {
        let mut body = RecordedBody::default();
        let chunk = vec![b'x'; 64 * 1024];
        for _ in 0..40 {
            body.push(&chunk);
            assert!(
                body.kept.len() <= RECORD_BODY_MAX_BYTES,
                "retention is bounded as the stream runs, not at the end: {} bytes",
                body.kept.len()
            );
        }
        let received = body.received;
        assert_eq!(received, 40 * chunk.len(), "and it counts what really came");
        let sealed = body.seal_response(true);
        let text = String::from_utf8_lossy(&sealed);
        assert!(
            text.contains(&format!("{received}-byte response")),
            "a partial says how much it is not: {}",
            &text[text.len().saturating_sub(200)..]
        );
        assert!(sealed.len() > RECORD_BODY_MAX_BYTES);
        assert!(sealed.len() < RECORD_BODY_MAX_BYTES + 1024);
    }

    /// Padding events are counted and not kept; everything else is kept in
    /// order, and the seal says how much padding there was. A body with none
    /// seals exactly as before.
    #[test]
    fn stream_padding_is_counted_and_not_kept() {
        let mut body = RecordedBody::default();
        body.push_event(b": ", b"\n\n");
        body.push_event(b"data: {\"a\":1}", b"\n\n");
        body.push_event(b"", b"\n\n");
        body.push_event(b"\n:   ", b"\n\n");
        body.push_event(b"id: 1\ndata: [DONE]", b"\n\n");
        assert_eq!(body.padding, 4 + 2 + 7);
        let sealed = String::from_utf8(body.seal_response(true)).unwrap();
        assert!(
            sealed.starts_with(
                "data: {\"a\":1}\n\nid: 1\ndata: [DONE]\n\n\n\n[eidola: 13 bytes of stream padding"
            ),
            "{sealed}"
        );

        let mut plain = RecordedBody::default();
        plain.push_event(b"data: x", b"\n\n");
        assert_eq!(plain.seal_response(true), b"data: x\n\n".to_vec());
    }

    /// A response read to its end names its size; one this app stopped reading
    /// names only a lower bound.
    #[test]
    fn a_stopped_read_states_a_lower_bound_rather_than_a_size() {
        let mut whole = RecordedBody::default();
        whole.push(&vec![b'x'; RECORD_BODY_MAX_BYTES + 10]);
        let whole = String::from_utf8_lossy(&whole.seal_response(true)).to_string();
        assert!(
            whole.contains("-byte response"),
            "{}",
            &whole[whole.len() - 200..]
        );

        let mut stopped = RecordedBody::default();
        stopped.push(&vec![b'x'; RECORD_BODY_MAX_BYTES + 10]);
        let stopped = String::from_utf8_lossy(&stopped.seal_response(false)).to_string();
        assert!(
            stopped.contains("at least that large"),
            "{}",
            &stopped[stopped.len() - 300..]
        );
    }

    /// An Eidola request's padding and spend credentials are not kept, and
    /// what is kept parses as the body that was sent.
    #[test]
    fn a_requests_padding_and_spend_are_not_kept() {
        let body = serde_json::json!({ "prompt": "hi" });
        let mut spent = body.clone();
        spent[eidola_common::spend_credentials::CREDENTIALS_MEMBER] =
            serde_json::json!([{ "token": "a-spend-proof" }]);
        let padded =
            eidola_common::stream_shape::pad_request_body(spent.to_string().into_bytes(), 1 << 16);
        assert!(padded.len() > spent.to_string().len());
        let kept = recorded_request(&padded);
        assert_eq!(serde_json::from_slice::<Value>(&kept).unwrap(), body);
    }

    #[test]
    fn a_bodys_secret_members_keep_their_names_and_lose_their_values() {
        let sent = serde_json::json!({
            "issuance_request": "blinded",
            "credits": 5,
            "idempotency_key": "ab12",
        });
        let kept: Value =
            serde_json::from_slice(&recorded_request(sent.to_string().as_bytes())).unwrap();
        assert_eq!(
            kept,
            serde_json::json!({
                "issuance_request": WITHHELD_VALUE,
                "credits": 5,
                "idempotency_key": WITHHELD_VALUE,
            })
        );

        let mut answer = RecordedBody::default();
        answer.push(br#"{"account_id":"a","secret":"s3cret"}"#);
        let kept: Value = serde_json::from_slice(&answer.seal_response(true)).unwrap();
        assert_eq!(
            kept,
            serde_json::json!({ "account_id": "a", "secret": WITHHELD_VALUE })
        );
    }

    /// Only the top level is read: a tool's schema may name a property
    /// `secret`, and a continuation resends the body as the Record holds it.
    #[test]
    fn a_secret_member_below_the_top_level_is_kept() {
        let sent = serde_json::json!({
            "tools": [{ "parameters": { "properties": { "secret": { "type": "string" } } } }],
        });
        let kept: Value =
            serde_json::from_slice(&recorded_request(sent.to_string().as_bytes())).unwrap();
        assert_eq!(kept, sent);
    }

    /// A stream is not one JSON document, so it is searched for a secret
    /// member's name instead. A model's text quoting the word is not one.
    #[test]
    fn a_body_that_cannot_be_parsed_is_withheld_only_if_it_names_a_secret() {
        let quoted = b"data: {\"choices\":[{\"delta\":{\"content\":\"secret\"}}]}\n\n";
        let mut stream = RecordedBody::default();
        stream.push(quoted);
        assert_eq!(stream.seal_response(true), quoted.to_vec());

        let mut named = RecordedBody::default();
        named.push(b"data: {\"secret\" : \"s3cret\"}\n\n");
        assert_eq!(named.seal_response(true), WITHHELD_BODY.as_bytes());

        // Cut at the cap, a document cannot be parsed either.
        let mut cut = RecordedBody::default();
        cut.push(br#"{"secret":"s3cret","pad":""#);
        cut.push(&vec![b'x'; RECORD_BODY_MAX_BYTES]);
        let sealed = cut.seal_response(true);
        assert!(sealed.starts_with(WITHHELD_BODY.as_bytes()));
        assert!(!sealed.windows(6).any(|w| w == b"s3cret"));
    }
}
