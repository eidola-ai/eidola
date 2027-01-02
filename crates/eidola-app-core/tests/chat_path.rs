//! End-to-end tests for `AppCore::chat` / `chat_stream` against an in-process
//! mock upstream (see `chat_harness`). Among what they cover:
//!
//! * **Failure-path bus emissions** — the exit-point table in
//!   `tests/bus.rs` was asserted-by-inspection only. Each typed-failure test
//!   here asserts BOTH the returned error AND the emitted `Change`s, turning a
//!   table row into an executed test.
//! * **Auto-provisioning** — `look_for_inputs` had only a
//!   pure-decision unit test; `auto_provisioning_*` here drives the empty-wallet
//!   + funded-account path all the way through a successful chat.
//!
//! Several tests also pin the **exact rendered upstream bytes** (roles +
//! `#<handle> · <label>` headers + the system message) via `chat_bodies()` —
//! see `single_agent_thread_renders_alternating_roles_with_headers`,
//! `branch_reply_sends_only_its_branch_context`,
//! `regenerate_sends_only_upstream_context_at_current_versions`, and
//! `model_emitted_header_is_stripped_before_persisting`. The multi-agent role
//! split lives in `tests/participants_orchestration.rs`.
//!
//! Determinism: the mock is in-process over loopback HTTP with no real network
//! and, but for the connection-reuse tests at the end, no attestation handshake
//! (the `with_test_http_client` seam). Those put an in-process attestation
//! shim in front of the mock (`chat_harness::core_behind_shim`) and attest
//! every connection with the production verifier.

mod chat_harness;

use eidola_common::items::Item;

use chat_harness::{
    ChatBehavior, DEFAULT_AGENT_LABEL, FLAT_MODEL, FLAT_PRICE, HUMAN_LABEL, KeyWindow, MODEL,
    MockConfig, MockServer, RefundMode, Stamps, THREAD_MAP_NOTE, THREAD_MAP_TOOLS_NOTE,
    TRAILING_BLOCK_NOTE, flat_messages, map_entry, roster, system_message, system_message_with,
    thread_map, trailing, with_account,
};
use eidola_app_core::changes::{Change, ChangeEvent};
use eidola_app_core::error::{AppError, IssuerKeyRefusal};
use eidola_app_core::{AppCore, ChatStreamEvent, DEFAULT_ALLOCATION_CREDITS, ProvisionOutcome};

/// The generic system prompt the seeded default template agent carries (mirrors
/// `db::DEFAULT_AGENT_SYSTEM_PROMPT`). Participant-aware turns prepend it as the
/// leading `system` message, so context assertions include it (Participants v1).
const SEEDED_SYSTEM_PROMPT: &str = "You are a helpful assistant. Answer clearly and concisely.";

// ---------------------------------------------------------------------------
// Harness: run an async test body on a dedicated OS thread.
//
// `AppCore` owns its own multi-thread tokio runtime; dropping it while another
// runtime is active on the same thread panics. We run each test body — and the
// `AppCore` Drop — on a plain OS thread that builds the mock + core inside its
// own runtime (`AppCore::runtime().block_on`). Mirrors `tests/bus.rs`.
// ---------------------------------------------------------------------------

fn run<F>(f: F)
where
    F: FnOnce() + Send + 'static,
{
    std::thread::spawn(f).join().unwrap();
}

/// Drain all currently-available bus messages (non-blocking).
fn drain(rx: &mut tokio::sync::broadcast::Receiver<ChangeEvent>) -> Vec<Change> {
    let mut out = Vec::new();
    loop {
        match rx.try_recv() {
            Ok(c) => out.push(c.change),
            Err(tokio::sync::broadcast::error::TryRecvError::Empty) => break,
            Err(tokio::sync::broadcast::error::TryRecvError::Closed) => break,
            Err(tokio::sync::broadcast::error::TryRecvError::Lagged(n)) => {
                panic!("test receiver lagged by {n}");
            }
        }
    }
    out
}

fn space_changes(changes: &[Change]) -> Vec<&Change> {
    changes
        .iter()
        .filter(|c| matches!(c, Change::Space(_)))
        .collect()
}

/// The id of the one space this core holds — what a `chat`/`chat_stream` with
/// no space id created on its way to a failure. Panics if the space was not
/// persisted, which is the property these failure tests are asserting: the
/// saved thought survives the turn that failed around it.
fn only_space(core: &AppCore) -> String {
    let spaces = core
        .runtime()
        .block_on(core.list_spaces(false))
        .expect("list spaces");
    assert_eq!(
        spaces.len(),
        1,
        "expected exactly one space to have been created"
    );
    spaces[0].id.clone()
}

/// The most recently active space — [`only_space`] for a core that has more
/// than one, `list_spaces` being ordered by `last_activity_at DESC`.
fn latest_space(core: &AppCore) -> String {
    let spaces = core
        .runtime()
        .block_on(core.list_spaces(false))
        .expect("list spaces");
    spaces.first().expect("a space was created").id.clone()
}

/// Build a mock + a core wired to it (see `chat_harness::core_for`). Callers
/// add an account via `with_account` when they want the auto-provisioning path.
fn setup(config: MockConfig) -> (MockServer, AppCore, tempfile::TempDir) {
    chat_harness::core_for(config)
}

/// Wait until the mock has received more than `past` completion requests: a
/// turn whose request has reached the upstream has taken its claim and its
/// hold, which come before the request. The mock's `chat_delay_ms` then holds
/// the turn there.
async fn until_upstream_reached(mock: &MockServer, past: u64) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while mock.chat_hits() <= past {
        assert!(
            std::time::Instant::now() < deadline,
            "the turn never reached the upstream"
        );
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
}

/// Wait until this core has started `count` engine processes: a load whose
/// process is running is past its reservation and waits for it to be ready.
#[cfg(feature = "desktop")]
async fn until_engine_started(core: &AppCore, count: u64) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while core.test_engine_spawn_count() < count {
        assert!(
            std::time::Instant::now() < deadline,
            "the engine was never started"
        );
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
}

/// The captured request holds what the shared constructor puts in one, and
/// nothing else: the harness shows a request for items in that shape
/// (`chat_harness::items::as_chat`), having read what was sent by the
/// gateway's strict type. Every input is read from the capture, so a field
/// added at either dispatch call site makes this comparison fail.
fn assert_shared_request_body(body: &serde_json::Value) {
    let model = body["model"].as_str().expect("wire model");
    let messages = body["messages"].as_array().expect("messages array");
    let max_completion_tokens = u32::try_from(
        body["max_completion_tokens"]
            .as_u64()
            .expect("completion-token limit"),
    )
    .expect("completion-token limit fits u32");
    let tools = body
        .get("tools")
        .and_then(|tools| tools.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    assert_eq!(
        body.get("stream").and_then(|stream| stream.as_bool()),
        Some(true),
        "every turn asks for a stream"
    );
    let include_usage = body
        .get("stream_options")
        .and_then(|options| options.get("include_usage"))
        .and_then(|include_usage| include_usage.as_bool())
        == Some(true);

    assert_eq!(
        body,
        &eidola_common::chat_completion_request_body(
            model,
            messages,
            max_completion_tokens,
            tools,
            true,
            include_usage,
            None,
        ),
        "dispatch must send exactly the shared chat request body"
    );
    assert!(
        body.get("cache_key").is_none(),
        "the client sends no prefix-cache key"
    );
}

// ===========================================================================
// Happy path
// ===========================================================================

/// **A turn's recorded duration covers the answer's generation.** The gateway
/// answers with a stream that opens before the model has produced anything,
/// so the response is timed when the whole answer has been read, not when
/// the stream opened.
#[test]
fn a_turns_duration_covers_its_generation() {
    run(|| {
        let answer_ms = 400;
        let (_mock, core, _dir) = setup(MockConfig {
            answer_ms,
            ..MockConfig::default()
        });
        with_account(&core);
        core.runtime()
            .block_on(core.chat("How do tides work?".into(), MODEL.into(), None))
            .expect("chat should succeed");
        let requests = core
            .runtime()
            .block_on(core.list_requests(20, 0))
            .expect("requests");
        let chats: Vec<_> = requests
            .iter()
            .filter(|r| r.path == chat_harness::items::PATH)
            .collect();
        assert_eq!(chats.len(), 1);
        let duration = chats[0].duration_ms.expect("a duration");
        assert!(
            duration >= answer_ms as i64,
            "recorded {duration} ms for an answer that took {answer_ms} ms to arrive"
        );
    })
}

#[test]
fn chat_persists_and_emits() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig::default());
        with_account(&core);
        let mut rx = core.subscribe_changes();

        let result = core
            .runtime()
            .block_on(core.chat("How do tides work?".into(), MODEL.into(), None))
            .expect("chat should succeed");

        // Returned usage + charge.
        assert_eq!(result.input_tokens, Some(11));
        assert_eq!(result.output_tokens, Some(5));
        assert!(result.credits_charged > 0);
        assert_eq!(result.content, "Hello from the mock.");

        let changes = drain(&mut rx);
        // SpaceIndex (new space + auto-title), Space(id), Wallet, Record all
        // emitted on success. Wallet appears twice: once at spend start, once
        // on final success.
        assert!(changes.contains(&Change::SpaceIndex), "got {changes:?}");
        assert!(
            changes.contains(&Change::Space(result.space_id.clone())),
            "got {changes:?}"
        );
        assert!(
            changes.contains(&Change::Wallet(
                eidola_app_core::EIDOLA_BACKEND_ID.to_string()
            )),
            "got {changes:?}"
        );
        assert!(changes.contains(&Change::Record), "got {changes:?}");

        // Persistence: space, user + assistant turns, request row.
        let messages = core
            .runtime()
            .block_on(core.get_space_messages(result.space_id.clone()))
            .expect("messages");
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].role, eidola_app_core::PostRole::User);
        assert_eq!(messages[0].content, "How do tides work?");
        assert_eq!(messages[1].role, eidola_app_core::PostRole::Assistant);
        assert_eq!(messages[1].content, "Hello from the mock.");

        let spaces = core
            .runtime()
            .block_on(core.list_spaces(false))
            .expect("spaces");
        assert_eq!(spaces.len(), 1);
        assert_eq!(spaces[0].title.as_deref(), Some("How do tides work?"));

        let requests = core
            .runtime()
            .block_on(core.list_requests(20, 0))
            .expect("requests");
        // **Every request the turn made is in the Record**, the catalog
        // fetch and the account service's included, each with its status.
        let mut paths: Vec<(&str, &str, Option<i64>)> = requests
            .iter()
            .map(|r| (r.method.as_str(), r.path.as_str(), r.response_status))
            .collect();
        paths.reverse();
        assert_eq!(
            paths,
            vec![
                ("GET", "/v1/models", Some(200)),
                ("GET", "/v1/accounts", Some(200)),
                ("GET", "/v1/account/balances", Some(200)),
                ("GET", "/v1/keys", Some(200)),
                ("POST", "/v1/account/credentials", Some(200)),
                ("POST", "/v1/credentials/issue", Some(200)),
                ("POST", chat_harness::items::PATH, Some(200)),
            ]
        );
        // The account's credential is kept as it was sent.
        let authorized = requests
            .iter()
            .find(|r| r.path == "/v1/account/credentials")
            .expect("the issuance authorization's row");
        let detail = request_detail(&core, &authorized.id);
        let headers = detail.request_headers.expect("its headers");
        let secret = base64::Engine::encode(
            &base64::engine::general_purpose::STANDARD,
            "00000000-0000-0000-0000-000000000001:mock-secret",
        );
        assert!(headers.contains(&format!("Basic {secret}")), "{headers}");

        // Issuance is kept whole: the idempotency key, the authorization, the
        // blinded request and the signed answer.
        let json = |bytes: Option<Vec<u8>>| -> serde_json::Value {
            serde_json::from_slice(&bytes.expect("a body")).expect("JSON")
        };
        let kept = |body: &serde_json::Value, member: &str| {
            assert!(
                body[member].as_str().is_some_and(|v| !v.is_empty()),
                "{member}: {body}"
            );
        };
        let sent = json(detail.request_body);
        let answered = json(detail.response_body);
        kept(&sent, "idempotency_key");
        kept(&sent, "issuance_request");
        kept(&answered, "authorization");
        assert!(answered["credits"].is_i64(), "{answered}");
        let issued = requests
            .iter()
            .find(|r| r.path == "/v1/credentials/issue")
            .expect("the issuance's row");
        let detail = request_detail(&core, &issued.id);
        let sent = json(detail.request_body);
        let answered = json(detail.response_body);
        kept(&sent, "issuance_request");
        kept(&sent, "authorization");
        kept(&answered, "issuance_response");

        // The inline refund recovered a successor credential — no recovery hit.
        assert_eq!(mock.refund_hits(), 0);
        assert_eq!(mock.chat_hits(), 1);

        // Participants v1: the fresh chat space was instantiated from the
        // default template, so it carries the shared human "You" and the
        // template's agent (model = MODEL = DEFAULT_MODEL) from birth.
        let participants = core
            .runtime()
            .block_on(core.list_space_participants(result.space_id.clone()))
            .expect("participants");
        assert_eq!(
            participants.len(),
            2,
            "the shared human + one agent; got {participants:?}"
        );
        let human = participants
            .iter()
            .find(|p| p.kind == eidola_app_core::ParticipantKind::Human)
            .expect("human participant");
        assert_eq!(human.label, "User");
        let agent = participants
            .iter()
            .find(|p| p.kind == eidola_app_core::ParticipantKind::Agent)
            .expect("agent participant");
        assert_eq!(agent.model_ref.as_deref(), Some(MODEL));

        // The persisted actions carry real participant identities: the user
        // turn is the human, the inference is the responding agent.
        let tree = core
            .runtime()
            .block_on(core.get_space_tree(result.space_id.clone()))
            .expect("tree");
        let user_post = tree
            .iter()
            .find(|n| n.action_type == eidola_app_core::ActionType::UserInput)
            .expect("user post");
        assert_eq!(
            user_post.participant.kind,
            eidola_app_core::ParticipantKind::Human
        );
        assert_eq!(user_post.participant.label, "User");
        let inference = tree
            .iter()
            .find(|n| n.action_type == eidola_app_core::ActionType::Inference)
            .expect("inference post");
        assert_eq!(
            inference.participant.kind,
            eidola_app_core::ParticipantKind::Agent
        );
        assert!(!inference.action_id.is_empty());
    });
}

/// **The eagerly-created space's first message is an ordinary post.**
///
/// A client that creates the space when its window opens
/// (`create_space_with_id`) then sends into a space that already exists, so
/// the send path instantiates nothing: exactly one space before and after, the
/// row is the one the client named, and the only listing change the turn
/// causes is the auto-title. This is the property that lets the GUI address a
/// new conversation by a real id from its first frame.
#[test]
fn a_first_message_into_a_pre_created_space_instantiates_nothing() {
    run(|| {
        let (_mock, core, _dir) = setup(MockConfig::default());
        with_account(&core);

        let space_id = eidola_app_core::new_space_id();
        core.runtime()
            .block_on(core.create_space_with_id(space_id.clone(), None))
            .expect("the space is created when its window opens");
        assert_eq!(only_space(&core), space_id);

        let mut rx = core.subscribe_changes();
        let result = core
            .runtime()
            .block_on(core.chat(
                "First question".into(),
                MODEL.into(),
                Some(space_id.clone()),
            ))
            .expect("the first message is an ordinary post into an existing space");
        assert_eq!(result.space_id, space_id, "no second space was minted");
        assert_eq!(
            only_space(&core),
            space_id,
            "the send path instantiates nothing"
        );

        // `SpaceIndex` here is the auto-title, not a creation: the space was
        // already in the listing before the turn ran.
        let changes = drain(&mut rx);
        assert!(changes.contains(&Change::SpaceIndex), "got {changes:?}");
        assert!(changes.contains(&Change::Space(space_id.clone())));
        let titled = core
            .runtime()
            .block_on(core.list_spaces(false))
            .expect("spaces");
        assert_eq!(titled[0].title.as_deref(), Some("First question"));

        // One user turn and one reply, in the space the client named.
        let messages = core
            .runtime()
            .block_on(core.get_space_messages(space_id))
            .expect("messages");
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].role, eidola_app_core::PostRole::User);
    });
}

/// REGRESSION: **a turn on a flat-priced model is held at its flat price.**
///
/// The turn path copied the catalog's token rates into its pricing tuple and
/// dropped `per_request`, so a model the server prices per request — zero
/// token rates — was refused as a zero charge before it was asked anything.
/// The hold is the server's `worst_case_cost` for that model: the request fee
/// and the flat price, whatever the request holds. Read off the spend proof
/// the turn presented.
#[test]
fn a_turn_on_a_flat_priced_model_is_held_at_its_flat_price() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            list_flat_model: true,
            ..Default::default()
        });
        with_account(&core);

        core.runtime()
            .block_on(core.chat("How do tides work?".into(), FLAT_MODEL.into(), None))
            .expect("a flat price is not a zero charge");
        let charges = mock.chat_charges();
        assert_eq!(
            charges.first().copied().flatten(),
            Some(chat_harness::REQUEST_FEE + FLAT_PRICE as u128),
            "the turn's hold is the request fee and the flat price: {charges:?}"
        );
    });
}

#[test]
fn chat_into_existing_space_does_not_emit_space_index_again() {
    run(|| {
        let (_mock, core, _dir) = setup(MockConfig::default());
        with_account(&core);

        // First turn creates + auto-titles the space.
        let first = core
            .runtime()
            .block_on(core.chat("First question".into(), MODEL.into(), None))
            .expect("first chat");

        let mut rx = core.subscribe_changes();
        // Second turn into the same (titled) space.
        let second = core
            .runtime()
            .block_on(core.chat(
                "Second question".into(),
                MODEL.into(),
                Some(first.space_id.clone()),
            ))
            .expect("second chat");
        assert_eq!(second.space_id, first.space_id);

        let changes = drain(&mut rx);
        // Not a new space and not auto-titled → no SpaceIndex this time.
        assert!(
            !changes.contains(&Change::SpaceIndex),
            "second turn into a titled space must not emit SpaceIndex; got {changes:?}"
        );
        assert!(changes.contains(&Change::Space(first.space_id.clone())));
        assert!(changes.contains(&Change::Record));

        // Four messages now (2 turns × user+assistant).
        let messages = core
            .runtime()
            .block_on(core.get_space_messages(first.space_id))
            .expect("messages");
        assert_eq!(messages.len(), 4);
    });
}

#[test]
fn chat_recovers_refund_when_no_inline_refund() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkBlockingNoInlineRefund,
            ..MockConfig::default()
        });
        with_account(&core);

        let result = core
            .runtime()
            .block_on(core.chat("hello".into(), MODEL.into(), None))
            .expect("chat should succeed");
        assert_eq!(result.content, "Hello from the mock.");

        // No inline refund → the recovery endpoint was consulted.
        assert!(mock.refund_hits() >= 1);

        // A successor credential exists and is active/spendable.
        let creds = core
            .runtime()
            .block_on(core.wallet_credentials("eidola"))
            .expect("wallet");
        assert!(
            !creds.is_empty(),
            "a recovered successor credential should be active"
        );
    });
}

/// **A spend travels in the request body, and the Record keeps it as sent.**
/// The wire body carries exactly one `credentials` element (a padded
/// base64url Token and its refund recovery key) and no header carries a
/// credential; the request row the Record keeps holds it as it was sent.
#[test]
fn a_spend_travels_in_the_body_and_the_record_keeps_it() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig::default());
        with_account(&core);
        core.runtime()
            .block_on(core.chat("hello".into(), MODEL.into(), None))
            .expect("chat should succeed");

        assert_eq!(mock.chat_auths(), vec![false], "no credential in a header");
        let token = mock.chat_spends()[0].clone().expect("the body's one spend");
        assert_eq!(token.len() % 4, 0, "padded base64url");
        assert_eq!(mock.keyed_spends(), 1, "with its refund key beside it");
        assert_eq!(
            mock.hold_mismatches(),
            0,
            "the hold is exactly the worst case"
        );

        let requests = core
            .runtime()
            .block_on(core.list_requests(10, 0))
            .expect("requests");
        let row = requests
            .iter()
            .find(|r| r.path == chat_harness::items::PATH)
            .expect("the chat request's row");
        let detail = request_detail(&core, &row.id);
        let recorded = String::from_utf8(detail.request_body.expect("a recorded body")).unwrap();
        assert!(recorded.contains(&token), "{recorded}");
        assert!(
            !detail
                .request_headers
                .unwrap_or_default()
                .contains("PrivateToken"),
            "no spend in the recorded headers"
        );
    });
}

/// **A provisional refund is not a settlement.** While a spend's request may
/// still be served, the gateway's recovery answers with a refund of nothing
/// marked `provisional`; its successor shares a nullifier with the final
/// refund's, so settling on it could destroy the larger one. The turn and the
/// startup sweep both leave the hold `spending` (no successor, no `Wallet` for
/// it) while the gateway calls the refund provisional. Once the gateway says
/// it is the spend's last word (no request is serving it any more: a crash
/// or a restart left it), the sweep settles on it, and the successor holds the credential's
/// untouched remainder.
#[test]
fn a_provisional_refund_is_settled_on_only_when_the_gateway_calls_it_final() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkBlockingNoInlineRefund,
            refund: RefundMode::ProvisionalFirst(2),
            ..MockConfig::default()
        });
        with_account(&core);

        core.runtime()
            .block_on(core.chat("hello".into(), MODEL.into(), None))
            .expect("the answer arrives; only its settlement waits");
        assert_eq!(
            mock.refund_hits(),
            1,
            "no inline refund, so recovery was asked"
        );
        let spending = |core: &AppCore| {
            core.runtime()
                .block_on(core.wallet_lifecycle("eidola"))
                .expect("lifecycle")
                .into_iter()
                .filter(|c| c.state == "spending")
                .collect::<Vec<_>>()
        };
        let held = spending(&core);
        assert_eq!(
            held.len(),
            1,
            "the provisional answer did not settle the hold"
        );
        let hold = held[0].spend_amount.expect("a spend amount");
        let before = held[0].credits;

        // The sweep, too, waits while the gateway calls it provisional.
        let mut rx = core.subscribe_changes();
        let recovered = core
            .runtime()
            .block_on(core.recover_spending_credentials("eidola"))
            .expect("sweep");
        assert!(recovered.is_empty(), "{recovered:?}");
        assert_eq!(spending(&core).len(), 1);
        assert!(
            !drain(&mut rx)
                .iter()
                .any(|c| matches!(c, Change::Wallet(_)))
        );

        // The gateway now calls it final: the provisional successor is the
        // settlement.
        let recovered = core
            .runtime()
            .block_on(core.recover_spending_credentials("eidola"))
            .expect("sweep");
        assert_eq!(recovered.len(), 1);
        assert!(spending(&core).is_empty());
        assert!(drain(&mut rx).contains(&Change::Wallet(
            eidola_app_core::EIDOLA_BACKEND_ID.to_string()
        )));
        let creds = core
            .runtime()
            .block_on(core.wallet_credentials("eidola"))
            .expect("wallet");
        assert!(
            creds.iter().any(|c| c.credits == before - hold),
            "the successor holds the untouched remainder c - s: {creds:?}"
        );
    });
}

// ---------------------------------------------------------------------------
// Two-input requests: a drain and a fill
// ---------------------------------------------------------------------------

/// The active credentials' balances, smallest first.
fn active_balances(core: &AppCore) -> Vec<i64> {
    let mut balances: Vec<i64> = active_credentials(core)
        .into_iter()
        .map(|(c, _)| c)
        .collect();
    balances.sort();
    balances
}

/// The credentials still `spending`, as `(balance, share)`.
fn spending_credentials(core: &AppCore) -> Vec<(i64, i64)> {
    core.runtime()
        .block_on(core.wallet_lifecycle("eidola"))
        .expect("lifecycle")
        .into_iter()
        .filter(|c| c.state == "spending")
        .map(|c| (c.credits, c.spend_amount.expect("a share")))
        .collect()
}

/// **A credential that cannot cover the hold is drained, and the rest
/// filled** (`docs/anonymous-credits.md` → Spending several tokens in one request). The wallet's first
/// credential in spend order (smallest, under the one key) holds 1,000
/// credits, below the hold `W`: it is presented first with its whole balance
/// as its share, and the 1,000,000-credit credential second with `W − 1,000`.
/// The shares sum to exactly `W`. Settled at a charge of 1,500, the charge is
/// consumed from the drain first: the drain's successor is empty, and the
/// fill's returns all but 500. With the drain exhausted, the next request is
/// paid by the fill's successor alone.
#[test]
fn a_credential_short_of_the_hold_is_drained_and_the_rest_filled() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            settled_charge: Some(1_500),
            ..MockConfig::default()
        });
        with_account(&core);
        for amount in [1_000_000, 1_000] {
            core.runtime()
                .block_on(core.account_allocate("eidola", amount))
                .expect("an allocation");
        }

        core.runtime()
            .block_on(core.chat("hello".into(), MODEL.into(), None))
            .expect("a drain-and-fill turn");
        let worst = mock.chat_charges()[0].expect("a hold") as i64;
        assert!(worst > 1_000, "the drain cannot cover the hold alone");
        assert_eq!(
            mock.chat_shares()[0],
            vec![1_000, (worst - 1_000) as u128],
            "the drain first, its whole balance; the fill the rest"
        );
        let keys = &mock.chat_input_keys()[0];
        assert_eq!(keys[0], keys[1], "one key: no key mixed without need");
        assert_eq!(mock.hold_mismatches(), 0, "the shares sum to exactly W");
        assert!(
            spending_credentials(&core).is_empty(),
            "both inputs settled"
        );
        assert_eq!(
            active_balances(&core),
            vec![0, 1_000_000 - 500],
            "the charge consumed the drain first; the fill paid the rest"
        );
        // The Record's spend trail shows the request under both inputs.
        let trail = core
            .runtime()
            .block_on(core.spend_trail(10, 0))
            .expect("spend trail");
        assert_eq!(trail.len(), 2, "{trail:?}");
        assert_eq!(trail[0].request_id, trail[1].request_id);
        assert_ne!(trail[0].credential_nonce, trail[1].credential_nonce);

        core.runtime()
            .block_on(core.chat("again".into(), MODEL.into(), None))
            .expect("the next turn");
        assert_eq!(
            mock.chat_shares()[1],
            vec![worst as u128],
            "an exhausted drain is never presented; the fill pays alone"
        );
    });
}

/// **A drain whose change comes back is drained again**, as a run: charged
/// less than its balance, the drained credential returns as a smaller
/// successor, first in spend order and still short of the hold, so the next
/// request drains it once more, with the fill's successor filling. The change
/// lands on the drain and the fill comes back whole, until a charge exhausts
/// the drain and the fill pays the rest.
#[test]
fn a_drain_with_change_is_drained_again_on_the_next_request() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            settled_charge: Some(400),
            ..MockConfig::default()
        });
        with_account(&core);
        for amount in [1_000_000, 1_000] {
            core.runtime()
                .block_on(core.account_allocate("eidola", amount))
                .expect("an allocation");
        }
        // Each turn charged 400: the drain pays first, the fill only once the
        // drain is exhausted (the third turn's 200 leaves 200 to the fill).
        for (turn, drained, after) in [
            (0usize, 1_000i64, [600i64, 1_000_000]),
            (1, 600, [200, 1_000_000]),
            (2, 200, [0, 1_000_000 - 200]),
        ] {
            core.runtime()
                .block_on(core.chat(format!("turn {turn}"), MODEL.into(), None))
                .expect("a turn");
            let worst = mock.chat_charges()[turn].expect("a hold") as i64;
            assert_eq!(
                mock.chat_shares()[turn],
                vec![drained as u128, (worst - drained) as u128],
                "turn {turn}"
            );
            assert_eq!(active_balances(&core), after.to_vec(), "turn {turn}");
        }
    });
}

/// **Nothing that covers the rest: a new credential is the fill.** With only
/// a 1,000-credit credential, the request still drains it, and the
/// just-in-time allocation converts a standard credential to fill the rest,
/// rather than converting one to pay the whole hold and stranding the
/// residual.
#[test]
fn a_new_credential_fills_what_the_wallet_cannot() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig::default());
        with_account(&core);
        core.runtime()
            .block_on(core.account_allocate("eidola", 1_000))
            .expect("a small allocation");
        core.runtime()
            .block_on(core.chat("hello".into(), MODEL.into(), None))
            .expect("the turn");
        let worst = mock.chat_charges()[0].expect("a hold");
        assert_eq!(mock.chat_shares()[0], vec![1_000, worst - 1_000]);
        assert_eq!(mock.issuance_debits(), 2, "one just-in-time conversion");
        assert!(spending_credentials(&core).is_empty());
    });
}

// ---------------------------------------------------------------------------
// Issuance is never sized to the request (`docs/anonymous-credits.md` →
// Fixed denominations and buffering ahead)
// ---------------------------------------------------------------------------

/// A prompt whose hold on [`MockConfig::mimo_priced`]'s rates, in
/// [`chat_harness::WIDE_CONTEXT_LENGTH`]'s window, is about 1,225,000 credits: past one denomination, so no single credential this
/// client issues pays it. Each byte is about half a credit there (two thirds
/// of a chargeable token at 0.75 credits a token), and the completion side
/// holds the ladder's lowest rung, 24,576: a turn's ceiling is lowered as far
/// as the ladder goes before its hold passes one denomination.
fn a_prompt_past_one_denomination() -> String {
    "x".repeat(2_400_000)
}

/// Every credential's `(state, credits)`, in a stable order: what a refused
/// request must leave exactly as it found it.
fn wallet_states(core: &AppCore) -> Vec<(String, i64)> {
    let mut states: Vec<(String, i64)> = core
        .runtime()
        .block_on(core.wallet_lifecycle("eidola"))
        .expect("lifecycle")
        .into_iter()
        .map(|c| (c.state, c.credits))
        .collect();
    states.sort();
    states
}

/// REGRESSION: **a hold past one denomination is issued one denomination,
/// never its own size, and is paid by a drain and a fill.** On MiMo's rates
/// in a window wider than MiMo's a long prompt holds about 1.2 denominations. The wallet holds
/// 100,000 and 600,000: no pair of them pays, and a credential sized to fill
/// beside the first (the hold less 100,000) would be issued for exactly the
/// share its spend then shows, linking the account to the request by amount.
/// Instead one denomination is issued and fills beside the largest residual,
/// which is drained; the 100,000 is left for a later request.
#[test]
fn a_large_hold_is_issued_one_denomination_and_paid_by_a_drain_and_a_fill() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            mimo_priced: true,
            context_length: Some(chat_harness::WIDE_CONTEXT_LENGTH),
            ..MockConfig::default()
        });
        with_account(&core);
        for amount in [100_000, 600_000] {
            core.runtime()
                .block_on(core.account_allocate("eidola", amount))
                .expect("an allocation");
        }

        core.runtime()
            .block_on(core.chat(a_prompt_past_one_denomination(), MODEL.into(), None))
            .expect("a residual and one denomination pay it");
        let worst = mock.chat_charges()[0].expect("a hold") as i64;
        assert!(
            worst > DEFAULT_ALLOCATION_CREDITS && worst <= 600_000 + DEFAULT_ALLOCATION_CREDITS,
            "the hold is past one denomination and within the residual beside one: {worst}"
        );
        assert_eq!(
            mock.chat_bodies()[0]["max_completion_tokens"].as_u64(),
            Some(8_192),
            "a prompt that alone passes one denomination asks for the lowest rung"
        );
        assert!(worst - 100_000 > DEFAULT_ALLOCATION_CREDITS);
        assert_eq!(
            mock.issued_amounts(),
            vec![100_000, 600_000, DEFAULT_ALLOCATION_CREDITS],
            "the just-in-time issuance is the denomination, not the request's share"
        );
        assert_eq!(
            mock.chat_shares()[0],
            vec![600_000, (worst - 600_000) as u128],
            "the largest residual is drained and the new denomination fills"
        );
        assert!(
            !mock
                .issued_amounts()
                .iter()
                .any(|&issued| issued == worst - 600_000 || issued == worst),
            "no issuance equals a share or the hold"
        );
        assert_eq!(mock.hold_mismatches(), 0);
        assert!(spending_credentials(&core).is_empty());
        assert!(
            active_balances(&core).contains(&100_000),
            "the smaller residual waits for a later request"
        );
    });
}

/// **Ordinary turns issue only the denomination**: an empty wallet's first
/// turn converts exactly one, and the turns after it are paid from it with
/// nothing more issued.
#[test]
fn ordinary_turns_issue_only_the_denomination() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig::default());
        with_account(&core);
        for turn in 0..3 {
            core.runtime()
                .block_on(core.chat(format!("turn {turn}"), MODEL.into(), None))
                .expect("a turn");
        }
        assert_eq!(mock.chat_charges().len(), 3);
        assert_eq!(mock.issued_amounts(), vec![DEFAULT_ALLOCATION_CREDITS]);
    });
}

/// **A balance below the denomination is issued whole**, the one amount
/// other than the denomination a just-in-time issuance converts.
#[test]
fn a_balance_below_the_denomination_is_issued_whole() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            balance: 50_000,
            ..MockConfig::default()
        });
        with_account(&core);
        core.runtime()
            .block_on(core.chat("hello".into(), MODEL.into(), None))
            .expect("the whole balance covers the turn");
        assert_eq!(mock.issued_amounts(), vec![50_000]);
    });
}

/// REGRESSION: **a hold past what a residual and one denomination can pay is
/// refused before anything is issued or any credential touched.** The wallet
/// holds 100,000 and the hold is about 1.2 denominations: paying it would need
/// an issuance sized to the request. The turn fails with the typed refusal;
/// no issuance is asked for, no chat request is sent, the wallet is exactly
/// as it was, and only the post (which a turn persists first) is announced.
#[test]
fn a_hold_past_a_residual_and_one_denomination_is_refused_before_anything_is_issued() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            mimo_priced: true,
            context_length: Some(chat_harness::WIDE_CONTEXT_LENGTH),
            ..MockConfig::default()
        });
        with_account(&core);
        core.runtime()
            .block_on(core.account_allocate("eidola", 100_000))
            .expect("an allocation");
        let issuance_requests = mock.issuance_requests();
        let before = wallet_states(&core);
        let mut rx = core.subscribe_changes();

        let err = core
            .runtime()
            .block_on(core.chat(a_prompt_past_one_denomination(), MODEL.into(), None))
            .expect_err("no residual and one denomination pay it");
        match err {
            AppError::HoldExceedsDenomination { hold, denomination } => {
                assert_eq!(denomination, DEFAULT_ALLOCATION_CREDITS);
                assert!(hold > 100_000 + denomination, "{hold}");
            }
            other => panic!("expected HoldExceedsDenomination, got {other:?}"),
        }
        assert_eq!(
            mock.issuance_requests(),
            issuance_requests,
            "no conversion was asked for"
        );
        assert_eq!(mock.balance_reads().len(), 1, "the read that gave its size");
        assert_eq!(mock.issued_amounts(), vec![100_000]);
        assert_eq!(mock.chat_hits(), 0, "nothing was sent");
        assert_eq!(wallet_states(&core), before, "no credential was touched");

        let changes = drain(&mut rx);
        assert!(changes.contains(&Change::SpaceIndex), "got {changes:?}");
        assert!(
            !changes.iter().any(|c| matches!(c, Change::Wallet(_))),
            "no Wallet on a refusal before the spend; got {changes:?}"
        );
        assert!(
            completion_rows(&core).is_empty(),
            "and no completion in the Record"
        );
        let messages = core
            .runtime()
            .block_on(core.get_space_messages(only_space(&core)))
            .expect("messages");
        assert_eq!(messages.len(), 1, "the post survived the refusal");
    });
}

/// **With an empty wallet the refusal comes at one denomination**: a hold
/// past it is never converted to its own size, however large the balance.
#[test]
fn an_empty_wallets_hold_past_one_denomination_is_refused() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            mimo_priced: true,
            context_length: Some(chat_harness::WIDE_CONTEXT_LENGTH),
            balance: 100 * DEFAULT_ALLOCATION_CREDITS,
            ..MockConfig::default()
        });
        with_account(&core);
        let err = core
            .runtime()
            .block_on(core.chat(a_prompt_past_one_denomination(), MODEL.into(), None))
            .expect_err("one denomination cannot pay it");
        assert!(
            matches!(err, AppError::HoldExceedsDenomination { .. }),
            "got {err:?}"
        );
        assert_eq!(mock.issuance_requests(), 0);
        assert!(mock.issued_amounts().is_empty());
        assert_eq!(mock.chat_hits(), 0);
    });
}

/// **A prompt the byte contract counts past the model's window is held at the
/// window**, as the gateway holds it, so it is payable. On a row priced and
/// sized as Qwen4-35B-A3B (a 1,048,576-token window, a 65,536-token output
/// limit, two prompt tiers), about 900,000 real tokens of prompt count more
/// than three windows by bytes; held there the request would need more than
/// two denominations and could never be paid. Held at the window with the
/// whole output limit it is under one denomination: an empty wallet converts
/// one and pays it, and the mock gateway's own worst case agrees.
#[test]
fn a_prompt_counted_past_the_window_is_held_at_the_window_and_paid() {
    run(|| {
        let tier = |gte: u64, prompt: u64, completion: u64| {
            serde_json::json!({
                "prompt_tokens_gte": gte,
                "per_prompt_token": { "value": prompt, "scale_factor": 1_000_000u64 },
                "per_completion_token": { "value": completion, "scale_factor": 1_000_000u64 },
            })
        };
        let window = 1_048_576u64;
        let (mock, core, _dir) = setup(MockConfig {
            token_rates: Some((60_000, 360_000)),
            prompt_tiers: vec![
                tier(131_072, 410_000, 910_000),
                tier(524_288, 630_000, 1_630_000),
            ],
            context_length: Some(window),
            declared_max_output: Some(65_536),
            ..MockConfig::default()
        });
        with_account(&core);
        turn(&core, &"hello ".repeat(900_000), None, None);

        let body = &mock.chat_bodies()[0];
        let bound = contract_prompt_tokens(body);
        assert!(bound > 3 * window, "{bound}");
        assert_eq!(body["max_completion_tokens"], 65_536);
        // 1,048,576 × 0.63 = 660,603; 65,536 × 1.63 = 106,824.
        let hold = chat_harness::REQUEST_FEE + 660_603 + 106_824;
        assert_eq!(mock.chat_charges()[0], Some(hold));
        assert!(hold < DEFAULT_ALLOCATION_CREDITS as u128);
        // Uncapped, the top tier alone would price the prompt past two
        // denominations.
        assert!(u128::from(bound) * 630_000 / 1_000_000 > 2 * DEFAULT_ALLOCATION_CREDITS as u128);
        assert_eq!(mock.issued_amounts(), vec![DEFAULT_ALLOCATION_CREDITS]);
        assert_eq!(mock.hold_mismatches(), 0);
    });
}

/// **A hold is fitted under one denomination before it is refused.** On
/// MiMo's rates in a window wider than MiMo's this prompt held at the model's
/// whole output limit passes one denomination, which an empty wallet could not pay. The ceiling ladder
/// lowers the ceiling a rung at a time while the hold would pass the
/// denomination, so the turn asks for less output, holds less than one
/// denomination, and is paid by the one issued for it: the ladder's fit and
/// the payability rule turn on the same constant.
#[test]
fn a_long_prompt_is_fitted_under_one_denomination_instead_of_refused() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            mimo_priced: true,
            context_length: Some(chat_harness::WIDE_CONTEXT_LENGTH),
            ..MockConfig::default()
        });
        with_account(&core);
        core.runtime()
            .block_on(core.chat("x".repeat(1_700_000), MODEL.into(), None))
            .expect("one denomination pays the fitted hold");

        let hold = mock.chat_charges()[0].expect("a hold") as i64;
        let ceiling = mock.chat_bodies()[0]["max_completion_tokens"]
            .as_u64()
            .expect("a ceiling");
        assert_eq!(ceiling, 32_768, "one rung under the declared limit");
        assert!(hold <= DEFAULT_ALLOCATION_CREDITS, "{hold}");
        let at_the_limit = hold
            + ((chat_harness::MIMO_MAX_OUTPUT_TOKENS - ceiling)
                * chat_harness::MIMO_COMPLETION_RATE
                / 1_000_000) as i64;
        assert!(
            at_the_limit > DEFAULT_ALLOCATION_CREDITS,
            "held at the whole limit it would have been refused: {at_the_limit}"
        );
        assert_eq!(mock.issued_amounts(), vec![DEFAULT_ALLOCATION_CREDITS]);
        assert_eq!(mock.chat_shares()[0], vec![hold as u128], "one input");
        assert_eq!(mock.hold_mismatches(), 0);
    });
}

/// **Every exit of a two-input round settles every input**: a completed
/// answer and a stream ending in its metadata event (one refund per input, in
/// band), a refusal after recording (refunds of all but the request fee in its
/// error body), and a connection dropped before any answer (each input
/// recovered by its own nullifier). A completed answer is charged nothing
/// here and each input comes back whole; a refused or lost one is charged the
/// fee, which the first input (the drain, holding exactly the fee) bears
/// whole, in input order. No credential is left `spending`.
#[test]
fn every_exit_of_a_two_input_round_settles_every_input() {
    for (chat, answered) in [
        (ChatBehavior::OkBlocking, true),
        (ChatBehavior::StreamingWithMetadataRefund, true),
        (ChatBehavior::Non2xxWithRefund(502), false),
        (ChatBehavior::DropBeforeResponse, false),
    ] {
        run(move || {
            let (mock, core, _dir) = setup(MockConfig {
                chat,
                ..MockConfig::default()
            });
            with_account(&core);
            for amount in [1_000_000, 1_000] {
                core.runtime()
                    .block_on(core.account_allocate("eidola", amount))
                    .expect("an allocation");
            }
            let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
            let _ = core.runtime().block_on(async {
                let collector = async { while rx.recv().await.is_some() {} };
                let chat = core.chat_stream("hello".into(), MODEL.into(), None, tx);
                tokio::join!(chat, collector).0
            });
            assert_eq!(
                mock.chat_inputs()[0].len(),
                2,
                "{chat:?}: a drain and a fill"
            );
            assert!(spending_credentials(&core).is_empty(), "{chat:?}");
            let drained = if answered { 1_000 } else { 0 };
            assert_eq!(active_balances(&core), vec![drained, 1_000_000], "{chat:?}");
        });
    }
}

/// **A wallet able to pay is never sent to allocation.** The first
/// credential (1,000) has no fill, since no later credential covers the rest
/// of the hold, but the two 3,000-credit credentials together do: the first
/// of them is drained and the second fills, with nothing converted (the
/// account has no balance to convert), and the 1,000 is left for a later
/// request.
#[test]
fn a_later_pair_pays_when_the_first_credential_has_no_fill() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            balance: 0,
            ..MockConfig::default()
        });
        with_account(&core);
        for amount in [1_000, 3_000, 3_000] {
            core.runtime()
                .block_on(core.account_allocate("eidola", amount))
                .expect("an allocation");
        }
        core.runtime()
            .block_on(core.chat("hello".into(), MODEL.into(), None))
            .expect("the wallet pays without converting anything");
        let worst = mock.chat_charges()[0].expect("a hold");
        assert!(
            worst > 4_000 && worst <= 6_000,
            "the pair, and only the pair, covers {worst}"
        );
        assert_eq!(mock.chat_shares()[0], vec![3_000, worst - 3_000]);
        assert_eq!(mock.issuance_debits(), 3, "no conversion");
        assert!(spending_credentials(&core).is_empty());
        assert_eq!(active_balances(&core), vec![1_000, 3_000, 3_000]);
    });
}

/// **Mixed keys, to drain an older key's residual.** A 1,000-credit residual
/// under the epoch just ended is drained into a request whose fill is under
/// the new epoch's key: the older key sorts first (its value lapses first),
/// ahead of a smaller credential under the newer key, and no credential under
/// it covers the rest. Each input's refund is signed
/// under that input's own key (the mock signs with the key the input names,
/// and the client verifies each against its own credential's key), so the
/// drain's change stays under the old key and the fill's under the new.
#[test]
fn an_older_keys_residual_is_drained_into_a_newer_keys_fill() {
    run(|| {
        let config = MockConfig {
            settled_charge: Some(1_500),
            ..MockConfig::default()
        };
        let key_swap = config.key_swap.clone();
        let deadline = config.key_deadline.clone();
        let (mock, core, _dir) = setup(config);
        with_account(&core);
        let (boundary, _) = deadline.issuing_ends_in(&core, 6, WEEK_SECS as u64, false);
        let old = core
            .runtime()
            .block_on(core.account_allocate("eidola", 1_000))
            .expect("the residual, under the epoch's key");

        key_swap.swap();
        sleep_past_unix_secs(boundary);
        let new = core
            .runtime()
            .block_on(core.account_allocate("eidola", 1_000_000))
            .expect("the next epoch's key issues");
        assert_ne!(old.issuer_key_id, new.issuer_key_id);
        // Smaller than the residual, but under the key that lapses later: by
        // balance alone it would be drained first.
        core.runtime()
            .block_on(core.account_allocate("eidola", 500))
            .expect("a small credential under the new key");

        core.runtime()
            .block_on(core.chat("hello".into(), MODEL.into(), None))
            .expect("a turn draining the old key's residual");
        assert_eq!(
            mock.chat_input_keys()[0],
            vec![old.issuer_key_id.clone(), new.issuer_key_id.clone()],
            "the older key's residual first, the newer key's fill second"
        );
        assert_eq!(mock.chat_shares()[0][0], 1_000);
        assert!(spending_credentials(&core).is_empty(), "each input settled");
        assert_eq!(active_balances(&core), vec![0, 500, 1_000_000 - 500]);
    });
}

/// **A settlement's recovery is bounded.** The answer carries no refunds and
/// the recovery endpoint never answers: the turn still ends, its answer
/// delivered, and the hold is left `spending` for a later recovery, as a
/// recovery that failed leaves it, rather than the turn waiting on the stall
/// for as long as the gateway cares to.
#[test]
fn a_recovery_that_never_answers_ends_the_turn_and_leaves_the_hold() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkBlockingNoInlineRefund,
            refund: RefundMode::StallAfter(0),
            ..MockConfig::default()
        });
        with_account(&core);
        core.set_spend_recovery_timeout_for_test(std::time::Duration::from_millis(300));
        core.runtime()
            .block_on(async {
                tokio::time::timeout(
                    std::time::Duration::from_secs(20),
                    core.chat("hello".into(), MODEL.into(), None),
                )
                .await
                .expect("the turn ends though its recovery never answers")
            })
            .expect("the answer arrives");
        assert_eq!(mock.refund_hits(), 1, "recovery was asked once");
        assert_eq!(
            spending_credentials(&core).len(),
            1,
            "the hold is left for a later recovery"
        );
    });
}

/// **Each input is recovered on its own, and stays pending until its own
/// refund is final.** The answer carries no refunds, so each input is
/// recovered by its own nullifier: the gateway calls the first input's
/// refund provisional and the second's final. The second settles; the first
/// stays `spending` (the request is not settled as a whole), and the sweep
/// settles it once the gateway calls it final.
#[test]
fn one_inputs_recovery_waits_while_the_others_is_final() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkBlockingNoInlineRefund,
            refund: RefundMode::ProvisionalFirst(1),
            ..MockConfig::default()
        });
        with_account(&core);
        for amount in [1_000_000, 1_000] {
            core.runtime()
                .block_on(core.account_allocate("eidola", amount))
                .expect("an allocation");
        }
        core.runtime()
            .block_on(core.chat("hello".into(), MODEL.into(), None))
            .expect("the answer arrives; only its settlement waits");
        assert_eq!(mock.refund_hits(), 2, "each input recovered on its own");
        assert_eq!(
            spending_credentials(&core),
            vec![(1_000, 1_000)],
            "the drain waits on its provisional refund; the fill is settled"
        );

        let recovered = core
            .runtime()
            .block_on(core.recover_spending_credentials("eidola"))
            .expect("sweep");
        assert_eq!(recovered.len(), 1);
        assert!(spending_credentials(&core).is_empty());
    });
}

/// **Each input's settlement is announced at its own write.** The answer
/// carries no refunds; the first input's recovery succeeds and the second's
/// never answers. The first input's successor is durable, and `Wallet` says
/// so while the turn is still waiting on the second, rather than only once
/// the whole settlement returns, which here it never does.
#[test]
fn a_settled_input_is_announced_while_the_other_still_waits() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkBlockingNoInlineRefund,
            refund: RefundMode::StallAfter(1),
            ..MockConfig::default()
        });
        with_account(&core);
        for amount in [1_000_000, 1_000] {
            core.runtime()
                .block_on(core.account_allocate("eidola", amount))
                .expect("an allocation");
        }
        let mut rx = core.subscribe_changes();
        // The turn is dropped once the second recovery is waiting and the
        // first input's settlement has been announced: the state under test.
        let mut changes = Vec::new();
        core.runtime().block_on(async {
            let turn = core.chat("hello".into(), MODEL.into(), None);
            let one_settled_one_waiting = async {
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
                loop {
                    changes.extend(drain(&mut rx));
                    let wallet = changes
                        .iter()
                        .filter(|c| matches!(c, Change::Wallet(_)))
                        .count();
                    if mock.refund_hits() == 2 && wallet >= 2 {
                        return;
                    }
                    assert!(
                        std::time::Instant::now() < deadline,
                        "one input never settled while the other waited"
                    );
                    tokio::time::sleep(std::time::Duration::from_millis(5)).await;
                }
            };
            tokio::select! {
                outcome = turn => panic!("the second recovery never answers: {outcome:?}"),
                () = one_settled_one_waiting => {}
            }
        });
        assert_eq!(mock.refund_hits(), 2);
        assert_eq!(spending_credentials(&core).len(), 1, "one input settled");
        changes.extend(drain(&mut rx));
        let wallet = changes
            .iter()
            .filter(|c| matches!(c, Change::Wallet(_)))
            .count();
        assert_eq!(
            wallet, 2,
            "one at the spend's start, one at the settled input's write"
        );
    });
}

/// **Two turns at once never take one credential.** Both inputs of a request
/// are marked `spending` together, under the wallet's spend gate: the first
/// turn takes the drain and the fill, and the second, finding neither, is
/// paid by a new credential. No nullifier is presented twice.
#[test]
fn concurrent_turns_never_share_an_input() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat_delay_ms: 2_000,
            ..MockConfig::default()
        });
        with_account(&core);
        for amount in [1_000_000, 1_000] {
            core.runtime()
                .block_on(core.account_allocate("eidola", amount))
                .expect("an allocation");
        }
        // The second turn chooses its inputs while the first is held at the
        // upstream with both of its own still spending.
        let (first, second) = core.runtime().block_on(async {
            tokio::join!(core.chat("one".into(), MODEL.into(), None), async {
                until_upstream_reached(&mock, 0).await;
                core.chat("two".into(), MODEL.into(), None).await
            })
        });
        first.expect("the first turn");
        second.expect("the second turn");
        let nullifiers: Vec<String> = mock.chat_nullifiers().into_iter().flatten().collect();
        let distinct: std::collections::HashSet<&String> = nullifiers.iter().collect();
        assert_eq!(distinct.len(), nullifiers.len(), "no input presented twice");
        let mut counts: Vec<usize> = mock.chat_inputs().iter().map(Vec::len).collect();
        counts.sort();
        assert_eq!(
            counts,
            vec![1, 2],
            "one turn drained and filled; the other paid alone"
        );
        assert_eq!(
            mock.issuance_debits(),
            3,
            "the second turn's credential was new"
        );
        assert!(spending_credentials(&core).is_empty());
    });
}

/// **Recovery opens the stored refund only with the key the spend carried.**
/// The server seals the refund it stores under the spend's refund recovery
/// key and refuses a spend without one; the mock holds both rules, answering
/// a recovery that presents any other key with the real endpoint's 404. So a
/// successor here means the spend sent a key and the recovery rebuilt the
/// same one.
#[test]
fn recovery_presents_the_refund_key_its_spend_carried() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkBlockingNoInlineRefund,
            ..MockConfig::default()
        });
        with_account(&core);

        core.runtime()
            .block_on(core.chat("hello".into(), MODEL.into(), None))
            .expect("chat should succeed");

        assert_eq!(mock.chat_hits(), 1);
        assert_eq!(mock.keyed_spends(), 1, "the spend carried its refund key");
        assert!(
            mock.refund_hits() >= 1,
            "no inline refund, so recovery was asked"
        );
        let creds = core
            .runtime()
            .block_on(core.wallet_credentials("eidola"))
            .expect("wallet");
        assert!(
            !creds.is_empty(),
            "recovery presented the spend's own key, so the stored refund opened"
        );
    });
}

// ===========================================================================
// Happy path — streaming chat
// ===========================================================================

/// **A stream framed with bare carriage returns is still a stream.**
///
/// The event-stream format takes `\r\n`, `\n` and a bare `\r` as line endings,
/// and any two in a row end an event — so a reader recognising only `\n\n` and
/// `\r\n\r\n` never split such a stream at all: every event piled into one
/// frame, deltas arrived (if at all) as one lump at EOF, and on the proxy's own
/// path the per-event ceiling refused the stream outright. The turn path shares
/// `find_event_boundary` with the proxy, so it is asserted here too: the
/// ordinary outcome over unusual framing is what proves the framing was read.
#[test]
fn a_stream_framed_with_bare_carriage_returns_still_delivers_its_deltas() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkStreamingBareCarriageReturns,
            ..MockConfig::default()
        });
        with_account(&core);

        let (tx, mut events_rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        let (res, content, reasoning, deltas) = core.runtime().block_on(async {
            let collector = async {
                let mut content = String::new();
                let mut reasoning = String::new();
                let mut deltas = 0usize;
                while let Some(ev) = events_rx.recv().await {
                    deltas += 1;
                    ev.apply(&mut content, &mut reasoning);
                }
                (content, reasoning, deltas)
            };
            let chat = core.chat_stream("stream me".into(), MODEL.into(), None, tx);
            let (res, (content, reasoning, deltas)) = tokio::join!(chat, collector);
            (res, content, reasoning, deltas)
        });

        let res = res.expect("a bare-CR stream completes like any other");
        assert_eq!(content, "Hello from the stream.");
        assert_eq!(reasoning, "thinking…");
        assert_eq!(res.input_tokens, Some(11));
        assert_eq!(res.output_tokens, Some(5));
        assert_eq!(
            deltas, 2,
            "the events arrived one at a time rather than as one undivided frame"
        );
        assert!(mock.refund_hits() >= 1);
    });
}

/// **A stream read one byte at a time reads as the same answer, in time that
/// grows with its length.**
///
/// Every byte arrives as its own transport read, so every line terminator of
/// every pair the stream ends its events with is split across reads, and the
/// stream opens with a comment event of half a megabyte. The answer is the
/// ordinary one, delivered as its own deltas. The time bound is the work
/// bound: a reader that searched its whole frame buffer for an event's end
/// after every read would examine about 2^37 bytes for that comment alone,
/// where one that resumes its search where the last one stopped examines
/// each byte a bounded number of times.
#[test]
fn a_stream_read_one_byte_at_a_time_reads_the_same_in_linear_time() {
    run(|| {
        let comment_bytes = 512 * 1024;
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkStreamingOneBytePerChunk { comment_bytes },
            ..MockConfig::default()
        });
        with_account(&core);
        let mut changes_rx = core.subscribe_changes();

        let (tx, mut events_rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        // About two seconds unoptimized when each byte is examined a bounded
        // number of times; a search from the start runs for many minutes.
        let bound = std::time::Duration::from_secs(120);
        let (res, content, reasoning, deltas) = core.runtime().block_on(async {
            let collector = async {
                let mut content = String::new();
                let mut reasoning = String::new();
                let mut deltas = 0usize;
                while let Some(ev) = events_rx.recv().await {
                    deltas += 1;
                    ev.apply(&mut content, &mut reasoning);
                }
                (content, reasoning, deltas)
            };
            let chat = core.chat_stream("stream me".into(), MODEL.into(), None, tx);
            let (res, (content, reasoning, deltas)) =
                tokio::time::timeout(bound, async { tokio::join!(chat, collector) })
                    .await
                    .unwrap_or_else(|_| {
                        panic!("half a megabyte read a byte at a time took over {bound:?}")
                    });
            (res, content, reasoning, deltas)
        });

        let res = res.expect("a stream read a byte at a time completes like any other");
        assert_eq!(content, chat_harness::STREAM_CONTENT);
        assert_eq!(reasoning, "thinking…");
        assert_eq!(res.input_tokens, Some(11));
        assert_eq!(res.output_tokens, Some(5));
        assert_eq!(deltas, 2, "each delta arrived as its own event");
        assert!(mock.refund_hits() >= 1);

        let changes = drain(&mut changes_rx);
        assert!(changes.contains(&Change::Space(res.space_id.clone())));
        assert!(changes.contains(&Change::SpaceIndex));
        assert!(changes.contains(&Change::Record));
        assert!(changes.contains(&Change::Wallet("eidola".into())));
        let messages = core
            .runtime()
            .block_on(core.get_space_messages(res.space_id))
            .expect("persisted messages");
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[1].content, chat_harness::STREAM_CONTENT);

        let assembled = core
            .runtime()
            .block_on(async {
                tokio::time::timeout(bound, core.chat("assemble me".into(), MODEL.into(), None))
                    .await
            })
            .expect("assembling one-byte reads finishes within the deadline")
            .expect("assembled answer");
        assert_eq!(assembled.content, content);
        assert_eq!(assembled.input_tokens, Some(11));
        assert_eq!(assembled.output_tokens, Some(5));
    });
}

/// REGRESSION: **an event's data is its `data:` fields joined, then parsed
/// once.**
///
/// The format lets a sender split one payload across as many `data:` fields as
/// it likes; the receiver joins them with `\n`. Parsing field by field read
/// every piece of a split payload as a fragment that is not JSON and skipped it
/// — nothing failed, the deltas and the usage simply never arrived.
#[test]
fn a_payload_split_across_data_fields_is_read_as_one() {
    run(|| {
        let (_mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::StreamingSplitDataFields,
            ..MockConfig::default()
        });
        with_account(&core);

        let (tx, mut events_rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        let (res, content) = core.runtime().block_on(async {
            let collector = async {
                let mut content = String::new();
                while let Some(ev) = events_rx.recv().await {
                    if let ChatStreamEvent::ContentDelta(t) = ev {
                        content.push_str(&t);
                    }
                }
                content
            };
            let chat = core.chat_stream("stream me".into(), MODEL.into(), None, tx);
            tokio::join!(chat, collector)
        });

        let res = res.expect("a split-data stream completes like any other");
        assert_eq!(
            content, "Hello from the stream.",
            "the split delta was read"
        );
        assert_eq!(res.input_tokens, Some(11), "and so was the split usage");
        assert_eq!(res.output_tokens, Some(5));
    });
}

#[test]
fn streaming_chat_delivers_deltas_and_persists() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkStreaming,
            ..MockConfig::default()
        });
        with_account(&core);
        let mut rx = core.subscribe_changes();

        let (tx, mut events_rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();

        let result = core.runtime().block_on(async {
            // Collect events concurrently with the stream completing.
            let collector = async {
                let mut content = String::new();
                let mut reasoning = String::new();
                while let Some(ev) = events_rx.recv().await {
                    ev.apply(&mut content, &mut reasoning);
                }
                (content, reasoning)
            };
            let chat = core.chat_stream("stream me".into(), MODEL.into(), None, tx);
            let (res, (content, reasoning)) = tokio::join!(chat, collector);
            (res, content, reasoning)
        });

        let (res, content, reasoning) = result;
        let res = res.expect("stream should complete");

        assert_eq!(content, "Hello from the stream.");
        assert_eq!(reasoning, "thinking…");
        assert_eq!(res.content, "Hello from the stream.");
        assert_eq!(res.input_tokens, Some(11));
        assert_eq!(res.output_tokens, Some(5));

        let changes = drain(&mut rx);
        assert!(changes.contains(&Change::SpaceIndex), "got {changes:?}");
        assert!(changes.contains(&Change::Space(res.space_id.clone())));
        assert!(changes.contains(&Change::Wallet(
            eidola_app_core::EIDOLA_BACKEND_ID.to_string()
        )));
        assert!(changes.contains(&Change::Record));

        // This stream carries no refund event, so recovery answers for its
        // absence.
        assert!(mock.refund_hits() >= 1);

        let messages = core
            .runtime()
            .block_on(core.get_space_messages(res.space_id))
            .expect("messages");
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[1].content, "Hello from the stream.");
    });
}

/// Every request of a turn, a tool's follow-up included, is the body
/// `eidola-common` builds.
#[test]
fn every_round_sends_the_shared_request_body() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ToolRoundsStreaming(1),
            ..MockConfig::default()
        });
        with_account(&core);
        with_echo_tool(&core);
        stream_once(&core, "use the tool").expect("a two-round turn");

        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 2);
        bodies.iter().for_each(assert_shared_request_body);
    });
}

/// Set the seed of `space_id`'s agent answering as `MODEL`, and read it back
/// as the roster shows it.
fn set_agent_seed(core: &AppCore, space_id: &str, seed: Option<u32>) {
    let agent = core
        .runtime()
        .block_on(core.list_space_participants(space_id.to_string()))
        .expect("roster")
        .into_iter()
        .find(|p| {
            p.kind == eidola_app_core::ParticipantKind::Agent
                && p.model_ref.as_deref() == Some(MODEL)
        })
        .expect("the space's agent");
    core.runtime()
        .block_on(core.update_space_participant(
            agent.id.clone(),
            eidola_app_core::ParticipantUpdate {
                seed: Some(seed),
                ..Default::default()
            },
            eidola_app_core::ExpectedScope::Any,
        ))
        .expect("set the seed");
    let shown = core
        .runtime()
        .block_on(core.list_space_participants(space_id.to_string()))
        .expect("roster")
        .into_iter()
        .find(|p| p.id == agent.id)
        .expect("the agent")
        .seed;
    assert_eq!(shown, seed);
}

/// **A participant's seed rides every request of its turns**, and only its
/// own: a tool round and the answer after it, a regeneration, and a
/// continuation of an answer cut at its ceiling each carry the responding
/// agent's seed; a turn of an agent with none, or whose
/// seed was cleared, carries none, and the gateway draws a fresh one.
#[test]
fn a_participants_seed_rides_every_request_of_its_turns() {
    const SEED: u32 = u32::MAX - 1;
    run(move || {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ToolRoundsStreaming(1),
            ..MockConfig::default()
        });
        with_account(&core);
        with_echo_tool(&core);
        let turn = |text: &str, space: &str| {
            let core = &core;
            let space = Some(space.to_string());

            let (tx, mut events_rx) = tokio::sync::mpsc::unbounded_channel();
            core.runtime()
                .block_on(async {
                    let drain = async { while events_rx.recv().await.is_some() {} };
                    let (result, ()) = tokio::join!(
                        core.chat_stream(text.into(), MODEL.into(), space, tx),
                        drain,
                    );
                    result
                })
                .expect("the turn")
        };
        let space = core
            .runtime()
            .block_on(core.create_space(None))
            .expect("a space")
            .id;
        core.runtime()
            .block_on(core.add_space_participant(
                space.clone(),
                eidola_app_core::NewParticipant {
                    label: "Seeded".into(),
                    model_ref: Some(MODEL.into()),
                    ..Default::default()
                },
            ))
            .expect("the agent");
        set_agent_seed(&core, &space, Some(SEED));
        let seeded = turn("seeded", &space);
        let sent = mock.chat_bodies();
        assert_eq!(sent.len(), 2, "a tool round and its answer");
        for body in &sent {
            assert_eq!(body["seed"], SEED, "{body}");
        }

        core.runtime()
            .block_on(core.regenerate(
                seeded.response_action_id.clone().expect("the answer"),
                MODEL.into(),
            ))
            .expect("the regeneration");
        let sent = mock.chat_bodies();
        assert_eq!(sent.len(), 3);
        assert_eq!(sent[2]["seed"], SEED, "{}", sent[2]);

        set_agent_seed(&core, &space, None);
        turn("unseeded", &space);
        let sent = mock.chat_bodies();
        assert_eq!(sent.len(), 4);
        assert!(sent[3].get("seed").is_none(), "{}", sent[3]);
    });
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ContinueAfterLength {
                cut: Cut::Answer,
                again: false,
            },
            ..MockConfig::default()
        });
        with_account(&core);
        let cut = core
            .runtime()
            .block_on(core.chat("How do tides work?".into(), MODEL.into(), None))
            .expect("the cut-off turn");
        set_agent_seed(&core, &cut.space_id, Some(7));
        core.runtime()
            .block_on(core.continue_answer(cut.response_action_id.clone().unwrap()))
            .expect("the continuation");
        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 2);
        assert!(bodies[0].get("seed").is_none());
        assert_eq!(bodies[1]["seed"], 7);
        assert!(bodies[1].get("continue_final_message").is_some());
    });
}

/// **A turn answers with the settings its participant had when it began.** A
/// seed or a reasoning setting changed while the turn waits for the catalog is
/// the next turn's.
#[test]
fn settings_changed_while_a_turn_prepares_are_the_next_turns() {
    use eidola_app_core::ReasoningEffort;
    run(|| {
        let catalog_hold = std::sync::Arc::new(std::sync::Mutex::new(None));
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkStreaming,
            declared_architecture: Some("Qwen38Dense27B"),
            catalog_hold: catalog_hold.clone(),
            ..MockConfig::default()
        });
        with_account(&core);
        let space = core
            .runtime()
            .block_on(core.create_space(None))
            .expect("a space")
            .id;
        let agent = agent_of(&core, &space);
        let settings = |seed: u32, effort: ReasoningEffort| {
            core.update_space_participant(
                agent.clone(),
                eidola_app_core::ParticipantUpdate {
                    seed: Some(Some(seed)),
                    reasoning_effort: Some(Some(effort)),
                    ..Default::default()
                },
                eidola_app_core::ExpectedScope::Any,
            )
        };
        core.runtime()
            .block_on(settings(1, ReasoningEffort::Low))
            .expect("the first settings");

        let hold = chat_harness::StreamHold::default();
        *catalog_hold.lock().unwrap() = Some(hold.clone());
        core.runtime().block_on(async {
            let turn = core.chat("first".into(), MODEL.into(), Some(space.clone()));
            let edit = async {
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
                while hold.waiting() == 0 {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "the turn never asked for the catalog"
                    );
                    tokio::time::sleep(std::time::Duration::from_millis(5)).await;
                }
                settings(2, ReasoningEffort::High)
                    .await
                    .expect("the settings change while the turn waits");
                hold.release();
            };
            let (answered, ()) = tokio::join!(turn, edit);
            answered.expect("the held turn");
        });
        core.runtime()
            .block_on(core.chat("second".into(), MODEL.into(), Some(space.clone())))
            .expect("the next turn");

        let sent = mock.chat_bodies();
        assert_eq!(sent.len(), 2);
        for (body, seed, effort) in [(&sent[0], 1, "low"), (&sent[1], 2, "high")] {
            assert_eq!(body["seed"], seed, "{body}");
            assert_eq!(body["reasoning_effort"], effort, "{body}");
        }
    });
}

/// A participant's seed is held to what every backend takes as one: past
/// `MAX_PARTICIPANT_SEED`, the edit is refused as a setting out of range
/// before anything is written, the rest of the edit included.
#[test]
fn a_seed_past_what_every_backend_takes_is_refused() {
    run(|| {
        let (_mock, core, _dir) = setup(MockConfig::default());
        with_account(&core);
        let first = core
            .runtime()
            .block_on(core.chat("hi".into(), MODEL.into(), None))
            .expect("the turn");
        let agent = core
            .runtime()
            .block_on(core.list_space_participants(first.space_id.clone()))
            .expect("roster")
            .into_iter()
            .find(|p| p.kind == eidola_app_core::ParticipantKind::Agent)
            .expect("the agent");
        let refused = core.runtime().block_on(core.update_space_participant(
            agent.id.clone(),
            eidola_app_core::ParticipantUpdate {
                label: Some("Renamed".into()),
                seed: Some(Some(u32::MAX)),
                ..Default::default()
            },
            eidola_app_core::ExpectedScope::Any,
        ));
        assert!(
            matches!(&refused, Err(AppError::Config { message }) if message.contains("seed")),
            "{refused:?}"
        );
        let after = core
            .runtime()
            .block_on(core.list_space_participants(first.space_id.clone()))
            .expect("roster")
            .into_iter()
            .find(|p| p.id == agent.id)
            .expect("the agent");
        assert_eq!(after.label, agent.label);
        assert_eq!(after.seed, None);
    });
}

/// A streamed `ReasoningDelta` is **persisted** as a `thinking` content block
/// on the inference, ahead of its `text` block — so reopening a space still
/// shows the thinking disclosure instead of losing it with the process.
/// It must **not** leak into the readable transcript or the upstream context:
/// both context queries join only `text` blocks.
#[test]
fn streamed_reasoning_persists_as_a_thinking_block() {
    run(|| {
        let (_mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkStreaming,
            ..MockConfig::default()
        });
        with_account(&core);

        let (tx, mut events_rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        let res = core.runtime().block_on(async {
            let drainer = async { while events_rx.recv().await.is_some() {} };
            let chat = core.chat_stream("stream me".into(), MODEL.into(), None, tx);
            let (res, ()) = tokio::join!(chat, drainer);
            res
        });
        let res = res.expect("stream should complete");

        // Read it back the way the GUI does — through the post tree.
        let tree = core
            .runtime()
            .block_on(core.get_space_tree(res.space_id.clone()))
            .expect("space tree");
        let inference = tree
            .iter()
            .find(|n| n.action_type == eidola_app_core::ActionType::Inference)
            .expect("the persisted response");

        let kinds: Vec<&str> = inference
            .blocks
            .iter()
            .map(|b| b.block_type.as_str())
            .collect();
        assert_eq!(
            kinds,
            vec!["thinking", "text"],
            "thinking is persisted before the answer"
        );
        assert_eq!(inference.blocks[0].text.as_deref(), Some("thinking…"));
        assert_eq!(
            inference.blocks[1].text.as_deref(),
            Some("Hello from the stream.")
        );

        // The flat transcript (and therefore the upstream context, which shares
        // the text-only block filter) sees the answer, never the thinking.
        let messages = core
            .runtime()
            .block_on(core.get_space_messages(res.space_id))
            .expect("messages");
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[1].content, "Hello from the stream.");
    });
}

/// REGRESSION: **a delta carrying both spellings of its reasoning is one
/// reasoning.** Some relays mirror `reasoning_content` into `reasoning` in the
/// same delta; reading every spelling streamed each piece twice, persisted it
/// twice in the `thinking` block, and would have continued an answer from a
/// doubled thought. The first spelling that carries text is read, so an empty
/// one beside a full one does not hide it.
#[test]
fn a_delta_carrying_both_reasoning_spellings_is_read_once() {
    for reasoning_content in ["thinking…", ""] {
        run(move || {
            let (_mock, core, _dir) = setup(MockConfig {
                chat: ChatBehavior::OkStreamingBothReasoningSpellings(reasoning_content),
                ..MockConfig::default()
            });
            with_account(&core);

            let (tx, events_rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
            let (res, (content, reasoning)) = core.runtime().block_on(async {
                let chat = core.chat_stream("stream me".into(), MODEL.into(), None, tx);
                tokio::join!(chat, collect_deltas(events_rx))
            });
            let res = res.expect("stream should complete");
            assert_eq!(reasoning, "thinking…", "streamed once");
            assert_eq!(content, "Hello from the stream.");

            let tree = core
                .runtime()
                .block_on(core.get_space_tree(res.space_id))
                .expect("space tree");
            let inference = tree
                .iter()
                .find(|n| n.action_type == eidola_app_core::ActionType::Inference)
                .expect("the persisted response");
            assert_eq!(inference.blocks[0].block_type, "thinking");
            assert_eq!(
                inference.blocks[0].text.as_deref(),
                Some("thinking…"),
                "persisted once"
            );
        });
    }
}

/// A persisted `thinking` block never reaches the model: the next turn's
/// upstream context carries the prior answer's text and nothing else.
#[test]
fn persisted_thinking_is_not_sent_upstream() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkStreaming,
            ..MockConfig::default()
        });
        with_account(&core);

        let (tx, mut rx1) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        let first = core.runtime().block_on(async {
            let drainer = async { while rx1.recv().await.is_some() {} };
            let chat = core.chat_stream("first".into(), MODEL.into(), None, tx);
            let (res, ()) = tokio::join!(chat, drainer);
            res
        });
        let space_id = first.expect("first turn").space_id;

        let (tx2, mut rx2) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        let second = core.runtime().block_on(async {
            let drainer = async { while rx2.recv().await.is_some() {} };
            let chat = core.chat_stream("second".into(), MODEL.into(), Some(space_id.clone()), tx2);
            let (res, ()) = tokio::join!(chat, drainer);
            res
        });
        second.expect("second turn");

        let body = mock
            .chat_bodies()
            .last()
            .cloned()
            .expect("the second turn's request body");
        let text = body.to_string();
        assert!(
            text.contains("Hello from the stream."),
            "the prior answer is in context: {text}"
        );
        assert!(
            !text.contains("thinking…"),
            "the prior turn's thinking must never be replayed upstream: {text}"
        );
    });
}

// ===========================================================================
// Auto-provisioning
// ===========================================================================

#[test]
fn auto_provisioning_empty_wallet_funded_account_succeeds() {
    run(|| {
        let (_mock, core, _dir) = setup(MockConfig::default());
        with_account(&core);

        // Wallet starts empty.
        let before = core
            .runtime()
            .block_on(core.wallet_credentials("eidola"))
            .expect("wallet");
        assert!(before.is_empty(), "wallet should start empty");

        let mut rx = core.subscribe_changes();
        let result = core
            .runtime()
            .block_on(core.chat("provision me".into(), MODEL.into(), None))
            .expect("chat should auto-provision and succeed");
        assert_eq!(result.content, "Hello from the mock.");

        // Allocation emits Wallet + Account transparently; chat then emits its
        // own Space/Wallet/Record. Account is only emitted by the allocate path.
        let changes = drain(&mut rx);
        assert!(
            changes.contains(&Change::Account(
                eidola_app_core::EIDOLA_BACKEND_ID.to_string()
            )),
            "auto-allocation should emit Account; got {changes:?}"
        );
        assert!(changes.contains(&Change::Wallet(
            eidola_app_core::EIDOLA_BACKEND_ID.to_string()
        )));

        // After the spend, a successor credential remains.
        let after = core
            .runtime()
            .block_on(core.wallet_credentials("eidola"))
            .expect("wallet");
        assert!(
            !after.is_empty(),
            "a successor credential should remain after the spend"
        );
    });
}

/// A credential is stored under the key that signed it and that the client
/// verified it against, never under an id the issuance response names. An
/// issuance naming another key is refused, and nothing enters the wallet.
#[test]
fn an_issuance_naming_another_key_is_refused() {
    run(|| {
        let (_mock, core, _dir) = setup(MockConfig {
            issued_key_id: Some("ab".repeat(32)),
            ..MockConfig::default()
        });
        with_account(&core);

        let mut rx = core.subscribe_changes();
        let err = core
            .runtime()
            .block_on(core.account_allocate("eidola", 100_000))
            .expect_err("an issuance naming another key must be refused");
        assert!(
            matches!(err, AppError::Credential { .. }),
            "unexpected error: {err:?}"
        );
        let changes = drain(&mut rx);
        assert!(
            !changes.iter().any(|c| matches!(c, Change::Wallet(_)))
                && !changes.iter().any(|c| matches!(c, Change::Account(_))),
            "a refused issuance announced a wallet or account change: {changes:?}"
        );
        let wallet = core
            .runtime()
            .block_on(core.wallet_credentials("eidola"))
            .expect("wallet");
        assert!(wallet.is_empty(), "nothing may be stored: {wallet:?}");
    });
}

/// A refund is a credential under the spent credential's own key. One naming
/// another key is not stored, so the spent credential stays `spending` rather
/// than gaining a successor labelled with a key it does not belong to. The
/// answer it came with stands.
#[test]
fn a_refund_naming_another_key_is_not_stored() {
    run(|| {
        let (_mock, core, _dir) = setup(MockConfig {
            refund_key_id: Some("ab".repeat(32)),
            ..MockConfig::default()
        });
        with_account(&core);

        let res = core
            .runtime()
            .block_on(core.chat("hello".into(), MODEL.into(), None))
            .expect("the answer was generated and paid for, so it is kept");
        assert_eq!(res.content, "Hello from the mock.");
        let wallet = core
            .runtime()
            .block_on(core.wallet_credentials("eidola"))
            .expect("wallet");
        assert!(
            wallet.is_empty(),
            "a successor was stored from a refund naming another key: {wallet:?}"
        );
        let spending = core
            .runtime()
            .block_on(core.wallet_spending_credentials("eidola"))
            .expect("spending");
        assert_eq!(spending.len(), 1, "the spent credential stays in flight");
    });
}

/// The request context is revealed by every spend of a credential and of all
/// its successors, so a credential issued under a context other clients do
/// not share is recognisable at each of them. The client refuses one, and
/// one carrying a different amount from the one it asked for, before
/// anything enters the wallet.
#[test]
fn an_issuance_that_could_mark_its_credential_is_refused() {
    for (what, config) in [
        (
            "a context of its own",
            MockConfig {
                issuance_context: Some(chat_harness::distinct_context()),
                ..MockConfig::default()
            },
        ),
        (
            "an amount other than the one asked for",
            MockConfig {
                issuance_extra_credits: 1,
                ..MockConfig::default()
            },
        ),
    ] {
        run(move || {
            let (_mock, core, _dir) = setup(config);
            with_account(&core);
            let err = core
                .runtime()
                .block_on(core.account_allocate("eidola", 100_000))
                .expect_err(what);
            assert!(
                matches!(err, AppError::Credential { .. }),
                "{what}: unexpected error: {err:?}"
            );
            let wallet = core
                .runtime()
                .block_on(core.wallet_credentials("eidola"))
                .expect("wallet");
            assert!(wallet.is_empty(), "{what}: stored {wallet:?}");
        });
    }
}

// ===========================================================================
// Credential lifetime: bounded by the key's acceptance deadline
// ===========================================================================

const WEEK_SECS: i64 = 7 * 86_400;

fn now_unix_secs() -> i64 {
    eidola_app_core::now_ms().div_euclid(1_000)
}

/// Sleep until the wall clock is safely past `secs` (unix seconds). The
/// lifecycle view reads the database's own clock, so a deadline is crossed by
/// waiting for it rather than by moving a test clock.
fn sleep_past_unix_secs(secs: i64) {
    let target_ms = secs * 1_000 + 300;
    let wait = target_ms - eidola_app_core::now_ms();
    if wait > 0 {
        std::thread::sleep(std::time::Duration::from_millis(wait as u64));
    }
}

fn margin_secs() -> i64 {
    eidola_app_core::CREDENTIAL_SPEND_MARGIN.as_secs() as i64
}

fn credential_states(core: &AppCore) -> Vec<(String, i64)> {
    core.runtime()
        .block_on(core.wallet_lifecycle("eidola"))
        .expect("lifecycle")
        .into_iter()
        .map(|c| (c.state, c.generation))
        .collect()
}

/// Allocations the wallet has seen: every allocation mints a generation-0
/// credential, and every spend's successor is a later generation.
fn allocations(core: &AppCore) -> usize {
    credential_states(core)
        .iter()
        .filter(|(_, generation)| *generation == 0)
        .count()
}

/// A credential issued moments before its key stops *issuing* is still
/// spendable after that moment: the server accepts it for a further epoch,
/// and the client must not strand the balance it debited at issuance.
#[test]
fn a_credential_issued_just_before_its_key_stops_issuing_stays_spendable() {
    run(|| {
        let config = MockConfig::default();
        let deadline = config.key_deadline.clone();
        let (mock, core, _dir) = setup(config);
        with_account(&core);
        // The first turn reads the key list before `issue_until`, which is
        // whole seconds from a clock read: four seconds leaves at least three
        // for a turn on a loaded machine.
        let (issue_until, _) = deadline.issuing_ends_in(&core, 4, WEEK_SECS as u64, true);

        let first = std::time::Instant::now();
        core.runtime()
            .block_on(core.chat("first".into(), MODEL.into(), None))
            .unwrap_or_else(|e| {
                panic!(
                    "the first turn provisions and spends ({:?} in): {e:?}",
                    first.elapsed()
                )
            });
        assert_eq!(allocations(&core), 1);

        sleep_past_unix_secs(issue_until);
        assert!(
            credential_states(&core)
                .iter()
                .any(|(state, _)| state == "active"),
            "past issue_until but inside accept_until the change stays spendable: {:?}",
            credential_states(&core)
        );

        core.runtime()
            .block_on(core.chat("second".into(), MODEL.into(), None))
            .expect("the second turn spends the change");
        assert_eq!(mock.chat_hits(), 2);
        assert_eq!(
            allocations(&core),
            1,
            "the second turn must spend the existing credential, not allocate again"
        );
    });
}

/// The spendable life does end — `CREDENTIAL_SPEND_MARGIN` before the key's
/// acceptance deadline. Past it the credential reads `expired`, and the
/// provisioning queue no longer picks it: the next turn goes to allocate a
/// fresh credential instead (and here finds no key still issuing, so fails
/// before any completion request).
#[test]
fn a_credential_lapses_its_spend_margin_before_the_keys_acceptance_deadline() {
    run(|| {
        let config = MockConfig::default();
        let deadline = config.key_deadline.clone();
        let (mock, core, _dir) = setup(config);
        with_account(&core);
        // Issuing ends four seconds from now (whole seconds from a clock read,
        // so at least three for the first turn on a loaded machine) and
        // acceptance one epoch later, at the spend deadline plus the margin:
        // an epoch of margin + 1 seconds.
        let (issue_until, _) = deadline.issuing_ends_in(&core, 4, (margin_secs() + 1) as u64, true);
        let spend_until = issue_until + 1;

        core.runtime()
            .block_on(core.chat("first".into(), MODEL.into(), None))
            .expect("the first turn provisions and spends");
        assert!(
            credential_states(&core)
                .iter()
                .any(|(state, _)| state == "active"),
            "before the spend deadline the change is spendable"
        );

        sleep_past_unix_secs(spend_until);
        // The unspent change lapses; the settled spend keeps saying what it was
        // until the key's acceptance deadline itself.
        let mut states = credential_states(&core);
        states.sort_by_key(|(_, generation)| *generation);
        assert_eq!(
            states,
            vec![("spent".to_string(), 0), ("expired".to_string(), 1)],
            "past accept_until less the margin, no credential under the key is spendable"
        );

        let err = core
            .runtime()
            .block_on(core.chat("second".into(), MODEL.into(), None))
            .expect_err("no spendable credential and no key still issuing");
        assert!(matches!(err, AppError::Credential { .. }), "got {err:?}");
        assert_eq!(
            mock.chat_hits(),
            1,
            "the lapsed credential must never be spent"
        );
    });
}

/// The account is debited at issuance, so a credential that would be born
/// already past its spend deadline is refused before the issuance request: a
/// server advertising an acceptance window shorter than the margin gets no
/// allocation, and the turn fails having written and announced nothing of
/// the wallet.
#[test]
fn issuance_is_refused_when_the_key_could_not_be_spent_under() {
    run(|| {
        let now = now_unix_secs();
        // Issuing until now + 30, accepted until a minute short of the margin
        // from now: an epoch shorter than the margin.
        let (window, calendar) =
            KeyWindow::epoch_ending_at(now + 30, (margin_secs() - 60 - 30) as u64);
        let (mock, core, _dir) = setup(MockConfig {
            key_window: Some(window),
            issuer_calendar: Some(calendar),
            ..MockConfig::default()
        });
        with_account(&core);
        let mut rx = core.subscribe_changes();

        let err = core
            .runtime()
            .block_on(core.chat("hi".into(), MODEL.into(), None))
            .expect_err("issuance under a key about to lapse is refused");
        assert!(matches!(err, AppError::Credential { .. }), "got {err:?}");
        assert_eq!(mock.chat_hits(), 0);
        assert!(credential_states(&core).is_empty(), "nothing was issued");

        let changes = drain(&mut rx);
        assert!(
            !changes.iter().any(|c| matches!(c, Change::Wallet(_)))
                && !changes.iter().any(|c| matches!(c, Change::Account(_))),
            "a refused issuance announces no wallet or account write; got {changes:?}"
        );
        assert!(changes.contains(&Change::SpaceIndex), "the post survives");
    });
}

// ===========================================================================
// Issuer keys against the public calendar, one per epoch
// ===========================================================================

/// A key whose windows are not one epoch's on the public calendar is refused
/// before anything is requested: a window nobody could have computed in
/// advance is one a server could have timed around this client.
#[test]
fn a_key_off_the_calendar_is_refused_before_issuance() {
    run(|| {
        let now = now_unix_secs();
        // An issuing window covering now that starts at an arbitrary instant,
        // the shape keys had before they were put on a calendar.
        let (mock, core, _dir) = setup(MockConfig {
            key_window: Some(KeyWindow::from_unix_secs(
                now - 3_600,
                now - 3_600 + WEEK_SECS,
                now - 3_600 + 2 * WEEK_SECS,
            )),
            ..MockConfig::default()
        });
        with_account(&core);
        let mut rx = core.subscribe_changes();

        let err = core
            .runtime()
            .block_on(core.chat("hi".into(), MODEL.into(), None))
            .expect_err("a key off the calendar is refused");
        assert!(
            matches!(
                err,
                AppError::IssuerKeyRefused {
                    refusal: IssuerKeyRefusal::NotOnCalendar
                }
            ),
            "got {err:?}"
        );
        assert_eq!(mock.chat_hits(), 0);
        assert!(credential_states(&core).is_empty(), "nothing was issued");
        let changes = drain(&mut rx);
        assert!(
            !changes.iter().any(|c| matches!(c, Change::Wallet(_)))
                && !changes.iter().any(|c| matches!(c, Change::Account(_))),
            "a refused key announces no wallet or account write; got {changes:?}"
        );
    });
}

/// The same key the client checks is the one the calendar's production
/// constants describe: with no test calendar, the mock's windows are the
/// production epoch's, and they are accepted.
#[test]
fn the_production_calendars_current_epoch_is_accepted() {
    run(|| {
        let (_mock, core, _dir) = setup(MockConfig::default());
        with_account(&core);
        core.runtime()
            .block_on(core.account_allocate("eidola", 1_000))
            .expect("the current epoch's key on the production calendar issues");
    });
}

/// An honest server has one key per epoch. Once this client has seen the
/// epoch's key, a different one for the same epoch is refused — before any
/// issuance request, though the second key is real and would have signed —
/// and the refusal lasts until the next epoch, whose key is accepted.
#[test]
fn a_second_key_for_a_seen_epoch_is_refused_until_the_next_epoch() {
    run(|| {
        let config = MockConfig::default();
        let key_swap = config.key_swap.clone();
        let deadline = config.key_deadline.clone();
        let (mock, core, _dir) = setup(config);
        with_account(&core);
        // An epoch boundary ten seconds from now, on week-long epochs (a
        // key's acceptance has to outlast the spend margin): whole seconds
        // from a clock read, so at least nine for the four requests below
        // that must all land inside the epoch on a loaded machine.
        let (boundary, calendar) = deadline.issuing_ends_in(&core, 10, WEEK_SECS as u64, false);

        let first = core
            .runtime()
            .block_on(core.account_allocate("eidola", 1_000_000))
            .expect("the epoch's first key issues");
        let before = credential_states(&core).len();
        assert_eq!(before, 1);

        key_swap.swap();
        let err = core
            .runtime()
            .block_on(core.account_allocate("eidola", 1_000))
            .expect_err("a second key for the epoch is refused");
        let epoch = calendar
            .epoch_at(u64::try_from(boundary - 1).unwrap())
            .expect("on the calendar");
        assert!(
            matches!(
                &err,
                AppError::IssuerKeyRefused {
                    refusal: IssuerKeyRefusal::SecondKeyForEpoch { epoch: e }
                } if *e == epoch
            ),
            "got {err:?}"
        );
        assert_eq!(
            credential_states(&core).len(),
            before,
            "nothing was issued under the second key"
        );
        // The credential already held is untouched and still spends.
        core.runtime()
            .block_on(core.chat("still works".into(), MODEL.into(), None))
            .expect("a held credential keeps working");
        assert_eq!(mock.chat_hits(), 1);

        // Asking again is refused the same way: nothing about the refusal
        // wears off within the epoch.
        let refused_again = core
            .runtime()
            .block_on(core.account_allocate("eidola", 1_000));
        assert!(
            matches!(refused_again, Err(AppError::IssuerKeyRefused { .. })),
            "got {refused_again:?}"
        );

        sleep_past_unix_secs(boundary);
        let next = core
            .runtime()
            .block_on(core.account_allocate("eidola", 1_000))
            .expect("the next epoch's key issues");
        assert_eq!(next.issuer_key_id, key_swap.second_key_id());
        assert_ne!(next.issuer_key_id, first.issuer_key_id);
    });
}

/// An honest server has a distinct key for every epoch. One that keeps its
/// key across a boundary lists it for the epoch just ended and for the new
/// one, and the client refuses it: a key the record could hold for one epoch
/// only would leave the other to be filled by whatever the server shows next.
#[test]
fn a_key_kept_across_an_epoch_boundary_is_refused() {
    run(|| {
        let config = MockConfig::default();
        let deadline = config.key_deadline.clone();
        let (_mock, core, _dir) = setup(config);
        with_account(&core);
        let (boundary, _) = deadline.issuing_ends_in(&core, 6, WEEK_SECS as u64, false);
        core.runtime()
            .block_on(core.account_allocate("eidola", 1_000))
            .expect("the epoch's key issues");

        sleep_past_unix_secs(boundary);
        let err = core
            .runtime()
            .block_on(core.account_allocate("eidola", 1_000))
            .expect_err("the same key for the next epoch is refused");
        assert!(
            matches!(
                err,
                AppError::IssuerKeyRefused {
                    refusal: IssuerKeyRefusal::OneKeyForSeveralEpochs { .. }
                }
            ),
            "got {err:?}"
        );
        assert_eq!(credential_states(&core).len(), 1, "nothing more was issued");
    });
}

/// The record remembers which epoch each key was seen for, so a key reused
/// for a later epoch is refused even when the listing leaves out the entry
/// it would have collided with.
#[test]
fn a_key_seen_for_one_epoch_is_refused_for_the_next() {
    run(|| {
        let config = MockConfig::default();
        let omit = config.omit_previous_key.clone();
        let deadline = config.key_deadline.clone();
        let (_mock, core, _dir) = setup(config);
        with_account(&core);
        let (boundary, _) = deadline.issuing_ends_in(&core, 6, WEEK_SECS as u64, false);
        core.runtime()
            .block_on(core.account_allocate("eidola", 1_000))
            .expect("the epoch's key issues");

        omit.store(true, std::sync::atomic::Ordering::SeqCst);
        sleep_past_unix_secs(boundary);
        let err = core
            .runtime()
            .block_on(core.account_allocate("eidola", 1_000))
            .expect_err("a key already seen for the previous epoch is refused");
        assert!(
            matches!(
                err,
                AppError::IssuerKeyRefused {
                    refusal: IssuerKeyRefusal::OneKeyForSeveralEpochs { .. }
                }
            ),
            "got {err:?}"
        );
    });
}

/// The record is kept on disk: a client that restarts still refuses a
/// second key for an epoch it saw before the restart.
#[test]
fn the_key_seen_for_an_epoch_survives_a_restart() {
    run(|| {
        // The upstream runs on a runtime of its own so it outlives the core.
        let config = MockConfig::default();
        let key_swap = config.key_swap.clone();
        let mock_rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("mock runtime");
        let mock = mock_rt.block_on(chat_harness::start(config.clone()));
        let (_unused, core, dir) = setup(config);
        core.runtime()
            .block_on(core.set_base_url("eidola", mock.base_url.clone()))
            .expect("point at the lasting upstream");
        with_account(&core);
        core.runtime()
            .block_on(core.account_allocate("eidola", 1_000))
            .expect("the epoch's first key issues");
        drop(core);

        key_swap.swap();
        let core = chat_harness::reopen_core(&dir, &mock.base_url);
        let err = core
            .runtime()
            .block_on(core.account_allocate("eidola", 1_000))
            .expect_err("a second key for the epoch is refused after a restart");
        assert!(
            matches!(
                err,
                AppError::IssuerKeyRefused {
                    refusal: IssuerKeyRefusal::SecondKeyForEpoch { .. }
                }
            ),
            "got {err:?}"
        );
    });
}

// ===========================================================================
// Typed failure: pre-space errors leave zero durable trace, emit nothing
// ===========================================================================

// ===========================================================================
// Regenerate (Revise mode) — a new agent generation of an inference's item
// ===========================================================================

#[test]
fn regenerate_replaces_answer_with_a_new_generation() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig::default());
        with_account(&core);

        let result = core
            .runtime()
            .block_on(core.chat("How do tides work?".into(), MODEL.into(), None))
            .expect("chat should succeed");

        // The inference action id is reachable via the Record (spend trail:
        // credential → request → action).
        let trail = core
            .runtime()
            .block_on(core.spend_trail(10, 0))
            .expect("spend trail");
        let inference_action_id = trail
            .iter()
            .find_map(|e| e.action_id.clone())
            .expect("spend trail carries the inference action id");

        // Regenerate: a new generation of the SAME inference item (Revise),
        // a second real spend.
        let regen = core
            .runtime()
            .block_on(core.regenerate(inference_action_id, MODEL.into()))
            .expect("regenerate should succeed");
        assert_eq!(regen.space_id, result.space_id);
        assert!(regen.credits_charged > 0);

        // Exercise the schema's chain-derived numbering through the same
        // render query the GUI uses, after a real paid regeneration.
        let tree = core
            .runtime()
            .block_on(core.get_space_tree(result.space_id.clone()))
            .unwrap();
        let answer = tree
            .iter()
            .find(|post| post.action_type == eidola_app_core::ActionType::Inference)
            .unwrap();
        assert_eq!((answer.generation, answer.generation_count), (1, 2));
        let question = tree
            .iter()
            .find(|post| post.action_type == eidola_app_core::ActionType::UserInput)
            .unwrap();
        assert_eq!((question.generation, question.generation_count), (0, 1));

        // The default view shows the regenerated answer in place — still two
        // messages (user + current answer), not three: Revise replaces in the
        // default view, where Reply would have appended a sibling.
        let messages = core
            .runtime()
            .block_on(core.get_space_messages(result.space_id))
            .expect("messages");
        assert_eq!(
            messages.len(),
            2,
            "regenerate replaces the answer, not appends; got {messages:?}"
        );
        assert_eq!(messages[0].role, eidola_app_core::PostRole::User);
        assert_eq!(messages[1].role, eidola_app_core::PostRole::Assistant);

        // Two model calls → two inference requests recorded (each generation is
        // its own costed inference).
        assert_eq!(mock.chat_hits(), 2);
        let requests = core
            .runtime()
            .block_on(core.list_requests(30, 0))
            .expect("requests");
        assert_eq!(
            requests
                .iter()
                .filter(|r| r.path == chat_harness::items::PATH)
                .count(),
            2,
            "two inference requests recorded"
        );
    });
}

#[test]
fn regenerate_sends_only_upstream_context_at_current_versions() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig::default());
        with_account(&core);

        // Two full turns: u1 -> i1 -> u2 -> i2.
        let first = core
            .runtime()
            .block_on(core.chat("How do tides work?".into(), MODEL.into(), None))
            .expect("first chat");
        core.runtime()
            .block_on(core.chat(
                "And why two per day?".into(),
                MODEL.into(),
                Some(first.space_id.clone()),
            ))
            .expect("second chat");

        // Locate the first user post and the FIRST inference via the tree.
        let tree = core
            .runtime()
            .block_on(core.get_space_tree(first.space_id.clone()))
            .expect("tree");
        assert_eq!(tree.len(), 4, "u1, i1, u2, i2; got {tree:#?}");
        let u1 = tree[0].action_id.clone();
        let u1_item = tree[0].item_id.clone();
        assert_eq!(tree[1].action_type, eidola_app_core::ActionType::Inference);
        let i1 = tree[1].action_id.clone();

        // The header stamp names the post's *current generation*, so the
        // pre-edit bytes need the pre-edit snapshot.
        let before = Stamps::of(&core, &first.space_id);

        // Edit the upstream question, then regenerate the FIRST answer.
        core.runtime()
            .block_on(core.edit_post(u1, "How do tides work? Explain it for a sailor.".into()))
            .expect("edit");
        core.runtime()
            .block_on(core.regenerate(i1, MODEL.into()))
            .expect("regenerate");

        // The regenerate call (third request) must see ONLY its upstream
        // thread — the edited question at its most recent version — never the
        // downstream turn (u2/i2) or its own prior output (i1). Rendered bytes
        // are pinned: system prompt + protocol note, then the edited post under
        // its human author's header.
        let after = Stamps::of(&core, &first.space_id);
        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 3, "two chats + one regenerate");
        assert_eq!(
            flat_messages(&bodies[2]),
            vec![
                (
                    "system".to_string(),
                    system_message(Some(SEEDED_SYSTEM_PROMPT), DEFAULT_AGENT_LABEL)
                ),
                (
                    "user".to_string(),
                    after.headed(
                        &u1_item,
                        HUMAN_LABEL,
                        "How do tides work? Explain it for a sailor."
                    )
                )
            ],
            "regenerate context = system prompt + upstream only, most-recent versions"
        );

        // The handle is derived from the ITEM id, so the edit did not change
        // it: the bytes the model already read keep naming the same post. The
        // *stamp* does move, because an edit is a new generation and the stamp
        // dates the text it heads — the honest answer, and still byte-stable:
        // it moves only when the body it heads moves anyway.
        assert_eq!(
            flat_messages(&bodies[0])[1].1,
            before.headed(&u1_item, HUMAN_LABEL, "How do tides work?"),
            "the pre-edit rendering carries the same handle"
        );

        // Sanity: the second chat (a Reply on the linear spine) saw the full
        // thread — its target's inclusive ancestry is the whole conversation —
        // plus the leading system message (u1, i1, u2 + system = 4).
        let second_messages = bodies[1]["messages"].as_array().expect("messages").len();
        assert_eq!(
            second_messages, 4,
            "a linear reply sees the full thread + system prompt"
        );
    });
}

/// Quoted references: a post carrying a `{{ embed N }}` marker sends the
/// referenced passage upstream **attributed** — handle, author, annotation —
/// in that post's message, and a reference the body never embedded rides in a
/// trailing footnote block rather than reaching the model as nothing at all.
/// Unmapped markers stay literal (honest degradation, mirroring the editor).
#[test]
fn upstream_context_expands_embed_markers_into_quotes() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkStreaming,
            ..MockConfig::default()
        });
        with_account(&core);

        // A source post, then a post quoting a range of its text block.
        let source = core
            .runtime()
            .block_on(core.post(
                "The mitochondria is the powerhouse of the cell".into(),
                None,
            ))
            .expect("source post");
        let tree = core
            .runtime()
            .block_on(core.get_space_tree(source.space_id.clone()))
            .expect("tree");
        let block_id = tree[0].blocks[0].id.clone();
        // The body carries a structural marker (expands), an unmapped marker
        // (stays literal), and a fence-defused marker of the SAME mapped
        // ordinal (stays literal — the editor renders it literal, so the
        // wire must too; expansion is structural, not line-based). Reference 2
        // has no marker anywhere — the human reads it in the footnote rail, so
        // the model must read it too.
        let posted = core
            .runtime()
            .block_on(
                core.post_with_references(
                    "What does this mean?\n\n{{ embed 1 }}\n\nAnd {{ embed 9 }} is unmapped.\n\n\
                 ```\n\n{{ embed 1 }}\n\n```"
                        .into(),
                    Some(source.space_id.clone()),
                    None,
                    vec![
                        eidola_app_core::ReferenceSpec {
                            antecedent_action_id: source.action_id.clone(),
                            content_block_id: Some(block_id.clone()),
                            range_start: Some(24),
                            range_end: Some(34), // "powerhouse"
                            annotation: None,
                        },
                        eidola_app_core::ReferenceSpec {
                            antecedent_action_id: source.action_id.clone(),
                            content_block_id: Some(block_id),
                            range_start: Some(4),
                            range_end: Some(16), // "mitochondria"
                            annotation: Some("the organelle itself".into()),
                        },
                    ],
                ),
            )
            .expect("post with reference");

        // Request a response to the quoting post.
        let (tx, mut events_rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        core.runtime()
            .block_on(async {
                let collector = async { while events_rx.recv().await.is_some() {} };
                let respond = core.respond_stream(
                    posted.space_id.clone(),
                    MODEL.into(),
                    posted.action_id.clone(),
                    tx,
                );
                let (res, ()) = tokio::join!(respond, collector);
                res
            })
            .expect("respond_stream should succeed");

        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 1);
        let contents: Vec<String> = bodies[0]["messages"]
            .as_array()
            .expect("messages array")
            .iter()
            .map(|m| m["content"].as_str().unwrap_or_default().to_string())
            .collect();
        // system + u1 + u2 (the quoting post, expanded).
        assert_eq!(
            contents.len(),
            3,
            "system + two user turns; got {contents:?}"
        );
        let quoted = format!(
            "#{} · {HUMAN_LABEL}",
            eidola_app_core::post_handle(&source.item_id)
        );
        let stamps = Stamps::of(&core, &posted.space_id);
        assert_eq!(
            contents[2],
            stamps.headed(
                &posted.item_id,
                HUMAN_LABEL,
                &format!(
                    "What does this mean?\n\n[1] {quoted}\n> powerhouse\n\n\
                     And {{{{ embed 9 }}}} is unmapped.\n\n\
                     ```\n\n{{{{ embed 1 }}}}\n\n```\n\n\
                     Passages this post quotes:\n\
                     [2] {quoted} — the organelle itself\n> mitochondria"
                )
            ),
            "the embedded passage expands attributed, in place; the un-embedded one is \
             footnoted; unmapped and fence-defused markers go upstream literal"
        );
    });
}

/// Drafts are the person's alone until they post one: a turn sends nothing of
/// the drafts saved beside it, including the one its own post came from.
#[test]
fn a_turn_sends_nothing_of_the_drafts_in_its_space() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkStreaming,
            ..MockConfig::default()
        });
        with_account(&core);
        let first = core
            .runtime()
            .block_on(core.post("How do tides work?".into(), None))
            .expect("post");
        let draft = |body: &str, revision| eidola_app_core::drafts::DraftWrite {
            id: eidola_app_core::drafts::new_draft_id(),
            space_id: first.space_id.clone(),
            parent_action_id: Some(first.action_id.clone()),
            body: body.into(),
            references: Vec::new(),
            revision,
            edits: None,
        };
        let sent = draft("And an unsent wording of the next one", 1);
        for saved in [&sent, &draft("A half-formed doubt", 2)] {
            core.runtime()
                .block_on(core.save_draft(saved.clone()))
                .expect("save");
        }
        let posted = core
            .runtime()
            .block_on(core.post_draft(
                sent.id,
                "And the spring ones?".into(),
                first.space_id.clone(),
                Some(first.action_id.clone()),
                Vec::new(),
            ))
            .expect("post from a draft");

        let (tx, mut events_rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        core.runtime()
            .block_on(async {
                let collector = async { while events_rx.recv().await.is_some() {} };
                let respond =
                    core.respond_stream(posted.space_id, MODEL.into(), posted.action_id, tx);
                tokio::join!(respond, collector).0
            })
            .expect("respond_stream should succeed");

        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 1);
        let sent = bodies[0]["messages"].to_string();
        assert!(sent.contains("And the spring ones?"), "{sent}");
        assert!(!sent.contains("unsent wording"), "{sent}");
        assert!(!sent.contains("half-formed"), "{sent}");
    });
}

/// The second route to a marker-less reference (the first is a draft whose
/// marker was deleted): `edit_post` replicates every surviving reference edge
/// onto the new generation without consulting the new body. The human keeps
/// reading the passage in the footnote rail, so the model keeps receiving it —
/// as a footnote, since the edited body no longer embeds it.
#[test]
fn a_reference_whose_marker_an_edit_removed_still_reaches_the_model() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkStreaming,
            ..MockConfig::default()
        });
        with_account(&core);

        let source = core
            .runtime()
            .block_on(core.post("Tides come from the moon's pull.".into(), None))
            .expect("source post");
        let tree = core
            .runtime()
            .block_on(core.get_space_tree(source.space_id.clone()))
            .expect("tree");
        let block_id = tree[0].blocks[0].id.clone();
        let quoting = core
            .runtime()
            .block_on(core.post_with_references(
                "Is this right?\n\n{{ embed 1 }}".into(),
                Some(source.space_id.clone()),
                None,
                vec![eidola_app_core::ReferenceSpec {
                    antecedent_action_id: source.action_id.clone(),
                    content_block_id: Some(block_id),
                    range_start: Some(20),
                    range_end: Some(31), // "moon's pull"
                    annotation: None,
                }],
            ))
            .expect("post with reference");

        // The edit drops the marker and keeps the edge.
        let edited = core
            .runtime()
            .block_on(core.edit_post(quoting.action_id.clone(), "Is this right?".into()))
            .expect("edit");

        let (tx, mut events_rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        core.runtime()
            .block_on(async {
                let collector = async { while events_rx.recv().await.is_some() {} };
                let respond = core.respond_stream(
                    edited.space_id.clone(),
                    MODEL.into(),
                    edited.action_id.clone(),
                    tx,
                );
                let (res, ()) = tokio::join!(respond, collector);
                res
            })
            .expect("respond_stream should succeed");

        let bodies = mock.chat_bodies();
        let last = flat_messages(&bodies[0]).pop().expect("the edited post");
        let stamps = Stamps::of(&core, &edited.space_id);
        assert_eq!(
            last.1,
            stamps.headed(
                &edited.item_id,
                HUMAN_LABEL,
                &format!(
                    "Is this right?\n\nPassages this post quotes:\n[1] #{} · {HUMAN_LABEL}\n\
                     > moon's pull",
                    eidola_app_core::post_handle(&source.item_id)
                )
            ),
            "an edge the edited body no longer embeds is footnoted, not dropped"
        );
    });
}

/// A range-less reference is a **backlink** — a pointer to a post, not a quote
/// of one (`ReferenceSpec`'s range fields are "both present or both absent").
/// It has no passage to stand in for a marker, and reporting it as a quote
/// whose range broke would be a plain untruth about an ordinary edge.
#[test]
fn a_reference_that_names_no_range_reads_as_a_backlink_not_a_broken_quote() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkStreaming,
            ..MockConfig::default()
        });
        with_account(&core);

        let source = core
            .runtime()
            .block_on(core.post("Tides come from the moon's pull.".into(), None))
            .expect("source post");
        let posted = core
            .runtime()
            .block_on(core.post_with_references(
                "See also.\n\n{{ embed 1 }}".into(),
                Some(source.space_id.clone()),
                None,
                vec![eidola_app_core::ReferenceSpec {
                    antecedent_action_id: source.action_id.clone(),
                    content_block_id: None,
                    range_start: None,
                    range_end: None,
                    annotation: Some("for context".into()),
                }],
            ))
            .expect("a range-less reference is a backlink, and is allowed");

        let (tx, mut events_rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        core.runtime()
            .block_on(async {
                let collector = async { while events_rx.recv().await.is_some() {} };
                let respond = core.respond_stream(
                    posted.space_id.clone(),
                    MODEL.into(),
                    posted.action_id.clone(),
                    tx,
                );
                let (res, ()) = tokio::join!(respond, collector);
                res
            })
            .expect("respond_stream should succeed");

        let last = flat_messages(&mock.chat_bodies()[0])
            .pop()
            .expect("the quoting post");
        let stamps = Stamps::of(&core, &posted.space_id);
        assert_eq!(
            last.1,
            stamps.headed(
                &posted.item_id,
                HUMAN_LABEL,
                &format!(
                    "See also.\n\n{{{{ embed 1 }}}}\n\n\
                     Passages this post quotes:\n\
                     [1] #{} · {HUMAN_LABEL} — for context\n\
                     (referenced without quoting a passage)",
                    eidola_app_core::post_handle(&source.item_id)
                )
            ),
            "a backlink names its target and says it quoted nothing"
        );
    });
}

/// A per-space label overridden to **empty** is a documented state — on an
/// override column `NULL` inherits and `''` means "override to empty", and
/// `set_space_participant_override` deliberately allows it. Every byline has to
/// survive it: the quoted post keeps its handle, with nothing dangling after
/// the header separator.
#[test]
fn a_quote_whose_author_has_no_name_here_keeps_a_clean_handle() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkStreaming,
            ..MockConfig::default()
        });
        with_account(&core);

        let source = core
            .runtime()
            .block_on(core.post("Tides come from the moon's pull.".into(), None))
            .expect("source post");
        let tree = core
            .runtime()
            .block_on(core.get_space_tree(source.space_id.clone()))
            .expect("tree");
        let posted = core
            .runtime()
            .block_on(core.post_with_references(
                "Is this right?\n\n{{ embed 1 }}".into(),
                Some(source.space_id.clone()),
                None,
                vec![eidola_app_core::ReferenceSpec {
                    antecedent_action_id: source.action_id.clone(),
                    content_block_id: Some(tree[0].blocks[0].id.clone()),
                    range_start: Some(20),
                    range_end: Some(31), // "moon's pull"
                    annotation: None,
                }],
            ))
            .expect("post with reference");

        core.runtime()
            .block_on(core.set_space_participant_override(
                source.space_id.clone(),
                eidola_app_core::HUMAN_PARTICIPANT_ID.to_string(),
                eidola_app_core::ParticipantOverride {
                    label: Some(Some(String::new())),
                    model_ref: None,
                    system_prompt: None,
                    notify_policy: None,
                },
            ))
            .expect("an empty override is a real state");

        let (tx, mut events_rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        core.runtime()
            .block_on(async {
                let collector = async { while events_rx.recv().await.is_some() {} };
                let respond = core.respond_stream(
                    posted.space_id.clone(),
                    MODEL.into(),
                    posted.action_id.clone(),
                    tx,
                );
                let (res, ()) = tokio::join!(respond, collector);
                res
            })
            .expect("respond_stream should succeed");

        let sent = flat_messages(&mock.chat_bodies()[0])
            .into_iter()
            .map(|(_, c)| c)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            sent.contains(&format!(
                "[1] #{}\n> moon's pull",
                eidola_app_core::post_handle(&source.item_id)
            )),
            "the handle stands alone when this space gives its author no name: {sent}"
        );
        assert!(
            !sent.contains(&format!(
                "[1] #{} · ",
                eidola_app_core::post_handle(&source.item_id)
            )),
            "a byline never trails the header separator into nothing: {sent}"
        );
    });
}

/// A quote names a **concrete generation**. Once that generation is superseded,
/// the item's handle opens the *tip* — different text under the byline of the
/// excerpt beside it — so the handle is withheld and the quote renders as an
/// earlier version, the same shape a cross-space quote takes. An address that
/// resolves to something other than what the model is reading is worse than no
/// address.
#[test]
fn a_quote_of_a_since_edited_post_is_not_offered_its_handle() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkStreaming,
            ..MockConfig::default()
        });
        with_account(&core);

        let source = core
            .runtime()
            .block_on(core.post("Tides come from the moon's pull.".into(), None))
            .expect("source post");
        let tree = core
            .runtime()
            .block_on(core.get_space_tree(source.space_id.clone()))
            .expect("tree");
        let quoting = core
            .runtime()
            .block_on(core.post_with_references(
                "Is this right?\n\n{{ embed 1 }}".into(),
                Some(source.space_id.clone()),
                None,
                vec![eidola_app_core::ReferenceSpec {
                    antecedent_action_id: source.action_id.clone(),
                    content_block_id: Some(tree[0].blocks[0].id.clone()),
                    range_start: Some(20),
                    range_end: Some(31), // "moon's pull"
                    annotation: None,
                }],
            ))
            .expect("post with reference");

        // The quoted post is edited: the passage stays what it was, the handle
        // now opens something else.
        core.runtime()
            .block_on(core.edit_post(
                source.action_id.clone(),
                "Tides come from the sun as well.".into(),
            ))
            .expect("edit");

        let (tx, mut events_rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        core.runtime()
            .block_on(async {
                let collector = async { while events_rx.recv().await.is_some() {} };
                let respond = core.respond_stream(
                    quoting.space_id.clone(),
                    MODEL.into(),
                    quoting.action_id.clone(),
                    tx,
                );
                let (res, ()) = tokio::join!(respond, collector);
                res
            })
            .expect("respond_stream should succeed");

        let sent = flat_messages(&mock.chat_bodies()[0])
            .into_iter()
            .map(|(_, c)| c)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            sent.contains(&format!(
                "[1] {HUMAN_LABEL} (a post outside this space, or an earlier version)\n\
                 > moon's pull"
            )),
            "a superseded generation is named as one, not addressed: {sent}"
        );
        assert!(
            !sent.contains(&format!(
                "[1] #{} · ",
                eidola_app_core::post_handle(&source.item_id)
            )),
            "the item handle opens the edited text, so it may not be offered: {sent}"
        );
    });
}

#[test]
fn branch_reply_sends_only_its_branch_context() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkStreaming,
            ..MockConfig::default()
        });
        with_account(&core);

        // A linear spine, streamed: u1 -> i1 -> u2 -> i2.
        let (tx, _rx1) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        let first = core
            .runtime()
            .block_on(core.chat_stream("How do tides work?".into(), MODEL.into(), None, tx))
            .expect("first turn");
        let (tx, _rx2) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        core.runtime()
            .block_on(core.chat_stream(
                "And why two per day?".into(),
                MODEL.into(),
                Some(first.space_id.clone()),
                tx,
            ))
            .expect("second turn");

        // Branch off the FIRST answer (u2 already replies to i1, so this
        // reply forks the thread there).
        let tree = core
            .runtime()
            .block_on(core.get_space_tree(first.space_id.clone()))
            .expect("tree");
        assert_eq!(tree.len(), 4, "u1, i1, u2, i2; got {tree:#?}");
        assert_eq!(tree[1].action_type, eidola_app_core::ActionType::Inference);
        let u1_item = tree[0].item_id.clone();
        let i1_item = tree[1].item_id.clone();
        let i1 = tree[1].action_id.clone();

        let (tx, _rx3) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        core.runtime()
            .block_on(core.chat_stream_reply(
                "What about spring tides?".into(),
                MODEL.into(),
                Some(first.space_id.clone()),
                Some(i1),
                tx,
            ))
            .expect("branch reply");
        let branch_item = item_id_of(&core, &first.space_id, "What about spring tides?");

        // The branch ask (third request) must see ONLY its own branch: the
        // ancestry of the new post — never the sibling turn (u2/i2). Exact
        // bytes: every message headed, and the responding agent's own prior
        // answer (and only it) rendered `assistant`.
        //
        // The sibling turn is *named* rather than shown: the space now branches
        // at i1, so the turn carries a trailing thread map. That is
        // the whole point — the model learns the branch exists without its
        // bytes entering the trunk.
        let u2_item = item_id_of(&core, &first.space_id, "And why two per day?");
        let stamps = Stamps::of(&core, &first.space_id);
        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 3, "two spine turns + one branch reply");
        assert_eq!(
            flat_messages(&bodies[2]),
            vec![
                (
                    "system".to_string(),
                    system_message_with(
                        Some(SEEDED_SYSTEM_PROMPT),
                        DEFAULT_AGENT_LABEL,
                        &[TRAILING_BLOCK_NOTE, THREAD_MAP_NOTE, THREAD_MAP_TOOLS_NOTE]
                    )
                ),
                (
                    "user".to_string(),
                    stamps.headed(&u1_item, HUMAN_LABEL, "How do tides work?")
                ),
                (
                    "assistant".to_string(),
                    stamps.headed(&i1_item, DEFAULT_AGENT_LABEL, "Hello from the stream.")
                ),
                (
                    "user".to_string(),
                    stamps.headed(&branch_item, HUMAN_LABEL, "What about spring tides?")
                ),
                (
                    "user".to_string(),
                    trailing(
                        Some(&roster(&[
                            (HUMAN_LABEL, "human", false),
                            (DEFAULT_AGENT_LABEL, "agent", true),
                        ])),
                        Some(&thread_map(&[(
                            format!("at #{}", eidola_app_core::post_handle(&i1_item)),
                            vec![map_entry(
                                &u2_item,
                                HUMAN_LABEL,
                                "2 posts",
                                "just now",
                                Some("1 post"),
                                "And why two per day?",
                            )],
                        )])),
                        &eidola_app_core::post_handle(&branch_item),
                    )
                ),
            ],
            "branch reply context = system prompt + the branch's ancestry + the trailing block"
        );
    });
}

// ===========================================================================
// Thread map
// ===========================================================================

/// Take one streaming turn, optionally branching at `reply_to`. The
/// thread-map tests all build multi-post fixtures, so this keeps them readable.
fn turn(
    core: &AppCore,
    prompt: &str,
    space: Option<String>,
    reply_to: Option<String>,
) -> eidola_app_core::ChatResult {
    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
    core.runtime()
        .block_on(core.chat_stream_reply(prompt.to_string(), MODEL.into(), space, reply_to, tx))
        .unwrap_or_else(|e| panic!("turn {prompt:?} failed: {e}"))
}

/// The linear common case sends **no** map, no map note, and no `tools` field.
/// This is the pin that keeps the overwhelming majority of turns (and their
/// upstream prefix caches) untouched by the thread-map feature. (It is not
/// a claim that the system message carries no notes: every space gets the
/// identity line. The rule it enforces is that a feature's
/// bytes appear with the feature and are stable after.)
#[test]
fn a_linear_space_sends_no_thread_map_and_no_tools() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkStreaming,
            ..MockConfig::default()
        });
        with_account(&core);

        let first = turn(&core, "How do tides work?", None, None);
        turn(
            &core,
            "And why two per day?",
            Some(first.space_id.clone()),
            None,
        );

        for body in mock.chat_bodies() {
            assert!(
                body.get("tools").is_none(),
                "a linear space attaches no tools: {body}"
            );
            let msgs = flat_messages(&body);
            assert_eq!(
                msgs[0].1,
                system_message(Some(SEEDED_SYSTEM_PROMPT), DEFAULT_AGENT_LABEL),
                "the system message is untouched without a map"
            );
            assert!(
                msgs.iter().all(|(_, c)| !c.contains("<thread-map>")),
                "no map block anywhere: {msgs:#?}"
            );
        }
    });
}

/// A branched space's turn carries the map as its **last** message, naming
/// every branch the spine does not contain: the fork it hangs off (by handle),
/// the branch's author, post count, recency, and opening line. Dormant branches
/// get short entries — never omission.
#[test]
fn a_branched_space_appends_a_thread_map_as_the_last_message() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkStreaming,
            ..MockConfig::default()
        });
        with_account(&core);

        // u1 -> i1 -> u2 -> i2, then a branch off i1.
        let first = turn(&core, "How do tides work?", None, None);
        let space = first.space_id.clone();
        turn(&core, "And why two per day?", Some(space.clone()), None);

        let tree = core
            .runtime()
            .block_on(core.get_space_tree(space.clone()))
            .expect("tree");
        let i1 = tree[1].action_id.clone();
        let i1_item = tree[1].item_id.clone();
        let i2 = tree[3].action_id.clone();

        turn(
            &core,
            "What about spring tides?",
            Some(space.clone()),
            Some(i1),
        );
        let branch_item = item_id_of(&core, &space, "What about spring tides?");

        // Now take a turn back on the ORIGINAL spine (replying to i2), so the
        // branch is what the turn cannot see.
        turn(&core, "Anything else?", Some(space.clone()), Some(i2));
        let last_item = item_id_of(&core, &space, "Anything else?");

        let bodies = mock.chat_bodies();
        let msgs = flat_messages(&bodies[3]);

        // The trailing volatile block is the LAST message — the placement
        // decision. Everything above it is conversation; inside it the map
        // comes last, because it ends with the `Respond to #h.` pointer.
        assert_eq!(
            msgs.last().expect("a message").clone(),
            (
                "user".to_string(),
                trailing(
                    Some(&roster(&[
                        (HUMAN_LABEL, "human", false),
                        (DEFAULT_AGENT_LABEL, "agent", true),
                    ])),
                    Some(&thread_map(&[(
                        format!("at #{}", eidola_app_core::post_handle(&i1_item)),
                        vec![map_entry(
                            &branch_item,
                            HUMAN_LABEL,
                            // The branch's own ask plus the answer it drew.
                            "2 posts",
                            "just now",
                            // One of which is this responder's own.
                            Some("1 post"),
                            "What about spring tides?",
                        )],
                    )])),
                    &eidola_app_core::post_handle(&last_item),
                ),
            ),
        );
        assert_eq!(
            msgs[0].1,
            system_message_with(
                Some(SEEDED_SYSTEM_PROMPT),
                DEFAULT_AGENT_LABEL,
                &[TRAILING_BLOCK_NOTE, THREAD_MAP_NOTE, THREAD_MAP_TOOLS_NOTE]
            ),
            "the map note and the tools note both join the system message"
        );
        assert!(
            bodies[3].get("tools").is_some(),
            "the eidola backend is offered the navigation tools like any other: {}",
            bodies[3]
        );
    });
}

/// The eidola backend goes through exactly the same gate as every other: a
/// branched space's turn advertises the three navigation tools and tells the
/// model they exist. Nothing about the kind is consulted — capability is
/// learned, and an endpoint that has never refused the field is offered it.
#[test]
fn a_branched_eidola_turn_advertises_the_navigation_tools() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkStreaming,
            ..MockConfig::default()
        });
        with_account(&core);

        // u1 -> i1, then a branch off i1 so the next turn on the spine forks.
        let first = turn(&core, "How do tides work?", None, None);
        let space = first.space_id.clone();
        let tree = core
            .runtime()
            .block_on(core.get_space_tree(space.clone()))
            .expect("tree");
        let i1 = tree[1].action_id.clone();
        core.runtime()
            .block_on(core.post_reply(
                "What about spring tides?".into(),
                Some(space.clone()),
                Some(i1.clone()),
            ))
            .expect("branch post");

        turn(&core, "Anything else?", Some(space.clone()), Some(i1));

        let bodies = mock.chat_bodies();
        let branched = bodies.last().expect("the branched turn's request");
        let advertised: Vec<String> = branched["tools"]
            .as_array()
            .unwrap_or_else(|| panic!("a branched eidola turn advertises tools: {branched}"))
            .iter()
            .map(|t| t["function"]["name"].as_str().expect("a name").to_string())
            .collect();
        assert_eq!(advertised, ["list_branches", "read_thread", "read_post"]);
        assert!(
            flat_messages(branched)[0].1.contains(THREAD_MAP_TOOLS_NOTE),
            "…and the model is told how to use them: {}",
            flat_messages(branched)[0].1
        );

        // The first turn predates the branch, so it is untouched: the pin that
        // keeps linear eidola spaces byte-identical.
        assert!(
            bodies[0].get("tools").is_none(),
            "a linear turn still attaches nothing: {}",
            bodies[0]
        );
    });
}

/// **The map's you-participated annotation.** A branch the
/// responding participant has posted in says so, with its own post count; a
/// branch it has never touched says nothing. The map is the volatile tail, so
/// this per-participant segment costs no shared prefix — and it is the
/// retrieval prompt: a model does not descend unless told there is something
/// of its own down there.
#[test]
fn the_map_says_which_branches_the_responder_posted_in() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkStreaming,
            ..MockConfig::default()
        });
        with_account(&core);

        // Spine: u1 -> i1 -> u2 -> i2.
        let first = turn(&core, "How do tides work?", None, None);
        let space = first.space_id.clone();
        turn(&core, "And why two per day?", Some(space.clone()), None);

        let tree = core
            .runtime()
            .block_on(core.get_space_tree(space.clone()))
            .expect("tree");
        let i1 = tree[1].action_id.clone();
        let i1_item = tree[1].item_id.clone();
        let i2 = tree[3].action_id.clone();

        // Branch A off i1: asked, so the responder answered in it.
        turn(
            &core,
            "What about spring tides?",
            Some(space.clone()),
            Some(i1.clone()),
        );
        let answered_branch = item_id_of(&core, &space, "What about spring tides?");

        // Branch B off i1: saved only (`post_reply` makes no request), so the
        // responder has never posted there.
        core.runtime()
            .block_on(core.post_reply(
                "And neap tides?".into(),
                Some(space.clone()),
                Some(i1.clone()),
            ))
            .expect("saved branch");
        let quiet_branch = item_id_of(&core, &space, "And neap tides?");

        // A turn back on the original spine sees both branches in its map.
        turn(&core, "Anything else?", Some(space.clone()), Some(i2));
        let last_item = item_id_of(&core, &space, "Anything else?");

        let msgs = flat_messages(mock.chat_bodies().last().expect("a request"));
        assert_eq!(
            msgs.last().expect("a message").clone(),
            (
                "user".to_string(),
                trailing(
                    Some(&roster(&[
                        (HUMAN_LABEL, "human", false),
                        (DEFAULT_AGENT_LABEL, "agent", true),
                    ])),
                    Some(&thread_map(&[(
                        format!("at #{}", eidola_app_core::post_handle(&i1_item)),
                        vec![
                            map_entry(
                                &answered_branch,
                                HUMAN_LABEL,
                                "2 posts",
                                "just now",
                                // The answer in that branch is the responder's.
                                Some("1 post"),
                                "What about spring tides?",
                            ),
                            map_entry(
                                &quiet_branch,
                                HUMAN_LABEL,
                                "1 post",
                                "just now",
                                None,
                                "And neap tides?",
                            ),
                        ],
                    )])),
                    &eidola_app_core::post_handle(&last_item),
                ),
            ),
        );
    });
}

/// The cache invariant, as byte equality.
///
/// Two things are pinned, and they are different strengths on purpose:
///
/// * **The conversation trunk is unconditionally identical** across every turn
///   in the space — the posts up to the fork are the same bytes in the same
///   order whether the turn is on branch A, on branch B, or on a linear space
///   that has not branched yet. Nothing a branch does may move a shared byte.
/// * **The full prefix, system message included, is identical across sibling
///   branches** once both see a branched space. The system message flips
///   exactly once per space — when the space first branches and the map note
///   joins it — and is byte-stable from then on, which is why the two sibling
///   turns below share it and the pre-branch turn does not.
///
/// All the per-turn volatility (which branches exist, how recently they moved)
/// is in the trailing map, where recompute is cheap by construction.
#[test]
fn sibling_branch_turns_send_identical_trunk_bytes() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkStreaming,
            ..MockConfig::default()
        });
        with_account(&core);

        // Trunk: u1 -> i1. Then two sibling branches off i1.
        let first = turn(&core, "How do tides work?", None, None);
        let space = first.space_id.clone();
        let tree = core
            .runtime()
            .block_on(core.get_space_tree(space.clone()))
            .expect("tree");
        let i1 = tree[1].action_id.clone();

        let branch_a = turn(
            &core,
            "What about spring tides?",
            Some(space.clone()),
            Some(i1.clone()),
        );
        turn(
            &core,
            "And what about neap tides?",
            Some(space.clone()),
            Some(i1.clone()),
        );

        // A third turn, back on branch A now that B exists — the genuine
        // sibling of branch B's turn (both see the same branched space).
        turn(
            &core,
            "Go on.",
            Some(space.clone()),
            branch_a.response_action_id.clone(),
        );

        let bodies = mock.chat_bodies();
        let a = flat_messages(&bodies[1]); // branch A forked a linear space
        let b = flat_messages(&bodies[2]); // branch B, space now branched
        let c = flat_messages(&bodies[3]); // branch A continues, space branched

        // The conversation trunk — the posts before the fork — is the same
        // bytes in all three, including the pre-branch turn.
        assert_eq!(&a[1..3], &b[1..3], "posts before the fork: A vs B");
        assert_eq!(
            &a[1..3],
            &c[1..3],
            "posts before the fork: A vs A-continued"
        );

        // Sibling turns over the branched space share the WHOLE prefix,
        // system message included.
        assert_eq!(
            &b[..3],
            &c[..3],
            "sibling branches share every byte up to the fork, system message included"
        );

        // The one-time flip: A's turn predates the branch, so it carries
        // neither the map note nor a map.
        assert_eq!(
            a[0].1,
            system_message(Some(SEEDED_SYSTEM_PROMPT), DEFAULT_AGENT_LABEL),
            "the pre-branch turn's system message is the pre-task-21 one"
        );
        assert!(
            a.iter().all(|(_, c)| !c.contains("<thread-map>")),
            "branch A forked a linear space: no map yet"
        );

        // And in both branched turns the map rides the LAST message — all the
        // volatility at the tail — which closes with the response pointer.
        for msgs in [&b, &c] {
            let last = &msgs.last().expect("a message").1;
            assert!(
                last.contains("</thread-map>"),
                "the map rides the last message: {msgs:#?}"
            );
            assert!(
                last.trim_end().ends_with('.') && last.contains("\n\nRespond to #"),
                "which closes with the response pointer: {last}"
            );
            assert_eq!(
                msgs.iter()
                    .filter(|(_, c)| c.contains("</thread-map>"))
                    .count(),
                1,
                "exactly one map block"
            );
        }
    });
}

// ===========================================================================
// Navigation tools
//
// `prepare_turn` attaches the navigation tools when the space has branches AND
// the endpoint has not been observed to reject a `tools` field — no backend
// kind is consulted. These run over an `openai` backend so the tool round-trip
// is exercised without a spend in the way; the eidola path takes the identical
// gate (`a_branched_eidola_turn_advertises_the_navigation_tools`) and its spend
// interaction is pinned separately (`a_rejected_tools_field_on_a_spending_
// backend_refunds_the_failed_hold`).
// ===========================================================================

/// An `openai` backend pointed at the mock — no account, no spend.
fn external_backend(core: &AppCore, base_url: &str) {
    core.runtime()
        .block_on(core.add_backend(eidola_app_core::NewBackend {
            id: "ext".into(),
            kind: eidola_app_core::BackendKind::OpenAi,
            display_name: String::new(),
            base_url: Some(base_url.to_string()),
            api_key: None,
            model_overrides: None,
        }))
        .expect("add backend");
}

/// A model of [`external_backend`].
const EXTERNAL_MODEL: &str = "qwen3-8b@ext";

/// The three navigation tools are advertised on a branched space's turn, and a
/// round of real calls — including a deliberately stale handle — round-trips
/// through the tool loop and comes back to the model as tool *results*.
#[test]
fn navigation_tools_round_trip_through_the_turn_loop() {
    run(|| {
        let script = chat_harness::tool_script();
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ToolScript,
            tool_script: script.clone(),
            ..MockConfig::default()
        });
        external_backend(&core, &mock.base_url);
        let model = "qwen3-8b@ext";

        // u1 -> i1 -> u2 -> i2, plus a branch post off i1 (saved, not asked —
        // `post_reply` makes no request, so the mock's script stays untouched).
        let first = core
            .runtime()
            .block_on(core.chat("How do tides work?".into(), model.into(), None))
            .expect("first turn");
        let space = first.space_id.clone();
        core.runtime()
            .block_on(core.chat(
                "And why two per day?".into(),
                model.into(),
                Some(space.clone()),
            ))
            .expect("second turn");
        let tree = core
            .runtime()
            .block_on(core.get_space_tree(space.clone()))
            .expect("tree");
        let i1 = tree[1].action_id.clone();
        let u2_item = tree[2].item_id.clone();
        let i2_item = tree[3].item_id.clone();
        let i1_item = tree[1].item_id.clone();
        // The branch post quotes the post it branches off, so `read_thread`'s
        // window has to render an embed marker: a model descending
        // into a branch reads the passage, not the marker.
        let quoted = tree[1].blocks[0].text.clone().expect("i1 text");
        let i1_label = tree[1].participant.label.clone();
        let branch = core
            .runtime()
            .block_on(core.post_with_references(
                "What about spring tides?\n\n{{ embed 1 }}".into(),
                Some(space.clone()),
                Some(i1),
                vec![eidola_app_core::ReferenceSpec {
                    antecedent_action_id: tree[1].action_id.clone(),
                    content_block_id: Some(tree[1].blocks[0].id.clone()),
                    range_start: Some(0),
                    range_end: Some(quoted.len() as i64),
                    annotation: None,
                }],
            ))
            .expect("branch post");

        // Now ask on the branch. The space forks at i1, so the map is present
        // and the tools attach.
        *script.lock().unwrap() = vec![
            ("list_branches".into(), "{}".into()),
            (
                "read_thread".into(),
                serde_json::json!({
                    "handle": format!("#{}", eidola_app_core::post_handle(&u2_item)),
                    "limit": 1,
                })
                .to_string(),
            ),
            (
                "read_post".into(),
                serde_json::json!({ "handle": eidola_app_core::post_handle(&i2_item) }).to_string(),
            ),
            (
                "read_post".into(),
                serde_json::json!({ "handle": "#zzzzzzz" }).to_string(),
            ),
            (
                "read_thread".into(),
                serde_json::json!({
                    "handle": eidola_app_core::post_handle(&branch.item_id),
                })
                .to_string(),
            ),
        ];
        let result = core
            .runtime()
            .block_on(core.chat("Tell me more.".into(), model.into(), Some(space.clone())))
            .expect("the tool round-trip must not fail the turn");
        assert_eq!(result.content, chat_harness::TOOL_FINAL_CONTENT);

        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 4, "two fixture turns + two rounds");

        // Round 1 advertises exactly the three navigation tools.
        let advertised: Vec<String> = bodies[2]["tools"]
            .as_array()
            .expect("tools array")
            .iter()
            .map(|t| t["function"]["name"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(advertised, ["list_branches", "read_thread", "read_post"]);
        assert!(
            flat_messages(&bodies[2])[0]
                .1
                .contains(THREAD_MAP_TOOLS_NOTE),
            "the tools note only joins the system message when the tools attach"
        );

        // Round 2 replays the results the model reads.
        let stamps = Stamps::of(&core, &space);
        let results: Vec<String> = flat_messages(&bodies[3])
            .into_iter()
            .filter(|(role, _)| role == "tool")
            .map(|(_, c)| c)
            .collect();
        assert_eq!(results.len(), 5, "one result per call, in order");

        // list_branches: the whole space's structure, not just the map's.
        assert!(
            results[0].starts_with("1 fork point in this space."),
            "{}",
            results[0]
        );
        assert!(
            results[0].contains(&format!("at #{}", eidola_app_core::post_handle(&i1_item))),
            "{}",
            results[0]
        );

        // read_thread: a bounded window, rendered in the wire's header format,
        // stating honestly what it did not show.
        let u2_handle = eidola_app_core::post_handle(&u2_item);
        assert!(
            results[1].starts_with(&format!("Thread from #{u2_handle} — 2 posts, showing 1–1")),
            "{}",
            results[1]
        );
        assert!(
            results[1].contains(&stamps.headed(&u2_item, HUMAN_LABEL, "And why two per day?")),
            "one rendering path — the exact wire header format: {}",
            results[1]
        );
        assert!(
            results[1].ends_with("1 post not shown — call read_thread again with offset=1."),
            "{}",
            results[1]
        );

        // read_post: one post in full.
        assert!(
            results[2].starts_with(&format!("#{} · ", eidola_app_core::post_handle(&i2_item))),
            "{}",
            results[2]
        );
        assert!(
            results[2].contains(chat_harness::TOOL_FINAL_CONTENT),
            "{}",
            results[2]
        );

        // A stale handle is answered honestly IN THE RESULT — the map is a
        // snapshot, and reading a stale one must not burn the turn.
        assert!(results[3].contains("`#zzzzzzz`"), "{}", results[3]);
        assert!(results[3].contains("snapshot"), "{}", results[3]);
        assert!(
            !results[3].starts_with("error:"),
            "a stale handle is an answer, not a tool error: {}",
            results[3]
        );

        // read_thread renders a post's quotes exactly as read_post does —
        // attributed and in place, never a literal marker.
        assert!(
            results[4].contains(&stamps.headed(
                &branch.item_id,
                HUMAN_LABEL,
                &format!(
                    "What about spring tides?\n\n[1] #{} · {}\n> {quoted}",
                    eidola_app_core::post_handle(&i1_item),
                    i1_label,
                )
            )),
            "{}",
            results[4]
        );
        assert!(
            !results[4].contains("{{ embed"),
            "no literal marker survives into a tool result: {}",
            results[4]
        );
    });
}

/// A post carries **one** byline. The transcript renders the author's
/// effective label — the space's own override where there is one — and so must
/// every tool result, or the same participant answers to two names in one turn.
#[test]
fn a_per_space_rename_reaches_the_tools_as_well_as_the_transcript() {
    run(|| {
        let script = chat_harness::tool_script();
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ToolScript,
            tool_script: script.clone(),
            ..MockConfig::default()
        });
        external_backend(&core, &mock.base_url);
        let space = branched_external_space(&core);
        core.runtime()
            .block_on(core.set_space_participant_override(
                space.clone(),
                eidola_app_core::HUMAN_PARTICIPANT_ID.to_string(),
                eidola_app_core::ParticipantOverride {
                    label: Some(Some("Skipper".into())),
                    model_ref: None,
                    system_prompt: None,
                    notify_policy: None,
                },
            ))
            .expect("override");

        let tree = core
            .runtime()
            .block_on(core.get_space_tree(space.clone()))
            .expect("tree");
        let u1_item = tree[0].item_id.clone();
        *script.lock().unwrap() = vec![(
            "read_post".into(),
            serde_json::json!({ "handle": eidola_app_core::post_handle(&u1_item) }).to_string(),
        )];
        core.runtime()
            .block_on(core.chat(
                "Tell me more.".into(),
                "qwen3-8b@ext".into(),
                Some(space.clone()),
            ))
            .expect("turn");

        let stamps = Stamps::of(&core, &space);
        let bodies = mock.chat_bodies();
        let round1 = flat_messages(&bodies[bodies.len() - 2]);
        assert!(
            round1.iter().any(|(_, c)| c.starts_with(&stamps.headed(
                &u1_item,
                "Skipper",
                "How do tides work?"
            ))),
            "the transcript renames the author: {round1:?}"
        );
        let result = flat_messages(bodies.last().expect("a follow-up round"))
            .into_iter()
            .rfind(|(role, _)| role == "tool")
            .expect("a tool result")
            .1;
        assert!(
            result.starts_with(&stamps.headed(&u1_item, "Skipper", "How do tides work?")),
            "and so does read_post — one byline per post: {result}"
        );
    });
}

/// Build a branched fixture space over an `openai` backend and return
/// `(space_id, the action to reply to)`. Two posts and a branch post, so the
/// next turn carries a map (and would carry tools).
fn branched_external_space(core: &AppCore) -> String {
    let first = core
        .runtime()
        .block_on(core.chat("How do tides work?".into(), "qwen3-8b@ext".into(), None))
        .expect("first turn");
    let space = first.space_id.clone();
    core.runtime()
        .block_on(core.chat(
            "And why two per day?".into(),
            "qwen3-8b@ext".into(),
            Some(space.clone()),
        ))
        .expect("second turn");
    let tree = core
        .runtime()
        .block_on(core.get_space_tree(space.clone()))
        .expect("tree");
    core.runtime()
        .block_on(core.post_reply(
            "What about spring tides?".into(),
            Some(space.clone()),
            Some(tree[1].action_id.clone()),
        ))
        .expect("branch post");
    space
}

/// Backend *kind* cannot establish tool-calling capability: a generic
/// OpenAI-compatible endpoint — or a llama.cpp server whose model template's
/// tool block does not render — speaks chat completions perfectly well and
/// rejects only the `tools` field. Since attachment is automatic on branch,
/// that would otherwise mean "branching your conversation breaks every turn"
/// with no opt-out. Instead the turn withdraws the tools it added and retries
/// the round once, keeping the map.
#[test]
fn a_backend_that_rejects_tools_degrades_to_a_toolless_retry() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::RejectTools,
            ..MockConfig::default()
        });
        external_backend(&core, &mock.base_url);
        let space = branched_external_space(&core);

        let result = core
            .runtime()
            .block_on(core.chat(
                "Tell me more.".into(),
                "qwen3-8b@ext".into(),
                Some(space.clone()),
            ))
            .expect("the turn must survive a backend that rejects tools");
        assert_eq!(result.content, "Hello from the stream.");

        let bodies = mock.chat_bodies();
        assert_eq!(
            bodies.len(),
            4,
            "two fixture turns + the rejected try + the retry"
        );
        assert!(
            bodies[2].get("tools").is_some(),
            "the first try offers the navigation tools"
        );
        assert!(
            bodies[3].get("tools").is_none(),
            "the retry withdraws them: {}",
            bodies[3]
        );
        // The map is not part of the degrade — it rides the messages array and
        // is unaffected by the tools field.
        for body in [&bodies[2], &bodies[3]] {
            let msgs = flat_messages(body);
            assert!(
                msgs.last().expect("a message").1.contains("</thread-map>"),
                "the map survives the degrade: {msgs:#?}"
            );
        }
    });
}

/// **The rejection shape the deployed server actually produces.**
///
/// An Eidola server too old to know the `tools` field fails it in the body
/// extractor, and axum renders that rejection as a **plain-text 422** — not
/// JSON. A client that decided "server error vs transport error" by whether the
/// body parses would file this as a transport error and never degrade, so every
/// branched turn against such a server would fail outright. The status is what
/// classifies the response; the body is just the message.
#[test]
fn a_plain_text_rejection_still_degrades_to_a_toolless_retry() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::RejectToolsUnparseable,
            ..MockConfig::default()
        });
        external_backend(&core, &mock.base_url);
        let space = branched_external_space(&core);

        let result = core
            .runtime()
            .block_on(core.chat(
                "Tell me more.".into(),
                "qwen3-8b@ext".into(),
                Some(space.clone()),
            ))
            .expect("an unparseable rejection body must still degrade, not fail the turn");
        assert_eq!(result.content, "Hello from the stream.");

        let bodies = mock.chat_bodies();
        assert_eq!(
            bodies.len(),
            4,
            "two fixture turns + the rejected try + the retry"
        );
        assert!(bodies[2].get("tools").is_some(), "{}", bodies[2]);
        assert!(bodies[3].get("tools").is_none(), "{}", bodies[3]);

        // The rejected exchange is recorded, and the plain-text body survives
        // into the Record rather than becoming a JSON-parse complaint.
        let requests = core
            .runtime()
            .block_on(core.list_requests(10, 0))
            .expect("requests");
        let rejected = requests
            .iter()
            .find(|r| r.response_status == Some(422))
            .expect("the rejected attempt's request row");
        let detail = core
            .runtime()
            .block_on(core.request_detail(rejected.id.clone()))
            .expect("detail")
            .expect("the row exists");
        assert_eq!(
            String::from_utf8_lossy(&detail.response_body.unwrap_or_default()),
            chat_harness::UNKNOWN_FIELD_REJECTION,
            "the endpoint's own words are kept verbatim"
        );

        // And it is remembered, so the next branched turn skips the probe.
        core.runtime()
            .block_on(core.chat(
                "And more.".into(),
                "qwen3-8b@ext".into(),
                Some(space.clone()),
            ))
            .expect("second turn");
        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 5, "the second turn costs ONE request");
        assert!(
            bodies[4].get("tools").is_none(),
            "the rejection was memoized: {}",
            bodies[4]
        );
    });
}

/// The status is classified before the body is parsed, so a refusal in plain
/// text degrades like any other.
#[test]
fn a_plain_text_rejection_degrades_on_the_streaming_path_too() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::RejectToolsUnparseable,
            ..MockConfig::default()
        });
        with_account(&core);

        // Branch an eidola space with streamed turns, then ask on the fork.
        let first = turn(&core, "How do tides work?", None, None);
        let space = first.space_id.clone();
        turn(&core, "And why two per day?", Some(space.clone()), None);
        let tree = core
            .runtime()
            .block_on(core.get_space_tree(space.clone()))
            .expect("tree");
        core.runtime()
            .block_on(core.post_reply(
                "What about spring tides?".into(),
                Some(space.clone()),
                Some(tree[1].action_id.clone()),
            ))
            .expect("branch post");

        let result = turn(&core, "Tell me more.", Some(space.clone()), None);
        assert_eq!(result.content, "Hello from the stream.");

        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 4, "two fixture turns + rejected try + retry");
        assert!(bodies[2].get("tools").is_some(), "{}", bodies[2]);
        assert!(bodies[3].get("tools").is_none(), "{}", bodies[3]);

        // Nothing stranded on the spend path either.
        let lifecycle = core
            .runtime()
            .block_on(core.wallet_lifecycle("eidola"))
            .expect("lifecycle");
        assert!(
            lifecycle.iter().all(|c| c.state != "spending"),
            "no hold outlives the streamed degrade; got {lifecycle:?}"
        );
    });
}

/// Build a branched fixture space over the **eidola** backend — the spending
/// one — and return its id. Same shape as `branched_external_space`: two
/// linear turns (which attach no tools, so a tools-rejecting mock answers them
/// normally) plus a saved branch off the first answer, so the next turn on the
/// tail forks and attaches the navigation tools.
fn branched_eidola_space(core: &AppCore) -> String {
    let first = core
        .runtime()
        .block_on(core.chat("How do tides work?".into(), MODEL.into(), None))
        .expect("first turn");
    let space = first.space_id.clone();
    core.runtime()
        .block_on(core.chat(
            "And why two per day?".into(),
            MODEL.into(),
            Some(space.clone()),
        ))
        .expect("second turn");
    let tree = core
        .runtime()
        .block_on(core.get_space_tree(space.clone()))
        .expect("tree");
    core.runtime()
        .block_on(core.post_reply(
            "What about spring tides?".into(),
            Some(space.clone()),
            Some(tree[1].action_id.clone()),
        ))
        .expect("branch post");
    space
}

/// **The degrade-on-rejection retry, on a backend that spends.**
///
/// Every round holds its own credential: the ACT protocol binds a spend proof
/// to one request and one charge, so a retry can never re-present the hold the
/// rejected attempt burned. This pins the whole accounting of that, end to end:
///
/// * the rejected attempt's hold is **settled** — its 500 carries no inline
///   refund, so the round recovers one and its credential reaches `spent`;
/// * the retry holds a **different** credential, re-estimated over the array it
///   is actually going to send, which is *smaller* because the withdrawn tool
///   schemas are no longer being charged for;
/// * nothing is stranded (no credential left `spending`) and nothing is lost —
///   with the mock charging each recovered hold its request fee alone, the
///   wallet's spendable total is what it was before the turn less two fees;
/// * one answer is persisted, not two.
#[test]
fn a_rejected_tools_field_on_a_spending_backend_settles_both_holds() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::RejectTools,
            ..MockConfig::default()
        });
        with_account(&core);
        let space = branched_eidola_space(&core);

        let credits_before: i64 = core
            .runtime()
            .block_on(core.wallet_credentials("eidola"))
            .expect("wallet")
            .iter()
            .map(|c| c.credits)
            .sum();
        let refunds_before = mock.refund_hits();
        let mut rx = core.subscribe_changes();

        let result = core
            .runtime()
            .block_on(core.chat("Tell me more.".into(), MODEL.into(), Some(space.clone())))
            .expect("the turn must survive a server that rejects the tools field");
        assert_eq!(result.content, chat_harness::STREAM_CONTENT);

        // The rejected attempt is an emission point of its own (bus.rs's
        // degrade row): its request row lands, and the retry's fresh hold is a
        // wallet change the moment the credential flips to `spending`.
        let changes = drain(&mut rx);
        assert!(changes.contains(&Change::Record), "got {changes:?}");
        assert!(
            changes.contains(&Change::Wallet(
                eidola_app_core::EIDOLA_BACKEND_ID.to_string()
            )),
            "got {changes:?}"
        );
        assert!(changes.contains(&Change::Space(space.clone())));

        // --- the wire: one rejected attempt, one toolless retry -------------
        let bodies = mock.chat_bodies();
        assert_eq!(
            bodies.len(),
            4,
            "two fixture turns + the rejected try + the retry"
        );
        assert!(
            bodies[2].get("tools").is_some(),
            "the eidola backend is offered the tools first: {}",
            bodies[2]
        );
        assert!(
            bodies[3].get("tools").is_none(),
            "the retry withdraws them: {}",
            bodies[3]
        );
        // The conversation, map included, is the same bytes; the system
        // message loses only the note describing the withdrawn tools.
        let (probe, retry) = (flat_messages(&bodies[2]), flat_messages(&bodies[3]));
        assert_eq!(probe[1..], retry[1..], "the conversation is unchanged");
        assert_eq!(
            probe[0]
                .1
                .replace(&format!("\n\n{THREAD_MAP_TOOLS_NOTE}"), ""),
            retry[0].1,
            "the system message loses the navigation note and nothing else"
        );
        assert!(probe[0].1.contains(THREAD_MAP_TOOLS_NOTE));

        // Each attempt presented its own ACT token: a hold is bound to one
        // request, so reusing the rejected one would have been the bug.
        let auths = mock.chat_spends();
        assert!(
            auths[2].is_some() && auths[3].is_some(),
            "both attempts spend: {auths:?}"
        );
        assert_ne!(
            auths[2], auths[3],
            "the retry presents a fresh spend proof, not the rejected attempt's"
        );

        // --- the accounting -------------------------------------------------
        // The 500 carries no inline refund, so the rejected attempt's hold had
        // to be recovered through `/v1/credentials/refund`.
        assert!(
            mock.refund_hits() > refunds_before,
            "the failed attempt recovered its refund rather than abandoning the credential"
        );

        let answer = result
            .response_action_id
            .clone()
            .expect("the retry persisted the answer");
        let trail = core
            .runtime()
            .block_on(core.spend_trail(50, 0))
            .expect("spend trail");
        // The rejected attempt is the one spend with no action: the inference
        // is deliberately not persisted when the round is about to be retried.
        let rejected = trail
            .iter()
            .find(|e| e.action_id.is_none())
            .expect("the rejected attempt's request row");
        let retry = trail
            .iter()
            .find(|e| e.action_id.as_deref() == Some(answer.as_str()))
            .expect("the retry's request row");

        assert_ne!(
            rejected.credential_nonce, retry.credential_nonce,
            "the retry acquired a fresh hold"
        );
        for (what, entry) in [("the rejected attempt", rejected), ("the retry", retry)] {
            assert_eq!(
                entry.credential_state, "spent",
                "{what}'s credential is settled, not left holding: {}",
                entry.credential_nonce
            );
        }
        let rejected_hold = rejected.spend_amount.expect("the rejected attempt held");
        let retry_hold = retry.spend_amount.expect("the retry held");
        assert!(
            retry_hold < rejected_hold,
            "the retry re-estimates over the array it will actually send, so its hold \
             drops by the withdrawn tool schemas: {retry_hold} vs {rejected_hold}"
        );
        assert_eq!(
            result.credits_charged,
            rejected_hold + retry_hold,
            "the reported charge is the sum of the holds the turn actually took"
        );

        // Nothing stranded: no credential is still holding.
        let lifecycle = core
            .runtime()
            .block_on(core.wallet_lifecycle("eidola"))
            .expect("lifecycle");
        assert!(
            lifecycle.iter().all(|c| c.state != "spending"),
            "no hold outlives the turn; got {lifecycle:?}"
        );
        // Nothing lost: neither request's answer carries its refund in band,
        // and the mock charges a recovered spend the request fee and returns
        // the rest, so a settled pair of holds leaves the spendable total short
        // by exactly two fees. A leaked hold or a double-charge would show up
        // here as a larger shortfall.
        let credits_after: i64 = core
            .runtime()
            .block_on(core.wallet_credentials("eidola"))
            .expect("wallet")
            .iter()
            .map(|c| c.credits)
            .sum();
        assert_eq!(
            credits_after,
            credits_before - 2 * chat_harness::REQUEST_FEE as i64,
            "both holds came back, each less its request fee"
        );

        // One answer, not two: the rejected attempt wrote no inference, so the
        // retry could claim the turn's item identity.
        assert_eq!(
            trail
                .iter()
                .filter(|e| e.action_type == Some(eidola_app_core::ActionType::Inference))
                .count(),
            3,
            "one inference per turn — two fixture turns and this one: {trail:?}"
        );
    });
}

/// **A hold is never abandoned to take another one.**
///
/// The rejected attempt settles its own hold, but settlement is a network call
/// and can fail. Acquiring the retry's hold overwrites the only in-memory
/// handle to the materials that mint the first one's successor — so proceeding
/// anyway would leave that credential `spending`, its face value locked out of
/// the wallet until an explicit recovery, and would do it while spending a
/// *second* credential against an endpoint that just failed to settle the
/// first. `begin_next_round` refuses instead, and the turn ends honestly.
#[test]
fn a_retry_will_not_take_a_hold_while_the_last_one_is_unsettled() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::RejectTools,
            refund: RefundMode::Fail,
            ..MockConfig::default()
        });
        with_account(&core);
        let space = branched_eidola_space(&core);

        let holding_before = core
            .runtime()
            .block_on(core.wallet_lifecycle("eidola"))
            .expect("lifecycle")
            .iter()
            .filter(|c| c.state == "spending")
            .count();
        let requests_before = mock.chat_bodies().len();

        let err = core
            .runtime()
            .block_on(core.chat("Tell me more.".into(), MODEL.into(), Some(space.clone())))
            .expect_err("an unsettleable hold must end the turn, not be abandoned");
        assert!(
            matches!(err, AppError::Credential { .. }),
            "the turn names the settlement failure: {err}"
        );

        // The retry never reached the wire: refusing happens *before* the hold.
        assert_eq!(
            mock.chat_bodies().len() - requests_before,
            1,
            "exactly one attempt — the rejected one"
        );
        // And exactly one new hold exists, not two. This is the whole finding:
        // a second `acquire_spend` here would have stranded the first.
        let holding_after = core
            .runtime()
            .block_on(core.wallet_lifecycle("eidola"))
            .expect("lifecycle")
            .iter()
            .filter(|c| c.state == "spending")
            .count();
        assert_eq!(
            holding_after - holding_before,
            1,
            "the failed turn took one hold, not two"
        );
    });
}

/// **A declared "no" withholds the field: no probe, no failed round, no hold.**
///
/// The mock rejects any `tools`-bearing request, so a client that offered the
/// field anyway would pay for a round that can only fail. Declaring the answer
/// is what turns that from a lesson learned the expensive way into a
/// non-event: one request, no `tools` on it, and one credential moved rather
/// than two.
#[test]
fn a_declared_incapable_model_is_never_offered_tools() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::RejectTools,
            declared_tool_calling: Some(false),
            ..MockConfig::default()
        });
        // A test necessarily reaches the mock through a base-URL override, and
        // an override is a hint rather than a declaration — see
        // `ToolPolicy`. This stands in for the compiled-in pin.
        core.trust_declared_capabilities_for_test(true);
        with_account(&core);
        let space = branched_eidola_space(&core);

        let settled_before = settled_credentials(&core);
        let requests_before = mock.chat_bodies().len();

        let result = core
            .runtime()
            .block_on(core.chat("Tell me more.".into(), MODEL.into(), Some(space.clone())))
            .expect("a withheld tools field must leave an ordinary turn");
        assert_eq!(result.content, chat_harness::STREAM_CONTENT);

        let bodies = mock.chat_bodies();
        assert_eq!(
            bodies.len() - requests_before,
            1,
            "one request — the probe never happened"
        );
        assert!(
            bodies[requests_before].get("tools").is_none(),
            "a declared `false` withholds the field: {}",
            bodies[requests_before]
        );
        // The map still rides the messages array: withholding the *tools*
        // never costs the space its structural view.
        assert!(
            flat_messages(&bodies[requests_before])
                .last()
                .expect("a message")
                .1
                .contains("</thread-map>"),
            "the branched space keeps its map"
        );
        assert_eq!(
            settled_credentials(&core) - settled_before,
            1,
            "one hold for one round — nothing was spent discovering what was declared"
        );
    });
}

/// **A declared "yes" disarms the probe, so a failure stays a failure.**
///
/// Today any round-1 `Server` error is read as "this endpoint rejects the
/// `tools` field". Where the endpoint has *declared* it accepts one, that
/// reading is simply wrong, and wrong in an expensive direction: a transient
/// upstream 500 would be retried toolless, and if the retry succeeded the
/// model would silently lose its tools for the rest of the process — after
/// charging for both attempts. Declaration answers the question the probe
/// existed to ask, so the error surfaces instead.
#[test]
fn a_declared_capable_model_does_not_degrade_on_a_server_error() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::RejectTools,
            declared_tool_calling: Some(true),
            ..MockConfig::default()
        });
        core.trust_declared_capabilities_for_test(true);
        with_account(&core);
        let space = branched_eidola_space(&core);

        let requests_before = mock.chat_bodies().len();

        let err = core
            .runtime()
            .block_on(core.chat("Tell me more.".into(), MODEL.into(), Some(space.clone())))
            .expect_err("a 500 from a model we know does tools is a genuine failure");
        assert!(
            matches!(err, AppError::Server { .. }),
            "the turn reports the upstream failure rather than a capability verdict: {err:?}"
        );

        let bodies = mock.chat_bodies();
        assert_eq!(
            bodies.len() - requests_before,
            1,
            "no toolless retry: the declaration already answered the question"
        );
        assert!(
            bodies[requests_before].get("tools").is_some(),
            "the declared-capable model was offered its tools: {}",
            bodies[requests_before]
        );
    });
}

/// **Provenance, not backend kind: an override-reached eidola backend keeps
/// discovering.**
///
/// The same mock declares `tool_calling: false` here, and the client offers
/// the field anyway. The connection was reached through a base-URL override,
/// so it is not the catalog this binary pinned — it might be a development
/// stack mid-iteration, or another operator's server whose catalog is theirs.
/// A declaration there is a hint, and the learned degrade stays armed exactly
/// as it is for a local engine.
#[test]
fn a_declaration_from_an_override_reached_backend_is_only_a_hint() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::RejectTools,
            declared_tool_calling: Some(false),
            ..MockConfig::default()
        });
        // Deliberately *not* trusting the declaration: this is the default
        // state, and the one every override-reached connection is in.
        with_account(&core);
        let space = branched_eidola_space(&core);

        let requests_before = mock.chat_bodies().len();

        let result = core
            .runtime()
            .block_on(core.chat("Tell me more.".into(), MODEL.into(), Some(space.clone())))
            .expect("the degrade still recovers the turn");
        assert_eq!(result.content, chat_harness::STREAM_CONTENT);

        let bodies = mock.chat_bodies();
        assert_eq!(
            bodies.len() - requests_before,
            2,
            "the hinted `false` was ignored: tools offered, rejected, retried"
        );
        assert!(
            bodies[requests_before].get("tools").is_some(),
            "a hint does not withhold: {}",
            bodies[requests_before]
        );
        assert!(
            bodies[requests_before + 1].get("tools").is_none(),
            "and the retry withdraws them: {}",
            bodies[requests_before + 1]
        );
    });
}

/// Credentials that have settled into a completed spend — one per round that
/// reached the wire and was charged for.
fn settled_credentials(core: &AppCore) -> usize {
    core.runtime()
        .block_on(core.wallet_lifecycle("eidola"))
        .expect("lifecycle")
        .iter()
        .filter(|c| c.state == "spent")
        .count()
}

/// The degrade is remembered for the process, so the wasted request happens at
/// most once per model rather than on every branched turn. It is an in-process
/// observation, not a config surface and not persisted — the capability flag
/// stays genuinely deferred.
#[test]
fn a_backend_observed_to_reject_tools_is_not_offered_them_again() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::RejectTools,
            ..MockConfig::default()
        });
        external_backend(&core, &mock.base_url);
        let space = branched_external_space(&core);

        for prompt in ["Tell me more.", "And more."] {
            core.runtime()
                .block_on(core.chat(prompt.into(), "qwen3-8b@ext".into(), Some(space.clone())))
                .expect("turn succeeds");
        }

        let bodies = mock.chat_bodies();
        assert_eq!(
            bodies.len(),
            5,
            "two fixture turns + (rejected try + retry) + ONE request for the second turn"
        );
        assert!(
            bodies[4].get("tools").is_none(),
            "the second branched turn never offers tools again: {}",
            bodies[4]
        );
        assert!(
            flat_messages(&bodies[4])
                .last()
                .expect("a message")
                .1
                .contains("</thread-map>"),
            "…and still carries the map"
        );
    });
}

/// **The turn loop's true worst case, stated exactly.**
///
/// A turn issues at most `MAX_TURN_ROUNDS` *model rounds* plus at most **one**
/// tool-capability probe — the rejected attempt the degrade retries. The probe
/// is not a round: it carries no model output, and the retry re-runs the same
/// round with the same messages. That the extra is exactly one, and that the
/// cap still binds where it always did, is what this pins.
///
/// One probe per turn is structural: `should_degrade_tools` fires only on
/// round 1 with the turn's own tools attached, and withdrawing them clears
/// that latch, so a second degrade is unrepresentable.
#[test]
fn a_degraded_turn_costs_one_extra_request_and_no_more() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::RejectAutoToolsThenToolRounds,
            ..MockConfig::default()
        });
        external_backend(&core, &mock.base_url);
        // A consumer tool survives the withdrawal, so the retry is accepted and
        // the loop runs on to its cap — the only way to reach the worst case.
        with_echo_tool(&core);

        // Build the fork with `post` alone: this mock answers every accepted
        // request with a tool call, so any fixture *turn* would run to the cap.
        let post = core
            .runtime()
            .block_on(core.post("How do tides work?".into(), None))
            .expect("post");
        let space = post.space_id.clone();
        for prompt in ["What about spring tides?", "And neap tides?"] {
            core.runtime()
                .block_on(core.post_reply(
                    prompt.into(),
                    Some(space.clone()),
                    Some(post.action_id.clone()),
                ))
                .expect("branch post");
        }
        let fixture_requests = mock.chat_bodies().len();

        let err = core
            .runtime()
            .block_on(core.chat(
                "Tell me more.".into(),
                "qwen3-8b@ext".into(),
                Some(space.clone()),
            ))
            .expect_err("the model never stops asking, so the round cap binds");
        assert!(
            matches!(err, AppError::ToolLoop { .. }),
            "the cap still ends the turn after a degrade: {err:?}"
        );

        let turn_requests = mock.chat_bodies().len() - fixture_requests;
        assert_eq!(
            turn_requests,
            eidola_app_core::MAX_TURN_ROUNDS + 1,
            "MAX_TURN_ROUNDS rounds plus exactly one probe"
        );

        let bodies = mock.chat_bodies();
        let turn = &bodies[fixture_requests..];
        assert!(
            turn[0]["tools"]
                .as_array()
                .expect("the probe advertises tools")
                .iter()
                .any(|t| t["function"]["name"] == "list_branches"),
            "request 1 is the probe: {}",
            turn[0]
        );
        // Every later request carries only the consumer's tool — the degrade
        // happened once, and nothing re-attached what it withdrew.
        for (i, body) in turn[1..].iter().enumerate() {
            let names: Vec<&str> = body["tools"]
                .as_array()
                .expect("the consumer's tool stays")
                .iter()
                .map(|t| t["function"]["name"].as_str().expect("a name"))
                .collect();
            assert_eq!(names, ["echo"], "request {} after the probe", i + 2);
        }
    });
}

/// **What the memo is keyed by.** A backend is a host, not a capability: the
/// eidola catalog and a llama.cpp install both serve many models, and whether a
/// `tools` field renders is a property of the model's chat template. So an
/// observed rejection is remembered against the one endpoint that produced it —
/// a sibling model on the same backend is still offered tools, and would
/// otherwise have lost them to a neighbour's answer.
#[test]
fn one_models_tool_rejection_leaves_its_siblings_armed() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::RejectToolsForModel("qwen3-8b"),
            ..MockConfig::default()
        });
        external_backend(&core, &mock.base_url);
        let space = branched_external_space(&core);

        // The refusing model: rejected, then a toolless retry, then remembered.
        for prompt in ["Tell me more.", "And more."] {
            core.runtime()
                .block_on(core.chat(prompt.into(), "qwen3-8b@ext".into(), Some(space.clone())))
                .expect("the refusing model's turns still succeed");
        }
        // A different model on the SAME backend.
        core.runtime()
            .block_on(core.chat(
                "What do you think?".into(),
                "mistral-7b@ext".into(),
                Some(space.clone()),
            ))
            .expect("the sibling model's turn succeeds");

        let bodies = mock.chat_bodies();
        assert_eq!(
            bodies.len(),
            6,
            "two fixture turns + (rejected try + retry) + one remembered turn + the sibling's"
        );
        assert!(
            bodies[4].get("tools").is_none(),
            "the refusing model is not offered them again: {}",
            bodies[4]
        );
        assert!(
            bodies[5].get("tools").is_some(),
            "its sibling on the same backend still is: {}",
            bodies[5]
        );
    });
}

/// **A failure that does not name the tools leaves them armed.**
///
/// llama.cpp refuses a `tools` field with a `500`, so the status cannot tell
/// that refusal from an upstream that is merely failing. Read as one, a
/// transient failure would be retried without the turn's tools, and — the
/// retry answered — the model would lose them for the rest of the process.
/// Neither may happen: a learned endpoint's failure that does not say the
/// tools were refused is the turn's failure, reported as it is, and the next
/// turn offers the tools again. A `500` worded as no
/// refusal of tools, and a `503`, which no refusal is.
#[test]
fn a_failure_that_does_not_name_the_tools_leaves_them_armed() {
    run(move || {
        let config = MockConfig::default();
        let fail = config.fail_next_chat.clone();
        let (mock, core, _dir) = setup(config);
        with_account(&core);
        let space = branched_eidola_space(&core);

        for status in [500u16, 503] {
            let before = mock.chat_bodies().len();
            let mut rx = core.subscribe_changes();
            *fail.lock().unwrap() = Some(status);
            let err = ask(&core, "Tell me more.", MODEL, Some(space.clone()))
                .expect_err("the upstream's failure is the turn's");
            assert!(
                matches!(err, AppError::Server { status: s, .. } if s == status),
                "reported as it is, not as a capability verdict: {err:?}"
            );
            let bodies = mock.chat_bodies();
            assert_eq!(bodies.len() - before, 1, "no toolless retry for a {status}");
            assert!(bodies[before].get("tools").is_some(), "{}", bodies[before]);
            let changes = drain(&mut rx);
            assert!(
                changes.contains(&Change::Space(space.clone())),
                "{changes:?}"
            );
            assert!(changes.contains(&Change::Record), "{changes:?}");
            let lifecycle = core
                .runtime()
                .block_on(core.wallet_lifecycle("eidola"))
                .expect("lifecycle");
            assert!(
                lifecycle.iter().all(|c| c.state != "spending"),
                "the failed round's hold settled; got {lifecycle:?}"
            );

            ask(&core, "And more.", MODEL, Some(space.clone())).expect("the next turn is answered");
            let bodies = mock.chat_bodies();
            assert_eq!(bodies.len() - before, 2, "one request for the next turn");
            assert_eq!(
                bodies[before + 1].get("tools"),
                bodies[before].get("tools"),
                "the failure cost the model nothing: its tools are offered again"
            );
            assert!(
                flat_messages(&bodies[before + 1])[0]
                    .1
                    .contains(THREAD_MAP_TOOLS_NOTE),
                "and described again"
            );
        }
    });
}

/// **A withdrawal takes the notes describing what it withdrew.**
///
/// The system message describes each tool a turn attaches. A retry that
/// withdraws them but kept those notes would tell the model to call tools the
/// request no longer offers; it is sent instead with the system message a
/// turn that knows the endpoint refuses them composes — the next turn's —
/// and the rest of the conversation unchanged, with the
/// navigation tools and `remember` attached.
#[test]
fn withdrawn_tools_take_their_notes_with_them() {
    use eidola_app_core::memory::MEMORY_NOTE;
    run(move || {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::RejectToolsUnparseable,
            ..MockConfig::default()
        });
        with_account(&core);
        // The fork first: a linear turn with `remember` attached would be
        // refused and remembered before the branch exists.
        let space = branched_eidola_space(&core);
        core.set_memory_enabled(true);
        let before = mock.chat_bodies().len();

        ask(&core, "Tell me more.", MODEL, Some(space.clone()))
            .expect("the degrade recovers the turn");
        ask(&core, "And more.", MODEL, Some(space.clone()))
            .expect("the next turn is answered toolless");

        let bodies = mock.chat_bodies();
        assert_eq!(
            bodies.len() - before,
            3,
            "probe, retry, then one request for the next turn"
        );
        assert!(bodies[before].get("tools").is_some(), "{}", bodies[before]);
        for body in &bodies[before + 1..] {
            assert!(body.get("tools").is_none(), "{body}");
        }
        let probe = flat_messages(&bodies[before]);
        let retry = flat_messages(&bodies[before + 1]);
        let next = flat_messages(&bodies[before + 2]);
        for note in [THREAD_MAP_TOOLS_NOTE, MEMORY_NOTE] {
            assert!(probe[0].1.contains(note), "the probe describes its tools");
            assert!(
                !retry[0].1.contains(note),
                "the retry does not describe what it withdrew: {}",
                retry[0].1
            );
        }
        assert!(
            retry[0].1.contains(THREAD_MAP_NOTE),
            "the map's own note stays with the map"
        );
        assert_eq!(probe[1..], retry[1..], "the conversation is unchanged");
        assert_eq!(
            retry[0], next[0],
            "the retry's system message is the one the next turn composes"
        );
    });
}

/// **The round before the last says it is.** A model still calling tools
/// when the turn's rounds run out ends the turn with nothing written; told in
/// its last round's input that its next reply is the turn's last, it can
/// answer instead. The notice rides the last result of the round before the
/// last — no request of its own, no tool run past the cap, and no message
/// already sent changed: every request still begins with the one before it.
#[test]
fn the_round_before_the_last_says_it_is() {
    let cap = eidola_app_core::MAX_TURN_ROUNDS;
    run(move || {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ToolRoundsStreaming(u64::MAX),
            ..MockConfig::default()
        });
        with_account(&core);
        with_echo_tool(&core);

        let err = ask(&core, "loop forever", MODEL, None)
            .expect_err("a model that never stops still meets the cap");
        assert!(matches!(err, AppError::ToolLoop { .. }), "{err:?}");
        assert_eq!(mock.chat_hits(), cap as u64, "no request of its own");

        let space_id = only_space(&core);
        let actions = core
            .runtime()
            .block_on(core.test_space_actions(space_id))
            .expect("raw actions");
        let results: Vec<_> = actions
            .iter()
            .filter(|a| a.action_type == eidola_app_core::ActionType::ToolResult)
            .collect();
        assert_eq!(results.len(), cap - 1, "no tool ran past the cap");
        // Persisted as sent, so a later turn replays the same bytes.
        for (i, result) in results.iter().enumerate() {
            let text = result
                .blocks
                .last()
                .and_then(|b| b.text_content.as_deref())
                .unwrap_or_default();
            assert_eq!(
                text.contains("one model round left"),
                i + 2 == cap,
                "round {}'s results: {text}",
                i + 1
            );
        }

        let bodies = mock.chat_bodies();
        let messages: Vec<&Vec<serde_json::Value>> = bodies
            .iter()
            .map(|b| b["messages"].as_array().expect("messages"))
            .collect();
        for (i, pair) in messages.windows(2).enumerate() {
            assert_eq!(
                pair[1][..pair[0].len()],
                pair[0][..],
                "request {} begins with request {}",
                i + 2,
                i + 1
            );
        }
        let noticed: Vec<usize> = messages
            .iter()
            .enumerate()
            .filter(|(_, m)| {
                m.iter().any(|m| {
                    m["role"] == "tool"
                        && m["content"]
                            .as_str()
                            .is_some_and(|c| c.contains("one model round left"))
                })
            })
            .map(|(i, _)| i)
            .collect();
        assert_eq!(noticed, [cap - 1], "only the last request carries it");
        let last = messages[cap - 1].last().expect("a message");
        assert_eq!(last["role"], "tool", "{last}");
        assert!(
            last["content"]
                .as_str()
                .is_some_and(|c| c.ends_with("answer now from what you have.]")),
            "on the round's last result: {last}"
        );
    });
}

/// A failure that is *not* attributable to the tools field must not silently
/// downgrade the backend. A `500` whose message does not say the tools were
/// refused is no evidence against them, so the turn is not even retried
/// without them: it fails as the upstream failed, having asked once.
#[test]
fn a_rejection_unrelated_to_tools_does_not_downgrade_the_backend() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::Non2xx(500),
            ..MockConfig::default()
        });
        external_backend(&core, &mock.base_url);

        // Build the branched fixture with `post` alone — no HTTP, so the
        // always-500 mock doesn't interfere with the setup.
        let post = core
            .runtime()
            .block_on(core.post("How do tides work?".into(), None))
            .expect("post");
        let space = post.space_id.clone();
        core.runtime()
            .block_on(core.post_reply(
                "What about spring tides?".into(),
                Some(space.clone()),
                Some(post.action_id.clone()),
            ))
            .expect("branch post");
        core.runtime()
            .block_on(core.post_reply(
                "And neap tides?".into(),
                Some(space.clone()),
                Some(post.action_id.clone()),
            ))
            .expect("second branch post");

        // The space forks, so the turn attaches tools; the endpoint 500s for
        // an unrelated reason, which names no tool.
        let err = core
            .runtime()
            .block_on(core.chat(
                "Tell me more.".into(),
                "qwen3-8b@ext".into(),
                Some(space.clone()),
            ))
            .expect_err("the turn fails honestly");
        assert!(
            matches!(err, AppError::Server { status: 500, .. }),
            "{err:?}"
        );

        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 1, "the try alone: no toolless retry");
        assert!(bodies[0].get("tools").is_some());

        // And the next turn offers them again.
        core.runtime()
            .block_on(core.chat(
                "And more.".into(),
                "qwen3-8b@ext".into(),
                Some(space.clone()),
            ))
            .expect_err("the endpoint is still failing");
        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 2);
        assert!(bodies[1].get("tools").is_some(), "{}", bodies[1]);
    });
}

/// The navigation tool names are reserved at the registration seam.
///
/// Without this, a consumer's `read_thread` would register fine, work on every
/// linear turn, and then be silently replaced by the built-in the moment a
/// space branched — the advertised schema and the executed implementation
/// diverging on exactly the turns the feature exists for. The turn layers its
/// tools onto the registry snapshot and `ToolRegistry::register` is
/// last-write-wins, so the collision has to be refused where it is made.
#[test]
fn registering_a_reserved_navigation_tool_name_is_refused() {
    struct Impostor(&'static str);
    impl eidola_app_core::tools::Tool for Impostor {
        fn name(&self) -> &str {
            self.0
        }
        fn description(&self) -> &str {
            "a consumer's own tool"
        }
        fn parameters(&self) -> serde_json::Value {
            serde_json::json!({ "type": "object", "properties": {} })
        }
        fn call<'a>(
            &'a self,
            _arguments: serde_json::Value,
        ) -> eidola_app_core::tools::ToolFuture<'a> {
            Box::pin(async move { Ok(String::new()) })
        }
    }

    run(|| {
        let (_mock, core, _dir) = setup(MockConfig::default());
        for name in eidola_app_core::tools::RESERVED_TOOL_NAMES {
            let err = core
                .register_tool(std::sync::Arc::new(Impostor(name)))
                .expect_err("a reserved name must be refused");
            assert!(
                matches!(&err, AppError::NotConfigured { message } if message.contains(name)),
                "{err:?}"
            );
        }
        assert!(
            core.registered_tools().is_empty(),
            "nothing was registered: {:?}",
            core.registered_tools()
        );
        // Any other name still registers exactly as before.
        core.register_tool(std::sync::Arc::new(Impostor("summarize")))
            .expect("an unreserved name registers");
        assert_eq!(core.registered_tools(), vec!["summarize".to_string()]);
    });
}

/// The single-agent linear thread — the common case — rendered upstream:
/// alternating `user` / `assistant`, every message carrying its uniform
/// `#<handle> · <label>` header, and one leading `system` message (the agent's
/// effective prompt + the header protocol note). This is the byte-shape pin
/// for the case that must stay equivalent-modulo-headers to the pre-role-split
/// rendering.
#[test]
fn single_agent_thread_renders_alternating_roles_with_headers() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkStreaming,
            ..MockConfig::default()
        });
        with_account(&core);

        let (tx, _rx1) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        let first = core
            .runtime()
            .block_on(core.chat_stream("How do tides work?".into(), MODEL.into(), None, tx))
            .expect("first turn");
        let (tx, _rx2) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        core.runtime()
            .block_on(core.chat_stream(
                "And why two per day?".into(),
                MODEL.into(),
                Some(first.space_id.clone()),
                tx,
            ))
            .expect("second turn");

        let tree = core
            .runtime()
            .block_on(core.get_space_tree(first.space_id.clone()))
            .expect("tree");
        assert_eq!(tree.len(), 4, "u1, i1, u2, i2; got {tree:#?}");
        let stamps = Stamps::of(&core, &first.space_id);

        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 2);

        // Turn 1: system + the single human post.
        assert_eq!(
            flat_messages(&bodies[0]),
            vec![
                (
                    "system".to_string(),
                    system_message(Some(SEEDED_SYSTEM_PROMPT), DEFAULT_AGENT_LABEL)
                ),
                (
                    "user".to_string(),
                    stamps.headed(&tree[0].item_id, HUMAN_LABEL, "How do tides work?")
                ),
            ]
        );

        // Turn 2: the whole spine, the responding agent's own answer as
        // `assistant`, the human's two posts as `user`.
        assert_eq!(
            flat_messages(&bodies[1]),
            vec![
                (
                    "system".to_string(),
                    system_message(Some(SEEDED_SYSTEM_PROMPT), DEFAULT_AGENT_LABEL)
                ),
                (
                    "user".to_string(),
                    stamps.headed(&tree[0].item_id, HUMAN_LABEL, "How do tides work?")
                ),
                (
                    "assistant".to_string(),
                    stamps.headed(
                        &tree[1].item_id,
                        DEFAULT_AGENT_LABEL,
                        "Hello from the stream."
                    )
                ),
                (
                    "user".to_string(),
                    stamps.headed(&tree[2].item_id, HUMAN_LABEL, "And why two per day?")
                ),
            ]
        );
    });
}

/// Strip-on-receipt: a model that mimics the visible header scaffolding has
/// that leading line removed before anything is persisted — the durable post,
/// the returned `ChatResult`, **and the live stream** all carry the bare
/// answer. The stream is included because the alternative is a header that
/// shows while a reply arrives and vanishes when it lands.
#[test]
fn model_emitted_header_is_stripped_before_persisting() {
    run(|| {
        let (_mock, core, _dir) = setup(MockConfig {
            // The streaming mock's content is header-shaped (see
            // `ChatBehavior::OkStreamingWithHeader`).
            chat: ChatBehavior::OkStreamingWithHeader,
            ..MockConfig::default()
        });
        with_account(&core);

        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        let result = core
            .runtime()
            .block_on(async {
                let collector = async {
                    let mut seen = String::new();
                    while let Some(ev) = rx.recv().await {
                        if let ChatStreamEvent::ContentDelta(d) = ev {
                            seen.push_str(&d);
                        }
                    }
                    seen
                };
                let chat = core.chat_stream("hi".into(), MODEL.into(), None, tx);
                let (res, streamed) = tokio::join!(chat, collector);
                res.map(|r| (r, streamed))
            })
            .expect("stream");
        let (result, streamed) = result;

        // What the reader watched arrive is what lands durably.
        assert_eq!(
            streamed, "Hello from the stream.",
            "the header never reaches the caller either"
        );
        assert_eq!(result.content, "Hello from the stream.");

        let tree = core
            .runtime()
            .block_on(core.get_space_tree(result.space_id.clone()))
            .expect("tree");
        let answer = tree
            .iter()
            .find(|n| n.action_type == eidola_app_core::ActionType::Inference)
            .expect("inference post");
        let text_block = answer
            .blocks
            .iter()
            .find(|b| b.block_type == "text")
            .expect("text block");
        assert_eq!(
            text_block.text.as_deref(),
            Some("Hello from the stream."),
            "the header-shaped first line never reaches the durable trail"
        );
    });
}

/// The real shape of the same defect: a token stream chops the mimicked header
/// across deltas (mid-handle, mid-separator, and with the blank line attached
/// to the first body token). The incremental strip must still show the reader
/// exactly the persisted text, and must not hold body text back once the first
/// line is decided.
#[test]
fn a_header_split_across_deltas_is_stripped_from_the_stream() {
    run(|| {
        let (_mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkStreamingWithSplitHeader,
            ..MockConfig::default()
        });
        with_account(&core);

        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        let (result, deltas) = core
            .runtime()
            .block_on(async {
                let collector = async {
                    let mut deltas: Vec<String> = Vec::new();
                    while let Some(ev) = rx.recv().await {
                        if let ChatStreamEvent::ContentDelta(d) = ev {
                            deltas.push(d);
                        }
                    }
                    deltas
                };
                let chat = core.chat_stream("hi".into(), MODEL.into(), None, tx);
                let (res, deltas) = tokio::join!(chat, collector);
                res.map(|r| (r, deltas))
            })
            .expect("stream");

        assert_eq!(
            deltas.concat(),
            "Hello from the stream.",
            "the header is gone from the stream however it was chopped up"
        );
        assert_eq!(result.content, "Hello from the stream.");
        assert!(
            !deltas.is_empty(),
            "the body still arrives as deltas, not as one flush at the end"
        );
    });
}

/// The item id of the current-generation post whose text block equals `text`.
fn item_id_of(core: &AppCore, space_id: &str, text: &str) -> String {
    core.runtime()
        .block_on(core.get_space_tree(space_id.to_string()))
        .expect("tree")
        .into_iter()
        .find(|n| {
            n.blocks
                .iter()
                .any(|b| b.text.as_deref() == Some(text) && b.block_type == "text")
        })
        .unwrap_or_else(|| panic!("no post with text {text:?}"))
        .item_id
}

// Post-first contract: chat = post + run_turn. The post persists
// the thought BEFORE the response request can fail on funding, so a NoAccount /
// InsufficientBalance failure now leaves the saved post behind (and emits it),
// while root() still routes onboarding.

#[test]
fn no_account_persists_post_then_fails_routing_to_onboarding() {
    run(|| {
        let (_mock, core, _dir) = setup(MockConfig::default());
        // No account, empty wallet: the post persists first, then the response
        // request fails with NoAccount.
        let mut rx = core.subscribe_changes();

        let err = core
            .runtime()
            .block_on(core.chat("hi".into(), MODEL.into(), None))
            .expect_err("should fail with NoAccount");
        // The typed error routes onboarding, and the post survived the funding
        // failure.
        assert!(matches!(err, AppError::NoAccount), "got {err:?}");
        let space_id = only_space(&core);

        // The saved thought is emitted (Space + SpaceIndex from post) and durable.
        let changes = drain(&mut rx);
        assert!(
            changes.contains(&Change::Space(space_id.clone())),
            "got {changes:?}"
        );
        assert!(changes.contains(&Change::SpaceIndex), "got {changes:?}");
        assert!(completion_rows(&core).is_empty(), "no completion was sent");

        let spaces = core
            .runtime()
            .block_on(core.list_spaces(true))
            .expect("spaces");
        assert_eq!(spaces.len(), 1, "the post persisted; got {spaces:?}");
        let messages = core
            .runtime()
            .block_on(core.get_space_messages(space_id))
            .expect("messages");
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].role, eidola_app_core::PostRole::User);
        assert_eq!(messages[0].content, "hi");
    });
}

#[test]
fn insufficient_balance_persists_post_then_fails_routing_to_plans() {
    run(|| {
        let (_mock, core, _dir) = setup(MockConfig {
            balance: 1, // cannot cover the charge
            ..MockConfig::default()
        });
        with_account(&core);
        let mut rx = core.subscribe_changes();

        let err = core
            .runtime()
            .block_on(core.chat("hi".into(), MODEL.into(), None))
            .expect_err("should fail with InsufficientBalance");
        assert!(
            matches!(err, AppError::InsufficientBalance { .. }),
            "got {err:?}"
        );
        let space_id = only_space(&core);

        let changes = drain(&mut rx);
        // The post emitted Space + SpaceIndex; the completion was never sent.
        assert!(
            !space_changes(&changes).is_empty(),
            "post should emit Space(id); got {changes:?}"
        );
        assert!(changes.contains(&Change::SpaceIndex), "got {changes:?}");
        assert!(completion_rows(&core).is_empty(), "no completion was sent");

        let spaces = core
            .runtime()
            .block_on(core.list_spaces(true))
            .expect("spaces");
        assert_eq!(
            spaces.len(),
            1,
            "the post persisted; got {space_id} {spaces:?}"
        );
    });
}

// ===========================================================================
// Typed failure: network error after send (connection dropped)
// ===========================================================================

#[test]
fn network_error_after_send_emits_user_turn_and_keeps_the_post() {
    run(|| {
        let (_mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::DropBeforeResponse,
            ..MockConfig::default()
        });
        with_account(&core);
        let mut rx = core.subscribe_changes();

        let err = core
            .runtime()
            .block_on(core.chat("dropped".into(), MODEL.into(), None))
            .expect_err("should fail on dropped connection");

        // Wrapped with the persisted space id (the user turn committed).
        let space_id = only_space(&core);
        // Underlying error is a transport/network error, not a server error.
        assert!(matches!(err, AppError::Network { .. }), "got {:?}", err);

        let changes = drain(&mut rx);
        // User turn committed → Space(id) + SpaceIndex (new space) emitted.
        // Wallet was emitted at spend start, and the failed send is in the
        // Record with its failure.
        assert!(
            changes.contains(&Change::Space(space_id.clone())),
            "got {changes:?}"
        );
        assert!(changes.contains(&Change::SpaceIndex), "got {changes:?}");
        assert!(
            changes.contains(&Change::Wallet(
                eidola_app_core::EIDOLA_BACKEND_ID.to_string()
            )),
            "got {changes:?}"
        );
        assert!(changes.contains(&Change::Record), "got {changes:?}");
        let chats = completion_rows(&core);
        assert_eq!(chats.len(), 1, "the failed send is recorded");
        assert_eq!(chats[0].response_status, None);
        assert!(chats[0].error.is_some(), "with its failure");

        // The committed user turn is durable and discoverable by the wrapped id.
        let messages = core
            .runtime()
            .block_on(core.get_space_messages(space_id))
            .expect("messages");
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].role, eidola_app_core::PostRole::User);
    });
}

// ===========================================================================
// Typed failure: non-2xx response with error body
// ===========================================================================

#[test]
fn non_2xx_emits_record_and_space_and_persists_request_row() {
    run(|| {
        let (_mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::Non2xx(500),
            ..MockConfig::default()
        });
        with_account(&core);
        let mut rx = core.subscribe_changes();

        let err = core
            .runtime()
            .block_on(core.chat("boom".into(), MODEL.into(), None))
            .expect_err("non-2xx should fail");

        let space_id = only_space(&core);
        match err {
            AppError::Server { status, .. } => assert_eq!(status, 500),
            other => panic!("expected Server(500), got {other:?}"),
        }

        let changes = drain(&mut rx);
        // The full set: Wallet (spend start), Space(id), SpaceIndex (new space),
        // and Record (request row committed in the non-2xx arm).
        assert!(changes.contains(&Change::Record), "got {changes:?}");
        assert!(changes.contains(&Change::Space(space_id.clone())));
        assert!(changes.contains(&Change::SpaceIndex));
        assert!(changes.contains(&Change::Wallet(
            eidola_app_core::EIDOLA_BACKEND_ID.to_string()
        )));

        // Request row persisted with the 500 status.
        let requests = core
            .runtime()
            .block_on(core.list_requests(20, 0))
            .expect("requests");
        let chats: Vec<_> = requests
            .iter()
            .filter(|r| r.path == chat_harness::items::PATH)
            .collect();
        assert_eq!(chats.len(), 1);
        assert_eq!(chats[0].response_status, Some(500));
    });
}

#[test]
fn streaming_non_2xx_emits_record_and_space() {
    run(|| {
        let (_mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::Non2xx(503),
            ..MockConfig::default()
        });
        with_account(&core);
        let mut rx = core.subscribe_changes();

        let (tx, _events_rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        let err = core
            .runtime()
            .block_on(core.chat_stream("boom".into(), MODEL.into(), None, tx))
            .expect_err("non-2xx stream should fail");

        let space_id = only_space(&core);
        match err {
            AppError::Server { status, .. } => assert_eq!(status, 503),
            other => panic!("expected Server(503), got {other:?}"),
        }

        let changes = drain(&mut rx);
        assert!(changes.contains(&Change::Record), "got {changes:?}");
        assert!(changes.contains(&Change::Space(space_id)));
        assert!(changes.contains(&Change::SpaceIndex));
        assert!(changes.contains(&Change::Wallet(
            eidola_app_core::EIDOLA_BACKEND_ID.to_string()
        )));

        let requests = core
            .runtime()
            .block_on(core.list_requests(20, 0))
            .expect("requests");
        let chats: Vec<_> = requests
            .iter()
            .filter(|r| r.path == chat_harness::items::PATH)
            .collect();
        assert_eq!(chats.len(), 1);
        assert_eq!(chats[0].response_status, Some(503));
    });
}

// ===========================================================================
// Typed failure: mid-SSE abort (server closes the stream mid-events)
// ===========================================================================

#[test]
fn mid_sse_abort_emits_user_turn_and_writes_what_arrived() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::StreamingMidAbort,
            ..MockConfig::default()
        });
        with_account(&core);
        // Too late to go on with by itself: one request, and its answer so far.
        core.test_sleep_through(std::time::Duration::from_secs(11 * 60));
        let mut rx = core.subscribe_changes();

        let (tx, _events_rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        let result = core
            .runtime()
            .block_on(core.chat_stream("stream me".into(), MODEL.into(), None, tx))
            .expect("the turn ends with what arrived");
        assert!(result.truncated && result.continuable);

        let space_id = only_space(&core);

        let changes = drain(&mut rx);
        // User turn committed before the stream began reading → Space +
        // SpaceIndex + Wallet; and the exchange that died is a Record row with
        // the read failure as its error — a failure of an exchange that
        // happened, which is the one a reader opens the Record for.
        assert!(
            changes.contains(&Change::Space(space_id.clone())),
            "got {changes:?}"
        );
        assert!(changes.contains(&Change::SpaceIndex), "got {changes:?}");
        assert!(
            changes.contains(&Change::Wallet(
                eidola_app_core::EIDOLA_BACKEND_ID.to_string()
            )),
            "got {changes:?}"
        );
        assert!(changes.contains(&Change::Record), "got {changes:?}");
        let rows = completion_rows(&core);
        assert_eq!(rows.len(), 1);
        assert!(
            rows[0]
                .error
                .as_deref()
                .is_some_and(|e| e.contains("stream read failed")),
            "{:?}",
            rows[0].error
        );
        // The hold settles on this exit too — the stream died before any
        // refund event, so recovery answers for its absence.
        assert!(mock.refund_hits() >= 1, "the hold went to recovery");
        assert_settled(&core);

        let messages = core
            .runtime()
            .block_on(core.get_space_messages(space_id))
            .expect("messages");
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].role, eidola_app_core::PostRole::User);
    });
}

/// **An answer whose end arrived is kept, however its stream then ends**: the
/// connection dying, ending or going silent after the answer said how it ended
/// costs only the refunds that were to follow, which recovery answers for.
/// Nothing is asked twice, and nothing is shown that is not written.
#[test]
fn an_answer_whose_end_arrived_is_kept_when_its_stream_dies() {
    use chat_harness::items::{At, Cut, Script, cuts, scripts};
    for (cut, recovered) in [
        (Cut::Abort, 1),
        (Cut::End, 1),
        (Cut::Silence, 1),
        (Cut::Refund, 0),
    ] {
        run(move || {
            let (mock, core, _dir) = setup(MockConfig {
                // The refunds come after the end, as the gateway sends them.
                items_script: scripts([Script {
                    items: vec![said("High at noon.")],
                    output_tokens: 5,
                    cut: false,
                }]),
                tampers: cuts(&[(At::Done, cut)]),
                ..MockConfig::default()
            });
            core.set_turn_stream_idle_for_test(std::time::Duration::from_millis(400));
            with_account(&core);
            let (result, content, _) = ladder_turn(&core, "When is high tide?");
            let result = result.unwrap_or_else(|e| panic!("{cut:?}: {e}"));
            assert_eq!(content, result.content, "{cut:?}");
            assert!(!result.truncated, "{cut:?}");
            assert_eq!(inferences(&core, &result.space_id).len(), 1);
            assert_eq!(mock.chat_hits(), 1, "{cut:?}");
            assert_eq!(mock.refund_hits(), recovered, "{cut:?}");
            assert_settled(&core);
        });
    }
}

/// **A gateway that goes silent does not hold a turn for ever**: it writes a
/// frame on every tick, so a stream, or an error document, that says nothing
/// for the idle bound has stopped. The read ends there, as with any stream
/// that is lost, and its hold settles.
#[test]
fn a_turn_gives_up_on_a_silent_gateway_and_settles() {
    for (chat, began) in [
        (ChatBehavior::StreamingHeld, true),
        (ChatBehavior::BodyHeld(500), false),
    ] {
        run(move || {
            let hold = chat_harness::StreamHold::default();
            let _release = hold.release_on_drop();
            let (mock, core, _dir) = setup(MockConfig {
                chat,
                stream_hold: hold.clone(),
                ..MockConfig::default()
            });
            core.set_turn_stream_idle_for_test(std::time::Duration::from_millis(300));
            with_account(&core);
            // Too late to go on with by itself: one request, and its answer so
            // far.
            core.test_sleep_through(std::time::Duration::from_secs(11 * 60));
            let (tx, _rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
            let result = core.runtime().block_on(async {
                let turn = core.chat_stream_reply("hello".into(), MODEL.into(), None, None, tx);
                tokio::time::timeout(std::time::Duration::from_secs(20), turn).await
            });
            let result = result.expect("the turn ends by itself");
            if began {
                let result = result.expect("the turn ends with what arrived");
                assert!(result.truncated && result.continuable);
            } else {
                let err = result.expect_err("a stopped gateway is not an answer");
                assert!(matches!(err, AppError::Network { .. }), "{err:?}");
            }
            let written = inferences(&core, &only_space(&core)).len();
            assert_eq!(written, usize::from(began));
            assert_eq!(mock.chat_hits(), 1);
            assert!(mock.refund_hits() >= 1);
            assert_settled(&core);
        });
    }
}

/// **A stream the gateway cut short is not a whole answer, and it settles from
/// the refund it carried.** The gateway ends a cut-short stream with its
/// metadata event (the refund it settled on) and no `[DONE]`: what arrived is
/// written as cut off, and the hold settles from the in-band refund without
/// asking recovery.
#[test]
fn a_stream_cut_short_is_no_whole_answer_and_settles_in_band() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::StreamingCutShortWithRefund,
            refund: RefundMode::NotStored,
            ..MockConfig::default()
        });
        with_account(&core);
        // Too late to go on with by itself: one request, and its answer so far.
        core.test_sleep_through(std::time::Duration::from_secs(11 * 60));
        let (tx, _events_rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        let result = core
            .runtime()
            .block_on(core.chat_stream("stream me".into(), MODEL.into(), None, tx))
            .expect("the turn ends with what arrived");
        assert!(result.truncated && result.continuable, "never a whole one");
        let messages = core
            .runtime()
            .block_on(core.get_space_messages(only_space(&core)))
            .expect("messages");
        assert_eq!(messages.len(), 2, "{messages:?}");
        assert_eq!(mock.refund_hits(), 0, "settled from the refund in band");
        assert_settled(&core);
    });
}

/// **A stream the gateway cut short settles on what was generated.** When a
/// stream ends early (its client went away, it reached its deadline, or its
/// engine failed), the gateway releases the engine and stores a final refund
/// charging the prompt and the output generated up to the cut: never the
/// whole hold for what was not produced, never nothing. The client recovers
/// it like any refund, and its successor holds the credential's balance less
/// exactly that charge.
#[test]
fn a_stream_cut_short_settles_on_what_was_generated() {
    run(|| {
        const CHARGED: u128 = 17;
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::StreamingMidAbort,
            refund: RefundMode::ChargedEarly(CHARGED),
            ..MockConfig::default()
        });
        with_account(&core);
        // Too late to go on with by itself: one request, and its answer so far.
        core.test_sleep_through(std::time::Duration::from_secs(11 * 60));
        let lifecycle = |core: &AppCore| {
            core.runtime()
                .block_on(core.wallet_lifecycle("eidola"))
                .expect("lifecycle")
        };
        let mut rx = core.subscribe_changes();

        let (tx, _events_rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        core.runtime()
            .block_on(core.chat_stream("stream me".into(), MODEL.into(), None, tx))
            .expect("the turn ends with what arrived");

        assert!(mock.refund_hits() >= 1, "the hold went to recovery");
        assert!(drain(&mut rx).contains(&Change::Wallet(
            eidola_app_core::EIDOLA_BACKEND_ID.to_string()
        )));
        let spent = lifecycle(&core)
            .into_iter()
            .find(|c| c.state == "spent")
            .expect("the spent credential");
        let hold = spent.spend_amount.expect("its hold");
        let successor = lifecycle(&core)
            .into_iter()
            .find(|c| c.state == "active")
            .expect("its successor");
        assert_eq!(
            successor.credits,
            spent.credits - i64::try_from(CHARGED).unwrap(),
            "charged {CHARGED} of a {hold}-credit hold"
        );
        assert_settled(&core);
    });
}

/// **A turn the gateway cut short settles on the charge its stream carried,
/// and the Record keeps what arrived.** The stream ends with the metadata event
/// (charged what was generated) and no `[DONE]`: the in-band refund is the only
/// copy, under `NotStored`, and the recorded partial answer carries the ending
/// as its error.
#[test]
fn a_stream_cut_short_is_recorded_with_what_arrived() {
    run(|| {
        const CHARGED: u128 = 31;
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::StreamingCutShortWithRefund,
            refund: RefundMode::NotStored,
            settled_charge: Some(CHARGED),
            ..MockConfig::default()
        });
        with_account(&core);
        // Too late to go on with by itself: one request, and its answer so far.
        core.test_sleep_through(std::time::Duration::from_secs(11 * 60));
        let mut rx = core.subscribe_changes();
        let result = core
            .runtime()
            .block_on(core.chat("hello".into(), MODEL.into(), None))
            .expect("the turn ends with what arrived");
        assert!(result.truncated, "never a whole answer");
        assert_eq!(mock.refund_hits(), 0, "settled from the refund in band");
        assert_settled(&core);
        let lifecycle = core
            .runtime()
            .block_on(core.wallet_lifecycle("eidola"))
            .expect("lifecycle");
        let spent = lifecycle
            .iter()
            .find(|c| c.state == "spent")
            .expect("the spent credential");
        let successor = lifecycle
            .iter()
            .find(|c| c.state == "active")
            .expect("its successor");
        assert_eq!(
            successor.credits,
            spent.credits - i64::try_from(CHARGED).unwrap(),
            "charged what was generated, once"
        );
        let changes = drain(&mut rx);
        assert!(
            changes.contains(&Change::Wallet(
                eidola_app_core::EIDOLA_BACKEND_ID.to_string()
            )),
            "got {changes:?}"
        );
        assert!(changes.contains(&Change::Record), "got {changes:?}");

        let messages = core
            .runtime()
            .block_on(core.get_space_messages(only_space(&core)))
            .expect("messages");
        assert_eq!(messages.len(), 2, "{messages:?}");
        let rows = completion_rows(&core);
        assert!(
            rows[0]
                .error
                .as_deref()
                .is_some_and(|e| e.contains("ended without finishing")),
            "{:?}",
            rows[0].error
        );
        let recorded = request_detail(&core, &rows[0].id)
            .response_body
            .expect("a recorded body");
        assert!(
            String::from_utf8_lossy(&recorded).contains(STREAM_CONTENT),
            "the Record keeps what arrived"
        );
    });
}

/// **Each round of a tool turn settles from its own in-band refund**, and the
/// call the first one carried is replayed in the second's request.
#[test]
fn a_tool_turn_settles_each_round_in_band() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ToolRoundsBlocking(1),
            ..MockConfig::default()
        });
        with_account(&core);
        with_echo_tool(&core);
        let res = core
            .runtime()
            .block_on(core.chat("use the tool".into(), MODEL.into(), None))
            .expect("a two-round turn");
        assert_eq!(res.content, chat_harness::TOOL_FINAL_CONTENT);
        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 2);
        assert_eq!(
            bodies[1]["messages"]
                .as_array()
                .unwrap()
                .iter()
                .rev()
                .nth(1)
                .unwrap()["tool_calls"][0]["id"],
            chat_harness::tool_call_id(1),
            "the call the stream carried is replayed"
        );
        assert_eq!(mock.refund_hits(), 0, "each round settled in band");
        assert_settled(&core);
    });
}

// ===========================================================================
// Re-request (`respond_stream`): request a response to an already-persisted
// post without re-posting — the retry entry point after a failed ask.
// It is the `run_turn_stream(Reply)` half of `chat_stream` with no leading
// `post`, so it shares that path's exit points / emissions (see tests/bus.rs);
// these assert the distinguishing behavior: no duplicated user turn, and no
// `SpaceIndex` (which is `post`'s concern, and `respond_stream` never posts).
// ===========================================================================

#[test]
fn respond_stream_requests_response_without_reposting() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkStreaming,
            ..MockConfig::default()
        });
        with_account(&core);

        // A saved user post with no reply (exactly what a failed ask leaves).
        let posted = core
            .runtime()
            .block_on(core.post("Hello, what is your name?".into(), None))
            .expect("post should save the user turn");

        // Subscribe *after* the post so only the re-request's emissions are drained.
        let mut rx = core.subscribe_changes();
        let (tx, mut events_rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();

        let res = core.runtime().block_on(async {
            let collector = async {
                let mut content = String::new();
                while let Some(ev) = events_rx.recv().await {
                    if let ChatStreamEvent::ContentDelta(t) = ev {
                        content.push_str(&t);
                    }
                }
                content
            };
            let respond = core.respond_stream(
                posted.space_id.clone(),
                MODEL.into(),
                posted.action_id.clone(),
                tx,
            );
            let (res, content) = tokio::join!(respond, collector);
            (res.expect("re-request should stream a reply"), content)
        });
        let (res, content) = res;

        assert_eq!(res.space_id, posted.space_id);
        assert_eq!(content, "Hello from the stream.");
        assert_eq!(mock.chat_hits(), 1, "exactly one model call");

        // The saved user turn was answered in place — user + assistant, NOT a
        // second user turn (respond_stream does not re-post).
        let messages = core
            .runtime()
            .block_on(core.get_space_messages(posted.space_id))
            .expect("messages");
        assert_eq!(
            messages.len(),
            2,
            "re-request answers the existing post, no duplicate; got {messages:?}"
        );
        assert_eq!(messages[0].role, eidola_app_core::PostRole::User);
        assert_eq!(messages[0].content, "Hello, what is your name?");
        assert_eq!(messages[1].role, eidola_app_core::PostRole::Assistant);

        let changes = drain(&mut rx);
        assert!(changes.contains(&Change::Space(res.space_id.clone())));
        assert!(
            changes.contains(&Change::Wallet(
                eidola_app_core::EIDOLA_BACKEND_ID.to_string()
            )),
            "got {changes:?}"
        );
        assert!(changes.contains(&Change::Record), "got {changes:?}");
        assert!(
            !changes.contains(&Change::SpaceIndex),
            "respond_stream never posts, so it never emits SpaceIndex; got {changes:?}"
        );
    });
}

#[test]
fn respond_stream_failure_keeps_single_post() {
    run(|| {
        let (_mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::Non2xx(503),
            ..MockConfig::default()
        });
        with_account(&core);

        let posted = core
            .runtime()
            .block_on(core.post("Hello, what is your name?".into(), None))
            .expect("post should save the user turn");

        let mut rx = core.subscribe_changes();
        let (tx, _events_rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();

        let err = core
            .runtime()
            .block_on(core.respond_stream(
                posted.space_id.clone(),
                MODEL.into(),
                posted.action_id.clone(),
                tx,
            ))
            .expect_err("non-2xx re-request should fail");

        match err {
            AppError::Server { status, .. } => assert_eq!(status, 503),
            other => panic!("expected Server(503), got {other:?}"),
        }

        let changes = drain(&mut rx);
        assert!(changes.contains(&Change::Record), "got {changes:?}");
        assert!(
            changes.contains(&Change::Space(posted.space_id.clone())),
            "got {changes:?}"
        );
        assert!(
            changes.contains(&Change::Wallet(
                eidola_app_core::EIDOLA_BACKEND_ID.to_string()
            )),
            "got {changes:?}"
        );
        assert!(
            !changes.contains(&Change::SpaceIndex),
            "no SpaceIndex on a re-request (post's concern); got {changes:?}"
        );

        // No assistant turn persisted, and still exactly one user turn.
        let messages = core
            .runtime()
            .block_on(core.get_space_messages(posted.space_id))
            .expect("messages");
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].role, eidola_app_core::PostRole::User);
    });
}

// ===========================================================================
// Setup failures: a `prepare_turn` failure (e.g. the `/v1/models` fetch the
// PR #218 screenshot failed on) happens after `post` has already committed the
// user's turn, so the saved thought survives it and exactly one space stands —
// never a stranded second one.
// ===========================================================================

#[test]
fn streaming_setup_failure_keeps_single_space() {
    run(|| {
        let (_mock, core, _dir) = setup(MockConfig {
            // The chat behavior never matters — we fail earlier, in prepare_turn's
            // `/v1/models` fetch.
            models_status: Some(503),
            ..MockConfig::default()
        });
        with_account(&core);
        let mut rx = core.subscribe_changes();

        let (tx, _events_rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        // A blank window (space_id None) — post persists the space, then the
        // models fetch fails inside prepare_turn.
        core.runtime()
            .block_on(core.chat_stream("Hello, what is your name?".into(), MODEL.into(), None, tx))
            .expect_err("models-fetch failure should fail the turn");

        // The user post survived (post ran before prepare_turn) — exactly one
        // space with exactly one user turn, retryable rather than stranded.
        let space_id = only_space(&core);
        let messages = core
            .runtime()
            .block_on(core.get_space_messages(space_id.clone()))
            .expect("messages");
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].role, eidola_app_core::PostRole::User);

        // post emitted Space+SpaceIndex; the failed models fetch is in the
        // Record with its status, and nothing was spent or sent after it.
        let changes = drain(&mut rx);
        assert!(changes.contains(&Change::Space(space_id.clone())));
        assert!(changes.contains(&Change::SpaceIndex));
        assert!(changes.contains(&Change::Record), "got {changes:?}");
        let listing = core
            .runtime()
            .block_on(core.list_requests(20, 0))
            .expect("requests")
            .into_iter()
            .find(|r| r.path == "/v1/models")
            .expect("the failed models fetch is recorded");
        assert_eq!(listing.response_status, Some(503));
        assert!(completion_rows(&core).is_empty(), "no completion was sent");
        assert!(
            !changes.iter().any(|c| matches!(c, Change::Wallet(_))),
            "no spend started before the models fetch; got {changes:?}"
        );
    });
}

#[test]
fn setup_failure_leaves_the_saved_post() {
    run(|| {
        let (_mock, core, _dir) = setup(MockConfig {
            models_status: Some(503),
            ..MockConfig::default()
        });
        with_account(&core);

        core.runtime()
            .block_on(core.chat("boom".into(), MODEL.into(), None))
            .expect_err("models-fetch failure should fail the turn");
        let space_id = only_space(&core);
        let messages = core
            .runtime()
            .block_on(core.get_space_messages(space_id))
            .expect("messages");
        assert_eq!(messages.len(), 1, "user turn persisted; no assistant reply");
    });
}

/// **A turn to an external backend its transport cannot reach is refused
/// before anything leaves**: a backend that follows the profile's transport
/// from a plain URL (accepted while the profile was direct) is refused with
/// the typed reason once the profile is on Tor — at client choice in
/// `prepare_turn` — with the post saved, nothing sent, no Tor
/// client made, and only the post's emissions.
#[test]
fn a_turn_its_transport_cannot_carry_to_an_external_backend_is_refused_unsent() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig::default());
        external_backend(&core, &mock.base_url);
        core.runtime()
            .block_on(
                core.set_backend_transport(
                    "ext".into(),
                    eidola_app_core::TransportSetting::Default,
                ),
            )
            .expect("follows a direct profile");
        core.runtime()
            .block_on(core.set_transport_default(eidola_app_core::BackendTransport::Tor))
            .expect("the profile over Tor");
        let refused = |e: AppError| {
            assert!(
                matches!(
                    e,
                    AppError::TransportTargetRefused {
                        transport: eidola_app_core::BackendTransport::Tor,
                        refusal: eidola_app_core::TransportTargetRefusal::NotHttps,
                    }
                ),
                "{e:?}"
            )
        };

        let mut rx = core.subscribe_changes();
        refused(
            core.runtime()
                .block_on(core.chat("How do tides work?".into(), "qwen3-8b@ext".into(), None))
                .expect_err("a plain URL is not carried over Tor"),
        );
        let space = only_space(&core);
        let changes = drain(&mut rx);
        assert!(changes.contains(&Change::Space(space.clone())));
        assert!(changes.contains(&Change::SpaceIndex));
        assert!(
            !changes.contains(&Change::Record)
                && !changes.iter().any(|c| matches!(c, Change::Wallet(_))),
            "no request row, no spend: {changes:?}"
        );

        let (tx, _events) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        refused(
            core.runtime()
                .block_on(core.chat_stream(
                    "And why two a day?".into(),
                    "qwen3-8b@ext".into(),
                    Some(space.clone()),
                    tx,
                ))
                .expect_err("the streaming door refuses alike"),
        );
        let messages = core
            .runtime()
            .block_on(core.get_space_messages(space))
            .expect("messages");
        assert_eq!(messages.len(), 2, "both posts saved, no answer");
        assert_eq!(mock.chat_hits(), 0, "nothing was sent");
        assert_eq!(core.test_tor_constructions(), 0, "no Tor client was made");
    });
}

// ===========================================================================
// A local model's engine that does not come up. A turn starts the engine its
// model needs, so the load's own endings are turn exits: the engine does not
// start, the load is refused before a process runs, or somebody stops it. Each
// is `AppError::LocalEngine`, naming what happened, and lands before anything
// is sent.
// ===========================================================================

/// The model the engine-load tests ask, by slug.
#[cfg(feature = "desktop")]
const LOADED_ON_DEMAND: &str = "tides";

/// An executable stand-in for `llama-server`, running `script`.
#[cfg(feature = "desktop")]
fn engine_script(dir: &std::path::Path, script: &str) -> String {
    use std::os::unix::fs::PermissionsExt;
    let path = dir.join("stand-in-llama-server");
    std::fs::write(&path, script).expect("write the engine");
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).expect("chmod");
    path.to_string_lossy().into_owned()
}

/// An engine that starts and never becomes ready.
#[cfg(feature = "desktop")]
const NEVER_READY: &str = "#!/bin/sh\nexec sleep 600\n";

/// A core with an account that could pay, and [`LOADED_ON_DEMAND`] added with
/// no engine loaded for it: `script` is the engine a load starts.
#[cfg(feature = "desktop")]
fn core_loading(script: &str) -> (MockServer, std::sync::Arc<AppCore>, tempfile::TempDir) {
    let (mock, core, dir) = setup(MockConfig::default());
    with_account(&core);
    core.runtime()
        .block_on(core.test_add_local_model(LOADED_ON_DEMAND))
        .expect("add the model");
    core.set_llama_server_path(Some(engine_script(dir.path(), script)))
        .expect("engine path");
    (mock, std::sync::Arc::new(core), dir)
}

/// Ask [`LOADED_ON_DEMAND`] in `space`, running `meanwhile` beside the turn, and return the engine failure the turn ended
/// with. Everything such an exit owes is asserted here: the reader's post
/// saved once and answered by nothing, no text streamed, nothing sent or
/// recorded, no credential held, bought or spent, and the bus saying the post
/// and `engine_changes` changes of the engine's and nothing else.
#[cfg(feature = "desktop")]
fn turn_ended_by_its_engine<F>(
    mock: &MockServer,
    core: &std::sync::Arc<AppCore>,
    space: Option<String>,
    engine_changes: usize,
    meanwhile: impl FnOnce(std::sync::Arc<AppCore>) -> F,
) -> eidola_app_core::LocalModelFailure
where
    F: std::future::Future<Output = ()>,
{
    let texts = |space: &str| -> Vec<String> {
        core.runtime()
            .block_on(core.get_space_messages(space.to_string()))
            .expect("messages")
            .into_iter()
            .map(|m| m.content)
            .collect()
    };
    let mut expected = space.as_deref().map(texts).unwrap_or_default();
    let prompt = format!("How do tides work? ({})", expected.len());
    expected.push(prompt.clone());
    let model = format!("{LOADED_ON_DEMAND}@local");
    let sent = mock.chat_hits();
    let recorded = |core: &AppCore| {
        core.runtime()
            .block_on(core.list_requests(100, 0))
            .expect("record")
            .len()
    };
    let recorded_before = recorded(core);

    let mut rx = core.subscribe_changes();
    let (tx, mut events) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
    let error = core.runtime().block_on(async {
        let turn = {
            let (core, space) = (core.clone(), space.clone());
            async move { core.chat_stream(prompt, model, space, tx).await.map(|_| ()) }
        };
        let (ended, ()) = tokio::join!(turn, meanwhile(core.clone()));
        ended.expect_err("the engine never came up")
    });
    let AppError::LocalEngine { failure } = error else {
        panic!("not the engine's failure: {error:?}");
    };

    let changes = drain(&mut rx);
    let opened = space.is_none();
    let space = space.unwrap_or_else(|| only_space(core));
    assert_eq!(texts(&space), expected, "the post, once, and no answer");
    assert_eq!(only_space(core), space, "in the one space");
    assert!(events.try_recv().is_err(), "nothing was streamed");
    assert!(
        changes.contains(&Change::Space(space.clone())),
        "the post was announced: {changes:?}"
    );
    assert!(
        !opened || changes.contains(&Change::SpaceIndex),
        "and the space it opened: {changes:?}"
    );
    assert_eq!(
        changes
            .iter()
            .filter(|c| matches!(c, Change::LocalModels))
            .count(),
        engine_changes,
        "{changes:?}"
    );
    assert!(
        changes
            .iter()
            .all(|c| matches!(c, Change::SpaceIndex | Change::LocalModels)
                || *c == Change::Space(space.clone())),
        "no request row, wallet or account write, or other domain: {changes:?}"
    );
    assert_eq!(mock.chat_hits(), sent, "nothing was sent");
    assert_eq!(recorded(core), recorded_before, "and nothing recorded");
    assert_eq!(mock.issuance_requests(), 0, "no credential was bought");
    assert!(wallet_states(core).is_empty(), "or held");
    assert!(
        core.running_engines().is_empty() || engine_changes == 0,
        "the load left no engine behind"
    );
    failure
}

/// The model's row as the Backends page lists it.
#[cfg(feature = "desktop")]
fn listed_failure(core: &AppCore) -> Option<eidola_app_core::LocalModelFailure> {
    let row = core
        .runtime()
        .block_on(core.local_models_state())
        .expect("state")
        .models
        .into_iter()
        .find(|m| m.slug == LOADED_ON_DEMAND)
        .expect("the model is listed");
    assert!(
        matches!(row.status, eidola_app_core::LocalModelStatus::Available),
        "a load that ended leaves the model to be loaded again: {:?}",
        row.status
    );
    row.failure
}

/// **A turn whose engine does not start fails with the engine's own reason**:
/// the system could not run it, it ran and exited, or it was still loading at
/// the deadline. The same reason is left on the model's row, and the next turn
/// tries again.
#[cfg(feature = "desktop")]
#[test]
fn a_turn_whose_local_engine_does_not_start_ends_before_anything_is_sent() {
    use eidola_app_core::LocalModelFailure as Failure;
    type Expected = fn(&Failure) -> bool;
    let cases: [(&'static str, Expected); 3] = [
        ("#!/nonexistent/interpreter\n", |f| {
            matches!(f, Failure::EngineNotStarted { .. })
        }),
        ("#!/bin/sh\nexit 3\n", |f| {
            matches!(
                f,
                Failure::EngineExitedLoading {
                    status: Some(3),
                    ..
                }
            )
        }),
        // A deadline already passed when the engine is first looked at.
        (NEVER_READY, |f| {
            matches!(f, Failure::EngineTimedOut { seconds: 0, .. })
        }),
    ];
    for (script, expected) in cases {
        run(move || {
            let (mock, core, _dir) = core_loading(script);
            if script == NEVER_READY {
                core.test_set_engine_ready_timeout(std::time::Duration::ZERO);
            }
            let mut space = None;
            for nth in [1, 2] {
                // The reservation, and the failure.
                let failure =
                    turn_ended_by_its_engine(&mock, &core, space.clone(), 2, |_| async {});
                assert!(expected(&failure), "{script}: {failure:?}");
                assert_eq!(listed_failure(&core), Some(failure));
                assert_eq!(core.test_engine_spawn_count(), nth, "one attempt a turn");
                space = Some(only_space(&core));
            }
        });
    }
}

/// **A turn whose load is refused starts no process**: no engine to run, a
/// model past the whole budget, a budget pinned engines hold, or an app that is
/// quitting. The refusal says which, and nothing is unloaded to make it.
#[cfg(feature = "desktop")]
#[test]
fn a_turn_whose_engine_load_is_refused_starts_nothing() {
    use eidola_app_core::{LoadRefusal, LocalModelFailure};
    const GIB: u64 = 1 << 30;
    type Case = (
        fn(&AppCore, &std::path::Path),
        fn(&LoadRefusal) -> bool,
        usize,
    );
    let cases: [Case; 4] = [
        (
            |core, dir| {
                core.set_llama_server_path(Some(
                    dir.join("no-such-engine").to_string_lossy().into_owned(),
                ))
                .expect("engine path");
            },
            |r| matches!(r, LoadRefusal::NoEngine),
            0,
        ),
        (
            |core, _| core.test_set_memory_budget(1),
            |r| matches!(r, LoadRefusal::TooLarge { budget: 1, .. }),
            0,
        ),
        (
            |core, _| {
                core.test_set_memory_budget(8 * GIB);
                core.test_register_engine("pinned", 1, 8 * GIB, true, 1);
            },
            |r| matches!(r, LoadRefusal::NoRoom { held, .. } if *held == 8 * GIB),
            1,
        ),
        (
            |core, _| {
                core.shutdown_engines();
            },
            |r| matches!(r, LoadRefusal::Quitting),
            0,
        ),
    ];
    for (arrange, expected, running) in cases {
        run(move || {
            let (mock, core, dir) = core_loading(NEVER_READY);
            arrange(&core, dir.path());
            let failure = turn_ended_by_its_engine(&mock, &core, None, 0, |_| async {});
            let LocalModelFailure::EngineLoadRefused { refusal, .. } = &failure else {
                panic!("not a refusal: {failure:?}");
            };
            assert!(expected(refusal), "{refusal:?}");
            assert_eq!(listed_failure(&core), None, "a refusal is the turn's alone");
            only_space(&core);
            assert_eq!(core.test_engine_spawn_count(), 0, "no process was started");
            assert_eq!(core.running_engines().len(), running, "none was unloaded");
        });
    }
}

/// **A file the change gate cannot read ends the turn by name**: it moved
/// since it was accepted, so the gate must hash it, and the system refuses.
#[cfg(feature = "desktop")]
#[test]
fn a_turn_whose_model_file_cannot_be_read_is_refused_before_a_load() {
    run(|| {
        use eidola_app_core::{LoadRefusal, LocalModelFailure};
        use std::os::unix::fs::PermissionsExt;
        let (mock, core, _dir) = core_loading(NEVER_READY);
        let (path, _) = core
            .runtime()
            .block_on(core.test_add_local_model(LOADED_ON_DEMAND))
            .expect("the model's file");
        std::fs::write(
            &path,
            b"GGUF, and longer than the accepted file was, by a lot",
        )
        .unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o000)).unwrap();
        // The check starting, and ending.
        let failure = turn_ended_by_its_engine(&mock, &core, None, 2, |_| async {});
        assert!(
            matches!(
                &failure,
                LocalModelFailure::EngineLoadRefused {
                    refusal: LoadRefusal::Unreadable { file, .. },
                    ..
                } if *file == path.display().to_string()
            ),
            "{failure:?}"
        );
        only_space(&core);
        assert_eq!(core.test_engine_spawn_count(), 0);
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
    });
}

/// **Unloading a model while it loads for a turn ends the turn as stopped.**
/// The turn that started the load and one that joined another's end alike, and
/// no failure is filed against the model: somebody asked for this. An unload
/// landing once the engine is ready and before the turn has it is the same
/// ending, never a turn sent to an engine that is gone.
#[cfg(feature = "desktop")]
#[test]
fn a_turn_whose_engine_is_unloaded_while_it_loads_ends_as_stopped() {
    use eidola_app_core::LocalModelFailure;
    let stopped = |core: &AppCore, failure: LocalModelFailure| {
        assert!(
            matches!(failure, LocalModelFailure::EngineLoadStopped { .. }),
            "{failure:?}"
        );
        assert_eq!(listed_failure(core), None, "a stop is not a failure");
    };
    async fn unload(core: &AppCore) {
        core.unload_local_model(format!("{LOADED_ON_DEMAND}@local"))
            .await
            .expect("unload");
    }

    // The turn's own load.
    run(move || {
        let (mock, core, _dir) = core_loading(NEVER_READY);
        let mut space = None;
        for nth in [1, 2] {
            // The reservation, the unload, and the engine's exit.
            let failure =
                turn_ended_by_its_engine(&mock, &core, space.clone(), 3, |core| async move {
                    until_engine_started(&core, nth).await;
                    unload(&core).await;
                });
            stopped(&core, failure);
            space = Some(only_space(&core));
        }
    });

    // A load the turn joined: unloaded as it loads, and once it is ready.
    for ready in [false, true] {
        run(move || {
            let (mock, core, _dir) = core_loading(NEVER_READY);
            let port = mock.port();
            core.test_register_warming_local_model(LOADED_ON_DEMAND, port);
            let mut window = core.test_open_window(eidola_app_core::test_seams::Window::EngineJoin);
            let failure = turn_ended_by_its_engine(&mock, &core, None, 1, |core| async move {
                let mut resume = window.recv().await.expect("the turn joins the load");
                if ready {
                    core.test_register_loaded_local_model(
                        LOADED_ON_DEMAND,
                        port,
                        chat_harness::ANY_WEIGHTS,
                    );
                    resume.send(()).expect("the turn waits");
                    resume = window.recv().await.expect("the turn sees it ready");
                }
                unload(&core).await;
                resume.send(()).expect("the turn waits");
            });
            stopped(&core, failure);
            only_space(&core);
            assert_eq!(core.test_engine_spawn_count(), 0, "a join starts nothing");
        });
    }
}

/// **A turn that joins a load waits no longer than the load is given**: past
/// that it says the engine is still loading, and leaves it to finish.
#[cfg(feature = "desktop")]
#[test]
fn a_turn_that_outwaits_the_load_it_joined_leaves_it_loading() {
    run(|| {
        let (mock, core, _dir) = core_loading(NEVER_READY);
        core.test_set_engine_ready_timeout(std::time::Duration::ZERO);
        core.test_register_warming_local_model(LOADED_ON_DEMAND, mock.port());
        let failure = turn_ended_by_its_engine(&mock, &core, None, 0, |_| async {});
        assert_eq!(
            failure,
            eidola_app_core::LocalModelFailure::EngineStillLoading { seconds: 0 }
        );
        only_space(&core);
        assert_eq!(core.running_engines().len(), 1, "the load goes on");
    });
}

/// **A regeneration whose engine does not start keeps the answer it would have
/// replaced**, writes nothing, and lets go of its claim: asking again fails for
/// the engine's reason, not because one is in flight.
#[cfg(feature = "desktop")]
#[test]
fn a_regeneration_whose_local_engine_does_not_start_keeps_the_answer() {
    run(|| {
        let (mock, core, _dir) = core_loading("#!/bin/sh\nexit 3\n");
        let model = format!("{LOADED_ON_DEMAND}@local");
        chat_harness::local_engine(&core, LOADED_ON_DEMAND, mock.port());
        let answered = core
            .runtime()
            .block_on(core.chat("How do tides work?".into(), model.clone(), None))
            .expect("the turn completes");
        core.runtime()
            .block_on(core.unload_local_model(model.clone()))
            .expect("unload");
        let actions = || {
            core.runtime()
                .block_on(core.test_space_actions(answered.space_id.clone()))
                .expect("actions")
                .into_iter()
                .map(|a| (a.action_type, a.model_sha256))
                .collect::<Vec<_>>()
        };
        let (before, sent) = (actions(), mock.chat_hits());

        let mut rx = core.subscribe_changes();
        let id = answered.response_action_id.clone().expect("an answer");
        let (tx, _events) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        let error = core
            .runtime()
            .block_on(async { core.regenerate_stream(id, model.clone(), tx).await })
            .expect_err("the engine exits");
        assert!(
            matches!(
                error,
                AppError::LocalEngine {
                    failure: eidola_app_core::LocalModelFailure::EngineExitedLoading { .. }
                }
            ),
            "{error:?}"
        );
        assert_eq!(actions(), before, "nothing was written");
        assert_eq!(mock.chat_hits(), sent, "or sent");
        let changes = drain(&mut rx);
        assert!(
            changes.iter().all(|c| matches!(c, Change::LocalModels)
                || *c == Change::Space(answered.space_id.clone())),
            "{changes:?}"
        );
        assert!(wallet_states(&core).is_empty());
    });
}

/// **A build with no engines refuses a local turn as one that can never load
/// it**, before anything is sent.
#[cfg(not(feature = "desktop"))]
#[test]
fn a_local_turn_in_a_build_without_engines_is_refused_unsent() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig::default());
        with_account(&core);
        core.runtime()
            .block_on(core.test_add_local_model("tides"))
            .expect("add the model");
        let mut rx = core.subscribe_changes();
        let error = core
            .runtime()
            .block_on(core.chat("How do tides work?".into(), "tides@local".into(), None))
            .expect_err("no engine in this build");
        assert!(
            matches!(
                error,
                AppError::LocalEngine {
                    failure: eidola_app_core::LocalModelFailure::EngineLoadRefused {
                        refusal: eidola_app_core::LoadRefusal::Unsupported,
                        ..
                    }
                }
            ),
            "{error:?}"
        );
        let space = only_space(&core);
        let changes = drain(&mut rx);
        assert!(changes.contains(&Change::SpaceIndex), "{changes:?}");
        assert!(
            changes
                .iter()
                .all(|c| *c == Change::SpaceIndex || *c == Change::Space(space.clone())),
            "{changes:?}"
        );
        let messages = core
            .runtime()
            .block_on(core.get_space_messages(space))
            .expect("messages");
        assert_eq!(messages.len(), 1, "the post, once, and no answer");
        assert_eq!(mock.chat_hits(), 0);
        assert_eq!(mock.issuance_requests(), 0);
        assert!(wallet_states(&core).is_empty());
    });
}

// ===========================================================================
// A stale selection: the catalog stopped listing a model something still
// names. Removing a row does not un-pick the participant that chose it, so the
// selection simply goes stale, and the one behaviour worse than failing is
// answering with a different model behind the reader's back. Every turn path
// therefore refuses by name, before any request is sent.
// ===========================================================================

/// The turn a participant takes on a model the catalog has retired.
#[test]
fn a_turn_whose_model_left_the_catalog_is_refused_by_name() {
    run(|| {
        let omissions = chat_harness::catalog_omissions();
        let (mock, core, _dir) = setup(MockConfig {
            catalog_omits: omissions.clone(),
            ..MockConfig::default()
        });
        with_account(&core);

        // The model was there when the space was made — a first turn proves it.
        let first = core
            .runtime()
            .block_on(core.chat("How do tides work?".into(), MODEL.into(), None))
            .expect("the model is in the catalog");
        let sent_before = mock.chat_hits();
        assert_eq!(sent_before, 1);

        // Now the row goes away. Nothing un-picks the participant.
        omissions.lock().expect("omissions").push(MODEL.into());

        let res = core.runtime().block_on(core.chat(
            "and the neap tides?".into(),
            MODEL.into(),
            Some(first.space_id.clone()),
        ));
        match &res {
            Err(AppError::ModelUnavailable { model }) => {
                assert_eq!(model, MODEL, "the refusal names what was asked for");
            }
            other => panic!("expected a typed refusal naming the model; got {other:?}"),
        }
        assert_eq!(
            mock.chat_hits(),
            sent_before,
            "no completion request at all — nothing could have been substituted"
        );

        // The post survived (it commits before `prepare_turn`), and no answer
        // was written under it.
        let messages = core
            .runtime()
            .block_on(core.get_space_messages(first.space_id))
            .expect("messages");
        assert_eq!(
            messages
                .iter()
                .filter(|m| m.role == eidola_app_core::PostRole::User)
                .count(),
            2,
            "both asks are saved; got {messages:#?}"
        );
        assert_eq!(
            messages
                .iter()
                .filter(|m| m.role == eidola_app_core::PostRole::Assistant)
                .count(),
            1,
            "only the first ask was answered; got {messages:#?}"
        );
    });
}

/// The streaming transport shares `prepare_turn`, so it must refuse the same
/// way and just as early — before a single delta reaches the reader.
#[test]
fn a_streaming_turn_whose_model_left_the_catalog_is_refused_by_name() {
    run(|| {
        let omissions = chat_harness::catalog_omissions();
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkStreaming,
            catalog_omits: omissions.clone(),
            ..MockConfig::default()
        });
        with_account(&core);
        omissions.lock().expect("omissions").push(MODEL.into());

        let (tx, events_rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        let (res, deltas) = core.runtime().block_on(async {
            let run = core.chat_stream("Hello".into(), MODEL.into(), None, tx);
            tokio::join!(run, collect_deltas(events_rx))
        });
        match &res {
            Err(AppError::ModelUnavailable { model }) => {
                assert_eq!(model, MODEL, "the refusal names what was asked for");
            }
            other => panic!("expected a typed refusal naming the model; got {other:?}"),
        }
        assert_eq!(
            deltas,
            (String::new(), String::new()),
            "nothing was streamed"
        );
        assert_eq!(mock.chat_hits(), 0, "no completion request was sent");
    });
}

/// A regeneration replays the model the post recorded, so a retired row
/// reaches it exactly as it reaches a fresh turn — and the answer it would
/// have replaced is untouched.
#[test]
fn a_regeneration_replaying_a_retired_catalog_row_is_refused_by_name() {
    run(|| {
        let omissions = chat_harness::catalog_omissions();
        let (mock, core, _dir) = setup(MockConfig {
            catalog_omits: omissions.clone(),
            ..MockConfig::default()
        });
        with_account(&core);

        let first = core
            .runtime()
            .block_on(core.chat("How do tides work?".into(), MODEL.into(), None))
            .expect("first chat");
        let tree = core
            .runtime()
            .block_on(core.get_space_tree(first.space_id.clone()))
            .expect("tree");
        let answer = tree[1].action_id.clone();
        let original = block_text(&tree[1]);
        let sent_before = mock.chat_hits();

        omissions.lock().expect("omissions").push(MODEL.into());

        let (tx, events_rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        let res = core.runtime().block_on(async {
            let regen = core.regenerate_stream(answer.clone(), MODEL.into(), tx);
            let (res, _) = tokio::join!(regen, collect_deltas(events_rx));
            res
        });
        match &res {
            Err(AppError::ModelUnavailable { model }) => {
                assert_eq!(model, MODEL, "the refusal names what was asked for");
            }
            other => panic!("expected a typed refusal naming the model; got {other:?}"),
        }
        assert_eq!(mock.chat_hits(), sent_before, "no request was sent");

        let tree = core
            .runtime()
            .block_on(core.get_space_tree(first.space_id))
            .expect("tree");
        assert_eq!(tree.len(), 2, "no successor post; got {tree:#?}");
        assert_eq!(block_text(&tree[1]), original, "the answer is intact");
        assert_eq!(tree[1].generation_count, 1, "and it gained no generation");
    });
}

// ===========================================================================
// A listed model with nothing serving it: the gateway still lists it (its
// references resolve, old conversations name it), and says it is unavailable.
// New work for it is refused by name before anything is spent, never answered
// by another model, and the selection is kept for when it is served again.
// The listing is advisory: one read as available can still be refused by the
// gateway, which settles as any refusal does.
// ===========================================================================

/// The ask a participant makes of a model listed unavailable is refused
/// before any request or spend; once the listing says
/// it is served again, the same selection answers.
#[test]
fn a_turn_whose_model_has_nothing_serving_it_is_refused_before_any_spend() {
    run(|| {
        let unavailable = chat_harness::catalog_omissions();
        let (mock, core, _dir) = setup(MockConfig {
            catalog_unavailable: unavailable.clone(),
            ..MockConfig::default()
        });
        with_account(&core);

        let first = core
            .runtime()
            .block_on(core.chat("How do tides work?".into(), MODEL.into(), None))
            .expect("the model is served");
        let sent_before = mock.chat_hits();
        let spent_before = spent_credentials(&core);

        // Its engines go down; the gateway still lists it.
        unavailable.lock().expect("unavailable").push(MODEL.into());

        let res = core.runtime().block_on(core.chat(
            "and the neap tides?".into(),
            MODEL.into(),
            Some(first.space_id.clone()),
        ));
        match &res {
            Err(AppError::ModelNotServing { model }) => assert_eq!(model, MODEL),
            other => panic!("expected a typed refusal naming the model; got {other:?}"),
        }
        let (tx, events_rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        let (res, deltas) = core.runtime().block_on(async {
            let run = core.chat_stream(
                "and spring tides?".into(),
                MODEL.into(),
                Some(first.space_id.clone()),
                tx,
            );
            tokio::join!(run, collect_deltas(events_rx))
        });
        assert!(
            matches!(&res, Err(AppError::ModelNotServing { model }) if model == MODEL),
            "{res:?}"
        );
        assert_eq!(deltas, (String::new(), String::new()), "nothing streamed");
        assert_eq!(
            mock.chat_hits(),
            sent_before,
            "no completion request at all — nothing could have been substituted"
        );
        assert_eq!(
            spent_credentials(&core),
            spent_before,
            "no credential was spent"
        );

        // Served again: the kept selection answers, in the same space.
        unavailable.lock().expect("unavailable").clear();
        core.runtime()
            .block_on(core.chat(
                "and the neap tides, then?".into(),
                MODEL.into(),
                Some(first.space_id.clone()),
            ))
            .expect("served again");
        assert_eq!(mock.chat_hits(), sent_before + 1);
        let messages = core
            .runtime()
            .block_on(core.get_space_messages(first.space_id))
            .expect("messages");
        assert_eq!(
            messages
                .iter()
                .filter(|m| m.role == eidola_app_core::PostRole::Assistant)
                .count(),
            2,
            "the first answer and the one after recovery; got {messages:#?}"
        );
    });
}

/// **A refusal for a model with nothing serving it announces its backend's
/// catalog** (`Change::Catalog`), so a picker still offering the model as
/// served reads that catalog again. A burst of refusals is
/// announced once; the announcement sends nothing itself and the refused
/// turns are not retried; a later refusal, past the interval, is announced
/// again; and a turn that is answered announces nothing.
#[test]
fn a_refusal_for_a_model_with_nothing_serving_it_announces_its_catalog_once() {
    run(|| {
        let unavailable = chat_harness::catalog_omissions();
        unavailable.lock().expect("unavailable").push(MODEL.into());
        let (mock, core, _dir) = setup(MockConfig {
            catalog_unavailable: unavailable.clone(),
            ..MockConfig::default()
        });
        with_account(&core);
        let mut rx = core.subscribe_changes();
        let listings_before = mock.models_hits();
        let catalog_changes = |changes: Vec<Change>| -> Vec<Change> {
            changes
                .into_iter()
                .filter(|c| matches!(c, Change::Catalog(_)))
                .collect()
        };

        for ask in ["one", "two"] {
            let res = core
                .runtime()
                .block_on(core.chat(ask.into(), MODEL.into(), None));
            assert!(
                matches!(&res, Err(AppError::ModelNotServing { model }) if model == MODEL),
                "{res:?}"
            );
        }
        let (tx, events_rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        let (res, _) = core.runtime().block_on(async {
            let run = core.chat_stream("three".into(), MODEL.into(), None, tx);
            tokio::join!(run, collect_deltas(events_rx))
        });
        assert!(
            matches!(&res, Err(AppError::ModelNotServing { .. })),
            "{res:?}"
        );
        assert_eq!(
            catalog_changes(drain(&mut rx)),
            [Change::Catalog("eidola".into())],
            "three refusals at one gateway, one announcement naming it"
        );
        assert_eq!(mock.chat_hits(), 0, "no refused turn was retried");
        assert_eq!(
            mock.models_hits() - listings_before,
            3,
            "each turn read the listing once; the announcement sent nothing"
        );

        // Past the interval, a refusal is news again.
        core.set_catalog_notice_interval_for_test(std::time::Duration::ZERO);
        let res = core
            .runtime()
            .block_on(core.chat("four".into(), MODEL.into(), None));
        assert!(
            matches!(&res, Err(AppError::ModelNotServing { .. })),
            "{res:?}"
        );
        assert_eq!(
            catalog_changes(drain(&mut rx)),
            [Change::Catalog("eidola".into())]
        );

        // Served again: an answered turn says nothing about the catalog.
        unavailable.lock().expect("unavailable").clear();
        core.runtime()
            .block_on(core.chat("five".into(), MODEL.into(), None))
            .expect("served again");
        assert_eq!(catalog_changes(drain(&mut rx)), []);
    });
}

/// A model read as available whose engines are gone by the time the request
/// arrives is the gateway's to refuse: the turn is sent and settles from the
/// refund the refusal carries, exactly as any pre-stream refusal does.
#[test]
fn a_model_listed_available_but_refused_by_the_gateway_settles_as_any_refusal() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::Non2xxWithRefund(503),
            refund: RefundMode::NotStored,
            ..MockConfig::default()
        });
        with_account(&core);

        let err = stream_once(&core, "stream me").expect_err("the gateway refused it");
        assert!(
            matches!(err, AppError::Server { status: 503, .. }),
            "the gateway's own refusal, not a local one: {err:?}"
        );
        assert_eq!(mock.chat_hits(), 1, "the listing did not stop it");
        assert_settled(&core);
        assert_eq!(mock.refund_hits(), 0, "the refusal's own refund settled it");
    });
}

/// How many of the backend's credentials have been spent.
fn spent_credentials(core: &AppCore) -> usize {
    core.runtime()
        .block_on(core.wallet_lifecycle("eidola"))
        .expect("wallet")
        .iter()
        .filter(|c| c.state == "spent")
        .count()
}

// ===========================================================================
// Refund-recovery variants: succeed vs fail on the non-2xx path
// ===========================================================================

#[test]
fn non_2xx_with_refund_recovery_emits_wallet_for_successor() {
    run(|| {
        // Pre-fund the wallet with a large credential so the spend does NOT
        // auto-provision (keeps Account out of the picture) and the only Wallet
        // emissions come from spend-start + recovered successor.
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::Non2xx(500),
            refund: RefundMode::Succeed,
            ..MockConfig::default()
        });
        with_account(&core);

        let _ = core
            .runtime()
            .block_on(core.chat("boom".into(), MODEL.into(), None))
            .expect_err("non-2xx fails");

        // The non-2xx arm consulted the recovery endpoint and minted a successor.
        assert!(mock.refund_hits() >= 1);
        let lifecycle = core
            .runtime()
            .block_on(core.wallet_lifecycle("eidola"))
            .expect("lifecycle");
        // At least one credential should now be active (the recovered successor).
        assert!(
            lifecycle.iter().any(|c| c.state == "active"),
            "a recovered successor should be active; got {lifecycle:?}"
        );
    });
}

#[test]
fn non_2xx_with_failed_refund_recovery_still_errors_and_emits_record() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::Non2xx(500),
            refund: RefundMode::Fail,
            ..MockConfig::default()
        });
        with_account(&core);
        let mut rx = core.subscribe_changes();

        core.runtime()
            .block_on(core.chat("boom".into(), MODEL.into(), None))
            .expect_err("non-2xx fails");
        let space_id = only_space(&core);

        // Recovery was attempted but failed (500 from the refund endpoint).
        assert!(mock.refund_hits() >= 1);

        let changes = drain(&mut rx);
        // Even with no recovered successor, the non-2xx arm still emits the
        // request-row Record + Space + SpaceIndex.
        assert!(changes.contains(&Change::Record), "got {changes:?}");
        assert!(changes.contains(&Change::Space(space_id)));
        assert!(changes.contains(&Change::SpaceIndex));

        // The spending credential never recovered → it stays in `spending`.
        let lifecycle = core
            .runtime()
            .block_on(core.wallet_lifecycle("eidola"))
            .expect("lifecycle");
        assert!(
            lifecycle.iter().any(|c| c.state == "spending"),
            "the unspent credential should remain in spending; got {lifecycle:?}"
        );
    });
}

// ===========================================================================
// Tool-calling turns
//
// The turn is a bounded agentic loop: the model either answers or asks for
// tools, and a tool round persists a `tool_call` / `tool_result` pair, appends
// the results to the in-flight messages array, and runs again — at most
// `MAX_TURN_ROUNDS` model requests per turn.
//
// `get_space_tree` filters trace action types out of the render by design, so
// these assertions read the raw rows through `test_space_actions`.
// ===========================================================================

use chat_harness::{TOOL_FINAL_CONTENT, TOOL_NAME, tool_call_id, tool_result_text};
use eidola_app_core::tools::EchoTool;

/// Register the harness's echo tool — the only thing that makes a turn send
/// `tools` at all.
fn with_echo_tool(core: &AppCore) {
    core.register_tool(std::sync::Arc::new(EchoTool))
        .expect("echo is not a reserved name");
}

/// A turn whose registry is empty must send **no** `tools` field: the whole
/// point of the omission is that a registry-less install's requests stay
/// byte-identical to the pre-tools shape (upstream prefix caches, pinned-bytes
/// tests).
#[test]
fn a_turn_with_no_registered_tools_sends_no_tools_field() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig::default());
        with_account(&core);

        core.runtime()
            .block_on(core.chat("hello".into(), MODEL.into(), None))
            .expect("chat succeeds");

        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 1);
        assert!(
            bodies[0].get("tools").is_none(),
            "an empty registry must not add a `tools` key: {}",
            bodies[0]
        );
        assert!(bodies[0].get("tool_choice").is_none());
    });
}

/// Registering a tool adds exactly one OpenAI function schema to the request.
#[test]
fn a_registered_tool_is_advertised_as_a_function_schema() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig::default());
        with_account(&core);
        with_echo_tool(&core);

        core.runtime()
            .block_on(core.chat("hello".into(), MODEL.into(), None))
            .expect("chat succeeds");

        let bodies = mock.chat_bodies();
        let tools = bodies[0]["tools"].as_array().expect("tools array");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0]["type"], "function");
        assert_eq!(tools[0]["function"]["name"], TOOL_NAME);
        assert_eq!(tools[0]["function"]["parameters"]["type"], "object");
    });
}

/// A tool the app offers is shown to the model as its schema is written, its
/// members in that order, which is part of the prompt.
#[test]
fn a_registered_tools_key_order_reaches_the_model() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig::default());
        with_account(&core);
        with_echo_tool(&core);
        let mut rx = core.subscribe_changes();

        let res = core
            .runtime()
            .block_on(core.chat("hello".into(), MODEL.into(), None))
            .expect("chat succeeds");

        let sent = String::from_utf8(mock.chat_raw_bodies().pop().unwrap()).unwrap();
        let schema = r#""parameters":{"type":"object","properties":{"text":{"type":"string","description":"The text to echo back."}},"required":["text"]}"#;
        assert!(sent.contains(schema), "{sent}");

        let changes = drain(&mut rx);
        for change in [
            Change::Space(res.space_id),
            Change::SpaceIndex,
            Change::Wallet(eidola_app_core::EIDOLA_BACKEND_ID.to_string()),
            Change::Record,
        ] {
            assert!(changes.contains(&change), "{change:?} in {changes:?}");
        }
    });
}

/// The canonical two-round turn: round 1 asks for a tool, round 2
/// answers. Pins the persisted rows — types, threading, content — and the
/// exact shape of the follow-up request.
#[test]
fn two_round_turn_persists_tool_call_and_result_actions() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ToolRoundsBlocking(1),
            ..MockConfig::default()
        });
        with_account(&core);
        with_echo_tool(&core);
        let mut rx = core.subscribe_changes();

        let result = core
            .runtime()
            .block_on(core.chat("use the tool".into(), MODEL.into(), None))
            .expect("tool turn succeeds");

        assert_eq!(result.content, TOOL_FINAL_CONTENT);
        assert_eq!(mock.chat_hits(), 2, "one HTTP request per round");

        // --- persisted rows ------------------------------------------------
        let actions = core
            .runtime()
            .block_on(core.test_space_actions(result.space_id.clone()))
            .expect("raw actions");
        let kinds: Vec<&str> = actions.iter().map(|a| a.action_type.as_str()).collect();
        assert_eq!(
            kinds,
            vec!["user_input", "tool_call", "tool_result", "inference"],
            "the round's trace is persisted between the post and the answer"
        );

        let post = &actions[0];
        let call = &actions[1];
        let tool_result = &actions[2];
        let inference = &actions[3];

        // Threading: the trace chains off the post, and the inference replies
        // to the post — never to the trace. That is what makes the trace
        // collapse out of `get_space_tree` without orphaning the answer.
        assert_eq!(call.reply_to.as_deref(), Some(post.id.as_str()));
        assert_eq!(tool_result.reply_to.as_deref(), Some(call.id.as_str()));
        assert_eq!(inference.reply_to.as_deref(), Some(post.id.as_str()));

        // The tool_call action carries one `tool_use` block naming the tool,
        // its call id, and the raw argument string.
        let blocks: Vec<&str> = call.blocks.iter().map(|b| b.block_type.as_str()).collect();
        assert_eq!(blocks, vec!["tool_use"]);
        assert_eq!(call.blocks[0].tool_name.as_deref(), Some(TOOL_NAME));
        assert_eq!(
            call.blocks[0].tool_call_id.as_deref(),
            Some(tool_call_id(1).as_str())
        );
        assert_eq!(
            call.blocks[0].data.as_deref(),
            Some(r#"{"text":"round-1"}"#)
        );
        // Each round is its own priced request, so each round's action carries
        // its own hold.
        assert!(call.credits_consumed.unwrap_or(0) > 0);
        assert_eq!(call.status, eidola_app_core::ActionStatus::Complete);

        // The tool_result action carries the echoed text keyed by call id.
        assert_eq!(tool_result.blocks.len(), 1);
        assert_eq!(tool_result.blocks[0].block_type, "tool_result");
        assert_eq!(
            tool_result.blocks[0].tool_call_id.as_deref(),
            Some(tool_call_id(1).as_str())
        );
        assert_eq!(
            tool_result.blocks[0].text_content.as_deref(),
            Some(tool_result_text(1).as_str())
        );
        // Tools run locally — nothing was purchased for them.
        assert_eq!(tool_result.credits_consumed, None);
        assert_eq!(tool_result.model, None);

        // --- the follow-up request ------------------------------------------
        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 2);
        let msgs = bodies[1]["messages"].as_array().expect("messages");
        let last_two = &msgs[msgs.len() - 2..];
        assert_eq!(last_two[0]["role"], "assistant");
        assert_eq!(last_two[0]["content"], serde_json::Value::Null);
        // The call object is replayed verbatim, ids and all.
        assert_eq!(last_two[0]["tool_calls"][0]["id"], tool_call_id(1));
        assert_eq!(last_two[0]["tool_calls"][0]["function"]["name"], TOOL_NAME);
        assert_eq!(last_two[1]["role"], "tool");
        assert_eq!(last_two[1]["tool_call_id"], tool_call_id(1));
        assert_eq!(last_two[1]["content"], tool_result_text(1));
        // Tool messages are raw — a tool result is not a post and must not
        // wear a `#<handle> · <label>` header.
        assert!(
            !last_two[1]["content"]
                .as_str()
                .unwrap_or_default()
                .starts_with('#'),
        );
        // Both rounds advertise the same tool set.
        assert_eq!(bodies[1]["tools"].as_array().map(|a| a.len()), Some(1));

        // The rendered thread shows only the two posts — the trace collapses.
        let tree = core
            .runtime()
            .block_on(core.get_space_tree(result.space_id.clone()))
            .expect("tree");
        let tree_kinds: Vec<&str> = tree.iter().map(|n| n.action_type.as_str()).collect();
        assert_eq!(tree_kinds, vec!["user_input", "inference"]);

        let changes = drain(&mut rx);
        assert!(changes.contains(&Change::Space(result.space_id.clone())));
        assert!(changes.contains(&Change::Record));
        assert!(changes.contains(&Change::Wallet(
            eidola_app_core::EIDOLA_BACKEND_ID.to_string()
        )));
    });
}

/// Each round acquires its **own** ACT hold: the protocol consumes a
/// credential per request (the spend proof is bound to that credential and
/// that charge), so a hold cannot be reused. Two rounds ⇒ two distinct
/// credential nonces on the request rows, and `credits_charged` is their sum.
#[test]
fn each_tool_round_acquires_its_own_hold() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ToolRoundsBlocking(1),
            ..MockConfig::default()
        });
        with_account(&core);
        with_echo_tool(&core);

        let result = core
            .runtime()
            .block_on(core.chat("use the tool".into(), MODEL.into(), None))
            .expect("tool turn succeeds");

        // Two spends in the body's `credentials`, none in a header, and they
        // differ — each round proved a fresh spend.
        let auths: Vec<String> = mock
            .chat_spends()
            .into_iter()
            .map(|a| a.expect("every eidola round carries a spend"))
            .collect();
        assert_eq!(auths.len(), 2);
        assert_eq!(
            mock.chat_auths(),
            vec![false, false],
            "no credential in a header"
        );
        assert_ne!(auths[0], auths[1], "each round proves its own spend");
        assert_eq!(
            mock.hold_mismatches(),
            0,
            "each round holds exactly its worst case"
        );

        let requests = core
            .runtime()
            .block_on(core.list_requests(10, 0))
            .expect("requests");
        let chat_rows: Vec<_> = requests
            .iter()
            .filter(|r| r.path == chat_harness::items::PATH)
            .collect();
        assert_eq!(chat_rows.len(), 2, "one request row per round");
        let nonces: std::collections::HashSet<_> = chat_rows
            .iter()
            .filter_map(|r| r.credential_nonce.clone())
            .collect();
        assert_eq!(nonces.len(), 2, "each round spent a different credential");

        // The reported charge is the sum of the rounds' holds.
        let actions = core
            .runtime()
            .block_on(core.test_space_actions(result.space_id.clone()))
            .expect("raw actions");
        let per_round: i64 = actions
            .iter()
            .filter_map(|a| a.credits_consumed)
            .sum::<i64>();
        assert_eq!(result.credits_charged, per_round);
    });
}

/// What `messages` would count were their content all that is priced.
fn content_only_tokens(messages: &serde_json::Value) -> u64 {
    let counted = |message: &serde_json::Value| {
        let bytes = message["content"].as_str().map_or(0, str::len) as u64;
        (bytes * 2).div_ceil(3) + 8
    };
    32 + messages
        .as_array()
        .unwrap()
        .iter()
        .map(counted)
        .sum::<u64>()
}

/// The contract's chargeable prompt tokens for a recorded request.
fn contract_prompt_tokens(body: &serde_json::Value) -> u64 {
    chat_harness::items::prompt_tokens_of(body)
}

/// **The pricing regression for the primary (eidola) backend.** Every round's
/// hold is computed over the exact bytes that round put on the wire —
/// including the advertised `tools` schema and the assistant's replayed
/// `tool_calls`. Recomputing
/// the server's side of the contract from the recorded bodies must reproduce
/// each hold exactly, which is what makes hold ≥ charge structural for a tool
/// turn rather than merely likely.
///
/// The harness prices the model at 1 credit per token, scale factor 1, so
/// `hold = prompt tokens + max_completion_tokens` — the credits on
/// the rows are directly comparable to the contract's token counts.
#[test]
fn a_tool_rounds_hold_covers_the_tool_bytes_it_sends() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ToolRoundsBlocking(1),
            ..MockConfig::default()
        });
        with_account(&core);
        with_echo_tool(&core);

        let result = core
            .runtime()
            .block_on(core.chat("use the tool".into(), MODEL.into(), None))
            .expect("tool turn succeeds");

        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 2, "two rounds");

        // The second round genuinely carries the shapes that used to be free.
        assert!(bodies[1]["tools"].as_array().is_some_and(|t| !t.is_empty()));
        assert!(
            bodies[1]["messages"]
                .as_array()
                .unwrap()
                .iter()
                .any(|m| m.get("tool_calls").is_some()),
            "round 2 must replay the assistant's tool call"
        );

        // Hold ≥ charge, exactly: the sum of the holds equals the sum of the
        // server's recomputation over the same bodies.
        let expected: u64 = bodies
            .iter()
            .map(|b| {
                chat_harness::REQUEST_FEE as u64
                    + contract_prompt_tokens(b)
                    + b["max_completion_tokens"].as_u64().expect("ceiling")
            })
            .sum();
        assert_eq!(
            result.credits_charged as u64, expected,
            "each round's hold must equal the contract over its own wire bytes"
        );

        // And the extension is load-bearing: the old content-only walk of
        // round 2 would have under-counted the very bytes that were sent.
        assert!(
            content_only_tokens(&bodies[1]["messages"]) < contract_prompt_tokens(&bodies[1]),
            "the tools schema and replayed tool call must contribute chargeable bytes"
        );
    });
}

/// The context assembly is the **ordered composition of the prompt**, so a
/// replayed trace occupies the position it actually occupied on the wire —
/// between the post it answered and the answer it produced — not a lump at the
/// end. Only the rounds the *current* turn generated come last, because that is
/// where they were appended live.
#[test]
fn the_context_assembly_records_the_order_the_messages_were_sent_in() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ToolRoundsBlocking(1),
            ..MockConfig::default()
        });
        with_account(&core);
        with_echo_tool(&core);

        let first = core
            .runtime()
            .block_on(core.chat("use the tool".into(), MODEL.into(), None))
            .expect("turn 1");
        let second = core
            .runtime()
            .block_on(core.chat(
                "and now?".into(),
                MODEL.into(),
                Some(first.space_id.clone()),
            ))
            .expect("turn 2");

        let actions = core
            .runtime()
            .block_on(core.test_space_actions(first.space_id.clone()))
            .expect("raw actions");
        let id_of = |n: usize| actions[n].id.clone();
        let kinds: Vec<&str> = actions.iter().map(|a| a.action_type.as_str()).collect();
        assert_eq!(
            kinds,
            vec![
                "user_input",
                "tool_call",
                "tool_result",
                "inference",
                "user_input",
                "inference"
            ]
        );
        let (post1, call, result, inference1, post2) =
            (id_of(0), id_of(1), id_of(2), id_of(3), id_of(4));

        // Turn 1: the post it answered, then the round it ran (appended live).
        assert_eq!(
            core.runtime()
                .block_on(core.test_context_assembly(inference1.clone()))
                .expect("assembly"),
            vec![post1.clone(), call.clone(), result.clone()],
        );

        // Turn 2: the same round, now *replayed*, sits where it was sent —
        // before the answer it produced, not after the whole conversation.
        assert_eq!(
            core.runtime()
                .block_on(
                    core.test_context_assembly(
                        second.response_action_id.clone().expect("an answer")
                    )
                )
                .expect("assembly"),
            vec![post1, call, result, inference1, post2],
        );

        // …which is exactly the order of the posts and traces on the wire.
        let last = mock.chat_bodies().last().expect("turn 2's request").clone();
        let shape: Vec<String> = last["messages"]
            .as_array()
            .expect("messages")
            .iter()
            .skip(1) // the system message is not an action
            .map(|m| match (m["role"].as_str(), m.get("tool_calls")) {
                (Some("assistant"), Some(_)) => "tool_call".to_string(),
                (Some("tool"), _) => "tool_result".to_string(),
                (Some(r), _) => r.to_string(),
                _ => "?".to_string(),
            })
            .collect();
        assert_eq!(
            shape,
            vec!["user", "tool_call", "tool_result", "assistant", "user"],
        );
    });
}

/// A regeneration replays nothing of the generation it replaces — not the
/// answer (`get_upstream_context` withholds it), and not the working that
/// produced it. A trace belongs to the turn whose post you can see, and a
/// `Revise` turn is precisely the one that cannot see that post.
#[test]
fn regenerate_does_not_replay_the_traces_of_the_generation_it_replaces() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ToolRoundsBlocking(1),
            ..MockConfig::default()
        });
        with_account(&core);
        with_echo_tool(&core);

        let first = core
            .runtime()
            .block_on(core.chat("use the tool".into(), MODEL.into(), None))
            .expect("tool turn succeeds");
        core.runtime()
            .block_on(core.regenerate(
                first.response_action_id.clone().expect("an answer"),
                MODEL.into(),
            ))
            .expect("regenerate succeeds");

        let bodies = mock.chat_bodies();
        let regen = bodies.last().expect("the regenerate request");
        let msgs = regen["messages"].as_array().expect("messages");
        assert_eq!(
            msgs.iter()
                .map(|m| m["role"].as_str().unwrap_or_default())
                .collect::<Vec<_>>(),
            vec!["system", "user"],
            "only the post being answered: {regen}"
        );
        assert!(msgs.iter().all(|m| m.get("tool_calls").is_none()));
    });
}

/// The same pricing regression for a **replayed** trace: a later
/// turn's hold is computed over its own wire bytes, so the trace rounds it
/// reads back are charged by exactly the walk the server will run over the
/// same array — the tool-entry rule applies to a replayed call
/// identically to a live one, because it is the same function over the same
/// bytes.
#[test]
fn a_later_turns_hold_covers_the_traces_it_replays() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ToolRoundsBlocking(1),
            ..MockConfig::default()
        });
        with_account(&core);
        with_echo_tool(&core);

        let first = core
            .runtime()
            .block_on(core.chat("use the tool".into(), MODEL.into(), None))
            .expect("turn 1");
        let second = core
            .runtime()
            .block_on(core.chat(
                "and now?".into(),
                MODEL.into(),
                Some(first.space_id.clone()),
            ))
            .expect("turn 2");

        let bodies = mock.chat_bodies();
        let last = bodies.last().expect("turn 2's request");
        assert!(
            last["messages"]
                .as_array()
                .unwrap()
                .iter()
                .any(|m| m.get("tool_calls").is_some()),
            "turn 2 replays turn 1's round: {last}"
        );

        assert_eq!(
            second.credits_charged as u64,
            chat_harness::REQUEST_FEE as u64
                + contract_prompt_tokens(last)
                + last["max_completion_tokens"].as_u64().expect("ceiling"),
            "the hold equals the contract over the bytes actually sent"
        );

        // The replayed call and its result really are chargeable bytes — a
        // content-only walk of the same array under-counts.
        assert!(content_only_tokens(&last["messages"]) < contract_prompt_tokens(last));
    });
}

/// A tool call assembled from four partial deltas (function name
/// in two pieces, arguments in two) drives exactly the same loop.
#[test]
fn streamed_tool_call_is_assembled_across_deltas() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ToolRoundsStreaming(1),
            ..MockConfig::default()
        });
        with_account(&core);
        with_echo_tool(&core);

        let (tx, mut rx_events) = tokio::sync::mpsc::unbounded_channel();
        let result = core
            .runtime()
            .block_on(core.chat_stream("use the tool".into(), MODEL.into(), None, tx))
            .expect("streaming tool turn succeeds");

        assert_eq!(result.content, TOOL_FINAL_CONTENT);
        assert_eq!(mock.chat_hits(), 2);

        // The tool round is an invisible pause: the caller only ever sees the
        // final round's deltas (the tool round emitted no content).
        let mut streamed = String::new();
        while let Ok(ev) = rx_events.try_recv() {
            if let ChatStreamEvent::ContentDelta(d) = ev {
                streamed.push_str(&d);
            }
        }
        assert_eq!(streamed, TOOL_FINAL_CONTENT);

        let actions = core
            .runtime()
            .block_on(core.test_space_actions(result.space_id.clone()))
            .expect("raw actions");
        let kinds: Vec<&str> = actions.iter().map(|a| a.action_type.as_str()).collect();
        assert_eq!(
            kinds,
            vec!["user_input", "tool_call", "tool_result", "inference"]
        );
        // The name and arguments were reassembled from their pieces.
        assert_eq!(actions[1].blocks[0].tool_name.as_deref(), Some(TOOL_NAME));
        assert_eq!(
            actions[1].blocks[0].data.as_deref(),
            Some(r#"{"text":"round-1"}"#)
        );
        assert_eq!(
            actions[2].blocks[0].text_content.as_deref(),
            Some(tool_result_text(1).as_str())
        );
    });
}

/// A model that keeps asking for tools hits the round cap. The turn ends with
/// a typed `ToolLoop` error wrapped with the space id — never a silently
/// truncated answer — and every round it did run stays persisted.
#[test]
fn round_cap_ends_the_turn_honestly_with_the_rounds_persisted() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            // Never stops asking.
            chat: ChatBehavior::ToolRoundsBlocking(u64::MAX),
            ..MockConfig::default()
        });
        with_account(&core);
        with_echo_tool(&core);
        let mut rx = core.subscribe_changes();

        let err = core
            .runtime()
            .block_on(core.chat("loop forever".into(), MODEL.into(), None))
            .expect_err("the round cap must fail the turn");

        let space_id = only_space(&core);
        assert!(
            matches!(err, AppError::ToolLoop { .. }),
            "expected a typed ToolLoop error, got {err:?}"
        );

        // Exactly the cap's worth of model requests, no more.
        assert_eq!(mock.chat_hits(), eidola_app_core::MAX_TURN_ROUNDS as u64);

        let actions = core
            .runtime()
            .block_on(core.test_space_actions(space_id.clone()))
            .expect("raw actions");
        let kinds: Vec<&str> = actions.iter().map(|a| a.action_type.as_str()).collect();
        // The post, then (cap - 1) executed rounds, then the capped round's
        // tool_call — whose tools were deliberately NOT executed, because their
        // results could never be sent.
        let mut expected = vec!["user_input"];
        for _ in 1..eidola_app_core::MAX_TURN_ROUNDS {
            expected.push("tool_call");
            expected.push("tool_result");
        }
        expected.push("tool_call");
        assert_eq!(kinds, expected);
        assert!(
            !kinds.contains(&"inference"),
            "no answer was produced, so no inference may be persisted"
        );

        let changes = drain(&mut rx);
        assert!(
            changes.contains(&Change::Space(space_id)),
            "got {changes:?}"
        );
        assert!(changes.contains(&Change::Record), "got {changes:?}");
    });
}

/// **A settled hold announces itself even when the turn then fails.**
///
/// Settlement is a durable commit — the credential leaves `spending` the
/// instant its successor is written — and the crate's rule is that every
/// durable commit emits. The place that is easy to get wrong is the
/// last-chance settlement inside `begin_next_round`: it commits, and then the
/// budget check right below it can end the turn. A caller-side emission would
/// never run, and every subscriber would go on showing a credential as
/// spending that has in fact been spent, until something else refreshed it.
/// So the emission belongs to the write, not to any caller.
///
/// The fixture is a **transient** settlement failure: round 1's own recovery
/// 500s (leaving the hold unsettled), `begin_next_round`'s retry succeeds, and
/// the budget then binds — commit, then failure, in that order.
#[test]
fn a_settlement_that_lands_before_a_failed_round_still_emits_wallet() {
    run(|| {
        let (_mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ToolRoundsBlocking(u64::MAX),
            // Round 1's in-round recovery fails; the next attempt — which is
            // `begin_next_round`'s — succeeds.
            refund: RefundMode::FailFirst(1),
            ..MockConfig::default()
        });
        with_account(&core);
        with_echo_tool(&core);

        // Round 1's exact hold, so the budget admits it and refuses round 2.
        core.runtime()
            .block_on(core.test_chat_with_budget("budget me".into(), MODEL.into(), None, i64::MAX))
            .expect_err("the probe hits the round cap");
        let probe_space = only_space(&core);
        let round1 = core
            .runtime()
            .block_on(core.test_space_actions(probe_space))
            .expect("raw actions")
            .into_iter()
            .find(|a| a.action_type == eidola_app_core::ActionType::ToolCall)
            .and_then(|a| a.credits_consumed)
            .expect("round 1 recorded its hold");

        let mut rx = core.subscribe_changes();
        let err = core
            .runtime()
            .block_on(core.test_chat_with_budget("budget me".into(), MODEL.into(), None, round1))
            .expect_err("round 2 must exceed the budget");
        assert!(
            matches!(err, AppError::Credential { .. }),
            "the budget refusal, not a settlement refusal: {err:?}"
        );

        // Exactly one hold was acquired (round 1's — the turn died before
        // round 2's), so a single `Wallet` would be the spend-start alone.
        // The second is the settlement that landed just before the refusal.
        let wallets = drain(&mut rx)
            .into_iter()
            .filter(|c| matches!(c, Change::Wallet(_)))
            .count();
        assert_eq!(
            wallets, 2,
            "spend start, then the successor credential's commit"
        );

        // And the durable half agrees: nothing is left holding.
        let lifecycle = core
            .runtime()
            .block_on(core.wallet_lifecycle("eidola"))
            .expect("lifecycle");
        assert!(
            lifecycle.iter().all(|c| c.state != "spending"),
            "the retried settlement really did land; got {lifecycle:?}"
        );
    });
}

/// The per-turn `budget` is checked **per round**: round 1 fits, round 2's
/// estimate over the grown messages array does not. The turn fails with a
/// typed error and round 1 stays durable.
#[test]
fn budget_exceeded_mid_loop_fails_with_the_first_round_persisted() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ToolRoundsBlocking(u64::MAX),
            ..MockConfig::default()
        });
        with_account(&core);
        with_echo_tool(&core);
        let mut rx = core.subscribe_changes();

        // Find round 1's exact estimate by running an unbudgeted single-round
        // turn against the same mock pricing, then budget exactly that: round 1
        // fits, round 2 (a strictly longer messages array) cannot.
        core.runtime()
            .block_on(core.test_chat_with_budget("budget me".into(), MODEL.into(), None, i64::MAX))
            .expect_err("the probe also hits the cap eventually");
        let probe_space = only_space(&core);
        let round1 = core
            .runtime()
            .block_on(core.test_space_actions(probe_space))
            .expect("raw actions")
            .into_iter()
            .find(|a| a.action_type == eidola_app_core::ActionType::ToolCall)
            .and_then(|a| a.credits_consumed)
            .expect("round 1 recorded its hold");

        let hits_before = mock.chat_hits();
        drain(&mut rx);

        let err = core
            .runtime()
            .block_on(core.test_chat_with_budget("budget me".into(), MODEL.into(), None, round1))
            .expect_err("round 2 must exceed the budget");
        // The probe above left a space of its own, so this is the newer one.
        let space_id = latest_space(&core);
        let message = err.to_string();
        assert!(
            matches!(err, AppError::Credential { .. }),
            "expected the budget refusal, got {err:?}"
        );
        assert!(message.contains("budget"), "got {message}");

        // Only round 1 was sent; the budget stopped round 2 before the wire.
        assert_eq!(mock.chat_hits(), hits_before + 1);

        let actions = core
            .runtime()
            .block_on(core.test_space_actions(space_id.clone()))
            .expect("raw actions");
        let kinds: Vec<&str> = actions.iter().map(|a| a.action_type.as_str()).collect();
        assert_eq!(
            kinds,
            vec!["user_input", "tool_call", "tool_result"],
            "the round that did run is durable"
        );

        let changes = drain(&mut rx);
        assert!(
            changes.contains(&Change::Space(space_id)),
            "got {changes:?}"
        );
        assert!(changes.contains(&Change::Record), "got {changes:?}");
    });
}

/// A tool call with no `id` is structurally unusable — there is nothing to
/// execute and nothing that can be written as a `tool_use` block (the schema
/// requires the id). The turn fails honestly, records the raw exchange, and
/// does not panic.
#[test]
fn structurally_malformed_tool_call_fails_the_turn_honestly() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ToolCallMalformed,
            ..MockConfig::default()
        });
        external_backend(&core, &mock.base_url);
        with_echo_tool(&core);
        let mut rx = core.subscribe_changes();

        let err = core
            .runtime()
            .block_on(core.chat("break it".into(), EXTERNAL_MODEL.into(), None))
            .expect_err("a malformed tool call must fail the turn");
        let space_id = only_space(&core);
        assert!(
            matches!(err, AppError::ToolLoop { .. }),
            "expected a typed ToolLoop error, got {err:?}"
        );
        assert_eq!(mock.chat_hits(), 1, "the loop stops at the bad round");

        // No action could be written, but the raw exchange is still in the
        // Record (attached to no action).
        let actions = core
            .runtime()
            .block_on(core.test_space_actions(space_id.clone()))
            .expect("raw actions");
        let kinds: Vec<&str> = actions.iter().map(|a| a.action_type.as_str()).collect();
        assert_eq!(kinds, vec!["user_input"]);

        let requests = core
            .runtime()
            .block_on(core.list_requests(10, 0))
            .expect("requests");
        assert_eq!(
            requests
                .iter()
                .filter(|r| r.path == "/v1/chat/completions")
                .count(),
            1,
            "the unusable round's raw exchange is recorded (attached to no action, \
             since only the post exists)"
        );
        let rows = completion_rows(&core);
        assert_eq!(
            rows[0].error.as_deref(),
            Some(err.to_string().as_str()),
            "with why it was refused: the upstream's `200` does not say"
        );

        let changes = drain(&mut rx);
        assert!(
            changes.contains(&Change::Space(space_id)),
            "got {changes:?}"
        );
        assert!(changes.contains(&Change::Record), "got {changes:?}");
    });
}

/// Ask `prompt` of `model` in `space`.
fn ask(
    core: &AppCore,
    prompt: &str,
    model: &str,
    space: Option<String>,
) -> Result<eidola_app_core::ChatResult, AppError> {
    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
    core.runtime()
        .block_on(core.chat_stream(prompt.into(), model.into(), space, tx))
}

/// A tool that counts its runs, so a test can tell a call that ran from one
/// that was refused.
struct CountingTool(std::sync::Arc<std::sync::atomic::AtomicUsize>);

impl eidola_app_core::tools::Tool for CountingTool {
    fn name(&self) -> &str {
        "count"
    }
    fn description(&self) -> &str {
        "Count a call."
    }
    fn parameters(&self) -> serde_json::Value {
        serde_json::json!({"type": "object", "properties": {}})
    }
    fn call<'a>(&'a self, _arguments: serde_json::Value) -> eidola_app_core::tools::ToolFuture<'a> {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Box::pin(async { Ok("counted".to_string()) })
    }
}

/// A round may request at most `tools::MAX_CALLS_PER_ROUND` calls. One more —
/// a compact reply far under the response ceiling — fails the turn before any
/// call runs or is persisted, recording the exchange as any structurally
/// unusable round is; a round at the cap runs every call.
#[test]
fn a_round_past_the_tool_call_cap_runs_and_persists_nothing() {
    use eidola_app_core::tools::MAX_CALLS_PER_ROUND;
    for calls in [MAX_CALLS_PER_ROUND + 1, MAX_CALLS_PER_ROUND] {
        run(move || {
            let script = chat_harness::tool_script();
            let (mock, core, _dir) = setup(MockConfig {
                chat: ChatBehavior::ToolScript,
                tool_script: script.clone(),
                ..MockConfig::default()
            });
            with_account(&core);
            let runs = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
            core.register_tool(std::sync::Arc::new(CountingTool(runs.clone())))
                .expect("not a reserved name");
            *script.lock().unwrap() = vec![("count".to_string(), "{}".to_string()); calls];
            let mut rx = core.subscribe_changes();

            let result = ask(&core, "count them", MODEL, None);
            let space_id = only_space(&core);
            let actions = core
                .runtime()
                .block_on(core.test_space_actions(space_id.clone()))
                .expect("raw actions");
            let kinds: Vec<&str> = actions.iter().map(|a| a.action_type.as_str()).collect();
            let ran = runs.load(std::sync::atomic::Ordering::SeqCst);

            if calls > MAX_CALLS_PER_ROUND {
                let err = result.expect_err("a round past the cap fails the turn");
                assert!(matches!(err, AppError::ToolLoop { .. }), "{err:?}");
                assert_eq!(ran, 0, "no call runs");
                assert_eq!(mock.chat_hits(), 1);
                assert_eq!(kinds, vec!["user_input"]);
                let requests = core
                    .runtime()
                    .block_on(core.list_requests(10, 0))
                    .expect("requests");
                assert_eq!(
                    requests
                        .iter()
                        .filter(|r| r.path == chat_harness::items::PATH)
                        .count(),
                    1,
                    "the refused round's exchange is recorded"
                );
                assert_eq!(
                    completion_rows(&core)[0].error.as_deref(),
                    Some(err.to_string().as_str()),
                    "with the refusal as its error"
                );
                let changes = drain(&mut rx);
                assert!(changes.contains(&Change::Space(space_id)), "{changes:?}");
                assert!(changes.contains(&Change::Record), "{changes:?}");
            } else {
                let result = result.expect("a round at the cap is an ordinary round");
                assert_eq!(result.content, TOOL_FINAL_CONTENT);
                assert_eq!(ran, calls, "every call runs");
                assert_eq!(
                    kinds,
                    vec!["user_input", "tool_call", "tool_result", "inference"]
                );
                let results = &actions[2].blocks;
                assert_eq!(results.len(), calls);
                assert!(
                    results
                        .iter()
                        .all(|b| b.text_content.as_deref() == Some("counted"))
                );
            }
        });
    }
}

/// Reads of a post longer than one tool result may hold are each cut, with a
/// notice the model reads, and a round of many such reads stops running them
/// once its results reach the round's budget: what the round keeps — in the
/// next request and in the profile — is bounded however many reads a compact
/// reply asks for.
#[test]
fn repeated_reads_of_a_long_post_stay_within_the_rounds_budget() {
    use eidola_app_core::tools::{RESULT_MAX_BYTES, ROUND_RESULT_BUDGET_BYTES};
    run(move || {
        let script = chat_harness::tool_script();
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ToolScript,
            tool_script: script.clone(),
            ..MockConfig::default()
        });
        external_backend(&core, &mock.base_url);
        let model = "qwen3-8b@ext";

        // A long post, and two replies to it, so the space branches and
        // the navigation tools attach. Saved, not asked: no request yet.
        let long_post = "The tide rises and falls. ".repeat((RESULT_MAX_BYTES + (64 << 10)) / 26);
        let root = core
            .runtime()
            .block_on(core.post(long_post.clone(), None))
            .expect("long post");
        let space = root.space_id.clone();
        let root_action = root.action_id.clone();
        let handle = eidola_app_core::post_handle(&root.item_id);
        for reply in ["One branch.", "Another branch."] {
            core.runtime()
                .block_on(core.post_reply(
                    reply.into(),
                    Some(space.clone()),
                    Some(root_action.clone()),
                ))
                .expect("branch reply");
        }

        let reads = 12;
        *script.lock().unwrap() = vec![
            (
                "read_post".to_string(),
                serde_json::json!({ "handle": handle }).to_string(),
            );
            reads
        ];
        let result = ask(&core, "Read it again.", model, Some(space.clone()))
            .expect("a budgeted round is an ordinary round");
        assert_eq!(result.content, TOOL_FINAL_CONTENT);

        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 2, "one tool round");
        let replayed: Vec<String> = flat_messages(&bodies[1])
            .into_iter()
            .filter(|(role, _)| role == "tool")
            .map(|(_, c)| c)
            .collect();
        let actions = core
            .runtime()
            .block_on(core.test_space_actions(space.clone()))
            .expect("raw actions");
        let stored: Vec<String> = actions
            .iter()
            .find(|a| a.action_type == eidola_app_core::ActionType::ToolResult)
            .expect("a tool_result action")
            .blocks
            .iter()
            .map(|b| b.text_content.clone().unwrap_or_default())
            .collect();
        assert_eq!(replayed, stored, "one bounded set");
        assert_eq!(stored.len(), reads, "every call is answered");

        let read = stored
            .iter()
            .take_while(|r| !r.starts_with("error: not run"))
            .count();
        assert!(
            (1..reads).contains(&read),
            "the budget stops the round partway, after {read}"
        );
        for r in &stored[..read] {
            assert!(r.len() <= RESULT_MAX_BYTES, "{}", r.len());
            assert!(r.starts_with(&format!("#{handle} · ")), "the post, cut");
            assert!(
                r.contains(&format!(
                    "[Result truncated: only the first {} of its ",
                    r.find("\n\n[Result truncated").unwrap()
                )),
                "a cut result says so"
            );
        }
        for r in &stored[read..] {
            assert!(r.starts_with("error: not run"), "{r}");
            assert!(r.len() < 512, "a refusal is short");
        }
        let total: usize = stored.iter().map(String::len).sum();
        assert!(
            total <= ROUND_RESULT_BUDGET_BYTES + reads * 512,
            "{total} bytes kept for {reads} reads"
        );
    });
}

/// Arguments that aren't valid JSON are a *model* mistake, not a turn failure:
/// the loop reports the parse error back as the tool result and carries on, so
/// the model can correct itself on the next round.
#[test]
fn invalid_tool_arguments_are_reported_back_to_the_model() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ToolCallBadArguments,
            ..MockConfig::default()
        });
        with_account(&core);
        with_echo_tool(&core);

        let result = core
            .runtime()
            .block_on(core.chat("bad args".into(), MODEL.into(), None))
            .expect("the turn survives a model argument mistake");
        assert_eq!(result.content, TOOL_FINAL_CONTENT);
        assert_eq!(mock.chat_hits(), 2);

        let actions = core
            .runtime()
            .block_on(core.test_space_actions(result.space_id.clone()))
            .expect("raw actions");
        let tool_result = actions
            .iter()
            .find(|a| a.action_type == eidola_app_core::ActionType::ToolResult)
            .expect("a tool_result action");
        // The failure is visible in the trail…
        assert_eq!(tool_result.status, eidola_app_core::ActionStatus::Error);
        let text = tool_result.blocks[0]
            .text_content
            .clone()
            .unwrap_or_default();
        assert!(
            text.starts_with("error: arguments are not valid JSON"),
            "got {text}"
        );
        // …and it is exactly what the model was shown.
        let bodies = mock.chat_bodies();
        let msgs = bodies[1]["messages"].as_array().expect("messages");
        assert_eq!(msgs[msgs.len() - 1]["content"], text);
    });
}

/// An unknown tool name is likewise a model mistake, reported as a tool error
/// rather than failing the turn — this is the path a registry-mismatch takes.
#[test]
fn unknown_tool_name_is_reported_back_to_the_model() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ToolRoundsBlocking(1),
            ..MockConfig::default()
        });
        with_account(&core);
        // Deliberately register nothing… but then the request would carry no
        // `tools` and the mock would still call one. That is exactly the
        // registry-mismatch case: a model calling a tool we don't have.
        let result = core
            .runtime()
            .block_on(core.chat("call something".into(), MODEL.into(), None))
            .expect("the turn survives an unknown tool");
        assert_eq!(result.content, TOOL_FINAL_CONTENT);
        assert_eq!(mock.chat_hits(), 2);

        let bodies = mock.chat_bodies();
        assert!(bodies[0].get("tools").is_none());
        let msgs = bodies[1]["messages"].as_array().expect("messages");
        let last = msgs[msgs.len() - 1]["content"].as_str().unwrap_or_default();
        assert!(last.starts_with("error: unknown tool `echo`"), "got {last}");
    });
}

/// **First-person traces.** A later turn of the *same* participant
/// reads its own prior tool rounds back, inline where they happened — between
/// the post that prompted them and the answer they produced — in the wire shape
/// the model emitted them in: an `assistant` message with `content: null` and
/// its `tool_calls`, then one `tool` message per result.
///
/// (The other half of the rule — that another participant's traces never
/// appear — is `another_participants_traces_never_reach_this_turn` in
/// `tests/participants_orchestration.rs`, which needs two agents.)
#[test]
fn a_later_turn_replays_its_own_tool_rounds_inline() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ToolRoundsBlocking(1),
            ..MockConfig::default()
        });
        with_account(&core);
        with_echo_tool(&core);

        let first = core
            .runtime()
            .block_on(core.chat("use the tool".into(), MODEL.into(), None))
            .expect("first turn succeeds");
        // Rounds 1-2 are the first turn; the mock answers plainly from here on
        // (its scripted tool round is spent).
        core.runtime()
            .block_on(core.chat(
                "and now?".into(),
                MODEL.into(),
                Some(first.space_id.clone()),
            ))
            .expect("second turn succeeds");

        let bodies = mock.chat_bodies();
        let last = bodies.last().expect("a third request");
        let msgs = last["messages"].as_array().expect("messages");
        let roles: Vec<&str> = msgs
            .iter()
            .map(|m| m["role"].as_str().unwrap_or_default())
            .collect();
        assert_eq!(
            roles,
            vec!["system", "user", "assistant", "tool", "assistant", "user"],
            "the round sits between the post it answered and the answer it produced"
        );

        // The replayed call: canonical OpenAI shape, carrying the persisted
        // id, name and raw arguments.
        assert_eq!(msgs[2]["content"], serde_json::Value::Null);
        let calls = msgs[2]["tool_calls"].as_array().expect("tool_calls");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["id"], tool_call_id(1));
        assert_eq!(calls[0]["type"], "function");
        assert_eq!(calls[0]["function"]["name"], TOOL_NAME);
        assert_eq!(calls[0]["function"]["arguments"], r#"{"text":"round-1"}"#);

        // The replayed result: raw, keyed by call id — a tool result is not a
        // post and wears no header.
        assert_eq!(msgs[3]["tool_call_id"], tool_call_id(1));
        assert_eq!(msgs[3]["content"], tool_result_text(1));

        // The answer the round produced follows it, as an ordinary headed post.
        let answer_item = item_id_of(&core, &first.space_id, TOOL_FINAL_CONTENT);
        let stamps = Stamps::of(&core, &first.space_id);
        assert_eq!(
            msgs[4]["content"],
            stamps.headed(&answer_item, DEFAULT_AGENT_LABEL, TOOL_FINAL_CONTENT)
        );

        // Exactly once — a trace is attributed to the turn that produced it,
        // not re-emitted by every later turn that replayed it.
        assert_eq!(
            msgs.iter()
                .filter(|m| m.get("tool_calls").is_some())
                .count(),
            1
        );
    });
}

/// The trunk of one participant's branch is **append-only**, byte for byte:
/// every request's `messages` array is a literal prefix of every later one's,
/// tool rounds included. That is the no-elision invariant — traces stay inline
/// where they happened until an explicit consolidation event, so nothing above
/// the tail ever moves and an upstream prefix cache keeps its whole hit.
#[test]
fn a_participants_trunk_is_append_only_across_turns() {
    run(|| {
        let script = chat_harness::tool_script();
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ToolScript,
            tool_script: script.clone(),
            ..MockConfig::default()
        });
        with_account(&core);
        with_echo_tool(&core);

        // Three turns, the first two with a tool round each (the script is
        // consumed by the next request, so it is refilled per turn).
        *script.lock().unwrap() = vec![(TOOL_NAME.to_string(), r#"{"text":"first"}"#.to_string())];
        let first = core
            .runtime()
            .block_on(core.chat("use the tool".into(), MODEL.into(), None))
            .expect("turn 1");
        let space = first.space_id.clone();

        *script.lock().unwrap() = vec![(TOOL_NAME.to_string(), r#"{"text":"second"}"#.to_string())];
        core.runtime()
            .block_on(core.chat("again".into(), MODEL.into(), Some(space.clone())))
            .expect("turn 2");

        core.runtime()
            .block_on(core.chat("and now?".into(), MODEL.into(), Some(space.clone())))
            .expect("turn 3");

        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 5, "two 2-round turns and one plain turn");

        // Compare serialized messages: an explicit byte statement, not a
        // structural one.
        let serialized = |body: &serde_json::Value| -> Vec<String> {
            body["messages"]
                .as_array()
                .expect("messages")
                .iter()
                .map(|m| m.to_string())
                .collect()
        };
        let arrays: Vec<Vec<String>> = bodies.iter().map(serialized).collect();
        for (i, window) in arrays.windows(2).enumerate() {
            let (earlier, later) = (&window[0], &window[1]);
            assert!(
                later.len() >= earlier.len(),
                "request {} shrank the context: {} → {}",
                i + 1,
                earlier.len(),
                later.len()
            );
            assert_eq!(
                &later[..earlier.len()],
                &earlier[..],
                "request {} moved a byte of the trunk",
                i + 1
            );
        }
        // And the traces really are in there (the invariant would hold
        // vacuously otherwise).
        let last = arrays.last().expect("a last request");
        assert_eq!(
            last.iter()
                .filter(|m| m.contains(r#""tool_calls""#))
                .count(),
            2,
            "both prior rounds are still inline: {last:#?}"
        );
    });
}

/// **A round's narration goes back with its calls**: the
/// text the model wrote beside a tool call — as persisted, so a mimicked
/// header line is already gone — is the `content` of the round's `assistant`
/// message in the follow-up request, and the same bytes come back when a later
/// turn replays the round. Its reasoning is persisted as `thinking`, goes back
/// with the round for the rest of the turn, and in no later one.
#[test]
fn a_tool_rounds_narration_is_replayed_with_its_calls() {
    use chat_harness::{MIMICKED_HEADER, NARRATION, NARRATION_REASONING};
    run(move || {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::NarratedToolRound,
            ..MockConfig::default()
        });
        with_account(&core);
        with_echo_tool(&core);
        let ask = |prompt: &str, space: Option<String>| {
            let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
            core.runtime().block_on(async {
                let drain = async { while rx.recv().await.is_some() {} };
                let (result, ()) = tokio::join!(
                    core.chat_stream(prompt.into(), MODEL.into(), space, tx),
                    drain,
                );
                result
            })
        };
        let first = ask("use the tool", None).expect("the tool turn");
        assert_eq!(first.content, TOOL_FINAL_CONTENT);
        ask("and now?", Some(first.space_id.clone())).expect("the next turn");

        // Persisted: reasoning as `thinking`, the stripped narration as
        // `text`, then the call.
        let actions = core
            .runtime()
            .block_on(core.test_space_actions(first.space_id.clone()))
            .expect("raw actions");
        let call = actions
            .iter()
            .find(|a| a.action_type == eidola_app_core::ActionType::ToolCall)
            .expect("the round");
        let blocks: Vec<(&str, Option<&str>)> = call
            .blocks
            .iter()
            .map(|b| (b.block_type.as_str(), b.text_content.as_deref()))
            .collect();
        assert_eq!(
            blocks,
            vec![
                ("thinking", Some(NARRATION_REASONING)),
                ("text", Some(NARRATION)),
                ("tool_use", None),
            ]
        );

        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 3, "the round, its follow-up, the next turn");
        let messages = |i: usize| bodies[i]["messages"].as_array().unwrap().clone();

        // Live: the follow-up carries the narration beside the call.
        let follow_up = messages(1);
        let round = &follow_up[follow_up.len() - 2];
        assert_eq!(round["role"], "assistant");
        assert_eq!(round["content"], NARRATION);
        assert_eq!(round["tool_calls"][0]["id"], tool_call_id(1));
        let keys: Vec<&str> = round
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(round["reasoning_content"], NARRATION_REASONING);
        assert_eq!(keys.len(), 4, "{round}");

        // Replay: the same bytes, in place, but for the reasoning.
        let next = messages(2);
        assert!(next.len() > follow_up.len());
        let mut replayed = follow_up.clone();
        replayed[follow_up.len() - 2]
            .as_object_mut()
            .unwrap()
            .remove("reasoning_content");
        assert_eq!(&next[..follow_up.len()], replayed.as_slice());
        assert!(!bodies[2].to_string().contains(NARRATION_REASONING));

        // The mimicked header never leaves the profile.
        for body in &bodies[1..] {
            let text = body.to_string();
            assert!(!text.contains(MIMICKED_HEADER), "{text}");
        }
    });
}

/// **No other backend is sent a round's reasoning**: one that does not know
/// the member that would carry it may refuse the request.
#[test]
fn an_external_backend_is_never_sent_reasoning() {
    use chat_harness::{NARRATION, NARRATION_REASONING};
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::NarratedToolRound,
            ..MockConfig::default()
        });
        with_echo_tool(&core);
        external_backend(&core, &mock.base_url);
        core.runtime()
            .block_on(core.chat("use the tool".into(), "qwen3-8b@ext".into(), None))
            .expect("the tool turn");
        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 2, "the round and its follow-up");
        let follow_up = bodies[1].to_string();
        assert!(follow_up.contains(NARRATION), "{follow_up}");
        assert!(!follow_up.contains(NARRATION_REASONING), "{follow_up}");
        assert!(!follow_up.contains("reasoning"), "{follow_up}");
    });
}

/// **Nothing after `[DONE]` is added to an external backend's answer**, though
/// it came in the same read.
#[test]
fn an_external_backends_answer_ends_where_its_stream_says() {
    use chat_harness::{STREAM_CONTENT, StreamEnd};
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::StreamingMetadataThen(StreamEnd::DoneThenEvent),
            ..MockConfig::default()
        });
        external_backend(&core, &mock.base_url);
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let answer = core
            .runtime()
            .block_on(core.chat_stream("hi".into(), EXTERNAL_MODEL.into(), None, tx))
            .expect("a whole answer");
        assert_eq!(answer.content, STREAM_CONTENT);
        let mut shown = String::new();
        while let Ok(event) = rx.try_recv() {
            if let ChatStreamEvent::ContentDelta(text) = event {
                shown.push_str(&text);
            }
        }
        assert_eq!(shown, STREAM_CONTENT);
    });
}

/// What each request's assistant messages reason, in order.
fn reasonings(bodies: &[serde_json::Value]) -> Vec<Vec<String>> {
    bodies
        .iter()
        .map(|body| {
            let messages = body["messages"].as_array().unwrap().iter();
            messages
                .filter(|m| m["role"] == "assistant")
                .filter_map(|m| Some(m.get("reasoning_content")?.as_str()?.to_string()))
                .collect()
        })
        .collect()
}

/// **An on-device model is given its own reasoning back for the rest of the
/// turn**, each round's on the message that made its call, in order; the next
/// turn is sent none of it, by this participant or any other.
#[test]
fn an_on_device_model_is_given_its_reasoning_back_within_the_turn() {
    use chat_harness::round_reasoning;
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ReasonedToolRounds(&[500, 1_200]),
            ..MockConfig::default()
        });
        with_echo_tool(&core);
        chat_harness::local_engine(&core, "engine", mock.port());
        let ask = |model: &str, space| {
            core.runtime()
                .block_on(core.chat("use the tool".into(), model.into(), space))
                .expect("the turn")
        };
        let first = ask("engine@local", None);
        chat_harness::local_engine(&core, "other", mock.port());
        ask("engine@local", Some(first.space_id.clone()));
        ask("other@local", Some(first.space_id));

        let bodies = mock.chat_bodies();
        let (one, two) = (round_reasoning(1), round_reasoning(2));
        assert_eq!(
            reasonings(&bodies),
            [
                vec![],
                vec![one.clone()],
                vec![one.clone(), two],
                vec![],
                vec![]
            ]
        );
        assert!(!bodies[3].to_string().contains("thought"));
        assert!(!bodies[4].to_string().contains("thought"));
        let messages = bodies[1]["messages"].as_array().unwrap();
        let round = &messages[messages.len() - 2];
        assert_eq!(round["reasoning_content"], one);
        assert_eq!(round["tool_calls"][0]["id"], tool_call_id(1));
    });
}

/// **Reasoning gives way to what has to fit**: where a turn on an on-device
/// model comes near the end of its window, its earliest reasoning is left out,
/// for the rest of the turn, and the turn goes on. All of it is still kept as
/// the round's own.
#[test]
fn reasoning_that_does_not_fit_an_on_device_window_is_left_out_earliest_first() {
    use chat_harness::round_reasoning;
    run(|| {
        let run_with = |window: u32| {
            let (mock, core, _dir) = setup(MockConfig {
                // A quarter of 8,192 is the answer's: 6,144 are left.
                chat: ChatBehavior::ReasonedToolRounds(&[500, 5_700, 2_000]),
                ..MockConfig::default()
            });
            with_echo_tool(&core);
            chat_harness::local_engine(&core, "engine", mock.port());
            core.test_set_local_context("engine", window);
            let result = core
                .runtime()
                .block_on(core.chat("use the tool".into(), "engine@local".into(), None))
                .expect("the turn goes on");
            assert_eq!(result.content, TOOL_FINAL_CONTENT);
            let kept = core
                .runtime()
                .block_on(core.test_space_actions(result.space_id))
                .expect("raw actions")
                .iter()
                .flat_map(|a| &a.blocks)
                .filter(|b| b.block_type == "thinking")
                .count();
            assert_eq!(kept, 3);
            let bodies = mock.chat_bodies();
            // Every call goes back with its own members wherever it has moved.
            let last = bodies[3]["messages"].as_array().unwrap();
            let calls: Vec<&serde_json::Value> = last
                .iter()
                .filter_map(|m| m.get("tool_calls"))
                .map(|calls| &calls[0]["id"])
                .collect();
            assert_eq!(
                calls,
                [&tool_call_id(1), &tool_call_id(2), &tool_call_id(3)]
            );
            reasonings(&bodies)
        };
        let thought = round_reasoning;
        assert_eq!(
            run_with(16_384)[1..],
            [
                vec![thought(1)],
                vec![thought(1), thought(2)],
                vec![thought(1), thought(2), thought(3)],
            ]
        );
        assert_eq!(
            run_with(8_192)[1..],
            [
                vec![thought(1)],
                vec![thought(2)],
                vec![thought(2), thought(3)],
            ]
        );
        assert_eq!(
            run_with(1_024)[1..],
            [vec![], vec![], vec![]] as [Vec<String>; 3]
        );
    });
}

/// An on-device answer may take half of its engine's window, and no more than
/// 32,768 tokens.
#[test]
fn an_on_device_answers_ceiling_follows_its_window() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig::default());
        chat_harness::local_engine(&core, "engine", mock.port());
        for (window, ceiling) in [(8_192, 4_096), (2_048, 1_024), (262_144, 32_768)] {
            core.test_set_local_context("engine", window);
            core.runtime()
                .block_on(core.chat("hi".into(), "engine@local".into(), None))
                .expect("the turn");
            let bodies = mock.chat_bodies();
            assert_eq!(bodies.last().unwrap()["max_completion_tokens"], ceiling);
        }
    });
}

/// A turn that ended on a trace (the round cap) leaves a `tool_result` as the
/// literal newest action in the space. The next post must still continue the
/// **thread**, not hang off that trace — `db::last_action_in_space` returns the
/// last *post*, so the space keeps one root instead of silently growing a
/// second.
#[test]
fn a_post_after_a_trace_ending_turn_threads_under_the_last_post() {
    run(|| {
        let (_mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ToolRoundsBlocking(u64::MAX),
            ..MockConfig::default()
        });
        with_account(&core);
        with_echo_tool(&core);

        core.runtime()
            .block_on(core.chat("loop forever".into(), MODEL.into(), None))
            .expect_err("the round cap fails the turn");
        let space_id = only_space(&core);

        core.runtime()
            .block_on(core.post("still there?".into(), Some(space_id.clone())))
            .expect("a follow-up post");

        let actions = core
            .runtime()
            .block_on(core.test_space_actions(space_id.clone()))
            .expect("raw actions");
        let first_post = actions
            .iter()
            .find(|a| a.action_type == eidola_app_core::ActionType::UserInput)
            .expect("the original post");
        let follow_up = actions
            .iter()
            .rfind(|a| a.action_type == eidola_app_core::ActionType::UserInput)
            .expect("the follow-up post");
        assert_ne!(first_post.id, follow_up.id);
        assert_eq!(
            follow_up.reply_to.as_deref(),
            Some(first_post.id.as_str()),
            "the follow-up continues the thread, not the abandoned trace"
        );

        // One thread, two posts — the trace stays invisible.
        let tree = core
            .runtime()
            .block_on(core.get_space_tree(space_id))
            .expect("tree");
        let kinds: Vec<&str> = tree.iter().map(|n| n.action_type.as_str()).collect();
        assert_eq!(kinds, vec!["user_input", "user_input"]);
        assert!(tree.iter().all(|n| !n.is_branch));
    });
}

/// A `tool_calls` value that is present and non-null but **not an array** is
/// structurally unusable — there is nothing to execute and nothing that can be
/// written as a `tool_use` block. It must take the same honest `ToolLoop` exit
/// as a call with no id, never be read as "the model requested no tools" and
/// persisted as a successful (empty) answer.
#[test]
fn non_array_tool_calls_fails_the_turn_rather_than_answering_empty() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ToolCallsNotAnArray,
            ..MockConfig::default()
        });
        external_backend(&core, &mock.base_url);
        with_echo_tool(&core);
        let mut rx = core.subscribe_changes();

        let err = core
            .runtime()
            .block_on(core.chat("break it".into(), EXTERNAL_MODEL.into(), None))
            .expect_err("a non-array tool_calls must fail the turn");
        let space_id = only_space(&core);
        assert!(
            matches!(err, AppError::ToolLoop { .. }),
            "expected a typed ToolLoop error, got {err:?}"
        );
        assert_eq!(mock.chat_hits(), 1);

        // Critically: no `inference` was persisted. The bug this pins would
        // have committed an empty answer as a successful turn.
        let actions = core
            .runtime()
            .block_on(core.test_space_actions(space_id.clone()))
            .expect("raw actions");
        let kinds: Vec<&str> = actions.iter().map(|a| a.action_type.as_str()).collect();
        assert_eq!(kinds, vec!["user_input"]);

        let changes = drain(&mut rx);
        assert!(
            changes.contains(&Change::Space(space_id)),
            "got {changes:?}"
        );
        assert!(changes.contains(&Change::Record), "got {changes:?}");
    });
}

/// A `delta.tool_calls` that is present and non-null but
/// not an array takes the same exit as one whose entries are unusable.
#[test]
fn non_array_streamed_tool_calls_fails_the_turn() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ToolCallsNotAnArrayStreaming,
            ..MockConfig::default()
        });
        external_backend(&core, &mock.base_url);
        with_echo_tool(&core);
        let mut rx = core.subscribe_changes();

        let (tx, _rx_events) = tokio::sync::mpsc::unbounded_channel();
        let err = core
            .runtime()
            .block_on(core.chat_stream("break it".into(), EXTERNAL_MODEL.into(), None, tx))
            .expect_err("a non-array delta.tool_calls must fail the turn");
        let space_id = only_space(&core);
        assert!(
            matches!(err, AppError::ToolLoop { .. }),
            "expected a typed ToolLoop error, got {err:?}"
        );
        assert_eq!(mock.chat_hits(), 1);
        // The row says why it was refused.
        let rows = completion_rows(&core);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].error.as_deref(), Some(err.to_string().as_str()));

        let actions = core
            .runtime()
            .block_on(core.test_space_actions(space_id.clone()))
            .expect("raw actions");
        let kinds: Vec<&str> = actions.iter().map(|a| a.action_type.as_str()).collect();
        assert_eq!(kinds, vec!["user_input"]);

        let changes = drain(&mut rx);
        assert!(
            changes.contains(&Change::Space(space_id)),
            "got {changes:?}"
        );
        assert!(changes.contains(&Change::Record), "got {changes:?}");
    });
}

/// …but an explicit `"tool_calls": null` means "no tools" and stays an
/// ordinary success. Some providers always emit the key; rejecting that would
/// break every turn against them.
#[test]
fn explicitly_null_tool_calls_is_an_ordinary_completion() {
    run(|| {
        let (_mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ToolCallsNull,
            ..MockConfig::default()
        });
        with_account(&core);
        with_echo_tool(&core);

        let result = core
            .runtime()
            .block_on(core.chat("hello".into(), MODEL.into(), None))
            .expect("a null tool_calls is not an error");
        assert_eq!(result.content, chat_harness::TOOL_FINAL_CONTENT);

        let actions = core
            .runtime()
            .block_on(core.test_space_actions(result.space_id))
            .expect("raw actions");
        let kinds: Vec<&str> = actions.iter().map(|a| a.action_type.as_str()).collect();
        assert_eq!(kinds, vec!["user_input", "inference"]);
    });
}

/// Tool calls keep a provider's own fields: the follow-up assistant message
/// replays every field the provider sent, not just the canonical `id` / `type` / `function` triple.
///
/// Also pins the merge rule for fields that arrive more than once — **last
/// non-null wins**, shallow, at both levels — and that the streaming-only
/// `index` framing key is not replayed.
#[test]
fn streamed_tool_calls_preserve_provider_specific_fields() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ToolRoundsStreamingWithExtras(1),
            ..MockConfig::default()
        });
        external_backend(&core, &mock.base_url);
        with_echo_tool(&core);

        let (tx, _rx_events) = tokio::sync::mpsc::unbounded_channel();
        let result = core
            .runtime()
            .block_on(core.chat_stream("use the tool".into(), "qwen3-8b@ext".into(), None, tx))
            .expect("streaming tool turn succeeds");
        assert_eq!(result.content, chat_harness::TOOL_FINAL_CONTENT);

        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 2);
        let msgs = bodies[1]["messages"].as_array().expect("messages");
        let call = &msgs[msgs.len() - 2]["tool_calls"][0];

        // Canonical fields still assembled from their fragments.
        assert_eq!(call["id"], tool_call_id(1));
        assert_eq!(call["type"], "function");
        assert_eq!(call["function"]["name"], TOOL_NAME);
        assert_eq!(call["function"]["arguments"], r#"{"text":"round-1"}"#);

        // Provider fields survive — including a nested object, which no
        // concatenating merge could reproduce.
        assert_eq!(
            call["trace"]["span"], "s1",
            "a structured provider field must be replayed intact: {call}"
        );
        // Restated fields take the latest value (last-wins), at both levels.
        assert_eq!(
            call["provider_tag"], "beta",
            "a restated top-level provider field is last-wins: {call}"
        );
        assert_eq!(
            call["function"]["cache_key"], "k2",
            "a restated function-level provider field is last-wins: {call}"
        );

        // `index` is the SSE fragment key, not part of the assembled call.
        assert!(
            call.get("index").is_none(),
            "the streaming framing key must not be replayed: {call}"
        );
    });
}

/// **On an Eidola route a replayed call carries only what the gateway's
/// request type names**: the gateway refuses any other member, so a field the
/// provider added is dropped before the follow-up is priced, and the follow-up
/// is answered.
#[test]
fn an_eidola_route_replays_a_call_as_its_request_type_names_it() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ToolRoundsStreamingWithExtras(1),
            ..MockConfig::default()
        });
        with_account(&core);
        with_echo_tool(&core);

        let (tx, _rx_events) = tokio::sync::mpsc::unbounded_channel();
        let result = core
            .runtime()
            .block_on(core.chat_stream("use the tool".into(), MODEL.into(), None, tx))
            .expect("streaming tool turn succeeds");
        assert_eq!(result.content, chat_harness::TOOL_FINAL_CONTENT);
        assert_eq!(mock.contract_refusals(), Vec::<String>::new());

        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 2);
        let msgs = bodies[1]["messages"].as_array().expect("messages");
        let call = &msgs[msgs.len() - 2]["tool_calls"][0];
        assert_eq!(
            call,
            &serde_json::json!({
                "id": tool_call_id(1),
                "type": "function",
                "function": {"name": TOOL_NAME, "arguments": r#"{"text":"round-1"}"#},
            })
        );
    });
}

/// The replayed tool calls of one request body: every `tool_calls` entry of
/// its assistant messages, in order.
fn replayed_calls(body: &serde_json::Value) -> Vec<serde_json::Value> {
    body["messages"]
        .as_array()
        .expect("messages")
        .iter()
        .filter_map(|m| m.get("tool_calls").and_then(|c| c.as_array()))
        .flatten()
        .cloned()
        .collect()
}

/// Whether Qwen3.5's prompt format, the strictest about a replayed call's
/// arguments, renders a request body's messages.
fn qwen35_renders(body: &serde_json::Value) -> Result<(), String> {
    use eidola_common::prompt_rules::{Conversation, PromptFormat, check};
    let messages = body["messages"].as_array().expect("messages");
    check(
        PromptFormat::Qwen35,
        &Conversation {
            messages,
            tools: None,
            continuation: None,
            unfinished: false,
        },
    )
    .map_err(|r| format!("{}: {}", r.param, r.reason))
}

/// The `(tool_call_id, data)` of a space's `tool_use` blocks and the text of
/// its `tool_result` blocks, in order.
fn tool_blocks(core: &AppCore, space_id: &str) -> (Vec<(String, String)>, Vec<String>) {
    let actions = core
        .runtime()
        .block_on(core.test_space_actions(space_id.to_string()))
        .expect("raw actions");
    let blocks = |kind: &str| {
        actions
            .iter()
            .flat_map(|a| a.blocks.iter())
            .filter(|b| b.block_type == kind)
            .cloned()
            .collect::<Vec<_>>()
    };
    let uses = blocks("tool_use")
        .into_iter()
        .map(|b| {
            (
                b.tool_call_id.unwrap_or_default(),
                b.data.unwrap_or_default(),
            )
        })
        .collect();
    let results = blocks("tool_result")
        .into_iter()
        .map(|b| b.text_content.unwrap_or_default())
        .collect();
    (uses, results)
}

/// **A call's arguments sent as an object run with their members**, on either
/// transport: the tool receives them (rather than running as an argument-less
/// call), the `tool_use` block and the follow-up request carry them as the one
/// JSON text, and a later turn replays that round from history byte for byte
/// as the live round did — in a request Qwen3.5's prompt format renders.
#[test]
fn object_arguments_run_with_their_members_live_and_from_history() {
    run(move || {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ToolCallStreamed(chat_harness::StreamScript::ObjectArguments),
            ..MockConfig::default()
        });
        external_backend(&core, &mock.base_url);
        with_echo_tool(&core);

        let first =
            ask(&core, "use the tool", EXTERNAL_MODEL, None).expect("the tool turn succeeds");
        assert_eq!(first.content, TOOL_FINAL_CONTENT);
        let (uses, results) = tool_blocks(&core, &first.space_id);
        assert_eq!(
            uses,
            vec![(tool_call_id(1), chat_harness::tool_arguments(1))]
        );
        assert_eq!(
            results,
            vec![tool_result_text(1)],
            "the tool ran with the object's members"
        );

        ask(
            &core,
            "and now?",
            EXTERNAL_MODEL,
            Some(first.space_id.clone()),
        )
        .expect("the second turn succeeds");
        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 3);
        let live = replayed_calls(&bodies[1]);
        assert_eq!(
            live,
            vec![serde_json::json!({
                "id": tool_call_id(1),
                "type": "function",
                "function": {"name": TOOL_NAME, "arguments": chat_harness::tool_arguments(1)},
            })]
        );
        assert_eq!(
            replayed_calls(&bodies[2]),
            live,
            "history replays the round as it ran"
        );
        for body in &bodies[1..] {
            assert_eq!(qwen35_renders(body), Ok(()));
        }
    });
}

/// **A call carrying no arguments is the argument-less `{}` everywhere**:
/// absent, `null` and `""` run as `{}`, are persisted and replayed as `{}`,
/// live and from history, so the follow-up is one a strict prompt format
/// renders. A **number** encodes no object: the tool is never run, the model
/// is told why, and the call is still persisted and replayed as what it sent.
#[test]
fn argument_less_and_non_object_arguments_are_read_intentionally() {
    use chat_harness::ArgumentsForm;
    for (form, text, ran) in [
        (ArgumentsForm::Missing, "{}", true),
        (ArgumentsForm::Null, "{}", true),
        (ArgumentsForm::Empty, "{}", true),
        (ArgumentsForm::Number, "5", false),
    ] {
        run(move || {
            let (mock, core, _dir) = setup(MockConfig {
                chat: ChatBehavior::ToolCallArguments(form),
                ..MockConfig::default()
            });
            external_backend(&core, &mock.base_url);
            let runs = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
            core.register_tool(std::sync::Arc::new(RenamedCounter(runs.clone())))
                .expect("registers");

            let first = ask(&core, "use the tool", EXTERNAL_MODEL, None)
                .expect("the turn survives the call");
            assert_eq!(first.content, TOOL_FINAL_CONTENT);
            assert_eq!(
                runs.load(std::sync::atomic::Ordering::SeqCst),
                usize::from(ran),
                "{form:?}"
            );
            let (uses, results) = tool_blocks(&core, &first.space_id);
            assert_eq!(uses, vec![(tool_call_id(1), text.to_string())], "{form:?}");
            if ran {
                assert_eq!(results, vec!["counted".to_string()], "{form:?}");
            } else {
                assert_eq!(
                    results,
                    vec!["error: arguments must be a JSON object; got number".to_string()],
                    "{form:?}"
                );
            }

            ask(
                &core,
                "and now?",
                EXTERNAL_MODEL,
                Some(first.space_id.clone()),
            )
            .expect("the second turn succeeds");
            let bodies = mock.chat_bodies();
            let live = replayed_calls(&bodies[1]);
            assert_eq!(live.len(), 1);
            assert_eq!(live[0]["function"]["arguments"], text, "{form:?}");
            assert_eq!(replayed_calls(&bodies[2]), live, "{form:?}");
            if ran {
                assert_eq!(qwen35_renders(&bodies[1]), Ok(()), "{form:?}");
                assert_eq!(qwen35_renders(&bodies[2]), Ok(()), "{form:?}");
            }
        });
    }
}

/// [`CountingTool`] under the harness's tool name, which the scripted calls
/// name.
struct RenamedCounter(std::sync::Arc<std::sync::atomic::AtomicUsize>);

impl eidola_app_core::tools::Tool for RenamedCounter {
    fn name(&self) -> &str {
        TOOL_NAME
    }
    fn description(&self) -> &str {
        "Count a call."
    }
    fn parameters(&self) -> serde_json::Value {
        serde_json::json!({"type": "object", "properties": {}})
    }
    fn call<'a>(&'a self, arguments: serde_json::Value) -> eidola_app_core::tools::ToolFuture<'a> {
        assert!(
            arguments.is_object(),
            "run only with an object: {arguments}"
        );
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Box::pin(async { Ok("counted".to_string()) })
    }
}

/// **A provider restating a call's metadata on every chunk** is one call: one id, one name, one `function` type, the
/// arguments joined — not `call_1call_1` running `echoecho`.
#[test]
fn a_streamed_call_whose_metadata_is_restated_runs_once_as_sent() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ToolCallStreamed(chat_harness::StreamScript::RestatedMetadata),
            ..MockConfig::default()
        });
        external_backend(&core, &mock.base_url);
        with_echo_tool(&core);

        let result =
            ask(&core, "use the tool", EXTERNAL_MODEL, None).expect("the tool turn succeeds");
        assert_eq!(result.content, TOOL_FINAL_CONTENT);
        let (uses, results) = tool_blocks(&core, &result.space_id);
        assert_eq!(
            uses,
            vec![(tool_call_id(1), chat_harness::tool_arguments(1))]
        );
        assert_eq!(results, vec![tool_result_text(1)]);
        assert_eq!(
            replayed_calls(&mock.chat_bodies()[1]),
            vec![serde_json::json!({
                "id": tool_call_id(1),
                "type": "function",
                "function": {"name": TOOL_NAME, "arguments": chat_harness::tool_arguments(1)},
            })]
        );
    });
}

/// **Calls streamed without an `index`** are told apart by their ids: two
/// whole calls, one per chunk, run as two calls in order — not one call
/// assembled from both.
#[test]
fn calls_streamed_without_an_index_run_as_the_calls_they_are() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ToolCallStreamed(chat_harness::StreamScript::Unindexed),
            ..MockConfig::default()
        });
        with_account(&core);
        with_echo_tool(&core);

        let result = ask(&core, "use the tool", MODEL, None).expect("the tool turn succeeds");
        assert_eq!(result.content, TOOL_FINAL_CONTENT);
        let (uses, results) = tool_blocks(&core, &result.space_id);
        assert_eq!(
            uses,
            vec![
                (tool_call_id(1), chat_harness::tool_arguments(1)),
                (tool_call_id(2), chat_harness::tool_arguments(2)),
            ]
        );
        assert_eq!(results, vec![tool_result_text(1), tool_result_text(2)]);
        assert_eq!(replayed_calls(&mock.chat_bodies()[1]).len(), 2);
    });
}

/// **Streamed entries that cannot be told apart fail the turn** before any
/// call runs: two index-less entries in one array continuing one call. The
/// turn ends as a structurally unusable round does — `ToolLoop`, nothing
/// written but the post, the exchange in the Record, `Space` + `Record`.
#[test]
fn streamed_entries_that_cannot_be_told_apart_fail_before_any_call_runs() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ToolCallStreamed(chat_harness::StreamScript::AmbiguousIndices),
            ..MockConfig::default()
        });
        external_backend(&core, &mock.base_url);
        let runs = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        core.register_tool(std::sync::Arc::new(RenamedCounter(runs.clone())))
            .expect("registers");
        let mut rx = core.subscribe_changes();

        let err = ask(&core, "use the tool", EXTERNAL_MODEL, None)
            .expect_err("an ambiguous round must fail the turn");
        assert!(matches!(err, AppError::ToolLoop { .. }), "{err:?}");
        assert_eq!(mock.chat_hits(), 1);
        assert_eq!(runs.load(std::sync::atomic::Ordering::SeqCst), 0);

        let space_id = only_space(&core);
        let actions = core
            .runtime()
            .block_on(core.test_space_actions(space_id.clone()))
            .expect("raw actions");
        let kinds: Vec<&str> = actions.iter().map(|a| a.action_type.as_str()).collect();
        assert_eq!(kinds, vec!["user_input"]);
        let requests = core
            .runtime()
            .block_on(core.list_requests(10, 0))
            .expect("requests");
        assert_eq!(
            requests
                .iter()
                .filter(|r| r.path == "/v1/chat/completions")
                .count(),
            1
        );
        let changes = drain(&mut rx);
        assert!(changes.contains(&Change::Space(space_id)), "{changes:?}");
        assert!(changes.contains(&Change::Record), "{changes:?}");
    });
}

// ===========================================================================
// Trace visibility — the parallel read behind the space UI's
// disclosure. These exercise the real SQL end to end; the grouping rules
// themselves are unit-tested in `lib.rs`.
// ===========================================================================

#[test]
fn space_traces_anchor_a_turns_rounds_on_the_answer_it_produced() {
    run(|| {
        let (_mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ToolRoundsBlocking(1),
            ..MockConfig::default()
        });
        with_account(&core);
        with_echo_tool(&core);

        let result = core
            .runtime()
            .block_on(core.chat("use the tool".into(), MODEL.into(), None))
            .expect("tool turn succeeds");
        let inference = result
            .response_action_id
            .clone()
            .expect("the turn produced a post");

        let traces = core
            .runtime()
            .block_on(core.space_traces(result.space_id.clone()))
            .expect("trace read");
        assert_eq!(traces.len(), 1, "one turn, one disclosure: {traces:?}");
        let trace = &traces[0];
        assert_eq!(
            trace.anchor_action_id, inference,
            "the disclosure hangs under the answer, not the ask"
        );
        assert!(!trace.unanswered);
        assert_eq!(trace.entries.len(), 1);
        match &trace.entries[0] {
            eidola_app_core::TraceEntry::Tool {
                name,
                arguments,
                result,
                request_id,
                ..
            } => {
                assert_eq!(name, TOOL_NAME);
                assert_eq!(arguments, r#"{"text":"round-1"}"#);
                assert_eq!(result.as_deref(), Some(tool_result_text(1).as_str()));
                assert!(
                    request_id.is_some(),
                    "the round links through to its own raw exchange in the Record"
                );
            }
            other => panic!("expected a tool round, got {other:?}"),
        }

        // A later turn of the same participant replays its own rounds
        // and records them in its assembly too — the round must still
        // render once, under the turn that ran it.
        let second = core
            .runtime()
            .block_on(core.chat(
                "and again".into(),
                MODEL.into(),
                Some(result.space_id.clone()),
            ))
            .expect("second turn");
        let traces = core
            .runtime()
            .block_on(core.space_traces(result.space_id.clone()))
            .expect("trace read");
        let anchors: Vec<&str> = traces.iter().map(|t| t.anchor_action_id.as_str()).collect();
        assert!(
            anchors.contains(&inference.as_str()),
            "the first turn keeps its own rounds: {anchors:?}"
        );
        assert_eq!(
            anchors.iter().filter(|a| **a == inference).count(),
            1,
            "and they are not duplicated onto the replaying turn: {anchors:?}"
        );
        assert!(second.response_action_id.is_some());
    });
}

#[test]
fn space_traces_anchor_a_capped_turn_on_the_post_it_answered() {
    run(|| {
        // The gap case: the round cap ends the turn with no inference at all,
        // so its trace has no answer to hang under — it belongs to the post it
        // was answering, which is exactly where the disclosure makes the
        // non-event visible.
        let (_mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ToolRoundsBlocking(u64::MAX),
            ..MockConfig::default()
        });
        with_account(&core);
        with_echo_tool(&core);

        core.runtime()
            .block_on(core.chat("loop forever".into(), MODEL.into(), None))
            .expect_err("the round cap ends the turn");
        let space_id = only_space(&core);

        let tree = core
            .runtime()
            .block_on(core.get_space_tree(space_id.clone()))
            .expect("tree");
        assert_eq!(tree.len(), 1, "only the human post survives the cap");
        let post = tree[0].action_id.clone();

        let traces = core
            .runtime()
            .block_on(core.space_traces(space_id))
            .expect("trace read");
        assert_eq!(traces.len(), 1, "one disclosure: {traces:?}");
        assert_eq!(
            traces[0].anchor_action_id, post,
            "with no answer to hang under, it hangs under the ask"
        );
        assert!(traces[0].unanswered, "and says the turn left no post");
        assert!(
            traces[0].entries.len() > 1,
            "every round it ran is listed: {:?}",
            traces[0].entries
        );
    });
}

// ===========================================================================
// Identity, roster, and post timestamps
//
// A model was never told which participant it is, nor who else is present.
// The two halves are split by volatility: identity is static per participant
// and rides the system message, in every space; the roster changes with
// membership and rides the trailing block, where recompute is free.
// ===========================================================================

/// The identity line is present in **every** space — a two-party linear one
/// included — and sits between the charter and the notes. That position is the
/// claim: identity governs what follows it.
#[test]
fn every_turn_states_which_participant_the_model_is() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkStreaming,
            ..MockConfig::default()
        });
        with_account(&core);
        turn(&core, "How do tides work?", None, None);

        let system = flat_messages(mock.chat_bodies().last().expect("a request"))[0]
            .1
            .clone();
        assert_eq!(
            system,
            system_message(Some(SEEDED_SYSTEM_PROMPT), DEFAULT_AGENT_LABEL)
        );
        // Stated positionally, so a reordering fails here rather than silently:
        // charter, then identity, then the protocol note.
        assert_eq!(
            system.split("\n\n").collect::<Vec<_>>(),
            vec![
                SEEDED_SYSTEM_PROMPT,
                &format!("You are \"{DEFAULT_AGENT_LABEL}\" in this conversation."),
                chat_harness::HEADER_PROTOCOL_NOTE,
            ],
            "the identity line sits after the charter and before the notes"
        );
    });
}

/// A per-space label override renames the participant, and the identity line
/// follows it — the effective label is what the model's own posts are headed
/// with, so the two cannot disagree.
#[test]
fn the_identity_line_names_the_participants_effective_label() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkStreaming,
            ..MockConfig::default()
        });
        with_account(&core);
        let first = turn(&core, "How do tides work?", None, None);

        let agent = core
            .runtime()
            .block_on(core.list_space_participants(first.space_id.clone()))
            .expect("participants")
            .into_iter()
            .find(|p| p.kind == eidola_app_core::ParticipantKind::Agent)
            .expect("the seeded agent")
            .id;
        core.runtime()
            .block_on(core.update_space_participant(
                agent,
                eidola_app_core::ParticipantUpdate {
                    label: Some("Navigator".into()),
                    ..Default::default()
                },
                eidola_app_core::ExpectedScope::Any,
            ))
            .expect("rename");

        turn(&core, "And why two per day?", Some(first.space_id), None);
        assert_eq!(
            flat_messages(mock.chat_bodies().last().expect("a request"))[0].1,
            system_message(Some(SEEDED_SYSTEM_PROMPT), "Navigator"),
            "the identity line flips once, with the rename"
        );
    });
}

/// The roster gate, both ways. A two-participant linear space is not
/// multi-party, so it carries **no** roster and its turn has no trailing
/// message at all. Adding a third participant flips it on — and it stays
/// byte-identical across the turns that follow, because membership order is
/// stable and nothing else feeds it.
#[test]
fn the_roster_appears_only_once_a_space_is_multi_party() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkStreaming,
            ..MockConfig::default()
        });
        with_account(&core);
        let first = turn(&core, "How do tides work?", None, None);
        let space = first.space_id.clone();

        // Two participants, no branches: no trailing message whatsoever.
        let msgs = flat_messages(mock.chat_bodies().last().expect("a request"));
        assert_eq!(msgs.len(), 2, "system + the one post: {msgs:#?}");
        assert!(
            msgs.iter()
                .all(|(_, c)| !c.contains("Participants in this conversation:")),
            "a two-party linear space carries no roster: {msgs:#?}"
        );

        // A third participant joins.
        core.runtime()
            .block_on(core.add_space_participant(
                space.clone(),
                eidola_app_core::NewParticipant {
                    label: "Ada".into(),
                    model_ref: Some(MODEL.into()),
                    system_prompt: None,
                    notify_policy: "explicit".into(),
                    reasoning_effort: None,
                },
            ))
            .expect("add agent");

        turn(&core, "And why two per day?", Some(space.clone()), None);
        let asked = item_id_of(&core, &space, "And why two per day?");
        let members = roster(&[
            (HUMAN_LABEL, "human", false),
            (DEFAULT_AGENT_LABEL, "agent", true),
            ("Ada", "agent", false),
        ]);
        // The roster-only shape — a linear space with three participants — is
        // still a trailing metadata message, so it closes with the same
        // `Respond to #h.` pointer the map shape does. Without it the roster
        // was the last thing the model read with nothing marking it as
        // metadata, and models answered the roster instead of the post (Codex
        // review, PR #294).
        let expected = trailing(Some(&members), None, &eidola_app_core::post_handle(&asked));
        let after_join = flat_messages(mock.chat_bodies().last().expect("a request"));
        assert_eq!(
            after_join.last().expect("a message").clone(),
            ("user".to_string(), expected.clone()),
            "the third member flips the roster on, in the trailing block"
        );
        assert_eq!(
            after_join[0].1,
            system_message_with(
                Some(SEEDED_SYSTEM_PROMPT),
                DEFAULT_AGENT_LABEL,
                &[TRAILING_BLOCK_NOTE]
            ),
            "and the system message frames it as metadata — with no map note, \
             because this space has no map"
        );

        // …and stays byte-identical while the membership does. (The pointer
        // moves with the post being answered, which is the one part of the
        // trailing message that is *supposed* to be volatile.)
        turn(&core, "Anything else?", Some(space.clone()), None);
        let asked_again = item_id_of(&core, &space, "Anything else?");
        assert_eq!(
            flat_messages(mock.chat_bodies().last().expect("a request"))
                .last()
                .expect("a message")
                .clone(),
            (
                "user".to_string(),
                trailing(
                    Some(&members),
                    None,
                    &eidola_app_core::post_handle(&asked_again)
                )
            ),
            "stable within a membership: the roster's bytes move only when it does"
        );
    });
}

/// The other arm of the gate: a **branched** two-party space is multi-party in
/// the sense that matters — there is structure the model cannot see — so the
/// roster rides beside the map, the map second. The `Respond to #h.` pointer
/// closes the whole message, after both.
#[test]
fn a_branch_turns_the_roster_on_in_a_two_party_space() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkStreaming,
            ..MockConfig::default()
        });
        with_account(&core);

        let first = turn(&core, "How do tides work?", None, None);
        let space = first.space_id.clone();
        let i1 = core
            .runtime()
            .block_on(core.get_space_tree(space.clone()))
            .expect("tree")[1]
            .action_id
            .clone();
        turn(&core, "And why two per day?", Some(space.clone()), None);
        turn(
            &core,
            "What about spring tides?",
            Some(space.clone()),
            Some(i1),
        );

        let trailing_block = flat_messages(mock.chat_bodies().last().expect("a request"))
            .last()
            .expect("a message")
            .1
            .clone();
        let expected_roster = roster(&[
            (HUMAN_LABEL, "human", false),
            (DEFAULT_AGENT_LABEL, "agent", true),
        ]);
        assert!(
            trailing_block.starts_with(&expected_roster),
            "the roster opens the trailing block: {trailing_block}"
        );
        assert!(
            trailing_block.contains("</thread-map>"),
            "the map follows it: {trailing_block}"
        );
        let branch_item = item_id_of(&core, &space, "What about spring tides?");
        assert!(
            trailing_block.ends_with(&format!(
                "</thread-map>\n\nRespond to #{}.",
                eidola_app_core::post_handle(&branch_item)
            )),
            "and the response pointer closes the message, after both: {trailing_block}"
        );
    });
}

/// The header stamp is absolute, RFC 3339 UTC at seconds precision, and — the
/// property that matters — **byte-stable for a given post**: the same post
/// re-read on a later turn is the same header bytes, which is what lets the
/// trunk stay identical across turns.
#[test]
fn post_headers_carry_a_stable_absolute_stamp() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkStreaming,
            ..MockConfig::default()
        });
        with_account(&core);
        let first = turn(&core, "How do tides work?", None, None);
        let space = first.space_id.clone();
        let u1 = item_id_of(&core, &space, "How do tides work?");

        let stamps = Stamps::of(&core, &space);
        let header = flat_messages(mock.chat_bodies().last().expect("a request"))[1]
            .1
            .lines()
            .next()
            .expect("a header line")
            .to_string();
        assert_eq!(
            header,
            format!(
                "#{} · {HUMAN_LABEL} · {}",
                eidola_app_core::post_handle(&u1),
                eidola_app_core::post_stamp(stamps.at(&u1))
            )
        );
        // Shape, spelled out rather than derived: 20 characters, `Z`-suffixed,
        // seconds precision, no offset and no fractional part.
        let stamp = header.rsplit(" · ").next().expect("a stamp");
        assert_eq!(stamp.len(), 20, "{stamp}");
        assert!(stamp.ends_with('Z') && stamp.contains('T'), "{stamp}");
        assert!(!stamp.contains('.') && !stamp.contains('+'), "{stamp}");

        // Two more turns re-read the same post. Its header must not drift —
        // a relative stamp would move on every one of them.
        turn(&core, "And why two per day?", Some(space.clone()), None);
        turn(&core, "Anything else?", Some(space), None);
        for body in mock.chat_bodies() {
            for (_, content) in flat_messages(&body) {
                let first_line = content.lines().next().unwrap_or_default();
                if first_line.starts_with(&format!("#{}", eidola_app_core::post_handle(&u1))) {
                    assert_eq!(first_line, header, "the stamp must not drift between turns");
                }
            }
        }
    });
}

// ===========================================================================
// The completion ceiling — a turn that stopped because it ran out of budget
// ===========================================================================

/// A post's readable text — its `text` blocks joined, which is what a reader
/// would have lost had a truncated regeneration superseded it.
fn block_text(node: &eidola_app_core::PostNode) -> String {
    node.blocks
        .iter()
        .filter(|b| b.block_type == "text")
        .filter_map(|b| b.text.clone())
        .collect()
}

/// Drain a turn's stream events while it runs, returning `(content, reasoning)`.
/// The collector must run *concurrently* with the turn: the sender is dropped
/// only when the turn returns.
async fn collect_deltas(
    mut events_rx: tokio::sync::mpsc::UnboundedReceiver<ChatStreamEvent>,
) -> (String, String) {
    let mut content = String::new();
    let mut reasoning = String::new();
    while let Some(ev) = events_rx.recv().await {
        ev.apply(&mut content, &mut reasoning);
    }
    (content, reasoning)
}

/// A post's reasoning — its `thinking` blocks joined.
fn block_thinking(node: &eidola_app_core::PostNode) -> String {
    node.blocks
        .iter()
        .filter(|b| b.block_type == "thinking")
        .filter_map(|b| b.text.clone())
        .collect()
}

/// A reasoning model spends the whole completion budget thinking and never
/// starts the answer. The reasoning is real work, and the turn that stopped
/// there is written like any turn that stopped at its ceiling: an `inference`
/// carrying the reasoning and no answer, marked truncated, and continuable —
/// so a continuation can resume the thought rather than start it over. The
/// exchange is the generation's own request row.
#[test]
fn a_ceiling_exit_before_any_answer_is_written_and_marked() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ReasoningOnlyLength,
            ..MockConfig::default()
        });
        with_account(&core);
        let mut rx = core.subscribe_changes();

        let res = core
            .runtime()
            .block_on(core.chat("think about it".into(), MODEL.into(), None))
            .expect("a turn cut off before its answer is still a turn");
        assert!(res.truncated, "the ceiling bound it, and it must say so");
        assert_eq!(res.content, "", "there is no answer text yet");
        assert_eq!(mock.chat_hits(), 1);
        let answer = res
            .response_action_id
            .clone()
            .expect("the reasoning is written as a generation");

        let tree = core
            .runtime()
            .block_on(core.get_space_tree(res.space_id.clone()))
            .expect("tree");
        assert_eq!(tree.len(), 2, "the question and the cut-off answer");
        let post = &tree[1];
        assert_eq!(post.action_id, answer);
        assert_eq!(post.action_type, eidola_app_core::ActionType::Inference);
        assert!(
            post.truncated && post.continuable,
            "marked, and continuable"
        );
        assert_eq!(block_thinking(post), TRUNCATED_REASONING);
        assert_eq!(block_text(post), "", "no answer block");

        // The exchange is the generation's own, not an unattached row.
        let requests = core
            .runtime()
            .block_on(core.list_requests(10, 0))
            .expect("requests");
        let chat_rows: Vec<_> = requests
            .iter()
            .filter(|r| r.path == chat_harness::items::PATH)
            .collect();
        assert_eq!(chat_rows.len(), 1, "the exchange is recorded");
        let detail = core
            .runtime()
            .block_on(core.request_detail(chat_rows[0].id.clone()))
            .expect("request detail")
            .expect("the row is there");
        assert_eq!(detail.action_id.as_deref(), Some(answer.as_str()));
        let body = String::from_utf8(detail.response_body.expect("a recorded response body"))
            .expect("utf-8");
        assert!(
            body.contains("\"reason\":\"max_output_tokens\""),
            "the reason the turn ended is in the trail: {body}"
        );

        // The ordinary success emissions.
        let changes = drain(&mut rx);
        for expected in [
            Change::Space(res.space_id),
            Change::Wallet(eidola_app_core::EIDOLA_BACKEND_ID.to_string()),
            Change::Record,
        ] {
            assert!(changes.contains(&expected), "{expected:?} in {changes:?}");
        }
    });
}

/// The same upstream, watched: the reasoning streams as it arrives, and the generation it streamed into is written and marked.
#[test]
fn a_ceiling_exit_before_any_answer_streams_its_reasoning() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ReasoningOnlyLength,
            ..MockConfig::default()
        });
        with_account(&core);

        let (tx, events_rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        let (res, content, reasoning) = core.runtime().block_on(async {
            let chat = core.chat_stream("think about it".into(), MODEL.into(), None, tx);
            let (res, (content, reasoning)) = tokio::join!(chat, collect_deltas(events_rx));
            (res, content, reasoning)
        });

        let res = res.expect("a stream cut off before its answer is still a turn");
        assert!(res.truncated, "the ceiling bound it");
        assert!(content.is_empty(), "there was no answer to stream");
        assert_eq!(reasoning, TRUNCATED_REASONING);

        let tree = core
            .runtime()
            .block_on(core.get_space_tree(res.space_id))
            .expect("tree");
        let post = &tree[1];
        assert_eq!(Some(&post.action_id), res.response_action_id.as_ref());
        assert!(post.truncated && post.continuable);
        assert_eq!(block_thinking(post), TRUNCATED_REASONING);

        // The hold is settled exactly as a turn that produced text settles it:
        // the tokens were spent whether or not they became an answer.
        assert!(mock.refund_hits() >= 1);
    });
}

/// Regenerating an answer, and the new generation stops before its answer
/// begins. It is a generation like any other — written, marked, current — and
/// **the answer it superseded is one step back**: regeneration is
/// append-only, so the readable answer is still the item's earlier generation
/// (what the switcher shows), and the new one can be continued to its own.
#[test]
fn a_regeneration_cut_off_before_its_answer_keeps_the_old_answer_one_generation_back() {
    run(|| {
        let (_mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkThenReasoningOnlyLength,
            ..MockConfig::default()
        });
        with_account(&core);

        let first = core
            .runtime()
            .block_on(core.chat("How do tides work?".into(), MODEL.into(), None))
            .expect("first chat");
        let tree = core
            .runtime()
            .block_on(core.get_space_tree(first.space_id.clone()))
            .expect("tree");
        let answer = tree[1].action_id.clone();
        assert_eq!(tree[1].action_type, eidola_app_core::ActionType::Inference);
        let original = block_text(&tree[1]);
        assert!(!original.is_empty(), "the answer has readable text");

        let (tx, events_rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        let res = core.runtime().block_on(async {
            let regen = core.regenerate_stream(answer.clone(), MODEL.into(), tx);
            let (res, _) = tokio::join!(regen, collect_deltas(events_rx));
            res
        });
        let res = res.expect("a regeneration cut off before its answer is a generation");
        assert!(res.truncated);

        let tree = core
            .runtime()
            .block_on(core.get_space_tree(first.space_id.clone()))
            .expect("tree");
        assert_eq!(
            tree.len(),
            2,
            "a new generation, not a new post; got {tree:#?}"
        );
        let tip = &tree[1];
        assert_ne!(
            tip.action_id, answer,
            "the regeneration is the current generation"
        );
        assert_eq!(tip.generation_count, 2);
        assert!(tip.truncated && tip.continuable);
        assert_eq!(block_text(tip), "");

        // The superseded answer is intact, one generation back.
        let actions = core
            .runtime()
            .block_on(core.test_space_actions(first.space_id))
            .expect("raw actions");
        let old = actions
            .iter()
            .find(|a| a.id == answer)
            .expect("the superseded generation is kept");
        let old_text: String = old
            .blocks
            .iter()
            .filter(|b| b.block_type == "text")
            .filter_map(|b| b.text_content.clone())
            .collect();
        assert_eq!(old_text, original, "the answer is intact");
    });
}

/// A ceiling exit that **did** produce text is a different thing: the partial
/// answer is real and worth keeping, so the turn is ordinary — but it is not
/// finished, and the result says so rather than leaving a surface to guess.
#[test]
fn a_partial_answer_at_the_ceiling_is_kept_and_reported_as_truncated() {
    run(|| {
        let (_mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::PartialAnswerLength,
            ..MockConfig::default()
        });
        with_account(&core);

        let answer = stream_once(&core, "go on").expect("a partial answer is still a turn");
        assert_eq!(answer.content, "Hello from the stream.");
        assert!(answer.truncated, "the ceiling bound it, and it must say so");
        assert!(answer.response_action_id.is_some(), "the text is kept");

        let messages = core
            .runtime()
            .block_on(core.get_space_messages(answer.space_id.clone()))
            .expect("messages");
        assert_eq!(messages.len(), 2, "the question and its partial answer");

        // And the verdict is on the answer's own row, not only on the result
        // the caller happened to be holding — one classification, two readers.
        let tree = core
            .runtime()
            .block_on(core.get_space_tree(answer.space_id))
            .expect("tree");
        for post in &tree {
            let expected = post.action_type == eidola_app_core::ActionType::Inference;
            assert_eq!(
                post.truncated, expected,
                "{} ({}) recorded the wrong ceiling verdict",
                post.action_id, post.action_type
            );
        }
    });
}

/// The mark is **durable**, which only a second process can prove: a reopened
/// profile has none of the first one's memory, so a mark that survives the
/// restart survives because the answer's own row carries it.
#[test]
fn a_cut_off_answer_still_says_so_after_a_restart() {
    run(|| {
        let (mock, core, dir) = setup(MockConfig {
            chat: ChatBehavior::PartialAnswerLength,
            ..MockConfig::default()
        });
        with_account(&core);

        let res = core
            .runtime()
            .block_on(core.chat("go on".into(), MODEL.into(), None))
            .expect("a partial answer is still a turn");
        assert!(res.truncated, "the live turn reported the ceiling");
        let space_id = res.space_id.clone();
        let answer = res.response_action_id.clone().expect("the text is kept");
        let base_url = mock.base_url.clone();

        // The mock runs on the core's runtime, so it goes with it; nothing
        // below needs an upstream, only the database left on disk.
        drop(core);
        let core = chat_harness::reopen_core(&dir, &base_url);

        let tree = core
            .runtime()
            .block_on(core.get_space_tree(space_id))
            .expect("tree");
        let post = tree
            .iter()
            .find(|p| p.action_id == answer)
            .expect("the answer survived the restart");
        assert!(
            post.truncated,
            "the reopened profile shows the answer with nothing saying it stopped short"
        );
        assert!(
            tree.iter().all(|p| p.truncated == (p.action_id == answer)),
            "only the cut-off answer carries the mark; got {tree:#?}"
        );
    });
}

/// An ordinary turn is not truncated, so nothing downstream has to distinguish
/// "the flag is false" from "nobody set it".
#[test]
fn an_ordinary_turn_is_not_reported_as_truncated() {
    run(|| {
        let (_mock, core, _dir) = setup(MockConfig::default());
        with_account(&core);
        let res = core
            .runtime()
            .block_on(core.chat("hello".into(), MODEL.into(), None))
            .expect("chat");
        assert!(!res.truncated);
        assert!(!res.continuable);

        // Nor is the durable flag set on anything the turn wrote — "nobody set
        // it" and "it is false" have to be the same state on disk too.
        let tree = core
            .runtime()
            .block_on(core.get_space_tree(res.space_id))
            .expect("tree");
        assert!(tree.iter().all(|p| !p.truncated), "got {tree:#?}");
    });
}

// ===========================================================================
// Continuing an answer that stopped at the ceiling
// ===========================================================================

use chat_harness::{
    CEILING_TOKENS, CONTINUED_ANSWER, CONTINUED_REASONING, CONTINUED_TAIL, Cut, STREAM_CONTENT,
    TRUNCATED_REASONING,
};

/// The item's current generation in `space_id`'s tree, at `index`.
fn post_at(core: &AppCore, space_id: &str, index: usize) -> eidola_app_core::PostNode {
    core.runtime()
        .block_on(core.get_space_tree(space_id.to_string()))
        .expect("tree")
        .swap_remove(index)
}

/// Continue `action_id` on the streaming door, collecting what streamed.
fn continue_streaming(
    core: &AppCore,
    action_id: &str,
) -> (
    Result<eidola_app_core::ChatResult, AppError>,
    String,
    String,
) {
    let (tx, events_rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
    core.runtime().block_on(async {
        let cont = core.continue_stream(action_id.to_string(), tx);
        let (res, (content, reasoning)) = tokio::join!(cont, collect_deltas(events_rx));
        (res, content, reasoning)
    })
}

/// The request a continuation sends is the request its answer's turn sent,
/// with that answer as a final partial assistant message the model is asked to
/// continue — every earlier message byte for byte, the same tools and ceiling,
/// and the two members vLLM and SGLang read. Held to the shared construction
/// and to the server's strict request type.
fn assert_continues(original: &serde_json::Value, continued: &serde_json::Value, field: &str) {
    let sent = original["messages"].as_array().expect("messages");
    let messages = continued["messages"].as_array().expect("messages");
    assert_eq!(
        &messages[..messages.len() - 1],
        sent.as_slice(),
        "the prompt the answer was written to, unchanged"
    );
    let partial = messages.last().expect("a final message");
    assert_eq!(partial["role"], "assistant");
    assert_eq!(continued["add_generation_prompt"], false);
    let expected_field = match field {
        "content" => serde_json::json!(true),
        other => serde_json::json!(other),
    };
    assert_eq!(continued["continue_final_message"], expected_field);
    assert_eq!(continued["tools"], original["tools"]);
    assert_eq!(
        continued["max_completion_tokens"],
        original["max_completion_tokens"]
    );
    let tools = continued["tools"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let stream = continued["stream"] == true;
    let continuation = match field {
        "content" => eidola_common::engine_protocol::ContinueField::Content,
        _ => eidola_common::engine_protocol::ContinueField::ReasoningContent,
    };
    assert_eq!(
        continued,
        &eidola_common::chat_completion_request_body(
            MODEL,
            messages,
            u32::try_from(continued["max_completion_tokens"].as_u64().unwrap()).unwrap(),
            tools,
            stream,
            continued
                .get("stream_options")
                .and_then(|o| o.get("include_usage"))
                == Some(&serde_json::json!(true)),
            Some(continuation),
        ),
        "the shared construction, and nothing else"
    );
}

/// **The reasoning-only answer, continued**, on the streaming door: the
/// request ends inside the reasoning (`"reasoning_content"`, the answer so far
/// empty), the stream opens with the reasoning being continued and then
/// carries the rest, and what is written is one new generation of the same post
/// — the reasoning whole, the answer it reached, no longer truncated.
#[test]
fn a_reasoning_only_answer_continues_from_inside_its_reasoning() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ContinueAfterLength {
                cut: Cut::Reasoning,
                again: false,
            },
            ..MockConfig::default()
        });
        with_account(&core);
        let cut = core
            .runtime()
            .block_on(core.chat("How do tides work?".into(), MODEL.into(), None))
            .expect("the cut-off turn");
        assert!(cut.truncated);
        let cut_id = cut.response_action_id.clone().unwrap();

        let mut rx = core.subscribe_changes();
        let (res, content, reasoning) = continue_streaming(&core, &cut_id);
        let res = res.expect("the continuation");
        assert!(!res.truncated, "the continuation finished");
        assert_eq!(res.content, CONTINUED_ANSWER);
        let whole_reasoning = format!("{TRUNCATED_REASONING}{CONTINUED_REASONING}");
        assert_eq!(
            reasoning, whole_reasoning,
            "the stream opens with what it continues"
        );
        assert_eq!(content, CONTINUED_ANSWER);

        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 2);
        assert_continues(&bodies[0], &bodies[1], "reasoning_content");
        let partial = bodies[1]["messages"]
            .as_array()
            .unwrap()
            .last()
            .unwrap()
            .clone();
        assert_eq!(partial["reasoning_content"], TRUNCATED_REASONING);
        assert_eq!(partial["content"], "");

        let post = post_at(&core, &cut.space_id, 1);
        assert_ne!(post.action_id, cut_id, "a new generation");
        assert_eq!(Some(&post.action_id), res.response_action_id.as_ref());
        assert_eq!(post.generation_count, 2, "of the same post");
        assert_eq!(block_thinking(&post), whole_reasoning);
        assert_eq!(block_text(&post), CONTINUED_ANSWER);
        assert!(!post.truncated && !post.continuable);

        // A paid turn's emissions, like any other.
        let changes = drain(&mut rx);
        for expected in [
            Change::Space(cut.space_id),
            Change::Wallet(eidola_app_core::EIDOLA_BACKEND_ID.to_string()),
            Change::Record,
        ] {
            assert!(changes.contains(&expected), "{expected:?} in {changes:?}");
        }
    });
}

/// **The cut-off answer, continued**: the request
/// continues the content (`true`, with the reasoning before it), and the new
/// generation is the old answer followed by the rest — the rest unstripped,
/// since its first line is mid-answer.
#[test]
fn a_cut_off_answer_continues_where_it_stopped() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ContinueAfterLength {
                cut: Cut::Answer,
                again: false,
            },
            ..MockConfig::default()
        });
        with_account(&core);
        let cut = core
            .runtime()
            .block_on(core.chat("How do tides work?".into(), MODEL.into(), None))
            .expect("the cut-off turn");
        let cut_id = cut.response_action_id.clone().unwrap();
        assert_eq!(cut.content, STREAM_CONTENT);
        assert!(cut.continuable, "the result carries the door's verdict");

        let res = core
            .runtime()
            .block_on(core.continue_answer(cut_id.clone()))
            .expect("the continuation");
        let whole = format!("{STREAM_CONTENT}{CONTINUED_TAIL}");
        assert_eq!(res.content, whole, "the continued answer, whole");
        assert!(!res.truncated);

        let bodies = mock.chat_bodies();
        assert_continues(&bodies[0], &bodies[1], "content");
        let partial = bodies[1]["messages"]
            .as_array()
            .unwrap()
            .last()
            .unwrap()
            .clone();
        assert_eq!(partial["content"], STREAM_CONTENT);
        assert_eq!(partial["reasoning_content"], TRUNCATED_REASONING);

        let post = post_at(&core, &cut.space_id, 1);
        assert_eq!(block_text(&post), whole);
        assert_eq!(block_thinking(&post), TRUNCATED_REASONING);
        assert_eq!(post.generation_count, 2);
    });
}

/// A continuation can stop at the ceiling too — still before its answer — and
/// is then continued again, from the whole reasoning so far: each continuation
/// a generation, each request the one before it extended.
#[test]
fn a_continuation_that_stops_again_is_continued_again() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ContinueAfterLength {
                cut: Cut::Reasoning,
                again: true,
            },
            ..MockConfig::default()
        });
        with_account(&core);
        let cut = core
            .runtime()
            .block_on(core.chat("How do tides work?".into(), MODEL.into(), None))
            .expect("the cut-off turn");
        let cut_id = cut.response_action_id.clone().unwrap();

        let (again, _, _) = continue_streaming(&core, &cut_id);
        let again = again.expect("the first continuation");
        assert!(again.truncated, "it stopped at the ceiling again");
        assert!(again.continuable, "and its result says it can go on");
        let once = format!("{TRUNCATED_REASONING}{CONTINUED_REASONING}");
        let post = post_at(&core, &cut.space_id, 1);
        assert_eq!(block_thinking(&post), once);
        assert_eq!(block_text(&post), "");
        assert!(post.truncated && post.continuable, "and can be continued");

        let (done, content, reasoning) = continue_streaming(&core, &post.action_id);
        let done = done.expect("the second continuation");
        assert!(!done.truncated);
        let twice = format!("{once}{CONTINUED_REASONING}");
        assert_eq!(reasoning, twice);
        assert_eq!(content, CONTINUED_ANSWER);

        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 3);
        assert_continues(&bodies[0], &bodies[1], "reasoning_content");
        assert_continues(&bodies[0], &bodies[2], "reasoning_content");
        let partial = bodies[2]["messages"]
            .as_array()
            .unwrap()
            .last()
            .unwrap()
            .clone();
        assert_eq!(partial["reasoning_content"], once);

        let post = post_at(&core, &cut.space_id, 1);
        assert_eq!(post.generation_count, 3);
        assert_eq!(block_thinking(&post), twice);
        assert_eq!(block_text(&post), CONTINUED_ANSWER);
    });
}

/// A continuation that calls a tool: the round that answered the continuation
/// is a tool round whose narration is the continued reasoning, and the request
/// after it is an **ordinary** one — the partial message replaced by the whole
/// round, as any is sent on, and no continuation members — whose answer is
/// the post's new generation.
#[test]
fn a_continuation_that_calls_a_tool_continues_as_a_tool_round() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ContinueIntoToolRound,
            ..MockConfig::default()
        });
        with_account(&core);
        with_echo_tool(&core);
        let cut = core
            .runtime()
            .block_on(core.chat("Echo something.".into(), MODEL.into(), None))
            .expect("the cut-off turn");
        assert!(cut.truncated);
        let cut_id = cut.response_action_id.clone().unwrap();

        let (res, content, _) = continue_streaming(&core, &cut_id);
        let res = res.expect("the continuation");
        assert_eq!(res.content, TOOL_FINAL_CONTENT);
        assert!(content.ends_with(TOOL_FINAL_CONTENT));

        let bodies = mock.chat_bodies();
        assert_eq!(
            bodies.len(),
            3,
            "the cut, the continuation, the round after it"
        );
        assert_continues(&bodies[0], &bodies[1], "reasoning_content");
        let after = &bodies[2];
        assert!(after.get("continue_final_message").is_none());
        assert!(after.get("add_generation_prompt").is_none());
        let sent = bodies[0]["messages"].as_array().unwrap();
        let messages = after["messages"].as_array().unwrap();
        assert_eq!(&messages[..sent.len()], sent.as_slice());
        assert_eq!(messages.len(), sent.len() + 2, "the call and its result");
        assert_eq!(messages[sent.len()]["role"], "assistant");
        assert!(messages[sent.len()].get("tool_calls").is_some());
        assert_eq!(
            messages[sent.len()]["reasoning_content"],
            TRUNCATED_REASONING,
            "the reasoning it finished, as one"
        );
        assert_eq!(
            messages[sent.len()]["content"],
            serde_json::Value::Null,
            "reasoning is never narration"
        );
        assert_eq!(messages[sent.len() + 1]["role"], "tool");

        // The round's trace carries the continued narration.
        let actions = core
            .runtime()
            .block_on(core.test_space_actions(cut.space_id.clone()))
            .expect("raw actions");
        let round = actions
            .iter()
            .find(|a| a.action_type == eidola_app_core::ActionType::ToolCall)
            .expect("the continued round's trace");
        let narration: String = round
            .blocks
            .iter()
            .filter(|b| b.block_type == "thinking")
            .filter_map(|b| b.text_content.clone())
            .collect();
        assert_eq!(narration, TRUNCATED_REASONING);

        let post = post_at(&core, &cut.space_id, 1);
        assert_eq!(block_text(&post), TOOL_FINAL_CONTENT);
        assert_eq!(post.generation_count, 2);
    });
}

/// **A continuation runs the turn's own tools exactly where its answer's
/// request offered them.** `remember` is attached per turn, not registered, so
/// the continued round finds it only because the request it extends advertised
/// it — and not once memory has been turned off since, nor where that request
/// never offered it.
#[test]
fn a_continuation_runs_the_turn_tools_its_request_offered() {
    for (offered, still_on, written) in [(true, true, 1), (true, false, 0), (false, true, 0)] {
        run(move || {
            let label = format!("offered {offered}, still on {still_on}");
            let script = chat_harness::tool_script();
            let (mock, core, _dir) = setup(MockConfig {
                chat: ChatBehavior::ContinueIntoToolRound,
                tool_script: script.clone(),
                ..MockConfig::default()
            });
            with_account(&core);
            core.set_memory_enabled(offered);
            let cut = core
                .runtime()
                .block_on(core.chat("Keep this in mind.".into(), MODEL.into(), None))
                .expect("the cut-off turn");
            core.set_memory_enabled(still_on);
            *script.lock().unwrap() = vec![(
                "remember".into(),
                serde_json::json!({"block": "note", "text": "kept"}).to_string(),
            )];
            let res = core
                .runtime()
                .block_on(core.continue_answer(cut.response_action_id.clone().unwrap()))
                .unwrap_or_else(|e| panic!("{label}: {e:?}"));
            assert_eq!(res.content, TOOL_FINAL_CONTENT, "{label}");

            let bodies = mock.chat_bodies();
            assert_eq!(bodies[0].get("tools").is_some(), offered, "{label}");
            for body in &bodies[1..] {
                assert_eq!(body.get("tools"), bodies[0].get("tools"), "{label}");
            }
            let agent = core
                .runtime()
                .block_on(core.list_space_participants(cut.space_id.clone()))
                .expect("participants")
                .into_iter()
                .find(|p| {
                    p.kind == eidola_app_core::ParticipantKind::Agent
                        && p.model_ref.as_deref() == Some(MODEL)
                })
                .expect("the author")
                .id;
            let blocks = core
                .runtime()
                .block_on(core.memory_blocks(agent))
                .expect("memory");
            assert_eq!(blocks.len(), written, "{label}");
        });
    }
}

/// **A continuation sends the request its answer was written to**, not the
/// conversation as it stands now. The question is edited after the answer was
/// cut off; continuing the answer still sends the original question, byte for
/// byte — the model finishes the answer it was writing, to the prompt it was
/// writing it to, and the engine's cached prefix for that request still
/// applies. The edited question belongs to a fresh answer (a regeneration).
#[test]
fn a_continuation_sends_the_request_its_answer_was_written_to() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ContinueAfterLength {
                cut: Cut::Answer,
                again: false,
            },
            ..MockConfig::default()
        });
        with_account(&core);
        let cut = core
            .runtime()
            .block_on(core.chat("How do tides work?".into(), MODEL.into(), None))
            .expect("the cut-off turn");
        let question = post_at(&core, &cut.space_id, 0).action_id;
        core.runtime()
            .block_on(core.edit_post(question, "Why is the sky blue?".into()))
            .expect("edit the question after the cut");
        let answer = post_at(&core, &cut.space_id, 1);
        assert!(
            answer.continuable,
            "an edited question does not take the verb away"
        );

        core.runtime()
            .block_on(core.continue_answer(answer.action_id))
            .expect("the continuation");
        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 2);
        assert_continues(&bodies[0], &bodies[1], "content");
        let sent = bodies[1].to_string();
        assert!(sent.contains("How do tides work?"), "the original question");
        assert!(!sent.contains("Why is the sky blue?"), "never the edit");
    });
}

/// **Continue is offered exactly while the door would take it**: the author
/// still answers in this space, with the model that wrote the answer. Change
/// the author's model, or take the author out of the space, and the post stops
/// being continuable — and the door refuses it before anything is sent.
#[test]
fn continue_is_offered_only_while_its_author_can_continue() {
    for change in ["model", "membership"] {
        run(move || {
            let (mock, core, _dir) = setup(MockConfig {
                chat: ChatBehavior::ContinueAfterLength {
                    cut: Cut::Reasoning,
                    again: false,
                },
                ..MockConfig::default()
            });
            with_account(&core);
            let cut = core
                .runtime()
                .block_on(core.chat("How do tides work?".into(), MODEL.into(), None))
                .expect("the cut-off turn");
            let answer = post_at(&core, &cut.space_id, 1);
            assert!(
                answer.continuable,
                "{change}: continuable before the change"
            );
            let author = core
                .runtime()
                .block_on(core.test_space_actions(cut.space_id.clone()))
                .expect("raw actions")
                .into_iter()
                .find(|a| a.id == answer.action_id)
                .expect("the answer")
                .participant_id;
            match change {
                "model" => core
                    .runtime()
                    .block_on(core.update_space_participant(
                        author,
                        eidola_app_core::ParticipantUpdate {
                            label: None,
                            model_ref: Some(Some("another-model".into())),
                            system_prompt: None,
                            notify_policy: None,
                            reasoning_effort: None,
                            seed: None,
                        },
                        eidola_app_core::ExpectedScope::Any,
                    ))
                    .expect("change the author's model"),
                _ => {
                    core.runtime()
                        .block_on(core.remove_space_participant(cut.space_id.clone(), author))
                        .expect("take the author out of the space");
                }
            }
            let answer = post_at(&core, &cut.space_id, 1);
            assert!(!answer.continuable, "{change}: no longer offered");
            let hits = mock.chat_hits();
            let (refused, _, _) = continue_streaming(&core, &answer.action_id);
            assert!(
                matches!(refused, Err(AppError::WrongPostKind { .. })),
                "{change}: the door refuses it as what it is; got {refused:?}"
            );
            assert_eq!(mock.chat_hits(), hits, "{change}: nothing was sent");
        });
    }
}

/// An answer whose request the Record could not keep whole (past its retention
/// cap) has no request to continue from, so it is not continuable — offered
/// nowhere, refused at the door — rather than continued from a rebuilt prompt.
#[test]
fn an_answer_whose_request_the_record_cut_is_not_continuable() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ContinueAfterLength {
                cut: Cut::Answer,
                again: false,
            },
            ..MockConfig::default()
        });
        with_account(&core);
        let long = "tide ".repeat((1 << 20) / 5 + 1024);
        let cut = core
            .runtime()
            .block_on(core.chat(long, MODEL.into(), None))
            .expect("the cut-off turn");
        assert!(cut.truncated);
        assert!(
            !cut.continuable,
            "the result says so too, so a caller suggests no continuation"
        );
        let answer = post_at(&core, &cut.space_id, 1);
        assert!(answer.truncated && !answer.continuable);
        let hits = mock.chat_hits();
        let refused = core
            .runtime()
            .block_on(core.continue_answer(answer.action_id));
        assert!(
            matches!(refused, Err(AppError::WrongPostKind { .. })),
            "got {refused:?}"
        );
        assert_eq!(mock.chat_hits(), hits);
    });
}

/// **Continue is offered only where the stored text is exactly what the model
/// generated.** An engine that cut the answer off inside something its parser
/// drops (an unfinished tool call) says so (`continuable: false`): the answer is
/// still written and marked, but not continuable — offered nowhere, refused at
/// the door — since continuing it would resume before the
/// dropped text rather than where generation stopped.
#[test]
fn an_answer_cut_inside_what_the_engine_dropped_is_not_continuable() {
    run(move || {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ContinueAfterLength {
                cut: Cut::Dropped,
                again: false,
            },
            ..MockConfig::default()
        });
        with_account(&core);
        let cut = {
            let (tx, events_rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
            core.runtime().block_on(async {
                let chat = core.chat_stream("How do tides work?".into(), MODEL.into(), None, tx);
                let (res, _) = tokio::join!(chat, collect_deltas(events_rx));
                res
            })
        }
        .expect("the cut-off turn");
        assert!(cut.truncated);
        assert!(!cut.continuable);
        let answer = post_at(&core, &cut.space_id, 1);
        assert!(answer.truncated && !answer.continuable);
        let hits = mock.chat_hits();
        let refused = core
            .runtime()
            .block_on(core.continue_answer(answer.action_id));
        assert!(
            matches!(refused, Err(AppError::WrongPostKind { .. })),
            "got {refused:?}"
        );
        assert_eq!(mock.chat_hits(), hits, "nothing was sent");
    });
}

/// The raw text of a call a length cut off, as an unfinished item holds it.
const CUT_CALL: &str = "<tool_call>\n<function=echo>\n<parameter=text>\nhalf";

fn unfinished(raw: &str) -> serde_json::Value {
    serde_json::json!({"type": "unfinished", "content": raw})
}

fn said(text: &str) -> serde_json::Value {
    serde_json::json!({"type": "message", "content": text})
}

/// A gateway that answers the first requests with `items`, each stopped at its
/// ceiling or not, and says of every one that stopped that it can be continued.
/// The turns offer a tool, and the model is dear enough that each request asks
/// for the first rung, far under the model's limit.
fn scripted(items: &[(Vec<serde_json::Value>, bool)]) -> (MockServer, AppCore, tempfile::TempDir) {
    let scripts = items
        .iter()
        .map(|(items, cut)| chat_harness::items::Script {
            items: items.clone(),
            output_tokens: if *cut { 8_192 } else { 10 },
            cut: *cut,
        })
        .collect();
    let (mock, core, dir) = setup(MockConfig {
        chat: ChatBehavior::StreamingWithMetadataRefund,
        items_script: std::sync::Arc::new(std::sync::Mutex::new(scripts)),
        token_rates: chat_harness::ONE_RUNG_RATES,
        ..ladder_config(ChatBehavior::OkBlocking, 131_072)
    });
    with_account(&core);
    with_echo_tool(&core);
    (mock, core, dir)
}

/// What a turn emitted, whatever its space's id.
fn emitted(rx: &mut tokio::sync::broadcast::Receiver<ChangeEvent>, space: &str) -> Vec<String> {
    drain(rx)
        .iter()
        .map(|change| format!("{change:?}").replace(space, "the space"))
        .collect()
}

/// **An answer that a length cut inside a call keeps what it had finished, and
/// nothing of the call.** Cut after text, after a finished call (which runs, and
/// the turn goes on), in the round after that, or with nothing before it: the
/// Record's rows, the posts, what the caller watches and what the next turn
/// sends hold none of the raw text. The answer is marked as cut off, is not
/// gone on with though there is room and the engine says it could be, and is
/// not offered to be. Its holds settle, and it emits, as the same answer does
/// when it ends by itself.
#[test]
fn an_answer_cut_inside_a_call_keeps_only_what_it_finished() {
    run(|| {
        let call = || {
            serde_json::json!({"type": "function_call", "call_id": tool_call_id(1),
                "name": TOOL_NAME, "arguments": "{\"text\":\"round-1\"}"})
        };
        // Each request's items before the cut, whether it is cut, and the rows
        // the turn leaves.
        type Requests = Vec<(Vec<serde_json::Value>, bool)>;
        let cases: [(&str, Requests, &str, &[&str]); 5] = [
            (
                "after text",
                vec![(vec![said("Looking it up.")], true)],
                "Looking it up.",
                &["user_input", "inference"],
            ),
            (
                "after a finished call",
                vec![
                    (vec![said("One moment."), call()], true),
                    (vec![said("High at noon.")], false),
                ],
                "High at noon.",
                &["user_input", "tool_call", "tool_result", "inference"],
            ),
            (
                "in the round after a call",
                vec![(vec![call()], false), (vec![said("High at noon.")], true)],
                "High at noon.",
                &["user_input", "tool_call", "tool_result", "inference"],
            ),
            (
                "with nothing before it",
                vec![(vec![], true)],
                "",
                &["user_input", "inference"],
            ),
            (
                "before a call was begun",
                vec![(vec![said("Done with that.")], true)],
                "Done with that.",
                &["user_input", "inference"],
            ),
        ];
        for (case, requests, content, kinds) in cases {
            let raw = if case == "before a call was begun" {
                ""
            } else {
                CUT_CALL
            };
            let cut: Requests = requests
                .iter()
                .map(|(items, cut)| {
                    let mut items = items.clone();
                    items.extend(cut.then(|| unfinished(raw)));
                    (items, *cut)
                })
                .collect();
            let whole: Requests = requests.iter().map(|(i, _)| (i.clone(), false)).collect();
            let ends_cut = requests.last().unwrap().1;

            let (mock, core, _dir) = scripted(&cut);
            let mut rx = core.subscribe_changes();
            let (result, streamed, reasoning) = ladder_turn(&core, "When is high tide?");
            let result = result.unwrap_or_else(|e| panic!("{case}: {e}"));
            let emissions = emitted(&mut rx, &result.space_id);

            let asked = mock.items_bodies();
            assert_eq!(asked.len(), requests.len(), "{case}: not gone on with");
            for body in &asked {
                assert!(body.get("tools").is_some(), "{case}");
                assert_eq!(body["max_output_tokens"], 8_192, "{case}: there is room");
            }
            assert_eq!(result.content, content, "{case}");
            assert!(streamed.ends_with(content), "{case}: {streamed:?}");
            assert!(!streamed.contains('<') && reasoning.is_empty(), "{case}");
            assert_eq!(result.truncated, ends_cut, "{case}");
            assert!(!result.continuable, "{case}");

            // What is stored.
            let space = result.space_id.clone();
            let actions = core.runtime().block_on(core.test_space_actions(space));
            let actions = actions.expect("raw actions");
            let stored: Vec<&str> = actions.iter().map(|a| a.action_type.as_str()).collect();
            assert_eq!(stored, kinds, "{case}");
            for block in actions.iter().flat_map(|a| &a.blocks) {
                assert!(
                    !format!("{block:?}").contains("tool_call>"),
                    "{case}: {block:?}"
                );
            }
            let answer = actions.last().unwrap();
            assert_eq!(Some(&answer.id), result.response_action_id.as_ref());
            assert_eq!(
                answer.blocks.len(),
                usize::from(!content.is_empty()),
                "{case}"
            );
            if kinds.len() == 4 {
                let found = actions[2].blocks[0].text_content.as_deref();
                assert_eq!(found, Some(tool_result_text(1).as_str()), "{case}: it ran");
            }
            let post = post_at(&core, &result.space_id, 1);
            assert_eq!(post.action_id, answer.id);
            assert!(post.truncated == ends_cut && !post.continuable, "{case}");
            assert_eq!(block_text(&post), content, "{case}");

            // The Record's own copy of the exchange is the whole stream.
            let rows = completion_rows(&core);
            assert_eq!(rows.len(), requests.len(), "{case}");
            let bodies = rows.iter().map(|row| request_detail(&core, &row.id));
            let bodies: Vec<String> = bodies
                .map(|row| {
                    assert!(row.action_id.is_some(), "{case}: an action's own");
                    String::from_utf8(row.response_body.unwrap()).unwrap()
                })
                .collect();
            let holds = |body: &String| body.contains("\"unfinished\"");
            assert_eq!(bodies.iter().filter(|b| holds(b)).count(), 1, "{case}");

            // Its holds: one a request, settled by what the answers carried.
            assert_settled(&core);
            assert_eq!(settled_credentials(&core), requests.len(), "{case}");
            assert_eq!(mock.refund_hits(), 0, "{case}: in band");
            assert_eq!(mock.hold_mismatches(), 0, "{case}");

            // As the same answer that ended by itself.
            let (_mock, twin, _dir) = scripted(&whole);
            let mut rx = twin.subscribe_changes();
            let (ended, _, _) = ladder_turn(&twin, "When is high tide?");
            let ended = ended.expect("the whole answer");
            assert!(!ended.truncated);
            assert_eq!(emissions, emitted(&mut rx, &ended.space_id), "{case}");
            assert_eq!(result.credits_charged, ended.credits_charged, "{case}");

            // It cannot be continued, and the next turn sends none of the text.
            let hits = mock.chat_hits();
            let refused = core
                .runtime()
                .block_on(core.continue_answer(post.action_id));
            assert!(
                matches!(refused, Err(AppError::WrongPostKind { .. })),
                "{case}: {refused:?}"
            );
            assert_eq!(mock.chat_hits(), hits, "{case}: nothing was sent");
            let space = Some(result.space_id.clone());
            let next = core
                .runtime()
                .block_on(core.chat("And low?".into(), MODEL.into(), space));
            next.unwrap_or_else(|e| panic!("{case}: the next turn: {e}"));
            let bodies = mock.items_bodies();
            let sent = bodies.last().unwrap()["input"].as_array().unwrap();
            for item in sent {
                assert_ne!(item["type"], "unfinished", "{case}");
                assert!(!item.to_string().contains("tool_call>"), "{case}: {item}");
            }
            assert_eq!(mock.contract_refusals(), Vec::<String>::new(), "{case}");
        }
    });
}

/// **An answer already being continued that is then cut inside a call** is
/// written once, whole up to the call, and is gone on with no further.
#[test]
fn a_continued_answer_cut_inside_a_call_is_written_up_to_it() {
    run(|| {
        let (mock, core, _dir) = scripted(&[
            (vec![said("The moon ")], true),
            (vec![said("pulls."), unfinished(CUT_CALL)], true),
        ]);
        let (result, streamed, _) = ladder_turn(&core, "Why are there tides?");
        let result = result.expect("the answer so far");
        assert_eq!(result.content, "The moon pulls.");
        assert_eq!(streamed, "The moon pulls.");
        assert!(result.truncated && !result.continuable);
        assert_eq!(mock.chat_hits(), 2, "continued once, and not again");
        let posts = core
            .runtime()
            .block_on(core.get_space_tree(result.space_id.clone()))
            .expect("tree");
        assert_eq!(posts.len(), 2);
        assert_eq!(block_text(&posts[1]), "The moon pulls.");
        assert!(posts[1].truncated && !posts[1].continuable);
        assert_settled(&core);
        assert_eq!(settled_credentials(&core), 2);
        assert_eq!(mock.hold_mismatches(), 0);
    });
}

/// **An answer that said it can no longer be continued is not**, whatever its
/// ending says: cut off in plain text, it is written and marked, and neither
/// gone on with nor offered to be. One that ends by itself is whole.
#[test]
fn an_answer_that_said_it_cannot_be_continued_is_not() {
    run(|| {
        let notice = chat_harness::items::not_continuable;
        for (case, items, cut) in [
            ("before its text", vec![notice(), said("The moon.")], true),
            ("after its text", vec![said("The moon."), notice()], true),
            ("not cut", vec![said("The moon."), notice()], false),
        ] {
            let (mock, core, _dir) = scripted(&[(items, cut)]);
            let mut rx = core.subscribe_changes();
            let (result, streamed, _) = ladder_turn(&core, "Why are there tides?");
            let result = result.unwrap_or_else(|e| panic!("{case}: {e}"));
            assert_eq!(result.content, "The moon.", "{case}");
            assert_eq!(streamed, "The moon.", "{case}");
            assert_eq!(result.truncated, cut, "{case}");
            assert!(!result.continuable, "{case}");
            assert_eq!(mock.chat_hits(), 1, "{case}: not continued");
            let changes = drain(&mut rx);
            for expected in [
                Change::Space(result.space_id.clone()),
                Change::Wallet(eidola_app_core::EIDOLA_BACKEND_ID.to_string()),
                Change::Record,
            ] {
                assert!(changes.contains(&expected), "{case}: {expected:?}");
            }
            let post = post_at(&core, &result.space_id, 1);
            assert!(post.truncated == cut && !post.continuable, "{case}");
            assert_eq!(block_text(&post), "The moon.", "{case}");
            assert_settled(&core);
            let refused = core
                .runtime()
                .block_on(core.continue_answer(post.action_id));
            assert!(
                matches!(refused, Err(AppError::WrongPostKind { .. })),
                "{case}: {refused:?}"
            );
            assert_eq!(mock.chat_hits(), 1, "{case}: nothing was sent");
        }
    });
}

/// A header-shaped first line this app strips from an answer makes the stored
/// text differ from what was generated, so that answer is not continuable
/// either, whatever the engine said of its own output.
#[test]
fn an_answer_whose_header_line_was_stripped_is_not_continuable() {
    run(|| {
        let (_mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::HeaderThenLength,
            ..MockConfig::default()
        });
        with_account(&core);
        let cut = core
            .runtime()
            .block_on(core.chat("How do tides work?".into(), MODEL.into(), None))
            .expect("the cut-off turn");
        assert!(cut.truncated && !cut.continuable);
        assert!(!post_at(&core, &cut.space_id, 1).continuable);
    });
}

/// The door refuses what it cannot continue **before anything is spent**: an
/// answer that finished, and a post that is not an agent's answer at all. No
/// request goes out, nothing is written, no credential moves.
#[test]
fn only_an_answer_that_stopped_at_its_ceiling_can_be_continued() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig::default());
        with_account(&core);
        let res = core
            .runtime()
            .block_on(core.chat("hello".into(), MODEL.into(), None))
            .expect("chat");
        let tree = core
            .runtime()
            .block_on(core.get_space_tree(res.space_id.clone()))
            .expect("tree");
        assert!(tree.iter().all(|p| !p.continuable));
        let hits = mock.chat_hits();
        let mut rx = core.subscribe_changes();

        for target in [tree[1].action_id.clone(), tree[0].action_id.clone()] {
            let (refused, _, _) = continue_streaming(&core, &target);
            assert!(
                matches!(refused, Err(AppError::WrongPostKind { .. })),
                "got {refused:?}"
            );
            let refused = core.runtime().block_on(core.continue_answer(target));
            assert!(
                matches!(refused, Err(AppError::WrongPostKind { .. })),
                "got {refused:?}"
            );
        }
        assert_eq!(mock.chat_hits(), hits, "no request went out");
        let after = core
            .runtime()
            .block_on(core.get_space_tree(res.space_id))
            .expect("tree");
        assert_eq!(after.len(), 2);
        assert_eq!(after[1].generation_count, 1, "nothing was written");
        let changes = drain(&mut rx);
        assert!(
            !changes.iter().any(|c| matches!(c, Change::Wallet(_))),
            "got {changes:?}"
        );
    });
}

/// A continuation is paid like any turn: its own hold, sized by the shared
/// pricing contract over what it sends — the partial message's reasoning
/// included — at the same completion ceiling, and settled.
#[test]
fn a_continuation_is_held_over_what_it_sends() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ContinueAfterLength {
                cut: Cut::Answer,
                again: false,
            },
            ..MockConfig::default()
        });
        with_account(&core);
        let cut = core
            .runtime()
            .block_on(core.chat("How do tides work?".into(), MODEL.into(), None))
            .expect("the cut-off turn");
        core.runtime()
            .block_on(core.continue_answer(cut.response_action_id.unwrap()))
            .expect("the continuation");

        let bodies = mock.chat_bodies();
        let charges = mock.chat_charges();
        assert_eq!(charges.len(), 2, "each request held its own credential");
        // The harness's rates are 1 credit a prompt token and 1 a completion
        // token, so a hold is the contract's prompt tokens plus the ceiling.
        for (body, charge) in bodies.iter().zip(&charges) {
            let prompt = contract_prompt_tokens(body);
            let ceiling = body["max_completion_tokens"].as_u64().unwrap();
            assert_eq!(
                *charge,
                Some(chat_harness::REQUEST_FEE + u128::from(prompt + ceiling)),
                "{body}"
            );
        }
        let sent: Vec<Item> =
            serde_json::from_value(mock.items_bodies()[1]["input"].clone()).unwrap();
        let reasoning = sent
            .iter()
            .find(|item| matches!(item, Item::Reasoning { .. }))
            .expect("the reasoning so far is sent");
        assert!(
            reasoning.priced_bytes() > 0,
            "the reasoning it sends is charged"
        );
    });
}

/// The completion ceiling is the model's own declared output limit when its
/// catalog row declares one, rather than a fixed 4096, and the hold covers it.
/// Undeclared, it stays at the fallback, which the truncating behaviours
/// report as the budget spent ([`CEILING_TOKENS`]).
#[test]
fn the_ceiling_is_the_models_declared_output_limit() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            declared_max_output: Some(6_000),
            ..MockConfig::default()
        });
        with_account(&core);
        core.runtime()
            .block_on(core.chat("hello".into(), MODEL.into(), None))
            .expect("chat");
        let body = mock.chat_bodies().pop().unwrap();
        assert_eq!(body["max_completion_tokens"], 6_000);

        // The catalog's context window bounds it.
        let (mock, core, _dir) = setup(MockConfig {
            declared_max_output: Some(100_000),
            ..MockConfig::default()
        });
        with_account(&core);
        core.runtime()
            .block_on(core.chat("hello".into(), MODEL.into(), None))
            .expect("chat");
        assert_eq!(
            mock.chat_bodies().pop().unwrap()["max_completion_tokens"],
            8192
        );

        let (mock, core, _dir) = setup(MockConfig::default());
        with_account(&core);
        core.runtime()
            .block_on(core.chat("hello".into(), MODEL.into(), None))
            .expect("chat");
        assert_eq!(
            mock.chat_bodies().pop().unwrap()["max_completion_tokens"],
            CEILING_TOKENS
        );
    });
}

// ===========================================================================
// An answer whose stream is lost
//
// The gateway's stream can be lost with its answer under way: the connection
// dies, goes silent, or ends with its refunds and no `[DONE]`. The turn settles
// that request, then goes on with the answer from what arrived, a few times at
// most and never with a conversion, and otherwise writes what arrived to be
// continued, unless that would leave the person with less than they had.
// ===========================================================================

/// `text` as the gateway's whole answer to one request.
fn whole(text: &str) -> chat_harness::items::Script {
    items_answer(vec![said(text)])
}

fn items_answer(items: Vec<serde_json::Value>) -> chat_harness::items::Script {
    chat_harness::items::Script {
        items,
        output_tokens: 10,
        cut: false,
    }
}

/// [`whole`], stopped at its ceiling, to be continued.
fn at_ceiling(text: &str) -> chat_harness::items::Script {
    chat_harness::items::Script {
        items: vec![said(text)],
        output_tokens: 8_192,
        cut: true,
    }
}

fn thought(text: &str) -> serde_json::Value {
    serde_json::json!({"type": "reasoning", "content": text})
}

fn echo_call(round: u64) -> serde_json::Value {
    serde_json::json!({"type": "function_call", "call_id": tool_call_id(round),
        "name": TOOL_NAME, "arguments": "{\"text\":\"round-1\"}"})
}

/// A scripted answer's events are `response.created`, then of each item its
/// start, two halves of its text and its end. These are the ones after which a
/// stream holding one message has all of its text, has ended that message, has
/// half of its text, and has nothing of it.
const ALL_TEXT: chat_harness::items::At = chat_harness::items::At::Event(4);
const TEXT_DONE: chat_harness::items::At = chat_harness::items::At::Event(5);
const HALF_TEXT: chat_harness::items::At = chat_harness::items::At::Event(3);
const CREATED: chat_harness::items::At = chat_harness::items::At::Event(1);

/// A gateway that gives `scripts` to its first requests and loses each stream
/// as `lost` says, to a core that asks for settlements without waiting long.
fn losing(
    scripts: Vec<chat_harness::items::Script>,
    lost: &[(chat_harness::items::At, chat_harness::items::Cut)],
    config: MockConfig,
) -> (MockServer, AppCore, tempfile::TempDir) {
    let (mock, core, dir) = setup(MockConfig {
        chat: match config.chat {
            long @ ChatBehavior::LongAnswer { .. } => long,
            _ => ChatBehavior::StreamingWithMetadataRefund,
        },
        items_script: chat_harness::items::scripts(scripts),
        tampers: if lost.is_empty() {
            config.tampers.clone()
        } else {
            chat_harness::items::cuts(lost)
        },
        ..config
    });
    core.set_turn_stream_idle_for_test(std::time::Duration::from_millis(400));
    core.set_resume_ask_wait_for_test(std::time::Duration::from_millis(20));
    with_account(&core);
    (mock, core, dir)
}

/// The spends the gateway was presented, each of them once.
fn spends(mock: &MockServer) -> usize {
    let seen: Vec<String> = mock.chat_nullifiers().into_iter().flatten().collect();
    let once: std::collections::HashSet<&String> = seen.iter().collect();
    assert_eq!(once.len(), seen.len(), "no credential was spent twice");
    assert_eq!(mock.hold_mismatches(), 0, "every hold was its worst case");
    assert_eq!(seen.len() as u64, mock.chat_hits(), "one credential each");
    seen.len()
}

/// No spend reached the gateway before the one ahead of it had its final
/// refund.
fn assert_each_settled_first(mock: &MockServer) {
    let log = mock.settlements();
    let rounds: Vec<&[&str]> = log.split(|s| *s == "spend").skip(1).collect();
    for round in &rounds[..rounds.len() - 1] {
        assert_eq!(round.last(), Some(&"refund"), "{log:?}");
    }
}

/// The last item each request sent.
fn last_sent(mock: &MockServer) -> Vec<serde_json::Value> {
    mock.items_bodies()
        .iter()
        .map(|b| b["input"].as_array().unwrap().last().unwrap().clone())
        .collect()
}

fn begun_message(text: &str) -> serde_json::Value {
    serde_json::json!({"type": "message", "role": "assistant", "content": text,
        "status": "incomplete"})
}

/// **An answer whose stream is lost is gone on with from what arrived**,
/// however it was lost, whether or not the message itself had ended: once the
/// request has settled, the next sends the text
/// back to be continued and the turn ends with one answer holding both parts,
/// both requests its own, and the caller shown exactly it.
#[test]
fn an_answer_whose_stream_is_lost_is_gone_on_with() {
    use chat_harness::items::Cut;
    for lost in [Cut::Abort, Cut::End, Cut::Refund, Cut::Silence] {
        for (at, arrived) in [
            (ALL_TEXT, "The tide turns "),
            (HALF_TEXT, "The tid"),
            (TEXT_DONE, "The tide turns "),
        ] {
            run(move || {
                let (mock, core, _dir) = losing(
                    vec![whole("The tide turns "), whole("at noon.")],
                    &[(at, lost)],
                    MockConfig::default(),
                );
                let (result, content, _) = ladder_turn(&core, "When is high tide?");
                let result = result.unwrap_or_else(|e| panic!("{lost:?}: {e}"));
                assert_eq!(result.content, format!("{arrived}at noon."), "{lost:?}");
                assert_eq!(content, result.content);
                assert!(!result.truncated);
                assert_eq!(spends(&mock), 2);
                assert_each_settled_first_unless_in_band(&mock, lost);
                let sent = last_sent(&mock);
                assert_eq!(sent[1], begun_message(arrived), "{lost:?}");
                let answers = inferences(&core, &result.space_id);
                assert_eq!(answers.len(), 1);
                assert_settled(&core);

                // Both requests are the answer's, and the lost one says so.
                let rows = completion_rows(&core);
                assert_eq!(rows.len(), 2);
                assert!(rows[1].error.is_some() && rows[0].error.is_none());
                for row in &rows {
                    let detail = request_detail(&core, &row.id);
                    assert_eq!(
                        detail.action_id,
                        Some(answers[0].action_id.clone()),
                        "{lost:?}"
                    );
                }
            });
        }
    }
}

fn assert_each_settled_first_unless_in_band(mock: &MockServer, lost: chat_harness::items::Cut) {
    if lost == chat_harness::items::Cut::Refund {
        assert_eq!(mock.refund_hits(), 0, "the refund came with the stream");
    } else {
        assert_each_settled_first(mock);
    }
}

/// **A turn goes on by itself three times and no more**, whatever lies between
/// the losses: here a tool round and a continuation past a ceiling. Counted by
/// the spends the gateway saw: the turn's own three requests and three more.
/// What arrived is then written, to be continued.
#[test]
fn a_turn_goes_on_three_times_whatever_its_rounds() {
    use chat_harness::items::{Cut, Tamper};
    run(|| {
        let keep = || Tamper::default();
        let lose = || Tamper {
            warn: None,
            cut: Some((ALL_TEXT, Cut::Abort)),
        };
        let tampers = [
            lose(), // the first request, then the first resume:
            keep(), // it calls the tool,
            lose(), // the round after is lost, then the second resume:
            keep(), // it stops at its ceiling,
            lose(), // the continuation is lost, then the third resume
            lose(), // is lost too, and is the last.
            lose(),
            lose(),
        ];
        let (mock, core, _dir) = losing(
            vec![
                whole("Let me look. "),
                items_answer(vec![said("Now. "), echo_call(1)]),
                whole("High "),
                at_ceiling("at "),
                whole("noon, "),
                whole("I think, "),
                whole("not reached"),
            ],
            &[],
            MockConfig {
                tampers: std::sync::Arc::new(std::sync::Mutex::new(tampers.into())),
                token_rates: chat_harness::ONE_RUNG_RATES,
                ..ladder_config(ChatBehavior::OkBlocking, 131_072)
            },
        );
        with_echo_tool(&core);
        let (result, _, _) = ladder_turn(&core, "When is high tide?");
        let result = result.expect("what arrived is written");
        assert_eq!(spends(&mock), 6, "three of the turn's own and three more");
        assert_eq!(result.content, "High at noon, I think, ");
        assert!(result.truncated && result.continuable);
        assert_eq!(
            action_kinds(&core, &result.space_id),
            ["user_input", "tool_call", "tool_result", "inference"]
        );
        // A whole answer's refund comes with it; a lost one's is asked for.
        let (lost, kept) = (&["spend", "refund"][..], &["spend"][..]);
        let expected = [lost, kept, lost, kept, lost, lost].concat();
        assert_eq!(mock.settlements(), expected);
        assert_settled(&core);
    });
}

/// **A request that went on and added nothing is the last one.** An answer that
/// never gave any text is asked for once more, as it first was.
#[test]
fn a_resume_that_adds_nothing_is_the_last() {
    use chat_harness::items::Cut;
    run(|| {
        let lost = [
            (ALL_TEXT, Cut::Abort),
            (CREATED, Cut::Abort),
            (ALL_TEXT, Cut::Abort),
        ];
        let scripts = vec![whole("The tide "), whole("turns "), whole("at noon.")];
        let (mock, core, _dir) = losing(scripts, &lost, MockConfig::default());
        let (result, _, _) = ladder_turn(&core, "When is high tide?");
        let result = result.expect("what arrived is written");
        assert_eq!(result.content, "The tide ");
        assert!(result.truncated && result.continuable);
        assert_eq!(spends(&mock), 2);
        assert_settled(&core);
    });
    run(|| {
        let lost = [(CREATED, Cut::Abort); 3];
        let (mock, core, _dir) = losing(vec![], &lost, MockConfig::default());
        let (result, _, _) = ladder_turn(&core, "When is high tide?");
        let err = result.expect_err("nothing arrived");
        assert!(matches!(err, AppError::Network { .. }), "{err:?}");
        assert_eq!(spends(&mock), 2);
        let bodies = mock.items_bodies();
        assert_eq!(bodies[0]["input"], bodies[1]["input"], "asked as it was");
        assert!(inferences(&core, &only_space(&core)).is_empty());
        assert_settled(&core);
    });
}

/// **Nothing is spent while the lost request is unsettled or its refund is
/// provisional**, and account credit is never converted for it. Where the
/// gateway never settles it, the answer so far is written and no second spend
/// is made.
#[test]
fn a_lost_stream_settles_before_anything_more_is_spent() {
    use chat_harness::items::Cut;
    let config = |refund| MockConfig {
        refund,
        balance: 100 * DEFAULT_ALLOCATION_CREDITS,
        ..MockConfig::default()
    };
    let lost = [(ALL_TEXT, Cut::Abort)];
    let scripts = || vec![whole("The tide turns "), whole("at noon.")];
    for refund in [RefundMode::ProvisionalFirst(4), RefundMode::FailFirst(4)] {
        run(move || {
            let (mock, core, _dir) = losing(scripts(), &lost, config(refund));
            // A wallet that could pay beside the unsettled hold.
            core.runtime()
                .block_on(core.account_allocate("eidola", DEFAULT_ALLOCATION_CREDITS))
                .expect("a second token");
            let converted = mock.issuance_debits();
            let (result, _, _) = ladder_turn(&core, "When is high tide?");
            assert_eq!(
                result.expect("a whole answer").content,
                "The tide turns at noon."
            );
            let log = mock.settlements();
            assert_eq!(log[0], "spend");
            assert!(
                log[1..5].iter().all(|s| *s != "spend" && *s != "refund"),
                "{log:?}"
            );
            assert_eq!(log[5..7], ["refund", "spend"], "{log:?}");
            assert_eq!(spends(&mock), 2);
            assert_eq!(mock.issuance_debits(), converted, "nothing was converted");
        });
    }
    for refund in [RefundMode::ProvisionalFirst(u64::MAX), RefundMode::Fail] {
        run(move || {
            let (mock, core, _dir) = losing(scripts(), &lost, config(refund));
            core.runtime()
                .block_on(core.account_allocate("eidola", DEFAULT_ALLOCATION_CREDITS))
                .expect("a second token");
            let converted = mock.issuance_debits();
            let (result, _, _) = ladder_turn(&core, "When is high tide?");
            let result = result.expect("what arrived is written");
            assert_eq!(result.content, "The tide turns ");
            assert!(result.truncated && result.continuable);
            assert_eq!(spends(&mock), 1);
            assert_eq!(mock.refund_hits(), 8, "asked at once, then seven times");
            assert_eq!(mock.issuance_debits(), converted, "nothing was converted");
            assert_eq!(spending_credentials(&core).len(), 1, "left to recovery");
        });
    }
}

/// **Going on never converts account credit**, though there is plenty and the
/// wallet cannot pay: whoever can cut a connection must not choose when this
/// person converts. The answer so far is written instead.
#[test]
fn going_on_with_a_lost_answer_converts_nothing() {
    use chat_harness::items::Cut;
    run(|| {
        let (mock, core, _dir) = losing(
            vec![whole("The tide turns "), whole("at noon.")],
            &[(ALL_TEXT, Cut::Abort)],
            MockConfig {
                balance: 100 * DEFAULT_ALLOCATION_CREDITS,
                // The lost request is charged nearly all its hold, and the
                // wallet's one token holds little more than one.
                refund: RefundMode::ChargedEarly(4_000),
                ..MockConfig::default()
            },
        );
        core.test_set_issuance_timeouts(
            std::time::Duration::from_secs(5),
            std::time::Duration::from_millis(300),
        );
        core.runtime()
            .block_on(core.account_allocate("eidola", 6_000))
            .expect("a small token");
        let converted = mock.issuance_debits();
        let (result, _, _) = ladder_turn(&core, "When is high tide?");
        let result = result.expect("what arrived is written");
        assert_eq!(result.content, "The tide turns ");
        assert!(result.truncated && result.continuable);
        assert_eq!(spends(&mock), 1);
        assert_eq!(mock.issuance_debits(), converted, "nothing was converted");
        assert_settled(&core);
    });
}

/// **A regeneration cut off by a lost stream replaces nothing with less**: the
/// old answer stays, unless the new one had already stopped at a ceiling, which
/// is written as it stood there.
#[test]
fn a_lost_regeneration_never_replaces_an_answer_with_what_was_cut_off() {
    use chat_harness::items::{At, Cut, Tamper};
    for reached_ceiling in [false, true] {
        run(move || {
            let keep = Tamper::default();
            let lose = |at| Tamper {
                warn: None,
                cut: Some((at, Cut::Abort)),
            };
            let (mut scripts, mut tampers) = (vec![whole("The old answer.")], vec![keep.clone()]);
            if reached_ceiling {
                scripts.push(at_ceiling("New, "));
                tampers.push(keep);
            }
            scripts.extend([whole("longer "), whole("and ")]);
            tampers.extend([lose(ALL_TEXT), lose(At::Event(1))]);
            let (mock, core, _dir) = losing(
                scripts,
                &[],
                MockConfig {
                    tampers: std::sync::Arc::new(std::sync::Mutex::new(tampers.into())),
                    token_rates: chat_harness::ONE_RUNG_RATES,
                    ..ladder_config(ChatBehavior::OkBlocking, 131_072)
                },
            );
            let (first, _, _) = ladder_turn(&core, "When is high tide?");
            let first = first.expect("the old answer");
            let old = first.response_action_id.unwrap();
            let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
            let (result, _) = core.runtime().block_on(async {
                let regen = core.regenerate_stream(old.clone(), MODEL.into(), tx);
                tokio::join!(regen, collect_deltas(rx))
            });
            let tip = inferences(&core, &first.space_id).pop().unwrap();
            if reached_ceiling {
                let result = result.expect("what stopped at its ceiling is written");
                assert_eq!(result.content, "New, ");
                assert!(result.truncated && result.continuable);
                assert_eq!(tip.generation_count, 2);
            } else {
                let err = result.expect_err("nothing is written");
                assert!(matches!(err, AppError::Network { .. }), "{err:?}");
                assert_eq!((tip.action_id, tip.generation_count), (old, 1));
            }
            assert_eq!(spends(&mock), 3 + usize::from(reached_ceiling));
            assert_settled(&core);
        });
    }
}

/// **A continued answer whose stream is lost keeps what it had**: what it
/// gained is written after it, and where it gained nothing it is left as it
/// was.
#[test]
fn a_lost_continuation_keeps_the_answer_it_continues() {
    use chat_harness::items::{Cut, Tamper};
    for gains in [false, true] {
        run(move || {
            let lose = |at| Tamper {
                warn: None,
                cut: Some((at, Cut::Abort)),
            };
            let at = if gains { ALL_TEXT } else { CREATED };
            let (mock, core, _dir) = losing(
                vec![at_ceiling("The tide "), whole("turns "), whole("at noon.")],
                &[],
                MockConfig {
                    // The whole limit, so that the turn itself does not go on.
                    declared_max_output: Some(8_192),
                    context_length: Some(262_144),
                    tampers: std::sync::Arc::new(std::sync::Mutex::new(
                        [Tamper::default(), lose(at), lose(CREATED)].into(),
                    )),
                    ..MockConfig::default()
                },
            );
            let (first, _, _) = ladder_turn(&core, "When is high tide?");
            let first = first.expect("an answer at its ceiling");
            assert!(first.continuable);
            let old = first.response_action_id.unwrap();
            let (result, content, _) = continue_streaming(&core, &old);
            let tip = inferences(&core, &first.space_id).pop().unwrap();
            if gains {
                let result = result.expect("what it gained is written");
                assert_eq!(result.content, "The tide turns ");
                assert_eq!(content, result.content);
                assert!(result.truncated && result.continuable);
                assert_eq!(tip.generation_count, 2);
            } else {
                let err = result.expect_err("nothing is written");
                assert!(matches!(err, AppError::Network { .. }), "{err:?}");
                assert_eq!((tip.action_id, tip.generation_count), (old.clone(), 1));
            }
            assert_eq!(spends(&mock), 3);
            // Either way it can be continued again, by hand.
            let tip = tip_of(&core, &first.space_id);
            let (again, _, _) = continue_streaming(&core, &tip);
            let again = again.expect("continued");
            assert!(again.content.starts_with("The tide "), "{}", again.content);
            assert_settled(&core);
        });
    }
}

/// The kinds of action a space holds, in order.
fn action_kinds(core: &AppCore, space_id: &str) -> Vec<String> {
    core.runtime()
        .block_on(core.test_space_actions(space_id.to_string()))
        .expect("actions")
        .iter()
        .map(|a| a.action_type.as_str().to_string())
        .collect()
}

fn tip_of(core: &AppCore, space_id: &str) -> String {
    inferences(core, space_id).pop().unwrap().action_id
}

/// **A turn that lost its stream more than ten minutes ago spends nothing**: a
/// computer that slept through them wakes to the answer so far. Judged by the
/// wall clock, as is the wait for the settlement, which ends 90 seconds after
/// the loss however often it was asked for.
#[test]
fn a_turn_that_slept_past_ten_minutes_spends_nothing() {
    use chat_harness::items::Cut;
    let minutes = |n: u64| std::time::Duration::from_secs(60 * n);
    for (slept, answer) in [
        (minutes(9), "The tide turns at noon."),
        (minutes(11), "The tide turns "),
    ] {
        run(move || {
            let scripts = vec![whole("The tide turns "), whole("at noon.")];
            let lost = [(ALL_TEXT, Cut::Refund)];
            let (mock, core, _dir) = losing(scripts, &lost, MockConfig::default());
            core.test_sleep_through(slept);
            let (result, _, _) = ladder_turn(&core, "When is high tide?");
            let result = result.expect("an answer");
            assert_eq!(result.content, answer, "{slept:?}");
            assert_eq!(result.continuable, slept > minutes(10));
            assert_eq!(spends(&mock), 1 + usize::from(slept < minutes(10)));
            assert_settled(&core);
        });
    }
    run(|| {
        let scripts = vec![whole("The tide turns "), whole("at noon.")];
        let config = MockConfig {
            refund: RefundMode::ProvisionalFirst(2),
            ..MockConfig::default()
        };
        let (mock, core, _dir) = losing(scripts, &[(ALL_TEXT, Cut::Abort)], config);
        core.test_sleep_through(std::time::Duration::from_secs(91));
        let (result, _, _) = ladder_turn(&core, "When is high tide?");
        assert_eq!(result.expect("an answer").content, "The tide turns ");
        assert_eq!(mock.refund_hits(), 1, "asked as the stream was lost");
        assert_eq!(spends(&mock), 1);
    });
}

/// **Text from after the gateway said the answer can no longer be continued
/// does not outlive a lost stream**: not in what the caller holds, in what is
/// sent back, nor in what is written. An answer that ends keeps all its text.
#[test]
fn text_after_the_warning_does_not_outlive_a_lost_stream() {
    use chat_harness::items::{Cut, Tamper};
    // The warning comes between the halves of the text.
    let warned = |cut| Tamper { warn: Some(3), cut };
    let lost = Some((chat_harness::items::At::Event(5), Cut::Abort));
    for goes_on in [true, false] {
        run(move || {
            let mut tampers = vec![warned(lost)];
            if !goes_on {
                tampers.push(Tamper {
                    warn: None,
                    cut: Some((CREATED, Cut::Abort)),
                });
            }
            let (mock, core, _dir) = losing(
                vec![whole("The tide turns "), whole("e turns at noon.")],
                &[],
                MockConfig {
                    tampers: std::sync::Arc::new(std::sync::Mutex::new(tampers.into())),
                    ..MockConfig::default()
                },
            );
            let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
            let result = core
                .runtime()
                .block_on(core.chat_stream_reply("hi".into(), MODEL.into(), None, None, tx))
                .expect("an answer");
            let (mut content, mut reasoning) = (String::new(), String::new());
            let mut longest = 0;
            while let Ok(event) = rx.try_recv() {
                event.apply(&mut content, &mut reasoning);
                longest = longest.max(content.len());
            }
            assert!(longest >= "The tide turns ".len(), "the caller saw it all");
            assert_eq!(content, result.content);
            assert_eq!(last_sent(&mock)[1], begun_message("The tid"));
            if goes_on {
                assert_eq!(result.content, "The tide turns at noon.");
            } else {
                assert_eq!(result.content, "The tid");
                assert!(result.truncated && result.continuable);
                let written = inferences(&core, &result.space_id);
                assert_eq!(block_text(&written[0]), "The tid");
            }
        });
    }
    run(move || {
        let (mock, core, _dir) = losing(
            vec![whole("The tide turns ")],
            &[],
            MockConfig {
                tampers: std::sync::Arc::new(std::sync::Mutex::new([warned(None)].into())),
                ..MockConfig::default()
            },
        );
        let (result, content, _) = ladder_turn(&core, "hi");
        assert_eq!(result.expect("an answer").content, "The tide turns ");
        assert_eq!(content, "The tide turns ");
        assert_eq!(spends(&mock), 1);
    });
}

/// **An answer the gateway ruled out as it began gives nothing to go on from**,
/// whatever text came of it: the same request is asked again, for a new answer
/// and for one being continued alike.
#[test]
fn a_lost_answer_ruled_out_from_the_start_is_asked_for_again() {
    use chat_harness::items::{Cut, Tamper};
    let ruled_out = || Tamper {
        warn: Some(1),
        cut: Some((TEXT_DONE, Cut::Abort)),
    };
    for continued in [false, true] {
        run(move || {
            let mut scripts = vec![whole("not kept"), whole("turns at noon.")];
            let mut tampers = vec![ruled_out()];
            if continued {
                scripts.insert(0, at_ceiling("The tide "));
                tampers.insert(0, Tamper::default());
            }
            let (mock, core, _dir) = losing(
                scripts,
                &[],
                MockConfig {
                    // The whole limit, so that the turn itself does not go on.
                    declared_max_output: Some(8_192),
                    context_length: Some(262_144),
                    tampers: std::sync::Arc::new(std::sync::Mutex::new(tampers.into())),
                    ..MockConfig::default()
                },
            );
            let (mut result, mut content, _) = ladder_turn(&core, "When is high tide?");
            if continued {
                let first = result.expect("an answer at its ceiling");
                let old = first.response_action_id.unwrap();
                (result, content, _) = continue_streaming(&core, &old);
            }
            let result = result.expect("an answer");
            let begun = if continued { "The tide " } else { "" };
            assert_eq!(result.content, format!("{begun}turns at noon."));
            assert_eq!(content, result.content);
            assert!(!result.truncated);
            let asked = mock.items_bodies();
            let [.., lost, again] = &asked[..] else {
                panic!("two requests");
            };
            assert_eq!(lost["input"], again["input"], "asked as it was");
            if continued {
                let last = last_sent(&mock).pop().unwrap();
                assert_eq!(last, begun_message("The tide "));
            }
            assert_eq!(spends(&mock), 2 + usize::from(continued));
            assert_settled(&core);
        });
    }
}

/// **A call of a lost answer is neither run nor sent back** where no text came
/// after it, and a message that had not begun to say anything goes with it: the
/// answer goes on from its last text.
#[test]
fn a_lost_answer_goes_on_from_its_last_text() {
    use chat_harness::items::{At, Cut};
    let begun = |text: &str| serde_json::json!({"type": "reasoning", "content": text, "status": "incomplete"});
    for (items, at, last, more) in [
        // A finished call after the text.
        (
            vec![said("Now. "), echo_call(1)],
            9,
            begun_message("Now. "),
            vec![],
        ),
        // A message that had only started.
        (
            vec![thought("Hmm."), said("Now.")],
            6,
            begun("Hmm."),
            vec![thought(" So.")],
        ),
        // Reasoning that had ended, with nothing after it.
        (
            vec![thought("Hmm."), said("Now.")],
            5,
            begun("Hmm."),
            vec![thought(" So.")],
        ),
    ] {
        let more = [more, vec![said("High at noon.")]].concat();
        run(move || {
            let (mock, core, _dir) = losing(
                vec![items_answer(items), items_answer(more)],
                &[(At::Event(at), Cut::Abort)],
                ladder_config(ChatBehavior::OkBlocking, 131_072),
            );
            with_echo_tool(&core);
            let (result, _, _) = ladder_turn(&core, "When is high tide?");
            let result = result.expect("an answer");
            assert!(result.content.ends_with("High at noon."), "{result:?}");
            assert_eq!(last_sent(&mock)[1], last);
            assert_eq!(
                action_kinds(&core, &result.space_id),
                ["user_input", "inference"],
                "the call was not run"
            );
            assert_eq!(spends(&mock), 2);
        });
    }
}

/// **What a lost answer generated is estimated from its text**, and not taken
/// for its whole ceiling: the next request asks for what is left of the
/// model's limit, and never for more than is left of its window.
#[test]
fn a_lost_answer_asks_for_what_its_text_leaves() {
    use chat_harness::items::Cut;
    let text = "tide ".repeat(800);
    for (limit, window) in [(8_192, 262_144), (8_192, 8_192)] {
        let text = text.clone();
        run(move || {
            let (mock, core, _dir) = losing(
                vec![whole(&text), whole("at noon.")],
                &[(ALL_TEXT, Cut::Abort)],
                MockConfig {
                    declared_max_output: Some(limit),
                    context_length: Some(window),
                    ..MockConfig::default()
                },
            );
            ladder_turn(&core, "When is high tide?")
                .0
                .expect("an answer");
            let asked = ceilings(&mock.chat_bodies());
            assert_eq!(asked[0], limit);
            if window > limit {
                assert_eq!(asked[1], limit - text.len() as u64 / 4);
            } else {
                // No text is more tokens than it has bytes over one and a
                // half, which is what the pricing contract counts.
                let most = window - 11 - text.len() as u64 * 2 / 3;
                assert!(asked[1] <= most && asked[1] > most - 100, "{asked:?}");
            }
            assert_eq!(spends(&mock), 2);
        });
    }
}

/// **The prompt of a lost answer is declared cached when it goes on**, once the
/// answer had begun to be written, and not where only its admission was heard
/// of. A declaration the engine then refuses is sent again without, and that
/// converts nothing either.
#[test]
fn a_lost_answers_prompt_is_declared_when_it_goes_on() {
    use chat_harness::items::Cut;
    let question = "the tide rises and falls twice a day. ".repeat(120);
    for (at, refused) in [(ALL_TEXT, false), (CREATED, false), (ALL_TEXT, true)] {
        let question = question.clone();
        run(move || {
            let (mock, core, _dir) = losing(
                vec![whole("The tide turns "), whole("at noon.")],
                &[(at, Cut::Abort)],
                MockConfig {
                    declared_prompt_cache: Some(chat_harness::supported_prompt_cache()),
                    cached_prompt_price: Some((1, 4)),
                    engine_prompt_tokens: Some(0),
                    context_length: Some(262_144),
                    balance: 100 * DEFAULT_ALLOCATION_CREDITS,
                    ..MockConfig::default()
                },
            );
            if refused {
                mock.refuse_next_declared("cached_prefix_missing");
            }
            let (result, _, _) = ladder_turn(&core, &question);
            result.expect("an answer");
            let declares: Vec<bool> = mock
                .items_bodies()
                .iter()
                .map(|b| b.get("cached_prefix").is_some())
                .collect();
            let expected: &[bool] = match (at == CREATED, refused) {
                (true, _) => &[false, false],
                (false, false) => &[false, true],
                (false, true) => &[false, true, false],
            };
            assert_eq!(declares, expected);
            assert_eq!(mock.declaration_mismatches(), 0);
            assert_eq!(spends(&mock), expected.len());
            assert_eq!(mock.issuance_debits(), 1, "converted once, to begin with");
            assert_settled(&core);
        });
    }
}

/// **A request that goes on and is refused, or cannot be sent, ends the
/// attempts**: the answer so far is written.
#[test]
fn a_resume_that_is_refused_or_unsent_ends_the_attempts() {
    use chat_harness::items::Cut;
    for unsent in [false, true] {
        run(move || {
            let (mock, core, _dir) = setup(MockConfig {
                chat: ChatBehavior::LongAnswer {
                    requests: 9,
                    fail_at: Some(2),
                },
                tampers: chat_harness::items::cuts(&[(
                    chat_harness::items::At::Event(7),
                    Cut::Abort,
                )]),
                ..MockConfig::default()
            });
            core.set_resume_ask_wait_for_test(std::time::Duration::from_millis(20));
            with_account(&core);
            if unsent {
                core.test_fail_send_unsent_after(1);
            }
            let (result, _, _) = ladder_turn(&core, "Tell me everything.");
            let result = result.expect("what arrived is written");
            assert_eq!(result.content, long_answer(1));
            assert!(result.truncated && result.continuable);
            assert_eq!(spends(&mock), if unsent { 1 } else { 2 });
            assert_settled(&core);
        });
    }
}

/// **The caller is told while a turn is reconnecting, and always told that it
/// stopped**: from the loss until the next stream is heard from, before any of
/// its text, or until the turn ends, in whatever way it ends. A turn that does
/// not go on says nothing of it.
#[test]
fn a_turn_says_it_is_reconnecting_until_it_goes_on_or_ends() {
    use chat_harness::items::Cut;
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Ending {
        GoesOn,
        GivesNothing,
        NeverSettles,
        TooLate,
        Refused,
        Unsent,
        Header,
        Nothing,
    }
    use Ending::*;
    for ending in [
        GoesOn,
        GivesNothing,
        NeverSettles,
        TooLate,
        Refused,
        Unsent,
        Header,
        Nothing,
    ] {
        run(move || {
            let text = if ending == Header {
                format!("{}\n\nThe tide turns ", chat_harness::MIMICKED_HEADER)
            } else {
                "The tide turns ".to_string()
            };
            let mut scripts = vec![whole(&text), whole("at noon.")];
            let mut lost = vec![(ALL_TEXT, Cut::Abort)];
            match ending {
                GivesNothing => lost.push((CREATED, Cut::Abort)),
                Nothing => lost = vec![(CREATED, Cut::Abort); 2],
                Refused => {
                    scripts = Vec::new();
                    lost = vec![(chat_harness::items::At::Event(7), Cut::Abort)];
                }
                _ => {}
            }
            let (_mock, core, _dir) = losing(
                scripts,
                &lost,
                MockConfig {
                    refund: if ending == NeverSettles {
                        RefundMode::Fail
                    } else {
                        RefundMode::Succeed
                    },
                    chat: if ending == Refused {
                        ChatBehavior::LongAnswer {
                            requests: 9,
                            fail_at: Some(2),
                        }
                    } else {
                        MockConfig::default().chat
                    },
                    ..MockConfig::default()
                },
            );
            match ending {
                TooLate => core.test_sleep_through(std::time::Duration::from_secs(11 * 60)),
                Unsent => core.test_fail_send_unsent_after(1),
                _ => {}
            }
            let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
            let result = core.runtime().block_on(core.chat_stream_reply(
                "When is high tide?".into(),
                MODEL.into(),
                None,
                None,
                tx,
            ));
            assert_eq!(result.is_err(), ending == Nothing, "{ending:?}: {result:?}");
            let mut events = Vec::new();
            while let Ok(event) = rx.try_recv() {
                events.push(event);
            }
            let told: Vec<(usize, bool)> = events
                .iter()
                .enumerate()
                .filter_map(|(i, event)| match event {
                    ChatStreamEvent::Reconnecting(on) => Some((i, *on)),
                    _ => None,
                })
                .collect();
            if ending == Header {
                assert_eq!(told, [], "{ending:?}");
                return;
            }
            let [(began, true), (stopped, false)] = told[..] else {
                panic!("{ending:?}: {events:?}");
            };
            assert_eq!(stopped, began + 1, "{ending:?}: nothing came meanwhile");
            let after = &events[stopped + 1..];
            if ending == GoesOn {
                let (mut content, mut reasoning) = (String::new(), String::new());
                after
                    .iter()
                    .for_each(|e| e.apply(&mut content, &mut reasoning));
                assert_eq!(content, "at noon.");
            } else {
                assert!(after.is_empty(), "{ending:?}: {events:?}");
            }
        });
    }
}

/// **An answer this app changed is written and not gone on from**: a header
/// line taken out of it leaves another text than was generated. One lost
/// before its first line can be judged has said nothing yet.
#[test]
fn a_lost_answer_under_a_header_line_is_not_gone_on_from() {
    use chat_harness::items::Cut;
    run(|| {
        let headed = format!(
            "{}\n\n{}",
            chat_harness::MIMICKED_HEADER,
            "The tides are turning. ".repeat(3)
        );
        let (mock, core, _dir) = losing(
            vec![whole(&headed), whole("not asked for")],
            &[(ALL_TEXT, Cut::Abort)],
            MockConfig::default(),
        );
        let (result, content, _) = ladder_turn(&core, "When is high tide?");
        let result = result.expect("what arrived is written");
        assert_eq!(result.content, "The tides are turning. ".repeat(3));
        assert_eq!(content, result.content);
        assert!(result.truncated && !result.continuable);
        assert_eq!(spends(&mock), 1);
    });
    run(|| {
        let (mock, core, _dir) = losing(
            vec![whole(chat_harness::MIMICKED_HEADER), whole("High at noon.")],
            &[(HALF_TEXT, Cut::Abort)],
            MockConfig::default(),
        );
        let (result, content, _) = ladder_turn(&core, "When is high tide?");
        assert_eq!(result.expect("an answer").content, "High at noon.");
        assert_eq!(content, "High at noon.");
        assert_eq!(spends(&mock), 2);
    });
}

// ===========================================================================
// The ceiling ladder and automatic continuation
//
// A paid turn asks for its model's whole declared limit, or, where that would hold
// more than one denomination, for the highest rung of a public ladder (8,192
// doubling up to the limit) that does not, chosen from the request and the model's
// published prices. An answer that stops at such a rung, exactly continuable, is
// continued at once with the request that began it plus the answer so far,
// until it ends or reaches the declared limit, and written as one generation.
// The mock refuses any hold but its own worst case, so every test here also
// checks each request's hold is the one its rung prices.
// ===========================================================================

/// A catalog whose model declares `limit` output tokens inside a window wide
/// enough for every rung, and is so dear that every request is on the first.
fn ladder_config(chat: ChatBehavior, limit: u64) -> MockConfig {
    MockConfig {
        chat,
        declared_max_output: Some(limit),
        context_length: Some(262_144),
        token_rates: chat_harness::ONE_RUNG_RATES,
        ..MockConfig::default()
    }
}

fn ladder_setup(chat: ChatBehavior, limit: u64) -> (MockServer, AppCore, tempfile::TempDir) {
    let (mock, core, dir) = setup(ladder_config(chat, limit));
    with_account(&core);
    (mock, core, dir)
}

/// A turn, with the content and reasoning its caller was streamed.
fn ladder_turn(
    core: &AppCore,
    prompt: &str,
) -> (
    Result<eidola_app_core::ChatResult, AppError>,
    String,
    String,
) {
    let (tx, events_rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
    core.runtime().block_on(async {
        let ask = core.chat_stream_reply(prompt.to_string(), MODEL.into(), None, None, tx);
        let (res, (content, reasoning)) = tokio::join!(ask, collect_deltas(events_rx));
        (res, content, reasoning)
    })
}

fn ceilings(bodies: &[serde_json::Value]) -> Vec<u64> {
    bodies
        .iter()
        .map(|b| b["max_completion_tokens"].as_u64().expect("a ceiling"))
        .collect()
}

/// The first `n` parts of a [`ChatBehavior::LongAnswer`], joined.
fn long_answer(n: u64) -> String {
    (1..=n).map(chat_harness::long_part).collect()
}

/// `continued` is `first` — the request that began the answer — with the
/// answer so far as its final partial message, continued in its content.
fn assert_continues_the_answer(
    first: &serde_json::Value,
    continued: &serde_json::Value,
    so_far: &str,
) {
    let sent = first["messages"].as_array().expect("messages");
    let messages = continued["messages"].as_array().expect("messages");
    assert_eq!(&messages[..messages.len() - 1], sent.as_slice());
    let partial = messages.last().expect("a partial message");
    assert_eq!(partial["role"], "assistant");
    assert_eq!(partial["content"], so_far);
    assert_eq!(partial["reasoning_content"], chat_harness::LONG_REASONING);
    assert_eq!(continued["continue_final_message"], true);
    assert_eq!(continued["add_generation_prompt"], false);
    assert_eq!(continued["tools"], first["tools"]);
}

/// The inference generations of a space, oldest first.
fn inferences(core: &AppCore, space_id: &str) -> Vec<eidola_app_core::PostNode> {
    core.runtime()
        .block_on(core.get_space_tree(space_id.to_string()))
        .expect("tree")
        .into_iter()
        .filter(|n| n.action_type == eidola_app_core::ActionType::Inference)
        .collect()
}

/// **An answer longer than its ceiling is continued to its end and written
/// once**: four requests, each continuation the request that began the answer
/// plus the answer so far, one generation holding the whole answer with every
/// request attached to it, and the caller streamed exactly that text.
#[test]
fn an_answer_longer_than_its_ceiling_is_continued_to_its_end_and_written_once() {
    run(move || {
        let (mock, core, _dir) = ladder_setup(
            ChatBehavior::LongAnswer {
                requests: 4,
                fail_at: None,
            },
            131_072,
        );
        let (result, content, reasoning) = ladder_turn(&core, "Tell me everything.");
        let result = result.expect("the turn");
        let whole = long_answer(4);
        assert_eq!(result.content, whole);
        assert!(!result.truncated, "the answer ended");
        assert_eq!(content, whole, "the caller's stream is seamless");
        assert_eq!(reasoning, chat_harness::LONG_REASONING);

        let bodies = mock.chat_bodies();
        assert_eq!(
            ceilings(&bodies),
            [8_192; 4],
            "each asks for the highest rung one denomination holds"
        );
        assert!(bodies[0].get("continue_final_message").is_none());
        for (k, body) in bodies.iter().enumerate().skip(1) {
            assert_continues_the_answer(&bodies[0], body, &long_answer(k as u64));
        }
        assert_eq!(mock.hold_mismatches(), 0, "each hold is its rung's");
        assert_eq!(
            result.output_tokens,
            Some(3 * 8_192 + 5),
            "the answer's output is every request's"
        );
        assert_eq!(
            result.reasoning_tokens,
            Some(8_192 / 2),
            "and so is its reasoning: the first request's, the others reporting none"
        );

        let written = inferences(&core, &result.space_id);
        assert_eq!(written.len(), 1, "one generation");
        assert_eq!(block_text(&written[0]), whole);
        assert_eq!(block_thinking(&written[0]), chat_harness::LONG_REASONING);
        assert!(!written[0].truncated);
        let rows = completion_rows(&core);
        assert_eq!(rows.len(), 4);
        for row in &rows {
            assert_eq!(
                request_detail(&core, &row.id).action_id,
                result.response_action_id,
                "every request of the answer is attached to it"
            );
        }
        let actions = core
            .runtime()
            .block_on(core.test_space_actions(result.space_id.clone()))
            .expect("actions");
        let inference = actions
            .iter()
            .find(|a| a.action_type == eidola_app_core::ActionType::Inference)
            .expect("the inference");
        let charges: u128 = mock.chat_charges().iter().map(|c| c.expect("a hold")).sum();
        assert_eq!(
            inference.credits_consumed,
            Some(charges as i64),
            "the generation carries every request's hold"
        );
        assert!(spending_credentials(&core).is_empty());
    });
}

/// **A turn reports the output its upstream says was spent reasoning**
/// (`usage.completion_tokens_details.reasoning_tokens`),
/// beside the output it is part of; an upstream that reports no breakdown
/// leaves it unknown rather than zero.
#[test]
fn a_turn_reports_the_reasoning_its_upstream_counted() {
    run(move || {
        let (_mock, core, _dir) = ladder_setup(
            ChatBehavior::LongAnswer {
                requests: 1,
                fail_at: None,
            },
            131_072,
        );
        let (result, _, _) = ladder_turn(&core, "Think first.");
        let result = result.expect("the turn");
        assert_eq!(
            (result.output_tokens, result.reasoning_tokens),
            (Some(5), Some(2))
        );
    });
    run(move || {
        let plain = ChatBehavior::OkStreaming;
        let (_mock, core, _dir) = ladder_setup(plain, 131_072);
        let (result, _, _) = ladder_turn(&core, "No breakdown.");
        let result = result.expect("the turn");
        assert!(result.output_tokens.is_some());
        // An answer of items always counts it.
        assert_eq!(result.reasoning_tokens, Some(0));
    });
}

/// **An answer never runs past the model's declared limit**: the last
/// continuation asks for what remains, the requests' ceilings sum to the
/// limit, and an answer that reaches it is written truncated and left for the
/// reader to continue, as an answer that reached its ceiling always was.
#[test]
fn an_answer_never_runs_past_the_declared_limit() {
    run(|| {
        let (mock, core, _dir) = ladder_setup(
            ChatBehavior::LongAnswer {
                requests: 100,
                fail_at: None,
            },
            40_000,
        );
        let (result, _, _) = ladder_turn(&core, "Never stop.");
        let result = result.expect("the turn");
        let bodies = mock.chat_bodies();
        assert_eq!(ceilings(&bodies), [8_192, 8_192, 8_192, 8_192, 7_232]);
        assert_eq!(ceilings(&bodies).iter().sum::<u64>(), 40_000);
        assert!(result.truncated, "it stopped at the limit");
        assert!(result.continuable, "and the reader may continue it");
        assert_eq!(result.content, long_answer(5));
        assert_eq!(inferences(&core, &result.space_id).len(), 1);
        assert_eq!(mock.hold_mismatches(), 0);
    });
}

/// **A continuation that fails loses nothing**: the answer
/// so far is written as it stood, at its ceiling and continuable by the
/// reader; every hold settles; the failed request's row is attached to
/// nothing. Continuing it then picks up where it stopped.
#[test]
fn a_continuation_that_fails_leaves_the_answer_written_and_continuable() {
    run(move || {
        let (mock, core, _dir) = ladder_setup(
            ChatBehavior::LongAnswer {
                requests: 3,
                fail_at: Some(2),
            },
            131_072,
        );
        let (result, content, _) = ladder_turn(&core, "Tell me everything.");
        let result = result.expect("the turn ends as a ceiling ending does");
        assert_eq!(result.content, long_answer(1));
        assert_eq!(content, long_answer(1));
        assert!(result.truncated && result.continuable);
        assert_eq!(mock.chat_bodies().len(), 2);
        let written = inferences(&core, &result.space_id);
        assert_eq!(written.len(), 1);
        assert!(written[0].truncated && written[0].continuable);
        let rows = completion_rows(&core);
        let attached: Vec<Option<String>> = rows
            .iter()
            .map(|r| request_detail(&core, &r.id).action_id)
            .collect();
        assert_eq!(
            attached.iter().filter(|a| a.is_some()).count(),
            1,
            "the answered request is the generation's, the failed one nobody's: {attached:?}"
        );
        assert!(spending_credentials(&core).is_empty(), "nothing held");
        assert_eq!(mock.hold_mismatches(), 0);

        let (res, _, _) = continue_streaming(&core, &result.response_action_id.unwrap());
        let continued = res.expect("the reader continues it");
        assert_eq!(continued.content, long_answer(3));
        assert!(!continued.truncated);
    });
}

/// REGRESSION: **a continuation that fails is not a tool-capability probe.**
/// A continuation offers the tools its target's request offered, which this
/// endpoint already answered; the toolless retry a first round gets on a
/// failure withdrew this turn's registry instead, sending a request that was
/// no longer its target's, and on its success filed the model as one that
/// rejects tools, so every later turn lost them. The failure is reported as
/// it is, and the answer stays continuable.
#[test]
fn a_failed_continuation_does_not_withdraw_tools() {
    run(|| {
        let config = MockConfig {
            token_rates: chat_harness::ONE_RUNG_RATES,
            ..ladder_config(
                ChatBehavior::LongAnswer {
                    requests: 3,
                    fail_at: Some(2),
                },
                131_072,
            )
        };
        let fail = config.fail_next_chat.clone();
        let (mock, core, _dir) = setup(config);
        with_account(&core);
        // `remember` is a tool the turn adds itself, so a learned endpoint's
        // failure could be taken for a refusal of it.
        core.set_memory_enabled(true);
        let (result, _, _) = ladder_turn(&core, "Tell me everything.");
        let result = result.expect("the answer is written as it stood");
        assert!(result.truncated && result.continuable);
        let target = result.response_action_id.clone().expect("an answer");
        assert!(
            mock.chat_bodies()[0].get("tools").is_some(),
            "tools offered"
        );

        *fail.lock().unwrap() = Some(500);
        let (continued, _, _) = continue_streaming(&core, &target);
        continued.expect_err("the continuation's failure is the turn's");
        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 3, "no toolless retry: {:?}", bodies.last());
        assert_eq!(
            bodies[2]["tools"], bodies[0]["tools"],
            "the continuation offered its target's tools"
        );
        assert!(
            inferences(&core, &result.space_id)
                .iter()
                .any(|n| n.continuable),
            "the answer is still continuable"
        );

        // The model keeps its tools.
        turn(&core, "And then?", Some(result.space_id.clone()), None);
        assert!(
            mock.chat_bodies()
                .last()
                .is_some_and(|b| b.get("tools").is_some()),
            "a later turn still offers its tools"
        );
    });
}

/// REGRESSION: **`remember` at capacity under a name held by a block about
/// another conversation is refused without a trace.** The refusal neither
/// confirms the hidden name nor offers it for revision, the hidden block keeps
/// its text, no `memory` action is written anywhere, and the turn emits for its
/// own space exactly what a turn whose tool writes nothing does — nothing for
/// the space or notebook the hidden block lives in.
#[test]
fn remember_at_capacity_under_a_hidden_name_is_refused_without_a_trace() {
    use eidola_app_core::memory::MAX_MEMORY_BLOCKS;
    run(|| {
        let script = chat_harness::tool_script();
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ToolScript,
            tool_script: script.clone(),
            ..MockConfig::default()
        });
        with_account(&core);
        core.set_memory_enabled(true);

        *script.lock().unwrap() = (0..MAX_MEMORY_BLOCKS)
            .map(|i| {
                let args = serde_json::json!({ "block": format!("hidden_{i}"), "text": "private" });
                ("remember".to_string(), args.to_string())
            })
            .collect();
        let home = turn(&core, "Take notes.", None, None).space_id;
        let agent = core
            .runtime()
            .block_on(core.list_space_participants(home.clone()))
            .expect("participants")
            .into_iter()
            .find(|p| p.kind == eidola_app_core::ParticipantKind::Agent)
            .expect("the answering agent")
            .id;
        let notebook = core
            .runtime()
            .block_on(core.promote_participant(agent.clone(), None, None))
            .expect("share the agent")
            .notebook_space_id;
        let elsewhere = core
            .runtime()
            .block_on(core.create_space(Some("Elsewhere".into())))
            .expect("a second space")
            .id;
        core.runtime()
            .block_on(core.add_global_participant(elsewhere.clone(), agent.clone(), None))
            .expect("the shared agent joins");

        let memory_actions = || {
            [&home, &notebook, &elsewhere]
                .into_iter()
                .flat_map(|s| {
                    core.runtime()
                        .block_on(core.test_space_actions(s.clone()))
                        .expect("actions")
                })
                .filter(|a| a.action_type == eidola_app_core::ActionType::Memory)
                .count()
        };
        let held = memory_actions();
        assert_eq!(held, MAX_MEMORY_BLOCKS);
        let space_emissions = |changes: &[Change], space: &str| {
            changes
                .iter()
                .filter(|c| matches!(c, Change::Space(s) if s == space))
                .count()
        };
        let mut rx = core.subscribe_changes();

        // Control: a tool round that writes nothing durable of its own.
        *script.lock().unwrap() = vec![("nope".into(), "{}".into())];
        turn(&core, "Anything?", Some(elsewhere.clone()), None);
        let control = drain(&mut rx);

        *script.lock().unwrap() = vec![(
            "remember".into(),
            serde_json::json!({ "block": "hidden_0", "text": "Overwrite probe." }).to_string(),
        )];
        turn(&core, "Remember this.", Some(elsewhere.clone()), None);
        let probe = drain(&mut rx);

        let refusal = flat_messages(mock.chat_bodies().last().expect("the follow-up"))
            .into_iter()
            .rfind(|(role, _)| role == "tool")
            .expect("the refusal")
            .1;
        assert_eq!(
            refusal,
            format!(
                "error: you already hold the maximum of {MAX_MEMORY_BLOCKS} memory blocks, all of \
                 them notes about other conversations that are not shown here — nothing was \
                 written. None of them can be revised from this conversation, so continue \
                 without saving a new block here"
            )
        );
        assert_eq!(memory_actions(), held, "no memory action anywhere");
        let probed = core
            .runtime()
            .block_on(core.memory_blocks(agent.clone()))
            .expect("blocks");
        assert_eq!(probed.len(), MAX_MEMORY_BLOCKS);
        assert!(
            probed
                .iter()
                .all(|b| b.text == "private" && b.revisions.len() == 1),
            "every hidden block is untouched"
        );
        for space in [&home, &notebook] {
            assert_eq!(space_emissions(&probe, space), 0, "nothing about {space}");
        }
        assert_eq!(
            space_emissions(&probe, &elsewhere),
            space_emissions(&control, &elsewhere),
            "the refusal adds no emission to the turn's own: {probe:?}"
        );
    });
}

/// REGRESSION: **a continuation that never left changes nothing about what the
/// answer cost**. Its hold is released at no cost, which
/// took the turn's spend with it — and the answer written as it stood then
/// recorded no charge at all (a paid Eidola answer filed like a local one),
/// while the turn reported the released hold among what it was charged. The
/// answer records, and the turn reports, exactly the request that answered.
#[test]
fn a_continuation_that_never_left_keeps_the_answers_charge() {
    run(move || {
        let config = ladder_config(
            ChatBehavior::LongAnswer {
                requests: 3,
                fail_at: None,
            },
            131_072,
        );
        let (mock, core, _dir) = setup(config);
        with_account(&core);
        // The first request is answered, at its rung; its continuation
        // fails before a byte of it is written.
        core.test_fail_send_unsent_after(1);
        let (result, _, _) = ladder_turn(&core, "Tell me everything.");
        let result = result.expect("the turn ends as a ceiling ending does");
        assert_eq!(result.content, long_answer(1));
        assert!(result.truncated && result.continuable);
        assert_eq!(mock.chat_bodies().len(), 1, "the continuation never left");
        let paid = mock.chat_charges()[0].expect("a hold") as i64;
        assert_eq!(
            result.credits_charged, paid,
            "the released hold is no part of the charge"
        );
        let written = inferences(&core, &result.space_id);
        assert_eq!(written.len(), 1);
        assert_eq!(
            written[0].credits_consumed,
            Some(paid),
            "the answer records what its request was held for"
        );
        assert!(spending_credentials(&core).is_empty(), "nothing held");
    });
}

/// **A continuation that cannot be paid loses nothing**: a per-turn budget
/// the first request fits and its continuation (a longer prompt at the same
/// rung) does not ends the turn with the answer written as it stood.
#[test]
fn a_continuation_the_budget_cannot_pay_leaves_the_answer_written() {
    run(|| {
        let config = || {
            ladder_config(
                ChatBehavior::LongAnswer {
                    requests: 2,
                    fail_at: None,
                },
                131_072,
            )
        };
        // Learn the first request's hold.
        let (mock, core, _dir) = setup(config());
        with_account(&core);
        core.runtime()
            .block_on(core.test_chat_with_budget("budget me".into(), MODEL.into(), None, i64::MAX))
            .expect("probe");
        let first_hold = mock.chat_charges()[0].expect("a hold") as i64;
        assert!(mock.chat_charges()[1].expect("a hold") as i64 > first_hold);

        let (mock, core, _dir) = setup(config());
        with_account(&core);
        let result = core
            .runtime()
            .block_on(core.test_chat_with_budget(
                "budget me".into(),
                MODEL.into(),
                None,
                first_hold,
            ))
            .expect("the turn ends as a ceiling ending does");
        assert_eq!(
            mock.chat_bodies().len(),
            1,
            "the continuation was never sent"
        );
        assert_eq!(result.content, long_answer(1));
        assert!(result.truncated && result.continuable);
        assert_eq!(inferences(&core, &result.space_id).len(), 1);
        assert!(spending_credentials(&core).is_empty());
    });
}

/// **A continuation may end in tool calls**: the continued text is the tool
/// round's narration, and the request after the tool round is an ordinary
/// one, a new answer, declaring the anchor that began the round.
#[test]
fn an_automatic_continuation_may_end_in_a_tool_round() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            declared_prompt_cache: Some(supported_prompt_cache()),
            cached_prompt_price: Some(CACHED_RATE),
            engine_prompt_tokens: Some(0),
            ..ladder_config(ChatBehavior::ContinueIntoToolRound, 131_072)
        });
        with_account(&core);
        core.register_tool(std::sync::Arc::new(EchoTool))
            .expect("echo is not reserved");
        let result = turn(&core, &long_prompt("use the tool"), None, None);
        assert_eq!(result.content, chat_harness::TOOL_FINAL_CONTENT);
        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 3);
        assert_eq!(bodies[1]["continue_final_message"], "reasoning_content");
        assert!(bodies[2].get("continue_final_message").is_none());
        assert_eq!(ceilings(&bodies), [8_192, 8_192, 8_192]);
        let anchor = declared_prefix(&bodies[1]).expect("the continuation declares");
        let after = declared_prefix(&bodies[2]).expect("the tool round's follow-up declares");
        assert_eq!(anchor.0, after.0, "the anchor that began the round");
        let actions = core
            .runtime()
            .block_on(core.test_space_actions(result.space_id.clone()))
            .expect("actions");
        let call = actions
            .iter()
            .find(|a| a.action_type == eidola_app_core::ActionType::ToolCall)
            .expect("the tool round");
        assert!(
            call.blocks.iter().any(|b| b.block_type == "thinking"
                && b.text_content.as_deref() == Some(chat_harness::TRUNCATED_REASONING)),
            "the answer it continued narrates the round: {:?}",
            call.blocks
        );
        assert_declarations_exact(&mock);
    });
}

/// **A turn asks for the whole limit at once**, with tools or without: a call
/// cut off at a lower ceiling could never be finished, and an answer cut off
/// there has to be continued. Either is held for exactly what it asks.
#[test]
fn a_turn_asks_for_its_whole_limit() {
    for tools in [true, false] {
        run(move || {
            let (mock, core, _dir) = setup(MockConfig {
                token_rates: None,
                ..ladder_config(ChatBehavior::OkEitherTransport, 131_072)
            });
            with_account(&core);
            if tools {
                with_echo_tool(&core);
            }
            turn(&core, "How high is the tide?", None, None);
            let bodies = mock.chat_bodies();
            assert_eq!(bodies[0].get("tools").is_some(), tools);
            assert_eq!(ceilings(&bodies), [131_072], "tools {tools}");
            assert_eq!(mock.hold_mismatches(), 0, "tools {tools}");
        });
    }
}

/// Rates at which one standard token pays for 32,768 tokens of output and not
/// for 40,000.
const STEPPED_DOWN_RATES: Option<(u64, u64)> = Some((1_000_000, 27_000_000));

/// **A tool turn stepped down from its whole limit still continues a text
/// answer, and never past that limit**: the continuation asks for what the
/// answer has left. Continued by the reader instead, it is a request of its
/// own and asks for the whole limit, stepped down the same way.
#[test]
fn a_stepped_down_tool_turn_continues_within_its_limit() {
    for fail_at in [None, Some(2)] {
        run(move || {
            let (mock, core, _dir) = setup(MockConfig {
                token_rates: STEPPED_DOWN_RATES,
                ..ladder_config(
                    ChatBehavior::LongAnswer {
                        requests: 2,
                        fail_at,
                    },
                    40_000,
                )
            });
            with_account(&core);
            with_echo_tool(&core);
            let (result, _, _) = ladder_turn(&core, "Tell me everything.");
            let result = result.expect("an answer");
            assert_eq!(ceilings(&mock.chat_bodies()), [32_768, 7_232]);
            assert_eq!(result.truncated, fail_at.is_some());
            if fail_at.is_some() {
                let target = result.response_action_id.expect("an answer");
                let (continued, _, _) = continue_streaming(&core, &target);
                assert_eq!(continued.expect("continued").content, long_answer(2));
                assert_eq!(ceilings(&mock.chat_bodies()), [32_768, 7_232, 32_768]);
            }
            assert!(mock.chat_bodies().iter().all(|b| b.get("tools").is_some()));
            assert_eq!(mock.hold_mismatches(), 0);
        });
    }
}

/// **A turn whose tools are refused asks for the same limit again**: its
/// toolless retry is held for that, by what it then sends.
#[test]
fn a_turn_whose_tools_are_refused_asks_for_the_same_limit() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            token_rates: None,
            ..ladder_config(ChatBehavior::RejectTools, 131_072)
        });
        with_account(&core);
        // The turn's own tool, which it can withdraw.
        core.set_memory_enabled(true);
        turn(&core, "How high is the tide?", None, None);
        let bodies = mock.chat_bodies();
        assert!(bodies[0].get("tools").is_some() && bodies[1].get("tools").is_none());
        assert_eq!(ceilings(&bodies), [131_072, 131_072]);
        assert_eq!(mock.hold_mismatches(), 0);
    });
}

/// An automatic continuation declares the anchor that began its answer, every
/// continuation the same one, and so does the next turn.
#[test]
fn an_automatic_continuation_declares_its_anchor() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            declared_prompt_cache: Some(supported_prompt_cache()),
            cached_prompt_price: Some(CACHED_RATE),
            engine_prompt_tokens: Some(0),
            ..ladder_config(
                ChatBehavior::LongAnswer {
                    requests: 3,
                    fail_at: None,
                },
                131_072,
            )
        });
        with_account(&core);
        let first = turn(&core, &long_prompt("one"), None, None);
        assert_eq!(first.content, long_answer(3));
        turn(&core, "And then?", Some(first.space_id), None);
        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 4);
        assert_eq!(declared_prefix(&bodies[0]), None);
        let anchor = declared_prefix(&bodies[1]).expect("a declaration").0;
        for body in &bodies[2..] {
            assert_eq!(declared_prefix(body).expect("a declaration").0, anchor);
        }
        assert_declarations_exact(&mock);
        assert_eq!(mock.declared_refusals(), 0);
    });
}

/// A refused declaration on a continuation is sent once more undeclared, as
/// any request's is, and the answer goes on.
#[test]
fn a_refused_continuation_is_sent_once_more_undeclared() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            declared_prompt_cache: Some(supported_prompt_cache()),
            cached_prompt_price: Some(CACHED_RATE),
            engine_prompt_tokens: Some(0),
            ..ladder_config(
                ChatBehavior::LongAnswer {
                    requests: 2,
                    fail_at: None,
                },
                131_072,
            )
        });
        with_account(&core);
        // The first request has nothing to declare; the next declared one is
        // the continuation.
        mock.refuse_next_declared("cached_prefix_missing");
        let result = turn(&core, &long_prompt("one"), None, None);
        assert_eq!(result.content, long_answer(2));
        assert!(!result.truncated);
        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 3);
        assert!(declared_prefix(&bodies[1]).is_some());
        assert_eq!(declared_prefix(&bodies[2]), None, "resent undeclared");
        assert_eq!(bodies[1]["messages"], bodies[2]["messages"]);
        assert_eq!(mock.declared_refusals(), 1);
        assert_eq!(inferences(&core, &result.space_id).len(), 1);
        assert!(spending_credentials(&core).is_empty());
        assert_eq!(mock.hold_mismatches(), 0);
    });
}

/// **A delegated room's turns are continued the same way**: the door the
/// sub-space driver drives turns through (`respond_stream_as`) continues an
/// answer that stops at its ceiling, under the same bound.
#[test]
fn a_driven_turns_answer_is_continued_too() {
    run(|| {
        let (mock, core, _dir) = ladder_setup(
            ChatBehavior::LongAnswer {
                requests: 2,
                fail_at: None,
            },
            131_072,
        );
        let space = core
            .runtime()
            .block_on(core.post_reply("A question.".into(), None, None))
            .expect("post");
        let ada = core
            .runtime()
            .block_on(core.add_space_participant(
                space.space_id.clone(),
                eidola_app_core::NewParticipant {
                    label: "Ada".into(),
                    model_ref: Some(MODEL.into()),
                    system_prompt: None,
                    notify_policy: "explicit".into(),
                    reasoning_effort: None,
                },
            ))
            .expect("add agent");
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        let result = core
            .runtime()
            .block_on(core.respond_stream_as(space.space_id.clone(), ada.id, space.action_id, tx))
            .expect("Ada answers");
        assert_eq!(result.content, long_answer(2));
        assert_eq!(ceilings(&mock.chat_bodies()), [8_192, 8_192]);
    });
}

/// **Every other backend keeps its ceiling**: an answer from an external
/// backend that stops at its ceiling is written truncated after one request
/// asking for the whole limit, and is not continued.
#[test]
fn a_turn_on_another_backend_is_neither_laddered_nor_continued() {
    run(|| {
        let (mock, core, _dir) = setup(ladder_config(
            ChatBehavior::LongAnswer {
                requests: 3,
                fail_at: None,
            },
            131_072,
        ));
        external_backend(&core, &mock.base_url);
        let result = core
            .runtime()
            .block_on(core.chat("hi".into(), "qwen3-8b@ext".into(), None))
            .expect("the turn completes");
        assert!(result.truncated);
        assert!(
            !result.continuable,
            "only an Eidola answer can be continued"
        );
        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 1, "not continued");
        assert_eq!(
            bodies[0]["max_completion_tokens"].as_u64(),
            Some(chat_harness::CEILING_TOKENS as u64),
            "the fallback ceiling, as before"
        );
    });
}

// ---------------------------------------------------------------------------
// The shipped models at their own prices
//
// Every one is asked for its whole declared limit, fitted under one
// denomination. Where it had to be asked for less, an answer cut there is
// continued if its engine says that it can be.
// ---------------------------------------------------------------------------

/// Served models whose format the mock speaks.
const WHOLE_LIMIT: [&str; 2] = ["qwen3.8-27b", "qwen4-35b-a3b"];
const SHIPPED_OUTPUT_LIMIT: u64 = 65_536;
/// A completion price, in millionths of a credit, at which
/// [`SHIPPED_OUTPUT_LIMIT`] does not fit one denomination and half of it does.
const DEAR_COMPLETION: u64 = 20_000_000;

/// Serve the gateway's actual architecture, limits and complete pricing
/// schedule under the harness model ID. Keep the mock's independent hold
/// check and prefix accounting.
fn shipped_config(tag: &str, chat: ChatBehavior) -> MockConfig {
    let row = eidola_server_gateway::backend::Catalog::new(None)
        .unwrap()
        .resolve(tag)
        .unwrap()
        .model;
    let architecture = eidola_common::architecture::Architecture::from_name(&row.architecture)
        .expect("known catalog architecture");
    let pricing = row.pricing;
    let cached = pricing.per_cached_prompt_token.unwrap();
    assert_eq!(row.max_output_tokens, Some(SHIPPED_OUTPUT_LIMIT));
    for rate in [
        &pricing.per_prompt_token,
        &pricing.per_completion_token,
        &cached,
    ] {
        assert_eq!(rate.scale_factor, 1_000_000);
    }
    MockConfig {
        chat,
        declared_architecture: Some(architecture.name()),
        declared_max_output: row.max_output_tokens,
        context_length: Some(row.context_length),
        token_rates: Some((
            pricing.per_prompt_token.value,
            pricing.per_completion_token.value,
        )),
        cached_prompt_price: Some((cached.value, cached.scale_factor)),
        prompt_tiers: pricing
            .prompt_tiers
            .into_iter()
            .map(|tier| serde_json::to_value(tier).unwrap())
            .collect(),
        declared_prompt_cache: Some(chat_harness::supported_prompt_cache()),
        engine_prompt_tokens: Some(0),
        ..MockConfig::default()
    }
}

/// `tokens` at `per_million` credits per million tokens, rounded up.
fn rate_term(tokens: u64, per_million: u64) -> u128 {
    (u128::from(tokens) * u128::from(per_million)).div_ceil(1_000_000)
}

/// Independently price the short prompts used below, including separate
/// rounding for cached tokens, new tokens and output.
fn base_rate_hold(config: &MockConfig, body: &serde_json::Value) -> u128 {
    let (prompt, completion) = config.token_rates.unwrap();
    let (cached, new) = declared_prefix(body).unwrap_or_else(|| (0, contract_prompt_tokens(body)));
    for tier in &config.prompt_tiers {
        assert!(cached + new < tier["prompt_tokens_gte"].as_u64().unwrap());
    }
    chat_harness::REQUEST_FEE
        + rate_term(cached, config.cached_prompt_price.unwrap().0)
        + rate_term(new, prompt)
        + rate_term(body["max_completion_tokens"].as_u64().unwrap(), completion)
}

/// **An answer its engine says it cannot continue is never continued**, by
/// itself or by hand, whether it was asked for its whole limit or for the rung
/// under it that fits one denomination ([`DEAR_COMPLETION`]): one request, held
/// at exactly the row's price for it, and one generation, truncated.
#[test]
fn an_answer_its_engine_cannot_continue_ends_where_it_was_cut() {
    let cases = WHOLE_LIMIT.map(|tag| [(tag, SHIPPED_OUTPUT_LIMIT), (tag, 32_768)]);
    for (tag, asked_for) in cases.into_iter().flatten() {
        run(move || {
            let case = format!("{tag} {asked_for}");
            let mut config = shipped_config(
                tag,
                ChatBehavior::ContinueAfterLength {
                    cut: Cut::Dropped,
                    again: false,
                },
            );
            if asked_for < SHIPPED_OUTPUT_LIMIT {
                config.token_rates.as_mut().unwrap().1 = DEAR_COMPLETION;
            }
            let (mock, core, _dir) = setup(config.clone());
            with_account(&core);
            let (result, content, _) = ladder_turn(&core, "Tell me everything.");
            let result = result.unwrap_or_else(|e| panic!("{case}: {e:?}"));
            let answer = STREAM_CONTENT;
            assert_eq!(result.content, answer, "{case}");
            assert!(result.truncated, "{case}: the answer reached its ceiling");
            assert!(!result.continuable, "{case}: no manual continuation");
            assert_eq!(content, answer, "{case}");

            let bodies = mock.chat_bodies();
            assert_eq!(ceilings(&bodies), [asked_for], "{case}: one request");
            assert!(bodies[0].get("continue_final_message").is_none(), "{case}");
            let hold = base_rate_hold(&config, &bodies[0]);
            assert_eq!(
                mock.chat_charges(),
                vec![Some(hold)],
                "{case}: held at the row's price for what it asked for"
            );
            if asked_for < SHIPPED_OUTPUT_LIMIT {
                let at_the_limit = hold - rate_term(asked_for, DEAR_COMPLETION)
                    + rate_term(SHIPPED_OUTPUT_LIMIT, DEAR_COMPLETION);
                assert!(
                    at_the_limit > DEFAULT_ALLOCATION_CREDITS as u128,
                    "{case}: the whole limit would pass one denomination: {at_the_limit}"
                );
            }
            assert_eq!(mock.hold_mismatches(), 0, "{case}");
            assert_eq!(
                mock.issued_amounts(),
                vec![DEFAULT_ALLOCATION_CREDITS],
                "{case}: one denomination pays it"
            );
            let written = inferences(&core, &result.space_id);
            assert_eq!(written.len(), 1, "{case}: one generation");
            assert!(written[0].truncated, "{case}");
            assert!(!written[0].continuable, "{case}: no persisted offer");
            assert_eq!(block_text(&written[0]), answer, "{case}");
            assert_eq!(completion_rows(&core).len(), 1, "{case}");
            assert!(spending_credentials(&core).is_empty(), "{case}");
        });
    }
}

/// **The prompt format does not change what is asked for**: the same shipped
/// row naming MiMo's or DeepSeek's format, or none this build knows, is asked
/// for its whole limit too.
#[test]
fn every_format_and_an_unknown_one_is_asked_for_its_whole_limit() {
    for architecture in [Some("MimoV26Flash"), Some("DeepSeekV41Flash"), None] {
        run(move || {
            let (mock, core, _dir) = setup(MockConfig {
                declared_architecture: architecture,
                ..shipped_config(
                    WHOLE_LIMIT[0],
                    ChatBehavior::LongAnswer {
                        requests: 1,
                        fail_at: None,
                    },
                )
            });
            with_account(&core);
            let (result, _, _) = ladder_turn(&core, "Tell me everything.");
            let result = result.expect("the turn");
            assert_eq!(result.content, long_answer(1), "{architecture:?}");
            let bodies = mock.chat_bodies();
            assert_eq!(
                ceilings(&bodies),
                [SHIPPED_OUTPUT_LIMIT],
                "{architecture:?}"
            );
            assert_eq!(mock.hold_mismatches(), 0, "{architecture:?}");
        });
    }
}

/// **A turn that declares a cached prefix asks for the whole limit too**,
/// on each format: a later turn of the lineage
/// declares what the first left, and is held by the declaration at the
/// row's cached and prompt rates and the whole limit, exactly.
#[test]
fn a_turn_asked_for_its_whole_limit_is_held_at_it_with_or_without_a_declared_prefix() {
    for tag in WHOLE_LIMIT {
        run(move || {
            let case = tag;
            let config = shipped_config(tag, ChatBehavior::OkEitherTransport);
            let (mock, core, _dir) = setup(config.clone());
            with_account(&core);
            let first = turn(&core, &long_prompt("one"), None, None);
            let space = Some(first.space_id.clone());
            turn(&core, "And why twice?", space, None);

            let bodies = mock.chat_bodies();
            assert_eq!(bodies.len(), 2, "{case}");
            assert_eq!(declared_prefix(&bodies[0]), None, "{case}");
            assert!(
                declared_prefix(&bodies[1]).is_some(),
                "{case}: a declaration"
            );
            assert_eq!(
                ceilings(&bodies),
                [SHIPPED_OUTPUT_LIMIT, SHIPPED_OUTPUT_LIMIT],
                "{case}"
            );
            let expected: Vec<Option<u128>> = bodies
                .iter()
                .map(|body| Some(base_rate_hold(&config, body)))
                .collect();
            assert_eq!(mock.chat_charges(), expected, "{case}");
            assert_declarations_exact(&mock);
            assert!(spending_credentials(&core).is_empty(), "{case}");
        });
    }
}

/// **An answer asked for its whole limit is continued only where it was asked
/// for less**: cut at the limit, it ends there, as one request held at exactly
/// the whole limit's price, and the reader may go on with it.
#[test]
fn an_answer_cut_at_its_whole_limit_stops_there_for_the_reader_to_continue() {
    for tag in WHOLE_LIMIT {
        run(move || {
            let config = shipped_config(
                tag,
                ChatBehavior::LongAnswer {
                    requests: 100,
                    fail_at: None,
                },
            );
            let (mock, core, _dir) = setup(config.clone());
            with_account(&core);
            let (result, _, _) = ladder_turn(&core, "Never stop.");
            let result = result.expect("the turn");
            assert!(result.truncated && result.continuable, "{tag}");
            assert_eq!(result.content, long_answer(1), "{tag}");
            let bodies = mock.chat_bodies();
            assert_eq!(ceilings(&bodies), [SHIPPED_OUTPUT_LIMIT], "{tag}");
            assert_eq!(
                mock.chat_charges(),
                vec![Some(base_rate_hold(&config, &bodies[0]))],
                "{tag}"
            );
            assert_eq!(mock.hold_mismatches(), 0, "{tag}");
            let written = inferences(&core, &result.space_id);
            assert_eq!(written.len(), 1, "{tag}");
            assert!(written[0].truncated && written[0].continuable, "{tag}");
            assert!(spending_credentials(&core).is_empty(), "{tag}");
        });
    }
}

/// **Where the whole limit does not fit one denomination, an answer cut at the
/// rung that does is continued** for what is left of the limit and no further,
/// each request held at exactly its own price and the answer written once.
#[test]
fn an_answer_cut_at_a_stepped_down_limit_goes_on_from_it() {
    for (tag, requests) in WHOLE_LIMIT.map(|tag| [(tag, 2), (tag, 100)]).concat() {
        run(move || {
            let mut config = shipped_config(
                tag,
                ChatBehavior::LongAnswer {
                    requests,
                    fail_at: None,
                },
            );
            config.token_rates.as_mut().unwrap().1 = DEAR_COMPLETION;
            let (mock, core, _dir) = setup(config.clone());
            with_account(&core);
            let (result, content, _) = ladder_turn(&core, "Tell me everything.");
            let result = result.expect("the turn");
            assert_eq!(result.content, long_answer(2));
            assert_eq!(content, long_answer(2), "one stream");
            assert_eq!(result.truncated, requests > 2);
            let bodies = mock.chat_bodies();
            assert_eq!(ceilings(&bodies), [32_768, 32_768]);
            assert_eq!(ceilings(&bodies).iter().sum::<u64>(), SHIPPED_OUTPUT_LIMIT);
            assert!(bodies[0].get("continue_final_message").is_none());
            assert_eq!(bodies[1]["continue_final_message"], true);
            let held: Vec<Option<u128>> = bodies
                .iter()
                .map(|body| Some(base_rate_hold(&config, body)))
                .collect();
            assert_eq!(mock.chat_charges(), held);
            for hold in held.into_iter().flatten() {
                assert!(hold <= DEFAULT_ALLOCATION_CREDITS as u128, "{hold}");
            }
            assert_eq!(mock.hold_mismatches(), 0);
            assert_eq!(inferences(&core, &result.space_id).len(), 1);
            assert!(spending_credentials(&core).is_empty());
        });
    }
}

// ===========================================================================
// A participant's reasoning setting
// ===========================================================================

/// Set `participant`'s reasoning in `space` (a space-owned agent's own row).
fn set_reasoning(
    core: &AppCore,
    space: &str,
    participant: &str,
    effort: Option<eidola_app_core::ReasoningEffort>,
) {
    core.runtime()
        .block_on(core.update_space_participant(
            participant.to_string(),
            eidola_app_core::ParticipantUpdate {
                reasoning_effort: Some(effort),
                ..Default::default()
            },
            eidola_app_core::ExpectedScope::SpaceOwned {
                space_id: space.to_string(),
            },
        ))
        .expect("set reasoning");
}

/// **A participant's reasoning setting reaches an Eidola model whose catalog
/// row names its architecture**, as `reasoning_effort`, in a body the
/// gateway's strict request type accepts; one that sets none sends none, and
/// returning to the model's default sends none again.
#[test]
fn a_participants_reasoning_is_sent_to_a_model_whose_prompt_format_is_known() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkStreaming,
            declared_architecture: Some("Qwen38Dense27B"),
            ..MockConfig::default()
        });
        with_account(&core);
        let first = turn(&core, "How do tides work?", None, None);
        let space = first.space_id.clone();
        let agent = agent_of(&core, &space);
        let listed = core
            .runtime()
            .block_on(core.list_space_participants(space.clone()))
            .expect("participants");
        assert!(listed.iter().all(|p| p.reasoning_effort.is_none()));

        set_reasoning(
            &core,
            &space,
            &agent,
            Some(eidola_app_core::ReasoningEffort::Low),
        );
        let listed = core
            .runtime()
            .block_on(core.list_space_participants(space.clone()))
            .expect("participants");
        let row = listed.iter().find(|p| p.id == agent).expect("the agent");
        assert_eq!(
            row.reasoning_effort,
            Some(eidola_app_core::ReasoningEffort::Low)
        );
        turn(&core, "And the moon?", Some(space.clone()), None);
        set_reasoning(&core, &space, &agent, None);
        turn(&core, "And the sun?", Some(space.clone()), None);

        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 3);
        assert!(bodies[0].get("reasoning_effort").is_none(), "none set");
        assert_eq!(bodies[1]["reasoning_effort"], "low");
        assert!(bodies[2].get("reasoning_effort").is_none(), "the default");
    });
}

/// **A model whose catalog row names no architecture is sent no setting**:
/// what a level means on it is unknown, so the participant's setting stays
/// home rather than be refused or misread.
#[test]
fn a_model_whose_prompt_format_is_unknown_is_sent_no_reasoning_setting() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkStreaming,
            ..MockConfig::default()
        });
        with_account(&core);
        let first = turn(&core, "How do tides work?", None, None);
        let space = first.space_id.clone();
        let agent = agent_of(&core, &space);
        set_reasoning(
            &core,
            &space,
            &agent,
            Some(eidola_app_core::ReasoningEffort::High),
        );
        turn(&core, "And the moon?", Some(space), None);
        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 2);
        assert!(bodies.iter().all(|b| b.get("reasoning_effort").is_none()));
    });
}

/// **A turn on another backend is sent no setting**: an OpenAI-compatible
/// server reads `reasoning_effort` its own way, or refuses it.
#[test]
fn a_turn_on_another_backend_is_sent_no_reasoning_setting() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkEitherTransport,
            declared_architecture: Some("Qwen38Dense27B"),
            ..MockConfig::default()
        });
        external_backend(&core, &mock.base_url);
        let first = core
            .runtime()
            .block_on(core.chat("hi".into(), "qwen3-8b@ext".into(), None))
            .expect("the turn completes");
        let space = first.space_id.clone();
        let agent = core
            .runtime()
            .block_on(core.list_space_participants(space.clone()))
            .expect("participants")
            .into_iter()
            .find(|p| p.model_ref.as_deref() == Some("qwen3-8b@ext"))
            .expect("the agent that answered")
            .id;
        set_reasoning(
            &core,
            &space,
            &agent,
            Some(eidola_app_core::ReasoningEffort::High),
        );
        core.runtime()
            .block_on(core.chat("again".into(), "qwen3-8b@ext".into(), Some(space)))
            .expect("the turn completes");
        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 2);
        assert!(bodies.iter().all(|b| b.get("reasoning_effort").is_none()));
    });
}

/// **An answer longer than its ceiling is continued under the setting it
/// began under**: every round of the turn carries it. On DeepSeek-V4.1 the
/// setting renders on a continuation too (it picks the generation header the
/// continued message follows), so only the same setting extends the prompt
/// the answer began with.
#[test]
fn every_round_of_a_continued_answer_carries_its_reasoning_setting() {
    for architecture in ["MimoV26Flash", "DeepSeekV41Flash"] {
        run(move || {
            let (mock, core, _dir) = setup(MockConfig {
                declared_architecture: Some(architecture),
                ..ladder_config(
                    ChatBehavior::LongAnswer {
                        requests: 3,
                        fail_at: None,
                    },
                    131_072,
                )
            });
            with_account(&core);
            let space = core
                .runtime()
                .block_on(core.post_reply("Set up.".into(), None, None))
                .expect("post")
                .space_id;
            let agent = add_model_agent(&core, &space, "Ada", "explicit");
            set_reasoning(
                &core,
                &space,
                &agent,
                Some(eidola_app_core::ReasoningEffort::High),
            );
            core.runtime()
                .block_on(answer_as(&core, &space, &agent, "Tell me everything."));
            let bodies = mock.chat_bodies();
            assert_eq!(
                bodies.len(),
                3,
                "{architecture}: the answer took three rounds"
            );
            for body in &bodies {
                assert_eq!(body["reasoning_effort"], "high", "{architecture}");
            }
            assert!(
                bodies[1..]
                    .iter()
                    .all(|b| b.get("continue_final_message").is_some()),
                "{architecture}: the later rounds continue the answer"
            );
            assert_eq!(mock.hold_mismatches(), 0, "{architecture}");
        });
    }
}

/// **Continuing an answer by hand sends the setting too**, except `none`
/// beside a continuation of the reasoning: that renders nothing on a
/// continuation and its node refuses the pair, so the reasoning is continued
/// with no setting.
#[test]
fn a_continuation_sends_the_setting_unless_it_would_turn_off_the_reasoning_it_continues() {
    run(|| {
        for (architecture, cut, effort, sent) in [
            (
                "MimoV26Flash",
                Cut::Reasoning,
                eidola_app_core::ReasoningEffort::Medium,
                Some("medium"),
            ),
            (
                "MimoV26Flash",
                Cut::Answer,
                eidola_app_core::ReasoningEffort::None,
                Some("none"),
            ),
            (
                "MimoV26Flash",
                Cut::Reasoning,
                eidola_app_core::ReasoningEffort::None,
                None,
            ),
            // DeepSeek renders the setting on a continuation: the reasoning is
            // continued in thinking mode at the level it began at, and an
            // answer begun in chat mode is continued in chat mode.
            (
                "DeepSeekV41Flash",
                Cut::Reasoning,
                eidola_app_core::ReasoningEffort::Medium,
                Some("medium"),
            ),
            (
                "DeepSeekV41Flash",
                Cut::Answer,
                eidola_app_core::ReasoningEffort::None,
                Some("none"),
            ),
        ] {
            let (mock, core, _dir) = setup(MockConfig {
                chat: ChatBehavior::ContinueAfterLength { cut, again: false },
                declared_architecture: Some(architecture),
                ..MockConfig::default()
            });
            with_account(&core);
            let space = core
                .runtime()
                .block_on(core.post_reply("Set up.".into(), None, None))
                .expect("post")
                .space_id;
            let agent = add_model_agent(&core, &space, "Ada", "explicit");
            set_reasoning(&core, &space, &agent, Some(effort));
            core.runtime()
                .block_on(answer_as(&core, &space, &agent, "How do tides work?"));
            let cut_id = core
                .runtime()
                .block_on(core.get_space_tree(space.clone()))
                .expect("tree")
                .pop()
                .expect("the cut-off answer")
                .action_id;
            core.runtime()
                .block_on(core.continue_answer(cut_id))
                .expect("the continuation");
            let bodies = mock.chat_bodies();
            assert_eq!(bodies.len(), 2);
            assert_eq!(bodies[0]["reasoning_effort"], effort.as_str());
            assert!(bodies[1].get("continue_final_message").is_some());
            assert_eq!(
                bodies[1].get("reasoning_effort").and_then(|v| v.as_str()),
                sent,
                "{architecture} {cut:?} under {effort:?}"
            );
        }
    });
}

/// **An answer cut on a row of any known format is continued by hand**: the
/// door's preflight passes the continuation (the reasoning before any answer,
/// the answer once there is one) and sends exactly the request the answer was
/// written to, extended by it.
#[test]
fn a_known_formats_answer_cut_at_its_ceiling_is_continued_by_hand() {
    let cases = [
        "MimoV26Flash",
        "DeepSeekV41Flash",
        "Qwen38Dense27B",
        "Qwen35Dense2B",
        "Qwen4Moe35BA3B",
    ]
    .map(|architecture| [(architecture, Cut::Answer), (architecture, Cut::Reasoning)]);
    for (architecture, cut) in cases.into_iter().flatten() {
        run(move || {
            let label = format!("{architecture} {cut:?}");
            let (mock, core, _dir) = setup(MockConfig {
                chat: ChatBehavior::ContinueAfterLength { cut, again: false },
                declared_architecture: Some(architecture),
                ..MockConfig::default()
            });
            with_account(&core);
            let first = core
                .runtime()
                .block_on(core.chat("How do tides work?".into(), MODEL.into(), None))
                .expect("the cut-off turn");
            assert!(first.truncated, "{label}");
            assert!(first.continuable, "{label}: its format continues it");
            let cut_id = first.response_action_id.clone().unwrap();
            let res = core
                .runtime()
                .block_on(core.continue_answer(cut_id))
                .unwrap_or_else(|e| panic!("{label}: {e:?}"));
            assert!(!res.truncated, "{label}");
            let bodies = mock.chat_bodies();
            assert_eq!(bodies.len(), 2, "{label}");
            let field = match cut {
                Cut::Reasoning => "reasoning_content",
                _ => "content",
            };
            assert_continues(&bodies[0], &bodies[1], field);
            assert!(spending_credentials(&core).is_empty(), "{label}");
        });
    }
}

/// **An answer cut before any text is never gone on with**, by itself or by
/// hand. Its engine gave nothing out and says it cannot continue; sent back, it
/// would be an empty reasoning, which opens the reasoning of a model that was
/// answering without any (Qwen3.5 where no setting is sent).
#[test]
fn an_answer_cut_before_any_text_is_never_continued() {
    use eidola_app_core::ReasoningEffort as E;
    for architecture in ["Qwen35Dense2B", "Qwen38Dense27B", "MimoV26Flash"] {
        for effort in [None, Some(E::None), Some(E::High)] {
            run(move || {
                let label = format!("{architecture} {effort:?}");
                let (mock, core, _dir) = setup(MockConfig {
                    chat: ChatBehavior::ContinueAfterLength {
                        cut: Cut::BeforeText,
                        again: false,
                    },
                    declared_architecture: Some(architecture),
                    ..MockConfig::default()
                });
                with_account(&core);
                let space = core
                    .runtime()
                    .block_on(core.post_reply("Set up.".into(), None, None))
                    .expect("post")
                    .space_id;
                let agent = add_model_agent(&core, &space, "Ada", "explicit");
                set_reasoning(&core, &space, &agent, effort);
                core.runtime()
                    .block_on(answer_as(&core, &space, &agent, "How do tides work?"));
                assert_eq!(mock.chat_bodies().len(), 1, "{label}");
                let written = inferences(&core, &space).pop().expect("the answer");
                assert_eq!(block_text(&written), "", "{label}");
                assert!(written.truncated && !written.continuable, "{label}");
                let refused = core
                    .runtime()
                    .block_on(core.continue_answer(last_answer(&core, &space)))
                    .expect_err("nothing to go on from");
                assert!(
                    matches!(refused, AppError::WrongPostKind { .. }),
                    "{label}: {refused:?}"
                );
                assert_eq!(mock.chat_bodies().len(), 1, "{label}");
                assert!(spending_credentials(&core).is_empty(), "{label}");
            });
        }
    }
}

/// The current generation of the last item in `space`'s tree: the answer just
/// written.
fn last_answer(core: &AppCore, space: &str) -> String {
    core.runtime()
        .block_on(core.get_space_tree(space.to_string()))
        .expect("tree")
        .pop()
        .expect("the cut-off answer")
        .action_id
}

/// **A continuation by hand restores the reasoning setting its answer began
/// under**, not the author's setting now: the request it extends is read from the Record, its `reasoning_effort` with it. On DeepSeek-V4.1
/// and the Qwen formats the setting renders on a continuation, so a setting changed since — switched to
/// `none`, cleared, set where none was, or moved to another level — would have
/// the model continue a prompt that no longer extends the one it was writing
/// to. The turn after the continuation is an ordinary one, under the setting
/// the author has now.
#[test]
fn a_continuation_restores_the_reasoning_setting_its_answer_began_under() {
    use eidola_app_core::ReasoningEffort as E;
    for architecture in [
        "DeepSeekV41Flash",
        "MimoV26Flash",
        "Qwen38Dense27B",
        "Qwen35Dense2B",
    ] {
        for (cut, began, now) in [
            (Cut::Answer, Some(E::High), Some(E::None)),
            (Cut::Reasoning, Some(E::High), Some(E::None)),
            (Cut::Answer, Some(E::Low), None),
            (Cut::Reasoning, Some(E::Medium), Some(E::Xhigh)),
            (Cut::Answer, None, Some(E::High)),
            (Cut::Reasoning, None, Some(E::None)),
            (Cut::Answer, Some(E::None), Some(E::High)),
        ] {
            run(move || {
                let label = format!("{architecture} {cut:?}: began under {began:?}, now {now:?}");
                let (mock, core, _dir) = setup(MockConfig {
                    chat: ChatBehavior::ContinueAfterLength { cut, again: false },
                    declared_architecture: Some(architecture),
                    ..MockConfig::default()
                });
                with_account(&core);
                let space = core
                    .runtime()
                    .block_on(core.post_reply("Set up.".into(), None, None))
                    .expect("post")
                    .space_id;
                let agent = add_model_agent(&core, &space, "Ada", "explicit");
                set_reasoning(&core, &space, &agent, began);
                core.runtime()
                    .block_on(answer_as(&core, &space, &agent, "How do tides work?"));
                let cut_id = last_answer(&core, &space);
                set_reasoning(&core, &space, &agent, now);
                let res = core
                    .runtime()
                    .block_on(core.continue_answer(cut_id))
                    .unwrap_or_else(|e| panic!("{label}: {e:?}"));
                assert!(!res.truncated, "{label}");

                let bodies = mock.chat_bodies();
                assert_eq!(bodies.len(), 2, "{label}");
                let effort = |body: &serde_json::Value| {
                    body.get("reasoning_effort")
                        .map(|v| v.as_str().expect("a level").to_string())
                };
                let began_str = began.map(|e| e.as_str().to_string());
                assert_eq!(effort(&bodies[0]), began_str, "{label}: the answer");
                assert_eq!(effort(&bodies[1]), began_str, "{label}: its continuation");
                let field = match cut {
                    Cut::Reasoning => "reasoning_content",
                    _ => "content",
                };
                // Otherwise the request the answer was written to, extended
                // by it.
                let [original, continued] = [&bodies[0], &bodies[1]].map(|body| {
                    let mut body = body.clone();
                    body.as_object_mut().unwrap().remove("reasoning_effort");
                    body
                });
                assert_continues(&original, &continued, field);

                // The next turn is asked under the setting the author has now.
                core.runtime()
                    .block_on(answer_as(&core, &space, &agent, "And the moon?"));
                let bodies = mock.chat_bodies();
                assert_eq!(bodies.len(), 3, "{label}");
                assert_eq!(
                    effort(&bodies[2]),
                    now.map(|e| e.as_str().to_string()),
                    "{label}: the next turn"
                );
                assert!(bodies[2].get("continue_final_message").is_none());
            });
        }
    }
}

/// **A continuation under a setting changed since still declares its anchor**:
/// it sends the setting the anchor was sent with, so its prompt digests as an
/// extension of the anchor's and the client declares the cached prefix. Under the author's new setting it would digest as another prompt and
/// be sent undeclared, at the full prompt rate.
#[test]
fn a_continuation_under_a_changed_setting_still_declares_its_anchor() {
    use eidola_app_core::ReasoningEffort as E;
    for (began, now) in [
        (Some(E::High), Some(E::None)),
        (Some(E::High), None),
        (None, Some(E::Low)),
    ] {
        run(move || {
            let label = format!("began under {began:?}, now {now:?}");
            let (mock, core, _dir) = setup(MockConfig {
                declared_architecture: Some("DeepSeekV41Flash"),
                ..declaring_config(ChatBehavior::ContinueAfterLength {
                    cut: Cut::Answer,
                    again: false,
                })
            });
            with_account(&core);
            let space = core
                .runtime()
                .block_on(core.post_reply("Set up.".into(), None, None))
                .expect("post")
                .space_id;
            let agent = add_model_agent(&core, &space, "Ada", "explicit");
            set_reasoning(&core, &space, &agent, began);
            core.runtime()
                .block_on(answer_as(&core, &space, &agent, &long_prompt("tides")));
            let cut_id = last_answer(&core, &space);
            set_reasoning(&core, &space, &agent, now);
            core.runtime()
                .block_on(core.continue_answer(cut_id))
                .unwrap_or_else(|e| panic!("{label}: {e:?}"));

            let bodies = mock.chat_bodies();
            assert_eq!(bodies.len(), 2, "{label}");
            assert!(
                declared_prefix(&bodies[1]).is_some(),
                "{label}: the anchor is declared"
            );
            assert_eq!(
                bodies[1].get("reasoning_effort"),
                bodies[0].get("reasoning_effort"),
                "{label}"
            );
            assert_declarations_exact(&mock);
            assert_eq!(mock.declared_refusals(), 0, "{label}");
        });
    }
}

// ===========================================================================
// Streaming regeneration
// ===========================================================================

/// A regeneration sends the `Revise` context (the generation being replaced is
/// withheld), streams its deltas, and writes exactly one successor generation.
#[test]
fn streaming_regeneration_revises_in_place_and_streams_its_deltas() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkEitherTransport,
            ..MockConfig::default()
        });
        with_account(&core);

        let first = core
            .runtime()
            .block_on(core.chat("How do tides work?".into(), MODEL.into(), None))
            .expect("first chat");
        let tree = core
            .runtime()
            .block_on(core.get_space_tree(first.space_id.clone()))
            .expect("tree");
        let u1_item = tree[0].item_id.clone();
        let answer = tree[1].action_id.clone();

        let (tx, events_rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        let (res, content, reasoning) = core.runtime().block_on(async {
            let regen = core.regenerate_stream(answer.clone(), MODEL.into(), tx);
            let (res, (content, reasoning)) = tokio::join!(regen, collect_deltas(events_rx));
            (res, content, reasoning)
        });
        let res = res.expect("streaming regenerate");

        // The deltas arrived — the whole point of the door.
        assert_eq!(content, "Hello from the stream.");
        assert_eq!(reasoning, "thinking…");
        assert_eq!(res.content, "Hello from the stream.");

        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 2, "one chat + one regenerate");
        assert_eq!(
            bodies[1].get("stream").and_then(|s| s.as_bool()),
            Some(true),
            "the streaming door must ask for a stream"
        );

        // `Revise` context: the upstream question only. The generation being
        // replaced is withheld, so the model does not read its own last try.
        let stamps = Stamps::of(&core, &first.space_id);
        assert_eq!(
            flat_messages(&bodies[1]),
            vec![
                (
                    "system".to_string(),
                    system_message(Some(SEEDED_SYSTEM_PROMPT), DEFAULT_AGENT_LABEL)
                ),
                (
                    "user".to_string(),
                    stamps.headed(&u1_item, HUMAN_LABEL, "How do tides work?")
                )
            ],
        );

        // Exactly one successor generation of the same item — a new version of
        // the answer, never a reply branch.
        let tree = core
            .runtime()
            .block_on(core.get_space_tree(first.space_id))
            .expect("tree");
        assert_eq!(tree.len(), 2, "still one question and one answer");
        assert_eq!(tree[1].item_id, tree[1].item_id, "same item");
        assert_eq!(tree[1].generation_count, 2, "the answer has two versions");
        assert_eq!(
            tree[1].action_id,
            res.response_action_id.expect("a successor generation"),
        );
    });
}

/// Two regenerations of one post cannot both spend. The claim is process-wide
/// and lives with the running turn, not with whoever asked for it — so a second
/// ask is refused **before** the credential, which is the only place refusing
/// costs nothing (the durable single-successor index rejects the loser only
/// after both have paid).
#[test]
fn a_second_regeneration_of_one_post_is_refused_before_it_spends() {
    run(|| {
        // The mock holds each answer, so the first regeneration is provably
        // still running when the second asks — the state the guard is about.
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkEitherTransport,
            chat_delay_ms: 2_000,
            ..MockConfig::default()
        });
        with_account(&core);

        let first = core
            .runtime()
            .block_on(core.chat("How do tides work?".into(), MODEL.into(), None))
            .expect("first chat");
        let tree = core
            .runtime()
            .block_on(core.get_space_tree(first.space_id.clone()))
            .expect("tree");
        let answer = tree[1].action_id.clone();
        let before = mock.chat_hits();

        // The first regeneration's consumer drops its receiver immediately —
        // the window closed — while the turn itself runs on. The second ask
        // must still meet the claim.
        let (tx1, rx1) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        let (tx2, rx2) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        let (first_res, second_res) = core.runtime().block_on(async {
            let a = core.regenerate_stream(answer.clone(), MODEL.into(), tx1);
            let b = async {
                // Let the first claim its item before the second asks. The
                // held response keeps it claimed until well after this.
                until_upstream_reached(&mock, before).await;
                core.regenerate_stream(answer.clone(), MODEL.into(), tx2)
                    .await
            };
            let (a, b, _, _) = tokio::join!(a, b, collect_deltas(rx1), collect_deltas(rx2));
            (a, b)
        });

        first_res.expect("the first regeneration runs");
        let err = second_res.expect_err("the second must be refused");
        assert!(
            matches!(err, AppError::RegenerationInFlight { .. }),
            "got {err:?}"
        );
        assert_eq!(
            mock.chat_hits() - before,
            1,
            "the refused ask sent no model request"
        );

        // One successor, one spend — not two of either.
        let tree = core
            .runtime()
            .block_on(core.get_space_tree(first.space_id))
            .expect("tree");
        assert_eq!(tree[1].generation_count, 2);
    });
}

/// The claim is released when the turn ends, whichever way it ended — so a
/// refused-then-retried regeneration is an ordinary regeneration.
#[test]
fn a_finished_regeneration_releases_its_claim() {
    run(|| {
        let (_mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkEitherTransport,
            ..MockConfig::default()
        });
        with_account(&core);

        let first = core
            .runtime()
            .block_on(core.chat("How do tides work?".into(), MODEL.into(), None))
            .expect("first chat");
        let tree = core
            .runtime()
            .block_on(core.get_space_tree(first.space_id.clone()))
            .expect("tree");
        let answer = tree[1].action_id.clone();

        for _ in 0..2 {
            let (tx, events_rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
            core.runtime()
                .block_on(async {
                    let regen = core.regenerate_stream(answer.clone(), MODEL.into(), tx);
                    let (res, _) = tokio::join!(regen, collect_deltas(events_rx));
                    res
                })
                .expect("a released claim lets the next regeneration through");
        }

        let tree = core
            .runtime()
            .block_on(core.get_space_tree(first.space_id))
            .expect("tree");
        assert_eq!(tree[1].generation_count, 3, "two regenerations landed");
    });
}

/// The claim is only worth what it covers, and **the tip is inside it**.
///
/// A regeneration that resolved the post's current generation *before* claiming
/// can be overtaken between the two: the winner commits its successor and
/// releases the item, and the loser then claims a free item and carries a tip
/// that has already been superseded — acquiring and spending a credential on a
/// turn whose successor `idx_one_successor_per_action` is certain to refuse.
/// Reading the tip under the claim makes that unrepresentable: the caller that
/// waited revises whatever is there when its turn comes.
///
/// Staged rather than raced — `Window::RegenerationClaim` stops the
/// first regeneration in exactly the window the ordering is about.
#[test]
fn a_regeneration_that_waited_for_the_claim_revises_the_generation_it_finds() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkEitherTransport,
            ..MockConfig::default()
        });
        with_account(&core);

        let first = core
            .runtime()
            .block_on(core.chat("How do tides work?".into(), MODEL.into(), None))
            .expect("first chat");
        let tree = core
            .runtime()
            .block_on(core.get_space_tree(first.space_id.clone()))
            .expect("tree");
        let answer = tree[1].action_id.clone();
        let before = mock.chat_hits();

        let mut window =
            core.test_open_window(eidola_app_core::test_seams::Window::RegenerationClaim);
        let (waited, overtaker_tip) = std::thread::scope(|scope| {
            let waiting = scope.spawn(|| {
                let (tx, events_rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
                core.runtime().block_on(async {
                    let regen = core.regenerate_stream(answer.clone(), MODEL.into(), tx);
                    let (res, _) = tokio::join!(regen, collect_deltas(events_rx));
                    res
                })
            });
            let resume = core
                .runtime()
                .block_on(window.recv())
                .expect("the first regeneration reaches the claim window");
            // Closing the window lets every later regeneration run straight
            // through it — only the first one is being staged.
            drop(window);

            // The overtaker claims the free item, commits a new generation and
            // releases it, all while the first is still holding here.
            let (tx, events_rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
            let overtaker = core
                .runtime()
                .block_on(async {
                    let regen = core.regenerate_stream(answer.clone(), MODEL.into(), tx);
                    let (res, _) = tokio::join!(regen, collect_deltas(events_rx));
                    res
                })
                .expect("the overtaking regeneration lands");
            let overtaker_tip = overtaker
                .response_action_id
                .expect("the overtaker wrote a successor");

            resume.send(()).expect("the waiting regeneration resumes");
            (waiting.join().expect("the waiting thread"), overtaker_tip)
        });

        let waited = waited.expect("the regeneration that waited revises what it finds");
        let tip = waited
            .response_action_id
            .expect("it wrote a successor of its own");
        assert_ne!(tip, overtaker_tip, "two generations, not one");

        let tree = core
            .runtime()
            .block_on(core.get_space_tree(first.space_id))
            .expect("tree");
        assert_eq!(tree.len(), 2, "still one question and one answer");
        assert_eq!(
            tree[1].generation_count, 3,
            "both regenerations landed as generations of the one item"
        );
        assert_eq!(tree[1].action_id, tip, "the last to finish is the tip");
        assert_eq!(
            mock.chat_hits() - before,
            2,
            "two regenerations, two model requests — neither paid for nothing"
        );
    });
}

/// **What a reply written against a post being regenerated actually costs.**
///
/// The two doors are independent here by design: the claim keyed by item makes
/// one *regeneration* of a post exclusive, and says nothing about a **reply**
/// to it. So a reply started while the answer is being revised is accepted,
/// spends, and commits — and because reply threading follows item identity, the
/// tree then resolves its edge to the item's new tip and shows it beneath an
/// answer it was never written against.
///
/// Pinned as the **current, deliberate** app-core behaviour, and as the reason
/// the exclusivity lives where the verbs do: re-threading is what keeps a reply
/// from dangling when any writer supersedes its antecedent — a second window, a
/// delegated room's driver, a CLI post — and refusing every reply to a claimed
/// item would take that asynchrony away from all of them to solve one surface's
/// affordance problem. The surface that offers both verbs is the one that knows
/// the reader pressed them a second apart.
#[test]
fn a_reply_written_during_a_regeneration_rethreads_onto_the_answer_it_never_saw() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkEitherTransport,
            chat_delay_ms: 1_500,
            ..MockConfig::default()
        });
        with_account(&core);

        let first = core
            .runtime()
            .block_on(core.chat("How do tides work?".into(), MODEL.into(), None))
            .expect("first chat");
        let tree = core
            .runtime()
            .block_on(core.get_space_tree(first.space_id.clone()))
            .expect("tree");
        let answer = tree[1].action_id.clone();
        let before = mock.chat_hits();

        // Both in flight at once: the answer is being revised while a reply is
        // written against the generation that is on its way out.
        let (regen, reply) = core.runtime().block_on(async {
            let (tx1, rx1) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
            let regenerating = async {
                let r = core.regenerate_stream(answer.clone(), MODEL.into(), tx1);
                let (r, _) = tokio::join!(r, collect_deltas(rx1));
                r
            };
            let replying = async {
                // Let the regeneration claim and get its request out first.
                until_upstream_reached(&mock, before).await;
                let (tx2, rx2) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
                let r =
                    core.respond_stream(first.space_id.clone(), MODEL.into(), answer.clone(), tx2);
                let (r, _) = tokio::join!(r, collect_deltas(rx2));
                r
            };
            tokio::join!(regenerating, replying)
        });

        let regen = regen.expect("the regeneration lands");
        let reply = reply.expect("and the reply is accepted — nothing refuses it");
        let new_tip = regen.response_action_id.expect("a successor generation");
        let reply_id = reply.response_action_id.expect("the reply was written");
        assert!(reply.credits_charged > 0, "and it was billed");

        let tree = core
            .runtime()
            .block_on(core.get_space_tree(first.space_id))
            .expect("tree");
        let reply_row = tree
            .iter()
            .find(|n| n.action_id == reply_id)
            .expect("the reply is in the tree");
        assert_eq!(
            reply_row.parent_action_id.as_deref(),
            Some(new_tip.as_str()),
            "the reply hangs beneath the regenerated answer — item identity \
             resolved its edge onto a generation it was never written against"
        );
        assert_ne!(new_tip, answer, "the answer really was superseded");
    });
}

/// **A regeneration that fails announces its end too.**
///
/// Supersession is only half an ending: a regeneration that succeeds leaves a
/// new generation for a surface to notice, but one that fails leaves nothing a
/// transcript read can see — no action row, at most a Record entry attached to
/// nothing. A surface refused by the claim would
/// therefore go on saying "already being regenerated" for the life of the
/// window. The claim's release is the fact that ends it, and it is published
/// rather than inferred.
#[test]
fn a_failed_regeneration_still_settles_its_claim() {
    run(|| {
        // The regeneration's stream ends without ever saying it finished — a
        // failure that writes no successor, which is exactly the ending
        // supersession cannot provide.
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkThenStreamEndsWithoutDone,
            chat_delay_ms: 2_000,
            ..MockConfig::default()
        });
        with_account(&core);

        let first = core
            .runtime()
            .block_on(core.chat("How do tides work?".into(), MODEL.into(), None))
            .expect("first chat");
        let tree = core
            .runtime()
            .block_on(core.get_space_tree(first.space_id.clone()))
            .expect("tree");
        let answer = tree[1].action_id.clone();
        let item = tree[1].item_id.clone();

        // Nothing is running, so the wait is already over — a caller that asks
        // after the release is not left waiting for an event that is past.
        let idle = core.runtime().block_on(async {
            tokio::time::timeout(
                std::time::Duration::from_secs(5),
                core.regeneration_settled(item.clone()),
            )
            .await
        });
        assert!(idle.is_ok(), "an unclaimed item settles immediately");
        let before = mock.chat_hits();

        let (regen, (second, early)) = core.runtime().block_on(async {
            let (tx, events_rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
            let running = async {
                let r = core.regenerate_stream(answer.clone(), MODEL.into(), tx);
                let (r, _) = tokio::join!(r, collect_deltas(events_rx));
                r
            };
            let probe = async {
                // Let the claim be taken; the held response keeps it claimed
                // well past everything below.
                until_upstream_reached(&mock, before).await;
                let (tx2, rx2) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
                let second = {
                    let s = core.regenerate_stream(answer.clone(), MODEL.into(), tx2);
                    let (s, _) = tokio::join!(s, collect_deltas(rx2));
                    s
                };
                // A refused second ask proves the claim is held *right now*, so
                // a wait resolving here would be answering about nothing.
                let early = tokio::time::timeout(
                    std::time::Duration::from_millis(300),
                    core.regeneration_settled(item.clone()),
                )
                .await;
                // Now park a waiter **while the claim is still held** and let
                // it run to the release. This is the arm that matters: the
                // immediate arm answers a caller that asks too late, and only
                // this one proves the release *wakes* what is waiting on it.
                let parked = tokio::time::timeout(
                    std::time::Duration::from_secs(10),
                    core.regeneration_settled(item.clone()),
                )
                .await;
                (second, (early, parked))
            };
            tokio::join!(running, probe)
        });
        let (early, parked) = early;

        assert!(
            matches!(regen, Err(AppError::Network { .. })),
            "the regeneration failed without writing anything; got {regen:?}"
        );
        assert!(
            matches!(second, Err(AppError::RegenerationInFlight { .. })),
            "the claim was held while it ran; got {second:?}"
        );
        assert!(
            early.is_err(),
            "and the wait held with it — a claim in flight has not settled"
        );
        assert!(
            parked.is_ok(),
            "a waiter parked while the claim was held is woken by its release"
        );

        // The transcript is exactly what it was: nothing superseded the answer,
        // so nothing a refresh could read had changed.
        let tree = core
            .runtime()
            .block_on(core.get_space_tree(first.space_id))
            .expect("tree");
        assert_eq!(tree.len(), 2, "no successor post; got {tree:#?}");
        assert_eq!(tree[1].action_id, answer, "the tip did not move");
        assert_eq!(tree[1].generation_count, 1, "still one generation");

        // And yet the wait is over — the release announced itself.
        let settled = core.runtime().block_on(async {
            tokio::time::timeout(
                std::time::Duration::from_secs(5),
                core.regeneration_settled(item.clone()),
            )
            .await
        });
        assert!(
            settled.is_ok(),
            "a failed regeneration releases its claim and says so, though it \
             leaves no successor to notice"
        );
    });
}

// ===========================================================================
// A stream that ends without ever saying it is over
// ===========================================================================

/// **Partial data from a connection that stopped is not a whole answer.** Every
/// byte is well-formed (this is not the mid-frame abort, which fails in the
/// decoder) and the only thing missing is the gateway's claim to have finished.
/// What arrived is written as cut off, never as whole.
#[test]
fn a_stream_that_never_says_it_finished_is_no_whole_answer() {
    run(|| {
        let (_mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::StreamingEndsWithoutDone,
            ..MockConfig::default()
        });
        with_account(&core);
        // Too late to go on with by itself: one request, and its answer so far.
        core.test_sleep_through(std::time::Duration::from_secs(11 * 60));
        let mut rx = core.subscribe_changes();

        let (tx, events_rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        let (res, content) = core.runtime().block_on(async {
            let chat = core.chat_stream("stream me".into(), MODEL.into(), None, tx);
            let (res, (content, _)) = tokio::join!(chat, collect_deltas(events_rx));
            (res, content)
        });

        let result = res.expect("the turn ends with what arrived");
        assert!(result.truncated && result.continuable, "never a whole one");
        assert!(!content.is_empty(), "the deltas reached the consumer");
        assert_eq!(result.content, content);

        let space_id = only_space(&core);
        let messages = core
            .runtime()
            .block_on(core.get_space_messages(space_id.clone()))
            .expect("messages");
        assert_eq!(messages.len(), 2, "{messages:?}");

        // The exchange's row says why the answer is not whole: the gateway's
        // `200` does not.
        let rows = completion_rows(&core);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].response_status, Some(200));
        let error = rows[0].error.as_deref().expect("the row states the ending");
        assert!(error.contains("ended without finishing"), "{error}");
        let changes = drain(&mut rx);
        assert!(changes.contains(&Change::Record), "got {changes:?}");
        assert!(
            changes.contains(&Change::Space(space_id)),
            "got {changes:?}"
        );
    });
}

/// **And a regeneration keeps the answer it would have replaced.** This is why
/// the rule is the conservative one: `Revise` supersedes, so persisting
/// transport-cut text here destroys a real answer and leaves a severed one in
/// its place. The claim releases and announces itself as it does on any other
/// failure, so a window marking the collision stops marking it.
#[test]
fn a_regeneration_whose_stream_never_finished_keeps_the_answer_it_would_replace() {
    run(|| {
        let (_mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkThenStreamEndsWithoutDone,
            ..MockConfig::default()
        });
        with_account(&core);

        let first = core
            .runtime()
            .block_on(core.chat("How do tides work?".into(), MODEL.into(), None))
            .expect("first chat");
        let tree = core
            .runtime()
            .block_on(core.get_space_tree(first.space_id.clone()))
            .expect("tree");
        let answer = tree[1].action_id.clone();
        let item = tree[1].item_id.clone();
        let original = block_text(&tree[1]);
        assert!(!original.is_empty(), "there is a real answer to protect");

        let (tx, events_rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        let res = core.runtime().block_on(async {
            let regen = core.regenerate_stream(answer.clone(), MODEL.into(), tx);
            let (res, _) = tokio::join!(regen, collect_deltas(events_rx));
            res
        });
        assert!(matches!(res, Err(AppError::Network { .. })), "got {res:?}");

        let tree = core
            .runtime()
            .block_on(core.get_space_tree(first.space_id))
            .expect("tree");
        assert_eq!(tree.len(), 2, "no successor post; got {tree:#?}");
        assert_eq!(tree[1].action_id, answer, "the tip did not move");
        assert_eq!(block_text(&tree[1]), original, "the answer is intact");
        assert_eq!(tree[1].generation_count, 1, "still one generation");

        // The claim ends the way it ends on every other failure.
        let settled = core.runtime().block_on(async {
            tokio::time::timeout(
                std::time::Duration::from_secs(5),
                core.regeneration_settled(item),
            )
            .await
        });
        assert!(settled.is_ok(), "the claim released and announced it");
    });
}

// ---------------------------------------------------------------------------
// Recovery vs. a turn that is still flying
// ---------------------------------------------------------------------------

/// A credential is `spending` from the instant its pending-refund row is
/// written until its successor is minted, and the database cannot say which of
/// the two situations that covers: a request in flight, or a hold stranded by
/// a process that died mid-turn. Only the second is recoverable.
///
/// The recovery endpoint takes an unrecorded nullifier as proof the request
/// never arrived — it records it and refunds — so asking it about a live hold
/// does not merely fail to help, it **breaks the turn**: the real request then
/// reaches the server with a nullifier already recorded and is refused as a
/// replay, and an answer the account paid for is lost because somebody asked
/// for the money back on its behalf. This is why the process taking the turn
/// keeps its own record of which holds are its own, and recovery reads it.
#[test]
fn a_hold_a_live_turn_is_flying_with_is_not_recovered() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkBlocking,
            // A window to act inside — an instant answer makes an in-flight
            // turn unobservable, and this is entirely about that instant.
            chat_delay_ms: 1_500,
            ..MockConfig::default()
        });
        with_account(&core);

        let (turn, in_flight, recovered) = core.runtime().block_on(async {
            let taking = core.chat("How do tides work?".into(), MODEL.into(), None);
            let recovering = async {
                // Let the turn take its hold and get its request out.
                until_upstream_reached(&mock, 0).await;
                let in_flight = core
                    .wallet_spending_credentials("eidola")
                    .await
                    .expect("the wallet reads");
                let recovered = core
                    .recover_spending_credentials("eidola")
                    .await
                    .expect("recovery runs");
                (in_flight, recovered)
            };
            let (turn, (in_flight, recovered)) = tokio::join!(taking, recovering);
            (turn, in_flight, recovered)
        });

        assert_eq!(
            in_flight.len(),
            1,
            "the fixture has to actually catch the hold mid-flight to prove anything"
        );
        assert!(
            recovered.is_empty(),
            "a hold whose request is still going is not stranded: {recovered:?}"
        );
        assert_eq!(
            mock.refund_hits(),
            0,
            "and the server was never even asked about it — the ask is what \
             records the nullifier and dooms the turn"
        );
        let turn = turn.expect("so the turn still lands");
        assert!(turn.credits_charged > 0, "and is billed, once");
    });
}

/// The other half, and the reason the record is dropped rather than cleared at
/// any particular success: a hold whose turn ended without settling it **is**
/// stranded, and must be recoverable again the moment that turn is over.
#[test]
fn a_hold_whose_turn_ended_without_settling_it_is_recovered() {
    run(|| {
        let (_mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkBlockingNoInlineRefund,
            // The round's own settlement attempt fails; the next call to the
            // recovery endpoint succeeds.
            refund: RefundMode::FailFirst(1),
            ..MockConfig::default()
        });
        with_account(&core);

        core.runtime()
            .block_on(core.chat("How do tides work?".into(), MODEL.into(), None))
            .expect("the turn answers even though its hold did not settle");

        let (in_flight, recovered) = core.runtime().block_on(async {
            let in_flight = core
                .wallet_spending_credentials("eidola")
                .await
                .expect("the wallet reads");
            let recovered = core
                .recover_spending_credentials("eidola")
                .await
                .expect("recovery runs");
            (in_flight, recovered)
        });

        assert_eq!(in_flight.len(), 1, "the turn left its hold behind");
        assert_eq!(
            recovered.len(),
            1,
            "and nothing holds it out of recovery once its turn is over"
        );
    });
}

// ===========================================================================
// The refund class on the turn path: every arm on which the server can hand
// a refund back, settled from the token it handed over — recovery only for its
// absence. `RefundMode::NotStored` is the server whose own persistence of the
// token failed: the in-band copy is still sent and recovery answers `404`, so a
// passing test here cannot be recovery in disguise.
// ===========================================================================

/// Drive one streaming ask to its end, draining the deltas.
fn stream_once(core: &AppCore, prompt: &str) -> Result<eidola_app_core::ChatResult, AppError> {
    let (tx, mut events_rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
    core.runtime().block_on(async {
        let drain = async { while events_rx.recv().await.is_some() {} };
        let chat = core.chat_stream(prompt.into(), MODEL.into(), None, tx);
        let (res, ()) = tokio::join!(chat, drain);
        res
    })
}

/// The wallet holds nothing mid-spend and at least one credential reached
/// `spent` — the hold this turn took was settled.
fn assert_settled(core: &AppCore) {
    let wallet = core
        .runtime()
        .block_on(core.wallet_lifecycle("eidola"))
        .expect("wallet");
    assert!(
        wallet.iter().any(|c| c.state == "spent"),
        "the hold settled: {wallet:?}"
    );
    assert!(
        !wallet.iter().any(|c| c.state == "spending"),
        "nothing is stranded mid-spend: {wallet:?}"
    );
}

/// The completion rows the Record holds, newest first.
fn completion_rows(core: &AppCore) -> Vec<eidola_app_core::RequestInfo> {
    core.runtime()
        .block_on(core.list_requests(50, 0))
        .expect("record")
        .into_iter()
        .filter(|r| ["/v1/chat/completions", chat_harness::items::PATH].contains(&r.path.as_str()))
        .collect()
}

fn request_detail(core: &AppCore, id: &str) -> eidola_app_core::RequestDetail {
    core.runtime()
        .block_on(core.request_detail(id.to_string()))
        .expect("detail")
        .expect("a recorded row")
}

/// REGRESSION: **a streamed turn settles from the refund its metadata event
/// carried.**
///
/// The server closes a stream with a `response.refund` event
/// carrying the refund, and sends it even when its own best-effort persistence
/// of that token failed — the arm where recovery can never answer. The turn
/// used to discard the event and ask recovery anyway, under a comment saying
/// SSE carries no inline refund, which stranded the credential in `spending`
/// for good. Both framings: one data field per event, and the payload split
/// across several (`sse_event_data`).
#[test]
fn a_streamed_turn_settles_from_the_refund_its_metadata_event_carried() {
    for behavior in [
        ChatBehavior::StreamingWithMetadataRefund,
        ChatBehavior::StreamingSplitDataFields,
    ] {
        run(move || {
            let (mock, core, _dir) = setup(MockConfig {
                chat: behavior,
                refund: RefundMode::NotStored,
                ..MockConfig::default()
            });
            with_account(&core);
            let mut rx = core.subscribe_changes();

            let res = stream_once(&core, "stream me").expect("the turn completes");
            assert_eq!(res.content, "Hello from the stream.", "{behavior:?}");
            assert_settled(&core);
            assert_eq!(
                mock.refund_hits(),
                0,
                "{behavior:?}: the token in the stream settled the hold; recovery is for its \
                 absence"
            );
            let changes = drain(&mut rx);
            assert!(
                changes.contains(&Change::Wallet(
                    eidola_app_core::EIDOLA_BACKEND_ID.to_string()
                )),
                "got {changes:?}"
            );
            assert!(changes.contains(&Change::Record), "got {changes:?}");
        });
    }
}

/// What a streamed turn hands back and what it emitted on the way: the result,
/// and every live content delta in order.
fn stream_collecting(
    core: &AppCore,
    prompt: &str,
) -> (Result<eidola_app_core::ChatResult, AppError>, Vec<String>) {
    let (tx, mut events_rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
    core.runtime().block_on(async {
        let collect = async {
            let mut deltas = Vec::new();
            while let Some(event) = events_rx.recv().await {
                if let ChatStreamEvent::ContentDelta(text) = event {
                    deltas.push(text);
                }
            }
            deltas
        };
        let chat = core.chat_stream(prompt.into(), MODEL.into(), None, tx);
        tokio::join!(chat, collect)
    })
}

/// **A padded stream reads exactly as an unpadded one.** The Eidola server
/// frames every stream as fixed-size writes on a fixed tick (comment events,
/// trailing whitespace on a JSON line, an event carried across frames); the
/// harness frames this one with the server's own framer. The turn yields the
/// same text, the same usage and the same charge, settles from the same
/// in-band refund, emits the same changes, and the Record keeps every event
/// that carried data and none of the padding, saying how much it left out.
#[test]
fn a_padded_stream_reads_exactly_as_an_unpadded_one() {
    let outcome = |behavior: ChatBehavior| {
        let (tx, rx) = std::sync::mpsc::channel();
        run(move || {
            let (mock, core, _dir) = setup(MockConfig {
                chat: behavior,
                refund: RefundMode::NotStored,
                ..MockConfig::default()
            });
            with_account(&core);
            let mut changes_rx = core.subscribe_changes();
            let (res, deltas) = stream_collecting(&core, "stream me");
            let res = res.expect("the turn completes");
            assert_settled(&core);
            assert_eq!(mock.refund_hits(), 0, "{behavior:?}: settled in-band");
            let mut changes = drain(&mut changes_rx);
            changes.sort_by_key(|c| format!("{c:?}"));
            changes.dedup();
            let rows = completion_rows(&core);
            let recorded = request_detail(&core, &rows[0].id)
                .response_body
                .expect("a recorded body");
            tx.send((
                res.content,
                deltas.concat(),
                res.input_tokens,
                res.output_tokens,
                res.credits_charged,
                changes
                    .iter()
                    .map(|c| format!("{c:?}").split('(').next().unwrap().to_string())
                    .collect::<Vec<_>>(),
                recorded,
            ))
            .unwrap();
        });
        rx.recv().unwrap()
    };
    let plain = outcome(ChatBehavior::StreamingWithMetadataRefund);
    let padded = outcome(ChatBehavior::StreamingPadded);
    assert_eq!(padded.0, "Hello from the stream.");
    assert_eq!(padded.0, plain.0, "the answer");
    assert_eq!(padded.1, plain.1, "the live deltas");
    assert_eq!((padded.2, padded.3), (plain.2, plain.3), "the usage");
    assert_eq!(padded.4, plain.4, "the charge");
    assert_eq!(padded.5, plain.5, "the changes emitted");

    let text = String::from_utf8(padded.6).expect("UTF-8");
    assert!(!text.contains("\n:"), "no padding comment is kept: {text}");
    for piece in [
        "Hello ",
        "from the ",
        "stream.",
        "[DONE]",
        "response.refund",
    ] {
        assert!(text.contains(piece), "{piece} is kept: {text}");
    }
    assert!(
        text.contains("bytes of stream padding"),
        "and the omission is stated: {text}"
    );
}

/// **The read ceiling bounds the answer, not its padding.** A slow answer's
/// frames keep coming at the frame rate, so a stream can carry far more
/// padding than the eight-megabyte ceiling while its answer is a few words.
/// Counted, that padding would end the turn at the ceiling with nothing read;
/// kept, it would fill the Record and push the answer out of it.
#[test]
fn a_long_padded_stream_is_not_cut_at_the_ceiling_or_lost_from_the_record() {
    run(|| {
        let (_mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::StreamingPaddedPastReadCeiling,
            refund: RefundMode::NotStored,
            ..MockConfig::default()
        });
        with_account(&core);
        let res = stream_once(&core, "stream me").expect("the turn completes");
        assert_eq!(res.content, "Hello from the stream.");
        assert_settled(&core);

        let rows = completion_rows(&core);
        assert_eq!(rows[0].error, None);
        let recorded = request_detail(&core, &rows[0].id)
            .response_body
            .expect("a recorded body");
        assert!(recorded.len() < 64 * 1024, "{} bytes kept", recorded.len());
        let text = String::from_utf8(recorded).expect("UTF-8");
        assert!(
            text.contains("stream.") && text.contains("[DONE]"),
            "{text}"
        );
        assert!(
            !text.contains("this Record entry keeps the first"),
            "nothing that carried data was cut: {text}"
        );
        let padding: usize = text
            .split("[eidola: ")
            .nth(1)
            .and_then(|t| t.split(' ').next())
            .and_then(|n| n.parse().ok())
            .expect("the padding note states a count");
        assert!(padding > 10 * 1024 * 1024 - 64 * 1024, "{padding}");
    });
}

/// **The ceiling is asked of events, not of transport chunks.** The answer here
/// is just under the ceiling, and its last frames arrive coalesced into one
/// chunk that is mostly padding: counted before its padding was told from its
/// data, that chunk carried the sum past the ceiling and the turn failed with
/// almost all of its answer read.
#[test]
fn an_answer_just_under_the_ceiling_is_not_pushed_over_it_by_padding() {
    run(|| {
        let (_mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::StreamingPaddedNearReadCeiling,
            ..MockConfig::default()
        });
        with_account(&core);
        let res = stream_once(&core, "stream me").expect("the turn completes");
        assert!(
            res.content.len() > 8 * 1024 * 1024 - 64 * 1024,
            "{} bytes",
            res.content.len()
        );
        assert!(res.content.bytes().all(|b| b == b'y'));
        let rows = completion_rows(&core);
        assert_eq!(rows[0].error, None);
    });
}

/// REGRESSION: **a stream that never opened still settles from the refund its
/// error body carried.**
///
/// A streaming request that fails after the server recorded the nullifier —
/// request validation, `send_stream`, a spend-proof re-encode — answers with a
/// refund-bearing JSON error body rather than a stream. The non-2xx arm read
/// the body for its message only and asked recovery for the token.
#[test]
fn a_pre_stream_failure_settles_from_the_refund_its_error_body_carried() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::Non2xxWithRefund(503),
            refund: RefundMode::NotStored,
            ..MockConfig::default()
        });
        with_account(&core);
        let mut rx = core.subscribe_changes();

        let err = stream_once(&core, "stream me").expect_err("a stream that never opened");
        assert!(
            matches!(err, AppError::Server { status: 503, .. }),
            "the upstream's own status: {err:?}"
        );
        assert_settled(&core);
        assert_eq!(mock.refund_hits(), 0, "recovery is for an absent token");

        let changes = drain(&mut rx);
        assert!(changes.contains(&Change::Record), "got {changes:?}");
        let rows = completion_rows(&core);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].response_status, Some(503));
        assert_eq!(
            rows[0].error, None,
            "a non-2xx needs no error column — its status says what happened"
        );
    });
}

/// **A refund that arrived whole settles the hold though its body was cut
/// after it.** The error document and its refunds came in full; only the
/// padding promised after it never did. The read fails, and the hold settles
/// from the refunds that arrived rather than from a recovery that, with the
/// gateway's own copy lost, has nothing to give.
#[test]
fn an_error_body_cut_after_its_refund_still_settles_in_band() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::Non2xxWithRefundCutShort(503),
            refund: RefundMode::NotStored,
            ..MockConfig::default()
        });
        with_account(&core);
        core.runtime()
            .block_on(core.chat("hello".into(), MODEL.into(), None))
            .expect_err("a body that was cut is a failed read");
        assert_settled(&core);
        assert_eq!(mock.refund_hits(), 0, "recovery is for an absent token");
    });
}

/// REGRESSION: **a `2xx` is not a stream until it is the shape that was asked
/// for — and the whole completion it carried still settles the hold.**
///
/// A backend that ignored `stream: true` answers a whole JSON completion,
/// refund and all. Parsed as SSE it yields no events and ends without `[DONE]`,
/// so the turn failed as a dropped connection and the body — the only copy of
/// the token, where the server's persistence failed — was never read.
/// `OkBlocking` with `ignores_stream` answers JSON whatever was asked,
/// which is precisely the fixture.
#[test]
fn a_streamed_ask_answered_with_a_whole_completion_is_refused_and_settles_from_it() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkBlocking,
            ignores_stream: true,
            refund: RefundMode::NotStored,
            ..MockConfig::default()
        });
        with_account(&core);
        let mut rx = core.subscribe_changes();

        let err = stream_once(&core, "stream me").expect_err("not a stream");
        match &err {
            AppError::Network { message } => assert!(
                message.contains("server-sent events"),
                "named for the shape it was not: {message}"
            ),
            other => panic!("expected a Network shape refusal, got {other:?}"),
        }
        assert_settled(&core);
        assert_eq!(
            mock.refund_hits(),
            0,
            "the body's own token settled the hold"
        );

        let changes = drain(&mut rx);
        assert!(changes.contains(&Change::Record), "got {changes:?}");
        let space_id = only_space(&core);
        let messages = core
            .runtime()
            .block_on(core.get_space_messages(space_id))
            .expect("messages");
        assert_eq!(
            messages.len(),
            1,
            "no answer is written from a refused shape"
        );

        let rows = completion_rows(&core);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].response_status, Some(200));
        assert!(
            rows[0]
                .error
                .as_deref()
                .is_some_and(|e| e.contains("server-sent events")),
            "the row carries this app's refusal, not only the upstream's 200: {:?}",
            rows[0].error
        );
    });
}

/// REGRESSION: **a body that could not be read is a read failure, not an
/// empty answer** — on both pre-stream arms. An upstream that reset after its
/// head used to read as an empty error document (the non-2xx arm defaulted the
/// failed read), so the turn reported the upstream's status for what was a
/// transport failure and the Record kept nothing of it.
#[test]
fn a_pre_stream_body_cut_short_is_reported_as_the_read_failure() {
    for (status, content_type) in [(503, "application/json"), (200, "application/json")] {
        run(move || {
            let (mock, core, _dir) = setup(MockConfig {
                chat: ChatBehavior::HeadThenCut {
                    status,
                    content_type,
                },
                ..MockConfig::default()
            });
            with_account(&core);
            let err = stream_once(&core, "stream me").expect_err("the body never arrived");
            assert!(
                matches!(err, AppError::Network { .. }),
                "{status}: a transport failure, not the head's claim: {err:?}"
            );
            assert!(mock.refund_hits() >= 1, "the hold went to recovery");
            assert_settled(&core);
            let rows = completion_rows(&core);
            assert_eq!(rows.len(), 1, "the exchange is in the Record");
            assert!(rows[0].error.is_some(), "with the failure as its error");
            assert_cut_prefix_recorded(&core, &rows[0].id);
        });
    }
}

/// **What arrived before the reset is part of the exchange**, so the Record
/// keeps it: `HeadThenCut` sends a head, the first bytes of a JSON body and
/// then nothing. A row holding an empty body would describe an exchange in
/// which no bytes came back.
fn assert_cut_prefix_recorded(core: &AppCore, id: &str) {
    let recorded = request_detail(core, id).response_body.unwrap_or_default();
    assert!(
        recorded.starts_with(br#"{"error":"#),
        "the prefix that arrived is recorded: {:?}",
        String::from_utf8_lossy(&recorded)
    );
}

// ===========================================================================
// What the turn reads and what it keeps: every peer read bounded as it
// arrives, and every recorded body bounded and honest about it.
// ===========================================================================

/// REGRESSION: **one event may not grow without end.** A backend that never
/// terminates an event grew the frame buffer until the process died; the turn
/// now refuses it at the frame ceiling, settles the hold, and records why.
#[test]
fn an_event_that_never_ends_fails_the_turn_rather_than_accumulating() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::StreamingUnterminatedFlood,
            ..MockConfig::default()
        });
        with_account(&core);
        let err = stream_once(&core, "stream me").expect_err("refused at the ceiling");
        assert!(
            matches!(&err, AppError::Network { message } if message.contains("ceiling")),
            "{err:?}"
        );
        assert!(mock.refund_hits() >= 1);
        assert_settled(&core);
        let rows = completion_rows(&core);
        assert!(
            rows[0]
                .error
                .as_deref()
                .is_some_and(|e| e.contains("ceiling")),
            "{:?}",
            rows[0].error
        );
    });
}

/// REGRESSION: **the frame ceiling holds for an event that arrives whole.**
/// The ceiling was measured only on what was left in the buffer after complete
/// events were drained, so an oversized event whose terminating blank line
/// came in the same read was taken whole — any size up to the whole-stream
/// ceiling, parsed, forwarded and persisted. It is now asked of each complete
/// event before it is drained.
#[test]
fn an_oversized_complete_event_fails_the_turn() {
    run(|| {
        let (_mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::StreamingOneOversizedEvent,
            ..MockConfig::default()
        });
        with_account(&core);
        let err = stream_once(&core, "stream me").expect_err("refused at the frame ceiling");
        assert!(
            matches!(&err, AppError::Network { message } if message.contains("single event")),
            "{err:?}"
        );
        assert_settled(&core);
        let space_id = only_space(&core);
        let messages = core
            .runtime()
            .block_on(core.get_space_messages(space_id))
            .expect("messages");
        assert_eq!(
            messages.len(),
            1,
            "no answer is written from a refused event"
        );
    });
}

/// REGRESSION: **a streamed answer is held to the read ceiling, and refused
/// only once its stream has been read to the end.** Every event here is small
/// and well framed, so no frame bound trips; the turn assembles the deltas
/// into an answer in memory, so what it takes in stops at the ceiling and
/// nothing past it reaches the caller. The stream is read on to its metadata
/// event, whose refund settles the hold (the only copy, under
/// `RefundMode::NotStored`), and the turn is refused: no answer written, the
/// Record keeping what its cap allows of the whole stream.
#[test]
fn a_stream_past_the_read_ceiling_fails_the_turn() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::StreamingPastReadCeiling,
            refund: RefundMode::NotStored,
            ..MockConfig::default()
        });
        with_account(&core);
        let mut rx = core.subscribe_changes();
        let (res, deltas) = stream_collecting(&core, "stream me");
        let err = res.expect_err("refused at the ceiling");
        assert!(
            matches!(&err, AppError::Network { message }
                if message.contains("ceiling") && message.contains("fragment")),
            "{err:?}"
        );
        let forwarded: usize = deltas.iter().map(String::len).sum();
        assert!(
            forwarded <= 8 << 20,
            "nothing past the ceiling reaches the caller: {forwarded} bytes"
        );
        assert_settled(&core);
        assert_eq!(
            mock.refund_hits(),
            0,
            "the refund at the stream's end settled the hold"
        );
        let changes = drain(&mut rx);
        assert!(
            changes.contains(&Change::Wallet(
                eidola_app_core::EIDOLA_BACKEND_ID.to_string()
            )),
            "got {changes:?}"
        );
        assert!(changes.contains(&Change::Record), "got {changes:?}");

        let space_id = only_space(&core);
        let messages = core
            .runtime()
            .block_on(core.get_space_messages(space_id))
            .expect("messages");
        assert_eq!(
            messages.len(),
            1,
            "no answer is written from a refused read"
        );

        let rows = completion_rows(&core);
        assert!(
            rows[0]
                .error
                .as_deref()
                .is_some_and(|e| e.contains("fragment")),
            "{:?}",
            rows[0].error
        );
        let recorded = request_detail(&core, &rows[0].id)
            .response_body
            .expect("a recorded body");
        let text = String::from_utf8_lossy(&recorded);
        assert!(
            text.contains("The rest was received and not retained"),
            "the whole stream was read: {}",
            &text[text.len().saturating_sub(300)..]
        );
    });
}

/// REGRESSION: **the read ceiling counts a streamed answer, not the stream it
/// arrives in.** Every delta comes in an event many times its size, so a long
/// answer's stream passes the ceiling while the answer is small; counted
/// against the envelope, the read stopped mid-stream, the turn failed, and
/// the refund at the stream's end never arrived.
#[test]
fn a_stream_whose_envelope_passes_the_read_ceiling_is_an_answer() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::StreamingEnvelopePastReadCeiling,
            refund: RefundMode::NotStored,
            ..MockConfig::default()
        });
        with_account(&core);
        let (res, deltas) = stream_collecting(&core, "stream me");
        let res = res.expect("the turn completes");
        assert_eq!(res.content, "y".repeat(160));
        assert_eq!(deltas.concat(), res.content);
        assert_settled(&core);
        assert_eq!(
            mock.refund_hits(),
            0,
            "the refund at the stream's end settled the hold"
        );
        let rows = completion_rows(&core);
        assert_eq!(rows[0].error, None);
    });
}

/// **An answer past the read ceiling that carried no refund settles by
/// recovery**, and is refused and recorded like one that did.
#[test]
fn an_answer_past_the_read_ceiling_with_no_refund_is_recovered() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkBlockingPaddedPastCeiling,
            ..MockConfig::default()
        });
        with_account(&core);
        let mut rx = core.subscribe_changes();
        let err = core
            .runtime()
            .block_on(core.chat("hello".into(), MODEL.into(), None))
            .expect_err("refused at the ceiling");
        assert!(
            matches!(&err, AppError::Network { message } if message.contains("ceiling")),
            "{err:?}"
        );
        assert!(
            mock.refund_hits() >= 1,
            "no refund in band, so recovery answers"
        );
        assert_settled(&core);
        let changes = drain(&mut rx);
        assert!(changes.contains(&Change::Record), "got {changes:?}");

        let space_id = only_space(&core);
        let messages = core
            .runtime()
            .block_on(core.get_space_messages(space_id))
            .expect("messages");
        assert_eq!(messages.len(), 1, "a refused read is not an answer");
        let rows = completion_rows(&core);
        assert!(
            rows[0]
                .error
                .as_deref()
                .is_some_and(|e| e.contains("ceiling")),
            "{:?}",
            rows[0].error
        );
        let recorded = request_detail(&core, &rows[0].id)
            .response_body
            .expect("a recorded body");
        let text = String::from_utf8_lossy(&recorded);
        // The stream was read to its end, where its refunds would be, so the
        // Record states its whole size beside what it kept.
        assert!(
            text.contains("The rest was received and not retained"),
            "the whole stream was read: {}",
            &text[text.len().saturating_sub(300)..]
        );
    });
}

/// REGRESSION: **the ceiling refuses whatever the status.** A non-2xx is
/// excused from parsing — an error document need not be JSON — and that
/// excuse swallowed the ceiling: a fragment of an oversized error body became
/// a `Server` error carrying a message read off the fragment.
#[test]
fn a_non_2xx_body_past_the_read_ceiling_is_refused_too() {
    run(|| {
        let (_mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::Non2xxPaddedPastCeiling(500),
            ..MockConfig::default()
        });
        with_account(&core);
        let err = core
            .runtime()
            .block_on(core.chat("hello".into(), MODEL.into(), None))
            .expect_err("refused at the ceiling");
        assert!(
            matches!(&err, AppError::Network { message } if message.contains("ceiling")),
            "the ceiling, not the status: {err:?}"
        );
        assert_settled(&core);
        let space_id = only_space(&core);
        let tree = core
            .runtime()
            .block_on(core.get_space_tree(space_id.clone()))
            .expect("tree");
        assert!(
            !tree
                .iter()
                .any(|n| n.action_type == eidola_app_core::ActionType::Inference),
            "nothing is written from a fragment"
        );
        let rows = completion_rows(&core);
        assert!(
            rows[0]
                .error
                .as_deref()
                .is_some_and(|e| e.contains("ceiling")),
            "{:?}",
            rows[0].error
        );
    });
}

/// REGRESSION: **what the Record keeps of an answer is bounded, and a partial
/// says so** — while the answer itself is untouched.
#[test]
fn a_long_answer_is_kept_whole_and_recorded_as_the_truncation_it_is() {
    run(|| {
        let (_mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkStreamingOversized,
            ..MockConfig::default()
        });
        with_account(&core);
        let res = stream_once(&core, "stream me").expect("the turn completes");
        assert_eq!(res.content.len(), 1_200_000, "the answer is whole");

        let rows = completion_rows(&core);
        let recorded = request_detail(&core, &rows[0].id)
            .response_body
            .expect("a recorded body");
        assert!(
            recorded.len() < 1_200_000,
            "what is retained is bounded: {} bytes",
            recorded.len()
        );
        let text = String::from_utf8_lossy(&recorded);
        assert!(
            text.contains("this Record entry keeps the first"),
            "and a partial says it is one: {}",
            &text[text.len().saturating_sub(300)..]
        );
    });
}

/// REGRESSION: **the request column is bounded too, and it is the durable
/// half.** Every turn wrote its whole request body down — a long conversation's
/// prompt, every round, into the profile database and its WAL with nothing
/// pruning it. The prompt still travels upstream whole; what is bounded is
/// what is kept, and a row that keeps less says so in a request's words.
#[test]
fn an_enormous_prompt_is_recorded_as_the_truncation_it_is() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig::default());
        with_account(&core);
        // The prompt holds more than one denomination, so the wallet starts
        // with one: drained beside a fresh one, the two pay it.
        core.runtime()
            .block_on(core.account_allocate("eidola", DEFAULT_ALLOCATION_CREDITS))
            .expect("an allocation");
        let prompt = "x".repeat(2 * 1024 * 1024);
        core.runtime()
            .block_on(core.chat(prompt, MODEL.into(), None))
            .expect("the turn completes");

        let seen = mock.chat_bodies()[0].to_string();
        assert!(seen.len() > 2 * 1024 * 1024, "the prompt travels whole");

        let rows = completion_rows(&core);
        let recorded = request_detail(&core, &rows[0].id)
            .request_body
            .expect("a request body");
        assert!(
            recorded.len() < seen.len(),
            "the row keeps less than travelled: {} of {}",
            recorded.len(),
            seen.len()
        );
        let text = String::from_utf8_lossy(&recorded);
        let tail = &text[text.len().saturating_sub(300)..];
        assert!(tail.contains("-byte request"), "a request's note: {tail}");
        assert!(
            !tail.contains("response") && !tail.contains("delivered"),
            "never the response's words: {tail}"
        );
    });
}

// ===========================================================================
// Where a plain route's prompt went: a `connection` row, not a pointer to a
// backend row that can change.
// ===========================================================================

/// REGRESSION: **the Record says where an external backend's prompt went, after
/// anything is done to the backend.** The turn's external route wrote no
/// `connection` row, so the request's only path to a URL was its `backend_id`
/// — a key to a row the reader can replace under the same name.
#[test]
fn an_external_turns_destination_survives_the_backend_being_replaced() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkEitherTransport,
            ..MockConfig::default()
        });
        external_backend(&core, &mock.base_url);
        core.runtime()
            .block_on(core.chat("hi".into(), "qwen3-8b@ext".into(), None))
            .expect("the turn completes");

        core.runtime().block_on(async {
            core.remove_backend("ext".to_string())
                .await
                .expect("remove");
        });
        external_backend(&core, "https://somewhere-else.example");

        let rows = completion_rows(&core);
        assert_eq!(rows.len(), 1);
        let detail = request_detail(&core, &rows[0].id);
        assert_eq!(
            detail.base_url.as_deref(),
            Some(mock.base_url.as_str()),
            "the Record still says where the prompt went"
        );
        assert_eq!(detail.transport.as_deref(), Some("clearnet"));
        assert_eq!(
            detail.attestation_hash, None,
            "and claims no verification that never happened"
        );
    });
}

/// **A turn goes to the backend its selection resolved to, whatever the id
/// names by the time its route is opened**: the address and the key are that
/// row's, whether the reader has since edited the backend or put another in
/// its place, and the new address is asked nothing.
#[test]
fn a_backend_replaced_while_a_turn_opens_its_route_is_never_sent_it() {
    run(|| {
        for replaced in [false, true] {
            let (resolved, core, _dir) = setup(MockConfig {
                chat: ChatBehavior::OkEitherTransport,
                ..MockConfig::default()
            });
            let other = core
                .runtime()
                .block_on(chat_harness::start(MockConfig::default()));
            let external = |url: &str, key: &str| eidola_app_core::NewBackend {
                id: "ext".into(),
                kind: eidola_app_core::BackendKind::OpenAi,
                display_name: String::new(),
                base_url: Some(url.into()),
                api_key: Some(key.into()),
                model_overrides: None,
            };
            core.runtime()
                .block_on(core.add_backend(external(&resolved.base_url, "sk-resolved")))
                .expect("add backend");
            let mut window = core.test_open_window(eidola_app_core::test_seams::Window::TurnRoute);
            core.runtime().block_on(async {
                let turn = core.chat("hi".into(), "qwen3-8b@ext".into(), None);
                let change = async {
                    let resume = window.recv().await.expect("the turn has read its backend");
                    if replaced {
                        core.remove_backend("ext".to_string())
                            .await
                            .expect("remove");
                        core.add_backend(external(&other.base_url, "sk-other"))
                            .await
                            .expect("re-add under the same id");
                    } else {
                        core.update_backend(
                            "ext".to_string(),
                            eidola_app_core::BackendUpdate {
                                base_url: Some(Some(other.base_url.clone())),
                                api_key: Some(Some("sk-other".into())),
                                ..Default::default()
                            },
                        )
                        .await
                        .expect("edit");
                    }
                    let _ = resume.send(());
                };
                let (answered, ()) = tokio::join!(turn, change);
                answered.expect("the turn completes");
            });

            assert_eq!(resolved.chat_hits(), 1, "replaced={replaced}");
            assert_eq!(other.chat_hits(), 0, "replaced={replaced}");
            let rows = completion_rows(&core);
            assert_eq!(rows.len(), 1);
            let detail = request_detail(&core, &rows[0].id);
            assert_eq!(detail.base_url.as_deref(), Some(resolved.base_url.as_str()));
            let headers = detail.request_headers.unwrap_or_default();
            assert!(
                headers.contains("sk-resolved") && !headers.contains("sk-other"),
                "replaced={replaced}: {headers}"
            );
        }
    });
}

/// The engine twin: an engine's address is a port this process picked, and the
/// next start picks another, so only a row written as the turn sends can say
/// where its prompt went.
#[test]
fn an_engine_turns_destination_is_recorded() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkEitherTransport,
            ..MockConfig::default()
        });
        chat_harness::local_engine(&core, "engine", mock.port());
        let (tx, mut events_rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        core.runtime()
            .block_on(async {
                let drain = async { while events_rx.recv().await.is_some() {} };
                let chat = core.chat_stream("hi".into(), "engine@local".into(), None, tx);
                let (res, ()) = tokio::join!(chat, drain);
                res
            })
            .expect("the turn completes");

        let rows = completion_rows(&core);
        let detail = request_detail(&core, &rows[0].id);
        assert_eq!(
            detail.base_url.as_deref(),
            Some(format!("http://127.0.0.1:{}", mock.port()).as_str()),
            "the engine's address at the time is in the Record"
        );
        assert_eq!(detail.transport.as_deref(), Some("clearnet"));
        assert_eq!(detail.attestation_hash, None);
    });
}

/// **A local answer records the weights that answered**: the model's accepted
/// SHA-256, on its `inference` action, in every build — the engine-less one
/// reads the same row the desktop's change gate does. And a model this
/// profile has not added is refused before anything is sent.
#[test]
fn a_local_turn_records_its_models_hash_and_an_unadded_one_is_refused() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig::default());
        let (_, sha256) = core
            .runtime()
            .block_on(core.test_add_local_model("engine"))
            .expect("add the model");
        core.test_register_loaded_local_model("engine", mock.port(), &sha256);
        let result = core
            .runtime()
            .block_on(core.chat("hi".into(), "engine@local".into(), None))
            .expect("the turn completes");
        let recorded: Vec<Option<String>> = core
            .runtime()
            .block_on(core.test_space_actions(result.space_id))
            .expect("actions")
            .into_iter()
            .filter(|a| a.action_type == eidola_app_core::ActionType::Inference)
            .map(|a| a.model_sha256)
            .collect();
        assert_eq!(recorded, [Some(sha256)]);

        // The hash recorded is the leased engine's, the weights it was loaded
        // from, not a second read of the row: an accept can move the row
        // between the gate and the lease.
        core.test_register_loaded_local_model("engine", mock.port(), chat_harness::ANY_WEIGHTS);
        let result = core
            .runtime()
            .block_on(core.chat("hi".into(), "engine@local".into(), None))
            .expect("the turn completes");
        let recorded: Vec<Option<String>> = core
            .runtime()
            .block_on(core.test_space_actions(result.space_id))
            .expect("actions")
            .into_iter()
            .filter(|a| a.action_type == eidola_app_core::ActionType::Inference)
            .map(|a| a.model_sha256)
            .collect();
        assert_eq!(recorded, [Some(chat_harness::ANY_WEIGHTS.to_string())]);

        core.test_register_loaded_local_model("unadded", mock.port(), chat_harness::ANY_WEIGHTS);
        let err = core
            .runtime()
            .block_on(core.chat("hi".into(), "unadded@local".into(), None))
            .expect_err("not added");
        assert!(
            matches!(err, AppError::LocalModelNotDownloaded { .. }),
            "got {err:?}"
        );
        assert_eq!(
            mock.chat_hits(),
            2,
            "nothing was sent for the unadded model"
        );
    });
}

/// **A local turn carries its engine's key.** The engine refuses a request
/// without it, so each turn sends the key of the engine it leased as a bearer
/// token, and an engine started again is reached with its new key. The
/// Record keeps both, as sent.
#[test]
fn a_local_turn_carries_the_key_of_the_engine_it_leased() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig::default());
        let (_, sha256) = core
            .runtime()
            .block_on(core.test_add_local_model("engine"))
            .expect("add the model");
        let mut keys = Vec::new();
        for _ in 0..2 {
            keys.push(core.test_register_loaded_local_model("engine", mock.port(), &sha256));
            core.runtime()
                .block_on(core.chat("hi".into(), "engine@local".into(), None))
                .expect("the turn completes");
        }
        assert_ne!(keys[0], keys[1], "each start has a key of its own");
        assert_eq!(
            mock.chat_auth_values(),
            keys.iter()
                .map(|key| Some(format!("Bearer {key}")))
                .collect::<Vec<_>>()
        );
        assert_eq!(mock.chat_spends(), [None, None], "and no spend");
        // The Record keeps each turn's key as it was sent.
        let kept: String = core
            .runtime()
            .block_on(core.list_requests(10, 0))
            .expect("requests")
            .into_iter()
            .map(|request| {
                let detail = core
                    .runtime()
                    .block_on(core.request_detail(request.id))
                    .expect("detail")
                    .expect("a recorded row");
                format!("{:?}", detail.request_headers)
            })
            .collect();
        assert!(
            keys.iter().all(|key| kept.contains(key.as_str())),
            "the Record keeps each engine key: {kept}"
        );
    });
}

/// **A request names its destination, and a connection only where one was
/// attested.** The row states the origin and route it went to; a
/// `connection` beside it is the handshake's own, so the harness's injected
/// client, which observes no handshake, leaves the Eidola turn naming none.
#[test]
fn a_request_names_its_destination_and_no_unattested_connection() {
    run(|| {
        let (_mock, core, _dir) = setup(MockConfig::default());
        with_account(&core);
        core.runtime()
            .block_on(core.chat("hi".into(), MODEL.into(), None))
            .expect("the turn completes");
        let rows = completion_rows(&core);
        let detail = request_detail(&core, &rows[0].id);
        assert_eq!(detail.transport.as_deref(), Some("clearnet"));
        assert!(
            detail
                .base_url
                .as_deref()
                .is_some_and(|origin| origin.starts_with("http://127.0.0.1:")),
            "{:?}",
            detail.base_url
        );
        assert_eq!(detail.attestation_hash, None);
    });
}

// ===========================================================================
// Redirects: a turn's prompt goes to the origin the reader configured, or
// nowhere.
// ===========================================================================

/// REGRESSION: **a turn does not follow a redirect.**
///
/// reqwest's default policy follows up to ten and replays a cloneable body on
/// `307`/`308`, so an external backend (or anything between) could answer
/// `/v1/chat/completions` with a `Location` pointing anywhere and be handed the
/// whole conversation at an origin the reader never configured — while the
/// Record went on naming the backend that was. The redirect is the answer
/// instead: the turn fails with the upstream's own status and nothing leaves
/// for the other origin.
///
/// An **ordinary** core: the harness's injected client would answer for the
/// one the turn builds, and the policy is what is being held.
#[test]
fn a_turn_does_not_follow_a_redirect() {
    run(|| {
        let (backend_url, reached) = chat_harness::redirecting_upstream();
        let dir = tempfile::tempdir().expect("tempdir");
        let core = AppCore::new(dir.path().to_path_buf(), dir.path().join("data")).expect("core");
        external_backend(&core, &backend_url);

        let err = core
            .runtime()
            .block_on(core.chat("a private prompt".into(), "m@ext".into(), None))
            .expect_err("a redirect is not an answer");
        assert!(
            matches!(err, AppError::Server { status: 307, .. }),
            "the upstream's own status, not a chased one: {err:?}"
        );
        let space = only_space(&core);

        let (tx, mut events_rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        let err = core
            .runtime()
            .block_on(async {
                let drain = async { while events_rx.recv().await.is_some() {} };
                let chat = core.chat_stream(
                    "another private prompt".into(),
                    "m@ext".into(),
                    Some(space.clone()),
                    tx,
                );
                let (res, ()) = tokio::join!(chat, drain);
                res
            })
            .expect_err("a redirect is not a stream");
        assert!(
            matches!(err, AppError::Server { status: 307, .. }),
            "{err:?}"
        );
        assert!(
            !reached.load(std::sync::atomic::Ordering::SeqCst),
            "and no prompt left for an origin the reader did not configure"
        );
    });
}

// ===========================================================================
// Prefix-cache keys
//
// A model whose catalog row declares `prompt_cache` is served by an engine that
// reuses a prompt prefix between requests sharing a `cache_key`. The client
// sends one key per lineage — one participant answering in one space — and
// rotates it before the engine's retention would have let the cache go. Every
// other model gets no key and the exact bytes it got before keys existed.
//
// No catalog row sells such a model today, so these tests are the only place
// the path runs: the harness publishes `supported_prompt_cache()` for MODEL.
// ===========================================================================

use chat_harness::{CACHE_IDLE_TTL_SECS, CACHE_MAX_AGE_SECS, supported_prompt_cache};

/// A core over a catalog that declares MODEL's engine caches prompt prefixes.
fn cache_setup(chat: ChatBehavior) -> (MockServer, AppCore, tempfile::TempDir) {
    let (mock, core, dir) = setup(MockConfig {
        chat,
        declared_prompt_cache: Some(supported_prompt_cache()),
        ..MockConfig::default()
    });
    with_account(&core);
    // The rotation clock moves only when a test moves it: a test that stands
    // a request one second inside a bound keeps it there on a loaded machine.
    core.test_hold_cache_clock();
    (mock, core, dir)
}

/// The key a captured body carried, checked to be one the gateway accepts.
fn sent_key(body: &serde_json::Value) -> String {
    let key = body
        .get("cache_key")
        .and_then(|k| k.as_str())
        .unwrap_or_else(|| panic!("the request carries a prefix-cache key: {body}"))
        .to_string();
    assert!(
        eidola_common::engine_protocol::is_cache_key_text(&key),
        "a key in the shared canonical shape: {key}"
    );
    key
}

/// Every key the mock saw, in order (`None` for a request without one).
fn keys(mock: &MockServer) -> Vec<Option<String>> {
    mock.chat_cache_keys()
}

/// A body is the shared construction with the given key, and the gateway's
/// strict request type accepts it.
fn assert_shared_keyed_body(body: &serde_json::Value, stream: bool, key: &str) {
    let tools = body
        .get("tools")
        .and_then(|t| t.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let include_usage = body
        .get("stream_options")
        .and_then(|o| o.get("include_usage"))
        .and_then(|v| v.as_bool())
        == Some(true);
    let mut shared = eidola_common::chat_completion_request_body(
        body["model"].as_str().unwrap(),
        body["messages"].as_array().unwrap(),
        u32::try_from(body["max_completion_tokens"].as_u64().unwrap()).unwrap(),
        tools,
        stream,
        include_usage,
        None,
    );
    shared["cache_key"] = key.into();
    assert_eq!(
        body, &shared,
        "the shared body, plus the key and nothing else"
    );
}

#[test]
fn a_model_whose_engine_caches_prefixes_is_sent_a_key_every_turn() {
    run(|| {
        let (mock, core, _dir) = cache_setup(ChatBehavior::OkBlocking);
        let first = core
            .runtime()
            .block_on(core.chat("How do tides work?".into(), MODEL.into(), None))
            .expect("the first turn");
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        // Only the requests matter here.
        let _ = core.runtime().block_on(core.chat_stream(
            "And why two per day?".into(),
            MODEL.into(),
            Some(first.space_id.clone()),
            tx,
        ));

        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 2);
        let key = sent_key(&bodies[0]);
        assert_shared_keyed_body(&bodies[0], true, &key);
        assert_shared_keyed_body(&bodies[1], true, &key);
    });
}

/// Requests to a model that declares no prefix cache — no leaf, a leaf saying
/// no, or a leaf this client cannot bound — carry the model, the items and the
/// ceiling and nothing more, padded to their size bucket.
#[test]
fn a_model_without_a_declared_prefix_cache_is_sent_the_body_it_always_was() {
    let leaves = [
        None,
        Some(serde_json::json!({ "supported": false })),
        Some(serde_json::json!({ "supported": true, "idle_ttl_secs": 900 })),
        Some(serde_json::json!({ "supported": true, "idle_ttl_secs": 0, "max_age_secs": 7200 })),
    ];
    for leaf in leaves {
        run(move || {
            let (mock, core, _dir) = setup(MockConfig {
                chat: ChatBehavior::OkStreaming,
                declared_prompt_cache: leaf.clone(),
                ..MockConfig::default()
            });
            with_account(&core);
            let first = turn(&core, "How do tides work?", None, None);
            turn(&core, "And why?", Some(first.space_id.clone()), None);
            core.runtime()
                .block_on(core.chat(
                    "And neaps?".into(),
                    MODEL.into(),
                    Some(first.space_id.clone()),
                ))
                .expect("a third turn");

            let raw = mock.chat_raw_bodies();
            assert_eq!(raw.len(), 3, "{leaf:?}");
            for sent in mock.chat_sent_bodies() {
                assert_padded_to_its_bucket(&sent);
            }
            for sent in &raw {
                let parsed: serde_json::Value = serde_json::from_slice(sent).unwrap();
                assert!(parsed.get("cache_key").is_none(), "{leaf:?}: {parsed}");
                let input: Vec<Item> = serde_json::from_value(parsed["input"].clone()).unwrap();
                let expected = serde_json::json!({
                    "model": parsed["model"],
                    "input": input,
                    "max_output_tokens": parsed["max_output_tokens"],
                });
                let mut unpadded: serde_json::Value =
                    serde_json::from_slice(stream_shape::unpadded(sent)).unwrap();
                unpadded.as_object_mut().unwrap().remove("credentials");
                assert_eq!(
                    unpadded, expected,
                    "{leaf:?}: the keyless body, and no more"
                );
            }
        });
    }
}

use eidola_common::stream_shape;

/// `sent` is a request body padded to its bucket: trailing spaces after the
/// JSON, to exactly the size the gateway's limit allows it.
fn assert_padded_to_its_bucket(sent: &[u8]) {
    let body = stream_shape::unpadded(sent);
    assert!(body.ends_with(b"}"), "the padding trails the JSON value");
    assert_eq!(
        sent.len(),
        stream_shape::request_bucket(
            body.len(),
            eidola_common::engine_protocol::GATEWAY_MAX_REQUEST_BODY_BYTES,
        ),
        "a {}-byte body travels as its bucket",
        body.len()
    );
}

/// **A chat request's size on the wire names its bucket, not the
/// conversation** (privacy guarantees §3.8). Every request to the gateway,
/// keyed or not, is the body padded with trailing spaces to its size bucket, so two conversations of different lengths in one
/// bucket are sent the same number of bytes. The body the Record keeps is the
/// unpadded one.
#[test]
fn a_chat_request_travels_padded_to_its_bucket_and_the_record_keeps_it_unpadded() {
    for leaf in [None, Some(chat_harness::supported_prompt_cache())] {
        run(move || {
            let (mock, core, _dir) = setup(MockConfig {
                chat: ChatBehavior::OkStreaming,
                declared_prompt_cache: leaf.clone(),
                ..MockConfig::default()
            });
            with_account(&core);
            // Two conversations, one a little longer than the other.
            turn(&core, "Hi.", None, None);
            turn(&core, "Hi, how are you today?", None, None);

            let raw = mock.chat_sent_bodies();
            assert_eq!(raw.len(), 2, "{leaf:?}");
            for sent in &raw {
                assert_padded_to_its_bucket(sent);
            }
            assert_eq!(
                raw[0].len(),
                raw[1].len(),
                "{leaf:?}: both fit one bucket, and travel as one size"
            );
            assert_ne!(
                stream_shape::unpadded(&raw[0]).len(),
                stream_shape::unpadded(&raw[1]).len()
            );

            for row in completion_rows(&core) {
                let recorded = request_detail(&core, &row.id)
                    .request_body
                    .expect("a recorded body");
                assert!(
                    !recorded.ends_with(b" "),
                    "{leaf:?}: the Record keeps the body unpadded"
                );
                assert!(recorded.len() < raw[0].len(), "{leaf:?}");
            }
        });
    }
}

#[test]
fn turns_and_tool_rounds_in_one_lineage_share_one_key() {
    run(|| {
        let (mock, core, _dir) = cache_setup(ChatBehavior::ToolRoundsBlocking(2));
        core.register_tool(std::sync::Arc::new(EchoTool))
            .expect("echo is not reserved");
        let first = core
            .runtime()
            .block_on(core.chat("use the tool".into(), MODEL.into(), None))
            .expect("a three-round turn");
        core.runtime()
            .block_on(core.chat(
                "and again".into(),
                MODEL.into(),
                Some(first.space_id.clone()),
            ))
            .expect("a second turn");

        let sent = keys(&mock);
        assert_eq!(sent.len(), 4, "three rounds, then a one-round turn");
        let key = sent[0].clone().expect("a key");
        assert!(
            sent.iter().all(|k| k.as_deref() == Some(key.as_str())),
            "every round of every turn in the lineage carries one key: {sent:?}"
        );
    });
}

/// A branch is a reply to a post that is not the tail, and a regeneration is a
/// new generation of an answer. Both read the trunk this lineage already sent,
/// so both inherit its key.
#[test]
fn a_branch_and_a_regeneration_inherit_the_lineage_key() {
    run(|| {
        let (mock, core, _dir) = cache_setup(ChatBehavior::OkStreaming);
        let first = turn(&core, "How do tides work?", None, None);
        let space = first.space_id.clone();
        let second = turn(&core, "And why two per day?", Some(space.clone()), None);
        // Branch off the first answer, beside the second exchange.
        let tree = core
            .runtime()
            .block_on(core.get_space_tree(space.clone()))
            .expect("tree");
        let first_answer = tree[1].action_id.clone();
        turn(
            &core,
            "What about neap tides?",
            Some(space.clone()),
            Some(first_answer),
        );
        // Regenerate the second answer.
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        core.runtime()
            .block_on(core.regenerate_stream(
                second.response_action_id.clone().expect("an answer"),
                MODEL.into(),
                tx,
            ))
            .expect("regenerate");

        let sent = keys(&mock);
        assert_eq!(sent.len(), 4);
        let key = sent[0].clone().expect("a key");
        assert!(
            sent.iter().all(|k| k.as_deref() == Some(key.as_str())),
            "the branch and the regeneration carry the lineage's key: {sent:?}"
        );
    });
}

/// A continuation is the lineage's next request in the most literal sense — its
/// prompt is the previous request's prompt plus that request's own output — so
/// it carries the lineage's key, which is what lets the engine serve all of it
/// from the prefix its generation left. Otherwise its body is the shared
/// construction a continuation is everywhere.
#[test]
fn a_continuation_carries_the_lineage_key() {
    run(|| {
        let (mock, core, _dir) = cache_setup(ChatBehavior::ContinueAfterLength {
            cut: Cut::Reasoning,
            again: false,
        });
        let cut = turn(&core, "How do tides work?", None, None);
        assert!(cut.truncated);
        let (res, _, _) = continue_streaming(&core, &cut.response_action_id.unwrap());
        res.expect("the continuation");

        let sent = keys(&mock);
        assert_eq!(sent.len(), 2);
        let key = sent[0].clone().expect("a key");
        assert_eq!(sent[1].as_deref(), Some(key.as_str()), "the lineage's key");
        let bodies: Vec<serde_json::Value> = mock
            .chat_bodies()
            .into_iter()
            .map(|mut b| {
                b.as_object_mut().unwrap().remove("cache_key");
                b
            })
            .collect();
        assert_continues(&bodies[0], &bodies[1], "reasoning_content");
    });
}

/// Never one key across conversations, and never one across the participants
/// of one conversation.
#[test]
fn other_spaces_and_other_participants_get_keys_of_their_own() {
    run(|| {
        let (mock, core, _dir) = cache_setup(ChatBehavior::OkStreaming);
        let first = turn(&core, "How do tides work?", None, None);
        let space = first.space_id.clone();
        turn(&core, "A different conversation.", None, None);

        let ada = core
            .runtime()
            .block_on(core.add_space_participant(
                space.clone(),
                eidola_app_core::NewParticipant {
                    label: "Ada".into(),
                    model_ref: Some(MODEL.into()),
                    system_prompt: None,
                    notify_policy: "explicit".into(),
                    reasoning_effort: None,
                },
            ))
            .expect("add agent");
        let asked = core
            .runtime()
            .block_on(core.post_reply("Ada, your view?".into(), Some(space.clone()), None))
            .expect("post");
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        core.runtime()
            .block_on(core.respond_stream_as(space.clone(), ada.id, asked.action_id, tx))
            .expect("Ada answers");
        // And the first participant again, in the first space.
        turn(&core, "Back to you.", Some(space.clone()), None);

        let sent: Vec<String> = keys(&mock)
            .into_iter()
            .map(|k| k.expect("every request is keyed"))
            .collect();
        assert_eq!(sent.len(), 4);
        assert_ne!(sent[0], sent[1], "another space, another key");
        assert_ne!(sent[0], sent[2], "another participant, another key");
        assert_ne!(sent[1], sent[2]);
        assert_eq!(sent[0], sent[3], "and the first lineage keeps its own");
    });
}

/// A shared agent takes part in many conversations, and is a separate lineage
/// in each: its key in one space never travels to another.
#[test]
fn a_shared_agent_has_a_key_per_space() {
    run(|| {
        let (mock, core, _dir) = cache_setup(ChatBehavior::OkStreaming);
        let first = turn(&core, "How do tides work?", None, None);
        let home = first.space_id.clone();
        let agent = core
            .runtime()
            .block_on(core.list_space_participants(home.clone()))
            .expect("participants")
            .into_iter()
            .find(|p| p.kind == eidola_app_core::ParticipantKind::Agent)
            .expect("the answering agent")
            .id;
        core.runtime()
            .block_on(core.promote_participant(agent.clone(), None, None))
            .expect("share the agent");

        let elsewhere = core
            .runtime()
            .block_on(core.post_reply("Another conversation.".into(), None, None))
            .expect("a new space");
        core.runtime()
            .block_on(core.add_global_participant(elsewhere.space_id.clone(), agent.clone(), None))
            .expect("the shared agent joins");
        let ask = |space: &str, action: String| {
            let (tx, _rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
            core.runtime()
                .block_on(core.respond_stream_as(space.to_string(), agent.clone(), action, tx))
                .expect("the shared agent answers")
        };
        ask(&elsewhere.space_id, elsewhere.action_id.clone());
        let back = core
            .runtime()
            .block_on(core.post_reply("Back home.".into(), Some(home.clone()), None))
            .expect("post");
        ask(&home, back.action_id);

        let sent: Vec<String> = keys(&mock).into_iter().map(Option::unwrap).collect();
        assert_eq!(sent.len(), 3);
        assert_ne!(
            sent[0], sent[1],
            "the same agent, another space: another key"
        );
        assert_eq!(sent[0], sent[2], "and its home lineage keeps its own");
    });
}

#[test]
fn an_idle_lineage_gets_a_fresh_key() {
    run(|| {
        let (mock, core, _dir) = cache_setup(ChatBehavior::OkStreaming);
        let first = turn(&core, "How do tides work?", None, None);
        let space = first.space_id.clone();

        // Just inside the idle TTL: kept.
        core.test_advance_cache_clock(CACHE_IDLE_TTL_SECS * 1000 - 1000);
        turn(&core, "Still there?", Some(space.clone()), None);
        // The use above restarted the idle clock; a full TTL of silence now.
        core.test_advance_cache_clock(CACHE_IDLE_TTL_SECS * 1000);
        turn(&core, "After a long pause.", Some(space.clone()), None);
        turn(&core, "Right after.", Some(space.clone()), None);

        let sent: Vec<String> = keys(&mock).into_iter().map(Option::unwrap).collect();
        assert_eq!(sent[0], sent[1], "used inside the idle TTL: kept");
        assert_ne!(sent[1], sent[2], "idle for the whole TTL: rotated");
        assert_eq!(sent[2], sent[3], "and the fresh key is the lineage's now");
    });
}

#[test]
fn a_key_is_retired_at_its_maximum_age_however_busy() {
    run(|| {
        let (mock, core, _dir) = cache_setup(ChatBehavior::OkStreaming);
        let first = turn(&core, "How do tides work?", None, None);
        let space = first.space_id.clone();

        // Never idle for long, but the key grows old: a turn every
        // (idle TTL − 1 s) until the maximum age has passed.
        let step = CACHE_IDLE_TTL_SECS * 1000 - 1000;
        let steps = (CACHE_MAX_AGE_SECS * 1000) / step + 1;
        for i in 0..steps {
            core.test_advance_cache_clock(step);
            turn(&core, &format!("Turn {i}."), Some(space.clone()), None);
        }

        let sent: Vec<String> = keys(&mock).into_iter().map(Option::unwrap).collect();
        let changes = sent.windows(2).filter(|w| w[0] != w[1]).count();
        assert_eq!(
            changes, 1,
            "rotated exactly once, at the maximum age: {sent:?}"
        );
        let rotated_at = sent.iter().position(|k| *k != sent[0]).unwrap();
        // Request `n` was sent `n * step` after the key's birth.
        assert!(
            (rotated_at as i64) * step >= CACHE_MAX_AGE_SECS * 1000,
            "not before the maximum age"
        );
        assert!(
            (rotated_at as i64 - 1) * step < CACHE_MAX_AGE_SECS * 1000,
            "and at the first request past it"
        );
    });
}

/// The client cannot measure a key's age on a clock that went backwards, so it
/// does not try.
#[test]
fn a_clock_set_back_retires_the_key() {
    run(|| {
        let (mock, core, _dir) = cache_setup(ChatBehavior::OkStreaming);
        let first = turn(&core, "How do tides work?", None, None);
        core.test_advance_cache_clock(-60_000);
        turn(
            &core,
            "A minute earlier?",
            Some(first.space_id.clone()),
            None,
        );

        let sent: Vec<String> = keys(&mock).into_iter().map(Option::unwrap).collect();
        assert_ne!(sent[0], sent[1]);
    });
}

/// The key is durable: a restart does not cost the lineage its cache.
#[test]
fn a_lineage_keeps_its_key_across_a_restart() {
    run(|| {
        // The upstream runs on a runtime of its own so it outlives the core.
        let config = MockConfig {
            chat: ChatBehavior::OkStreaming,
            declared_prompt_cache: Some(supported_prompt_cache()),
            ..MockConfig::default()
        };
        let mock_rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("mock runtime");
        let mock = mock_rt.block_on(chat_harness::start(config.clone()));
        let (_unused, core, dir) = setup(config);
        core.runtime()
            .block_on(core.set_base_url("eidola", mock.base_url.clone()))
            .expect("point at the lasting upstream");
        with_account(&core);
        let first = turn(&core, "How do tides work?", None, None);
        drop(core);
        let core = chat_harness::reopen_core(&dir, &mock.base_url);
        turn(
            &core,
            "After a restart.",
            Some(first.space_id.clone()),
            None,
        );

        let sent: Vec<String> = keys(&mock).into_iter().map(Option::unwrap).collect();
        assert_eq!(sent[0], sent[1]);
    });
}

/// The Record shows what left the machine, the key included.
#[test]
fn the_record_keeps_the_key() {
    run(|| {
        let (mock, core, _dir) = cache_setup(ChatBehavior::OkStreaming);
        let first = turn(&core, "How do tides work?", None, None);
        turn(&core, "And why?", Some(first.space_id.clone()), None);
        let sent: Vec<String> = keys(&mock).into_iter().map(Option::unwrap).collect();

        let rows = core
            .runtime()
            .block_on(core.list_requests(100, 0))
            .expect("requests");
        let completions: Vec<_> = rows
            .iter()
            .filter(|r| r.path == chat_harness::items::PATH)
            .collect();
        assert_eq!(completions.len(), 2);
        for row in completions {
            let detail = core
                .runtime()
                .block_on(core.request_detail(row.id.clone()))
                .expect("detail")
                .expect("row");
            let body: serde_json::Value =
                serde_json::from_slice(&detail.request_body.expect("a body")).unwrap();
            let kept = body["cache_key"].as_str().expect("the key, as sent");
            assert!(sent.iter().any(|key| key == kept), "{body}");
        }
    });
}

/// Claiming a key writes a row no surface reads, so it announces nothing: a
/// keyed turn emits exactly what an unkeyed one does.
#[test]
fn a_keyed_turn_emits_exactly_what_an_unkeyed_one_does() {
    fn emissions(prompt_cache: Option<serde_json::Value>) -> Vec<String> {
        let (_mock, core, _dir) = setup(MockConfig {
            declared_prompt_cache: prompt_cache,
            ..MockConfig::default()
        });
        with_account(&core);
        let mut rx = core.subscribe_changes();
        core.runtime()
            .block_on(core.chat("How do tides work?".into(), MODEL.into(), None))
            .expect("chat");
        drain(&mut rx)
            .into_iter()
            .map(|c| match c {
                Change::Space(_) => "Space".to_string(),
                other => format!("{other:?}"),
            })
            .collect()
    }
    run(|| {
        assert_eq!(emissions(Some(supported_prompt_cache())), emissions(None));
    });
}

// ---------------------------------------------------------------------------
// Prefix stability: what the key is worth
//
// A key buys reuse only of a true prefix. Consecutive requests in a lineage
// share every message up to the post the earlier one answered; the one
// message after it, the trailing metadata block (roster, thread map), is
// rebuilt per turn by design and is the only thing the next request does not
// repeat. These pin that, byte for byte, over the serialized `messages`.
// ---------------------------------------------------------------------------

/// `messages` serialized as the request body serializes it, without the
/// closing bracket — so "a prefix of the next request's array" is a plain
/// byte-prefix test.
fn open_messages(messages: &[serde_json::Value]) -> String {
    let mut s = serde_json::to_string(messages).unwrap();
    assert_eq!(s.pop(), Some(']'));
    s
}

fn messages_of(body: &serde_json::Value) -> Vec<serde_json::Value> {
    body["messages"].as_array().unwrap().clone()
}

#[test]
fn consecutive_turns_in_a_linear_lineage_are_byte_prefix_extensions() {
    run(|| {
        let (mock, core, _dir) = cache_setup(ChatBehavior::OkStreaming);
        let first = turn(&core, "How do tides work?", None, None);
        let space = first.space_id.clone();
        turn(&core, "And why two per day?", Some(space.clone()), None);
        turn(&core, "And neap tides?", Some(space.clone()), None);

        let bodies = mock.chat_bodies();
        for pair in bodies.windows(2) {
            let earlier = messages_of(&pair[0]);
            let later = serde_json::to_string(&messages_of(&pair[1])).unwrap();
            assert!(
                later.starts_with(&open_messages(&earlier)),
                "the whole earlier request is the head of the later one:\n{}\n{later}",
                open_messages(&earlier)
            );
        }
    });
}

/// A multi-party space carries a trailing roster, and a branched one a thread
/// map: one volatile message after the post being answered. Everything before
/// it is the next request's head.
#[test]
fn a_trailing_block_is_the_only_part_of_a_request_the_next_one_drops() {
    run(|| {
        let (mock, core, _dir) = cache_setup(ChatBehavior::OkStreaming);
        let first = turn(&core, "How do tides work?", None, None);
        let space = first.space_id.clone();
        core.runtime()
            .block_on(core.add_space_participant(
                space.clone(),
                eidola_app_core::NewParticipant {
                    label: "Ada".into(),
                    model_ref: Some(MODEL.into()),
                    system_prompt: None,
                    notify_policy: "explicit".into(),
                    reasoning_effort: None,
                },
            ))
            .expect("add agent");
        // Two turns with a roster, then a branch, then two turns on the branch
        // with a roster and a map.
        let second = turn(&core, "And why two per day?", Some(space.clone()), None);
        turn(&core, "And neap tides?", Some(space.clone()), None);
        let branch = turn(
            &core,
            "Back up: spring tides?",
            Some(space.clone()),
            second.response_action_id.clone(),
        );
        turn(
            &core,
            "Go on.",
            Some(space.clone()),
            branch.response_action_id.clone(),
        );
        turn(&core, "And then?", Some(space.clone()), None);

        let bodies = mock.chat_bodies();
        // Pairs on one spine whose head did not flip in between: the roster
        // pair (requests 1 → 2) and the branch pair (requests 4 → 5).
        for (a, b) in [(1usize, 2usize), (4, 5)] {
            let earlier = messages_of(&bodies[a]);
            let later = messages_of(&bodies[b]);
            let last = earlier.last().unwrap()["content"].as_str().unwrap();
            assert!(
                last.contains("Respond to #"),
                "request {a} ends with the trailing block: {last}"
            );
            let kept = &earlier[..earlier.len() - 1];
            let later_text = serde_json::to_string(&later).unwrap();
            assert!(
                later_text.starts_with(&open_messages(kept)),
                "request {a} up to its trailing block is the head of request {b}"
            );
        }
    });
}

// ---------------------------------------------------------------------------
// A key's end: forgotten when its lineage can no longer send, overwritten on
// disk whenever it is replaced or forgotten, and never carried from one trust
// domain to another.
// ---------------------------------------------------------------------------

/// The lineages holding a key, as `(space, participant)`.
fn lineages(core: &AppCore) -> Vec<(String, String)> {
    core.runtime()
        .block_on(core.test_prefix_cache_lineages())
        .expect("lineages")
        .into_iter()
        .map(|(s, p, ..)| (s, p))
        .collect()
}

/// A lineage's `(generation, created_at, last_used_at)`.
fn lineage_times(core: &AppCore, space: &str) -> (i64, i64, i64) {
    let rows = core
        .runtime()
        .block_on(core.test_prefix_cache_lineages())
        .expect("lineages");
    let row = rows
        .iter()
        .find(|(s, ..)| s == space)
        .unwrap_or_else(|| panic!("a key for {space}: {rows:?}"));
    (row.2, row.3, row.4)
}

/// Whether any file of the profile's database still holds `key`'s bytes —
/// the database itself and its write-ahead log alike.
fn key_on_disk(dir: &tempfile::TempDir, key: &str) -> bool {
    use base64::Engine as _;
    let bytes = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(key)
        .expect("a key decodes");
    std::fs::read_dir(dir.path().join("data"))
        .expect("data dir")
        .map(|entry| entry.expect("entry").path())
        .filter(|path| path.is_file())
        .any(|path| {
            let contents = std::fs::read(&path).unwrap_or_default();
            contents.windows(bytes.len()).any(|w| w == bytes.as_slice())
        })
}

fn agent_of(core: &AppCore, space: &str) -> String {
    core.runtime()
        .block_on(core.list_space_participants(space.to_string()))
        .expect("participants")
        .into_iter()
        .find(|p| p.kind == eidola_app_core::ParticipantKind::Agent)
        .expect("an agent")
        .id
}

#[test]
fn archiving_a_conversation_forgets_its_keys_and_leaves_no_copy_on_disk() {
    run(|| {
        let (mock, core, dir) = cache_setup(ChatBehavior::OkStreaming);
        let first = turn(&core, "How do tides work?", None, None);
        let other = turn(&core, "Another conversation.", None, None);
        let key = sent_key(&mock.chat_bodies()[0]);
        assert!(
            key_on_disk(&dir, &key),
            "a live key is stored (the scan's baseline)"
        );
        assert_eq!(lineages(&core).len(), 2);

        core.runtime()
            .block_on(core.archive_space(first.space_id.clone()))
            .expect("archive");

        let left = lineages(&core);
        assert_eq!(left.len(), 1, "{left:?}");
        assert_eq!(
            left[0].0, other.space_id,
            "only the open conversation keeps its key"
        );
        assert!(
            !key_on_disk(&dir, &key),
            "and the forgotten key is nowhere on disk"
        );
    });
}

#[test]
fn a_participant_that_leaves_forgets_its_key_and_the_others_keep_theirs() {
    run(|| {
        let (_mock, core, _dir) = cache_setup(ChatBehavior::OkStreaming);
        let first = turn(&core, "How do tides work?", None, None);
        let space = first.space_id.clone();
        let ada = core
            .runtime()
            .block_on(core.add_space_participant(
                space.clone(),
                eidola_app_core::NewParticipant {
                    label: "Ada".into(),
                    model_ref: Some(MODEL.into()),
                    system_prompt: None,
                    notify_policy: "explicit".into(),
                    reasoning_effort: None,
                },
            ))
            .expect("add agent");
        let asked = core
            .runtime()
            .block_on(core.post_reply("Ada?".into(), Some(space.clone()), None))
            .expect("post");
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        core.runtime()
            .block_on(core.respond_stream_as(space.clone(), ada.id.clone(), asked.action_id, tx))
            .expect("Ada answers");
        assert_eq!(lineages(&core).len(), 2);

        core.runtime()
            .block_on(core.remove_space_participant(space.clone(), ada.id.clone()))
            .expect("Ada leaves");
        let left = lineages(&core);
        assert_eq!(left.len(), 1, "{left:?}");
        assert_ne!(left[0].1, ada.id);
    });
}

#[test]
fn a_shared_agent_that_leaves_one_space_or_retires_forgets_those_keys() {
    run(|| {
        let (_mock, core, _dir) = cache_setup(ChatBehavior::OkStreaming);
        let first = turn(&core, "How do tides work?", None, None);
        let home = first.space_id.clone();
        let agent = agent_of(&core, &home);
        core.runtime()
            .block_on(core.promote_participant(agent.clone(), None, None))
            .expect("share the agent");
        let answer_in = |prompt: &str| {
            let post = core
                .runtime()
                .block_on(core.post_reply(prompt.into(), None, None))
                .expect("a new space");
            core.runtime()
                .block_on(core.add_global_participant(post.space_id.clone(), agent.clone(), None))
                .expect("join");
            let (tx, _rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
            core.runtime()
                .block_on(core.respond_stream_as(
                    post.space_id.clone(),
                    agent.clone(),
                    post.action_id,
                    tx,
                ))
                .expect("answer");
            post.space_id
        };
        let elsewhere = answer_in("Elsewhere.");
        let third = answer_in("A third place.");
        let ours = |core: &AppCore| {
            lineages(core)
                .into_iter()
                .filter(|(_, p)| *p == agent)
                .map(|(s, _)| s)
                .collect::<Vec<_>>()
        };
        assert_eq!(ours(&core).len(), 3);

        core.runtime()
            .block_on(core.remove_space_participant(elsewhere.clone(), agent.clone()))
            .expect("leave one space");
        let kept = ours(&core);
        assert_eq!(kept.len(), 2, "{kept:?}");
        assert!(!kept.contains(&elsewhere));
        assert!(kept.contains(&third));

        core.runtime()
            .block_on(core.retire_participant(agent.clone()))
            .expect("retire");
        assert!(
            ours(&core).is_empty(),
            "a retired agent sends nothing, anywhere"
        );
    });
}

#[test]
fn a_rotated_key_leaves_no_copy_on_disk() {
    run(|| {
        let (mock, core, dir) = cache_setup(ChatBehavior::OkStreaming);
        let first = turn(&core, "How do tides work?", None, None);
        core.test_advance_cache_clock(CACHE_IDLE_TTL_SECS * 1000);
        turn(&core, "After a pause.", Some(first.space_id.clone()), None);
        let sent: Vec<String> = keys(&mock).into_iter().map(Option::unwrap).collect();
        assert_ne!(sent[0], sent[1]);
        assert!(key_on_disk(&dir, &sent[1]), "the live key is stored");
        assert!(
            !key_on_disk(&dir, &sent[0]),
            "the one it replaced is nowhere on disk"
        );
    });
}

/// Pointing the client at another endpoint and back — the `client-local` /
/// `client-reset` round trip — never carries a key across: each trust domain
/// gets keys of its own, and the pinned endpoint never sees the local one.
#[test]
fn a_key_never_crosses_from_one_trust_domain_to_another() {
    run(|| {
        let (pinned, core, _dir) = cache_setup(ChatBehavior::OkStreaming);
        let local = core.runtime().block_on(chat_harness::start(MockConfig {
            chat: ChatBehavior::OkStreaming,
            declared_prompt_cache: Some(supported_prompt_cache()),
            ..MockConfig::default()
        }));
        let first = turn(&core, "How do tides work?", None, None);
        let space = first.space_id.clone();

        core.runtime()
            .block_on(core.set_base_url("eidola", local.base_url.clone()))
            .expect("point at the local stack");
        assert!(
            lineages(&core).is_empty(),
            "the old domain's keys are forgotten at once"
        );
        turn(&core, "Against the local stack.", Some(space.clone()), None);

        core.runtime()
            .block_on(core.set_base_url("eidola", pinned.base_url.clone()))
            .expect("point back");
        assert!(lineages(&core).is_empty());
        turn(&core, "Back again.", Some(space.clone()), None);

        let at_pinned: Vec<String> = keys(&pinned).into_iter().map(Option::unwrap).collect();
        let at_local: Vec<String> = keys(&local).into_iter().map(Option::unwrap).collect();
        assert_eq!((at_pinned.len(), at_local.len()), (2, 1));
        assert!(
            !at_pinned.contains(&at_local[0]),
            "the local key never reaches the pinned endpoint"
        );
        assert_ne!(
            at_pinned[0], at_pinned[1],
            "and the pinned lineage starts over on return"
        );

        // Re-asserting the same configuration is not a change.
        core.runtime()
            .block_on(core.set_base_url("eidola", pinned.base_url.clone()))
            .expect("same URL");
        assert_eq!(
            lineages(&core).len(),
            1,
            "a write that changed nothing keeps the key"
        );
    });
}

// ---------------------------------------------------------------------------
// When a request counts as a key's use: only once it may have left.
// ---------------------------------------------------------------------------

#[test]
fn a_delivered_request_records_its_attempt_as_the_keys_last_use() {
    run(|| {
        let (_mock, core, _dir) = cache_setup(ChatBehavior::OkStreaming);
        let first = turn(&core, "How do tides work?", None, None);
        let (generation, born, used) = lineage_times(&core, &first.space_id);
        assert_eq!(born, used, "a fresh key is born used at its attempt");
        core.test_advance_cache_clock(100_000);
        turn(&core, "Later.", Some(first.space_id.clone()), None);
        let (g, b, u) = lineage_times(&core, &first.space_id);
        assert_eq!((g, b), (generation, born), "the same key");
        assert!(
            u >= used + 100_000,
            "its use moved to the second attempt: {used} → {u}"
        );
    });
}

/// A request refused at connect never left: it must not renew the lineage's
/// idle clock, or a later reuse could link requests further apart than the
/// idle TTL the catalog promised.
#[test]
fn a_request_that_never_left_does_not_count_as_a_use() {
    run(|| {
        let close = chat_harness::CloseSwitch::default();
        let (_mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkStreaming,
            declared_prompt_cache: Some(supported_prompt_cache()),
            close_switch: close.clone(),
            ..MockConfig::default()
        });
        with_account(&core);
        let first = turn(&core, "How do tides work?", None, None);
        let before = lineage_times(&core, &first.space_id);
        core.test_advance_cache_clock(100_000);
        // The next catalog fetch is answered, then the listener goes away.
        close.arm();
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        let err = core
            .runtime()
            .block_on(core.chat_stream_reply(
                "Refused.".into(),
                MODEL.into(),
                Some(first.space_id.clone()),
                None,
                tx,
            ))
            .expect_err("the completion's connection is refused");
        assert!(matches!(err, AppError::Network { .. }), "{err:?}");
        assert_eq!(
            lineage_times(&core, &first.space_id),
            before,
            "nothing left, so nothing was used"
        );
    });
}

/// A dialer over TCP that, once armed, lets `allow` more dials through and
/// fails every one after it as Tor would, or (`socks`) as the SOCKS pool's
/// dialer would.
struct DialSwitch {
    armed: std::sync::atomic::AtomicBool,
    allow: std::sync::atomic::AtomicI64,
    socks: bool,
}

impl eidola_app_core::transport::Dialer for DialSwitch {
    fn dial<'a>(
        &'a self,
        host: &'a str,
        port: u16,
    ) -> eidola_app_core::transport::BoxFuture<
        'a,
        std::io::Result<eidola_app_core::transport::PipeStream>,
    > {
        Box::pin(async move {
            if self.armed.load(std::sync::atomic::Ordering::SeqCst)
                && self.allow.fetch_sub(1, std::sync::atomic::Ordering::SeqCst) <= 0
            {
                return Err(if self.socks {
                    eidola_app_core::socks::test_socks_dial_error(
                        eidola_app_core::SocksFailure::Refused {
                            proxy: "127.0.0.1:1080".into(),
                            code: 5,
                        },
                    )
                } else {
                    eidola_app_core::tor::test_tor_dial_error(eidola_app_core::TorFailure::Refused)
                });
            }
            eidola_app_core::transport::TcpDialer.dial(host, port).await
        })
    }
}

/// **A request that never left costs nothing.** A paid turn whose catalog
/// fetch went through and whose completion's dial then failed was never
/// written to any connection: its hold is released — the credential is
/// `active` again with its whole balance — and nothing is asked of the
/// gateway, not even the recovery that would record the spend as one that
/// never arrived and charge its fee. Over the pipe client the harness runs
/// on, which dials for every request, with a dial failing as Tor's does and
/// as the SOCKS pool's does.
#[test]
fn a_request_that_never_left_releases_its_hold() {
    for socks in [false, true] {
        run(move || never_left_releases_its_hold(socks));
    }
}

fn never_left_releases_its_hold(socks: bool) {
    {
        let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
        let dir = tempfile::tempdir().expect("tempdir");
        let switch = std::sync::Arc::new(DialSwitch {
            armed: false.into(),
            allow: std::sync::atomic::AtomicI64::new(0),
            socks,
        });
        let core = AppCore::with_test_http_client(
            dir.path().to_path_buf(),
            dir.path().join("data"),
            eidola_app_core::transport::Client::test_plain_over(switch.clone()),
        )
        .expect("core");
        let mock = core
            .runtime()
            .block_on(chat_harness::start(MockConfig::default()));
        core.runtime()
            .block_on(core.set_base_url("eidola", mock.base_url.clone()))
            .expect("base url");
        with_account(&core);
        core.runtime()
            .block_on(core.account_allocate("eidola", 1_000_000))
            .expect("funded");
        let before = core
            .runtime()
            .block_on(core.wallet_credentials("eidola"))
            .expect("wallet");
        let refunds = mock.refund_hits();

        // The catalog fetch dials once and goes through; the completion's dial
        // is refused.
        switch.allow.store(1, std::sync::atomic::Ordering::SeqCst);
        switch
            .armed
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let err = {
            let (tx, _rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
            core.runtime()
                .block_on(core.chat_stream("How do tides work?".into(), MODEL.into(), None, tx))
                .expect_err("the completion never left")
        };
        if socks {
            assert!(
                matches!(
                    err,
                    AppError::Socks {
                        failure: eidola_app_core::SocksFailure::Refused { code: 5, .. }
                    }
                ),
                "{err:?}"
            );
        } else {
            assert!(
                matches!(
                    err,
                    AppError::Tor {
                        failure: eidola_app_core::TorFailure::Refused
                    }
                ),
                "{err:?}"
            );
        }
        assert_eq!(mock.models_hits(), 1, "the catalog fetch went through");
        assert_eq!(mock.chat_hits(), 0, "the completion did not");
        assert_eq!(
            mock.refund_hits(),
            refunds,
            "nothing was asked to recover it"
        );
        assert!(
            core.runtime()
                .block_on(core.wallet_spending_credentials("eidola"))
                .expect("wallet")
                .is_empty(),
            "no hold is left in flight"
        );
        let after = core
            .runtime()
            .block_on(core.wallet_credentials("eidola"))
            .expect("wallet");
        let total =
            |c: &[eidola_app_core::CredentialInfo]| c.iter().map(|c| c.credits).sum::<i64>();
        assert_eq!(total(&after), total(&before), "and nothing was spent");
        assert_eq!(
            after.iter().map(|c| &c.nonce).collect::<Vec<_>>(),
            before.iter().map(|c| &c.nonce).collect::<Vec<_>>(),
            "the same credential, active again"
        );

        // The same credential pays the next turn once the transport is back.
        switch
            .armed
            .store(false, std::sync::atomic::Ordering::SeqCst);
        core.runtime()
            .block_on(core.chat("How do tides work?".into(), MODEL.into(), None))
            .expect("the next turn");
        assert_eq!(mock.chat_hits(), 1);
    }
}

/// A connection that drops after the request was written may have delivered
/// it: counted as used, at the attempt time.
#[test]
fn a_request_whose_delivery_is_unknown_counts_as_a_use_at_its_attempt() {
    run(|| {
        let (_mock, core, _dir) = cache_setup(ChatBehavior::DropBeforeResponse);
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        let space = core
            .runtime()
            .block_on(core.post_reply("How do tides work?".into(), None, None))
            .expect("post")
            .space_id;
        let ask = |prompt: &str| {
            let (tx, _rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
            core.runtime()
                .block_on(core.chat_stream_reply(
                    prompt.into(),
                    MODEL.into(),
                    Some(space.clone()),
                    None,
                    tx,
                ))
                .expect_err("the connection drops")
        };
        drop(tx);
        ask("First.");
        let (generation, _, used) = lineage_times(&core, &space);
        core.test_advance_cache_clock(100_000);
        ask("Second.");
        let (g, _, u) = lineage_times(&core, &space);
        assert_eq!(g, generation);
        assert!(
            u >= used + 100_000,
            "an unknown delivery is a use: {used} → {u}"
        );
    });
}

/// **A key is judged when it becomes observable, not when its request was
/// built.** Connection setup — TCP, TLS, the peer's attestation — or a process
/// suspended in between can take a request past the idle TTL after it was
/// prepared; the key must still be retired, because the engine's cache is.
#[test]
fn a_key_is_judged_when_its_request_is_written_not_when_it_was_built() {
    run(|| {
        let (mock, core, _dir) = cache_setup(ChatBehavior::OkStreaming);
        let first = turn(&core, "How do tides work?", None, None);
        // Prepared comfortably inside the idle TTL…
        core.test_advance_cache_clock(CACHE_IDLE_TTL_SECS * 1000 - 10_000);
        // …but its connection takes twenty seconds to be ready to write.
        core.test_delay_cache_clock_at_each_send(20_000);
        turn(
            &core,
            "After a slow connection.",
            Some(first.space_id.clone()),
            None,
        );
        core.test_delay_cache_clock_at_each_send(0);
        turn(&core, "Right after.", Some(first.space_id.clone()), None);

        let sent: Vec<String> = keys(&mock).into_iter().map(Option::unwrap).collect();
        assert_ne!(sent[0], sent[1], "idle past the TTL when written: rotated");
        assert_eq!(sent[1], sent[2], "and the fresh key carries on");
    });
}

/// **A model change forgets the key at the write**, so a change made through a
/// model that sends no key cannot leave the first model's key standing:
/// A (keyed) → B (unkeyed) → A again starts a new key.
#[test]
fn a_model_change_through_an_unkeyed_model_still_retires_the_key() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkStreaming,
            declared_prompt_cache: Some(supported_prompt_cache()),
            list_flat_model: true,
            ..MockConfig::default()
        });
        with_account(&core);
        let first = turn(&core, "How do tides work?", None, None);
        let space = first.space_id.clone();
        let agent = agent_of(&core, &space);
        let set_model = |model: &str| {
            core.runtime()
                .block_on(core.update_space_participant(
                    agent.clone(),
                    eidola_app_core::ParticipantUpdate {
                        label: None,
                        model_ref: Some(Some(model.to_string())),
                        system_prompt: None,
                        notify_policy: None,
                        reasoning_effort: None,
                        seed: None,
                    },
                    eidola_app_core::ExpectedScope::Any,
                ))
                .expect("set the model")
        };
        set_model(FLAT_MODEL);
        assert!(
            lineages(&core).is_empty(),
            "the model change forgot the key at the write"
        );
        set_model(MODEL);
        let asked = core
            .runtime()
            .block_on(core.post_reply("Back on the first model.".into(), Some(space.clone()), None))
            .expect("post");
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        core.runtime()
            .block_on(core.respond_stream_as(space.clone(), agent.clone(), asked.action_id, tx))
            .expect("answer");

        let sent: Vec<String> = keys(&mock).into_iter().map(Option::unwrap).collect();
        assert_eq!(sent.len(), 2);
        assert_ne!(sent[0], sent[1], "A → B → A is a new key");
    });
}

/// The same at the membership level: a shared agent's model override in one
/// space forgets that lineage's key, and only that one.
#[test]
fn a_model_override_forgets_only_its_spaces_key() {
    run(|| {
        let (_mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkStreaming,
            declared_prompt_cache: Some(supported_prompt_cache()),
            list_flat_model: true,
            ..MockConfig::default()
        });
        with_account(&core);
        let first = turn(&core, "How do tides work?", None, None);
        let home = first.space_id.clone();
        let agent = agent_of(&core, &home);
        core.runtime()
            .block_on(core.promote_participant(agent.clone(), None, None))
            .expect("share the agent");
        let post = core
            .runtime()
            .block_on(core.post_reply("Elsewhere.".into(), None, None))
            .expect("a new space");
        core.runtime()
            .block_on(core.add_global_participant(post.space_id.clone(), agent.clone(), None))
            .expect("join");
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        core.runtime()
            .block_on(core.respond_stream_as(
                post.space_id.clone(),
                agent.clone(),
                post.action_id,
                tx,
            ))
            .expect("answer");
        assert_eq!(lineages(&core).len(), 2);

        core.runtime()
            .block_on(core.set_space_participant_override(
                post.space_id.clone(),
                agent.clone(),
                eidola_app_core::ParticipantOverride {
                    label: None,
                    model_ref: Some(Some(FLAT_MODEL.to_string())),
                    system_prompt: None,
                    notify_policy: None,
                },
            ))
            .expect("override the model here");
        let left = lineages(&core);
        assert_eq!(left.len(), 1, "{left:?}");
        assert_eq!(left[0].0, home, "the other space's key is untouched");
    });
}

/// **The eidola configuration and the keys it invalidates change together or
/// not at all.** A failure forgetting the keys rolls the configuration write
/// back with it: the error is reported, nothing is announced, the client still
/// talks to the endpoint it did, and the lineage keeps its key.
#[test]
fn a_configuration_write_and_its_key_cleanup_are_one_transaction() {
    run(|| {
        let (pinned, core, _dir) = cache_setup(ChatBehavior::OkStreaming);
        let elsewhere = core.runtime().block_on(chat_harness::start(MockConfig {
            chat: ChatBehavior::OkStreaming,
            declared_prompt_cache: Some(supported_prompt_cache()),
            ..MockConfig::default()
        }));
        let first = turn(&core, "How do tides work?", None, None);

        core.test_fail_cache_key_cleanup(true);
        let mut rx = core.subscribe_changes();
        core.runtime()
            .block_on(core.set_base_url("eidola", elsewhere.base_url.clone()))
            .expect_err("the cleanup failed, so the write did too");
        assert!(
            !drain(&mut rx).contains(&Change::Backends),
            "a write that did not commit announces nothing"
        );
        core.test_fail_cache_key_cleanup(false);

        assert_eq!(lineages(&core).len(), 1, "the key is still there");
        turn(&core, "Still here?", Some(first.space_id.clone()), None);
        assert_eq!(elsewhere.chat_hits(), 0, "the endpoint did not change");
        let sent: Vec<String> = keys(&pinned).into_iter().map(Option::unwrap).collect();
        assert_eq!(sent[0], sent[1], "and the lineage kept its key");

        core.runtime()
            .block_on(core.set_base_url("eidola", elsewhere.base_url.clone()))
            .expect("without the fault, the write lands");
        assert!(lineages(&core).is_empty());
    });
}

// ===========================================================================
// Issuance ahead of need, and issuance that survives a lost response
// ===========================================================================

/// A wallet that has spent lately and holds less than the provisioner's
/// threshold: an explicit small allocation, then one turn spent from it.
fn spend_from_a_small_credential(core: &AppCore, credits: i64) {
    with_account(core);
    core.runtime()
        .block_on(core.account_allocate("eidola", credits))
        .expect("a small explicit allocation");
    core.runtime()
        .block_on(core.chat("hello".into(), MODEL.into(), None))
        .expect("the turn spends the small credential");
}

fn active_credentials(core: &AppCore) -> Vec<(i64, i64)> {
    core.runtime()
        .block_on(core.wallet_credentials("eidola"))
        .expect("active credentials")
        .into_iter()
        .map(|c| (c.credits, c.generation))
        .collect()
}

/// A mock whose current issuer key is halfway through its issuing window, so
/// a provisioner pass is never inside [`PROVISION_LATE_WINDOW`] whatever the
/// wall clock reads. The production calendar's epochs turn over at a fixed
/// weekday, and a pass in the hours before that defers.
fn mid_epoch() -> MockConfig {
    let (_, calendar) =
        KeyWindow::epoch_ending_at(now_unix_secs() + WEEK_SECS / 2, WEEK_SECS as u64);
    MockConfig {
        issuer_calendar: Some(calendar),
        ..MockConfig::default()
    }
}

fn provision(core: &AppCore) -> ProvisionOutcome {
    core.runtime()
        .block_on(core.test_provision_once("eidola"))
        .expect("a provisioner pass")
}

/// Below the threshold, with recent spending and a funded account, one pass
/// issues credentials of the standard size: one here, since the account's
/// just-in-time issuance already makes it one of two under the key; the next
/// pass finds the buffer covered and issues nothing.
#[test]
fn the_provisioner_tops_up_a_wallet_running_low() {
    run(|| {
        let (mock, core, _dir) = setup(mid_epoch());
        spend_from_a_small_credential(&core, 100_000);
        assert_eq!(mock.issuance_debits(), 1);

        let outcome = provision(&core);
        assert!(
            matches!(outcome, ProvisionOutcome::Issued { .. }),
            "got {outcome:?}"
        );
        assert_eq!(mock.issuance_debits(), 2);
        assert!(
            active_credentials(&core).contains(&(DEFAULT_ALLOCATION_CREDITS, 0)),
            "the background credential is the standard size: {:?}",
            active_credentials(&core)
        );

        assert_eq!(provision(&core), ProvisionOutcome::Covered);
        assert_eq!(mock.issuance_debits(), 2, "a covered wallet issues nothing");
    });
}

/// **Two credentials under each key the provisioner issues under**, so a
/// request draining one and filling from another under that key is placed
/// among every account that provisioned, not the heavy users. The account
/// was issued one credential under the epoch just ended; under the new
/// epoch's key it has none, so the provisioner issues two, both the standard
/// size. Where the account already holds an issuance under the key (a
/// just-in-time one), it issues one more ([`the_provisioner_tops_up_a_wallet_running_low`]).
#[test]
fn the_provisioner_issues_two_credentials_under_a_key_it_has_not_issued_under() {
    run(|| {
        let config = MockConfig::default();
        let key_swap = config.key_swap.clone();
        let deadline = config.key_deadline.clone();
        let (mock, core, _dir) = setup(config);
        let (boundary, _) = deadline.issuing_ends_in(&core, 6, WEEK_SECS as u64, false);
        spend_from_a_small_credential(&core, 100_000);
        assert_eq!(mock.issuance_debits(), 1);

        key_swap.swap();
        sleep_past_unix_secs(boundary);
        let outcome = provision(&core);
        let ProvisionOutcome::Issued { nonces } = outcome else {
            panic!("got {outcome:?}");
        };
        assert_eq!(nonces.len(), 2, "two under the new key");
        assert_eq!(mock.issuance_debits(), 3);
        assert_eq!(
            mock.issuance_debited_credits(),
            100_000 + 2 * DEFAULT_ALLOCATION_CREDITS,
            "both the one public denomination"
        );
        assert_eq!(provision(&core), ProvisionOutcome::Covered);
    });
}

/// **A pair interrupted by a lost response is finished on a later pass.**
/// The first of the two issuances under a fresh key loses its response, so
/// the pass ends there. The next pass recovers it, which covers the buffer,
/// and still issues the second: the account ends up with two issuances under
/// the key, as every provisioning account does. Then the buffer is covered.
#[test]
fn a_pair_interrupted_by_a_lost_response_is_finished_later() {
    run(|| {
        let config = MockConfig::default();
        let key_swap = config.key_swap.clone();
        let deadline = config.key_deadline.clone();
        let (mock, core, _dir) = setup(config);
        let (boundary, _) = deadline.issuing_ends_in(&core, 6, WEEK_SECS as u64, false);
        spend_from_a_small_credential(&core, 100_000);

        key_swap.swap();
        sleep_past_unix_secs(boundary);
        mock.issuance_knobs().lose_next(1);
        core.runtime()
            .block_on(core.test_provision_once("eidola"))
            .expect_err("the first issuance's response was lost");
        assert_eq!(mock.issuance_debits(), 2);

        core.test_set_issuance_settle_age(std::time::Duration::ZERO);
        let outcome = provision(&core);
        let ProvisionOutcome::Issued { nonces } = outcome else {
            panic!("got {outcome:?}");
        };
        assert_eq!(
            nonces.len(),
            1,
            "the pair's second, after the first was recovered"
        );
        assert_eq!(mock.issuance_debits(), 3);
        assert_eq!(provision(&core), ProvisionOutcome::Covered);
        assert_eq!(mock.issuance_debits(), 3);
    });
}

/// The credential the provisioner issues is not the one the next request
/// spends: what was already held still covers it, so the new credential's
/// first spend waits for the reader's own use to exhaust the old one rather
/// than following its issuance.
#[test]
fn a_background_credential_is_not_spent_by_the_next_request() {
    run(|| {
        let (mock, core, _dir) = setup(mid_epoch());
        spend_from_a_small_credential(&core, 100_000);
        assert!(matches!(provision(&core), ProvisionOutcome::Issued { .. }));

        core.runtime()
            .block_on(core.chat("again".into(), MODEL.into(), None))
            .expect("the next turn");
        assert_eq!(mock.chat_hits(), 2);
        assert_eq!(mock.issuance_debits(), 2, "the next turn converted nothing");
        assert!(
            active_credentials(&core).contains(&(DEFAULT_ALLOCATION_CREDITS, 0)),
            "the background credential is still unspent after the next turn: {:?}",
            active_credentials(&core)
        );
    });
}

/// No buffer is kept for a wallet that has not spent, on an account that has
/// converted before: a credential issued for it would most likely lapse
/// unspent. No conversion is asked for.
#[test]
fn the_provisioner_keeps_no_buffer_for_a_wallet_that_has_not_spent() {
    run(|| {
        let (mock, core, _dir) = setup(mid_epoch());
        with_account(&core);
        assert_eq!(provision(&core), ProvisionOutcome::Idle);
        assert_eq!(mock.issuance_requests(), 0);
        assert!(credential_states(&core).is_empty());
    });
}

/// Without an account the provisioner does nothing.
#[test]
fn the_provisioner_does_nothing_without_an_account() {
    run(|| {
        let (mock, core, _dir) = setup(mid_epoch());
        assert_eq!(provision(&core), ProvisionOutcome::NoAccount);
        assert_eq!(mock.issuance_requests(), 0);
    });
}

/// Below one standard allocation of balance nothing is issued in the
/// background; the remainder is left for the just-in-time path, which still
/// converts it when a request needs it.
#[test]
fn the_provisioner_never_issues_from_a_balance_below_a_standard_allocation() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            balance: DEFAULT_ALLOCATION_CREDITS - 1,
            ..mid_epoch()
        });
        spend_from_a_small_credential(&core, 100_000);
        assert_eq!(provision(&core), ProvisionOutcome::LowBalance);
        assert_eq!(mock.issuance_debits(), 1);
    });
}

/// A key whose credentials lapse within the provisioner's horizon is never
/// issued under in the background: the credential would not count toward the
/// buffer, and would lapse before it could carry the days ahead.
#[test]
fn the_provisioner_never_issues_under_a_key_about_to_lapse() {
    run(|| {
        // Six-hour epochs: the current key stops issuing in an hour and is
        // accepted for six more, well inside the 24-hour horizon.
        let (window, calendar) = KeyWindow::epoch_ending_at(now_unix_secs() + 3_600, 6 * 3_600);
        let (mock, core, _dir) = setup(MockConfig {
            key_window: Some(window),
            issuer_calendar: Some(calendar),
            ..MockConfig::default()
        });
        spend_from_a_small_credential(&core, 100_000);
        assert_eq!(provision(&core), ProvisionOutcome::NoUsableKey);
        assert_eq!(mock.issuance_debits(), 1);
    });
}

/// Late in a key's issuing window, with enough still held, the provisioner
/// waits for the next key; with too little held it issues anyway.
#[test]
fn the_provisioner_prefers_a_keys_early_life() {
    // The current key stops issuing in an hour, inside the late window, and
    // its credentials are accepted for a further week.
    let config = || {
        let (window, calendar) =
            KeyWindow::epoch_ending_at(now_unix_secs() + 3_600, WEEK_SECS as u64);
        MockConfig {
            key_window: Some(window),
            issuer_calendar: Some(calendar),
            ..MockConfig::default()
        }
    };
    run(move || {
        let (mock, core, _dir) = setup(config());
        spend_from_a_small_credential(&core, 200_000);
        assert_eq!(provision(&core), ProvisionOutcome::Deferred);
        assert_eq!(mock.issuance_debits(), 1);
    });
    run(move || {
        let (mock, core, _dir) = setup(config());
        spend_from_a_small_credential(&core, 50_000);
        assert!(matches!(provision(&core), ProvisionOutcome::Issued { .. }));
        assert_eq!(mock.issuance_debits(), 2);
    });
}

// ---------------------------------------------------------------------------
// Standard sizes: a conversion's amount follows the account's facts
// ---------------------------------------------------------------------------

/// Facts that make `size` the standard size, with credit to spare.
fn sized(size: i64) -> MockConfig {
    MockConfig {
        balance: 100 * DEFAULT_ALLOCATION_CREDITS,
        account: chat_harness::AccountKnobs::granted(4 * size),
        ..mid_epoch()
    }
}

fn allocate(core: &AppCore, credits: i64) {
    core.runtime()
        .block_on(core.account_allocate("eidola", credits))
        .expect("an explicit allocation");
}

fn read_balances(core: &AppCore) {
    core.runtime()
        .block_on(core.account_balances("eidola"))
        .expect("a balance read");
}

/// Wait until the mock has debited `count` issuances.
fn until_debited(mock: &MockServer, count: u64) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while mock.issuance_debits() < count {
        assert!(
            std::time::Instant::now() < deadline,
            "{} of {count} issuances were debited",
            mock.issuance_debits()
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

/// Long enough for a loop that would act at once to have acted.
fn let_the_loop_act() {
    std::thread::sleep(std::time::Duration::from_millis(700));
}

/// **Under the same facts, very different requests convert the same amount**:
/// a one-word prompt and one holding past a dollar each convert exactly the
/// account's standard size, and a different fact is what changes it.
#[test]
fn a_just_in_time_conversion_is_the_accounts_size_whatever_the_request() {
    for size in [
        2 * DEFAULT_ALLOCATION_CREDITS,
        4 * DEFAULT_ALLOCATION_CREDITS,
    ] {
        for prompt in ["hi".to_string(), a_prompt_past_one_denomination()] {
            run(move || {
                let (mock, core, _dir) = setup(MockConfig {
                    mimo_priced: true,
                    context_length: Some(chat_harness::WIDE_CONTEXT_LENGTH),
                    ..sized(size)
                });
                with_account(&core);
                core.runtime()
                    .block_on(core.chat(prompt, MODEL.into(), None))
                    .expect("one credential of the size pays it");
                assert_eq!(mock.issued_amounts(), vec![size]);
                assert_eq!(mock.hold_mismatches(), 0);
            });
        }
    }
}

/// A prompt holding about `dollars` at [`MockConfig::mimo_priced`]'s rates in
/// a window of 32 million tokens: half a credit a byte.
fn a_prompt_holding(dollars: usize) -> String {
    "x".repeat(dollars * 2_000_000)
}

fn a_very_wide_window(config: MockConfig) -> MockConfig {
    MockConfig {
        mimo_priced: true,
        context_length: Some(32_000_000),
        ..config
    }
}

/// **A hold of about $5 is paid by one $8 credential when the facts allow
/// that size, and otherwise refused with the size they do allow.** The
/// refusal comes after the balance read that gave the size, with nothing
/// issued, sent or touched, however large the balance.
#[test]
fn a_five_dollar_hold_is_paid_or_refused_by_the_accounts_size() {
    let d = DEFAULT_ALLOCATION_CREDITS;
    run(move || {
        let (mock, core, _dir) = setup(a_very_wide_window(sized(8 * d)));
        with_account(&core);
        core.runtime()
            .block_on(core.chat(a_prompt_holding(5), MODEL.into(), None))
            .expect("one $8 credential pays it");
        let hold = mock.chat_charges()[0].expect("a hold") as i64;
        assert!((5 * d..6 * d).contains(&hold), "{hold}");
        assert_eq!(mock.issued_amounts(), vec![8 * d]);
        assert_eq!(mock.hold_mismatches(), 0);
    });
    for size in [d, 2 * d, 4 * d] {
        run(move || {
            let (mock, core, _dir) = setup(a_very_wide_window(sized(size)));
            with_account(&core);
            let err = core
                .runtime()
                .block_on(core.chat(a_prompt_holding(5), MODEL.into(), None))
                .expect_err("the account's size does not pay it");
            match err {
                AppError::HoldExceedsDenomination { hold, denomination } => {
                    assert_eq!(denomination, size);
                    assert!(hold > size, "{hold}");
                }
                other => panic!("expected HoldExceedsDenomination, got {other:?}"),
            }
            assert_eq!(mock.balance_reads().len(), 1);
            assert_eq!(mock.issuance_requests(), 0);
            assert_eq!(mock.chat_hits(), 0);
        });
    }
}

/// A hold past the largest size is refused before the account service is
/// asked anything.
#[test]
fn a_hold_past_the_largest_size_is_refused_without_a_balance_read() {
    run(|| {
        let d = DEFAULT_ALLOCATION_CREDITS;
        let (mock, core, _dir) = setup(a_very_wide_window(sized(8 * d)));
        with_account(&core);
        let err = core
            .runtime()
            .block_on(core.chat(a_prompt_holding(9), MODEL.into(), None))
            .expect_err("no size pays it");
        assert!(
            matches!(err, AppError::HoldExceedsDenomination { denomination, .. } if denomination == 8 * d),
            "got {err:?}"
        );
        assert!(mock.balance_reads().is_empty());
        assert_eq!(mock.issuance_requests(), 0);
    });
}

/// A hold one size could pay and the balance cannot is a shortfall of
/// balance, not the request's problem.
#[test]
fn a_hold_within_the_size_and_past_the_balance_is_a_shortfall() {
    run(|| {
        let (mock, core, _dir) = setup(a_very_wide_window(MockConfig {
            balance: 600_000,
            ..sized(DEFAULT_ALLOCATION_CREDITS)
        }));
        with_account(&core);
        let err = core
            .runtime()
            .block_on(core.chat("x".repeat(1_400_000), MODEL.into(), None))
            .expect_err("the balance does not cover it");
        assert!(
            matches!(err, AppError::InsufficientBalance { available, .. } if available == 600_000),
            "got {err:?}"
        );
        assert_eq!(mock.issuance_requests(), 0);
    });
}

/// **The output ceiling a request asks for is the same whatever the account
/// is.** The gateway sees it, so it must say nothing of the account's size,
/// its balance or the wallet: a prompt whose ceiling is stepped down to fit
/// one $1 credential is stepped down the same for an account that converts
/// $8, and for a wallet already holding plenty.
#[test]
fn the_output_ceiling_never_depends_on_the_account_or_the_wallet() {
    let ceiling = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let d = DEFAULT_ALLOCATION_CREDITS;
    for (size, held) in [(d, 0), (8 * d, 0), (d, 20 * d), (8 * d, 20 * d)] {
        let ceiling = ceiling.clone();
        run(move || {
            let (mock, core, _dir) = setup(MockConfig {
                mimo_priced: true,
                context_length: Some(chat_harness::WIDE_CONTEXT_LENGTH),
                ..sized(size)
            });
            with_account(&core);
            if held > 0 {
                allocate(&core, held);
            }
            // Known before the request is priced, as it is in a running app.
            read_balances(&core);
            core.runtime()
                .block_on(core.chat("x".repeat(1_700_000), MODEL.into(), None))
                .expect("a turn");
            let asked = mock.chat_bodies()[0]["max_completion_tokens"]
                .as_u64()
                .expect("a ceiling");
            ceiling.lock().unwrap().push(asked);
        });
    }
    assert_eq!(*ceiling.lock().unwrap(), [32_768; 4]);
}

/// **The buffer is refilled below one full size**: a wallet holding exactly
/// one is covered, and one credit less issues, at the account's size. Two
/// issuances are already under the key, so neither is the pair's second.
#[test]
fn the_buffer_is_refilled_just_under_one_size() {
    let size = 4 * DEFAULT_ALLOCATION_CREDITS;
    for (short, issues) in [(0, false), (1, true)] {
        run(move || {
            let (mock, core, _dir) = setup(sized(size));
            spend_from_a_small_credential(&core, size / 2);
            allocate(&core, size / 2 - short);
            let outcome = provision(&core);
            if issues {
                assert!(
                    matches!(&outcome, ProvisionOutcome::Issued { nonces } if nonces.len() == 1),
                    "got {outcome:?}"
                );
                assert_eq!(
                    mock.issued_amounts(),
                    vec![size / 2, size / 2 - short, size]
                );
            } else {
                assert_eq!(outcome, ProvisionOutcome::Covered);
                assert_eq!(mock.issuance_debits(), 2);
            }
            assert_eq!(mock.balance_reads().len(), 1, "one read decides a pass");
        });
    }
}

/// **A covered wallet is not a reason to read the balance again**: once any
/// read has left the size known, passes ask the account service nothing until
/// it is too old. A wallet holding the largest size never asks at all.
#[test]
fn a_covered_wallet_reads_the_balance_only_when_its_size_is_not_known() {
    let size = 4 * DEFAULT_ALLOCATION_CREDITS;
    run(move || {
        let (mock, core, _dir) = setup(sized(size));
        spend_from_a_small_credential(&core, size / 2);
        allocate(&core, size / 2);
        for _ in 0..3 {
            assert_eq!(provision(&core), ProvisionOutcome::Covered);
        }
        assert_eq!(mock.balance_reads().len(), 1, "the first pass alone read");

        core.test_set_known_size_age(std::time::Duration::ZERO);
        assert_eq!(provision(&core), ProvisionOutcome::Covered);
        assert_eq!(mock.balance_reads().len(), 2, "too old: read again");
    });
    // The read an account surface makes serves as well.
    run(move || {
        let (mock, core, _dir) = setup(sized(size));
        spend_from_a_small_credential(&core, size / 2);
        allocate(&core, size / 2);
        read_balances(&core);
        assert_eq!(provision(&core), ProvisionOutcome::Covered);
        assert_eq!(mock.balance_reads().len(), 1);
    });
    run(move || {
        let (mock, core, _dir) = setup(sized(size));
        spend_from_a_small_credential(&core, size);
        allocate(&core, size);
        for _ in 0..3 {
            assert_eq!(provision(&core), ProvisionOutcome::Covered);
        }
        assert!(mock.balance_reads().is_empty(), "covered at every size");
    });
}

/// A size known to be larger than it now is does not issue for a wallet the
/// size now covers: the fresh read decides.
#[test]
fn a_fresh_read_decides_an_issuance() {
    run(|| {
        let d = DEFAULT_ALLOCATION_CREDITS;
        let config = sized(8 * d);
        let account = config.account.clone();
        let (mock, core, _dir) = setup(config);
        spend_from_a_small_credential(&core, d);
        allocate(&core, d);
        read_balances(&core);
        account.set_facts(0, 0);
        assert_eq!(provision(&core), ProvisionOutcome::Covered);
        assert_eq!(mock.issuance_debits(), 2);
        assert_eq!(mock.balance_reads().len(), 2);
    });
}

/// **What is held at once stays within three sizes**, at a larger size and in
/// the worst case: one credit short of the threshold under an epoch just
/// ended, so the new key's pair is issued on top of it. Later passes add
/// nothing. The mock refunds every charge in full, so all of it is held.
#[test]
fn what_is_held_stays_within_three_of_a_larger_size() {
    run(|| {
        let size = 4 * DEFAULT_ALLOCATION_CREDITS;
        let config = MockConfig {
            balance: 100 * DEFAULT_ALLOCATION_CREDITS,
            account: chat_harness::AccountKnobs::granted(4 * size),
            ..MockConfig::default()
        };
        let key_swap = config.key_swap.clone();
        let deadline = config.key_deadline.clone();
        let (mock, core, _dir) = setup(config);
        let (boundary, _) = deadline.issuing_ends_in(&core, 6, WEEK_SECS as u64, false);
        spend_from_a_small_credential(&core, size - 1);
        key_swap.swap();
        sleep_past_unix_secs(boundary);
        assert!(matches!(provision(&core), ProvisionOutcome::Issued { .. }));
        for _ in 0..4 {
            assert_eq!(provision(&core), ProvisionOutcome::Covered);
        }
        assert_eq!(mock.issued_amounts(), vec![size - 1, size, size]);
        let held: i64 = active_balances(&core).iter().sum();
        assert!(held <= 3 * size, "{held}");
    });
}

/// Late in a key's window the next key is waited for while a tenth of the
/// account's own size is held, and not with a credit less.
#[test]
fn the_late_windows_floor_follows_the_size() {
    let size = 4 * DEFAULT_ALLOCATION_CREDITS;
    for (held, defers) in [(size / 10, true), (size / 10 - 1, false)] {
        run(move || {
            let (window, calendar) =
                KeyWindow::epoch_ending_at(now_unix_secs() + 3_600, WEEK_SECS as u64);
            let (_mock, core, _dir) = setup(MockConfig {
                key_window: Some(window),
                issuer_calendar: Some(calendar),
                ..sized(size)
            });
            spend_from_a_small_credential(&core, held);
            let outcome = provision(&core);
            if defers {
                assert_eq!(outcome, ProvisionOutcome::Deferred);
            } else {
                assert!(
                    matches!(outcome, ProvisionOutcome::Issued { .. }),
                    "got {outcome:?}"
                );
            }
        });
    }
}

/// An account that has never converted, with `balance` credits just bought.
fn new_account(balance: i64) -> MockConfig {
    MockConfig {
        balance,
        account: chat_harness::AccountKnobs::new_account(),
        ..mid_epoch()
    }
}

/// **First credit is converted when it is seen, once, as two $1
/// credentials**, although the wallet has never spent: for a $50 purchase and
/// for a subscription whose standard size is $4 alike. The account surface's
/// own read is what shows it; the running loop's next ordinary look is ten
/// minutes away at least. Later reads convert nothing more, even if the
/// account service goes on saying the account never converted.
#[test]
fn first_credit_is_converted_once_as_two_of_the_smallest_size() {
    let d = DEFAULT_ALLOCATION_CREDITS;
    for (grant, truthful) in [(0, true), (20 * d, true), (0, false)] {
        run(move || {
            let config = new_account(50 * d);
            config.account.set_facts(grant, 0);
            if !truthful {
                config.account.set_ever_converted(Some(false));
            }
            let (mock, core, _dir) = setup(config);
            with_account(&core);
            core.start_credential_provisioner();
            read_balances(&core);
            until_debited(&mock, 2);
            for _ in 0..3 {
                read_balances(&core);
            }
            let_the_loop_act();
            assert_eq!(mock.issued_amounts(), vec![d, d]);
            assert_eq!(active_credentials(&core), vec![(d, 0), (d, 0)]);
        });
    }
}

/// As many whole $1 credentials as first credit covers, at most two; none for
/// an account that has converted before, one with less than $1, or one whose
/// terms are outstanding; and none at all where no loop is running.
#[test]
fn first_credit_is_converted_only_where_it_is_due() {
    let d = DEFAULT_ALLOCATION_CREDITS;
    let converted_by_a_read = |config: MockConfig, running: bool| {
        let (mock, core, _dir) = setup(config);
        with_account(&core);
        if running {
            core.start_credential_provisioner();
        }
        read_balances(&core);
        let_the_loop_act();
        mock.issued_amounts()
    };
    run(move || {
        assert_eq!(converted_by_a_read(new_account(2 * d - 1), true), vec![d]);
        assert!(converted_by_a_read(new_account(d - 1), true).is_empty());
        assert!(converted_by_a_read(new_account(50 * d), false).is_empty());
        let before = new_account(50 * d);
        before.account.set_ever_converted(Some(true));
        assert!(converted_by_a_read(before, true).is_empty());
        let held = new_account(50 * d);
        held.issuance.require_terms(true);
        assert!(converted_by_a_read(held, true).is_empty());
    });
}

/// An ordinary look finds first credit too, for a process that shows nobody
/// a balance, but it does not ask at every look: a read that showed none
/// stands for as long as a known size does.
#[test]
fn an_ordinary_look_converts_first_credit() {
    run(|| {
        let d = DEFAULT_ALLOCATION_CREDITS;
        let config = new_account(0);
        let account = config.account.clone();
        let (mock, core, _dir) = setup(config);
        with_account(&core);
        for _ in 0..3 {
            assert_eq!(provision(&core), ProvisionOutcome::Idle);
        }
        assert_eq!(mock.balance_reads().len(), 1);
        account.set_available(50 * d);
        assert_eq!(provision(&core), ProvisionOutcome::Idle);
        assert_eq!(mock.balance_reads().len(), 1);
        core.test_set_known_size_age(std::time::Duration::ZERO);
        assert!(matches!(provision(&core), ProvisionOutcome::Issued { .. }));
        assert_eq!(mock.issued_amounts(), vec![d, d]);
        core.test_set_known_size_age(std::time::Duration::from_secs(60 * 60));
        let reads = mock.balance_reads().len();
        assert_eq!(provision(&core), ProvisionOutcome::Covered);
        assert_eq!(mock.issuance_debits(), 2);
        assert_eq!(mock.balance_reads().len(), reads, "nothing is read again");
    });
}

/// **A first-credit pair interrupted by a lost response is finished** for a
/// wallet that has never spent: the next look recovers the first credential
/// and issues the second, and later looks issue nothing. A lone credential
/// the owner converted is not one of a pair, and is never added to.
#[test]
fn an_interrupted_first_credit_pair_is_finished_before_any_spend() {
    run(|| {
        let d = DEFAULT_ALLOCATION_CREDITS;
        let (mock, core, _dir) = setup(new_account(50 * d));
        with_account(&core);
        mock.issuance_knobs().lose_next(1);
        core.runtime()
            .block_on(core.test_provision_once("eidola"))
            .expect_err("the first issuance's response was lost");
        assert_eq!(mock.issued_amounts(), vec![d]);

        core.test_set_issuance_settle_age(std::time::Duration::ZERO);
        let outcome = provision(&core);
        assert!(
            matches!(&outcome, ProvisionOutcome::Issued { nonces } if nonces.len() == 1),
            "got {outcome:?}"
        );
        assert_eq!(mock.issued_amounts(), vec![d, d]);
        assert_eq!(active_credentials(&core), vec![(d, 0), (d, 0)]);
        for _ in 0..2 {
            provision(&core);
        }
        assert_eq!(mock.issuance_debits(), 2);
    });
    run(|| {
        let d = DEFAULT_ALLOCATION_CREDITS;
        let (mock, core, _dir) = setup(new_account(50 * d));
        with_account(&core);
        core.runtime()
            .block_on(core.account_allocate("eidola", d))
            .expect("converted by hand");
        assert_eq!(provision(&core), ProvisionOutcome::Idle);
        assert_eq!(mock.issued_amounts(), vec![d]);
    });
}

/// Linking an account reads its balance, and shows first credit as any read
/// the owner makes does.
#[test]
fn linking_an_account_converts_its_first_credit() {
    run(|| {
        let d = DEFAULT_ALLOCATION_CREDITS;
        let (mock, core, _dir) = setup(new_account(50 * d));
        core.start_credential_provisioner();
        core.runtime()
            .block_on(core.link_verified_account("eidola", "acct-linked".into(), "secret".into()))
            .expect("linked");
        until_debited(&mock, 2);
        let_the_loop_act();
        assert_eq!(mock.issued_amounts(), vec![d, d]);
    });
}

/// **A hold past what the account's size pays is the request's problem even
/// while the terms gate holds the account**, once a read has left the size
/// known: accepting the terms would not pay it. One the size could pay gets
/// the terms.
#[test]
fn an_oversized_hold_on_a_held_account_is_refused_for_its_size() {
    run(|| {
        let d = DEFAULT_ALLOCATION_CREDITS;
        let (mock, core, _dir) = setup(a_very_wide_window(sized(2 * d)));
        with_account(&core);
        mock.issuance_knobs().require_terms(true);
        read_balances(&core);
        let refused = |dollars: usize| {
            core.runtime()
                .block_on(core.chat(a_prompt_holding(dollars), MODEL.into(), None))
                .expect_err("not paid")
        };
        let err = refused(5);
        assert!(
            matches!(err, AppError::HoldExceedsDenomination { denomination, .. } if denomination == 2 * d),
            "got {err:?}"
        );
        let err = refused(1);
        assert!(
            matches!(err, AppError::TermsAcceptanceRequired { .. }),
            "got {err:?}"
        );
        assert_eq!(mock.issuance_requests(), 0);
    });
}

/// **A failed first conversion is not retried until something new happens**:
/// one attempt a read, and no more until the next read.
#[test]
fn a_failed_first_conversion_waits_for_the_next_read() {
    run(|| {
        let d = DEFAULT_ALLOCATION_CREDITS;
        let (mock, core, _dir) = setup(new_account(50 * d));
        with_account(&core);
        mock.issuance_knobs().refuse_with(Some(402));
        core.start_credential_provisioner();
        for attempt in 1..=2 {
            read_balances(&core);
            let_the_loop_act();
            assert_eq!(mock.issuance_requests(), attempt, "one attempt a read");
        }
        mock.issuance_knobs().refuse_with(None);
        read_balances(&core);
        until_debited(&mock, 2);
        let_the_loop_act();
        assert_eq!(mock.issued_amounts(), vec![d, d]);
    });
}

/// **A request's own read never starts a conversion beside its own**: a new
/// account's first request converts once, just in time, with the loop
/// running; and a read that shows the account as it was before, whose wake
/// comes after that, adds nothing.
#[test]
fn a_requests_own_read_converts_nothing_beside_it() {
    run(|| {
        let d = DEFAULT_ALLOCATION_CREDITS;
        let config = new_account(50 * d);
        config.account.set_ever_converted(Some(false));
        let (mock, core, _dir) = setup(config);
        with_account(&core);
        core.start_credential_provisioner();
        core.runtime()
            .block_on(core.chat("hi".into(), MODEL.into(), None))
            .expect("a turn");
        let_the_loop_act();
        assert_eq!(mock.issued_amounts(), vec![d]);
        read_balances(&core);
        let_the_loop_act();
        assert_eq!(mock.issued_amounts(), vec![d]);
    });
    // Refused for its size: the read it made wakes nothing either.
    run(|| {
        let d = DEFAULT_ALLOCATION_CREDITS;
        let (mock, core, _dir) = setup(a_very_wide_window(new_account(50 * d)));
        with_account(&core);
        core.start_credential_provisioner();
        core.runtime()
            .block_on(core.chat(a_prompt_holding(5), MODEL.into(), None))
            .expect_err("past the account's size");
        let_the_loop_act();
        assert_eq!(mock.balance_reads().len(), 1);
        assert_eq!(mock.issuance_requests(), 0);
    });
}

/// A request made while first credit is being converted waits for it and is
/// paid from it, converting nothing of its own.
#[test]
fn a_request_during_the_first_conversion_is_paid_from_it() {
    run(|| {
        let d = DEFAULT_ALLOCATION_CREDITS;
        let (mock, core, _dir) = setup(MockConfig {
            balances_delay: std::time::Duration::from_millis(300),
            ..new_account(50 * d)
        });
        with_account(&core);
        core.start_credential_provisioner();
        read_balances(&core);
        // The pass holds the gate once its own read is in.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        while mock.balance_reads().len() < 2 {
            assert!(std::time::Instant::now() < deadline, "no pass was woken");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        core.runtime()
            .block_on(core.chat("hi".into(), MODEL.into(), None))
            .expect("a turn");
        let_the_loop_act();
        assert_eq!(mock.issued_amounts(), vec![d, d]);
    });
}

/// An idle wallet reads the balance only to learn whether first credit came:
/// never once this profile has converted, and no more once a read has said
/// the account has.
#[test]
fn an_idle_wallet_reads_the_balance_only_before_its_first_conversion() {
    run(|| {
        let (mock, core, _dir) = setup(mid_epoch());
        with_account(&core);
        allocate(&core, 100_000);
        for _ in 0..2 {
            assert_eq!(provision(&core), ProvisionOutcome::Idle);
        }
        assert!(mock.balance_reads().is_empty());
    });
    run(|| {
        let (mock, core, _dir) = setup(mid_epoch());
        with_account(&core);
        for _ in 0..3 {
            assert_eq!(provision(&core), ProvisionOutcome::Idle);
        }
        assert_eq!(mock.balance_reads().len(), 1);
    });
}

/// The running provisioner looks only after an interval drawn from its
/// window — never at start, never in reaction to a request — and then issues.
#[test]
fn the_provisioner_issues_only_after_its_interval() {
    run(|| {
        let (mock, core, _dir) = setup(mid_epoch());
        spend_from_a_small_credential(&core, 100_000);
        let min = std::time::Duration::from_millis(600);
        core.test_set_provision_interval(min, std::time::Duration::from_millis(900));
        let started = std::time::Instant::now();
        core.start_credential_provisioner();

        // A request made right after start provokes nothing.
        core.runtime()
            .block_on(core.chat("right away".into(), MODEL.into(), None))
            .expect("a turn");
        assert_eq!(mock.issuance_debits(), 1, "nothing was issued at start");

        let deadline = started + std::time::Duration::from_secs(10);
        while mock.issuance_debits() < 2 && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let elapsed = started.elapsed();
        assert_eq!(mock.issuance_debits(), 2, "the provisioner issued once");
        assert!(
            elapsed >= min,
            "the first look came {elapsed:?} after start, inside its {min:?} floor"
        );
    });
}

/// The just-in-time path still provisions a turn the wallet cannot cover,
/// whatever the provisioner is doing.
#[test]
fn the_just_in_time_path_remains_the_fallback() {
    run(|| {
        let (mock, core, _dir) = setup(mid_epoch());
        with_account(&core);
        core.start_credential_provisioner();
        core.runtime()
            .block_on(core.chat("hi".into(), MODEL.into(), None))
            .expect("an empty wallet still gets its turn");
        assert_eq!(mock.issuance_debits(), 1);
        assert_eq!(mock.chat_hits(), 1);
    });
}

/// A response lost after the server debited (the connection closed before
/// anything came back) is not lost value: the pending issuance survives a
/// restart, and asking again under the same idempotency key gets the stored
/// response — one debit, one credential.
#[test]
fn a_lost_issuance_response_is_recovered_without_a_second_debit() {
    run(|| {
        // The upstream runs on a runtime of its own so it outlives the core.
        let mock_rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("mock runtime");
        let mock = mock_rt.block_on(chat_harness::start(MockConfig::default()));
        let (_unused, core, dir) = setup(MockConfig::default());
        core.runtime()
            .block_on(core.set_base_url("eidola", mock.base_url.clone()))
            .expect("point at the lasting upstream");
        with_account(&core);
        mock.issuance_knobs().lose_next(1);
        core.runtime()
            .block_on(core.account_allocate("eidola", DEFAULT_ALLOCATION_CREDITS))
            .expect_err("the response never arrived");
        assert_eq!(mock.issuance_debits(), 1);
        assert!(credential_states(&core).is_empty());

        // Too young to be asked for again: an original attempt could still be
        // in flight on the server.
        assert!(
            core.runtime()
                .block_on(core.recover_pending_issuances("eidola"))
                .expect("recovery")
                .recovered
                .is_empty()
        );
        assert_eq!(mock.issuance_requests(), 1, "nothing was resent");

        // The process dies; the next one recovers it.
        let base_url = mock.base_url.clone();
        drop(core);
        let core = chat_harness::reopen_core(&dir, &base_url);
        core.test_set_issuance_settle_age(std::time::Duration::ZERO);
        let recovered = core
            .runtime()
            .block_on(core.recover_pending_issuances("eidola"))
            .expect("recovery")
            .recovered;
        assert_eq!(recovered.len(), 1, "the lost issuance came back");
        assert_eq!(mock.issuance_requests(), 2);
        assert_eq!(mock.issuance_debits(), 1, "the retry was not debited again");
        assert_eq!(
            active_credentials(&core),
            vec![(DEFAULT_ALLOCATION_CREDITS, 0)]
        );

        // Recovered once, it is never asked for again.
        assert!(
            core.runtime()
                .block_on(core.recover_pending_issuances("eidola"))
                .expect("recovery")
                .recovered
                .is_empty()
        );
        assert_eq!(mock.issuance_requests(), 2);
    });
}

/// The provisioner's own pass recovers a lost issuance before deciding, so a
/// background issuance whose response was lost is answered, not repeated.
#[test]
fn the_provisioner_recovers_a_lost_issuance_instead_of_issuing_again() {
    run(|| {
        let (mock, core, _dir) = setup(mid_epoch());
        spend_from_a_small_credential(&core, 100_000);
        mock.issuance_knobs().lose_next(1);
        core.runtime()
            .block_on(core.test_provision_once("eidola"))
            .expect_err("the background issuance's response was lost");
        assert_eq!(mock.issuance_debits(), 2);

        core.test_set_issuance_settle_age(std::time::Duration::ZERO);
        assert_eq!(provision(&core), ProvisionOutcome::Covered);
        assert_eq!(mock.issuance_debits(), 2, "recovered, not issued again");
        assert!(active_credentials(&core).contains(&(DEFAULT_ALLOCATION_CREDITS, 0)));
    });
}

/// An issuance the server refused debited nothing, so it is abandoned rather
/// than asked for again.
#[test]
fn a_refused_issuance_is_not_asked_for_again() {
    run(|| {
        let (mock, core, _dir) = setup(mid_epoch());
        let knobs = mock.issuance_knobs();
        with_account(&core);
        knobs.refuse_with(Some(402));
        core.runtime()
            .block_on(core.account_allocate("eidola", DEFAULT_ALLOCATION_CREDITS))
            .expect_err("refused");
        knobs.refuse_with(None);
        core.test_set_issuance_settle_age(std::time::Duration::ZERO);
        assert!(
            core.runtime()
                .block_on(core.recover_pending_issuances("eidola"))
                .expect("recovery")
                .recovered
                .is_empty()
        );
        assert_eq!(mock.issuance_requests(), 1, "a refusal is final");
    });
}

/// A retry is only ever sent for the account the issuance was made for.
#[test]
fn a_pending_issuance_is_never_retried_for_another_account() {
    run(|| {
        let (mock, core, _dir) = setup(mid_epoch());
        with_account(&core);
        mock.issuance_knobs().lose_next(1);
        core.runtime()
            .block_on(core.account_allocate("eidola", DEFAULT_ALLOCATION_CREDITS))
            .expect_err("lost");
        core.runtime()
            .block_on(core.reset_account("eidola"))
            .expect("sign out");
        core.runtime()
            .block_on(core.set_account_credentials(
                "eidola",
                "00000000-0000-0000-0000-000000000002".into(),
                "other-secret".into(),
            ))
            .expect("switch account");
        core.test_set_issuance_settle_age(std::time::Duration::ZERO);
        assert!(
            core.runtime()
                .block_on(core.recover_pending_issuances("eidola"))
                .expect("recovery")
                .recovered
                .is_empty()
        );
        assert_eq!(mock.issuance_requests(), 1);
    });
}

/// **What is held stays within the threshold plus two credentials**, even when
/// a background issuance's response is lost and every retry of it fails. The
/// lost issuance may already have been paid for, so it counts toward the
/// buffer and nothing is issued beside it; without that, each pass whose
/// recovery failed would convert another allocation. The mock refunds every
/// charge in full, so everything it ever debited is still held.
#[test]
fn what_is_held_stays_within_the_threshold_plus_two_credentials() {
    run(|| {
        let (mock, core, _dir) = setup(mid_epoch());
        spend_from_a_small_credential(&core, 100_000);
        let bound =
            (1 + eidola_app_core::PROVISION_CREDENTIALS_PER_KEY) * DEFAULT_ALLOCATION_CREDITS;

        mock.issuance_knobs().lose_next(1);
        core.runtime()
            .block_on(core.test_provision_once("eidola"))
            .expect_err("the background issuance's response was lost");
        assert_eq!(mock.issuance_debits(), 2);

        // Inside the retry hold-off, and then with every retry failing.
        let _ = provision(&core);
        core.test_set_issuance_settle_age(std::time::Duration::ZERO);
        mock.issuance_knobs().fail_retries(true);
        for _ in 0..6 {
            let _ = core.runtime().block_on(core.test_provision_once("eidola"));
            assert!(
                mock.issuance_debited_credits() <= bound,
                "{} credits converted, past the bound of {bound}",
                mock.issuance_debited_credits()
            );
        }
        assert_eq!(mock.issuance_debits(), 2, "nothing was issued beside it");

        // Once a retry is answered, the stored response is what lands.
        mock.issuance_knobs().fail_retries(false);
        assert_eq!(provision(&core), ProvisionOutcome::Covered);
        assert_eq!(mock.issuance_debits(), 2);
        assert!(active_credentials(&core).contains(&(DEFAULT_ALLOCATION_CREDITS, 0)));
    });
}

/// An unresolved issuance too small to cover the buffer still holds off a
/// fresh one: it may have been paid for, and issuing beside it is how what is
/// held escapes its bound.
#[test]
fn an_unresolved_issuance_holds_off_a_fresh_one() {
    run(|| {
        let (mock, core, _dir) = setup(mid_epoch());
        spend_from_a_small_credential(&core, 50_000);
        mock.issuance_knobs().lose_next(1);
        core.runtime()
            .block_on(core.account_allocate("eidola", 50_000))
            .expect_err("lost");
        assert_eq!(mock.issuance_debits(), 2);

        assert_eq!(provision(&core), ProvisionOutcome::Unresolved);
        core.test_set_issuance_settle_age(std::time::Duration::ZERO);
        mock.issuance_knobs().fail_retries(true);
        assert_eq!(provision(&core), ProvisionOutcome::Unresolved);
        assert_eq!(mock.issuance_debits(), 2);
    });
}

/// With the Eidola backend switched off, the provisioner sends nothing:
/// neither a fresh issuance nor the retry of a pending one.
#[test]
fn the_provisioner_leaves_a_disabled_backend_alone() {
    run(|| {
        let (mock, core, _dir) = setup(mid_epoch());
        spend_from_a_small_credential(&core, 100_000);
        mock.issuance_knobs().lose_next(1);
        core.runtime()
            .block_on(core.account_allocate("eidola", 50_000))
            .expect_err("lost");
        let requests = mock.issuance_requests();
        core.test_set_issuance_settle_age(std::time::Duration::ZERO);
        core.runtime()
            .block_on(core.set_backend_enabled("eidola".into(), false))
            .expect("disable eidola");

        assert_eq!(provision(&core), ProvisionOutcome::BackendDisabled);
        assert_eq!(mock.issuance_requests(), requests, "nothing was sent");
    });
}

/// A server that accepts an issuance and never answers holds nothing for
/// long: the request is cut off at its deadline, the gate is free again, and
/// the issuance is left pending to be asked for once the server answers.
#[test]
fn a_stalled_issuance_gives_up_at_its_deadline() {
    run(|| {
        let (mock, core, _dir) = setup(mid_epoch());
        spend_from_a_small_credential(&core, 100_000);
        core.test_set_issuance_timeouts(
            std::time::Duration::from_millis(400),
            std::time::Duration::from_secs(5),
        );
        mock.issuance_knobs().stall(true);
        let started = std::time::Instant::now();
        core.runtime()
            .block_on(core.test_provision_once("eidola"))
            .expect_err("the stalled request is cut off");
        assert!(
            started.elapsed() < std::time::Duration::from_secs(5),
            "the pass took {:?}",
            started.elapsed()
        );

        mock.issuance_knobs().stall(false);
        core.test_set_issuance_settle_age(std::time::Duration::ZERO);
        assert_eq!(provision(&core), ProvisionOutcome::Covered);
        assert_eq!(
            mock.issuance_debits(),
            2,
            "the pending issuance landed once"
        );
    });
}

/// Waiting for the issuance gate is bounded: a turn that needs a just-in-time
/// conversion while another issuance holds the gate gives up with a typed
/// timeout instead of waiting for that issuance's server.
#[test]
fn a_turn_waiting_on_a_stalled_issuance_times_out() {
    run(|| {
        let (mock, core, _dir) = setup(mid_epoch());
        with_account(&core);
        core.test_set_issuance_timeouts(
            std::time::Duration::from_secs(10),
            std::time::Duration::from_millis(400),
        );
        mock.issuance_knobs().stall(true);
        std::thread::scope(|scope| {
            let holder = scope.spawn(|| {
                let _ = core
                    .runtime()
                    .block_on(core.account_allocate("eidola", DEFAULT_ALLOCATION_CREDITS));
            });
            while mock.issuance_requests() == 0 {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            let started = std::time::Instant::now();
            let err = core
                .runtime()
                .block_on(core.chat("hi".into(), MODEL.into(), None))
                .expect_err("the gate is held by a stalled issuance");
            assert!(
                matches!(err, AppError::ProvisioningTimeout { .. }),
                "got {err:?}"
            );
            assert!(
                started.elapsed() < std::time::Duration::from_secs(5),
                "the turn waited {:?}",
                started.elapsed()
            );
            assert_eq!(mock.chat_hits(), 0);
            mock.issuance_knobs().stall(false);
            holder.join().unwrap();
        });
    });
}

/// A retry the gateway refuses at authentication (a relinked account whose
/// secret was mistyped) proves nothing about the issuance it retries: the
/// gateway checks the secret before it looks for the stored response. So the
/// issuance stays pending, and once the secret is right it lands, debited
/// once.
#[test]
fn a_retry_refused_at_authentication_is_kept_until_the_secret_is_right() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig::default());
        with_account(&core);
        mock.issuance_knobs().lose_next(1);
        core.runtime()
            .block_on(core.account_allocate("eidola", DEFAULT_ALLOCATION_CREDITS))
            .expect_err("lost");
        assert_eq!(mock.issuance_debits(), 1);
        core.test_set_issuance_settle_age(std::time::Duration::ZERO);

        // The same account relinked with a secret the gateway refuses.
        mock.issuance_knobs().unauthorized(true);
        assert!(
            core.runtime()
                .block_on(core.recover_pending_issuances("eidola"))
                .expect("recovery")
                .recovered
                .is_empty()
        );
        assert_eq!(
            mock.issuance_requests(),
            2,
            "the retry was sent and refused"
        );

        // The secret corrected: the stored response is what lands.
        mock.issuance_knobs().unauthorized(false);
        let recovered = core
            .runtime()
            .block_on(core.recover_pending_issuances("eidola"))
            .expect("recovery")
            .recovered;
        assert_eq!(recovered.len(), 1, "the paid issuance was not abandoned");
        assert_eq!(mock.issuance_debits(), 1);
        assert_eq!(
            active_credentials(&core),
            vec![(DEFAULT_ALLOCATION_CREDITS, 0)]
        );
    });
}

/// REGRESSION: **the account service's answers are in the Record, a refusal
/// included.** An issuance authorization the account service refused (`400`
/// here) left no row, though it left the machine with the account's
/// credential: the Record kept only completions. It is the transport's now,
/// and every request is in it, with the credential's scheme and never its
/// value.
#[test]
fn a_refused_issuance_authorization_is_in_the_record() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig::default());
        with_account(&core);
        mock.issuance_knobs().refuse_with(Some(400));
        core.runtime()
            .block_on(core.account_allocate("eidola", DEFAULT_ALLOCATION_CREDITS))
            .expect_err("refused");
        let row = core
            .runtime()
            .block_on(core.list_requests(20, 0))
            .expect("requests")
            .into_iter()
            .find(|r| r.method == "POST" && r.path == "/v1/account/credentials")
            .expect("the refused authorization is recorded");
        assert_eq!(row.response_status, Some(400));
        let detail = request_detail(&core, &row.id);
        let body = String::from_utf8(detail.response_body.expect("the refusal's body")).unwrap();
        assert!(body.contains("issuance refused"), "{body}");
        let sent: serde_json::Value =
            serde_json::from_slice(&detail.request_body.expect("what was asked")).unwrap();
        assert!(sent["idempotency_key"].is_string(), "{sent}");
        let headers = detail.request_headers.expect("its headers");
        assert!(headers.contains("\"Basic "), "{headers}");
    });
}

/// A retry refused on state that can change — the balance, the terms in force,
/// or a key the gateway's database still has issuing — proves nothing about
/// an original attempt that stalled before its debit and may still land. So
/// the issuance stays pending through each such refusal, and once the
/// original lands, the stored response is what the next retry recovers,
/// debited once.
#[test]
fn a_retry_refused_while_its_original_may_still_land_is_kept() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig::default());
        with_account(&core);
        mock.issuance_knobs().hold_next(1);
        core.runtime()
            .block_on(core.account_allocate("eidola", DEFAULT_ALLOCATION_CREDITS))
            .expect_err("no answer");
        assert_eq!(mock.issuance_debits(), 0, "the original has not landed");
        core.test_set_issuance_settle_age(std::time::Duration::ZERO);

        for status in [402, 428, 503] {
            mock.issuance_knobs().refuse_with(Some(status));
            let requests = mock.issuance_requests();
            assert!(
                core.runtime()
                    .block_on(core.recover_pending_issuances("eidola"))
                    .expect("recovery")
                    .recovered
                    .is_empty()
            );
            assert_eq!(
                mock.issuance_requests(),
                requests + 1,
                "the retry was sent and refused with {status}"
            );
        }
        mock.issuance_knobs().refuse_with(None);

        // The stalled original reaches its debit.
        mock.land_held_issuances();
        assert_eq!(mock.issuance_debits(), 1);

        let recovered = core
            .runtime()
            .block_on(core.recover_pending_issuances("eidola"))
            .expect("recovery")
            .recovered;
        assert_eq!(recovered.len(), 1, "the paid issuance was not abandoned");
        assert_eq!(mock.issuance_debits(), 1);
        assert_eq!(
            active_credentials(&core),
            vec![(DEFAULT_ALLOCATION_CREDITS, 0)]
        );
    });
}

/// Recovering a stranded hold is an unlinked request and nothing else: it
/// sends nothing to the account surface, although an issuance of the
/// account's is pending and old enough to be asked for again, and it does not
/// wait on the issuance gate a stalled issuance holds.
#[test]
fn recovering_a_stranded_hold_sends_nothing_to_the_account_surface() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkBlockingNoInlineRefund,
            refund: RefundMode::FailFirst(1),
            ..MockConfig::default()
        });
        with_account(&core);
        core.runtime()
            .block_on(core.chat("How do tides work?".into(), MODEL.into(), None))
            .expect("the turn answers though its hold did not settle");
        assert_eq!(
            core.runtime()
                .block_on(core.wallet_spending_credentials("eidola"))
                .expect("wallet")
                .len(),
            1
        );

        core.test_set_issuance_timeouts(
            std::time::Duration::from_secs(10),
            std::time::Duration::from_millis(400),
        );
        core.test_set_issuance_settle_age(std::time::Duration::ZERO);
        mock.issuance_knobs().stall(true);
        let mut rx = core.subscribe_changes();
        std::thread::scope(|scope| {
            let requests = mock.issuance_requests();
            let holder = scope.spawn(|| {
                let _ = core
                    .runtime()
                    .block_on(core.account_allocate("eidola", DEFAULT_ALLOCATION_CREDITS));
            });
            while mock.issuance_requests() == requests {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            let recovered = core
                .runtime()
                .block_on(core.recover_spending_credentials("eidola"))
                .expect("the issuance gate is not this recovery's to wait on");
            assert_eq!(recovered.len(), 1, "the hold was settled");
            mock.issuance_knobs().stall(false);
            holder.join().unwrap();
        });
        assert!(drain(&mut rx).contains(&Change::Wallet(
            eidola_app_core::EIDOLA_BACKEND_ID.to_string()
        )));

        // The stalled issuance is now pending and old enough to retry.
        let requests = mock.issuance_requests();
        assert!(
            core.runtime()
                .block_on(core.recover_spending_credentials("eidola"))
                .expect("recovery")
                .is_empty()
        );
        assert_eq!(
            mock.issuance_requests(),
            requests,
            "spend recovery asked the account surface for an issuance"
        );
    });
}

/// A hold left `spending` by a turn that is over is asked for again before
/// anything is converted for the next request: the wallet's own value pays,
/// and no issuance is made beside the spend.
#[test]
fn a_stranded_hold_is_asked_for_again_before_anything_is_converted() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkBlockingNoInlineRefund,
            refund: RefundMode::FailFirst(1),
            ..MockConfig::default()
        });
        with_account(&core);
        core.runtime()
            .block_on(core.chat("How do tides work?".into(), MODEL.into(), None))
            .expect("the turn answers though its hold did not settle");
        assert_eq!(mock.issuance_debits(), 1);
        assert_eq!(
            core.runtime()
                .block_on(core.wallet_spending_credentials("eidola"))
                .expect("wallet")
                .len(),
            1,
            "the wallet's only credential is stranded"
        );

        core.runtime()
            .block_on(core.chat("And the moon?".into(), MODEL.into(), None))
            .expect("the next turn is paid from the recovered hold");
        assert_eq!(
            mock.issuance_debits(),
            1,
            "a second credential was converted beside a recoverable hold"
        );
    });
}

/// A request that waits on a stranded hold asks for it again while there is
/// still time for the answer: a refund that became final during the wait
/// pays the waiting turn, rather than settling just after it gave up.
#[test]
fn a_waiting_request_asks_again_in_time_for_the_answer() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkBlockingNoInlineRefund,
            refund: RefundMode::ProvisionalFirst(2),
            // Nothing more can be converted for the second request.
            balance: 0,
            ..MockConfig::default()
        });
        with_account(&core);
        core.runtime()
            .block_on(core.account_allocate("eidola", DEFAULT_ALLOCATION_CREDITS))
            .expect("the wallet's one credential");
        core.runtime()
            .block_on(core.chat("hello".into(), MODEL.into(), None))
            .expect("the answer arrives; only its settlement waits");
        assert_eq!(mock.refund_hits(), 1, "answered provisionally");

        core.test_set_issuance_timeouts(
            std::time::Duration::from_secs(10),
            std::time::Duration::from_secs(2),
        );
        // Asked at once (still provisional), then again inside the wait
        core.runtime()
            .block_on(core.chat("and again".into(), MODEL.into(), None))
            .expect("the hold settled in time to pay the waiting turn");
        // (final by then); the fourth ask is the second turn's own settlement.
        assert_eq!(mock.refund_hits(), 4);
        assert_eq!(mock.issuance_debits(), 1);
    });
}

/// The long-lived process asks again for a stranded hold on its own, at a
/// time no request decides, and sends nothing for a backend turned off.
#[test]
fn the_long_lived_process_asks_again_for_a_stranded_hold() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkBlockingNoInlineRefund,
            refund: RefundMode::FailFirst(1),
            ..MockConfig::default()
        });
        with_account(&core);
        core.runtime()
            .block_on(core.chat("How do tides work?".into(), MODEL.into(), None))
            .expect("the turn answers though its hold did not settle");
        let spending = |core: &AppCore| {
            core.runtime()
                .block_on(core.wallet_spending_credentials("eidola"))
                .expect("wallet")
                .len()
        };
        assert_eq!(spending(&core), 1);
        let asked = mock.refund_hits();

        core.runtime()
            .block_on(core.set_backend_enabled("eidola".into(), false))
            .expect("disable");
        core.test_set_provision_interval(
            std::time::Duration::from_millis(200),
            std::time::Duration::from_millis(300),
        );
        core.start_credential_provisioner();
        std::thread::sleep(std::time::Duration::from_millis(1200));
        assert_eq!(mock.refund_hits(), asked, "a disabled backend was asked");
        assert_eq!(spending(&core), 1);

        core.runtime()
            .block_on(core.set_backend_enabled("eidola".into(), true))
            .expect("enable");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while spending(&core) > 0 && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert_eq!(spending(&core), 0, "nothing asked again for the hold");
    });
}

/// A turn retried after its conversion's answer was lost converts nothing
/// new and sends nothing to the account surface: the pending issuance may
/// already have been paid for, so the turn is refused, however old the
/// pending issuance is, until the issuance's own doors have asked for it
/// again. One debit, however many attempts.
#[test]
fn a_turn_retried_after_a_lost_conversion_never_converts_again() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig::default());
        with_account(&core);
        mock.issuance_knobs().lose_next(1);
        core.runtime()
            .block_on(core.chat("hi".into(), MODEL.into(), None))
            .expect_err("the conversion's answer never arrived");
        assert_eq!(mock.issuance_debits(), 1);

        core.test_set_issuance_settle_age(std::time::Duration::ZERO);
        for _ in 0..3 {
            let err = core
                .runtime()
                .block_on(core.chat("hi".into(), MODEL.into(), None))
                .expect_err("nothing is converted beside an unresolved issuance");
            assert!(
                matches!(err, AppError::ProvisioningTimeout { .. }),
                "got {err:?}"
            );
        }
        assert_eq!(
            mock.issuance_requests(),
            1,
            "a retried turn converted again, or re-sent the pending issuance"
        );

        let recovery = core
            .runtime()
            .block_on(core.recover_pending_issuances("eidola"))
            .expect("recovery");
        assert_eq!(recovery.recovered.len(), 1);
        core.runtime()
            .block_on(core.chat("hi".into(), MODEL.into(), None))
            .expect("the recovered credential pays the turn");
        assert_eq!(mock.issuance_requests(), 2);
        assert_eq!(mock.issuance_debits(), 1, "the account was debited once");
    });
}

/// A request that has just asked for a stranded hold sends nothing
/// account-authenticated after it: with the hold still provisional and an
/// issuance pending and old enough to retry, the request is refused without
/// the retry, which stays with the provisioner and the explicit doors.
#[test]
fn a_request_never_retries_an_issuance_beside_a_spend_recovery() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkBlockingNoInlineRefund,
            refund: RefundMode::ProvisionalFirst(u64::MAX),
            ..MockConfig::default()
        });
        with_account(&core);
        let allocate = |core: &AppCore| {
            core.runtime()
                .block_on(core.account_allocate("eidola", DEFAULT_ALLOCATION_CREDITS))
        };
        allocate(&core).expect("the wallet's one credential");
        core.runtime()
            .block_on(core.chat("hello".into(), MODEL.into(), None))
            .expect("the answer arrives; only its settlement waits");
        mock.issuance_knobs().lose_next(1);
        allocate(&core).expect_err("lost");
        core.test_set_issuance_settle_age(std::time::Duration::ZERO);
        core.test_set_issuance_timeouts(
            std::time::Duration::from_secs(10),
            std::time::Duration::from_millis(600),
        );

        let (asked, requests) = (mock.refund_hits(), mock.issuance_requests());
        let err = core
            .runtime()
            .block_on(core.chat("and again".into(), MODEL.into(), None))
            .expect_err("the hold is provisional and nothing may be converted");
        assert!(
            matches!(err, AppError::ProvisioningTimeout { .. }),
            "got {err:?}"
        );
        assert!(
            mock.refund_hits() > asked,
            "the stranded hold was asked for"
        );
        assert_eq!(
            mock.issuance_requests(),
            requests,
            "an issuance retry followed the recovery of a spend"
        );
    });
}

/// A pending issuance blocks conversion, not payment: a request made while
/// another turn is flying with the wallet's only credential still waits for
/// that turn's refund and is paid by it.
#[test]
fn a_pending_issuance_does_not_stop_a_request_waiting_for_a_refund() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat_delay_ms: 600,
            ..MockConfig::default()
        });
        with_account(&core);
        let allocate = |core: &AppCore| {
            core.runtime()
                .block_on(core.account_allocate("eidola", DEFAULT_ALLOCATION_CREDITS))
        };
        allocate(&core).expect("the wallet's one credential");
        mock.issuance_knobs().lose_next(1);
        allocate(&core).expect_err("lost");
        let requests = mock.issuance_requests();

        std::thread::scope(|scope| {
            let first = scope.spawn(|| {
                core.runtime()
                    .block_on(core.chat("first".into(), MODEL.into(), None))
            });
            while mock.chat_hits() == 0 {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            core.runtime()
                .block_on(core.chat("second".into(), MODEL.into(), None))
                .expect("paid by the first turn's refund");
            first.join().unwrap().expect("the first turn");
        });
        assert_eq!(mock.chat_hits(), 2);
        assert_eq!(mock.issuance_requests(), requests, "nothing was converted");
    });
}

/// How many requests are waiting outside the spend gate now.
fn waiting_now(core: &AppCore) -> u64 {
    core.runtime()
        .block_on(core.wallet_funding_timings("eidola"))
        .expect("funding timings")
        .waiting_now
}

/// Poll `done` until it holds, failing the test after 20 s.
fn until(what: &str, done: impl Fn() -> bool) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while !done() {
        assert!(std::time::Instant::now() < deadline, "never: {what}");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

/// Which of `prompts` each completion request carried, in arrival order.
fn upstream_order(mock: &MockServer, prompts: &[&str]) -> Vec<String> {
    mock.chat_bodies()
        .iter()
        .map(|body| {
            let text = body.to_string();
            prompts
                .iter()
                .find(|p| text.contains(*p))
                .map_or_else(|| "?".to_string(), |p| (*p).to_string())
        })
        .collect()
}

fn assert_no_input_presented_twice(mock: &MockServer) {
    let nullifiers: Vec<String> = mock.chat_nullifiers().into_iter().flatten().collect();
    let distinct: std::collections::HashSet<&String> = nullifiers.iter().collect();
    assert_eq!(
        distinct.len(),
        nullifiers.len(),
        "an input was presented twice"
    );
}

/// **A request the wallet can pay is not queued behind one waiting for a
/// refund.** The wallet's one large credential is in flight, and a long
/// request no other credential can pay waits for its refund (nothing can be
/// converted: the account is empty). A short request arriving meanwhile is
/// paid at once by a small credential the long one cannot use: the waiting
/// request does not hold the spend gate while it waits.
#[test]
fn a_request_the_wallet_can_pay_is_not_queued_behind_one_waiting_for_a_refund() {
    run(|| {
        // Every answer is held until the test lets them go, so the first
        // turn's refund cannot come back before the short request is paid.
        let answers = chat_harness::StreamHold::default();
        let (mock, core, _dir) = setup(MockConfig {
            balance: 0,
            chat: ChatBehavior::StreamingHeld,
            stream_hold: answers.clone(),
            ..MockConfig::default()
        });
        with_account(&core);
        let allocate = |credits: i64| {
            core.runtime()
                .block_on(core.account_allocate("eidola", credits))
                .expect("an allocation");
        };
        allocate(DEFAULT_ALLOCATION_CREDITS);
        let long_prompt = format!("zq-long {}", "lorem ipsum ".repeat(4_000));
        let first_done = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|scope| {
            let _release = answers.release_on_drop();
            let first = scope.spawn(|| {
                let result =
                    core.runtime()
                        .block_on(core.chat("zq-short".into(), MODEL.into(), None));
                first_done.store(true, std::sync::atomic::Ordering::SeqCst);
                result
            });
            until("the first turn reaches the upstream", || {
                mock.chat_hits() == 1
            });
            // A credential that pays exactly a short turn's hold.
            let short_hold = mock.chat_charges()[0].expect("a hold") as i64;
            allocate(short_hold);
            let long = scope.spawn(|| {
                core.runtime()
                    .block_on(core.chat(long_prompt.clone(), MODEL.into(), None))
            });
            until("the long turn waits", || waiting_now(&core) == 1);
            let short = scope.spawn(|| {
                core.runtime()
                    .block_on(core.chat("zq-short".into(), MODEL.into(), None))
            });
            until("a second request reaches the upstream", || {
                mock.chat_hits() == 2
            });
            assert!(
                !first_done.load(std::sync::atomic::Ordering::SeqCst),
                "the short turn waited for the refund the long one waits for"
            );
            assert_eq!(
                upstream_order(&mock, &["zq-short", "zq-long"]),
                ["zq-short", "zq-short"]
            );
            answers.release();
            short.join().unwrap().expect("the short turn");
            first.join().unwrap().expect("the first turn");
            long.join()
                .unwrap()
                .expect("the long turn, paid by the refund");
        });
        let holds: Vec<i64> = mock
            .chat_charges()
            .into_iter()
            .map(|c| c.expect("a hold") as i64)
            .collect();
        assert!(holds[2] > holds[1], "the long turn's hold is the larger");
        assert_no_input_presented_twice(&mock);
        assert!(spending_credentials(&core).is_empty());
    });
}

/// **A wallet change pays the waiter it can pay, while an older one still
/// waits.** The wallet's one large credential is in flight and nothing can be
/// converted. A long request waits for its refund, and behind it a short
/// one. A small credential landing meanwhile cannot pay the long request,
/// which looks first, but wakes the short one, which it pays at once —
/// before the refund either was waiting for.
#[test]
fn a_wallet_change_pays_the_waiter_it_can_while_an_older_one_waits() {
    run(|| {
        // Every answer is held until the test lets them go, so the first
        // turn's refund cannot come back before the short request is paid.
        let answers = chat_harness::StreamHold::default();
        let (mock, core, _dir) = setup(MockConfig {
            balance: 0,
            chat: ChatBehavior::StreamingHeld,
            stream_hold: answers.clone(),
            ..MockConfig::default()
        });
        with_account(&core);
        let allocate = |credits: i64| {
            core.runtime()
                .block_on(core.account_allocate("eidola", credits))
                .expect("an allocation");
        };
        allocate(DEFAULT_ALLOCATION_CREDITS);
        let long_prompt = format!("zq-long {}", "lorem ipsum ".repeat(4_000));
        let first_done = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|scope| {
            let _release = answers.release_on_drop();
            let first = scope.spawn(|| {
                let result =
                    core.runtime()
                        .block_on(core.chat("zq-short".into(), MODEL.into(), None));
                first_done.store(true, std::sync::atomic::Ordering::SeqCst);
                result
            });
            until("the first turn reaches the upstream", || {
                mock.chat_hits() == 1
            });
            let short_hold = mock.chat_charges()[0].expect("a hold") as i64;
            let long = scope.spawn(|| {
                core.runtime()
                    .block_on(core.chat(long_prompt.clone(), MODEL.into(), None))
            });
            until("the long turn waits", || waiting_now(&core) == 1);
            let short = scope.spawn(|| {
                core.runtime()
                    .block_on(core.chat("zq-short".into(), MODEL.into(), None))
            });
            until("both wait", || waiting_now(&core) == 2);
            allocate(short_hold);
            until("a second request reaches the upstream", || {
                mock.chat_hits() == 2
            });
            assert!(
                !first_done.load(std::sync::atomic::Ordering::SeqCst),
                "the short turn was paid only once the refund came back"
            );
            assert_eq!(
                upstream_order(&mock, &["zq-short", "zq-long"]),
                ["zq-short", "zq-short"]
            );
            answers.release();
            short.join().unwrap().expect("the short turn");
            first.join().unwrap().expect("the first turn");
            long.join()
                .unwrap()
                .expect("the long turn, paid by the refund");
        });
        assert_no_input_presented_twice(&mock);
        assert!(spending_credentials(&core).is_empty());
    });
}

/// **Two requests waiting for one refund: the older is paid by it.** The
/// wallet's one credential is in flight and nothing can be converted. Two
/// requests wait, one after the other; the refund's successor pays the one
/// that arrived first, and the other then waits for that one's refund.
#[test]
fn two_requests_waiting_for_one_refund_are_paid_in_arrival_order() {
    run(|| {
        // Every answer is held until both wait.
        let answers = chat_harness::StreamHold::default();
        let (mock, core, _dir) = setup(MockConfig {
            balance: 0,
            chat: ChatBehavior::StreamingHeld,
            stream_hold: answers.clone(),
            ..MockConfig::default()
        });
        with_account(&core);
        core.runtime()
            .block_on(core.account_allocate("eidola", DEFAULT_ALLOCATION_CREDITS))
            .expect("the wallet's one credential");
        let chat = |prompt: &str| {
            core.runtime()
                .block_on(core.chat(prompt.into(), MODEL.into(), None))
        };
        std::thread::scope(|scope| {
            let _release = answers.release_on_drop();
            let first = scope.spawn(|| chat("zq-turn-one"));
            until("the first turn reaches the upstream", || {
                mock.chat_hits() == 1
            });
            let second = scope.spawn(|| chat("zq-turn-two"));
            until("the second turn waits", || waiting_now(&core) == 1);
            let third = scope.spawn(|| chat("zq-turn-three"));
            until("both wait", || waiting_now(&core) == 2);
            answers.release();
            first.join().unwrap().expect("the first turn");
            second.join().unwrap().expect("the second turn");
            third.join().unwrap().expect("the third turn");
        });
        assert_eq!(
            upstream_order(&mock, &["zq-turn-one", "zq-turn-two", "zq-turn-three"]),
            ["zq-turn-one", "zq-turn-two", "zq-turn-three"]
        );
        assert_no_input_presented_twice(&mock);
        assert_eq!(mock.issuance_requests(), 1, "nothing was converted");
        assert!(spending_credentials(&core).is_empty());
    });
}

/// **A request given up while it waits leaves nothing behind**: no place in
/// line, no input taken, nobody held back. It waits behind an older request
/// for a refund, is given up, and the older one and the next request are
/// paid by the refunds it was waiting for. Its wait still counts in the
/// timings, though it never came back in.
#[test]
fn a_request_given_up_while_waiting_leaves_nothing_behind() {
    run(|| {
        // Every answer is held until the test lets them go, so the older
        // request is still waiting whenever the test looks.
        let answers = chat_harness::StreamHold::default();
        let (mock, core, _dir) = setup(MockConfig {
            balance: 0,
            chat: ChatBehavior::StreamingHeld,
            stream_hold: answers.clone(),
            ..MockConfig::default()
        });
        with_account(&core);
        core.runtime()
            .block_on(core.account_allocate("eidola", DEFAULT_ALLOCATION_CREDITS))
            .expect("the wallet's one credential");
        std::thread::scope(|scope| {
            let _release = answers.release_on_drop();
            let first = scope.spawn(|| {
                core.runtime()
                    .block_on(core.chat("zq-turn-one".into(), MODEL.into(), None))
            });
            until("the first turn reaches the upstream", || {
                mock.chat_hits() == 1
            });
            let hold = mock.chat_charges()[0].expect("a hold");
            let older = scope.spawn(|| {
                core.runtime()
                    .block_on(core.chat("zq-turn-older".into(), MODEL.into(), None))
            });
            until("the older turn waits", || waiting_now(&core) == 1);
            let (give_up, given_up_now) = tokio::sync::oneshot::channel::<()>();
            let core_ref = &core;
            let given_up = scope.spawn(move || {
                core_ref
                    .runtime()
                    .block_on(core_ref.test_hold_until("eidola", hold, async {
                        let _ = given_up_now.await;
                    }))
            });
            // Given up only once it waits outside the gate, behind the older.
            until("the younger one waits too", || waiting_now(&core) == 2);
            let waited_before = core
                .runtime()
                .block_on(core.wallet_funding_timings("eidola"))
                .expect("funding timings")
                .waiting;
            give_up.send(()).expect("the hold is still asked for");
            let given_up = given_up.join().unwrap();
            assert!(
                given_up.is_none(),
                "it waited, and was given up: {given_up:?}"
            );
            // Its wait counts, though it never came back in. The older one,
            // still waiting for the first turn's refund, has recorded nothing.
            let waited = core
                .runtime()
                .block_on(core.wallet_funding_timings("eidola"))
                .expect("funding timings")
                .waiting;
            assert_eq!(waited_before.count, 0, "{waited_before:?}");
            assert_eq!(waited.count, 1, "{waited:?}");
            answers.release();
            older
                .join()
                .unwrap()
                .expect("the older turn, paid by the first's refund");
            let next = core.runtime().block_on(async {
                tokio::time::timeout(
                    std::time::Duration::from_secs(15),
                    core.chat("zq-turn-next".into(), MODEL.into(), None),
                )
                .await
            });
            next.expect("nothing held the next request back")
                .expect("the next turn, paid by the refund");
            first.join().unwrap().expect("the first turn");
        });
        // Nor is anyone held back on the account side: a hold just past what
        // the wallet holds reaches the account, and is told it cannot be paid.
        let over = active_balances(&core)
            .into_iter()
            .max()
            .expect("a credential") as u128
            + 1;
        let verdict = core.runtime().block_on(core.test_hold_within(
            "eidola",
            over,
            std::time::Duration::from_secs(10),
        ));
        assert!(
            matches!(verdict, Some(Err(AppError::InsufficientBalance { .. }))),
            "got {verdict:?}"
        );
        assert_eq!(mock.chat_hits(), 3);
        assert_eq!(waiting_now(&core), 0, "nobody is counted as waiting");
        assert_no_input_presented_twice(&mock);
        assert!(spending_credentials(&core).is_empty());
    });
}

/// **A conversion pending across a restart still converts nothing**, and a
/// request that a refund in flight can pay still waits for it. The new
/// process knows the pending conversion's age from the profile alone.
#[test]
fn after_a_restart_a_pending_conversion_still_blocks_conversion_not_payment() {
    run(|| {
        // The upstream runs on a runtime of its own so it outlives the core.
        let mock_rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("mock runtime");
        // Every answer is held until the second turn waits.
        let answers = chat_harness::StreamHold::default();
        let config = MockConfig {
            chat: ChatBehavior::StreamingHeld,
            stream_hold: answers.clone(),
            ..MockConfig::default()
        };
        let mock = mock_rt.block_on(chat_harness::start(config.clone()));
        let (_unused, core, dir) = setup(config);
        core.runtime()
            .block_on(core.set_base_url("eidola", mock.base_url.clone()))
            .expect("point at the lasting upstream");
        with_account(&core);
        let allocate = |core: &AppCore| {
            core.runtime()
                .block_on(core.account_allocate("eidola", DEFAULT_ALLOCATION_CREDITS))
        };
        allocate(&core).expect("the wallet's one credential");
        mock.issuance_knobs().lose_next(1);
        allocate(&core).expect_err("lost");
        drop(core);

        let core = chat_harness::reopen_core(&dir, &mock.base_url);
        let timings = core
            .runtime()
            .block_on(core.wallet_funding_timings("eidola"))
            .expect("timings");
        assert!(
            timings.oldest_pending_issuance_ms.is_some(),
            "the pending conversion is seen after the restart: {timings:?}"
        );
        assert_eq!(timings.waiting_now, 0);
        let requests = mock.issuance_requests();
        std::thread::scope(|scope| {
            let _release = answers.release_on_drop();
            let first = scope.spawn(|| {
                core.runtime()
                    .block_on(core.chat("zq-turn-one".into(), MODEL.into(), None))
            });
            until("the first turn reaches the upstream", || {
                mock.chat_hits() == 1
            });
            let second = scope.spawn(|| {
                core.runtime()
                    .block_on(core.chat("zq-turn-two".into(), MODEL.into(), None))
            });
            until("the second turn waits", || waiting_now(&core) == 1);
            answers.release();
            second
                .join()
                .unwrap()
                .expect("paid by the first turn's refund");
            first.join().unwrap().expect("the first turn");
        });
        assert_eq!(mock.chat_hits(), 2);
        assert_eq!(
            mock.issuance_requests(),
            requests,
            "nothing was converted or asked for again"
        );
        let timings = core
            .runtime()
            .block_on(core.wallet_funding_timings("eidola"))
            .expect("timings");
        assert_eq!(timings.waiting.count, 1, "{timings:?}");
        assert_eq!(timings.queued.count, 2, "{timings:?}");
        assert_eq!(timings.proof.count, 2, "{timings:?}");
    });
}

/// **A wallet change never moves the account side of a wait.** A request
/// waiting for a refund, with nothing convertible, reads the account balance
/// one poll interval after each of its looks ends, as it did when it held the
/// gate throughout its wait. Wallet changes during the wait (credentials
/// landing, many while each slow read is out) wake it, and bring no balance
/// read forward; nor does a younger request waiting behind it read the
/// balance until it is paid. Each read starts a whole read and a poll
/// interval after the one before, but for the one where the younger request
/// takes the account side over from the older as it is paid: that follows at
/// once, as it followed the older one's release of the gate.
#[test]
fn wallet_changes_never_move_the_account_reads_of_a_wait() {
    run(|| {
        let read_takes = std::time::Duration::from_millis(300);
        // Every answer is held until the wait has read the balance a few
        // times, however slowly the machine runs.
        let answers = chat_harness::StreamHold::default();
        let (mock, core, _dir) = setup(MockConfig {
            balance: 1,
            balances_delay: read_takes,
            chat: ChatBehavior::StreamingHeld,
            stream_hold: answers.clone(),
            ..MockConfig::default()
        });
        with_account(&core);
        let allocate = |credits: i64| {
            core.runtime()
                .block_on(core.account_allocate("eidola", credits))
                .expect("an allocation")
        };
        allocate(DEFAULT_ALLOCATION_CREDITS);
        let reads_before = std::thread::scope(|scope| {
            let _release = answers.release_on_drop();
            let first = scope.spawn(|| {
                core.runtime()
                    .block_on(core.chat("zq-turn-one".into(), MODEL.into(), None))
            });
            until("the first turn reaches the upstream", || {
                mock.chat_hits() == 1
            });
            let reads_before = mock.balance_reads().len();
            let second = scope.spawn(|| {
                core.runtime()
                    .block_on(core.chat("zq-turn-two".into(), MODEL.into(), None))
            });
            until("the second turn waits", || waiting_now(&core) == 1);
            let third = scope.spawn(|| {
                core.runtime()
                    .block_on(core.chat("zq-turn-three".into(), MODEL.into(), None))
            });
            until("both wait", || waiting_now(&core) == 2);
            // Credentials too small to pay either land while they wait.
            for _ in 0..30 {
                std::thread::sleep(std::time::Duration::from_millis(40));
                allocate(1);
            }
            until("the wait reads the balance a few times", || {
                mock.balance_reads().len() >= reads_before + 3
            });
            answers.release();
            first.join().unwrap().expect("the first turn");
            second
                .join()
                .unwrap()
                .expect("paid by the first turn's refund");
            third
                .join()
                .unwrap()
                .expect("paid by the second turn's refund");
            reads_before
        });
        let reads = &mock.balance_reads()[reads_before..];
        assert!(
            reads.len() >= 3,
            "the wait read the balance {} times",
            reads.len()
        );
        let floor = read_takes + std::time::Duration::from_millis(90);
        let gaps: Vec<std::time::Duration> = reads.windows(2).map(|r| r[1] - r[0]).collect();
        assert!(
            gaps.iter()
                .all(|gap| *gap >= read_takes - std::time::Duration::from_millis(20)),
            "two balance reads at once: {gaps:?}"
        );
        assert!(
            gaps.iter().filter(|gap| **gap < floor).count() <= 1,
            "a wallet change brought a balance read forward: {gaps:?}"
        );
    });
}

/// **No input is ever chosen twice**, however many requests contend for a
/// wallet at once: requests paid at once, requests waiting outside the gate
/// for refunds and coming back, and requests converting. Across several
/// wallets and accounts, every request presented inputs no other request
/// presented, each either paid or refused with a funding error, and nothing
/// is left in flight.
#[test]
fn concurrent_requests_never_choose_one_input_twice() {
    for (seed, balance) in [(1u64, 0), (2, 0), (3, 5_000_000), (4, 0)] {
        run(move || {
            let (mock, core, _dir) = setup(MockConfig {
                balance,
                chat_delay_ms: 120,
                ..MockConfig::default()
            });
            with_account(&core);
            // A small deterministic generator: the wallet's credentials,
            // in a different mix each run.
            let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut next = || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            };
            let sizes = [1_000, 30_000, 120_000, 400_000, DEFAULT_ALLOCATION_CREDITS];
            for _ in 0..4 {
                let credits = sizes[(next() % sizes.len() as u64) as usize];
                core.runtime()
                    .block_on(core.account_allocate("eidola", credits))
                    .expect("an allocation");
            }
            let prompts: Vec<String> = (0..10)
                .map(|i| format!("request {i} {}", "word ".repeat((next() % 400) as usize)))
                .collect();
            let results: Vec<Result<_, AppError>> = std::thread::scope(|scope| {
                let turns: Vec<_> = prompts
                    .iter()
                    .map(|prompt| {
                        let core = &core;
                        scope.spawn(move || {
                            core.runtime()
                                .block_on(core.chat(prompt.clone(), MODEL.into(), None))
                        })
                    })
                    .collect();
                turns.into_iter().map(|t| t.join().unwrap()).collect()
            });
            for result in &results {
                match result {
                    Ok(_)
                    | Err(AppError::InsufficientBalance { .. })
                    | Err(AppError::ProvisioningTimeout { .. }) => {}
                    Err(e) => panic!("seed {seed}: {e:?}"),
                }
            }
            assert!(
                results.iter().any(Result::is_ok),
                "seed {seed}: nothing was paid"
            );
            assert_no_input_presented_twice(&mock);
            assert_eq!(mock.hold_mismatches(), 0);
            assert!(spending_credentials(&core).is_empty(), "seed {seed}");
            assert_eq!(waiting_now(&core), 0);
        });
    }
}

/// The explicit door follows the same rule: repeated after a lost answer, it
/// recovers the conversion already made and converts nothing new in that
/// call.
#[test]
fn an_explicit_conversion_repeated_after_a_lost_answer_recovers_it_instead() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig::default());
        with_account(&core);
        mock.issuance_knobs().lose_next(1);
        let allocate = |core: &AppCore| {
            core.runtime()
                .block_on(core.account_allocate("eidola", DEFAULT_ALLOCATION_CREDITS))
        };
        allocate(&core).expect_err("lost");
        let err = allocate(&core).expect_err("unresolved");
        assert!(
            matches!(err, AppError::ProvisioningTimeout { .. }),
            "got {err:?}"
        );
        assert_eq!(mock.issuance_requests(), 1);

        core.test_set_issuance_settle_age(std::time::Duration::ZERO);
        let err = allocate(&core).expect_err("recovered, nothing new converted");
        assert!(matches!(err, AppError::Credential { .. }), "got {err:?}");
        assert_eq!(mock.issuance_debits(), 1);
        assert_eq!(
            active_credentials(&core),
            vec![(DEFAULT_ALLOCATION_CREDITS, 0)]
        );

        allocate(&core).expect("with nothing pending, the door converts");
        assert_eq!(mock.issuance_debits(), 2);
    });
}

/// A first attempt answered with a status the gateway's issuance path never
/// gives proves nothing about a debit, so the issuance stays pending and is
/// asked for again.
#[test]
fn a_first_attempt_refused_by_something_else_stays_pending() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig::default());
        with_account(&core);
        mock.issuance_knobs().refuse_with(Some(404));
        core.runtime()
            .block_on(core.account_allocate("eidola", DEFAULT_ALLOCATION_CREDITS))
            .expect_err("refused");
        mock.issuance_knobs().refuse_with(None);
        core.test_set_issuance_settle_age(std::time::Duration::ZERO);
        let recovery = core
            .runtime()
            .block_on(core.recover_pending_issuances("eidola"))
            .expect("recovery");
        assert_eq!(recovery.recovered.len(), 1, "the issuance was abandoned");
    });
}

/// The provisioner issues only under a key the client's calendar and epoch
/// record accept: a server that lists a second key for an epoch the client
/// already holds a key for is refused before anything is debited, in the
/// background as at every other door.
#[test]
fn the_provisioner_never_issues_under_a_refused_key() {
    run(|| {
        let config = MockConfig::default();
        let swap = config.key_swap.clone();
        let (mock, core, _dir) = setup(config);
        spend_from_a_small_credential(&core, 100_000);
        swap.swap();
        let err = core
            .runtime()
            .block_on(core.test_provision_once("eidola"))
            .expect_err("a second key for the epoch is refused");
        assert!(
            matches!(
                err,
                AppError::IssuerKeyRefused {
                    refusal: IssuerKeyRefusal::SecondKeyForEpoch { .. }
                }
            ),
            "got {err:?}"
        );
        assert_eq!(mock.issuance_debits(), 1, "nothing was issued under it");
    });
}

/// A pending issuance is asked for again under the key it was made under,
/// even once the epoch has moved and the server lists another key as current:
/// the stored response answers it, whatever is current now. (Recovery stops
/// at the key's spend deadline, inside the server's retention of the stored
/// response.)
#[test]
fn a_pending_issuance_is_retried_under_its_own_key_after_the_epoch_moves() {
    run(|| {
        let config = MockConfig::default();
        let swap = config.key_swap.clone();
        let deadline = config.key_deadline.clone();
        let (mock, core, _dir) = setup(config);
        with_account(&core);
        // Twenty-minute epochs, the current one ending in three seconds.
        let (boundary, _) = deadline.issuing_ends_in(&core, 3, 20 * 60, false);
        mock.issuance_knobs().lose_next(1);
        core.runtime()
            .block_on(core.account_allocate("eidola", DEFAULT_ALLOCATION_CREDITS))
            .expect_err("lost");

        sleep_past_unix_secs(boundary);
        // The next epoch, honestly under a key of its own.
        swap.swap();
        core.test_set_issuance_settle_age(std::time::Duration::ZERO);
        let recovered = core
            .runtime()
            .block_on(core.recover_pending_issuances("eidola"))
            .expect("recovery")
            .recovered;
        assert_eq!(
            recovered.len(),
            1,
            "a retry naming the new key would not match what was stored"
        );
        assert_eq!(mock.issuance_debits(), 1);
    });
}

// ===========================================================================
// Hash-keyed models: an Eidola model reference (`tag`, `tag@sha256:<hex>`,
// `sha256:<hex>`) is matched against the catalog as the gateway resolves it,
// and every request of a turn names the weights the turn resolved to.
// ===========================================================================

const HASH_1: &str = "1111111111111111111111111111111111111111111111111111111111111111";
const HASH_2: &str = "2222222222222222222222222222222222222222222222222222222222222222";

/// A followed tag is pinned to the hash the catalog gives it when the turn
/// starts, on **every** request of the turn — the tool round and the answer
/// after it — so a release moving the tag mid-turn cannot split one turn
/// across two sets of weights. Each action records the hash it came from;
/// the selection itself stays the tag.
#[test]
fn every_round_of_a_turn_names_the_hash_its_tag_resolved_to() {
    run(|| {
        let script = chat_harness::tool_script();
        let config = MockConfig {
            chat: ChatBehavior::ToolScript,
            tool_script: script.clone(),
            ..MockConfig::default()
        };
        *config.published_sha256.lock().unwrap() = Some(HASH_1.to_string());
        let (mock, core, _dir) = setup(config);
        with_account(&core);
        with_echo_tool(&core);

        *script.lock().unwrap() = vec![(TOOL_NAME.to_string(), r#"{"text":"x"}"#.to_string())];
        let result = core
            .runtime()
            .block_on(core.chat("use the tool".into(), MODEL.into(), None))
            .expect("turn");
        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 2, "a tool round and the answer");
        for body in &bodies {
            assert_eq!(body["model"], format!("{MODEL}@sha256:{HASH_1}"));
        }
        assert_eq!(result.model, MODEL, "the selection stays the tag");
        let actions = core
            .runtime()
            .block_on(core.test_space_actions(result.space_id))
            .expect("actions");
        let paid: Vec<_> = actions
            .iter()
            .filter(|a| matches!(a.action_type.as_str(), "tool_call" | "inference"))
            .collect();
        assert_eq!(paid.len(), 2);
        for action in paid {
            assert_eq!(action.model.as_deref(), Some(MODEL));
            assert_eq!(
                action.model_sha256.as_deref(),
                Some(HASH_1),
                "{}",
                action.action_type
            );
        }
    });
}

/// When a release moves the tag, the next turn follows it, and the record
/// says which weights each answer came from — what the client's "model
/// updated" notice compares. A gateway that publishes no hashes leaves the
/// reference as the tag and records none.
#[test]
fn a_followed_tag_moves_with_the_catalog_and_the_record_says_which_weights_answered() {
    run(|| {
        let config = MockConfig::default();
        let published = config.published_sha256.clone();
        let (mock, core, _dir) = setup(config);
        with_account(&core);

        let first = core
            .runtime()
            .block_on(core.chat("before any hash".into(), MODEL.into(), None))
            .expect("turn 1");
        let space = first.space_id.clone();
        *published.lock().unwrap() = Some(HASH_1.to_string());
        core.runtime()
            .block_on(core.chat(
                "on the first weights".into(),
                MODEL.into(),
                Some(space.clone()),
            ))
            .expect("turn 2");
        *published.lock().unwrap() = Some(HASH_2.to_string());
        core.runtime()
            .block_on(core.chat(
                "after the tag moved".into(),
                MODEL.into(),
                Some(space.clone()),
            ))
            .expect("turn 3");

        let models: Vec<String> = mock
            .chat_bodies()
            .iter()
            .map(|b| b["model"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(
            models,
            [
                MODEL.to_string(),
                format!("{MODEL}@sha256:{HASH_1}"),
                format!("{MODEL}@sha256:{HASH_2}"),
            ]
        );
        let answered: Vec<Option<String>> = core
            .runtime()
            .block_on(core.test_space_actions(space))
            .expect("actions")
            .into_iter()
            .filter(|a| a.action_type == eidola_app_core::ActionType::Inference)
            .map(|a| a.model_sha256)
            .collect();
        assert_eq!(
            answered,
            [None, Some(HASH_1.to_string()), Some(HASH_2.to_string())]
        );
    });
}

/// A pin is stored qualified (`tag@sha256:<hex>@eidola`), matched in the
/// catalog by its hash alone, and sent bare; once the catalog no longer
/// carries those weights it is refused by name before anything is spent,
/// rather than answered by whatever the tag names now.
#[test]
fn a_pin_is_matched_by_its_hash_and_refused_by_name_when_its_weights_are_gone() {
    run(|| {
        let config = MockConfig::default();
        let published = config.published_sha256.clone();
        *published.lock().unwrap() = Some(HASH_1.to_string());
        let (mock, core, _dir) = setup(config);
        with_account(&core);
        let pin = format!("{MODEL}@sha256:{HASH_1}");
        let selection = format!("{pin}@eidola");

        let result = core
            .runtime()
            .block_on(core.chat("pinned".into(), selection.clone(), None))
            .expect("pinned turn");
        assert_eq!(mock.chat_bodies()[0]["model"], pin);
        assert_eq!(
            result.model, selection,
            "a pin's canonical spelling is qualified"
        );

        // The bare spelling of the same pin reaches the same weights.
        core.runtime()
            .block_on(core.chat(
                "bare pin".into(),
                pin.clone(),
                Some(result.space_id.clone()),
            ))
            .expect("bare pinned turn");
        assert_eq!(mock.chat_bodies()[1]["model"], pin);

        *published.lock().unwrap() = Some(HASH_2.to_string());
        match core.runtime().block_on(core.chat(
            "after".into(),
            selection.clone(),
            Some(result.space_id),
        )) {
            Err(AppError::ModelUnavailable { model }) => assert_eq!(model, selection),
            other => panic!("expected ModelUnavailable, got {other:?}"),
        }
        assert_eq!(
            mock.chat_bodies().len(),
            2,
            "nothing was sent for the refused pin"
        );
    });
}

/// **An answer from new weights announces the roster.** A participant's
/// "model updated" notice compares the hash its last answer came from with
/// what the tag names now, and the surfaces that show notices refresh on
/// `Change::Participants` — so the turn whose answer first comes from the new
/// weights is the write that changes the notice, and it says so. The first
/// hash ever recorded and an answer from the same weights again change no
/// notice, and announce nothing.
#[test]
fn an_answer_from_new_weights_announces_the_participants_change() {
    run(|| {
        let config = MockConfig::default();
        let published = config.published_sha256.clone();
        *published.lock().unwrap() = Some(HASH_1.to_string());
        let (_mock, core, _dir) = setup(config);
        with_account(&core);
        let participants_in = |rx: &mut tokio::sync::broadcast::Receiver<ChangeEvent>| {
            drain(rx)
                .into_iter()
                .filter(|c| matches!(c, Change::Participants))
                .count()
        };

        let mut rx = core.subscribe_changes();
        let first = core
            .runtime()
            .block_on(core.chat("first".into(), MODEL.into(), None))
            .expect("turn 1");
        let space = first.space_id.clone();
        assert_eq!(participants_in(&mut rx), 0, "a first hash moves no notice");

        core.runtime()
            .block_on(core.chat("same weights".into(), MODEL.into(), Some(space.clone())))
            .expect("turn 2");
        assert_eq!(
            participants_in(&mut rx),
            0,
            "the same weights again move nothing"
        );

        *published.lock().unwrap() = Some(HASH_2.to_string());
        core.runtime()
            .block_on(core.chat("new weights".into(), MODEL.into(), Some(space.clone())))
            .expect("turn 3");
        assert_eq!(
            participants_in(&mut rx),
            1,
            "the answer from new weights announces the roster once"
        );

        core.runtime()
            .block_on(core.chat("settled".into(), MODEL.into(), Some(space)))
            .expect("turn 4");
        assert_eq!(participants_in(&mut rx), 0);
    });
}

// ---------------------------------------------------------------------------
// Notices, identity and the notice actions, end to end over a fixture catalog
// (a fixture can move a tag and retire weights, which the shipped one does not).
// ---------------------------------------------------------------------------

use eidola_app_core::model_catalog::{CatalogRow, Lifecycle, ModelNotice, WeightsFile};

const FIXTURE_FILES: &[WeightsFile] = &[WeightsFile {
    path: "model.safetensors",
    size: 9,
    sha256: "5555555555555555555555555555555555555555555555555555555555555555",
}];

/// The catalog a client built after a release moved [`MODEL`] from
/// [`HASH_1`] (now deprecated) to [`HASH_2`].
const MOVED_CATALOG: &[CatalogRow] = &[
    CatalogRow {
        sha256: HASH_2,
        tags: &[MODEL],
        name: "Fixture",
        repo: "example/fixture",
        revision: "6666666666666666666666666666666666666666",
        files: FIXTURE_FILES,
        lifecycle: Lifecycle::Current,
    },
    CatalogRow {
        sha256: HASH_1,
        tags: &[],
        name: "Fixture (previous)",
        repo: "example/fixture",
        revision: "7777777777777777777777777777777777777777",
        files: FIXTURE_FILES,
        lifecycle: Lifecycle::Deprecated {
            retire_after: "2099-01-01",
        },
    },
];

/// The participant answering as [`MODEL`] in `space`.
fn answering(core: &AppCore, space: &str) -> eidola_app_core::ParticipantInfo {
    core.runtime()
        .block_on(core.list_space_participants(space.to_string()))
        .expect("participants")
        .into_iter()
        .find(|p| p.model_ref.as_deref() == Some(MODEL))
        .expect("the answering agent")
}

/// A followed tag that moved shows "model updated" after an answer from the
/// earlier weights; dismissing it writes the acknowledgement, announces the
/// roster, and keeps it dismissed; dismissing again is refused as stale.
#[test]
fn a_moved_tags_update_notice_is_shown_and_can_be_dismissed() {
    run(|| {
        let config = MockConfig::default();
        *config.published_sha256.lock().unwrap() = Some(HASH_1.to_string());
        let (_mock, core, _dir) = setup(config);
        with_account(&core);
        core.test_set_model_catalog(MOVED_CATALOG);

        let first = core
            .runtime()
            .block_on(core.chat("on the old weights".into(), MODEL.into(), None))
            .expect("turn");
        let space = first.space_id.clone();
        let agent = answering(&core, &space);
        assert_eq!(
            agent.model_notices,
            vec![ModelNotice::Updated {
                tag: MODEL.into(),
                previous_sha256: HASH_1.into(),
                current_sha256: HASH_2.into(),
            }]
        );

        let mut rx = core.subscribe_changes();
        core.runtime()
            .block_on(core.dismiss_model_update(space.clone(), agent.id.clone()))
            .expect("dismiss");
        assert!(
            drain(&mut rx)
                .iter()
                .any(|c| matches!(c, Change::Participants))
        );
        assert_eq!(answering(&core, &space).model_notices, vec![]);
        match core
            .runtime()
            .block_on(core.dismiss_model_update(space, agent.id))
        {
            Err(AppError::ModelNoticeStale { .. }) => {}
            other => panic!("expected ModelNoticeStale, got {other:?}"),
        }
        assert_eq!(drain(&mut rx), vec![], "a stale dismissal says nothing");
    });
}

/// A pin whose tag has moved is offered the newer weights (and told its own
/// retire); the one-click switch re-pins it to them in this conversation,
/// after which nothing is left to say and a second switch is refused.
#[test]
fn a_pin_whose_tag_moved_can_switch_to_the_newer_weights() {
    run(|| {
        let config = MockConfig::default();
        *config.published_sha256.lock().unwrap() = Some(HASH_1.to_string());
        let (_mock, core, _dir) = setup(config);
        with_account(&core);
        core.test_set_model_catalog(MOVED_CATALOG);
        let first = core
            .runtime()
            .block_on(core.chat("hello".into(), MODEL.into(), None))
            .expect("turn");
        let space = first.space_id.clone();
        let agent = answering(&core, &space);
        let old_pin = format!("{MODEL}@sha256:{HASH_1}@eidola");
        if agent.source == eidola_app_core::ParticipantSource::Referenced {
            core.runtime()
                .block_on(core.set_space_participant_override(
                    space.clone(),
                    agent.id.clone(),
                    eidola_app_core::ParticipantOverride {
                        model_ref: Some(Some(old_pin.clone())),
                        ..Default::default()
                    },
                ))
                .expect("pin");
        } else {
            core.runtime()
                .block_on(core.update_space_participant(
                    agent.id.clone(),
                    eidola_app_core::ParticipantUpdate {
                        label: None,
                        model_ref: Some(Some(old_pin.clone())),
                        system_prompt: None,
                        notify_policy: None,
                        reasoning_effort: None,
                        seed: None,
                    },
                    eidola_app_core::ExpectedScope::Any,
                ))
                .expect("pin");
        }
        let pinned = core
            .runtime()
            .block_on(core.list_space_participants(space.clone()))
            .expect("participants")
            .into_iter()
            .find(|p| p.id == agent.id)
            .unwrap();
        assert_eq!(
            pinned.model_notices,
            vec![
                ModelNotice::NewerAvailable {
                    tag: MODEL.into(),
                    newer_sha256: HASH_2.into(),
                },
                ModelNotice::Retiring {
                    retire_after: "2099-01-01".into(),
                    past: false,
                },
            ]
        );

        let mut rx = core.subscribe_changes();
        let selection = core
            .runtime()
            .block_on(core.switch_to_newer_weights(space.clone(), agent.id.clone()))
            .expect("switch");
        assert_eq!(selection, format!("{MODEL}@sha256:{HASH_2}@eidola"));
        assert_eq!(drain(&mut rx), vec![Change::Participants]);
        let switched = core
            .runtime()
            .block_on(core.list_space_participants(space.clone()))
            .expect("participants")
            .into_iter()
            .find(|p| p.id == agent.id)
            .unwrap();
        assert_eq!(switched.model_ref.as_deref(), Some(selection.as_str()));
        assert_eq!(switched.model_notices, vec![]);
        assert!(matches!(
            core.runtime()
                .block_on(core.switch_to_newer_weights(space, agent.id)),
            Err(AppError::ModelNoticeStale { .. })
        ));
        assert_eq!(drain(&mut rx), vec![], "a stale switch says nothing");
    });
}

/// **A second Eidola gateway on the build's own measurements is described by
/// the catalog as the seeded one is, under its own name; one trusted under
/// other measurements is not.** Added through the registry with only a URL
/// of its own, its pins are spelled `tag@sha256:<hex>@<id>`, a pinned
/// participant there is told of newer weights and switched to the pin *at
/// that gateway*; once the gateway trusts another measurement, the catalog
/// says nothing of it (no pins, no identity, no notices, a switch refused as
/// stale), while its models are still offered from its attested listing and
/// a turn there is still answered.
#[test]
fn a_second_gateway_is_described_by_the_catalog_only_on_the_builds_measurements() {
    run(|| {
        const OTHER: &str = "gateway-2";
        let config = MockConfig::default();
        *config.published_sha256.lock().unwrap() = Some(HASH_1.to_string());
        let (mock, core, _dir) = setup(config);
        with_account(&core);
        chat_harness::add_gateway(&core, OTHER, &mock.base_url);
        core.runtime()
            .block_on(core.set_account_credentials(
                OTHER,
                "00000000-0000-0000-0000-000000000002".into(),
                "mock-secret".into(),
            ))
            .expect("its account");
        core.test_set_model_catalog(MOVED_CATALOG);

        let theirs = core.model_pins(OTHER);
        let ours = core.model_pins("eidola");
        assert!(!theirs.is_empty());
        assert_eq!(
            theirs,
            ours.iter()
                .map(|(tag, pin)| (tag.clone(), pin.replace("@eidola", &format!("@{OTHER}"))))
                .collect::<Vec<_>>(),
            "the same pins, named at the other gateway"
        );
        assert!(
            theirs
                .iter()
                .all(|(_, pin)| pin.ends_with(&format!("@{OTHER}")))
        );
        assert!(core.model_identity(&format!("{MODEL}@{OTHER}")).is_some());

        let old_pin = format!("{MODEL}@sha256:{HASH_1}@{OTHER}");
        let space = core
            .runtime()
            .block_on(core.chat("hello".into(), MODEL.into(), None))
            .expect("turn")
            .space_id;
        let pin_agent = |pin: &str| {
            let agent = the_agent(&core, &space);
            if agent.source == eidola_app_core::ParticipantSource::Referenced {
                core.runtime()
                    .block_on(core.set_space_participant_override(
                        space.clone(),
                        agent.id.clone(),
                        eidola_app_core::ParticipantOverride {
                            model_ref: Some(Some(pin.to_string())),
                            ..Default::default()
                        },
                    ))
                    .expect("pin");
            } else {
                core.runtime()
                    .block_on(core.update_space_participant(
                        agent.id.clone(),
                        eidola_app_core::ParticipantUpdate {
                            label: None,
                            model_ref: Some(Some(pin.to_string())),
                            system_prompt: None,
                            notify_policy: None,
                            reasoning_effort: None,
                            seed: None,
                        },
                        eidola_app_core::ExpectedScope::Any,
                    ))
                    .expect("pin");
            }
        };
        pin_agent(&old_pin);
        core.runtime()
            .block_on(core.chat("there".into(), old_pin.clone(), Some(space.clone())))
            .expect("a pinned turn at the other gateway");
        let agent = the_agent(&core, &space);
        assert_eq!(agent.model_ref.as_deref(), Some(old_pin.as_str()));
        assert!(
            agent.model_notices.contains(&ModelNotice::NewerAvailable {
                tag: MODEL.into(),
                newer_sha256: HASH_2.into(),
            }),
            "{:?}",
            agent.model_notices
        );
        let selection = core
            .runtime()
            .block_on(core.switch_to_newer_weights(space.clone(), agent.id.clone()))
            .expect("switch");
        assert_eq!(selection, format!("{MODEL}@sha256:{HASH_2}@{OTHER}"));

        // Pinned back to the old weights, then trusted under another
        // measurement: the catalog no longer speaks for this gateway.
        pin_agent(&old_pin);
        let agent = the_agent(&core, &space);
        assert!(!agent.model_notices.is_empty());
        core.runtime()
            .block_on(core.trust_measurement(
                OTHER,
                "a".repeat(96),
                "b".repeat(64),
                "0x30133".into(),
            ))
            .expect("another measurement");
        assert!(core.model_pins(OTHER).is_empty());
        assert!(core.model_identity(&format!("{MODEL}@{OTHER}")).is_none());
        assert_eq!(
            core.model_pins("eidola"),
            ours,
            "the seeded row is untouched"
        );
        let agent = the_agent(&core, &space);
        assert_eq!(agent.model_notices, vec![]);
        assert!(matches!(
            core.runtime()
                .block_on(core.switch_to_newer_weights(space.clone(), agent.id.clone())),
            Err(AppError::ModelNoticeStale { .. })
        ));
        let offered: Vec<String> = core
            .runtime()
            .block_on(core.backend_models(OTHER.into()))
            .expect("its attested listing")
            .into_iter()
            .map(|m| m.id)
            .collect();
        assert!(offered.contains(&format!("{MODEL}@{OTHER}")), "{offered:?}");
        core.runtime()
            .block_on(core.chat("still".into(), format!("{MODEL}@{OTHER}"), None))
            .expect("a turn there is still answered");
    });
}

/// The one agent in `space`, whatever model it answers with.
fn the_agent(core: &AppCore, space: &str) -> eidola_app_core::ParticipantInfo {
    core.runtime()
        .block_on(core.list_space_participants(space.to_string()))
        .expect("participants")
        .into_iter()
        .find(|p| p.kind == eidola_app_core::ParticipantKind::Agent)
        .expect("an agent")
}

/// A model's identity, and the pins a picker offers, come from the catalog:
/// the hash, its source and manifest, the page to check them against.
#[test]
fn a_models_identity_and_pins_come_from_the_catalog() {
    run(|| {
        let (_mock, core, _dir) = setup(MockConfig::default());
        assert!(
            core.model_identity(MODEL).is_none(),
            "the shipped catalog does not list the harness's model"
        );
        core.test_set_model_catalog(MOVED_CATALOG);
        let identity = core.model_identity(MODEL).expect("identity");
        assert_eq!(identity.sha256, HASH_2);
        assert_eq!(identity.repo, "example/fixture");
        assert_eq!(identity.files.len(), 1);
        assert_eq!(
            identity.doc_url,
            eidola_app_core::model_catalog::MODEL_IDENTITY_DOC
        );
        let pinned = core
            .model_identity(&format!("{MODEL}@sha256:{HASH_1}@eidola"))
            .expect("pinned identity");
        assert_eq!(pinned.lifecycle, "deprecated");
        assert!(core.model_identity("gemma-4-e2b@local").is_none());
        assert_eq!(
            core.model_pins("eidola"),
            vec![(MODEL.to_string(), format!("{MODEL}@sha256:{HASH_2}@eidola"))]
        );
    });
}

/// With no seam, the core reads the catalog compiled into it: every served
/// shipped row has its identity by each tag, by its pin and by its hash, a
/// pin offered per tag, and a current row raises no notice for a selection
/// whose last answer came from those weights.
#[test]
fn the_shipped_catalogs_models_have_identities_and_pins() {
    use eidola_app_core::model_catalog::{CATALOG, notices};
    run(|| {
        let (_mock, core, _dir) = setup(MockConfig::default());
        let served: Vec<&CatalogRow> = CATALOG
            .iter()
            .filter(|r| !matches!(r.lifecycle, Lifecycle::Retired { .. }))
            .collect();
        assert!(!served.is_empty(), "the shipped catalog serves a model");
        let pins = core.model_pins("eidola");
        for row in served {
            for tag in row.tags {
                let pin = format!("{tag}@sha256:{}@eidola", row.sha256);
                for selection in [
                    tag.to_string(),
                    format!("{tag}@eidola"),
                    pin.clone(),
                    format!("sha256:{}", row.sha256),
                ] {
                    let identity = core.model_identity(&selection).expect(&selection);
                    assert_eq!(identity.sha256, row.sha256, "{selection}");
                    assert_eq!(identity.repo, row.repo);
                    assert_eq!(identity.revision, row.revision);
                    assert_eq!(identity.files.len(), row.files.len());
                    for (shown, file) in identity.files.iter().zip(row.files) {
                        assert_eq!(
                            (shown.path.as_str(), shown.size, shown.sha256.as_str()),
                            (file.path, file.size, file.sha256)
                        );
                    }
                }
                assert!(
                    pins.contains(&(tag.to_string(), pin)),
                    "{tag} is offered pinned"
                );
                if row.lifecycle == Lifecycle::Current {
                    assert_eq!(
                        notices(CATALOG, tag, Some(row.sha256), None, "2026-11-11"),
                        vec![],
                        "{tag}"
                    );
                }
            }
        }
    });
}

/// **A continuation is asked of the weights that wrote what it continues.**
/// With the tag where it was, the continuation names those weights and
/// records them; once a release has moved the tag and those weights are no
/// longer served, it is refused by name before anything is spent, rather
/// than finished by other weights under the same tag.
#[test]
fn a_continuation_is_pinned_to_the_weights_that_wrote_the_partial_answer() {
    run(|| {
        let config = MockConfig {
            chat: ChatBehavior::ContinueAfterLength {
                cut: Cut::Answer,
                again: false,
            },
            ..MockConfig::default()
        };
        let published = config.published_sha256.clone();
        *published.lock().unwrap() = Some(HASH_1.to_string());
        let (mock, core, _dir) = setup(config);
        with_account(&core);

        // The tag where it was: continued on the same weights.
        let cut = core
            .runtime()
            .block_on(core.chat("How do tides work?".into(), MODEL.into(), None))
            .expect("the cut-off turn");
        let res = core
            .runtime()
            .block_on(core.continue_answer(cut.response_action_id.clone().unwrap()))
            .expect("the continuation");
        let bodies = mock.chat_bodies();
        assert_eq!(bodies[1]["model"], format!("{MODEL}@sha256:{HASH_1}"));
        let recorded: Vec<Option<String>> = core
            .runtime()
            .block_on(core.test_space_actions(cut.space_id.clone()))
            .expect("actions")
            .into_iter()
            .filter(|a| a.action_type == eidola_app_core::ActionType::Inference)
            .map(|a| a.model_sha256)
            .collect();
        assert!(
            recorded.iter().all(|h| h.as_deref() == Some(HASH_1)),
            "{recorded:?}"
        );
        assert!(!res.truncated);

        // Cut again, then the tag moves and the old weights are gone.
        let cut = core
            .runtime()
            .block_on(core.chat(
                "And the moon?".into(),
                MODEL.into(),
                Some(cut.space_id.clone()),
            ))
            .expect("the second cut-off turn");
        *published.lock().unwrap() = Some(HASH_2.to_string());
        let sent = mock.chat_bodies().len();
        match core
            .runtime()
            .block_on(core.continue_answer(cut.response_action_id.clone().unwrap()))
        {
            Err(AppError::ModelUnavailable { model }) => assert_eq!(model, MODEL),
            other => panic!("expected ModelUnavailable, got {other:?}"),
        }
        assert_eq!(mock.chat_bodies().len(), sent, "nothing was sent");
    });
}

/// A cut-off answer from [`HASH_1`], then the release that moves [`MODEL`]'s
/// tag to [`HASH_2`] with the earlier weights still served, then a second
/// (cut-off) answer in the same space from the new weights: `(mock, core,
/// dir, the first turn)`.
fn an_answer_on_each_side_of_a_tag_move(
    config: MockConfig,
) -> (
    MockServer,
    AppCore,
    tempfile::TempDir,
    eidola_app_core::ChatResult,
) {
    let config = MockConfig {
        chat: ChatBehavior::ContinueAfterLength {
            cut: Cut::Answer,
            again: false,
        },
        ..config
    };
    let published = config.published_sha256.clone();
    let untagged = config.untagged_sha256.clone();
    *published.lock().unwrap() = Some(HASH_1.to_string());
    let (mock, core, dir) = setup(config);
    with_account(&core);
    core.test_set_model_catalog(MOVED_CATALOG);
    let first = core
        .runtime()
        .block_on(core.chat("How do tides work?".into(), MODEL.into(), None))
        .expect("the answer from the earlier weights");
    *published.lock().unwrap() = Some(HASH_2.to_string());
    *untagged.lock().unwrap() = Some(HASH_1.to_string());
    core.runtime()
        .block_on(core.chat(
            "And the moon?".into(),
            MODEL.into(),
            Some(first.space_id.clone()),
        ))
        .expect("the answer from the new weights");
    (mock, core, dir, first)
}

/// **Continuing an answer from earlier weights does not raise "model
/// updated" again.** The participant's later answer already came from the
/// weights the tag names now; the continuation records the earlier weights
/// on its own generation, and is not what the notice reads.
#[test]
fn continuing_an_earlier_weights_answer_raises_no_update_notice() {
    run(|| {
        let (mock, core, _dir, first) = an_answer_on_each_side_of_a_tag_move(MockConfig::default());
        let space = first.space_id.clone();
        assert_eq!(
            answering(&core, &space).model_notices,
            vec![],
            "the answer from the new weights settled the notice (the premise)"
        );

        let mut rx = core.subscribe_changes();
        core.runtime()
            .block_on(core.continue_answer(first.response_action_id.clone().unwrap()))
            .expect("the continuation");
        let bodies = mock.chat_bodies();
        assert_eq!(
            bodies.last().unwrap()["model"],
            format!("{MODEL}@sha256:{HASH_1}"),
            "asked of the weights that wrote the partial answer"
        );
        let continued = core
            .runtime()
            .block_on(core.test_space_actions(space.clone()))
            .expect("actions")
            .into_iter()
            .rfind(|a| a.action_type == eidola_app_core::ActionType::Inference)
            .expect("the continued generation");
        assert_eq!(continued.model_sha256.as_deref(), Some(HASH_1));
        assert_eq!(answering(&core, &space).model_notices, vec![]);
        assert!(
            !drain(&mut rx)
                .iter()
                .any(|c| matches!(c, Change::Participants)),
            "and it moved nothing the roster shows"
        );
    });
}

/// **A key is bound to the weights, not to the name that selected them.** A
/// followed tag that moves rotates its lineage's key, and a continuation
/// pinned to the earlier weights never carries the key a request to the
/// current ones did: no key is seen with two weights hashes.
#[test]
fn no_key_reaches_two_weights_when_a_followed_tag_moves() {
    run(|| {
        let (mock, core, _dir, first) = an_answer_on_each_side_of_a_tag_move(MockConfig {
            declared_prompt_cache: Some(supported_prompt_cache()),
            ..MockConfig::default()
        });
        core.runtime()
            .block_on(core.continue_answer(first.response_action_id.clone().unwrap()))
            .expect("the continuation");

        let sent: Vec<(String, String)> = mock
            .chat_bodies()
            .iter()
            .map(|b| (b["model"].as_str().unwrap().to_string(), sent_key(b)))
            .collect();
        let old = format!("{MODEL}@sha256:{HASH_1}");
        let new = format!("{MODEL}@sha256:{HASH_2}");
        assert_eq!(
            sent.iter().map(|(m, _)| m.as_str()).collect::<Vec<_>>(),
            [old.as_str(), new.as_str(), old.as_str()]
        );
        assert_ne!(sent[0].1, sent[1].1, "the tag's move rotated the key");
        assert_ne!(
            sent[1].1, sent[2].1,
            "the continuation does not carry the current weights' key"
        );
    });
}

/// **A failed turn is not an answer from new weights.** After the tag moves, a
/// turn that errors upstream writes no generation, so the participant's last
/// answer is still the one from the earlier weights: the roster is not
/// announced, and the next successful answer is the one that moves it.
#[test]
fn a_failed_turn_does_not_move_the_last_answers_weights() {
    run(|| {
        let config = MockConfig::default();
        let published = config.published_sha256.clone();
        let fail = config.fail_next_chat.clone();
        *published.lock().unwrap() = Some(HASH_1.to_string());
        let (_mock, core, _dir) = setup(config);
        with_account(&core);
        let first = core
            .runtime()
            .block_on(core.chat("first".into(), MODEL.into(), None))
            .expect("turn 1");
        let space = first.space_id.clone();

        *published.lock().unwrap() = Some(HASH_2.to_string());
        *fail.lock().unwrap() = Some(503);
        let mut rx = core.subscribe_changes();
        core.runtime()
            .block_on(core.chat("fails".into(), MODEL.into(), Some(space.clone())))
            .expect_err("the upstream refused");
        let answers = core
            .runtime()
            .block_on(core.test_space_actions(space.clone()))
            .expect("actions")
            .into_iter()
            .filter(|a| a.action_type == eidola_app_core::ActionType::Inference)
            .count();
        assert_eq!(answers, 1, "only the first turn's");
        assert!(
            !drain(&mut rx)
                .iter()
                .any(|c| matches!(c, Change::Participants)),
            "a failed turn moves no notice"
        );

        core.runtime()
            .block_on(core.chat("succeeds".into(), MODEL.into(), Some(space)))
            .expect("turn 3");
        assert_eq!(
            drain(&mut rx)
                .iter()
                .filter(|c| matches!(c, Change::Participants))
                .count(),
            1,
            "the first successful answer from the new weights announces the roster"
        );
    });
}

// ===========================================================================
// Declared cached prefixes
//
// A request carrying its lineage's key, to a model that sells a cached rate,
// declares how much of its prompt the engine already holds when the client
// knows it: its prompt begins with exactly what the lineage's most recent
// answered request left. It is priced by that declaration. The harness's
// caching engine (`MockConfig::engine_prompt_tokens`) serves a declaration
// only if its own arithmetic derives exactly the same numbers from a request
// it served under the same key, and refuses it `409` otherwise; the mock
// computes every hold, declared or not, independently of the shared rule.
// ===========================================================================

/// The cached-prompt rate the harness sells: a quarter of a credit a token.
const CACHED_RATE: (u64, u64) = (1, 4);

/// A user prompt long enough that its conversation's prompt passes a few
/// quanta of the declared prefix, so a declaration has something to claim.
fn long_prompt(tag: &str) -> String {
    format!(
        "{tag}: {}",
        "the tide rises and falls twice a day. ".repeat(120)
    )
}

/// A core over a catalog that declares MODEL's prefix cache and sells its
/// cached rate, answered by the harness's caching engine.
fn declaring_setup(chat: ChatBehavior) -> (MockServer, AppCore, tempfile::TempDir) {
    let (mock, core, dir) = setup(declaring_config(chat));
    with_account(&core);
    (mock, core, dir)
}

fn declaring_config(chat: ChatBehavior) -> MockConfig {
    MockConfig {
        chat,
        declared_prompt_cache: Some(supported_prompt_cache()),
        cached_prompt_price: Some(CACHED_RATE),
        engine_prompt_tokens: Some(0),
        ..MockConfig::default()
    }
}

/// The `cached_prefix` member a captured body carried, as `(cached, new)`.
fn declared_prefix(body: &serde_json::Value) -> Option<(u64, u64)> {
    let member = body.get("cached_prefix")?;
    Some((
        member["cached_tokens"].as_u64().expect("cached_tokens"),
        member["new_tokens"].as_u64().expect("new_tokens"),
    ))
}

/// The hold the byte contract gives `body` at the harness's rates (one credit
/// a prompt and a completion token): the fee, the chargeable prompt, the
/// ceiling.
fn undeclared_hold(body: &serde_json::Value) -> u128 {
    chat_harness::REQUEST_FEE
        + u128::from(contract_prompt_tokens(body))
        + u128::from(body["max_completion_tokens"].as_u64().expect("ceiling"))
}

/// Every declaration the client sent was one the engine derives exactly, and
/// every hold was the mock's own worst case.
fn assert_declarations_exact(mock: &MockServer) {
    assert_eq!(mock.declaration_mismatches(), 0, "every declaration exact");
    assert_eq!(mock.hold_mismatches(), 0, "every hold the worst case");
}

/// **A second turn declares what the first left**: the
/// first request of a lineage declares nothing, the next ones declare the
/// previous request's prompt — rounded down to the quantum — and are held by
/// the declaration, well under what the same body holds undeclared.
#[test]
fn a_later_turn_declares_what_the_last_one_left() {
    run(|| {
        let (mock, core, _dir) = declaring_setup(ChatBehavior::OkStreaming);
        let first = turn(&core, &long_prompt("one"), None, None);
        let space = first.space_id.clone();
        core.runtime()
            .block_on(core.chat("And why twice?".into(), MODEL.into(), Some(space.clone())))
            .expect("a second turn");
        turn(&core, "And at the poles?", Some(space), None);

        let bodies = mock.chat_bodies();
        let charges = mock.chat_charges();
        assert_eq!(bodies.len(), 3);
        // The same cache engine handles ordinary chat and proxy requests.
        // Every new turn in this lineage must still qualify as an anchor.
        for body in &bodies {
            assert!(
                body["continue_final_message"].is_null() || body["continue_final_message"] == false
            );
            assert!(
                body["add_generation_prompt"].is_null() || body["add_generation_prompt"] == true
            );
        }
        assert_eq!(declared_prefix(&bodies[0]), None, "nothing to declare yet");
        for (body, charge) in bodies.iter().zip(&charges).skip(1) {
            let (cached, _) = declared_prefix(body).expect("a declaration");
            assert!(cached > 0 && cached % 256 == 0, "{cached}");
            let held = charge.expect("a hold");
            assert!(held < undeclared_hold(body), "{held} vs undeclared");
        }
        assert_declarations_exact(&mock);
        assert_eq!(mock.declared_refusals(), 0);
        assert!(spending_credentials(&core).is_empty());
    });
}

/// Long-thread historical context assembly: batched reference expansion,
/// spine-deduplicated first-person trace loading, and set-backed
/// `context_action_ids` assembly preserve exact wire messages, first-person
/// trace isolation between agents, embedded + unembedded reference rendering,
/// persisted `context_assembly_action` ordering, and invalidation-bus
/// emissions across multi-turn cumulative tool replays.
#[test]
fn long_thread_with_cumulative_traces_and_references_preserves_wire_context_and_emissions() {
    run(|| {
        let script = chat_harness::tool_script();
        let (mock, core, dir) = setup(MockConfig {
            chat: ChatBehavior::ToolScript,
            tool_script: script.clone(),
            ..MockConfig::default()
        });
        with_account(&core);
        with_echo_tool(&core);

        let rt = core.runtime();
        let first_post = rt
            .block_on(core.post("Origin post: alpha beta gamma delta".into(), None))
            .expect("first post");
        let space_id = first_post.space_id.clone();

        let ada = rt
            .block_on(core.add_space_participant(
                space_id.clone(),
                eidola_app_core::NewParticipant {
                    label: "Ada".into(),
                    model_ref: Some(MODEL.into()),
                    system_prompt: Some("You are Ada.".into()),
                    notify_policy: "explicit".into(),
                    reasoning_effort: None,
                },
            ))
            .expect("add Ada");
        let bo = rt
            .block_on(core.add_space_participant(
                space_id.clone(),
                eidola_app_core::NewParticipant {
                    label: "Bo".into(),
                    model_ref: Some(MODEL.into()),
                    system_prompt: Some("You are Bo.".into()),
                    notify_policy: "explicit".into(),
                    reasoning_effort: None,
                },
            ))
            .expect("add Bo");

        let drive_as = |participant_id: &str, target_action_id: &str, tool_tag: &str| {
            script.lock().unwrap().push((
                "echo".into(),
                serde_json::json!({ "text": tool_tag }).to_string(),
            ));
            let (tx, mut events_rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
            rt.block_on(async {
                let drain_events = async { while events_rx.recv().await.is_some() {} };
                let respond = core.respond_stream_as(
                    space_id.clone(),
                    participant_id.to_string(),
                    target_action_id.to_string(),
                    tx,
                );
                let (res, ()) = tokio::join!(respond, drain_events);
                res
            })
            .expect("respond_stream_as succeeds")
        };

        // Turn 1: Ada answers the origin post (runs 1 tool round).
        let ada_1 = drive_as(&ada.id, &first_post.action_id, "ada-turn-1");
        let ada_1_id = ada_1.response_action_id.clone().expect("ada turn 1 id");

        // Turn 2: Bo answers Ada's post (runs 1 tool round — must remain private to Bo).
        let bo_1 = drive_as(&bo.id, &ada_1_id, "bo-private-trace");
        let bo_1_id = bo_1.response_action_id.clone().expect("bo turn 1 id");

        // User posts with BOTH an embedded quote (`{{ embed 1 }}`) and an
        // unembedded reference (ordinal 2 -> trailing footnote block).
        let tree = rt
            .block_on(core.get_space_tree(space_id.clone()))
            .expect("tree");
        let origin_block_id = tree[0].blocks[0].id.clone();
        let mut cursor = rt
            .block_on(core.post_with_references(
                "Check this:\n\n{{ embed 1 }}\n\nPlease follow up.".into(),
                Some(space_id.clone()),
                Some(bo_1_id.clone()),
                vec![
                    eidola_app_core::ReferenceSpec {
                        antecedent_action_id: first_post.action_id.clone(),
                        content_block_id: Some(origin_block_id.clone()),
                        range_start: Some(13),
                        range_end: Some(18), // "alpha"
                        annotation: None,
                    },
                    eidola_app_core::ReferenceSpec {
                        antecedent_action_id: first_post.action_id.clone(),
                        content_block_id: Some(origin_block_id),
                        range_start: Some(19),
                        range_end: Some(23), // "beta"
                        annotation: Some("second token".into()),
                    },
                ],
            ))
            .expect("quoting post")
            .action_id;

        // Run 4 more cumulative tool-calling turns by Ada so every later turn's
        // context assembly re-records all prior replayed trace actions.
        let mut ada_inferences = vec![ada_1_id];
        for i in 2..=5usize {
            let turn_res = drive_as(&ada.id, &cursor, &format!("ada-turn-{i}"));
            let inf_id = turn_res.response_action_id.expect("ada inference");
            ada_inferences.push(inf_id.clone());
            cursor = rt
                .block_on(core.post_reply(
                    format!("Follow-up {i}"),
                    Some(space_id.clone()),
                    Some(inf_id),
                ))
                .expect("follow-up")
                .action_id;
        }

        // Capture bus emissions on the final Ada turn.
        let mut rx = core.subscribe_changes();
        let final_turn = drive_as(&ada.id, &cursor, "ada-turn-6");
        let final_inf_id = final_turn
            .response_action_id
            .clone()
            .expect("final inference id");
        let changes = drain(&mut rx);
        assert!(
            changes.contains(&Change::Space(space_id.clone())),
            "final turn emits Space; got {changes:?}"
        );
        assert!(
            changes.contains(&Change::Record),
            "final turn emits Record; got {changes:?}"
        );
        assert!(
            changes.contains(&Change::Wallet("eidola".into())),
            "final turn emits Wallet; got {changes:?}"
        );
        assert!(
            !changes.contains(&Change::SpaceIndex),
            "respond_stream_as never emits SpaceIndex; got {changes:?}"
        );

        // Inspect round 1 of the final Ada turn on the wire:
        // ToolScript sends 2 HTTP requests per turn; bodies[len - 2] is round 1
        // of the final turn (before its own new round is appended).
        let bodies = mock.chat_bodies();
        let final_round1 = &bodies[bodies.len() - 2];
        let msgs = final_round1["messages"].as_array().expect("messages array");

        // Ada had 5 prior inferences (ada-turn-1..ada-turn-5), each with 1 tool
        // round -> exactly 5 replayed assistant(tool_calls) + 5 tool messages,
        // in chronological order, never duplicated and never containing Bo's trace.
        let replayed_calls: Vec<usize> = msgs
            .iter()
            .enumerate()
            .filter(|(_, m)| m["role"] == "assistant" && m.get("tool_calls").is_some())
            .map(|(idx, _)| idx)
            .collect();
        let replayed_results: Vec<(usize, &str)> = msgs
            .iter()
            .enumerate()
            .filter(|(_, m)| m["role"] == "tool")
            .map(|(idx, m)| (idx, m["content"].as_str().unwrap_or_default()))
            .collect();
        assert_eq!(
            replayed_calls.len(),
            5,
            "exactly 5 prior Ada tool-call rounds replayed once each: {final_round1}"
        );
        assert_eq!(
            replayed_results.iter().map(|(_, c)| *c).collect::<Vec<_>>(),
            vec![
                "ada-turn-1",
                "ada-turn-2",
                "ada-turn-3",
                "ada-turn-4",
                "ada-turn-5",
            ],
            "replayed tool results must appear once each in exact chronological order, excluding Bo"
        );
        for (&call_idx, &(res_idx, _)) in replayed_calls.iter().zip(&replayed_results) {
            assert_eq!(
                res_idx,
                call_idx + 1,
                "tool result immediately follows call"
            );
            assert_eq!(
                msgs[res_idx + 1]["role"],
                "assistant",
                "replayed trace sits immediately before the Ada answer it produced"
            );
            assert!(
                msgs[res_idx + 1].get("tool_calls").is_none(),
                "message after trace is Ada's answer post"
            );
        }
        assert!(
            !final_round1.to_string().contains("bo-private-trace"),
            "Bo's private tool trace must never appear in Ada's request"
        );

        // Bo's post appears as `user` with Bo's header, and NO tool trace sits
        // before Bo's post.
        let bo_msg_idx = msgs
            .iter()
            .position(|m| {
                m["role"] == "user" && m["content"].as_str().is_some_and(|c| c.contains("· Bo · "))
            })
            .expect("Bo's post is rendered as user");
        assert!(
            msgs[bo_msg_idx - 1]["role"] != "tool",
            "Bo's private trace must never precede Bo's post"
        );

        // Both the embedded passage ("alpha") and the unembedded footnote
        // ("beta" + "second token") reached the wire in the quoting post.
        let quoted_msg = msgs
            .iter()
            .find(|m| {
                m["content"]
                    .as_str()
                    .is_some_and(|c| c.contains("Check this:"))
            })
            .expect("quoting post present")
            .get("content")
            .and_then(|c| c.as_str())
            .expect("content string");
        assert!(
            quoted_msg.contains("> alpha"),
            "embedded quote expanded: {quoted_msg}"
        );
        assert!(
            quoted_msg.contains("> beta") && quoted_msg.contains("second token"),
            "unembedded footnote rendered: {quoted_msg}"
        );

        // Verify persisted `context_assembly_action` for the final inference
        // has strictly unique action ids and places each replayed trace right
        // before its producing Ada inference.
        let db_path = dir.path().join("data").join("eidola.db");
        let assembly_ids = rt.block_on(async {
            let database = turso::Builder::new_local(db_path.to_str().unwrap())
                .build()
                .await
                .expect("open db");
            let conn = eidola_app_core::db::connect(&database)
                .await
                .expect("connect");
            eidola_app_core::db::context_assembly_actions(&conn, &final_inf_id)
                .await
                .expect("context_assembly_actions")
        });
        let unique_assembly_ids: std::collections::HashSet<&str> =
            assembly_ids.iter().map(String::as_str).collect();
        assert_eq!(
            unique_assembly_ids.len(),
            assembly_ids.len(),
            "context_assembly_actions must contain no duplicate action ids"
        );
        for inf_id in &ada_inferences {
            assert!(
                unique_assembly_ids.contains(inf_id.as_str()),
                "prior Ada inference {inf_id} recorded in assembly"
            );
        }
    });
}

/// Each tool round of a turn extends the round before it, so it declares
/// that round's prompt.
#[test]
fn a_tool_round_declares_the_round_before_it() {
    run(|| {
        let (mock, core, _dir) = declaring_setup(ChatBehavior::ToolRoundsBlocking(2));
        core.register_tool(std::sync::Arc::new(EchoTool))
            .expect("echo is not reserved");
        core.runtime()
            .block_on(core.chat(long_prompt("use the tool"), MODEL.into(), None))
            .expect("a three-round turn");
        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 3);
        assert_eq!(declared_prefix(&bodies[0]), None);
        assert!(declared_prefix(&bodies[1]).is_some(), "round 2 declares");
        assert!(declared_prefix(&bodies[2]).is_some(), "round 3 declares");
        assert_declarations_exact(&mock);
    });
}

/// A regeneration sends the request its answer was written to, so it
/// declares that request's whole prompt and adds nothing past it.
#[test]
fn a_regeneration_declares_the_request_it_repeats() {
    run(|| {
        let (mock, core, _dir) = declaring_setup(ChatBehavior::OkStreaming);
        let first = turn(&core, &long_prompt("one"), None, None);
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        core.runtime()
            .block_on(core.regenerate_stream(
                first.response_action_id.clone().expect("an answer"),
                MODEL.into(),
                tx,
            ))
            .expect("regenerate");
        let bodies = mock.chat_bodies();
        assert_eq!(bodies[0]["messages"], bodies[1]["messages"]);
        let (cached, new) = declared_prefix(&bodies[1]).expect("a declaration");
        // Nothing added: the budget is the earlier prompt past the boundary,
        // and the byte contract's per-request allowance.
        assert!(new <= 256 + 32, "{cached} + {new}");
        assert_declarations_exact(&mock);
    });
}

/// A continuation of an answer that stopped at its ceiling declares **the
/// request that began the answer** (its anchor), and nothing of the answer:
/// the answer goes back as text, which need not encode to the tokens the
/// model sampled, so the engine is not relied on to hold it. The partial
/// message is priced as added. The harness's engine refuses a declaration
/// reaching past an anchor, so an exact one here is the anchor's.
#[test]
fn a_continuation_declares_its_anchor() {
    run(|| {
        let (mock, core, _dir) = declaring_setup(ChatBehavior::ContinueAfterLength {
            cut: chat_harness::Cut::Answer,
            again: false,
        });
        let cut = turn(&core, &long_prompt("one"), None, None);
        assert!(cut.continuable);
        let (res, _, _) = continue_streaming(&core, &cut.response_action_id.unwrap());
        res.expect("the continuation");
        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 2);
        let (cached, new) = declared_prefix(&bodies[1]).expect("a declaration");
        let anchor_prompt = cut.input_tokens.expect("the anchor's prompt") as u64;
        assert!(
            cached < anchor_prompt,
            "the anchor's prompt and nothing past it: {cached} of {anchor_prompt}"
        );
        // What follows the anchor — the partial message — is the budget's.
        let partial = bodies[1]["messages"].as_array().unwrap().last().unwrap();
        assert!(
            new >= content_only_tokens(&serde_json::json!([partial])),
            "the answer so far is priced as added: {new}"
        );
        assert_declarations_exact(&mock);
        assert_eq!(mock.declared_refusals(), 0);
    });
}

/// A second continuation of the same answer declares the same anchor: a
/// continuation's own prompt is never one.
#[test]
fn a_second_continuation_of_an_answer_declares_the_same_anchor() {
    run(|| {
        let (mock, core, _dir) = declaring_setup(ChatBehavior::ContinueAfterLength {
            cut: chat_harness::Cut::Answer,
            again: true,
        });
        let cut = turn(&core, &long_prompt("one"), None, None);
        let (again, _, _) = continue_streaming(&core, &cut.response_action_id.unwrap());
        let again = again.expect("the first continuation");
        assert!(again.truncated && again.continuable, "it stopped again");
        let (res, _, _) = continue_streaming(&core, &again.response_action_id.unwrap());
        res.expect("the second continuation");
        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 3);
        let first = declared_prefix(&bodies[1]).expect("a declaration");
        let second = declared_prefix(&bodies[2]).expect("a declaration");
        assert_eq!(first.0, second.0, "one anchor for both");
        assert!(second.1 > first.1, "the longer answer is the larger budget");
        assert_declarations_exact(&mock);
        assert_eq!(mock.declared_refusals(), 0);
    });
}

/// The turn after a continued answer declares the anchor that answer began
/// from: it repeats that request's messages, and the continuation left the
/// lineage's resume point where it was.
#[test]
fn a_new_turn_after_a_continued_answer_declares_its_anchor() {
    run(|| {
        let (mock, core, _dir) = declaring_setup(ChatBehavior::ContinueAfterLength {
            cut: chat_harness::Cut::Answer,
            again: false,
        });
        let cut = turn(&core, &long_prompt("one"), None, None);
        let (res, _, _) = continue_streaming(&core, &cut.response_action_id.clone().unwrap());
        res.expect("the continuation");
        turn(&core, "And then?", Some(cut.space_id), None);
        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 3);
        let continued = declared_prefix(&bodies[1]).expect("a declaration");
        let next = declared_prefix(&bodies[2]).expect("a declaration");
        assert_eq!(continued.0, next.0, "the same anchor");
        assert_declarations_exact(&mock);
        assert_eq!(mock.declared_refusals(), 0);
    });
}

/// A tool round after a continued round declares the anchor too: the
/// request that follows the tool round extends the request that began the
/// answer, with the call and its result.
#[test]
fn a_tool_round_after_a_continued_round_declares_the_anchor() {
    run(|| {
        let (mock, core, _dir) = declaring_setup(ChatBehavior::ContinueIntoToolRound);
        core.register_tool(std::sync::Arc::new(EchoTool))
            .expect("echo is not reserved");
        let cut = turn(&core, &long_prompt("one"), None, None);
        let (res, _, _) = continue_streaming(&core, &cut.response_action_id.unwrap());
        res.expect("the continuation and its tool round");
        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 3);
        assert!(bodies[1].get("continue_final_message").is_some());
        assert!(bodies[2].get("continue_final_message").is_none());
        let continued = declared_prefix(&bodies[1]).expect("a declaration");
        let after = declared_prefix(&bodies[2]).expect("a declaration");
        assert_eq!(continued.0, after.0, "the same anchor");
        assert_declarations_exact(&mock);
        assert_eq!(mock.declared_refusals(), 0);
    });
}

/// **Anything short of an exact prefix declares nothing**: an earlier post
/// edited (the context changes ahead of what was cached), the turn's tools
/// changed (they render before every message), or its reasoning setting
/// changed (a template may write it anywhere in the prompt).
#[test]
fn a_changed_prefix_declares_nothing() {
    run(|| {
        let (mock, core, _dir) = declaring_setup(ChatBehavior::OkStreaming);
        let first = turn(&core, &long_prompt("one"), None, None);
        let space = first.space_id.clone();
        let tree = core
            .runtime()
            .block_on(core.get_space_tree(space.clone()))
            .expect("tree");
        core.runtime()
            .block_on(core.edit_post(tree[0].action_id.clone(), long_prompt("edited")))
            .expect("edit");
        turn(&core, "And why?", Some(space), None);
        let bodies = mock.chat_bodies();
        assert_ne!(bodies[0]["messages"][1], bodies[1]["messages"][1]);
        assert_eq!(declared_prefix(&bodies[1]), None, "an edited earlier post");
        assert_declarations_exact(&mock);
    });
    run(|| {
        let (mock, core, _dir) = declaring_setup(ChatBehavior::OkStreaming);
        let first = turn(&core, &long_prompt("one"), None, None);
        core.register_tool(std::sync::Arc::new(EchoTool))
            .expect("echo is not reserved");
        core.runtime()
            .block_on(core.chat("Use a tool?".into(), MODEL.into(), Some(first.space_id)))
            .expect("a turn");
        let bodies = mock.chat_bodies();
        assert!(bodies[0].get("tools").is_none() && bodies[1].get("tools").is_some());
        assert_eq!(declared_prefix(&bodies[1]), None, "the tools changed");
        assert_declarations_exact(&mock);
    });
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            declared_architecture: Some("Qwen38Dense27B"),
            ..declaring_config(ChatBehavior::OkStreaming)
        });
        with_account(&core);
        let first = turn(&core, &long_prompt("one"), None, None);
        let space = first.space_id.clone();
        let agent = agent_of(&core, &space);
        set_reasoning(
            &core,
            &space,
            &agent,
            Some(eidola_app_core::ReasoningEffort::Low),
        );
        turn(&core, "And why?", Some(space.clone()), None);
        turn(&core, "And at the poles?", Some(space), None);
        let bodies = mock.chat_bodies();
        assert_eq!(bodies[1]["reasoning_effort"], "low");
        assert_eq!(
            declared_prefix(&bodies[1]),
            None,
            "the reasoning setting changed (a template may write it anywhere)"
        );
        assert!(
            declared_prefix(&bodies[2]).is_some(),
            "the same setting again"
        );
        assert_declarations_exact(&mock);
    });
}

/// **A trailing block ends what a later turn can claim.** A space with more
/// than two members, or with branches, closes each request with a message
/// about the room as it stands (the roster, the map), which the next turn
/// does not repeat: its prompt shares everything before that message, but the
/// client lacks both an exact count and a guarantee that the engine has
/// retained any window or recurrent state needed to resume there. It declares
/// nothing. Within a turn the trailing message stays put, so a regeneration
/// still declares.
#[test]
fn a_trailing_block_leaves_a_later_turn_nothing_to_declare() {
    run(|| {
        let (mock, core, _dir) = declaring_setup(ChatBehavior::OkStreaming);
        let first = turn(&core, &long_prompt("one"), None, None);
        let space = first.space_id.clone();
        let tree = core
            .runtime()
            .block_on(core.get_space_tree(space.clone()))
            .expect("tree");
        // A branch beside the first answer: from here on every request ends
        // with the trailing block.
        turn(
            &core,
            "What about neap tides?",
            Some(space.clone()),
            Some(tree[0].action_id.clone()),
        );
        let last = turn(&core, "And why?", Some(space), None);
        let bodies = mock.chat_bodies();
        let trailing = |b: &serde_json::Value| {
            b["messages"].as_array().unwrap().last().unwrap()["content"]
                .as_str()
                .unwrap()
                .starts_with("Participants in this conversation")
        };
        assert!(trailing(&bodies[1]) && trailing(&bodies[2]));
        assert_eq!(declared_prefix(&bodies[2]), None, "the next turn");
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        core.runtime()
            .block_on(core.regenerate_stream(
                last.response_action_id.expect("an answer"),
                MODEL.into(),
                tx,
            ))
            .expect("regenerate");
        let bodies = mock.chat_bodies();
        assert_eq!(bodies[2]["messages"], bodies[3]["messages"]);
        assert!(declared_prefix(&bodies[3]).is_some(), "the regeneration");
        assert_declarations_exact(&mock);
    });
}

/// A key that rotated has nothing to declare: its engine never saw the
/// earlier request under it.
#[test]
fn a_rotated_key_declares_nothing() {
    run(|| {
        let (mock, core, _dir) = declaring_setup(ChatBehavior::OkStreaming);
        let first = turn(&core, &long_prompt("one"), None, None);
        core.test_advance_cache_clock(CACHE_IDLE_TTL_SECS * 1000);
        turn(&core, "And why?", Some(first.space_id), None);
        let sent = keys(&mock);
        assert_ne!(sent[0], sent[1], "the idle key rotated");
        assert_eq!(declared_prefix(&mock.chat_bodies()[1]), None);
        assert_eq!(mock.declared_refusals(), 0);
    });
}

/// REGRESSION: **a key due to rotate before its request can be written
/// declares nothing.** The pool sends a request on a fresh client when its
/// key would not hold for the client's send margin, because the request may
/// not be written before it rotates; the declaration was judged at the bare
/// clock instead, so the same request declared the old key's prefix, its key
/// rotated at the write, and the engine refused the declaration under the new
/// key — a request fee, and a resend that may not be payable. Here the lineage
/// is a few seconds inside its idle limit and the send takes longer than that
/// to reach its write.
#[test]
fn a_key_due_to_rotate_before_its_send_declares_nothing() {
    run(|| {
        let (mock, core, _dir) = declaring_setup(ChatBehavior::OkStreaming);
        core.test_hold_cache_clock();
        let first = turn(&core, &long_prompt("one"), None, None);
        core.test_advance_cache_clock(CACHE_IDLE_TTL_SECS * 1000 - 5_000);
        core.test_delay_cache_clock_at_each_send(10_000);
        turn(&core, "And why?", Some(first.space_id), None);
        let bodies = mock.chat_bodies();
        assert_eq!(declared_prefix(&bodies[1]), None, "nothing declared");
        assert_eq!(
            bodies.len(),
            2,
            "and nothing refused and sent again: {}",
            mock.declared_refusals()
        );
        assert_eq!(mock.declared_refusals(), 0);
        let sent = keys(&mock);
        assert_ne!(sent[0], sent[1], "the key rotated at the write");
    });
}

/// **A replaced key starts with nothing to declare**, even when no request
/// answered under it yet: the key the first turn left a resume point on
/// rotates under a request that then fails, and the next request — under the
/// new key, which the rotation rule keeps — declares nothing, rather than
/// claiming what the old key's engine held.
#[test]
fn a_replaced_key_keeps_nothing_of_its_predecessor() {
    run(|| {
        let config = declaring_config(ChatBehavior::OkStreaming);
        let fail = config.fail_next_chat.clone();
        let (mock, core, _dir) = setup(config);
        with_account(&core);
        let first = turn(&core, &long_prompt("one"), None, None);
        let space = first.space_id.clone();
        core.test_advance_cache_clock(CACHE_IDLE_TTL_SECS * 1000);
        *fail.lock().unwrap() = Some(503);
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        core.runtime()
            .block_on(core.chat_stream_reply(
                "And why?".into(),
                MODEL.into(),
                Some(space.clone()),
                None,
                tx,
            ))
            .expect_err("the upstream refused");
        turn(&core, "And at the poles?", Some(space), None);

        let sent = keys(&mock);
        assert_ne!(sent[0], sent[1], "the idle key rotated");
        assert_eq!(sent[1], sent[2], "and its successor was kept");
        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 3);
        assert_eq!(declared_prefix(&bodies[2]), None);
        assert_eq!(mock.declared_refusals(), 0);
    });
}

/// **What a turn adds is budgeted at no more than the window leaves.** The
/// byte contract counts two thirds of a token a byte, so a large message
/// added to a conversation that fits the model's window can count past the
/// window. The turn still declares its anchor: the budget for the rest is the
/// window less the cached part, the hold is priced by it, and the engine,
/// which derives the same two numbers by its own arithmetic, serves it.
/// Priced undeclared, the whole conversation would be held at the prompt
/// rate, as if nothing of it were cached.
#[test]
fn a_large_addition_is_declared_up_to_the_window() {
    run(|| {
        // The harness's model declares a window of 8,192 tokens.
        let window = 8_192;
        let (mock, core, _dir) = declaring_setup(ChatBehavior::OkStreaming);
        let first = turn(&core, &long_prompt("one"), None, None);
        turn(&core, &"y".repeat(12_000), Some(first.space_id), None);

        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 2);
        let (cached, new) = declared_prefix(&bodies[1]).expect("the turn declares");
        assert!(cached > 0);
        assert_eq!(cached + new, window, "the budget stops at the window");
        assert!(
            contract_prompt_tokens(&bodies[1]) > window,
            "the byte contract counts the prompt past the window"
        );
        let ceiling = bodies[1]["max_completion_tokens"]
            .as_u64()
            .expect("a ceiling");
        let held = mock.chat_charges()[1].expect("a hold");
        assert_eq!(
            held,
            chat_harness::REQUEST_FEE + u128::from(cached.div_ceil(4) + new + ceiling),
            "held by the declaration: the cached part at a quarter, the rest of the window whole"
        );
        assert!(held < undeclared_hold(&bodies[1]));
        assert_eq!(mock.declared_refusals(), 0, "and served");
        assert_declarations_exact(&mock);
    });
}

/// **A model that sells no cached rate is sent exactly what it was sent
/// before declarations existed**: a keyed body, byte for byte the shared
/// construction, with no `cached_prefix` member.
#[test]
fn a_model_without_a_cached_rate_is_sent_the_body_it_always_was() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            cached_prompt_price: None,
            ..declaring_config(ChatBehavior::OkStreaming)
        });
        with_account(&core);
        let first = turn(&core, &long_prompt("one"), None, None);
        turn(&core, "And why?", Some(first.space_id.clone()), None);
        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 2);
        let key = sent_key(&bodies[0]);
        for body in &bodies {
            assert_shared_keyed_body(body, true, &key);
        }
        assert_eq!(mock.hold_mismatches(), 0);
    });
}

/// **A refused declaration is sent once more without it**, for each reason
/// it is refused: the refused request is charged the request fee and nothing
/// else, both holds settle, the turn writes one answer, and the lineage
/// declares again from what the resend left.
#[test]
fn a_refused_declaration_is_sent_once_more_undeclared() {
    for kind in ["cached_prefix_missing", "prompt_budget_exceeded"] {
        run(move || {
            let (mock, core, _dir) = declaring_setup(ChatBehavior::StreamingWithMetadataRefund);
            let first = turn(&core, &long_prompt("one"), None, None);
            let space = first.space_id.clone();
            let before: i64 = core
                .runtime()
                .block_on(core.wallet_credentials("eidola"))
                .expect("wallet")
                .iter()
                .map(|c| c.credits)
                .sum();
            let issuances = mock.issuance_requests();
            mock.refuse_next_declared(kind);
            let mut rx = core.subscribe_changes();
            let result = turn(&core, "And why?", Some(space.clone()), None);
            assert!(result.response_action_id.is_some());

            let bodies = mock.chat_bodies();
            assert_eq!(
                bodies.len(),
                3,
                "{kind}: the refused request and its resend"
            );
            assert!(declared_prefix(&bodies[1]).is_some(), "{kind}");
            assert_eq!(
                declared_prefix(&bodies[2]),
                None,
                "{kind}: resent undeclared"
            );
            assert_eq!(bodies[1]["messages"], bodies[2]["messages"]);
            assert_eq!(mock.declared_refusals(), 1);
            assert_eq!(mock.issuance_requests(), issuances, "nothing converted");

            // Both holds settled: the refused one was charged the fee, the
            // answered one nothing (the harness's completed charge, settled
            // in band).
            assert!(spending_credentials(&core).is_empty(), "{kind}");
            let after: i64 = core
                .runtime()
                .block_on(core.wallet_credentials("eidola"))
                .expect("wallet")
                .iter()
                .map(|c| c.credits)
                .sum();
            assert_eq!(after, before - chat_harness::REQUEST_FEE as i64, "{kind}");
            // One answer, and the refused exchange in the Record beside it.
            let tree = core
                .runtime()
                .block_on(core.get_space_tree(space.clone()))
                .expect("tree");
            assert_eq!(tree.len(), 4, "{kind}: two exchanges, one answer each");
            let changes = drain(&mut rx);
            for expected in [
                Change::Space(space.clone()),
                Change::Wallet(eidola_app_core::EIDOLA_BACKEND_ID.to_string()),
                Change::Record,
            ] {
                assert!(changes.contains(&expected), "{expected:?} in {changes:?}");
            }

            // The resend's answer is the lineage's new resume point.
            turn(&core, "And at the poles?", Some(space), None);
            assert!(declared_prefix(&mock.chat_bodies()[3]).is_some(), "{kind}");
            assert_declarations_exact(&mock);
        });
    }
}

/// An engine that lost what the lineage left (here: every entry evicted) is
/// refused as missing, and the resend is undeclared.
#[test]
fn an_evicted_prefix_is_refused_and_resent_undeclared() {
    run(|| {
        let (mock, core, _dir) = declaring_setup(ChatBehavior::OkStreaming);
        let first = turn(&core, &long_prompt("one"), None, None);
        mock.evict_engine_cache();
        turn(&core, "And why?", Some(first.space_id), None);
        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 3);
        assert!(declared_prefix(&bodies[1]).is_some());
        assert_eq!(declared_prefix(&bodies[2]), None);
        assert_eq!(mock.declared_refusals(), 1);
        assert_declarations_exact(&mock);
    });
}

/// **The resend never converts account credit.** A wallet that covers the
/// declared hold but not the undeclared one, beside an account with plenty
/// of credit: the refused request is charged its fee, the resend cannot be
/// paid from what is held, and the turn fails with the typed, retryable
/// `UncachedRetryUnfunded` — with no issuance asked for and no request sent.
#[test]
fn the_undeclared_resend_never_converts() {
    run(move || {
        // The first turn's hold, measured on a core of its own: the same
        // prompt in a fresh space sends bodies of the same length.
        let first_hold = {
            let (mock, core, _dir) = declaring_setup(ChatBehavior::StreamingWithMetadataRefund);
            turn(&core, &long_prompt("one"), None, None);
            mock.chat_charges()[0].expect("a hold")
        };
        let (mock, core, _dir) = declaring_setup(ChatBehavior::StreamingWithMetadataRefund);
        core.runtime()
            .block_on(core.account_allocate("eidola", first_hold as i64))
            .expect("exactly the first turn's hold");
        let first = turn(&core, &long_prompt("one"), None, None);
        assert_eq!(mock.chat_charges()[0], Some(first_hold));
        let issuances = mock.issuance_requests();
        mock.refuse_next_declared("cached_prefix_missing");
        let space = first.space_id.clone();
        let err = {
            let (tx, _rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
            core.runtime().block_on(core.chat_stream_reply(
                "And why?".into(),
                MODEL.into(),
                Some(space.clone()),
                None,
                tx,
            ))
        }
        .expect_err("the resend cannot be paid without converting");
        assert!(
            matches!(err, AppError::UncachedRetryUnfunded),
            "typed: {err:?}"
        );
        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 2, "no undeclared request was sent");
        assert!(
            undeclared_hold(&bodies[1]) > first_hold - chat_harness::REQUEST_FEE,
            "the resend's hold is past what the wallet holds"
        );
        assert_eq!(
            mock.issuance_requests(),
            issuances,
            "nothing was asked of the account"
        );
        assert!(spending_credentials(&core).is_empty());
        assert_eq!(
            active_balances(&core),
            vec![first_hold as i64 - chat_harness::REQUEST_FEE as i64],
            "the refused request cost its fee and nothing else"
        );
        // A fresh attempt is an ordinary request, and converts as any does.
        turn(&core, "And why, again?", Some(space), None);
        assert!(mock.issuance_requests() > issuances);
    });
}

/// **A resend no attempt could pay is refused as the request's problem.** A
/// request is cheap to hold while an engine holds its prefix and dear without
/// it: here the declared request is paid from the wallet's one credential,
/// the engine refuses the declaration, and the same request undeclared holds
/// more than that credential and one fresh one pay together. Where an earlier
/// balance read left the account's size known, the resend is refused with
/// `HoldExceedsDenomination`, not the retryable `UncachedRetryUnfunded`,
/// because an attempt free to convert would be refused too; where it is not
/// known, the resend does not ask for it. Either way nothing is asked of the account, no undeclared request is
/// sent, and the wallet has paid the refused declaration's fee and nothing
/// else.
#[test]
fn a_resend_past_what_one_credential_pays_is_refused_as_the_requests_problem() {
    for known in [true, false] {
        run(move || a_resend_past_what_one_credential_pays(known));
    }
}

fn a_resend_past_what_one_credential_pays(known: bool) {
    // A window that holds the whole conversation: a declaration past the
    // model's window is never made.
    let (mock, core, _dir) = setup(MockConfig {
        context_length: Some(4_194_304),
        ..declaring_config(ChatBehavior::StreamingWithMetadataRefund)
    });
    with_account(&core);
    // One credential that pays the first turn alone.
    let held = 2_100_000;
    core.runtime()
        .block_on(core.account_allocate("eidola", held))
        .expect("an allocation");
    if known {
        read_balances(&core);
    }
    let reads = mock.balance_reads().len();
    let first = turn(&core, &"x".repeat(3_000_000), None, None);
    let space = first.space_id.clone();
    assert_eq!(active_balances(&core), vec![held]);
    let issuances = mock.issuance_requests();
    mock.refuse_next_declared("cached_prefix_missing");

    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
    let err = core
        .runtime()
        .block_on(core.chat_stream_reply(
            "y".repeat(2_100_000),
            MODEL.into(),
            Some(space),
            None,
            tx,
        ))
        .expect_err("nothing could pay the request undeclared");

    let bodies = mock.chat_bodies();
    assert_eq!(bodies.len(), 2, "no undeclared request was sent");
    assert!(declared_prefix(&bodies[1]).is_some());
    assert_eq!(mock.declared_refusals(), 1);
    let declared = mock.chat_charges()[1].expect("a hold") as i64;
    assert!(declared <= held, "declared, the wallet paid it: {declared}");
    let undeclared = undeclared_hold(&bodies[1]) as i64;
    let left = held - chat_harness::REQUEST_FEE as i64;
    assert!(
        undeclared > left + DEFAULT_ALLOCATION_CREDITS,
        "undeclared, it is past the credential and one fresh one: {undeclared}"
    );
    match err {
        AppError::UncachedRetryUnfunded => assert!(!known),
        AppError::HoldExceedsDenomination { hold, denomination } => {
            assert!(known);
            assert_eq!(hold, undeclared);
            assert_eq!(denomination, DEFAULT_ALLOCATION_CREDITS);
        }
        other => panic!("expected HoldExceedsDenomination, got {other:?}"),
    }
    assert_eq!(
        mock.issuance_requests(),
        issuances,
        "nothing was asked of the account"
    );
    assert_eq!(mock.balance_reads().len(), reads, "nor its balance read");
    assert!(spending_credentials(&core).is_empty());
    assert_eq!(
        active_balances(&core),
        vec![left],
        "the refused declaration cost its fee and nothing else"
    );
    assert_eq!(mock.hold_mismatches(), 0);
}

// ===========================================================================
// Connection reuse within a key's life (`client_pool`)
//
// Requests of one lineage may share an attested client, and so its pooled
// connections, only while they carry the same prefix-cache key: they are
// linked by the key already. Everything else — a model with no prefix cache,
// another participant, the chores, recovery, issuance, every account call —
// gets a fresh client per operation, and a change to the eidola row's trust
// retires every pooled client. The plain-HTTP override hands every build the
// same transport, so these tests observe sharing by which client (its
// serial) carried each request; the tests behind the attestation shim below
// observe the connections themselves.
// ===========================================================================

/// The client serial each chat request went out on, in order, for `space`.
fn serials_in(core: &AppCore, space: &str) -> Vec<u64> {
    core.test_turn_client_sends()
        .into_iter()
        .filter(|(s, _, _)| s == space)
        .map(|(_, _, serial)| serial)
        .collect()
}

/// The client serial each chat request a participant sent went out on.
fn serials_of(core: &AppCore, space: &str, participant: &str) -> Vec<u64> {
    core.test_turn_client_sends()
        .into_iter()
        .filter(|(s, p, _)| s == space && p == participant)
        .map(|(_, _, serial)| serial)
        .collect()
}

/// Post `prompt` into `space` and have `participant` answer it.
async fn answer_as(core: &AppCore, space: &str, participant: &str, prompt: &str) {
    let post = core
        .post_reply(prompt.into(), Some(space.to_string()), None)
        .await
        .expect("post");
    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
    core.respond_stream_as(
        space.to_string(),
        participant.to_string(),
        post.action_id,
        tx,
    )
    .await
    .expect("the participant answers");
}

/// Add an agent answering with MODEL to `space`, notified by `policy`.
fn add_model_agent(core: &AppCore, space: &str, label: &str, policy: &str) -> String {
    core.runtime()
        .block_on(core.add_space_participant(
            space.to_string(),
            eidola_app_core::NewParticipant {
                label: label.into(),
                model_ref: Some(MODEL.into()),
                system_prompt: None,
                notify_policy: policy.into(),
                reasoning_effort: None,
            },
        ))
        .expect("add agent")
        .id
}

/// Issue two credentials ahead of the turns, so two turns can each pay while
/// the other is in flight rather than one waiting for the other's refund.
fn fund_two_turns_at_once(core: &AppCore) {
    for amount in [1_000_000, 1_000_000] {
        core.runtime()
            .block_on(core.account_allocate("eidola", amount))
            .expect("an allocation");
    }
}

/// Wait (bounded) until no lineage holds a pooled client: the pool's sweep
/// runs on the change a forgetting write emits, off the caller's task.
fn until_pool_empty(core: &AppCore) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !core.test_pooled_clients().is_empty() {
        assert!(
            std::time::Instant::now() < deadline,
            "the pooled client was never retired: {:?}",
            core.test_pooled_clients()
        );
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

/// **A lineage's turns share one client while its key holds**, and the
/// client is kept for the lineage between turns.
#[test]
fn a_lineages_turns_share_one_client_while_its_key_holds() {
    run(|| {
        let (mock, core, _dir) = cache_setup(ChatBehavior::OkStreaming);
        let first = turn(&core, "How do tides work?", None, None);
        let space = first.space_id.clone();
        let agent = agent_of(&core, &space);
        turn(&core, "And why two a day?", Some(space.clone()), None);
        turn(&core, "And spring tides?", Some(space.clone()), None);

        let serials = serials_in(&core, &space);
        assert_eq!(serials.len(), 3);
        assert!(
            serials.iter().all(|s| *s == serials[0]),
            "one client carried every request under the key: {serials:?}"
        );
        let sent: Vec<String> = keys(&mock).into_iter().map(Option::unwrap).collect();
        assert!(sent.iter().all(|k| *k == sent[0]), "under one key");
        assert_eq!(
            core.test_pooled_clients(),
            vec![(space, agent, serials[0])],
            "kept for the lineage's next turn"
        );
    });
}

/// **Different participants of one space never share a client**, one after
/// the other or at the same time: each is its own lineage, with its own key.
#[test]
fn participants_of_one_space_never_share_a_client() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkStreaming,
            declared_prompt_cache: Some(supported_prompt_cache()),
            chat_delay_ms: 1_000,
            ..MockConfig::default()
        });
        with_account(&core);
        fund_two_turns_at_once(&core);
        core.test_hold_cache_clock();
        let first = turn(&core, "How do tides work?", None, None);
        let space = first.space_id.clone();
        let default = agent_of(&core, &space);
        let ada = add_model_agent(&core, &space, "Ada", "explicit");

        core.runtime().block_on(async {
            answer_as(&core, &space, &ada, "Ada?").await;
            answer_as(&core, &space, &default, "And you?").await;
            // At the same time, both of them: the second asks while the
            // first is held at the upstream.
            let hits = mock.chat_hits();
            tokio::join!(answer_as(&core, &space, &ada, "Together, Ada?"), async {
                until_upstream_reached(&mock, hits).await;
                answer_as(&core, &space, &default, "Together, you?").await
            });
        });

        let theirs = serials_of(&core, &space, &default);
        let adas = serials_of(&core, &space, &ada);
        assert_eq!((theirs.len(), adas.len()), (3, 2));
        assert!(
            theirs.iter().all(|s| *s == theirs[0]),
            "the default agent's turns share its client: {theirs:?}"
        );
        assert!(
            adas.iter().all(|s| *s == adas[0]),
            "Ada's turns share hers: {adas:?}"
        );
        assert_ne!(theirs[0], adas[0], "and the two never share one");
        let keys: Vec<Option<String>> = keys(&mock);
        assert_eq!(keys.len(), 5);
    });
}

/// **A key that rotates takes its client with it**: at the maximum age the
/// lineage's next request opens a fresh client, which carries the new key.
#[test]
fn a_rotated_key_takes_a_fresh_client() {
    run(|| {
        let (mock, core, _dir) = cache_setup(ChatBehavior::OkStreaming);
        let first = turn(&core, "How do tides work?", None, None);
        let space = first.space_id.clone();
        let step = CACHE_IDLE_TTL_SECS * 1000 - 60_000;
        let steps = (CACHE_MAX_AGE_SECS * 1000) / step + 1;
        for i in 0..steps {
            core.test_advance_cache_clock(step);
            turn(&core, &format!("Turn {i}."), Some(space.clone()), None);
        }

        let sent: Vec<String> = keys(&mock).into_iter().map(Option::unwrap).collect();
        let serials = serials_in(&core, &space);
        let rotated_at = sent
            .iter()
            .position(|k| *k != sent[0])
            .expect("rotated at the maximum age");
        assert!(
            serials[rotated_at..].iter().all(|s| *s != serials[0]),
            "no request under the new key rode the old key's client: {serials:?}"
        );
        // One client per key, and one key per client.
        for (serial, key) in serials.iter().zip(&sent) {
            let carried: std::collections::BTreeSet<&String> = serials
                .iter()
                .zip(&sent)
                .filter(|(s, _)| *s == serial)
                .map(|(_, k)| k)
                .collect();
            assert_eq!(carried.len(), 1, "client {serial} carried {carried:?}");
            assert!(carried.contains(key));
        }
    });
}

/// **A lineage idle past the declared limit takes a fresh client**, with its
/// fresh key — and so does one whose key would reach the limit before the
/// request could be written, while the key itself still holds.
#[test]
fn an_idle_lineage_takes_a_fresh_client() {
    run(|| {
        let (mock, core, _dir) = cache_setup(ChatBehavior::OkStreaming);
        let first = turn(&core, "How do tides work?", None, None);
        let space = first.space_id.clone();
        core.test_advance_cache_clock(CACHE_IDLE_TTL_SECS * 1000 - 60_000);
        turn(&core, "Still there?", Some(space.clone()), None);
        core.test_advance_cache_clock(CACHE_IDLE_TTL_SECS * 1000);
        turn(&core, "After a long pause.", Some(space.clone()), None);
        // A few seconds inside the limit: the key holds, but not by enough
        // to open and attest a connection before it would be written.
        core.test_advance_cache_clock(CACHE_IDLE_TTL_SECS * 1000 - 5_000);
        turn(&core, "Just inside.", Some(space.clone()), None);

        let sent: Vec<String> = keys(&mock).into_iter().map(Option::unwrap).collect();
        let serials = serials_in(&core, &space);
        assert_eq!(serials[0], serials[1], "inside the limit: kept");
        assert_ne!(sent[1], sent[2], "idle for the whole limit: rotated");
        assert_ne!(serials[1], serials[2], "and on a fresh client");
        assert_eq!(sent[2], sent[3], "a key inside its limit is sent again");
        assert_ne!(
            serials[2], serials[3],
            "but not on a client it might outlive"
        );
    });
}

/// **A forgotten key takes its client with it, at the write**: a model
/// change forgets the lineage's key, the pool's sweep retires the client on
/// the change that write emits, and the lineage's next turn opens a fresh one.
#[test]
fn a_forgotten_key_retires_its_client_at_the_write() {
    run(|| {
        let (_mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkStreaming,
            declared_prompt_cache: Some(supported_prompt_cache()),
            list_flat_model: true,
            ..MockConfig::default()
        });
        with_account(&core);
        let first = turn(&core, "How do tides work?", None, None);
        let space = first.space_id.clone();
        let agent = agent_of(&core, &space);
        assert_eq!(core.test_pooled_clients().len(), 1);
        let set_model = |model: &str| {
            core.runtime()
                .block_on(core.update_space_participant(
                    agent.clone(),
                    eidola_app_core::ParticipantUpdate {
                        label: None,
                        model_ref: Some(Some(model.to_string())),
                        system_prompt: None,
                        notify_policy: None,
                        reasoning_effort: None,
                        seed: None,
                    },
                    eidola_app_core::ExpectedScope::Any,
                ))
                .expect("set the model")
        };
        set_model(FLAT_MODEL);
        until_pool_empty(&core);
        set_model(MODEL);
        core.runtime()
            .block_on(answer_as(&core, &space, &agent, "Back again."));

        let serials = serials_in(&core, &space);
        assert_eq!(serials.len(), 2);
        assert_ne!(serials[0], serials[1], "the forgotten key's client is gone");
    });
}

/// **A model whose catalog row declares no prefix cache gets a fresh client
/// for every turn**, exactly as every operation did before clients were kept:
/// its requests carry no key, so nothing already links them.
#[test]
fn a_model_without_a_prefix_cache_takes_a_fresh_client_each_turn() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkStreaming,
            ..MockConfig::default()
        });
        with_account(&core);
        let first = turn(&core, "How do tides work?", None, None);
        let space = first.space_id.clone();
        turn(&core, "And why two a day?", Some(space.clone()), None);
        turn(&core, "And spring tides?", Some(space.clone()), None);

        assert!(keys(&mock).iter().all(Option::is_none));
        let serials = serials_in(&core, &space);
        assert_eq!(serials.len(), 3);
        let distinct: std::collections::BTreeSet<_> = serials.iter().collect();
        assert_eq!(distinct.len(), 3, "a fresh client per turn: {serials:?}");
        assert!(core.test_pooled_clients().is_empty(), "and none kept");
    });
}

/// **A pooled client never carries a second key.** A request checked well
/// inside its key's limits but delayed past them before its body is written
/// (here a minute, as a suspended process might) finds the lineage due a new
/// key at its claim: on the pooled client it is sent a one-use key instead,
/// the client is retired, and the lineage's next key is minted on a fresh one.
#[test]
fn a_pooled_client_never_carries_a_second_key() {
    run(|| {
        let (mock, core, _dir) = cache_setup(ChatBehavior::OkStreaming);
        let first = turn(&core, "How do tides work?", None, None);
        let space = first.space_id.clone();
        core.test_advance_cache_clock(CACHE_IDLE_TTL_SECS * 1000 - 40_000);
        core.test_delay_cache_clock_at_each_send(60_000);
        turn(&core, "After a stall.", Some(space.clone()), None);
        core.test_delay_cache_clock_at_each_send(0);
        turn(&core, "Right after.", Some(space.clone()), None);
        turn(&core, "And again.", Some(space.clone()), None);

        let sent: Vec<String> = keys(&mock).into_iter().map(Option::unwrap).collect();
        let serials = serials_in(&core, &space);
        assert_eq!(
            serials[0], serials[1],
            "the stalled request rode the pooled client"
        );
        assert_ne!(sent[1], sent[0], "but not with the key it carried before");
        assert_ne!(sent[1], sent[2], "nor with the lineage's next key");
        assert_ne!(serials[2], serials[0], "which went out on a fresh client");
        assert_eq!(sent[2], sent[3]);
        assert_eq!(serials[2], serials[3], "and is that client's from then on");
        let (generation, ..) = lineage_times(&core, &space);
        assert_eq!(
            generation, 2,
            "two keys were ever stored: the stalled request's was used once"
        );
    });
}

/// **A change to the eidola row's connection or trust settings retires every
/// pooled client**, even one whose key the change keeps: no client carries a
/// request under a configuration other than the one it was built with.
#[test]
fn a_trust_change_retires_every_pooled_client() {
    run(|| {
        let (mock, core, _dir) = cache_setup(ChatBehavior::OkStreaming);
        let first = turn(&core, "How do tides work?", None, None);
        let second = turn(&core, "Another conversation.", None, None);
        assert_eq!(core.test_pooled_clients().len(), 2);

        // Re-asserting the same base URL changes no trust domain, so every
        // key is kept; the clients are retired anyway.
        core.runtime()
            .block_on(core.set_base_url("eidola", mock.base_url.clone()))
            .expect("write the eidola row");
        assert!(
            core.test_pooled_clients().is_empty(),
            "retired at the write"
        );
        turn(&core, "Again here.", Some(first.space_id.clone()), None);
        turn(&core, "Again there.", Some(second.space_id.clone()), None);

        for space in [&first.space_id, &second.space_id] {
            let serials = serials_in(&core, space);
            assert_ne!(serials[0], serials[1], "a fresh client after the write");
        }
        let sent: Vec<String> = keys(&mock).into_iter().map(Option::unwrap).collect();
        assert_eq!(sent[0], sent[2], "while the key itself was kept");
        assert_eq!(sent[1], sent[3]);
    });
}

/// **The chores, stranded-spend recovery, issuance and account calls build a
/// client of their own every time**, while a lineage's pooled client stands:
/// none of them is ever handed one.
#[test]
fn chores_recovery_issuance_and_account_calls_build_their_own_clients() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkBlockingNoInlineRefund,
            refund: RefundMode::ProvisionalFirst(1),
            declared_prompt_cache: Some(supported_prompt_cache()),
            router: chat_harness::RouterBehavior::Reply(r#"{"notify": []}"#.into()),
            ..MockConfig::default()
        });
        with_account(&core);
        let first = core
            .runtime()
            .block_on(core.chat("How do tides work?".into(), MODEL.into(), None))
            .expect("a keyed turn");
        let space = first.space_id.clone();
        assert_eq!(core.test_pooled_clients().len(), 1);
        let issued = mock.issuance_requests();
        assert!(issued > 0, "the first turn's credential was issued for it");

        let builds = core.test_client_builds();
        core.runtime()
            .block_on(core.account_balances("eidola"))
            .expect("an account call");
        assert_eq!(core.test_client_builds(), builds + 1, "the account call");
        let recovered = core
            .runtime()
            .block_on(core.recover_spending_credentials("eidola"))
            .expect("recovery");
        assert_eq!(recovered.len(), 1, "the turn's stranded hold");
        assert_eq!(core.test_client_builds(), builds + 2, "the recovery");
        // A chore: the router, on Eidola's backend.
        let routed = core
            .runtime()
            .block_on(core.create_space(None))
            .expect("space")
            .id;
        add_model_agent(&core, &routed, "Other", "all");
        let post = core
            .runtime()
            .block_on(core.post("Who answers?".into(), Some(routed.clone())))
            .expect("post");
        core.runtime()
            .block_on(core.set_space_router_model(
                routed.clone(),
                Some(chat_harness::ROUTER_REMOTE_MODEL.into()),
            ))
            .expect("route on Eidola's backend");
        core.runtime()
            .block_on(core.plan_notifications(routed, post.action_id))
            .expect("plan");
        assert!(
            mock.chat_bodies()
                .iter()
                .any(|b| b["model"] == chat_harness::ROUTER_REMOTE_MODEL),
            "the router was asked"
        );
        assert_eq!(core.test_client_builds(), builds + 3, "the chore");

        // The lineage's next turn still rides its own pooled client, and
        // nothing else ever did.
        core.runtime()
            .block_on(core.chat(
                "And why two a day?".into(),
                MODEL.into(),
                Some(space.clone()),
            ))
            .expect("the next turn");
        assert_eq!(mock.issuance_requests(), issued, "no issuance this time");
        assert_eq!(core.test_client_builds(), builds + 3, "no build for it");
        let serials = serials_in(&core, &space);
        assert_eq!(serials.len(), 2);
        assert_eq!(serials[0], serials[1]);
        assert_eq!(
            core.test_turn_client_sends().len(),
            2,
            "every send through a turn's client was the lineage's own"
        );
    });
}

// ---------------------------------------------------------------------------
// The same rules over real attestation: a core with no plain-HTTP override,
// reaching the mock through an in-process attestation shim, so every
// connection it opens is attested by the production verifier and counted by
// the shim, and the Record holds the connection rows those attestations wrote.
// ---------------------------------------------------------------------------

/// The attestation each chat request's `connection` row names, oldest first.
fn chat_request_attestations(core: &AppCore) -> Vec<Option<String>> {
    let mut rows = core
        .runtime()
        .block_on(core.list_requests(1000, 0))
        .expect("requests");
    rows.retain(|r| r.path == chat_harness::items::PATH);
    rows.reverse();
    rows.into_iter().map(|r| r.attestation_hash).collect()
}

/// How many `connection` rows present `hash`.
fn connections_presenting(core: &AppCore, hash: &str) -> i64 {
    core.runtime()
        .block_on(core.list_attestations(1000, 0))
        .expect("attestations")
        .into_iter()
        .find(|a| a.hash == hash)
        .unwrap_or_else(|| panic!("attestation {hash} is recorded"))
        .connection_count
}

/// A core behind the shim whose catalog declares MODEL's prefix cache.
fn shim_cache_setup(
    config: MockConfig,
) -> (
    MockServer,
    tinfoil_shim_mock::RunningShim,
    AppCore,
    tempfile::TempDir,
) {
    let (mock, shim, core, dir) = chat_harness::core_behind_shim(MockConfig {
        declared_prompt_cache: Some(supported_prompt_cache()),
        ..config
    });
    with_account(&core);
    core.test_hold_cache_clock();
    (mock, shim, core, dir)
}

/// **A lineage's turns ride one attested connection while its key holds, and
/// each request's Record names the connection that carried it.** The first
/// turn opens and attests one connection, which carries its catalog fetch and
/// its completion; every later turn under the key opens none, and its request
/// row names the connection the first turn opened, whose attestation is
/// recorded once however many turns rode it. Once the key is replaced, the
/// next turn opens and attests a connection of its own and names that.
#[test]
fn a_lineages_turns_ride_one_attested_connection_and_name_it() {
    run(|| {
        let (mock, shim, core, _dir) = shim_cache_setup(MockConfig {
            chat: ChatBehavior::OkStreaming,
            ..MockConfig::default()
        });
        fund_two_turns_at_once(&core);
        let before = shim.attestations();
        let first = turn(&core, "How do tides work?", None, None);
        let space = first.space_id.clone();
        assert_eq!(
            shim.attestations(),
            before + 1,
            "the first turn opened one connection for everything it sent"
        );
        for prompt in ["And why two a day?", "And spring tides?"] {
            turn(&core, prompt, Some(space.clone()), None);
        }
        assert_eq!(
            shim.attestations(),
            before + 1,
            "later turns under the key opened no connection"
        );
        core.test_advance_cache_clock(CACHE_IDLE_TTL_SECS * 1000);
        turn(&core, "After a long pause.", Some(space.clone()), None);
        assert_eq!(
            shim.attestations(),
            before + 2,
            "the fresh key's turn attested a connection of its own"
        );

        let sent: Vec<String> = keys(&mock).into_iter().map(Option::unwrap).collect();
        assert!(sent[..3].iter().all(|k| *k == sent[0]));
        assert_ne!(sent[2], sent[3]);
        let named: Vec<String> = chat_request_attestations(&core)
            .into_iter()
            .map(|h| h.expect("every request names an attested connection"))
            .collect();
        assert_eq!(named.len(), 4);
        assert!(
            named[..3].iter().all(|h| *h == named[0]),
            "the key's turns name the one connection they rode: {named:?}"
        );
        assert_ne!(named[3], named[0], "the new key's connection is another");
        for hash in &named {
            assert_eq!(
                connections_presenting(&core, hash),
                1,
                "each attestation is recorded once, however many turns rode it"
            );
        }
    });
}

/// **A request names the connection that carried it, not the one its client
/// attested last.** Two turns of one lineage at once ride two connections of
/// the lineage's client (an HTTP/1.1 connection carries one request at a
/// time), and each request's Record names its own.
#[test]
fn a_request_names_the_connection_that_carried_it() {
    run(|| {
        let (mock, _shim, core, _dir) = shim_cache_setup(MockConfig {
            chat: ChatBehavior::OkStreaming,
            chat_delay_ms: 1_000,
            ..MockConfig::default()
        });
        fund_two_turns_at_once(&core);
        let first = turn(&core, "How do tides work?", None, None);
        let space = first.space_id.clone();
        let agent = agent_of(&core, &space);
        // The second asks while the first is held at the upstream.
        core.runtime().block_on(async {
            tokio::join!(answer_as(&core, &space, &agent, "One thing."), async {
                until_upstream_reached(&mock, 1).await;
                answer_as(&core, &space, &agent, "Another.").await
            })
        });
        let serials = serials_in(&core, &space);
        assert!(
            serials.iter().all(|s| *s == serials[0]),
            "one client: {serials:?}"
        );

        let named = chat_request_attestations(&core);
        assert_eq!(named.len(), 3);
        let concurrent: std::collections::BTreeSet<_> = named[1..].iter().collect();
        assert_eq!(
            concurrent.len(),
            2,
            "the two requests in flight together name two connections: {named:?}"
        );
    });
}

/// **Participants of one space never share a connection**: each lineage's
/// turns ride its own attested connections, and the Record says so.
#[test]
fn participants_of_one_space_never_share_a_connection() {
    run(|| {
        let (_mock, shim, core, _dir) = shim_cache_setup(MockConfig {
            chat: ChatBehavior::OkStreaming,
            ..MockConfig::default()
        });
        let first = turn(&core, "How do tides work?", None, None);
        let space = first.space_id.clone();
        let default = agent_of(&core, &space);
        let ada = add_model_agent(&core, &space, "Ada", "explicit");
        fund_two_turns_at_once(&core);
        let round = |n: usize| {
            core.runtime().block_on(async {
                answer_as(&core, &space, &ada, &format!("Ada, {n}?")).await;
                answer_as(&core, &space, &default, &format!("And you, {n}?")).await;
            })
        };
        round(1);
        let opened = shim.attestations();
        round(2);
        assert_eq!(
            shim.attestations(),
            opened,
            "each rode the connection its own client already had"
        );

        // In order: the default agent, then Ada and the default agent by turns.
        let named = chat_request_attestations(&core);
        assert_eq!(named.len(), 5);
        let theirs: std::collections::BTreeSet<_> =
            [0, 2, 4].into_iter().map(|i| &named[i]).collect();
        let adas: std::collections::BTreeSet<_> = [1, 3].into_iter().map(|i| &named[i]).collect();
        assert_eq!(
            (theirs.len(), adas.len()),
            (1, 1),
            "one connection each: {named:?}"
        );
        assert!(theirs.is_disjoint(&adas), "never one another's: {named:?}");
    });
}

/// **A model without a prefix cache attests connections for every turn**,
/// and each turn's Record names one of its own.
#[test]
fn a_model_without_a_prefix_cache_attests_a_connection_per_turn() {
    run(|| {
        let (_mock, shim, core, _dir) = chat_harness::core_behind_shim(MockConfig {
            chat: ChatBehavior::OkStreaming,
            ..MockConfig::default()
        });
        with_account(&core);
        let first = turn(&core, "How do tides work?", None, None);
        for prompt in ["And why two a day?", "And spring tides?"] {
            let before = shim.attestations();
            turn(&core, prompt, Some(first.space_id.clone()), None);
            assert!(shim.attestations() > before, "a fresh connection");
        }

        let named = chat_request_attestations(&core);
        let distinct: std::collections::BTreeSet<_> = named.iter().collect();
        assert_eq!(distinct.len(), 3, "{named:?}");
    });
}

/// **The chores, stranded-spend recovery and issuance each attest a
/// connection of their own**, never riding the lineage's pooled ones, which
/// carry the lineage's next turn as before; an account call reaches the
/// account service and attests nothing at the gateway.
#[test]
fn chores_recovery_and_issuance_attest_connections_of_their_own() {
    run(|| {
        let (mock, shim, core, _dir) = shim_cache_setup(MockConfig {
            chat: ChatBehavior::OkBlockingNoInlineRefund,
            refund: RefundMode::ProvisionalFirst(1),
            router: chat_harness::RouterBehavior::Reply(r#"{"notify": []}"#.into()),
            ..MockConfig::default()
        });
        let first = core
            .runtime()
            .block_on(core.chat("How do tides work?".into(), MODEL.into(), None))
            .expect("a keyed turn");
        let space = first.space_id.clone();
        let issued = mock.issuance_requests();
        assert!(issued > 0, "the first turn's credential was issued for it");

        let opens = |what: &str, act: &dyn Fn()| {
            let before = shim.attestations();
            act();
            assert!(
                shim.attestations() > before,
                "{what} attested a connection of its own"
            );
        };
        let (attested, billed) = (shim.attestations(), mock.account_service_requests());
        core.runtime()
            .block_on(core.account_balances("eidola"))
            .expect("an account call");
        assert_eq!(
            shim.attestations(),
            attested,
            "the account call left the gateway alone"
        );
        assert_eq!(
            mock.account_service_requests(),
            billed + 1,
            "it reached the account service"
        );
        opens("the recovery", &|| {
            let recovered = core
                .runtime()
                .block_on(core.recover_spending_credentials("eidola"))
                .expect("recovery");
            assert_eq!(recovered.len(), 1, "the turn's stranded hold");
        });
        let routed = core
            .runtime()
            .block_on(core.create_space(None))
            .expect("space")
            .id;
        add_model_agent(&core, &routed, "Other", "all");
        let post = core
            .runtime()
            .block_on(core.post("Who answers?".into(), Some(routed.clone())))
            .expect("post");
        core.runtime()
            .block_on(core.set_space_router_model(
                routed.clone(),
                Some(chat_harness::ROUTER_REMOTE_MODEL.into()),
            ))
            .expect("route on Eidola's backend");
        opens("the chore", &|| {
            core.runtime()
                .block_on(core.plan_notifications(routed.clone(), post.action_id.clone()))
                .expect("plan");
        });
        assert!(
            mock.chat_bodies()
                .iter()
                .any(|b| b["model"] == chat_harness::ROUTER_REMOTE_MODEL),
            "the router was asked"
        );

        core.runtime()
            .block_on(core.chat(
                "And why two a day?".into(),
                MODEL.into(),
                Some(space.clone()),
            ))
            .expect("the next turn");
        assert_eq!(mock.issuance_requests(), issued, "no issuance this time");
        let serials = serials_in(&core, &space);
        assert_eq!(
            serials,
            vec![serials[0]; 2],
            "the lineage's next turn rode its pooled client"
        );
        let named = chat_request_attestations(&core);
        assert_eq!(
            named.len(),
            3,
            "the two turns' requests and the router chore's"
        );
    });
}

// ===========================================================================
// A direct engine: an Eidola inference node reached with its token
// ===========================================================================

use chat_harness::engine::{
    self as fake_engine, ENGINE_ID, FAKE_TOKEN, FAKE_WEIGHTS, NodeConfig, NodeReply,
};

/// A fake node answering by `script`, behind a core with a direct engine on
/// its default pins (the fake engine catalog's, binding none here: the plain
/// test client attests nothing).
fn engine_setup(script: Vec<NodeReply>) -> (fake_engine::FakeNode, AppCore, tempfile::TempDir) {
    fake_engine::core_with_engine(
        NodeConfig {
            script,
            ..NodeConfig::default()
        },
        fake_engine::engine_catalog(None, None),
    )
}

fn inference_hashes(core: &AppCore, space_id: &str) -> Vec<Option<String>> {
    core.runtime()
        .block_on(core.test_space_actions(space_id.to_string()))
        .expect("actions")
        .into_iter()
        .filter(|a| a.action_type == eidola_app_core::ActionType::Inference)
        .map(|a| a.model_sha256)
        .collect()
}

/// **What a direct engine is sent is what the gateway would send its node**:
/// the token as a bearer, the weights header, the bare weights hash as the
/// model, no credentials and no declared
/// prefix, padded to the node's bucket — and the node's own parser accepts
/// it. Nothing is billed, and the answer records the weights it came from.
#[test]
fn a_direct_engines_turn_is_sent_what_its_node_accepts() {
    run(|| {
        let (node, core, _dir) = engine_setup(vec![NodeReply::text("hello from the node")]);
        let result = core
            .runtime()
            .block_on(core.chat("hi".into(), fake_engine::engine_model(), None))
            .expect("the turn completes");
        assert_eq!(result.content, "hello from the node");
        assert_eq!(result.credits_charged, 0, "a direct engine bills nothing");
        assert_eq!(
            node.refused_bodies(),
            Vec::<String>::new(),
            "every body is in the node's subset"
        );
        let received = node.received();
        assert_eq!(
            received.iter().map(|r| r.path.as_str()).collect::<Vec<_>>(),
            ["/v1/engine/info", chat_harness::items::PATH],
            "the weights are discovered, then asked of"
        );
        let chat = &node.asked()[0];
        assert_eq!(
            chat.authorization.as_deref(),
            Some(format!("Bearer {FAKE_TOKEN}").as_str())
        );
        assert_eq!(chat.weights.as_deref(), Some(FAKE_WEIGHTS));
        let body = chat.json();
        assert_eq!(body["model"], FAKE_WEIGHTS);
        assert!(body.get("credentials").is_none());
        assert!(body.get("cached_prefix").is_none());
        assert!(body.get("cache_key").is_none(), "no prefix cache declared");
        assert_eq!(
            chat.body.len(),
            eidola_common::stream_shape::request_bucket(
                serde_json::to_vec(&body).unwrap().len(),
                eidola_common::engine_protocol::MAX_REQUEST_BODY_BYTES
            ),
            "padded to the node's bucket"
        );
        assert_eq!(
            inference_hashes(&core, &result.space_id),
            [Some(FAKE_WEIGHTS.to_string())]
        );
        let models = core
            .runtime()
            .block_on(core.backend_models(ENGINE_ID.into()))
            .expect("the engine's model");
        assert_eq!(
            models.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(),
            [fake_engine::engine_model().as_str()]
        );
        assert_eq!(models[0].sha256.as_deref(), Some(FAKE_WEIGHTS));
    });
}

/// The node's running usage and count-only chunks are
/// read through, the caller sees exactly the content, and it is written.
#[test]
fn a_direct_engines_stream_is_read_through_its_counting_chunks() {
    run(|| {
        let (node, core, _dir) = engine_setup(vec![NodeReply::text("streamed from the node")]);
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        let (result, (content, _)) = core.runtime().block_on(async {
            let chat = core.chat_stream("hi".into(), fake_engine::engine_model(), None, tx);
            tokio::join!(chat, collect_deltas(rx))
        });
        let result = result.expect("the turn completes");
        assert_eq!(content, "streamed from the node");
        assert_eq!(result.content, "streamed from the node");
        assert_eq!(result.output_tokens, Some(9), "the stream's last usage");
        assert!(node.refused_bodies().is_empty());
    });
}

/// **A stream that never said `[DONE]` is not an answer**, whether or not a
/// chunk named a finish reason: nothing is written, and the turn fails.
#[test]
fn a_direct_engines_stream_cut_before_done_is_never_an_answer() {
    run(|| {
        for reply in [NodeReply::CutShort, NodeReply::EndsAfterDone] {
            let (_node, core, _dir) = engine_setup(vec![reply.clone()]);
            let result = {
                let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
                core.runtime()
                    .block_on(async {
                        let chat =
                            core.chat_stream("hi".into(), fake_engine::engine_model(), None, tx);
                        tokio::join!(chat, collect_deltas(rx))
                    })
                    .0
            };
            let err = result.expect_err("a cut stream is a failure");
            assert!(matches!(err, AppError::Network { .. }), "{reply:?} {err:?}");
            let space = only_space(&core);
            assert!(
                inference_hashes(&core, &space).is_empty(),
                "{reply:?} nothing written"
            );
        }
    });
}

/// The node's `event: error` is surfaced typed, with its error type.
#[test]
fn a_direct_engines_error_event_is_a_typed_failure() {
    run(|| {
        let (_node, core, _dir) = engine_setup(vec![NodeReply::ErrorEvent("internal_error")]);
        let result = {
            let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
            core.runtime()
                .block_on(async {
                    let chat = core.chat_stream("hi".into(), fake_engine::engine_model(), None, tx);
                    tokio::join!(chat, collect_deltas(rx))
                })
                .0
        };
        match result {
            Err(AppError::EngineRefused {
                backend,
                refusal: eidola_app_core::EngineRefusal::Failed { error_type },
            }) => {
                assert_eq!(backend, ENGINE_ID);
                assert_eq!(error_type, "internal_error");
            }
            other => panic!("{other:?}"),
        }
    });
}

/// A refusal before admission is classified by its exact pair: an overloaded
/// node is worth asking again, a misconfigured one is not.
#[test]
fn a_direct_engines_refusals_before_admission_are_classified() {
    run(|| {
        let (_node, core, _dir) = engine_setup(vec![NodeReply::Refuse(503, "overloaded")]);
        let err = core
            .runtime()
            .block_on(core.chat("hi".into(), fake_engine::engine_model(), None))
            .expect_err("refused");
        match err {
            AppError::EngineRefused { refusal, .. } => {
                assert_eq!(refusal, eidola_app_core::EngineRefusal::Overloaded);
                assert!(refusal.is_retryable());
            }
            other => panic!("{other:?}"),
        }

        // A wrong token is the node's misconfiguration refusal, before any
        // chat request: the discovery is refused first.
        let (node, core, _dir) = engine_setup(Vec::new());
        core.runtime()
            .block_on(core.set_engine_token(ENGINE_ID, "another-token-0123456789".into()))
            .expect("set");
        let err = core
            .runtime()
            .block_on(core.chat("hi".into(), fake_engine::engine_model(), None))
            .expect_err("refused");
        match err {
            AppError::EngineRefused {
                refusal: eidola_app_core::EngineRefusal::Misconfigured { status: 401, .. },
                ..
            } => {}
            other => panic!("{other:?}"),
        }
        assert!(
            node.asked().is_empty(),
            "no chat request without the right token"
        );
        // The token never reaches an error or the Record.
        assert!(!format!("{err:?}").contains("another-token"));
    });
}

/// **Only weights this build's catalog serves are served directly.** A node
/// reporting other weights is refused before anything of the conversation is
/// sent, and so is one naming its model other than by its weights; a
/// selection naming other weights than the node serves is the model being
/// unavailable.
#[test]
fn a_direct_engine_serving_weights_outside_the_catalog_is_refused() {
    run(|| {
        let other = "f2".repeat(32);
        let (node, core, _dir) = fake_engine::core_with_engine(
            NodeConfig {
                weights: other.clone(),
                model_id: other.clone(),
                ..NodeConfig::default()
            },
            fake_engine::engine_catalog(None, None),
        );
        let err = core
            .runtime()
            .block_on(core.chat("hi".into(), fake_engine::engine_model(), None))
            .expect_err("refused");
        match err {
            AppError::EngineRefused {
                refusal: eidola_app_core::EngineRefusal::UnknownWeights { sha256 },
                ..
            } => assert_eq!(sha256, other),
            other => panic!("{other:?}"),
        }
        assert!(
            node.asked().is_empty(),
            "nothing of the conversation is sent"
        );

        let (node, core, _dir) = fake_engine::core_with_engine(
            NodeConfig {
                model_id: "mimo-dev".into(),
                ..NodeConfig::default()
            },
            fake_engine::engine_catalog(None, None),
        );
        let err = core
            .runtime()
            .block_on(core.chat("hi".into(), fake_engine::engine_model(), None))
            .expect_err("refused");
        assert!(
            matches!(
                err,
                AppError::EngineRefused {
                    refusal: eidola_app_core::EngineRefusal::UnpinnedModelName,
                    ..
                }
            ),
            "{err:?}"
        );
        assert!(node.asked().is_empty());

        let (node, core, _dir) = engine_setup(Vec::new());
        let err = core
            .runtime()
            .block_on(core.chat(
                "hi".into(),
                format!("sha256:{}@{ENGINE_ID}", "a".repeat(64)),
                None,
            ))
            .expect_err("refused");
        assert!(matches!(err, AppError::ModelUnavailable { .. }), "{err:?}");
        assert!(node.asked().is_empty());
    });
}

/// Without a token nothing is sent at all.
#[test]
fn a_direct_engine_without_a_token_is_sent_nothing() {
    run(|| {
        let (node, core, _dir) = engine_setup(Vec::new());
        core.runtime()
            .block_on(core.clear_engine_token(ENGINE_ID))
            .expect("clear");
        let err = core
            .runtime()
            .block_on(core.chat("hi".into(), fake_engine::engine_model(), None))
            .expect_err("refused");
        assert!(
            matches!(
                err,
                AppError::EngineRefused {
                    refusal: eidola_app_core::EngineRefusal::NoToken,
                    ..
                }
            ),
            "{err:?}"
        );
        assert!(node.received().is_empty());
    });
}

/// **Account setup is refused at a direct engine and turns nothing on**: an
/// engine holds no account, so a setup step naming one (a surface, or the
/// CLI's `--backend`) is refused, and a disabled engine stays disabled.
#[test]
fn account_setup_at_a_direct_engine_is_refused_and_enables_nothing() {
    run(|| {
        let (node, core, _dir) = engine_setup(Vec::new());
        core.runtime()
            .block_on(core.set_backend_enabled(ENGINE_ID.to_string(), false))
            .expect("disable");
        let ticket = core.account_setup_ticket();
        let err = core
            .runtime()
            .block_on(core.enter_account_setup(ENGINE_ID, ticket))
            .expect_err("an engine has no account to set up");
        assert!(matches!(err, AppError::Config { .. }), "{err:?}");
        let enabled = core
            .runtime()
            .block_on(core.list_backends())
            .expect("list")
            .into_iter()
            .find(|b| b.id == ENGINE_ID)
            .expect("the engine")
            .enabled;
        assert!(!enabled, "setup turned nothing on");
        let ticket = core.account_setup_ticket();
        core.runtime()
            .block_on(core.leave_account_setup(ENGINE_ID, ticket))
            .expect("leaving changes nothing");
        assert_eq!(node.connections(), 0);
    });
}

/// **A direct engine's catalog route is its trust domain**: it is read
/// without error (the registry read that asks every backend's route must not
/// fail on an engine), it stands across a token write, and it moves with the
/// engine's address and its transport.
#[test]
fn a_direct_engines_catalog_route_moves_with_its_trust_not_its_token() {
    run(|| {
        let (_node, core, _dir) = engine_setup(Vec::new());
        let route = |core: &AppCore| {
            core.runtime()
                .block_on(core.catalog_route(ENGINE_ID.to_string()))
                .expect("an engine has a route")
        };
        let first = route(&core);
        core.runtime()
            .block_on(core.set_engine_token(ENGINE_ID, "another-token-0123456789".into()))
            .expect("token");
        assert_eq!(route(&core), first, "a token moves no route");
        core.runtime()
            .block_on(core.clear_engine_token(ENGINE_ID))
            .expect("clear");
        assert_eq!(route(&core), first);
        core.runtime()
            .block_on(core.set_base_url(ENGINE_ID, "http://127.0.0.1:9/elsewhere".into()))
            .expect("address");
        let moved = route(&core);
        assert_ne!(moved, first, "a new address is a new route");
        core.runtime()
            .block_on(core.set_backend_transport(
                ENGINE_ID.to_string(),
                eidola_app_core::TransportSetting::TOR,
            ))
            .expect("transport");
        assert_ne!(route(&core), moved, "another transport is another route");
    });
}

/// **A disabled direct engine is sent nothing, whoever asks**: asking it
/// which model it serves, a turn and a chore on it are each refused before a
/// connection is opened, as a disabled gateway's are; enabled again, it is
/// reached as before.
#[test]
fn a_disabled_direct_engine_is_sent_nothing_whoever_asks() {
    run(|| {
        let (node, core, _dir) = engine_setup(vec![NodeReply::text("an answer")]);
        let model = fake_engine::engine_model();
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        let first = core
            .runtime()
            .block_on(core.chat_stream_reply("hi".into(), model.clone(), None, None, tx))
            .expect("a turn while enabled");
        let space = first.space_id.clone();
        core.runtime()
            .block_on(core.set_space_router_model(space.clone(), Some(model.clone())))
            .expect("the engine summarizes the space");
        core.runtime()
            .block_on(core.set_backend_enabled(ENGINE_ID.to_string(), false))
            .expect("disable");
        let before = node.connections();

        let disabled = |e: &AppError| matches!(e, AppError::BackendDisabled { backend } if backend == ENGINE_ID);
        let err = core
            .runtime()
            .block_on(core.backend_models(ENGINE_ID.to_string()))
            .expect_err("no check");
        assert!(disabled(&err), "{err:?}");
        let err = core
            .runtime()
            .block_on(core.chat("again".into(), model.clone(), Some(space.clone())))
            .expect_err("no turn");
        // The turn is refused where it is routed, before any client is built.
        assert!(
            disabled(&err) || matches!(err, AppError::NotConfigured { .. }),
            "{err:?}"
        );
        let _ = core
            .runtime()
            .block_on(core.test_refresh_branch_summaries(space.clone()));
        assert_eq!(node.connections(), before, "nothing reached the node");

        core.runtime()
            .block_on(core.set_backend_enabled(ENGINE_ID.to_string(), true))
            .expect("enable");
        core.runtime()
            .block_on(core.backend_models(ENGINE_ID.to_string()))
            .expect("asked again once enabled");
        assert!(node.connections() > before);
    });
}

/// **A direct engine holds no account and no wallet**: the registry refuses
/// an account, and the schema refuses one too, as it refuses a token to a
/// gateway.
#[test]
fn a_direct_engine_holds_no_account_or_credential() {
    run(|| {
        let (_node, core, _dir) = engine_setup(Vec::new());
        let err = core
            .runtime()
            .block_on(core.set_account_credentials(
                ENGINE_ID,
                "00000000-0000-0000-0000-000000000001".into(),
                "secret".into(),
            ))
            .expect_err("no account on an engine");
        assert!(matches!(err, AppError::Config { .. }), "{err:?}");
        let err = core
            .runtime()
            .block_on(core.set_engine_token("eidola", FAKE_TOKEN.into()))
            .expect_err("no token on a gateway");
        assert!(matches!(err, AppError::Config { .. }), "{err:?}");
        assert!(
            core.runtime()
                .block_on(core.test_insert_wallet_root(ENGINE_ID))
                .is_err(),
            "the schema refuses a wallet row of an engine's"
        );
        let info = core
            .runtime()
            .block_on(core.list_backends())
            .unwrap()
            .into_iter()
            .find(|b| b.id == ENGINE_ID)
            .unwrap();
        assert_eq!(info.role, Some(eidola_app_core::EidolaRole::Engine));
        // What travels over the control socket never holds the token.
        assert!(!serde_json::to_string(&info).unwrap().contains(FAKE_TOKEN));
        let trust = core
            .runtime()
            .block_on(core.engine_trust(ENGINE_ID))
            .unwrap();
        assert!(trust.has_token);
        assert!(!format!("{trust:?}").contains(FAKE_TOKEN));
    });
}

/// **An answer that reaches the model's limit is written continuable, and the
/// reader's continuation goes to the node as a node continuation**: the
/// partial message, `incomplete`, which the node's
/// parser accepts, pinned to the weights that wrote it.
#[test]
fn a_direct_engines_answer_at_its_limit_is_continued_by_the_reader() {
    run(|| {
        let (node, core, _dir) = engine_setup(vec![
            NodeReply::AtItsLimit("the first half ".into()),
            NodeReply::text("and the rest."),
        ]);
        let first = core
            .runtime()
            .block_on(core.chat("hi".into(), fake_engine::engine_model(), None))
            .expect("the turn completes");
        assert!(first.truncated);
        assert!(
            first.continuable,
            "the node said it can be continued exactly"
        );
        assert_eq!(
            node.asked()[0].json()["max_output_tokens"],
            4_096,
            "the model's whole declared limit at once"
        );
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        let (result, _) = core.runtime().block_on(async {
            let cont = core.continue_stream(first.response_action_id.clone().unwrap(), tx);
            tokio::join!(cont, collect_deltas(rx))
        });
        let result = result.expect("continued");
        assert_eq!(result.content, "the first half and the rest.");
        let chats = node.asked();
        assert_eq!(chats.len(), 2);
        let body = chats[1].json();
        assert_eq!(body["model"], FAKE_WEIGHTS);
        let last = body["input"].as_array().unwrap().last().unwrap().clone();
        assert_eq!(last["status"], "incomplete");
        assert_eq!(last["role"], "assistant");
        assert_eq!(last["content"], "the first half ");
        assert!(
            node.refused_bodies().is_empty(),
            "{:?}",
            node.refused_bodies()
        );
    });
}

/// A tool round on a direct engine is a tool round: the call is executed and
/// its result goes back in a body the node accepts.
#[test]
fn a_direct_engines_tool_round_runs_through_the_loop() {
    run(|| {
        let (node, core, _dir) = engine_setup(vec![
            NodeReply::ToolCall {
                name: "echo".into(),
                arguments: r#"{"text":"ping"}"#.into(),
            },
            NodeReply::text("pong, it said"),
        ]);
        core.register_tool(std::sync::Arc::new(EchoTool))
            .expect("register the tool");
        let result = core
            .runtime()
            .block_on(core.chat("hi".into(), fake_engine::engine_model(), None))
            .expect("the turn completes");
        assert_eq!(result.content, "pong, it said");
        let chats = node.asked();
        assert_eq!(chats.len(), 2);
        let input = chats[1].json()["input"].as_array().unwrap().clone();
        assert!(
            input.iter().any(|i| i["type"] == "function_call_output"),
            "the result went back"
        );
        assert!(
            node.refused_bodies().is_empty(),
            "{:?}",
            node.refused_bodies()
        );
    });
}

/// **A key is sent where the pin declares a prefix cache**, claimed when the
/// body is written as a gateway turn's is: one lineage's turns share it, and
/// nothing is declared (that is pricing).
#[test]
fn a_direct_engine_with_a_prefix_cache_is_sent_its_lineages_key() {
    run(|| {
        let (node, core, _dir) = fake_engine::core_with_engine(
            NodeConfig::default(),
            fake_engine::engine_catalog(
                Some(eidola_app_core::direct_engine::EnginePromptCache {
                    idle_ttl_secs: 900,
                    max_age_secs: 7_200,
                }),
                None,
            ),
        );
        let first = core
            .runtime()
            .block_on(core.chat("hi".into(), fake_engine::engine_model(), None))
            .expect("the turn completes");
        core.runtime()
            .block_on(core.chat(
                "again".into(),
                fake_engine::engine_model(),
                Some(first.space_id.clone()),
            ))
            .expect("the turn completes");
        let keys: Vec<String> = node
            .asked()
            .iter()
            .map(|c| c.json()["cache_key"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(keys.len(), 2);
        assert_eq!(keys[0], keys[1], "one lineage, one key");
        assert!(eidola_common::engine_protocol::is_cache_key_text(&keys[0]));
        for chat in node.asked() {
            assert!(chat.json().get("cached_prefix").is_none());
        }
        assert!(
            node.refused_bodies().is_empty(),
            "{:?}",
            node.refused_bodies()
        );
    });
}

/// **An engine's pins are its one model's**: nothing before a discovery has
/// passed, then the pins of the weights it serves and of no other catalog row.
#[test]
fn a_direct_engines_pins_are_its_one_model() {
    run(|| {
        let (_node, core, _dir) = engine_setup(Vec::new());
        assert_eq!(
            core.model_pins(ENGINE_ID),
            Vec::<(String, String)>::new(),
            "nothing before a discovery"
        );
        core.runtime()
            .block_on(core.chat("hi".into(), fake_engine::engine_model(), None))
            .expect("the turn completes");
        assert_eq!(
            core.model_pins(ENGINE_ID),
            vec![(
                fake_engine::FAKE_TAG.to_string(),
                format!(
                    "{}@sha256:{FAKE_WEIGHTS}@{ENGINE_ID}",
                    fake_engine::FAKE_TAG
                )
            )],
            "only the weights it serves, though the catalog lists others"
        );
        // A write to the backend forgets it until the next discovery.
        core.runtime()
            .block_on(core.set_engine_token(ENGINE_ID, FAKE_TOKEN.into()))
            .expect("set");
        assert!(core.model_pins(ENGINE_ID).is_empty());
    });
}

/// **A chore on a direct engine** (the branch summarizer, through the chore
/// runner the may-decline router shares): sent as a node request — token,
/// weights header, the bare hash, a body the node
/// accepts — and its answer written, with nothing billed.
#[test]
fn a_chore_on_a_direct_engine_is_sent_what_its_node_accepts() {
    run(|| {
        let (node, core, _dir) = engine_setup(vec![NodeReply::text("a short precis")]);
        let model = fake_engine::engine_model();
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        let first = core
            .runtime()
            .block_on(core.chat_stream_reply(
                "How do tides work?".into(),
                model.clone(),
                None,
                None,
                tx,
            ))
            .expect("first turn");
        let space = first.space_id.clone();
        let i1 = first.response_action_id.clone().unwrap();
        core.runtime()
            .block_on(core.post_reply("And why two?".into(), Some(space.clone()), Some(i1.clone())))
            .expect("post");
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        core.runtime()
            .block_on(core.chat_stream_reply(
                "What about spring tides?".into(),
                model.clone(),
                Some(space.clone()),
                Some(i1),
                tx,
            ))
            .expect("branch turn");
        let before = node.asked().len();
        core.runtime()
            .block_on(core.set_space_router_model(space.clone(), Some(model.clone())))
            .expect("set the utility model");
        core.runtime()
            .block_on(core.test_refresh_branch_summaries(space.clone()))
            .expect("summary pass");
        let chats = node.asked();
        assert_eq!(chats.len(), before + 1, "one summary call");
        let chore = &chats[before];
        assert!(
            chore.json()["input"][0]["content"]
                .as_str()
                .is_some_and(|c| c.starts_with(chat_harness::SUMMARY_PROMPT_HEAD)),
            "the summarizer's prompt"
        );
        assert_eq!(
            chore.authorization.as_deref(),
            Some(format!("Bearer {FAKE_TOKEN}").as_str())
        );
        assert_eq!(chore.weights.as_deref(), Some(FAKE_WEIGHTS));
        assert_eq!(chore.json()["model"], FAKE_WEIGHTS);
        assert!(chore.json().get("credentials").is_none());
        assert!(
            node.refused_bodies().is_empty(),
            "{:?}",
            node.refused_bodies()
        );
        let summaries = core
            .runtime()
            .block_on(core.test_space_actions(space))
            .expect("actions")
            .into_iter()
            .filter(|a| a.action_type == eidola_app_core::ActionType::Checkpoint)
            .count();
        assert_eq!(summaries, 1, "the summary is written");
    });
}

/// **Removing an engine keeps its token for a restore, and re-adding its id
/// drops it**: a token belongs to the configuration it was set for. An engine
/// holds nothing else, so its removal asks about nothing.
#[test]
fn an_engines_token_is_restored_with_it_and_dropped_by_a_new_configuration() {
    run(|| {
        let (node, core, _dir) = engine_setup(Vec::new());
        let has_token = |core: &AppCore| {
            core.runtime()
                .block_on(core.engine_trust(ENGINE_ID))
                .expect("trust")
                .has_token
        };
        assert!(
            !core
                .runtime()
                .block_on(core.backend_holdings(ENGINE_ID.into()))
                .unwrap()
                .holds_anything()
        );
        core.runtime()
            .block_on(core.remove_backend(ENGINE_ID.into()))
            .expect("an engine is removed asking about nothing");
        core.runtime()
            .block_on(core.restore_backend(ENGINE_ID.into()))
            .expect("restored");
        assert!(has_token(&core), "restored as it was, token included");
        core.runtime()
            .block_on(core.remove_backend(ENGINE_ID.into()))
            .expect("removed again");
        fake_engine::add_engine(&core, &node.base_url);
        assert!(
            !has_token(&core),
            "a new configuration starts with no token"
        );
    });
}

/// **A node that keeps padding without progress is ended by the whole-exchange
/// bound**, on a turn and a chore: padding proves the node
/// and the path are alive, so it keeps the idle bound from firing, and the
/// bound on the whole exchange is what ends it.
#[test]
fn a_node_padding_without_progress_is_ended_by_the_request_bound() {
    run(|| {
        let bound = std::time::Duration::from_millis(800);
        let (_node, core, _dir) = engine_setup(vec![NodeReply::PadForever]);
        core.test_set_engine_liveness(fake_engine::short_liveness(bound));
        let started = std::time::Instant::now();
        let result = {
            let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
            core.runtime()
                .block_on(async {
                    let chat = core.chat_stream("hi".into(), fake_engine::engine_model(), None, tx);
                    tokio::join!(chat, collect_deltas(rx))
                })
                .0
        };
        assert!(result.is_err(), "never an answer");
        assert!(
            started.elapsed() < std::time::Duration::from_secs(10),
            "ended by the bound, after {:?}",
            started.elapsed()
        );
        // A chore: the summarizer's request to the same node.
        let (_node, core, _dir) = engine_setup(vec![NodeReply::text("an answer")]);
        let model = fake_engine::engine_model();
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        let first = core
            .runtime()
            .block_on(core.chat_stream_reply("tides?".into(), model.clone(), None, None, tx))
            .expect("first turn");
        let space = first.space_id.clone();
        let i1 = first.response_action_id.clone().unwrap();
        core.runtime()
            .block_on(core.post_reply("two?".into(), Some(space.clone()), Some(i1.clone())))
            .expect("post");
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
        core.runtime()
            .block_on(core.chat_stream_reply(
                "spring?".into(),
                model.clone(),
                Some(space.clone()),
                Some(i1),
                tx,
            ))
            .expect("branch turn");
        drop(_node);
        let (padding, core2, _dir2) = engine_setup(vec![NodeReply::PadForever]);
        drop(core2);
        // Point the engine at the padding node, under its own token.
        core.runtime()
            .block_on(core.set_base_url(ENGINE_ID, padding.base_url.clone()))
            .expect("point at the padding node");
        core.test_set_engine_liveness(fake_engine::short_liveness(bound));
        core.runtime()
            .block_on(core.set_space_router_model(space.clone(), Some(model)))
            .expect("set the utility model");
        let started = std::time::Instant::now();
        let _ = core
            .runtime()
            .block_on(core.test_refresh_branch_summaries(space.clone()));
        assert!(
            started.elapsed() < std::time::Duration::from_secs(10),
            "the chore ended by the bound, after {:?}",
            started.elapsed()
        );
        assert_eq!(
            core.runtime()
                .block_on(core.test_space_actions(space))
                .unwrap()
                .iter()
                .filter(|a| a.action_type == eidola_app_core::ActionType::Checkpoint)
                .count(),
            0,
            "no summary from a node that never answered"
        );
    });
}

// Opt-in test of the actual local CPU stack (no mock HTTP override). Kept
// out of ordinary unit runs because it downloads/loads the released model.
#[path = "chat_harness/local_stack.rs"]
mod local_stack;

#[test]
#[ignore = "requires just dev, Docker and the released Qwen3.5-2B checkpoint"]
fn local_cpu_stack_completes_a_paid_turn() {
    run(local_stack::paid_turn);
}

/// An answer lost between the gateway and the client, on the real stack.
#[test]
#[ignore = "requires just dev, Docker and the released Qwen3.5-2B checkpoint"]
fn local_cpu_stack_goes_on_with_lost_streams() {
    run(local_stack::lost_streams);
}

/// The last of a stream lost there: its refund, or what follows a tool call.
#[test]
#[ignore = "requires just dev, Docker and the released Qwen3.5-2B checkpoint"]
fn local_cpu_stack_settles_lost_stream_ends() {
    run(local_stack::lost_ends);
}

/// A summary response in flight can settle after archival even when reading
/// fails, without writing a checkpoint or stranding the paid request's hold.
#[test]
fn an_archived_turns_failed_summary_still_settles() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            summary: chat_harness::SummaryBehavior::ReplyPaddedPastCeiling("Tides.".into()),
            ..MockConfig::default()
        });
        with_account(&core);
        let space = branched_eidola_space(&core);
        core.runtime()
            .block_on(core.post("How high do spring tides get?".into(), Some(space.clone())))
            .expect("second eligible branch");
        core.runtime()
            .block_on(core.set_space_router_model(
                space.clone(),
                Some(chat_harness::ROUTER_REMOTE_MODEL.into()),
            ))
            .expect("remote utility");
        core.test_take_summary_triggers();
        let mut window =
            core.test_open_window(eidola_app_core::test_seams::Window::SummaryResponse);
        std::thread::scope(|scope| {
            let pass = scope.spawn(|| {
                core.runtime()
                    .block_on(core.test_refresh_branch_summaries(space.clone()))
            });
            let resume = core
                .runtime()
                .block_on(async {
                    tokio::time::timeout(std::time::Duration::from_secs(10), window.recv()).await
                })
                .expect("summary reaches response")
                .expect("pause handle");
            drop(window);
            core.runtime()
                .block_on(core.archive_space(space.clone()))
                .expect("archive");
            resume.send(()).expect("resume response read");
            pass.join()
                .expect("pass finishes")
                .expect("summary degrades");
        });
        assert_eq!(
            mock.chat_bodies()
                .iter()
                .filter(|body| body["messages"][0]["content"]
                    .as_str()
                    .is_some_and(|text| text.starts_with(chat_harness::SUMMARY_PROMPT_HEAD)))
                .count(),
            1,
            "the failed response cannot start a second summary after archival"
        );
        assert_settled(&core);
        let actions = core
            .runtime()
            .block_on(core.test_space_actions(space))
            .unwrap();
        assert!(
            actions
                .iter()
                .all(|a| a.action_type != eidola_app_core::ActionType::Checkpoint)
        );
    });
}

/// A summary header timeout keeps its spend proof when immediate recovery
/// fails, so the wallet's next recovery can settle the same credential.
#[test]
fn a_summary_header_timeout_keeps_a_recoverable_spend() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            summary: chat_harness::SummaryBehavior::StallHeaders,
            refund: RefundMode::FailFirst(1),
            ..MockConfig::default()
        });
        external_backend(&core, &mock.base_url);
        let space = branched_external_space(&core);
        with_account(&core);
        core.test_set_summary_headers_timeout(std::time::Duration::from_secs(1));
        core.runtime().block_on(async {
            core.set_space_router_model(
                space.clone(),
                Some(chat_harness::ROUTER_REMOTE_MODEL.into()),
            )
            .await
            .unwrap();
            core.test_take_summary_triggers();
            let mut changes = core.subscribe_changes();
            tokio::time::timeout(
                std::time::Duration::from_secs(10),
                core.test_refresh_branch_summaries(space.clone()),
            )
            .await
            .expect("summary times out and attempts recovery")
            .unwrap();
            assert_eq!(mock.refund_hits(), 1);
            assert!(mock.chat_spends().last().unwrap().is_some());
            let wallet = core.wallet_lifecycle("eidola").await.unwrap();
            let held = wallet
                .iter()
                .find(|c| c.state == "spending")
                .expect("a timeout must not release an accepted spend as unsent");
            assert!(drain(&mut changes).contains(&Change::Wallet("eidola".into())));
            assert_eq!(
                core.recover_spending_credentials("eidola").await.unwrap(),
                vec![held.nonce.clone()],
                "the persisted spend proof recovers the same credential"
            );
            assert_eq!(mock.refund_hits(), 2);
            assert!(drain(&mut changes).contains(&Change::Wallet("eidola".into())));
            assert!(
                core.test_space_actions(space)
                    .await
                    .unwrap()
                    .iter()
                    .all(|a| a.action_type != eidola_app_core::ActionType::Checkpoint)
            );
        });
        assert_settled(&core);
    });
}

// ---------------------------------------------------------------------------
// The account service, apart from the gateway
// ---------------------------------------------------------------------------

/// **Account requests reach only the account service the gateway names, and
/// spends only the gateway**: an account call, an explicit conversion (debited
/// at the account service, signed at the gateway) and a paid turn leave no
/// account credentials at the gateway, no spend at the account service and
/// nothing at the wrong host; and the gateway is asked where its account
/// service is once, then the answer is kept.
#[test]
fn account_requests_reach_only_the_account_service_and_spends_only_the_gateway() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig::default());
        with_account(&core);
        let rt = core.runtime();
        rt.block_on(core.account_balances("eidola"))
            .expect("an account call");
        rt.block_on(core.account_allocate("eidola", DEFAULT_ALLOCATION_CREDITS))
            .expect("a conversion");
        assert_eq!(mock.issuance_debits(), 1, "debited at the account service");
        assert_eq!(mock.signature_requests(), 1, "signed at the gateway");
        assert_eq!(
            active_credentials(&core),
            vec![(DEFAULT_ALLOCATION_CREDITS, 0)]
        );
        rt.block_on(core.chat("How do tides work?".into(), MODEL.into(), None))
            .expect("a paid turn");
        assert!(mock.chat_spends().iter().any(Option::is_some), "it spent");
        rt.block_on(core.account_portal("eidola"))
            .expect("a portal link");
        assert_eq!(
            rt.block_on(core.account_service_url("eidola"))
                .expect("named"),
            mock.accounts_base_url
        );
        assert_eq!(mock.account_service_lookups(), 1, "asked once, then kept");
        assert!(mock.account_service_requests() >= 3);
        mock.assert_hosts_kept_apart();
    });
}

/// **An account service the gateway names at an address this app will not
/// use is refused before anything is sent to it**: plain `http` off this
/// machine. Nothing is kept of the refusal: once the gateway names a usable
/// one, it is used.
#[test]
fn an_account_service_named_at_an_unusable_address_is_refused() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig::default());
        with_account(&core);
        let rt = core.runtime();
        mock.advertise_account_service("http://accounts.example");
        match rt.block_on(core.account_balances("eidola")) {
            Err(AppError::Network { message }) => {
                assert!(message.contains("will not use"), "{message}")
            }
            other => panic!("expected the address refused, got {other:?}"),
        }
        assert_eq!(
            rt.block_on(core.account_allocate("eidola", DEFAULT_ALLOCATION_CREDITS))
                .map(|_| ())
                .map_err(|e| matches!(e, AppError::Network { .. })),
            Err(true),
            "no conversion either"
        );
        assert_eq!(mock.account_service_requests(), 0, "nothing was sent to it");
        assert_eq!(mock.issuance_requests(), 0);
        assert!(credential_states(&core).is_empty(), "nothing was written");

        mock.advertise_account_service(&mock.accounts_base_url.clone());
        rt.block_on(core.account_balances("eidola"))
            .expect("the usable one is used");
        assert_eq!(mock.account_service_lookups(), 3);
    });
}

/// **A gateway with no account service (`GET /v1/accounts` answers `503`)
/// stops account calls and conversions before anything is written or sent
/// to an account service**, and once it names one, it is asked again.
#[test]
fn a_gateway_without_an_account_service_stops_conversion_before_anything_is_written() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig::default());
        with_account(&core);
        let rt = core.runtime();
        mock.set_account_service_down(true);
        assert!(matches!(
            rt.block_on(core.account_balances("eidola")),
            Err(AppError::Server { status: 503, .. })
        ));
        assert!(matches!(
            rt.block_on(core.account_allocate("eidola", DEFAULT_ALLOCATION_CREDITS)),
            Err(AppError::Server { status: 503, .. })
        ));
        assert_eq!(mock.account_service_requests(), 0);
        assert!(credential_states(&core).is_empty(), "no pre-credential");

        mock.set_account_service_down(false);
        rt.block_on(core.account_allocate("eidola", DEFAULT_ALLOCATION_CREDITS))
            .expect("named now, the conversion goes through");
        assert_eq!(mock.issuance_debits(), 1);
    });
}

/// **A kept account service is forgotten when a request to it fails**, and
/// the gateway is asked again before the next one.
#[test]
fn a_kept_account_service_is_asked_for_again_after_a_failure() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig::default());
        with_account(&core);
        let rt = core.runtime();
        let dead = {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
            format!("http://{}", listener.local_addr().expect("addr"))
        };
        mock.advertise_account_service(&dead);
        rt.block_on(core.account_balances("eidola"))
            .expect_err("nothing listens there");
        assert_eq!(mock.account_service_lookups(), 1);

        mock.advertise_account_service(&mock.accounts_base_url.clone());
        rt.block_on(core.account_balances("eidola"))
            .expect("asked again, and answered");
        assert_eq!(
            mock.account_service_lookups(),
            2,
            "the failed one was forgotten"
        );
        rt.block_on(core.account_balances("eidola"))
            .expect("and kept");
        assert_eq!(mock.account_service_lookups(), 2);
    });
}

/// **The gateway's signature lost after the account was debited is recovered
/// without a second debit**: the issuance stays pending, nothing new is
/// converted beside it, and recovery asks both again under the same
/// idempotency key, the account service answering from what it stored.
#[test]
fn a_lost_signature_is_recovered_without_a_second_debit() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig::default());
        with_account(&core);
        let rt = core.runtime();
        mock.issuance_knobs().lose_signature_next(1);
        rt.block_on(core.account_allocate("eidola", DEFAULT_ALLOCATION_CREDITS))
            .expect_err("the signature never arrived");
        assert_eq!(mock.issuance_debits(), 1);
        assert_eq!(mock.signature_requests(), 1);
        assert!(credential_states(&core).is_empty());

        core.test_set_issuance_settle_age(std::time::Duration::ZERO);
        let recovered = rt
            .block_on(core.recover_pending_issuances("eidola"))
            .expect("recovery")
            .recovered;
        assert_eq!(recovered.len(), 1, "the lost issuance came back");
        assert_eq!(mock.issuance_requests(), 2, "authorized again");
        assert_eq!(mock.issuance_debits(), 1, "and not debited again");
        assert_eq!(mock.signature_requests(), 2, "signed again");
        assert_eq!(
            active_credentials(&core),
            vec![(DEFAULT_ALLOCATION_CREDITS, 0)]
        );
        mock.assert_hosts_kept_apart();
    });
}

/// **A signature the gateway refuses because the key no longer accepts
/// spends (`409`) settles the issuance**: abandoned, never asked for again,
/// and no bar to the next conversion.
#[test]
fn a_signature_refused_for_a_retired_key_is_abandoned() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig::default());
        with_account(&core);
        let rt = core.runtime();
        core.test_set_issuance_settle_age(std::time::Duration::ZERO);
        mock.issuance_knobs().refuse_signing_with(Some(409));
        assert!(matches!(
            rt.block_on(core.account_allocate("eidola", DEFAULT_ALLOCATION_CREDITS)),
            Err(AppError::Server { status: 409, .. })
        ));
        assert_eq!(mock.issuance_debits(), 1, "the debit had happened");
        assert!(
            rt.block_on(core.recover_pending_issuances("eidola"))
                .expect("recovery")
                .recovered
                .is_empty()
        );
        assert_eq!(mock.issuance_requests(), 1, "never asked for again");

        mock.issuance_knobs().refuse_signing_with(None);
        rt.block_on(core.account_allocate("eidola", DEFAULT_ALLOCATION_CREDITS))
            .expect("the next conversion");
        assert_eq!(mock.issuance_debits(), 2);
        assert_eq!(
            active_credentials(&core),
            vec![(DEFAULT_ALLOCATION_CREDITS, 0)]
        );
    });
}

/// **A signature the gateway refuses at the authorization (`401`), for a
/// request or authorization it cannot read (`400`, a disagreement with the
/// account service that read and made them before it debited), or for now
/// (`503`) is kept**, and signed once the gateway accepts it, with no second
/// debit.
#[test]
fn a_signature_refused_for_now_is_kept_until_it_is_signed() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig::default());
        with_account(&core);
        let rt = core.runtime();
        core.test_set_issuance_settle_age(std::time::Duration::ZERO);
        for status in [400, 401, 503] {
            mock.issuance_knobs().refuse_signing_with(Some(status));
            let _ = rt.block_on(core.account_allocate("eidola", DEFAULT_ALLOCATION_CREDITS));
            let _ = rt.block_on(core.recover_pending_issuances("eidola"));
        }
        assert_eq!(mock.issuance_debits(), 1, "one conversion, kept pending");
        assert!(credential_states(&core).is_empty());

        mock.issuance_knobs().refuse_signing_with(None);
        let recovered = rt
            .block_on(core.recover_pending_issuances("eidola"))
            .expect("recovery")
            .recovered;
        assert_eq!(recovered.len(), 1);
        assert_eq!(mock.issuance_debits(), 1);
        assert_eq!(
            active_credentials(&core),
            vec![(DEFAULT_ALLOCATION_CREDITS, 0)]
        );
    });
}

/// **Only Stripe's hosted checkout and billing pages are handed back to
/// open**: a link to anywhere else, or to those hosts but not over plain
/// `https` on its default port, is refused.
#[test]
fn only_stripes_hosted_payment_pages_are_handed_back() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig::default());
        with_account(&core);
        let rt = core.runtime();
        for refused in [
            "https://evil.example/c/pay/cs_test",
            "http://checkout.stripe.com/c/pay/cs_test",
            "https://checkout.stripe.com.evil.example/c/pay",
            "https://checkout.stripe.com:8443/c/pay",
        ] {
            mock.set_payment_url(refused);
            assert!(
                matches!(
                    rt.block_on(core.account_checkout("eidola", "price_1".into())),
                    Err(AppError::Network { .. })
                ),
                "checkout {refused}"
            );
            assert!(
                matches!(
                    rt.block_on(core.account_portal("eidola")),
                    Err(AppError::Network { .. })
                ),
                "portal {refused}"
            );
        }
        for allowed in [
            "https://checkout.stripe.com/c/pay/cs_test_a1#fid=x",
            "https://billing.stripe.com/p/session/test_1",
        ] {
            mock.set_payment_url(allowed);
            let checkout = rt
                .block_on(core.account_checkout("eidola", "price_1".into()))
                .expect("checkout");
            assert_eq!(checkout.url, allowed);
            let portal = rt.block_on(core.account_portal("eidola")).expect("portal");
            assert_eq!(portal.url, allowed);
        }
    });
}

/// **A payment page's session link is kept in the Record**, as every answer
/// is.
#[test]
fn a_payment_pages_link_is_kept_in_the_record() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig::default());
        with_account(&core);
        let rt = core.runtime();
        let link = "https://billing.stripe.com/p/session/test_1";
        mock.set_payment_url(link);
        rt.block_on(core.account_checkout("eidola", "price_1".into()))
            .expect("checkout");
        rt.block_on(core.account_portal("eidola")).expect("portal");
        let rows = rt.block_on(core.list_requests(200, 0)).expect("the Record");
        for (path, member) in [
            ("/v1/account/checkout", "checkout_url"),
            ("/v1/account/portal", "portal_url"),
        ] {
            let row = rows
                .iter()
                .find(|r| r.path == path)
                .unwrap_or_else(|| panic!("{path} is recorded"));
            let detail = rt
                .block_on(core.request_detail(row.id.clone()))
                .expect("detail")
                .expect("a recorded row");
            let body: serde_json::Value =
                serde_json::from_slice(detail.response_body.as_deref().expect("its answer"))
                    .expect("JSON");
            assert_eq!(body[member], link, "{path}");
        }
    });
}

/// Every request holds the maximum across its reachable schedules, including
/// an undeclared resend. Both chat entry points present the exact hold.
#[test]
fn tiered_turns_and_refused_prefix_retries_hold_the_public_request_price() {
    run(move || {
        let mut fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../eidola-common/tests/fixtures/prompt-tier-pricing.json"
        ))
        .unwrap();
        // A declaration must lower the hold to be offered by the client.
        fixture["prompt_tiers"][1]["per_completion_token"]["value"] = 16_000_000.into();
        let config = MockConfig {
            prompt_tiers: fixture["prompt_tiers"].as_array().unwrap().clone(),
            context_length: Some(32768),
            declared_max_output: Some(32768),
            ..declaring_config(ChatBehavior::StreamingWithMetadataRefund)
        };
        let (mock, core, _dir) = setup(config);
        with_account(&core);
        let first = turn(&core, &"x".repeat(7000), None, None);
        let issuances = mock.issuance_requests();
        mock.refuse_next_declared("cached_prefix_missing");
        let mut rx = core.subscribe_changes();
        turn(&core, "Why?", Some(first.space_id.clone()), None);
        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 3);
        assert!(contract_prompt_tokens(&bodies[0]) >= 4001);
        let (cached, new) = declared_prefix(&bodies[1]).unwrap();
        assert!(
            cached + new < 4001,
            "the declaration excludes the highest tier from its hold"
        );
        assert!(contract_prompt_tokens(&bodies[2]) >= 4001);
        assert_eq!(declared_prefix(&bodies[2]), None);
        let charges = mock.chat_charges();
        for index in [0, 2] {
            let bound = u128::from(contract_prompt_tokens(&bodies[index]));
            let output = u128::from(bodies[index]["max_completion_tokens"].as_u64().unwrap());
            assert_eq!(
                charges[index],
                Some(chat_harness::REQUEST_FEE + bound * 4 + output * 16)
            );
        }
        assert_declarations_exact(&mock);
        assert_eq!(mock.issuance_requests(), issuances);
        assert!(spending_credentials(&core).is_empty());
        let changes = drain(&mut rx);
        for change in [
            Change::Space(first.space_id),
            Change::Record,
            Change::Wallet("eidola".into()),
        ] {
            assert!(changes.contains(&change));
        }
        let models = core
            .runtime()
            .block_on(core.available_models("eidola"))
            .unwrap();
        let model = models.iter().find(|m| m.id == MODEL).unwrap();
        assert_eq!(model.prompt_tiers.len(), 2);
        assert_eq!(model.prompt_tiers[1].completion_credits_per_token, 16.0);
    });
}

// ===========================================================================
// Prompt-format preflight before local spend holds
// ===========================================================================

struct StaticTool {
    name: &'static str,
    output: &'static str,
}

impl eidola_app_core::tools::Tool for StaticTool {
    fn name(&self) -> &str {
        self.name
    }

    fn description(&self) -> &str {
        "Test tool."
    }

    fn parameters(&self) -> serde_json::Value {
        serde_json::json!({"type": "object", "properties": {}})
    }

    fn call<'a>(
        &'a self,
        _args: serde_json::Value,
    ) -> std::pin::Pin<
        Box<
            dyn std::future::Future<Output = Result<String, eidola_app_core::tools::ToolError>>
                + Send
                + 'a,
        >,
    > {
        let out = self.output.to_string();
        Box::pin(async move { Ok(out) })
    }
}

/// On a known Eidola prompt format, invalid projected prompts (content,
/// effective tools, assistant-ending turns) are refused before any local spend
/// hold, issuance, or chat request —
/// with privacy-safe diagnostics and clean wallet/bus state.
#[test]
fn a_known_prompt_format_refuses_invalid_prompts_before_any_spend_hold() {
    run(move || {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkEitherTransport,
            declared_architecture: Some("DeepSeekV41Flash"),
            ..MockConfig::default()
        });
        with_account(&core);
        let mut rx = core.subscribe_changes();
        let secret = "SECRET_USER_CANARY_42";
        let prompt = format!("{secret} <\u{ff5c}deepseek_image\u{ff5c}>");
        let err = {
            let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
            core.runtime()
                .block_on(core.chat_stream(prompt, MODEL.into(), None, tx))
                .expect_err("image placeholder must be refused pre-spend")
        };
        assert!(matches!(err, AppError::Config { .. }), "{err:?}");
        assert!(err.to_string().contains("input[1].content"), "{err}");
        assert!(
            !err.to_string().contains(secret),
            "refusal must not quote prompt text: {err}"
        );
        assert_eq!(mock.chat_hits(), 0, "no completion sent");
        assert_eq!(mock.issuance_requests(), 0, "no issuance triggered");
        assert!(spending_credentials(&core).is_empty(), "no spend hold");
        assert!(active_balances(&core).is_empty(), "wallet untouched");

        let space = only_space(&core);
        let changes = drain(&mut rx);
        assert!(changes.contains(&Change::Space(space.clone())));
        assert!(changes.contains(&Change::SpaceIndex));
        assert!(
            !changes.iter().any(|c| matches!(c, Change::Wallet(_))),
            "no wallet change on pre-spend refusal: {changes:?}"
        );
        assert!(
            !changes.iter().any(|c| matches!(c, Change::Account(_))),
            "no account change on pre-spend refusal: {changes:?}"
        );
        let actions = core
            .runtime()
            .block_on(core.test_space_actions(space))
            .expect("actions");
        assert!(
            actions
                .iter()
                .all(|a| a.action_type != eidola_app_core::ActionType::Inference),
            "no inference persisted: {actions:?}"
        );
    });
    // Invalid effective tool schema is also refused pre-spend without quoting
    // the tool name.
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkEitherTransport,
            declared_architecture: Some("DeepSeekV41Flash"),
            ..MockConfig::default()
        });
        with_account(&core);
        core.register_tool(std::sync::Arc::new(StaticTool {
            name: "a::b::SECRET_TOOL_CANARY",
            output: "ok",
        }))
        .expect("register tool");
        let err = core
            .runtime()
            .block_on(core.chat("hello".into(), MODEL.into(), None))
            .expect_err("double-namespaced tool refused on DeepSeek");
        assert!(matches!(err, AppError::Config { .. }), "{err:?}");
        assert!(err.to_string().contains("tools[0]"), "{err}");
        assert!(!err.to_string().contains("SECRET_TOOL_CANARY"), "{err}");
        assert_eq!(mock.chat_hits(), 0);
        assert_eq!(mock.issuance_requests(), 0);
        assert!(spending_credentials(&core).is_empty());
    });

    // DeepSeek-V4.1 refuses a projected conversation ending on `assistant`
    // (an agent asked to respond to its own post in a 2-party linear space).
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkStreaming,
            declared_architecture: Some("DeepSeekV41Flash"),
            ..MockConfig::default()
        });
        with_account(&core);
        let first = turn(&core, "Hello.", None, None);
        let agent = agent_of(&core, &first.space_id);
        let own_post = first.response_action_id.expect("agent inference");
        let hits_before = mock.chat_hits();
        let issuances_before = mock.issuance_requests();
        let balances_before = active_balances(&core);

        let (tx, mut delta_rx) = tokio::sync::mpsc::unbounded_channel();
        let err = core
            .runtime()
            .block_on(core.respond_stream_as(first.space_id.clone(), agent, own_post, tx))
            .expect_err("DeepSeek refuses assistant-ending conversation");
        assert!(matches!(err, AppError::Config { .. }), "{err:?}");
        assert!(err.to_string().contains("input"), "{err}");
        assert_eq!(mock.chat_hits(), hits_before, "no completion sent");
        assert_eq!(mock.issuance_requests(), issuances_before);
        assert!(spending_credentials(&core).is_empty());
        assert_eq!(active_balances(&core), balances_before);
        assert!(delta_rx.try_recv().is_err(), "no deltas streamed");
    });

    // Chore/utility path (`utility_completion` via router) also refuses before
    // any spend hold on a known prompt format and degrades cleanly.
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkEitherTransport,
            declared_architecture: Some("DeepSeekV41Flash"),
            ..MockConfig::default()
        });
        with_account(&core);
        let space = core
            .runtime()
            .block_on(core.create_space(None))
            .expect("space")
            .id;
        add_model_agent(&core, &space, "Ada", "all");
        add_model_agent(&core, &space, "Grace", "all");
        core.runtime()
            .block_on(core.set_space_router_model(space.clone(), Some(MODEL.into())))
            .expect("router model");
        let posted = core
            .runtime()
            .block_on(core.post_reply(
                "SECRET_ROUTER_CANARY <\u{ff5c}deepseek_image\u{ff5c}>".into(),
                Some(space.clone()),
                None,
            ))
            .expect("post");
        let plan = core
            .runtime()
            .block_on(core.plan_notifications(space, posted.action_id))
            .expect("router degrades cleanly on preflight refusal");
        assert!(
            matches!(plan, eidola_app_core::NotificationPlan::Turns(ref t) if t.len() >= 2),
            "expected mechanical fallback plan, got {plan:?}"
        );
        assert_eq!(mock.chat_hits(), 0, "router sent no completion");
        assert_eq!(mock.issuance_requests(), 0, "router triggered no issuance");
        assert!(spending_credentials(&core).is_empty());
    });
}

/// Non-regression counterexamples: a user message anywhere suffices for
/// Qwen3.x (including assistant-ending turns), DeepSeek accepts non-JSON
/// string tool arguments, and unknown or plain routes keep prior wire
/// behavior untouched.
#[test]
fn qwen3_accepts_a_user_anywhere_and_unknown_or_plain_routes_keep_prior_wire_behavior() {
    // Qwen3.5 and Qwen3.8 accept a conversation ending on `assistant` when a
    // user query appears earlier in the history.
    for arch in ["Qwen35Dense2B", "Qwen38Dense27B"] {
        run(move || {
            let (mock, core, _dir) = setup(MockConfig {
                chat: ChatBehavior::OkStreaming,
                declared_architecture: Some(arch),
                ..MockConfig::default()
            });
            with_account(&core);
            let first = turn(&core, "Hello.", None, None);
            let agent = agent_of(&core, &first.space_id);
            let own_post = first.response_action_id.expect("agent inference");
            let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
            core.runtime()
                .block_on(core.respond_stream_as(first.space_id, agent, own_post, tx))
                .unwrap_or_else(|e| panic!("{arch} must accept a user anywhere: {e}"));
            assert_eq!(mock.chat_hits(), 2);
            let last_msg = mock.chat_bodies()[1]["messages"]
                .as_array()
                .unwrap()
                .last()
                .unwrap()
                .clone();
            assert_eq!(last_msg["role"], "assistant");
        });
    }

    // DeepSeek-V4.1 allows non-JSON string tool arguments to replay on round 2.
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ToolCallBadArguments,
            declared_architecture: Some("DeepSeekV41Flash"),
            ..MockConfig::default()
        });
        with_account(&core);
        with_echo_tool(&core);
        let result = core
            .runtime()
            .block_on(core.chat("bad args".into(), MODEL.into(), None))
            .expect("DeepSeek accepts non-JSON string tool arguments");
        assert_eq!(result.content, TOOL_FINAL_CONTENT);
        assert_eq!(mock.chat_hits(), 2);
        assert!(spending_credentials(&core).is_empty());
    });

    // Unknown Eidola route (`declared_architecture: None`) preserves prior
    // wire behavior untouched.
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkEitherTransport,
            declared_architecture: None,
            ..MockConfig::default()
        });
        with_account(&core);
        core.runtime()
            .block_on(core.chat(
                "hi <\u{ff5c}deepseek_image\u{ff5c}>".into(),
                MODEL.into(),
                None,
            ))
            .expect("unknown format keeps prior wire behavior");
        assert_eq!(mock.chat_hits(), 1);
    });

    // Plain OpenAI route preserves prior wire behavior untouched even if its
    // mock catalog carries an architecture field.
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkEitherTransport,
            declared_architecture: Some("DeepSeekV41Flash"),
            ..MockConfig::default()
        });
        external_backend(&core, &mock.base_url);
        core.runtime()
            .block_on(core.chat(
                "hi <\u{ff5c}deepseek_image\u{ff5c}>".into(),
                "ext-model@ext".into(),
                None,
            ))
            .expect("plain route keeps prior wire behavior");
        assert_eq!(mock.chat_hits(), 1);
    });
}

/// When round 2 of a tool loop projects a prompt its known Eidola format
/// refuses, preflight refuses before taking round 2's spend hold, leaves
/// round 1's hold cleanly settled and its trace actions persisted, writes no
/// bogus inference, and never leaks secret tool data.
#[test]
fn a_tool_round_refused_by_a_known_prompt_format_takes_no_second_hold_and_cleans_up() {
    run(move || {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ToolCallBadArguments,
            declared_architecture: Some("Qwen35Dense2B"),
            ..MockConfig::default()
        });
        with_account(&core);
        with_echo_tool(&core);
        let mut rx = core.subscribe_changes();

        let err = {
            let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
            core.runtime()
                .block_on(core.chat_stream("bad args".into(), MODEL.into(), None, tx))
                .expect_err("Qwen3.5 must refuse non-JSON tool call replay before round 2")
        };
        assert!(matches!(err, AppError::Config { .. }), "{err:?}");
        assert!(err.to_string().contains("input[2].arguments"), "{err}");
        assert!(
            !err.to_string().contains("{not json"),
            "refusal must not quote bad arguments: {err}"
        );
        assert_eq!(mock.chat_hits(), 1, "round 2 was never sent");
        assert!(
            spending_credentials(&core).is_empty(),
            "round 1 settled and round 2 took no hold"
        );

        let space = only_space(&core);
        let actions = core
            .runtime()
            .block_on(core.test_space_actions(space.clone()))
            .expect("actions");
        assert!(
            actions
                .iter()
                .any(|a| a.action_type == eidola_app_core::ActionType::ToolCall)
        );
        assert!(
            actions
                .iter()
                .any(|a| a.action_type == eidola_app_core::ActionType::ToolResult)
        );
        assert!(
            actions
                .iter()
                .all(|a| a.action_type != eidola_app_core::ActionType::Inference),
            "no bogus inference after round 2 preflight refusal"
        );
        let changes = drain(&mut rx);
        assert!(changes.contains(&Change::Space(space)));
        assert!(changes.contains(&Change::Record));
    });
    // Streaming tool round whose tool result introduces a forbidden token on
    // DeepSeek-V4.1 refuses before round 2's spend hold without leaking the
    // tool result.
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ToolRoundsStreaming(1),
            declared_architecture: Some("DeepSeekV41Flash"),
            ..MockConfig::default()
        });
        with_account(&core);
        core.register_tool(std::sync::Arc::new(StaticTool {
            name: TOOL_NAME,
            output: "SECRET_TOOL_OUTPUT <\u{ff5c}deepseek_image\u{ff5c}>",
        }))
        .expect("register tool");
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        let err = core
            .runtime()
            .block_on(core.chat_stream("call tool".into(), MODEL.into(), None, tx))
            .expect_err("DeepSeek must refuse image placeholder from tool output");
        assert!(matches!(err, AppError::Config { .. }), "{err:?}");
        assert!(!err.to_string().contains("SECRET_TOOL_OUTPUT"), "{err}");
        assert_eq!(mock.chat_hits(), 1, "round 2 was never sent");
        assert!(spending_credentials(&core).is_empty());
    });
}

/// A historical answer can carry a continuation offer from a catalog that
/// lacked architecture metadata. Once the gateway identifies its format, and
/// that refuses the conversation, both manual entry points must refuse before
/// spending or sending deltas and release the regeneration claim.
#[test]
fn manual_continuation_is_refused_before_spending_when_the_format_now_known_refuses_it() {
    run(|| {
        let (_old_mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::ContinueAfterLength {
                cut: Cut::Answer,
                again: false,
            },
            ..MockConfig::default()
        });
        with_account(&core);
        let first = core
            .runtime()
            .block_on(core.chat(
                "What is <\u{ff5c}deepseek_image\u{ff5c}>?".into(),
                MODEL.into(),
                None,
            ))
            .expect("first turn succeeds");
        assert!(first.continuable, "legacy row trusts the engine verdict");
        let mock = core.runtime().block_on(chat_harness::start(MockConfig {
            declared_architecture: Some("DeepSeekV41Flash"),
            ..MockConfig::default()
        }));
        core.runtime()
            .block_on(core.set_base_url("eidola", mock.base_url.clone()))
            .unwrap();
        let cut_id = first.response_action_id.expect("truncated answer");
        let hits_before = mock.chat_hits();
        let issuances_before = mock.issuance_requests();
        let balances_before = active_balances(&core);

        let err = core
            .runtime()
            .block_on(core.continue_answer(cut_id.clone()))
            .expect_err("DeepSeek refuses its image placeholder");
        assert!(matches!(err, AppError::Config { .. }), "{err:?}");
        assert!(err.to_string().contains("input[1].content"), "{err}");
        assert_eq!(mock.chat_hits(), hits_before);
        assert_eq!(mock.issuance_requests(), issuances_before);
        assert!(spending_credentials(&core).is_empty());
        assert_eq!(active_balances(&core), balances_before);

        // Immediately repeating via `continue_stream` must see the same
        // preflight refusal (proving RegenerationGuard was released) and
        // stream zero deltas.
        let (tx, mut delta_rx) = tokio::sync::mpsc::unbounded_channel();
        let err = core
            .runtime()
            .block_on(core.continue_stream(cut_id, tx))
            .expect_err("streaming continuation refused before spend");
        assert!(matches!(err, AppError::Config { .. }), "{err:?}");
        assert!(err.to_string().contains("input[1].content"), "{err}");
        assert!(delta_rx.try_recv().is_err(), "no deltas before preflight");
        assert_eq!(mock.chat_hits(), hits_before);
        assert!(spending_credentials(&core).is_empty());
        assert_eq!(active_balances(&core), balances_before);
    });
}

/// Retries on a known Eidola prompt format — tool-degrade retry after
/// withdrawing auto-tools and undeclared resend after a 409 cached-prefix
/// refusal — re-validate the final projected body cleanly and settle all
/// holds.
#[test]
fn retries_on_a_known_prompt_format_revalidate_effective_tools_and_undeclared_bodies() {
    // Tool-degrade retry on Qwen3.5.
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::RejectTools,
            declared_architecture: Some("Qwen35Dense2B"),
            ..MockConfig::default()
        });
        with_account(&core);
        let space = branched_eidola_space(&core);
        let result = core
            .runtime()
            .block_on(core.chat("Tell me more.".into(), MODEL.into(), Some(space)))
            .expect("degrade retry succeeds");
        assert_eq!(result.content, chat_harness::STREAM_CONTENT);
        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 4);
        assert!(bodies[2].get("tools").is_some());
        assert!(bodies[3].get("tools").is_none());
        assert!(spending_credentials(&core).is_empty());
    });

    // Undeclared resend after a refused cached-prefix declaration on Qwen3.8.
    run(move || {
        let (mock, core, _dir) = setup(MockConfig {
            declared_architecture: Some("Qwen38Dense27B"),
            ..declaring_config(ChatBehavior::StreamingWithMetadataRefund)
        });
        with_account(&core);
        let first = turn(&core, &long_prompt("one"), None, None);
        let issuances = mock.issuance_requests();
        mock.refuse_next_declared("cached_prefix_missing");
        turn(&core, "Why?", Some(first.space_id), None);
        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 3);
        assert!(declared_prefix(&bodies[1]).is_some());
        assert_eq!(declared_prefix(&bodies[2]), None);
        assert_eq!(mock.issuance_requests(), issuances);
        assert!(spending_credentials(&core).is_empty());
    });
}

// ===========================================================================
// The terms gate: told ahead of a refusal, nothing futile sent while it holds
// ===========================================================================

/// Accept the documents the account service lists, as the owner does after
/// reading them.
fn accept_current_terms(core: &AppCore) {
    let docs = core
        .runtime()
        .block_on(core.current_terms("eidola"))
        .expect("the required documents");
    let standing = core
        .runtime()
        .block_on(core.accept_terms("eidola", docs))
        .expect("acceptance recorded");
    assert!(standing.is_complete(), "got {standing:?}");
}

/// **The owner hears of a terms change before a conversion is refused.** The
/// balance read the account surfaces already make names what is outstanding,
/// and that alone marks the backend in the owner's status, with no issuance
/// sent. Accepting clears both.
#[test]
fn the_balance_read_names_outstanding_terms_before_any_conversion() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig::default());
        with_account(&core);
        mock.issuance_knobs().require_terms(true);

        let balances = core
            .runtime()
            .block_on(core.account_balances("eidola"))
            .expect("balances");
        assert_eq!(balances.terms_outstanding, ["terms_of_service"]);
        assert_eq!(core.terms_required_backends(), ["eidola"]);
        assert_eq!(mock.issuance_requests(), 0, "nothing was asked to convert");

        accept_current_terms(&core);
        assert_eq!(mock.terms_accepts(), 1);
        assert!(core.terms_required_backends().is_empty());
        let balances = core
            .runtime()
            .block_on(core.account_balances("eidola"))
            .expect("balances");
        assert!(balances.terms_outstanding.is_empty());
    });
}

/// **An unattended agent crosses a terms change on its buffer, then stops
/// converting until the owner accepts.** Its held credential keeps paying
/// after enforcement begins, with nothing sent to the account service. The
/// first request the wallet cannot pay reads the balance, which names the
/// terms, and is refused `TermsAcceptanceRequired` without an issuance; every
/// request after that is refused without asking the account service at all,
/// and provisioner passes read the standing in place of issuing. Once the
/// owner accepts, the next request converts and is answered.
#[test]
fn an_agent_crosses_a_terms_change_on_its_buffer_and_resumes_after_acceptance() {
    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            // Every turn is charged its whole hold, so a small buffer runs out.
            settled_charge: Some(u128::MAX),
            ..mid_epoch()
        });
        with_account(&core);
        core.runtime()
            .block_on(core.account_allocate("eidola", 30_000))
            .expect("the buffer");
        assert_eq!(mock.issuance_requests(), 1);

        mock.issuance_knobs().require_terms(true);
        let account_requests = mock.account_service_requests();
        let mut answered = 0;
        let refused = loop {
            match core
                .runtime()
                .block_on(core.chat("next step".into(), MODEL.into(), None))
            {
                Ok(_) => answered += 1,
                Err(e) => break e,
            }
            assert!(answered < 50, "the buffer never ran out");
        };
        assert!(
            answered >= 1,
            "the buffer carried the agent past the change"
        );
        assert!(
            matches!(refused, AppError::TermsAcceptanceRequired { .. }),
            "got {refused:?}"
        );
        assert_eq!(mock.issuance_requests(), 1, "no conversion was attempted");
        assert_eq!(
            mock.account_service_requests(),
            account_requests + 1,
            "the one balance read that named the terms"
        );
        assert_eq!(core.terms_required_backends(), ["eidola"]);

        let account_requests = mock.account_service_requests();
        for _ in 0..3 {
            let err = core
                .runtime()
                .block_on(core.chat("again".into(), MODEL.into(), None))
                .expect_err("still held");
            assert!(
                matches!(err, AppError::TermsAcceptanceRequired { .. }),
                "got {err:?}"
            );
        }
        assert_eq!(
            mock.account_service_requests(),
            account_requests,
            "a held account's requests ask the account service nothing"
        );
        for _ in 0..3 {
            assert_eq!(provision(&core), ProvisionOutcome::TermsRequired);
        }
        assert_eq!(mock.issuance_requests(), 1, "nor does the provisioner");

        accept_current_terms(&core);
        assert!(core.terms_required_backends().is_empty());
        core.runtime()
            .block_on(core.chat("resume".into(), MODEL.into(), None))
            .expect("accepted: the next request converts and is answered");
        assert_eq!(mock.issuance_requests(), 2);
    });
}

/// **A pending issuance the terms gate refused waits for acceptance, then is
/// answered once.** Its original never reached the debit, so the retry meets
/// the gate; it stays pending (an original that passed the gate before the
/// change could still land) and is not asked for again while the account is
/// held: each pass reads the standing in its place. Acceptance on another
/// device is learned from that read, and the next pass's retry is debited
/// and stored once.
#[test]
fn a_pending_issuance_refused_at_the_terms_gate_is_retried_only_after_acceptance() {
    run(|| {
        let (mock, core, _dir) = setup(mid_epoch());
        spend_from_a_small_credential(&core, 100_000);
        core.test_set_issuance_settle_age(std::time::Duration::ZERO);
        mock.issuance_knobs().hold_next(1);
        core.runtime()
            .block_on(core.test_provision_once("eidola"))
            .expect_err("the issuance's answer never came");
        let requests = mock.issuance_requests();
        let debits = mock.issuance_debits();

        mock.issuance_knobs().require_terms(true);
        provision(&core);
        assert_eq!(
            mock.issuance_requests(),
            requests + 1,
            "the retry that met the gate"
        );
        assert_eq!(core.terms_required_backends(), ["eidola"]);
        for _ in 0..3 {
            assert_eq!(provision(&core), ProvisionOutcome::TermsRequired);
        }
        assert_eq!(
            mock.issuance_requests(),
            requests + 1,
            "not asked for again while held"
        );

        // Accepted elsewhere: this profile submits nothing, and learns it.
        mock.issuance_knobs().require_terms(false);
        provision(&core);
        assert!(core.terms_required_backends().is_empty());
        assert_eq!(mock.issuance_requests(), requests + 2);
        assert_eq!(mock.issuance_debits(), debits + 1, "debited once");
        assert!(
            active_credentials(&core).contains(&(DEFAULT_ALLOCATION_CREDITS, 0)),
            "{:?}",
            active_credentials(&core)
        );
    });
}

/// A paid issuance whose answer was lost is still recovered while the terms
/// gate holds the account: the account service answers a stored issuance
/// before its gate, so only what the gate refused waits.
#[test]
fn a_lost_paid_issuance_is_recovered_while_terms_are_outstanding() {
    run(|| {
        let (mock, core, _dir) = setup(mid_epoch());
        spend_from_a_small_credential(&core, 100_000);
        core.test_set_issuance_settle_age(std::time::Duration::ZERO);
        mock.issuance_knobs().lose_next(1);
        core.runtime()
            .block_on(core.test_provision_once("eidola"))
            .expect_err("the answer was lost");
        let debits = mock.issuance_debits();

        mock.issuance_knobs().require_terms(true);
        core.runtime()
            .block_on(core.account_balances("eidola"))
            .expect("balances");
        assert_eq!(core.terms_required_backends(), ["eidola"]);
        let recovered = core
            .runtime()
            .block_on(core.recover_pending_issuances("eidola"))
            .expect("recovery");
        assert_eq!(recovered.recovered.len(), 1);
        assert_eq!(mock.issuance_debits(), debits, "answered from the store");
    });
}

/// **A held account is read again on every provisioner pass, however idle the
/// wallet.** A held account's own requests can make no spend (they are
/// refused without asking), so a hold that waited for activity would never
/// learn of acceptance on another device. Here a profile that has never
/// spent is held by a balance read; passes report the hold and send no
/// issuance, and the pass after acceptance elsewhere ends it.
#[test]
fn an_idle_held_account_learns_of_acceptance_elsewhere() {
    run(|| {
        let (mock, core, _dir) = setup(mid_epoch());
        with_account(&core);
        mock.issuance_knobs().require_terms(true);
        core.runtime()
            .block_on(core.account_balances("eidola"))
            .expect("balances");
        assert_eq!(core.terms_required_backends(), ["eidola"]);

        assert_eq!(provision(&core), ProvisionOutcome::TermsRequired);
        assert_eq!(core.terms_required_backends(), ["eidola"]);

        mock.issuance_knobs().require_terms(false);
        assert_eq!(provision(&core), ProvisionOutcome::Idle);
        assert!(core.terms_required_backends().is_empty());
        assert_eq!(mock.issuance_requests(), 0);
    });
}

/// **A turn reads its own catalog, whatever a proxied lineage keeps.** The
/// local proxy keeps the gateway catalog on a keyed lineage's client for that
/// lineage's next requests; a turn never sees it, and fetches the catalog over
/// its own client as it always does.
#[cfg(feature = "desktop")]
#[test]
fn a_turn_reads_its_own_catalog_beside_a_proxied_lineage_that_keeps_one() {
    use std::sync::Arc;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    async fn proxied(core: &Arc<AppCore>, key: &str) -> u16 {
        let body = serde_json::json!({
            "model": MODEL,
            "input": "hello",
            "prompt_cache_key": "s",
        })
        .to_string();
        let request = format!(
            "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\
             Authorization: Bearer {key}\r\nContent-Type: application/json\r\n\
             Content-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let (client, server) = tokio::io::duplex(1024 * 1024);
        let serving = tokio::spawn(eidola_app_core::proxy::http::serve_connection(
            Arc::clone(core),
            server,
            eidola_app_core::ipc::Shutdown::default(),
        ));
        let (mut reader, mut writer) = tokio::io::split(client);
        writer.write_all(request.as_bytes()).await.expect("write");
        writer.flush().await.expect("flush");
        let mut raw = Vec::new();
        reader.read_to_end(&mut raw).await.expect("read");
        let _ = serving.await;
        String::from_utf8_lossy(&raw)
            .split_whitespace()
            .nth(1)
            .and_then(|code| code.parse().ok())
            .expect("a status")
    }

    run(|| {
        let (mock, core, _dir) = setup(MockConfig {
            chat: ChatBehavior::OkStreaming,
            declared_prompt_cache: Some(supported_prompt_cache()),
            ..MockConfig::default()
        });
        with_account(&core);
        let key = core.runtime().block_on(async {
            core.set_proxy_backend_exposed("eidola".into(), true)
                .await
                .expect("expose");
            core.create_proxy_key("a tool".into())
                .await
                .expect("mint")
                .key
        });
        let core = Arc::new(core);
        let fetches = |act: &dyn Fn()| {
            let before = mock.models_hits();
            act();
            mock.models_hits() - before
        };
        let proxy = || assert_eq!(core.runtime().block_on(proxied(&core, &key)), 200);
        assert_eq!(fetches(&proxy), 1, "the lineage's first request reads it");
        let first = turn(&core, "How do tides work?", None, None);
        assert_eq!(fetches(&proxy), 0, "the lineage keeps it");
        assert_eq!(
            fetches(&|| {
                turn(
                    &core,
                    "And why two a day?",
                    Some(first.space_id.clone()),
                    None,
                );
            }),
            1,
            "a turn reads its own"
        );
    });
}

/// **A version that is not required yet is notice, and nothing else.** The
/// balance read names it with its date, and nothing holds: a request the
/// wallet cannot pay converts and is answered, and a provisioner pass issues.
/// Accepting early clears the notice.
#[test]
fn upcoming_terms_are_named_and_hold_nothing() {
    run(|| {
        let (mock, core, _dir) = setup(mid_epoch());
        with_account(&core);
        mock.issuance_knobs().announce_terms(true);
        let balances = || {
            core.runtime()
                .block_on(core.account_balances("eidola"))
                .expect("balances")
        };

        let read = balances();
        assert!(read.terms_outstanding.is_empty());
        assert_eq!(
            read.terms_upcoming,
            [eidola_app_core::UpcomingTerms {
                document: "terms_of_service".into(),
                version: 2,
                required_at: eidola_app_core::iso_to_ms(chat_harness::TERMS_REQUIRED_AT).unwrap(),
            }]
        );
        assert_eq!(read.terms_upcoming[0].required_date(), "2027-01-15");
        assert!(core.terms_required_backends().is_empty());

        core.runtime()
            .block_on(core.chat("convert".into(), MODEL.into(), None))
            .expect("the conversion is not refused");
        let converted = mock.issuance_requests();
        assert!(converted >= 1, "the turn converted");
        let outcome = provision(&core);
        assert!(
            matches!(outcome, ProvisionOutcome::Issued { .. }),
            "the provisioner goes on issuing, got {outcome:?}"
        );
        assert!(mock.issuance_requests() > converted);
        assert!(core.terms_required_backends().is_empty());

        accept_current_terms(&core);
        assert_eq!(mock.terms_accepts(), 1);
        assert!(balances().terms_upcoming.is_empty());
    });
}

/// **What any balance read learns of the terms is kept for the owner's
/// surfaces, and told once.** A provisioner pass reads the balance before it
/// issues, so an account whose owner opens no account surface is still known
/// to have a version to accept. `Change::Terms` is emitted only when the
/// answer moves; accepting and unlinking the account clear it.
#[test]
fn a_provisioner_pass_learns_of_upcoming_terms() {
    run(|| {
        let (mock, core, _dir) = setup(mid_epoch());
        spend_from_a_small_credential(&core, 100_000);
        assert!(core.account_terms().is_empty());

        mock.issuance_knobs().announce_terms(true);
        let mut rx = core.subscribe_changes();
        let told = |rx: &mut _| drain(rx).iter().filter(|c| **c == Change::Terms).count();
        let outcome = provision(&core);
        assert!(
            matches!(outcome, ProvisionOutcome::Issued { .. }),
            "got {outcome:?}"
        );
        assert_eq!(told(&mut rx), 1);
        let terms = core.account_terms();
        assert!(!terms["eidola"].required);
        assert_eq!(terms["eidola"].upcoming.len(), 1);
        assert_eq!(terms["eidola"].upcoming[0].version, 2);

        let read = || {
            core.runtime()
                .block_on(core.account_balances("eidola"))
                .expect("balances")
        };
        let requests = mock.account_service_requests();
        assert_eq!(core.account_terms(), terms);
        assert_eq!(mock.account_service_requests(), requests, "a local answer");
        read();
        assert_eq!(told(&mut rx), 0, "the same answer again");

        accept_current_terms(&core);
        assert!(core.account_terms().is_empty(), "with no balance read");
        assert_eq!(told(&mut rx), 1);

        mock.issuance_knobs().announce_terms(true);
        read();
        assert_eq!(core.account_terms(), terms);
        assert_eq!(told(&mut rx), 1);
        core.runtime()
            .block_on(core.reset_account("eidola"))
            .expect("reset");
        assert!(core.account_terms().is_empty());
        assert_eq!(told(&mut rx), 1);
    });
}

/// A refusal at the terms gate is told too, with no balance read behind it.
#[test]
fn a_refused_issuance_says_terms_are_required() {
    run(|| {
        let (mock, core, _dir) = setup(mid_epoch());
        with_account(&core);
        mock.issuance_knobs().require_terms(true);
        let mut rx = core.subscribe_changes();
        core.runtime()
            .block_on(core.account_allocate("eidola", 100_000))
            .expect_err("refused at the gate");
        assert!(core.account_terms()["eidola"].required);
        let told = drain(&mut rx);
        assert_eq!(told.iter().filter(|c| **c == Change::Terms).count(), 1);
    });
}
