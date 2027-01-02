//! The complete local development path, on an isolated disposable profile.
#[path = "relay.rs"]
mod relay;

use std::time::{Duration, Instant};

use eidola_app_core::error::AppError;
use eidola_app_core::tools::EchoTool;
use eidola_app_core::{
    ActionType, AppCore, ChatResult, ChatStreamEvent, ExpectedScope, ParticipantUpdate,
    ReasoningEffort, RequestDetail, changes::Change,
};
use eidola_common::items::events::Event;
use relay::{Loss, Relay};
use rustls::pki_types::{CertificateDer, pem::PemObject};

/// The port the local stack's client-facing shim listens on.
const GATEWAY: u16 = 8443;

/// A funded account in a disposable profile whose gateway is reached at `port`.
fn funded(port: u16) -> (AppCore, tempfile::TempDir) {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let certs = root.join(".dev-certs");
    let dir = tempfile::tempdir().unwrap();
    let core = AppCore::new(dir.path().join("config"), dir.path().join("data")).unwrap();
    core.test_trust_tls_root(
        CertificateDer::from_pem_file(certs.join("tls-ca.pem"))
            .unwrap()
            .to_vec(),
    );
    let rt = core.runtime();
    rt.block_on(core.set_base_url("eidola", format!("https://localhost:{port}")))
        .unwrap();
    rt.block_on(core.trust_measurement(
        "eidola",
        std::env::var("DEV_MEASUREMENT").unwrap_or_else(|_| "00".repeat(48)),
        "00".repeat(32),
        "0x30133".into(),
    ))
    .unwrap();
    rt.block_on(core.set_hardware_root_ca(
        "eidola",
        std::fs::read_to_string(certs.join("ark.pem")).unwrap(),
    ))
    .unwrap();
    rt.block_on(core.set_hardware_intermediate_ca(
        "eidola",
        std::fs::read_to_string(certs.join("ask.pem")).unwrap(),
    ))
    .unwrap();
    let terms = rt.block_on(core.current_terms("eidola")).unwrap();
    assert!(
        terms.is_empty(),
        "this test is only for the disposable local stack"
    );
    let account = rt.block_on(core.account_create("eidola", vec![])).unwrap();
    let funded = std::process::Command::new(root.join("scripts/dev-credit.sh"))
        .args([&account.id, "1000000"])
        .output()
        .unwrap();
    assert!(
        funded.status.success(),
        "{}",
        String::from_utf8_lossy(&funded.stderr)
    );
    assert_eq!(
        rt.block_on(core.account_balances("eidola"))
            .unwrap()
            .available,
        1_000_000
    );
    (core, dir)
}

pub fn paid_turn() {
    let (core, _dir) = funded(GATEWAY);
    let rt = core.runtime();
    let mut changes = core.subscribe_changes();
    let answer = rt
        .block_on(core.chat(
            "Reply with just the word hello, without punctuation.".into(),
            "qwen3.5-2b@eidola".into(),
            None,
        ))
        .expect("a paid turn through client, gateway and CPU engine");
    eprintln!("CPU stack answer: {}", answer.content);
    assert!(!answer.content.trim().is_empty());
    assert!(answer.output_tokens.is_some_and(|n| n > 0));
    assert!(answer.credits_charged > 0);
    assert!(answer.response_action_id.is_some());
    assert!(
        rt.block_on(core.wallet_spending_credentials("eidola"))
            .unwrap()
            .is_empty(),
        "the refund settled the hold"
    );
    let changes = super::drain(&mut changes);
    assert!(changes.contains(&Change::Wallet("eidola".into())));
    assert!(changes.contains(&Change::Record));
    assert!(changes.contains(&Change::Space(answer.space_id.clone())));

    // A round that calls a tool, in a conversation that sends the first answer
    // back, and a turn that sends the call and its result back.
    core.register_tool(std::sync::Arc::new(EchoTool)).unwrap();
    for prompt in [
        "Call the echo tool with the text \"high tide\", then tell me what it returned.",
        "Which text did the tool return? Answer without calling a tool.",
    ] {
        let turn = rt
            .block_on(core.chat(
                prompt.into(),
                "qwen3.5-2b@eidola".into(),
                Some(answer.space_id.clone()),
            ))
            .expect("a further paid turn");
        eprintln!("CPU stack answer: {}", turn.content);
        assert!(!turn.content.trim().is_empty());
        assert!(turn.credits_charged > 0);
    }
    let actions = rt
        .block_on(core.test_space_actions(answer.space_id))
        .unwrap();
    for kind in [ActionType::ToolCall, ActionType::ToolResult] {
        assert!(actions.iter().any(|a| a.action_type == kind), "{kind:?}");
    }
    assert!(
        rt.block_on(core.wallet_spending_credentials("eidola"))
            .unwrap()
            .is_empty(),
        "every refund settled its hold"
    );
    let asked: Vec<_> = rt
        .block_on(core.list_requests(50, 0))
        .unwrap()
        .into_iter()
        .filter(|r| r.path == super::chat_harness::items::PATH)
        .collect();
    assert!(asked.len() >= 4, "{asked:?}");
    assert!(asked.iter().all(|r| r.response_status == Some(200)));
}

const MODEL: &str = "qwen3.5-2b@eidola";
const SEED: u32 = 7;
/// The longest a turn may take: a lost stream's request is asked about for 90 s
/// at most, three times, and the rest is the CPU's time to answer.
const TURN_LIMIT: Duration = Duration::from_secs(900);
/// What the gateway writes to a client's stream at most once in, and a node to
/// the gateway's.
const FRAME: Duration = Duration::from_millis(50);
const NODE_FRAME: Duration = Duration::from_millis(20);

/// Lose the stream once a buffer has grown by `grown` bytes since the last
/// loss, and `after` has then passed.
#[derive(Clone, Copy)]
struct Lose {
    how: Loss,
    thinking: bool,
    grown: usize,
    after: Duration,
}

/// What the client was shown, when.
#[derive(Clone, Copy, Debug)]
struct Shown {
    at: Instant,
    content: usize,
    reasoning: usize,
    what: What,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum What {
    Text,
    Rewind,
    Reconnecting(bool),
}

struct Turn {
    result: Result<ChatResult, AppError>,
    content: String,
    reasoning: String,
    shown: Vec<Shown>,
    lost: Vec<Instant>,
    took: Duration,
    requests: Vec<Request>,
}

/// A spend the wallet was seen waiting for the refund of.
struct Held {
    nonce: String,
    from: Instant,
    until: Instant,
}

/// One request of a turn, as the Record keeps it.
struct Request {
    detail: RequestDetail,
    sent: serde_json::Value,
    events: Vec<Event>,
    /// When the wallet was first and last seen holding its spend.
    began: Instant,
    settled: Instant,
    /// What its refund left the wallet short of.
    charged: i64,
}

impl Request {
    fn text(&self, thinking: bool) -> String {
        let mut wanted = std::collections::HashSet::new();
        let mut text = String::new();
        for event in &self.events {
            match event {
                Event::ItemStarted { index, item } => {
                    use eidola_common::items::events::StartedItem;
                    let is = match item {
                        StartedItem::Reasoning => thinking,
                        StartedItem::Message { .. } => !thinking,
                        _ => false,
                    };
                    if is {
                        wanted.insert(*index);
                    }
                }
                Event::ItemDelta { index, delta, .. } if wanted.contains(index) => {
                    text.push_str(delta);
                }
                _ => {}
            }
        }
        text
    }

    fn has(&self, is: impl Fn(&Event) -> bool) -> bool {
        self.events.iter().any(is)
    }

    fn done(&self) -> bool {
        self.has(|e| matches!(e, Event::Done { .. }))
    }

    /// The text the request sent back to be gone on with.
    fn sent_back(&self, thinking: bool) -> String {
        let kind = if thinking { "reasoning" } else { "message" };
        let input = self.sent["input"].as_array().unwrap();
        input
            .iter()
            .filter(|i| i["type"] == kind && i["status"] == "incomplete")
            .filter_map(|i| i["content"].as_str())
            .collect()
    }
}

/// A conversation on the local stack, reached through a relay.
struct Bench {
    relay: Relay,
    core: AppCore,
    _dir: tempfile::TempDir,
}

impl Bench {
    fn new() -> Self {
        let relay = Relay::start(GATEWAY);
        let (core, _dir) = funded(relay.port);
        Self { relay, core, _dir }
    }

    /// A new conversation whose agent answers with one seed.
    fn space(&self, effort: Option<ReasoningEffort>) -> String {
        let rt = self.core.runtime();
        let space = rt.block_on(self.core.create_space(None)).unwrap().id;
        let agent = super::agent_of(&self.core, &space);
        rt.block_on(self.core.update_space_participant(
            agent,
            ParticipantUpdate {
                seed: Some(Some(SEED)),
                reasoning_effort: Some(effort),
                ..Default::default()
            },
            ExpectedScope::Any,
        ))
        .unwrap();
        space
    }

    fn worth(&self) -> i64 {
        let rt = self.core.runtime();
        let wallet = rt.block_on(self.core.wallet_credentials("eidola")).unwrap();
        let account = rt.block_on(self.core.account_balances("eidola")).unwrap();
        wallet.iter().map(|c| c.credits).sum::<i64>() + account.available
    }

    fn ask(&self, name: &str, space: &str, prompt: &str, losses: &[Lose]) -> Turn {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let turn = self
            .core
            .chat_stream(prompt.into(), MODEL.into(), Some(space.to_string()), tx);
        self.follow(name, turn, rx, losses)
    }

    /// Run a turn, losing its streams, and hold it to what every turn owes:
    /// each request settled before the next, and the account and wallet
    /// together down by what the requests were charged.
    fn follow(
        &self,
        name: &str,
        turn: impl Future<Output = Result<ChatResult, AppError>>,
        mut events: tokio::sync::mpsc::UnboundedReceiver<ChatStreamEvent>,
        losses: &[Lose],
    ) -> Turn {
        let rt = self.core.runtime();
        let before: std::collections::HashSet<String> = self.asked();
        let worth = self.worth();
        let started = Instant::now();
        let (mut content, mut reasoning) = (String::new(), String::new());
        let (mut shown, mut lost, mut held) = (Vec::new(), Vec::new(), Vec::<Held>::new());
        let result = rt.block_on(async {
            let watch = async {
                let mut losses = losses.iter().copied();
                let mut next = losses.next();
                let mut base = 0;
                let mut due: Option<(Instant, Loss)> = None;
                loop {
                    let wait = due.map_or(TURN_LIMIT, |(at, _)| {
                        at.saturating_duration_since(Instant::now())
                    });
                    let event = match tokio::time::timeout(wait, events.recv()).await {
                        Ok(None) => break,
                        Ok(Some(event)) => event,
                        Err(_) => {
                            let Some((_, how)) = due.take() else { break };
                            lost.push(self.relay.lose(how));
                            next = losses.next();
                            continue;
                        }
                    };
                    let what = match &event {
                        ChatStreamEvent::Rewind { .. } => What::Rewind,
                        ChatStreamEvent::Reconnecting(on) => What::Reconnecting(*on),
                        _ => What::Text,
                    };
                    event.apply(&mut content, &mut reasoning);
                    shown.push(Shown {
                        at: Instant::now(),
                        content: content.len(),
                        reasoning: reasoning.len(),
                        what,
                    });
                    let Some(lose) = next else { continue };
                    let length = if lose.thinking {
                        reasoning.len()
                    } else {
                        content.len()
                    };
                    if what != What::Text {
                        base = length;
                    } else if due.is_none() && length >= base + lose.grown {
                        due = Some((Instant::now() + lose.after, lose.how));
                    }
                }
            };
            let over = std::cell::Cell::new(false);
            let turn = async {
                let result = tokio::time::timeout(TURN_LIMIT, turn).await;
                over.set(true);
                result
            };
            // No moment at which the wallet held two spends.
            let wallet = async {
                while !over.get() {
                    let spending = self.core.wallet_spending_credentials("eidola").await;
                    let spending = spending.unwrap();
                    assert!(spending.len() <= 1, "{name}: two spends at once");
                    let now = Instant::now();
                    for spend in spending {
                        match held.iter_mut().find(|h: &&mut Held| h.nonce == spend.nonce) {
                            Some(held) => held.until = now,
                            None => held.push(Held {
                                nonce: spend.nonce,
                                from: now,
                                until: now,
                            }),
                        }
                    }
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            };
            let (result, (), ()) = tokio::join!(turn, watch, wallet);
            result.unwrap_or_else(|_| panic!("{name}: the turn did not end"))
        });
        let took = started.elapsed();
        lost.extend(
            self.relay
                .lost_at()
                .filter(|at| losses.is_empty() && *at > started),
        );
        let requests = self.requests(&before, &held);
        let turn = Turn {
            result,
            content,
            reasoning,
            shown,
            lost,
            took,
            requests,
        };
        turn.report(name);

        assert!(
            rt.block_on(self.core.wallet_spending_credentials("eidola"))
                .unwrap()
                .is_empty(),
            "{name}: every hold settled"
        );
        for pair in turn.requests.windows(2) {
            assert!(
                pair[0].settled < pair[1].began,
                "{name}: a request began before the last had settled"
            );
        }
        let charged: i64 = turn.requests.iter().map(|r| r.charged).sum();
        assert_eq!(
            worth - self.worth(),
            charged,
            "{name}: paid what was charged"
        );
        for request in &turn.requests {
            request.assert_charge(name);
            assert!(
                request.sent.get("cached_prefix").is_none(),
                "{name}: this model sells no cached prefix"
            );
            assert_eq!(request.sent["seed"], SEED, "{name}");
        }
        if let Ok(result) = &turn.result {
            assert_eq!(turn.content, result.content, "{name}: shown as written");
            let answers: Vec<_> = super::inferences(&self.core, &result.space_id)
                .into_iter()
                .filter(|a| Some(&a.action_id) == result.response_action_id.as_ref())
                .collect();
            assert_eq!(answers.len(), 1, "{name}: one answer");
            assert_eq!(super::block_thinking(&answers[0]), turn.reasoning, "{name}");
        }
        turn
    }

    fn rows(&self) -> Vec<eidola_app_core::RequestInfo> {
        super::completion_rows(&self.core)
    }

    fn asked(&self) -> std::collections::HashSet<String> {
        self.rows().into_iter().map(|r| r.id).collect()
    }

    /// The requests asked since `before`, oldest first.
    fn requests(&self, before: &std::collections::HashSet<String>, held: &[Held]) -> Vec<Request> {
        let wallet = self
            .core
            .runtime()
            .block_on(self.core.wallet_lifecycle("eidola"))
            .unwrap();
        let mut rows = self.rows();
        rows.retain(|r| !before.contains(&r.id));
        rows.sort_by_key(|r| r.request_at);
        rows.iter()
            .map(|row| {
                let detail = super::request_detail(&self.core, &row.id);
                let nonce = detail.credential_nonce.as_deref().unwrap();
                let spent = wallet.iter().find(|c| c.nonce == nonce).unwrap();
                let least = spent.credits - spent.spend_amount.unwrap();
                let after: Vec<_> = wallet
                    .iter()
                    .filter(|c| c.generation == spent.generation + 1)
                    .filter(|c| (least..spent.credits).contains(&c.credits))
                    .collect();
                assert_eq!(after.len(), 1, "what {row:?} left in {wallet:#?}");
                let held = held.iter().find(|h| h.nonce == nonce).unwrap();
                let body = detail.response_body.clone().unwrap_or_default();
                Request {
                    sent: serde_json::from_slice(detail.request_body.as_ref().unwrap()).unwrap(),
                    events: events_of(&body),
                    began: held.from,
                    settled: held.until,
                    charged: spent.credits - after[0].credits,
                    detail,
                }
            })
            .collect()
    }
}

/// The whole events of a recorded stream.
fn events_of(body: &[u8]) -> Vec<Event> {
    String::from_utf8_lossy(body)
        .split("\n\n")
        .filter_map(|block| block.trim().strip_prefix("data: "))
        .filter_map(|data| serde_json::from_str(data.trim()).ok())
        .collect()
}

impl Request {
    fn calls(&self) -> bool {
        use eidola_common::items::events::StartedItem;
        self.has(|e| {
            matches!(
                e,
                Event::ItemStarted {
                    item: StartedItem::FunctionCall { .. },
                    ..
                }
            )
        })
    }

    /// The tokens the charge is for beyond the fee and the prompt.
    fn output_charged(&self) -> i64 {
        let Some(Event::Created { input_tokens, .. }) = self.events.first() else {
            return 0;
        };
        // $0.10 and $1.00 a million: a tenth of a credit and a credit a token.
        self.charged - 1_000 - i64::from(input_tokens.div_ceil(10))
    }

    /// A whole answer is charged its usage, and one that was lost at least for
    /// every token that arrived.
    fn assert_charge(&self, name: &str) {
        let usage = self.events.iter().find_map(|e| match e {
            Event::Done { usage, .. } => Some(usage),
            _ => None,
        });
        match usage {
            Some(usage) => assert_eq!(
                self.output_charged(),
                i64::from(usage.output_tokens),
                "{name}: charged what it used"
            ),
            None => {
                assert!(self.charged >= 1_000, "{name}: at least the fee");
                let arrived = self.events.iter();
                let arrived = arrived.filter(|e| matches!(e, Event::ItemDelta { .. }));
                assert!(self.output_charged() >= arrived.count() as i64, "{name}");
            }
        }
    }
}

impl Turn {
    fn result(&self) -> &ChatResult {
        self.result.as_ref().expect("an answer")
    }

    /// The measurements, a line for the turn, its requests and its losses.
    fn report(&self, name: &str) {
        eprintln!(
            "\n== {name}: {:.1} s, {} request(s), {} credits, {:?}",
            self.took.as_secs_f64(),
            self.requests.len(),
            self.requests.iter().map(|r| r.charged).sum::<i64>(),
            self.result
                .as_ref()
                .map(|r| (r.truncated, r.continuable, r.output_tokens)),
        );
        let first = self.requests.first().map(|r| r.began);
        let since = |at: Instant| first.map_or(0, |f| (at - f).as_millis());
        if std::env::var_os("EIDOLA_TEST_SHOW_REQUESTS").is_some() {
            for r in &self.requests {
                eprintln!("   sent: {}\n   gave: {:?}", r.sent, r.text(false));
            }
        }
        for (i, r) in self.requests.iter().enumerate() {
            eprintln!(
                "   request {i}: began +{} ms, settled +{} ms, charged {} ({} output), \
                 arrived {}+{} bytes, done {}, refund {}, warned {}, call {}, sent back {}+{}, {:?}",
                since(r.began),
                since(r.settled),
                r.charged,
                r.output_charged(),
                r.text(true).len(),
                r.text(false).len(),
                r.done(),
                r.has(|e| matches!(e, Event::Refund { .. })),
                r.has(|e| matches!(e, Event::NotContinuable)),
                r.calls(),
                r.sent_back(true).len(),
                r.sent_back(false).len(),
                r.detail.error,
            );
        }
        let total = |s: &Shown| s.content + s.reasoning;
        for (k, at) in self.lost.iter().enumerate() {
            let until = self.lost.get(k + 1);
            let had = self.shown.iter().rfind(|s| s.at <= *at);
            let after = self
                .shown
                .iter()
                .filter(|s| s.at > *at && until.is_none_or(|u| s.at <= *u));
            let kept = after
                .clone()
                .filter(|s| s.what == What::Rewind)
                .map(total)
                .next()
                .or(had.map(total))
                .unwrap_or(0);
            let brought = self
                .shown
                .iter()
                .rfind(|s| s.at <= *at && s.what == What::Text && total(s) >= kept);
            let brought = self
                .shown
                .iter()
                .filter(|s| s.at <= *at && s.what == What::Text)
                .find(|s| total(s) == kept)
                .or(brought);
            let since = |what: What| {
                after
                    .clone()
                    .find(|s| s.what == what)
                    .map(|s| (s.at - *at).as_secs_f64())
            };
            let gap = brought.map(|s| *at - s.at);
            eprintln!(
                "   loss {k}: shown {} bytes, kept {kept}; last kept text {:?} before it = {:.1} \
                 client frames, {:.1} node frames; reconnecting after {:?} s, text again after {:?} s",
                had.map_or(0, total),
                gap,
                gap.unwrap_or_default().as_secs_f64() / FRAME.as_secs_f64(),
                gap.unwrap_or_default().as_secs_f64() / NODE_FRAME.as_secs_f64(),
                since(What::Reconnecting(true)),
                since(What::Text),
            );
        }
        eprintln!(
            "   thought: {:?}\n   answer: {:?}",
            self.reasoning, self.content
        );
    }

    /// The answer is, at every join, the text sent back and then exactly the
    /// text the next request gave.
    fn assert_joined(&self, name: &str) {
        for (thinking, whole) in [(true, &self.reasoning), (false, &self.content)] {
            // What the turn's first request went on from, if anything.
            let mut so_far = self.requests[0].sent_back(thinking);
            for request in &self.requests {
                let sent = request.sent_back(thinking);
                assert!(
                    so_far.starts_with(&sent),
                    "{name}: sent back something else: {sent:?} of {so_far:?}"
                );
                let text = request.text(thinking);
                // A post header the model copied is not part of its answer.
                let text = match text.split_once("\n\n") {
                    Some((header, rest)) if header.starts_with('#') && sent.is_empty() => rest,
                    _ => &text,
                };
                so_far = sent + text;
            }
            assert!(
                so_far.starts_with(whole.as_str()),
                "{name}: {whole:?} is not the joined {so_far:?}"
            );
            if self.requests.last().is_some_and(Request::done) {
                assert_eq!(&so_far, whole, "{name}");
            }
        }
    }

    /// Where a resumed answer's wording leaves the uncut one's: not a failure.
    fn compare(&self, name: &str, uncut: &Turn) {
        for (what, ours, theirs) in [
            ("thought", &self.reasoning, &uncut.reasoning),
            ("answer", &self.content, &uncut.content),
        ] {
            if ours == theirs {
                eprintln!("   {name}: the same {what} as uncut");
            } else {
                let same = ours
                    .bytes()
                    .zip(theirs.bytes())
                    .take_while(|(a, b)| a == b)
                    .count();
                eprintln!(
                    "   {name}: the {what} is as uncut for {same} of {} bytes",
                    theirs.len()
                );
            }
        }
    }
}

const QUESTION: &str = "In about 120 words, explain why most coasts have two high tides a day.";

/// Close the stream once the answer has grown by `grown` bytes.
fn close(grown: usize, after_ms: u64) -> Lose {
    Lose {
        how: Loss::Close,
        thinking: false,
        grown,
        after: Duration::from_millis(after_ms),
    }
}

impl Bench {
    /// The same answer given again, uncut: its prompt and seed are the ones
    /// the cut one was asked with.
    fn uncut(&self, name: &str, cut: &Turn) -> Turn {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let action = cut.result().response_action_id.clone().unwrap();
        let name = format!("{name}, uncut");
        let uncut = self.follow(
            &name,
            self.core.regenerate_stream(action, MODEL.into(), tx),
            rx,
            &[],
        );
        let asked = |turn: &Turn| turn.requests[0].sent["input"].as_array().unwrap().clone();
        assert!(
            asked(cut).starts_with(&asked(&uncut)),
            "{name}: the same prompt"
        );
        uncut
    }

    /// A turn whose answer does not open with a post header, which this small
    /// model sometimes copies from the prompt: a header is taken off what is
    /// kept, which is then not what the model wrote and is not gone on with.
    fn ask_plainly(
        &self,
        name: &str,
        effort: Option<ReasoningEffort>,
        question: &str,
        losses: &[Lose],
    ) -> Turn {
        for _ in 0..6 {
            let turn = self.ask(name, &self.space(effort), question, losses);
            if !turn.requests[0].text(false).starts_with('#') {
                return turn;
            }
            eprintln!("   {name}: the answer opened with a header");
            assert!(
                !turn.result().truncated || !turn.result().continuable,
                "{name}"
            );
        }
        panic!("{name}: every answer opened with a header");
    }
}

/// An answer whose stream is lost on the way from a real gateway and node is
/// gone on with: one answer, joined exactly, every request settled before the
/// next and charged what it used.
pub fn lost_streams() {
    let bench = Bench::new();
    let silent = |grown, after_ms| Lose {
        how: Loss::Silence,
        ..close(grown, after_ms)
    };
    // Long enough to be under way still when the silence is noticed, so that
    // the first refunds are provisional, and to end before the gateway finds
    // the client gone: it takes a minute once the buffers between are full,
    // and Docker Desktop's port forwarding holds another minute of frames.
    let long = "In about 400 words, explain how tides work.";
    let low = Some(ReasoningEffort::Low);
    let prime = "Is 91 a prime number? Think it through briefly.";
    let thinking = |lose| Lose {
        thinking: true,
        ..lose
    };
    for (name, effort, question, loss) in [
        ("closed in the answer", None, QUESTION, close(150, 130)),
        ("closed at the answer's start", None, QUESTION, close(1, 0)),
        ("silent in the answer", None, QUESTION, silent(150, 130)),
        ("silent in a long answer", None, long, silent(150, 130)),
        (
            "closed in the reasoning",
            low,
            prime,
            thinking(close(150, 130)),
        ),
    ] {
        let turn = bench.ask_plainly(name, effort, question, &[loss]);
        assert_eq!(turn.requests.len(), 2, "{name}");
        assert!(!turn.result().truncated, "{name}");
        turn.assert_joined(name);
        if question != long {
            turn.compare(name, &bench.uncut(name, &turn));
        }
    }

    let name = "closed four times";
    let losses = [
        close(90, 20),
        close(90, 210),
        close(90, 330),
        close(90, 470),
    ];
    let turn = bench.ask_plainly(name, None, QUESTION, &losses);
    assert_eq!(turn.requests.len(), 4, "{name}: three resumes");
    turn.assert_joined(name);
    let result = turn.result();
    assert!(result.truncated && result.continuable, "{name}: {result:?}");

    let name = "continued by hand";
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    let action = result.response_action_id.clone().unwrap();
    let by_hand = bench.follow(name, bench.core.continue_stream(action, tx), rx, &[]);
    assert!(!by_hand.result().truncated, "{name}");
    assert_eq!(by_hand.requests[0].sent_back(false), turn.content, "{name}");
    by_hand.assert_joined(name);
    by_hand.compare(name, &bench.uncut(name, &by_hand));
}

/// An answer that ended, or called a tool, before its stream was lost is not
/// asked for again past what it came to.
pub fn lost_ends() {
    let bench = Bench::new();
    // The gateway's last writes are the answer's end, its refund and the end
    // of the stream; which of them a loss takes depends on where they fell.
    let mut unrefunded = 0;
    for records in 1..=4 {
        let name = format!("without its last {records} records");
        bench.relay.lose_the_last(records);
        let turn = bench.ask(&name, &bench.space(None), "Say hello in five words.", &[]);
        assert!(!turn.result().truncated, "{name}");
        turn.assert_joined(&name);
        let first = &turn.requests[0];
        if first.done() {
            assert_eq!(turn.requests.len(), 1, "{name}: the answer had ended");
            unrefunded += usize::from(!first.has(|e| matches!(e, Event::Refund { .. })));
        }
    }
    assert!(
        unrefunded > 0,
        "no loss fell between the end and the refund"
    );

    bench
        .core
        .register_tool(std::sync::Arc::new(EchoTool))
        .unwrap();
    let question = "Call the echo tool with the text \"high tide\", then tell me what it returned.";
    let mut called = 0;
    for records in [2, 3, 8] {
        let name = format!("a call without its last {records} records");
        bench.relay.lose_the_last(records);
        let turn = bench.ask(&name, &bench.space(None), question, &[]);
        let first = &turn.requests[0];
        if first.calls() && !first.done() {
            called += 1;
            assert!(first.has(|e| matches!(e, Event::NotContinuable)), "{name}");
        }
        let space = turn.result().space_id.clone();
        let actions = bench.core.runtime();
        let actions = actions
            .block_on(bench.core.test_space_actions(space))
            .unwrap();
        for kind in [ActionType::ToolCall, ActionType::ToolResult] {
            let of = actions.iter().filter(|a| a.action_type == kind);
            assert_eq!(of.count(), 1, "{name}: {kind:?}");
        }
    }
    assert!(called > 0, "no loss fell after a call");
}
