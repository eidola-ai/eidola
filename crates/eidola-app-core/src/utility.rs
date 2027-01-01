//! The **harness chore runner** — one cheap model call that is deliberately
//! *not* a turn.
//!
//! A chore is a call the harness makes on its own behalf: routing a
//! notification set ([`crate::router`]), summarizing a branch
//! ([`crate::summaries`]). It routes through the ordinary backend registry, so
//! a `local` reference takes the zero-spend path
//! — no charge, no credential, no account — which is what makes a local chore
//! runner genuinely free, while an `eidola` reference spends and settles a
//! credential exactly like a turn's round would.
//!
//! What a chore is **not**: no actions and no context assembly. Its request is
//! in the Record like every other (`crate::transport::record`), attached to no
//! action, with the backend and the credential it spent.
//!
//! # The two-phase seam
//!
//! [`Inner::resolve_utility_target`] answers *where would this go* — cheap, no
//! engine start, no network, so an unresolvable model reference degrades before
//! anything is started. [`Inner::utility_completion`] then opens the route
//! (leasing or starting an engine, building the client, placing a hold for a
//! remote call), makes the call, and settles. The summarizer uses that split to
//! decide what is stale before it starts an engine at all.

use crate::error::AppError;
use crate::route::{Opening, Requester, Route, Target};
use crate::test_seams::Window;
use crate::turn_items::{self, Wire};
use crate::{Inner, backends, db, now_ms};
use eidola_common::items::{self, Role};

/// A summary's lifecycle reader must not wait indefinitely for its peer.
/// Sized like the direct engine's header bound, with the route's connection
/// allowance added at send time; response bodies and refunds run outside it.
pub(crate) const SUMMARY_HEADERS_LIMIT: std::time::Duration = std::time::Duration::from_secs(60);

/// Where a chore call would go, resolved without starting an engine or opening
/// a connection.
pub(crate) struct UtilityTarget {
    pub(crate) to: Target,
    /// What to call this chore in a diagnostic ("router", "branch summary").
    pub(crate) chore: &'static str,
}

/// The completion ceiling a chore asks `route` for, given the one the chore
/// itself needs.
///
/// **A model that thinks before it answers spends its first tokens
/// thinking**, and a chore's own ceiling is sized for its answer alone — a
/// one-line summary, a tiny JSON object. Asked for that, a reasoning model is
/// cut off mid-thought and answers nothing, every time: the call is paid for
/// and the chore always degrades. So a model whose catalog row declares the
/// reasoning budget class is asked for the first rung of the public ceiling
/// ladder ([`crate::FIRST_CEILING_RUNG`]), within its declared output limit. A
/// function of the model's published row and nothing else, like every ceiling
/// on the wire; the charge is still what the answer used, and only the hold is
/// larger.
fn chore_ceiling(route: &Route, chore: u32) -> u32 {
    let reasons = route.upstream.listed().is_some_and(|listed| {
        listed.entry.declared_budget_class() == Some(crate::OutputBudgetClass::Reasoning)
    });
    if !reasons {
        return chore;
    }
    let limit = crate::completion_ceiling(route.max_output(), route.context_length());
    chore.max(
        u32::try_from(crate::FIRST_CEILING_RUNG)
            .unwrap_or(u32::MAX)
            .min(limit),
    )
}

/// Truncate to at most `max_bytes`, on a char boundary, marking the cut.
/// Shared by every chore that clips conversation text into a prompt.
pub(crate) fn clip(text: &str, max_bytes: usize) -> String {
    let text = text.trim();
    if text.len() <= max_bytes {
        return text.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}…", &text[..end])
}

/// Share of an over-budget post kept from its **head**; the rest is kept from
/// its tail. A post opens with its subject and closes with its ask, and the
/// opening is the half that places it, so the head gets the larger share.
const CLIP_HEAD_SHARE: (usize, usize) = (2, 3);

/// Clip a **post body** to at most `max_bytes` by eliding its *middle* rather
/// than its tail, on char boundaries, marking the cut. Shared by every chore
/// that puts a whole post inside a fixed per-post budget.
///
/// A post body is not a digest — it is a *rendered* post ([`crate::
/// render_post_for_model`]), and its `{{ embed N }}` markers have already
/// expanded into the passages they name. A quoted passage is a range the
/// author chose and nothing bounds its length, so a marker standing before the
/// post's own words can push everything the author actually wrote past a
/// head-only budget: `{{ embed 1 }}\n\nHave the legal reviewer assess this`
/// spends the whole budget on the quotation and reaches the model without the
/// cue it was written to carry. That is a *routing* decision made from someone
/// else's words, and a branch summary — written down and read for as long as
/// the branch lives — that describes the passage while dropping the author's
/// disagreement with it.
///
/// Keeping both ends is the cure that needs no arithmetic about how a
/// rendering will lay out: the expansion sits between the author's words in
/// the shapes that matter (before them, after them, or between two of them),
/// so eliding the middle spends the budget on the quotation only after both
/// ends are paid for. It is also the rule the summarizer already applies one
/// level up, where an over-cap *branch* is sliced head + tail rather than
/// oldest-N. The case it cannot save is prose sandwiched between two long
/// quotations, which loses the middle like any other over-budget text.
pub(crate) fn clip_middle(text: &str, max_bytes: usize) -> String {
    let text = text.trim();
    if text.len() <= max_bytes {
        return text.to_string();
    }
    let (num, denom) = CLIP_HEAD_SHARE;
    let mut head = max_bytes * num / denom;
    while head > 0 && !text.is_char_boundary(head) {
        head -= 1;
    }
    // `text.len() > max_bytes >= max_bytes - head`, so the tail starts at or
    // after the head's end and the two never overlap.
    let mut tail = text.len() - (max_bytes - head);
    while tail < text.len() && !text.is_char_boundary(tail) {
        tail += 1;
    }
    format!("{}…{}", &text[..head], &text[tail..])
}

impl Inner {
    /// Resolve a chore's model reference through the backend registry.
    ///
    /// Pure resolution: no engine is started, no client is built, nothing is
    /// spent. Fails when the backend is unknown, removed, disabled, or of an
    /// unrecognized kind.
    pub(crate) async fn resolve_utility_target(
        &self,
        db_conn: &turso::Connection,
        model_ref: &str,
        chore: &'static str,
    ) -> Result<UtilityTarget, AppError> {
        let mref = backends::parse_model_ref(model_ref);
        let backend = self.require_backend(db_conn, &mref.backend_id).await?;
        Ok(UtilityTarget {
            to: Target::new(backend, mref)?,
            chore,
        })
    }

    /// One whole chat completion against a resolved chore target: a blocking
    /// one, or for a backend that serves only streams, a stream assembled into
    /// one (`whole_answer`).
    ///
    /// Opens the route, places and settles a hold when the target bills, and
    /// returns the assistant's content. Persists nothing.
    ///
    /// A space-scoped call checks liveness under `space_lifecycle` before any
    /// spend is acquired and holds its reader through response headers. Thus
    /// archival cannot overtake an admitted request before it is sent, even
    /// across provisioning, connection setup, or durability waits. Archival
    /// may wait for headers only up to a finite deadline, and never for the
    /// response body or settlement. The deadline uses `rt::timeout` on both
    /// native and wasm32, including connection setup and durability waits.
    /// Expiry cannot prove that nothing was sent, so it requires recovery.
    pub(crate) async fn utility_completion(
        &self,
        db_conn: &turso::Connection,
        target: &UtilityTarget,
        system: &str,
        user: &str,
        max_completion_tokens: u32,
        space_id: Option<&str>,
    ) -> Result<String, AppError> {
        let now = now_ms();
        // On a client of its own: a chore belongs to no lineage. A selection
        // the catalog refuses is refused as a turn's is, and what each chore
        // does with that is its own doctrine.
        let opening = Opening {
            by: Requester::App,
            lineage: None,
        };
        let (route, client) = Box::pin(self.open_route(db_conn, &target.to, opening)).await?;
        let client = client.client();
        let max_completion_tokens = chore_ceiling(&route, max_completion_tokens);
        if space_id.is_some() {
            self.pause(Window::SummaryRequest).await;
        }
        let admission = if let Some(space_id) = space_id {
            let guard = self.space_lifecycle.read().await;
            if !db::get_space(db_conn, space_id)
                .await?
                .is_some_and(|space| space.archived_at.is_none())
            {
                return Err(AppError::SpaceArchived {
                    space_id: space_id.to_string(),
                });
            }
            Some(guard)
        } else {
            None
        };
        if space_id.is_some() {
            self.pause(Window::SummaryRequest).await;
        }

        let asks = [
            turn_items::message(Role::System, system),
            turn_items::message(Role::User, user),
        ];
        let messages = turn_items::chat_messages(&asks, &Default::default());

        // A backend that answers chat only as a stream is asked for one, and
        // its answer assembled into the body read below (`whole_answer`).
        let whole = route.upstream.whole_answer();
        let wire = route.wire;
        let mut body = match wire {
            Wire::Items => {
                turn_items::request_body(&route.wire_model, &asks, max_completion_tokens, &[], None)
            }
            Wire::Chat => {
                let mut body = serde_json::json!({
                    "model": route.wire_model,
                    "messages": messages,
                    "max_completion_tokens": max_completion_tokens,
                });
                if whole.streams() {
                    body["stream"] = true.into();
                }
                body
            }
        };

        // The spend side runs only for a remote (eidola) target.
        let mut spend = None;
        let auth_value = match route.upstream.pricing() {
            None => route.upstream.plain_authorization(),
            Some(pricing) => {
                // Validate the projected prompt against the gateway contract
                // and known prompt format before asking for a spend hold.
                if let Some(format) = route.prompt_format() {
                    match wire {
                        Wire::Chat => crate::preflight_eidola_prompt(format, &body)?,
                        Wire::Items => crate::preflight_eidola_items(format, &body)?,
                    }
                }
                // A chore call advertises no tools, so the tool-schema term of
                // the pricing contract is the empty slice.
                let prompt = match wire {
                    Wire::Chat => pricing.counted_prompt(&messages, &[]),
                    Wire::Items => pricing.prompt_of(items::prompt_tokens(&asks, None)),
                };
                let charge = pricing.hold(prompt, max_completion_tokens);
                if charge == 0 {
                    return Err(AppError::Credential {
                        message: format!(
                            "computed {} charge is zero — model pricing may be missing",
                            target.chore
                        ),
                    });
                }
                spend = Some(
                    self.acquire_spend(
                        &route.backend_id,
                        db_conn,
                        charge,
                        now,
                        crate::Funding::MayConvert,
                    )
                    .await?,
                );
                None
            }
        };

        let mut request = client
            .post(format!("{}{}", route.base_url, wire.path()))
            .record_backend(&route.backend_id)
            .record_credential(spend.as_ref().map(|spend| spend.first_nonce().to_string()));
        if whole.streams() {
            request = request.header("Accept", "text/event-stream");
        }
        // A node answers a chat completion only as a stream carrying its usage.
        if route.upstream.node().is_some() && wire == Wire::Chat {
            body["stream_options"] = serde_json::json!({ "include_usage": true });
        }
        let mut request = crate::with_chat_body(
            request,
            &crate::body_with_spend(&body, spend.as_ref()),
            route.upstream.padding(),
        );
        request = crate::with_authorization(request, auth_value.as_deref());
        // A direct engine's request is prepared and sent by its route alone
        // (`EngineRoute::{prepare, exchange}`). It is billed nothing, so a
        // refusal there has no hold to settle.
        let sent = match route.upstream.node() {
            Some(node) => match node.exchange(node.prepare(request).send()).await {
                Ok(response) => Ok(response),
                Err(e) => return Err(e.into_app_error(&route.backend_id)),
            },
            None if space_id.is_some() => {
                #[cfg(not(feature = "test-support"))]
                let limit = SUMMARY_HEADERS_LIMIT;
                #[cfg(feature = "test-support")]
                let limit = std::time::Duration::from_millis(
                    self.test
                        .summary_headers_timeout_ms
                        .load(std::sync::atomic::Ordering::Relaxed),
                );
                crate::rt::timeout(limit + client.connection_allowance(), request.send())
                    .await
                    .unwrap_or_else(|_| Err(crate::transport::Error::timed_out()))
            }
            None => request.send().await,
        };
        drop(admission);
        if space_id.is_some() {
            self.pause(Window::SummaryResponse).await;
        }
        let response = match sent {
            Ok(resp) => resp,
            Err(e) => {
                // A request that never left releases its hold at no cost; one
                // the server may have received is recovered rather than
                // abandoned.
                if e.never_left() {
                    spend = Box::pin(self.release_unsent_spend(db_conn, spend)).await;
                }
                self.settle_call(db_conn, &mut spend, client, &route.base_url, None, "chore")
                    .await;
                return Err(AppError::from_request(e));
            }
        };
        let status = response.status();
        // The body read can fail *after* the request was accepted (a connection
        // dropped mid-body). The hold is already placed at that point, so this
        // must settle before it returns — exactly the discipline the chat
        // transports keep on their own body-read failures. Leaking out of here
        // would strand the credential in `spending`, and the very next turn
        // would burn its bounded provisioning wait on a refund that is never
        // coming.
        // Bounded as it arrives, like every other read from a peer on this
        // crate's side of a socket (`peer_read`): a chore's answer is one
        // completion, and an engine or an external backend chooses its size.
        //
        // **And the ceiling is an answer, not a note.** `over_ceiling` says the
        // bytes in hand are a prefix; parsing them anyway degrades a chore
        // silently in the common case (truncated JSON becomes `Null`, so a
        // successful call returns nothing usable) and lies outright in the
        // dangerous one (a complete object followed by padding parses
        // perfectly, and a partial answer is taken for a whole one). The hold
        // is settled first, exactly as for a read that failed outright.
        //
        // **A stream cut short is no answer either**, and it settles on the
        // refunds it delivered (recovery for their absence), as a streaming
        // twin settles one.
        let what = format!("the {} response", target.chore);
        let ceiling = crate::peer_read::API_ANSWER_MAX_BYTES;
        let reader = (wire == Wire::Items)
            .then(|| crate::items_answer::Reader::new(&[], &route.wire_model, ceiling));
        let read = whole
            .read_by(response, ceiling, &route.backend_id, reader)
            .await;
        let (text, settled_with) = match read {
            Ok(answer) => (crate::peer_read::whole_text(answer.body, &what), None),
            Err(failure) => (Err(failure.error), failure.refund),
        };
        let text = match text {
            Ok(text) => text,
            Err(e) => {
                self.settle_call(
                    db_conn,
                    &mut spend,
                    client,
                    &route.base_url,
                    settled_with.as_ref(),
                    "chore",
                )
                .await;
                return Err(AppError::Network {
                    message: format!("failed to read the {} response: {e}", target.chore),
                });
            }
        };
        let parsed: serde_json::Value =
            serde_json::from_str(&text).unwrap_or(serde_json::Value::Null);

        self.settle_call(
            db_conn,
            &mut spend,
            client,
            &route.base_url,
            crate::inline_refund(&parsed),
            "chore",
        )
        .await;

        if !status.is_success() {
            return Err(route.answered_error(status.as_u16(), &text));
        }

        Ok(parsed
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|a| a.first())
            .and_then(|c| c.get("message"))
            .and_then(|m| m.get("content"))
            .and_then(|c| c.as_str())
            .unwrap_or_default()
            .to_string())
    }

    /// Settle the inputs of a completion that is not a turn (a chore's, a
    /// `what` of "chore", or the proxy's): apply the inline refunds when the
    /// response carried them, otherwise ask the recovery endpoint, input by
    /// input. A no-op without a hold. Best effort throughout: a wallet hiccup
    /// must not turn a delivered answer or a post into a failure.
    pub(crate) async fn settle_call(
        &self,
        db_conn: &turso::Connection,
        spend: &mut Option<crate::SpendPrep>,
        client: &crate::transport::Client,
        base_url: &str,
        inline: Option<&serde_json::Value>,
        what: &str,
    ) {
        let Some(spend) = spend else { return };
        let (_, error) = spend
            .settle(client, base_url, db_conn, &self.bus, inline, now_ms())
            .await;
        if let Some(e) = error {
            eprintln!("warning: a {what} call's credential refund was not applied: {e}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Archival queues behind an admitted request even when that request has
    /// not sent anything yet, then commits while its response is still unread.
    #[test]
    fn archival_cannot_overtake_an_admitted_summary_request() {
        use std::future::Future;
        use std::task::Poll;
        use wiremock::{Mock, MockServer, ResponseTemplate, matchers::path};

        let dir = tempfile::tempdir().unwrap();
        let core = crate::AppCore::new(dir.path().to_path_buf(), dir.path().join("data")).unwrap();
        core.runtime().block_on(async {
            let mock = MockServer::start().await;
            Mock::given(path("/v1/chat/completions"))
                .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "choices": [{"message": {"content": "A summary."}}]
                })))
                .mount(&mock)
                .await;
            core.add_backend(crate::NewBackend {
                id: "summary".into(),
                kind: crate::BackendKind::OpenAi,
                display_name: String::new(),
                base_url: Some(mock.uri()),
                api_key: None,
                model_overrides: None,
            })
            .await
            .unwrap();
            let space = core.create_space(None).await.unwrap().id;
            let mut requests = core.test_open_window(crate::test_seams::Window::SummaryRequest);
            let mut responses = core.test_open_window(crate::test_seams::Window::SummaryResponse);
            let inner = core.inner.clone();
            let request_space = space.clone();
            let request = tokio::spawn(async move {
                let conn = inner.db_conn().await.unwrap();
                let target = inner
                    .resolve_utility_target(&conn, "model@summary", "branch summary")
                    .await
                    .unwrap();
                inner
                    .utility_completion(
                        &conn,
                        &target,
                        "Summarize.",
                        "A branch.",
                        160,
                        Some(&request_space),
                    )
                    .await
            });
            requests.recv().await.unwrap().send(()).unwrap();
            let admitted = requests.recv().await.unwrap();
            drop(requests);
            let mut archive = Box::pin(core.inner.archive_space(&space));
            futures_util::future::poll_fn(|cx| {
                assert!(
                    archive.as_mut().poll(cx).is_pending(),
                    "archival cannot pass a request before send"
                );
                if core.inner.space_lifecycle.try_read().is_err() {
                    Poll::Ready(())
                } else {
                    Poll::Pending
                }
            })
            .await;
            assert!(mock.received_requests().await.unwrap().is_empty());
            admitted.send(()).unwrap();
            let response = responses.recv().await.unwrap();
            drop(responses);
            assert!(archive.await.unwrap());
            response.send(()).unwrap();
            assert_eq!(request.await.unwrap().unwrap(), "A summary.");
            assert_eq!(mock.received_requests().await.unwrap().len(), 1);
        });
    }

    #[test]
    fn clipping_respects_char_boundaries() {
        // A 3-byte char straddling the budget must not panic or split.
        let text = "★".repeat(10);
        let clipped = clip(&text, 8);
        assert!(clipped.ends_with('…'));
        assert!(clipped.is_char_boundary(clipped.len() - '…'.len_utf8()));
    }

    #[test]
    fn clipping_leaves_short_text_alone() {
        assert_eq!(clip("  hello  ", 32), "hello");
    }

    #[test]
    fn a_middle_clip_keeps_both_ends_within_budget() {
        let text = format!("OPEN{}CLOSE", "x".repeat(500));
        let clipped = clip_middle(&text, 60);
        assert!(clipped.starts_with("OPEN"), "got {clipped:?}");
        assert!(clipped.ends_with("CLOSE"), "got {clipped:?}");
        assert!(clipped.contains('…'), "the cut is marked; got {clipped:?}");
        // The ellipsis is the only thing over budget, as with `clip`.
        assert!(clipped.len() <= 60 + '…'.len_utf8(), "got {clipped:?}");
    }

    #[test]
    fn a_middle_clip_respects_char_boundaries_at_both_cuts() {
        // Multi-byte chars straddling both the head cut and the tail cut.
        let text = "★".repeat(40);
        let clipped = clip_middle(&text, 8);
        assert!(clipped.contains('…'));
        assert!(clipped.chars().all(|c| c == '★' || c == '…'));
    }

    #[test]
    fn a_middle_clip_leaves_text_that_fits_alone() {
        assert_eq!(clip_middle("  hello  ", 32), "hello");
        // Exactly at budget is not a cut.
        assert_eq!(clip_middle("hello", 5), "hello");
    }
}
