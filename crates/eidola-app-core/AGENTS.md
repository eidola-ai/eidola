# eidola-app-core — Agent Guide

Shared Rust core for GUI, CLI, and wasm32 mobile (no FFI).

## Ground rules

- `AppCore::new` holds exclusive `flock` (`fs4`, never pidfile) on `eidola.db.lock` (`DatabaseInUse`); call `open_database` at launch.
- Follow `crates/eidola-gui/STATE.md` (1:1 `Change`↔store; emit after commit; `ChangeOrigin` + `seq`; `Account`/`Wallet` per backend).
- Schema change: edit `schema/schema.sql` and add `schema/migrations/NNNN_name.sql` plus its line in `db::MIGRATIONS`; merged migrations never change, and `src/db/migration_tests.rs` checks the replay equals `schema.sql` and carries a populated profile. Upgrade, backup, combining and pruning rules: `schema/README.md`.
- `db::connect()` enables `PRAGMA foreign_keys = ON` + `busy_timeout`; profile files are `0700`/`0600`.
- Run a read-then-write txn through `db::write_tx` (`BEGIN IMMEDIATE`); derive scope echoes in `INSERT`.
- Chat-path changes must extend `tests/chat_path.rs` / `tests/participants_orchestration.rs` and `tests/bus.rs`.

## Targets, features, and host storage

- Keep native (default and `--no-default-features`) and `wasm32-unknown-unknown` compiling.
- Gate desktop subsystems (`ipc`, `proxy`, `local_models::engine`, `updater::install`) on `feature = "desktop"`.
- Gate OS deps (tokio/`fs4`/Tor/SOCKS/`reqwest`) on `not(target_arch = "wasm32")`, never `desktop`.
- Use `rt::{spawn, sleep, timeout, Instant, SystemTime}`; spawned tasks finish if handles drop.
- All HTTP uses `transport::Client` (no `fetch` fallback); `Durability::barrier` runs before every request and after `deferred_body`.
- wasm32 `storage/`: `ProfileImage` serves turso in RAM, streams to `HostStorage`; barrier awaits `flush`.
- On wasm32, never hold a DB write txn across a non-DB await (busy spin starves macrotasks).
- Never set `RUSTFLAGS`/`CARGO_ENCODED_RUSTFLAGS` on wasm32 (clobbers `.cargo/config.toml`).
- Self dev-dep uses `default-features = false` so `--no-default-features` tests don't unify `desktop`.

## Transport, Tor, and SOCKS

- Resolve transport via `backends::resolved_transport` (`local` always `direct`); no fallback.
- External backends default `direct`; relayed URLs and redirect hops require `https` on public hosts.
- `build_client` gives each Eidola client one isolation group (pooled per lineage key); external keeps one/id.
- Construct `eidola-tor` lazily only when a route resolves to `tor`; idle Tor sleeps.
- `SocksPool::digest` is in `client_identity` and cache trust domains; pool writes forget stale keys.
- Reject VPN connected-server proxies (`10.64.0.1`, `10.1.0.1`, `socks5.gw.ivpn.net`) in any spelling.
- On `transport::Error::never_left`, call `release_unsent_spend` instead of recovering (avoids fee).
- Every client comes from a `Transport`, whose recorder writes each request to the Record (`transport::record`); tag with `record_backend`/`record_credential`, attach via `Response::record_id`. `off_record` is for loopback polling only. The Record keeps every exchange as sent and received, secrets included; nothing is redacted.

## Turns, prefix cache, and direct engines

- `chat_stream` posts first; `RegenerationGuard` enforces one regen/continue per item before spend.
- Completions refuse redirects; enforce `peer_read` ceilings while reading; fail `over_ceiling`.
- Pin `wire_model` to `tag@sha256:<hex>` (continuations pin `model_sha256`); never substitute stale models.
- Eidola turns auto-continue to the declared output ceiling as one generation. A lost gateway stream goes on the same way: settled first, `Funding::HeldOnly`, at most `MAX_RESUMES` a turn (`TurnPrep::take_resume` alone counts).
- Prefix-cache keys: 32 CSPRNG bytes/lineage, claimed via `BEGIN IMMEDIATE` in deferred body.
- Rotate keys on TTL/max-age/clock anomalies; overwrite before delete (no `secure_delete`).
- Declare `cached_prefix` only from verified anchors; `409` resends once undeclared (`Funding::HeldOnly`).
- Direct engines (`role = 'engine'`): verify `releases/trust/engine-enclaves.json` pins + weights every response.
- Read `backend_engine_token` in the backend SQL query; no billing; enforce `EngineLiveness` + `StreamReader`.
- Send nothing to disabled/removed backends; `remove_backend` refuses while holdings exist.

## Participants, sub-spaces, and references

- `promote_participant` flips `space`→`global` in place (`ON UPDATE CASCADE`) atomically with persona + grant.
- `retire_participant` atomically archives the agent's notebook and owned sub-spaces.
- Live membership (`is_space_member`) is the ACL; `NotAParticipant` leaks nothing.
- Quoting copies excerpts and allows post + `text` blocks only (readers re-apply filter).
- Humans read sub-spaces without joining (never notebooks); acting requires joining; `post` joins atomically.
- `MAX_TURN_ROUNDS = 8` caps tool rounds; `agent_cascade_depth` bounds cascades.
- No tool runs while the answer that called it may still go on (`finish_round`). Run tool calls only through `execute_tool_calls` (`tools::RoundBudget` bounds each result and the round's total); `tools::MAX_CALLS_PER_ROUND` is checked before parsing.
- `spawn_subspace_tx` checks depth/quota/seats + immutable `space_capability` in `BEGIN IMMEDIATE`.

## Local proxy and IPC (`desktop`)

- GUI owns DB lock and proxy/IPC listeners; CLI dials IPC, and with nobody listening opens `new_for_command` and serves the same verbs to itself. The verbs reach trust, destinations and account secrets because the socket's peer is the profile's own user (`ipc` module docs): never serve them to a weaker peer check.
- IPC: typed verbs only (no raw-DB, trust-bundle, or engine-token verbs); reject id `0`/dups.
- Proxy: space-free turn (bills + forensic rows only); header/body allowlists; no redirects. Each API a tool speaks is one module (`proxy::responses`, `proxy::messages`, `proxy::chat`, through `proxy::api`) to and from `ProxyRequest`'s items; nothing else knows its shapes. An Eidola route's body is held to the gateway's request type before any spend (`proxy::contract`); a key drops or refuses what cannot be carried (`strict_fields`), and a member no route honors is refused unless neutral.
- Proxy strips `refunds`, settles in-band refunds across all four arms before recovery, keeps `ProxyLineage` in RAM.
- Proxy admission counts work, not sockets: a `proxy::work::Ticket` rides the turn's own task until it settles; full shutdown drains via `AppCore::drain_proxy`.

## Accounts, wallet, and provisioning

- Check billing/credential changes against `docs/anonymous-credits.md` and `crates/eidola-server-gateway/AGENTS.md`.
- Account calls go only to the account service the gateway names (`GET /v1/accounts`, `account_service`): `https` (loopback `http` for dev), WebPKI TLS on the backend's route; Basic auth only there, spends only to the gateway; open only Stripe-hosted payment links.
- Wallet tables and gates (`spend_gate`, `issuance_gate`, `spend_recovery_gate`) are per backend; lock `spend_gate` first.
- Automatic issuance is one public rung, sized only from the account service's facts (`allocation::standard_size`); the output ceiling never reads that size (`DEFAULT_ALLOCATION_CREDITS`); oversized holds fail `HoldExceedsDenomination`.
- Issue in two steps (account service debits, gateway `/v1/credentials/issue` signs); verify context/amount/key id; seal refund keys; recover both steps via one `idempotency_key`.
- Never convert beside pending `pre_credential`; check `/v1/keys` via `issuer_calendar` + `issuer_key_epoch`.
- Run `start_credential_provisioner` only in long-lived processes; submit exact presented `TermsDocument`.

## Local models and updates

- Local models: `selectable = added` (`local_model` row, SHA-256 on add, change gate checks hash).
- Resolve `llama-server` via `llama_server_path`, `EIDOLA_LLAMA_SERVER`, or exe sibling — never `$PATH`.
- Strip URLs via `error::request_error_text`; `shutdown_engines`/`running_engines` read engine registry.
- Updates: verify CI Sigstore (`@refs/tags/<tag>`) + attestations via `trust_root`, hop by hop. The CI signature must be a P-384 Fulcio leaf over SHA-384; an attestant signature requires both halves of one pinned `AttestantKeys` (P-384/SHA-384 Rekor bundle + detached ML-DSA-87 signature). Fulcio, Rekor's SETs and its checkpoints stay classical (no PQ Sigstore exists): a transparency limit, not a PQ guarantee, so never let a log proof stand in for a signature check.
- Apply update state (`classify`/`absorb`/seq) under lock on completion; bump `VERDICT_RULES` on changes.

## Testing

- Gate test seams (setters + storage) behind `#[cfg(feature = "test-support")]` + `#[doc(hidden)]`; never in `[dependencies]`.
- `just dev-test` runs the ignored real CPU stack test in `chat_harness/local_stack.rs` after `just dev`, or `just services` + `just dev-gateway`. Use its temporary profile and test-only TLS root; never mutate the normal profile or OS trust. It covers issuance, charging, settlement, a tool round, a follow-up turn and Wallet/Record/Space invalidations. Two more ignored tests, `local_cpu_stack_goes_on_with_lost_streams` and `local_cpu_stack_settles_lost_stream_ends`, lose streams on the same stack; run them by name, one at a time.

```bash
cargo test -p eidola-app-core --test chat_path
EIDOLA_TEST_TRANSPORT=pipe cargo test -p eidola-app-core --test chat_path
cargo test -p eidola-app-core --no-default-features
cargo test -p eidola-app-core --test engine_direct
cargo clippy -p eidola-app-core --target wasm32-unknown-unknown --no-default-features
```
