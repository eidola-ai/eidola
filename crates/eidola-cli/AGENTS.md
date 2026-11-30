# eidola-cli — Agent Development Guide

CLI over `eidola-app-core`. Bundled in GUI payloads and shipped as static musl Linux binaries (`oci/eidola-cli/Containerfile`, `oci/eidola-cli-arm64/Containerfile`).

## Structure and error surface

- `main.rs` parses argv first (`--help`/`--version`/usage work while locked); `service` and `model show` also run pre-session.
- Startup and command errors route through one `report(&err)` renderer with actionable hints.
- `Session` (`session.rs`) unifies embedded and client modes behind one typed `Failure` enum.

## Client mode (`client.rs`, `session.rs`)

Single-writer DB: dial the GUI's Unix control socket (`eidola_app_core::ipc`) first, falling back to `AppCore::new_for_command`.

- **Profile match (`Session::open`)**: `hello` must return `config_dir` (raw bytes, canonicalized via longest existing ancestor) matching ours; missing (`Incomplete`) or mismatch (`OtherProfile`) refuses before dispatch.
- **Fallback**: Absent/stale sockets and `sun_path` overflow (`InvalidInput`, no OS errno) fall back; other dial errors fail.
- **Locks**: On `DatabaseInUse` with no socket, retry handshakes up to `STARTUP_GRACE` (2s) before refusing with PID. Another command (`new_for_command`) is waited on up to `--lock-wait` (600s; `0` refuses), announced once on stderr, re-dialing each tick. `--embedded` skips client mode (still waits on commands, refuses GUI immediately).
- **Refused in client mode (`Session::local`)**: Never mutates identity/trust/consent/secrets over IPC. Embedded-only: `configure` trust bundle/readback, `account {create,accept-terms,reset,configure,allocate,export}`, `backend {add,remove,restore,token}`. Transport/SOCKS use IPC.
- **Mode differences**: `model load` persists in GUI; `chat` without `--model` defers default to GUI; Ctrl-C detaches delivery in client mode (GUI settles turn) vs. kills embedded; sub-spaces run only with GUI.

## Command invariants

- **Scripting**: `chat` writes only answer text to stdout (reasoning/notices/footer -> stderr; exit 0 on truncated/declined; `chat --continue <post>` when `continuable`). `update check` exits `2` (unverifiable) / `3` (claims changed) and attributes client-mode verdicts to the GUI build.
- **Secrets**: `backend token <id>` reads non-TTY stdin only; `account export` writes owner-only file (no overwrite) or `--stdout` embedded; `transport socks list` hides passwords; IPC checks `account.fingerprint`.
- **`configure`**: Validates all flags, roles, CA PEMs, measurements, separators, and pins before writing; rejects blank CA files (use `--clear-hardware-*-ca`).
- **Consent & checkout**: `create --accept-terms` / `accept-terms` print and submit the exact fetched snapshot and report `TermsAcceptance`; `checkout` checks `minted_for` against fresh `account_fingerprint`.
- **Snapshots**: `wallet credentials list` splits one `credential_lifecycle` read; `model list` reconciles rows and `running_engines` in one round trip (`LocalModelInfo::on_disk`).

## Linux systemd user service (`service.rs`)

Runs pre-session (`service stop` works while locked). Writes `$XDG_CONFIG_HOME/systemd/user/eidola.service` from a Rust `const` template (crane strips `.service`) running `eidola-gui --windowless`. Verified on systemd 257:

- Ignore relative/empty `XDG_CONFIG_HOME` (`$HOME/.config`); refuse relative/empty `HOME`.
- Resolve exec via `std::path::absolute` (not `canonicalize`), check `faccessat(X_OK, AT_EACCESS)`, walk past unusable `PATH` entries, reject control chars.
- Quote `ExecStart=` escaping `"`/`\` and `%` -> `%%`, never `$` -> `$$` on program word.
- Preflight `systemctl --user daemon-reload` (not `--version`) before writing.

## Build and test

```bash
just build cli
just run cli -- --help
cargo test -p eidola-cli
```
