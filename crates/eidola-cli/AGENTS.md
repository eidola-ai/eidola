# eidola-cli — Agent Development Guide

CLI over `eidola-app-core`. Bundled in GUI payloads and shipped as static musl Linux binaries (`oci/eidola-cli/Containerfile`, `oci/eidola-cli-arm64/Containerfile`).

## Structure and error surface

- `main.rs` parses argv first (`--help`/`--version`/usage work while locked); `service` and `model show` also run pre-session.
- Startup and command errors route through one `report(&err)` renderer with actionable hints.
- `serve` owns the profile in the foreground. The desktop GUI runs the same workers, proxy and same-user IPC server.
- Every profile command is written once, as control-protocol verbs on a `Session`: the running owner answers, or with none this process does (`Profile::asked`). Never add a second, in-process path, and never start `start_profile_host` in a command. `chat` stays `By::Resident`: a short-lived process converts credits as it spends them, which pairs the two by time (`docs/anonymous-credits.md`). Check both profile roots in `hello` before dispatch.
- Account identity, trust and consent administration remain offline (`Profile::held`; everything else is `Profile::asked`); proxy administration, including key grants and revocation, is live over same-user IPC only. Never expose it through inference HTTP.

## Command invariants

- **Scripting**: `chat` writes only answer text to stdout (reasoning/notices/footer -> stderr; exit 0 on truncated/declined; `chat --continue <post>` when `continuable`). Remote text (model output, backend errors, server-supplied names) goes through `terminal.rs` when printed: controls render inert on a TTY, bytes stay exact when piped. `update check` exits `2` (unverifiable) / `3` (claims changed) and attributes client-mode verdicts to the GUI build.
- **Secrets**: `backend token <id>` reads non-TTY stdin only; `account export` writes owner-only file (no overwrite; refuses a folder whose ACL new files inherit) or `--stdout` embedded; `transport socks list` hides passwords; IPC checks `account.fingerprint`.
- **`configure`**: Validates all flags, roles, CA PEMs, measurements, separators, and pins before writing; rejects blank CA files (use `--clear-hardware-*-ca`).
- **Consent & checkout**: `create --accept-terms` / `accept-terms` print and submit the exact fetched snapshot and report `TermsAcceptance`; `checkout` checks `minted_for` against fresh `account_fingerprint`.
- **Snapshots**: `wallet credentials list` splits one `credential_lifecycle` read; `model list` reconciles rows and `running_engines` in one round trip (`LocalModelInfo::on_disk`).

## Linux systemd user service (`service.rs`)

Runs pre-session (`service stop` works while locked). Writes `$XDG_CONFIG_HOME/systemd/user/eidola.service` from a Rust `const` template (crane strips `.service`) running `eidola-gui --windowless` (standalone: `service install --headless` runs `eidola serve`). Verified on systemd 257:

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
