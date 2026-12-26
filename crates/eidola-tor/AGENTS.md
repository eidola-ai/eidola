# eidola-tor — Tor transport

Arti client (Eidola fork), Turso directory store (`src/store.rs`), and `tinfoil_verifier::pipe::Dialer` (`TorDialer`). TLS/attestation stay in `tinfoil_verifier::pipe`. Native-only; empty on `wasm32`.

## Client, isolation, dormancy, permissions

- `Tor::new(state_dir, cache_dir)` needs a tokio runtime, touches no network, and installs/checks `eidola_tls::provider()` (`IncompatibleCryptoProvider` on mismatch). Relays' link TLS offers only `X25519MLKEM768`, `SecP256r1MLKEM768`, P-256, `X25519` (and P-224), never P-384: keep a 256-bit fallback in the process default or most guards become unreachable.
- Lazy bootstrap (`OnDemand`); deprecated software enters terminal `UpdateRequired` (`DisableClient`, never exits).
- **Permissions:** never disable Arti's checks in code (`TorError::Permissions` on group/world-writable dirs; honors `ARTI_FS_DISABLE_PERMISSION_CHECKS`).
- **Dormancy:** `set_dormant(true)` uses soft dormancy; any use wakes automatically unless `UpdateRequired`.
- **Isolation:** one `TorDialer` = one `IsolationToken`, not `Clone` (share via `Arc` only when streams may share circuits).
- **Exit DNS / no fallback:** names resolve at exit; failed dials never fall back. `DialError` surfaces as `io::Error` source.

## Directory store

- `src/store.rs` implements `tor_dirmgr::storage::Store` in `dir-store.db` + `dir-store.lock` (app-core's Turso dep); `src/block.rs` polls file-backed futures inline (no runtime entry).
- Consensuses live in DB rows; schema mismatch or corruption wipes and recreates the DB.
- Exclusive `flock` on `dir-store.lock`; contended openers run empty read-only (`Blocked { CacheInUse }`) until upgrade.

## Fork and dependencies

- `arti-client`, `tor-rtcompat`, `fs-mistrust` pin one `rev` on `github.com/eidola-ai/arti` (`eidola-2.9.0`) — **bump all three together**.
- Features strictly `tokio`, `rustls`, `custom-dir-store` — never `sqlite`, `compression`, `native-tls`, `experimental`, `full` (`deny.toml` bans `native-tls`, `openssl-sys`, `libsqlite3-sys`, `rusqlite`, `ring`).

## Tests

```sh
cargo test -p eidola-tor
EIDOLA_TOR_LIVE=1 cargo test -p eidola-tor --test live -- --ignored --nocapture
```
