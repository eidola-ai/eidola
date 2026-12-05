//! The client's two durable stores, and what each must never lose.
//!
//! `config.toml` holds preferences rewritten on every zoom step or
//! appearance change — and whatever keys another build kept there, kept as
//! they were (an older build's account among them). Every setter is a
//! read-modify-write of the whole file, so these pin that no preference write
//! can cost what it held: not a hand edit the parser rejects, not a reader
//! that lands mid-write, and not another local user.
//!
//! **The account lives in the database**, beside its Eidola backend's row
//! (`backend_account`): the only credential for the account's balance and
//! subscription, which the server cannot reissue. These pin that it is
//! never in the config, that a linked account is never overwritten, that an
//! account the server created and the profile could not keep is handed back
//! with a recovery file, and that the secret prints redacted.

use eidola_app_core::AppCore;
use eidola_app_core::config::{AppearanceSetting, Config};
use eidola_app_core::error::AppError;

fn make_core() -> (AppCore, tempfile::TempDir) {
    let _ = rustls::crypto::CryptoProvider::install_default(rustls_rustcrypto::provider());
    let dir = tempfile::tempdir().unwrap();
    let config_dir = dir.path().to_path_buf();
    let data_dir = dir.path().join("data");
    (AppCore::new(config_dir, data_dir).expect("open core"), dir)
}

fn config_path(dir: &tempfile::TempDir) -> std::path::PathBuf {
    dir.path().join("config.toml")
}

/// What an older build kept in the file: an account. This build reads no such
/// key, and must write it back exactly as it was.
const KEPT_BY_ANOTHER_BUILD: &str =
    "account_id = \"acct-1\"\naccount_secret = \"s3cret-never-lost\"\n";

/// **The account is never in the config.** Linked, it is in the database, a
/// restart finds it there, and the config file holds no trace of it.
#[test]
fn the_account_lives_in_the_database_and_never_in_the_config() {
    let (core, dir) = make_core();
    core.runtime()
        .block_on(core.set_account_credentials("eidola", "acct-1".into(), "s3cret".into()))
        .unwrap();
    core.set_font_scale(1.25).unwrap();
    let text = std::fs::read_to_string(config_path(&dir)).unwrap();
    assert!(
        !text.contains("s3cret") && !text.contains("acct-1"),
        "the account reached the config:\n{text}"
    );
    drop(core);
    let core = AppCore::new(dir.path().to_path_buf(), dir.path().join("data")).unwrap();
    let state = core
        .runtime()
        .block_on(core.account_state("eidola"))
        .unwrap();
    assert_eq!(state.account_id.as_deref(), Some("acct-1"));
    assert_eq!(
        state.account_secret.as_ref().map(|s| s.expose()),
        Some("s3cret")
    );
    assert!(
        !format!("{state:?}").contains("s3cret"),
        "the account's state prints its secret: {state:?}"
    );
}

/// **A linked account is never overwritten**: a second link is refused and
/// the first stands, until an explicit reset.
#[test]
fn a_linked_account_is_never_overwritten() {
    let (core, _dir) = make_core();
    let link = |id: &str, secret: &str| {
        core.runtime()
            .block_on(core.set_account_credentials("eidola", id.into(), secret.into()))
    };
    link("acct-1", "s3cret-never-lost").unwrap();
    assert!(link("acct-2", "other").is_err(), "a second link was taken");
    let state = core
        .runtime()
        .block_on(core.account_state("eidola"))
        .unwrap();
    assert_eq!(
        state.account_secret.as_ref().map(|s| s.expose()),
        Some("s3cret-never-lost")
    );
    core.runtime()
        .block_on(core.reset_account("eidola"))
        .unwrap();
    link("acct-2", "other").unwrap();
    assert_eq!(
        core.account_fingerprint("eidola"),
        Some(eidola_app_core::config::fingerprint_of("acct-2", "other"))
    );
}

/// Only an Eidola backend holds an account: linking one to any other
/// backend is refused, and nothing is written.
#[test]
fn only_an_eidola_backend_holds_an_account() {
    let (core, _dir) = make_core();
    for backend in ["local", "no-such-backend"] {
        assert!(
            core.runtime()
                .block_on(core.set_account_credentials(backend, "a".into(), "s".into()))
                .is_err(),
            "{backend} took an account"
        );
        let state = core
            .runtime()
            .block_on(core.account_state(backend))
            .unwrap();
        assert!(!state.has_account(), "{backend} holds an account");
    }
}

/// A hand edit the parser refuses (here an unquoted string) must never read
/// as "no config at all" to a setter, or the next preference write saves
/// those defaults over the file — and over what another build kept there.
#[test]
fn a_typo_elsewhere_in_config_never_erases_what_it_held() {
    let (core, dir) = make_core();
    let path = config_path(&dir);
    std::fs::write(&path, format!("{KEPT_BY_ANOTHER_BUILD}language = en\n")).unwrap();

    // Refusing is fine; overwriting is not.
    let _ = core.set_appearance(AppearanceSetting::Day);
    let _ = core.set_font_scale(1.25);

    let after = std::fs::read_to_string(&path).unwrap();
    assert!(
        after.contains("s3cret-never-lost"),
        "a preference write replaced an unreadable config and lost what it held:\n{after}"
    );
}

/// A key this build does not read survives every preference write.
#[test]
fn a_key_another_build_kept_survives_every_preference_write() {
    let (core, dir) = make_core();
    let path = config_path(&dir);
    std::fs::write(&path, KEPT_BY_ANOTHER_BUILD).unwrap();
    core.set_font_scale(1.25).unwrap();
    core.set_language(Some("de".into())).unwrap();
    let after: toml::Table = toml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    assert_eq!(after["account_secret"].as_str(), Some("s3cret-never-lost"));
    assert_eq!(after["account_id"].as_str(), Some("acct-1"));
}

/// The refusal is shown — a settings alert — and the parser's own text
/// quotes the failing line. A sync write cut off inside a secret fails on
/// exactly that line, so the refusal names where, never what.
#[test]
fn refusing_an_unreadable_config_never_quotes_the_secret() {
    let (core, dir) = make_core();
    let path = config_path(&dir);
    std::fs::write(
        &path,
        "account_id = \"acct-1\"\naccount_secret = \"s3cret-cut-off-mid-wri",
    )
    .unwrap();
    let refused = core
        .set_appearance(AppearanceSetting::Day)
        .expect_err("an unreadable config refuses the write");
    let text = format!("{refused} {refused:?}");
    assert!(
        !text.contains("s3cret-cut-off") && text.contains("line 2"),
        "the refusal quotes the secret, or loses its position: {text}"
    );

    // A value parsed into the wrong field is quoted by the message itself.
    std::fs::write(&path, "font_scale = \"s3cret-in-the-wrong-field\"\n").unwrap();
    let refused = core
        .set_appearance(AppearanceSetting::Day)
        .expect_err("an unreadable config refuses the write");
    let text = format!("{refused} {refused:?}");
    assert!(
        !text.contains("s3cret-in-the-wrong-field"),
        "the refusal quotes a value: {text}"
    );
}

/// A write that truncates in place lets a reader landing between the
/// truncate and the write see an empty file (and a crash there leaves it
/// so). The file is only ever replaced whole.
#[test]
fn a_reader_never_sees_a_half_written_config() {
    let (core, dir) = make_core();
    core.set_language(Some("de".into())).unwrap();
    let path = config_path(&dir);

    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let reader = {
        let (path, stop) = (path.clone(), stop.clone());
        std::thread::spawn(move || {
            let mut torn = 0usize;
            while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                if Config::load_from(&path).language().is_none() {
                    torn += 1;
                }
            }
            torn
        })
    };
    for i in 0..300 {
        let scale = if i % 2 == 0 { 1.25 } else { 1.5 };
        core.set_font_scale(scale).unwrap();
    }
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    let torn = reader.join().unwrap();
    assert_eq!(torn, 0, "{torn} reads saw a config that lost its contents");
}

#[cfg(unix)]
#[test]
fn the_config_is_private_to_its_owner() {
    use std::os::unix::fs::PermissionsExt;
    let (core, dir) = make_core();
    core.set_font_scale(1.25).unwrap();
    let mode = std::fs::metadata(config_path(&dir))
        .unwrap()
        .permissions()
        .mode();
    assert_eq!(mode & 0o077, 0, "config.toml is mode {:o}", mode & 0o777);
}

/// Two setters at once — a zoom step on the GUI thread against a background
/// language write, say. Each save publishes only its own bytes, but each is a
/// read-modify-write of the whole file, so without one lock from load to
/// rename the later rename wins with the earlier snapshot, and the field the
/// other setter wrote is gone.
#[test]
fn concurrent_setters_lose_no_update() {
    let (core, dir) = make_core();
    std::thread::scope(|s| {
        s.spawn(|| {
            for i in 0..200 {
                core.set_language(Some(format!("lang-{i}"))).unwrap();
            }
        });
        s.spawn(|| {
            for i in 0..200 {
                core.set_font_scale(1.0 + (i % 50) as f32 / 100.0).unwrap();
            }
        });
    });

    let saved = Config::load_for_update(&config_path(&dir)).unwrap();
    assert_eq!(saved.language_override.as_deref(), Some("lang-199"));
    assert_eq!(saved.font_scale_override, Some(1.49));
}

/// A crash between a save's create and its rename leaves its temporary
/// beside the profile, holding whatever the file held. The next update
/// sweeps it, under the lock no other save of the file can be in flight
/// without, and leaves anything that only resembles one alone.
#[test]
fn a_crashed_saves_temporary_is_swept_by_the_next_update() {
    let (core, dir) = make_core();
    std::fs::write(config_path(&dir), KEPT_BY_ANOTHER_BUILD).unwrap();
    let stale = dir
        .path()
        .join(format!("config.toml.{}.tmp", "0123456789abcdef".repeat(2)));
    std::fs::write(&stale, KEPT_BY_ANOTHER_BUILD).unwrap();
    let kept = ["config.toml.notes.tmp", "config.toml.bak", "other.toml.tmp"];
    for name in kept {
        std::fs::write(dir.path().join(name), "").unwrap();
    }

    core.set_font_scale(1.25).unwrap();

    assert!(
        !stale.exists(),
        "the crashed save's temporary was left behind"
    );
    for name in kept {
        assert!(dir.path().join(name).exists(), "{name} was swept");
    }
    let saved: toml::Table =
        toml::from_str(&std::fs::read_to_string(config_path(&dir)).unwrap()).unwrap();
    assert_eq!(saved["account_secret"].as_str(), Some("s3cret-never-lost"));
}

/// What changes under an account create while `POST /v1/account` is in
/// flight, before the server answers: the server keeps only the secret's
/// hash, so from its 201 on the response is the only copy.
#[derive(Clone, Copy)]
enum Meanwhile {
    /// The database refuses the account's write.
    TheDatabaseFails,
    /// Another account is linked to the backend (another window's link).
    AnAccountIsLinked,
}

/// `POST /v1/account`: does what [`Meanwhile`] says, then creates the
/// account.
///
/// **It holds the core only weakly.** wiremock pools its servers and clears a
/// returned server's mocks when the next test takes it, inside that test's
/// own async context; a strong reference here would make that the core's
/// last owner, and dropping a core (its runtime) there panics. The strong
/// reference lives only on the thread below, which ends before the answer.
struct CreateAfter {
    core: std::sync::Weak<AppCore>,
    meanwhile: Meanwhile,
}

impl wiremock::Respond for CreateAfter {
    fn respond(&self, _: &wiremock::Request) -> wiremock::ResponseTemplate {
        let core = self.core.clone();
        let meanwhile = self.meanwhile;
        // The core's runtime is not this one: a thread of its own drives it.
        std::thread::spawn(move || {
            let core = core.upgrade().expect("the test holds the core");
            match meanwhile {
                Meanwhile::TheDatabaseFails => core.test_fail_account_writes(true),
                Meanwhile::AnAccountIsLinked => core
                    .runtime()
                    .block_on(core.set_account_credentials(
                        "eidola",
                        "acct-1".into(),
                        "s3cret-never-lost".into(),
                    ))
                    .unwrap(),
            }
        })
        .join()
        .unwrap();
        wiremock::ResponseTemplate::new(201).set_body_json(serde_json::json!({
            "account_id": "00000000-0000-0000-0000-00000000000c",
            "secret": "only-copy-of-the-new-secret",
            "created_at": "2025-01-01T00:00:00Z",
        }))
    }
}

/// `POST /v1/account/terms` — records the `Authorization` each submission
/// went out under, and accepts it.
struct RecordTerms(std::sync::Arc<std::sync::Mutex<Vec<String>>>);

impl wiremock::Respond for RecordTerms {
    fn respond(&self, request: &wiremock::Request) -> wiremock::ResponseTemplate {
        let auth = request
            .headers
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .unwrap_or_default()
            .to_string();
        self.0.lock().unwrap().push(auth);
        wiremock::ResponseTemplate::new(204)
    }
}

/// The one document the reader is shown and accepts.
fn presented_terms() -> eidola_app_core::TermsDocument {
    eidola_app_core::TermsDocument {
        document: "terms_of_service".into(),
        version: 3,
        url: "https://example.invalid/terms_of_service/".into(),
        sha256: "a".repeat(64),
    }
}

/// HTTP Basic credentials as they go on the wire.
fn basic(id: &str, secret: &str) -> String {
    use base64::Engine as _;
    format!(
        "Basic {}",
        base64::engine::general_purpose::STANDARD.encode(format!("{id}:{secret}"))
    )
}

/// Create an account, accepting [`presented_terms`], against a server whose
/// create lets `meanwhile` happen first; returns the create's outcome, the
/// account the backend holds after it, the `Authorization` of each terms
/// submission, and any recovery file the create left beside the profile.
fn create_while(meanwhile: Meanwhile) -> CreateOutcome {
    let _ = rustls::crypto::CryptoProvider::install_default(rustls_rustcrypto::provider());
    let dir = tempfile::tempdir().unwrap();
    let client = reqwest::Client::builder().build().unwrap();
    let core = std::sync::Arc::new(
        AppCore::with_test_http_client(dir.path().to_path_buf(), dir.path().join("data"), client)
            .expect("open core"),
    );
    let submissions = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let server = core.runtime().block_on(async {
        let server = wiremock::MockServer::start().await;
        // The gateway names this same mock as its account service.
        wiremock::Mock::given(wiremock::matchers::method("GET"))
            .and(wiremock::matchers::path("/v1/accounts"))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({ "base_url": server.uri() })),
            )
            .mount(&server)
            .await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/v1/account"))
            .respond_with(CreateAfter {
                core: std::sync::Arc::downgrade(&core),
                meanwhile,
            })
            .mount(&server)
            .await;
        let doc = presented_terms();
        wiremock::Mock::given(wiremock::matchers::method("GET"))
            .and(wiremock::matchers::path("/v1/terms"))
            .respond_with(
                wiremock::ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "documents": [{
                        "document": doc.document,
                        "version": doc.version,
                        "url": doc.url,
                        "sha256": doc.sha256,
                    }],
                })),
            )
            .mount(&server)
            .await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/v1/account/terms"))
            .respond_with(RecordTerms(submissions.clone()))
            .mount(&server)
            .await;
        server
    });
    core.runtime()
        .block_on(core.set_base_url("eidola", server.uri()))
        .expect("set base url");
    let created = core
        .runtime()
        .block_on(core.account_create("eidola", vec![presented_terms()]));
    core.test_fail_account_writes(false);
    let held = core
        .runtime()
        .block_on(core.account_state("eidola"))
        .unwrap();
    let submitted = submissions.lock().unwrap().clone();
    let recovery = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("account-recovery-"))
        })
        .map(|file| {
            #[cfg(unix)]
            let mode = {
                use std::os::unix::fs::PermissionsExt as _;
                std::fs::metadata(&file).unwrap().permissions().mode() & 0o777
            };
            // Only Unix has the bits; elsewhere the assertion holds trivially.
            #[cfg(not(unix))]
            let mode = 0o600;
            let text = std::fs::read_to_string(&file).unwrap();
            (file.clone(), toml::from_str(&text).unwrap(), mode)
        });
    drop(server);
    CreateOutcome {
        created,
        held,
        submitted,
        recovery,
    }
}

/// What [`create_while`] observed.
struct CreateOutcome {
    created: Result<eidola_app_core::AccountCreateResult, AppError>,
    /// The account the backend holds afterwards.
    held: eidola_app_core::AccountState,
    /// The `Authorization` of each terms submission.
    submitted: Vec<String>,
    /// A recovery file beside the profile: its path, what it holds, and its
    /// permission bits.
    recovery: Option<(
        std::path::PathBuf,
        eidola_app_core::config::AccountRecovery,
        u32,
    )>,
}

/// The database refuses the account's write, but the account already exists
/// by then. The refusal must hand the credential back, not drop it with an
/// ordinary error, and leave it on disk for a caller that drops the error.
#[test]
fn a_created_account_survives_a_database_that_could_not_keep_it() {
    let CreateOutcome {
        created,
        held,
        submitted,
        recovery,
    } = create_while(Meanwhile::TheDatabaseFails);
    // The credential outlives a caller that drops the error (a window closed
    // mid-create): it is on disk, owner-only, naming the backend it is for.
    let (file, saved, mode) = recovery.expect("no recovery file was written");
    assert_eq!(
        (
            saved.backend.as_str(),
            saved.account_id.as_str(),
            saved.account_secret.as_str(),
            mode
        ),
        (
            "eidola",
            "00000000-0000-0000-0000-00000000000c",
            "only-copy-of-the-new-secret",
            0o600
        ),
        "the recovery file does not hold the credential privately"
    );
    match created {
        Err(AppError::AccountNotSaved { account, .. }) => {
            assert_eq!(account.recovery_file.as_deref(), Some(file.as_path()));
            assert_eq!(account.account_id, "00000000-0000-0000-0000-00000000000c");
            assert_eq!(account.secret.expose(), "only-copy-of-the-new-secret");
            let terms = &account.terms;
            // The snapshot the reader accepted is recorded for the account it
            // was accepted for, so linking it later does not come back gated.
            assert!(
                matches!(terms, eidola_app_core::TermsAcceptance::Complete),
                "the accepted terms were not recorded: {terms:?}"
            );
        }
        other => panic!("the created credential was not handed back: {other:?}"),
    }
    assert!(!held.has_account(), "a refused write left an account");
    assert_eq!(
        submitted,
        vec![basic(
            "00000000-0000-0000-0000-00000000000c",
            "only-copy-of-the-new-secret"
        )],
        "the accepted terms did not go out as the new account"
    );
}

/// The check for "no account yet" ran before the request. An account linked
/// while it was in flight is seen by the write itself, and is never
/// overwritten: its secret would be the one lost. The new one comes back.
#[test]
fn an_account_linked_while_creating_is_never_overwritten() {
    let CreateOutcome {
        created,
        held,
        submitted,
        recovery,
    } = create_while(Meanwhile::AnAccountIsLinked);
    assert!(recovery.is_some(), "no recovery file was written");
    // Accepted for the account being created, never for the one that was
    // linked meanwhile.
    assert_eq!(
        submitted,
        vec![basic(
            "00000000-0000-0000-0000-00000000000c",
            "only-copy-of-the-new-secret"
        )],
        "the accepted terms went out under another account"
    );
    let err = match created {
        Err(e @ AppError::AccountNotSaved { .. }) => e,
        other => panic!("the create wrote over a linked account: {other:?}"),
    };
    assert_eq!(
        (
            held.account_id.as_deref(),
            held.account_secret.as_ref().map(|s| s.expose())
        ),
        (Some("acct-1"), Some("s3cret-never-lost")),
        "the linked account was replaced"
    );
    // The secret travels for the surface to show, never into a log line.
    let AppError::AccountNotSaved { account, .. } = &err else {
        unreachable!()
    };
    assert_eq!(account.secret.expose(), "only-copy-of-the-new-secret");
    for printed in [format!("{err}"), format!("{err:?}")] {
        assert!(
            !printed.contains("only-copy-of-the-new-secret"),
            "the error prints its secret: {printed}"
        );
    }
}

/// **The core's copy of the accounts never goes back to an account already
/// unlinked.** A backend write's refresh reads the account rows, and before
/// it reads the backend rows a reset of the account commits: the reset waits
/// for that refresh to publish, then publishes its own, so the copy ends with
/// no account — `account_fingerprint` and `config_state` say none, and a
/// payment link minted for the old account is not opened.
#[test]
fn a_refresh_in_flight_never_brings_back_an_account_reset_meanwhile() {
    let (core, _dir) = make_core();
    core.runtime()
        .block_on(core.set_account_credentials("eidola", "acct-1".into(), "s3cret".into()))
        .unwrap();
    let (reached, release) = core.test_pause_next_registry_refresh();
    std::thread::scope(|s| {
        let write = s.spawn(|| {
            core.runtime()
                .block_on(core.set_backend_enabled("local".into(), false))
                .unwrap()
        });
        core.runtime()
            .block_on(reached)
            .expect("the backend write's refresh read the accounts");
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let core = &core;
        let reset = s.spawn(move || {
            core.runtime()
                .block_on(core.reset_account("eidola"))
                .unwrap();
            let _ = done_tx.send(());
        });
        // Long enough for a reset that does not wait to commit and publish.
        let _ = done_rx.recv_timeout(std::time::Duration::from_secs(1));
        release.send(()).unwrap();
        write.join().unwrap();
        reset.join().unwrap();
    });
    assert_eq!(
        core.account_fingerprint("eidola"),
        None,
        "an unlinked account came back into the core's copy"
    );
    assert!(!core.config_state().has_account);
}
