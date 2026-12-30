//! Profile operations use IPC. Only offline administration opens the database.
use std::path::PathBuf;

use eidola_app_core::error::AppError;
use eidola_app_core::ipc::{Verb, verb};
use eidola_app_core::{AppCore, ChatStreamEvent};

use crate::client::{Client, Dial, Failure};

/// Who is answering.
enum Mode {
    /// This process holds the profile.
    OfflineAdmin(AppCore),
    /// A running Eidola holds it, and we are asking it.
    Client {
        /// The client's I/O is bound to the runtime that created it, so the
        /// two live and die together.
        runtime: tokio::runtime::Runtime,
        /// One request at a time — a command is one operation, and the lock
        /// is what makes that a fact rather than a convention.
        client: tokio::sync::Mutex<Client>,
    },
}

/// The session a command runs against.
pub struct Session {
    mode: Mode,
}

/// Why no session could be opened.
#[derive(Debug)]
pub enum Startup {
    /// Opening the profile in this process failed.
    Core(AppError),
    /// The profile is held by a process that does not answer for it.
    NotAccepting {
        pid: Option<u32>,
    },
    /// The app answering for this data directory composes its profile from a
    /// different config root, so it speaks for another account, another
    /// default template and another update feed than this command was given.
    OtherProfile {
        ours: PathBuf,
        theirs: PathBuf,
    },
    /// The conversation with the running app failed before it began.
    Dial(Failure),
    NoOwner,
}

impl std::fmt::Display for Startup {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Startup::Core(e) => write!(f, "{e}"),
            Startup::NotAccepting { pid } => {
                write!(f, "Eidola is running")?;
                if let Some(pid) = pid {
                    write!(f, " (pid {pid})")?;
                }
                write!(f, " but is not accepting local connections")
            }
            // Both roots printed rather than compared: the decision was made
            // on their bytes, and this is only the sentence about it, so a
            // root that does not render exactly still names itself as well as
            // it can be named.
            Startup::OtherProfile { ours, theirs } => write!(
                f,
                "the Eidola running for this data directory reads its config from \
                 {}, not {} — it speaks for a different profile",
                theirs.display(),
                ours.display()
            ),
            Startup::Dial(e) => write!(f, "{e}"),
            Startup::NoOwner => write!(
                f,
                "no profile owner is listening; start the desktop app or run `eidola serve`"
            ),
        }
    }
}

impl Session {
    pub fn open(
        config_dir: PathBuf,
        data_dir: PathBuf,
        offline_admin: bool,
    ) -> Result<Self, Startup> {
        let mode = if offline_admin {
            Mode::OfflineAdmin(
                AppCore::new_for_command(config_dir, data_dir).map_err(Startup::Core)?,
            )
        } else {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|e| {
                    Startup::Core(AppError::Internal {
                        message: e.to_string(),
                    })
                })?;
            let client = runtime
                .block_on(Client::connect(&config_dir, &data_dir))
                .map_err(|e| match e {
                    Dial::NoListener => Startup::NoOwner,
                    Dial::NotAccepting => Startup::NotAccepting { pid: None },
                    Dial::OtherProfile { ours, theirs } => Startup::OtherProfile { ours, theirs },
                    Dial::Failed(e) => Startup::Dial(e),
                })?;
            Mode::Client {
                runtime,
                client: tokio::sync::Mutex::new(client),
            }
        };
        Ok(Self { mode })
    }

    fn client(&self) -> Result<&tokio::sync::Mutex<Client>, Failure> {
        match &self.mode {
            Mode::Client { client, .. } => Ok(client),
            Mode::OfflineAdmin(_) => Err(AppError::Internal {
                message: "offline administration attempted a resident operation".into(),
            }
            .into()),
        }
    }

    /// The runtime this session's work runs on.
    pub fn runtime(&self) -> &tokio::runtime::Runtime {
        match &self.mode {
            Mode::OfflineAdmin(core) => core.runtime(),
            Mode::Client { runtime, .. } => runtime,
        }
    }

    /// Whether the work is happening in another process.
    #[cfg(test)]
    pub fn is_client(&self) -> bool {
        matches!(self.mode, Mode::Client { .. })
    }

    /// The version of the app answering, in client mode.
    pub async fn app_version(&self) -> Option<String> {
        match &self.mode {
            Mode::OfflineAdmin(_) => None,
            Mode::Client { client, .. } => Some(client.lock().await.app_version().to_string()),
        }
    }

    /// How many streamed events this build could not read (see
    /// [`Client::unread_events`]). Always zero in embedded mode, where there
    /// is no wire to be newer than us.
    pub async fn unread_events(&self) -> u32 {
        match &self.mode {
            Mode::OfflineAdmin(_) => 0,
            Mode::Client { client, .. } => client.lock().await.unread_events(),
        }
    }

    /// The core, for work that must run against the profile in this process.
    /// `what` names what was refused, so the reader is told which part of the
    /// command could not happen rather than that something could not.
    pub fn local(&self, what: &'static str) -> Result<&AppCore, Failure> {
        match &self.mode {
            Mode::OfflineAdmin(core) => Ok(core),
            Mode::Client { .. } => Err(Failure::EmbeddedOnly { what }),
        }
    }

    /// Ask the process holding the profile to run `verb`.
    pub async fn call<V: Verb>(&self, verb: V) -> Result<V::Answer, Failure> {
        self.client()?.lock().await.call(verb).await
    }

    /// Ask it for a turn, whose events go to `events` as they arrive.
    pub async fn stream<V: Verb>(
        &self,
        verb: V,
        events: tokio::sync::mpsc::UnboundedSender<ChatStreamEvent>,
    ) -> Result<V::Answer, Failure> {
        self.client()?.lock().await.stream(verb, &events).await
    }

    /// Set the profile's transport, which the app applies in client mode.
    pub async fn set_transport_default(
        &self,
        transport: eidola_app_core::BackendTransport,
    ) -> Result<(), Failure> {
        match &self.mode {
            Mode::OfflineAdmin(core) => Ok(core.set_transport_default(transport).await?),
            Mode::Client { .. } => {
                self.call(verb::TransportSetDefault { transport }).await?;
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eidola_app_core::CredentialLifecycleInfo;
    use eidola_app_core::ipc::{
        HelloResult, PROTOCOL_VERSION, Response, decode_request, encode_line, socket_path,
    };

    /// Answer `hello` on one connection, then read until the caller leaves.
    /// Runs on its own runtime in its own thread, because the thing under test
    /// blocks the one it is called on.
    fn greeter(dir: &std::path::Path) -> std::thread::JoinHandle<()> {
        let config_dir = eidola_app_core::ipc::path_bytes(dir);
        let listener =
            std::os::unix::net::UnixListener::bind(socket_path(dir)).expect("bind the socket");
        std::thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("runtime");
            runtime.block_on(async move {
                listener.set_nonblocking(true).expect("nonblocking");
                let listener = tokio::net::UnixListener::from_std(listener).expect("adopt");
                let (stream, _) = listener.accept().await.expect("accept");
                let (reader, mut writer) = stream.into_split();
                let mut frames =
                    eidola_app_core::ipc::FrameReader::new(tokio::io::BufReader::new(reader));
                while let Ok(Some(line)) = frames.next_line().await {
                    let request = decode_request(line).expect("a frame");
                    let answer = Response::end(
                        request.id,
                        &HelloResult {
                            protocol: PROTOCOL_VERSION,
                            app_version: "9.9.9".into(),
                            config_dir: Some(config_dir.clone()),
                        },
                    );
                    use tokio::io::AsyncWriteExt;
                    if writer.write_all(&encode_line(&answer)).await.is_err() {
                        return;
                    }
                }
            });
        })
    }

    /// An app whose wallet **settled between** the moments a two-read listing
    /// would have sampled it.
    ///
    /// Asked for the sections separately it answers exactly as such an app
    /// honestly would either side of a settlement: the credential still in
    /// flight, and the successor it has already become — the pair that never
    /// coexisted. Asked for the lifecycle it answers from one view read, where
    /// only the successor is there. Every verb it is asked is recorded, so a
    /// listing that takes more than one read is visible rather than merely
    /// wrong.
    fn wallet_app(
        dir: &std::path::Path,
        seen: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    ) -> std::thread::JoinHandle<()> {
        use eidola_app_core::ipc::WalletLifecycleResult;
        let config_dir = eidola_app_core::ipc::path_bytes(dir);
        let listener =
            std::os::unix::net::UnixListener::bind(socket_path(dir)).expect("bind the socket");
        std::thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("runtime");
            runtime.block_on(async move {
                listener.set_nonblocking(true).expect("nonblocking");
                let listener = tokio::net::UnixListener::from_std(listener).expect("adopt");
                let (stream, _) = listener.accept().await.expect("accept");
                let (reader, mut writer) = stream.into_split();
                let mut frames =
                    eidola_app_core::ipc::FrameReader::new(tokio::io::BufReader::new(reader));
                while let Ok(Some(line)) = frames.next_line().await {
                    let request = decode_request(line).expect("a frame");
                    seen.lock().expect("seen").push(request.verb.clone());
                    let answer = match request.verb.as_str() {
                        "hello" => Response::end(
                            request.id,
                            &HelloResult {
                                protocol: PROTOCOL_VERSION,
                                app_version: "9.9.9".into(),
                                config_dir: Some(config_dir.clone()),
                            },
                        ),
                        "wallet.lifecycle" => Response::end(
                            request.id,
                            &WalletLifecycleResult {
                                credentials: vec![lifecycle_row("successor", 2, "active", None)],
                            },
                        ),
                        // The stale half a second read could still return.
                        "wallet.spending" => Response::end(
                            request.id,
                            &eidola_app_core::ipc::WalletSpendingResult {
                                credentials: vec![eidola_app_core::InFlightCredentialInfo {
                                    nonce: "predecessor".into(),
                                    credits: 100,
                                    generation: 1,
                                    spend_amount: 40,
                                }],
                            },
                        ),
                        other => panic!("unexpected verb {other}"),
                    };
                    use tokio::io::AsyncWriteExt;
                    if writer.write_all(&encode_line(&answer)).await.is_err() {
                        return;
                    }
                }
            });
        })
    }

    fn lifecycle_row(
        nonce: &str,
        generation: i64,
        state: &str,
        spend_amount: Option<i64>,
    ) -> CredentialLifecycleInfo {
        CredentialLifecycleInfo {
            nonce: nonce.to_string(),
            credits: 60,
            generation,
            created_at: 1_000 + generation,
            state: state.to_string(),
            spend_amount,
        }
    }

    #[test]
    fn the_wallet_listing_reads_one_snapshot() {
        let dir = tempfile::tempdir().expect("tempdir");
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let server = wallet_app(dir.path(), std::sync::Arc::clone(&seen));
        let session =
            Session::open(dir.path().into(), dir.path().into(), false).expect("client mode");

        let wallet = session
            .runtime()
            .block_on(crate::wallet_listing(&session, None))
            .expect("the listing reads");
        let (spending, active) = crate::wallet_sections(&wallet);
        assert!(
            spending.is_empty(),
            "the settle already happened; nothing is in flight"
        );
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].nonce, "successor");

        drop(session);
        server.join().expect("the server ends with the connection");
        assert_eq!(
            *seen.lock().expect("seen"),
            vec!["hello".to_string(), "wallet.lifecycle".to_string()],
            "the listing takes one read — a second one is what lets the wallet \
             settle underneath it"
        );
    }

    fn profile_greeter(
        dir: &std::path::Path,
        config_dir: Option<Vec<u8>>,
        seen: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    ) -> std::thread::JoinHandle<()> {
        let listener =
            std::os::unix::net::UnixListener::bind(socket_path(dir)).expect("bind the socket");
        std::thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("runtime");
            runtime.block_on(async move {
                listener.set_nonblocking(true).expect("nonblocking");
                let listener = tokio::net::UnixListener::from_std(listener).expect("adopt");
                let (stream, _) = listener.accept().await.expect("accept");
                let (reader, mut writer) = stream.into_split();
                let mut frames =
                    eidola_app_core::ipc::FrameReader::new(tokio::io::BufReader::new(reader));
                while let Ok(Some(line)) = frames.next_line().await {
                    let request = decode_request(line).expect("a frame");
                    seen.lock().expect("seen").push(request.verb.clone());
                    let answer = Response::end(
                        request.id,
                        &HelloResult {
                            protocol: PROTOCOL_VERSION,
                            app_version: "9.9.9".into(),
                            config_dir: config_dir.clone(),
                        },
                    );
                    use tokio::io::AsyncWriteExt;
                    if writer.write_all(&encode_line(&answer)).await.is_err() {
                        return;
                    }
                }
            });
        })
    }

    #[test]
    fn an_app_serving_another_profile_is_refused_before_any_verb() {
        let dir = tempfile::tempdir().expect("tempdir");
        // One data root, two config roots — the state the selection rule
        // could not see before, because the socket is found through the data
        // root alone.
        let ours = dir.path().join("ours");
        let theirs = dir.path().join("theirs");
        std::fs::create_dir(&ours).expect("our config root");
        std::fs::create_dir(&theirs).expect("their config root");
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let server = profile_greeter(
            dir.path(),
            Some(eidola_app_core::ipc::path_bytes(&theirs)),
            std::sync::Arc::clone(&seen),
        );

        match Session::open(ours.clone(), dir.path().into(), false) {
            Err(Startup::OtherProfile { ours: o, theirs: t }) => {
                assert_eq!(o, ours);
                assert_eq!(t, theirs);
            }
            other => panic!(
                "an app serving another config root must not take this command: {:?}",
                other.map(|_| ())
            ),
        }
        server.join().expect("the server ends with the connection");
        assert_eq!(
            *seen.lock().expect("seen"),
            vec!["hello".to_string()],
            "the refusal lands in the handshake — nothing was dispatched at it"
        );
    }

    #[test]
    fn the_refusal_names_both_roots_and_what_to_do() {
        let rendered = Startup::OtherProfile {
            ours: "/here/eidola".into(),
            theirs: "/there/eidola".into(),
        }
        .to_string();
        assert!(rendered.contains("/here/eidola"), "{rendered}");
        assert!(rendered.contains("/there/eidola"), "{rendered}");
        assert!(rendered.contains("different profile"), "{rendered}");
    }

    /// An app answering `account.fingerprint` from a pair it holds, which the
    /// test changes between asks; every ask's backend is recorded.
    fn fingerprint_app(
        dir: &std::path::Path,
        held: std::sync::Arc<std::sync::Mutex<Option<(String, String)>>>,
        asked: std::sync::Arc<std::sync::Mutex<Vec<Option<String>>>>,
    ) -> std::thread::JoinHandle<()> {
        let config_dir = eidola_app_core::ipc::path_bytes(dir);
        let listener =
            std::os::unix::net::UnixListener::bind(socket_path(dir)).expect("bind the socket");
        std::thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("runtime");
            runtime.block_on(async move {
                listener.set_nonblocking(true).expect("nonblocking");
                let listener = tokio::net::UnixListener::from_std(listener).expect("adopt");
                let (stream, _) = listener.accept().await.expect("accept");
                let (reader, mut writer) = stream.into_split();
                let mut frames =
                    eidola_app_core::ipc::FrameReader::new(tokio::io::BufReader::new(reader));
                while let Ok(Some(line)) = frames.next_line().await {
                    let request = decode_request(line).expect("a frame");
                    let answer = match request.verb.as_str() {
                        "hello" => Response::end(
                            request.id,
                            &HelloResult {
                                protocol: PROTOCOL_VERSION,
                                app_version: "9.9.9".into(),
                                config_dir: Some(config_dir.clone()),
                            },
                        ),
                        "account.fingerprint" => {
                            let backend = request.params["backend"].as_str().map(str::to_string);
                            asked.lock().expect("asked").push(backend);
                            let fingerprint =
                                held.lock().expect("held").as_ref().map(|(id, secret)| {
                                    eidola_app_core::config::fingerprint_of(id, secret)
                                });
                            Response::end(
                                request.id,
                                &eidola_app_core::ipc::AccountFingerprintResult { fingerprint },
                            )
                        }
                        other => panic!("unexpected verb {other}"),
                    };
                    use tokio::io::AsyncWriteExt;
                    if writer.write_all(&encode_line(&answer)).await.is_err() {
                        return;
                    }
                }
            });
        })
    }

    /// **In client mode the fingerprint is the app's, asked fresh each time**:
    /// the app holds the profile, so nothing captured when the session opened
    /// can answer it, and the backend the caller names travels with the ask.
    #[test]
    fn the_account_fingerprint_is_asked_of_the_app_each_time() {
        let dir = tempfile::tempdir().expect("tempdir");
        let held = std::sync::Arc::new(std::sync::Mutex::new(None));
        let asked = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let _server = fingerprint_app(dir.path(), held.clone(), asked.clone());
        let session =
            Session::open(dir.path().into(), dir.path().into(), false).expect("client mode");
        let ask = |backend: Option<&str>| {
            session
                .runtime()
                .block_on(session.call(verb::AccountFingerprint {
                    backend: backend.map(str::to_string),
                }))
                .expect("the app answers")
                .fingerprint
        };

        assert_eq!(ask(None), None, "nothing linked yet");
        *held.lock().unwrap() = Some(("acct".into(), "one".into()));
        let first = ask(None).expect("linked");
        *held.lock().unwrap() = Some(("acct".into(), "two".into()));
        let second = ask(Some("gateway-2")).expect("linked");
        assert_ne!(
            first, second,
            "a new secret under the same id is new credentials"
        );
        assert!(!second.contains("two"), "{second}");
        assert_eq!(
            *asked.lock().unwrap(),
            vec![None, None, Some("gateway-2".to_string())]
        );
    }

    #[test]
    fn the_refusal_says_what_to_do_about_it() {
        let rendered = Startup::NotAccepting { pid: Some(77) }.to_string();
        assert!(rendered.contains("running"), "{rendered}");
        assert!(rendered.contains("not accepting"), "{rendered}");
        assert!(rendered.contains("77"), "the holder is named: {rendered}");
        let anonymous = Startup::NotAccepting { pid: None }.to_string();
        assert!(!anonymous.contains("pid"), "{anonymous}");
    }

    #[test]
    fn a_socket_that_answers_takes_the_command() {
        let dir = tempfile::tempdir().expect("tempdir");
        let server = greeter(dir.path());
        let session = Session::open(dir.path().into(), dir.path().into(), false)
            .expect("the socket answered");
        assert!(
            session.is_client(),
            "an app that answers is the one that does the work"
        );
        drop(session);
        server.join().expect("the server ends with the connection");
    }

    #[test]
    fn a_profile_held_with_no_socket_to_ask_is_the_honest_refusal() {
        let dir = tempfile::tempdir().expect("tempdir");
        let holder = AppCore::new(dir.path().into(), dir.path().into()).expect("first open");
        assert!(matches!(
            Session::open(dir.path().into(), dir.path().into(), false),
            Err(Startup::NoOwner)
        ));
        drop(holder);
    }

    #[test]
    fn a_command_that_needs_the_profile_here_is_refused_by_name() {
        let dir = tempfile::tempdir().expect("tempdir");
        let _server = greeter(dir.path());
        let session =
            Session::open(dir.path().into(), dir.path().into(), false).expect("client mode");
        match session.local("`eidola configure`") {
            Err(Failure::EmbeddedOnly { what }) => assert_eq!(
                what, "`eidola configure`",
                "the refusal names the command, not just the condition"
            ),
            Ok(_) => panic!("client mode has no core to hand out"),
            Err(other) => panic!("unexpected: {other:?}"),
        }
    }

    #[test]
    fn embedded_mode_hands_the_core_straight_over() {
        let dir = tempfile::tempdir().expect("tempdir");
        let session = Session::open(dir.path().into(), dir.path().into(), true).expect("embedded");
        assert!(session.local("`eidola configure`").is_ok());
    }
}
