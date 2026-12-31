//! Who does a command's work: the Eidola that is running, asked over its
//! control socket, or with none running this process ([`Profile::asked`]).
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use eidola_app_core::db::{LockHolder, lock_holder};
use eidola_app_core::error::AppError;
use eidola_app_core::ipc::{self, Verb};
use eidola_app_core::{AppCore, ChatStreamEvent};

use crate::client::{Client, Dial, Failure};

/// The profile a command is for, not yet opened.
pub struct Profile {
    pub config_dir: PathBuf,
    pub data_dir: PathBuf,
}

/// Why a command did not finish.
#[derive(Debug)]
pub enum Stopped {
    /// Nobody could be found to do the work, and nothing was attempted.
    Startup(Startup),
    /// The work failed.
    Command(Failure),
}

impl From<Startup> for Stopped {
    fn from(e: Startup) -> Self {
        Stopped::Startup(e)
    }
}

impl From<Failure> for Stopped {
    fn from(e: Failure) -> Self {
        Stopped::Command(e)
    }
}

/// Who may answer a command.
#[derive(Clone, Copy, Debug)]
pub enum By {
    /// Whoever holds the profile: the running Eidola, or with none running
    /// this process, for as long as the command takes.
    Anyone,
    /// Only a running Eidola, for the reason given: what the command asks for
    /// has to outlive it, or must not be done by a process this short-lived.
    Resident(&'static str),
}

/// How long a command waits for an app that holds the profile to serve its
/// socket: the time between an app taking the lock and binding it.
const STARTUP_GRACE: Duration = Duration::from_secs(2);

/// How long a command waits for another `eidola` command to let the profile
/// go. With no app running, commands take turns.
const COMMAND_WAIT: Duration = Duration::from_secs(60);

/// The gap between two looks at a profile somebody else holds.
const LOOK_AGAIN: Duration = Duration::from_millis(50);

/// The pipe between this process's two halves when it answers itself.
const PIPE_BYTES: usize = 64 * 1024;

/// Who turned out to hold the profile.
enum Holder {
    Running(Client),
    Us(Arc<AppCore>),
}

impl Profile {
    /// Do `work` against the Eidola that holds the profile. A command is
    /// written once, as calls on the [`Session`]: with nothing running, this
    /// process opens the profile and answers the same calls itself.
    ///
    /// Opening it here starts none of a resident's jobs
    /// ([`AppCore::start_profile_host`]): no sub-space is driven and no
    /// credit is converted that the command did not ask for.
    pub fn asked(
        &self,
        by: By,
        work: impl AsyncFnOnce(&Session) -> Result<(), Failure>,
    ) -> Result<(), Stopped> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|e| {
                Startup::Core(AppError::Internal {
                    message: e.to_string(),
                })
            })?;
        let core = match self.find_holder(&runtime, by)? {
            Holder::Running(client) => {
                let session = Session::new(client, true);
                return runtime.block_on(work(&session)).map_err(Stopped::from);
            }
            Holder::Us(core) => core,
        };
        core.runtime()
            .block_on(core.open_database())
            .map_err(Startup::Core)?;
        let (ours, theirs) = tokio::io::duplex(PIPE_BYTES);
        let (reader, writer) = tokio::io::split(theirs);
        let serving = core.runtime().spawn(ipc::serve_connection(
            Arc::clone(&core),
            env!("CARGO_PKG_VERSION").to_string(),
            reader,
            writer,
        ));
        let done = runtime.block_on(async {
            let (reader, writer) = tokio::io::split(ours);
            let client = Client::greet(reader, writer, &self.config_dir)
                .await
                .map_err(Startup::from)?;
            let session = Session::new(client, false);
            work(&session).await.map_err(Stopped::from)
        });
        // The session's end of the pipe is closed, so the serving half ends
        // and lets its share of the core go: a core is dropped here, off its
        // own runtime.
        let _ = core.runtime().block_on(serving);
        core.shutdown_engines();
        done
    }

    /// Dial the control socket, and with nobody there open the profile. A
    /// profile somebody holds without serving it is looked at again until
    /// they serve it, let it go, or have had long enough.
    fn find_holder(&self, runtime: &tokio::runtime::Runtime, by: By) -> Result<Holder, Startup> {
        let mut since = Instant::now();
        let mut held_by = None;
        loop {
            match runtime.block_on(Client::connect(&self.config_dir, &self.data_dir)) {
                Ok(client) => return Ok(Holder::Running(client)),
                Err(Dial::NoListener) => {}
                Err(e) => return Err(e.into()),
            }
            if let By::Resident(why) = by {
                return Err(Startup::NoResident { why });
            }
            let opened = AppCore::new_for_command(self.config_dir.clone(), self.data_dir.clone());
            let (pid, refusal) = match opened {
                Ok(core) => return Ok(Holder::Us(Arc::new(core))),
                Err(e @ AppError::DatabaseInUse { pid, .. }) => (pid, e),
                Err(e) => return Err(Startup::Core(e)),
            };
            let command = lock_holder(&self.data_dir) == Some(LockHolder::Command);
            if held_by != Some((pid, command)) {
                if command && !matches!(held_by, Some((_, true))) {
                    eprintln!("waiting for another `eidola` command to finish…");
                }
                held_by = Some((pid, command));
                since = Instant::now();
            }
            let patience = if command { COMMAND_WAIT } else { STARTUP_GRACE };
            if since.elapsed() >= patience {
                return Err(match command {
                    true => Startup::Core(refusal),
                    false => Startup::NotAccepting { pid },
                });
            }
            std::thread::sleep(LOOK_AGAIN);
        }
    }
}

/// A connection to the Eidola that holds the profile.
pub struct Session {
    /// One request at a time — a command is one operation, and the lock is
    /// what makes that a fact rather than a convention.
    client: tokio::sync::Mutex<Client>,
    resident: bool,
}

/// Why no session could be opened.
#[derive(Debug)]
pub enum Startup {
    /// Opening the profile in this process failed.
    Core(AppError),
    /// The profile is held by a process that does not answer for it.
    NotAccepting { pid: Option<u32> },
    /// The app answering for this data directory composes its profile from a
    /// different config root, so it speaks for another account, another
    /// default template and another update feed than this command was given.
    OtherProfile { ours: PathBuf, theirs: PathBuf },
    /// The conversation with the running app failed before it began.
    Dial(Failure),
    /// The command needs a running Eidola ([`By::Resident`]) and none is.
    NoResident { why: &'static str },
}

impl From<Dial> for Startup {
    fn from(e: Dial) -> Self {
        match e {
            Dial::NoListener | Dial::NotAccepting => Startup::NotAccepting { pid: None },
            Dial::OtherProfile { ours, theirs } => Startup::OtherProfile { ours, theirs },
            Dial::Failed(e) => Startup::Dial(e),
        }
    }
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
            Startup::NoResident { .. } => write!(
                f,
                "this needs Eidola to be running: start the app, or `eidola serve` in another \
                 terminal"
            ),
        }
    }
}

impl Session {
    fn new(client: Client, resident: bool) -> Self {
        Self {
            client: tokio::sync::Mutex::new(client),
            resident,
        }
    }

    /// Whether a running Eidola is answering, rather than this process: what
    /// it starts outlives the command.
    pub fn is_resident(&self) -> bool {
        self.resident
    }

    /// The version of the app answering.
    pub async fn app_version(&self) -> String {
        self.client.lock().await.app_version().to_string()
    }

    /// How many streamed events this build could not read (see
    /// [`Client::unread_events`]).
    pub async fn unread_events(&self) -> u32 {
        self.client.lock().await.unread_events()
    }

    /// Ask the process holding the profile to run `verb`.
    pub async fn call<V: Verb>(&self, verb: V) -> Result<V::Answer, Failure> {
        self.client.lock().await.call(verb).await
    }

    /// Ask it for a turn, whose events go to `events` as they arrive.
    pub async fn stream<V: Verb>(
        &self,
        verb: V,
        events: tokio::sync::mpsc::UnboundedSender<ChatStreamEvent>,
    ) -> Result<V::Answer, Failure> {
        self.client.lock().await.stream(verb, &events).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fake_app::{FakeApp, greeting};
    use eidola_app_core::CredentialLifecycleInfo;
    use eidola_app_core::ipc::{Response, WalletLifecycleResult, WalletSpendingResult};

    fn profile(dir: &std::path::Path) -> Profile {
        Profile {
            config_dir: dir.into(),
            data_dir: dir.into(),
        }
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

    /// **The listing takes one read.** The app here has settled a spend by the
    /// time it is asked: read in one snapshot its wallet is the successor
    /// alone, and asked for the credentials in flight as well it would still
    /// name the predecessor, a pair that never coexisted.
    #[test]
    fn the_wallet_listing_reads_one_snapshot() {
        let dir = tempfile::tempdir().expect("tempdir");
        let app = FakeApp::start(dir.path(), |request| {
            vec![match request.verb.as_str() {
                "wallet.lifecycle" => Response::end(
                    request.id,
                    &WalletLifecycleResult {
                        credentials: vec![lifecycle_row("successor", 2, "active", None)],
                    },
                ),
                "wallet.spending" => Response::end(
                    request.id,
                    &WalletSpendingResult {
                        credentials: vec![eidola_app_core::InFlightCredentialInfo {
                            nonce: "predecessor".into(),
                            credits: 100,
                            generation: 1,
                            spend_amount: 40,
                        }],
                    },
                ),
                other => panic!("unexpected verb {other}"),
            }]
        });
        profile(dir.path())
            .asked(By::Anyone, async |session| {
                let wallet = crate::wallet_listing(session, None).await?;
                let (spending, active) = crate::wallet_sections(&wallet);
                assert!(spending.is_empty(), "nothing is in flight any more");
                assert_eq!(active.len(), 1);
                assert_eq!(active[0].nonce, "successor");
                Ok(())
            })
            .expect("the listing reads");
        assert_eq!(app.verbs(), ["hello", "wallet.lifecycle"]);
    }

    #[test]
    fn an_app_serving_another_profile_is_refused_before_any_verb() {
        let dir = tempfile::tempdir().expect("tempdir");
        // One data root, two config roots: the socket is found through the
        // data root alone.
        let ours = dir.path().join("ours");
        let theirs = dir.path().join("theirs");
        std::fs::create_dir(&ours).expect("our config root");
        std::fs::create_dir(&theirs).expect("their config root");
        let hello = greeting(&theirs);
        let app = FakeApp::start_ungreeted(dir.path(), move |request| {
            vec![Response::end(request.id, &hello)]
        });
        let profile = Profile {
            config_dir: ours.clone(),
            data_dir: dir.path().into(),
        };
        match profile.asked(By::Anyone, async |_| {
            panic!("an app serving another config root took the command")
        }) {
            Err(Stopped::Startup(Startup::OtherProfile { ours: o, theirs: t })) => {
                assert_eq!(o, ours);
                assert_eq!(t, theirs);
            }
            other => panic!("unexpected: {other:?}"),
        }
        assert_eq!(app.verbs(), ["hello"], "nothing was dispatched at it");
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

    #[test]
    fn the_refusal_says_what_to_do_about_it() {
        let rendered = Startup::NotAccepting { pid: Some(77) }.to_string();
        assert!(rendered.contains("running"), "{rendered}");
        assert!(rendered.contains("not accepting"), "{rendered}");
        assert!(rendered.contains("77"), "the holder is named: {rendered}");
        let anonymous = Startup::NotAccepting { pid: None }.to_string();
        assert!(!anonymous.contains("pid"), "{anonymous}");
    }

    /// An app that holds the profile and never serves it is reported by pid
    /// once it has had time to start; a command that needs a resident says so
    /// at once, and opens nothing.
    #[test]
    fn a_held_profile_with_no_socket_is_refused() {
        let dir = tempfile::tempdir().expect("tempdir");
        let holder = AppCore::new(dir.path().into(), dir.path().into()).expect("first open");
        match profile(dir.path()).asked(By::Anyone, async |_| panic!("nobody was there to ask")) {
            Err(Stopped::Startup(Startup::NotAccepting { pid })) => {
                assert_eq!(pid, Some(std::process::id()))
            }
            other => panic!("unexpected: {other:?}"),
        }
        drop(holder);
        let empty = tempfile::tempdir().expect("tempdir");
        assert!(matches!(
            profile(empty.path()).asked(By::Resident("why"), async |_| panic!("answered here")),
            Err(Stopped::Startup(Startup::NoResident { why: "why" }))
        ));
        assert_eq!(empty.path().read_dir().expect("the folder").count(), 0);
    }

    /// With nothing running, the same calls are answered here, one command
    /// after another: each lets the profile go as it ends.
    #[test]
    fn with_nothing_running_the_command_answers_itself() {
        let dir = tempfile::tempdir().expect("tempdir");
        for _ in 0..2 {
            profile(dir.path())
                .asked(By::Anyone, async |session| {
                    assert!(!session.is_resident());
                    let listed = session.call(ipc::verb::BackendList {}).await?;
                    assert!(listed.backends.iter().any(|b| b.id == "eidola"));
                    Ok(())
                })
                .expect("answered here");
        }
    }

    /// Two commands with nothing running take turns: the second waits for the
    /// first to let the profile go.
    #[test]
    fn a_command_waits_for_another_command() {
        let dir = tempfile::tempdir().expect("tempdir");
        let first =
            AppCore::new_for_command(dir.path().into(), dir.path().into()).expect("first open");
        let second = std::thread::spawn({
            let profile = profile(dir.path());
            move || profile.asked(By::Anyone, async |_| Ok(()))
        });
        std::thread::sleep(Duration::from_millis(300));
        assert!(!second.is_finished(), "the profile was held twice");
        drop(first);
        second.join().expect("no panic").expect("its turn came");
    }
}
