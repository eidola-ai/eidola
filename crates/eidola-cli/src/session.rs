//! Profile operations use IPC. Only offline administration opens the database.
use std::path::PathBuf;

use eidola_app_core::error::AppError;
use eidola_app_core::ipc::Verb;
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

impl Profile {
    /// Do `work` in this process, holding the profile; refused while another
    /// Eidola holds it.
    pub fn held(
        &self,
        work: impl AsyncFnOnce(&AppCore) -> Result<(), Failure>,
    ) -> Result<(), Stopped> {
        let core = AppCore::new_for_command(self.config_dir.clone(), self.data_dir.clone())
            .map_err(Startup::Core)?;
        core.runtime().block_on(work(&core)).map_err(Stopped::from)
    }

    /// Ask the Eidola that holds the profile to do `work`; refused when none
    /// is running, never done here instead.
    pub fn asked(
        &self,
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
        runtime.block_on(async {
            let session = Session::open(self).await?;
            work(&session).await.map_err(Stopped::from)
        })
    }
}

/// A connection to the Eidola that holds the profile.
pub struct Session {
    /// One request at a time — a command is one operation, and the lock is
    /// what makes that a fact rather than a convention.
    client: tokio::sync::Mutex<Client>,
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
    async fn open(profile: &Profile) -> Result<Self, Startup> {
        let client = Client::connect(&profile.config_dir, &profile.data_dir)
            .await
            .map_err(|e| match e {
                Dial::NoListener => Startup::NoOwner,
                Dial::NotAccepting => Startup::NotAccepting { pid: None },
                Dial::OtherProfile { ours, theirs } => Startup::OtherProfile { ours, theirs },
                Dial::Failed(e) => Startup::Dial(e),
            })?;
        Ok(Self {
            client: tokio::sync::Mutex::new(client),
        })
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
            .asked(async |session| {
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
        match profile.asked(async |_| panic!("an app serving another config root took the command"))
        {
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

    /// A profile held by a process that serves no socket is refused by either
    /// door, each saying what it found: nobody to ask, and the profile taken.
    #[test]
    fn a_held_profile_with_no_socket_is_refused_by_both_doors() {
        let dir = tempfile::tempdir().expect("tempdir");
        let holder = AppCore::new(dir.path().into(), dir.path().into()).expect("first open");
        assert!(matches!(
            profile(dir.path()).asked(async |_| panic!("nobody was there to ask")),
            Err(Stopped::Startup(Startup::NoOwner))
        ));
        assert!(matches!(
            profile(dir.path()).held(async |_| panic!("the profile was held twice")),
            Err(Stopped::Startup(Startup::Core(
                AppError::DatabaseInUse { .. }
            )))
        ));
        drop(holder);
        profile(dir.path())
            .held(async |_| Ok(()))
            .expect("a free profile is held");
    }
}
