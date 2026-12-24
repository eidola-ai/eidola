//! Profile operations use IPC. Only offline administration opens the database.
use std::path::PathBuf;

use eidola_app_core::backends::BackendInfo;
use eidola_app_core::error::AppError;
use eidola_app_core::ipc::{
    AccountCheckoutResult, AccountPricesResult, BackendModelsResult, Call, Done, ModelAddResult,
    ModelDownloadResult, ModelListResult, ModelScanResult, SpacesArchiveResult, SpacesListResult,
    WalletExpiryResult, WalletLifecycleResult, WalletRecoverResult, WalletSpendingResult,
    WalletTimingsResult,
};
use eidola_app_core::updates::UpdateCheckSnapshot;
use eidola_app_core::{
    AccountShowResult, AppCore, BalancesResult, ChatResult, ChatStreamEvent,
    CredentialLifecycleInfo, InFlightCredentialInfo, ModelInfo, PriceInfo, SpaceInfo,
};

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

    /// The credentials Eidola backend `backend` (`None`: the default one)
    /// holds **right now**, named by [`eidola_app_core::config::fingerprint_of`]
    /// — never the credentials themselves.
    ///
    /// Read from the owner on each call, not cached at handshake.
    ///
    /// The **pair**, not the account id: a profile can be reset and
    /// reconfigured with the same id and a different secret, and an id-only
    /// answer would call those two the same thing.
    ///
    /// `None` is a real answer (no account linked): either way the
    /// credentials on record are not the ones a caller captured, which is the
    /// conservative direction for the one thing this is used for.
    pub async fn account_fingerprint(
        &self,
        backend: Option<&str>,
    ) -> Result<Option<String>, Failure> {
        let client = self.client()?;
        let r: eidola_app_core::ipc::AccountFingerprintResult = client
            .lock()
            .await
            .call(&Call::AccountFingerprint {
                backend: backend.map(str::to_string),
            })
            .await?;
        Ok(r.fingerprint)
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

    // -- verbs ------------------------------------------------------------

    pub async fn proxy<T: serde::de::DeserializeOwned>(
        &self,
        action: eidola_app_core::proxy::Control,
    ) -> Result<T, Failure> {
        self.client()?.lock().await.call(&Call::Proxy(action)).await
    }

    pub async fn list_spaces(&self, include_archived: bool) -> Result<Vec<SpaceInfo>, Failure> {
        let client = self.client()?;
        let r: SpacesListResult = client
            .lock()
            .await
            .call(&Call::SpacesList { include_archived })
            .await?;
        Ok(r.spaces)
    }

    pub async fn archive_space(&self, space_id: String) -> Result<bool, Failure> {
        let client = self.client()?;
        let r: SpacesArchiveResult = client
            .lock()
            .await
            .call(&Call::SpacesArchive { space_id })
            .await?;
        Ok(r.archived)
    }

    pub async fn rename_space(&self, space_id: String, title: String) -> Result<(), Failure> {
        let client = self.client()?;
        let _: Done = client
            .lock()
            .await
            .call(&Call::SpacesRename { space_id, title })
            .await?;
        Ok(())
    }

    pub async fn account_show(&self, backend: Option<&str>) -> Result<AccountShowResult, Failure> {
        let client = self.client()?;
        client
            .lock()
            .await
            .call(&Call::AccountShow {
                backend: backend.map(str::to_string),
            })
            .await
    }

    pub async fn account_prices(&self, backend: Option<&str>) -> Result<Vec<PriceInfo>, Failure> {
        let client = self.client()?;
        let r: AccountPricesResult = client
            .lock()
            .await
            .call(&Call::AccountPrices {
                backend: backend.map(str::to_string),
            })
            .await?;
        Ok(r.prices)
    }

    pub async fn account_balances(&self, backend: Option<&str>) -> Result<BalancesResult, Failure> {
        let client = self.client()?;
        client
            .lock()
            .await
            .call(&Call::AccountBalances {
                backend: backend.map(str::to_string),
            })
            .await
    }

    /// Mint a checkout link, **with the identity the mint ran under**.
    ///
    /// The identity comes from whichever process signed the request, because
    /// that is the only one that knows which credentials it used. A caller's
    /// own before-and-after look cannot settle it alone: an account replaced
    /// and replaced back inside the round trip leaves those two looks
    /// agreeing about a link minted for something else in between.
    pub async fn account_checkout(
        &self,
        backend: Option<&str>,
        price_id: String,
    ) -> Result<AccountCheckoutResult, Failure> {
        let client = self.client()?;
        client
            .lock()
            .await
            .call(&Call::AccountCheckout {
                price_id,
                backend: backend.map(str::to_string),
            })
            .await
    }

    /// Every credential with its lifecycle state, from one read.
    ///
    /// The listing's two sections are split out of this rather than fetched
    /// one each: settlement removes a `spending` credential and creates its
    /// `active` successor atomically, so two reads either side of it can show
    /// a credential in flight *beside* the successor it already became. That
    /// pair never existed, and one snapshot cannot claim it. **Embedded mode
    /// reads it the same way** — it had the same two-read shape and was
    /// coherent only because nothing else holds the profile to write during a
    /// one-shot command, which is a fact about deployment rather than a
    /// property of the code.
    pub async fn wallet_lifecycle(
        &self,
        backend: Option<&str>,
    ) -> Result<Vec<CredentialLifecycleInfo>, Failure> {
        let client = self.client()?;
        let r: WalletLifecycleResult = client
            .lock()
            .await
            .call(&Call::WalletLifecycle {
                backend: backend.map(str::to_string),
            })
            .await?;
        Ok(r.credentials)
    }

    /// The wallet's value by issuer key and deadline.
    pub async fn wallet_expiry(
        &self,
        backend: Option<&str>,
    ) -> Result<eidola_app_core::wallet_expiry::WalletExpiry, Failure> {
        let client = self.client()?;
        let r: WalletExpiryResult = client
            .lock()
            .await
            .call(&Call::WalletExpiry {
                backend: backend.map(str::to_string),
            })
            .await?;
        Ok(r.expiry)
    }

    pub async fn wallet_spending_credentials(
        &self,
        backend: Option<&str>,
    ) -> Result<Vec<InFlightCredentialInfo>, Failure> {
        let client = self.client()?;
        let r: WalletSpendingResult = client
            .lock()
            .await
            .call(&Call::WalletSpending {
                backend: backend.map(str::to_string),
            })
            .await?;
        Ok(r.credentials)
    }

    pub async fn wallet_funding_timings(
        &self,
        backend: Option<&str>,
    ) -> Result<eidola_app_core::FundingTimings, Failure> {
        let client = self.client()?;
        let r: WalletTimingsResult = client
            .lock()
            .await
            .call(&Call::WalletTimings {
                backend: backend.map(str::to_string),
            })
            .await?;
        Ok(r.timings)
    }

    pub async fn recover_spending_credentials(
        &self,
        backend: Option<&str>,
    ) -> Result<Vec<String>, Failure> {
        let client = self.client()?;
        let r: WalletRecoverResult = client
            .lock()
            .await
            .call(&Call::WalletRecover {
                backend: backend.map(str::to_string),
            })
            .await?;
        Ok(r.recovered)
    }

    pub async fn list_backends(&self) -> Result<Vec<BackendInfo>, Failure> {
        let client = self.client()?;
        let r: eidola_app_core::ipc::BackendListResult =
            client.lock().await.call(&Call::BackendList).await?;
        Ok(r.backends)
    }

    pub async fn set_backend_enabled(&self, id: String, enabled: bool) -> Result<(), Failure> {
        let client = self.client()?;
        let _: Done = client
            .lock()
            .await
            .call(&Call::BackendSetEnabled { id, enabled })
            .await?;
        Ok(())
    }

    /// What a backend's requests are carried over: the profile's transport,
    /// or one of its own. In client mode the app sets it, since the Tor
    /// client belongs to the process that holds the profile.
    pub async fn set_backend_transport(
        &self,
        id: String,
        transport: eidola_app_core::TransportSetting,
    ) -> Result<(), Failure> {
        let client = self.client()?;
        let _: Done = client
            .lock()
            .await
            .call(&Call::BackendSetTransport { id, transport })
            .await?;
        Ok(())
    }

    /// The profile's transport.
    pub async fn transport_default(&self) -> Result<eidola_app_core::BackendTransport, Failure> {
        let client = self.client()?;
        let r: eidola_app_core::ipc::TransportDefaultParams =
            client.lock().await.call(&Call::TransportDefault).await?;
        Ok(r.transport)
    }

    /// Set the profile's transport, which the app applies in client mode.
    pub async fn set_transport_default(
        &self,
        transport: eidola_app_core::BackendTransport,
    ) -> Result<(), Failure> {
        match &self.mode {
            Mode::OfflineAdmin(core) => Ok(core.set_transport_default(transport).await?),
            Mode::Client { client, .. } => {
                let _: Done = client
                    .lock()
                    .await
                    .call(&Call::TransportSetDefault { transport })
                    .await?;
                Ok(())
            }
        }
    }

    /// What the Tor client of the process holding the profile is doing.
    pub async fn tor_status(&self) -> Result<eidola_app_core::TorState, Failure> {
        let client = self.client()?;
        let r: eidola_app_core::ipc::TorStatusResult =
            client.lock().await.call(&Call::TorStatus).await?;
        Ok(r.state)
    }

    /// The SOCKS pool.
    pub async fn socks_pool(&self) -> Result<eidola_app_core::SocksPoolInfo, Failure> {
        let client = self.client()?;
        client.lock().await.call(&Call::SocksPool).await
    }

    /// Add a proxy to the SOCKS pool, which the app applies in client mode.
    pub async fn add_socks_proxy(
        &self,
        endpoint: eidola_app_core::SocksEndpoint,
        credentials: Option<eidola_app_core::SocksCredentials>,
    ) -> Result<(), Failure> {
        let client = self.client()?;
        let _: Done = client
            .lock()
            .await
            .call(&Call::SocksAdd {
                endpoint,
                credentials,
            })
            .await?;
        Ok(())
    }

    /// Remove a proxy from the SOCKS pool.
    pub async fn remove_socks_proxy(
        &self,
        endpoint: eidola_app_core::SocksEndpoint,
    ) -> Result<(), Failure> {
        let client = self.client()?;
        let _: Done = client
            .lock()
            .await
            .call(&Call::SocksRemove { endpoint })
            .await?;
        Ok(())
    }

    /// Fill the SOCKS pool from a provider's list, or stop; in client mode
    /// the app fetches it.
    pub async fn set_socks_preset(
        &self,
        preset: Option<eidola_app_core::SocksPreset>,
    ) -> Result<(), Failure> {
        let client = self.client()?;
        let _: Done = client
            .lock()
            .await
            .call(&Call::SocksSetPreset { preset })
            .await?;
        Ok(())
    }

    /// Fetch the SOCKS pool's provider list again.
    pub async fn refresh_socks_preset(&self) -> Result<(), Failure> {
        let client = self.client()?;
        let _: Done = client.lock().await.call(&Call::SocksRefresh).await?;
        Ok(())
    }

    pub async fn backend_models(&self, id: String) -> Result<Vec<ModelInfo>, Failure> {
        let client = self.client()?;
        let r: BackendModelsResult = client
            .lock()
            .await
            .call(&Call::BackendModels { id })
            .await?;
        Ok(r.models)
    }

    /// The added local models and the engine registry, from one moment.
    ///
    /// They travel together because they only answer the question between
    /// them: the rows are what is added, the registry is what is running, and
    /// reconciling the two is the caller's whole job here.
    pub async fn models(&self) -> Result<ModelListResult, Failure> {
        let client = self.client()?;
        client.lock().await.call(&Call::ModelList).await
    }

    pub async fn download_local_model(&self, url: String) -> Result<String, Failure> {
        let client = self.client()?;
        let r: ModelDownloadResult = client
            .lock()
            .await
            .call(&Call::ModelDownload { url })
            .await?;
        Ok(r.id)
    }

    pub async fn delete_local_model(&self, id: String) -> Result<(), Failure> {
        let client = self.client()?;
        let _: Done = client.lock().await.call(&Call::ModelDelete { id }).await?;
        Ok(())
    }

    pub async fn load_local_model(&self, id: String) -> Result<(), Failure> {
        let client = self.client()?;
        let _: Done = client.lock().await.call(&Call::ModelLoad { id }).await?;
        Ok(())
    }

    pub async fn unload_local_model(&self, id: String) -> Result<(), Failure> {
        let client = self.client()?;
        let _: Done = client.lock().await.call(&Call::ModelUnload { id }).await?;
        Ok(())
    }

    pub async fn set_local_model_pinned(&self, id: String, pinned: bool) -> Result<(), Failure> {
        let client = self.client()?;
        let _: Done = client
            .lock()
            .await
            .call(&Call::ModelSetPinned { id, pinned })
            .await?;
        Ok(())
    }

    /// Every GGUF model the process holding the profile can see on this
    /// machine (`AppCore::detect_local_models`).
    pub async fn detect_local_models(
        &self,
    ) -> Result<Vec<eidola_app_core::DetectedLocalModel>, Failure> {
        let client = self.client()?;
        let r: ModelScanResult = client.lock().await.call(&Call::ModelScan).await?;
        Ok(r.models)
    }

    /// Add a detected model, or a single file; resolves once it is hashed.
    pub async fn add_local_model(
        &self,
        spec: eidola_app_core::LocalModelSpec,
    ) -> Result<String, Failure> {
        let client = self.client()?;
        let r: ModelAddResult = client.lock().await.call(&Call::ModelAdd { spec }).await?;
        Ok(r.id)
    }

    pub async fn forget_local_model(&self, id: String) -> Result<(), Failure> {
        let client = self.client()?;
        let _: Done = client.lock().await.call(&Call::ModelForget { id }).await?;
        Ok(())
    }

    pub async fn accept_local_model_change(&self, id: String) -> Result<(), Failure> {
        let client = self.client()?;
        let _: Done = client.lock().await.call(&Call::ModelAccept { id }).await?;
        Ok(())
    }

    pub async fn verify_local_model(&self, id: String) -> Result<(), Failure> {
        let client = self.client()?;
        let _: Done = client.lock().await.call(&Call::ModelVerify { id }).await?;
        Ok(())
    }

    pub async fn add_local_model_folder(&self, path: String) -> Result<(), Failure> {
        let client = self.client()?;
        let _: Done = client
            .lock()
            .await
            .call(&Call::ModelAddFolder { path })
            .await?;
        Ok(())
    }

    pub async fn remove_local_model_folder(&self, path: String) -> Result<(), Failure> {
        let client = self.client()?;
        let _: Done = client
            .lock()
            .await
            .call(&Call::ModelRemoveFolder { path })
            .await?;
        Ok(())
    }

    pub async fn update_check(&self) -> Result<UpdateCheckSnapshot, Failure> {
        let client = self.client()?;
        client.lock().await.call(&Call::UpdateCheck).await
    }

    /// Ask the running app to restart into the update it installed. Only
    /// meaningful in client mode; the app quits as it answers, so a dropped
    /// connection here is the expected outcome, not a failure.
    pub async fn update_restart(&self) {
        if let Mode::Client { client, .. } = &self.mode {
            let _ = client
                .lock()
                .await
                .call::<serde_json::Value>(&Call::UpdateRestart)
                .await;
        }
    }

    /// Install the offered update: in the app's process when the app is
    /// running, so the app is what restarts into it.
    pub async fn update_install(&self) -> Result<eidola_app_core::updates::InstallStatus, Failure> {
        match &self.mode {
            Mode::OfflineAdmin(core) => Ok(core.update_install().await),
            Mode::Client { client, .. } => {
                Ok(client.lock().await.call(&Call::UpdateInstall).await?)
            }
        }
    }

    /// Take a turn, streaming its events to `tx`.
    ///
    /// **An unnamed model stays unnamed all the way to the turn.** `None` is
    /// not "we have not looked it up yet" — it is the request that the
    /// process taking the turn resolve the default at the moment it starts
    /// one. Resolving it here and sending the answer would serialize a value
    /// the app can change between the lookup and the turn (the default
    /// template, or that template's agent model), and the app would then be
    /// unable to tell a stale default from a deliberate choice, because on
    /// the wire they are the same field.
    pub async fn chat_stream(
        &self,
        prompt: String,
        model: Option<String>,
        space_id: Option<String>,
        tx: tokio::sync::mpsc::UnboundedSender<ChatStreamEvent>,
    ) -> Result<ChatResult, Failure> {
        let client = self.client()?;
        let call = Call::ChatStream {
            prompt,
            model,
            space_id,
        };
        client.lock().await.chat_stream(&call, &tx).await
    }

    /// Continue an answer that stopped at its length limit
    /// (`AppCore::continue_stream`), streamed like [`Self::chat_stream`] — the
    /// text being continued first, then what the model adds. Nothing is
    /// resolved here: the answer names its own participant and model.
    pub async fn continue_stream(
        &self,
        action_id: String,
        tx: tokio::sync::mpsc::UnboundedSender<ChatStreamEvent>,
    ) -> Result<ChatResult, Failure> {
        let client = self.client()?;
        let call = Call::ChatContinue { action_id };
        client.lock().await.chat_stream(&call, &tx).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
        use eidola_app_core::ipc::{WalletCredentialsResult, WalletLifecycleResult};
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
                        // The stale halves a second read could still return.
                        "wallet.spending" => Response::end(
                            request.id,
                            &eidola_app_core::ipc::WalletSpendingResult {
                                credentials: vec![InFlightCredentialInfo {
                                    nonce: "predecessor".into(),
                                    credits: 100,
                                    generation: 1,
                                    spend_amount: 40,
                                }],
                            },
                        ),
                        "wallet.credentials" => Response::end(
                            request.id,
                            &WalletCredentialsResult {
                                credentials: vec![eidola_app_core::CredentialInfo {
                                    nonce: "successor".into(),
                                    credits: 60,
                                    generation: 2,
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
                .block_on(session.account_fingerprint(backend))
                .expect("the app answers")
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
