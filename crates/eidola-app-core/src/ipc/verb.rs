//! Every verb of the control protocol, each one a type: its parameters are the
//! type's fields, and [`Verb`] gives it its name on the wire and the answer its
//! `end` frame carries. Each is a thin wrapper over one [`AppCore`] method, so
//! the surface can only reach what is listed here.
//!
//! [`AppCore`]: crate::AppCore

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use super::*;

/// One operation of the protocol.
pub trait Verb: Serialize + DeserializeOwned + Into<Call> {
    /// The verb as a [`Request`] names it.
    const NAME: &'static str;
    /// The payload of its `end` frame.
    type Answer: Serialize + DeserializeOwned;
}

/// Declares the verbs, and from the one list: each verb's type, [`Call`],
/// [`VERBS`], and how a call is named, written and parsed.
macro_rules! verbs {
    ($(
        $(#[$meta:meta])*
        $Verb:ident { $( $(#[$field_meta:meta])* $field:ident: $ty:ty ),* $(,)? }
            = $name:literal -> $Answer:ty;
    )*) => {
        $(
            #[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
            $(#[$meta])*
            pub struct $Verb { $( $(#[$field_meta])* pub $field: $ty ),* }

            impl Verb for $Verb {
                const NAME: &'static str = $name;
                type Answer = $Answer;
            }

            impl From<$Verb> for Call {
                fn from(verb: $Verb) -> Self {
                    Call::$Verb(verb)
                }
            }
        )*

        /// Any verb with its parameters, parsed.
        #[derive(Clone, Debug, PartialEq)]
        pub enum Call { $( $Verb($Verb) ),* }

        /// Every verb this build serves.
        pub const VERBS: &[&str] = &[$( $name ),*];

        impl Call {
            /// The verb this call names.
            pub fn verb(&self) -> &'static str {
                match self { $( Call::$Verb(_) => $name ),* }
            }

            /// The call's parameters, as the frame carries them.
            pub fn params(&self) -> serde_json::Value {
                match self { $( Call::$Verb(verb) => serde_json::to_value(verb) ),* }
                    .expect("a verb's parameters serialize")
            }

            /// Parse a verb and its parameters.
            ///
            /// Both failures are typed refusals of *one request*: an unknown
            /// verb (which is what a newer caller's additive verb looks like
            /// here) and parameters that do not fit the verb's shape.
            pub fn parse(verb: &str, params: &serde_json::Value) -> Result<Call, ProtocolError> {
                match verb {
                    $( $name => read::<$Verb>(params).map(Call::$Verb), )*
                    other => return Err(ProtocolError::UnknownVerb {
                        verb: other.to_string(),
                    }),
                }
                .map_err(|message| ProtocolError::BadParams {
                    verb: verb.to_string(),
                    message,
                })
            }
        }
    };
}

/// One verb's parameters. `null` is how an omitted `params` arrives, and is
/// read as `{}`, so a verb whose fields all have defaults can be called bare.
///
/// **A verb with no fields to read is not a verb with nothing to check**:
/// `params` that are not an object are refused for every verb, since they are
/// no parameter set under any version. An object with a field a verb does not
/// name is read, unless the verb is strict (`deny_unknown_fields`), so a newer
/// caller adding a field keeps working.
fn read<V: Verb>(params: &serde_json::Value) -> Result<V, String> {
    let found = match params {
        serde_json::Value::Null => {
            return serde_json::from_value(serde_json::json!({})).map_err(|e| e.to_string());
        }
        serde_json::Value::Object(_) => {
            return V::deserialize(params).map_err(|e| e.to_string());
        }
        serde_json::Value::Bool(_) => "a boolean",
        serde_json::Value::Number(_) => "a number",
        serde_json::Value::String(_) => "a string",
        serde_json::Value::Array(_) => "an array",
    };
    Err(format!(
        "expected an object or no parameters, found {found}"
    ))
}

verbs! {
    /// Open the connection: state the protocol and the app version.
    Hello {} = "hello" -> HelloResult;

    /// What a new conversation starts from: `AppCore::config_state`'s default
    /// template, and `AppCore::default_model`.
    #[serde(deny_unknown_fields)]
    ProfileDefaults {} = "profile.defaults" -> ProfileDefaultsResult;

    /// `AppCore::list_spaces`.
    SpacesList {
        #[serde(default)]
        include_archived: bool,
    } = "spaces.list" -> SpacesListResult;

    /// `AppCore::archive_space`.
    SpacesArchive { space_id: String } = "spaces.archive" -> SpacesArchiveResult;

    /// `AppCore::rename_space`.
    SpacesRename { space_id: String, title: String } = "spaces.rename" -> Done;

    /// `AppCore::account_show`. Every account and wallet verb names the
    /// Eidola backend it is about (`backend`); `None` is the default one,
    /// `eidola`. Strict, all of them: a field this build does not read may
    /// select something it would ignore, so it is refused.
    #[serde(deny_unknown_fields)]
    AccountShow {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        backend: Option<String>,
    } = "account.show" -> crate::AccountShowResult;

    /// `AppCore::account_prices`.
    #[serde(deny_unknown_fields)]
    AccountPrices {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        backend: Option<String>,
    } = "account.prices" -> AccountPricesResult;

    /// `AppCore::account_balances`.
    #[serde(deny_unknown_fields)]
    AccountBalances {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        backend: Option<String>,
    } = "account.balances" -> crate::BalancesResult;

    /// `AppCore::account_checkout` — the payment link. Opening it is the
    /// caller's business; a browser belongs to whoever the human is looking at.
    #[serde(deny_unknown_fields)]
    AccountCheckout {
        price_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        backend: Option<String>,
    } = "account.checkout" -> AccountCheckoutResult;

    /// `AppCore::account_fingerprint` — the name of the credential pair the
    /// backend holds now ([`crate::config::fingerprint_of`]), never the pair:
    /// what a caller compares a checkout's `minted_for` against.
    #[serde(deny_unknown_fields)]
    AccountFingerprint {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        backend: Option<String>,
    } = "account.fingerprint" -> AccountFingerprintResult;

    /// `AppCore::current_terms` — the documents an account is asked to
    /// accept, for the caller to show before it submits them.
    #[serde(deny_unknown_fields)]
    AccountTerms {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        backend: Option<String>,
    } = "account.terms" -> AccountTermsResult;

    /// `AppCore::accept_terms`: exactly the documents the caller showed.
    #[serde(deny_unknown_fields)]
    AccountAcceptTerms {
        documents: Vec<crate::TermsDocument>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        backend: Option<String>,
    } = "account.accept_terms" -> TermsStanding;

    /// `AppCore::enter_account_setup` — before the terms are read for an
    /// account to be created or linked, since a disabled backend is sent
    /// nothing.
    #[serde(deny_unknown_fields)]
    AccountEnterSetup {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        backend: Option<String>,
    } = "account.enter_setup" -> AccountEnterSetupResult;

    /// `AppCore::leave_account_setup`.
    #[serde(deny_unknown_fields)]
    AccountLeaveSetup {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        backend: Option<String>,
    } = "account.leave_setup" -> Done;

    /// `AppCore::account_create`, accepting exactly the documents the caller
    /// showed.
    #[serde(deny_unknown_fields)]
    AccountCreate {
        documents: Vec<crate::TermsDocument>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        backend: Option<String>,
    } = "account.create" -> AccountCreateOutcome;

    /// `AppCore::set_account_credentials`.
    #[serde(deny_unknown_fields)]
    AccountLink {
        id: String,
        secret: Secret,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        backend: Option<String>,
    } = "account.link" -> Done;

    /// `AppCore::reset_account`.
    #[serde(deny_unknown_fields)]
    AccountReset {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        backend: Option<String>,
    } = "account.reset" -> Done;

    /// `AppCore::account_state`'s credential pair — the one answer that holds
    /// a linked account's secret.
    #[serde(deny_unknown_fields)]
    AccountCredentials {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        backend: Option<String>,
    } = "account.credentials" -> AccountCredentialsResult;

    /// `AppCore::export_account`. The answering process writes the file, so a
    /// path is absolute; `None` puts it beside the config.
    #[serde(deny_unknown_fields)]
    AccountExport {
        #[serde(default)]
        path: Option<std::path::PathBuf>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        backend: Option<String>,
    } = "account.export" -> AccountExportResult;

    /// `AppCore::account_allocate`.
    #[serde(deny_unknown_fields)]
    AccountAllocate {
        credits: i64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        backend: Option<String>,
    } = "account.allocate" -> crate::AllocateResult;

    /// `AppCore::wallet_spending_credentials`.
    #[serde(deny_unknown_fields)]
    WalletSpending {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        backend: Option<String>,
    } = "wallet.spending" -> WalletSpendingResult;

    /// `AppCore::wallet_lifecycle` — every credential with its lifecycle
    /// state, from **one** read of the `credential_lifecycle` view.
    ///
    /// Reading the states separately cannot be made coherent: settlement
    /// removes a `spending` credential and creates its `active` successor
    /// atomically, so two reads either side of it can show a credential in
    /// flight *and* the successor it turned into — a pair that never existed.
    /// One view, one read, one answer.
    #[serde(deny_unknown_fields)]
    WalletLifecycle {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        backend: Option<String>,
    } = "wallet.lifecycle" -> WalletLifecycleResult;

    /// `AppCore::wallet_expiry` — the wallet's value by issuer key and
    /// deadline, from local rows.
    #[serde(deny_unknown_fields)]
    WalletExpiry {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        backend: Option<String>,
    } = "wallet.expiry" -> WalletExpiryResult;

    /// `AppCore::recover_spending_credentials`.
    #[serde(deny_unknown_fields)]
    WalletRecover {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        backend: Option<String>,
    } = "wallet.recover" -> WalletRecoverResult;

    /// `AppCore::wallet_funding_timings`.
    #[serde(deny_unknown_fields)]
    WalletTimings {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        backend: Option<String>,
    } = "wallet.timings" -> WalletTimingsResult;

    /// `AppCore::proxy_settings`, with what the listener is doing. The
    /// `proxy.*` verbs administer the profile's inference proxy over this
    /// socket only: never route them from the proxy's bearer-authenticated
    /// HTTP listener. Strict, like the account verbs.
    #[serde(deny_unknown_fields)]
    ProxyStatus {} = "proxy.status" -> crate::proxy::Status;

    /// Change the proxy's settings and rebind its listener to them.
    #[serde(deny_unknown_fields)]
    ProxyConfigure { update: crate::proxy::ProxySettingsUpdate } = "proxy.configure" -> crate::proxy::Status;

    /// `AppCore::set_proxy_backend_exposed`.
    #[serde(deny_unknown_fields)]
    ProxyExposeBackend { id: String, exposed: bool } = "proxy.expose_backend" -> crate::proxy::Status;

    /// `AppCore::proxy_keys`.
    #[serde(deny_unknown_fields)]
    ProxyKeys {} = "proxy.keys" -> Vec<crate::proxy::ProxyKeyInfo>;

    /// `AppCore::create_proxy_key` — the one answer that holds the key.
    #[serde(deny_unknown_fields)]
    ProxyCreateKey { label: String } = "proxy.create_key" -> crate::proxy::MintedProxyKey;

    /// `AppCore::revoke_proxy_key`.
    #[serde(deny_unknown_fields)]
    ProxyRevokeKey { id: String } = "proxy.revoke_key" -> bool;

    /// `AppCore::set_proxy_key_strict_fields`.
    #[serde(deny_unknown_fields)]
    ProxySetKeyFields { id: String, strict: bool } = "proxy.set_key_fields" -> bool;

    /// `AppCore::set_proxy_key_auto_prompt_cache`.
    #[serde(deny_unknown_fields)]
    ProxySetKeyCache { id: String, auto: bool } = "proxy.set_key_cache" -> bool;

    /// `AppCore::list_backends`.
    BackendList {} = "backend.list" -> BackendListResult;

    /// `AppCore::set_backend_enabled`.
    BackendSetEnabled { id: String, enabled: bool } = "backend.set_enabled" -> Done;

    /// `AppCore::set_backend_transport` — what a backend's requests are
    /// carried over: the profile's transport, or one of its own. A privacy
    /// setting, not part of the trust bundle: it changes the path a request
    /// takes, never what the client believes about the enclave.
    BackendSetTransport { id: String, transport: crate::backends::TransportSetting } = "backend.set_transport" -> Done;

    /// `AppCore::eidola_trust` — a gateway's URL and trust bundle.
    #[serde(deny_unknown_fields)]
    BackendTrust { id: String } = "backend.trust" -> crate::EidolaTrust;

    /// `AppCore::engine_trust` — a direct engine's. Whether its token is set,
    /// never the token.
    #[serde(deny_unknown_fields)]
    BackendEngineTrust { id: String } = "backend.engine_trust" -> crate::EngineTrust;

    /// `AppCore::configure_trust`.
    #[serde(deny_unknown_fields)]
    BackendConfigureTrust { id: String, update: crate::TrustUpdate } = "backend.configure_trust" -> crate::TrustUpdated;

    /// `AppCore::add_backend`.
    #[serde(deny_unknown_fields)]
    BackendAdd {
        id: String,
        kind: crate::BackendKind,
        #[serde(default)]
        display_name: String,
        #[serde(default)]
        base_url: Option<String>,
        #[serde(default)]
        api_key: Option<Secret>,
        #[serde(default)]
        model_overrides: Option<Vec<String>>,
    } = "backend.add" -> crate::backends::BackendInfo;

    /// `AppCore::add_engine_backend`.
    #[serde(deny_unknown_fields)]
    BackendAddEngine {
        id: String,
        #[serde(default)]
        display_name: String,
        base_url: String,
    } = "backend.add_engine" -> crate::backends::BackendInfo;

    /// `AppCore::remove_backend`, or with `keep_account`
    /// `AppCore::remove_backend_keeping_holdings`.
    #[serde(deny_unknown_fields)]
    BackendRemove { id: String, keep_account: bool } = "backend.remove" -> BackendRemoveResult;

    /// `AppCore::restore_backend`.
    #[serde(deny_unknown_fields)]
    BackendRestore { id: String } = "backend.restore" -> crate::backends::BackendInfo;

    /// `AppCore::set_engine_token`, or (`None`) `AppCore::clear_engine_token`.
    #[serde(deny_unknown_fields)]
    BackendSetToken { id: String, token: Option<Secret> } = "backend.set_token" -> Done;

    /// `AppCore::transport_default` — the profile's transport.
    TransportDefault {} = "transport.default" -> TransportDefaultResult;

    /// `AppCore::set_transport_default` — set the profile's transport, which
    /// every backend set to follow it, and the updater, are reached over.
    TransportSetDefault { transport: crate::backends::BackendTransport } = "transport.set_default" -> Done;

    /// `AppCore::backend_models`.
    BackendModels { id: String } = "backend.models" -> BackendModelsResult;

    /// `AppCore::local_models_state`, beside `AppCore::running_engines`.
    ///
    /// The two travel together because they answer one question between them
    /// and disagree apart: the state is the added models' rows, while the
    /// registry is what is actually running. Reading them over two round trips
    /// would let an engine start or die between the halves, and the caller's
    /// whole job with this pair is to reconcile them.
    ModelList {} = "model.list" -> ModelListResult;

    /// `AppCore::download_local_model`. Returns as soon as the transfer is
    /// under way; the transfer belongs to the answering process, so it
    /// outlives the connection.
    ModelDownload { url: String } = "model.download" -> ModelDownloadResult;

    /// `AppCore::delete_local_model`.
    ModelDelete { id: String } = "model.delete" -> Done;

    /// `AppCore::load_local_model`.
    ModelLoad { id: String } = "model.load" -> Done;

    /// `AppCore::unload_local_model`.
    ModelUnload { id: String } = "model.unload" -> Done;

    /// `AppCore::set_local_model_pinned`.
    ModelSetPinned { id: String, pinned: bool } = "model.set_pinned" -> Done;

    /// `AppCore::detect_local_models` — every GGUF model the answering
    /// process can see on this machine, with the added model each already is.
    ModelScan {} = "model.scan" -> ModelScanResult;

    /// `AppCore::add_local_model`: what detection found, or a single file.
    /// Answers once the file is hashed and its row written; the hash belongs
    /// to the answering process and finishes even if the connection does not.
    ModelAdd { spec: crate::local_models::LocalModelSpec } = "model.add" -> ModelAddResult;

    /// `AppCore::forget_local_model`.
    ModelForget { id: String } = "model.forget" -> Done;

    /// `AppCore::accept_local_model_change`.
    ModelAccept { id: String } = "model.accept" -> Done;

    /// `AppCore::verify_local_model`.
    ModelVerify { id: String } = "model.verify" -> Done;

    /// `AppCore::add_local_model_folder`.
    ModelAddFolder { path: String } = "model.add_folder" -> Done;

    /// `AppCore::remove_local_model_folder`.
    ModelRemoveFolder { path: String } = "model.remove_folder" -> Done;

    /// `AppCore::update_check`.
    UpdateCheck {} = "update.check" -> crate::updates::UpdateCheckSnapshot;

    /// `AppCore::update_install` — in the app's process, so the app is what
    /// restarts into the new version.
    UpdateInstall {} = "update.install" -> crate::updates::InstallStatus;

    /// `AppCore::update_request_restart` — sent after `update.install`'s
    /// result has arrived, so the app's quit cannot cut that response off.
    UpdateRestart {} = "update.restart" -> Done;

    /// `AppCore::chat_stream` — a turn, streamed as `chunk` frames
    /// ([`crate::ChatStreamEvent`]) ahead of its answer.
    ChatStream {
        prompt: String,
        /// `None` asks the answering process for the default template's agent
        /// model — the resolution needs the database, so it belongs there.
        #[serde(default)]
        model: Option<String>,
        #[serde(default)]
        space_id: Option<String>,
    } = "chat.stream" -> crate::ChatResult;

    /// `AppCore::continue_stream` — continue an answer that stopped at its
    /// length limit, streamed like `chat.stream`: the text being continued
    /// first, then what the model adds.
    ChatContinue { action_id: String } = "chat.continue" -> crate::ChatResult;

    /// `AppCore::tor_status` — what the answering process's Tor client is
    /// doing; the client belongs to the process that holds the profile.
    TorStatus {} = "tor.status" -> TorStatusResult;

    /// `AppCore::socks_pool` — the SOCKS pool: every proxy (its username,
    /// never its password) and the provider whose list fills it.
    SocksPool {} = "socks.pool" -> crate::socks::SocksPoolInfo;

    /// `AppCore::add_socks_proxy` — add a proxy, or replace the credentials
    /// of the one at its address. Like the transports, a path setting, not
    /// part of the trust bundle.
    SocksAdd {
        endpoint: crate::socks::SocksEndpoint,
        #[serde(default)]
        credentials: Option<crate::socks::SocksCredentials>,
    } = "socks.add" -> Done;

    /// `AppCore::remove_socks_proxy`.
    SocksRemove { endpoint: crate::socks::SocksEndpoint } = "socks.remove" -> Done;

    /// `AppCore::set_socks_preset` — fill the pool from a provider's list,
    /// fetched by the answering process, or (`None`) stop.
    SocksSetPreset {
        #[serde(default)]
        preset: Option<crate::socks::SocksPreset>,
    } = "socks.set_preset" -> Done;

    /// `AppCore::refresh_socks_preset` — fetch the provider's list again.
    SocksRefresh {} = "socks.refresh" -> Done;
}
