mod client;
mod host;
mod launch;
mod proxy;
mod service;
mod session;
mod terminal;

use std::io::{IsTerminal, Write};

use clap::{Parser, Subcommand};
use eidola_app_core::EIDOLA_BACKEND_ID;
use eidola_app_core::accounts::backend_or_default;
use eidola_app_core::error::AppError;
use eidola_app_core::ipc::{ProtocolError, verb};
use eidola_app_core::{ChatStreamEvent, TermsAcceptance, TermsDocument, UpcomingTerms, config};

use client::Failure;
use session::{Session, Startup};

#[derive(Parser)]
#[command(name = "eidola", about = "Eidola CLI")]
struct Cli {
    /// Use DIR/config and DIR/data for this profile (absolute path, overrides EIDOLA_PROFILE_DIR)
    #[arg(long, global = true, value_name = "DIR")]
    profile_dir: Option<String>,
    #[command(subcommand)]
    command: Option<Command>,
}

/// `eidola configure --transport`: the default transport.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum TransportArg {
    Direct,
    Tor,
    /// The SOCKS5 proxy pool (`eidola transport socks`)
    Socks5h,
}

impl TransportArg {
    fn transport(self) -> eidola_app_core::BackendTransport {
        match self {
            TransportArg::Direct => eidola_app_core::BackendTransport::Direct,
            TransportArg::Tor => eidola_app_core::BackendTransport::Tor,
            TransportArg::Socks5h => eidola_app_core::BackendTransport::Socks5h,
        }
    }
}

/// `eidola backend transport`: a backend's own setting.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum TransportSettingArg {
    /// Follow the default transport (`eidola configure --transport`)
    Default,
    Direct,
    Tor,
    /// The SOCKS5 proxy pool (`eidola transport socks`)
    Socks5h,
}

impl TransportSettingArg {
    fn setting(self) -> eidola_app_core::TransportSetting {
        use eidola_app_core::TransportSetting;
        match self {
            TransportSettingArg::Default => TransportSetting::Default,
            TransportSettingArg::Direct => TransportSetting::DIRECT,
            TransportSettingArg::Tor => TransportSetting::TOR,
            TransportSettingArg::Socks5h => TransportSetting::SOCKS5H,
        }
    }
}

/// `eidola transport socks preset`: the provider whose list fills the pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum SocksPresetArg {
    /// Mullvad's servers' SOCKS5 proxies (reachable inside a Mullvad tunnel)
    Mullvad,
    /// No provider's list: remove the proxies one put in the pool
    None,
}

#[derive(Subcommand)]
enum TransportCommand {
    /// The SOCKS5 proxy pool the `socks5h` transport draws from: each
    /// isolation group goes through one proxy of it, and names are resolved
    /// by the proxy
    Socks {
        #[command(subcommand)]
        command: SocksCommand,
    },
}

#[derive(Subcommand)]
enum SocksCommand {
    /// List the pool's proxies and the provider list that fills it
    List,
    /// Add a proxy (host:port), or replace the credentials of the one at
    /// that address. Without credentials, each isolation group offers fresh
    /// random ones beside no authentication (a Tor daemon's SOCKS port
    /// isolates circuits by them; a VPN's proxy ignores them)
    Add {
        /// host:port, or [v6]:port
        endpoint: String,
        /// Username (RFC 1929), with --password
        #[arg(long, requires = "password")]
        username: Option<String>,
        /// Password (RFC 1929), with --username
        #[arg(long, requires = "username")]
        password: Option<String>,
    },
    /// Remove a proxy (host:port)
    Remove {
        /// host:port, or [v6]:port
        endpoint: String,
    },
    /// Fill the pool from a provider's server list, fetched now and again
    /// at most daily while something uses the pool (`none` stops, removing
    /// the proxies the list put there). IVPN publishes no list of its
    /// proxies: add its servers' (`socks5.<server>.wg.ivpn.net:1080`) by hand
    Preset {
        #[arg(value_enum)]
        provider: SocksPresetArg,
        /// Only these countries' servers (two-letter codes, comma-separated)
        #[arg(long = "country", value_delimiter = ',')]
        countries: Vec<String>,
    },
    /// Fetch the provider's list again now
    Refresh,
}

#[derive(Subcommand)]
enum Command {
    /// Launch an installed coding agent with a session-only inference provider.
    Launch(launch::Launch),
    /// Manage the resident owner's inference proxy.
    Proxy {
        #[command(subcommand)]
        command: proxy::Command,
    },
    /// Own the profile and serve local clients in the foreground (no GUI).
    Serve {
        /// Enable the inference listener, failing startup if it cannot bind.
        #[arg(long)]
        proxy: bool,
    },
    /// Set the server base URL
    Configure(Configure),
    /// Manage account
    Account {
        /// The Eidola backend whose account this is (the default one,
        /// `eidola`, when not named)
        #[arg(long, global = true)]
        backend: Option<String>,
        #[command(subcommand)]
        command: Option<AccountCommand>,
    },
    /// Manage local wallet
    Wallet {
        /// The Eidola backend whose credentials these are (the default one,
        /// `eidola`, when not named)
        #[arg(long, global = true)]
        backend: Option<String>,
        #[command(subcommand)]
        command: WalletCommand,
    },
    /// Send a chat message
    ///
    /// The answer goes to stdout; reasoning, notices and the closing summary
    /// go to stderr. On a terminal, control characters in model text are
    /// shown inert (`^[` for ESC); piped or redirected output is exact.
    Chat {
        /// The prompt to send
        #[arg(required_unless_present = "continue_post")]
        prompt: Option<String>,
        /// Continue an answer that stopped at its length limit, by its post id
        /// (the one the length-limit warning names), from where it stopped —
        /// by the model that wrote it, as a new version of that answer
        #[arg(
            long = "continue",
            value_name = "POST",
            conflicts_with_all = ["prompt", "model", "space"]
        )]
        continue_post: Option<String>,
        /// Model to use (defaults to the default template's agent model —
        /// transitional until wave 2 makes turns participant-aware)
        #[arg(long, short)]
        model: Option<String>,
        /// Continue an existing conversation by space ID
        #[arg(long, short)]
        space: Option<String>,
    },
    /// Manage conversation spaces
    Spaces {
        #[command(subcommand)]
        command: SpacesCommand,
    },
    /// Manage local models: the ones you added, the GGUF files on this
    /// machine you can add, and their llama.cpp engines
    Model {
        #[command(subcommand)]
        command: ModelCommand,
    },
    /// Manage inference backends (where an ask can be routed)
    Backend {
        #[command(subcommand)]
        command: BackendCommand,
    },
    /// Configure the transports requests are carried over
    Transport {
        #[command(subcommand)]
        command: TransportCommand,
    },
    /// Check for and verify newer releases
    Update {
        #[command(subcommand)]
        command: UpdateCommand,
    },
    /// Run Eidola as a long-lived background service (Linux/systemd)
    Service {
        #[command(subcommand)]
        command: ServiceCommand,
    },
}

#[derive(clap::Args)]
struct Configure {
    /// The Eidola backend whose trust bundle and domain separator are set
    /// (the default one, `eidola`, when not named). `--transport` is the
    /// profile's, whichever backend is named.
    #[arg(long)]
    backend: Option<String>,
    #[arg(long)]
    base_url: Option<String>,
    /// Path to PEM-encoded SEV-SNP ARK (Root CA) certificate
    #[arg(long)]
    hardware_root_ca: Option<String>,
    /// Path to PEM-encoded SEV-SNP ASK (Intermediate CA) certificate
    #[arg(long)]
    hardware_intermediate_ca: Option<String>,
    /// Add a trusted server launch identity:
    /// `<measurement>:<host_data>:<guest_policy>` (the SEV-SNP launch
    /// digest, the config hash it is launched with, the guest policy)
    #[arg(long)]
    trust_measurement: Option<String>,
    /// Trust a whole pin, for a direct engine: a JSON
    /// `AllowedMeasurement` (an SEV-SNP or TDX launch identity, its
    /// machine policy, the GPUs it attests), or `@<path>` of a file
    /// holding one. It replaces the compiled engine pins
    #[arg(long)]
    trust_pin: Option<String>,
    /// Remove a trusted server launch identity: `<measurement>:<host_data>`
    #[arg(long)]
    untrust_measurement: Option<String>,
    /// Drop every trusted-measurement override (revert to the pin)
    #[arg(
        long,
        conflicts_with = "trust_measurement",
        conflicts_with = "untrust_measurement"
    )]
    clear_trusted_measurements: bool,
    /// Remove the base-URL override (revert to the trust-root pin)
    #[arg(long, conflicts_with = "base_url")]
    clear_base_url: bool,
    /// Remove the ARK override (revert to the production AMD chain)
    #[arg(long, conflicts_with = "hardware_root_ca")]
    clear_hardware_root_ca: bool,
    /// Remove the ASK override (revert to the production AMD chain)
    #[arg(long, conflicts_with = "hardware_intermediate_ca")]
    clear_hardware_intermediate_ca: bool,
    /// The default transport: what the Eidola backend (unless
    /// `eidola backend transport eidola` gives it its own), every backend
    /// set to `default`, and the updater are carried over: `direct`,
    /// `tor`, or `socks5h` (the pool of `eidola transport socks`), the
    /// last two with no fallback
    #[arg(long, value_enum)]
    transport: Option<TransportArg>,
    /// The domain separator the backend's issuer keys are checked under,
    /// in place of the built-in one
    #[arg(long)]
    domain_separator: Option<String>,
    /// Remove the domain-separator override (revert to the built-in one)
    #[arg(long, conflicts_with = "domain_separator")]
    clear_domain_separator: bool,
}

impl Configure {
    fn touches_trust(&self) -> bool {
        self.base_url.is_some()
            || self.hardware_root_ca.is_some()
            || self.hardware_intermediate_ca.is_some()
            || self.trust_measurement.is_some()
            || self.trust_pin.is_some()
            || self.untrust_measurement.is_some()
            || self.clear_trusted_measurements
            || self.clear_base_url
            || self.clear_hardware_root_ca
            || self.clear_hardware_intermediate_ca
            || self.domain_separator.is_some()
            || self.clear_domain_separator
    }
}

impl Cli {
    /// Offline authority is selected by the operation, never by socket availability.
    fn offline_admin(&self) -> bool {
        match &self.command {
            None => true,
            Some(Command::Configure(c)) => c.touches_trust(),
            Some(Command::Account {
                command:
                    Some(
                        AccountCommand::Create { .. }
                        | AccountCommand::Configure { .. }
                        | AccountCommand::AcceptTerms { .. }
                        | AccountCommand::Reset
                        | AccountCommand::Export { .. }
                        | AccountCommand::Allocate { .. },
                    ),
                ..
            }) => true,
            Some(Command::Backend {
                command:
                    BackendCommand::Add { .. }
                    | BackendCommand::Remove { .. }
                    | BackendCommand::Restore { .. }
                    | BackendCommand::Token { .. },
            }) => true,
            _ => false,
        }
    }
}

/// The systemd user-service sugar. Handled *before* the core is built (see
/// `main`): the whole point of `service stop` is to be usable while the
/// running service holds the local database's exclusive lock.
#[derive(Subcommand)]
enum ServiceCommand {
    /// Write `~/.config/systemd/user/eidola.service`, reload systemd, and
    /// enable the service for login. Starts nothing — `service start` does.
    Install {
        /// The `eidola-gui` binary the unit should launch. Defaults to the
        /// one beside this executable, else the first on `PATH`.
        #[arg(long)]
        exec: Option<String>,
        /// Install this standalone CLI as the foreground owner (no GUI).
        #[arg(long, conflicts_with = "exec")]
        headless: bool,
    },
    /// Start the service now
    Start,
    /// Stop the service (engines are torn down, not orphaned)
    Stop,
}

#[derive(Subcommand)]
enum UpdateCommand {
    /// Check whether a verified newer release exists (the release marked
    /// `latest`, verified against the embedded trust root) and print the
    /// outcome. States mirror the GUI's Updates window: up to date /
    /// update available / unverifiable (security warning, exit code 2) /
    /// claims changed (side-by-side, exit code 3) / check failed.
    Check,
    /// Check for a verified update, then download and install it.
    ///
    /// When the app is running, the app installs it and restarts into it.
    /// Otherwise this process installs it: the macOS app wherever it was
    /// put (asking for an administrator's password when its folder needs
    /// one), the `.deb` through `pkexec apt-get`, or the static Linux CLI in
    /// place. Only a release the check reports as an update is installed: a
    /// changed threat model has to be accepted in the app first.
    Install,
    /// Run the full self-update verification pipeline (CI Sigstore +
    /// human cosign+Rekor + template equality) against `release.json`.
    /// Prints the verified attestation prose, and installs nothing.
    Verify {
        /// Pin the installed version explicitly (default: this binary's
        /// compile-time version). Useful for testing the continuity gate.
        #[arg(long)]
        installed_version: Option<String>,
        /// (dev only) read release bytes from a local directory instead
        /// of GitHub. The directory must contain `release.json` plus each
        /// referenced asset by URL basename (e.g. `artifact-manifest.json`,
        /// `artifact-manifest.json.sigstore`, `attestation-<id>.json`, ...).
        /// The verifier runs the same crypto checks — only the byte source
        /// changes — so this is the tight dev loop for iterating on the
        /// verifier itself.
        #[arg(long, value_name = "PATH")]
        fixtures_dir: Option<String>,
        /// Print one diagnostic line per pipeline stage to stderr.
        #[arg(long, short = 'v')]
        verbose: bool,
    },
}

#[derive(Subcommand)]
enum AccountCommand {
    /// Create a new account on the server
    Create {
        /// Agree to the terms of service and privacy policy printed by this
        /// invocation. Required when the server has an acceptance gate
        /// configured; the documents are printed either way, and only the
        /// versions printed here are submitted.
        #[arg(long)]
        accept_terms: bool,
    },
    /// Review and accept the current terms of service and privacy policy
    AcceptTerms {
        /// Accept without the interactive confirmation prompt
        #[arg(long)]
        yes: bool,
    },
    /// Remove stored account credentials (keep the secret first:
    /// `eidola account export`)
    Reset,
    /// Keep a copy of the account's id and secret: written to an owner-only
    /// recovery file (beside the config unless `--file` names one), or with
    /// `--stdout` printed. Needs the profile in this process: the secret
    /// never crosses the control socket
    Export {
        /// Where to write the recovery file (must not exist)
        #[arg(long, conflicts_with = "stdout")]
        file: Option<String>,
        /// Print the id and secret instead of writing a file
        #[arg(long)]
        stdout: bool,
    },
    /// Set existing account credentials
    Configure {
        #[arg(long)]
        id: String,
        #[arg(long)]
        secret: String,
    },
    /// List available prices
    Prices,
    /// Create a checkout session and open payment link
    Checkout {
        /// Stripe price ID
        price_id: String,
        /// Print URL instead of opening browser
        #[arg(long)]
        no_browser: bool,
    },
    /// Show credit balances
    Balances,
    /// Allocate credits into an anonymous credential
    Allocate {
        /// Number of credits to allocate
        credits: i64,
    },
}

#[derive(Subcommand)]
enum WalletCommand {
    /// Show how much the wallet holds by the deadline it must be spent by,
    /// and how much expired unspent. Read from this profile alone; nothing
    /// is asked of a server
    Status,
    /// Manage credentials
    Credentials {
        #[command(subcommand)]
        command: CredentialsCommand,
    },
    /// How requests have been paid since the app started: time queued for,
    /// inside and waiting outside the spend gate, proving and converting.
    /// Kept in the app's memory only
    Timings,
}

#[derive(Subcommand)]
enum CredentialsCommand {
    /// List active credentials
    List,
    /// Recover stuck (in-flight) credentials
    Recover,
}

#[derive(Subcommand)]
enum ModelCommand {
    /// List the added local models: each one's state (available / loading /
    /// loaded), whether its file is still the one accepted, and the folders
    /// `scan` looks in
    List,
    /// Find GGUF models on this machine — in Ollama, LM Studio, the Hugging
    /// Face cache, llama.cpp's cache, Eidola's models directory and your
    /// folders — and say which are added
    Scan,
    /// Add a model so it can be chosen: a name `scan` prints (an Ollama
    /// `name:tag`, a Hugging Face `<repo>@<ref>:<file>`, a path within its
    /// folder) or a path to a `.gguf` file. Reads every byte to record its
    /// SHA-256, which every answer from it records.
    Add {
        /// What `scan` names it, or a file's path
        model: String,
    },
    /// Forget an added model; its file stays where it is
    Forget {
        /// Model id (`<slug>@local`) or bare slug
        id: String,
    },
    /// Accept a changed model's new file: its new SHA-256 becomes the one
    /// answers record, and the model can be chosen again
    Accept {
        /// Model id (`<slug>@local`) or bare slug
        id: String,
    },
    /// Rehash an added model's file whatever its size and modification time
    /// say — the check for a rewrite that keeps both
    Verify {
        /// Model id (`<slug>@local`) or bare slug
        id: String,
    },
    /// Manage the folders `scan` looks in beside the well-known places
    Folder {
        #[command(subcommand)]
        command: ModelFolderCommand,
    },
    /// Download a model from a `.gguf` URL (direct, or a Hugging Face file
    /// page) into Eidola's models directory; the finished download is added.
    /// Waits with a progress line.
    Download {
        /// The model's URL
        url: String,
    },
    /// Delete a model Eidola keeps (a download, or a file in its models
    /// directory): the file and the model. Another tool's file is forgotten
    /// instead.
    Delete {
        /// Model id (`<slug>@local`) or bare slug
        id: String,
    },
    /// Load a model: start its llama-server engine and wait until ready
    Load {
        /// Model id (`<slug>@local`) or bare slug
        id: String,
    },
    /// Unload a model, terminating its engine
    Unload {
        /// Model id (`<slug>@local`) or bare slug
        id: String,
    },
    /// Pin a loaded model: protect it from automatic (LRU) unloading when
    /// another model needs the memory
    Pin {
        /// Model id (`<slug>@local`) or bare slug
        id: String,
    },
    /// Unpin a loaded model
    Unpin {
        /// Model id (`<slug>@local`) or bare slug
        id: String,
    },
    /// Show an Eidola model's identity: the weights hash it resolves to,
    /// where the weights come from and every file the hash covers, so you
    /// can check them yourself — and anything you should know about it (a
    /// newer model for a pin, an announced or passed retirement). Read from
    /// the catalog compiled into this build.
    Show {
        /// `tag`, `tag@sha256:<hex>` or `sha256:<hex>` (with or without
        /// `@eidola`)
        reference: String,
    },
}

#[derive(Subcommand)]
enum ModelFolderCommand {
    /// Look for models in a folder too
    Add {
        /// The folder's path
        path: String,
    },
    /// Stop looking in a folder (models added from it stay added)
    Remove {
        /// The folder's path, as `model list` prints it
        path: String,
    },
}

#[derive(Subcommand)]
enum BackendCommand {
    /// List configured backends
    List,
    /// Add an external backend
    Add {
        #[command(subcommand)]
        kind: BackendAddCommand,
    },
    /// Enable a backend
    Enable {
        /// Backend id
        id: String,
    },
    /// Disable a backend (for `eidola`: run with no account, on-device only)
    Disable {
        /// Backend id
        id: String,
    },
    /// Remove a backend you added (its forensic trail is preserved;
    /// re-adding the same id revives it). An Eidola gateway holding an
    /// account or credentials is refused unless `--keep-account` says you
    /// know: both are then kept in this profile, out of reach, until
    /// `eidola backend restore` brings the gateway back
    Remove {
        /// Backend id
        id: String,
        /// Remove it although it holds an account or credentials, keeping
        /// both for `eidola backend restore` (save the account's secret
        /// first with `eidola account export --backend <id>`)
        #[arg(long)]
        keep_account: bool,
    },
    /// Bring a removed backend back as it was: its configuration, and with
    /// it the account and credentials it held
    Restore {
        /// Backend id
        id: String,
    },
    /// Set a direct engine's token, read from standard input (never from the
    /// command line, never echoed), or clear it with `--clear`
    Token {
        /// Backend id of a direct engine
        id: String,
        /// Clear the token instead of setting one
        #[arg(long)]
        clear: bool,
    },
    /// List the models a backend offers (`model list` covers `local`)
    Models {
        /// Backend id
        id: String,
    },
    /// Set what a backend's requests are carried over: `default` follows the
    /// default transport (`eidola configure --transport`), as the Eidola
    /// backend does unless set otherwise; an OpenAI-compatible backend is
    /// `direct` until set otherwise, and needs an https URL on a public host
    /// for anything else
    Transport {
        /// Backend id
        id: String,
        #[arg(value_enum)]
        setting: TransportSettingArg,
    },
}

#[derive(Subcommand)]
enum BackendAddCommand {
    /// Another Eidola gateway: on this build's trust-root pins and
    /// certificates, each overridable with `eidola configure --backend <id>`,
    /// reached over the default transport, with an account and wallet of its
    /// own (`eidola account --backend <id>`, `eidola wallet --backend <id>`)
    Eidola {
        /// Backend id (lowercase letters, digits, hyphens) — models are then
        /// addressed as `<model>@<id>`, pins as `<tag>@sha256:<hex>@<id>`
        id: String,
        /// Base URL, in place of the built-in pin's
        #[arg(long)]
        base_url: Option<String>,
        /// Display name (defaults to the id)
        #[arg(long)]
        name: Option<String>,
    },
    /// An Eidola inference node of your own, reached directly: its bearer
    /// token authenticates (`eidola backend token <id>`), nothing is billed,
    /// its enclave is verified on every connection against this build's
    /// engine pins (or pins of your own: `eidola configure --backend <id>
    /// --trust-pin <json>`), and the one model it serves must be weights this
    /// build's catalog serves
    EidolaEngine {
        /// Backend id (lowercase letters, digits, hyphens) — its model is
        /// then addressed as `<tag>@<id>`
        id: String,
        /// The node's base URL (its attestation shim's, https)
        #[arg(long)]
        base_url: String,
        /// Display name (defaults to the id)
        #[arg(long)]
        name: Option<String>,
    },
    /// Any OpenAI-compatible HTTP server (self-hosted vLLM/Ollama/llama.cpp,
    /// or a conventional provider you choose to trust)
    Openai {
        /// Backend id (lowercase letters, digits, hyphens) — models are then
        /// addressed as `<model>@<id>`
        id: String,
        /// Base URL (e.g. http://192.168.1.20:8000)
        #[arg(long)]
        url: String,
        /// API key, sent as a Bearer token
        #[arg(long)]
        api_key: Option<String>,
        /// Display name (defaults to the id)
        #[arg(long)]
        name: Option<String>,
        /// Pin the model list (comma-separated) instead of trusting
        /// GET /v1/models — not every "OpenAI-compatible" server offers it
        #[arg(long, value_delimiter = ',')]
        models: Option<Vec<String>>,
    },
}

#[derive(Subcommand)]
enum SpacesCommand {
    /// List active conversation spaces
    List {
        /// Include archived spaces
        #[arg(long)]
        archived: bool,
    },
    /// Archive a conversation space
    Archive {
        /// Space ID to archive
        id: String,
    },
    /// Rename a conversation space
    Rename {
        /// Space ID to rename
        id: String,
        /// New title
        title: String,
    },
}

/// Read a hardware-CA PEM from disk and check that it parses — the two
/// input-shaped ways `--hardware-*-ca` can fail, both pulled ahead of every
/// write so `configure` can't commit half a trust bundle. `None` path in,
/// `None` out.
fn read_ca_pem(path: Option<&str>, field_name: &str) -> Result<Option<String>, AppError> {
    let Some(path) = path else {
        return Ok(None);
    };
    let pem = std::fs::read_to_string(path).map_err(|e| AppError::Config {
        message: format!("failed to read {path}: {e}"),
    })?;
    // A path the user typed that points at an empty file is never an
    // intentional clear. Blank means "no value" on the *config* surface, so
    // `parse_cert_config` maps it to `None` and the setter then clears the
    // column — correct there, silent corruption here: a truncated cert would
    // revert the chain to the production pin while `--base-url` aimed the
    // client at the mock shim, and `configure` would exit 0 reporting the CA
    // "set". Clearing has its own verb; a file input has to name a file.
    if pem.trim().is_empty() {
        let flag = field_name.replace('_', "-");
        return Err(AppError::Config {
            message: format!(
                "{path} is empty — --{flag} must name a certificate file \
                 (use --clear-{flag} to revert to the trust-root pin)"
            ),
        });
    }
    config::validate_cert_pem(&pem, field_name)?;
    Ok(Some(pem))
}

/// One secret line from standard input, its line ending taken off. Refused
/// while standard input is a terminal, which would echo what is typed: the
/// secret comes from a pipe or a file (`eidola backend token <id> < file`).
fn read_secret_line(what: &str) -> Result<String, AppError> {
    use std::io::{BufRead, IsTerminal};
    let stdin = std::io::stdin();
    if stdin.is_terminal() {
        return Err(AppError::Config {
            message: format!(
                "the {what} is read from standard input, which here is a terminal that would \
                 echo it: pipe it in, or redirect a file (`< token-file`)"
            ),
        });
    }
    let mut line = String::new();
    stdin
        .lock()
        .read_line(&mut line)
        .map_err(|e| AppError::Config {
            message: format!("failed to read the {what}: {e}"),
        })?;
    let line = line.trim_end_matches(['\r', '\n']).to_string();
    if line.is_empty() {
        return Err(AppError::Config {
            message: format!("no {what} on standard input"),
        });
    }
    Ok(line)
}

/// What the status output says of a direct engine: a `backend <id>:`
/// heading, then its URL, whether its token is set (never the token), and the
/// pins its handshakes are verified against.
fn engine_status_lines(
    backend: &eidola_app_core::BackendInfo,
    trust: &eidola_app_core::EngineTrust,
) -> Vec<String> {
    let set = |b: bool| if b { "<set>" } else { "<not set>" };
    let mut out = vec![
        format!(
            "backend {} (direct engine):{}",
            backend.id,
            if backend.enabled { "" } else { " (disabled)" }
        ),
        format!("  base_url: {}", trust.base_url),
        format!("  token: {}", set(trust.has_token)),
        format!(
            "  trusted_pins:{}",
            if trust.pins_are_override {
                " (override)"
            } else {
                " (this build's engine pins)"
            }
        ),
    ];
    for pin in &trust.trusted_pins {
        let m = &pin.measurement;
        let platform = match m.platform {
            eidola_app_core::MeasurementPlatform::SevSnp => "sev_snp",
            eidola_app_core::MeasurementPlatform::Tdx => "tdx",
        };
        out.push(format!("    - {platform}.measurement = {}", m.measurement));
        out.push(format!("      {platform}.config_sha256 = {}", m.host_data));
        if let Some(gpus) = pin.expected_gpus {
            out.push(format!("      expected_gpus = {gpus}"));
        }
        if let Some(weights) = &pin.weights_sha256 {
            out.push(format!("      weights = sha256:{weights}"));
        }
    }
    out.push(format!(
        "  hardware_root_ca: {}",
        set(trust.has_hardware_root_ca)
    ));
    out.push(format!(
        "  hardware_intermediate_ca: {}",
        set(trust.has_hardware_intermediate_ca)
    ));
    out
}

/// What the status output says of an Eidola gateway beside the default one:
/// a `backend <id>:` heading, then its trust bundle and whether an account is
/// linked, indented, under the keys the default one's lines use.
fn gateway_status_lines(
    backend: &eidola_app_core::BackendInfo,
    trust: &eidola_app_core::EidolaTrust,
    account: &eidola_app_core::AccountState,
) -> Vec<String> {
    let set = |b: bool| if b { "<set>" } else { "<not set>" };
    let mut out = vec![
        format!(
            "backend {}:{}",
            backend.id,
            if backend.enabled { "" } else { " (disabled)" }
        ),
        format!(
            "  base_url: {}{}",
            trust.base_url,
            if trust.base_url_is_override {
                format!(" (override; pin is {})", trust.base_url_pin)
            } else {
                " (built-in pin)".to_string()
            }
        ),
        format!("  account_id: {}", set(account.account_id.is_some())),
        format!(
            "  account_secret: {}",
            set(account.account_secret.is_some())
        ),
        format!(
            "  trusted_measurements:{}",
            if trust.trusted_measurements_are_override {
                " (override)"
            } else {
                " (built-in pin)"
            }
        ),
    ];
    for m in &trust.trusted_measurements {
        match m.platform {
            eidola_app_core::MeasurementPlatform::SevSnp => {
                out.push(format!("    - sev_snp.measurement = {}", m.measurement));
                out.push(format!("      sev_snp.host_data = {}", m.host_data));
                out.push(format!("      sev_snp.guest_policy = {}", m.guest_policy));
            }
            eidola_app_core::MeasurementPlatform::Tdx => {
                out.push(format!("    - tdx.mrtd = {}", m.measurement));
                out.push(format!("      tdx.config_sha256 = {}", m.host_data));
            }
        }
    }
    out.push(format!(
        "  hardware_root_ca: {}",
        set(trust.has_hardware_root_ca)
    ));
    out.push(format!(
        "  hardware_intermediate_ca: {}",
        set(trust.has_hardware_intermediate_ca)
    ));
    out
}

/// Print a failure plus, for the ones a user can act on, a hint.
/// What `eidola model show <reference>` prints for `reference` against
/// `catalog`: the weights it resolves to, their tags, source, lifecycle and
/// per-file manifest, how to check them, and the notices a choice of it
/// deserves (`model_catalog::notices`; with no answer history here, a
/// followed tag's "updated" notice does not arise). `None` when the catalog
/// does not know it, or it is not an Eidola reference.
fn model_show_lines(
    catalog: &[eidola_app_core::model_catalog::CatalogRow],
    reference: &str,
    today: &str,
) -> Option<Vec<String>> {
    use eidola_app_core::model_catalog::{self as mc, ModelNotice};
    let mref = eidola_app_core::parse_model_ref(reference);
    if mref.backend_id != "eidola" {
        return None;
    }
    let id = mc::identity(catalog, &mref.model)?;
    let total: u64 = id.files.iter().map(|f| f.size).sum();
    let mut out = vec![
        format!("{}  {}", mref.model, id.name),
        format!("  sha256:      {}", id.sha256),
        format!(
            "  tags:        {}",
            if id.tags.is_empty() {
                "(none)".to_string()
            } else {
                id.tags.join(", ")
            }
        ),
        format!(
            "  source:      https://huggingface.co/{}/tree/{}",
            id.repo, id.revision
        ),
        format!(
            "  status:      {}",
            match (id.lifecycle.as_str(), &id.retire_after) {
                ("deprecated", Some(date)) => format!("deprecated, retires after {date}"),
                ("retired", _) => "retired".to_string(),
                (other, _) => other.to_string(),
            }
        ),
        format!("  files:       {} ({})", id.files.len(), fmt_size(total)),
    ];
    // Each file's exact size, which is what a download is checked against
    // (a rounded one reads a 4 KB template as "0 MB").
    for f in &id.files {
        out.push(format!("    {}  {}  {} bytes", f.sha256, f.path, f.size));
    }
    out.push(format!("  check them:  {}", id.doc_url));
    for notice in mc::notices(catalog, &mref.model, None, None, today) {
        out.push(match notice {
            ModelNotice::Updated { tag, .. } => format!("note: {tag} now names newer weights"),
            ModelNotice::NewerAvailable { tag, newer_sha256 } => format!(
                "note: {tag} now names newer weights, sha256:{newer_sha256}; this pin keeps \
                 the ones above"
            ),
            ModelNotice::Retiring { retire_after, past } => {
                if past {
                    format!("note: these weights were due to retire on {retire_after}")
                } else {
                    format!("note: these weights retire after {retire_after}")
                }
            }
            ModelNotice::Retired => {
                "note: these weights are retired; requests naming them are refused".to_string()
            }
        });
    }
    Some(out)
}

fn report(e: &Failure) {
    eprintln!("error: {}", terminal::err(e));
    failure_hint(e);
}

/// Print why no session could be opened, plus its hint.
///
/// Separate from [`report`] because the selection rule can fail in ways a
/// command cannot: nothing was attempted, and what the reader needs to know is
/// which Eidola should be running, not which argument was wrong.
fn report_startup(e: &Startup) {
    eprintln!("error: {}", terminal::err(e));
    match e {
        Startup::Core(e) => app_hint(e),
        Startup::NotAccepting { .. } => {
            eprintln!(
                "hint: something holds the local profile without answering its \
                 control socket — an Eidola older than this one, or one whose \
                 listener stopped. Quit it and run this again"
            );
        }
        Startup::OtherProfile { .. } => {
            eprintln!(
                "hint: a profile is both roots, and only the data one is shared \
                 here — point this command's config root at the running Eidola's \
                 (XDG_CONFIG_HOME on Linux), or quit that Eidola and run this again"
            );
        }
        Startup::Dial(e) => failure_hint(e),
        Startup::NoOwner => {
            eprintln!("hint: use the same --profile-dir or EIDOLA_PROFILE_DIR as the owner");
        }
    }
}

/// The actionable hint for anything a command can fail with.
fn failure_hint(e: &Failure) {
    match e {
        Failure::App(e) => app_hint(e),
        // A verb the running app has never heard of is what an app older than
        // this `eidola` looks like from here — the protocol matched, the
        // vocabulary did not.
        Failure::Protocol(ProtocolError::UnknownVerb { verb }) => {
            eprintln!(
                "hint: the running Eidola has no `{verb}` — it is older than \
                 this `eidola`; quit it and run this again"
            );
        }
        Failure::Protocol(ProtocolError::UnsupportedProtocol {
            supported,
            requested,
        }) => {
            eprintln!(
                "hint: the running Eidola speaks control protocol {supported} \
                 and this `eidola` speaks {requested} — run the `eidola` that \
                 came with it, or quit it and run this again"
            );
        }
        // A variant name this build has never heard of. The app's own
        // rendering is already on the error line; naming the variant is what
        // makes the report actionable to whoever reads it next.
        Failure::Unrecognized { kind, .. } => {
            eprintln!(
                "hint: the running Eidola reported `{kind}`, a failure this \
                 `eidola` has no type for — it is newer than this one"
            );
        }
        Failure::EmbeddedOnly { .. } => {
            eprintln!(
                "hint: quit Eidola (`eidola service stop` for the background \
                 service) and run this again"
            );
        }
        Failure::AccountReplaced { .. } => {
            eprintln!(
                "hint: that link funds the account this machine held when the \
                 request went out, and it now holds another one — check \
                 `eidola account show` and run this again"
            );
        }
        // Every process that speaks this control protocol states these, so an
        // answer missing one is a build from before it did.
        Failure::Incomplete { .. } => {
            eprintln!(
                "hint: the running Eidola is a build from before this `eidola` \
                 — quit it and run the app that came with this one"
            );
        }
        // Deliberately unhinted: the pipelining refusals
        // (`DuplicateRequestId`, `ReservedRequestId`) reconstruct typed and
        // render their own sentence, but this client is strictly
        // request/response and cannot provoke either, so advice here would be
        // guidance for a state it has no way to reach.
        _ => {}
    }
}

/// The actionable hint for a typed app failure, in either mode.
fn app_hint(e: &AppError) {
    // The typed onboarding errors get actionable hints. (Chat
    // auto-provisions credentials from the account balance, so these
    // only fire when the account itself is missing or unfunded.)
    match e {
        AppError::NoAccount => {
            eprintln!("hint: run `eidola account create` to create an anonymous account");
        }
        AppError::InsufficientBalance { .. } => {
            eprintln!(
                "hint: run `eidola account prices`, then \
                 `eidola account checkout <price_id>` to add credit"
            );
        }
        AppError::HoldExceedsDenomination { .. } => {
            eprintln!(
                "hint: adding credit will not help — this request could cost more than this \
                 client pays without issuing a credential sized to it; shorten the \
                 conversation or choose another model"
            );
        }
        AppError::TermsAcceptanceRequired { .. } => {
            eprintln!(
                "hint: the terms of service or privacy policy changed — run \
                 `eidola account accept-terms` to review and accept"
            );
        }
        AppError::DatabaseInUse { .. } => {
            eprintln!(
                "hint: the local database is single-writer, so only one Eidola \
                 can hold it — quit the Eidola app (or the other `eidola` \
                 command) and run this again"
            );
        }
        AppError::LocalModelNotDownloaded { .. } => {
            eprintln!("{}", not_downloaded_hint());
        }
        AppError::ModelNotServing { .. } => {
            eprintln!(
                "hint: nothing was sent or charged; try again later, or pick another model with \
                 `--model`"
            );
        }
        AppError::BackendHeld { backend, .. } => {
            eprintln!(
                "hint: keep the account's secret with `eidola account export --backend \
                 {backend}`, then `eidola backend remove {backend} --keep-account` removes it \
                 and keeps the account and credentials for `eidola backend restore {backend}`"
            );
        }
        AppError::BackendRestorable { backend, .. } => {
            eprintln!(
                "hint: `eidola backend restore {backend}` brings it back as it was, account and \
                 credentials included; or add this one under another id"
            );
        }
        AppError::LocalModelChanged { model, .. } => {
            eprintln!(
                "hint: if you meant to change it, `eidola model accept {model}` uses the new \
                 file; otherwise put the old one back"
            );
        }
        AppError::LocalModelMissing { model, .. } => {
            eprintln!(
                "hint: put the file back, or `eidola model forget {model}` if it is gone for \
                 good"
            );
        }
        _ => {}
    }
}

/// How to get an on-device model a turn named but this profile has not
/// added.
fn not_downloaded_hint() -> String {
    "hint: add one `eidola model scan` finds with `eidola model add <name>`, download one \
     with `eidola model download <url>`, or pick another model with `--model`"
        .to_string()
}

fn main() {
    // Parse first: `--help`, `--version`, and argument errors must work even
    // when the local database is held by another Eidola (opening the profile
    // takes its exclusive lock and can fail with `DatabaseInUse`).
    let cli = Cli::parse();
    if let Some(Command::Launch(launch)) = &cli.command {
        if let Err(message) = launch.run() {
            eprintln!("error: {message}");
            std::process::exit(1);
        }
        return;
    }
    eidola_app_core::updater::install_kind::declare_running_program(
        eidola_app_core::updater::install_kind::Program::Cli,
    );

    // `service` never touches the local database — and must not: the running
    // service holds its exclusive lock, so building the core here would make
    // `eidola service stop` fail exactly when it is needed.
    if let Some(Command::Service { command }) = &cli.command {
        // The one systemd user unit has no per-invocation profile selection.
        if cli.profile_dir.is_some() || std::env::var_os("EIDOLA_PROFILE_DIR").is_some() {
            report(&Failure::App(AppError::Config {
                message: "`eidola service` manages the default profile only. Use `eidola serve` for a custom profile".into(),
            }));
            std::process::exit(1);
        }
        let result = match command {
            ServiceCommand::Install { exec, headless } => service::install(exec.clone(), *headless),
            ServiceCommand::Start => service::start(),
            ServiceCommand::Stop => service::stop(),
        };
        if let Err(e) = result {
            report(&Failure::App(e));
            std::process::exit(1);
        }
        return;
    }

    // `model show` reads only the catalog compiled into this binary, so it
    // needs neither the profile nor the app, and works whoever holds them.
    if let Some(Command::Model {
        command: ModelCommand::Show { reference },
    }) = &cli.command
    {
        let today = eidola_app_core::post_stamp(eidola_app_core::now_ms());
        match model_show_lines(
            eidola_app_core::model_catalog::CATALOG,
            reference,
            &today[..10],
        ) {
            Some(lines) => {
                for line in lines {
                    println!("{line}");
                }
                return;
            }
            None => {
                report(&Failure::App(
                    eidola_app_core::error::AppError::ModelUnavailable {
                        model: reference.clone(),
                    },
                ));
                std::process::exit(1);
            }
        }
    }

    let dirs = config::ProfileDirs::resolve(cli.profile_dir.as_deref()).unwrap_or_else(|e| {
        report(&Failure::App(e));
        std::process::exit(1);
    });
    if let Some(Command::Serve { proxy }) = &cli.command {
        if let Err(e) = host::run(dirs.config, dirs.data, *proxy) {
            report(&Failure::App(e));
            std::process::exit(1);
        }
        return;
    }

    let session = match Session::open(dirs.config, dirs.data, cli.offline_admin()) {
        Ok(session) => session,
        Err(e) => {
            report_startup(&e);
            std::process::exit(1);
        }
    };

    let result = session.runtime().block_on(run(&session, cli));

    // Drop the session before exiting so its runtime shuts down outside async
    // context.
    drop(session);

    if let Err(e) = result {
        report(&e);
        std::process::exit(1);
    }
}

async fn run(session: &Session, cli: Cli) -> Result<(), Failure> {
    match cli.command {
        Some(Command::Proxy { command }) => proxy::run(session, command).await,
        None => {
            // The trust bundle is the one surface the control socket has no
            // verb for, in either direction — reading it back is the other
            // half of `configure`.
            let core = session.local("reading the trust bundle")?;
            let state = core.config_state();
            let account = core.account_state(EIDOLA_BACKEND_ID).await?;
            let default_model = core.default_model().await?;
            let trust = core.eidola_trust(EIDOLA_BACKEND_ID).await?;
            let wallet = core.wallet_lifecycle(EIDOLA_BACKEND_ID).await?;
            let (spending, active) = wallet_sections(&wallet);
            println!("wallet_credentials: {} {}", spending.len(), active.len());
            println!("config path: {:?}", core.config_dir().join("config.toml"));
            println!("database path: {:?}", core.data_dir().join("eidola.db"));
            println!(
                "base_url: {}{}",
                trust.base_url,
                if trust.base_url_is_override {
                    format!(" (override; pin is {})", trust.base_url_pin)
                } else {
                    " (built-in pin)".to_string()
                }
            );
            println!("default_template: {}", state.default_template);
            println!("default_model: {default_model}");
            println!(
                "account_id: {}",
                if account.account_id.is_some() {
                    "<set>"
                } else {
                    "<not set>"
                }
            );
            println!(
                "account_secret: {}",
                if account.account_secret.is_some() {
                    "<set>"
                } else {
                    "<not set>"
                }
            );
            println!(
                "trusted_measurements:{}",
                if trust.trusted_measurements_are_override {
                    " (override)"
                } else {
                    " (built-in pin)"
                }
            );
            for m in &trust.trusted_measurements {
                match m.platform {
                    eidola_app_core::MeasurementPlatform::SevSnp => {
                        println!("  - sev_snp.measurement = {}", m.measurement);
                        println!("    sev_snp.host_data = {}", m.host_data);
                        println!("    sev_snp.guest_policy = {}", m.guest_policy);
                    }
                    eidola_app_core::MeasurementPlatform::Tdx => {
                        println!("  - tdx.mrtd = {}", m.measurement);
                        println!("    tdx.config_sha256 = {}", m.host_data);
                    }
                }
            }
            println!(
                "hardware_root_ca: {}",
                if trust.has_hardware_root_ca {
                    "<set>"
                } else {
                    "<not set>"
                }
            );
            println!(
                "hardware_intermediate_ca: {}",
                if trust.has_hardware_intermediate_ca {
                    "<set>"
                } else {
                    "<not set>"
                }
            );
            // Every other Eidola gateway after the default one's lines, which
            // stay exactly as they were for whatever reads them.
            for backend in core.list_backends().await? {
                if backend.kind != eidola_app_core::BackendKind::Eidola
                    || backend.id == EIDOLA_BACKEND_ID
                {
                    continue;
                }
                if backend.role == Some(eidola_app_core::EidolaRole::Engine) {
                    let trust = core.engine_trust(&backend.id).await?;
                    for line in engine_status_lines(&backend, &trust) {
                        println!("{line}");
                    }
                    continue;
                }
                let trust = core.eidola_trust(&backend.id).await?;
                let account = core.account_state(&backend.id).await?;
                for line in gateway_status_lines(&backend, &trust, &account) {
                    println!("{line}");
                }
            }
            Ok(())
        }
        Some(Command::Configure(configure)) => {
            let touches_trust = configure.touches_trust();
            let Configure {
                backend,
                base_url,
                hardware_root_ca,
                hardware_intermediate_ca,
                trust_measurement,
                trust_pin,
                untrust_measurement,
                clear_trusted_measurements,
                clear_base_url,
                clear_hardware_root_ca,
                clear_hardware_intermediate_ca,
                transport,
                domain_separator,
                clear_domain_separator,
            } = configure;
            let backend = backend_or_default(backend.as_deref());
            if !touches_trust && transport.is_none() {
                return Err(AppError::Config {
                    message: "specify at least one option (see --help)".into(),
                }
                .into());
            }
            // The trust bundle is written only by the process holding the
            // profile. The transport is a setting the running app takes over
            // the control socket like any other, so `--transport` alone works
            // in both modes.
            if touches_trust {
                let core = session.local("`eidola configure` (the trust bundle)")?;
                configure_trust(
                    core,
                    backend,
                    ConfigureTrust {
                        base_url,
                        hardware_root_ca,
                        hardware_intermediate_ca,
                        trust_measurement,
                        trust_pin,
                        untrust_measurement,
                        clear_trusted_measurements,
                        clear_base_url,
                        clear_hardware_root_ca,
                        clear_hardware_intermediate_ca,
                        domain_separator,
                        clear_domain_separator,
                    },
                )
                .await?;
            }
            if let Some(transport) = transport {
                let transport = transport.transport();
                session.set_transport_default(transport.clone()).await?;
                println!("default transport set to {transport}");
                println!(
                    "the Eidola backend (unless it has its own), every backend set to \
                     `default`, and the updater follow it; `eidola backend list` shows what \
                     each is reached over"
                );
            }
            Ok(())
        }
        Some(Command::Account { backend, command }) => {
            let backend = backend.as_deref();
            let named = || backend.map(str::to_string);
            match command {
                None => {
                    let info = session.call(verb::AccountShow { backend: named() }).await?;
                    println!("id: {}", info.id);
                    if let Some(customer_id) = &info.stripe_customer_id {
                        println!("stripe_customer_id: {customer_id}");
                    }
                    println!("created_at: {}", info.created_at);
                    Ok(())
                }
                Some(AccountCommand::Create { accept_terms }) => {
                    let core = session.local("`eidola account create`")?;
                    let backend = backend_or_default(backend);
                    // One account setup, as every surface's is
                    // (`AppCore::enter_account_setup`): a disabled backend is
                    // turned on for it, since a disabled backend is sent
                    // nothing, and off again unless an account comes of it.
                    let turned_on = core
                        .enter_account_setup(backend, core.account_setup_ticket())
                        .await?;
                    let steps = create_account_steps(core, backend, accept_terms).await;
                    core.leave_account_setup(backend, core.account_setup_ticket())
                        .await?;
                    if let Some(code) = steps? {
                        std::process::exit(code);
                    }
                    if turned_on {
                        println!("backend `{backend}` was turned on for the new account");
                    }
                    Ok(())
                }
                Some(AccountCommand::AcceptTerms { yes }) => {
                    let core = session.local("`eidola account accept-terms`")?;
                    let docs = core.current_terms(backend_or_default(backend)).await?;
                    if docs.is_empty() {
                        println!("the server requires no terms acceptance");
                        return Ok(());
                    }
                    // Unconditional, above the `--yes` branch: that flag skips
                    // the *prompt*, never the display.
                    println!("current documents:");
                    for line in terms_lines(&docs) {
                        println!("{}", terminal::out(line));
                    }
                    if !yes {
                        use std::io::Write;
                        print!("accept these documents? [y/N] ");
                        std::io::stdout().flush().ok();
                        let mut answer = String::new();
                        std::io::stdin().read_line(&mut answer).ok();
                        let answer = answer.trim().to_lowercase();
                        if answer != "y" && answer != "yes" {
                            eprintln!("not accepted");
                            std::process::exit(2);
                        }
                    }
                    // The displayed snapshot is what gets submitted. If a
                    // version advanced while the prompt was open, the server
                    // refuses the pair rather than recording agreement to text
                    // that was never printed.
                    let count = docs.len();
                    let standing = core.accept_terms(backend_or_default(backend), docs).await?;
                    println!("accepted {count} document(s)");
                    // Accepting every printed document is not the same as having
                    // nothing left to accept — a document that became required
                    // while the prompt was open was in no snapshot and refused by
                    // no submission. Say so rather than let the next purchase be
                    // the first the reader hears of it.
                    report_terms_standing(&standing);
                    Ok(())
                }
                Some(AccountCommand::Reset) => {
                    session
                        .local("`eidola account reset`")?
                        .reset_account(backend_or_default(backend))
                        .await?;
                    println!("account credentials removed");
                    Ok(())
                }
                Some(AccountCommand::Export { file, stdout }) => {
                    let core = session.local("`eidola account export`")?;
                    let backend = backend_or_default(backend);
                    if stdout {
                        let account = core.account_state(backend).await?;
                        let (Some(id), Some(secret)) = (account.account_id, account.account_secret)
                        else {
                            return Err(AppError::NotConfigured {
                                message: format!("backend `{backend}` has no account linked"),
                            }
                            .into());
                        };
                        println!("id: {id}");
                        println!("secret: {}", secret.expose());
                        return Ok(());
                    }
                    let path = core
                        .export_account(backend, file.map(std::path::PathBuf::from))
                        .await?;
                    println!("wrote {} (owner-only)", path.display());
                    println!(
                        "it holds the account's secret; link it again with `eidola account \
                         configure --backend {backend} --id <id> --secret <secret>`"
                    );
                    Ok(())
                }
                Some(AccountCommand::Configure { id, secret }) => {
                    let core = session.local("`eidola account configure`")?;
                    let backend = backend_or_default(backend);
                    // Linking is an account setup too: the backend the account
                    // is for is turned on for it, and stays on once it is linked.
                    let turned_on = core
                        .enter_account_setup(backend, core.account_setup_ticket())
                        .await?;
                    let linked = core.set_account_credentials(backend, id, secret).await;
                    core.leave_account_setup(backend, core.account_setup_ticket())
                        .await?;
                    linked?;
                    println!("account configured");
                    if turned_on {
                        println!("backend `{backend}` was turned on for the account");
                    }
                    Ok(())
                }
                Some(AccountCommand::Prices) => {
                    let prices = session
                        .call(verb::AccountPrices { backend: named() })
                        .await?
                        .prices;
                    if prices.is_empty() {
                        println!("no prices available");
                        return Ok(());
                    }
                    for p in &prices {
                        let line = format!(
                            "{}: {} ({}{}, {} credits)",
                            p.id, p.product_name, p.amount_display, p.recurrence, p.credits
                        );
                        println!("{}", terminal::out(line));
                        if let Some(desc) = &p.product_description {
                            println!("  {}", terminal::out(desc));
                        }
                    }
                    Ok(())
                }
                Some(AccountCommand::Checkout {
                    price_id,
                    no_browser,
                }) => {
                    // The link is minted against the credentials held when the
                    // request goes out, and that round trip is long enough for the
                    // account to be replaced under it — reset or reconfigured in
                    // the running app, which owns the profile in client mode.
                    // Printing it then would put a checkout that funds an account
                    // this machine no longer holds the secret for in front of the
                    // reader under the current account's name.
                    //
                    // **The answering side says which credentials it signed
                    // with**, and that is what the profile is checked against,
                    // because it is the only answer an account replaced and
                    // replaced back inside the round trip cannot fool. An answer
                    // that does not say is refused rather than fallen back on:
                    // there is nothing weaker to fall back *to* that this process
                    // could trust, since every look it can take of its own is the
                    // one that swap defeats.
                    let mint = session
                        .call(verb::AccountCheckout {
                            price_id,
                            backend: named(),
                        })
                        .await?;
                    let Some(minted_for) = mint.minted_for.as_deref() else {
                        return Err(Failure::Incomplete {
                            what: "which account it minted that link for",
                        });
                    };
                    // The pair, never the account id alone: a profile can be linked
                    // again with the same id and another secret.
                    let held = session
                        .call(verb::AccountFingerprint { backend: named() })
                        .await?;
                    if held.fingerprint.as_deref() != Some(minted_for) {
                        return Err(Failure::AccountReplaced {
                            what: "that checkout link",
                        });
                    }
                    let url = mint.url;
                    let should_open = !no_browser && std::io::stdout().is_terminal();
                    println!("{url}");
                    if should_open {
                        let _ = open::that(&url);
                    }
                    Ok(())
                }
                Some(AccountCommand::Balances) => {
                    let balances = session
                        .call(verb::AccountBalances { backend: named() })
                        .await?;
                    println!("available: {} credits", balances.available);
                    for pool in &balances.pools {
                        let expires = pool
                            .expires_at
                            .map(|e| format!(", {}", format_expiry(e)))
                            .unwrap_or_default();
                        println!("  {} credits ({}{})", pool.amount, pool.source, expires);
                    }
                    if let Some(line) = terms_outstanding_line(&balances.terms_outstanding, backend)
                    {
                        println!("{line}");
                    }
                    for line in terms_upcoming_lines(&balances.terms_upcoming, backend) {
                        println!("{line}");
                    }
                    Ok(())
                }
                Some(AccountCommand::Allocate { credits }) => {
                    let result = session
                        .local("`eidola account allocate`")?
                        .account_allocate(backend_or_default(backend), credits)
                        .await?;
                    println!("credential allocated: {}", result.nonce);
                    println!("credits: {}", result.credits);
                    println!("issuer_key_id: {}", result.issuer_key_id);
                    Ok(())
                }
            }
        }
        Some(Command::Wallet { backend, command }) => {
            let backend = backend.as_deref();
            let named = || backend.map(str::to_string);
            match command {
                WalletCommand::Status => {
                    let expiry = session
                        .call(verb::WalletExpiry { backend: named() })
                        .await?
                        .expiry;
                    for line in expiry_report(&expiry, eidola_app_core::now_ms()) {
                        println!("{line}");
                    }
                    Ok(())
                }
                WalletCommand::Credentials { command } => match command {
                    CredentialsCommand::List => {
                        let wallet = wallet_listing(session, backend).await?;
                        let (spending, credentials) = wallet_sections(&wallet);
                        if !spending.is_empty() {
                            println!("in-flight credentials:");
                            for c in &spending {
                                println!("  {}", in_flight_line(c));
                            }
                            println!();
                        }
                        if credentials.is_empty() && spending.is_empty() {
                            println!("no credentials");
                            return Ok(());
                        }
                        if !credentials.is_empty() {
                            println!("active credentials:");
                            for c in &credentials {
                                println!(
                                    "  {}: {} credits (gen {})",
                                    c.nonce, c.credits, c.generation
                                );
                            }
                        }
                        Ok(())
                    }
                    CredentialsCommand::Recover => {
                        // Both doors, always: a conversion whose answer was lost
                        // leaves nothing in flight to announce it.
                        let spends = session
                            .call(verb::WalletRecover { backend: named() })
                            .await?
                            .recovered;
                        let spending = session
                            .call(verb::WalletSpending { backend: named() })
                            .await?;
                        let still_spending = spending.credentials.len();
                        // The resident provisioner recovers authenticated issuances on its own schedule.
                        for line in recovery_report(&spends, still_spending, None) {
                            println!("{line}");
                        }
                        Ok(())
                    }
                },
                WalletCommand::Timings => {
                    let answer = session
                        .call(verb::WalletTimings { backend: named() })
                        .await?;
                    for line in timings_report(&answer.timings) {
                        println!("{line}");
                    }
                    Ok(())
                }
            }
        }
        Some(Command::Chat {
            prompt,
            model,
            space,
            continue_post,
        }) => {
            // Engine-served models load on demand inside the request path
            // (app-core evicts LRU idle engines to make room); this block
            // only narrates the potentially-long first-load wait, and can do
            // so only for a model this process can name before the turn
            // starts. The turn's closing report names the one that answered.
            if let Some(named) = model.as_deref() {
                let mref = eidola_app_core::parse_model_ref(named);
                if mref.backend_id == eidola_app_core::LOCAL_BACKEND_ID {
                    eprintln!("loading {named}… (a request loads the engine on demand)");
                }
            }

            let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<ChatStreamEvent>();
            let chat_fut = async {
                match continue_post {
                    // The stream opens with the text being continued, so
                    // stdout ends holding the whole answer, as for any turn.
                    Some(action_id) => session.stream(verb::ChatContinue { action_id }, tx).await,
                    None => {
                        let prompt = prompt.expect("clap requires a prompt without --continue");
                        // An unnamed model goes unnamed: the default is resolved by
                        // the process taking the turn, as it starts, so an app whose
                        // default just changed is never sent the old one as a choice.
                        let ask = verb::ChatStream {
                            prompt,
                            model,
                            space_id: space,
                        };
                        session.stream(ask, tx).await
                    }
                }
            };

            // Pump events while chat_fut runs. We `tokio::join!` the two
            // halves so events drain in real time rather than only after
            // the request future awaits a yield point.
            let printer = async move {
                let mut printer = ChatPrinter::new(
                    std::io::stdout().lock(),
                    std::io::stderr().lock(),
                    std::io::stdout().is_terminal(),
                    std::io::stderr().is_terminal(),
                );
                while let Some(event) = rx.recv().await {
                    printer.event(event);
                }
                printer.finish();
            };

            let (result, ()) = tokio::join!(chat_fut, printer);
            let result = result?;
            // Only ever non-zero against an app newer than this binary, and
            // said out loud because those events were part of the answer: an
            // unreadable delta that vanished quietly would leave a turn
            // looking whole when it is not.
            let unread = session.unread_events().await;
            if unread > 0 {
                let theirs = session.app_version().await.unwrap_or_default();
                let ours = env!("CARGO_PKG_VERSION");
                eprintln!(
                    "warning: {unread} streamed event(s) this build could not read — \
                     the running Eidola ({theirs}) is newer than this `eidola` ({ours})"
                );
            }
            eprintln!("{}", terminal::err(chat_summary(&result)));
            Ok(())
        }
        Some(Command::Spaces { command }) => match command {
            SpacesCommand::List { archived } => {
                let spaces = session
                    .call(verb::SpacesList {
                        include_archived: archived,
                    })
                    .await?
                    .spaces;
                if spaces.is_empty() {
                    println!("no active spaces");
                    return Ok(());
                }
                for s in &spaces {
                    let title = s
                        .title
                        .as_deref()
                        .or(s.snippet.as_deref())
                        .unwrap_or("<untitled>");
                    let marker = if s.archived_at.is_some() {
                        " [archived]"
                    } else {
                        ""
                    };
                    println!("{}: {}{}", s.id, terminal::out(title), marker);
                }
                Ok(())
            }
            SpacesCommand::Archive { id } => {
                let space_id = id.clone();
                let answer = session.call(verb::SpacesArchive { space_id }).await?;
                if answer.archived {
                    println!("archived space {id}");
                } else {
                    println!("space not found or already archived: {id}");
                }
                Ok(())
            }
            SpacesCommand::Rename { id, title } => {
                let space_id = id.clone();
                session.call(verb::SpacesRename { space_id, title }).await?;
                println!("renamed space {id}");
                Ok(())
            }
        },
        Some(Command::Model { command }) => match command {
            ModelCommand::List => {
                // The rows and the registry, from one moment.
                let snapshot = session.call(verb::ModelList {}).await?;
                let state = &snapshot.state;
                match &state.engine_path {
                    Some(p) => println!("engine: {p}"),
                    None => println!(
                        "engine: not present in this build — set `llama_server_path` in config \
                         to point at a `llama-server` binary"
                    ),
                }
                println!();
                if state.models.is_empty() {
                    println!(
                        "no local models yet — `eidola model scan` finds the ones on this \
                         machine, `eidola model download <url>` fetches one"
                    );
                } else {
                    for m in &state.models {
                        let status = status_cell(m, &snapshot.running);
                        println!(
                            "{:<40} {:>9}  {}",
                            m.id,
                            m.size_bytes.map(fmt_size).unwrap_or_default(),
                            status
                        );
                        if let Some(line) = integrity_line(m) {
                            println!("    {line}");
                        }
                        if let Some(err) = &m.last_error {
                            println!(
                                "    last error: {}",
                                terminal::out(err.lines().next().unwrap_or(err))
                            );
                        }
                    }
                }
                // The table above is the added models: an engine whose model
                // went away mid-session has no row there while it still holds
                // a port and its memory. The registry is the honest answer.
                let unaccounted = unaccounted_engines(&snapshot.running, state);
                if !unaccounted.is_empty() {
                    println!("\nrunning engines not listed above:");
                    for engine in &unaccounted {
                        println!("{}", engine.line());
                    }
                    if unaccounted.iter().any(|e| e.orphaned) {
                        println!("stop one with `eidola model unload <id>`");
                    }
                }
                if !state.folders.is_empty() {
                    println!("\nfolders `scan` looks in:");
                    for folder in &state.folders {
                        println!("{folder}");
                    }
                }
                Ok(())
            }
            ModelCommand::Scan => {
                let found = session.call(verb::ModelScan {}).await?.models;
                if found.is_empty() {
                    println!(
                        "no GGUF models found — add a folder with `eidola model folder add \
                         <path>`, or a file with `eidola model add <path>`"
                    );
                }
                for line in scan_lines(&found) {
                    println!("{line}");
                }
                Ok(())
            }
            ModelCommand::Add { model } => {
                let found = session.call(verb::ModelScan {}).await?.models;
                let as_path = std::path::absolute(&model).ok().filter(|p| p.is_file());
                let spec = match choose_detected(&found, &model, as_path.as_deref())
                    .map_err(|message| AppError::LocalModel { message })?
                {
                    Some(detected) => detected.spec.clone(),
                    None => match as_path {
                        Some(path) => eidola_app_core::LocalModelSpec {
                            source: eidola_app_core::LocalModelSource::File,
                            root: None,
                            locator: path.display().to_string(),
                        },
                        None => {
                            return Err(AppError::LocalModel {
                                message: format!(
                                    "`{model}` is neither a model `eidola model scan` found nor \
                                     a file"
                                ),
                            }
                            .into());
                        }
                    },
                };
                eprintln!("reading {} to record its hash…", spec.locator);
                let id = session.call(verb::ModelAdd { spec }).await?.id;
                println!("added {id}");
                println!("chat with it: `eidola chat \"hi\" --model {id}`");
                Ok(())
            }
            ModelCommand::Forget { id } => {
                session.call(verb::ModelForget { id: id.clone() }).await?;
                println!("forgot {id} — its file is where it was");
                Ok(())
            }
            ModelCommand::Accept { id } => {
                session.call(verb::ModelAccept { id: id.clone() }).await?;
                println!("accepted {id}'s new file");
                Ok(())
            }
            ModelCommand::Verify { id } => {
                eprintln!("reading {id}'s file…");
                session.call(verb::ModelVerify { id: id.clone() }).await?;
                println!("{id}'s file is the one accepted");
                Ok(())
            }
            ModelCommand::Folder { command } => match command {
                ModelFolderCommand::Add { path } => {
                    let path = std::path::absolute(&path)
                        .map(|p| p.display().to_string())
                        .unwrap_or(path);
                    session
                        .call(verb::ModelAddFolder { path: path.clone() })
                        .await?;
                    println!("`eidola model scan` now looks in {path}");
                    Ok(())
                }
                ModelFolderCommand::Remove { path } => {
                    session
                        .call(verb::ModelRemoveFolder { path: path.clone() })
                        .await?;
                    println!("stopped looking in {path}");
                    Ok(())
                }
            },
            ModelCommand::Download { url } => {
                let id = session.call(verb::ModelDownload { url }).await?.id;
                println!("downloading {id}…");
                println!(
                    "the running Eidola owns this transfer — it continues if you stop watching"
                );
                let slug = eidola_app_core::parse_model_ref(&id).model;
                loop {
                    tokio::time::sleep(std::time::Duration::from_millis(300)).await;
                    let state = session.call(verb::ModelList {}).await?.state;
                    let Some(m) = state.models.iter().find(|m| m.slug == slug) else {
                        return Err(AppError::LocalModel {
                            message: "model disappeared during download".into(),
                        }
                        .into());
                    };
                    match &m.status {
                        eidola_app_core::LocalModelStatus::Downloading { received, total } => {
                            match total {
                                Some(t) if *t > 0 => print!(
                                    "\r{} / {} ({}%)   ",
                                    fmt_size(*received),
                                    fmt_size(*t),
                                    received * 100 / t
                                ),
                                _ => print!("\r{}   ", fmt_size(*received)),
                            }
                            let _ = std::io::stdout().flush();
                        }
                        _ => {
                            println!();
                            match &m.last_error {
                                Some(err) => {
                                    return Err(AppError::LocalModel {
                                        message: format!("download failed: {err}"),
                                    }
                                    .into());
                                }
                                None => println!("downloaded {id}"),
                            }
                            break;
                        }
                    }
                }
                Ok(())
            }
            ModelCommand::Delete { id } => {
                session.call(verb::ModelDelete { id: id.clone() }).await?;
                println!("deleted {id}");
                Ok(())
            }
            ModelCommand::Load { id } => {
                println!("loading {id} (this can take a while for large models)…");
                session.call(verb::ModelLoad { id: id.clone() }).await?;
                let state = session.call(verb::ModelList {}).await?.state;
                let mref = eidola_app_core::parse_model_ref(&id);
                if let Some(m) = state.models.iter().find(|m| {
                    matches!(m.status, eidola_app_core::LocalModelStatus::Loaded { .. })
                        && m.slug == mref.model
                }) {
                    if let eidola_app_core::LocalModelStatus::Loaded { port, .. } = m.status {
                        println!("loaded — serving on 127.0.0.1:{port}");
                    }
                    println!("chat with it: `eidola chat \"hi\" --model {}`", m.id);
                }
                println!(
                    "the running Eidola holds this engine — `eidola model unload {id}` stops it"
                );
                Ok(())
            }
            ModelCommand::Unload { id } => {
                session.call(verb::ModelUnload { id: id.clone() }).await?;
                println!("unloaded {id}");
                Ok(())
            }
            ModelCommand::Pin { id } => {
                session
                    .call(verb::ModelSetPinned {
                        id: id.clone(),
                        pinned: true,
                    })
                    .await?;
                println!("pinned {id} — protected from automatic unloading");
                Ok(())
            }
            ModelCommand::Unpin { id } => {
                session
                    .call(verb::ModelSetPinned {
                        id: id.clone(),
                        pinned: false,
                    })
                    .await?;
                println!("unpinned {id}");
                Ok(())
            }
            // Answered in `main`, before a session is opened.
            ModelCommand::Show { .. } => unreachable!("`model show` is answered in main"),
        },
        Some(Command::Backend { command }) => match command {
            BackendCommand::List => {
                let backends = session.call(verb::BackendList {}).await?.backends;
                for b in &backends {
                    let state = if b.enabled { "enabled" } else { "disabled" };
                    let kind = match b.role {
                        Some(eidola_app_core::EidolaRole::Engine) => "engine",
                        _ => b.kind.as_str(),
                    };
                    println!("{:<16} {:<9} {:<9} {}", b.id, kind, state, b.display_name);
                    if let Some(url) = &b.base_url {
                        println!(
                            "    url: {url}{}",
                            if b.has_api_key { "  (api key set)" } else { "" }
                        );
                    }
                    if matches!(
                        b.kind,
                        eidola_app_core::BackendKind::Eidola | eidola_app_core::BackendKind::OpenAi
                    ) {
                        println!("    transport: {}", transport_line(b));
                    }
                    if let Some(pinned) = &b.model_overrides {
                        println!("    pinned models: {}", pinned.join(", "));
                    }
                }
                let profile = session.call(verb::TransportDefault {}).await?.transport;
                println!("default transport: {profile}");
                // Tor's status, from the process that holds the profile (and
                // so the Tor client), whenever anything resolves to Tor: a
                // backend, or the profile (the updater follows it).
                if profile == eidola_app_core::BackendTransport::Tor
                    || backends
                        .iter()
                        .any(|b| b.resolved_transport == eidola_app_core::BackendTransport::Tor)
                {
                    let state = session.call(verb::TorStatus {}).await?.state;
                    println!("tor: {}", tor_state_line(&state));
                }
                if profile == eidola_app_core::BackendTransport::Socks5h
                    || backends
                        .iter()
                        .any(|b| b.resolved_transport == eidola_app_core::BackendTransport::Socks5h)
                {
                    let pool = session.call(verb::SocksPool {}).await?;
                    println!("socks5h: {}", socks_pool_line(&pool));
                }
                Ok(())
            }
            BackendCommand::Add { kind } => {
                // Adding a backend chooses a new destination for prompts and
                // stores the credential for it, which is the same class of
                // decision the trust bundle is — off the socket until there is
                // a consent layer to gate it.
                let core = session.local("`eidola backend add`")?;
                if let BackendAddCommand::EidolaEngine { id, base_url, name } = kind {
                    let added = core
                        .add_engine_backend(eidola_app_core::NewEngineBackend {
                            id,
                            display_name: name.unwrap_or_default(),
                            base_url,
                        })
                        .await?;
                    println!("added direct engine `{}`", added.id);
                    println!(
                        "set its token: `eidola backend token {}` (read from standard input)",
                        added.id
                    );
                    println!(
                        "then its model is `<tag>@{}` (see `eidola backend models {}`)",
                        added.id, added.id
                    );
                    return Ok(());
                }
                let new = match kind {
                    BackendAddCommand::EidolaEngine { .. } => unreachable!("handled above"),
                    BackendAddCommand::Eidola { id, base_url, name } => {
                        eidola_app_core::NewBackend {
                            id,
                            kind: eidola_app_core::BackendKind::Eidola,
                            display_name: name.unwrap_or_default(),
                            base_url,
                            api_key: None,
                            model_overrides: None,
                        }
                    }
                    BackendAddCommand::Openai {
                        id,
                        url,
                        api_key,
                        name,
                        models,
                    } => eidola_app_core::NewBackend {
                        id,
                        kind: eidola_app_core::BackendKind::OpenAi,
                        display_name: name.unwrap_or_default(),
                        base_url: Some(url),
                        api_key,
                        model_overrides: models,
                    },
                };
                let added = core.add_backend(new).await?;
                println!("added backend `{}` ({})", added.id, added.kind.as_str());
                println!(
                    "address its models as `<model>@{}` (see `eidola backend models {}`)",
                    added.id, added.id
                );
                if added.kind == eidola_app_core::BackendKind::Eidola {
                    println!(
                        "it has no account yet: `eidola account create --backend {}` or \
                         `eidola account configure --backend {} --id <id> --secret <secret>`",
                        added.id, added.id
                    );
                }
                Ok(())
            }
            BackendCommand::Enable { id } => {
                session
                    .call(verb::BackendSetEnabled {
                        id: id.clone(),
                        enabled: true,
                    })
                    .await?;
                println!("enabled backend `{id}`");
                Ok(())
            }
            BackendCommand::Disable { id } => {
                session
                    .call(verb::BackendSetEnabled {
                        id: id.clone(),
                        enabled: false,
                    })
                    .await?;
                println!("disabled backend `{id}`");
                if id == "eidola" {
                    println!(
                        "asks now route only to local / configured backends (no account needed)"
                    );
                }
                Ok(())
            }
            BackendCommand::Transport { id, setting } => {
                session
                    .call(verb::BackendSetTransport {
                        id: id.clone(),
                        transport: setting.setting(),
                    })
                    .await?;
                let resolved = session
                    .call(verb::BackendList {})
                    .await?
                    .backends
                    .into_iter()
                    .find(|b| b.id == id)
                    .map(|b| transport_line(&b));
                match resolved {
                    Some(line) => println!("backend `{id}` transport: {line}"),
                    None => println!("backend `{id}` transport set"),
                }
                Ok(())
            }
            BackendCommand::Remove { id, keep_account } => {
                let core = session.local("`eidola backend remove`")?;
                if keep_account {
                    let holdings = core.backend_holdings(id.clone()).await?;
                    core.remove_backend_keeping_holdings(id.clone()).await?;
                    println!("removed backend `{id}`");
                    if holdings.holds_anything() {
                        println!(
                            "kept in this profile, out of reach: {}; `eidola backend restore \
                             {id}` brings them back",
                            holdings.describe()
                        );
                    }
                } else {
                    core.remove_backend(id.clone()).await?;
                    println!("removed backend `{id}`");
                }
                Ok(())
            }
            BackendCommand::Restore { id } => {
                // Bringing a destination back is a registry membership
                // decision, as adding one is.
                let restored = session
                    .local("`eidola backend restore`")?
                    .restore_backend(id.clone())
                    .await?;
                println!(
                    "restored backend `{}` ({}) as it was removed",
                    restored.id,
                    restored.kind.as_str()
                );
                Ok(())
            }
            BackendCommand::Token { id, clear } => {
                // A credential for a destination, like `backend add`'s key:
                // set in the process holding the profile, never over the
                // socket.
                let core = session.local("`eidola backend token`")?;
                if clear {
                    core.clear_engine_token(&id).await?;
                    println!("token of `{id}` cleared");
                    return Ok(());
                }
                let token = read_secret_line("engine token")?;
                core.set_engine_token(&id, token).await?;
                println!("token of `{id}` set");
                Ok(())
            }
            BackendCommand::Models { id } => {
                let models = session.call(verb::BackendModels { id }).await?.models;
                if models.is_empty() {
                    println!("no models offered (for engine-backed backends, load one first)");
                    return Ok(());
                }
                for m in &models {
                    if m.context_length > 0 {
                        println!("{:<48} {}-token context", m.id, m.context_length);
                    } else {
                        println!("{}", m.id);
                    }
                    // An Eidola model's identity: its weights hash and every
                    // tag naming it (`eidola model show <tag>` for the rest).
                    if let Some(sha256) = &m.sha256 {
                        println!("    sha256:{sha256}");
                        if !m.tags.is_empty() {
                            println!("    tags: {}", m.tags.join(", "));
                        }
                    }
                    if !m.listed_available() {
                        println!("    unavailable right now: nothing is serving it");
                    }
                }
                Ok(())
            }
        },
        Some(Command::Update {
            command: UpdateCommand::Check,
        }) => {
            // The check compares the *running* build — its version, and the
            // claim expectations compiled into it — against the feed, and in
            // client mode the process that ran it is the app. Say whose
            // verdict this is before printing it.
            let checked_by = session.app_version().await;
            let snapshot = session.call(verb::UpdateCheck {}).await?;
            if let Some(note) = update_check_attribution(checked_by.as_deref()) {
                eprintln!("{note}");
            }
            print_update_check(&snapshot, checked_by.as_deref());
            match snapshot.result {
                // Distinct exit codes so scripts can route on the two
                // states that need a human decision.
                eidola_app_core::updates::UpdateCheckResult::Unverifiable { .. } => {
                    std::process::exit(2);
                }
                eidola_app_core::updates::UpdateCheckResult::ClaimsChanged { .. } => {
                    std::process::exit(3);
                }
                _ => Ok(()),
            }
        }
        Some(Command::Update {
            command: UpdateCommand::Install,
        }) => {
            use eidola_app_core::updates::{InstallStatus, UpdateCheckResult};
            let checked_by = session.app_version().await;
            let snapshot = session.call(verb::UpdateCheck {}).await?;
            if let Some(note) = update_check_attribution(checked_by.as_deref()) {
                eprintln!("{note}");
            }
            match &snapshot.result {
                UpdateCheckResult::UpdateAvailable { release } => {
                    eprintln!("Installing Eidola {}...", release.version);
                }
                _ => {
                    print_update_check(&snapshot, checked_by.as_deref());
                    return match snapshot.result {
                        UpdateCheckResult::Unverifiable { .. } => std::process::exit(2),
                        UpdateCheckResult::ClaimsChanged { .. } => std::process::exit(3),
                        UpdateCheckResult::CheckFailed { .. } => std::process::exit(1),
                        _ => Ok(()),
                    };
                }
            }
            match session.call(verb::UpdateInstall {}).await? {
                InstallStatus::Installed { version, restart } => {
                    if checked_by.is_some() && restart {
                        // The response has arrived; only now may the app quit.
                        // It quits as it answers, so a dropped connection is the
                        // expected outcome, not a failure.
                        let _ = session.call(verb::UpdateRestart {}).await;
                        println!("Installed Eidola {version}. The app is restarting into it.");
                    } else {
                        println!("Installed Eidola {version}. Restart Eidola to run it.");
                    }
                    Ok(())
                }
                InstallStatus::NotInstallable { reason, .. } => {
                    eprintln!(
                        "This install cannot update itself: {}",
                        terminal::err(reason)
                    );
                    std::process::exit(1);
                }
                InstallStatus::Failed { message, .. } => {
                    eprintln!("The update was not installed: {}", terminal::err(message));
                    std::process::exit(1);
                }
                other => {
                    eprintln!("The update was not installed ({other:?}).");
                    std::process::exit(1);
                }
            }
        }
        Some(Command::Update {
            command:
                UpdateCommand::Verify {
                    installed_version,
                    fixtures_dir,
                    verbose,
                },
        }) => {
            let installed_version =
                installed_version.unwrap_or_else(|| env!("CARGO_PKG_VERSION").to_string());
            eprintln!("Checking for updates...");
            eprintln!("  installed version: {installed_version}");
            if let Some(d) = fixtures_dir.as_deref() {
                eprintln!("  fixtures dir:      {d} (dev mode; no network fetches)");
            }
            eprintln!();

            // The updater follows the profile's transport. With the profile
            // here, its own fetcher does; a direct fetch from beside a running
            // app is made only while the profile is direct, because only the
            // process holding the profile may run its Tor client or draw on
            // its SOCKS pool.
            let fetcher = match fixtures_dir.as_deref() {
                Some(dir) => eidola_app_core::updater::Fetcher::fixtures(dir),
                None => {
                    if !session
                        .call(verb::TransportDefault {})
                        .await?
                        .transport
                        .is_direct()
                    {
                        return Err(AppError::Config { message: "use `eidola update check` for verification using the owner’s configured transport".into() }.into());
                    }
                    eidola_app_core::updater::Fetcher::network()?
                }
            };
            let opts = eidola_app_core::updater::VerifyOptions { verbose };
            let summary =
                eidola_app_core::updater::check_for_update_with(&fetcher, opts, &installed_version)
                    .await?;

            match summary {
                None => {
                    println!("You're already on the latest release.");
                }
                Some(s) => print_release_summary(&s),
            }
            Ok(())
        }
        // Handled in `main` before the core is built — `service stop` has to
        // work while the running service holds the database lock.
        Some(Command::Transport {
            command: TransportCommand::Socks { command },
        }) => socks_command(session, command).await,
        Some(Command::Service { .. } | Command::Serve { .. } | Command::Launch(_)) => Ok(()),
    }
}

/// What `eidola wallet timings` prints: one line per measure, then the
/// requests waiting now and the oldest unanswered conversion's age.
fn timings_report(timings: &eidola_app_core::FundingTimings) -> Vec<String> {
    let line = |name: &str, t: &eidola_app_core::TimingSummary| {
        let mean = t.total_ms.checked_div(t.count).unwrap_or(0);
        format!(
            "{name}: {} (mean {mean} ms, max {} ms, total {} ms)",
            t.count, t.max_ms, t.total_ms
        )
    };
    vec![
        line("queued for the spend gate", &timings.queued),
        line("inside the spend gate", &timings.in_gate),
        line("waited outside for funds", &timings.waiting),
        line("spend proofs", &timings.proof),
        line("conversions", &timings.conversion),
        format!("waiting now: {}", timings.waiting_now),
        match timings.oldest_pending_issuance_ms {
            Some(age) => format!("oldest unanswered conversion: {} s old", age / 1_000),
            None => "oldest unanswered conversion: none".into(),
        },
    ]
}

/// The wallet listing's data: **one** read of the credential lifecycle.
///
/// A named seam rather than a call at the use site, so what the listing is
/// allowed to read is one decision in one place — see [`wallet_sections`] for
/// why more than one read cannot be made coherent.
async fn wallet_listing(
    session: &Session,
    backend: Option<&str>,
) -> Result<Vec<eidola_app_core::CredentialLifecycleInfo>, Failure> {
    let backend = backend.map(str::to_string);
    Ok(session
        .call(verb::WalletLifecycle { backend })
        .await?
        .credentials)
}

/// The two sections `eidola wallet credentials list` prints, split out of one
/// lifecycle snapshot.
///
/// **Both sections come from one read, and that is the whole point.**
/// Settlement removes a `spending` credential and creates its `active`
/// successor atomically, so reading the two states separately can show a
/// credential still in flight beside the successor it already became — a pair
/// that never coexisted. The states are computed by one SQL view, so a single
/// read of it cannot say that; two reads either side of a settling turn can.
///
/// Ordering is restored to oldest-first, which is what the per-state queries
/// gave the reader before; the snapshot itself arrives newest-first because
/// that is what a whole-wallet listing wants. `nonce` breaks ties, so the order
/// is stable rather than merely sorted.
fn wallet_sections(
    lifecycle: &[eidola_app_core::CredentialLifecycleInfo],
) -> (
    Vec<&eidola_app_core::CredentialLifecycleInfo>,
    Vec<&eidola_app_core::CredentialLifecycleInfo>,
) {
    let of = |state: &str| {
        let mut rows: Vec<&eidola_app_core::CredentialLifecycleInfo> =
            lifecycle.iter().filter(|c| c.state == state).collect();
        rows.sort_by(|a, b| {
            a.created_at
                .cmp(&b.created_at)
                .then_with(|| a.nonce.cmp(&b.nonce))
        });
        rows
    };
    (of("spending"), of("active"))
}

/// What `eidola wallet status` prints at `now`: each key still accepting
/// spends with its deadline and what it holds, a notice when a meaningful
/// amount lapses soon, and what already lapsed unspent.
///
/// Amounts are bare credit counts and deadlines RFC 3339-like UTC minutes, so
/// the lines stay easy to read in a script.
fn expiry_report(expiry: &eidola_app_core::wallet_expiry::WalletExpiry, now: i64) -> Vec<String> {
    use eidola_app_core::wallet_expiry::{EXPIRY_NOTICE_WINDOW_MS, deadline_utc};
    let mut lines = Vec::new();
    let mut upcoming = expiry.upcoming(now).peekable();
    if upcoming.peek().is_none() {
        lines.push("nothing to spend".to_string());
    } else {
        lines.push("spend by:".to_string());
    }
    for key in upcoming {
        let mut line = format!(
            "  {} ({}): {} credits",
            deadline_utc(key.spend_until),
            time_left(key.spend_until - now),
            key.held()
        );
        if key.settling > 0 {
            line.push_str(&format!(
                ", at least {} of them still settling",
                key.settling
            ));
        }
        lines.push(line);
        if key.converting > 0 {
            lines.push(format!(
                "    plus {} credits if a conversion awaiting its answer went through",
                key.converting
            ));
        }
    }
    if let Some(notice) = expiry.notice(now) {
        lines.push(format!(
            "notice: {} credits expire within {} days, the first at {}; \
             credit left unspent at its deadline is lost",
            notice.credits,
            EXPIRY_NOTICE_WINDOW_MS / 86_400_000,
            deadline_utc(notice.first_deadline)
        ));
    }
    let lapsed = expiry.lapsed_total(now);
    match lapsed.last_deadline {
        None => lines.push("expired unspent: none".to_string()),
        Some(last) => {
            lines.push(format!(
                "expired unspent: {} credits, most recently at {}",
                lapsed.credits,
                deadline_utc(last)
            ));
            if lapsed.converting > 0 {
                lines.push(format!(
                    "  plus up to {} credits in conversions still unanswered at their deadline",
                    lapsed.converting
                ));
            }
        }
    }
    lines
}

/// A positive span, roughly: whole days, else hours, else minutes.
fn time_left(ms: i64) -> String {
    let minutes = ms.max(0) / 60_000;
    match minutes {
        m if m >= 24 * 60 => format!("in {}d", m / (24 * 60)),
        m if m >= 60 => format!("in {}h", m / 60),
        m => format!("in {m}m"),
    }
}

/// One in-flight credential's line.
///
/// `spend_amount` is `Option` on the lifecycle row while the old per-state
/// query typed it as always present. A `spending` row carries one by the
/// view's own definition, so the absent case is not reachable through a
/// healthy profile — which is exactly why it is said out loud rather than
/// rendered as `0 charged`, a number that would read as a fact.
fn in_flight_line(c: &eidola_app_core::CredentialLifecycleInfo) -> String {
    match c.spend_amount {
        Some(amount) => format!("{}: {} credits, {} charged", c.nonce, c.credits, amount),
        None => format!("{}: {} credits, charge not recorded", c.nonce, c.credits),
    }
}

/// What `eidola wallet credentials recover` prints: the holds it settled and
/// those still in flight, then the conversions whose lost answer arrived and
/// those still unanswered. `issuances` is `None` when another process answers
/// for the profile and asks for those itself.
fn recovery_report(
    spends: &[String],
    still_spending: usize,
    issuances: Option<&eidola_app_core::IssuanceRecovery>,
) -> Vec<String> {
    let mut lines = Vec::new();
    if spends.is_empty() && still_spending == 0 {
        lines.push("no in-flight credentials".to_string());
    }
    if !spends.is_empty() {
        lines.push(format!(
            "recovered {} in-flight credential(s):",
            spends.len()
        ));
        lines.extend(spends.iter().map(|nonce| format!("  {nonce}")));
    }
    if still_spending > 0 {
        lines.push(format!(
            "{still_spending} credential(s) still in flight: the request may still be running, \
             or the server could not be reached; try again later"
        ));
    }
    match issuances {
        None => lines.push(
            "conversions awaiting an answer are asked for again by the running Eidola".to_string(),
        ),
        Some(issuances) => {
            if !issuances.recovered.is_empty() {
                lines.push(format!(
                    "recovered {} converted credential(s) whose answer had been lost:",
                    issuances.recovered.len()
                ));
                lines.extend(issuances.recovered.iter().map(|nonce| format!("  {nonce}")));
            }
            if issuances.waiting > 0 {
                lines.push(format!(
                    "{} conversion(s) too recent to ask for again; try again in ten minutes",
                    issuances.waiting
                ));
            }
            if issuances.unresolved > 0 {
                lines.push(format!(
                    "{} conversion(s) still unanswered; try again later",
                    issuances.unresolved
                ));
            }
            if issuances.recovered.is_empty() && issuances.waiting + issuances.unresolved == 0 {
                lines.push("no conversions awaiting an answer".to_string());
            }
        }
    }
    lines
}

/// Human-readable relative expiry for balance pools (`expires_at` is epoch
/// milliseconds). Mirrors the GUI's humanized expiry rather than printing a
/// raw timestamp.
fn format_expiry(expires_at_ms: i64) -> String {
    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0);
    let days = (expires_at_ms - now_ms) / 86_400_000;
    if expires_at_ms <= now_ms {
        "expired".to_string()
    } else if days == 0 {
        "expires today".to_string()
    } else if days == 1 {
        "expires tomorrow".to_string()
    } else {
        format!("expires in {days}d")
    }
}

/// How long ago `at_ms` (epoch milliseconds) was, roughly.
fn fetched_ago(at_ms: i64) -> String {
    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0);
    let minutes = (now_ms - at_ms).max(0) / 60_000;
    match minutes {
        0 => "just now".to_string(),
        m if m < 60 => format!("{m} min ago"),
        m if m < 48 * 60 => format!("{} h ago", m / 60),
        m => format!("{} days ago", m / (24 * 60)),
    }
}

/// Human-readable byte size (GB/MB) for model listings.
fn fmt_size(bytes: u64) -> String {
    if bytes >= 1_000_000_000 {
        format!("{:.2} GB", bytes as f64 / 1e9)
    } else {
        format!("{:.0} MB", bytes as f64 / 1e6)
    }
}

/// One live engine the models table above did not speak for.
#[derive(Debug, PartialEq, Eq)]
struct UnlistedEngine {
    /// The `<slug>@<backend>` selection id — also the `model unload` argument.
    id: String,
    port: u16,
    /// False while the engine is still warming.
    ready: bool,
    /// No added model whose file is present carries this id: the model was
    /// forgotten or its file went away while the subprocess kept its port and
    /// its memory.
    orphaned: bool,
}

impl UnlistedEngine {
    fn line(&self) -> String {
        format!(
            "{:<40} {} (127.0.0.1:{}){}",
            self.id,
            if self.ready { "loaded" } else { "loading" },
            self.port,
            if self.orphaned {
                " — model or file missing"
            } else {
                ""
            }
        )
    }
}

/// The status cell `eidola model list` prints for one scanned row.
///
/// The reconciliation lives *inside* the renderer rather than beside it, so
/// there is no way to render a cell that skipped it — which is the shape of
/// the defect this cures: the authoritative answer was in the same response
/// and the table printed the other one.
fn status_cell(
    row: &eidola_app_core::LocalModelInfo,
    running: &[eidola_app_core::RunningEngine],
) -> String {
    use eidola_app_core::LocalModelStatus;
    match reconciled_status(row, running) {
        LocalModelStatus::Downloading { received, total } => match total {
            Some(t) if t > 0 => format!("downloading {}%", received * 100 / t),
            _ => "downloading".to_string(),
        },
        LocalModelStatus::Hashing { hashed, total } => match total {
            0 => "hashing".to_string(),
            t => format!("hashing {}%", hashed * 100 / t),
        },
        LocalModelStatus::Available => "available".into(),
        LocalModelStatus::Loading => "loading".into(),
        LocalModelStatus::Loaded { port, pinned, .. } => format!(
            "loaded (127.0.0.1:{port}{})",
            if pinned { ", pinned" } else { "" }
        ),
    }
}

/// The status to print for one scanned row, reconciled against the registry.
///
/// **The registry wins, and not as a matter of preference.** A row's
/// `Loaded`/`Loading` comes from the very same engine map
/// [`eidola_app_core::AppCore::running_engines`] reports: the snapshot takes
/// that lock once per row, and the registry is read after the whole snapshot,
/// so where the two disagree the registry is simply the later read of one
/// map. A row claiming an engine the registry no longer carries is
/// describing a subprocess that has since exited or been unloaded — and
/// printing it as running would have the table contradict, in the same
/// payload, the authority [`unaccounted_engines`] below already treats as
/// final.
///
/// A row the registry *does* carry takes its details from that later read too,
/// so a port or a pin that moved is not printed stale.
///
/// **It settles the question in both directions**, because the later read is
/// the later read whichever way the two disagree. A row the snapshot read as
/// `Available` whose id the registry *does* carry is describing a moment
/// before an engine started — another connection can load one between the
/// snapshot's per-row peek and the registry read, and in client mode the app
/// answering has a long-lived registry and other callers to do it.
/// Left alone, that row printed `available` while [`unaccounted_engines`]
/// printed the very same id as running, two lines apart in one payload.
///
/// **Only a `Downloading` or `Hashing` row is left alone.** An engine for its
/// id is a real pair — re-downloading a slug whose engine is still up, or
/// verifying a model while it serves — and promoting it would hide the work
/// the row exists to report. That engine earns its own line below instead,
/// which is the other direction of the same reconciliation.
fn reconciled_status(
    row: &eidola_app_core::LocalModelInfo,
    running: &[eidola_app_core::RunningEngine],
) -> eidola_app_core::LocalModelStatus {
    use eidola_app_core::LocalModelStatus;
    if matches!(
        row.status,
        LocalModelStatus::Downloading { .. } | LocalModelStatus::Hashing { .. }
    ) {
        return row.status.clone();
    }
    match running.iter().find(|e| e.id == row.id) {
        Some(e) if e.ready => LocalModelStatus::Loaded {
            port: e.port,
            context_tokens: e.context_tokens,
            pinned: e.pinned,
        },
        Some(_) => LocalModelStatus::Loading,
        // The engine is gone; the file on disk is what is left of it.
        None => LocalModelStatus::Available,
    }
}

/// Which running engines `eidola model list` must name for itself.
///
/// **Membership comes from the registry; the snapshot only decorates.**
/// [`AppCore::running_engines`] is the in-process truth, while
/// [`AppCore::local_models_state`] is built from the added models' rows and
/// consults the registry only to decorate a row it already has — so an
/// engine whose model was forgotten, or whose file went missing, under it is
/// absent from the table (or present without a file) while it still holds a
/// port and gigabytes of RAM. The table alone therefore claims less is
/// running than actually is.
///
/// An engine is dropped here only when the printed table already said it is
/// up — and *printed* is the operative word: the test is
/// [`reconciled_status`], the very status the row will carry, not the raw
/// scan status underneath it. Asking the scan instead would put a row that
/// this payload promotes to `loaded` back in this section as well, saying the
/// same thing twice in two voices. Everything else earns a line — including
/// a `Downloading` or `Hashing` row's engine, which no printed row speaks for.
///
/// `orphaned` is the stronger claim and is made only on the stronger
/// evidence: **no added model whose file is present** carries this id. Row
/// *existence* is not that evidence — the snapshot synthesizes rows for an
/// in-flight download and for a standing failure, neither of which has a
/// file, so a re-download of the very slug whose file was deleted under a
/// running engine would otherwise talk the flag away at exactly the moment
/// it is true ([`eidola_app_core::LocalModelInfo::on_disk`]). An engine that
/// is merely absent from the printed table is listed without the flag.
///
/// Ordering follows `running`, which app-core sorts by id.
fn unaccounted_engines(
    running: &[eidola_app_core::RunningEngine],
    state: &eidola_app_core::LocalModelsState,
) -> Vec<UnlistedEngine> {
    running
        .iter()
        .filter_map(|engine| {
            let listed = state.models.iter().find(|m| m.id == engine.id && m.on_disk);
            let spoken_for = listed.is_some_and(|m| {
                matches!(
                    reconciled_status(m, running),
                    eidola_app_core::LocalModelStatus::Loaded { .. }
                        | eidola_app_core::LocalModelStatus::Loading
                )
            });
            if spoken_for {
                return None;
            }
            Some(UnlistedEngine {
                id: engine.id.clone(),
                port: engine.port,
                ready: engine.ready,
                orphaned: listed.is_none(),
            })
        })
        .collect()
}

/// What `model list` says under a row whose file is not the accepted one,
/// or which is not an added model with a file at all.
fn integrity_line(row: &eidola_app_core::LocalModelInfo) -> Option<String> {
    use eidola_app_core::LocalModelIntegrity;
    match row.integrity.as_ref()? {
        LocalModelIntegrity::Intact => None,
        LocalModelIntegrity::Unverified => Some(
            "file touched since it was hashed — the next load (or `eidola model verify`) \
             rehashes it"
                .to_string(),
        ),
        LocalModelIntegrity::Changed { found_sha256 } => Some(format!(
            "CHANGED: the file is now sha256:{found_sha256}, not the accepted sha256:{} — \
             `eidola model accept {}` to use it",
            row.sha256.as_deref().unwrap_or("?"),
            row.id
        )),
        LocalModelIntegrity::Missing => Some(format!(
            "MISSING: nothing is at {}",
            row.path.as_deref().unwrap_or("its path")
        )),
    }
}

/// What `eidola model scan` prints: one line per model found, the name `add`
/// takes, and under it where it is and what it is.
fn scan_lines(found: &[eidola_app_core::DetectedLocalModel]) -> Vec<String> {
    let mut out = Vec::new();
    for d in found {
        out.push(format!(
            "{:<14} {:<48} {:>9}  {}",
            d.spec.source.as_str(),
            add_name(d),
            fmt_size(d.size_bytes),
            match &d.added_as {
                Some(id) => format!("added as {id}"),
                None => "not added".to_string(),
            }
        ));
        let what: Vec<&str> = [
            Some(d.display_name.as_str()),
            d.architecture.as_deref(),
            d.quantization.as_deref(),
        ]
        .into_iter()
        .flatten()
        .collect();
        out.push(format!("    {} — {}", what.join(", "), d.path));
    }
    out
}

/// The name `eidola model add` takes for a detected model: what its source
/// calls it, or its path for a file only a folder walk could name.
fn add_name(d: &eidola_app_core::DetectedLocalModel) -> String {
    use eidola_app_core::LocalModelSource;
    match d.spec.source {
        LocalModelSource::Ollama | LocalModelSource::HuggingFace => d.spec.locator.clone(),
        _ => d.path.clone(),
    }
}

/// The detected model `eidola model add <arg>` names: by the name its source
/// calls it, its locator, or its path (`as_path`, the argument resolved
/// against this directory when it is a file). `Ok(None)` when nothing
/// matches; `Err` when several do.
fn choose_detected<'a>(
    found: &'a [eidola_app_core::DetectedLocalModel],
    arg: &str,
    as_path: Option<&std::path::Path>,
) -> Result<Option<&'a eidola_app_core::DetectedLocalModel>, String> {
    let canonical = |p: &std::path::Path| std::fs::canonicalize(p).unwrap_or(p.to_path_buf());
    let wanted = as_path.map(canonical);
    let matches: Vec<&eidola_app_core::DetectedLocalModel> = found
        .iter()
        .filter(|d| {
            d.spec.locator == arg
                || add_name(d) == arg
                || wanted
                    .as_ref()
                    .is_some_and(|w| canonical(std::path::Path::new(&d.path)) == *w)
        })
        .collect();
    match matches.as_slice() {
        [] => Ok(None),
        [one] => Ok(Some(one)),
        several => Err(format!(
            "`{arg}` names {} models — add one by its path: {}",
            several.len(),
            several
                .iter()
                .map(|d| d.path.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        )),
    }
}

/// Print one `update check` outcome — the same five states the GUI's
/// Updates window renders, sharing the core types.
/// The line that says whose build an update verdict is about.
///
/// `checked_by` is the answering app's version in client mode and `None`
/// embedded. The verdict is a comparison against the *running* build — its
/// version and the claim expectations compiled into it — so in client mode it
/// is the app's answer, not this `eidola`'s, and that is said every time.
///
/// **Matching versions are not a matching build.** A version names a release;
/// two binaries built from different commits report the same one, as every
/// commit between two version bumps does. Their expected claims and their
/// embedded trust roots can differ regardless, which is exactly what the
/// verdict is computed from — so suppressing the note when the numbers agree
/// would present the app's answer as one this build had reached, on the
/// strength of a number that does not say so.
fn update_check_attribution(checked_by: Option<&str>) -> Option<String> {
    let theirs = checked_by?;
    let ours = env!("CARGO_PKG_VERSION");
    Some(format!(
        "note: the running Eidola ({theirs}) ran this check, so the verdict below \
         is about its build and its expected claims, not this `eidola`'s ({ours}) \
         — a version names a release, not a build, so matching numbers are not \
         proof of a matching answer"
    ))
}

fn print_update_check(
    snapshot: &eidola_app_core::updates::UpdateCheckSnapshot,
    checked_by: Option<&str>,
) {
    use eidola_app_core::updates::UpdateCheckResult;

    // Whichever build ran the check is the one "up to date" is about.
    let installed = checked_by.unwrap_or(env!("CARGO_PKG_VERSION"));
    match &snapshot.result {
        UpdateCheckResult::UpToDate { latest_version } => {
            println!("Eidola {installed} is up to date.");
            match latest_version {
                Some(v) => println!("latest release: v{v}"),
                None => println!("no release is marked latest yet"),
            }
        }
        UpdateCheckResult::UpdateAvailable { release } => {
            print_skipped_versions(&release.skipped_versions, release.checkpoint);
            println!(
                "Eidola v{} is available — verified against this build's trust root.",
                release.version
            );
            if release.claims_accepted {
                println!(
                    "(its claims differ from this build's expectations; you previously chose \
                     to treat it as an update)"
                );
            }
            if let Some(review) = &release.review {
                print_release_review(review);
            }
            for attestant in &release.attestants {
                println!(
                    "  statement from {} ({}) — https://search.sigstore.dev/?logIndex={}",
                    terminal::out(&attestant.name),
                    terminal::out(&attestant.jurisdiction),
                    attestant.rekor_log_index
                );
            }
            println!(
                "  manifest signed by {} — https://search.sigstore.dev/?logIndex={}",
                release.ci_identity, release.rekor_log_index
            );
            if let Some(url) = &release.release_url {
                println!("  release:     {url}");
            }
        }
        UpdateCheckResult::Unverifiable {
            version,
            tag,
            reason,
            review,
        } => {
            if review.is_some() {
                eprintln!(
                    "SELF-UPDATE BLOCKED — too few complete attestations for v{}.",
                    terminal::err(version)
                );
                for line in reason.lines() {
                    eprintln!("  {}", terminal::err(line));
                }
                return;
            }
            eprintln!(
                "SECURITY WARNING: release v{} ({}) could not be verified.",
                terminal::err(version),
                terminal::err(tag)
            );
            eprintln!();
            eprintln!("  {}", terminal::err(reason));
            eprintln!();
            eprintln!(
                "This may be a fake release or a compromised update channel. Do not download \
                 or install it. This warning persists until a later check finds a verifiable \
                 latest release."
            );
        }
        UpdateCheckResult::ClaimsChanged {
            release,
            comparison,
        } => {
            print_skipped_versions(&release.skipped_versions, release.checkpoint);
            println!(
                "Release v{} verified cryptographically, but its attested claims differ \
                 from what this build expects.",
                release.version
            );
            println!();
            if let Some(review) = &release.review {
                print_release_review(review);
            }
            let structural = comparison
                .deltas
                .iter()
                .filter(|d| !d.key.starts_with("unaffirmed/"));
            if structural.clone().next().is_some() {
                println!("  {:<40} {:<44} attested", "claim", "expected");
            }
            for delta in structural {
                println!(
                    "  {:<40} {:<44} {}",
                    terminal::out(&delta.key),
                    terminal::out(delta.expected.as_deref().unwrap_or("—")),
                    terminal::out(delta.attested.as_deref().unwrap_or("—")),
                );
            }
            println!();
            println!(
                "{} of {} expected manifest claims match. This release is NOT treated as an update \
                 until you explicitly accept the change in the app's Updates window \
                 (Eidola menu → Check for Updates…).",
                comparison.expected.len().saturating_sub(
                    comparison
                        .deltas
                        .iter()
                        .filter(|d| d.expected.is_some() && !d.key.starts_with("unaffirmed/"))
                        .count()
                ),
                comparison.expected.len(),
            );
        }
        UpdateCheckResult::CheckFailed { message, .. } => {
            println!("Couldn't check for updates (offline?).");
            println!("  {}", terminal::out(message));
        }
    }
}

fn print_skipped_versions(versions: &[String], checkpoint: bool) {
    if !versions.is_empty() {
        println!("Verified versions skipped: {}", versions.join(", "));
    }
    if checkpoint {
        println!("Install this version before continuing to newer releases.");
    }
}

fn print_release_review(review: &eidola_app_core::updates::ReleaseReview) {
    println!(
        "  {} complete attestations ({} required), {} transition signatures.",
        review.complete(),
        review.required,
        review.release_signers.len()
    );
    for att in &review.attestations {
        for claim in &att.unaffirmed {
            println!(
                "  WARNING — key {} did not affirm {}",
                att.fingerprint_hex,
                terminal::out(&claim.claim_id)
            );
            if let Some(reason) = &claim.note {
                println!("    Signed note");
                for line in reason.lines() {
                    println!("      {}", terminal::out(line));
                }
            } else {
                println!("    No note provided.");
            }
        }
    }
    println!("  Signed release notes");
    for line in review.notes.lines() {
        println!("    {}", terminal::out(line));
    }
}

fn print_release_summary(s: &eidola_app_core::updater::ReleaseSummary) {
    print_skipped_versions(&s.skipped_versions, s.checkpoint);
    println!("=== New release available ===");
    println!();
    if let Some(review) = &s.review {
        print_release_review(review);
    }
    println!("  version:    {}", s.version);
    println!("  tag:        {}", s.git_tag);
    println!("  git_commit: {}", s.git_commit);
    println!("  released:   {}", s.released_at);
    if let Some(prev) = &s.previous_release {
        println!("  previous:   {} ({})", prev.version, prev.git_commit);
    }
    println!();
    println!(
        "=== Verified human attestations ({} total) ===",
        s.attestations.len()
    );
    for att in &s.attestations {
        println!();
        println!("  attestant: {} <{}>", att.attestant_name, att.attestant_id);
        println!("    jurisdiction:   {}", att.jurisdiction);
        println!("    key fingerprint: sha256:{}", att.fingerprint_hex);
        println!(
            "    rekor entry:    https://search.sigstore.dev/?logIndex={}",
            att.rekor_log_index
        );
        println!("    attested at:    {}", att.attested_at);
        println!();
        println!("  preamble:");
        print_indented(&att.attestant_statement, 4);
        println!();
        println!("  claims:");
        for claim in &att.claims {
            println!("    {}:", claim.claim_id);
            print_indented(&claim.statement, 6);
        }
    }
    println!();
    println!(
        "All cryptographic verification stages passed: CI Sigstore bundle, every human \
         signature + Rekor inclusion, and every signed claim matches its pinned template."
    );
    println!();
    println!(
        "Install is not yet implemented (deferred to step 5). When it lands you'll review \
         the prose above, then approve the install."
    );
}

fn print_indented(text: &str, indent: usize) {
    let pad = " ".repeat(indent);
    // Word-wrap at ~76 columns minus the indent so the output stays
    // readable in a terminal. Falls back gracefully on words longer than
    // the wrap width.
    let wrap = 76usize.saturating_sub(indent);
    for paragraph in text.split('\n') {
        let mut line = String::new();
        for word in paragraph.split_whitespace() {
            if !line.is_empty() && line.len() + 1 + word.len() > wrap {
                println!("{pad}{line}");
                line.clear();
            }
            if !line.is_empty() {
                line.push(' ');
            }
            line.push_str(word);
        }
        if !line.is_empty() {
            println!("{pad}{line}");
        }
    }
}

/// Writes a chat turn's stream as it arrives: answer text to `out`, reasoning
/// to `err` (dim and prefixed with "thinking: " on a terminal), so a piped
/// stdout captures only the answer.
///
/// Both are model text, so each goes through [`terminal::inert`] when its
/// stream is a terminal; the dim/reset styling is written around it.
struct ChatPrinter<O, E> {
    out: O,
    err: E,
    out_tty: bool,
    err_tty: bool,
    in_reasoning: bool,
}

impl<O: Write, E: Write> ChatPrinter<O, E> {
    fn new(out: O, err: E, out_tty: bool, err_tty: bool) -> Self {
        Self {
            out,
            err,
            out_tty,
            err_tty,
            in_reasoning: false,
        }
    }

    fn event(&mut self, event: ChatStreamEvent) {
        match event {
            ChatStreamEvent::ContentDelta(text) => {
                if self.in_reasoning {
                    let _ = writeln!(self.err);
                    if self.err_tty {
                        let _ = write!(self.err, "\x1b[0m");
                    }
                    self.in_reasoning = false;
                }
                let shown = if self.out_tty {
                    terminal::inert(&text)
                } else {
                    std::borrow::Cow::Borrowed(text.as_str())
                };
                let _ = self.out.write_all(shown.as_bytes());
                let _ = self.out.flush();
            }
            ChatStreamEvent::ReasoningDelta(text) => {
                if !self.in_reasoning {
                    if self.err_tty {
                        let _ = write!(self.err, "\x1b[2mthinking: ");
                    } else {
                        let _ = write!(self.err, "thinking: ");
                    }
                    self.in_reasoning = true;
                }
                let shown = if self.err_tty {
                    terminal::inert(&text)
                } else {
                    std::borrow::Cow::Borrowed(text.as_str())
                };
                let _ = self.err.write_all(shown.as_bytes());
                let _ = self.err.flush();
            }
        }
    }

    fn finish(&mut self) {
        if self.in_reasoning && self.err_tty {
            let _ = write!(self.err, "\x1b[0m");
        }
        let _ = writeln!(self.out);
    }
}

/// Say where the account stands with the terms gate, when that is anything
/// other than settled.
///
/// This is the **only** place the user is told, and today the CLI is the only
/// surface that tells them at all, so the wording carries the whole remedy:
/// name what is outstanding, and name the command that clears it. Silence is
/// reserved for [`TermsAcceptance::Complete`] — "could not check" gets a
/// sentence of its own, because a reader who is told nothing reasonably
/// concludes there is nothing to do.
/// What a finished `eidola chat` says on **stderr**, once the answer itself has
/// gone to stdout: the run's metadata, and — ahead of it — the one thing about
/// the answer the answer cannot say for itself.
///
/// **A turn stopped at the model's length allowance is a successful turn with
/// an unfinished answer in it**, and every other signal reads like an ordinary
/// success: the exit code is 0, the usage is honest, the text ends on a line
/// like any other. Only `ChatResult::truncated` separates a model that was
/// finished from a ceiling that bound it, so without this a reader — or a
/// script keeping stdout — takes a mid-sentence answer for a whole one. It
/// leads because it is about the text just printed, not about the run, and it
/// is a `warning:` rather than an error because nothing failed and the partial
/// answer is real.
///
/// **A declined turn is the same shape with even less to go on**: the agent saw
/// the context and chose to bow out, so there is no answer at all — stdout is
/// empty under a full, ordinary footer, which is exactly what a model that
/// emitted nothing looks like. `ChatResult::declined` is the only thing that
/// tells the two apart, and it says so first, ahead of anything about text that
/// was never written. It is a `note:` rather than a `warning:`: nothing went
/// wrong and nothing is degraded — the decline is the turn working as intended,
/// and the only defect was never saying so. The stated reason is commentary an
/// agent may omit, so its absence is reported as an absence rather than left to
/// read as a missing sentence.
///
/// Pure, so what a finished turn says is assertable without taking one. It
/// writes nothing itself for the same reason the streaming printer splits the
/// streams: **stdout is the answer and nothing else.**
fn chat_summary(result: &eidola_app_core::ChatResult) -> String {
    let mut out = String::new();
    if let Some(declined) = &result.declined {
        out.push_str("note: the agent declined this turn, so there is no answer above");
        if declined.reason.is_empty() {
            out.push_str(" — it gave no reason\n");
        } else {
            out.push_str(&format!(" — it said: {}\n", declined.reason));
        }
    }
    if result.truncated {
        // Where the answer can be continued the warning names the command that
        // does it, with the post it acts on — the one id this run has that the
        // reader could not otherwise find. `continuable` is the door's own
        // verdict, so the command named is never one that would be refused.
        match result
            .response_action_id
            .as_deref()
            .filter(|_| result.continuable)
        {
            Some(post) => out.push_str(&format!(
                "warning: this answer stopped at the model's length limit, not because the \
                 model was done — continue it from where it stopped with `eidola chat \
                 --continue {post}`\n"
            )),
            None => out.push_str(
                "warning: this answer stopped at the model's length limit, not because the \
                 model was done — ask for a shorter answer\n",
            ),
        }
    }
    // The output's reasoning share, where the backend reported one.
    let reasoning = match result.reasoning_tokens {
        Some(n) if n > 0 => format!(" ({n} reasoning)"),
        _ => String::new(),
    };
    out.push_str(&format!(
        "---\nspace: {}  model: {}  tokens: {}/{}{reasoning}  credits: {}",
        result.space_id,
        result.model,
        result.input_tokens.unwrap_or(0),
        result.output_tokens.unwrap_or(0),
        result.credits_charged,
    ));
    out
}

/// The steps of `eidola account create` inside its account setup: the terms
/// read, the consent, the creation. `Some(code)` is the exit the command ends
/// with (after the setup is left).
async fn create_account_steps(
    core: &eidola_app_core::AppCore,
    backend: &str,
    accept_terms: bool,
) -> Result<Option<i32>, AppError> {
    // Consent is captured here, not in app-core: creating an
    // account records acceptance of the terms/privacy versions,
    // so the documents must be surfaced first. This exact
    // snapshot is then what `account_create` submits.
    let docs = core.current_terms(backend).await?;
    let consent = CreateConsent::decide(!docs.is_empty(), accept_terms);
    if consent.displays() {
        // **Printed on every path that submits.** `--accept-terms`
        // skips the second invocation, never the display: the flag
        // claims agreement to these documents, and it could not
        // claim it about text this run never showed. Fetching once
        // and printing what is submitted also closes the rerun
        // race — read version 1, rerun with the flag after version
        // 2 is published, and version 2 is what gets printed.
        eprintln!("creating an account means agreeing to:");
        for line in terms_lines(&docs) {
            eprintln!("{}", terminal::err(line));
        }
    }
    if !consent.creates() {
        eprintln!("re-run with --accept-terms to agree and create the account");
        return Ok(Some(2));
    }
    let result = match core.account_create(backend, docs).await {
        Ok(result) => result,
        // The server kept only the secret's hash: this is the one
        // chance to see it. Print it where the person is looking,
        // with the command that links it once the profile is fixed.
        Err(AppError::AccountNotSaved { account, reason }) => {
            eprintln!("the account was created, but this profile could not save it: {reason}");
            eprintln!("this is the only copy of its secret; save both lines now:");
            eprintln!("id: {}", account.account_id);
            eprintln!("secret: {}", account.secret.expose());
            eprintln!(
                "once the profile is fixed, link it with: eidola account configure --id <id> --secret <secret>"
            );
            if let Some(file) = &account.recovery_file {
                eprintln!(
                    "a copy is also in {} (owner-only); delete it once the account is linked",
                    file.display()
                );
            }
            report_terms_standing(&account.terms);
            return Ok(Some(1));
        }
        Err(e) => return Err(e),
    };
    println!("account created");
    println!("id: {}", result.id);
    println!("created_at: {}", result.created_at);
    report_terms_standing(&result.terms);
    Ok(None)
}

fn report_terms_standing(standing: &TermsAcceptance) {
    match standing {
        TermsAcceptance::Complete => {}
        TermsAcceptance::Outstanding { documents } => {
            eprintln!(
                "warning: this account still needs to accept {} — run \
                 `eidola account accept-terms` to review and accept it; \
                 purchases are refused until then",
                terminal::err(documents.join(" and "))
            );
        }
        TermsAcceptance::Unknown { error } => {
            eprintln!(
                "warning: could not confirm this account's terms acceptance ({}) — \
                 run `eidola account accept-terms` if a purchase is refused",
                terminal::err(error)
            );
        }
    }
}

/// The status line for documents the account has not accepted at their
/// current versions, naming the command that accepts them; `None` when
/// nothing is outstanding. The names come from the server.
fn terms_outstanding_line(documents: &[String], backend: Option<&str>) -> Option<String> {
    if documents.is_empty() {
        return None;
    }
    Some(format!(
        "terms: acceptance required for {} — conversions and purchases are refused until \
         `{}`",
        terminal::out(documents.join(" and ")),
        accept_terms_command(backend)
    ))
}

/// The status lines for documents with a newer version the account does not
/// have to accept yet: one per document with the day it is required from,
/// then the command that accepts them early. Empty when there are none.
fn terms_upcoming_lines(upcoming: &[UpcomingTerms], backend: Option<&str>) -> Vec<String> {
    let mut lines: Vec<String> = upcoming
        .iter()
        .map(|t| {
            format!(
                "terms: {} changed (v{}) — acceptance required from {}",
                terminal::out(t.document.as_str()),
                t.version,
                t.required_date()
            )
        })
        .collect();
    if !lines.is_empty() {
        lines.push(format!(
            "  nothing is refused before then; review and accept any time with `{}`",
            accept_terms_command(backend)
        ));
    }
    lines
}

/// The command that accepts the current documents for `backend`'s account.
fn accept_terms_command(backend: Option<&str>) -> String {
    let flag = backend
        .map(|b| format!(" --backend {b}"))
        .unwrap_or_default();
    format!("eidola account{flag} accept-terms")
}

/// One line per document: what it is, which version, where to read it, and
/// the hash of the exact text. **Every path that submits a snapshot renders it
/// through this first** — see [`CreateConsent`].
fn terms_lines(documents: &[TermsDocument]) -> impl Iterator<Item = String> + '_ {
    documents.iter().map(|d| {
        format!(
            "  {} v{} — {} (sha256 {})",
            d.document, d.version, d.url, d.sha256
        )
    })
}

/// What `account create` does about consent, decided from the fetched
/// snapshot and `--accept-terms`.
///
/// It exists as a decision rather than a chain of conditions so the rule it
/// enforces is checkable: **no outcome creates an account against documents
/// this invocation did not print.** The flag governs whether a *second*
/// invocation is needed, never whether the documents are shown — a claim of
/// agreement cannot be made about text the reader was given no chance to see,
/// and it was that coupling (`!docs.is_empty() && !accept_terms` gating the
/// print) that let `--accept-terms` submit an unprinted version.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CreateConsent {
    /// The server runs no acceptance gate: nothing to show, nothing recorded.
    Nothing,
    /// Show the documents and stop — agreement has not been given yet.
    ShowThenStop,
    /// Show the documents and create the account against them.
    ShowThenCreate,
}

impl CreateConsent {
    fn decide(has_documents: bool, accept_terms: bool) -> Self {
        match (has_documents, accept_terms) {
            (false, _) => Self::Nothing,
            (true, false) => Self::ShowThenStop,
            (true, true) => Self::ShowThenCreate,
        }
    }

    /// Whether the documents are put in front of the reader.
    fn displays(self) -> bool {
        matches!(self, Self::ShowThenStop | Self::ShowThenCreate)
    }

    /// Whether the account is created — and so whether the snapshot is
    /// submitted as accepted.
    fn creates(self) -> bool {
        matches!(self, Self::Nothing | Self::ShowThenCreate)
    }
}

/// A backend's transport for `eidola backend list`: its setting, and what a
/// `default` resolves to now.
fn transport_line(b: &eidola_app_core::BackendInfo) -> String {
    match &b.transport {
        eidola_app_core::TransportSetting::Default => {
            format!("default ({})", b.resolved_transport)
        }
        setting => setting.to_string(),
    }
}

/// The SOCKS pool in one line, for `eidola backend list`.
fn socks_pool_line(pool: &eidola_app_core::SocksPoolInfo) -> String {
    let count = match pool.proxies.len() {
        0 => "no proxies: every request over it fails (see `eidola transport socks`)".to_string(),
        1 => "1 proxy".to_string(),
        n => format!("{n} proxies"),
    };
    match &pool.preset {
        Some(preset) => format!("{count}, from {}", preset_line(preset)),
        None => count,
    }
}

/// A provider list as `mullvad (se, nl)`.
fn preset_line(preset: &eidola_app_core::SocksPreset) -> String {
    if preset.countries.is_empty() {
        format!("{}'s list", preset.provider)
    } else {
        format!(
            "{}'s list ({})",
            preset.provider,
            preset.countries.join(", ")
        )
    }
}

/// `eidola transport socks …`.
async fn socks_command(session: &Session, command: SocksCommand) -> Result<(), Failure> {
    let endpoint = |s: &str| eidola_app_core::SocksEndpoint::parse(s);
    match command {
        SocksCommand::List => {
            let pool = session.call(verb::SocksPool {}).await?;
            if pool.proxies.is_empty() {
                println!("The SOCKS pool has no proxies.");
            }
            for proxy in &pool.proxies {
                let auth = match &proxy.username {
                    Some(user) => format!("credentials of its own ({user})"),
                    None => "fresh credentials per isolation group, or none".to_string(),
                };
                let from = match proxy.provider {
                    Some(provider) => format!(", from {provider}'s list"),
                    None => String::new(),
                };
                println!("  {}  {auth}{from}", proxy.endpoint);
            }
            if let Some(preset) = &pool.preset {
                let when = pool
                    .refreshed_at
                    .map(|ms| format!(", fetched {}", fetched_ago(ms)))
                    .unwrap_or_default();
                println!("filled from {}{when}", preset_line(preset));
            }
            Ok(())
        }
        SocksCommand::Add {
            endpoint: spec,
            username,
            password,
        } => {
            let endpoint = endpoint(&spec)?;
            let credentials = match (username, password) {
                (Some(username), Some(password)) => {
                    Some(eidola_app_core::SocksCredentials { username, password })
                }
                _ => None,
            };
            session
                .call(verb::SocksAdd {
                    endpoint: endpoint.clone(),
                    credentials,
                })
                .await?;
            println!("added {endpoint} to the SOCKS pool");
            Ok(())
        }
        SocksCommand::Remove { endpoint: spec } => {
            let endpoint = endpoint(&spec)?;
            session
                .call(verb::SocksRemove {
                    endpoint: endpoint.clone(),
                })
                .await?;
            println!("removed {endpoint} from the SOCKS pool");
            Ok(())
        }
        SocksCommand::Preset {
            provider,
            countries,
        } => {
            let preset = match provider {
                SocksPresetArg::Mullvad => Some(eidola_app_core::SocksPreset {
                    provider: eidola_app_core::SocksProvider::Mullvad,
                    countries,
                }),
                SocksPresetArg::None => None,
            };
            session.call(verb::SocksSetPreset { preset }).await?;
            let pool = session.call(verb::SocksPool {}).await?;
            println!("SOCKS pool: {}", socks_pool_line(&pool));
            Ok(())
        }
        SocksCommand::Refresh => {
            session.call(verb::SocksRefresh {}).await?;
            let pool = session.call(verb::SocksPool {}).await?;
            println!("SOCKS pool: {}", socks_pool_line(&pool));
            Ok(())
        }
    }
}

/// One line of Tor's status, for `eidola backend list`.
fn tor_state_line(state: &eidola_app_core::TorState) -> String {
    use eidola_app_core::TorState as S;
    match state {
        S::Off => "off".into(),
        S::NotStarted => "not started (it starts with the first request)".into(),
        S::Bootstrapping { percent } => format!("starting ({percent}%)"),
        S::Ready => "ready".into(),
        S::Blocked {
            reason,
            percent,
            message,
        } => format!("blocked at {percent}% ({reason:?}): {message}"),
        S::Failed { message } => format!("failed to start: {message}"),
        S::UpdateRequired => {
            "the Tor network no longer supports this version; update Eidola to use Tor".into()
        }
        other => format!("{other:?}"),
    }
}

/// `eidola configure`'s trust-bundle options.
struct ConfigureTrust {
    base_url: Option<String>,
    hardware_root_ca: Option<String>,
    hardware_intermediate_ca: Option<String>,
    trust_measurement: Option<String>,
    trust_pin: Option<String>,
    untrust_measurement: Option<String>,
    clear_trusted_measurements: bool,
    clear_base_url: bool,
    clear_hardware_root_ca: bool,
    clear_hardware_intermediate_ca: bool,
    domain_separator: Option<String>,
    clear_domain_separator: bool,
}

/// Write `eidola configure`'s trust-bundle options to Eidola backend
/// `backend`'s row, and its domain separator beside it.
async fn configure_trust(
    core: &eidola_app_core::AppCore,
    backend: &str,
    options: ConfigureTrust,
) -> Result<(), Failure> {
    let ConfigureTrust {
        base_url,
        hardware_root_ca,
        hardware_intermediate_ca,
        trust_measurement,
        trust_pin,
        untrust_measurement,
        clear_trusted_measurements,
        clear_base_url,
        clear_hardware_root_ca,
        clear_hardware_intermediate_ca,
        domain_separator,
        clear_domain_separator,
    } = options;
    // ── Resolve and validate every input before applying any of
    // them. `configure` writes the trust bundle one column at a
    // time, so a late parse failure used to leave the client
    // half-redirected — base URL committed, measurement rejected,
    // exit 1. Every input-shaped failure now happens here, before
    // the first write. (`--base-url` is validated by its own setter,
    // which is the first write, so an invalid URL still commits
    // nothing.) What this does not cover is a *write* failing
    // mid-sequence — a local DB error, not an input shape.
    let root_ca_pem = read_ca_pem(hardware_root_ca.as_deref(), "hardware_root_ca")?;
    let intermediate_ca_pem = read_ca_pem(
        hardware_intermediate_ca.as_deref(),
        "hardware_intermediate_ca",
    )?;
    let trust_entry = match trust_measurement.as_deref() {
        Some(spec) => Some(config::parse_trust_measurement(spec)?),
        None => None,
    };
    let untrust_key = match untrust_measurement.as_deref() {
        Some(spec) => Some(config::parse_untrust_key(spec)?),
        None => None,
    };
    let separator = domain_separator
        .as_deref()
        .map(config::parse_domain_separator)
        .transpose()?;
    let trust_pin_json = match trust_pin.as_deref() {
        Some(arg) => Some(match arg.strip_prefix('@') {
            Some(path) => std::fs::read_to_string(path).map_err(|e| AppError::Config {
                message: format!("failed to read {path}: {e}"),
            })?,
            None => arg.to_string(),
        }),
        None => None,
    };
    if let Some(json) = trust_pin_json.as_deref() {
        config::parse_engine_pin(json)?;
    }
    // The backend named must be an Eidola one, live: another kind would take
    // some of these writes (an OpenAI-compatible backend's base URL) and
    // refuse the rest, after the first had committed. A direct engine takes
    // the trust bundle and whole pins; a gateway takes trust specs and a
    // domain separator. Whatever the role refuses is refused here, first.
    let engine = match core.eidola_trust(backend).await {
        Ok(_) => false,
        Err(gateway_refusal) => match core.engine_trust(backend).await {
            Ok(_) => true,
            Err(_) => return Err(gateway_refusal.into()),
        },
    };
    let refused = |what: &str| -> Failure {
        AppError::Config {
            message: format!("{what} (backend `{backend}`)"),
        }
        .into()
    };
    if engine && (separator.is_some() || clear_domain_separator) {
        return Err(refused(
            "a direct engine has no account, so no domain separator",
        ));
    }
    if engine && clear_base_url {
        return Err(refused(
            "a direct engine's base URL is its own; there is no pin to clear it to",
        ));
    }
    if !engine && trust_pin_json.is_some() {
        return Err(refused(
            "--trust-pin is for a direct engine; a gateway trusts trust specs",
        ));
    }

    if let Some(url) = base_url {
        core.set_base_url(backend, url.clone()).await?;
        println!("base_url set to {url}");
    }
    if clear_base_url {
        core.clear_base_url_override(backend).await?;
        println!("base_url override removed (using the trust-root pin)");
    }
    if clear_hardware_root_ca {
        core.clear_hardware_root_ca(backend).await?;
        println!("hardware_root_ca override removed (production AMD chain)");
    }
    if clear_hardware_intermediate_ca {
        core.clear_hardware_intermediate_ca(backend).await?;
        println!("hardware_intermediate_ca override removed (production AMD chain)");
    }
    if let Some(pem) = root_ca_pem {
        core.set_hardware_root_ca(backend, pem).await?;
        println!(
            "hardware_root_ca set from {}",
            hardware_root_ca.unwrap_or_default()
        );
    }
    if let Some(pem) = intermediate_ca_pem {
        core.set_hardware_intermediate_ca(backend, pem).await?;
        println!(
            "hardware_intermediate_ca set from {}",
            hardware_intermediate_ca.unwrap_or_default()
        );
    }
    if let (Some(m), Some(spec)) = (trust_entry, trust_measurement.as_deref()) {
        let added = core
            .trust_measurement_spec(backend, spec.to_string())
            .await?;
        let (measurement, config_hash) = m.identity();
        if added {
            println!(
                "added trusted measurement: measurement={measurement}, \
                     config_hash={config_hash}"
            );
        } else {
            println!(
                "measurement already trusted (measurement={measurement}, \
                     config_hash={config_hash})"
            );
        }
    }
    if clear_trusted_measurements {
        core.clear_trusted_measurements(backend).await?;
        println!("trusted_measurements override removed (using the trust-root pin)");
    }
    if let Some(json) = trust_pin_json {
        if core.trust_engine_pin(backend, json).await? {
            println!("added a trusted pin to `{backend}` (it replaces the compiled engine pins)");
        } else {
            println!("pin already trusted by `{backend}`");
        }
    }
    if let Some(key) = untrust_key {
        let removed = core.untrust_measurement(backend, key.clone()).await?;
        if removed {
            println!("removed trusted measurement ({key})");
        } else {
            println!("measurement not found ({key})");
        }
    }
    if let Some(separator) = separator {
        core.set_domain_separator(backend, Some(separator.clone()))
            .await?;
        println!("domain_separator set to {separator}");
    }
    if clear_domain_separator {
        core.set_domain_separator(backend, None).await?;
        println!("domain_separator override removed (using the built-in one)");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A local model this profile has not added: the hint names both ways to
    /// get one.
    #[test]
    fn a_model_that_is_not_added_hints_how_to_add_one() {
        let hint = not_downloaded_hint();
        assert!(hint.contains("`eidola model add <name>`"), "{hint}");
        assert!(hint.contains("`eidola model download <url>`"), "{hint}");
    }

    fn detected(
        source: eidola_app_core::LocalModelSource,
        locator: &str,
        path: &str,
    ) -> eidola_app_core::DetectedLocalModel {
        eidola_app_core::DetectedLocalModel {
            spec: eidola_app_core::LocalModelSpec {
                source,
                root: Some("/root".into()),
                locator: locator.into(),
            },
            path: path.into(),
            parts: 1,
            size_bytes: 4_000_000_000,
            display_name: "Llama 3".into(),
            architecture: Some("llama".into()),
            quantization: Some("Q4_K_M".into()),
            added_as: None,
        }
    }

    /// `model add` takes the name `scan` prints — an Ollama name, a Hugging
    /// Face locator, a path — and refuses to guess between two files a
    /// relative locator could name.
    #[test]
    fn add_finds_a_detected_model_by_the_name_scan_prints() {
        use eidola_app_core::LocalModelSource::{Folder, HuggingFace, Ollama};
        let found = [
            detected(Ollama, "llama3:latest", "/o/blobs/sha256-1"),
            detected(HuggingFace, "org/r@main:r.gguf", "/hf/r.gguf"),
            detected(Folder, "m.gguf", "/a/m.gguf"),
            detected(Folder, "m.gguf", "/b/m.gguf"),
        ];
        let by = |arg: &str| choose_detected(&found, arg, None).map(|d| d.map(|d| d.path.clone()));
        assert_eq!(by("llama3:latest"), Ok(Some("/o/blobs/sha256-1".into())));
        assert_eq!(by("org/r@main:r.gguf"), Ok(Some("/hf/r.gguf".into())));
        assert_eq!(by("/a/m.gguf"), Ok(Some("/a/m.gguf".into())));
        assert_eq!(by("nothing"), Ok(None));
        assert!(by("m.gguf").is_err(), "two folders hold an m.gguf");
        let lines = scan_lines(&found);
        assert!(lines[0].starts_with("ollama"), "{lines:?}");
        assert!(lines[0].contains("llama3:latest"), "{lines:?}");
        assert!(lines[0].contains("not added"), "{lines:?}");
        assert!(lines[1].contains("Llama 3, llama, Q4_K_M"), "{lines:?}");
        assert!(
            lines[4].contains("/a/m.gguf"),
            "a folder's file is named by its path"
        );
    }

    /// Under a row whose file is not the accepted one, `model list` says so
    /// and names the way out.
    #[test]
    fn a_changed_or_missing_model_is_said_under_its_row() {
        use eidola_app_core::LocalModelIntegrity;
        let row = |integrity| LocalModelInfo {
            integrity: Some(integrity),
            ..model("m@local", LocalModelStatus::Available)
        };
        assert_eq!(integrity_line(&row(LocalModelIntegrity::Intact)), None);
        let changed = integrity_line(&row(LocalModelIntegrity::Changed {
            found_sha256: "b".repeat(64),
        }))
        .unwrap();
        assert!(changed.contains(&"b".repeat(64)), "{changed}");
        assert!(changed.contains("eidola model accept m@local"), "{changed}");
        let missing = integrity_line(&row(LocalModelIntegrity::Missing)).unwrap();
        assert!(missing.contains("/models/m.gguf"), "{missing}");
        assert!(integrity_line(&row(LocalModelIntegrity::Unverified)).is_some());
    }

    /// The timings report names each measure with its mean, and says when no
    /// conversion is awaiting an answer rather than printing an age of zero.
    #[test]
    fn the_timings_report_gives_each_measure_its_mean() {
        let mut timings = eidola_app_core::FundingTimings {
            waiting: eidola_app_core::TimingSummary {
                count: 2,
                total_ms: 300,
                max_ms: 250,
            },
            oldest_pending_issuance_ms: Some(61_500),
            ..Default::default()
        };
        let lines = timings_report(&timings);
        assert!(lines.contains(
            &"waited outside for funds: 2 (mean 150 ms, max 250 ms, total 300 ms)".to_string()
        ));
        assert!(lines.contains(&"spend proofs: 0 (mean 0 ms, max 0 ms, total 0 ms)".to_string()));
        assert!(lines.contains(&"oldest unanswered conversion: 61 s old".to_string()));
        timings.oldest_pending_issuance_ms = None;
        assert_eq!(
            timings_report(&timings).last().map(String::as_str),
            Some("oldest unanswered conversion: none")
        );
    }

    /// A conversion whose answer was lost leaves nothing in flight, so the
    /// report must reach it with no in-flight credential to announce it, and
    /// say plainly what is still unanswered.
    #[test]
    fn the_recovery_report_covers_lost_conversions_with_nothing_in_flight() {
        let issuances = eidola_app_core::IssuanceRecovery {
            recovered: vec!["abc".into()],
            waiting: 1,
            unresolved: 2,
        };
        let lines = recovery_report(&[], 0, Some(&issuances));
        assert_eq!(lines[0], "no in-flight credentials");
        assert!(lines.iter().any(|l| l.contains("recovered 1 converted")));
        assert!(lines.contains(&"  abc".to_string()));
        assert!(
            lines
                .iter()
                .any(|l| l.starts_with("1 conversion(s) too recent"))
        );
        assert!(
            lines
                .iter()
                .any(|l| l.starts_with("2 conversion(s) still unanswered"))
        );

        let nothing = recovery_report(&[], 0, Some(&Default::default()));
        assert_eq!(
            nothing,
            [
                "no in-flight credentials",
                "no conversions awaiting an answer"
            ]
        );

        let held = recovery_report(&["n1".into()], 1, None);
        assert!(held[0].starts_with("recovered 1 in-flight"));
        assert!(
            held.iter()
                .any(|l| l.starts_with("1 credential(s) still in flight"))
        );
        assert!(held.last().unwrap().contains("the running Eidola"));
    }

    mod model_show {
        use eidola_app_core::model_catalog::{CatalogRow, Lifecycle, WeightsFile};

        const NEW: &str = "2222222222222222222222222222222222222222222222222222222222222222";
        const OLD: &str = "1111111111111111111111111111111111111111111111111111111111111111";
        const FILES: &[WeightsFile] = &[WeightsFile {
            path: "model.safetensors",
            size: 2048,
            sha256: "5555555555555555555555555555555555555555555555555555555555555555",
        }];
        const ROWS: &[CatalogRow] = &[
            CatalogRow {
                sha256: NEW,
                tags: &["flash"],
                name: "Flash",
                repo: "example/flash",
                revision: "6666666666666666666666666666666666666666",
                files: FILES,
                lifecycle: Lifecycle::Current,
            },
            CatalogRow {
                sha256: OLD,
                tags: &[],
                name: "Flash (previous)",
                repo: "example/flash",
                revision: "7777777777777777777777777777777777777777",
                files: FILES,
                lifecycle: Lifecycle::Deprecated {
                    retire_after: "2027-06-01",
                },
            },
        ];

        #[test]
        fn a_followed_tag_shows_its_hash_source_and_manifest() {
            let lines = super::super::model_show_lines(ROWS, "flash", "2026-11-09").unwrap();
            let text = lines.join("\n");
            assert!(text.contains(&format!("sha256:      {NEW}")), "{text}");
            assert!(text.contains("tags:        flash"), "{text}");
            assert!(
                text.contains(
                    "source:      https://huggingface.co/example/flash/tree/\
                     6666666666666666666666666666666666666666"
                ),
                "{text}"
            );
            assert!(
                text.contains(&format!(
                    "{}  model.safetensors  2048 bytes",
                    "5".repeat(64)
                )),
                "each file with its exact size: {text}"
            );
            assert!(
                text.contains(eidola_app_core::model_catalog::MODEL_IDENTITY_DOC),
                "{text}"
            );
            assert!(!text.contains("note:"), "nothing to say: {text}");
        }

        #[test]
        fn a_pin_whose_tag_moved_says_so_and_names_its_retirement() {
            let pin = format!("flash@sha256:{OLD}@eidola");
            let text = super::super::model_show_lines(ROWS, &pin, "2026-11-09")
                .unwrap()
                .join("\n");
            assert!(text.contains(&format!("sha256:      {OLD}")), "{text}");
            assert!(
                text.contains(&format!("flash now names newer weights, sha256:{NEW}")),
                "{text}"
            );
            assert!(
                text.contains("deprecated, retires after 2027-06-01"),
                "{text}"
            );
            assert!(
                text.contains("these weights retire after 2027-06-01"),
                "{text}"
            );
        }

        /// Every tag of the catalog compiled into this binary shows its
        /// weights, with every file the hash covers.
        #[test]
        fn the_shipped_catalog_shows_every_tag() {
            use eidola_app_core::model_catalog::CATALOG;
            for row in CATALOG {
                for tag in row.tags {
                    let text = super::super::model_show_lines(CATALOG, tag, "2026-11-09")
                        .unwrap()
                        .join("\n");
                    assert!(
                        text.contains(&format!("sha256:      {}", row.sha256)),
                        "{text}"
                    );
                    for file in row.files {
                        assert!(
                            text.contains(&format!(
                                "{}  {}  {} bytes",
                                file.sha256, file.path, file.size
                            )),
                            "{tag}: {}",
                            file.path
                        );
                    }
                }
            }
        }

        #[test]
        fn an_unknown_or_non_eidola_model_shows_nothing() {
            assert!(super::super::model_show_lines(ROWS, "nothing", "2026-11-09").is_none());
            assert!(
                super::super::model_show_lines(ROWS, "gemma-4-e2b@local", "2026-11-09").is_none()
            );
        }
    }
    use eidola_app_core::{LocalModelInfo, LocalModelStatus, LocalModelsState, RunningEngine};

    fn finished_turn(truncated: bool) -> eidola_app_core::ChatResult {
        eidola_app_core::ChatResult {
            space_id: "s1".into(),
            content: "Tides are the ocean answering the moon, and".into(),
            model: "kimi-k2".into(),
            input_tokens: Some(11),
            output_tokens: Some(4096),
            reasoning_tokens: None,
            credits_charged: 320,
            response_action_id: Some("a2".into()),
            declined: None,
            truncated,
            // As the core reports it for a truncated answer it could continue.
            continuable: truncated,
        }
    }

    #[test]
    fn an_answer_cut_off_at_the_length_limit_says_so() {
        // The reported defect: the CLI printed a mid-sentence answer and an
        // ordinary usage footer, with nothing anywhere saying the model had not
        // finished. Everything else about the turn succeeded, so the flag is
        // the only thing that could have said it.
        let cut_off = chat_summary(&finished_turn(true));
        assert!(
            cut_off.starts_with("warning: this answer stopped at the model's length limit"),
            "the warning leads — it is about the text just printed: {cut_off:?}"
        );
        assert!(
            cut_off.contains("---\nspace: s1  model: kimi-k2  tokens: 11/4096  credits: 320"),
            "and the footer is unchanged beneath it: {cut_off:?}"
        );
    }

    #[test]
    fn the_footer_shows_the_outputs_reasoning_share_when_reported() {
        let reasoned = chat_summary(&eidola_app_core::ChatResult {
            reasoning_tokens: Some(3000),
            ..finished_turn(false)
        });
        assert!(
            reasoned.ends_with("tokens: 11/4096 (3000 reasoning)  credits: 320"),
            "{reasoned:?}"
        );
        for unreported in [None, Some(0)] {
            let plain = chat_summary(&eidola_app_core::ChatResult {
                reasoning_tokens: unreported,
                ..finished_turn(false)
            });
            assert!(
                plain.ends_with("tokens: 11/4096  credits: 320"),
                "{plain:?}"
            );
        }
    }

    #[test]
    fn a_cut_off_answer_names_the_command_that_continues_it() {
        // The warning is not a dead end where the answer can be continued: it
        // names the command and the post it acts on, which this run is the
        // only place to learn.
        let cut_off = chat_summary(&finished_turn(true));
        assert!(
            cut_off.contains("`eidola chat --continue a2`"),
            "{cut_off:?}"
        );
        // An answer the core says cannot be continued (a local model's, one
        // whose author left, one whose request the Record cut) gets no command
        // that would be refused.
        let local = chat_summary(&eidola_app_core::ChatResult {
            continuable: false,
            ..finished_turn(true)
        });
        assert!(
            local.starts_with("warning: this answer stopped at the model's length limit"),
            "{local:?}"
        );
        assert!(!local.contains("--continue"), "{local:?}");
    }

    #[test]
    fn chat_takes_a_prompt_or_a_post_to_continue_but_not_both() {
        use clap::Parser;
        let continued = Cli::try_parse_from(["eidola", "chat", "--continue", "a2"])
            .expect("a continuation needs no prompt");
        assert!(matches!(
            continued.command,
            Some(Command::Chat {
                prompt: None,
                continue_post: Some(ref post),
                ..
            }) if post == "a2"
        ));
        for refused in [
            vec!["eidola", "chat"],
            vec!["eidola", "chat", "--continue", "a2", "more please"],
            vec!["eidola", "chat", "--continue", "a2", "--model", "m"],
            vec!["eidola", "chat", "--continue", "a2", "--space", "s"],
        ] {
            assert!(Cli::try_parse_from(&refused).is_err(), "{refused:?}");
        }
        assert!(Cli::try_parse_from(["eidola", "chat", "hello"]).is_ok());
    }

    fn declined_turn(reason: &str) -> eidola_app_core::ChatResult {
        eidola_app_core::ChatResult {
            content: String::new(),
            input_tokens: None,
            output_tokens: None,
            response_action_id: None,
            declined: Some(eidola_app_core::DeclineOutcome {
                reason: reason.into(),
                action_id: "a3".into(),
            }),
            ..finished_turn(false)
        }
    }

    #[test]
    fn a_declined_turn_says_so() {
        // The reported defect: an agent that bowed out printed an empty answer
        // under a full, ordinary footer — indistinguishable at the terminal
        // from a model that emitted nothing. `declined` is the only signal that
        // separates them, and it leads for the same reason the truncation
        // warning does: it is about the (absent) text, not about the run.
        let declined = chat_summary(&declined_turn(
            "that request is outside what I'll help with",
        ));
        assert!(
            declined.starts_with(
                "note: the agent declined this turn, so there is no answer above — it said: \
                 that request is outside what I'll help with\n"
            ),
            "the decline leads, carrying the stated reason: {declined:?}"
        );
        assert!(
            declined.contains("---\nspace: s1  model: kimi-k2  tokens: 0/0  credits: 320"),
            "and the footer is unchanged beneath it: {declined:?}"
        );
    }

    #[test]
    fn a_declined_turn_with_no_reason_still_says_so() {
        // The reason is commentary the agent may omit; the *act* of declining
        // is the datum. A silent decline must not degrade into the empty answer
        // this whole line exists to rule out, so the absence is stated.
        let declined = chat_summary(&declined_turn(""));
        assert!(
            declined.starts_with(
                "note: the agent declined this turn, so there is no answer above — it gave no \
                 reason\n"
            ),
            "a reasonless decline is still announced: {declined:?}"
        );
    }

    #[test]
    fn an_ordinary_answer_says_nothing_extra() {
        // The other half: a turn the model finished must print byte-identically
        // to what it always printed, or every scripted reader of the footer
        // breaks for the common case.
        assert_eq!(
            chat_summary(&finished_turn(false)),
            "---\nspace: s1  model: kimi-k2  tokens: 11/4096  credits: 320"
        );
    }

    #[test]
    fn account_create_never_submits_documents_it_did_not_print() {
        // The whole rule, over every input: an invocation that records
        // acceptance has shown what it is recording acceptance of. Written as
        // an exhaustive sweep rather than a case list, because the defect was
        // exactly one combination (`--accept-terms` with a gate configured)
        // silently skipping the display.
        for has_documents in [false, true] {
            for accept_terms in [false, true] {
                let consent = CreateConsent::decide(has_documents, accept_terms);
                assert!(
                    !(consent.creates() && has_documents && !consent.displays()),
                    "has_documents={has_documents}, accept_terms={accept_terms}: \
                     created against documents that were never printed ({consent:?})"
                );
            }
        }
    }

    #[test]
    fn the_flag_decides_the_stop_not_the_display() {
        // Both flag states show the documents; only the stop differs.
        assert_eq!(
            CreateConsent::decide(true, false),
            CreateConsent::ShowThenStop
        );
        assert_eq!(
            CreateConsent::decide(true, true),
            CreateConsent::ShowThenCreate
        );
        assert!(CreateConsent::decide(true, true).displays());
        assert!(CreateConsent::decide(true, false).displays());
        // A server with no gate has nothing to show and nothing to record.
        assert_eq!(CreateConsent::decide(false, true), CreateConsent::Nothing);
        assert!(!CreateConsent::decide(false, false).displays());
        assert!(CreateConsent::decide(false, false).creates());
    }

    #[test]
    fn every_document_line_carries_the_hash_that_is_submitted() {
        // The printed line is the reader's only view of what acceptance will
        // be recorded for, so it names the exact bytes, not just a version.
        let doc = TermsDocument {
            document: "terms_of_service".into(),
            version: 4,
            url: "https://example.invalid/terms/".into(),
            sha256: "c".repeat(64),
        };
        let lines: Vec<String> = terms_lines(std::slice::from_ref(&doc)).collect();
        assert_eq!(lines.len(), 1);
        assert!(lines[0].contains("terms_of_service"));
        assert!(lines[0].contains("v4"));
        assert!(lines[0].contains(&doc.url));
        assert!(lines[0].contains(&doc.sha256));
    }

    #[test]
    fn upcoming_terms_name_each_document_its_date_and_the_command() {
        assert!(terms_upcoming_lines(&[], None).is_empty());
        let upcoming = |document: &str, version, date: &str| UpcomingTerms {
            document: document.into(),
            version,
            required_at: eidola_app_core::iso_to_ms(&format!("{date}T12:00:00Z")).unwrap(),
        };
        let lines = terms_upcoming_lines(
            &[
                upcoming("terms_of_service", 5, "2027-01-15"),
                upcoming("privacy_policy", 3, "2027-03-01"),
            ],
            Some("staging"),
        );
        assert_eq!(
            lines,
            [
                "terms: terms_of_service changed (v5) — acceptance required from 2027-01-15",
                "terms: privacy_policy changed (v3) — acceptance required from 2027-03-01",
                "  nothing is refused before then; review and accept any time with \
                 `eidola account --backend staging accept-terms`",
            ]
        );
    }

    #[test]
    fn the_table_prints_a_stopped_engine_as_stopped() {
        let row = model(
            "gemma@local",
            LocalModelStatus::Loaded {
                port: 8080,
                context_tokens: 4096,
                pinned: false,
            },
        );
        assert_eq!(
            status_cell(&row, &[]),
            "available",
            "the cell a reader sees, not just the decision behind it"
        );
        assert_eq!(
            status_cell(&row, &[engine("gemma@local", 8080, true)]),
            "loaded (127.0.0.1:8080)",
            "and an engine the registry still carries is unchanged"
        );
    }

    #[test]
    fn a_row_claiming_an_engine_the_registry_lost_is_not_printed_as_running() {
        let row = model(
            "gemma@local",
            LocalModelStatus::Loaded {
                port: 8080,
                context_tokens: 4096,
                pinned: false,
            },
        );
        assert_eq!(
            reconciled_status(&row, &[]),
            LocalModelStatus::Available,
            "the engine exited or was unloaded; the file on disk is what is left"
        );
        // And the section below adds nothing for it either — an engine in no
        // registry is spoken for by nobody. The table tells one story.
        assert!(unaccounted_engines(&[], &state(vec![row])).is_empty());
    }

    #[test]
    fn a_warming_row_the_registry_lost_is_not_printed_as_loading_either() {
        let row = model("gemma@local", LocalModelStatus::Loading);
        assert_eq!(
            reconciled_status(&row, &[]),
            LocalModelStatus::Available,
            "a load that died before it finished is not still loading"
        );
    }

    #[test]
    fn a_row_the_registry_still_carries_takes_its_details_from_the_later_read() {
        let row = model(
            "gemma@local",
            LocalModelStatus::Loaded {
                port: 8080,
                context_tokens: 4096,
                pinned: false,
            },
        );
        let mut live = engine("gemma@local", 9090, true);
        live.pinned = true;
        assert_eq!(
            reconciled_status(&row, std::slice::from_ref(&live)),
            LocalModelStatus::Loaded {
                port: 9090,
                context_tokens: 4096,
                pinned: true,
            },
            "the port and the pin come from the read that happened last"
        );
    }

    #[test]
    fn a_row_whose_engine_is_still_warming_says_so() {
        let row = model(
            "gemma@local",
            LocalModelStatus::Loaded {
                port: 8080,
                context_tokens: 4096,
                pinned: false,
            },
        );
        assert_eq!(
            reconciled_status(&row, &[engine("gemma@local", 8080, false)]),
            LocalModelStatus::Loading
        );
    }

    #[test]
    fn a_download_is_never_talked_into_being_an_engine() {
        // Re-downloading a slug whose engine is still up is a real pair, and
        // the transfer is what this row exists to report.
        let row = synthetic(
            "gemma@local",
            LocalModelStatus::Downloading {
                received: 5,
                total: Some(10),
            },
            None,
        );
        assert_eq!(
            reconciled_status(&row, &[engine("gemma@local", 8080, true)]),
            LocalModelStatus::Downloading {
                received: 5,
                total: Some(10)
            }
        );
    }

    #[test]
    fn a_row_that_claims_nothing_is_left_exactly_as_it_is() {
        let row = model("gemma@local", LocalModelStatus::Available);
        assert_eq!(
            reconciled_status(&row, &[]),
            LocalModelStatus::Available,
            "the common case must stay byte-identical"
        );
    }

    fn credential(
        nonce: &str,
        created_at: i64,
        state: &str,
        spend_amount: Option<i64>,
    ) -> eidola_app_core::CredentialLifecycleInfo {
        eidola_app_core::CredentialLifecycleInfo {
            nonce: nonce.to_string(),
            credits: 60,
            generation: 2,
            created_at,
            state: state.to_string(),
            spend_amount,
        }
    }

    /// `wallet status` names every deadline still ahead with what it holds,
    /// warns about a meaningful amount lapsing within the notice window, and
    /// totals what lapsed unspent, keeping conversions awaiting an answer
    /// apart from value the wallet certainly holds.
    #[test]
    fn wallet_status_reports_deadlines_notice_and_lapsed_value() {
        use eidola_app_core::wallet_expiry::{KeyValue, WalletExpiry};
        const DAY: i64 = 86_400_000;
        // 2030-03-17 17:46:40 UTC.
        let now = 1_900_000_000_000;
        let key = |id: &str, spend_until, unspent, settling, converting| KeyValue {
            issuer_key_id: id.into(),
            spend_until,
            unspent,
            settling,
            converting,
        };
        let expiry = WalletExpiry {
            keys: vec![
                key("lost", now - 6 * DAY, 120_000, 3_000, 1_000_000),
                key("soon", now + 2 * DAY + 3_600_000, 700_000, 150_000, 0),
                key("later", now + 9 * DAY, 1_000_000, 0, 1_000_000),
            ],
        };
        assert_eq!(
            expiry_report(&expiry, now),
            vec![
                "spend by:",
                "  2030-03-19 18:46 UTC (in 2d): 850000 credits, at least 150000 of them still settling",
                "  2030-03-26 17:46 UTC (in 9d): 1000000 credits",
                "    plus 1000000 credits if a conversion awaiting its answer went through",
                "notice: 850000 credits expire within 3 days, the first at 2030-03-19 18:46 UTC; \
                 credit left unspent at its deadline is lost",
                "expired unspent: 123000 credits, most recently at 2030-03-11 17:46 UTC",
                "  plus up to 1000000 credits in conversions still unanswered at their deadline",
            ]
        );

        // A wallet with nothing near its deadline and nothing lost says so,
        // with no notice.
        let quiet = WalletExpiry {
            keys: vec![key("later", now + 9 * DAY, 1_000_000, 0, 0)],
        };
        assert_eq!(
            expiry_report(&quiet, now),
            vec![
                "spend by:",
                "  2030-03-26 17:46 UTC (in 9d): 1000000 credits",
                "expired unspent: none",
            ]
        );
        assert_eq!(
            expiry_report(&WalletExpiry::default(), now),
            vec!["nothing to spend", "expired unspent: none"]
        );
    }

    #[test]
    fn the_two_sections_are_one_snapshot_split_in_two() {
        let wallet = vec![
            credential("c", 300, "active", None),
            credential("a", 100, "spending", Some(40)),
            credential("b", 200, "active", None),
            // Neither section shows these, exactly as before.
            credential("old", 50, "spent", Some(10)),
            credential("stale", 60, "expired", None),
        ];
        let (spending, active) = wallet_sections(&wallet);
        assert_eq!(
            spending
                .iter()
                .map(|c| c.nonce.as_str())
                .collect::<Vec<_>>(),
            vec!["a"]
        );
        assert_eq!(
            active.iter().map(|c| c.nonce.as_str()).collect::<Vec<_>>(),
            vec!["b", "c"],
            "oldest first, the order the per-state queries gave"
        );
        // The impossible pair, stated as the invariant it is: one credential
        // is in exactly one state, because one read computed all of them.
        for s in &spending {
            assert!(
                !active.iter().any(|a| a.nonce == s.nonce),
                "{} cannot be in flight and settled at once",
                s.nonce
            );
        }
    }

    #[test]
    fn an_in_flight_line_never_invents_a_charge() {
        let charged = credential("a", 100, "spending", Some(40));
        assert_eq!(in_flight_line(&charged), "a: 60 credits, 40 charged");
        let unrecorded = credential("a", 100, "spending", None);
        assert_eq!(
            in_flight_line(&unrecorded),
            "a: 60 credits, charge not recorded",
            "an absent amount is said, not rendered as a zero that reads as a fact"
        );
    }

    fn engine(id: &str, port: u16, ready: bool) -> RunningEngine {
        let (slug, backend_id) = id.split_once('@').expect("qualified id");
        RunningEngine {
            id: id.to_string(),
            backend_id: backend_id.to_string(),
            slug: slug.to_string(),
            port,
            context_tokens: 4096,
            ready,
            pinned: false,
        }
    }

    fn model(id: &str, status: LocalModelStatus) -> LocalModelInfo {
        let slug = id.split_once('@').expect("qualified id").0;
        LocalModelInfo {
            id: id.to_string(),
            slug: slug.to_string(),
            display_name: slug.to_string(),
            file_name: format!("{slug}.gguf"),
            size_bytes: Some(1_000_000_000),
            source_url: None,
            status,
            last_error: None,
            failure: None,
            on_disk: true,
            spec: Some(eidola_app_core::LocalModelSpec {
                source: eidola_app_core::LocalModelSource::Store,
                root: Some("/models".into()),
                locator: format!("{slug}.gguf"),
            }),
            origin: eidola_app_core::LocalModelOrigin::Managed,
            path: Some(format!("/models/{slug}.gguf")),
            sha256: Some("a".repeat(64)),
            integrity: Some(eidola_app_core::LocalModelIntegrity::Intact),
        }
    }

    /// A row app-core synthesized with nothing on disk behind it: an
    /// in-flight download, or a failure that left no file.
    fn synthetic(id: &str, status: LocalModelStatus, last_error: Option<&str>) -> LocalModelInfo {
        LocalModelInfo {
            size_bytes: None,
            last_error: last_error.map(str::to_string),
            failure: None,
            on_disk: false,
            spec: None,
            path: None,
            sha256: None,
            integrity: None,
            ..model(id, status)
        }
    }

    fn state(models: Vec<LocalModelInfo>) -> LocalModelsState {
        LocalModelsState {
            engine_path: Some("/usr/bin/llama-server".into()),
            models,
            folders: Vec::new(),
        }
    }

    /// The whole point: the model's row is gone, the registry did not lose
    /// the engine, and the listing must say so.
    #[test]
    fn an_engine_whose_file_vanished_is_reported_as_orphaned() {
        let running = vec![engine("gemma@local", 52341, true)];
        let snapshot = state(vec![]);

        let out = unaccounted_engines(&running, &snapshot);

        assert_eq!(
            out,
            vec![UnlistedEngine {
                id: "gemma@local".into(),
                port: 52341,
                ready: true,
                orphaned: true,
            }]
        );
        assert!(out[0].line().contains("127.0.0.1:52341"));
        assert!(out[0].line().contains("model or file missing"));
    }

    /// The normal case must add no noise: a loaded model already has its row.
    #[test]
    fn an_engine_the_table_already_shows_adds_nothing() {
        let running = vec![engine("gemma@local", 52341, true)];
        let snapshot = state(vec![model(
            "gemma@local",
            LocalModelStatus::Loaded {
                port: 52341,
                context_tokens: 4096,
                pinned: false,
            },
        )]);

        assert!(unaccounted_engines(&running, &snapshot).is_empty());
    }

    /// A warming engine's row says `loading` in the table — also spoken for.
    #[test]
    fn a_warming_engine_the_table_shows_adds_nothing() {
        let running = vec![engine("gemma@local", 52341, false)];
        let snapshot = state(vec![model("gemma@local", LocalModelStatus::Loading)]);

        assert!(unaccounted_engines(&running, &snapshot).is_empty());
    }

    /// A stale `Available` row (the scan ran before the engine registered)
    /// is not a claim that anything is running, so the engine still gets its
    /// line — but the file is there, so no orphan flag.
    /// A row that genuinely is not claiming to run: the bytes for this slug
    /// are streaming again while the old engine still serves the copy on
    /// disk. Nothing the table prints for it says "running", so the engine is
    /// still this section's to name — and the row's own file is right there,
    /// so it is not orphaned.
    #[test]
    fn a_row_that_does_not_claim_to_be_running_does_not_speak_for_the_engine() {
        let running = vec![engine("gemma@local", 52341, true)];
        let snapshot = state(vec![model(
            "gemma@local",
            LocalModelStatus::Downloading {
                received: 1_000,
                total: Some(1_000_000_000),
            },
        )]);

        let out = unaccounted_engines(&running, &snapshot);
        assert_eq!(out.len(), 1);
        assert!(!out[0].orphaned);
    }

    /// The other direction of the same later-read authority: an engine
    /// started between the scan's peek at this row and the whole-walk
    /// registry read. The row is `Available` only because it was looked at
    /// first — and in client mode the app answering has a long-lived registry
    /// and other callers to start engines in it.
    #[test]
    fn a_row_the_registry_has_since_started_an_engine_for_is_promoted() {
        let running = vec![engine("gemma@local", 52341, true)];
        let snapshot = state(vec![model("gemma@local", LocalModelStatus::Available)]);

        let row = &snapshot.models[0];
        assert_eq!(
            reconciled_status(row, &running),
            LocalModelStatus::Loaded {
                port: 52341,
                context_tokens: 4096,
                pinned: false,
            },
            "the registry is the later read whichever way the two disagree"
        );
        assert!(
            unaccounted_engines(&running, &snapshot).is_empty(),
            "and the row now speaks for it, so one payload says one thing"
        );
    }

    /// The same moment caught a beat earlier: the engine is spawned but not
    /// yet answering health checks.
    #[test]
    fn a_row_whose_engine_has_only_just_spawned_is_promoted_to_loading() {
        let running = vec![engine("gemma@local", 52341, false)];
        let snapshot = state(vec![model("gemma@local", LocalModelStatus::Available)]);

        assert_eq!(
            reconciled_status(&snapshot.models[0], &running),
            LocalModelStatus::Loading
        );
        assert!(unaccounted_engines(&running, &snapshot).is_empty());
    }

    /// The file was deleted under a running engine and the user started the
    /// same slug downloading again: app-core puts a `Downloading` row in the
    /// snapshot while the bytes are still going to `<file>.part`. The row is
    /// not a file, and the engine is still serving a model that is gone.
    #[test]
    fn a_re_download_of_the_deleted_slug_does_not_talk_away_the_orphan_flag() {
        let running = vec![engine("gemma@local", 52341, true)];
        let snapshot = state(vec![synthetic(
            "gemma@local",
            LocalModelStatus::Downloading {
                received: 1_000,
                total: Some(1_000_000_000),
            },
            None,
        )]);

        let out = unaccounted_engines(&running, &snapshot);
        assert_eq!(out.len(), 1);
        assert!(out[0].orphaned);
        assert!(out[0].line().contains("model or file missing"));
    }

    /// The same, one step later: the re-download failed, leaving a row that
    /// carries only the error — `Available` with no file behind it.
    #[test]
    fn a_failed_re_download_row_does_not_talk_away_the_orphan_flag() {
        let running = vec![engine("gemma@local", 52341, true)];
        let snapshot = state(vec![synthetic(
            "gemma@local",
            LocalModelStatus::Available,
            Some("connection reset"),
        )]);

        let out = unaccounted_engines(&running, &snapshot);
        assert_eq!(out.len(), 1);
        assert!(out[0].orphaned);
    }

    #[test]
    fn nothing_running_says_nothing() {
        let snapshot = state(vec![model("gemma@local", LocalModelStatus::Available)]);
        assert!(unaccounted_engines(&[], &snapshot).is_empty());
    }

    // --- Client mode, driven through `run` --------------------------------

    use eidola_app_core::ipc::{
        AccountCheckoutResult, FrameReader, HelloResult, PROTOCOL_VERSION, Request, Response,
        decode_request, encode_line, socket_path,
    };
    use std::sync::{Arc, Mutex};

    /// A stand-in Eidola on the control socket for `dir`, answering from
    /// `script` and recording every request it was sent — so what a command
    /// put on the wire is assertable, not just what it printed.
    #[allow(clippy::type_complexity)]
    fn scripted_app<F>(
        dir: &std::path::Path,
        script: F,
    ) -> (std::thread::JoinHandle<()>, Arc<Mutex<Vec<Request>>>)
    where
        F: Fn(&Request) -> Vec<Response> + Send + 'static,
    {
        let seen: Arc<Mutex<Vec<Request>>> = Arc::new(Mutex::new(Vec::new()));
        let recorder = Arc::clone(&seen);
        let config_dir = eidola_app_core::ipc::path_bytes(dir);
        let listener =
            std::os::unix::net::UnixListener::bind(socket_path(dir)).expect("bind the socket");
        let handle = std::thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("runtime");
            runtime.block_on(async move {
                listener.set_nonblocking(true).expect("nonblocking");
                let listener = tokio::net::UnixListener::from_std(listener).expect("adopt");
                let (stream, _) = listener.accept().await.expect("accept");
                let (reader, mut writer) = stream.into_split();
                let mut frames = FrameReader::new(tokio::io::BufReader::new(reader));
                while let Ok(Some(line)) = frames.next_line().await {
                    let request = decode_request(line).expect("a frame");
                    recorder.lock().expect("seen").push(request.clone());
                    let answers = if request.verb == "hello" {
                        vec![Response::end(
                            request.id,
                            &HelloResult {
                                protocol: PROTOCOL_VERSION,
                                app_version: "9.9.9".into(),
                                config_dir: Some(config_dir.clone()),
                            },
                        )]
                    } else {
                        script(&request)
                    };
                    use tokio::io::AsyncWriteExt;
                    for answer in answers {
                        if writer.write_all(&encode_line(&answer)).await.is_err() {
                            return;
                        }
                    }
                }
            });
        });
        (handle, seen)
    }

    fn client_session(dir: &std::path::Path) -> Session {
        Session::open(dir.into(), dir.into(), false).expect("client mode")
    }

    fn verbs(seen: &Arc<Mutex<Vec<Request>>>) -> Vec<String> {
        seen.lock()
            .expect("seen")
            .iter()
            .map(|r| r.verb.clone())
            .collect()
    }

    fn params_of(seen: &Arc<Mutex<Vec<Request>>>, verb: &str) -> serde_json::Value {
        seen.lock()
            .expect("seen")
            .iter()
            .find(|r| r.verb == verb)
            .unwrap_or_else(|| panic!("`{verb}` was never sent"))
            .params
            .clone()
    }

    /// The account a scripted app holds: the pair it answers
    /// `account.fingerprint` from, which a test changes mid-round-trip.
    type Held = Arc<Mutex<Option<(String, String)>>>;

    fn held(id: &str, secret: &str) -> Held {
        Arc::new(Mutex::new(Some((id.into(), secret.into()))))
    }

    /// The credentials `held` holds at this instant, named the way the
    /// answering side names them.
    fn fingerprint_at(held: &Held) -> Option<String> {
        held.lock()
            .expect("held")
            .as_ref()
            .map(|(id, secret)| eidola_app_core::config::fingerprint_of(id, secret))
    }

    fn write_account(held: &Held, id: &str, secret: &str) {
        *held.lock().expect("held") = Some((id.into(), secret.into()));
    }

    /// The scripted app's answer to `account.fingerprint`: what it holds now.
    fn fingerprint_answer(request: &Request, held: &Held) -> Vec<Response> {
        vec![Response::end(
            request.id,
            &eidola_app_core::ipc::AccountFingerprintResult {
                fingerprint: fingerprint_at(held),
            },
        )]
    }

    fn run_cli(session: &Session, args: &[&str]) -> Result<(), Failure> {
        let cli = Cli::parse_from(args);
        session.runtime().block_on(run(session, cli))
    }

    /// **`configure` writes nothing unless every input is valid.** An
    /// invalid domain separator beside a base URL is refused before the URL
    /// is written, and a backend that is not an Eidola one is refused before
    /// any of its fields is: an OpenAI-compatible backend's URL is not moved
    /// by a trust command.
    #[test]
    fn configure_refuses_every_input_before_it_writes_any() {
        let dir = tempfile::tempdir().expect("tempdir");
        let session =
            Session::open(dir.path().into(), dir.path().join("data"), true).expect("offline admin");
        let core = session.local("the test").expect("embedded");
        let base_url = |backend: &str| {
            session
                .runtime()
                .block_on(core.list_backends())
                .expect("backends")
                .into_iter()
                .find(|b| b.id == backend)
                .and_then(|b| b.base_url)
        };
        let before = base_url("eidola");

        for bad in ["bad", "ACT-v1:too:few", "   "] {
            assert!(
                run_cli(
                    &session,
                    &[
                        "eidola",
                        "configure",
                        "--base-url",
                        "https://moved.example",
                        "--domain-separator",
                        bad,
                    ],
                )
                .is_err(),
                "{bad:?} was taken as a domain separator"
            );
        }
        assert_eq!(base_url("eidola"), before, "the base URL moved anyway");
        let state = session
            .runtime()
            .block_on(core.account_state("eidola"))
            .expect("account");
        assert_eq!(
            state.domain_separator,
            eidola_app_core::config::DEFAULT_DOMAIN_SEPARATOR
        );

        session
            .runtime()
            .block_on(core.add_backend(eidola_app_core::NewBackend {
                id: "my-openai".into(),
                kind: eidola_app_core::BackendKind::OpenAi,
                display_name: String::new(),
                base_url: Some("https://openai.example".into()),
                api_key: None,
                model_overrides: None,
            }))
            .expect("an OpenAI-compatible backend");
        assert!(
            run_cli(
                &session,
                &[
                    "eidola",
                    "configure",
                    "--backend",
                    "my-openai",
                    "--base-url",
                    "https://moved.example",
                    "--trust-measurement",
                    "not-a-measurement",
                ],
            )
            .is_err()
        );
        assert!(
            run_cli(
                &session,
                &[
                    "eidola",
                    "configure",
                    "--backend",
                    "my-openai",
                    "--base-url",
                    "https://moved.example",
                    "--clear-hardware-root-ca",
                ],
            )
            .is_err(),
            "a trust command was taken for an OpenAI-compatible backend"
        );
        assert_eq!(
            base_url("my-openai").as_deref(),
            Some("https://openai.example"),
            "an OpenAI-compatible backend's URL was moved by a trust command"
        );

        run_cli(
            &session,
            &[
                "eidola",
                "configure",
                "--domain-separator",
                " ACT-v1:eidola:inference:staging:2026-03-05 ",
            ],
        )
        .expect("a valid separator, trimmed");
        let state = session
            .runtime()
            .block_on(core.account_state("eidola"))
            .expect("account");
        assert_eq!(
            state.domain_separator,
            "ACT-v1:eidola:inference:staging:2026-03-05"
        );
    }

    /// `configure --transport` beside a running app is the app's to apply:
    /// it sets the profile's transport, as `transport.set_default` and
    /// nothing else.
    #[test]
    fn configure_transport_goes_to_the_running_app() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (server, seen) = scripted_app(dir.path(), |request| {
            vec![Response::end(request.id, &eidola_app_core::ipc::Done {})]
        });
        let session = client_session(dir.path());
        run_cli(&session, &["eidola", "configure", "--transport", "tor"]).expect("configured");
        assert_eq!(verbs(&seen), vec!["hello", "transport.set_default"]);
        assert_eq!(
            params_of(&seen, "transport.set_default"),
            serde_json::json!({ "transport": { "kind": "tor" } })
        );
        drop(session);
        server.join().expect("the server ends with the connection");
    }

    /// `backend transport` beside a running app is the app's to apply, as
    /// `backend.set_transport` with the backend's setting.
    #[test]
    fn backend_transport_goes_to_the_running_app() {
        for (arg, wire) in [
            ("default", serde_json::json!({ "setting": "default" })),
            (
                "direct",
                serde_json::json!({ "setting": "fixed", "transport": { "kind": "direct" } }),
            ),
            (
                "tor",
                serde_json::json!({ "setting": "fixed", "transport": { "kind": "tor" } }),
            ),
        ] {
            let dir = tempfile::tempdir().expect("tempdir");
            let (server, seen) =
                scripted_app(dir.path(), move |request| match request.verb.as_str() {
                    "backend.list" => vec![Response::end(
                        request.id,
                        &eidola_app_core::ipc::BackendListResult {
                            backends: Vec::new(),
                        },
                    )],
                    _ => vec![Response::end(request.id, &eidola_app_core::ipc::Done {})],
                });
            let session = client_session(dir.path());
            run_cli(&session, &["eidola", "backend", "transport", "ext", arg]).expect("set");
            assert_eq!(
                verbs(&seen),
                vec!["hello", "backend.set_transport", "backend.list"]
            );
            assert_eq!(
                params_of(&seen, "backend.set_transport"),
                serde_json::json!({ "id": "ext", "transport": wire })
            );
            drop(session);
            server.join().expect("the server ends with the connection");
        }
    }

    /// The trust bundle still needs the profile in this process: beside a
    /// running app a `configure` that touches it is refused by name before
    /// anything is sent, the transport beside it included.
    #[test]
    fn configure_with_the_trust_bundle_beside_a_running_app_sends_nothing() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (server, seen) = scripted_app(dir.path(), |request| {
            vec![Response::end(request.id, &eidola_app_core::ipc::Done {})]
        });
        let session = client_session(dir.path());
        match run_cli(
            &session,
            &[
                "eidola",
                "configure",
                "--transport",
                "tor",
                "--base-url",
                "https://gateway.example",
            ],
        ) {
            Err(Failure::EmbeddedOnly { what }) => {
                assert!(what.contains("trust bundle"), "{what}")
            }
            other => panic!("refused by name: {:?}", other.map(|_| ())),
        }
        assert_eq!(verbs(&seen), vec!["hello"], "nothing was sent");
        drop(session);
        server.join().expect("the server ends with the connection");
    }

    /// `backend list` shows each row's setting and what it resolves to, and
    /// the profile's transport; it asks the app holding the profile what its
    /// Tor client is doing whenever anything resolves to Tor (a backend, or
    /// the profile), and only then.
    #[test]
    fn backend_list_shows_tors_status_when_anything_resolves_to_it() {
        use eidola_app_core::{BackendTransport as T, TransportSetting as S};
        for (setting, profile, resolved, asks) in [
            (S::Default, T::Direct, T::Direct, false),
            (S::Default, T::Tor, T::Tor, true),
            (S::DIRECT, T::Tor, T::Direct, true),
            (S::TOR, T::Direct, T::Tor, true),
        ] {
            let dir = tempfile::tempdir().expect("tempdir");
            let row = eidola_app_core::BackendInfo {
                id: "eidola".into(),
                kind: eidola_app_core::BackendKind::Eidola,
                role: Some(eidola_app_core::EidolaRole::Gateway),
                display_name: "Eidola".into(),
                enabled: true,
                base_url: None,
                has_api_key: false,
                model_overrides: None,
                transport: setting.clone(),
                resolved_transport: resolved.clone(),
                created_at: 0,
            };
            let answered = profile.clone();
            let (server, seen) =
                scripted_app(dir.path(), move |request| match request.verb.as_str() {
                    "backend.list" => vec![Response::end(
                        request.id,
                        &eidola_app_core::ipc::BackendListResult {
                            backends: vec![row.clone()],
                        },
                    )],
                    "transport.default" => vec![Response::end(
                        request.id,
                        &eidola_app_core::ipc::TransportDefaultResult {
                            transport: answered.clone(),
                        },
                    )],
                    _ => vec![Response::end(
                        request.id,
                        &eidola_app_core::ipc::TorStatusResult {
                            state: eidola_app_core::TorState::Ready,
                        },
                    )],
                });
            let session = client_session(dir.path());
            run_cli(&session, &["eidola", "backend", "list"]).expect("listed");
            let mut expected = vec!["hello", "backend.list", "transport.default"];
            if asks {
                expected.push("tor.status");
            }
            assert_eq!(verbs(&seen), expected, "{setting} under {profile}");
            drop(session);
            server.join().expect("the server ends with the connection");
        }
    }

    #[test]
    fn a_backends_transport_line_says_what_a_default_resolves_to() {
        let mut row = eidola_app_core::BackendInfo {
            id: "ext".into(),
            kind: eidola_app_core::BackendKind::OpenAi,
            role: None,
            display_name: "ext".into(),
            enabled: true,
            base_url: Some("https://api.example".into()),
            has_api_key: false,
            model_overrides: None,
            transport: eidola_app_core::TransportSetting::Default,
            resolved_transport: eidola_app_core::BackendTransport::Tor,
            created_at: 0,
        };
        assert_eq!(transport_line(&row), "default (tor)");
        row.transport = eidola_app_core::TransportSetting::DIRECT;
        row.resolved_transport = eidola_app_core::BackendTransport::Direct;
        assert_eq!(transport_line(&row), "direct");
    }

    #[test]
    fn tors_status_reads_as_a_line() {
        use eidola_app_core::{TorBlockReason, TorState};
        assert_eq!(tor_state_line(&TorState::Ready), "ready");
        assert_eq!(
            tor_state_line(&TorState::Bootstrapping { percent: 40 }),
            "starting (40%)"
        );
        assert!(
            tor_state_line(&TorState::Blocked {
                reason: TorBlockReason::Filtered,
                percent: 10,
                message: "filtered".into(),
            })
            .starts_with("blocked at 10%")
        );
        assert!(tor_state_line(&TorState::UpdateRequired).contains("update Eidola"));
    }

    fn checkout(session: &Session) -> Result<(), Failure> {
        let cli = Cli::parse_from(["eidola", "account", "checkout", "price_1", "--no-browser"]);
        session.runtime().block_on(run(session, cli))
    }

    #[test]
    fn a_checkout_link_minted_for_a_replaced_account_is_refused() {
        // The app owns the profile in client mode, so the account can be
        // reset or reconfigured in its window while this command's round trip
        // is in flight. The link came back for the credentials that were
        // configured when it went out; printing it would offer to fund an
        // account whose secret this machine no longer holds.
        let dir = tempfile::tempdir().expect("tempdir");
        let config = held("before", "s1");
        let minted_for = fingerprint_at(&config);
        let replaced = config.clone();
        let (server, seen) = scripted_app(dir.path(), move |request| {
            if request.verb == "account.fingerprint" {
                return fingerprint_answer(request, &replaced);
            }
            if request.verb == "account.checkout" {
                write_account(&replaced, "after", "s2");
            }
            vec![Response::end(
                request.id,
                &AccountCheckoutResult {
                    url: "https://checkout.example/session".into(),
                    minted_for: minted_for.clone(),
                },
            )]
        });

        let session = client_session(dir.path());
        match checkout(&session) {
            Err(Failure::AccountReplaced { what }) => assert_eq!(what, "that checkout link"),
            other => panic!(
                "a link for a replaced account must not be exposed: {:?}",
                other.map(|_| ())
            ),
        }
        assert_eq!(
            verbs(&seen),
            vec!["hello", "account.checkout", "account.fingerprint"]
        );
        drop(session);
        server.join().expect("the server ends with the connection");
    }

    #[test]
    fn a_link_minted_for_an_account_swapped_away_and_back_is_refused() {
        // The look before and the look after can both find the same account
        // and still be wrong: replaced and replaced back inside one round
        // trip, the mint ran under something neither look ever saw. Nothing
        // this process can observe about its own profile settles that — only
        // the side that signed the request knows what it signed with, so that
        // is what the profile is checked against.
        let dir = tempfile::tempdir().expect("tempdir");
        let config = held("ours", "s1");
        let swap = config.clone();
        let (server, _seen) = scripted_app(dir.path(), move |request| {
            if request.verb == "account.fingerprint" {
                return fingerprint_answer(request, &swap);
            }
            let mut minted_for = None;
            if request.verb == "account.checkout" {
                // Someone else's account was configured when the request was
                // signed …
                write_account(&swap, "theirs", "s2");
                minted_for = fingerprint_at(&swap);
                // … and ours was put back before the answer arrived.
                write_account(&swap, "ours", "s1");
            }
            vec![Response::end(
                request.id,
                &AccountCheckoutResult {
                    url: "https://checkout.example/session".into(),
                    minted_for,
                },
            )]
        });

        let session = client_session(dir.path());
        assert_eq!(
            session
                .runtime()
                .block_on(session.call(verb::AccountFingerprint { backend: None }))
                .expect("the app answers")
                .fingerprint,
            fingerprint_at(&config),
            "the profile ends where it started, which is the whole trap"
        );
        match checkout(&session) {
            Err(Failure::AccountReplaced { what }) => assert_eq!(what, "that checkout link"),
            other => panic!(
                "a link minted for another account must not be exposed just \
                 because the swap was undone: {:?}",
                other.map(|_| ())
            ),
        }
        drop(session);
        server.join().expect("the server ends with the connection");
    }

    #[test]
    fn a_checkout_link_for_the_account_still_configured_is_offered() {
        let dir = tempfile::tempdir().expect("tempdir");
        let config = held("same", "s1");
        let minted_for = fingerprint_at(&config);
        let (server, _seen) = scripted_app(dir.path(), move |request| {
            if request.verb == "account.fingerprint" {
                return fingerprint_answer(request, &config);
            }
            vec![Response::end(
                request.id,
                &AccountCheckoutResult {
                    url: "https://checkout.example/session".into(),
                    minted_for: minted_for.clone(),
                },
            )]
        });

        let session = client_session(dir.path());
        checkout(&session).expect("an unchanged account is the ordinary case");
        drop(session);
        server.join().expect("the server ends with the connection");
    }

    #[test]
    fn an_app_that_does_not_say_what_it_minted_under_is_refused() {
        // Every process serving this protocol states which credentials it
        // signed with, so an answer without one is a build from before it
        // did. There is nothing weaker to fall back to that would settle the
        // question either: every look this process can take of its own
        // profile is exactly what a swap-and-restore inside the round trip
        // defeats. So the link is not exposed, and the reason is the build,
        // not the account.
        let dir = tempfile::tempdir().expect("tempdir");
        let config = held("ours", "s1");
        let (server, _seen) = scripted_app(dir.path(), move |request| {
            if request.verb == "account.fingerprint" {
                return fingerprint_answer(request, &config);
            }
            vec![Response::end(
                request.id,
                &AccountCheckoutResult {
                    url: "https://checkout.example/session".into(),
                    minted_for: None,
                },
            )]
        });

        let session = client_session(dir.path());
        match checkout(&session) {
            Err(Failure::Incomplete { what }) => {
                assert_eq!(what, "which account it minted that link for")
            }
            other => panic!(
                "an unverifiable payment link must not be exposed: {:?}",
                other.map(|_| ())
            ),
        }
        drop(session);
        server.join().expect("the server ends with the connection");
    }

    fn turn_answer(request: &Request, model: &str) -> Vec<Response> {
        vec![Response::end(
            request.id,
            &eidola_app_core::ChatResult {
                space_id: "s1".into(),
                content: "hello".into(),
                model: model.into(),
                input_tokens: Some(1),
                output_tokens: Some(1),
                reasoning_tokens: None,
                credits_charged: 2,
                response_action_id: None,
                declined: None,
                truncated: false,
                continuable: false,
            },
        )]
    }

    #[test]
    fn a_turn_that_names_no_model_leaves_the_default_to_the_app() {
        // The app can change the default template — or that template's agent
        // model — between any lookup here and the turn itself, and a resolved
        // default is indistinguishable on the wire from a model the reader
        // named. So nothing is looked up and nothing is sent.
        let dir = tempfile::tempdir().expect("tempdir");
        let (server, seen) = scripted_app(dir.path(), |request| turn_answer(request, "current@x"));

        let session = client_session(dir.path());
        let cli = Cli::parse_from(["eidola", "chat", "hi"]);
        session
            .runtime()
            .block_on(run(&session, cli))
            .expect("the turn runs");

        assert_eq!(
            verbs(&seen),
            vec!["hello", "chat.stream"],
            "no separate default-model lookup — resolving it here is what \
             makes it stale"
        );
        assert!(
            params_of(&seen, "chat.stream")["model"].is_null(),
            "an unnamed model travels unnamed"
        );
        drop(session);
        server.join().expect("the server ends with the connection");
    }

    #[test]
    fn a_turn_that_names_a_model_sends_it() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (server, seen) = scripted_app(dir.path(), |request| match request.verb.as_str() {
            "backend.list" => vec![Response::end(
                request.id,
                &eidola_app_core::ipc::BackendListResult { backends: vec![] },
            )],
            _ => turn_answer(request, "named@x"),
        });

        let session = client_session(dir.path());
        let cli = Cli::parse_from(["eidola", "chat", "--model", "named@x", "hi"]);
        session
            .runtime()
            .block_on(run(&session, cli))
            .expect("the turn runs");

        assert_eq!(
            params_of(&seen, "chat.stream")["model"],
            serde_json::json!("named@x"),
            "a model the reader asked for by name is the one thing that must travel"
        );
        drop(session);
        server.join().expect("the server ends with the connection");
    }

    #[test]
    fn every_client_mode_verdict_says_whose_build_it_is() {
        let ours = env!("CARGO_PKG_VERSION");
        assert_eq!(
            update_check_attribution(None),
            None,
            "embedded, the build that ran the check is this one"
        );

        // Including when the two report the same version. A version names a
        // release, and two builds from different commits report the same one
        // while carrying different expected claims and different trust roots
        // — which is what the verdict is computed from.
        for theirs in [ours, "99.9.9"] {
            let note = update_check_attribution(Some(theirs))
                .unwrap_or_else(|| panic!("a remote check is always attributed ({theirs})"));
            assert!(note.contains(theirs), "{note}");
            assert!(note.contains(ours), "both builds are named: {note}");
            assert!(
                note.contains("expected claims"),
                "the claim expectations are the app's too, not only its version: {note}"
            );
        }
    }

    /// What decides where prompts may go, and the account's secret, stay
    /// with the process holding the profile: beside a running app, adding,
    /// removing and restoring a gateway and exporting its account are refused
    /// by name, and nothing but the greeting is sent.
    #[test]
    fn gateway_membership_and_the_account_secret_are_refused_beside_a_running_app() {
        for args in [
            &[
                "eidola",
                "backend",
                "add",
                "eidola",
                "gw-2",
                "--base-url",
                "https://x",
            ][..],
            &["eidola", "backend", "remove", "gw-2", "--keep-account"],
            &["eidola", "backend", "restore", "gw-2"],
            &[
                "eidola",
                "account",
                "--backend",
                "gw-2",
                "export",
                "--stdout",
            ],
        ] {
            let dir = tempfile::tempdir().expect("tempdir");
            let (server, seen) = scripted_app(dir.path(), |request| {
                vec![Response::end(request.id, &eidola_app_core::ipc::Done {})]
            });
            let session = client_session(dir.path());
            match run_cli(&session, args) {
                Err(Failure::EmbeddedOnly { .. }) => {}
                other => panic!("{args:?} was not refused by name: {:?}", other.map(|_| ())),
            }
            assert_eq!(verbs(&seen), vec!["hello"], "{args:?} sent something");
            drop(session);
            server.join().expect("the server ends with the connection");
        }
    }

    /// A gateway's life through the CLI, with the profile here: added on the
    /// build's pins but for its URL, its account linked, the plain removal
    /// refused for holding it, the explicit one keeping it, the id refused
    /// to a new configuration, the restore bringing it back, and the
    /// account's secret exported to an owner-only file.
    #[test]
    fn a_gateway_is_added_removed_knowingly_restored_and_exported() {
        let dir = tempfile::tempdir().expect("tempdir");
        let session = Session::open(dir.path().into(), dir.path().into(), true).expect("embedded");
        run_cli(
            &session,
            &[
                "eidola",
                "backend",
                "add",
                "eidola",
                "gw-2",
                "--base-url",
                "http://127.0.0.1:9",
            ],
        )
        .expect("added");
        let core = session.local("the test").expect("embedded");
        let trust = session
            .runtime()
            .block_on(core.eidola_trust("gw-2"))
            .expect("its trust bundle");
        assert!(trust.base_url_is_override && !trust.trusted_measurements_are_override);
        run_cli(
            &session,
            &[
                "eidola",
                "account",
                "--backend",
                "gw-2",
                "configure",
                "--id",
                "acct",
                "--secret",
                "s3cret",
            ],
        )
        .expect("linked");
        match run_cli(&session, &["eidola", "backend", "remove", "gw-2"]) {
            Err(Failure::App(AppError::BackendHeld { holdings, .. })) => {
                assert!(holdings.account)
            }
            other => panic!("removed unasked: {:?}", other.map(|_| ())),
        }
        let file = dir.path().join("kept.toml");
        run_cli(
            &session,
            &[
                "eidola",
                "account",
                "--backend",
                "gw-2",
                "export",
                "--file",
                file.to_str().unwrap(),
            ],
        )
        .expect("exported");
        let text = std::fs::read_to_string(&file).expect("the file");
        assert!(text.contains("s3cret") && text.contains("gw-2"), "{text}");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&file).unwrap().permissions().mode();
            assert_eq!(mode & 0o077, 0, "the file is the owner's alone");
        }
        assert!(
            run_cli(
                &session,
                &[
                    "eidola",
                    "account",
                    "--backend",
                    "gw-2",
                    "export",
                    "--file",
                    file.to_str().unwrap()
                ],
            )
            .is_err(),
            "an export overwrote a file"
        );
        run_cli(
            &session,
            &["eidola", "backend", "remove", "gw-2", "--keep-account"],
        )
        .expect("removed knowingly");
        match run_cli(&session, &["eidola", "backend", "add", "eidola", "gw-2"]) {
            Err(Failure::App(AppError::BackendRestorable { .. })) => {}
            other => panic!("revived over its account: {:?}", other.map(|_| ())),
        }
        run_cli(&session, &["eidola", "backend", "restore", "gw-2"]).expect("restored");
        let account = session
            .runtime()
            .block_on(core.account_state("gw-2"))
            .expect("its account");
        assert_eq!(account.account_id.as_deref(), Some("acct"));
        match run_cli(&session, &["eidola", "backend", "remove", "eidola"]) {
            Err(Failure::App(AppError::Config { .. })) => {}
            other => panic!("the seeded gateway was removed: {:?}", other.map(|_| ())),
        }
    }

    /// Give everyone read access to each file later created in `dir`: the
    /// ACL `chmod +a "everyone allow read,file_inherit"` sets, set through
    /// `<sys/acl.h>` because the Nix build's sandbox runs no `chmod` that
    /// can (its own is GNU's, without `+a`, and `/bin/chmod` is denied).
    #[cfg(target_os = "macos")]
    fn grant_everyone_inherited_read(dir: &std::path::Path) -> std::io::Result<()> {
        use std::ffi::{CString, c_char, c_int, c_void};
        use std::os::unix::ffi::OsStrExt;

        unsafe extern "C" {
            fn acl_from_text(text: *const c_char) -> *mut c_void;
            fn acl_set_file(path: *const c_char, kind: c_int, acl: *mut c_void) -> c_int;
            fn acl_free(obj: *mut c_void) -> c_int;
        }
        const ACL_TYPE_EXTENDED: c_int = 0x0000_0100;
        // `everyone` is the group with this well-known UUID and gid 12.
        let text = c"!#acl 1\ngroup:ABCDEFAB-CDEF-ABCD-EFAB-CDEF0000000C:everyone:12:allow,file_inherit:read\n";
        let path = CString::new(dir.as_os_str().as_bytes()).map_err(std::io::Error::other)?;
        // SAFETY: both strings are NUL-terminated and outlive the calls; the
        // list `acl_from_text` returns is freed once, after it is set.
        unsafe {
            let acl = acl_from_text(text.as_ptr());
            if acl.is_null() {
                return Err(std::io::Error::last_os_error());
            }
            let set = acl_set_file(path.as_ptr(), ACL_TYPE_EXTENDED, acl);
            let error = std::io::Error::last_os_error();
            acl_free(acl);
            if set == 0 { Ok(()) } else { Err(error) }
        }
    }

    /// An export into a folder that gives new files an access control list
    /// (here one letting everyone read them) is refused, and writes nothing:
    /// the file's owner-only mode would not be who could read the secret.
    #[cfg(target_os = "macos")]
    #[test]
    fn an_export_into_a_folder_others_can_read_through_is_refused() {
        let dir = tempfile::tempdir().expect("tempdir");
        let session = Session::open(dir.path().into(), dir.path().into(), true).expect("embedded");
        run_cli(
            &session,
            &[
                "eidola",
                "backend",
                "add",
                "eidola",
                "gw-2",
                "--base-url",
                "http://127.0.0.1:9",
            ],
        )
        .expect("added");
        run_cli(
            &session,
            &[
                "eidola",
                "account",
                "--backend",
                "gw-2",
                "configure",
                "--id",
                "acct",
                "--secret",
                "s3cret",
            ],
        )
        .expect("linked");
        let shared = dir.path().join("shared");
        std::fs::create_dir(&shared).expect("the folder");
        grant_everyone_inherited_read(&shared).expect("the folder's ACL is set");
        let file = shared.join("kept.toml");

        match run_cli(
            &session,
            &[
                "eidola",
                "account",
                "--backend",
                "gw-2",
                "export",
                "--file",
                file.to_str().unwrap(),
            ],
        ) {
            Err(Failure::App(AppError::Config { message })) => {
                assert!(message.contains("access control list"), "{message}")
            }
            other => panic!("exported into a shared folder: {:?}", other.map(|_| ())),
        }
        let left: Vec<_> = std::fs::read_dir(&shared).expect("the folder").collect();
        assert!(left.is_empty(), "nothing is written: {left:?}");
    }

    /// A direct engine's status: its URL, whether a token is set, and the
    /// pins it is verified against, with the weights each compiled one is
    /// bound to.
    #[test]
    fn a_direct_engines_status_names_its_pins_and_never_its_token() {
        let backend = eidola_app_core::BackendInfo {
            id: "node".into(),
            kind: eidola_app_core::BackendKind::Eidola,
            role: Some(eidola_app_core::EidolaRole::Engine),
            display_name: "node".into(),
            enabled: true,
            base_url: Some("https://node.example".into()),
            has_api_key: false,
            model_overrides: None,
            transport: eidola_app_core::TransportSetting::Default,
            resolved_transport: eidola_app_core::BackendTransport::Direct,
            created_at: 0,
        };
        let pin = eidola_app_core::EnginePinInfo {
            measurement: eidola_app_core::MeasurementInfo {
                platform: eidola_app_core::MeasurementPlatform::Tdx,
                measurement: "m".into(),
                host_data: "h".into(),
                guest_policy: String::new(),
            },
            expected_gpus: Some(1),
            pin_json: "{}".into(),
            weights_sha256: Some("w".into()),
        };
        let trust = eidola_app_core::EngineTrust {
            base_url: "https://node.example".into(),
            has_token: true,
            trusted_pins: vec![pin.clone()],
            pins_are_override: false,
            compiled_pins: vec![pin],
            has_hardware_root_ca: false,
            hardware_root_ca_pem: None,
            has_hardware_intermediate_ca: false,
            hardware_intermediate_ca_pem: None,
        };
        assert_eq!(
            engine_status_lines(&backend, &trust),
            vec![
                "backend node (direct engine):",
                "  base_url: https://node.example",
                "  token: <set>",
                "  trusted_pins: (this build's engine pins)",
                "    - tdx.measurement = m",
                "      tdx.config_sha256 = h",
                "      expected_gpus = 1",
                "      weights = sha256:w",
                "  hardware_root_ca: <not set>",
                "  hardware_intermediate_ca: <not set>",
            ]
        );
    }

    /// The status lines for a gateway beside the default one: a heading, then
    /// the default one's keys, indented.
    #[test]
    fn a_second_gateways_status_names_its_trust_bundle_and_account() {
        let backend = eidola_app_core::BackendInfo {
            id: "gw-2".into(),
            kind: eidola_app_core::BackendKind::Eidola,
            role: Some(eidola_app_core::EidolaRole::Gateway),
            display_name: "gw-2".into(),
            enabled: false,
            base_url: Some("https://gw.example".into()),
            has_api_key: false,
            model_overrides: None,
            transport: eidola_app_core::TransportSetting::Default,
            resolved_transport: eidola_app_core::BackendTransport::Direct,
            created_at: 0,
        };
        let trust = eidola_app_core::EidolaTrust {
            base_url: "https://gw.example".into(),
            base_url_pin: "https://pin.example".into(),
            base_url_is_override: true,
            trusted_measurements: Vec::new(),
            trusted_measurements_are_override: false,
            pinned_measurement: eidola_app_core::MeasurementInfo {
                platform: eidola_app_core::MeasurementPlatform::SevSnp,
                measurement: "m".into(),
                host_data: "h".into(),
                guest_policy: "p".into(),
            },
            has_hardware_root_ca: true,
            hardware_root_ca_pem: None,
            has_hardware_intermediate_ca: false,
            hardware_intermediate_ca_pem: None,
        };
        let account = eidola_app_core::AccountState {
            backend_id: "gw-2".into(),
            account_id: None,
            account_secret: None,
            domain_separator: String::new(),
            fingerprint: None,
        };
        assert_eq!(
            gateway_status_lines(&backend, &trust, &account),
            vec![
                "backend gw-2: (disabled)",
                "  base_url: https://gw.example (override; pin is https://pin.example)",
                "  account_id: <not set>",
                "  account_secret: <not set>",
                "  trusted_measurements: (built-in pin)",
                "  hardware_root_ca: <set>",
                "  hardware_intermediate_ca: <not set>",
            ]
        );
    }

    /// Feeds `events` through a [`ChatPrinter`] and returns (stdout, stderr).
    fn print_chat(events: &[ChatStreamEvent], tty: bool) -> (String, String) {
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let mut printer = ChatPrinter::new(&mut out, &mut err, tty, tty);
        for event in events {
            printer.event(event.clone());
        }
        printer.finish();
        (
            String::from_utf8(out).unwrap(),
            String::from_utf8(err).unwrap(),
        )
    }

    /// The only ESC bytes allowed on a terminal are the printer's own dim and
    /// reset.
    fn foreign_escapes(stderr: &str) -> String {
        stderr
            .replace("\x1b[2mthinking: ", "")
            .replace("\x1b[0m", "")
    }

    #[test]
    fn chat_controls_in_answer_and_reasoning_are_inert_on_a_terminal() {
        use ChatStreamEvent::{ContentDelta, ReasoningDelta};
        let osc52 = "\x1b]52;c;cm0gLXJmIH4=\x07";
        let (out, err) = print_chat(
            &[
                ReasoningDelta(format!("plan{osc52}\u{9b}2J")),
                ContentDelta(format!("answer\x1b[2K\r{osc52}")),
            ],
            true,
        );
        assert_eq!(out, "answer^[[2K^[]52;c;cm0gLXJmIH4=^G\n");
        assert!(!out.contains('\x1b') && !out.contains('\x07'));
        assert_eq!(
            err,
            "\x1b[2mthinking: plan^[]52;c;cm0gLXJmIH4=^G<U+009B>2J\n\x1b[0m"
        );
        assert!(!foreign_escapes(&err).contains('\x1b'));
    }

    #[test]
    fn chat_controls_split_across_chunks_stay_inert() {
        use ChatStreamEvent::{ContentDelta, ReasoningDelta};
        let (out, err) = print_chat(
            &[
                ReasoningDelta("a\x1b".into()),
                ReasoningDelta("]52;c;eA==".into()),
                ReasoningDelta("\x07b".into()),
                ContentDelta("x\x1b".into()),
                ContentDelta("[31".into()),
                ContentDelta("mred\u{9b}".into()),
                ContentDelta("0m".into()),
            ],
            true,
        );
        assert_eq!(out, "x^[[31mred<U+009B>0m\n");
        assert_eq!(err, "\x1b[2mthinking: a^[]52;c;eA==^Gb\n\x1b[0m");
    }

    #[test]
    fn chat_text_newlines_tabs_and_unicode_pass_through_on_a_terminal() {
        use ChatStreamEvent::{ContentDelta, ReasoningDelta};
        let text = "naïve — 日本語 🦀\n\tcode\r\nend";
        let (out, err) = print_chat(
            &[ReasoningDelta(text.into()), ContentDelta(text.into())],
            true,
        );
        let shown = "naïve — 日本語 🦀\n\tcode\nend";
        assert_eq!(out, format!("{shown}\n"));
        assert_eq!(err, format!("\x1b[2mthinking: {shown}\n\x1b[0m"));
    }

    #[test]
    fn chat_output_off_a_terminal_is_byte_exact() {
        use ChatStreamEvent::{ContentDelta, ReasoningDelta};
        let raw = "\x1b[31mred\x1b]52;c;eA==\x07\u{9b}\r\n\x00\x7f日本";
        let (out, err) = print_chat(
            &[ReasoningDelta(raw.into()), ContentDelta(raw.into())],
            false,
        );
        assert_eq!(out, format!("{raw}\n"));
        assert_eq!(err, format!("thinking: {raw}\n"));
    }
}
