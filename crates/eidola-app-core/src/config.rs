use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use tinfoil_verifier::{AllowedMeasurement, PlatformMeasurement, SevSnpPin};

use crate::error::AppError;

/// The expected domain separator for credential operations: the deployment's
/// (`eidola_common::spend_credentials::DOMAIN_SEPARATOR`), unless a backend
/// overrides it.
///
/// Checked against the server's advertised domain separator before issuing or
/// spending any credential. An exact match is required to prevent a malicious
/// operator from silently partitioning users into smaller anonymity sets.
pub const DEFAULT_DOMAIN_SEPARATOR: &str = eidola_common::spend_credentials::DOMAIN_SEPARATOR;

/// Embedded fallback for the inference model. The `default_model` config key
/// is gone (Participants v1); this is the model the seeded "Default" space
/// template's agent participant carries, and the last-resort fallback when a
/// space or template has no resolvable agent model.
///
/// The same in every build: a hosted model, so a fresh profile's first
/// conversation needs nothing on this machine but an account.
pub const DEFAULT_MODEL: &str = HOSTED_DEFAULT_MODEL;

/// The hosted default model: a tag of the Eidola model catalog (`models/`),
/// bare so it routes to the `eidola` backend and follows the tag as it moves.
/// A test holds it to a current catalog row.
pub const HOSTED_DEFAULT_MODEL: &str = "qwen3.5-2b";

/// Well-known id of the seeded "Default" space template — the compiled-in
/// value [`Config::default_template`] resolves to when the user has set no
/// `default_template` override. Stable across installs so the seed is
/// idempotent (see `db::ensure_default_participants`) and the config resolver
/// always has a live target.
pub const DEFAULT_TEMPLATE_ID: &str = "00000000-0000-7000-8000-000000000010";

/// The base type-scale factor (`1.0` = the app's designed sizes). Applied as a
/// single multiplier over the whole type ramp — the theme's UI font size (which
/// gpui-component uses as the window `rem_size`, so every `rems()`-relative
/// measurement, line height, and padding rides it) and the prose reading size.
/// Persisted so a user's chosen size survives restarts; adjusted through the
/// GUI's View → Actual Size / Zoom In / Zoom Out.
pub const FONT_SCALE_DEFAULT: f32 = 1.0;
/// The smallest allowed [`Config::font_scale`] — a sane floor so text can't be
/// shrunk to illegibility.
pub const FONT_SCALE_MIN: f32 = 0.8;
/// The largest allowed [`Config::font_scale`] — a ceiling that keeps even the
/// prose ramp's h1 (2.5×) from blowing the window apart, while still doubling
/// the base size for low-vision users.
pub const FONT_SCALE_MAX: f32 = 2.0;
/// The discrete zoom ladder Zoom In / Zoom Out step through (ascending). Chosen
/// so each step is a perceptible but not jarring jump; `1.0` is the anchor
/// Actual Size resets to.
pub const FONT_SCALE_STEPS: &[f32] = &[0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0];

/// Clamp an arbitrary scale into the allowed range (and coerce a non-finite
/// value back to the default), so a hand-edited or corrupt config can never
/// wedge the UI at an unusable size.
pub fn clamp_font_scale(scale: f32) -> f32 {
    if !scale.is_finite() {
        return FONT_SCALE_DEFAULT;
    }
    scale.clamp(FONT_SCALE_MIN, FONT_SCALE_MAX)
}

/// The next ladder step strictly above `current` (Zoom In), saturating at
/// [`FONT_SCALE_MAX`]. Snaps to the ladder from any starting value.
pub fn font_scale_step_up(current: f32) -> f32 {
    let current = clamp_font_scale(current);
    FONT_SCALE_STEPS
        .iter()
        .copied()
        .find(|s| *s > current + 1e-3)
        .unwrap_or(FONT_SCALE_MAX)
}

/// The next ladder step strictly below `current` (Zoom Out), saturating at
/// [`FONT_SCALE_MIN`].
pub fn font_scale_step_down(current: f32) -> f32 {
    let current = clamp_font_scale(current);
    FONT_SCALE_STEPS
        .iter()
        .rev()
        .copied()
        .find(|s| *s < current - 1e-3)
        .unwrap_or(FONT_SCALE_MIN)
}

/// The day/night axis of the circadian theme: which palette family is
/// active. `System` tracks the OS light/dark appearance; `Day`/`Night` pin
/// one family; `Auto` switches on the sun — between (timezone-approximated)
/// sunrise and sunset is day, falling back to a fixed 06:00–18:00 window
/// when the timezone yields no coordinates.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AppearanceSetting {
    System,
    Day,
    Night,
    #[default]
    Auto,
}

/// The time-of-day axis of the circadian theme. `On` follows the sun: the
/// palette takes on the character of the light at the current hour — bluish
/// around sunrise, neutral at solar noon/midnight, warm orange around
/// sunset — with sunrise/sunset approximated from the system timezone's
/// tzdb coordinates (clock-only fallback when the zone has none). `Off`
/// pins the character to the user's [`LightCharacter`] choice instead.
/// Values are strings (not a bool) so future variants extend rather than
/// break the config key.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimeOfDayTint {
    #[default]
    On,
    Off,
}

/// The character of the light the palettes render under — the value the
/// time-of-day axis animates when it is `On`, and the user's fixed choice
/// (config key `light_character`) when it is `Off`. `Neutral` is the
/// untinted anchor palette; the other two are derived from it by the GUI's
/// tint machinery. The aliases accept the pre-rename values (`bluish` /
/// `orange`) so an existing config file keeps parsing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LightCharacter {
    /// Dawn / sunrise — the cool blue cast of early light.
    #[serde(alias = "bluish")]
    Cool,
    /// Noon / midnight — the anchor palettes, no cast.
    #[default]
    Neutral,
    /// Sunset / dusk — the warm orange/red of low sun.
    #[serde(alias = "orange")]
    Warm,
}

/// A stable, non-revealing name for an account's credential pair.
///
/// Two questions get confused if only the account id is compared: "is this
/// the same account?" and "is this the same credential pair?". A profile can
/// be reset and reconfigured with the same id and a different secret, so the
/// id alone cannot tell a caller that what it is holding was minted under
/// what is here now. Folding both together answers the second question,
/// which is the one that matters to anything binding a result to the
/// credentials that produced it.
///
/// **The secret itself never leaves the profile.** This is a one-way digest
/// over a server-generated, high-entropy secret, and it is compared, never
/// reversed — which is what lets the answer travel to a caller that has no
/// business holding credentials.
pub fn fingerprint_of(id: &str, secret: &str) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    // Domain-separated, and length-prefixed so no two different pairs can
    // hash the same bytes by moving the boundary between them.
    hasher.update(b"eidola.account-fingerprint.v1\0");
    hasher.update((id.len() as u64).to_be_bytes());
    hasher.update(id.as_bytes());
    hasher.update((secret.len() as u64).to_be_bytes());
    hasher.update(secret.as_bytes());
    let digest = hasher.finalize();
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// What an account's recovery file holds (`account-recovery-<id>.toml`,
/// beside the config): a created account the profile could not keep, written
/// owner-only and whole ([`save_private_file`]) so the secret outlives a
/// caller that dropped the error carrying it. The keys are the ones the
/// account is linked with (`eidola account configure <account_id>
/// <account_secret>`); `backend` names the Eidola backend it was created at.
#[derive(Debug, Serialize, Deserialize)]
pub struct AccountRecovery {
    pub backend: String,
    pub account_id: String,
    pub account_secret: String,
}

impl AccountRecovery {
    /// The file's text.
    pub(crate) fn to_toml(&self) -> Result<String, AppError> {
        toml::to_string_pretty(self).map_err(|e| AppError::Config {
            message: format!("failed to serialize an account recovery file: {e}"),
        })
    }
}

fn default_config_dir() -> Option<PathBuf> {
    dirs::config_dir().map(|d| d.join("eidola"))
}

/// Returns the default config file path: `<config_dir>/eidola/config.toml`.
pub fn default_config_path() -> Option<PathBuf> {
    default_config_dir().map(|d| d.join("config.toml"))
}

/// Returns the default data directory: `<data_dir>/eidola/`.
pub fn default_data_dir() -> Option<PathBuf> {
    dirs::data_dir().map(|d| d.join("eidola"))
}

/// The two roots of a desktop profile, resolved together before opening
/// the database or looking for its owner. Resolution never creates files.
#[cfg(feature = "desktop")]
#[derive(Debug)]
pub struct ProfileDirs {
    pub config: PathBuf,
    pub data: PathBuf,
    /// Preserve an explicit selection across a GUI relaunch, even if the
    /// launcher does not inherit this process's environment.
    pub root: Option<String>,
}

#[cfg(feature = "desktop")]
impl ProfileDirs {
    /// `--profile-dir` takes precedence over `EIDOLA_PROFILE_DIR`. A bad
    /// override must never silently select the user's ordinary profile.
    pub fn resolve(flag: Option<&str>) -> Result<Self, AppError> {
        let root = flag
            .map(std::ffi::OsString::from)
            .or_else(|| std::env::var_os("EIDOLA_PROFILE_DIR"));
        if let Some(root) = root {
            // The database path and the updater's relaunch args are strings.
            // Lossy conversion could open a different file than we locked.
            let root = root.into_string().map_err(|_| AppError::Config {
                message: "EIDOLA_PROFILE_DIR must be valid UTF-8".into(),
            })?;
            let path = Path::new(&root);
            if !path.is_absolute() {
                return Err(AppError::Config {
                    message: "--profile-dir or EIDOLA_PROFILE_DIR must be an absolute path".into(),
                });
            }
            // The database owner tightens permissions on its directory.
            // Never chmod the caller's chosen parent.
            return Ok(Self {
                config: path.join("config"),
                data: path.join("data"),
                root: Some(root),
            });
        }
        let missing = |what: &str| AppError::Config {
            message: format!("could not determine the Eidola {what} directory for this account"),
        };
        Ok(Self {
            config: default_config_dir().ok_or_else(|| missing("configuration"))?,
            data: default_data_dir().ok_or_else(|| missing("data"))?,
            root: None,
        })
    }
}

/// User-facing client config, deserialized from `config.toml`. Fields
/// prefixed with `*_override` carry the user's overrides; the resolved
/// values are exposed through resolver methods that fall back to a
/// compiled-in default when no override is set.
///
/// Neither an Eidola backend's connection + trust bundle (base URL, trusted
/// measurements, hardware CAs) nor its account lives here: the bundle is on
/// the backend's row and the account beside it, in the database
/// (`backend_account`). Config is purely the client's preferences,
/// resolvable without the database.
///
/// Keys this build does not read are kept as they were across every
/// rewrite ([`Config::unrecognized`]), so a key written by another build —
/// an account an older one kept here among them — is never lost to a
/// preference change.
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct Config {
    /// The UUID of the `space_template` new spaces are instantiated from.
    /// `None` = the seeded "Default" template ([`DEFAULT_TEMPLATE_ID`]).
    /// Replaces the removed `default_model` key (Participants v1).
    #[serde(
        rename = "default_template",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub default_template_override: Option<String>,
    /// An alternate releases location, for dev/test fixture servers: a URL
    /// that serves `<url>/latest/download/release.json` the way a GitHub
    /// repository's releases do. Same `*_override` pattern as `base_url`:
    /// the resolved location comes from [`Config::update_releases_url`],
    /// which falls back to the trust-root pin.
    #[serde(
        rename = "update_feed",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub update_feed_override: Option<String>,
    /// Explicit path to the `llama-server` binary the local engines run.
    /// `None` = the bundled engine (`EIDOLA_LLAMA_SERVER`, then the sibling
    /// of the running executable); resolution lives in
    /// `local_models::resolve_local_engine`.
    #[serde(
        rename = "llama_server_path",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub llama_server_path_override: Option<String>,
    /// Circadian theme, day/night axis. `None` = the default (`auto`).
    #[serde(
        rename = "appearance",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub appearance_override: Option<AppearanceSetting>,
    /// Circadian theme, time-of-day axis. `None` = the default (`on`).
    #[serde(
        rename = "time_of_day_tint",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub time_of_day_tint_override: Option<TimeOfDayTint>,
    /// Circadian theme, fixed light character (used when the time-of-day
    /// axis is `off`). `None` = the default (`neutral`).
    #[serde(
        rename = "light_character",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub light_character_override: Option<LightCharacter>,
    /// Base type-scale factor (`1.0` = designed sizes). `None` = the default
    /// ([`FONT_SCALE_DEFAULT`]). The resolver clamps any stored value into
    /// `[FONT_SCALE_MIN, FONT_SCALE_MAX]`.
    #[serde(
        rename = "font_scale",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub font_scale_override: Option<f32>,
    /// The presentation layer's stored display-language preference — an
    /// **opaque** string this crate never interprets. `None` means "follow the
    /// system"; any other value is a tag the presentation layer resolves
    /// against whatever languages it ships. Kept here because config is where
    /// the client's persisted preferences live (beside `appearance` and
    /// `font_scale`), and deliberately unparsed: app-core stays locale-free
    /// and keeps returning typed errors, so an unrecognized value can only
    /// ever be a presentation-layer decision, never a load failure here.
    #[serde(rename = "language", default, skip_serializing_if = "Option::is_none")]
    pub language_override: Option<String>,
    /// Every key this build does not read, as the file had it, written back
    /// unchanged.
    #[serde(flatten)]
    pub unrecognized: std::collections::BTreeMap<String, toml::Value>,
}

impl Config {
    /// The space template new spaces are instantiated from: the user's
    /// `default_template` override if set, otherwise the seeded "Default"
    /// template ([`DEFAULT_TEMPLATE_ID`]). Callers should still verify the
    /// resolved id names a *live* (non-removed) template and fall back to the
    /// seeded default if it doesn't (the resolver can't reach the DB).
    pub fn default_template(&self) -> &str {
        self.default_template_override
            .as_deref()
            .unwrap_or(DEFAULT_TEMPLATE_ID)
    }

    /// The circadian day/night axis: the user's `appearance` override if
    /// set, otherwise `auto` (follow the sun).
    pub fn appearance(&self) -> AppearanceSetting {
        self.appearance_override.unwrap_or_default()
    }

    /// The circadian time-of-day axis: the user's `time_of_day_tint`
    /// override if set, otherwise `on`.
    pub fn time_of_day_tint(&self) -> TimeOfDayTint {
        self.time_of_day_tint_override.unwrap_or_default()
    }

    /// The fixed light character used while the time-of-day axis is `off`:
    /// the user's `light_character` override if set, otherwise `neutral`.
    pub fn light_character(&self) -> LightCharacter {
        self.light_character_override.unwrap_or_default()
    }

    /// The resolved base type-scale factor: the user's `font_scale` override
    /// (clamped into the allowed range) if set, otherwise
    /// [`FONT_SCALE_DEFAULT`].
    pub fn font_scale(&self) -> f32 {
        self.font_scale_override
            .map(clamp_font_scale)
            .unwrap_or(FONT_SCALE_DEFAULT)
    }

    /// The stored display-language preference, or `None` for "follow the
    /// system". Blank/whitespace is normalized to `None` on read as well as on
    /// write, so a hand-edited `language = ""` means the same thing as an
    /// absent key. The value is returned verbatim otherwise — resolving it is
    /// the presentation layer's job.
    pub fn language(&self) -> Option<&str> {
        self.language_override
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
    }

    /// The releases location the update checker reads: the `update_feed`
    /// override when set, otherwise the trust-root pin
    /// (`UPDATE_RELEASES_URL`, the repository's GitHub releases). Never
    /// ends in `/`. Where releases are found is not a trust decision —
    /// whatever is found there is verified against the embedded trust root
    /// all the same (`crate::updater`).
    pub fn update_releases_url(&self) -> String {
        match self.update_feed_override.as_deref() {
            Some(base) => base.trim_end_matches('/').to_string(),
            None => crate::trust_root::UPDATE_RELEASES_URL.to_string(),
        }
    }

    /// Load config from `path`, returning defaults if the file is missing or
    /// unparseable.
    pub fn load_from(path: &Path) -> Config {
        let Ok(contents) = fs::read_to_string(path) else {
            return Config::default();
        };
        Self::parse_lenient(&contents)
    }

    /// [`Config::load_from`]'s reading of a file's text.
    pub(crate) fn parse_lenient(contents: &str) -> Config {
        toml::from_str(contents).unwrap_or_default()
    }

    /// Load config from `path` **to write it back**: a missing file is the
    /// defaults, but one that cannot be read or parsed is an error. Every
    /// setter rewrites the whole file, keys this build does not read
    /// included, so reading an unparseable file as defaults (what
    /// [`Config::load_from`] does, which is right for display) would save
    /// those defaults over every preference — and over whatever another build
    /// kept here — on the next preference change.
    pub fn load_for_update(path: &Path) -> Result<Config, AppError> {
        let contents = match fs::read_to_string(path) {
            Ok(contents) => contents,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Config::default()),
            Err(e) => {
                return Err(AppError::Config {
                    message: format!("failed to read {}: {e}", path.display()),
                });
            }
        };
        Self::parse_for_update(&contents, path)
    }

    /// [`Config::load_for_update`]'s reading of a file's text; `path` names
    /// the file in an error.
    pub(crate) fn parse_for_update(contents: &str, path: &Path) -> Result<Config, AppError> {
        // Where, never what: the parser's `Display` quotes the failing source
        // line and its message can quote a value, and this file may hold a
        // secret (a key an older build kept here, kept as it was; a partial
        // write that leaves `account_secret = "…` unterminated fails on
        // exactly that line). The text reaches a settings alert, so it names
        // the position only.
        toml::from_str(contents).map_err(|e| {
            let at = e
                .span()
                .map(|span| {
                    let before = &contents[..span.start.min(contents.len())];
                    let line = before.matches('\n').count() + 1;
                    let column = before.rsplit('\n').next().unwrap_or("").chars().count() + 1;
                    format!(" (line {line}, column {column})")
                })
                .unwrap_or_default();
            AppError::Config {
                message: format!(
                    "{} is not valid{at}; fix or move it aside (nothing was written)",
                    path.display()
                ),
            }
        })
    }

    /// The file's text.
    pub(crate) fn to_toml(&self) -> Result<String, AppError> {
        toml::to_string_pretty(self).map_err(|e| AppError::Config {
            message: format!("failed to serialize config: {e}"),
        })
    }

    /// Serialize and write the config to `path`, creating parent directories
    /// as needed. The file is replaced whole — written beside it, synced, then
    /// renamed over — so a reader or a crash never sees it truncated, and on
    /// Unix it is created owner-only, since it may hold a secret a build kept
    /// here.
    ///
    /// `Ok` means the new file is in place: the rename is the commit. The
    /// directory syncs that follow it make the rename crash-durable; one that
    /// fails is logged rather than returned, because the file has already been
    /// replaced and an `Err` would tell the caller its bytes were not saved
    /// when every later read will find them.
    pub fn save_to(&self, path: &Path) -> Result<(), AppError> {
        save_private_file(path, &self.to_toml()?)
    }
}

/// Replace the file at `path` with `contents`, whole — written beside it,
/// synced, then renamed over, owner-only on Unix — so a reader or a crash
/// never sees it truncated: [`Config::save_to`]'s write, for any file that
/// may hold a secret (the config, an account's recovery file). `Ok` means
/// the new file is in place. An access control list the file inherits from
/// its folder is kept: that folder is the profile's, which holds the database
/// and its secrets too.
pub(crate) fn save_private_file(path: &Path, contents: &str) -> Result<(), AppError> {
    write_private_file(path, contents, Acl::Kept)
}

/// [`save_private_file`] for a secret written where the reader chose
/// (`AppCore::export_account`), whose folder this profile does not vouch for:
/// refused, before the file holds a byte, when the new file came out of its
/// creation with an access control list — one its folder gives new files —
/// since who could read it would then be more than its owner-only mode says.
/// The file is removed rather than stripped: a reader that opened it in the
/// meantime would keep its descriptor, but never gets a byte of the secret.
// wasm32 has no `export_account`: a host's profile has no folders to export into.
#[cfg_attr(target_family = "wasm", expect(dead_code))]
pub(crate) fn export_private_file(path: &Path, contents: &str) -> Result<(), AppError> {
    write_private_file(path, contents, Acl::Refused)
}

/// Whether [`write_private_file`] writes into a new file that has an access
/// control list.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Acl {
    Kept,
    Refused,
}

/// Why a new file's access control list refuses a [`export_private_file`],
/// or `None` when it has none.
fn acl_refusal(file: &fs::File, path: &Path) -> Option<AppError> {
    let why = match crate::file_acl::on_file(file) {
        Ok(false) => return None,
        Ok(true) => "its folder gives new files an access control list, which could let \
                     others read the secret it would hold; choose another folder"
            .to_string(),
        Err(e) => format!(
            "whether its folder gives new files an access control list, which could let \
             others read the secret it would hold, could not be checked: {e}"
        ),
    };
    Some(AppError::Config {
        message: format!("nothing was written to {}: {why}", path.display()),
    })
}

fn write_private_file(path: &Path, contents: &str, acl: Acl) -> Result<(), AppError> {
    use std::io::Write;

    // Directories created here are synced in *their* parents below, after
    // the rename: a directory's own entry lives one level up, and the
    // parent sync at the end covers only entries inside the config
    // directory. On a fresh profile that is the whole `eidola` directory.
    let mut created_dirs = Vec::new();
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        let mut dir = Some(parent);
        while let Some(d) = dir.filter(|d| !d.as_os_str().is_empty() && !d.exists()) {
            created_dirs.push(d.to_path_buf());
            dir = d.parent();
        }
        fs::create_dir_all(parent).map_err(|e| AppError::Config {
            message: format!("failed to create config directory: {e}"),
        })?;
    }
    let write_err = |e: std::io::Error| AppError::Config {
        message: format!("failed to write config: {e}"),
    };
    // One temporary file per call, never a shared name: two saves can
    // overlap (a background account create against a GUI preference
    // write), and with one shared sibling the second could unlink the
    // first's open file and the first then rename the second's
    // half-written one into place — a torn file, and possibly the only
    // copy of the account secret. With its own name, a call can only
    // publish the bytes it wrote and synced; `create_new` makes that a
    // guarantee rather than a convention. A crash between create and
    // rename leaves a `config.toml.<id>.tmp` behind, owner-only;
    // [`sweep_stale_temporaries`] removes it under the update lock.
    let tmp = path.with_extension(format!("toml.{}.tmp", uuid::Uuid::new_v4().simple()));
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    // The file is closed at the end of this block, before it is removed
    // or renamed.
    let written = {
        let mut file = options.open(&tmp).map_err(write_err)?;
        let refused = (acl == Acl::Refused)
            .then(|| acl_refusal(&file, path))
            .flatten();
        match refused {
            Some(refusal) => Err(refusal),
            None => file
                .write_all(contents.as_bytes())
                .and_then(|()| file.sync_all())
                .map_err(write_err),
        }
    };
    if let Err(e) = written {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        write_err(e)
    })?;
    // `sync_all` above made the temporary's *contents* durable; the
    // rename is an entry in the parent directory, which is its own
    // metadata and on most filesystems is not durable until the directory
    // is synced too. Without this, a crash right after the first account
    // save returns could lose the file — the only copy of the secret —
    // despite the successful result.
    #[cfg(unix)]
    {
        let sync_dir = |dir: &Path| {
            let dir = if dir.as_os_str().is_empty() {
                Path::new(".")
            } else {
                dir
            };
            if let Err(e) = fs::File::open(dir).and_then(|dir| dir.sync_all()) {
                eprintln!(
                    "eidola: saved {} but could not sync {}: {e}",
                    path.display(),
                    dir.display()
                );
            }
        };
        sync_dir(path.parent().unwrap_or(Path::new(".")));
        // Deepest first is not required; each created directory's entry
        // is made durable in the directory that holds it.
        for created in &created_dirs {
            if let Some(holder) = created.parent() {
                sync_dir(holder);
            }
        }
    }
    #[cfg(not(unix))]
    let _ = created_dirs;
    Ok(())
}

/// Remove the temporaries a crashed [`Config::save_to`] of `path` left behind
/// (`<name>.<32 hex>.tmp` beside it — owner-only, and holding whatever the
/// file held, any secret included).
///
/// Only safe where no save of `path` can be in flight: the caller holds the
/// lock every save of `path` is made under (`Inner::update_config`), and that
/// lock belongs to the one `AppCore` that may write this profile, since the
/// database's exclusive lock refuses a second. Best effort: a temporary that
/// cannot be removed is left for the next update.
#[cfg(not(target_family = "wasm"))]
pub(crate) fn sweep_stale_temporaries(path: &Path) {
    let (Some(dir), Some(name)) = (path.parent(), path.file_name().and_then(|n| n.to_str())) else {
        return;
    };
    let dir = if dir.as_os_str().is_empty() {
        Path::new(".")
    } else {
        dir
    };
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let file_name = entry.file_name();
        let Some(id) = file_name
            .to_str()
            .and_then(|n| n.strip_prefix(name))
            .and_then(|n| n.strip_prefix('.'))
            .and_then(|n| n.strip_suffix(".tmp"))
        else {
            continue;
        };
        if id.len() == 32 && id.bytes().all(|b| b.is_ascii_hexdigit()) {
            let _ = fs::remove_file(entry.path());
        }
    }
}

// ---------------------------------------------------------------------------
// Measurement parsing helpers
// ---------------------------------------------------------------------------

/// The trust-spec form a trusted server measurement is written in:
/// `<measurement>:<host_data>:<guest_policy>` for an SEV-SNP launch identity,
/// and `tdx:<mrtd>:<config hash>` for this build's own pin when it is TDX.
pub const TRUST_SPEC_FORM: &str = "<measurement>:<host_data>:<guest_policy>";

/// The prefix of a TDX trust spec.
const TDX_SPEC_PREFIX: &str = "tdx:";

/// Read a backend row's stored trust overrides: an array of whole pins.
/// An SEV-SNP entry may also be a bare [`SevSnpPin`], as 0.1.x wrote it.
pub(crate) fn read_trusted_measurements(
    json: Option<&str>,
) -> Result<Vec<AllowedMeasurement>, AppError> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Stored {
        Pin(AllowedMeasurement),
        BareSevSnp(SevSnpPin),
    }
    let Some(json) = json.filter(|json| !json.trim().is_empty()) else {
        return Ok(Vec::new());
    };
    let stored: Vec<Stored> = serde_json::from_str(json).map_err(|e| AppError::Database {
        message: format!("invalid trusted_measurements JSON on eidola row: {e}"),
    })?;
    Ok(stored
        .into_iter()
        .map(|entry| match entry {
            Stored::Pin(pin) => pin,
            Stored::BareSevSnp(snp) => AllowedMeasurement::sev_snp(snp),
        })
        .collect())
}

/// What a server launch identity names: which image, and which deployment of
/// it. The digests are lowercase hex.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LaunchIdentity {
    SevSnp {
        /// The launch digest (96 hex).
        measurement: String,
        /// HOST_DATA, the SHA-256 of the server's config (64 hex).
        host_data: String,
        /// The guest policy a launch must carry (`0x30133`).
        guest_policy: String,
    },
    /// A TDX pin's machine policy comes with the release and is not part of
    /// its identity.
    Tdx {
        /// The MRTD (96 hex).
        mrtd: String,
        /// The config hash MRCONFIGID carries (64 hex).
        config_hash: String,
    },
}

impl LaunchIdentity {
    pub fn of(pin: &AllowedMeasurement) -> Self {
        match &pin.platform {
            PlatformMeasurement::SevSnp(snp) => Self::SevSnp {
                measurement: snp.measurement.to_ascii_lowercase(),
                host_data: snp.host_data.to_ascii_lowercase(),
                guest_policy: snp.guest_policy.clone(),
            },
            PlatformMeasurement::Tdx(tdx) => Self::Tdx {
                mrtd: tdx.mrtd.to_ascii_lowercase(),
                config_hash: tdx
                    .mrconfigid
                    .get(..64)
                    .unwrap_or(&tdx.mrconfigid)
                    .to_ascii_lowercase(),
            },
        }
    }

    /// The launch digest or MRTD, and the hash of the server's config.
    pub fn digests(&self) -> (&str, &str) {
        match self {
            Self::SevSnp {
                measurement,
                host_data,
                ..
            } => (measurement, host_data),
            Self::Tdx { mrtd, config_hash } => (mrtd, config_hash),
        }
    }

    /// The key it is untrusted by, on either TEE: its two digests, joined by
    /// a colon ([`parse_untrust_key`]).
    pub fn key(&self) -> String {
        let (image, config) = self.digests();
        format!("{image}:{config}")
    }

    /// Its trust spec, the form [`parse_trust_measurement`] reads back.
    pub fn spec(&self) -> String {
        match self {
            Self::SevSnp { guest_policy, .. } => format!("{}:{guest_policy}", self.key()),
            Self::Tdx { .. } => format!("{TDX_SPEC_PREFIX}{}", self.key()),
        }
    }
}

/// Parse a trust spec into the measurement it trusts, refused unless the
/// attesting client's own pin compiler accepts it:
///
/// - `<measurement>:<host_data>:<guest_policy>`: an SEV-SNP launch identity
///   (the launch digest, 96 hex; HOST_DATA, 64 hex; the guest policy, such as
///   `0x30133`);
/// - `tdx:<mrtd>:<config hash>`: this build's own pin, when it is TDX, and
///   nothing else (a TDX pin's machine policy is the release's).
pub fn parse_trust_measurement(spec: &str) -> Result<AllowedMeasurement, AppError> {
    if let Some(tdx) = spec.strip_prefix(TDX_SPEC_PREFIX) {
        let key = parse_untrust_key(tdx)?;
        let pin = crate::trust_root::server_pin();
        let identity = LaunchIdentity::of(&pin);
        if !matches!(identity, LaunchIdentity::Tdx { .. }) || key != identity.key() {
            return Err(AppError::Config {
                message: "a TDX launch identity is trusted only as this build's own pin, whose \
                          machine policy comes with the release"
                    .into(),
            });
        }
        return Ok(pin);
    }
    let parts: Vec<&str> = spec.split(':').collect();
    let [measurement, host_data, guest_policy] = parts.as_slice() else {
        return Err(AppError::Config {
            message: format!(
                "trust_measurement must be `{TRUST_SPEC_FORM}` (the SEV-SNP launch digest, \
                 96 hex; HOST_DATA, 64 hex; the guest policy, such as 0x30133)"
            ),
        });
    };
    let pin = AllowedMeasurement::sev_snp(SevSnpPin {
        measurement: validate_hex_field(measurement, "measurement", 48)?,
        host_data: validate_hex_field(host_data, "host_data", 32)?,
        guest_policy: guest_policy.to_string(),
    });
    tinfoil_verifier::validate_pins(std::slice::from_ref(&pin)).map_err(|e| AppError::Config {
        message: format!("trust_measurement: {e}"),
    })?;
    Ok(pin)
}

/// Parse a whole pin, as a direct engine's trusted list takes one: an
/// `AllowedMeasurement` in JSON (an SEV-SNP or TDX launch identity, its
/// machine policy and the GPUs it attests), refused unless the attesting
/// client's own pin compiler accepts it.
pub fn parse_engine_pin(json: &str) -> Result<AllowedMeasurement, AppError> {
    let pin: AllowedMeasurement =
        serde_json::from_str(json.trim()).map_err(|e| AppError::Config {
            message: format!("an engine pin is an AllowedMeasurement in JSON: {e}"),
        })?;
    tinfoil_verifier::validate_pins(std::slice::from_ref(&pin)).map_err(|e| AppError::Config {
        message: format!("engine pin: {e}"),
    })?;
    Ok(pin)
}

/// Read a domain-separator override as it will be stored: trimmed, not
/// empty, and in the shape issuance parameters are made from
/// (`ACT-v1:<org>:<service>:<deployment>:<version>`). The one rule
/// [`crate::AppCore::set_domain_separator`] applies, exposed so a caller
/// validating its inputs before any write applies the same one.
pub fn parse_domain_separator(spec: &str) -> Result<String, AppError> {
    let spec = spec.trim();
    if spec.is_empty() {
        return Err(AppError::Config {
            message: "a domain separator must not be empty".into(),
        });
    }
    crate::params_from_domain_separator(spec)?;
    Ok(spec.to_string())
}

/// Extract the key from an `--untrust_measurement` argument: either
/// `<measurement>:<host_data>` or the full trust spec, of either TEE.
pub fn parse_untrust_key(spec: &str) -> Result<String, AppError> {
    let spec = spec.strip_prefix(TDX_SPEC_PREFIX).unwrap_or(spec);
    let mut parts = spec.split(':');
    let (Some(measurement), Some(host_data)) = (parts.next(), parts.next()) else {
        return Err(AppError::Config {
            message: "untrust_measurement must be `<measurement>:<host_data>` or the full \
                      trust spec"
                .into(),
        });
    };
    Ok(format!(
        "{}:{}",
        validate_hex_field(measurement, "measurement", 48)?,
        validate_hex_field(host_data, "host_data", 32)?
    ))
}

fn validate_hex_field(value: &str, field: &str, bytes: usize) -> Result<String, AppError> {
    if value.len() != bytes * 2 || !value.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err(AppError::Config {
            message: format!(
                "{field} must be {} hex characters ({bytes} bytes)",
                bytes * 2
            ),
        });
    }
    Ok(value.to_ascii_lowercase())
}

/// Check that a certificate value parses, without writing anything — the
/// pure half of the hardware-CA setters, exposed so a caller applying a
/// batch of trust-bundle changes can validate every input *before* it
/// applies the first one. The setters re-validate on write; this is the
/// same rule read early, not a second one.
pub fn validate_cert_pem(value: &str, field_name: &str) -> Result<(), AppError> {
    parse_cert_config(Some(value), field_name).map(|_| ())
}

/// Parse a PEM or raw base64 DER certificate from a config value.
pub(crate) fn parse_cert_config(
    value: Option<&str>,
    field_name: &str,
) -> Result<Option<Vec<u8>>, AppError> {
    let Some(value) = value else {
        return Ok(None);
    };
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed.starts_with("-----BEGIN") {
        use der::DecodePem;
        let cert = x509_cert::Certificate::from_pem(trimmed).map_err(|e| AppError::Config {
            message: format!("failed to parse {field_name} PEM: {e}"),
        })?;
        Ok(Some(der::Encode::to_der(&cert).map_err(|e| {
            AppError::Config {
                message: format!("failed to encode {field_name}: {e}"),
            }
        })?))
    } else {
        use base64::Engine;
        let b64: String = trimmed.chars().filter(|c| !c.is_whitespace()).collect();
        Ok(Some(
            base64::engine::general_purpose::STANDARD
                .decode(&b64)
                .map_err(|e| AppError::Config {
                    message: format!("failed to decode {field_name} base64: {e}"),
                })?,
        ))
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_trust_measurement_valid() {
        let measurement = "A".repeat(96);
        let host_data = "b".repeat(64);
        let spec = format!("{measurement}:{host_data}:0x30133");
        let identity = LaunchIdentity::of(&parse_trust_measurement(&spec).unwrap());
        assert_eq!(
            identity,
            LaunchIdentity::SevSnp {
                measurement: "a".repeat(96),
                host_data: host_data.clone(),
                guest_policy: "0x30133".into(),
            }
        );
        assert_eq!(identity.key(), format!("{}:{host_data}", "a".repeat(96)));
        assert_eq!(identity.spec(), format!("{}:0x30133", identity.key()));
    }

    #[test]
    fn parse_trust_measurement_rejects_what_the_verifier_would() {
        let (m, h) = ("a".repeat(96), "b".repeat(64));
        for spec in [
            "aa:bb:cc".to_string(),
            // The legacy triple: a digest and two RTMRs.
            format!("{m}:{m}:{m}"),
            // A digest alone pins every deployment of the image.
            m.clone(),
            format!("{m}:{h}"),
            format!("{m}:{h}:0x30133:extra"),
            // A debug or migratable policy, or another spelling.
            format!("{m}:{h}:0xb0133"),
            format!("{m}:{h}:0x70133"),
            format!("{m}:{h}:196915"),
        ] {
            assert!(parse_trust_measurement(&spec).is_err(), "{spec}");
        }
    }

    /// A TDX spec trusts only this build's own pin, and only when the build
    /// pins TDX: it names a launch identity, and the machine policy a TDX pin
    /// needs comes with the release.
    #[test]
    fn a_tdx_spec_names_the_build_pin_only() {
        let pin = crate::trust_root::server_pin();
        let identity = LaunchIdentity::of(&pin);
        let spec = format!("tdx:{}", identity.key());
        if matches!(identity, LaunchIdentity::Tdx { .. }) {
            assert_eq!(identity.spec(), spec);
            assert_eq!(parse_trust_measurement(&spec).unwrap(), pin);
        } else {
            assert!(parse_trust_measurement(&spec).is_err());
        }
        let other = format!("tdx:{}:{}", "c".repeat(96), "d".repeat(64));
        assert!(parse_trust_measurement(&other).is_err());
        assert!(parse_trust_measurement("tdx:").is_err());
        assert_eq!(
            parse_untrust_key(&other).unwrap(),
            format!("{}:{}", "c".repeat(96), "d".repeat(64))
        );
    }

    #[test]
    fn stored_overrides_are_whole_pins_or_the_bare_sev_snp_ones_of_0_1() {
        let snp = SevSnpPin {
            measurement: "a".repeat(96),
            host_data: "b".repeat(64),
            guest_policy: "0x30133".into(),
        };
        let pin = AllowedMeasurement::sev_snp(snp.clone());
        let bare = serde_json::to_string(&[&snp]).unwrap();
        assert!(bare.starts_with("[{\"measurement\":"), "{bare}");
        for json in [bare, serde_json::to_string(&[&pin]).unwrap()] {
            assert_eq!(
                read_trusted_measurements(Some(&json)).unwrap(),
                std::slice::from_ref(&pin)
            );
        }
        for absent in [None, Some(""), Some(" ")] {
            assert!(read_trusted_measurements(absent).unwrap().is_empty());
        }
        assert!(read_trusted_measurements(Some("[{\"measurement\": \"a\"}]")).is_err());
    }

    #[test]
    fn parse_untrust_key_pair_and_spec() {
        let key = format!("{}:{}", "a".repeat(96), "b".repeat(64));
        assert_eq!(parse_untrust_key(&key).unwrap(), key);
        assert_eq!(parse_untrust_key(&format!("{key}:0x30133")).unwrap(), key);
        assert!(parse_untrust_key(&"a".repeat(96)).is_err());
    }

    #[test]
    fn default_template_falls_back_to_seeded_id() {
        let cfg = Config::default();
        assert_eq!(cfg.default_template(), DEFAULT_TEMPLATE_ID);
    }

    #[test]
    fn default_template_round_trips_via_toml() {
        let original = Config {
            default_template_override: Some("00000000-0000-7000-8000-0000000000ab".into()),
            ..Config::default()
        };
        let toml_text = toml::to_string_pretty(&original).expect("serialize");
        assert!(
            toml_text.contains("default_template = \"00000000-0000-7000-8000-0000000000ab\""),
            "override must serialize under the public `default_template` key: {toml_text}"
        );
        let parsed: Config = toml::from_str(&toml_text).expect("deserialize");
        assert_eq!(
            parsed.default_template(),
            "00000000-0000-7000-8000-0000000000ab"
        );

        // Absent key → override stays None and the resolver falls back.
        let parsed: Config = toml::from_str("").expect("deserialize empty");
        assert!(parsed.default_template_override.is_none());
        assert_eq!(parsed.default_template(), DEFAULT_TEMPLATE_ID);
    }

    #[test]
    fn circadian_settings_default_and_round_trip_via_toml() {
        // Absent keys → the resolvers fall back to the defaults (`auto` —
        // follow the sun — since the local-inference wave flipped it).
        let cfg: Config = toml::from_str("").expect("deserialize empty");
        assert_eq!(cfg.appearance(), AppearanceSetting::Auto);
        assert_eq!(cfg.time_of_day_tint(), TimeOfDayTint::On);
        assert_eq!(cfg.light_character(), LightCharacter::Neutral);

        let original = Config {
            appearance_override: Some(AppearanceSetting::Day),
            time_of_day_tint_override: Some(TimeOfDayTint::Off),
            light_character_override: Some(LightCharacter::Warm),
            ..Config::default()
        };
        let toml_text = toml::to_string_pretty(&original).expect("serialize");
        assert!(
            toml_text.contains("appearance = \"day\""),
            "override must serialize under the public `appearance` key: {toml_text}"
        );
        assert!(
            toml_text.contains("time_of_day_tint = \"off\""),
            "override must serialize under the public `time_of_day_tint` key: {toml_text}"
        );
        assert!(
            toml_text.contains("light_character = \"warm\""),
            "override must serialize under the public `light_character` key: {toml_text}"
        );
        let parsed: Config = toml::from_str(&toml_text).expect("deserialize");
        assert_eq!(parsed.appearance(), AppearanceSetting::Day);
        assert_eq!(parsed.time_of_day_tint(), TimeOfDayTint::Off);
        assert_eq!(parsed.light_character(), LightCharacter::Warm);

        // Pre-rename values keep parsing (a stale config must not reset).
        let parsed: Config = toml::from_str("light_character = \"bluish\"").expect("alias parses");
        assert_eq!(parsed.light_character(), LightCharacter::Cool);
        let parsed: Config = toml::from_str("light_character = \"orange\"").expect("alias parses");
        assert_eq!(parsed.light_character(), LightCharacter::Warm);
    }

    #[test]
    fn font_scale_defaults_clamps_and_round_trips() {
        // Absent key → the resolver falls back to the default.
        let cfg: Config = toml::from_str("").expect("deserialize empty");
        assert_eq!(cfg.font_scale(), FONT_SCALE_DEFAULT);

        // A stored value round-trips under the public `font_scale` key.
        let original = Config {
            font_scale_override: Some(1.25),
            ..Config::default()
        };
        let toml_text = toml::to_string_pretty(&original).expect("serialize");
        assert!(
            toml_text.contains("font_scale = 1.25"),
            "override must serialize under `font_scale`: {toml_text}"
        );
        let parsed: Config = toml::from_str(&toml_text).expect("deserialize");
        assert_eq!(parsed.font_scale(), 1.25);

        // Out-of-range and non-finite stored values are clamped/coerced by the
        // resolver rather than trusted verbatim.
        let too_big = Config {
            font_scale_override: Some(99.0),
            ..Config::default()
        };
        assert_eq!(too_big.font_scale(), FONT_SCALE_MAX);
        let too_small = Config {
            font_scale_override: Some(0.01),
            ..Config::default()
        };
        assert_eq!(too_small.font_scale(), FONT_SCALE_MIN);
        assert_eq!(clamp_font_scale(f32::NAN), FONT_SCALE_DEFAULT);
    }

    #[test]
    fn font_scale_ladder_steps_and_saturates() {
        // Stepping up from the anchor lands on the next rung, not an arbitrary
        // delta; stepping down mirrors it.
        assert_eq!(font_scale_step_up(1.0), 1.1);
        assert_eq!(font_scale_step_down(1.0), 0.9);
        // From an off-ladder value it snaps to the nearest rung in the step
        // direction.
        assert_eq!(font_scale_step_up(1.05), 1.1);
        assert_eq!(font_scale_step_down(1.05), 1.0);
        // The ends saturate rather than walking off the ladder.
        assert_eq!(font_scale_step_up(FONT_SCALE_MAX), FONT_SCALE_MAX);
        assert_eq!(font_scale_step_down(FONT_SCALE_MIN), FONT_SCALE_MIN);
        // A full round trip up the ladder ends exactly at the ceiling.
        let mut s = FONT_SCALE_MIN;
        for _ in 0..FONT_SCALE_STEPS.len() {
            s = font_scale_step_up(s);
        }
        assert_eq!(s, FONT_SCALE_MAX);
    }

    #[test]
    fn update_releases_url_resolves_override_and_pin() {
        let cfg = Config::default();
        assert_eq!(
            cfg.update_releases_url(),
            crate::trust_root::UPDATE_RELEASES_URL
        );

        let cfg = Config {
            update_feed_override: Some("http://127.0.0.1:9999/".into()),
            ..Config::default()
        };
        assert_eq!(cfg.update_releases_url(), "http://127.0.0.1:9999");
    }

    /// **A key this build does not read survives every rewrite**: an account
    /// an older build kept in the file (the only copy of its secret, for all
    /// this build knows) is written back exactly as it was by a preference
    /// change.
    #[test]
    fn a_key_this_build_does_not_read_survives_a_rewrite() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        fs::write(
            &path,
            "account_id = \"acct-1\"\naccount_secret = \"s3cret\"\n\n[future]\nflag = true\n",
        )
        .unwrap();
        let mut cfg = Config::load_for_update(&path).unwrap();
        cfg.language_override = Some("de".into());
        cfg.save_to(&path).unwrap();
        let text = fs::read_to_string(&path).unwrap();
        let table: toml::Table = toml::from_str(&text).unwrap();
        assert_eq!(table["account_id"].as_str(), Some("acct-1"));
        assert_eq!(table["account_secret"].as_str(), Some("s3cret"));
        assert_eq!(table["future"]["flag"].as_bool(), Some(true));
        assert_eq!(table["language"].as_str(), Some("de"));
    }

    #[test]
    fn update_feed_override_round_trips_via_toml() {
        let cfg = Config {
            update_feed_override: Some("http://localhost:8123".into()),
            ..Config::default()
        };
        let toml_text = toml::to_string_pretty(&cfg).expect("serialize");
        assert!(toml_text.contains("update_feed"));
        let parsed: Config = toml::from_str(&toml_text).expect("deserialize");
        assert_eq!(
            parsed.update_feed_override.as_deref(),
            Some("http://localhost:8123")
        );
    }

    /// Once the rename has replaced the file the save has happened, so a
    /// directory sync that fails after it is not an error the caller can act
    /// on: reporting one would have an account create hand back, as unsaved,
    /// an account every later read finds in the profile. The directory is
    /// made unreadable (write and search only), which lets the temporary be
    /// created and renamed but refuses the open the sync needs.
    #[cfg(unix)]
    #[test]
    fn a_directory_sync_that_fails_after_the_rename_is_still_a_save() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let profile = dir.path().join("profile");
        fs::create_dir(&profile).unwrap();
        let path = profile.join("config.toml");
        fs::set_permissions(&profile, fs::Permissions::from_mode(0o300)).unwrap();
        // A user the permission bits do not bind (root) can open the
        // directory anyway; there is nothing to observe then.
        let refused = fs::File::open(&profile).is_err();
        let cfg = Config {
            language_override: Some("de".into()),
            ..Config::default()
        };
        let saved = cfg.save_to(&path);
        fs::set_permissions(&profile, fs::Permissions::from_mode(0o700)).unwrap();
        if !refused {
            return;
        }
        saved.expect("the rename succeeded, so the save did");
        let on_disk = Config::load_for_update(&path).unwrap();
        assert_eq!(on_disk.language(), Some("de"));
    }

    /// Give another principal read access to every file created in `dir`
    /// from now on (`chmod +a` on macOS, a default ACL on Linux). `Err` says
    /// why the system could not, which skips a test only on Linux, where
    /// `setfacl` or ACL support may be missing. The twin of Notepad's
    /// `grant_read` fixture (`eidola-notepad/src/file.rs`).
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    fn grant_inherited_read(dir: &Path) -> Result<(), String> {
        let mut command = if cfg!(target_os = "macos") {
            let mut c = std::process::Command::new("chmod");
            c.args(["+a", "everyone allow read,file_inherit"]);
            c
        } else {
            let mut c = std::process::Command::new("setfacl");
            c.args(["-d", "-m", "u:nobody:r"]);
            c
        };
        let out = command
            .arg(dir)
            .output()
            .map_err(|e| format!("{command:?} could not run: {e}"))?;
        if out.status.success() {
            Ok(())
        } else {
            Err(format!(
                "{command:?} failed: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            ))
        }
    }

    /// **An exported secret is never written where a folder's access control
    /// list would let another principal read it**: the file is created
    /// owner-only, but an ACL its folder gives new files survives that and the
    /// rename. The export is refused before a byte is written, and nothing
    /// (neither the file nor its temporary) is left behind.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn an_export_into_a_folder_whose_acl_new_files_inherit_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        if let Err(why) = grant_inherited_read(dir.path()) {
            if cfg!(target_os = "linux") {
                eprintln!("skipped: this system cannot set an ACL here ({why})");
                return;
            }
            panic!("{why}");
        }
        let path = dir.path().join("account.toml");

        let error = export_private_file(&path, "account_secret = \"s3cret\"\n")
            .expect_err("the export is refused");

        assert!(
            error.to_string().contains("access control list"),
            "the refusal says why: {error}"
        );
        let left: Vec<_> = fs::read_dir(dir.path()).unwrap().collect();
        assert!(left.is_empty(), "nothing is left behind: {left:?}");
    }

    /// Outside a folder with an access control list, an export is the same
    /// owner-only, whole write as a config save.
    #[cfg(unix)]
    #[test]
    fn an_ordinary_export_is_written_owner_only() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("account.toml");

        export_private_file(&path, "account_secret = \"s3cret\"\n").unwrap();

        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            "account_secret = \"s3cret\"\n"
        );
        assert_eq!(
            fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert_eq!(
            fs::read_dir(dir.path()).unwrap().count(),
            1,
            "no temporary left"
        );
    }

    /// Saves can overlap (a background account create against a GUI
    /// preference write). Each must publish only the bytes it wrote: every
    /// save succeeds, nothing is left beside the file, and what is on disk
    /// is one save's whole output — never a torn or empty file.
    #[test]
    fn overlapping_saves_each_publish_a_whole_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        let writers: Vec<_> = (0..8)
            .map(|i| {
                let path = path.clone();
                std::thread::spawn(move || {
                    let cfg = Config {
                        language_override: Some(format!("language-{i}")),
                        update_feed_override: Some(format!("http://feed-{i}")),
                        ..Config::default()
                    };
                    for _ in 0..50 {
                        cfg.save_to(&path).expect("every save succeeds");
                    }
                })
            })
            .collect();
        for writer in writers {
            writer.join().unwrap();
        }

        let saved = Config::load_for_update(&path).expect("the file on disk is whole");
        let language = saved.language_override.expect("one save's language");
        let feed = saved.update_feed_override.expect("with its feed");
        assert_eq!(
            language.strip_prefix("language-"),
            feed.strip_prefix("http://feed-"),
            "the file is one save's output, not two interleaved"
        );
        let leftovers: Vec<_> = fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .filter(|n| n != "config.toml")
            .collect();
        assert!(leftovers.is_empty(), "stray temporaries: {leftovers:?}");
    }
}
