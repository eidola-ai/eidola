//! The desktop's self-update: a verified release, downloaded and checked
//! for the install this process belongs to, then put in place and the app
//! relaunched.
//!
//! ```text
//!   prepare   → discover_next_release + verify_release (the one definition
//!               of a real release), then read what this install needs:
//!               hashes from the CI-signed manifest and the human
//!               attestation, URLs from the unsigned release.json
//!   download  → bytes fetched and held to those hashes; for the macOS app,
//!               `stage` also applies the detached signatures and checks
//!               the identity the attestation names. Nothing installed yet.
//!   install   → the swap (macOS), the package's install helper (.deb), or
//!               a rename (static CLI). Blocking, and it may ask for a
//!               password.
//!   relaunch  → a small helper waits for this process to exit, then starts
//!               the new app
//! ```
//!
//! | Install kind | Downloaded | Hash from | Installed by |
//! |---|---|---|---|
//! | macOS app | unsigned zip + detached signatures | manifest + attestation | `ditto` + two renames beside the bundle, as an administrator when its directory needs one |
//! | `.deb` | the package | manifest, and again by root on its own copy | `pkexec` of the installed package's [`DEB_INSTALL_HELPER`], which runs `apt-get install` |
//! | static CLI | the binary | manifest | a rename over the running file |
//! | Nix, translocated, unmanaged | nothing | — | refused, with the reason |
//!
//! Every value a check compares against comes from a signed document; only
//! where to download from comes from `release.json`.

use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use sha2::{Digest, Sha256};

use super::{ExpectedSignature, InstallError, InstallPlan, RemoteFile, StagedInstall};
use crate::updater::install_kind::{DEB_LIBEXEC, DEB_MAIN_EXECUTABLE, InstallKind, Program};
use crate::updater::{
    Discovery, DiscoveryError, Fetcher, ReleaseCheckError, ReleaseEvidence, ReleaseIndex,
    ReleasePins, ReleaseSummary,
};

/// The bundle directory the macOS containers hold.
pub const MAC_BUNDLE_NAME: &str = "Eidola.app";
/// The systemd user unit `eidola service install` writes.
pub const SERVICE_UNIT: &str = "eidola.service";
/// The manifest key of the unsigned macOS shipping zip.
pub const MAC_UNSIGNED_ZIP_KEY: &str = "eidola-gui-macos-universal-zip";
/// The `.deb`'s root-owned installer, inside [`DEB_LIBEXEC`]: it copies the
/// staged package somewhere only root can write, holds the copy to the hash
/// it is given, and installs that copy (`eidola-install-update.sh`, packaged
/// by `flake.nix`). The staged file is in the user's profile, so root must
/// never install it by path.
pub const DEB_INSTALL_HELPER: &str = "eidola-install-update";

/// Why this install cannot update itself, or why an update stopped.
#[derive(Debug, thiserror::Error)]
pub enum DesktopInstallError {
    /// Nothing about the release is wrong; this install is not one the
    /// updater replaces.
    #[error("{0}")]
    NotInstallable(String),
    /// The release did not verify, or could not be reached.
    #[error("{}", .0.message())]
    Check(ReleaseCheckError),
    #[error(transparent)]
    Install(#[from] InstallError),
    /// Putting the verified bytes in place failed or was declined.
    #[error("{0}")]
    Promote(String),
}

impl From<DesktopInstallError> for crate::error::AppError {
    fn from(e: DesktopInstallError) -> Self {
        crate::error::AppError::Update {
            message: e.to_string(),
        }
    }
}

/// Whether `kind` is an install this updater replaces, and if not, why.
pub fn installable(kind: &InstallKind) -> Result<(), DesktopInstallError> {
    let refuse = |s: &str| Err(DesktopInstallError::NotInstallable(s.to_string()));
    match kind {
        InstallKind::MacApp { .. } | InstallKind::Deb | InstallKind::StaticCli { .. } => Ok(()),
        InstallKind::MacAppTranslocated { .. } => refuse(
            "macOS is running Eidola from a temporary location because it was opened where it \
             was downloaded. Move it to Applications and open it again to update it.",
        ),
        InstallKind::Nix => refuse(
            "this Eidola was installed with Nix; update it through the Nix profile that \
             installed it.",
        ),
        InstallKind::MobileBundle => {
            refuse("the mobile app updates through its own shell, not this installer.")
        }
        InstallKind::Unmanaged => refuse(
            "this Eidola is a development build or an unpacked archive, which the updater does \
             not replace. Download the release and install it.",
        ),
    }
}

/// The Debian and static-CLI architecture name of this build.
fn release_arch() -> Result<&'static str, DesktopInstallError> {
    match std::env::consts::ARCH {
        "x86_64" => Ok("amd64"),
        "aarch64" => Ok("arm64"),
        other => Err(DesktopInstallError::NotInstallable(format!(
            "no release is published for this architecture ({other})"
        ))),
    }
}

/// What to fetch for one install kind.
#[derive(Debug, Clone)]
enum Target {
    MacApp {
        plan: Box<InstallPlan>,
        bundle: PathBuf,
    },
    Deb {
        file: RemoteFile,
    },
    StaticCli {
        file: RemoteFile,
        path: PathBuf,
    },
}

/// A verified release, read for this install, with nothing downloaded.
#[derive(Debug, Clone)]
pub struct PendingDesktopUpdate {
    summary: ReleaseSummary,
    manifest_sha256: String,
    target: Target,
}

/// What [`prepare`] found.
#[derive(Debug)]
pub enum DesktopUpdate {
    UpToDate { latest_version: Option<String> },
    Available(Box<PendingDesktopUpdate>),
}

/// Find and verify the release this client should install next, and read
/// what `kind` needs from it.
pub async fn prepare(
    fetcher: &Fetcher,
    releases_url: &str,
    installed_version: &str,
    pins: &ReleasePins,
    kind: &InstallKind,
) -> Result<DesktopUpdate, DesktopInstallError> {
    installable(kind)?;
    let (release, evidence) = match crate::updater::discover_next_release(
        fetcher,
        releases_url,
        installed_version,
        pins,
        &crate::updates::expected_claims(),
    )
    .await
    {
        Ok(Discovery::NothingMarked) => {
            return Ok(DesktopUpdate::UpToDate {
                latest_version: None,
            });
        }
        Ok(Discovery::NotNewer { version }) => {
            return Ok(DesktopUpdate::UpToDate {
                latest_version: Some(version),
            });
        }
        Ok(Discovery::Next {
            release, evidence, ..
        }) => (release, evidence),
        Err(DiscoveryError { error, .. }) => return Err(DesktopInstallError::Check(error)),
    };
    PendingDesktopUpdate::from_evidence(&release, *evidence, kind)
        .map(|p| DesktopUpdate::Available(Box::new(p)))
}

impl PendingDesktopUpdate {
    /// Read what `kind` needs from a verified release.
    pub fn from_evidence(
        release: &ReleaseIndex,
        evidence: ReleaseEvidence,
        kind: &InstallKind,
    ) -> Result<Self, DesktopInstallError> {
        let refuse =
            |reason: String| DesktopInstallError::Check(ReleaseCheckError::Rejected(reason));
        let actual = super::hex_lower(&Sha256::digest(&evidence.manifest_bytes));
        if !actual.eq_ignore_ascii_case(&evidence.manifest_sha256) {
            return Err(refuse(format!(
                "the manifest read hashes to {actual}, but the attestations name {}",
                evidence.manifest_sha256
            )));
        }
        if evidence.summary.version != release.version {
            return Err(refuse(format!(
                "the evidence is for {}, not for the release {}",
                evidence.summary.version, release.version
            )));
        }
        let manifest: serde_json::Value = serde_json::from_slice(&evidence.manifest_bytes)
            .map_err(|e| refuse(format!("artifact-manifest.json does not parse: {e}")))?;

        let unpublished = |what: &str| {
            DesktopInstallError::NotInstallable(format!(
                "release {} publishes no {what}; install it by hand from the release page",
                release.version
            ))
        };
        // A file row's hash, from the CI-signed manifest, and its download,
        // from release.json's index.
        let file = |key: &str, what: &str| -> Result<RemoteFile, DesktopInstallError> {
            let sha256 = manifest
                .pointer(&format!("/artifacts/{key}/sha256"))
                .and_then(|v| v.as_str())
                .and_then(|s| s.strip_prefix("sha256:"))
                .filter(|h| h.len() == 64 && h.chars().all(|c| c.is_ascii_hexdigit()))
                .ok_or_else(|| unpublished(what))?;
            let url = release
                .artifacts
                .as_ref()
                .and_then(|a| a.get(key))
                .map(|r| r.url.clone())
                .ok_or_else(|| unpublished(what))?;
            Ok(RemoteFile {
                url,
                sha256: sha256.to_ascii_lowercase(),
            })
        };

        let target = match kind {
            InstallKind::MacApp { bundle } => {
                let payload = file(MAC_UNSIGNED_ZIP_KEY, "macOS app")?;
                // The envelope's hash is download integrity only: what the
                // envelope may make of the payload is the pinned signature
                // policy, checked on the app it reconstructs.
                let envelope = release
                    .apple_signature_bundle
                    .as_ref()
                    .ok_or_else(|| unpublished("signed macOS app"))?;
                Target::MacApp {
                    plan: Box::new(InstallPlan {
                        version: release.version.clone(),
                        bundle_name: MAC_BUNDLE_NAME.to_string(),
                        payload,
                        envelope: Some(RemoteFile {
                            url: envelope.url.clone(),
                            sha256: envelope.sha256.clone(),
                        }),
                        expected_signature: Some(ExpectedSignature::embedded()),
                    }),
                    bundle: bundle.clone(),
                }
            }
            InstallKind::Deb => Target::Deb {
                file: file(
                    &format!("eidola-gui-linux-deb-{}", release_arch()?),
                    "Debian package",
                )?,
            },
            InstallKind::StaticCli { path } => Target::StaticCli {
                file: file(
                    &format!("eidola-cli-linux-static-{}", release_arch()?),
                    "static Linux CLI",
                )?,
                path: path.clone(),
            },
            other => {
                installable(other)?;
                unreachable!("installable refuses every other kind")
            }
        };
        Ok(Self {
            summary: evidence.summary,
            manifest_sha256: evidence.manifest_sha256,
            target,
        })
    }

    pub fn version(&self) -> &str {
        &self.summary.version
    }

    pub fn summary(&self) -> &ReleaseSummary {
        &self.summary
    }

    pub fn manifest_sha256(&self) -> &str {
        &self.manifest_sha256
    }

    /// Download and check everything the install needs, under
    /// `updates_dir` (created if missing, owned by this module). Nothing is
    /// installed.
    pub async fn download(
        self,
        fetcher: &Fetcher,
        updates_dir: &Path,
    ) -> Result<ReadyUpdate, DesktopInstallError> {
        std::fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(updates_dir)
            .map_err(|e| staging(updates_dir, e))?;
        let version = self.summary.version.clone();
        let staged = match self.target {
            Target::MacApp { plan, bundle } => {
                let root = updates_dir.join(format!("macos-{version}-{}", std::process::id()));
                let staged = super::stage(fetcher, &plan, &root).await?;
                Ready::MacApp {
                    staged: Box::new(staged),
                    bundle,
                }
            }
            Target::Deb { file } => {
                let bytes = super::fetch(fetcher, &file, "the Debian package").await?;
                super::verify_hash(&bytes, &file.sha256, "Debian package")?;
                let path = updates_dir.join(format!("eidola_{version}.deb"));
                write_new(&path, &bytes, 0o644)?;
                Ready::Deb {
                    path,
                    sha256: file.sha256,
                }
            }
            Target::StaticCli { file, path } => {
                let bytes = super::fetch(fetcher, &file, "the CLI binary").await?;
                super::verify_hash(&bytes, &file.sha256, "CLI binary")?;
                // Written beside the binary it replaces, so the install is
                // one rename on one filesystem.
                let name = path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "eidola".into());
                let dir = path.parent().unwrap_or(Path::new("/"));
                let staged = dir.join(format!(".{name}.update-{version}"));
                let _ = std::fs::remove_file(&staged);
                write_new(&staged, &bytes, 0o755).map_err(|e| {
                    DesktopInstallError::Promote(format!(
                        "{e}. `{}` is not writable by this user; download {} and replace the \
                         file by hand.",
                        dir.display(),
                        file.url
                    ))
                })?;
                Ready::StaticCli { staged, path }
            }
        };
        Ok(ReadyUpdate { version, staged })
    }
}

fn staging(path: &Path, e: std::io::Error) -> InstallError {
    InstallError::Staging {
        path: path.to_path_buf(),
        reason: e.to_string(),
    }
}

/// Write `bytes` to a path that must not exist yet.
fn write_new(path: &Path, bytes: &[u8], mode: u32) -> Result<(), InstallError> {
    use std::io::Write as _;
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(mode)
        .open(path)
        .map_err(|e| staging(path, e))?;
    f.write_all(bytes).map_err(|e| staging(path, e))?;
    f.sync_all().map_err(|e| staging(path, e))
}

#[derive(Debug)]
enum Ready {
    MacApp {
        staged: Box<StagedInstall>,
        bundle: PathBuf,
    },
    /// `sha256` is the manifest's, which the bytes at `path` matched when
    /// they were written; root holds its own copy to it again.
    Deb {
        path: PathBuf,
        sha256: String,
    },
    StaticCli {
        staged: PathBuf,
        path: PathBuf,
    },
}

/// A downloaded, checked update waiting to be installed.
#[derive(Debug)]
pub struct ReadyUpdate {
    version: String,
    staged: Ready,
}

/// What an install leaves behind.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Installed {
    pub version: String,
    /// What to start in place of this process, when it is the app: the
    /// bundle on macOS, the GUI's executable for the `.deb`.
    pub relaunch: Option<PathBuf>,
}

/// The swap, as one constant script. `$1` is the installed bundle, `$2` the
/// staged one. The copy lands beside the installed bundle first, so the
/// swap itself is two renames in one directory, and a failed second rename
/// puts the original back.
#[cfg(target_os = "macos")]
const MAC_SWAP_SCRIPT: &str = r#"set -eu
installed=$1
staged=$2
dir=$(/usr/bin/dirname "$installed")
base=$(/usr/bin/basename "$installed")
new="$dir/.$base.new.$$"
old="$dir/.$base.old.$$"
/bin/rm -rf "$new"
/usr/bin/ditto "$staged" "$new"
/bin/mv "$installed" "$old"
if /bin/mv "$new" "$installed"; then
  # The update is in place. Removing the old copy can fail where it holds
  # files this user may not delete (an app an administrator installed into
  # a folder the user can write), and that must not turn a finished install
  # into a reported failure: the hidden copy is only left behind.
  /bin/rm -rf "$old" 2>/dev/null || true
else
  /bin/mv "$old" "$installed"
  /bin/rm -rf "$new"
  exit 1
fi
"#;

/// Runs [`MAC_SWAP_SCRIPT`] as an administrator. Nothing is spliced into
/// code: the script and both paths arrive as `argv` and are quoted by
/// AppleScript's own `quoted form of`.
#[cfg(target_os = "macos")]
const MAC_ADMIN_APPLESCRIPT: &str = r#"on run argv
  do shell script "/bin/sh -c " & quoted form of (item 1 of argv) & " sh " & quoted form of (item 2 of argv) & " " & quoted form of (item 3 of argv) with prompt "Eidola wants to install an update." with administrator privileges
end run"#;

impl ReadyUpdate {
    pub fn version(&self) -> &str {
        &self.version
    }

    /// Put the update in place. Blocking: it may wait on a password prompt.
    /// `program` decides what a restart starts.
    pub fn install(self, program: Program) -> Result<Installed, DesktopInstallError> {
        let version = self.version;
        match self.staged {
            Ready::MacApp { staged, bundle } => {
                let result = swap_mac_bundle(&staged, &bundle);
                let _ = staged.discard();
                result?;
                Ok(Installed {
                    version,
                    relaunch: (program == Program::Gui).then_some(bundle),
                })
            }
            Ready::Deb { path, sha256 } => {
                let helper = Path::new(DEB_LIBEXEC).join(DEB_INSTALL_HELPER);
                if !helper.is_file() {
                    return Err(DesktopInstallError::Promote(format!(
                        "`{}` is missing, so this install cannot update itself. Reinstall the \
                         package from the release page.",
                        helper.display()
                    )));
                }
                let manual = format!("sudo {} {} {sha256}", helper.display(), path.display());
                let output = deb_install_command(&helper, &path, &sha256)
                    .stdin(Stdio::null())
                    .output();
                match output {
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                        return Err(DesktopInstallError::Promote(format!(
                            "installing a package needs an administrator, and `pkexec` is not \
                             available. Run: {manual}"
                        )));
                    }
                    other => finish(other, "installing the package").map_err(|e| {
                        DesktopInstallError::Promote(format!("{e}. You can also run: {manual}"))
                    })?,
                }
                let _ = std::fs::remove_file(&path);
                Ok(Installed {
                    version,
                    relaunch: (program == Program::Gui)
                        .then(|| Path::new(DEB_LIBEXEC).join(DEB_MAIN_EXECUTABLE)),
                })
            }
            Ready::StaticCli { staged, path } => {
                std::fs::rename(&staged, &path).map_err(|e| {
                    let _ = std::fs::remove_file(&staged);
                    DesktopInstallError::Promote(format!(
                        "replacing `{}` failed: {e}",
                        path.display()
                    ))
                })?;
                let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755));
                Ok(Installed {
                    version,
                    relaunch: None,
                })
            }
        }
    }

    /// Remove what was downloaded, without installing it.
    pub fn discard(self) {
        match self.staged {
            Ready::MacApp { staged, .. } => {
                let _ = staged.discard();
            }
            Ready::Deb { path, .. } => {
                let _ = std::fs::remove_file(path);
            }
            Ready::StaticCli { staged, .. } => {
                let _ = std::fs::remove_file(staged);
            }
        }
    }
}

/// Replace `bundle` with the staged one, as an administrator when its
/// directory needs one.
#[cfg(target_os = "macos")]
fn swap_mac_bundle(staged: &StagedInstall, bundle: &Path) -> Result<(), DesktopInstallError> {
    let output = match super::promotion_readiness(staged.bundle(), bundle) {
        super::PromotionReadiness::NotInstalled => {
            return Err(DesktopInstallError::Promote(format!(
                "nothing is installed at `{}` any more",
                bundle.display()
            )));
        }
        // The script copies beside the bundle before it renames, so another
        // filesystem needs nothing different.
        super::PromotionReadiness::Ready
        | super::PromotionReadiness::DifferentFilesystem { .. } => Command::new("/bin/sh")
            .args(["-c", MAC_SWAP_SCRIPT, "sh"])
            .arg(bundle)
            .arg(staged.bundle())
            .output(),
        super::PromotionReadiness::NeedsPrivileges { .. } => Command::new("/usr/bin/osascript")
            .args(["-e", MAC_ADMIN_APPLESCRIPT, MAC_SWAP_SCRIPT])
            .arg(bundle)
            .arg(staged.bundle())
            .output(),
    };
    finish(output, "replacing the app")
}

#[cfg(not(target_os = "macos"))]
fn swap_mac_bundle(_: &StagedInstall, _: &Path) -> Result<(), DesktopInstallError> {
    Err(DesktopInstallError::Promote(
        "a macOS app is replaced only on macOS".into(),
    ))
}

/// `pkexec` of `helper`, bound to the package at `path` and the hash its
/// bytes must have when root reads them.
fn deb_install_command(helper: &Path, path: &Path, sha256: &str) -> Command {
    let mut command = Command::new("pkexec");
    command.arg(helper).arg(path).arg(sha256);
    command
}

fn finish(
    output: std::io::Result<std::process::Output>,
    what: &str,
) -> Result<(), DesktopInstallError> {
    let output = output.map_err(|e| DesktopInstallError::Promote(format!("{what}: {e}")))?;
    if output.status.success() {
        return Ok(());
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    // osascript's "User canceled." (-128), and pkexec's dismissed (126) or
    // failed (127) authentication.
    let declined = stderr.contains("(-128)") || matches!(output.status.code(), Some(126 | 127));
    Err(DesktopInstallError::Promote(if declined {
        format!("{what} needs an administrator's password, and none was given")
    } else {
        format!("{what} failed: {}", stderr.trim())
    }))
}

/// The helper's `sh` arguments: wait for `pid` to exit, then open the
/// bundle (macOS) or run the executable, passing `args` on either way.
fn relaunch_argv(pid: u32, target: &Path, args: &[String]) -> Vec<std::ffi::OsString> {
    let mut argv: Vec<std::ffi::OsString> = vec![
        "-c".into(),
        r#"pid=$1; shift; while kill -0 "$pid" 2>/dev/null; do sleep 0.2; done; exec "$@""#.into(),
        "sh".into(),
        pid.to_string().into(),
    ];
    if target.extension().is_some_and(|e| e == "app") {
        argv.extend(["/usr/bin/open".into(), "-n".into(), target.into()]);
        if !args.is_empty() {
            argv.push("--args".into());
        }
    } else {
        argv.push(target.into());
    }
    argv.extend(args.iter().map(Into::into));
    argv
}

/// The systemd unit this process runs in, read from its cgroup path: the
/// last `*.service` component of the unified (`0::`) hierarchy's line.
fn systemd_service_of(cgroup: &str) -> Option<String> {
    cgroup
        .lines()
        .find_map(|l| l.strip_prefix("0::"))?
        .split('/')
        .rev()
        .find(|c| c.ends_with(".service"))
        .map(str::to_string)
}

/// Start `target` once this process has exited: a detached helper polls
/// for the pid, then opens the bundle (macOS) or runs the executable.
/// The caller quits right after.
///
/// **Under the `eidola service` unit, systemd restarts it instead.** A
/// helper started here stays in the unit's cgroup, which systemd kills
/// whole when the unit stops, and the unit restarts only on failure, so a
/// clean quit would leave the service down. The restart is queued without
/// waiting (`--no-block`): systemd stops this process and starts the unit
/// again, from the executable the update just replaced.
///
/// `args` are passed to the new process, so it starts in the mode this one
/// was launched in (`--windowless`).
pub fn relaunch_after_exit(target: &Path, args: &[String]) -> std::io::Result<()> {
    use std::os::unix::process::CommandExt;
    if let Some(unit) = std::fs::read_to_string("/proc/self/cgroup")
        .ok()
        .as_deref()
        .and_then(systemd_service_of)
        .filter(|u| u == SERVICE_UNIT)
    {
        let status = Command::new("systemctl")
            .args(["--user", "--no-block", "restart", &unit])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()?;
        return if status.success() {
            Ok(())
        } else {
            Err(std::io::Error::other(format!(
                "`systemctl --user restart {unit}` failed ({status})"
            )))
        };
    }
    let mut cmd = Command::new("/bin/sh");
    cmd.args(relaunch_argv(std::process::id(), target, args));
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        // Out of this process's group, so a terminal's ^C or the app's own
        // exit does not take it along.
        .process_group(0)
        .spawn()
        .map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "macos")]
    fn mac_swap(installed: &Path, staged: &Path) -> std::process::Output {
        Command::new("/bin/sh")
            .args(["-c", MAC_SWAP_SCRIPT, "sh"])
            .arg(installed)
            .arg(staged)
            .output()
            .unwrap()
    }

    #[cfg(target_os = "macos")]
    fn bundle(dir: &Path, name: &str, marker: &str) -> PathBuf {
        let b = dir.join(name);
        std::fs::create_dir_all(b.join("Contents/MacOS")).unwrap();
        std::fs::write(b.join("Contents/MacOS/Eidola"), marker).unwrap();
        b
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn the_swap_replaces_the_bundle_in_place_and_leaves_nothing_beside_it() {
        let dir = tempfile::tempdir().unwrap();
        // A path with spaces and quotes reaches the script as one argument.
        let apps = dir.path().join("My \"Apps\" $(x)");
        std::fs::create_dir(&apps).unwrap();
        let installed = bundle(&apps, "Eidola.app", "old");
        let staging = dir.path().join("staging");
        std::fs::create_dir(&staging).unwrap();
        let staged = bundle(&staging, "Eidola.app", "new");

        let out = mac_swap(&installed, &staged);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(
            std::fs::read_to_string(installed.join("Contents/MacOS/Eidola")).unwrap(),
            "new"
        );
        let left: Vec<_> = std::fs::read_dir(&apps)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(left, vec![std::ffi::OsString::from("Eidola.app")]);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn a_failed_copy_leaves_the_installed_bundle_alone() {
        let dir = tempfile::tempdir().unwrap();
        let installed = bundle(dir.path(), "Eidola.app", "old");
        let out = mac_swap(&installed, &dir.path().join("missing.app"));
        assert!(!out.status.success());
        assert_eq!(
            std::fs::read_to_string(installed.join("Contents/MacOS/Eidola")).unwrap(),
            "old"
        );
    }

    use crate::updater::VerifiedAttestation;

    const ZIP: &str = "1111111111111111111111111111111111111111111111111111111111111111";
    const DEB: &str = "2222222222222222222222222222222222222222222222222222222222222222";
    const CLI: &str = "3333333333333333333333333333333333333333333333333333333333333333";
    const ENVELOPE: &str = "4444444444444444444444444444444444444444444444444444444444444444";

    fn arch() -> &'static str {
        release_arch().unwrap()
    }

    /// An index and a schema-6 manifest for one release, and the evidence
    /// verification would hand back for them. `signed` publishes the macOS
    /// signature material.
    fn release(signed: bool) -> (ReleaseIndex, ReleaseEvidence) {
        let base = "https://example.invalid/download/v0.1.1";
        let mut index = serde_json::json!({
            "schema_version": eidola_attestation::update_policy::RELEASE_SCHEMA,
            "version": "0.1.1",
            "git_commit": "c".repeat(40),
            "git_tag": "v0.1.1",
            "released_at": "2026-11-30T00:00:00Z",
            "artifact_manifest": {"url": format!("{base}/m"), "sigstore_bundle_url": format!("{base}/b")},
            "human_attestations": [],
            "artifacts": {
                MAC_UNSIGNED_ZIP_KEY: {"url": format!("{base}/eidola-gui-macos-universal-unsigned.zip")},
                format!("eidola-gui-linux-deb-{}", arch()): {"url": format!("{base}/deb")},
                format!("eidola-cli-linux-static-{}", arch()): {"url": format!("{base}/cli")},
            },
        });
        if signed {
            index["apple_signature_bundle"] =
                serde_json::json!({"url": format!("{base}/sig.zip"), "sha256": ENVELOPE});
        }
        let index: ReleaseIndex = serde_json::from_value(index).unwrap();
        let manifest = serde_json::to_vec(&serde_json::json!({
            "schema_version": 6,
            "artifacts": {
                MAC_UNSIGNED_ZIP_KEY: {"type": "file", "platform": "darwin/universal", "sha256": format!("sha256:{ZIP}")},
                format!("eidola-gui-linux-deb-{}", arch()): {"type": "file", "sha256": format!("sha256:{DEB}")},
                format!("eidola-cli-linux-static-{}", arch()): {"type": "file", "sha256": format!("sha256:{CLI}")},
            }
        }))
        .unwrap();
        let manifest_sha256 = super::super::hex_lower(&Sha256::digest(&manifest));
        let attestations = vec![VerifiedAttestation {
            attestant_id: "a".into(),
            attestant_name: "A".into(),
            jurisdiction: "J".into(),
            artifact_manifest_sha256: manifest_sha256.clone(),
            fingerprint_hex: String::new(),
            rekor_log_index: 1,
            attested_at: String::new(),
            attestant_statement: String::new(),
            claims: vec![],
        }];
        let evidence = ReleaseEvidence {
            summary: ReleaseSummary {
                version: "0.1.1".into(),
                git_commit: "c".repeat(40),
                git_tag: "v0.1.1".into(),
                released_at: String::new(),
                previous_release: None,
                attestations,
                skipped_versions: vec![],
                checkpoint: false,
            },
            manifest_bytes: manifest,
            manifest_sha256,
            ci_identity: String::new(),
            ci_rekor_log_index: 1,
        };
        (index, evidence)
    }

    #[test]
    fn the_mac_app_is_rebuilt_from_the_measured_zip_and_held_to_the_pinned_signature() {
        let (index, evidence) = release(true);
        let kind = InstallKind::MacApp {
            bundle: "/Applications/Eidola.app".into(),
        };
        let pending = PendingDesktopUpdate::from_evidence(&index, evidence, &kind).unwrap();
        let Target::MacApp { plan, bundle } = pending.target else {
            panic!("a mac target")
        };
        assert_eq!(bundle, Path::new("/Applications/Eidola.app"));
        assert_eq!(plan.bundle_name, "Eidola.app");
        assert_eq!(plan.payload.sha256, ZIP);
        assert!(
            plan.payload
                .url
                .ends_with("eidola-gui-macos-universal-unsigned.zip")
        );
        let envelope = plan.envelope.unwrap();
        assert_eq!(envelope.sha256, ENVELOPE);
        assert!(envelope.url.ends_with("sig.zip"));
        // What the app must be signed as is this build's, never the
        // release's.
        assert_eq!(
            plan.expected_signature.unwrap(),
            super::super::ExpectedSignature::embedded()
        );
    }

    #[test]
    fn an_unsigned_mac_release_is_not_installed() {
        let kind = InstallKind::MacApp {
            bundle: "/Applications/Eidola.app".into(),
        };
        let (index, evidence) = release(false);
        assert!(matches!(
            PendingDesktopUpdate::from_evidence(&index, evidence, &kind),
            Err(DesktopInstallError::NotInstallable(_))
        ));
    }

    #[test]
    fn linux_installs_take_their_file_and_its_manifest_hash() {
        let (index, evidence) = release(false);
        let pending =
            PendingDesktopUpdate::from_evidence(&index, evidence, &InstallKind::Deb).unwrap();
        let Target::Deb { file } = pending.target else {
            panic!("a deb target")
        };
        assert_eq!(file.sha256, DEB);
        assert!(file.url.ends_with("/deb"));

        let (index, evidence) = release(false);
        let kind = InstallKind::StaticCli {
            path: "/usr/local/bin/eidola".into(),
        };
        let pending = PendingDesktopUpdate::from_evidence(&index, evidence, &kind).unwrap();
        let Target::StaticCli { file, path } = pending.target else {
            panic!("a static CLI target")
        };
        assert_eq!(file.sha256, CLI);
        assert_eq!(path, Path::new("/usr/local/bin/eidola"));
    }

    #[test]
    fn a_manifest_that_is_not_the_attested_one_is_refused() {
        let (index, mut evidence) = release(false);
        evidence.manifest_bytes.push(b' ');
        assert!(matches!(
            PendingDesktopUpdate::from_evidence(&index, evidence, &InstallKind::Deb),
            Err(DesktopInstallError::Check(_))
        ));
    }

    #[test]
    fn the_restarted_app_keeps_the_mode_it_was_launched_in() {
        let tail = |target: &str, args: &[&str]| -> Vec<String> {
            let args: Vec<String> = args.iter().map(|a| a.to_string()).collect();
            relaunch_argv(7, Path::new(target), &args)
                .into_iter()
                .skip(4)
                .map(|a| a.into_string().unwrap())
                .collect()
        };
        assert_eq!(
            tail("/usr/libexec/eidola/eidola-gui", &["--windowless"]),
            ["/usr/libexec/eidola/eidola-gui", "--windowless"]
        );
        assert_eq!(
            tail("/Applications/Eidola.app", &["--windowless"]),
            [
                "/usr/bin/open",
                "-n",
                "/Applications/Eidola.app",
                "--args",
                "--windowless"
            ]
        );
        assert_eq!(
            tail("/Applications/Eidola.app", &[]),
            ["/usr/bin/open", "-n", "/Applications/Eidola.app"]
        );
    }

    #[test]
    fn the_service_unit_is_read_from_the_unified_cgroup() {
        let unit = "0::/user.slice/user-1000.slice/user@1000.service/app.slice/eidola.service\n";
        assert_eq!(systemd_service_of(unit).as_deref(), Some("eidola.service"));
        // A desktop session's app scope is not the service.
        let scope = "0::/user.slice/user-1000.slice/user@1000.service/app.slice/app-gnome-eidola-1234.scope\n";
        assert_eq!(
            systemd_service_of(scope).as_deref(),
            Some("user@1000.service")
        );
        assert_eq!(systemd_service_of("12:cpu:/x\n"), None);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn an_old_copy_that_cannot_be_removed_does_not_fail_the_install() {
        let dir = tempfile::tempdir().unwrap();
        let apps = dir.path().join("apps");
        std::fs::create_dir(&apps).unwrap();
        let installed = bundle(&apps, "Eidola.app", "old");
        // A directory inside the old bundle this user may not delete from.
        let locked = installed.join("Contents/MacOS");
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o555)).unwrap();
        let staging = dir.path().join("staging");
        std::fs::create_dir(&staging).unwrap();
        let staged = bundle(&staging, "Eidola.app", "new");

        let out = mac_swap(&installed, &staged);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(
            std::fs::read_to_string(installed.join("Contents/MacOS/Eidola")).unwrap(),
            "new"
        );
        // Let the tempdir clean up after itself.
        for e in std::fs::read_dir(&apps).unwrap() {
            let p = e.unwrap().path().join("Contents/MacOS");
            let _ = std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755));
        }
    }

    #[test]
    fn only_the_layouts_a_release_ships_are_installable() {
        assert!(installable(&InstallKind::Deb).is_ok());
        assert!(
            installable(&InstallKind::MacApp {
                bundle: "/Applications/Eidola.app".into()
            })
            .is_ok()
        );
        for kind in [
            InstallKind::Nix,
            InstallKind::Unmanaged,
            InstallKind::MacAppTranslocated {
                bundle: "/x/Eidola.app".into(),
            },
        ] {
            assert!(matches!(
                installable(&kind),
                Err(DesktopInstallError::NotInstallable(_))
            ));
        }
    }

    #[test]
    fn the_package_install_hands_root_the_hash_the_manifest_named() {
        let helper = Path::new(DEB_LIBEXEC).join(DEB_INSTALL_HELPER);
        assert_eq!(
            helper,
            Path::new("/usr/libexec/eidola/eidola-install-update")
        );
        let command = deb_install_command(&helper, Path::new("/home/u/updates/eidola.deb"), DEB);
        assert_eq!(command.get_program(), "pkexec");
        let args: Vec<_> = command.get_args().collect();
        assert_eq!(
            args,
            [
                helper.as_os_str(),
                "/home/u/updates/eidola.deb".as_ref(),
                DEB.as_ref()
            ]
        );
    }

    /// The `.deb`'s install helper, run as this user with `apt-get` swapped
    /// for a recorder and its scratch directory moved under `dir`; root's
    /// side of the install, without root.
    struct Helper {
        dir: tempfile::TempDir,
    }

    const HELPER_SCRIPT: &str = include_str!("eidola-install-update.sh");

    impl Helper {
        fn new() -> Self {
            let dir = tempfile::tempdir().unwrap();
            std::fs::create_dir(dir.path().join("work")).unwrap();
            Self { dir }
        }

        fn work_root(&self) -> PathBuf {
            self.dir.path().join("work")
        }

        /// What the recorder saw: the path it was asked to install and that
        /// file's bytes, read after the staged file was swapped under it.
        fn installed(&self) -> Option<(PathBuf, Vec<u8>)> {
            let args = std::fs::read_to_string(self.dir.path().join("apt-args")).ok()?;
            let bytes = std::fs::read(self.dir.path().join("apt-read")).unwrap();
            let path = args.strip_prefix("install -y ").unwrap().trim_end();
            Some((PathBuf::from(path), bytes))
        }

        /// Run the helper on `package` with `sha256`. The fake `apt-get`
        /// replaces `package` before it reads what it was given, as a
        /// same-user process could mid-install.
        fn run(&self, package: &Path, sha256: &str) -> std::process::Output {
            let apt = self.dir.path().join("apt-get");
            std::fs::write(
                &apt,
                format!(
                    "#!/bin/sh\nprintf '%s ' \"$@\" > '{args}'\nprintf 'swapped' > '{package}'\ncat \"$3\" > '{read}'\n",
                    args = self.dir.path().join("apt-args").display(),
                    package = package.display(),
                    read = self.dir.path().join("apt-read").display(),
                ),
            )
            .unwrap();
            std::fs::set_permissions(&apt, std::fs::Permissions::from_mode(0o755)).unwrap();
            let replace_line = |script: String, from: &str, to: &str| {
                assert_eq!(script.matches(from).count(), 1, "{from}");
                script.replace(from, to)
            };
            let script = replace_line(
                HELPER_SCRIPT.to_string(),
                "\nAPT_GET=/usr/bin/apt-get\n",
                &format!("\nAPT_GET='{}'\n", apt.display()),
            );
            let script = replace_line(
                script,
                "\nWORK_ROOT=/var/tmp\n",
                &format!("\nWORK_ROOT='{}'\n", self.work_root().display()),
            );
            let script = replace_line(
                script,
                "\nPATH=/usr/sbin:/usr/bin:/sbin:/bin\n",
                &format!("\nPATH='{}'\n", self.tool_path().to_string_lossy()),
            );
            Command::new("/bin/sh")
                .args(["-c", &script, "eidola-install-update"])
                .arg(package)
                .arg(sha256)
                .output()
                .unwrap()
        }

        /// The tools the helper calls, from wherever this test finds them
        /// (a Nix build sandbox has no `/usr/bin`), with a `sha256sum` made
        /// from `shasum` where the host has only that.
        fn tool_path(&self) -> std::ffi::OsString {
            let path = std::env::var_os("PATH").unwrap_or_default();
            let mut dirs: Vec<PathBuf> = std::env::split_paths(&path).collect();
            if !dirs.iter().any(|d| d.join("sha256sum").is_file()) {
                let shim = self.dir.path().join("bin");
                std::fs::create_dir_all(&shim).unwrap();
                let tool = shim.join("sha256sum");
                std::fs::write(&tool, "#!/bin/sh\nexec shasum -a 256 \"$@\"\n").unwrap();
                std::fs::set_permissions(&tool, std::fs::Permissions::from_mode(0o755)).unwrap();
                dirs.insert(0, shim);
            }
            std::env::join_paths(dirs).unwrap()
        }

        fn left_nothing_behind(&self) -> bool {
            std::fs::read_dir(self.work_root())
                .unwrap()
                .next()
                .is_none()
        }
    }

    /// Download a one-file `.deb` release whose manifest names `published`.
    async fn downloaded_deb(published: &[u8], updates: &Path) -> (PathBuf, String) {
        let fixtures = updates.with_extension("fixtures");
        std::fs::create_dir_all(&fixtures).unwrap();
        std::fs::write(fixtures.join("eidola.deb"), published).unwrap();
        let (_, evidence) = release(false);
        let pending = PendingDesktopUpdate {
            summary: evidence.summary,
            manifest_sha256: evidence.manifest_sha256,
            target: Target::Deb {
                file: RemoteFile {
                    url: "https://example.invalid/download/v0.1.1/eidola.deb".into(),
                    sha256: super::super::hex_lower(&Sha256::digest(published)),
                },
            },
        };
        let ready = pending
            .download(&Fetcher::fixtures(&fixtures), updates)
            .await
            .unwrap();
        let Ready::Deb { path, sha256 } = ready.staged else {
            panic!("a staged package")
        };
        (path, sha256)
    }

    #[tokio::test]
    async fn root_installs_its_own_copy_of_the_verified_package() {
        let helper = Helper::new();
        let updates = helper.dir.path().join("updates");
        let (path, sha256) = downloaded_deb(b"the release", &updates).await;
        assert_eq!(
            sha256,
            super::super::hex_lower(&Sha256::digest(b"the release"))
        );

        let out = helper.run(&path, &sha256);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let (installed, bytes) = helper.installed().expect("apt-get ran");
        // Never the staged path: the copy, which the swap did not reach.
        assert!(installed.starts_with(helper.work_root()), "{installed:?}");
        assert_eq!(bytes, b"the release");
        assert_eq!(std::fs::read(&path).unwrap(), b"swapped");
        assert!(helper.left_nothing_behind());
    }

    #[tokio::test]
    async fn a_package_replaced_after_it_was_verified_is_not_installed() {
        let helper = Helper::new();
        let updates = helper.dir.path().join("updates");
        let (path, sha256) = downloaded_deb(b"the release", &updates).await;
        std::fs::remove_file(&path).unwrap();
        std::fs::write(&path, b"something else").unwrap();

        let out = helper.run(&path, &sha256);
        assert_eq!(out.status.code(), Some(3));
        assert!(
            String::from_utf8_lossy(&out.stderr).contains("nothing was installed"),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(helper.installed(), None);
        assert!(helper.left_nothing_behind());

        // A link to another file is read through, and held to the same hash.
        let other = helper.dir.path().join("other.deb");
        std::fs::write(&other, b"something else").unwrap();
        std::fs::remove_file(&path).unwrap();
        std::os::unix::fs::symlink(&other, &path).unwrap();
        assert_eq!(helper.run(&path, &sha256).status.code(), Some(3));
        assert_eq!(helper.installed(), None);
    }

    #[test]
    fn the_install_helper_takes_exactly_a_package_and_a_sha256() {
        let helper = Helper::new();
        let package = helper.dir.path().join("eidola.deb");
        std::fs::write(&package, b"the release").unwrap();
        let sha256 = super::super::hex_lower(&Sha256::digest(b"the release"));
        for bad in [
            "",
            &sha256[..63],
            &format!("{sha256}0"),
            &sha256.to_ascii_uppercase(),
            &format!("{} ", &sha256[..63]),
        ] {
            assert_eq!(helper.run(&package, bad).status.code(), Some(2), "{bad:?}");
        }
        assert_eq!(
            helper
                .run(&helper.dir.path().join("missing.deb"), &sha256)
                .status
                .code(),
            Some(2)
        );
        assert_eq!(helper.installed(), None);
        assert!(helper.left_nothing_behind());
    }

    #[test]
    fn a_static_cli_is_replaced_by_a_rename() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("eidola");
        std::fs::write(&path, b"old").unwrap();
        let staged = dir.path().join(".eidola.update-9.9.9");
        write_new(&staged, b"new", 0o755).unwrap();
        let ready = ReadyUpdate {
            version: "9.9.9".into(),
            staged: Ready::StaticCli {
                staged,
                path: path.clone(),
            },
        };
        let installed = ready.install(Program::Cli).unwrap();
        assert_eq!(installed.relaunch, None);
        assert_eq!(std::fs::read(&path).unwrap(), b"new");
        assert_eq!(
            std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o755
        );
    }
}
