//! Operator-controlled signing. No retry crosses an upload or replays a claim.
//! Only a recognizable token failure before a bundle was produced is eligible
//! for another touch. A failed Rekor request may already have been recorded.

use std::fs;
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::process::Command;

use anyhow::{Context, Result, bail, ensure};

use super::{Signer, cosign_command};

/// This is a readiness prompt, separate from the explicit "yes" affirmations.
/// EOF, including a closed pipe, must never authorize another attempt.
fn ready(input: &mut impl BufRead, out: &mut impl Write, action: &str) -> Result<()> {
    write!(out, "\n> Press Enter {action} (q to cancel): ")?;
    out.flush()?;
    let mut line = String::new();
    input
        .read_line(&mut line)
        .context("reading signing prompt")?;
    ensure!(matches!(line.as_str(), "\n" | "\r\n"), "signing cancelled");
    Ok(())
}

pub(super) fn read_key_file(
    path: &Path,
    dry_run: bool,
    input: &mut impl BufRead,
    out: &mut impl Write,
) -> Result<String> {
    loop {
        match fs::read_to_string(path) {
            Ok(contents) => return Ok(contents),
            Err(e) if !dry_run && e.kind() == io::ErrorKind::NotFound => {
                writeln!(out, "\n  ML-DSA-87 key file not found: {}", path.display())?;
                ready(input, out, "after connecting the key storage")?;
            }
            Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
        }
    }
}

pub(super) fn sign(
    signer: &Signer<'_>,
    statement: &[u8],
    context: &[u8],
    path: &Path,
    bundle: &Path,
) -> Result<Vec<u8>> {
    let hardware = signer.cosign_key.starts_with("pkcs11:");
    let mut cmd = cosign_command(signer.pin.as_deref().map(String::as_str));
    if hardware {
        // Clients expect the pinned public key, without a slot certificate.
        cmd.env("COSIGN_PKCS11_IGNORE_CERTIFICATE", "1");
    }
    cmd.args(["sign-blob", "--yes", "--key", signer.cosign_key, "--bundle"])
        .arg(bundle)
        .arg(path);
    let request = Request {
        path,
        statement,
        bundle,
        hardware,
    };
    request.run(
        &mut io::stdin().lock(),
        &mut io::stderr(),
        || signer.ml_dsa.sign(statement, context),
        &mut cmd,
    )
}

struct Request<'a> {
    path: &'a Path,
    statement: &'a [u8],
    bundle: &'a Path,
    hardware: bool,
}

impl Request<'_> {
    fn run(
        &self,
        input: &mut impl BufRead,
        out: &mut impl Write,
        mut sign_local: impl FnMut() -> Result<Vec<u8>>,
        cosign: &mut Command,
    ) -> Result<Vec<u8>> {
        writeln!(out, "\n== Signing ==\n  {}", self.path.display())?;
        let name = self
            .path
            .file_name()
            .context("missing document name")?
            .to_string_lossy();
        // Sign locally before making any public log entry. The key has
        // already been unlocked and pinned, so no further disk access is
        // needed. Keep this signature across retries of the same document.
        let mut signature = None;
        loop {
            if self.hardware {
                ready(input, out, &format!("when ready to sign {name}"))?;
            }
            ensure!(
                fs::read(self.path)? == self.statement,
                "{} changed before signing",
                self.path.display()
            );
            ensure!(
                !self.bundle.try_exists()?,
                "signature bundle already exists at {}",
                self.bundle.display()
            );
            if signature.is_none() {
                match sign_local() {
                    Ok(bytes) => signature = Some(bytes),
                    Err(e) if self.hardware => {
                        writeln!(
                            out,
                            "\n  ML-DSA-87 signing failed: {e:#}. Cosign has not run."
                        )?;
                        continue;
                    }
                    Err(e) => return Err(e),
                }
            }

            if self.hardware {
                writeln!(out, "\n>>> Touch the YubiKey when it flashes. <<<\n")?;
                out.flush()?;
            }
            // --yes is already set. Keep cosign's non-interactive consent
            // text and expected missing-certificate warning off the prompt.
            let result = cosign.output().context("running `cosign sign-blob`")?;
            let stderr = String::from_utf8_lossy(&result.stderr);
            if result.status.success() {
                for line in stderr.lines().map(str::trim) {
                    if line.starts_with("WARNING:")
                        && !(self.hardware
                            && line
                                == "WARNING: no x509 certificate retrieved from the PKCS11 token")
                    {
                        writeln!(out, "  cosign: {line}")?;
                    }
                }
                ensure!(
                    fs::read(self.path)? == self.statement,
                    "{} changed during signing",
                    self.path.display()
                );
                return signature.context("missing ML-DSA-87 signature");
            }

            let detail = stderr
                .lines()
                .find(|line| line.starts_with("Error:"))
                .or_else(|| stderr.lines().rev().find(|line| !line.trim().is_empty()))
                .unwrap_or("no error message from cosign");
            if !self.hardware || !retryable_token_error(&stderr) || self.bundle.try_exists()? {
                bail!("cosign sign-blob failed ({}): {detail}", result.status);
            }
            writeln!(
                out,
                "  Token signing failed. Check the device before retrying.\n  {detail}"
            )?;
        }
    }
}

fn retryable_token_error(stderr: &str) -> bool {
    // Match whole words. In particular, cosign's consent notice includes
    // "By typing 'y'", and "typing" itself contains the letters "pin".
    let message = stderr.to_ascii_uppercase();
    if message
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|word| matches!(word, "PIN" | "PASSPHRASE" | "PASSWORD"))
    {
        return false;
    }
    let mut retry = false;
    for code in message.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
        match code {
            "CKR_USER_NOT_LOGGED_IN"
            | "CKR_FUNCTION_CANCELED"
            | "CKR_DEVICE_REMOVED"
            | "CKR_TOKEN_NOT_PRESENT" => retry = true,
            other if other.starts_with("CKR_") => return false,
            _ => {}
        }
    }
    retry
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_explicit_token_errors_without_a_pin_failure_are_retried() {
        assert!(retryable_token_error(
            "By typing 'y', you attest that ...\nError: pkcs11: 0x101: CKR_USER_NOT_LOGGED_IN"
        ));
        for fatal in [
            "CKR_PIN_INCORRECT",
            "CKR_PIN_LOCKED",
            "incorrect PIN",
            "CKR_GENERAL_ERROR",
            "bad passphrase",
        ] {
            assert!(!retryable_token_error(&format!(
                "{fatal}: CKR_USER_NOT_LOGGED_IN"
            )));
        }
        assert!(!retryable_token_error("failed to upload to Rekor: timeout"));
    }

    #[test]
    fn enter_is_distinct_from_affirmation_and_eof_is_never_consent() {
        for input in ["", "q\n", "yes\n", " \n", "x"] {
            assert!(ready(&mut input.as_bytes(), &mut Vec::new(), "to retry").is_err());
        }
        for input in ["\n", "\r\n"] {
            ready(&mut input.as_bytes(), &mut Vec::new(), "to retry").unwrap();
        }
    }

    #[test]
    fn missing_media_can_wait_but_dry_run_never_waits() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("key.json");
        let mut prompts = Vec::new();
        let mut input = &b"\nq\n"[..];
        assert!(read_key_file(&path, true, &mut input, &mut prompts).is_err());
        assert!(prompts.is_empty());
        assert!(read_key_file(&path, false, &mut input, &mut prompts).is_err());
        assert_eq!(
            String::from_utf8(prompts)
                .unwrap()
                .matches("Press Enter")
                .count(),
            2
        );
        fs::write(&path, "mounted").unwrap();
        assert_eq!(
            read_key_file(&path, false, &mut input, &mut Vec::new()).unwrap(),
            "mounted"
        );
    }

    #[cfg(unix)]
    mod process {
        use super::*;

        // No global PATH mutation, real token, network or release keys.
        fn exercise(
            hardware: bool,
            input: &str,
            script: &str,
            sign: impl FnMut() -> Result<Vec<u8>>,
        ) -> (Result<Vec<u8>>, String, usize) {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("release-statement.json");
            let bundle = dir.path().join("bundle");
            let calls = dir.path().join("calls");
            fs::write(&path, b"message").unwrap();
            fs::write(&calls, b"").unwrap();
            let mut cmd = Command::new("sh");
            cmd.current_dir(dir.path())
                .arg("-c")
                .arg(format!("echo call >> calls\n{script}"));
            let mut out = Vec::new();
            let req = Request {
                path: &path,
                statement: b"message",
                bundle: &bundle,
                hardware,
            };
            let result = req.run(&mut input.as_bytes(), &mut out, sign, &mut cmd);
            (
                result,
                String::from_utf8(out).unwrap(),
                fs::read_to_string(calls).unwrap().lines().count(),
            )
        }

        #[test]
        fn missed_touch_needs_a_second_enter_and_reuses_local_signature() {
            let mut local = 0;
            let (result, prompts, calls) = exercise(
                true,
                "\n\n",
                r#"
                echo "By typing 'y', you attest that ..." >&2
                echo "WARNING: no x509 certificate retrieved from the PKCS11 token" >&2
                if [ ! -e tried ]; then
                    touch tried
                    echo "Error: signing bundle: pkcs11: 0x101: CKR_USER_NOT_LOGGED_IN" >&2
                    exit 1
                fi
                echo "WARNING: unexpected" >&2
                echo "Wrote bundle to file bundle" >&2
                echo signed > bundle
            "#,
                || {
                    local += 1;
                    Ok(vec![42])
                },
            );
            assert_eq!(result.unwrap(), [42]);
            assert_eq!((local, calls), (1, 2));
            assert_eq!(prompts.matches("Press Enter").count(), 2);
            assert_eq!(prompts.matches("Touch the YubiKey").count(), 2);
            assert!(prompts.find("Press Enter").unwrap() < prompts.find("Touch").unwrap());
            assert!(prompts.contains("CKR_USER_NOT_LOGGED_IN"));
            assert!(prompts.contains("WARNING: unexpected"));
            assert!(!prompts.contains("By typing"));
            assert!(!prompts.contains("no x509"));
            assert!(!prompts.contains("Wrote bundle"));
        }

        #[test]
        fn local_signing_can_retry_before_any_touch() {
            let mut attempts = 0;
            let (result, prompts, calls) = exercise(true, "\n\n", "echo signed > bundle", || {
                attempts += 1;
                if attempts == 1 {
                    bail!("local signer unavailable");
                }
                Ok(vec![1])
            });
            result.unwrap();
            assert_eq!((attempts, calls), (2, 1));
            assert_eq!(prompts.matches("Press Enter").count(), 2);
            assert_eq!(prompts.matches("Touch the YubiKey").count(), 1);
        }

        #[test]
        fn pin_rejection_partial_bundle_or_ambiguous_failure_stop_immediately() {
            for failure in [
                "echo CKR_PIN_INCORRECT >&2; exit 1",
                "echo 'Rekor timeout' >&2; exit 1",
                "echo partial > bundle; echo CKR_USER_NOT_LOGGED_IN >&2; exit 1",
            ] {
                let (result, prompts, calls) = exercise(true, "\n\n", failure, || Ok(vec![]));
                assert!(result.is_err());
                assert_eq!((prompts.matches("Press Enter").count(), calls), (1, 1));
            }
        }

        #[test]
        fn abort_or_changed_document_prevents_a_second_attempt() {
            for (input, script) in [
                ("\nq\n", "echo CKR_USER_NOT_LOGGED_IN >&2; exit 1"),
                ("\n", "echo CKR_USER_NOT_LOGGED_IN >&2; exit 1"),
                (
                    "\n\n",
                    "echo changed > release-statement.json; echo CKR_DEVICE_REMOVED >&2; exit 1",
                ),
            ] {
                let (result, prompts, calls) = exercise(true, input, script, || Ok(vec![]));
                assert!(result.is_err());
                assert_eq!((prompts.matches("Press Enter").count(), calls), (2, 1));
            }
        }

        #[test]
        fn software_signing_never_waits_for_a_token() {
            let (result, prompts, calls) =
                exercise(false, "", "echo signed > bundle", || Ok(vec![3]));
            assert_eq!(result.unwrap(), [3]);
            assert_eq!(calls, 1);
            assert!(!prompts.contains("Press Enter") && !prompts.contains("YubiKey"));
        }
    }
}
