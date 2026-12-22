//! Background resolver for the current legal-document versions.
//!
//! The terms of service and privacy policy govern billing, support, and
//! privacy practices that exist independently of any client/server release,
//! so their required versions must not be baked into the (measured, and
//! therefore per-release-immutable) server configuration. Instead, the
//! published website is the source of truth: this module polls each
//! document's exact source bytes (`/terms/source.md`, `/privacy/source.md`
//! — published by the site builder alongside the rendered page), computes
//! the SHA-256 of those bytes itself, parses the front-matter `version` and
//! optional `required_from`, and advances the shared `required_document_version` table.
//!
//! A version is required of new accounts, and can be accepted, as soon as it
//! is recorded. Existing accounts are held to it from `required_from`, at
//! [`REQUIRED_FROM_HOUR_UTC`], or at once without one
//! (`db::get_unaccepted_documents`).
//!
//! Ordering and failure semantics:
//! - Advancement is **monotonic** (requirements select the highest version
//!   recorded by `db::record_required_document`), so a stale CDN edge, a lagging
//!   poll, or a website outage can never *regress* the requirement — it
//!   can only pause its advancement. CI enforces that a document's bytes
//!   never change without a version increment, which is what makes the
//!   integer ordering trustworthy.
//! - A recorded date is permanent, so a `required_from` that cannot be read
//!   fails that poll and records nothing. It never counts as no date, which
//!   would require the version of every account at once.
//! - Because the table is shared by every account service instance, one instance
//!   observing a new version converges the whole cluster's acceptance
//!   gates immediately; per-instance polling lag only delays *discovery*,
//!   never consistency.
//! - Poll failures are logged and retried on the next tick; the gate keeps
//!   enforcing the last known requirement. There is no fail-closed path —
//!   the gate is a legal formality, not a security boundary.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use deadpool_postgres::Pool;
use sha2::{Digest, Sha256};
use tracing::{info, warn};

use crate::db::{self, RequiredDocumentRow};
use crate::helpers::unix_to_iso;

/// The hour of the `required_from` day from which existing accounts are held
/// to a version: late enough that every US time zone's calendar shows the day.
const REQUIRED_FROM_HOUR_UTC: i64 = 12;

/// The gated documents: (document name, source path, rendered-page path).
/// Paths are joined onto the feed base URL.
pub const DOCUMENTS: &[(&str, &str, &str)] = &[
    ("terms_of_service", "/terms/source.md", "/terms/"),
    ("privacy_policy", "/privacy/source.md", "/privacy/"),
];

/// Extract the front-matter `version = N` from a document's source bytes.
/// The front matter is the TOML block fenced by `+++` lines (the site
/// builder's format); this parser is deliberately narrow — we control both
/// producers of these files, and CI validates them at publish time.
pub fn parse_front_matter_version(src: &str) -> Option<i64> {
    let rest = src.strip_prefix("+++")?;
    let (raw, _) = rest.split_once("\n+++")?;
    for line in raw.lines() {
        if let Some(value) = line.trim().strip_prefix("version")
            && let Some(value) = value.trim_start().strip_prefix('=')
        {
            return value.trim().parse().ok();
        }
    }
    None
}

/// Extract the optional front-matter `required_from = "YYYY-MM-DD"`, as the
/// instant it takes effect. Any other front-matter line that mentions the key
/// is an error, as `scripts/check-legal-doc-versions.sh` also has it.
pub fn parse_front_matter_required_from(src: &str) -> Result<Option<SystemTime>, String> {
    let Some((raw, _)) = src
        .strip_prefix("+++")
        .and_then(|rest| rest.split_once("\n+++"))
    else {
        return Err("no front matter".into());
    };
    let mut lines = raw.lines().filter(|line| line.contains("required_from"));
    let Some(line) = lines.next() else {
        return Ok(None);
    };
    line.trim()
        .strip_prefix("required_from")
        .and_then(|rest| rest.trim_start().strip_prefix('='))
        .and_then(|value| value.trim().strip_prefix('"')?.strip_suffix('"'))
        .and_then(required_from_instant)
        .filter(|_| lines.next().is_none())
        .map(Some)
        .ok_or_else(|| "`required_from` is not one \"YYYY-MM-DD\" date".into())
}

/// The instant a `YYYY-MM-DD` date in this century takes effect. Formatting
/// the instant must give the date back, which no malformed or impossible one
/// does.
fn required_from_instant(date: &str) -> Option<SystemTime> {
    if date.len() != 10 || !date.starts_with("20") {
        return None;
    }
    let mut parts = date.split('-').map(|part| part.parse::<i64>().ok());
    let (year, month, day) = (parts.next()??, parts.next()??, parts.next()??);
    // Years counted from March, so a leap day ends one.
    let (y, m) = if month > 2 {
        (year, month - 3)
    } else {
        (year - 1, month + 9)
    };
    let days = 365 * y + y / 4 - y / 100 + y / 400 + (153 * m + 2) / 5 + day - 1 - 719_468;
    let secs = days * 86_400 + REQUIRED_FROM_HOUR_UTC * 3600;
    (unix_to_iso(secs) == format!("{date}T{REQUIRED_FROM_HOUR_UTC:02}:00:00Z"))
        .then(|| UNIX_EPOCH + Duration::from_secs(secs.unsigned_abs()))
}

/// Fetch one document's source and turn it into a required-document row and
/// the instant existing accounts are held to it, if it names one.
async fn resolve_document(
    client: &reqwest::Client,
    base_url: &str,
    document: &str,
    source_path: &str,
    page_path: &str,
) -> Result<(RequiredDocumentRow, Option<SystemTime>), String> {
    let url = format!("{base_url}{source_path}");
    let resp = client
        .get(&url)
        .send()
        .await
        .map_err(|e| format!("fetch {url}: {e}"))?
        .error_for_status()
        .map_err(|e| format!("fetch {url}: {e}"))?;
    let bytes = resp.bytes().await.map_err(|e| format!("read {url}: {e}"))?;

    let text = std::str::from_utf8(&bytes).map_err(|e| format!("{url}: not utf-8: {e}"))?;
    let version = parse_front_matter_version(text)
        .ok_or_else(|| format!("{url}: no front-matter `version = N`"))?;
    let required_from =
        parse_front_matter_required_from(text).map_err(|e| format!("{url}: {e}"))?;
    let sha256 = hex::encode(Sha256::digest(&bytes));

    Ok((
        RequiredDocumentRow {
            document: document.to_string(),
            version,
            sha256,
            url: format!("{base_url}{page_path}"),
        },
        required_from,
    ))
}

/// One poll pass over every gated document. Failures are per-document and
/// logged; the shared requirement history only ever grows.
pub async fn poll_once(pool: &Pool, client: &reqwest::Client, base_url: &str) {
    use db::RecordRequiredOutcome;
    for (document, source_path, page_path) in DOCUMENTS {
        let outcome = match resolve_document(client, base_url, document, source_path, page_path)
            .await
        {
            Ok((row, required_from)) => {
                match db::record_required_document(pool, &row, required_from).await {
                    Ok(RecordRequiredOutcome::Recorded) => {
                        info!(
                            "terms feed: recorded {} version {} ({})",
                            row.document, row.version, row.sha256
                        );
                        "recorded"
                    }
                    Ok(RecordRequiredOutcome::AlreadyRecorded) => "unchanged",
                    Ok(RecordRequiredOutcome::HashConflict { stored_sha256 }) => {
                        warn!(
                            "terms feed: published {} version {} has hash {} but version {} was \
                     recorded with hash {} — the document's bytes changed without a \
                     version increment (versioning-contract violation; CI should have \
                     caught this). Keeping the recorded hash; publish a new version to \
                     resolve.",
                            row.document, row.version, row.sha256, row.version, stored_sha256
                        );
                        "conflict"
                    }
                    Err(e) => {
                        warn!("terms feed: recording {} failed: {}", row.document, e);
                        "record_failed"
                    }
                }
            }
            Err(e) => {
                warn!("terms feed: {}", e);
                "fetch_failed"
            }
        };
        crate::telemetry::metrics::TERMS_FEED_POLLS.add(
            1,
            &[
                opentelemetry::KeyValue::new("document", *document),
                opentelemetry::KeyValue::new("outcome", outcome),
            ],
        );
    }
}

/// Spawn the polling loop: one pass immediately, then every `refresh`.
pub fn spawn_terms_feed_task(pool: Pool, base_url: String, refresh: Duration) {
    let client = reqwest::Client::builder()
        .tls_backend_preconfigured(eidola_billing::tls_config())
        .build()
        .expect("failed to build terms feed HTTP client");

    tokio::spawn(async move {
        loop {
            poll_once(&pool, &client, &base_url).await;
            tokio::time::sleep(refresh).await;
        }
    });
}

/// The static terms pin, a development and test alternative to the feed:
/// `TERMS_OF_SERVICE_SHA256` / `PRIVACY_POLICY_SHA256`, each with an optional
/// `_VERSION` (default 1) and `_URL`. Seeded once at startup through the same
/// monotonic upsert the poller uses, and required of every account at once.
pub fn seed_from_env(env: &eidola_common::env::Env) -> Result<Vec<RequiredDocumentRow>, String> {
    let mut seed = Vec::new();
    for (document, hash_var, version_var, url_var, default_url) in [
        (
            "terms_of_service",
            "TERMS_OF_SERVICE_SHA256",
            "TERMS_OF_SERVICE_VERSION",
            "TERMS_OF_SERVICE_URL",
            "https://www.eidola.ai/terms/",
        ),
        (
            "privacy_policy",
            "PRIVACY_POLICY_SHA256",
            "PRIVACY_POLICY_VERSION",
            "PRIVACY_POLICY_URL",
            "https://www.eidola.ai/privacy/",
        ),
    ] {
        let Some(sha256) = env.var(hash_var).filter(|s| !s.is_empty()) else {
            continue;
        };
        if sha256.len() != 64 || !sha256.chars().all(|c| c.is_ascii_hexdigit()) {
            return Err(format!(
                "{} must be 64 hex chars (a SHA-256)",
                env.name(hash_var)
            ));
        }
        let version = env
            .var(version_var)
            .filter(|s| !s.is_empty())
            .map(|s| {
                s.parse::<i64>()
                    .map_err(|_| format!("{} must be a positive integer", env.name(version_var)))
            })
            .transpose()?
            .unwrap_or(1);
        if version < 1 {
            return Err(format!("{} must be >= 1", env.name(version_var)));
        }
        let url = env
            .var(url_var)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| default_url.to_string());
        seed.push(RequiredDocumentRow {
            document: document.to_string(),
            version,
            sha256: sha256.to_lowercase(),
            url,
        });
    }
    Ok(seed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_version_from_front_matter() {
        let src = "+++\ntitle = \"Terms\"\nversion = 3\n+++\n\n# Terms\n";
        assert_eq!(parse_front_matter_version(src), Some(3));
    }

    #[test]
    fn missing_version_or_front_matter_is_none() {
        assert_eq!(parse_front_matter_version("# No front matter\n"), None);
        assert_eq!(
            parse_front_matter_version("+++\ntitle = \"T\"\n+++\nbody"),
            None
        );
    }

    #[test]
    fn version_key_prefix_collisions_are_not_versions() {
        // `versionish = 9` must not parse as `version`.
        let src = "+++\nversionish = 9\nversion = 2\n+++\n";
        assert_eq!(parse_front_matter_version(src), Some(2));
    }

    fn required_from(line: &str) -> Result<Option<SystemTime>, String> {
        parse_front_matter_required_from(&format!(
            "+++\nversion = 2\n{line}\n+++\n\nrequired_from = body text\n"
        ))
    }

    #[test]
    fn required_from_is_noon_utc_on_the_date() {
        for (date, unix) in [
            ("2027-01-01", 1_798_804_800),
            ("2027-02-28", 1_803_816_000),
            ("2028-02-29", 1_835_438_400),
            ("2028-12-31", 1_861_876_800),
            ("2000-03-01", 951_912_000),
        ] {
            assert_eq!(
                required_from(&format!("required_from = \"{date}\"")),
                Ok(Some(UNIX_EPOCH + Duration::from_secs(unix))),
                "{date}"
            );
        }
        assert_eq!(required_from("title = \"T\""), Ok(None));
    }

    #[test]
    fn a_required_from_that_cannot_be_read_is_an_error() {
        for line in [
            "required_from = \"2027-02-29\"",
            "required_from = \"2027-00-10\"",
            "required_from = \"2027-13-01\"",
            "required_from = \"2027-04-31\"",
            "required_from = \"2027-04-00\"",
            "required_from = \"2027-4-1\"",
            "required_from = \"2027-004-1\"",
            "required_from = \"2027-01-01-\"",
            "required_from = \"2027/01/01\"",
            "required_from = \"0227-01-01\"",
            "required_from = \"2027-01-01T00:00:00Z\"",
            "required_from = \"20é7-01-1\"",
            "required_from = \"\"",
            "required_from = \"",
            "required_from =",
            "required_from",
            "required_from = 2027-01-01",
            "required_from = '2027-01-01'",
            "required_from = \"2027-01-01\" # note",
            "# required_from = \"2027-01-01\"",
            "\"required_from\" = \"2027-01-01\"",
            "required_from = \"2027-01-01\"\nrequired_from = \"2027-01-01\"",
        ] {
            assert!(required_from(line).is_err(), "{line}");
        }
    }

    #[test]
    fn unterminated_front_matter_is_none() {
        assert_eq!(parse_front_matter_version("+++\nversion = 1\n"), None);
    }
}
