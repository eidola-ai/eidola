//! A presentation of the verifier's evidence. Nothing here decides whether
//! a release passes verification or whether a user may install it.

use std::collections::{BTreeMap, BTreeSet};

use eidola_app_core::{
    trust_root,
    updater::UnaffirmedClaim,
    updates::{ClaimDelta, ReleaseReview, VerifiedRelease},
};
use gpui::{
    Context, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, div,
};
use gpui_base::SelectableText;
use gpui_component::{ActiveTheme, Icon, IconName, Sizable, StyledExt, h_flex, v_flex};

use super::UpdatesView;
use crate::i18n::msg_in;
use crate::probe::Probe as _;

/// An entry of the Rekor transparency log, by its index.
fn rekor(index: impl std::fmt::Display) -> String {
    // not localized: the log's name and an identifier in it.
    format!("Rekor #{index}")
}

/// What a row says about a value, and the value on the line under it.
fn titled(title: SharedString, value: &str) -> String {
    format!("{title}\n{value}")
}

/// The evidence, which its methods word in the locale `tag` names. Names,
/// claims, notes, keys and hashes stand as they were signed.
///
/// Old cached results contain the signer summaries but no per-key evidence.
/// Never infer missing signatures, claims or a privacy comparison from them.
pub(super) struct UpdateDetails<'a> {
    pub review: Option<&'a ReleaseReview>,
    pub required: u32,
    pub eligible: &'a [String],
    pub attestations: Vec<Attestation<'a>>,
    pub release_signers: &'a [String],
    pub digest: Option<&'a str>,
    pub notes: Option<&'a str>,
    pub previous_commit: Option<&'a str>,
    pub privacy_changed: Option<bool>,
}

pub(super) struct Attestation<'a> {
    pub name: &'a str,
    pub jurisdiction: &'a str,
    pub rekor: u64,
    pub key: Option<&'a str>,
    pub preamble: Option<&'a str>,
    pub claims: Vec<Claim<'a>>,
}

pub(super) struct Claim<'a> {
    pub id: &'a str,
    pub statement: &'a str,
    /// Present when this signed document omits the claim. An absent document has no row.
    pub unaffirmed: Option<&'a UnaffirmedClaim>,
}

fn omission_detail(claim: &UnaffirmedClaim, tag: &str) -> String {
    match &claim.note {
        Some(reason) => titled(msg_in::updates_signed_note(tag), reason),
        None => msg_in::updates_no_note(tag).into(),
    }
}

impl<'a> UpdateDetails<'a> {
    pub fn from_review(review: &'a ReleaseReview) -> Self {
        Self {
            review: Some(review),
            required: review.required,
            eligible: &review.eligible,
            release_signers: &review.release_signers,
            notes: Some(&review.notes),
            previous_commit: review.previous_commit.as_deref(),
            digest: Some(&review.digest),
            privacy_changed: Some(review.privacy_sha256 != trust_root::PRIVACY_GUARANTEES_SHA256),
            attestations: review
                .attestations
                .iter()
                .map(|a| Attestation {
                    name: trust_root::attestant_label(&a.fingerprint_hex)
                        .unwrap_or(&a.attestant_name),
                    jurisdiction: &a.jurisdiction,
                    rekor: a.rekor_log_index,
                    key: Some(&a.fingerprint_hex),
                    preamble: Some(&a.attestant_statement),
                    claims: a
                        .claims
                        .iter()
                        .map(|claim| Claim {
                            id: &claim.claim_id,
                            statement: &claim.statement,
                            unaffirmed: None,
                        })
                        .chain(a.unaffirmed.iter().map(|claim| Claim {
                            id: &claim.claim_id,
                            statement: &claim.statement,
                            unaffirmed: Some(claim),
                        }))
                        .collect(),
                })
                .collect(),
        }
    }

    pub fn from_release(release: &'a VerifiedRelease) -> Self {
        if let Some(review) = release.review.as_deref() {
            return Self::from_review(review);
        }
        Self {
            review: None,
            required: trust_root::MIN_HUMAN_ATTESTATIONS,
            eligible: &[],
            attestations: release
                .attestants
                .iter()
                .map(|a| Attestation {
                    name: &a.name,
                    jurisdiction: &a.jurisdiction,
                    rekor: a.rekor_log_index,
                    key: None,
                    preamble: None,
                    claims: Vec::new(),
                })
                .collect(),
            release_signers: &[],
            digest: None,
            notes: None,
            previous_commit: None,
            privacy_changed: None,
        }
    }

    fn complete(&self) -> usize {
        // The verifier already counted distinct signers. Preserve that
        // distinction in the UI even when two people use the same name.
        self.attestations
            .iter()
            .filter(|a| a.claims.iter().all(|c| c.unaffirmed.is_none()))
            .count()
    }

    pub fn summary(&self, tag: &str) -> SharedString {
        msg_in::updates_summary(tag, self.complete() as i64, self.required as i64)
    }

    /// Keep each signed note visible without opening any disclosure.
    pub fn omissions(&self, tag: &str) -> Vec<String> {
        self.attestations
            .iter()
            .flat_map(|a| {
                a.claims.iter().filter_map(move |claim| {
                    let reason = omission_detail(claim.unaffirmed?, tag);
                    let omission = msg_in::updates_omission(tag, a.name, claim.id);
                    Some(format!("{omission}\n{}\n\n{reason}", claim.statement))
                })
            })
            .collect()
    }

    /// Suppress a duplicate in the structural diff only when every part of
    /// the omission is already visible in the warning.
    pub fn explains(&self, delta: &ClaimDelta) -> bool {
        let Some((key, id)) = delta
            .key
            .strip_prefix("unaffirmed/")
            .and_then(|s| s.split_once('/'))
        else {
            return false;
        };
        self.attestations.iter().any(|a| {
            a.key == Some(key)
                && a.claims.iter().any(|claim| {
                    claim.id == id
                        && Some(claim.statement) == delta.expected.as_deref()
                        && claim
                            .unaffirmed
                            .is_some_and(|answer| answer.note == delta.attested)
                })
        })
    }

    fn human_evidence(&self, tag: &str) -> Section {
        let mut section = Section::new("attestations", msg_in::updates_attestations(tag));
        section.rows.push(self.summary(tag).into());
        let mut claims = BTreeMap::<&str, Vec<String>>::new();
        let mut present = BTreeSet::new();
        for a in &self.attestations {
            let mut signer = format!("{} · {}\n{}", a.name, a.jurisdiction, rekor(a.rekor));
            if let Some(key) = a.key {
                present.insert(key);
                signer.push('\n');
                signer.push_str(&titled(msg_in::updates_signing_key(tag), key));
            }
            if let Some(preamble) = a.preamble {
                signer.push_str(&format!("\n{preamble}"));
            }
            section.rows.push(signer);
            for claim in &a.claims {
                let row = match claim.unaffirmed {
                    Some(answer) => format!(
                        "{}\n\n{}",
                        titled(
                            msg_in::updates_claim_unaffirmed(tag, a.name),
                            claim.statement
                        ),
                        omission_detail(answer, tag)
                    ),
                    None => titled(msg_in::updates_claim_affirmed(tag, a.name), claim.statement),
                };
                claims.entry(claim.id).or_default().push(row);
            }
        }
        for key in self.eligible {
            if !present.contains(key.as_str()) {
                let missing = match trust_root::attestant_label(key) {
                    Some(name) => msg_in::updates_no_attestation(tag, name),
                    None => msg_in::updates_no_attestation_key(tag),
                };
                section.rows.push(titled(missing, key));
            }
        }
        for (id, rows) in claims {
            section.rows.push(format!("{id}\n{}", rows.join("\n\n")));
        }
        section
    }

    /// A rejected release can carry authenticated evidence, but it must
    /// never offer external links or any installation action.
    pub fn sections(&self, release: Option<&VerifiedRelease>, tag: &str) -> Vec<Section> {
        let mut sections = Vec::new();
        if let Some(notes) = self.notes.filter(|s| !s.is_empty()) {
            sections.push(Section::new("notes", msg_in::updates_notes(tag)).row(notes));
        }
        sections.push(self.human_evidence(tag));
        if let Some(digest) = self.digest {
            let mut transition = Section::new("transition", msg_in::updates_authorization(tag))
                .row(titled(msg_in::updates_statement_sha256(tag), digest));
            for key in self.release_signers {
                let who = trust_root::attestant_label(key)
                    .map(|name| format!("{name}\n"))
                    .unwrap_or_default();
                let key = titled(msg_in::updates_authorizing_key(tag), key);
                transition.rows.push(format!("{who}{key}"));
            }
            sections.push(transition);
        }
        if let Some(release) = release {
            sections.extend(source_sections(
                &release.git_commit,
                self.previous_commit,
                self.privacy_changed,
                tag,
            ));
        }
        if let Some(review) = self.review {
            let ci = &review.ci;
            let mut signature = Section::new("ci", msg_in::updates_ci(tag))
                .row(titled(msg_in::updates_manifest_signer(tag), &ci.identity))
                .row(titled(msg_in::updates_issuer(tag), &ci.issuer))
                .row(titled(
                    msg_in::updates_source_commit(tag),
                    &ci.source_commit,
                ))
                .row(titled(msg_in::updates_runner(tag), &ci.environment))
                .row(rekor(ci.rekor_log_index))
                .row(titled(
                    msg_in::updates_manifest_sha256(tag),
                    &ci.manifest_sha256,
                ));
            if let Some(uri) = &ci.invocation {
                signature.rows.push(titled(msg_in::updates_run(tag), uri));
            }
            sections.push(signature);
            if let Some(privacy) = sections.iter_mut().find(|s| s.id == "privacy") {
                privacy.rows.push(titled(
                    msg_in::updates_installed_document(tag),
                    trust_root::PRIVACY_GUARANTEES_SHA256,
                ));
                privacy.rows.push(titled(
                    msg_in::updates_offered_document(tag),
                    &review.privacy_sha256,
                ));
            }
        } else if let Some(release) = release {
            sections.push(
                Section::new("ci", msg_in::updates_ci(tag))
                    .row(titled(
                        msg_in::updates_manifest_signer(tag),
                        &release.ci_identity,
                    ))
                    .row(rekor(release.rekor_log_index))
                    .row(titled(
                        msg_in::updates_manifest_sha256(tag),
                        &release.manifest_sha256,
                    )),
            );
        }
        sections
    }
}

const REPO: &str = "https://github.com/eidola-ai/eidola";

fn valid_commit(s: &str) -> bool {
    s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn source_sections(
    target: &str,
    installed: Option<&str>,
    changed: Option<bool>,
    tag: &str,
) -> [Section; 2] {
    let mut code = Section::new("source", msg_in::updates_code(tag));
    let mut privacy = Section::new(
        "privacy",
        match changed {
            Some(true) => msg_in::updates_privacy_changed(tag),
            Some(false) => msg_in::updates_privacy_unchanged(tag),
            None => msg_in::updates_privacy(tag),
        },
    );
    let installed = installed.filter(|s| valid_commit(s));
    if let Some(commit) = installed {
        code.rows
            .push(titled(msg_in::updates_installed_commit(tag), commit));
        privacy.links.push((
            msg_in::updates_installed_guarantees(tag),
            format!("{REPO}/blob/{commit}/docs/privacy-guarantees.md"),
        ));
    }
    code.rows
        .push(titled(msg_in::updates_offered_commit(tag), target));
    if valid_commit(target) {
        let source = match installed {
            Some(commit) => (
                msg_in::updates_compare(tag),
                format!("{REPO}/compare/{commit}..{target}"),
            ),
            None => (msg_in::updates_source(tag), format!("{REPO}/tree/{target}")),
        };
        code.links.push(source);
        privacy.links.push((
            msg_in::updates_offered_guarantees(tag),
            format!("{REPO}/blob/{target}/docs/privacy-guarantees.md"),
        ));
    }
    [code, privacy]
}

pub(super) struct Section {
    id: &'static str,
    title: SharedString,
    rows: Vec<String>,
    links: Vec<(SharedString, String)>,
}

impl Section {
    pub fn new(id: &'static str, title: SharedString) -> Self {
        Self {
            id,
            title,
            rows: Vec::new(),
            links: Vec::new(),
        }
    }

    pub fn row(mut self, text: impl Into<String>) -> Self {
        self.rows.push(text.into());
        self
    }

    pub fn render(self, view: &UpdatesView, cx: &Context<UpdatesView>) -> impl IntoElement {
        let Self {
            id,
            title,
            rows,
            links,
        } = self;
        let open = view.expanded.contains(id);
        let icon = if open {
            IconName::ChevronDown
        } else {
            IconName::ChevronRight
        };
        let theme = cx.theme();
        let hover = theme.muted;
        let header = h_flex()
            .id(id)
            .probe(format!("updates/{id}"), gpui::Role::Button, title.clone())
            .aria_expanded(open)
            .w_full()
            .gap_2()
            .py_2()
            .px_1()
            .text_sm()
            .font_medium()
            .cursor_pointer()
            .hover(move |style| style.bg(hover))
            .child(Icon::new(icon).small())
            .child(title)
            .on_click(cx.listener(move |this, _, _, cx| {
                if !this.expanded.remove(id) {
                    this.expanded.insert(id);
                }
                cx.notify();
            }));
        let mut section = v_flex()
            .id(SharedString::from(format!("section-{id}")))
            .w_full()
            .flex_none()
            .border_t_1()
            .border_color(theme.border)
            .child(header);
        if open {
            let mut body = v_flex().w_full().gap_3().pl_6().pr_2().pb_3().text_sm();
            for (i, row) in rows.into_iter().enumerate() {
                body = body.child(selectable(format!("{id}/{i}"), row, cx));
            }
            for (i, (label, url)) in links.into_iter().enumerate() {
                body = body.child(
                    div()
                        .id(("link", i))
                        .probe(
                            format!("updates/{id}/link/{i}"),
                            gpui::Role::Button,
                            label.clone(),
                        )
                        .cursor_pointer()
                        .underline()
                        .on_click(move |_, _, cx| cx.open_url(&url))
                        .child(label),
                );
            }
            section = section.child(body);
        }
        section
    }
}

/// Signed statements, notes and rejection diagnostics are untrusted plain
/// text. Never interpret Markdown, auto-link, or load referenced resources.
pub(super) fn selectable(id: String, text: String, cx: &gpui::App) -> impl IntoElement {
    let text = SharedString::from(text);
    div()
        .id(SharedString::from(id.clone()))
        .probe_value(
            format!("updates/{id}"),
            gpui::Role::Label,
            crate::i18n::msg::updates_detail(cx),
            text.clone(),
        )
        .w_full()
        .child(SelectableText::new("text", text))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_evidence_survives_an_installation_refusal() {
        use eidola_app_core::{updater::VerifiedAttestation, updates::ManifestSignature};
        let key = trust_root::trusted_attestants()[0].ecdsa_p384_fingerprint();
        let name = trust_root::attestant_label(&key).unwrap();
        let mut review = ReleaseReview {
            required: 1,
            eligible: vec![key.clone()],
            release_signers: vec![key.clone()],
            notes: "Review rules changed.".into(),
            digest: "a".repeat(64),
            previous_commit: Some("b".repeat(40)),
            privacy_sha256: trust_root::PRIVACY_GUARANTEES_SHA256.into(),
            ci: ManifestSignature {
                identity: "workflow".into(),
                issuer: "issuer".into(),
                source_commit: "c".repeat(40),
                environment: "github-hosted".into(),
                invocation: Some("run 34".into()),
                rekor_log_index: 20,
                manifest_sha256: "d".repeat(64),
            },
            attestations: vec![VerifiedAttestation {
                attestant_id: "test".into(),
                attestant_name: "Untrusted display name".into(),
                jurisdiction: "Test".into(),
                artifact_manifest_sha256: "d".repeat(64),
                fingerprint_hex: key,
                rekor_log_index: 21,
                attested_at: String::new(),
                attestant_statement: "My statement".into(),
                claims: vec![],
                privacy_guarantees_doc_sha256: trust_root::PRIVACY_GUARANTEES_SHA256.into(),
                unaffirmed: vec![UnaffirmedClaim {
                    claim_id: "privacy_guarantees_not_weakened".into(),
                    statement: "Claim".into(),
                    note: Some("My concern".into()),
                }],
            }],
        };
        let details = UpdateDetails::from_review(&review);
        assert_eq!(details.privacy_changed, Some(false));
        assert_eq!(details.complete(), 0);
        assert!(details.omissions("en")[0].starts_with(name));
        assert!(details.omissions("en")[0].contains("Signed note\nMy concern"));
        let sections = details.sections(None, "en");
        assert!(sections.iter().all(|s| s.links.is_empty()));
        let ci = sections
            .iter()
            .find(|s| s.id == "ci")
            .unwrap()
            .rows
            .join("\n");
        for fact in ["workflow", "issuer", "github-hosted", "run 34", "Rekor #20"] {
            assert!(ci.contains(fact));
        }
        review.attestations[0].unaffirmed[0].note = None;
        let details = UpdateDetails::from_review(&review);
        assert_eq!(details.complete(), 0);
        assert!(details.omissions("en")[0].ends_with("No note provided."));
        assert!(
            details
                .human_evidence("en")
                .rows
                .join("\n")
                .contains("Not affirmed\nClaim\n\nNo note provided.")
        );
        assert!(details.explains(&ClaimDelta {
            key: format!(
                "unaffirmed/{}/privacy_guarantees_not_weakened",
                review.attestations[0].fingerprint_hex
            ),
            expected: Some("Claim".into()),
            attested: None,
        }));
    }

    #[test]
    fn omissions_are_visible_even_when_enough_others_signed() {
        let eligible = ["alice".to_owned(), "bob".to_owned(), "carol".to_owned()];
        let signers = ["bob".to_owned()];
        let signer = |name, key, unaffirmed| Attestation {
            name,
            jurisdiction: "Test",
            key: Some(key),
            rekor: 12,
            preamble: Some("My statement"),
            claims: vec![Claim {
                id: "diff_reviewed",
                statement: "Exact text",
                unaffirmed,
            }],
        };
        let omission = UnaffirmedClaim {
            claim_id: "diff_reviewed".into(),
            statement: "Exact text".into(),
            note: Some("I could not verify the change.".into()),
        };
        let details = UpdateDetails {
            review: None,
            required: 1,
            eligible: &eligible,
            attestations: vec![
                signer("Alice", "alice", Some(&omission)),
                signer("Bob", "bob", None),
            ],
            release_signers: &signers,
            digest: Some("statement"),
            notes: Some("Release summary"),
            previous_commit: None,
            privacy_changed: Some(true),
        };
        assert_eq!(details.summary("en"), "1 complete attestation · 1 required");
        assert_eq!(
            details.omissions("en"),
            [
                "Alice did not affirm diff_reviewed\nExact text\n\nSigned note\nI could not verify the change.",
            ]
        );
        let mut delta = ClaimDelta {
            key: "unaffirmed/alice/diff_reviewed".into(),
            expected: Some("Exact text".into()),
            attested: Some("I could not verify the change.".into()),
        };
        assert!(details.explains(&delta));
        delta.attested = None;
        assert!(!details.explains(&delta));
        let sections = details.sections(None, "en");
        // No approved release means no deep links, even with signed evidence.
        assert!(sections.iter().all(|s| s.links.is_empty()));
        assert_eq!(sections[0].rows, ["Release summary"]);
        let evidence = sections[1].rows.join("\n");
        assert!(evidence.contains("My statement"));
        assert!(evidence.contains("✓ Bob · Attested\nExact text"));
        assert!(evidence.contains("✕ Alice · Not affirmed\nExact text"));
        assert!(evidence.contains("No attestation in this release for key\ncarol"));
        assert!(
            sections[2]
                .rows
                .contains(&"Authorizing key SHA-256\nbob".into())
        );
    }

    #[test]
    fn source_links_only_use_commit_ids() {
        let installed = "a".repeat(40);
        let target = "b".repeat(40);
        let [code, privacy] = source_sections(&target, Some(&installed), Some(true), "en");
        assert_eq!(
            code.links[0].1,
            format!("{REPO}/compare/{installed}..{target}")
        );
        assert!(privacy.title.ends_with("Text changed"));
        assert_eq!(privacy.links.len(), 2);
        assert!(privacy.links[0].1.contains(&installed));
        assert!(privacy.links[1].1.contains(&target));
        let invalid = "../../example.invalid";
        let [code, privacy] = source_sections(invalid, Some(invalid), None, "en");
        assert!(code.links.is_empty());
        assert!(privacy.links.is_empty());
        assert_eq!(privacy.title, "Privacy guarantees");
    }
}
