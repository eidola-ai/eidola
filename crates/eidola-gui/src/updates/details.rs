//! A presentation of the verifier's evidence. Nothing here decides whether
//! a release passes verification or whether a user may install it.

use std::collections::{BTreeMap, BTreeSet};

use eidola_app_core::{
    trust_root,
    updater::WithheldClaim,
    updates::{ClaimDelta, ReleaseReview, VerifiedRelease},
};
use gpui::{
    Context, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, div,
};
use gpui_base::SelectableText;
use gpui_component::{ActiveTheme, Icon, IconName, Sizable, StyledExt, h_flex, v_flex};

use super::UpdatesView;
use crate::probe::Probe as _;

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
    /// A signed reservation. Absence of an attestation has no claim row.
    pub withheld: Option<&'a WithheldClaim>,
}

fn reservation_detail(claim: &WithheldClaim) -> String {
    match &claim.explanation {
        Some(reason) => format!("Signed explanation\n{reason}"),
        None => "No explanation provided.".into(),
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
                            withheld: None,
                        })
                        .chain(a.withheld.iter().map(|claim| Claim {
                            id: &claim.claim_id,
                            statement: &claim.statement,
                            withheld: Some(claim),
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
            .filter(|a| a.claims.iter().all(|c| c.withheld.is_none()))
            .count()
    }

    pub fn summary(&self) -> String {
        let n = self.complete();
        let noun = if n == 1 {
            "attestation"
        } else {
            "attestations"
        };
        format!("{n} complete {noun} · {} required", self.required)
    }

    /// Keep each signed explanation visible without opening any disclosure.
    pub fn reservations(&self) -> Vec<String> {
        self.attestations
            .iter()
            .flat_map(|a| {
                a.claims.iter().filter_map(move |claim| {
                    let reason = reservation_detail(claim.withheld?);
                    Some(format!(
                        "{} withheld {}\n{}\n\n{}",
                        a.name, claim.id, claim.statement, reason
                    ))
                })
            })
            .collect()
    }

    /// Suppress a duplicate in the structural diff only when every part of
    /// the signed reservation is already visible in the warning.
    pub fn explains(&self, delta: &ClaimDelta) -> bool {
        let Some((key, id)) = delta
            .key
            .strip_prefix("withheld/")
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
                            .withheld
                            .is_some_and(|answer| answer.explanation == delta.attested)
                })
        })
    }

    fn human_evidence(&self) -> Section {
        let mut section = Section::new("attestations", "Attestation details");
        section.rows.push(self.summary());
        let mut claims = BTreeMap::<&str, Vec<String>>::new();
        let mut present = BTreeSet::new();
        for a in &self.attestations {
            let mut signer = format!("{} · {}\nRekor #{}", a.name, a.jurisdiction, a.rekor);
            if let Some(key) = a.key {
                present.insert(key);
                signer.push_str(&format!("\nSigning key SHA-256\n{key}"));
            }
            if let Some(preamble) = a.preamble {
                signer.push_str(&format!("\n{preamble}"));
            }
            section.rows.push(signer);
            for claim in &a.claims {
                let row = match claim.withheld {
                    Some(answer) => format!(
                        "✕ {} · Withheld\n{}\n\n{}",
                        a.name,
                        claim.statement,
                        reservation_detail(answer)
                    ),
                    None => format!("✓ {} · Attested\n{}", a.name, claim.statement),
                };
                claims.entry(claim.id).or_default().push(row);
            }
        }
        for key in self.eligible {
            if !present.contains(key.as_str()) {
                let who = trust_root::attestant_label(key).unwrap_or("key");
                section
                    .rows
                    .push(format!("No attestation in this release for {who}\n{key}"));
            }
        }
        for (id, rows) in claims {
            section.rows.push(format!("{id}\n{}", rows.join("\n\n")));
        }
        section
    }

    /// A rejected release can carry authenticated evidence, but it must
    /// never offer external links or any installation action.
    pub fn sections(&self, release: Option<&VerifiedRelease>) -> Vec<Section> {
        let mut sections = Vec::new();
        if let Some(notes) = self.notes.filter(|s| !s.is_empty()) {
            sections.push(Section::new("notes", "Release notes").row(notes));
        }
        sections.push(self.human_evidence());
        if let Some(digest) = self.digest {
            let mut transition = Section::new("transition", "Release authorization")
                .row(format!("Signed release statement SHA-256\n{digest}"));
            for key in self.release_signers {
                let who = trust_root::attestant_label(key)
                    .map(|name| format!("{name}\n"))
                    .unwrap_or_default();
                transition
                    .rows
                    .push(format!("{who}Authorizing key SHA-256\n{key}"));
            }
            sections.push(transition);
        }
        if let Some(release) = release {
            sections.extend(source_sections(
                &release.git_commit,
                self.previous_commit,
                self.privacy_changed,
            ));
        }
        if let Some(review) = self.review {
            let ci = &review.ci;
            let mut signature = Section::new("ci", "GitHub Actions signature")
                .row(format!("Manifest signed by\n{}", ci.identity))
                .row(format!("Issuer\n{}", ci.issuer))
                .row(format!("Certified source commit\n{}", ci.source_commit))
                .row(format!("Signing runner\n{}", ci.environment))
                .row(format!("Rekor #{}", ci.rekor_log_index))
                .row(format!("Artifact manifest SHA-256\n{}", ci.manifest_sha256));
            if let Some(uri) = &ci.invocation {
                signature.rows.push(format!("Signing run\n{uri}"));
            }
            sections.push(signature);
            if let Some(privacy) = sections.iter_mut().find(|s| s.id == "privacy") {
                privacy.rows.push(format!(
                    "Installed document SHA-256\n{}",
                    trust_root::PRIVACY_GUARANTEES_SHA256
                ));
                privacy.rows.push(format!(
                    "Offered document SHA-256\n{}",
                    review.privacy_sha256
                ));
            }
        } else if let Some(release) = release {
            sections.push(
                Section::new("ci", "GitHub Actions signature")
                    .row(format!("Manifest signed by\n{}", release.ci_identity))
                    .row(format!("Rekor #{}", release.rekor_log_index))
                    .row(format!(
                        "Artifact manifest SHA-256\n{}",
                        release.manifest_sha256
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

fn source_sections(target: &str, installed: Option<&str>, changed: Option<bool>) -> [Section; 2] {
    let mut code = Section::new("source", "Code changes");
    let mut privacy = Section::new(
        "privacy",
        match changed {
            Some(true) => "Privacy guarantees · Text changed",
            Some(false) => "Privacy guarantees · Unchanged",
            None => "Privacy guarantees",
        },
    );
    let installed = installed.filter(|s| valid_commit(s));
    if let Some(commit) = installed {
        code.rows.push(format!("Installed commit\n{commit}"));
        privacy.links.push((
            "Installed guarantees",
            format!("{REPO}/blob/{commit}/docs/privacy-guarantees.md"),
        ));
    }
    code.rows.push(format!("Offered commit\n{target}"));
    if valid_commit(target) {
        let source = match installed {
            Some(commit) => (
                "Compare commits",
                format!("{REPO}/compare/{commit}..{target}"),
            ),
            None => ("View source", format!("{REPO}/tree/{target}")),
        };
        code.links.push(source);
        privacy.links.push((
            "Offered guarantees",
            format!("{REPO}/blob/{target}/docs/privacy-guarantees.md"),
        ));
    }
    [code, privacy]
}

pub(super) struct Section {
    id: &'static str,
    title: &'static str,
    rows: Vec<String>,
    links: Vec<(&'static str, String)>,
}

impl Section {
    pub fn new(id: &'static str, title: &'static str) -> Self {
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
            .probe(format!("updates/{id}"), gpui::Role::Button, title)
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
                body = body.child(selectable(format!("{id}/{i}"), row));
            }
            for (i, (label, url)) in links.into_iter().enumerate() {
                body = body.child(
                    div()
                        .id(("link", i))
                        .probe(format!("updates/{id}/link/{i}"), gpui::Role::Button, label)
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
pub(super) fn selectable(id: String, text: String) -> impl IntoElement {
    let text = SharedString::from(text);
    div()
        .id(SharedString::from(id.clone()))
        .probe_value(
            format!("updates/{id}"),
            gpui::Role::Label,
            "Details",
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
                withheld: vec![WithheldClaim {
                    claim_id: "privacy_guarantees_not_weakened".into(),
                    statement: "Claim".into(),
                    explanation: Some("My concern".into()),
                }],
            }],
        };
        let details = UpdateDetails::from_review(&review);
        assert_eq!(details.privacy_changed, Some(false));
        assert_eq!(details.complete(), 0);
        assert!(details.reservations()[0].starts_with(name));
        assert!(details.reservations()[0].contains("Signed explanation\nMy concern"));
        let sections = details.sections(None);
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
        review.attestations[0].withheld[0].explanation = None;
        let details = UpdateDetails::from_review(&review);
        assert_eq!(details.complete(), 0);
        assert!(details.reservations()[0].ends_with("No explanation provided."));
        assert!(
            details
                .human_evidence()
                .rows
                .join("\n")
                .contains("Withheld\nClaim\n\nNo explanation provided.")
        );
        assert!(details.explains(&ClaimDelta {
            key: format!(
                "withheld/{}/privacy_guarantees_not_weakened",
                review.attestations[0].fingerprint_hex
            ),
            expected: Some("Claim".into()),
            attested: None,
        }));
    }

    #[test]
    fn reservations_are_visible_even_when_enough_others_signed() {
        let eligible = ["alice".to_owned(), "bob".to_owned(), "carol".to_owned()];
        let signers = ["bob".to_owned()];
        let signer = |name, key, withheld| Attestation {
            name,
            jurisdiction: "Test",
            key: Some(key),
            rekor: 12,
            preamble: Some("My statement"),
            claims: vec![Claim {
                id: "diff_reviewed",
                statement: "Exact text",
                withheld,
            }],
        };
        let objection = WithheldClaim {
            claim_id: "diff_reviewed".into(),
            statement: "Exact text".into(),
            explanation: Some("I could not verify the change.".into()),
        };
        let details = UpdateDetails {
            review: None,
            required: 1,
            eligible: &eligible,
            attestations: vec![
                signer("Alice", "alice", Some(&objection)),
                signer("Bob", "bob", None),
            ],
            release_signers: &signers,
            digest: Some("statement"),
            notes: Some("Release summary"),
            previous_commit: None,
            privacy_changed: Some(true),
        };
        assert_eq!(details.summary(), "1 complete attestation · 1 required");
        assert_eq!(
            details.reservations(),
            [
                "Alice withheld diff_reviewed\nExact text\n\nSigned explanation\nI could not verify the change.",
            ]
        );
        let mut delta = ClaimDelta {
            key: "withheld/alice/diff_reviewed".into(),
            expected: Some("Exact text".into()),
            attested: Some("I could not verify the change.".into()),
        };
        assert!(details.explains(&delta));
        delta.attested = None;
        assert!(!details.explains(&delta));
        let sections = details.sections(None);
        // No approved release means no deep links, even with signed evidence.
        assert!(sections.iter().all(|s| s.links.is_empty()));
        assert_eq!(sections[0].rows, ["Release summary"]);
        let evidence = sections[1].rows.join("\n");
        assert!(evidence.contains("My statement"));
        assert!(evidence.contains("✓ Bob · Attested\nExact text"));
        assert!(evidence.contains("✕ Alice · Withheld\nExact text"));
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
        let [code, privacy] = source_sections(&target, Some(&installed), Some(true));
        assert_eq!(
            code.links[0].1,
            format!("{REPO}/compare/{installed}..{target}")
        );
        assert!(privacy.title.ends_with("Text changed"));
        assert_eq!(privacy.links.len(), 2);
        assert!(privacy.links[0].1.contains(&installed));
        assert!(privacy.links[1].1.contains(&target));
        let invalid = "../../example.invalid";
        let [code, privacy] = source_sections(invalid, Some(invalid), None);
        assert!(code.links.is_empty());
        assert!(privacy.links.is_empty());
        assert_eq!(privacy.title, "Privacy guarantees");
    }
}
