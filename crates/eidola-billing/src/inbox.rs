//! What a row of the billing inbox (`billing_event`) asks for.
//!
//! A row's `kind` is a Stripe thin event type, spelled exactly as Stripe sends
//! it, or one of the inbox's own job kinds. Stripe's `v1.` namespace never
//! meets the inbox's `billing.` one.

use uuid::Uuid;

use crate::BillingError;

/// The kind of Stripe object a thin event is about, which the worker reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectKind {
    CheckoutSession,
    Invoice,
    Charge,
    Refund,
    Dispute,
}

/// The Stripe thin event types accepted, and what each is about. All trigger
/// the same authoritative reconciliation.
pub const STRIPE_EVENTS: &[(&str, ObjectKind)] = &[
    ("v1.checkout.session.completed", ObjectKind::CheckoutSession),
    (
        "v1.checkout.session.async_payment_succeeded",
        ObjectKind::CheckoutSession,
    ),
    (
        "v1.checkout.session.async_payment_failed",
        ObjectKind::CheckoutSession,
    ),
    ("v1.invoice.paid", ObjectKind::Invoice),
    ("v1.invoice.payment_succeeded", ObjectKind::Invoice),
    ("v1.charge.refunded", ObjectKind::Charge),
    ("v1.charge.succeeded", ObjectKind::Charge),
    ("v1.refund.created", ObjectKind::Refund),
    ("v1.refund.updated", ObjectKind::Refund),
    ("v1.refund.failed", ObjectKind::Refund),
    ("v1.charge.dispute.created", ObjectKind::Dispute),
    ("v1.charge.dispute.updated", ObjectKind::Dispute),
    ("v1.charge.dispute.closed", ObjectKind::Dispute),
    ("v1.charge.dispute.funds_withdrawn", ObjectKind::Dispute),
    ("v1.charge.dispute.funds_reinstated", ObjectKind::Dispute),
];

/// What a Stripe event type is about, or `None` for one not accepted.
pub fn stripe_event(kind: &str) -> Option<ObjectKind> {
    STRIPE_EVENTS
        .iter()
        .find(|(known, _)| *known == kind)
        .map(|(_, object)| *object)
}

const REFUND: &str = "billing.refund.resume";
const CLOSE: &str = "billing.close.resume";
const RECONCILE: &str = "billing.account.reconcile";

/// Every kind of work this executor runs.
pub fn kinds() -> impl Iterator<Item = &'static str> {
    STRIPE_EVENTS
        .iter()
        .map(|(kind, _)| *kind)
        .chain([REFUND, CLOSE, RECONCILE])
}

/// Whether a row of this kind keeps its work's report, which the account
/// holder reads. The schema allows one on no other kind.
pub(crate) fn keeps_report(kind: &str) -> bool {
    kind == RECONCILE
}

/// One unit of billing work.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Job {
    /// Drive a refund operation to its outcome.
    Refund(Uuid),
    /// Finish closing an account.
    Close(Uuid),
    /// Repair an account from Stripe's current state.
    Reconcile(Uuid),
    /// Repair the account a Stripe object belongs to.
    Stripe { object: ObjectKind, id: String },
}

impl Job {
    /// The work a row names, or `None` when its kind is not one this executor
    /// runs: a newer producer's row, which stays pending for one that does.
    pub fn parse(kind: &str, object_id: &str) -> Result<Option<Self>, BillingError> {
        let local: fn(Uuid) -> Self = match kind {
            REFUND => Self::Refund,
            CLOSE => Self::Close,
            RECONCILE => Self::Reconcile,
            _ => {
                return Ok(stripe_event(kind).map(|object| Self::Stripe {
                    object,
                    id: object_id.to_owned(),
                }));
            }
        };
        Uuid::parse_str(object_id)
            .map(|id| Some(local(id)))
            .map_err(|_| BillingError::RequiresReview("invalid internal billing job".into()))
    }
}

/// A local job's row: one per subject, so a repeated request finds the first.
pub(crate) struct Row {
    pub id: String,
    pub kind: &'static str,
    pub object_id: String,
}

impl Row {
    pub fn refund(operation: Uuid) -> Self {
        Self::new("local:refund", REFUND, operation)
    }

    pub fn close(account: Uuid) -> Self {
        Self::new("local:close", CLOSE, account)
    }

    pub fn reconcile(account: Uuid) -> Self {
        Self::new("billing.reconcile", RECONCILE, account)
    }

    fn new(prefix: &str, kind: &'static str, subject: Uuid) -> Self {
        Self {
            id: format!("{prefix}:{subject}"),
            kind,
            object_id: subject.to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    /// A row this crate writes reads back as the job it was written for.
    #[test]
    fn a_local_row_parses_to_its_job() {
        let id = Uuid::new_v4();
        for (row, job) in [
            (Row::refund(id), Job::Refund(id)),
            (Row::close(id), Job::Close(id)),
            (Row::reconcile(id), Job::Reconcile(id)),
        ] {
            assert_eq!(Job::parse(row.kind, &row.object_id).unwrap(), Some(job));
            assert!(kinds().any(|kind| kind == row.kind));
            assert!(matches!(
                Job::parse(row.kind, "not-a-uuid"),
                Err(BillingError::RequiresReview(_))
            ));
        }
    }

    #[test]
    fn only_listed_kinds_are_work() {
        assert_eq!(
            Job::parse("v1.refund.failed", "re_1").unwrap(),
            Some(Job::Stripe {
                object: ObjectKind::Refund,
                id: "re_1".into()
            })
        );
        // Snapshot spellings are not accepted kinds.
        for kind in ["v1.customer.updated", "refund.failed", "billing.unknown"] {
            assert_eq!(Job::parse(kind, "x_1").unwrap(), None, "{kind}");
        }
        assert!(
            STRIPE_EVENTS
                .iter()
                .all(|(kind, _)| kind.starts_with("v1."))
        );
    }

    /// The event types the local stack forwards, and those the operator is
    /// told to subscribe to, are the ones accepted here.
    #[test]
    fn every_list_of_event_types_agrees() {
        let types = |text: &str| -> BTreeSet<String> {
            text.split(|c: char| !(c.is_ascii_lowercase() || c == '.' || c == '_' || c == '1'))
                .filter(|word| word.starts_with("v1.") && word.len() > 3)
                .map(str::to_owned)
                .collect()
        };
        let accepted: BTreeSet<String> = STRIPE_EVENTS
            .iter()
            .map(|(kind, _)| kind.to_string())
            .collect();
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        for file in ["compose.yaml", "crates/eidola-billing-worker/README.md"] {
            let text = std::fs::read_to_string(root.join(file)).unwrap();
            assert_eq!(types(&text), accepted, "{file}");
        }
    }
}
