//! What Stripe says happened to an account's money, as `stripe` reads it and
//! `store` records it, and the states our own records move through.
//!
//! Each state is one of a fixed set of names, shared with Stripe or with the
//! schema's checks. Text becomes one of these as it is read, so a name this
//! build does not know is refused there and decides nothing.

use std::time::SystemTime;

use serde::{Serialize, Serializer};
use uuid::Uuid;

macro_rules! names {
    ($($(#[$doc:meta])* $name:ident { $($(#[$variant_doc:meta])* $variant:ident = $text:literal,)+ })+) => {
        $(
            $(#[$doc])*
            #[derive(Clone, Copy, Debug, PartialEq, Eq)]
            pub enum $name { $($(#[$variant_doc])* $variant,)+ }

            impl $name {
                pub fn as_str(self) -> &'static str {
                    match self { $(Self::$variant => $text,)+ }
                }

                /// The value `text` names, or `None` for a name not listed.
                pub fn parse(text: &str) -> Option<Self> {
                    match text { $($text => Some(Self::$variant),)+ _ => None }
                }
            }

            impl Serialize for $name {
                fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                    serializer.serialize_str(self.as_str())
                }
            }
        )+
    };
}

names! {
    /// A Stripe refund's status.
    RefundStatus {
        Pending = "pending",
        RequiresAction = "requires_action",
        Succeeded = "succeeded",
        Failed = "failed",
        Canceled = "canceled",
    }

    /// A Stripe dispute's status.
    DisputeStatus {
        NeedsResponse = "needs_response",
        UnderReview = "under_review",
        Won = "won",
        Lost = "lost",
        WarningNeedsResponse = "warning_needs_response",
        WarningUnderReview = "warning_under_review",
        WarningClosed = "warning_closed",
    }

    /// Where one of our refund operations stands.
    RefundState {
        /// Quoted, and recorded nowhere.
        Preview = "preview",
        /// Reserved; Stripe has not been asked.
        Prepared = "prepared",
        /// Stripe may have been asked, and its answer is not recorded.
        Submitting = "submitting",
        Pending = "pending",
        RequiresAction = "requires_action",
        Succeeded = "succeeded",
        Failed = "failed",
        Canceled = "canceled",
        /// Given up: its credits went back to the account.
        Released = "released",
        /// Replaced by another attempt, which took over its credits.
        Superseded = "superseded",
    }

    /// Whether an account can still buy and convert credits.
    AccountState {
        Open = "open",
        Closing = "closing",
        Closed = "closed",
    }
}

impl DisputeStatus {
    /// Whether the dispute is over.
    pub fn is_closed(self) -> bool {
        matches!(self, Self::Won | Self::Lost | Self::WarningClosed)
    }
}

impl RefundState {
    /// Whether nothing more happens to the operation by itself.
    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Succeeded | Self::Failed | Self::Canceled | Self::Released | Self::Superseded
        )
    }

    /// Whether the operation still owes its first or a repeated submission.
    pub fn is_unsubmitted(self) -> bool {
        matches!(self, Self::Prepared | Self::Submitting)
    }

    /// Whether no money can have moved for the operation, nor still move.
    pub fn is_unpaid(self) -> bool {
        matches!(self, Self::Prepared | Self::Failed | Self::Canceled)
    }
}

/// How a purchase was sold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PurchaseKind {
    OneTime,
    /// A subscription's first period.
    SubscriptionStart,
    /// A subscription's later period. A stored purchase reads back as this
    /// for a first period too: the schema has one kind for both.
    SubscriptionRenewal,
}

impl PurchaseKind {
    /// The kind stored with the purchase and its ledger entry.
    pub(crate) fn stored(self) -> &'static str {
        match self {
            Self::OneTime => "purchase",
            Self::SubscriptionStart | Self::SubscriptionRenewal => "subscription_renewal",
        }
    }

    pub(crate) fn from_stored(text: &str) -> Option<Self> {
        match text {
            "purchase" => Some(Self::OneTime),
            "subscription_renewal" => Some(Self::SubscriptionRenewal),
            _ => None,
        }
    }
}

/// A verified payment and the credits it bought.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Purchase {
    pub id: String,
    pub charge_id: Option<String>,
    pub payment_intent: Option<String>,
    pub invoice_id: Option<String>,
    pub currency: String,
    pub paid_minor: i64,
    pub credits: i64,
    pub expires_at: SystemTime,
    pub purchased_at: SystemTime,
    pub kind: PurchaseKind,
}

#[derive(Clone, Debug)]
pub struct RefundObservation {
    pub id: String,
    pub charge_id: String,
    pub amount_minor: i64,
    pub currency: String,
    pub status: RefundStatus,
    /// The refund operation of ours it names.
    pub operation_id: Option<Uuid>,
}

#[derive(Clone, Debug)]
pub struct DisputeObservation {
    pub id: String,
    pub charge_id: String,
    pub amount_minor: i64,
    pub currency: String,
    pub status: DisputeStatus,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_refund_stripe_may_still_be_working_on_is_not_terminal() {
        for state in [
            RefundState::Submitting,
            RefundState::Pending,
            RefundState::RequiresAction,
        ] {
            assert!(!state.is_terminal(), "{state:?}");
            assert!(!state.is_unpaid(), "{state:?}");
        }
    }

    /// The schema's check on a column admits exactly the names here.
    #[test]
    fn the_schema_checks_the_same_names() {
        let names = |table: &str, column: &str| -> Vec<String> {
            let schema = eidola_schema::SCHEMA;
            let table = &schema[schema.find(table).unwrap()..];
            let check = format!("CHECK ({column} IN (");
            let list = &table[table.find(&check).unwrap() + check.len()..];
            list[..list.find(')').unwrap()]
                .split(',')
                .map(|name| name.trim().trim_matches('\'').to_owned())
                .collect()
        };
        for name in names("CREATE TABLE billing_refund_observation", "status") {
            assert!(RefundStatus::parse(&name).is_some(), "{name}");
        }
        for name in names("CREATE TABLE billing_dispute ", "status") {
            assert!(DisputeStatus::parse(&name).is_some(), "{name}");
        }
        for name in names("CREATE TABLE billing_refund_operation", "state") {
            assert!(RefundState::parse(&name).is_some(), "{name}");
        }
        for name in names("ADD COLUMN billing_state", "billing_state") {
            assert!(AccountState::parse(&name).is_some(), "{name}");
        }
        for name in names("CREATE TABLE billing_purchase", "kind") {
            assert_eq!(PurchaseKind::from_stored(&name).unwrap().stored(), name);
        }
    }
}
