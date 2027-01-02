//! How large an automatic conversion is, and what this process remembers of
//! its accounts to decide when one is due.
//!
//! Every automatic conversion has a **standard size**: one of four public
//! amounts, chosen by [`standard_size`] from facts the account service
//! already holds and nothing else. No request, model, price or wallet balance
//! enters it, so the amount tells the account service nothing it did not
//! already know (`docs/anonymous-credits.md` → Fixed denominations and
//! buffering ahead).
//!
//! The account service is not attested, so what it says here is a claim. The
//! size is one of the four whatever it claims.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::{BalancesResult, DEFAULT_ALLOCATION_CREDITS};

/// The standard sizes, smallest first: $1, $2, $4 and $8.
pub const ALLOCATION_RUNGS: [i64; 4] = [
    DEFAULT_ALLOCATION_CREDITS,
    2 * DEFAULT_ALLOCATION_CREDITS,
    4 * DEFAULT_ALLOCATION_CREDITS,
    MAX_ALLOCATION_CREDITS,
];

/// The largest standard size, whatever the account service reports.
pub const MAX_ALLOCATION_CREDITS: i64 = 8 * DEFAULT_ALLOCATION_CREDITS;

/// How long a size learned from a balance read is used to decide whether the
/// wallet is running low. An issuance always reads the balance afresh.
pub(crate) const KNOWN_SIZE_AGE: std::time::Duration = std::time::Duration::from_secs(24 * 60 * 60);

/// What a balance read says of an account beside its balance.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct AccountFacts {
    /// Credits the current subscription grants per 30 days; 0 without one.
    pub subscription_grant_30d: i64,
    /// Credits converted in the last 30 days, on every device.
    pub converted_30d: i64,
    /// Whether the account has ever converted credits.
    pub ever_converted: bool,
}

/// One balance read: what the owner is shown, and what sizes a conversion.
#[derive(Clone, Debug)]
pub(crate) struct AccountRead {
    pub balances: BalancesResult,
    pub facts: AccountFacts,
}

impl AccountRead {
    /// The standard size for this account now.
    pub fn size(&self) -> i64 {
        standard_size(&self.facts, self.balances.available)
    }

    /// Whether the account service says this account has credit to convert
    /// and has never converted any, with no terms in the way.
    pub fn first_funding_due(&self) -> bool {
        !self.facts.ever_converted
            && self.balances.available >= DEFAULT_ALLOCATION_CREDITS
            && self.balances.terms_outstanding.is_empty()
    }
}

/// The standard size of an automatic conversion for an account with `facts`
/// and `available` credits: the largest rung that is at most a quarter of the
/// account's monthly funds (the larger of its subscription's grant and what
/// it converted in the last 30 days) and at most half its available balance,
/// and never below the smallest.
pub(crate) fn standard_size(facts: &AccountFacts, available: i64) -> i64 {
    let funds = facts.subscription_grant_30d.max(facts.converted_30d);
    let most = (funds / 4).min(available / 2);
    ALLOCATION_RUNGS
        .into_iter()
        .rev()
        .find(|&rung| rung <= most)
        .unwrap_or(DEFAULT_ALLOCATION_CREDITS)
}

/// What the last balance read of each backend's account said, **in memory
/// only**: a restarted process learns it again.
#[derive(Default)]
pub(crate) struct KnownAccounts(Mutex<HashMap<String, KnownAccount>>);

struct KnownAccount {
    account_id: String,
    size: i64,
    ever_converted: bool,
    first_funding_due: bool,
    /// Ms since the epoch.
    read_at: i64,
}

impl KnownAccounts {
    fn map(&self) -> MutexGuard<'_, HashMap<String, KnownAccount>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Keep what a read of `account_id` at `backend` said.
    pub fn read(&self, backend: &str, account_id: &str, read: &AccountRead, now: i64) {
        let mut map = self.map();
        // Once true it stays true, whatever a later read says.
        let converted_before = map
            .get(backend)
            .is_some_and(|k| k.account_id == account_id && k.ever_converted);
        map.insert(
            backend.to_owned(),
            KnownAccount {
                account_id: account_id.to_owned(),
                size: read.size(),
                ever_converted: converted_before || read.facts.ever_converted,
                first_funding_due: read.first_funding_due(),
                read_at: now,
            },
        );
    }

    /// `account_id`'s standard size at `backend`, if it was read within
    /// `age_ms` of `now`. One read after `now`, as a clock set back leaves
    /// it, is not used.
    pub fn size(&self, backend: &str, account_id: &str, now: i64, age_ms: i64) -> Option<i64> {
        self.recent(backend, account_id, now, age_ms, |k| k.size)
    }

    /// Whether a read of `account_id` within `age_ms` of `now` showed no first
    /// credit to convert.
    pub fn no_first_funding(&self, backend: &str, account_id: &str, now: i64, age_ms: i64) -> bool {
        self.recent(backend, account_id, now, age_ms, |k| !k.first_funding_due)
            .unwrap_or(false)
    }

    fn recent<T>(
        &self,
        backend: &str,
        account_id: &str,
        now: i64,
        age_ms: i64,
        of: impl FnOnce(&KnownAccount) -> T,
    ) -> Option<T> {
        self.map()
            .get(backend)
            .filter(|k| k.account_id == account_id)
            .filter(|k| (0..age_ms).contains(&now.saturating_sub(k.read_at)))
            .map(of)
    }

    /// Whether a read said `account_id` has converted before, however long
    /// ago it was read: that never becomes untrue.
    pub fn has_converted(&self, backend: &str, account_id: &str) -> bool {
        self.map()
            .get(backend)
            .is_some_and(|k| k.account_id == account_id && k.ever_converted)
    }
}

/// The accounts whose first credit began converting as a pair in this process
/// and may still lack the second credential, by backend and account, **in
/// memory only**: a restart forgets them, and a later request converts for
/// itself. Only a pair begun here is finished for a wallet that has never
/// spent; a lone credential the owner converted is never added to.
#[derive(Default)]
pub(crate) struct FirstPairs(Mutex<HashSet<(String, String)>>);

impl FirstPairs {
    fn set(&self) -> MutexGuard<'_, HashSet<(String, String)>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Two issuances are about to be made for `account_id`'s first credit.
    pub fn begin(&self, backend: &str, account_id: &str) {
        self.set()
            .insert((backend.to_owned(), account_id.to_owned()));
    }

    /// Both were made, or the second no longer can be.
    pub fn end(&self, backend: &str, account_id: &str) {
        self.set()
            .remove(&(backend.to_owned(), account_id.to_owned()));
    }

    pub fn begun(&self, backend: &str, account_id: &str) -> bool {
        self.set()
            .contains(&(backend.to_owned(), account_id.to_owned()))
    }
}

/// Wakes each backend's provisioner loop when a balance read shows an
/// account's first credit. One wake is kept for a loop that is not waiting;
/// nothing else is remembered, so a pass that fails is not repeated until
/// another read wakes it or its ordinary look comes.
#[derive(Default)]
pub(crate) struct FundingWakes(Mutex<HashMap<String, Arc<tokio::sync::Notify>>>);

impl FundingWakes {
    /// `backend`'s wake.
    pub fn of(&self, backend: &str) -> Arc<tokio::sync::Notify> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .entry(backend.to_owned())
            .or_default()
            .clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const D: i64 = DEFAULT_ALLOCATION_CREDITS;

    fn size(grant: i64, converted: i64, available: i64) -> i64 {
        standard_size(
            &AccountFacts {
                subscription_grant_30d: grant,
                converted_30d: converted,
                ever_converted: true,
            },
            available,
        )
    }

    /// Each rung starts exactly where a quarter of the funds and half the
    /// balance both reach it, and a credit less gives the rung below.
    #[test]
    fn each_rung_starts_at_a_quarter_of_the_funds_and_half_the_balance() {
        for (rung, below) in [(2 * D, D), (4 * D, 2 * D), (8 * D, 4 * D)] {
            let (funds, available) = (4 * rung, 2 * rung);
            assert_eq!(size(funds, 0, available), rung, "by the grant");
            assert_eq!(size(0, funds, available), rung, "by what was converted");
            assert_eq!(size(funds - 1, 0, available), below);
            assert_eq!(size(0, funds - 1, available), below);
            assert_eq!(size(funds, funds, available - 1), below);
        }
    }

    /// The larger fact decides; they are never added.
    #[test]
    fn the_funds_are_the_larger_fact_not_their_sum() {
        assert_eq!(size(16 * D, 8 * D, 100 * D), 4 * D);
        assert_eq!(size(8 * D, 16 * D, 100 * D), 4 * D);
        assert_eq!(size(8 * D, 8 * D, 100 * D), 2 * D);
    }

    /// A one-time buyer starts at the smallest size, however much was bought.
    #[test]
    fn a_large_balance_alone_does_not_raise_the_size() {
        assert_eq!(size(0, 0, 50 * D), D);
        assert_eq!(size(0, 0, i64::MAX), D);
    }

    /// Whatever the account service claims, the size is a rung: no value
    /// overflows, and none reaches past the largest.
    #[test]
    fn absurd_claims_still_give_a_rung() {
        assert_eq!(size(i64::MAX, i64::MAX, i64::MAX), MAX_ALLOCATION_CREDITS);
        assert_eq!(size(i64::MIN, i64::MIN, i64::MIN), D);
        assert_eq!(size(i64::MAX, i64::MIN, i64::MAX), MAX_ALLOCATION_CREDITS);
        assert_eq!(size(i64::MAX, 0, i64::MIN), D);
        assert_eq!(size(-1, 0, 100 * D), D);
        let edges = [i64::MIN, -1, 0, 1, D, 7 * D, 32 * D, i64::MAX];
        for grant in edges {
            for converted in edges {
                for available in edges {
                    let size = size(grant, converted, available);
                    assert!(ALLOCATION_RUNGS.contains(&size), "{size}");
                    assert!(size == D || size <= available / 2);
                }
            }
        }
    }

    /// A known size is its own account's, and only for so long.
    #[test]
    fn a_known_size_is_one_accounts_and_lapses() {
        let known = KnownAccounts::default();
        let read = AccountRead {
            balances: BalancesResult {
                available: 100 * D,
                pools: Vec::new(),
                terms_outstanding: Vec::new(),
                terms_upcoming: Vec::new(),
            },
            facts: AccountFacts {
                subscription_grant_30d: 16 * D,
                converted_30d: 0,
                ever_converted: true,
            },
        };
        known.read("a", "one", &read, 1_000);
        assert_eq!(known.size("a", "one", 1_000, 50), Some(4 * D));
        assert_eq!(known.size("a", "one", 1_049, 50), Some(4 * D));
        assert_eq!(known.size("a", "one", 1_050, 50), None);
        assert_eq!(known.size("a", "one", 999, 50), None, "a clock set back");
        assert_eq!(known.size("a", "two", 1_000, 50), None);
        assert_eq!(known.size("b", "one", 1_000, 50), None);
        assert!(known.has_converted("a", "one"));
        assert!(!known.has_converted("a", "two"));
        assert!(known.no_first_funding("a", "one", 1_049, 50));
        assert!(!known.no_first_funding("a", "one", 1_050, 50));

        // A later read that says otherwise does not undo a conversion.
        let mut denied = read.clone();
        denied.facts.ever_converted = false;
        known.read("a", "one", &denied, 2_000);
        assert!(known.has_converted("a", "one"));
        assert!(!known.no_first_funding("a", "one", 2_000, 50));
        known.read("a", "two", &denied, 2_000);
        assert!(!known.has_converted("a", "two"), "another account's");
    }
}
