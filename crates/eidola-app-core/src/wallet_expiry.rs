//! When the wallet's value must be spent by, and what already lapsed unspent.
//!
//! Every credential, every in-flight spend's change and every conversion still
//! waiting for its answer lives under one issuer key, and a key's
//! `spend_until` is the last instant this client begins a spend under it.
//! Change is always refunded under the spent token's own key, so a successor
//! never outlives the key its predecessor was issued under: it inherits that
//! key's deadline, however recently it arrived.
//!
//! This is a read of local rows and nothing else. It asks no server anything,
//! and nothing in it decides when or how a conversion or a spend happens.

use serde::{Deserialize, Serialize};

/// How far ahead of a key's deadline [`WalletExpiry::notice`] starts speaking.
pub const EXPIRY_NOTICE_WINDOW_MS: i64 = 3 * 86_400_000;

/// The least value worth a notice: five hundredths of one standard
/// allocation. Below it, what lapses is the dust a drained token leaves.
pub const EXPIRY_NOTICE_MIN_CREDITS: i64 = crate::DEFAULT_ALLOCATION_CREDITS / 20;

/// One issuer key's share of a wallet, in credits.
///
/// **Serialized by the local control protocol** ([`crate::ipc`]).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeyValue {
    pub issuer_key_id: String,
    /// The last instant (ms since the Unix epoch) a spend may begin under the
    /// key: its `accept_until` less [`crate::CREDENTIAL_SPEND_MARGIN`].
    pub spend_until: i64,
    /// Balances of credentials with no spend begun.
    pub unspent: i64,
    /// Change owed by spends still in flight, at least: each one's balance
    /// less the charge it holds. Settlement returns at least this under the
    /// same key; a spend never recovered returns nothing.
    pub settling: i64,
    /// Conversions sent with no answer recorded: credited under this key if
    /// the account service debited them, nothing if it did not.
    pub converting: i64,
}

impl KeyValue {
    /// What the key holds for certain, or at least: unspent balances and the
    /// change owed by spends in flight. Unanswered conversions are not in it.
    pub fn held(&self) -> i64 {
        self.unspent.saturating_add(self.settling)
    }

    /// Whether the key can no longer begin a spend at `now`.
    pub fn lapsed(&self, now: i64) -> bool {
        self.spend_until <= now
    }
}

/// A wallet's value by issuer key, soonest deadline first. Keys holding
/// nothing are left out.
///
/// It does not depend on the time it was read: which keys are still ahead
/// and which have lapsed is asked of it with a `now`, so a surface kept open
/// across a deadline reclassifies without reading again.
///
/// **Serialized by the local control protocol** ([`crate::ipc`]).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WalletExpiry {
    pub keys: Vec<KeyValue>,
}

/// Value about to lapse that is worth telling the owner about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpiryNotice {
    /// What lapses within [`EXPIRY_NOTICE_WINDOW_MS`], counting what
    /// [`KeyValue::held`] counts.
    pub credits: i64,
    /// The soonest of those keys' deadlines.
    pub first_deadline: i64,
}

/// Totals over keys whose deadline has passed: what was lost.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Lapsed {
    /// Unspent balances and in-flight change left under lapsed keys.
    pub credits: i64,
    /// Conversions still unanswered when their key lapsed: lost if they were
    /// debited, never charged if they were not.
    pub converting: i64,
    /// The most recent lapsed deadline, if any key has lapsed.
    pub last_deadline: Option<i64>,
}

impl WalletExpiry {
    /// Keys still accepting new spends at `now`, soonest deadline first.
    pub fn upcoming(&self, now: i64) -> impl Iterator<Item = &KeyValue> {
        self.keys.iter().filter(move |k| !k.lapsed(now))
    }

    /// Keys whose deadline had passed by `now`, most recent first.
    pub fn lapsed(&self, now: i64) -> impl Iterator<Item = &KeyValue> {
        self.keys.iter().rev().filter(move |k| k.lapsed(now))
    }

    /// What lapsed unspent, over every lapsed key.
    pub fn lapsed_total(&self, now: i64) -> Lapsed {
        self.lapsed(now).fold(Lapsed::default(), |acc, k| Lapsed {
            credits: acc.credits.saturating_add(k.held()),
            converting: acc.converting.saturating_add(k.converting),
            last_deadline: acc.last_deadline.or(Some(k.spend_until)),
        })
    }

    /// The notice to show at `now`: value held under keys whose deadline falls
    /// within [`EXPIRY_NOTICE_WINDOW_MS`], when it comes to at least
    /// [`EXPIRY_NOTICE_MIN_CREDITS`].
    pub fn notice(&self, now: i64) -> Option<ExpiryNotice> {
        let horizon = now.saturating_add(EXPIRY_NOTICE_WINDOW_MS);
        let soon: Vec<&KeyValue> = self
            .upcoming(now)
            .filter(|k| k.spend_until <= horizon)
            .collect();
        let credits = soon
            .iter()
            .fold(0i64, |sum, k| sum.saturating_add(k.held()));
        (credits >= EXPIRY_NOTICE_MIN_CREDITS).then(|| ExpiryNotice {
            credits,
            first_deadline: soon.iter().map(|k| k.spend_until).min().unwrap_or(horizon),
        })
    }

    /// The next instant after `now` at which [`Self::upcoming`],
    /// [`Self::lapsed`] or [`Self::notice`] can answer differently, or
    /// [`time_left`] reads differently for a key still ahead: a deadline, a
    /// deadline's notice window opening, or a whole day, hour or minute
    /// before a deadline.
    pub fn next_change(&self, now: i64) -> Option<i64> {
        self.keys
            .iter()
            .flat_map(|k| {
                [
                    Some(k.spend_until.saturating_sub(EXPIRY_NOTICE_WINDOW_MS)),
                    Some(k.spend_until),
                    time_left_changes(k.spend_until, now),
                ]
            })
            .flatten()
            .filter(|&t| t > now)
            .min()
    }
}

const MINUTE_MS: i64 = 60_000;
const HOUR_MS: i64 = 60 * MINUTE_MS;
const DAY_MS: i64 = 24 * HOUR_MS;

/// How long until a deadline, as a reader is told it: whole days while a day
/// or more is left, else whole hours, else whole minutes (at least one).
/// Every change of it is an instant [`WalletExpiry::next_change`] reports, so
/// a surface wording it, or any coarser count of whole days, stays current.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimeLeft {
    Days(i64),
    Hours(i64),
    Minutes(i64),
}

/// [`TimeLeft`] until `deadline` at `now`; a passed deadline reads as one
/// minute, as the last minute before it does.
pub fn time_left(deadline: i64, now: i64) -> TimeLeft {
    let left = deadline.saturating_sub(now).max(0);
    if left >= DAY_MS {
        TimeLeft::Days(left / DAY_MS)
    } else if left >= HOUR_MS {
        TimeLeft::Hours(left / HOUR_MS)
    } else {
        TimeLeft::Minutes((left / MINUTE_MS).max(1))
    }
}

/// The first instant after `now` at which [`time_left`] until `deadline`
/// reads differently, if one comes before the deadline itself.
fn time_left_changes(deadline: i64, now: i64) -> Option<i64> {
    let left = deadline.saturating_sub(now);
    let unit = if left >= DAY_MS {
        DAY_MS
    } else if left >= HOUR_MS {
        HOUR_MS
    } else {
        MINUTE_MS
    };
    // The count of whole units drops as soon as less than that many remain.
    let whole = left / unit;
    (whole > 0).then(|| deadline - whole * unit + 1)
}

/// A deadline as a reader is shown it, in UTC to the minute:
/// `YYYY-MM-DD HH:MM UTC`. Key deadlines fall on whole minutes, so nothing is
/// rounded away.
pub fn deadline_utc(ms: i64) -> String {
    let wire = eidola_common::issuer_calendar::rfc3339_utc((ms.max(0) / 1000) as u64);
    format!("{} {} UTC", &wire[..10], &wire[11..16])
}

#[cfg(test)]
mod tests {
    use super::*;

    const DAY: i64 = 86_400_000;
    const NOW: i64 = 1_900_000_000_000;

    fn key(id: &str, spend_until: i64, unspent: i64, settling: i64, converting: i64) -> KeyValue {
        KeyValue {
            issuer_key_id: id.into(),
            spend_until,
            unspent,
            settling,
            converting,
        }
    }

    #[test]
    fn a_key_lapses_at_its_spend_deadline_to_the_millisecond() {
        let wallet = WalletExpiry {
            keys: vec![key("k", NOW, 500_000, 0, 0)],
        };
        assert_eq!(wallet.upcoming(NOW - 1).count(), 1);
        assert_eq!(wallet.lapsed(NOW - 1).count(), 0);
        assert_eq!(wallet.upcoming(NOW).count(), 0);
        assert_eq!(wallet.lapsed_total(NOW).credits, 500_000);
        assert_eq!(wallet.lapsed_total(NOW).last_deadline, Some(NOW));
    }

    /// A calendar key's value stops counting as spendable at the minute its
    /// spends stop beginning — ten minutes before the server's
    /// `accept_until` — and change still in flight then is counted as lost,
    /// since a successor recovered after it could not be spent either.
    #[test]
    fn a_calendar_key_lapses_at_its_spend_margin_before_accept_until() {
        use eidola_common::issuer_calendar::ISSUER_CALENDAR;
        let epoch = ISSUER_CALENDAR.epoch_at(1_900_000_000).unwrap();
        let windows = ISSUER_CALENDAR.windows(epoch).unwrap();
        let accept_until_ms = windows.accept_until as i64 * 1000;
        let deadlines = crate::issuer_key_deadlines(accept_until_ms);
        let margin_ms = crate::CREDENTIAL_SPEND_MARGIN.as_millis() as i64;
        assert_eq!(deadlines.spend_until, accept_until_ms - margin_ms);
        let wallet = WalletExpiry {
            keys: vec![key("k", deadlines.spend_until, 400_000, 300_000, 0)],
        };

        let before = deadlines.spend_until - 1;
        assert_eq!(
            wallet.upcoming(before).map(KeyValue::held).sum::<i64>(),
            700_000
        );
        assert_eq!(wallet.lapsed_total(before), Lapsed::default());
        for at in [deadlines.spend_until, accept_until_ms - 1, accept_until_ms] {
            assert_eq!(wallet.upcoming(at).count(), 0, "at {at}");
            assert_eq!(wallet.lapsed_total(at).credits, 700_000, "at {at}");
        }
    }

    #[test]
    fn the_notice_opens_three_days_ahead_and_counts_only_what_is_held() {
        let wallet = WalletExpiry {
            keys: vec![
                key("soon", NOW + 3 * DAY, 30_000, 20_000, 900_000),
                key("later", NOW + 3 * DAY + 1, 1_000_000, 0, 0),
            ],
        };
        // Conversions awaiting an answer are not counted: 30,000 + 20,000.
        assert_eq!(
            wallet.notice(NOW),
            Some(ExpiryNotice {
                credits: 50_000,
                first_deadline: NOW + 3 * DAY,
            })
        );
        // A millisecond earlier, the window does not reach the deadline yet.
        assert_eq!(wallet.notice(NOW - 1), None);
        // Once the key has lapsed, it is history, not a notice; the next key's
        // window has opened by then.
        assert_eq!(
            wallet.notice(NOW + 3 * DAY),
            Some(ExpiryNotice {
                credits: 1_000_000,
                first_deadline: NOW + 3 * DAY + 1,
            })
        );
        assert_eq!(wallet.notice(NOW + 3 * DAY + 1), None);
    }

    #[test]
    fn the_notice_needs_a_meaningful_amount() {
        let below = WalletExpiry {
            keys: vec![key("k", NOW + DAY, EXPIRY_NOTICE_MIN_CREDITS - 1, 0, 0)],
        };
        assert_eq!(below.notice(NOW), None);
        let at = WalletExpiry {
            keys: vec![
                key("a", NOW + DAY, EXPIRY_NOTICE_MIN_CREDITS - 1, 0, 0),
                key("b", NOW + 2 * DAY, 1, 0, 0),
            ],
        };
        assert_eq!(
            at.notice(NOW),
            Some(ExpiryNotice {
                credits: EXPIRY_NOTICE_MIN_CREDITS,
                first_deadline: NOW + DAY,
            })
        );
    }

    #[test]
    fn lapsed_keys_total_newest_first() {
        let wallet = WalletExpiry {
            keys: vec![
                key("old", NOW - 7 * DAY, 10, 5, 0),
                key("recent", NOW - DAY, 100, 0, 1_000_000),
                key("live", NOW + DAY, 7, 0, 0),
            ],
        };
        let ids: Vec<&str> = wallet
            .lapsed(NOW)
            .map(|k| k.issuer_key_id.as_str())
            .collect();
        assert_eq!(ids, ["recent", "old"]);
        assert_eq!(
            wallet.lapsed_total(NOW),
            Lapsed {
                credits: 115,
                converting: 1_000_000,
                last_deadline: Some(NOW - DAY),
            }
        );
    }

    #[test]
    fn a_deadline_reads_as_its_utc_minute() {
        assert_eq!(deadline_utc(NOW), "2030-03-17 17:46 UTC");
        assert_eq!(deadline_utc(-5), "1970-01-01 00:00 UTC");
    }

    #[test]
    fn the_next_change_is_a_window_opening_or_a_deadline() {
        let wallet = WalletExpiry {
            keys: vec![
                key("a", NOW + 5 * DAY, 1, 0, 0),
                key("b", NOW + DAY, 1, 0, 0),
            ],
        };
        const MINUTE: i64 = DAY / 1440;
        // In "b"'s last minute nothing reads differently before its deadline.
        assert_eq!(wallet.next_change(NOW + DAY - MINUTE + 1), Some(NOW + DAY));
        // "a"'s notice window opens a millisecond before its count of days
        // drops.
        assert_eq!(wallet.next_change(NOW + 2 * DAY - 1), Some(NOW + 2 * DAY));
        assert_eq!(wallet.next_change(NOW + 5 * DAY), None);
    }

    /// Time left reads in whole days, then hours, then minutes, and the next
    /// change is never later than the instant it reads differently, so a
    /// surface left open never shows a stale count.
    #[test]
    fn the_next_change_comes_when_the_time_left_reads_differently() {
        const HOUR: i64 = DAY / 24;
        const MINUTE: i64 = HOUR / 60;
        let deadline = NOW + 3 * DAY;
        assert_eq!(time_left(deadline, NOW), TimeLeft::Days(3));
        assert_eq!(time_left(deadline, NOW + 1), TimeLeft::Days(2));
        assert_eq!(time_left(deadline, deadline - DAY), TimeLeft::Days(1));
        assert_eq!(time_left(deadline, deadline - DAY + 1), TimeLeft::Hours(23));
        assert_eq!(
            time_left(deadline, deadline - HOUR + 1),
            TimeLeft::Minutes(59)
        );
        assert_eq!(time_left(deadline, deadline - 1), TimeLeft::Minutes(1));
        assert_eq!(time_left(deadline, deadline + DAY), TimeLeft::Minutes(1));

        // Inside the notice window, with nothing else to wait for: every
        // instant the count changes is reported, the minute-by-minute last
        // hour included.
        let wallet = WalletExpiry {
            keys: vec![key("k", deadline, 1, 0, 0)],
        };
        assert_eq!(wallet.next_change(NOW), Some(NOW + 1));
        assert_eq!(wallet.next_change(NOW + 1), Some(deadline - 2 * DAY + 1));
        assert_eq!(
            wallet.next_change(deadline - 2 * HOUR),
            Some(deadline - 2 * HOUR + 1)
        );
        assert_eq!(
            wallet.next_change(deadline - 90 * MINUTE),
            Some(deadline - HOUR + 1)
        );
        assert_eq!(
            wallet.next_change(deadline - 5 * MINUTE),
            Some(deadline - 5 * MINUTE + 1)
        );
        assert_eq!(wallet.next_change(deadline - MINUTE + 1), Some(deadline));

        // From any instant, nothing reads differently before the reported one.
        let mut t = NOW - 2 * DAY;
        while let Some(next) = wallet.next_change(t) {
            let shown = (
                time_left(deadline, t),
                wallet.notice(t),
                wallet.upcoming(t).count(),
            );
            for probe in [t + 1, (t + next) / 2, next - 1] {
                if probe > t && probe < next {
                    assert_eq!(
                        (
                            time_left(deadline, probe),
                            wallet.notice(probe),
                            wallet.upcoming(probe).count()
                        ),
                        shown,
                        "changed at {probe} before the reported {next}"
                    );
                }
            }
            assert!(next > t);
            t = next;
        }
        assert!(t >= deadline);
    }
}
