//! The public calendar issuer keys live on.
//!
//! Every token issued under one issuer key looks like every other, so the key
//! is what decides who a token hides among. If the windows a key issues and is
//! accepted in were the gateway's (or its database's) to choose, an old key
//! could be made current again, a rotation could be timed around one client,
//! or an expired key's acceptance could be stretched. So the windows are not a
//! choice: they are a pure function of a public calendar that the gateway and
//! every client compute from the same constants, here.
//!
//! The calendar is a sequence of **epochs** of [`EPOCH_SECS`] each, the first
//! starting at [`ANCHOR_UNIX_SECS`]. Epoch `n`'s key:
//!
//! - issues from `ANCHOR + n·EPOCH` until `ANCHOR + (n+1)·EPOCH`
//!   (`issue_from` inclusive, `issue_until` exclusive), and
//! - is accepted until `ANCHOR + (n+2)·EPOCH` (exclusive): one further epoch.
//!
//! With the anchor at the Unix epoch, a boundary is any instant whose Unix time
//! is a multiple of 3 024 000 seconds (every fifth Thursday, 00:00 UTC), and
//! the epoch an instant falls in is `floor(unix_seconds / 3024000)`. Anyone can
//! check a key's windows with that one division.
//!
//! **The two lengths are one choice.** Accepting keys for longer alone would
//! have people convert credit less often, so fewer accounts would hold a token
//! under each key. An epoch as long as its grace lets nearly every active
//! account take a token under every key, and one longer than any monthly
//! billing period means no token lapses before the month it was paid for in
//! would have ended.
//!
//! An honest gateway has **exactly one key per epoch** and never rotates
//! within one. Nothing in this module enforces that (it holds no state);
//! the gateway's key provisioning and the client's per-epoch record do.

/// The length of one epoch: 35 days. A key issues for one epoch and is
/// accepted for one more.
pub const EPOCH_SECS: u64 = 35 * 86_400;

/// The Unix time at which epoch 0 begins: the Unix epoch itself, so that a
/// boundary is any multiple of [`EPOCH_SECS`].
pub const ANCHOR_UNIX_SECS: u64 = 0;

/// How long past a key's `accept_until` its server-side records are kept, in
/// seconds: the gateway still signs refunds under the key and keeps its
/// nullifiers until then, and the account service keeps the issuance
/// authorizations it stored under the key until then too. Both prune on this
/// one deadline.
pub const RETENTION_PAST_ACCEPT_SECS: u64 = 3600;

/// The production calendar.
pub const ISSUER_CALENDAR: IssuerCalendar = IssuerCalendar {
    anchor_unix_secs: ANCHOR_UNIX_SECS,
    epoch_secs: EPOCH_SECS,
};

/// A calendar of fixed-length epochs from an anchor. Production uses
/// [`ISSUER_CALENDAR`] and only that; the type exists so a test can stand a
/// boundary a few seconds from now without waiting out an epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IssuerCalendar {
    /// Unix seconds at which epoch 0 begins.
    pub anchor_unix_secs: u64,
    /// Length of each epoch in seconds. Must be non-zero.
    pub epoch_secs: u64,
}

/// One epoch's three instants, in Unix seconds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EpochWindows {
    /// First instant the key issues (inclusive).
    pub issue_from: u64,
    /// First instant the key no longer issues (exclusive end of issuance).
    pub issue_until: u64,
    /// First instant the key's tokens are no longer accepted.
    pub accept_until: u64,
}

impl IssuerCalendar {
    /// The epoch the instant `unix_secs` falls in, or `None` before the anchor
    /// (or for a calendar with a zero-length epoch).
    pub const fn epoch_at(&self, unix_secs: u64) -> Option<u64> {
        if self.epoch_secs == 0 || unix_secs < self.anchor_unix_secs {
            return None;
        }
        Some((unix_secs - self.anchor_unix_secs) / self.epoch_secs)
    }

    /// Epoch `epoch`'s windows, or `None` if they do not fit in a `u64`.
    pub const fn windows(&self, epoch: u64) -> Option<EpochWindows> {
        let Some(offset) = epoch.checked_mul(self.epoch_secs) else {
            return None;
        };
        let Some(issue_from) = self.anchor_unix_secs.checked_add(offset) else {
            return None;
        };
        let Some(issue_until) = issue_from.checked_add(self.epoch_secs) else {
            return None;
        };
        let Some(accept_until) = issue_until.checked_add(self.epoch_secs) else {
            return None;
        };
        Some(EpochWindows {
            issue_from,
            issue_until,
            accept_until,
        })
    }

    /// The epoch whose windows are exactly `windows`, or `None` if they are
    /// not one epoch's windows on this calendar. This is the whole check: a
    /// key is on the calendar iff this answers `Some`.
    pub const fn epoch_of(&self, windows: EpochWindows) -> Option<u64> {
        let Some(epoch) = self.epoch_at(windows.issue_from) else {
            return None;
        };
        match self.windows(epoch) {
            Some(canonical)
                if canonical.issue_from == windows.issue_from
                    && canonical.issue_until == windows.issue_until
                    && canonical.accept_until == windows.accept_until =>
            {
                Some(epoch)
            }
            _ => None,
        }
    }
}

/// The one spelling of an instant on the wire: RFC 3339 in UTC, whole
/// seconds, `YYYY-MM-DDTHH:MM:SSZ`. The gateway serves key windows in it and
/// the client accepts a key's windows only if they are byte-for-byte this
/// spelling of its epoch's instants, so nothing a parser might round away (a
/// fraction of a second, an offset, a normalized day) can carry a key off
/// the calendar.
pub fn rfc3339_utc(unix_secs: u64) -> String {
    // A day count fits an `i64` for every `u64` of seconds.
    crate::time::spell((unix_secs / 86_400) as i64, unix_secs % 86_400)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instants_are_spelled_one_way() {
        assert_eq!(rfc3339_utc(0), "1970-01-01T00:00:00Z");
        assert_eq!(rfc3339_utc(1_793_836_800), "2026-11-05T00:00:00Z");
        assert_eq!(rfc3339_utc(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(rfc3339_utc(1_709_251_199), "2024-02-29T23:59:59Z");
    }

    const EPOCH: u64 = 3_024_000;

    #[test]
    fn the_production_calendar_is_35_day_epochs_from_the_unix_epoch() {
        assert_eq!(ISSUER_CALENDAR.epoch_secs, EPOCH);
        assert_eq!(ISSUER_CALENDAR.anchor_unix_secs, 0);
        let boundary = 1_799_280_000;
        assert_eq!(rfc3339_utc(boundary), "2027-01-07T00:00:00Z");
        assert_eq!(boundary % EPOCH, 0);
        let n = ISSUER_CALENDAR.epoch_at(boundary).unwrap();
        assert_eq!(ISSUER_CALENDAR.epoch_at(boundary - 1), Some(n - 1));
        assert_eq!(ISSUER_CALENDAR.epoch_at(boundary + EPOCH - 1), Some(n));
        assert_eq!(
            ISSUER_CALENDAR.windows(n),
            Some(EpochWindows {
                issue_from: boundary,
                issue_until: boundary + EPOCH,
                accept_until: boundary + 2 * EPOCH,
            })
        );
    }

    #[test]
    fn only_an_epochs_exact_windows_are_on_the_calendar() {
        let cal = ISSUER_CALENDAR;
        let n = 744;
        let w = cal.windows(n).unwrap();
        assert_eq!(cal.epoch_of(w), Some(n));

        // Every way a window could be edited is off the calendar: an issuing
        // window moved or stretched, an acceptance window stretched or cut, a
        // rotation shifted by a second.
        let edits = [
            EpochWindows {
                issue_from: w.issue_from + 1,
                ..w
            },
            EpochWindows {
                issue_from: w.issue_from - EPOCH,
                ..w
            },
            EpochWindows {
                issue_until: w.issue_until + 1,
                ..w
            },
            EpochWindows {
                issue_until: w.issue_until - 1,
                ..w
            },
            EpochWindows {
                accept_until: w.accept_until + 1,
                ..w
            },
            EpochWindows {
                accept_until: w.accept_until + EPOCH,
                ..w
            },
            EpochWindows {
                accept_until: w.issue_until,
                ..w
            },
        ];
        for edited in edits {
            assert_eq!(cal.epoch_of(edited), None, "{edited:?} must be refused");
        }
    }

    #[test]
    fn a_calendar_answers_none_rather_than_wrapping() {
        let cal = ISSUER_CALENDAR;
        assert_eq!(cal.windows(u64::MAX), None);
        let zero = IssuerCalendar {
            anchor_unix_secs: 0,
            epoch_secs: 0,
        };
        assert_eq!(zero.epoch_at(10), None);
        let later = IssuerCalendar {
            anchor_unix_secs: 100,
            epoch_secs: 10,
        };
        assert_eq!(later.epoch_at(99), None);
        assert_eq!(later.epoch_at(100), Some(0));
        assert_eq!(
            later.epoch_of(EpochWindows {
                issue_from: 110,
                issue_until: 120,
                accept_until: 130
            }),
            Some(1)
        );
    }
}
