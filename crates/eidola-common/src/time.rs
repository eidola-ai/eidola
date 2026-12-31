//! Instants as text: RFC 3339 in UTC, whole seconds, `YYYY-MM-DDTHH:MM:SSZ`.

use std::time::{SystemTime, UNIX_EPOCH};

/// The instant `unix_secs` after 1970-01-01T00:00:00Z, or before it when
/// negative.
pub fn rfc3339(unix_secs: i64) -> String {
    spell(
        unix_secs.div_euclid(86_400),
        unix_secs.rem_euclid(86_400) as u64,
    )
}

/// `time`, rounded down to a whole second; `None` past what an `i64` of
/// seconds counts.
pub fn rfc3339_system_time(time: SystemTime) -> Option<String> {
    let unix_secs = match time.duration_since(UNIX_EPOCH) {
        Ok(since) => i64::try_from(since.as_secs()).ok()?,
        Err(e) => {
            let before = e.duration();
            let part = i64::from(before.subsec_nanos() > 0);
            i64::try_from(before.as_secs())
                .ok()?
                .checked_add(part)?
                .checked_neg()?
        }
    };
    Some(rfc3339(unix_secs))
}

/// The second `time_of_day` of the day `days` after 1970-01-01.
pub(crate) fn spell(days: i64, time_of_day: u64) -> String {
    let (hour, min, sec) = (
        time_of_day / 3600,
        (time_of_day % 3600) / 60,
        time_of_day % 60,
    );
    // Civil-from-days (Howard Hinnant).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}Z")
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    #[test]
    fn instants_on_both_sides_of_the_epoch() {
        assert_eq!(rfc3339(0), "1970-01-01T00:00:00Z");
        assert_eq!(rfc3339(-1), "1969-12-31T23:59:59Z");
        assert_eq!(rfc3339(86_400), "1970-01-02T00:00:00Z");
        assert_eq!(rfc3339(1_709_251_199), "2024-02-29T23:59:59Z");
    }

    #[test]
    fn a_system_time_rounds_down() {
        for (before, expected) in [
            (Duration::ZERO, "1970-01-01T00:00:00Z"),
            (Duration::from_millis(1), "1969-12-31T23:59:59Z"),
            (Duration::from_secs(1), "1969-12-31T23:59:59Z"),
            (Duration::from_millis(1001), "1969-12-31T23:59:58Z"),
        ] {
            assert_eq!(
                rfc3339_system_time(UNIX_EPOCH - before).as_deref(),
                Some(expected)
            );
        }
        assert_eq!(
            rfc3339_system_time(UNIX_EPOCH + Duration::from_millis(1999)).as_deref(),
            Some("1970-01-01T00:00:01Z")
        );
    }
}
