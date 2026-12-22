//! Figures, dates, relative times and lists in the active locale.
//!
//! [`eidola_i18n::fmt`] holds the locales' rules as pure functions of a tag;
//! this asks the `App` which locale is active and words the relative times,
//! whose plurals are Fluent's (`locales/*/formats.ftl`). The mobile app uses
//! this module too, since [`super::apply`] is the path its locale changes
//! through as well.
//!
//! These return `String`, which is what a generated accessor takes for a
//! figure. **A message that selects a plural takes the raw count beside it**:
//! `msg::plans_credits_one_time(cx, credits, fmt::number(cx, credits))`.
//!
//! A surface formatting outside an `App`, or in a locale it names, calls the
//! [`rules`] directly. Security evidence keeps its ISO dates: those are quoted,
//! not told.

use gpui::App;

use super::{active_locale, msg};

/// The rules themselves, each taking a locale tag instead of the `App`.
pub use eidola_i18n::fmt as rules;
pub use eidola_i18n::fmt::{ByteUnits, Clock, Date, DateTime, Future, Grain, Past};

/// A whole number, grouped: `1,250`; `1250` in Spanish, `1 250` in French.
pub fn number(cx: &App, value: i64) -> String {
    rules::number(active_locale(cx), value)
}

/// A number with exactly `fraction_digits` after the decimal mark.
pub fn decimal(cx: &App, value: f64, fraction_digits: usize) -> String {
    rules::decimal(active_locale(cx), value, fraction_digits)
}

/// A whole percentage, `value` being the percentage itself: `85%`.
pub fn percent(cx: &App, value: i64) -> String {
    rules::percent(active_locale(cx), value)
}

/// A size in bytes, in the units and precision [`ByteUnits`] names.
pub fn bytes(cx: &App, value: u64, units: ByteUnits) -> String {
    rules::bytes(active_locale(cx), value, units)
}

/// A day: `Jun 1, 2027`.
pub fn date(cx: &App, date: Date) -> String {
    rules::date(active_locale(cx), date)
}

/// A time of day: `9:05 AM`.
pub fn time(cx: &App, at: DateTime, clock: Clock) -> String {
    rules::time(active_locale(cx), at, clock)
}

/// A day and its time: `Jun 1, 2027, 9:05 AM`.
pub fn date_time(cx: &App, at: DateTime, clock: Clock) -> String {
    rules::date_time(active_locale(cx), at, clock)
}

/// An instant as a day and time in UTC, saying so: `Jun 1, 2027, 9:05 AM UTC`.
pub fn date_time_utc(cx: &App, unix_ms: i64) -> String {
    let at = DateTime::utc(unix_ms.max(0));
    format!("{} UTC", date_time(cx, at, Clock::Minutes))
}

/// The day an instant falls on in UTC: `Jun 1, 2027`.
pub fn date_utc(cx: &App, unix_ms: i64) -> String {
    date(cx, DateTime::utc(unix_ms.max(0)).date)
}

/// Items joined for a sentence: `A, B, and C`.
pub fn list<S: AsRef<str>>(cx: &App, items: &[S]) -> String {
    rules::list(active_locale(cx), items)
}

/// Items side by side with no "and": `A, B, C`.
pub fn enumeration<S: AsRef<str>>(cx: &App, items: &[S]) -> String {
    rules::enumeration(active_locale(cx), items)
}

/// How long ago, on its own: `5m ago`, `yesterday`. It stands alone or after a
/// separator. A sentence *about* the time ("Checked 5 minutes ago") is its own
/// message, selected from the [`Past`] bucket.
pub fn relative_past(cx: &App, then_ms: i64, now_ms: i64, grain: Grain) -> String {
    match Past::since(then_ms, now_ms, grain) {
        Past::Now => msg::formats_now(cx),
        Past::Minutes(n) => msg::formats_minutes_ago(cx, n),
        Past::Hours(n) => msg::formats_hours_ago(cx, n),
        Past::Today => msg::formats_today(cx),
        Past::Yesterday => msg::formats_yesterday(cx),
        Past::Days(n) => msg::formats_days_ago(cx, n),
        Past::Weeks(n) => msg::formats_weeks_ago(cx, n),
        Past::Months(n) => msg::formats_months_ago(cx, n),
        Past::Years(n) => msg::formats_years_ago(cx, n),
    }
    .to_string()
}

/// How far ahead, on its own: `tomorrow`, `in 5d`. `None` once the instant has
/// passed. A sentence about it is its own message, selected from the [`Future`]
/// bucket.
pub fn relative_future(cx: &App, then_ms: i64, now_ms: i64) -> Option<String> {
    let words = match Future::until(then_ms, now_ms)? {
        Future::Today => msg::formats_today(cx),
        Future::Tomorrow => msg::formats_tomorrow(cx),
        Future::Days(n) => msg::formats_in_days(cx, n),
        Future::Weeks(n) => msg::formats_in_weeks(cx, n),
        Future::Months(n) => msg::formats_in_months(cx, n),
        Future::Years(n) => msg::formats_in_years(cx, n),
    };
    Some(words.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::i18n;

    const DAY: i64 = 86_400_000;

    #[gpui::test]
    fn figures_follow_the_active_locale(cx: &mut gpui::TestAppContext) {
        cx.update(|cx| {
            // No locale installed: the source locale.
            assert_eq!(number(cx, 12_500), "12,500");
            i18n::install(cx);
            i18n::apply("fr", cx);
            assert_eq!(number(cx, 12_500), "12\u{a0}500");
            assert_eq!(bytes(cx, 1_800_000_000, ByteUnits::Decimal), "1,80\u{a0}Go");
            assert_eq!(
                date(cx, Date::parse_iso("2027-06-01").unwrap()),
                "1 juin 2027"
            );
            assert_eq!(
                date_time_utc(cx, 1_811_883_900_000),
                format!(
                    "{} UTC",
                    date_time(cx, DateTime::utc(1_811_883_900_000), Clock::Minutes)
                )
            );
            assert_eq!(date_time_utc(cx, -5), "1 janv. 1970, 00:00 UTC");
            i18n::apply("es", cx);
            assert_eq!(percent(cx, 85), "85\u{a0}%");
            assert_eq!(list(cx, &["A", "B"]), "A y B");
        });
    }

    #[gpui::test]
    fn relative_times_are_worded_with_the_locales_plurals(cx: &mut gpui::TestAppContext) {
        cx.update(|cx| {
            i18n::install(cx);
            let now = 1_000 * DAY;
            for (tag, one_day, weeks, soon, ahead) in [
                ("en", "1d ago", "2w ago", "just now", "in 5d"),
                (
                    "es",
                    "hace 1 día",
                    "hace 2 semanas",
                    "ahora mismo",
                    "en 5 días",
                ),
                (
                    "fr",
                    "il y a 1 jour",
                    "il y a 2 semaines",
                    "à l’instant",
                    "dans 5 jours",
                ),
                ("zh-Hans", "1 天前", "2 周前", "刚刚", "5 天后"),
                ("zh-Hant", "1 天前", "2 週前", "剛剛", "5 天後"),
            ] {
                i18n::apply(tag, cx);
                assert_eq!(relative_past(cx, now - DAY, now, Grain::Minute), one_day);
                assert_eq!(relative_past(cx, now - 15 * DAY, now, Grain::Day), weeks);
                assert_eq!(relative_past(cx, now, now, Grain::Minute), soon);
                assert_eq!(
                    relative_future(cx, now + 5 * DAY, now).as_deref(),
                    Some(ahead)
                );
                assert_eq!(relative_future(cx, now - 1, now), None);
            }
        });
    }
}
