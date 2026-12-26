//! Figures, dates and lists as each shipped locale writes them.
//!
//! The rules are CLDR's for the five locales the apps ship, written out here
//! because they are small and the alternative is a data crate in the mobile
//! bundle. Everything is a pure function of the locale's tag, so it works
//! before gpui does and on `wasm32`; the apps wrap it for the active locale.
//! **Words are not here**: a relative time is a bucket ([`Past`], [`Future`])
//! that the app words through Fluent, where plurals belong.
//!
//! Two departures from CLDR, both about what can be drawn:
//!
//! - **French groups with U+00A0, not U+202F.** The embedded Newsreader has no
//!   U+202F in any cut, so the narrow space would be a missing-glyph box
//!   wherever no other font steps in. U+00A0 is in every cut and is the same
//!   width as a space, and it keeps the figure unbroken just as well.
//! - **English writes "10:03 AM" with an ordinary space**, where CLDR has
//!   U+202F, for the same reason.
//!
//! A tag this module does not know formats as English, as an unshipped locale
//! does everywhere else.

use crate::SOURCE_LOCALE;

/// The no-break space between a figure and what belongs to it.
const NBSP: char = '\u{a0}';

/// How one locale writes figures.
struct Figures {
    group: char,
    decimal: char,
    /// The fewest digits the leading group may have for grouping to happen at
    /// all: 2 leaves four-digit numbers alone (Spanish 1250, 12.500).
    minimum_grouping: usize,
    /// Between a figure and its percent sign.
    percent_space: Option<char>,
    /// Between a figure and its unit.
    unit_space: char,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Lang {
    En,
    Es,
    Fr,
    ZhHans,
    ZhHant,
}

/// Whether `tag` has figure, date and list rules of its own here, as every
/// shipped locale must.
pub fn has_rules(tag: &str) -> bool {
    matches!(tag, SOURCE_LOCALE | "es" | "fr" | "zh-Hans" | "zh-Hant")
}

impl Lang {
    fn of(tag: &str) -> Self {
        match tag {
            "es" => Self::Es,
            "fr" => Self::Fr,
            "zh-Hans" => Self::ZhHans,
            "zh-Hant" => Self::ZhHant,
            _ => Self::En,
        }
    }

    fn figures(self) -> Figures {
        match self {
            Self::En | Self::ZhHans | Self::ZhHant => Figures {
                group: ',',
                decimal: '.',
                minimum_grouping: 1,
                percent_space: None,
                unit_space: ' ',
            },
            Self::Es => Figures {
                group: '.',
                decimal: ',',
                minimum_grouping: 2,
                percent_space: Some(NBSP),
                unit_space: NBSP,
            },
            Self::Fr => Figures {
                group: NBSP,
                decimal: ',',
                minimum_grouping: 1,
                percent_space: Some(NBSP),
                unit_space: NBSP,
            },
        }
    }
}

// ---------------------------------------------------------------------------
// Figures
// ---------------------------------------------------------------------------

/// A whole number, grouped: `1,250`, `1250` (es), `1 250` (fr).
pub fn number(tag: &str, value: i64) -> String {
    let figures = Lang::of(tag).figures();
    let sign = if value < 0 { "-" } else { "" };
    format!(
        "{sign}{}",
        group(&value.unsigned_abs().to_string(), &figures)
    )
}

/// A number with exactly `fraction_digits` after the decimal mark, rounded as
/// `format!("{:.n}")` rounds: `1,234.5`, `1234,5` (es), `1 234,5` (fr).
pub fn decimal(tag: &str, value: f64, fraction_digits: usize) -> String {
    let figures = Lang::of(tag).figures();
    let written = format!("{:.*}", fraction_digits, value.abs());
    let (whole, fraction) = match written.split_once('.') {
        Some((whole, fraction)) => (whole, Some(fraction)),
        None => (written.as_str(), None),
    };
    // A value that rounds to zero has no sign left to show.
    let negative = value < 0.0 && written.contains(|c: char| ('1'..='9').contains(&c));
    let mut out = String::from(if negative { "-" } else { "" });
    out.push_str(&group(whole, &figures));
    if let Some(fraction) = fraction {
        out.push(figures.decimal);
        out.push_str(fraction);
    }
    out
}

/// A whole percentage, `value` being the percentage itself: `85%`, `85 %` (es,
/// fr).
pub fn percent(tag: &str, value: i64) -> String {
    let mut out = number(tag, value);
    out.extend(Lang::of(tag).figures().percent_space);
    out.push('%');
    out
}

fn group(digits: &str, figures: &Figures) -> String {
    if !digits.bytes().all(|b| b.is_ascii_digit()) || digits.len() < 3 + figures.minimum_grouping {
        return digits.to_string();
    }
    let mut out = String::with_capacity(digits.len() + digits.len() / 3 * 2);
    for (i, digit) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(figures.group);
        }
        out.push(digit);
    }
    out
}

/// Which units a size is written in, and how precisely.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ByteUnits {
    /// Powers of 1000, for files and downloads: `1.80 GB`, `640 MB`, `12 KB`.
    /// Never less than `1 KB`.
    Decimal,
    /// Powers of 1024, for a request's exact payload: `512 B`, `1.5 KiB`,
    /// `2.0 MiB`.
    Binary,
}

/// A size in bytes. French writes octets: `1,80 Go`, `512 o`, `1,5 Kio`.
pub fn bytes(tag: &str, bytes: u64, units: ByteUnits) -> String {
    const KIB: u64 = 1024;
    const MIB: u64 = 1024 * 1024;
    let lang = Lang::of(tag);
    let n = bytes as f64;
    let (figure, prefix) = match units {
        ByteUnits::Decimal if bytes >= 1_000_000_000 => (decimal(tag, n / 1e9, 2), "G"),
        ByteUnits::Decimal if bytes >= 1_000_000 => (decimal(tag, n / 1e6, 0), "M"),
        ByteUnits::Decimal => (decimal(tag, (n / 1e3).max(1.0), 0), "K"),
        ByteUnits::Binary if bytes < KIB => (number(tag, bytes as i64), ""),
        ByteUnits::Binary if bytes < MIB => (decimal(tag, n / KIB as f64, 1), "Ki"),
        ByteUnits::Binary => (decimal(tag, n / MIB as f64, 1), "Mi"),
    };
    let symbol = if lang == Lang::Fr { 'o' } else { 'B' };
    format!("{figure}{}{prefix}{symbol}", lang.figures().unit_space)
}

// ---------------------------------------------------------------------------
// Dates and times
// ---------------------------------------------------------------------------

/// A calendar day, in whatever timezone it was read in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Date {
    pub year: i64,
    /// 1 to 12.
    pub month: u8,
    /// 1 to 31.
    pub day: u8,
}

/// A day and a time of day, in whatever timezone it was read in. Whoever writes
/// one for a reader says which timezone when it is not the reader's own.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct DateTime {
    pub date: Date,
    /// 0 to 23.
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
}

impl Date {
    /// Read an ISO 8601 calendar date (`2027-06-01`), as catalogs and release
    /// evidence write them. `None` for anything else, including a day the month
    /// does not have.
    pub fn parse_iso(text: &str) -> Option<Self> {
        let bytes = text.as_bytes();
        let shaped = bytes.len() == 10
            && bytes.iter().enumerate().all(|(i, b)| match i {
                4 | 7 => *b == b'-',
                _ => b.is_ascii_digit(),
            });
        if !shaped {
            return None;
        }
        let year: i64 = text[..4].parse().ok()?;
        let month: u8 = text[5..7].parse().ok()?;
        let day: u8 = text[8..].parse().ok()?;
        let leap = (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
        let days = match month {
            2 if leap => 29,
            2 => 28,
            4 | 6 | 9 | 11 => 30,
            1..=12 => 31,
            _ => return None,
        };
        (1..=days)
            .contains(&day)
            .then_some(Self { year, month, day })
    }
}

impl DateTime {
    /// A unix-millisecond instant in UTC.
    pub fn utc(unix_ms: i64) -> Self {
        Self::at_offset(unix_ms, 0)
    }

    /// A unix-millisecond instant in a timezone `offset_secs` east of UTC.
    pub fn at_offset(unix_ms: i64, offset_secs: i32) -> Self {
        let secs = unix_ms.div_euclid(1000) + i64::from(offset_secs);
        let of_day = secs.rem_euclid(86_400);
        // Days since the epoch to a proleptic Gregorian date, exactly (Howard
        // Hinnant's `civil_from_days`): eras of 400 years, counted from March
        // so that a leap day ends its year.
        let z = secs.div_euclid(86_400) + 719_468;
        let era = z.div_euclid(146_097);
        let doe = z.rem_euclid(146_097);
        let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let day = (doy - (153 * mp + 2) / 5 + 1) as u8;
        let month = (if mp < 10 { mp + 3 } else { mp - 9 }) as u8;
        let year = yoe + era * 400 + i64::from(month <= 2);
        Self {
            date: Date { year, month, day },
            hour: (of_day / 3600) as u8,
            minute: (of_day % 3600 / 60) as u8,
            second: (of_day % 60) as u8,
        }
    }
}

/// How finely a time of day is written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Clock {
    Minutes,
    Seconds,
}

const MONTHS_EN: [&str; 12] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];
const MONTHS_ES: [&str; 12] = [
    "ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sept", "oct", "nov", "dic",
];
const MONTHS_FR: [&str; 12] = [
    "janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août", "sept.", "oct.", "nov.",
    "déc.",
];

/// A day, in the locale's medium form: `Jun 1, 2027`, `1 jun 2027`,
/// `1 juin 2027`, `2027年6月1日`.
pub fn date(tag: &str, date: Date) -> String {
    let Date { year, month, day } = date;
    let name = |names: &[&'static str; 12]| {
        names
            .get(usize::from(month).wrapping_sub(1))
            .copied()
            .unwrap_or_default()
    };
    match Lang::of(tag) {
        Lang::En => format!("{} {day}, {year}", name(&MONTHS_EN)),
        Lang::Es => format!("{day} {} {year}", name(&MONTHS_ES)),
        Lang::Fr => format!("{day} {} {year}", name(&MONTHS_FR)),
        Lang::ZhHans | Lang::ZhHant => format!("{year}年{month}月{day}日"),
    }
}

/// A time of day: `9:05 AM`, `9:05` (es), `09:05` (fr, zh-Hans), `上午9:05`
/// (zh-Hant).
pub fn time(tag: &str, at: DateTime, clock: Clock) -> String {
    let DateTime {
        hour,
        minute,
        second,
        ..
    } = at;
    let mut rest = format!(":{minute:02}");
    if clock == Clock::Seconds {
        rest.push_str(&format!(":{second:02}"));
    }
    let twelve = if hour % 12 == 0 { 12 } else { hour % 12 };
    let morning = hour < 12;
    match Lang::of(tag) {
        Lang::En => format!("{twelve}{rest} {}", if morning { "AM" } else { "PM" }),
        Lang::Es => format!("{hour}{rest}"),
        Lang::Fr | Lang::ZhHans => format!("{hour:02}{rest}"),
        Lang::ZhHant => format!("{}{twelve}{rest}", if morning { "上午" } else { "下午" }),
    }
}

/// A day and its time: `Jun 1, 2027, 9:05 AM`, `1 jun 2027, 9:05`,
/// `2027年6月1日 09:05`.
pub fn date_time(tag: &str, at: DateTime, clock: Clock) -> String {
    let joint = match Lang::of(tag) {
        Lang::En | Lang::Es | Lang::Fr => ", ",
        Lang::ZhHans | Lang::ZhHant => " ",
    };
    format!("{}{joint}{}", date(tag, at.date), time(tag, at, clock))
}

// ---------------------------------------------------------------------------
// Relative times
// ---------------------------------------------------------------------------

const MINUTE: i64 = 60_000;
const HOUR: i64 = 60 * MINUTE;
const DAY: i64 = 24 * HOUR;

/// How finely a past instant is told.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Grain {
    /// Down to the minute, for something that just happened: a check, a fetch.
    Minute,
    /// Never finer than a day, for a listing that wants a sense of recency.
    Day,
}

/// How long ago something was, coarsely. Every count is at least 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Past {
    /// Under a minute ago ([`Grain::Minute`]), or an instant the clock has not
    /// reached: a clock that moved backwards never reads as negative.
    Now,
    Minutes(i64),
    Hours(i64),
    /// Under 24 hours ago ([`Grain::Day`]).
    Today,
    Yesterday,
    Days(i64),
    Weeks(i64),
    Months(i64),
    Years(i64),
}

impl Past {
    pub fn since(then_ms: i64, now_ms: i64, grain: Grain) -> Self {
        let elapsed = now_ms.saturating_sub(then_ms).max(0);
        match grain {
            Grain::Minute if elapsed < MINUTE => Self::Now,
            Grain::Minute if elapsed < HOUR => Self::Minutes(elapsed / MINUTE),
            Grain::Minute if elapsed < DAY => Self::Hours(elapsed / HOUR),
            Grain::Minute => Self::Days(elapsed / DAY),
            Grain::Day if elapsed < DAY => Self::Today,
            Grain::Day if elapsed < 2 * DAY => Self::Yesterday,
            Grain::Day if elapsed < 7 * DAY => Self::Days(elapsed / DAY),
            Grain::Day if elapsed < 30 * DAY => Self::Weeks(elapsed / (7 * DAY)),
            Grain::Day if elapsed < 365 * DAY => Self::Months(elapsed / (30 * DAY)),
            Grain::Day => Self::Years(elapsed / (365 * DAY)),
        }
    }
}

/// How far ahead something is, coarsely. Every count is at least 2, but for
/// [`Future::Years`], which starts at 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Future {
    Today,
    Tomorrow,
    Days(i64),
    Weeks(i64),
    Months(i64),
    Years(i64),
}

impl Future {
    /// `None` once the instant has passed: what to say then depends on the
    /// sentence (credits *expire*, a billing period *ends*).
    pub fn until(then_ms: i64, now_ms: i64) -> Option<Self> {
        let ahead = then_ms.saturating_sub(now_ms);
        Some(match ahead {
            _ if ahead < 0 => return None,
            _ if ahead < DAY => Self::Today,
            _ if ahead < 2 * DAY => Self::Tomorrow,
            _ if ahead < 14 * DAY => Self::Days(ahead / DAY),
            _ if ahead < 60 * DAY => Self::Weeks(ahead / (7 * DAY)),
            _ if ahead < 365 * DAY => Self::Months(ahead / (30 * DAY)),
            _ => Self::Years(ahead / (365 * DAY)),
        })
    }
}

// ---------------------------------------------------------------------------
// Lists
// ---------------------------------------------------------------------------

/// Items joined for a sentence: `A, B, and C`, `A, B y C`, `A, B et C`,
/// `A、B和C`.
pub fn list<S: AsRef<str>>(tag: &str, items: &[S]) -> String {
    let lang = Lang::of(tag);
    let Some((last, rest)) = items.split_last() else {
        return String::new();
    };
    let last = last.as_ref();
    if rest.is_empty() {
        return last.to_string();
    }
    let joint = match lang {
        Lang::En if rest.len() > 1 => ", and ",
        Lang::En => " and ",
        Lang::Es if sounds_like_i(last) => " e ",
        Lang::Es => " y ",
        Lang::Fr => " et ",
        Lang::ZhHans | Lang::ZhHant => "和",
    };
    format!("{}{joint}{last}", enumeration(tag, rest))
}

/// Items set side by side with no "and", for a row or a parenthesis: `A, B, C`,
/// `A、B、C`.
pub fn enumeration<S: AsRef<str>>(tag: &str, items: &[S]) -> String {
    let joint = match Lang::of(tag) {
        Lang::En | Lang::Es | Lang::Fr => ", ",
        Lang::ZhHans | Lang::ZhHant => "、",
    };
    items
        .iter()
        .map(AsRef::as_ref)
        .collect::<Vec<_>>()
        .join(joint)
}

/// Whether a Spanish word starts with the vowel sound that turns "y" into "e":
/// "Inés", "hilo", but not "hielo" or "hiato".
fn sounds_like_i(word: &str) -> bool {
    let mut letters = word.chars().flat_map(char::to_lowercase);
    match letters.next() {
        Some('i' | 'í') => true,
        Some('h') => {
            matches!(letters.next(), Some('i' | 'í')) && !matches!(letters.next(), Some('a' | 'e'))
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOCALES: [&str; 5] = ["en", "es", "fr", "zh-Hans", "zh-Hant"];

    fn each(f: impl Fn(&str) -> String) -> [String; 5] {
        LOCALES.map(f)
    }

    #[test]
    fn numbers_group_as_each_locale_does() {
        for (value, expected) in [
            (0, ["0"; 5]),
            (999, ["999"; 5]),
            (1_250, ["1,250", "1250", "1\u{a0}250", "1,250", "1,250"]),
            (
                12_500,
                ["12,500", "12.500", "12\u{a0}500", "12,500", "12,500"],
            ),
            (
                -5_000_000,
                [
                    "-5,000,000",
                    "-5.000.000",
                    "-5\u{a0}000\u{a0}000",
                    "-5,000,000",
                    "-5,000,000",
                ],
            ),
        ] {
            assert_eq!(each(|tag| number(tag, value)), expected);
        }
        assert_eq!(number("en", i64::MIN), "-9,223,372,036,854,775,808");
    }

    #[test]
    fn decimals_take_the_locales_mark() {
        assert_eq!(
            each(|tag| decimal(tag, 1234.56, 1)),
            ["1,234.6", "1234,6", "1\u{a0}234,6", "1,234.6", "1,234.6"]
        );
        assert_eq!(decimal("en", -0.04, 1), "0.0");
        assert_eq!(decimal("fr", -1.25, 2), "-1,25");
        assert_eq!(decimal("en", f64::INFINITY, 1), "inf");
    }

    #[test]
    fn percentages_space_the_sign_in_spanish_and_french() {
        assert_eq!(
            each(|tag| percent(tag, 85)),
            ["85%", "85\u{a0}%", "85\u{a0}%", "85%", "85%"]
        );
    }

    #[test]
    fn sizes_keep_their_base_and_precision_and_french_counts_octets() {
        use ByteUnits::{Binary, Decimal};
        for (n, units, en, es, fr) in [
            (
                1_800_000_000,
                Decimal,
                "1.80 GB",
                "1,80\u{a0}GB",
                "1,80\u{a0}Go",
            ),
            (640_400_000, Decimal, "640 MB", "640\u{a0}MB", "640\u{a0}Mo"),
            (12_000, Decimal, "12 KB", "12\u{a0}KB", "12\u{a0}Ko"),
            (3, Decimal, "1 KB", "1\u{a0}KB", "1\u{a0}Ko"),
            (512, Binary, "512 B", "512\u{a0}B", "512\u{a0}o"),
            (1_536, Binary, "1.5 KiB", "1,5\u{a0}KiB", "1,5\u{a0}Kio"),
            (2_097_152, Binary, "2.0 MiB", "2,0\u{a0}MiB", "2,0\u{a0}Mio"),
        ] {
            assert_eq!(each(|tag| bytes(tag, n, units)), [en, es, fr, en, en]);
        }
    }

    #[test]
    fn dates_and_times_follow_the_locales_medium_and_short_forms() {
        // 2026-06-09 14:02:33 UTC.
        let at = DateTime::utc(1_781_013_753_000);
        assert_eq!(
            each(|tag| date(tag, at.date)),
            [
                "Jun 9, 2026",
                "9 jun 2026",
                "9 juin 2026",
                "2026年6月9日",
                "2026年6月9日"
            ]
        );
        assert_eq!(
            each(|tag| time(tag, at, Clock::Minutes)),
            ["2:02 PM", "14:02", "14:02", "14:02", "下午2:02"]
        );
        assert_eq!(
            each(|tag| date_time(tag, at, Clock::Seconds)),
            [
                "Jun 9, 2026, 2:02:33 PM",
                "9 jun 2026, 14:02:33",
                "9 juin 2026, 14:02:33",
                "2026年6月9日 14:02:33",
                "2026年6月9日 下午2:02:33"
            ]
        );

        let midnight = DateTime::utc(5 * MINUTE);
        assert_eq!(
            each(|tag| time(tag, midnight, Clock::Minutes)),
            ["12:05 AM", "0:05", "00:05", "00:05", "上午12:05"]
        );
        let noon = DateTime::utc(12 * HOUR);
        assert_eq!(time("en", noon, Clock::Minutes), "12:00 PM");
    }

    #[test]
    fn instants_land_on_their_calendar_day() {
        let day = |ms| DateTime::utc(ms).date;
        assert_eq!(Some(day(0)), Date::parse_iso("1970-01-01"));
        assert_eq!(Some(day(-1)), Date::parse_iso("1969-12-31"));
        // The leap day of a century year, and the day after it.
        assert_eq!(Some(day(951_782_400_000)), Date::parse_iso("2000-02-29"));
        assert_eq!(Some(day(951_868_800_000)), Date::parse_iso("2000-03-01"));
        // Two hours east, the evening is already tomorrow.
        let east = DateTime::at_offset(23 * HOUR, 7200);
        assert_eq!((east.date.day, east.hour), (2, 1));
    }

    #[test]
    fn only_a_real_iso_date_parses() {
        assert_eq!(
            Date::parse_iso("2028-02-29"),
            Some(Date {
                year: 2028,
                month: 2,
                day: 29
            })
        );
        for bad in [
            "",
            "2027-02-29",
            "2027-13-01",
            "2027-00-10",
            "2027-6-1",
            "2027/06/01",
            "2027-06-01T00:00",
            "２027-06-1",
        ] {
            assert_eq!(Date::parse_iso(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn the_past_is_told_in_the_grain_asked_for() {
        let ago = |ms, grain| Past::since(1_000 * DAY - ms, 1_000 * DAY, grain);
        for (ms, expected) in [
            (-HOUR, Past::Now),
            (59_999, Past::Now),
            (MINUTE, Past::Minutes(1)),
            (HOUR - 1, Past::Minutes(59)),
            (DAY - 1, Past::Hours(23)),
            (400 * DAY, Past::Days(400)),
        ] {
            assert_eq!(ago(ms, Grain::Minute), expected);
        }
        for (ms, expected) in [
            (-HOUR, Past::Today),
            (DAY, Past::Yesterday),
            (6 * DAY, Past::Days(6)),
            (7 * DAY, Past::Weeks(1)),
            (30 * DAY, Past::Months(1)),
            (365 * DAY, Past::Years(1)),
        ] {
            assert_eq!(ago(ms, Grain::Day), expected);
        }
    }

    #[test]
    fn the_future_ends_at_the_instant() {
        for (ms, expected) in [
            (-1, None),
            (0, Some(Future::Today)),
            (DAY, Some(Future::Tomorrow)),
            (13 * DAY, Some(Future::Days(13))),
            (14 * DAY, Some(Future::Weeks(2))),
            (60 * DAY, Some(Future::Months(2))),
            (365 * DAY - 1, Some(Future::Months(12))),
            (365 * DAY, Some(Future::Years(1))),
            (730 * DAY - 1, Some(Future::Years(1))),
            (730 * DAY, Some(Future::Years(2))),
        ] {
            assert_eq!(Future::until(ms, 0), expected);
        }
    }

    #[test]
    fn every_shipped_locale_has_rules_and_another_reads_as_english() {
        for tag in LOCALES {
            assert!(has_rules(tag), "`{tag}` has no rules");
        }
        assert!(!has_rules("de"));
        assert_eq!(number("de", 1250), "1,250");
        assert_eq!(list("en-US", &["A", "B"]), "A and B");
    }

    #[test]
    fn lists_join_as_each_locale_does() {
        assert_eq!(
            each(|tag| list(tag, &["A", "B", "C"])),
            ["A, B, and C", "A, B y C", "A, B et C", "A、B和C", "A、B和C"]
        );
        assert_eq!(
            each(|tag| list(tag, &["A", "B"])),
            ["A and B", "A y B", "A et B", "A和B", "A和B"]
        );
        assert_eq!(
            each(|tag| enumeration(tag, &["A", "B", "C"])),
            ["A, B, C", "A, B, C", "A, B, C", "A、B、C", "A、B、C"]
        );
        assert_eq!(list("en", &["A"]), "A");
        assert_eq!(list::<&str>("en", &[]), "");
        assert_eq!(list("es", &["Ana", "Inés"]), "Ana e Inés");
        assert_eq!(list("es", &["agua", "hielo"]), "agua y hielo");
    }
}
