//! Calendar stamps as `calc_time_stamps` computes them from pandas timestamps.
//!
//! The engine takes wall-clock seconds. The text parser accepts timezone-naive or UTC timestamps
//! at whole-second precision. Other offsets are rejected: dropping them or converting them to UTC
//! silently changes either the instant or the calendar features read by the Python reference.

/// Timezone contract of a parsed timestamp. A series must use one kind consistently.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ClockKind {
    Naive,
    Utc,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ParsedTimestamp {
    pub wall_seconds: i64,
    pub clock_kind: ClockKind,
}

/// `[minute, hour, weekday (Monday = 0), day of month, month]` of a wall-clock time.
pub fn stamp(wall_seconds: i64) -> [i64; 5] {
    let days = wall_seconds.div_euclid(86_400);
    let second_of_day = wall_seconds.rem_euclid(86_400);
    let (_, month, day) = civil_from_days(days);
    // 1970-01-01 was a Thursday (weekday 3).
    let weekday = (days + 3).rem_euclid(7);
    [
        second_of_day / 60 % 60,
        second_of_day / 3600,
        weekday,
        day,
        month,
    ]
}

/// Proleptic Gregorian `(year, month, day)` of a day count since 1970-01-01 (H. Hinnant's
/// `civil_from_days`).
pub fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let day_of_era = z - era * 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let mp = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    (year, month, day)
}

/// Day count since 1970-01-01 of a proleptic Gregorian date (H. Hinnant's `days_from_civil`).
pub fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let year = year - i64::from(month <= 2);
    let era = year.div_euclid(400);
    let year_of_era = year - era * 400;
    let month_index = (month + 9) % 12;
    let day_of_year = (153 * month_index + 2) / 5 + day - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    era * 146_097 + day_of_era - 719_468
}

/// Parses a Gregorian date or `YYYY-MM-DD[ T]HH:MM[:SS[.000...]]`, with optional `Z` or
/// `+00:00`. Nonzero offsets, leap seconds, fractional seconds and malformed suffixes are rejected.
/// Zero fractions are accepted because they can be represented without losing precision.
pub fn parse_timestamp(text: &str) -> Option<ParsedTimestamp> {
    let text = text.trim();
    let number = |s: &str| -> Option<i64> {
        if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        s.parse().ok()
    };
    if !text.is_ascii() || text.len() < 10 || &text[4..5] != "-" || &text[7..8] != "-" {
        return None;
    }
    let (year, month, day) = (
        number(&text[..4])?,
        number(&text[5..7])?,
        number(&text[8..10])?,
    );
    if year == 0 || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    let days = days_from_civil(year, month, day);
    if civil_from_days(days) != (year, month, day) {
        return None;
    }
    if text.len() == 10 {
        return Some(ParsedTimestamp {
            wall_seconds: days * 86_400,
            clock_kind: ClockKind::Naive,
        });
    }
    if !matches!(text.as_bytes()[10], b' ' | b'T') {
        return None;
    }
    let time = &text[11..];
    let (clock, clock_kind) = if let Some(clock) = time.strip_suffix('Z') {
        (clock, ClockKind::Utc)
    } else if let Some(clock) = time.strip_suffix("+00:00") {
        (clock, ClockKind::Utc)
    } else {
        (time, ClockKind::Naive)
    };
    let mut fields = clock.split(':');
    let (hour, minute) = (fields.next()?, fields.next()?);
    if hour.len() != 2 || minute.len() != 2 {
        return None;
    }
    let second = match fields.next() {
        None => 0,
        Some(value) => {
            let mut parts = value.split('.');
            let seconds = parts.next()?;
            if seconds.len() != 2 {
                return None;
            }
            if let Some(fraction) = parts.next() {
                if fraction.is_empty() || !fraction.bytes().all(|b| b == b'0') {
                    return None;
                }
            }
            if parts.next().is_some() {
                return None;
            }
            number(seconds)?
        }
    };
    let (hour, minute) = (number(hour)?, number(minute)?);
    if fields.next().is_some() || hour > 23 || minute > 59 || second > 59 {
        return None;
    }
    Some(ParsedTimestamp {
        wall_seconds: days * 86_400 + hour * 3_600 + minute * 60 + second,
        clock_kind,
    })
}

/// Convenience wrapper for callers that already enforce a consistent timezone contract.
pub fn parse_wall_clock(text: &str) -> Option<i64> {
    parse_timestamp(text).map(|parsed| parsed.wall_seconds)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stamps_of_known_dates() {
        // 2024-01-01 00:00 was a Monday.
        let monday = parse_wall_clock("2024-01-01 00:00:00+00:00").unwrap();
        assert_eq!(stamp(monday), [0, 0, 0, 1, 1]);
        // 2024-02-29 23:59 was a Thursday.
        let leap = parse_wall_clock("2024-02-29T23:59:30").unwrap();
        assert_eq!(stamp(leap), [59, 23, 3, 29, 2]);
        assert_eq!(stamp(0), [0, 0, 3, 1, 1]);
        assert_eq!(stamp(-1), [59, 23, 2, 31, 12]);
    }

    #[test]
    fn days_round_trip() {
        for days in (-800_000..800_000).step_by(997) {
            let (y, m, d) = civil_from_days(days);
            assert_eq!(days_from_civil(y, m, d), days);
        }
    }

    #[test]
    fn rejects_malformed_text() {
        for bad in ["", "2024-13-01", "2024-01-01 25:00", "2024/01/01", "x"] {
            assert_eq!(parse_wall_clock(bad), None, "{bad}");
        }
        assert_eq!(parse_wall_clock("2024-01-02"), Some(19_724 * 86_400));
    }

    #[test]
    fn rejects_dates_that_would_roll_into_another_month() {
        for bad in [
            "2023-02-29",
            "1900-02-29",
            "2024-02-30",
            "2024-04-31",
            "0000-01-01",
        ] {
            assert_eq!(parse_timestamp(bad), None, "{bad}");
        }
        assert!(parse_timestamp("2000-02-29").is_some());
    }

    #[test]
    fn distinguishes_utc_and_naive_without_losing_precision() {
        let naive = parse_timestamp("2024-01-02T03:04:05").unwrap();
        assert_eq!(naive.clock_kind, ClockKind::Naive);
        for text in ["2024-01-02T03:04:05Z", "2024-01-02 03:04:05.000+00:00"] {
            let utc = parse_timestamp(text).unwrap();
            assert_eq!(utc.clock_kind, ClockKind::Utc);
            assert_eq!(utc.wall_seconds, naive.wall_seconds);
        }
        for bad in [
            "2024-01-02T03:04:05+07:00",
            "2024-01-02T03:04:05-05:00",
            "2024-01-02T03:04:05-00:00",
            "2024-01-02T03:04:05Zjunk",
            "2024-01-02T03:04:05+00:00junk",
            "2024-01-02T03:04:05.001",
            "2024-01-02T03:04:05.",
            "2024-01-02T03:04:60",
            "2024-01-02T",
            "2024-01-02T3:04:05",
            "2024-1-02",
            "2024-01-02T03:04:05.00.0",
            "2024-01-02T03:04:05+garbage",
            "2024-01-02Z",
            "🕒2024-01-02",
        ] {
            assert_eq!(parse_timestamp(bad), None, "{bad}");
        }
    }
}
