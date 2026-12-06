//! Calendar stamps as `calc_time_stamps` computes them from pandas timestamps.
//!
//! Timestamps are given as wall-clock seconds: the local date and time of the bar, counted as if it
//! were UTC. pandas also reads the fields of a timezone-aware timestamp from its local wall clock, so
//! a caller converts to the wall clock first and drops the offset.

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

/// Parses `YYYY-MM-DD`, `YYYY-MM-DD HH:MM[:SS[.fff]]` or the same with `T`, ignoring any trailing
/// UTC offset or `Z`: the result is wall-clock seconds.
pub fn parse_wall_clock(text: &str) -> Option<i64> {
    let text = text.trim();
    let number = |s: &str| -> Option<i64> {
        if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        s.parse().ok()
    };
    let (date, time) = match text.find([' ', 'T']) {
        Some(i) => (&text[..i], &text[i + 1..]),
        None => (text, ""),
    };
    let mut parts = date.split('-');
    let year = number(parts.next()?)?;
    let month = number(parts.next()?)?;
    let day = number(parts.next()?)?;
    if parts.next().is_some() || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    let clock = time.find(['+', '-', 'Z']).map_or(time, |i| &time[..i]);
    let mut fields = clock.split(':');
    let hour = fields
        .next()
        .filter(|s| !s.is_empty())
        .map_or(Some(0), number)?;
    let minute = fields.next().map_or(Some(0), number)?;
    let second = fields
        .next()
        .map_or(Some(0), |s| number(s.split('.').next().unwrap_or("")))?;
    if fields.next().is_some() || hour > 23 || minute > 59 || second > 60 {
        return None;
    }
    Some(days_from_civil(year, month, day) * 86_400 + hour * 3_600 + minute * 60 + second)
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
}
