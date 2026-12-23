//! Calendar arithmetic behind the `datetime` feature: a UTC instant as
//! (day, second of day, nanosecond) and the proleptic Gregorian date it
//! falls on. No time zones, no clock, no I/O.

/// Seconds in a day.
pub(crate) const DAY: i64 = 86_400;
const NANOS: u32 = 1_000_000_000;

/// The years an instant can fall in.
const MIN_YEAR: i32 = -262_143;
const MAX_YEAR: i32 = 262_142;

/// A calendar date. Always valid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Date {
    pub year: i32,
    pub month: u8,
    pub day: u8,
}

const fn is_leap(year: i32) -> bool {
    year % 4 == 0 && (year % 100 != 0 || year % 400 == 0)
}

const fn days_in_month(year: i32, month: u8) -> u8 {
    match month {
        4 | 6 | 9 | 11 => 30,
        2 if is_leap(year) => 29,
        2 => 28,
        _ => 31,
    }
}

impl Date {
    pub(crate) const fn new(year: i32, month: u32, day: u32) -> Option<Date> {
        if year < MIN_YEAR || year > MAX_YEAR || month < 1 || month > 12 || day < 1 || day > 31 {
            return None;
        }
        let (month, day) = (month as u8, day as u8);
        if day > days_in_month(year, month) {
            return None;
        }
        Some(Date { year, month, day })
    }

    /// The date of day-of-year `ordinal` (1-based).
    pub(crate) fn from_ordinal(year: i32, ordinal: u32) -> Option<Date> {
        let first = Date::new(year, 1, 1)?;
        if ordinal < 1 || ordinal > 365 + is_leap(year) as u32 {
            return None;
        }
        Some(Date::from_days(first.days() + ordinal as i32 - 1))
    }

    /// The date of an ISO 8601 week date. `weekday` counts from Sunday = 0.
    pub(crate) fn from_iso_week(year: i32, week: u32, weekday: u8) -> Option<Date> {
        // Week 1 is the week with January 4th in it.
        let jan4 = Date::new(year, 1, 4)?;
        let monday = jan4.days() - days_since(jan4.weekday(), 1) as i32;
        let days = monday + (week as i32 - 1) * 7 + days_since(weekday, 1) as i32;
        let date = Date::from_days(days);
        (date.iso_week() == (year, week)).then_some(date)
    }

    /// Days since 1970-01-01. Counts years from March, so the leap day is
    /// the last day of its year and 400-year eras are all alike.
    pub(crate) const fn days(self) -> i32 {
        let y = self.year - (self.month <= 2) as i32;
        let era = y.div_euclid(400);
        let year_of_era = y.rem_euclid(400);
        let month = (self.month as i32 + 9) % 12;
        let day_of_year = (153 * month + 2) / 5 + self.day as i32 - 1;
        let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
        era * 146_097 + day_of_era - 719_468
    }

    /// Inverse of [`Self::days`].
    pub(crate) const fn from_days(days: i32) -> Date {
        let days = days + 719_468;
        let era = days.div_euclid(146_097);
        let day_of_era = days.rem_euclid(146_097);
        let year_of_era =
            (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
        let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
        let month = (5 * day_of_year + 2) / 153;
        let day = (day_of_year - (153 * month + 2) / 5 + 1) as u8;
        let month = if month < 10 { month + 3 } else { month - 9 } as u8;
        Date {
            year: era * 400 + year_of_era + (month <= 2) as i32,
            month,
            day,
        }
    }

    /// Day of the week, Sunday = 0.
    pub(crate) const fn weekday(self) -> u8 {
        // 1970-01-01 was a Thursday.
        (self.days() + 4).rem_euclid(7) as u8
    }

    /// Day of the year, from 1.
    pub(crate) const fn ordinal(self) -> u32 {
        let first = Date {
            year: self.year,
            month: 1,
            day: 1,
        };
        (self.days() - first.days() + 1) as u32
    }

    /// Week of the year when weeks start on `first` (Sunday = 0); days
    /// before the first such day are in week 0.
    pub(crate) const fn week_from(self, first: u8) -> u32 {
        (self.ordinal() + 6 - days_since(self.weekday(), first)) / 7
    }

    /// ISO 8601 year and week.
    pub(crate) const fn iso_week(self) -> (i32, u32) {
        // A week belongs to the year its Thursday falls in.
        let thursday = Date::from_days(self.days() - days_since(self.weekday(), 1) as i32 + 3);
        (thursday.year, (thursday.ordinal() - 1) / 7 + 1)
    }

    pub(crate) const fn quarter(self) -> u32 {
        (self.month as u32 - 1) / 3 + 1
    }
}

/// Days from weekday `from` forward to `day`.
pub(crate) const fn days_since(day: u8, from: u8) -> u32 {
    (day as u32 + 7 - from as u32) % 7
}

/// A UTC instant, or the wall-clock reading of one.
///
/// 12 bytes with 4-byte alignment, so [`crate::DataDateTime`] fits the value
/// enums' inline payload. A leap second `hh:mm:60` is second 59 with
/// `nanos >= 1e9`: the derived order then puts it after every instant of
/// second 59 and before the next minute.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct Instant {
    /// Days since 1970-01-01.
    days: i32,
    /// Second of the day, `0..86_400`.
    secs: u32,
    /// `0..2_000_000_000`.
    nanos: u32,
}

impl Instant {
    pub(crate) const MIN: Instant = Instant {
        days: Date {
            year: MIN_YEAR,
            month: 1,
            day: 1,
        }
        .days(),
        secs: 0,
        nanos: 0,
    };
    pub(crate) const MAX: Instant = Instant {
        days: Date {
            year: MAX_YEAR,
            month: 12,
            day: 31,
        }
        .days(),
        secs: DAY as u32 - 1,
        nanos: NANOS - 1,
    };

    /// `second` may be 60 (a leap second). `nanos` is the fraction, `< 1e9`.
    pub(crate) fn new(date: Date, hour: u32, min: u32, sec: u32, nanos: u32) -> Option<Instant> {
        if hour > 23 || min > 59 || sec > 60 || nanos >= NANOS {
            return None;
        }
        let (sec, nanos) = if sec == 60 {
            (59, nanos + NANOS)
        } else {
            (sec, nanos)
        };
        Some(Instant {
            days: date.days(),
            secs: hour * 3_600 + min * 60 + sec,
            nanos,
        })
    }

    pub(crate) fn from_unix(secs: i64, nanos: u32) -> Option<Instant> {
        if nanos >= NANOS {
            return None;
        }
        let instant = Instant {
            days: i32::try_from(secs.div_euclid(DAY)).ok()?,
            secs: secs.rem_euclid(DAY) as u32,
            nanos,
        };
        (Self::MIN..=Self::MAX)
            .contains(&instant)
            .then_some(instant)
    }

    pub(crate) const fn unix_seconds(self) -> i64 {
        self.days as i64 * DAY + self.secs as i64
    }

    #[inline]
    pub(crate) const fn date(self) -> Date {
        Date::from_days(self.days)
    }

    /// Hour, minute, second; a leap second reads as 59.
    #[inline]
    pub(crate) const fn hms(self) -> (u8, u8, u8) {
        let s = self.secs;
        ((s / 3_600) as u8, (s / 60 % 60) as u8, (s % 60) as u8)
    }

    /// Nanoseconds past the second; `>= 1e9` inside a leap second.
    #[inline]
    pub(crate) const fn nanos(self) -> u32 {
        self.nanos
    }

    /// Moves the reading by whole seconds and keeps the fraction, leap
    /// second included. Not range-checked: `offset` is a UTC offset, under
    /// a day.
    pub(crate) const fn shift(self, offset: i32) -> Instant {
        let secs = self.secs as i64 + offset as i64;
        Instant {
            days: self.days + secs.div_euclid(DAY) as i32,
            secs: secs.rem_euclid(DAY) as u32,
            nanos: self.nanos,
        }
    }

    pub(crate) fn in_range(self) -> Option<Instant> {
        (Self::MIN..=Self::MAX).contains(&self).then_some(self)
    }

    pub(crate) fn checked_add(self, span: Span) -> Option<Instant> {
        let (add_secs, add_nanos) = (span.whole_seconds(), span.subsec_nanos());
        let mut secs = self.secs as i64;
        let mut nanos = self.nanos as i64;
        let one = NANOS as i64;
        if nanos >= one {
            // Inside a leap second: either the sum stays inside, or the
            // extra second is dropped from whichever side it leaves by.
            if add_secs > 0 || (add_secs == 0 && nanos + add_nanos as i64 >= 2 * one) {
                nanos -= one;
            } else if add_secs < 0 {
                nanos -= one;
                secs += 1;
            } else {
                let nanos = (nanos + add_nanos as i64) as u32;
                return Some(Instant { nanos, ..self });
            }
        }
        nanos += add_nanos as i64;
        secs += add_secs + nanos.div_euclid(one);
        Instant {
            days: i32::try_from(self.days as i64 + secs.div_euclid(DAY)).ok()?,
            secs: secs.rem_euclid(DAY) as u32,
            nanos: nanos.rem_euclid(one) as u32,
        }
        .in_range()
    }

    /// `self - other`.
    pub(crate) fn since(self, other: Instant) -> Span {
        // A leap second between two times of day counts.
        let one = NANOS;
        let leap = match self.secs.cmp(&other.secs) {
            core::cmp::Ordering::Greater => (other.nanos >= one) as i64,
            core::cmp::Ordering::Equal => 0,
            core::cmp::Ordering::Less => -((self.nanos >= one) as i64),
        };
        let nanos = self.nanos as i64 - other.nanos as i64;
        let secs = self.unix_seconds() - other.unix_seconds() + leap;
        Span {
            secs: secs + nanos.div_euclid(one as i64),
            nanos: nanos.rem_euclid(one as i64) as u32,
        }
    }
}

/// A signed length of time, within ±`i64::MAX` milliseconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct Span {
    /// Floor of the length in seconds.
    secs: i64,
    /// `0..1e9`, added to `secs`.
    nanos: u32,
}

impl Span {
    pub(crate) const MAX: Span = Span::from_millis(i64::MAX);
    pub(crate) const MIN: Span = Span::from_millis(-i64::MAX);

    const fn from_millis(ms: i64) -> Span {
        Span {
            secs: ms.div_euclid(1_000),
            nanos: ms.rem_euclid(1_000) as u32 * 1_000_000,
        }
    }

    /// `None` outside [`Self::MIN`]`..=`[`Self::MAX`].
    pub(crate) fn from_seconds(secs: i64) -> Option<Span> {
        Span { secs, nanos: 0 }.in_range()
    }

    fn in_range(self) -> Option<Span> {
        (Self::MIN..=Self::MAX).contains(&self).then_some(self)
    }

    /// Whole seconds, rounded toward zero.
    #[inline]
    pub(crate) const fn whole_seconds(self) -> i64 {
        self.secs + (self.secs < 0 && self.nanos > 0) as i64
    }

    /// What [`Self::whole_seconds`] leaves out, with the span's sign.
    #[inline]
    pub(crate) const fn subsec_nanos(self) -> i32 {
        if self.secs < 0 && self.nanos > 0 {
            self.nanos as i32 - NANOS as i32
        } else {
            self.nanos as i32
        }
    }

    pub(crate) const fn whole_millis(self) -> i64 {
        self.whole_seconds() * 1_000 + (self.subsec_nanos() / 1_000_000) as i64
    }

    pub(crate) fn negated(self) -> Span {
        if self.nanos == 0 {
            Span {
                secs: -self.secs,
                nanos: 0,
            }
        } else {
            Span {
                secs: -self.secs - 1,
                nanos: NANOS - self.nanos,
            }
        }
    }

    pub(crate) fn checked_add(self, other: Span) -> Option<Span> {
        // Neither side exceeds i64::MAX / 1000 seconds, so no overflow.
        let nanos = self.nanos + other.nanos;
        Span {
            secs: self.secs + other.secs + (nanos / NANOS) as i64,
            nanos: nanos % NANOS,
        }
        .in_range()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn days_round_trip_over_the_whole_range() {
        // Every day of one 400-year era, then a sample of the full range.
        let era = Date::new(1970, 1, 1).unwrap().days();
        assert_eq!(era, 0);
        let mut previous = Date::from_days(-1);
        for days in 0..146_097 {
            let date = Date::from_days(days);
            assert_eq!(date.days(), days);
            assert_eq!(
                Date::new(date.year, date.month as u32, date.day as u32),
                Some(date)
            );
            assert_eq!(date.weekday(), (previous.weekday() + 1) % 7);
            assert_eq!(Date::from_ordinal(date.year, date.ordinal()), Some(date));
            let (year, week) = date.iso_week();
            assert_eq!(Date::from_iso_week(year, week, date.weekday()), Some(date));
            previous = date;
        }
        for days in (Instant::MIN.days..=Instant::MAX.days).step_by(997) {
            assert_eq!(Date::from_days(days).days(), days);
        }
    }

    #[test]
    fn invalid_dates_are_rejected() {
        for (y, m, d) in [
            (2023, 2, 29),
            (1900, 2, 29),
            (2024, 4, 31),
            (2024, 0, 1),
            (2024, 13, 1),
            (2024, 1, 0),
            (2024, 1, 32),
            (MAX_YEAR + 1, 1, 1),
            (MIN_YEAR - 1, 1, 1),
        ] {
            assert_eq!(Date::new(y, m, d), None, "{y}-{m}-{d}");
        }
        assert!(Date::new(2000, 2, 29).is_some());
        assert_eq!(Date::from_ordinal(2023, 366), None);
        assert_eq!(Date::from_iso_week(2023, 53, 1), None);
        assert!(Date::from_iso_week(2020, 53, 1).is_some());
    }

    #[test]
    fn leap_second_orders_between_its_neighbours() {
        let date = Date::new(2024, 6, 30).unwrap();
        let before = Instant::new(date, 23, 59, 59, 999_999_999).unwrap();
        let leap = Instant::new(date, 23, 59, 60, 0).unwrap();
        let after = Instant::new(Date::new(2024, 7, 1).unwrap(), 0, 0, 0, 0).unwrap();
        assert!(before < leap && leap < after);
        assert_eq!(leap.hms(), (23, 59, 59));
        let second = Span::from_seconds(1).unwrap();
        assert_eq!(leap.checked_add(second), Some(after));
        assert_eq!(after.checked_add(second.negated()).unwrap().nanos(), 0);
    }

    #[test]
    fn spans_round_toward_zero() {
        let date = Date::new(2024, 1, 1).unwrap();
        let a = Instant::new(date, 0, 0, 0, 0).unwrap();
        let b = Instant::new(date, 0, 0, 1, 500_000_000).unwrap();
        assert_eq!(b.since(a).whole_millis(), 1_500);
        assert_eq!(a.since(b).whole_millis(), -1_500);
        assert_eq!(a.since(b).whole_seconds(), -1);
        assert_eq!(a.since(b).negated(), b.since(a));
        assert_eq!(Span::MAX.negated(), Span::MIN);
        assert_eq!(Span::MAX.checked_add(Span::from_seconds(1).unwrap()), None);
    }
}
