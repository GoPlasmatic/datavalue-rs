//! `strftime`-style formatting and parsing for [`crate::DataDateTime`].
//!
//! The specifier set and its edge cases (padding, which fields may be
//! omitted, how conflicting fields resolve) match chrono 0.4, which backed
//! this feature before 0.4.0: downstream rules store raw `%` specifiers, so
//! what a specifier means is part of the contract.

use core::fmt::{self, Write};

use crate::civil::{DAY, Date, Instant, days_since};

const MONTHS: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];
/// Sunday first, as [`Date::weekday`] counts.
const WEEKDAYS: [&str; 7] = [
    "Sunday",
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
];

// ---- Format strings ----

#[derive(Clone, Copy, PartialEq)]
enum Pad {
    None,
    Zero,
    Space,
}

#[derive(Clone, Copy)]
enum Num {
    Year,
    YearDiv100,
    YearMod100,
    IsoYear,
    IsoYearMod100,
    Quarter,
    Month,
    Day,
    WeekFromSun,
    WeekFromMon,
    IsoWeek,
    WeekdayFromSun,
    WeekdayFromMon,
    Ordinal,
    Hour,
    Hour12,
    Minute,
    Second,
    Nanosecond,
    Timestamp,
}

#[derive(Clone, Copy)]
enum Offset {
    /// `%z`: `+0930`
    Plain,
    /// `%:z`: `+09:30`
    Colon,
    /// `%::z`: `+09:30:00`
    Seconds,
    /// `%:::z`: `+09`
    Hours,
    /// `%#z`: parse only; the minutes may be missing.
    Permissive,
}

#[derive(Clone, Copy)]
enum Item<'f> {
    Literal(&'f str),
    /// Written verbatim; matches any run of whitespace, an empty one too.
    Space(&'f str),
    Num(Num, Pad),
    MonthName {
        long: bool,
    },
    WeekdayName {
        long: bool,
    },
    AmPm {
        upper: bool,
    },
    /// `%.f`: a dot and as many of 3, 6 or 9 digits as needed.
    Fraction,
    /// `%.3f` and `%3f` (and 6, 9).
    FixedFraction {
        digits: usize,
        dot: bool,
    },
    ZoneName,
    Offset(Offset),
    /// `%+`
    Rfc3339,
    /// Shorthand for a longer format.
    Sub(&'static str),
}

/// The items of a format string; an unknown specifier yields `Err` and ends
/// the iteration.
struct Items<'f>(&'f str);

impl<'f> Iterator for Items<'f> {
    type Item = Result<Item<'f>, ()>;

    fn next(&mut self) -> Option<Self::Item> {
        let first = self.0.chars().next()?;
        if first == '%' {
            let item = self.specifier().ok_or(());
            if item.is_err() {
                self.0 = "";
            }
            return Some(item);
        }
        let space = first.is_whitespace();
        let end = self
            .0
            .find(|c: char| c == '%' || c.is_whitespace() != space)
            .unwrap_or(self.0.len());
        let (text, rest) = self.0.split_at(end);
        self.0 = rest;
        Some(Ok(if space {
            Item::Space(text)
        } else {
            Item::Literal(text)
        }))
    }
}

impl<'f> Items<'f> {
    fn eat(&mut self, prefix: &str) -> bool {
        match self.0.strip_prefix(prefix) {
            Some(rest) => {
                self.0 = rest;
                true
            }
            None => false,
        }
    }

    /// One specifier, `%` included.
    fn specifier(&mut self) -> Option<Item<'f>> {
        self.0 = &self.0[1..];
        let pad = if self.eat("-") {
            Some(Pad::None)
        } else if self.eat("0") {
            Some(Pad::Zero)
        } else if self.eat("_") {
            Some(Pad::Space)
        } else {
            None
        };
        if pad.is_none() && self.eat("#") {
            return self.eat("z").then_some(Item::Offset(Offset::Permissive));
        }

        let mut chars = self.0.chars();
        let spec = chars.next()?;
        self.0 = chars.as_str();
        let zero = |n| Item::Num(n, Pad::Zero);
        let space = |n| Item::Num(n, Pad::Space);
        let bare = |n| Item::Num(n, Pad::None);
        let item = match spec {
            'Y' => zero(Num::Year),
            'C' => zero(Num::YearDiv100),
            'y' => zero(Num::YearMod100),
            'G' => zero(Num::IsoYear),
            'g' => zero(Num::IsoYearMod100),
            'q' => bare(Num::Quarter),
            'm' => zero(Num::Month),
            'd' => zero(Num::Day),
            'e' => space(Num::Day),
            'U' => zero(Num::WeekFromSun),
            'W' => zero(Num::WeekFromMon),
            'V' => zero(Num::IsoWeek),
            'w' => bare(Num::WeekdayFromSun),
            'u' => bare(Num::WeekdayFromMon),
            'j' => zero(Num::Ordinal),
            'H' => zero(Num::Hour),
            'k' => space(Num::Hour),
            'I' => zero(Num::Hour12),
            'l' => space(Num::Hour12),
            'M' => zero(Num::Minute),
            'S' => zero(Num::Second),
            'f' => zero(Num::Nanosecond),
            's' => bare(Num::Timestamp),
            'B' => Item::MonthName { long: true },
            'b' | 'h' => Item::MonthName { long: false },
            'A' => Item::WeekdayName { long: true },
            'a' => Item::WeekdayName { long: false },
            'p' => Item::AmPm { upper: true },
            'P' => Item::AmPm { upper: false },
            'Z' => Item::ZoneName,
            'z' => Item::Offset(Offset::Plain),
            ':' if self.eat("::z") => Item::Offset(Offset::Hours),
            ':' if self.eat(":z") => Item::Offset(Offset::Seconds),
            ':' if self.eat("z") => Item::Offset(Offset::Colon),
            '.' if self.eat("f") => Item::Fraction,
            '.' => self.fixed_fraction(true)?,
            '3' | '6' | '9' if self.eat("f") => Item::FixedFraction {
                digits: spec as usize - '0' as usize,
                dot: false,
            },
            '+' => Item::Rfc3339,
            'D' | 'x' => Item::Sub("%m/%d/%y"),
            'F' => Item::Sub("%Y-%m-%d"),
            'v' => Item::Sub("%e-%b-%Y"),
            'R' => Item::Sub("%H:%M"),
            'T' | 'X' => Item::Sub("%H:%M:%S"),
            'r' => Item::Sub("%I:%M:%S %p"),
            'c' => Item::Sub("%a %b %e %H:%M:%S %Y"),
            't' => Item::Space("\t"),
            'n' => Item::Space("\n"),
            '%' => Item::Literal("%"),
            _ => return None,
        };
        // Padding applies to a single number only.
        match (pad, item) {
            (None, item) => Some(item),
            (Some(pad), Item::Num(num, _)) => Some(Item::Num(num, pad)),
            (Some(_), _) => None,
        }
    }

    fn fixed_fraction(&mut self, dot: bool) -> Option<Item<'f>> {
        let digits = [("3f", 3), ("6f", 6), ("9f", 9)]
            .into_iter()
            .find_map(|(text, digits)| self.eat(text).then_some(digits))?;
        Some(Item::FixedFraction { digits, dot })
    }
}

// ---- Formatting ----

/// Writes `utc` as the wall clock `offset` seconds east of UTC, under the
/// zone name `zone`. An unknown specifier is a `fmt::Error`.
pub(crate) fn write(
    w: &mut impl Write,
    utc: Instant,
    offset: i32,
    zone: &str,
    format: &str,
) -> fmt::Result {
    let local = utc.shift(offset);
    Writer {
        local,
        date: local.date(),
        offset,
        zone,
    }
    .write(w, format)
}

struct Writer<'z> {
    local: Instant,
    date: Date,
    offset: i32,
    zone: &'z str,
}

impl Writer<'_> {
    fn write(&self, w: &mut impl Write, format: &str) -> fmt::Result {
        for item in Items(format) {
            let nanos = self.local.nanos() % 1_000_000_000;
            match item.map_err(|()| fmt::Error)? {
                Item::Literal(s) | Item::Space(s) => w.write_str(s)?,
                Item::Num(num, pad) => self.number(w, num, pad)?,
                Item::MonthName { long } => {
                    w.write_str(name(MONTHS[self.date.month as usize - 1], long))?
                }
                Item::WeekdayName { long } => {
                    w.write_str(name(WEEKDAYS[self.date.weekday() as usize], long))?
                }
                Item::AmPm { upper } => w.write_str(match (self.local.hms().0 >= 12, upper) {
                    (false, true) => "AM",
                    (false, false) => "am",
                    (true, true) => "PM",
                    (true, false) => "pm",
                })?,
                Item::Fraction => match nanos {
                    0 => {}
                    n if n % 1_000_000 == 0 => write!(w, ".{:03}", n / 1_000_000)?,
                    n if n % 1_000 == 0 => write!(w, ".{:06}", n / 1_000)?,
                    n => write!(w, ".{n:09}")?,
                },
                Item::FixedFraction { digits, dot } => {
                    if dot {
                        w.write_char('.')?;
                    }
                    write!(w, "{:0digits$}", nanos / 10u32.pow(9 - digits as u32))?;
                }
                Item::ZoneName => w.write_str(self.zone)?,
                Item::Offset(style) => self.offset(w, style)?,
                Item::Rfc3339 => self.write(w, "%Y-%m-%dT%H:%M:%S%.f%:z")?,
                Item::Sub(format) => self.write(w, format)?,
            }
        }
        Ok(())
    }

    fn number(&self, w: &mut impl Write, num: Num, pad: Pad) -> fmt::Result {
        let date = self.date;
        let (hour, minute, second) = self.local.hms();
        let leap = self.local.nanos() >= 1_000_000_000;
        let (value, width) = match num {
            Num::Year => return write_year(w, date.year, pad),
            Num::IsoYear => return write_year(w, date.iso_week().0, pad),
            Num::YearDiv100 => (date.year.div_euclid(100) as i64, 2),
            Num::YearMod100 => (date.year.rem_euclid(100) as i64, 2),
            Num::IsoYearMod100 => (date.iso_week().0.rem_euclid(100) as i64, 2),
            Num::Quarter => (date.quarter() as i64, 1),
            Num::Month => (date.month as i64, 2),
            Num::Day => (date.day as i64, 2),
            Num::WeekFromSun => (date.week_from(0) as i64, 2),
            Num::WeekFromMon => (date.week_from(1) as i64, 2),
            Num::IsoWeek => (date.iso_week().1 as i64, 2),
            Num::WeekdayFromSun => (date.weekday() as i64, 1),
            Num::WeekdayFromMon => (days_since(date.weekday(), 1) as i64 + 1, 1),
            Num::Ordinal => (date.ordinal() as i64, 3),
            Num::Hour => (hour as i64, 2),
            Num::Hour12 => ((hour as i64 + 11) % 12 + 1, 2),
            Num::Minute => (minute as i64, 2),
            Num::Second => (second as i64 + leap as i64, 2),
            Num::Nanosecond => ((self.local.nanos() % 1_000_000_000) as i64, 9),
            Num::Timestamp => (self.local.unix_seconds() - self.offset as i64, 9),
        };
        match pad {
            Pad::None => write!(w, "{value}"),
            Pad::Zero => write!(w, "{value:0width$}"),
            Pad::Space => write!(w, "{value:width$}"),
        }
    }

    fn offset(&self, w: &mut impl Write, style: Offset) -> fmt::Result {
        let sign = if self.offset < 0 { '-' } else { '+' };
        let secs = self.offset.unsigned_abs();
        // Without a seconds field, round to the minute but never to 24:00.
        let mins = ((secs + 30) / 60).min(24 * 60 - 1);
        match style {
            Offset::Plain => write!(w, "{sign}{:02}{:02}", mins / 60, mins % 60),
            Offset::Colon => write!(w, "{sign}{:02}:{:02}", mins / 60, mins % 60),
            Offset::Seconds => write!(
                w,
                "{sign}{:02}:{:02}:{:02}",
                secs / 3_600,
                secs / 60 % 60,
                secs % 60
            ),
            Offset::Hours => write!(w, "{sign}{:02}", secs / 3_600),
            Offset::Permissive => Err(fmt::Error),
        }
    }
}

fn name(full: &'static str, long: bool) -> &'static str {
    if long { full } else { &full[..3] }
}

/// Four digits; years outside `0..=9999` carry a sign, as ISO 8601 asks.
fn write_year(w: &mut impl Write, year: i32, pad: Pad) -> fmt::Result {
    let signed = !(0..=9999).contains(&year);
    match (pad, signed) {
        (Pad::None, false) => write!(w, "{year}"),
        (Pad::None, true) => write!(w, "{year:+}"),
        (Pad::Zero, false) => write!(w, "{year:04}"),
        (Pad::Zero, true) => write!(w, "{year:+05}"),
        (Pad::Space, false) => write!(w, "{year:4}"),
        (Pad::Space, true) => write!(w, "{year:+5}"),
    }
}

// ---- Parsing ----

/// Why a set of fields did not resolve.
#[derive(Clone, Copy, PartialEq)]
enum Unresolved {
    /// Too few fields for a date or a time.
    Missing,
    /// Fields that contradict each other, or a value that does not exist.
    Invalid,
}

/// Parses `s` as a date and time, or as a date alone (midnight).
pub(crate) fn parse(s: &str, format: &str) -> Option<Instant> {
    let mut fields = Fields::default();
    if !fields.read(s, format)?.is_empty() {
        return None;
    }
    fields.instant().or_else(|| {
        let date = fields.date().ok()?;
        Instant::new(date, 0, 0, 0, 0)
    })
}

/// Parses `s` as a date and time only.
pub(crate) fn parse_datetime(s: &str, format: &str) -> Option<Instant> {
    let mut fields = Fields::default();
    fields
        .read(s, format)?
        .is_empty()
        .then(|| fields.instant())?
}

/// A year given whole, as century and two digits, or as two digits alone.
#[derive(Clone, Default)]
struct YearFields {
    full: Option<i32>,
    div_100: Option<i32>,
    mod_100: Option<i32>,
}

impl YearFields {
    fn resolve(&self) -> Result<Option<i32>, Unresolved> {
        match (self.full, self.div_100, self.mod_100) {
            (full, None, None) => Ok(full),
            (Some(_), _, _) if self.matches(self.full.unwrap_or(0)) => Ok(self.full),
            (Some(_), _, _) => Err(Unresolved::Invalid),
            (None, Some(q), Some(r)) => Ok(Some(q * 100 + r)),
            // Two digits alone: 1970 to 2069.
            (None, None, Some(r)) => Ok(Some(r + if r < 70 { 2000 } else { 1900 })),
            (None, Some(_), None) => Err(Unresolved::Missing),
        }
    }

    fn matches(&self, year: i32) -> bool {
        agrees(self.full, year)
            && (year >= 0 || (self.div_100.is_none() && self.mod_100.is_none()))
            && agrees(self.div_100, year / 100)
            && agrees(self.mod_100, year % 100)
    }
}

#[derive(Clone, Default)]
struct Fields {
    year: YearFields,
    iso_year: YearFields,
    quarter: Option<u32>,
    month: Option<u32>,
    day: Option<u32>,
    week_from_sun: Option<u32>,
    week_from_mon: Option<u32>,
    iso_week: Option<u32>,
    /// Sunday = 0.
    weekday: Option<u8>,
    ordinal: Option<u32>,
    pm: Option<bool>,
    /// 0 to 11.
    hour_12: Option<u32>,
    minute: Option<u32>,
    second: Option<u32>,
    nanos: Option<u32>,
    timestamp: Option<i64>,
    /// Read and checked for consistency, never applied: the result is the
    /// wall clock as written.
    offset: Option<i32>,
}

fn agrees<T: PartialEq>(field: Option<T>, value: T) -> bool {
    field.is_none_or(|f| f == value)
}

/// Sets a field; a second, different value is a contradiction.
fn set<T: PartialEq + Copy>(field: &mut Option<T>, value: T) -> Option<()> {
    if !agrees(*field, value) {
        return None;
    }
    *field = Some(value);
    Some(())
}

/// [`set`] for a number that has to lie in `range`.
fn set_in(
    field: &mut Option<u32>,
    value: i64,
    range: core::ops::RangeInclusive<i64>,
) -> Option<()> {
    if !range.contains(&value) {
        return None;
    }
    set(field, value as u32)
}

impl Fields {
    /// Matches `s` against `format` and returns what is left of it.
    fn read<'s>(&mut self, mut s: &'s str, format: &str) -> Option<&'s str> {
        for item in Items(format) {
            s = self.read_item(s, item.ok()?)?;
        }
        Some(s)
    }

    fn read_item<'s>(&mut self, s: &'s str, item: Item<'_>) -> Option<&'s str> {
        match item {
            Item::Literal(text) => s.strip_prefix(text),
            Item::Space(_) => Some(s.trim_start()),
            Item::Num(num, _) => self.read_number(s.trim_start(), num),
            Item::MonthName { long } => {
                let (index, rest) = read_name(s, &MONTHS, long)?;
                set(&mut self.month, index as u32 + 1)?;
                Some(rest)
            }
            Item::WeekdayName { long } => {
                let (index, rest) = read_name(s, &WEEKDAYS, long)?;
                set(&mut self.weekday, index as u8)?;
                Some(rest)
            }
            Item::AmPm { .. } => {
                let (text, rest) = s.split_at_checked(2)?;
                let pm = text.eq_ignore_ascii_case("pm");
                if !pm && !text.eq_ignore_ascii_case("am") {
                    return None;
                }
                set(&mut self.pm, pm)?;
                Some(rest)
            }
            Item::Fraction => match s.strip_prefix('.') {
                Some(s) => {
                    let (nanos, rest) = fraction(s)?;
                    set(&mut self.nanos, nanos)?;
                    Some(rest)
                }
                None => Some(s),
            },
            Item::FixedFraction { digits, dot } => {
                let s = match (dot, s.strip_prefix('.')) {
                    (true, None) => return Some(s),
                    (true, Some(rest)) => rest,
                    (false, _) => s,
                };
                let (value, rest) = number(s, digits, digits)?;
                set(&mut self.nanos, value as u32 * 10u32.pow(9 - digits as u32))?;
                Some(rest)
            }
            // Any one word: the name is not looked up.
            Item::ZoneName => Some(s.trim_start_matches(|c: char| !c.is_whitespace())),
            Item::Offset(style) => {
                let permissive = matches!(style, Offset::Permissive);
                let (offset, rest) = offset(s.trim_start(), permissive, permissive)?;
                set(&mut self.offset, offset)?;
                Some(rest)
            }
            Item::Rfc3339 => {
                let s = self.read(s, "%Y -%m -%d")?;
                let s = s.strip_prefix(['T', 't', ' '])?;
                let s = self.read(s, "%H :%M :%S%.f ")?;
                let (offset, rest) = match s.split_at_checked(3) {
                    Some((utc, rest)) if utc.eq_ignore_ascii_case("utc") => (0, rest),
                    _ => offset(s, true, false)?,
                };
                set(&mut self.offset, offset)?;
                Some(rest)
            }
            Item::Sub(format) => self.read(s, format),
        }
    }

    fn read_number<'s>(&mut self, s: &'s str, num: Num) -> Option<&'s str> {
        let width = match num {
            Num::Year | Num::IsoYear => {
                // A sign lifts the four-digit limit.
                let (year, rest) = if let Some(s) = s.strip_prefix('-') {
                    let (n, rest) = number(s, 1, usize::MAX)?;
                    (-n, rest)
                } else if let Some(s) = s.strip_prefix('+') {
                    number(s, 1, usize::MAX)?
                } else {
                    number(s, 1, 4)?
                };
                let fields = match num {
                    Num::Year => &mut self.year,
                    _ => &mut self.iso_year,
                };
                set(&mut fields.full, i32::try_from(year).ok()?)?;
                return Some(rest);
            }
            Num::Quarter | Num::WeekdayFromSun | Num::WeekdayFromMon => 1,
            Num::Ordinal => 3,
            Num::Nanosecond => 9,
            Num::Timestamp => usize::MAX,
            _ => 2,
        };
        let (n, rest) = number(s, 1, width)?;
        match num {
            Num::Year | Num::IsoYear => unreachable!("read above"),
            Num::YearDiv100 => set(&mut self.year.div_100, n as i32)?,
            Num::YearMod100 => set(&mut self.year.mod_100, n as i32)?,
            Num::IsoYearMod100 => set(&mut self.iso_year.mod_100, n as i32)?,
            Num::Quarter => set_in(&mut self.quarter, n, 1..=4)?,
            Num::Month => set_in(&mut self.month, n, 1..=12)?,
            Num::Day => set_in(&mut self.day, n, 1..=31)?,
            Num::WeekFromSun => set_in(&mut self.week_from_sun, n, 0..=53)?,
            Num::WeekFromMon => set_in(&mut self.week_from_mon, n, 0..=53)?,
            Num::IsoWeek => set_in(&mut self.iso_week, n, 1..=53)?,
            Num::WeekdayFromSun if n <= 6 => set(&mut self.weekday, n as u8)?,
            Num::WeekdayFromMon if (1..=7).contains(&n) => {
                set(&mut self.weekday, (n % 7) as u8)?;
            }
            Num::WeekdayFromSun | Num::WeekdayFromMon => return None,
            Num::Ordinal => set_in(&mut self.ordinal, n, 1..=366)?,
            Num::Hour => self.set_hour(n)?,
            Num::Hour12 if (1..=12).contains(&n) => set(&mut self.hour_12, n as u32 % 12)?,
            Num::Hour12 => return None,
            Num::Minute => set_in(&mut self.minute, n, 0..=59)?,
            Num::Second => set_in(&mut self.second, n, 0..=60)?,
            Num::Nanosecond => set_in(&mut self.nanos, n, 0..=999_999_999)?,
            Num::Timestamp => set(&mut self.timestamp, n)?,
        }
        Some(rest)
    }

    fn set_hour(&mut self, hour: i64) -> Option<()> {
        if hour > 23 {
            return None;
        }
        set(&mut self.pm, hour >= 12)?;
        set(&mut self.hour_12, hour as u32 % 12)
    }

    /// The date the fields give, when they give one and all agree on it.
    fn date(&self) -> Result<Date, Unresolved> {
        let year = self.year.resolve()?;
        let iso_year = self.iso_year.resolve()?;
        let date = match (year, self) {
            (
                Some(year),
                Fields {
                    month: Some(month),
                    day: Some(day),
                    ..
                },
            ) => Date::new(year, *month, *day),
            (
                Some(year),
                Fields {
                    ordinal: Some(ordinal),
                    ..
                },
            ) => Date::from_ordinal(year, *ordinal),
            (
                Some(year),
                Fields {
                    week_from_sun: Some(week),
                    weekday: Some(weekday),
                    ..
                },
            ) => week_date(year, *week, *weekday, 0),
            (
                Some(year),
                Fields {
                    week_from_mon: Some(week),
                    weekday: Some(weekday),
                    ..
                },
            ) => week_date(year, *week, *weekday, 1),
            (
                _,
                Fields {
                    iso_week: Some(week),
                    weekday: Some(weekday),
                    ..
                },
            ) => match iso_year {
                Some(year) => Date::from_iso_week(year, *week, *weekday),
                None => return Err(Unresolved::Missing),
            },
            _ => return Err(Unresolved::Missing),
        };
        date.filter(|date| self.agrees_with(*date))
            .ok_or(Unresolved::Invalid)
    }

    fn agrees_with(&self, date: Date) -> bool {
        let (iso_year, iso_week) = date.iso_week();
        self.year.matches(date.year)
            && self.iso_year.matches(iso_year)
            && agrees(self.quarter, date.quarter())
            && agrees(self.month, date.month as u32)
            && agrees(self.day, date.day as u32)
            && agrees(self.week_from_sun, date.week_from(0))
            && agrees(self.week_from_mon, date.week_from(1))
            && agrees(self.iso_week, iso_week)
            && agrees(self.weekday, date.weekday())
            && agrees(self.ordinal, date.ordinal())
    }

    /// Hour, minute, second, nanosecond. Seconds may be left out.
    fn time(&self) -> Result<(u32, u32, u32, u32), Unresolved> {
        let (Some(pm), Some(hour), Some(minute)) = (self.pm, self.hour_12, self.minute) else {
            return Err(Unresolved::Missing);
        };
        if self.nanos.is_some() && self.second.is_none() {
            return Err(Unresolved::Missing);
        }
        Ok((
            pm as u32 * 12 + hour,
            minute,
            self.second.unwrap_or(0),
            self.nanos.unwrap_or(0),
        ))
    }

    fn instant(&self) -> Option<Instant> {
        let (date, time) = (self.date(), self.time());
        if let (Ok(date), Ok((hour, minute, second, nanos))) = (date, time) {
            let instant = Instant::new(date, hour, minute, second, nanos)?;
            // `%s` beside a full date and time has to name the same second,
            // or the one after when that is a leap second.
            if let Some(given) = self.timestamp {
                let actual = instant.unix_seconds();
                if given != actual && !(second == 60 && given == actual + 1) {
                    return None;
                }
            }
            return Some(instant);
        }
        // Not enough fields: fill the rest in from `%s`.
        if date == Err(Unresolved::Invalid) {
            return None;
        }
        let mut filled = self.clone();
        let mut known = self.timestamp?;
        if self.second == Some(60) {
            match known.rem_euclid(60) {
                59 => {}
                0 => known -= 1,
                _ => return None,
            }
        } else {
            set(&mut filled.second, known.rem_euclid(60) as u32)?;
        }
        let date = Instant::from_unix(known, 0)?.date();
        let secs = known.rem_euclid(DAY);
        set(&mut filled.year.full, date.year)?;
        set(&mut filled.ordinal, date.ordinal())?;
        filled.set_hour(secs / 3_600)?;
        set(&mut filled.minute, (secs / 60 % 60) as u32)?;
        let (hour, minute, second, nanos) = filled.time().ok()?;
        Instant::new(filled.date().ok()?, hour, minute, second, nanos)
    }
}

/// The date of `weekday` in the `week`-th week of `year`, for weeks that
/// start on `first` (Sunday = 0).
fn week_date(year: i32, week: u32, weekday: u8, first: u8) -> Option<Date> {
    let jan1 = Date::new(year, 1, 1)?;
    let week1 = 1 + days_since(first, jan1.weekday()) as i32;
    let ordinal = week1 + (week as i32 - 1) * 7 + days_since(weekday, first) as i32;
    Date::from_ordinal(year, u32::try_from(ordinal).ok()?)
}

/// `min` to `max` ASCII digits.
fn number(s: &str, min: usize, max: usize) -> Option<(i64, &str)> {
    let bytes = s.as_bytes();
    let mut n = 0i64;
    let mut len = 0;
    while len < max && len < bytes.len() && bytes[len].is_ascii_digit() {
        n = n.checked_mul(10)?.checked_add((bytes[len] - b'0') as i64)?;
        len += 1;
    }
    (len >= min).then(|| (n, &s[len..]))
}

/// The digits after a decimal point as nanoseconds; past nine they are
/// dropped.
pub(crate) fn fraction(s: &str) -> Option<(u32, &str)> {
    let (n, rest) = number(s, 1, 9)?;
    let digits = (s.len() - rest.len()) as u32;
    Some((
        n as u32 * 10u32.pow(9 - digits),
        rest.trim_start_matches(|c: char| c.is_ascii_digit()),
    ))
}

/// A month or weekday name, in any case. The three-letter form is always
/// accepted; `long` also takes the rest of the name when it is there.
fn read_name<'s>(s: &'s str, names: &[&str], long: bool) -> Option<(usize, &'s str)> {
    let (short, rest) = s.split_at_checked(3)?;
    let index = names
        .iter()
        .position(|name| name[..3].eq_ignore_ascii_case(short))?;
    let tail = &names[index][3..];
    if long
        && let Some((text, after)) = rest.split_at_checked(tail.len())
        && text.eq_ignore_ascii_case(tail)
    {
        return Some((index, after));
    }
    Some((index, rest))
}

/// `±hh:mm` in seconds, with any run of colons and spaces, or none, between
/// the two.
fn offset(s: &str, zulu: bool, optional_minutes: bool) -> Option<(i32, &str)> {
    if zulu && let Some(rest) = s.strip_prefix(['Z', 'z']) {
        return Some((0, rest));
    }
    let (sign, s) = offset_sign(s)?;
    let (hours, s) = number(s, 2, 2)?;
    let s = s.trim_start_matches(|c: char| c == ':' || c.is_whitespace());
    if optional_minutes && s.is_empty() {
        return Some((sign * hours as i32 * 3_600, s));
    }
    let (minutes, s) = number(s, 2, 2)?;
    (minutes < 60).then_some((sign * (hours * 3_600 + minutes * 60) as i32, s))
}

/// `+`, `-` or U+2212 MINUS SIGN.
pub(crate) fn offset_sign(s: &str) -> Option<(i32, &str)> {
    if let Some(rest) = s.strip_prefix('+') {
        return Some((1, rest));
    }
    s.strip_prefix(['-', '\u{2212}']).map(|rest| (-1, rest))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(s: &str) -> Instant {
        parse_datetime(s, "%Y-%m-%dT%H:%M:%S%.f").unwrap()
    }

    fn render(instant: Instant, offset: i32, zone: &str, format: &str) -> Option<String> {
        let mut out = String::new();
        write(&mut out, instant, offset, zone, format).ok()?;
        Some(out)
    }

    // Expected values below were produced by chrono 0.4.46.

    #[test]
    fn every_specifier_formats() {
        let t = at("2024-03-05T15:04:09.120");
        for (format, want) in [
            ("%Y %C %y %q", "2024 20 24 1"),
            ("%m %b %B %h", "03 Mar March Mar"),
            ("%d %e %-d %_d %0e", "05  5 5  5 05"),
            ("%a %A %w %u", "Tue Tuesday 2 2"),
            ("%U %W %G %g %V", "09 10 2024 24 10"),
            ("%j %-j %_j", "065 65  65"),
            ("%D %x %F %v", "03/05/24 03/05/24 2024-03-05  5-Mar-2024"),
            ("%H %k %I %l %P %p", "15 15 03  3 pm PM"),
            ("%M %S %f", "04 09 120000000"),
            ("%.f %.3f %.6f %.9f", ".120 .120 .120000 .120000000"),
            ("%3f %6f %9f", "120 120000 120000000"),
            ("%R %T %X %r", "15:04 15:04:09 15:04:09 03:04:09 PM"),
            ("%Z %z %:z %::z %:::z", "UTC +0000 +00:00 +00:00:00 +00"),
            ("%c", "Tue Mar  5 15:04:09 2024"),
            ("%+", "2024-03-05T15:04:09.120+00:00"),
            ("%s", "1709651049"),
            ("%t|%n|%%", "\t|\n|%"),
            ("at %H h", "at 15 h"),
        ] {
            assert_eq!(
                render(t, 0, "UTC", format).as_deref(),
                Some(want),
                "{format}"
            );
        }
    }

    #[test]
    fn offsets_shift_the_wall_clock_only() {
        let t = at("2024-07-15T23:30:00");
        assert_eq!(
            render(t, 19_800, "IST", "%F %R %Z %z %s").unwrap(),
            "2024-07-16 05:00 IST +0530 1721086200"
        );
        assert_eq!(
            render(t, -(4 * 3_600 + 56 * 60 + 2), "LMT", "%z %:z %::z %:::z").unwrap(),
            "-0456 -04:56 -04:56:02 -04"
        );
    }

    #[test]
    fn unknown_specifiers_are_errors() {
        let t = at("2024-03-05T15:04:09");
        for bad in [
            "%Q", "abc%", "%", "%-", "%-D", "%-b", "%#Y", "%:", "%.4f", "%3", "%é",
        ] {
            assert_eq!(render(t, 0, "UTC", bad), None, "{bad}");
            assert_eq!(parse("2024", bad), None, "{bad}");
        }
        // Parse only.
        assert_eq!(render(t, 0, "UTC", "%#z"), None);
        assert!(parse("2024-03-05 +05", "%F %#z").is_some());
    }

    #[test]
    fn dates_parse_from_any_sufficient_fields() {
        let want = Some(at("2024-03-05T00:00:00"));
        for (s, format) in [
            ("2024-03-05", "%Y-%m-%d"),
            ("2024-3-5", "%Y-%m-%d"),
            ("5 MARCH 2024", "%d %B %Y"),
            ("5 mar 2024", "%d %B %Y"),
            ("Tuesday, 05 Mar 24", "%A, %d %b %y"),
            ("2024 065", "%Y %j"),
            ("2024-W10-2", "%G-W%V-%u"),
            ("2024 09 2", "%Y %U %w"),
            ("20 24 03 05", "%C %y %m %d"),
            // The hour alone is no time: the date wins.
            ("2024-03-05 10", "%Y-%m-%d %H"),
            ("1709596800", "%s"),
        ] {
            assert_eq!(parse(s, format), want, "{s} / {format}");
        }
    }

    #[test]
    fn contradictions_and_leftovers_are_rejected() {
        for (s, format) in [
            ("Monday 2024-03-05", "%A %Y-%m-%d"),
            ("2024-03-05 2025", "%Y-%m-%d %Y"),
            ("2024-02-30", "%Y-%m-%d"),
            ("2024-03-05x", "%Y-%m-%d"),
            ("03-05", "%m-%d"),
            ("2024-03-05 25:00", "%Y-%m-%d %H:%M"),
            ("2024-03-05 13 PM", "%Y-%m-%d %I %p"),
        ] {
            assert_eq!(parse(s, format), None, "{s} / {format}");
        }
    }
}
