// ABOUTME: Reads a quota refusal's own words: why the account is out, and when it says it answers again
// ABOUTME: A date that cannot be read is unknown, never a guess
//
// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 dravr.ai

//! What an account's refusal says about the account.
//!
//! A quota refusal ([`ErrorKind::RateLimit`](crate::types::ErrorKind)) covers
//! two situations a caller treats differently. A 429 for requests per minute
//! is over in seconds. An account that is *out* — its prepaid credit spent,
//! its monthly spend limit reached, its subscription window used up — refuses
//! every call for hours or weeks, and often says until when.
//!
//! [`AccountRefusal::read`] tells the second from the first and keeps the
//! instant the vendor stated. The wordings read are the ones vendors sent:
//!
//! | Wording | Reason | Reset |
//! |---|---|---|
//! | `Your credit balance is too low to access the Anthropic API` | [`RefusalReason::SpentCredit`] | never stated |
//! | `You will regain access on 2026-12-01 at 00:00 UTC` | [`RefusalReason::SpendLimit`] | stated |
//! | `You've hit your weekly limit · resets Nov 30, 12am (UTC)` | [`RefusalReason::UsageWindow`] | stated, without a year |
//! | `You've hit your weekly limit · resets 4pm (UTC)` | [`RefusalReason::UsageWindow`] | stated, without a day |
//!
//! The short forms name the next such instant, so the missing day or year is
//! taken from the caller's `now`; an hour reached within the last hour is the
//! one just reached, not tomorrow's. Nothing else is inferred: another time
//! zone, an impossible date or an instant already past is an unknown reset.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::quota::{days_from_civil, iso8601_to_system_time};
use crate::types::{anthropic_reports_spend_limit, anthropic_reports_spent_credit};

/// The longest an account is passed over on a stated reset before it is asked
/// again.
///
/// A limit can be raised, or credit added, before the date the vendor named.
/// One refusal a day is what finding that out costs.
pub const MAX_STATED_COOLDOWN: Duration = Duration::from_hours(24);

/// The shortest cooldown a stated reset gives, so a reset seconds away does
/// not turn into a burst of refusals around the instant.
const MIN_STATED_COOLDOWN: Duration = Duration::from_mins(1);

/// The furthest ahead a stated reset is believed. Every window a vendor sells
/// is a month or shorter, so a later instant is a misread date.
const MAX_AHEAD: Duration = Duration::from_hours(40 * 24);

const SECS_PER_DAY: i64 = 86_400;

/// How long after an hour-only reset that hour still means the one just
/// reached. A weekly reset that is really tomorrow's, 23 to 24 hours ahead,
/// then reads as unknown: that costs a few early refusals, where taking an hour
/// just reached for tomorrow's would cost the account a day.
const JUST_REACHED_SECS: i64 = 3_600;

/// Why an account refuses every call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum RefusalReason {
    /// The prepaid credit is spent. The refusal never says when it returns.
    SpentCredit,
    /// The spend limit set on the organization or workspace is reached.
    SpendLimit,
    /// A subscription's session or weekly window is used up.
    UsageWindow,
}

impl RefusalReason {
    /// Stable identifier, for logs and stored rows.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SpentCredit => "spent_credit",
            Self::SpendLimit => "spend_limit",
            Self::UsageWindow => "usage_window",
        }
    }
}

/// An account that is out, as its own refusal describes it.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct AccountRefusal {
    /// Why the account refuses.
    pub reason: RefusalReason,
    /// When the vendor said it answers again; `None` when it did not say, or
    /// said it in a form this module does not read.
    pub resets_at: Option<SystemTime>,
}

impl AccountRefusal {
    /// Read `message`, the text of a refusal received at `now`.
    ///
    /// `None` when the message does not say the account is out: a
    /// requests-per-minute 429, or a limit on one model, which leaves the
    /// account answering for the others. Meant for the message of an error
    /// already classified as a quota refusal.
    #[must_use]
    pub fn read(message: &str, now: SystemTime) -> Option<Self> {
        let lower = message.to_ascii_lowercase();
        let reason = if reports_spent_credit(&lower) {
            RefusalReason::SpentCredit
        } else if reports_spend_limit(&lower) {
            RefusalReason::SpendLimit
        } else if reports_used_window(&lower) {
            RefusalReason::UsageWindow
        } else {
            return None;
        };
        Some(Self {
            reason,
            resets_at: stated_reset(&lower, now),
        })
    }

    /// How long to pass the account over from `now`: until the stated reset,
    /// but never shorter than a minute nor longer than [`MAX_STATED_COOLDOWN`],
    /// and `unstated` when the refusal named none or it is already past.
    #[must_use]
    pub fn cooldown(&self, now: SystemTime, unstated: Duration) -> Duration {
        self.resets_at
            .and_then(|at| at.duration_since(now).ok())
            .map_or(unstated, |left| {
                left.clamp(MIN_STATED_COOLDOWN, MAX_STATED_COOLDOWN)
            })
    }
}

/// Whether `lower` says the prepaid credit is spent: Anthropic's API, this
/// crate's own 402 classification, or Claude Code's usage credits.
fn reports_spent_credit(lower: &str) -> bool {
    anthropic_reports_spent_credit(lower)
        || lower.contains("credit balance exhausted")
        || lower.contains("out of usage credits")
}

/// Whether `lower` says a spend limit is reached, on the API or as Claude Code
/// words it ("You've hit your monthly spend limit").
fn reports_spend_limit(lower: &str) -> bool {
    anthropic_reports_spend_limit(lower)
        || lower.contains("spend limit reached")
        || hit_limit(lower).is_some_and(|which| which.contains("spend"))
}

/// Whether `lower` is a subscription saying its window is used up. A limit on
/// one model leaves the others answering, and a request rate is over in
/// seconds: neither is an account that is out. So only a limit worded with
/// nothing but the account and its window counts, and one that names anything
/// else, such as a model released after this list, does not.
fn reports_used_window(lower: &str) -> bool {
    const THE_ACCOUNT: [&str; 10] = [
        "account",
        "org's",
        "organization's",
        "session",
        "5-hour",
        "hourly",
        "daily",
        "weekly",
        "monthly",
        "usage",
    ];
    lower.contains("usage limit reached")
        || hit_limit(lower)
            .is_some_and(|which| which.split_whitespace().all(|w| THE_ACCOUNT.contains(&w)))
}

/// Which limit `lower` says was hit: `weekly` in "hit your weekly limit".
fn hit_limit(lower: &str) -> Option<&str> {
    let (_, rest) = lower.split_once("hit your ")?;
    rest.split_once("limit").map(|(which, _)| which)
}

/// The reset instant `lower` states, when it is one this module reads, is
/// still ahead of `now` and is no further than [`MAX_AHEAD`].
fn stated_reset(lower: &str, now: SystemTime) -> Option<SystemTime> {
    let at = regain_access_instant(lower).or_else(|| resets_instant(lower, now))?;
    let ahead = at.duration_since(now).ok()?;
    (!ahead.is_zero() && ahead <= MAX_AHEAD).then_some(at)
}

/// `regain access on 2026-12-01 at 00:00 utc`
fn regain_access_instant(lower: &str) -> Option<SystemTime> {
    let (_, rest) = lower.split_once("regain access on ")?;
    let (date, rest) = rest.split_once(" at ")?;
    let (time, _) = rest.split_once(" utc")?;
    let mut parts = date.splitn(3, '-').map(str::parse::<i64>);
    let (year, month, day) = (
        parts.next()?.ok()?,
        parts.next()?.ok()?,
        parts.next()?.ok()?,
    );
    day_number(year, month, day)?;
    iso8601_to_system_time(&format!("{date}T{time}:00Z")).ok()
}

/// `resets 4pm (utc)`, `resets nov 30, 12am (utc)`, `resets nov 30 at 12am
/// (utc)` or, outside the current year, `resets jan 2, 2027, 12am (utc)`
fn resets_instant(lower: &str, now: SystemTime) -> Option<SystemTime> {
    let (_, rest) = lower.split_once("resets ")?;
    let (stated, _) = rest.split_once(" (utc)")?;
    let now_secs = i64::try_from(now.duration_since(UNIX_EPOCH).ok()?.as_secs()).ok()?;
    let today = now_secs.div_euclid(SECS_PER_DAY);

    let dated = stated
        .rsplit_once(" at ")
        .or_else(|| stated.rsplit_once(", "));
    let epoch = if let Some((date, clock)) = dated {
        let (date, year) = match date.split_once(", ") {
            Some((date, year)) => (date, Some(year.parse::<i64>().ok()?)),
            None => (date, None),
        };
        let (month, day) = date.split_once(' ')?;
        let (month, day) = (month_number(month)?, day.parse::<i64>().ok()?);
        // Without a year, a month already behind us is next year's.
        let (this_year, this_month, _) = civil_from_days(today);
        let year = year.unwrap_or(if month < this_month {
            this_year + 1
        } else {
            this_year
        });
        day_number(year, month, day)? * SECS_PER_DAY + clock_seconds(clock)?
    } else {
        let at = today * SECS_PER_DAY + clock_seconds(stated)?;
        match now_secs - at {
            // Still ahead today.
            ..0 => at,
            // Just reached: the same text repeated by a clock behind ours,
            // not tomorrow's reset. Unknown, so the account is asked soon.
            0..=JUST_REACHED_SECS => return None,
            _ => at + SECS_PER_DAY,
        }
    };
    Some(UNIX_EPOCH + Duration::from_secs(u64::try_from(epoch).ok()?))
}

/// `12am`, `4pm` or `4:30pm` as seconds into the day.
fn clock_seconds(clock: &str) -> Option<i64> {
    let (digits, afternoon) = match (clock.strip_suffix("am"), clock.strip_suffix("pm")) {
        (Some(digits), _) => (digits, false),
        (None, Some(digits)) => (digits, true),
        (None, None) => return None,
    };
    let (hour, minute) = digits.split_once(':').unwrap_or((digits, "0"));
    let (hour, minute): (i64, i64) = (hour.parse().ok()?, minute.parse().ok()?);
    if !(1..=12).contains(&hour) || !(0..=59).contains(&minute) {
        return None;
    }
    let hour = hour % 12 + if afternoon { 12 } else { 0 };
    Some(hour * 3_600 + minute * 60)
}

fn month_number(name: &str) -> Option<i64> {
    const MONTHS: [&str; 12] = [
        "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
    ];
    let position = MONTHS.iter().position(|month| *month == name)?;
    i64::try_from(position + 1).ok()
}

/// Days since 1970-01-01 for a date that exists; `None` for a 31 February.
fn day_number(year: i64, month: i64, day: i64) -> Option<i64> {
    if !(1970..=9999).contains(&year) || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    let days = days_from_civil(year, month, day);
    (civil_from_days(days) == (year, month, day)).then_some(days)
}

/// The civil date of a day number, the inverse of [`days_from_civil`]
/// (Howard Hinnant's `civil_from_days`).
const fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + if month <= 2 { 1 } else { 0 };
    (year, month, day)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPENT: &str = "anthropic: credit balance exhausted: invalid_request_error - Your credit balance is too low to access the Anthropic API. Please go to Plans & Billing to upgrade or purchase credits.";
    const CAPPED: &str = "anthropic: spend limit reached: invalid_request_error - You have reached your specified API usage limits. You will regain access on 2026-12-01 at 00:00 UTC.";

    fn at(raw: &str) -> SystemTime {
        iso8601_to_system_time(raw).expect("a valid test instant") // Safe: test fixture
    }

    fn reset_of(message: &str, now: &str) -> Option<SystemTime> {
        AccountRefusal::read(message, at(now))
            .expect("the message says the account is out") // Safe: test assertion
            .resets_at
    }

    #[test]
    fn a_spent_credit_states_no_reset() {
        let refusal = AccountRefusal::read(SPENT, at("2026-12-16T17:02:53Z"));
        assert_eq!(
            refusal,
            Some(AccountRefusal {
                reason: RefusalReason::SpentCredit,
                resets_at: None
            })
        );
    }

    #[test]
    fn a_spend_limit_keeps_the_date_it_names() {
        let now = at("2026-11-26T23:12:06Z");
        let refusal = AccountRefusal::read(CAPPED, now).expect("a spend limit"); // Safe: test assertion
        assert_eq!(refusal.reason, RefusalReason::SpendLimit);
        assert_eq!(refusal.resets_at, Some(at("2026-12-01T00:00:00Z")));
    }

    #[test]
    fn a_weekly_limit_names_a_day_or_only_an_hour() {
        let dated = "You've hit your weekly limit · resets Nov 27, 4pm (UTC)";
        assert_eq!(
            reset_of(dated, "2026-11-25T10:00:00Z"),
            Some(at("2026-11-27T16:00:00Z"))
        );
        let later_today = "You've hit your weekly limit · resets 4pm (UTC)";
        assert_eq!(
            reset_of(later_today, "2026-11-27T10:00:00Z"),
            Some(at("2026-11-27T16:00:00Z"))
        );
        let midnight = "You've hit your weekly limit · resets 12am (UTC)";
        assert_eq!(
            reset_of(midnight, "2026-11-29T10:00:00Z"),
            Some(at("2026-11-30T00:00:00Z"))
        );
        let half_past = "You've hit your session limit · resets 12:30pm (UTC)";
        assert_eq!(
            reset_of(half_past, "2026-11-29T10:00:00Z"),
            Some(at("2026-11-29T12:30:00Z"))
        );
    }

    #[test]
    fn a_december_refusal_naming_january_means_the_next_year() {
        let message = "You've hit your weekly limit · resets Jan 2, 12am (UTC)";
        assert_eq!(
            reset_of(message, "2026-12-30T10:00:00Z"),
            Some(at("2027-01-02T00:00:00Z"))
        );
    }

    #[test]
    fn a_date_is_read_in_each_form_claude_code_prints() {
        for (message, expected) in [
            (
                "You've hit your weekly limit · resets Jan 2, 2027, 12am (UTC)",
                "2027-01-02T00:00:00Z",
            ),
            (
                "You've hit your weekly limit · resets Jan 2, 2027 at 12am (UTC)",
                "2027-01-02T00:00:00Z",
            ),
            (
                "You've hit your weekly limit · resets Dec 31 at 7:30pm (UTC)",
                "2026-12-31T19:30:00Z",
            ),
        ] {
            assert_eq!(
                reset_of(message, "2026-12-30T10:00:00Z"),
                Some(at(expected)),
                "{message}"
            );
        }
    }

    /// The first refusal's window ends exactly at the hour it named, so the
    /// account is asked again there; the same text a second later must not
    /// cost it another day.
    #[test]
    fn an_hour_just_reached_is_not_tomorrows() {
        let message = "You've hit your 5-hour limit · resets 4pm (UTC)";
        for now in [
            "2026-12-16T16:00:00Z",
            "2026-12-16T16:00:05Z",
            "2026-12-16T17:00:00Z",
        ] {
            assert_eq!(reset_of(message, now), None, "at {now}");
        }
        assert_eq!(
            reset_of(message, "2026-12-16T17:00:01Z"),
            Some(at("2026-12-17T16:00:00Z"))
        );
    }

    #[test]
    fn each_wording_gets_its_reason() {
        let reason = |message: &str| {
            AccountRefusal::read(message, at("2026-12-16T10:00:00Z")).map(|r| r.reason)
        };
        for spent in [
            "openrouter: credit balance exhausted: Insufficient credits",
            "You're out of usage credits",
        ] {
            assert_eq!(reason(spent), Some(RefusalReason::SpentCredit), "{spent}");
        }
        for capped in [
            "You've hit your monthly spend limit",
            "spend limit reached · resets 5pm (UTC)",
            "You've hit your org's monthly spend limit · your 5-hour limit resets 5:40pm (UTC)",
        ] {
            assert_eq!(reason(capped), Some(RefusalReason::SpendLimit), "{capped}");
        }
        for window in [
            "You've hit your limit · resets 5pm (UTC)",
            "You've hit your session limit",
            "You've hit your 5-hour limit · resets 4pm (UTC)",
            "You've hit your org's monthly usage limit",
            "Claude AI usage limit reached",
        ] {
            assert_eq!(reason(window), Some(RefusalReason::UsageWindow), "{window}");
        }
        for not_out in [
            "You've hit your Fable limit · resets 6pm (UTC)",
            "You've hit your weekly Opus limit · resets 6pm (UTC)",
            "You've hit your weekly Novella limit · resets 6pm (UTC)",
            "You've hit your rate limit of 50 requests per minute",
        ] {
            assert_eq!(reason(not_out), None, "{not_out}");
        }
    }

    #[test]
    fn a_date_that_cannot_be_believed_is_unknown() {
        for (message, now) in [
            // Already past: the vendor's clock and ours disagree.
            (CAPPED, "2026-12-01T00:00:00Z"),
            // Further than any window runs.
            (CAPPED, "2026-09-01T00:00:00Z"),
            (
                "You've hit your weekly limit · resets Feb 31, 12am (UTC)",
                "2026-02-20T00:00:00Z",
            ),
            (
                "You've hit your weekly limit · resets 13pm (UTC)",
                "2026-11-29T10:00:00Z",
            ),
            (
                "You've hit your weekly limit · resets 4pm (America/Toronto)",
                "2026-11-29T10:00:00Z",
            ),
            ("You've hit your weekly limit", "2026-11-29T10:00:00Z"),
            (
                "You have reached your specified API usage limits. You will regain access on soon at 00:00 UTC.",
                "2026-11-29T10:00:00Z",
            ),
            (
                "You have reached your specified API usage limits. You will regain access on 99999999999999999-01-01 at 00:00 UTC.",
                "2026-11-29T10:00:00Z",
            ),
        ] {
            assert_eq!(reset_of(message, now), None, "{message} at {now}");
        }
    }

    #[test]
    fn a_per_minute_limit_is_not_an_account_that_is_out() {
        let message = "anthropic: rate_limit_error - This request would exceed your organization's rate limit of 50 requests per minute";
        assert_eq!(
            AccountRefusal::read(message, at("2026-12-16T17:02:53Z")),
            None
        );
    }

    #[test]
    fn the_cooldown_runs_to_the_stated_reset_within_its_bounds() {
        let quarter_hour = Duration::from_mins(15);
        let now = at("2026-11-29T22:00:00Z");
        let until = |raw: &str| AccountRefusal {
            reason: RefusalReason::SpendLimit,
            resets_at: Some(at(raw)),
        };
        assert_eq!(
            until("2026-11-30T00:00:00Z").cooldown(now, quarter_hour),
            Duration::from_hours(2)
        );
        assert_eq!(
            until("2026-12-20T00:00:00Z").cooldown(now, quarter_hour),
            MAX_STATED_COOLDOWN
        );
        assert_eq!(
            until("2026-11-29T22:00:05Z").cooldown(now, quarter_hour),
            MIN_STATED_COOLDOWN
        );
        let unstated = AccountRefusal {
            reason: RefusalReason::SpentCredit,
            resets_at: None,
        };
        assert_eq!(unstated.cooldown(now, quarter_hour), quarter_hour);
    }

    #[test]
    fn civil_dates_round_trip() {
        for day in (-200_000..200_000).step_by(37) {
            let (year, month, date) = civil_from_days(day);
            assert_eq!(days_from_civil(year, month, date), day);
        }
    }
}
