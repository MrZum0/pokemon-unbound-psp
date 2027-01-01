//! Bridges Sony PSP hardware RTC (`psp::rtc::Tick`) to GBA Seiko S-3511A GPIO RTC.

use psp::rtc::{self, Tick};
use unbound_core::gba::rtc::RtcDateTime;

pub fn current_psp_rtc() -> RtcDateTime {
    if let Ok(tick) = Tick::now() {
        if let Ok(dt) = tick.to_datetime() {
            let year = dt.year().saturating_sub(2000).min(99) as u8;
            let dow = rtc::day_of_week(dt.year() as i32, dt.month() as i32, dt.day() as i32)
                .clamp(0, 6) as u8;
            return RtcDateTime {
                year,
                month: (dt.month() as u8).clamp(1, 12),
                day: (dt.day() as u8).clamp(1, 31),
                day_of_week: dow,
                hour: (dt.hour() as u8).min(23),
                minute: (dt.minute() as u8).min(59),
                second: (dt.second() as u8).min(59),
            };
        }
    }
    RtcDateTime::default()
}
