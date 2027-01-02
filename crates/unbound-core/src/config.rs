//! Runtime configuration schema shared between the desktop builder and PSP runtime.

use crate::crc32::crc32;

pub const CONFIG_MAGIC: [u8; 4] = *b"UCFG";
pub const CONFIG_VERSION: u8 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum DisplayMode {
    Integer240x160 = 0,
    Aspect408x272 = 1,
    WideFit480x272 = 2,
    SmartWide282x160 = 3,
}

impl DisplayMode {
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Integer240x160,
            1 => Self::Aspect408x272,
            2 => Self::WideFit480x272,
            _ => Self::SmartWide282x160,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Integer240x160 => "Integer 240x160",
            Self::Aspect408x272 => "Aspect 408x272",
            Self::WideFit480x272 => "Wide Fit 480x272",
            Self::SmartWide282x160 => "Smart Wide 282x160",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ClockProfile {
    Mhz222 = 0,
    Mhz266 = 1,
    Mhz333 = 2,
}

impl ClockProfile {
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Mhz222,
            1 => Self::Mhz266,
            _ => Self::Mhz333,
        }
    }

    pub fn clocks_mhz(self) -> (i32, i32, i32) {
        match self {
            Self::Mhz222 => (222, 222, 111),
            Self::Mhz266 => (266, 266, 133),
            Self::Mhz333 => (333, 333, 166),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TurboSpeed {
    X2 = 0,
    X3 = 1,
}

impl TurboSpeed {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::X3,
            _ => Self::X2,
        }
    }

    pub fn multiplier(self) -> u32 {
        match self {
            Self::X2 => 2,
            Self::X3 => 3,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum FramePace {
    /// Targets 60 FPS with adaptive frameskip (down to 20 FPS floor) so gameplay & audio stay 100% speed.
    Auto60 = 0,
    /// Fixed 30 FPS video (renders 1 of every 2 GBA frames; halves PPU/GE load, full 60 Hz logic/audio).
    Steady30 = 1,
    /// Fixed 20 FPS video (renders 1 of every 3 GBA frames; cuts PPU/GE load by 67%, full 60 Hz logic/audio).
    Perf20 = 2,
}

impl FramePace {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Steady30,
            2 => Self::Perf20,
            _ => Self::Auto60,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto60 => "Auto 60->20 FPS",
            Self::Steady30 => "Steady 30 FPS",
            Self::Perf20 => "Perf 20 FPS",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuntimeConfig {
    pub display_mode: DisplayMode,
    pub bilinear_filter: bool,
    pub swap_ab: bool,
    pub turbo_speed: TurboSpeed,
    pub clock_profile: ClockProfile,
    pub frame_pace: FramePace,
    pub use_media_engine: bool,
    pub use_vme_audio: bool,
    pub unlock_4mb_vram: bool,
    pub use_mips_dynarec: bool,
    pub show_hud: bool,
    pub psp_button_prompts: bool,
    pub active_save_slot: u8,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            display_mode: DisplayMode::Aspect408x272,
            bilinear_filter: true,
            swap_ab: false,
            turbo_speed: TurboSpeed::X2,
            clock_profile: ClockProfile::Mhz333,
            frame_pace: FramePace::Auto60,
            use_media_engine: true,
            use_vme_audio: true,
            unlock_4mb_vram: true,
            use_mips_dynarec: true,
            show_hud: false,
            psp_button_prompts: true,
            active_save_slot: 1,
        }
    }
}

impl RuntimeConfig {
    pub const SERIALIZED_LEN: usize = 32;

    pub fn sanitized(mut self) -> Self {
        self.active_save_slot = self.active_save_slot.clamp(1, 3);
        self
    }

    pub fn to_bytes(&self) -> [u8; Self::SERIALIZED_LEN] {
        let cfg = self.sanitized();
        let mut out = [0u8; Self::SERIALIZED_LEN];
        out[0..4].copy_from_slice(&CONFIG_MAGIC);
        out[4] = CONFIG_VERSION;
        out[5] = cfg.display_mode as u8;
        out[6] = cfg.clock_profile as u8;
        out[7] = cfg.turbo_speed as u8;
        out[8] = cfg.active_save_slot;
        out[9] = cfg.frame_pace as u8;
        let mut flags = 0u16;
        if cfg.bilinear_filter {
            flags |= 1 << 0;
        }
        if cfg.swap_ab {
            flags |= 1 << 1;
        }
        if cfg.use_media_engine {
            flags |= 1 << 2;
        }
        if cfg.use_vme_audio {
            flags |= 1 << 3;
        }
        if cfg.unlock_4mb_vram {
            flags |= 1 << 4;
        }
        if cfg.use_mips_dynarec {
            flags |= 1 << 5;
        }
        if cfg.show_hud {
            flags |= 1 << 6;
        }
        if cfg.psp_button_prompts {
            flags |= 1 << 7;
        }
        out[10..12].copy_from_slice(&flags.to_le_bytes());
        let sum = crc32(&out[0..28]);
        out[28..32].copy_from_slice(&sum.to_le_bytes());
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < Self::SERIALIZED_LEN {
            return None;
        }
        if bytes[0..4] != CONFIG_MAGIC || bytes[4] != CONFIG_VERSION {
            return None;
        }
        let expected = u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]);
        if crc32(&bytes[0..28]) != expected {
            return None;
        }
        let flags = u16::from_le_bytes([bytes[10], bytes[11]]);
        Some(
            Self {
                display_mode: DisplayMode::from_u8(bytes[5]),
                clock_profile: ClockProfile::from_u8(bytes[6]),
                turbo_speed: TurboSpeed::from_u8(bytes[7]),
                active_save_slot: bytes[8],
                frame_pace: FramePace::from_u8(bytes[9]),
                bilinear_filter: (flags & (1 << 0)) != 0,
                swap_ab: (flags & (1 << 1)) != 0,
                use_media_engine: (flags & (1 << 2)) != 0,
                use_vme_audio: (flags & (1 << 3)) != 0,
                unlock_4mb_vram: (flags & (1 << 4)) != 0,
                use_mips_dynarec: (flags & (1 << 5)) != 0,
                show_hud: (flags & (1 << 6)) != 0,
                psp_button_prompts: (flags & (1 << 7)) != 0,
            }
            .sanitized(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_round_trips_and_rejects_corruption() {
        let cfg = RuntimeConfig {
            display_mode: DisplayMode::Aspect408x272,
            bilinear_filter: false,
            swap_ab: true,
            turbo_speed: TurboSpeed::X3,
            clock_profile: ClockProfile::Mhz222,
            frame_pace: FramePace::Perf20,
            use_media_engine: true,
            use_vme_audio: false,
            unlock_4mb_vram: true,
            use_mips_dynarec: true,
            show_hud: true,
            psp_button_prompts: true,
            active_save_slot: 3,
        };
        let mut bytes = cfg.to_bytes();
        assert_eq!(&bytes[0..4], b"UCFG");
        assert_eq!(RuntimeConfig::from_bytes(&bytes), Some(cfg));

        bytes[10] ^= 0xFF;
        assert_eq!(RuntimeConfig::from_bytes(&bytes), None);
    }

    #[test]
    fn config_clamps_invalid_save_slot_to_valid_range() {
        let cfg = RuntimeConfig {
            active_save_slot: 9,
            ..RuntimeConfig::default()
        };
        let bytes = cfg.to_bytes();
        let decoded = RuntimeConfig::from_bytes(&bytes).expect("valid bytes");
        assert!(matches!(decoded.active_save_slot, 1..=3));
    }
}
