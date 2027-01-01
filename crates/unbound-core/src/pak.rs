//! Cache-line aligned UNBOUND.PAK container shared between builder and PSP runtime.

use crate::config::RuntimeConfig;
use crate::crc32::crc32;
use alloc::vec::Vec;

pub const PAK_MAGIC: [u8; 4] = *b"UBPK";
pub const PAK_VERSION: u32 = 1;
pub const PSP_CACHE_LINE: usize = 64;
pub const PAK_HEADER_SIZE: usize = 128;

pub const PAK_FLAG_HAS_RTC: u32 = 1 << 0;
pub const PAK_FLAG_FLASH_1M: u32 = 1 << 1;
pub const PAK_FLAG_IS_UNBOUND_CFRU: u32 = 1 << 2;
pub const PAK_FLAG_HAS_BLOCK_HINTS: u32 = 1 << 3;
pub const PAK_FLAG_PSP_BUTTON_PROMPTS: u32 = 1 << 4;
pub const KEYPAD_TILES_OFFSET_NONE: u32 = u32::MAX;

pub const HINT_FLAG_THUMB: u32 = 1 << 0;
pub const HINT_FLAG_ARM: u32 = 1 << 1;
pub const HINT_FLAG_ENTRY: u32 = 1 << 2;
pub const HINT_FLAG_LOOP: u32 = 1 << 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockHint {
    pub addr: u32,
    pub flags: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PakHeader {
    pub version: u32,
    pub flags: u32,
    pub rom_size: u32,
    pub rom_crc32: u32,
    pub hint_count: u32,
    pub hints_offset: u32,
    pub rom_offset: u32,
    pub title: [u8; 16],
    pub game_code: [u8; 4],
    pub default_config: RuntimeConfig,
    pub keypad_tiles_offset: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PakError {
    TooSmall,
    BadMagic,
    UnsupportedVersion(u32),
    InvalidConfig,
    OutOfBounds,
    ChecksumMismatch { expected: u32, actual: u32 },
}

#[inline]
const fn align_up(value: usize, align: usize) -> usize {
    (value + align - 1) & !(align - 1)
}

pub fn build_pak(
    title: &str,
    game_code: [u8; 4],
    flags: u32,
    default_config: RuntimeConfig,
    hints: &[BlockHint],
    rom: &[u8],
) -> Vec<u8> {
    build_pak_with_keypad_offset(
        title,
        game_code,
        flags,
        default_config,
        KEYPAD_TILES_OFFSET_NONE,
        hints,
        rom,
    )
}

pub fn build_pak_with_keypad_offset(
    title: &str,
    game_code: [u8; 4],
    flags: u32,
    default_config: RuntimeConfig,
    keypad_tiles_offset: u32,
    hints: &[BlockHint],
    rom: &[u8],
) -> Vec<u8> {
    let hints_offset = align_up(PAK_HEADER_SIZE, PSP_CACHE_LINE);
    let hints_bytes = hints.len() * 8;
    let rom_offset = align_up(hints_offset + hints_bytes, PSP_CACHE_LINE);
    let total_size = rom_offset + rom.len();

    let mut out = Vec::with_capacity(total_size);
    out.resize(rom_offset, 0u8);

    let mut title_buf = [0u8; 16];
    let title_bytes = title.as_bytes();
    let copy_len = title_bytes.len().min(16);
    title_buf[..copy_len].copy_from_slice(&title_bytes[..copy_len]);

    let rom_crc = crc32(rom);
    let cfg_bytes = default_config.to_bytes();

    // Header layout (128 bytes total, padded to 64-byte PSP cache line)
    out[0..4].copy_from_slice(&PAK_MAGIC);
    out[4..8].copy_from_slice(&PAK_VERSION.to_le_bytes());
    out[8..12].copy_from_slice(&flags.to_le_bytes());
    out[12..16].copy_from_slice(&(rom.len() as u32).to_le_bytes());
    out[16..20].copy_from_slice(&rom_crc.to_le_bytes());
    out[20..24].copy_from_slice(&(hints.len() as u32).to_le_bytes());
    out[24..28].copy_from_slice(&(hints_offset as u32).to_le_bytes());
    out[28..32].copy_from_slice(&(rom_offset as u32).to_le_bytes());
    out[32..48].copy_from_slice(&title_buf);
    out[48..52].copy_from_slice(&game_code);
    out[52..84].copy_from_slice(&cfg_bytes);
    out[84..88].copy_from_slice(&keypad_tiles_offset.to_le_bytes());

    let header_crc = crc32(&out[0..124]);
    out[124..128].copy_from_slice(&header_crc.to_le_bytes());

    for (i, hint) in hints.iter().enumerate() {
        let base = hints_offset + i * 8;
        out[base..base + 4].copy_from_slice(&hint.addr.to_le_bytes());
        out[base + 4..base + 8].copy_from_slice(&hint.flags.to_le_bytes());
    }

    out.extend_from_slice(rom);
    out
}

fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

pub fn parse_pak_header(bytes: &[u8]) -> Result<PakHeader, PakError> {
    if bytes.len() < PAK_HEADER_SIZE {
        return Err(PakError::TooSmall);
    }
    if bytes[0..4] != PAK_MAGIC {
        return Err(PakError::BadMagic);
    }
    let expected_hcrc = read_u32_le(bytes, 124);
    let actual_hcrc = crc32(&bytes[0..124]);
    if expected_hcrc != actual_hcrc {
        return Err(PakError::ChecksumMismatch {
            expected: expected_hcrc,
            actual: actual_hcrc,
        });
    }
    let version = read_u32_le(bytes, 4);
    if version != PAK_VERSION {
        return Err(PakError::UnsupportedVersion(version));
    }
    let flags = read_u32_le(bytes, 8);
    let rom_size = read_u32_le(bytes, 12);
    let rom_crc32 = read_u32_le(bytes, 16);
    let hint_count = read_u32_le(bytes, 20);
    let hints_offset = read_u32_le(bytes, 24);
    let rom_offset = read_u32_le(bytes, 28);

    let mut title = [0u8; 16];
    title.copy_from_slice(&bytes[32..48]);
    let mut game_code = [0u8; 4];
    game_code.copy_from_slice(&bytes[48..52]);
    let default_config =
        RuntimeConfig::from_bytes(&bytes[52..84]).ok_or(PakError::InvalidConfig)?;
    let keypad_tiles_offset = read_u32_le(bytes, 84);

    Ok(PakHeader {
        version,
        flags,
        rom_size,
        rom_crc32,
        hint_count,
        hints_offset,
        rom_offset,
        title,
        game_code,
        default_config,
        keypad_tiles_offset,
    })
}

pub fn extract_pak_hints(bytes: &[u8], header: &PakHeader) -> Result<Vec<BlockHint>, PakError> {
    let start = header.hints_offset as usize;
    let count = header.hint_count as usize;
    let end = start
        .checked_add(count.checked_mul(8).ok_or(PakError::OutOfBounds)?)
        .ok_or(PakError::OutOfBounds)?;
    if end > bytes.len() {
        return Err(PakError::OutOfBounds);
    }
    let mut hints = Vec::with_capacity(count);
    for i in 0..count {
        let base = start + i * 8;
        hints.push(BlockHint {
            addr: read_u32_le(bytes, base),
            flags: read_u32_le(bytes, base + 4),
        });
    }
    Ok(hints)
}

pub fn extract_pak_rom<'a>(
    bytes: &'a [u8],
    header: &PakHeader,
    verify_crc: bool,
) -> Result<&'a [u8], PakError> {
    let start = header.rom_offset as usize;
    let end = start
        .checked_add(header.rom_size as usize)
        .ok_or(PakError::OutOfBounds)?;
    if end > bytes.len() {
        return Err(PakError::OutOfBounds);
    }
    let rom = &bytes[start..end];
    if verify_crc {
        let actual = crc32(rom);
        if actual != header.rom_crc32 {
            return Err(PakError::ChecksumMismatch {
                expected: header.rom_crc32,
                actual,
            });
        }
    }
    Ok(rom)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pak_round_trips_with_64_byte_alignment_and_crc_check() {
        let rom = alloc::vec![0xABu8; 4096];
        let hints = [
            BlockHint {
                addr: 0x0800_0000,
                flags: HINT_FLAG_ARM | HINT_FLAG_ENTRY,
            },
            BlockHint {
                addr: 0x0800_0200,
                flags: HINT_FLAG_THUMB | HINT_FLAG_LOOP,
            },
        ];
        let cfg = RuntimeConfig::default();
        let pak = build_pak(
            "POKEMON UNBOUND",
            *b"BPRE",
            PAK_FLAG_HAS_RTC
                | PAK_FLAG_FLASH_1M
                | PAK_FLAG_IS_UNBOUND_CFRU
                | PAK_FLAG_HAS_BLOCK_HINTS,
            cfg,
            &hints,
            &rom,
        );

        let hdr = parse_pak_header(&pak).expect("valid pak header");
        assert_eq!(hdr.version, PAK_VERSION);
        assert_eq!(hdr.rom_size, 4096);
        assert_eq!(hdr.hint_count, 2);
        assert_eq!(hdr.hints_offset as usize % PSP_CACHE_LINE, 0);
        assert_eq!(hdr.rom_offset as usize % PSP_CACHE_LINE, 0);
        assert_eq!(hdr.game_code, *b"BPRE");
        assert_eq!(hdr.default_config, cfg);

        let parsed_hints = extract_pak_hints(&pak, &hdr).expect("hints");
        assert_eq!(parsed_hints, hints);

        let parsed_rom = extract_pak_rom(&pak, &hdr, true).expect("rom verified");
        assert_eq!(parsed_rom, rom.as_slice());

        let mut bad_pak = pak.clone();
        bad_pak[hdr.rom_offset as usize + 17] ^= 0x01;
        assert!(matches!(
            extract_pak_rom(&bad_pak, &hdr, true),
            Err(PakError::ChecksumMismatch { .. })
        ));
    }
}
