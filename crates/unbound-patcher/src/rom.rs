//! GBA ROM header parser, FireRed 1.0 Squirrels validator, ZIP patch extractor, and Unbound detector.

use sha1::{Digest, Sha1};
use std::io::{Cursor, Read};
use thiserror::Error;

pub const FIRERED_10_SQUIRRELS_SHA1: &str = "41cb23d8dccc8ebd7c649cd8fbb58eeace6e2fdc";
pub const FIRERED_10_SQUIRRELS_CRC32: u32 = 0xDD88_761C;
pub const FIRERED_11_SHA1: &str = "dd5945db9b930750cb39d00c84da8571feebf417";

#[derive(Debug, Error, PartialEq, Eq)]
pub enum RomError {
    #[error("ROM is too small ({0} bytes) to contain a valid GBA header")]
    TooSmall(usize),
    #[error("invalid GBA header fixed marker at 0xB2 (expected 0x96, got {0:#04x})")]
    InvalidFixedMarker(u8),
    #[error("invalid GBA header checksum (expected {expected:#04x}, got {actual:#04x})")]
    InvalidHeaderChecksum { expected: u8, actual: u8 },
    #[error("no .ups patch file found inside ZIP archive")]
    NoUpsInZip,
    #[error("failed to read ZIP archive: {0}")]
    ZipError(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RomKind {
    FireRed10Squirrels,
    FireRed11Unsupported,
    PokemonUnboundPatched,
    OtherFireRedBase,
    OtherGbaRom,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GbaRomInfo {
    pub title: String,
    pub game_code: [u8; 4],
    pub maker_code: [u8; 2],
    pub version: u8,
    pub size: usize,
    pub sha1_hex: String,
    pub crc32: u32,
    pub kind: RomKind,
    pub has_flash_1m_marker: bool,
    pub has_rtc_gpio: bool,
    pub is_cfru_unbound: bool,
}

pub fn compute_gba_header_checksum(header: &[u8]) -> u8 {
    let mut sum = 0u8;
    for &b in &header[0xA0..0xBD] {
        sum = sum.wrapping_sub(b);
    }
    sum.wrapping_sub(0x19)
}

fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() || needle.len() > haystack.len() {
        return false;
    }
    haystack.windows(needle.len()).any(|w| w == needle)
}

fn sha1_hex_lower(data: &[u8]) -> String {
    let digest = Sha1::digest(data);
    let mut out = String::with_capacity(40);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

pub fn inspect_gba_rom(rom: &[u8]) -> Result<GbaRomInfo, RomError> {
    if rom.len() < 0xC0 {
        return Err(RomError::TooSmall(rom.len()));
    }
    if rom[0xB2] != 0x96 {
        return Err(RomError::InvalidFixedMarker(rom[0xB2]));
    }
    let actual_chk = compute_gba_header_checksum(rom);
    let expected_chk = rom[0xBD];
    if actual_chk != expected_chk {
        return Err(RomError::InvalidHeaderChecksum {
            expected: expected_chk,
            actual: actual_chk,
        });
    }

    let title_raw = &rom[0xA0..0xAC];
    let title_end = title_raw
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(title_raw.len());
    let title = String::from_utf8_lossy(&title_raw[..title_end])
        .trim()
        .to_string();

    let mut game_code = [0u8; 4];
    game_code.copy_from_slice(&rom[0xAC..0xB0]);
    let mut maker_code = [0u8; 2];
    maker_code.copy_from_slice(&rom[0xB0..0xB2]);
    let version = rom[0xBC];

    let crc32 = crc32fast::hash(rom);
    let sha1_hex = sha1_hex_lower(rom);

    let has_flash_1m_marker = contains_subslice(rom, b"FLASH1M_V");
    let has_unbound_marker = contains_subslice(rom, b"Pokemon Unbound")
        || contains_subslice(rom, b"POKEMON UNBOUND")
        || contains_subslice(rom, b"UNBOUND")
        || contains_subslice(rom, b"Borrius")
        || contains_subslice(rom, b"CFRU");

    let is_cfru_unbound = rom.len() >= 32 * 1024 * 1024
        && (game_code == *b"BPRE" || game_code == *b"UNBD")
        && (has_unbound_marker || sha1_hex != FIRERED_10_SQUIRRELS_SHA1);

    let has_rtc_gpio = is_cfru_unbound
        || contains_subslice(rom, b"SIIRTC_V")
        || (rom.len() >= 0xC8 && (rom[0xC4] != 0 || rom[0xC6] != 0 || rom[0xC8] != 0));

    let kind = if sha1_hex == FIRERED_10_SQUIRRELS_SHA1 {
        RomKind::FireRed10Squirrels
    } else if sha1_hex == FIRERED_11_SHA1 {
        RomKind::FireRed11Unsupported
    } else if is_cfru_unbound {
        RomKind::PokemonUnboundPatched
    } else if game_code == *b"BPRE" {
        RomKind::OtherFireRedBase
    } else {
        RomKind::OtherGbaRom
    };

    Ok(GbaRomInfo {
        title,
        game_code,
        maker_code,
        version,
        size: rom.len(),
        sha1_hex,
        crc32,
        kind,
        has_flash_1m_marker,
        has_rtc_gpio,
        is_cfru_unbound,
    })
}

pub fn extract_ups_from_zip(zip_bytes: &[u8]) -> Result<(String, Vec<u8>), RomError> {
    let cursor = Cursor::new(zip_bytes);
    let mut archive =
        zip::ZipArchive::new(cursor).map_err(|e| RomError::ZipError(e.to_string()))?;

    for idx in 0..archive.len() {
        let mut entry = archive
            .by_index(idx)
            .map_err(|e| RomError::ZipError(e.to_string()))?;
        let name = entry.name().to_string();
        if !entry.is_dir() && name.to_ascii_lowercase().ends_with(".ups") {
            let mut data = Vec::with_capacity(entry.size() as usize);
            entry
                .read_to_end(&mut data)
                .map_err(|e| RomError::ZipError(e.to_string()))?;
            return Ok((name, data));
        }
    }

    Err(RomError::NoUpsInZip)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn make_synthetic_gba_rom(
        title: &str,
        code: [u8; 4],
        size: usize,
        markers: &[&[u8]],
    ) -> Vec<u8> {
        let mut rom = vec![0u8; size];
        rom[0..4].copy_from_slice(&0xEA00_002Eu32.to_le_bytes());
        let tb = title.as_bytes();
        let len = tb.len().min(12);
        rom[0xA0..0xA0 + len].copy_from_slice(&tb[..len]);
        rom[0xAC..0xB0].copy_from_slice(&code);
        rom[0xB0..0xB2].copy_from_slice(b"01");
        rom[0xB2] = 0x96;
        rom[0xBD] = compute_gba_header_checksum(&rom);

        let mut offset = 0x1000;
        for m in markers {
            if offset + m.len() <= rom.len() {
                rom[offset..offset + m.len()].copy_from_slice(m);
                offset += m.len() + 64;
            }
        }
        rom
    }

    #[test]
    fn validates_synthetic_unbound_rom_markers_and_header() {
        let rom = make_synthetic_gba_rom(
            "POKEMON FIRE",
            *b"BPRE",
            32 * 1024 * 1024,
            &[b"FLASH1M_V103", b"Pokemon Unbound", b"Borrius"],
        );
        let info = inspect_gba_rom(&rom).expect("valid synthetic ROM");
        assert_eq!(info.game_code, *b"BPRE");
        assert_eq!(info.kind, RomKind::PokemonUnboundPatched);
        assert!(info.has_flash_1m_marker);
        assert!(info.is_cfru_unbound);
        assert!(info.has_rtc_gpio);
    }

    #[test]
    fn rejects_corrupted_gba_header_checksum() {
        let mut rom = make_synthetic_gba_rom("POKEMON FIRE", *b"BPRE", 0x2000, &[]);
        rom[0xBD] ^= 0x55;
        assert!(matches!(
            inspect_gba_rom(&rom),
            Err(RomError::InvalidHeaderChecksum { .. })
        ));
    }

    #[test]
    fn extracts_ups_file_from_zip_archive() {
        let mut cursor = std::io::Cursor::new(Vec::new());
        {
            let mut zw = zip::ZipWriter::new(&mut cursor);
            let opts = zip::write::SimpleFileOptions::default();
            zw.start_file("README.txt", opts).unwrap();
            zw.write_all(b"Pokemon Unbound").unwrap();
            zw.start_file("Pokemon Unbound Official Patch.ups", opts)
                .unwrap();
            zw.write_all(b"UPS1TESTPAYLOAD").unwrap();
            zw.finish().unwrap();
        }
        let (name, bytes) = extract_ups_from_zip(&cursor.into_inner()).expect("extract ups");
        assert!(name.ends_with(".ups"));
        assert_eq!(bytes, b"UPS1TESTPAYLOAD");
    }
}
