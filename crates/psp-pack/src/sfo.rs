//! Pure-Rust Sony PSP PARAM.SFO encoder and decoder (including MEMSIZE=1 for 64MB Slim+ RAM).

use std::collections::BTreeMap;
use thiserror::Error;

const SFO_MAGIC: [u8; 4] = *b"\0PSF";
const SFO_VERSION: u32 = 0x0000_0101;
const FMT_UTF8: u16 = 0x0204;
const FMT_U32: u16 = 0x0404;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum SfoError {
    #[error("PARAM.SFO buffer too small")]
    TooSmall,
    #[error("invalid PARAM.SFO magic (expected \\0PSF)")]
    BadMagic,
    #[error("PARAM.SFO table offset out of bounds")]
    OutOfBounds,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SfoValue {
    Utf8(String),
    U32(u32),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SfoBuilder {
    pub title: String,
    pub disc_id: String,
    pub disc_version: String,
    pub psp_system_ver: String,
    pub enable_64mb_ram: bool,
}

impl Default for SfoBuilder {
    fn default() -> Self {
        Self {
            title: "Pokemon Unbound PSP".to_string(),
            disc_id: "UNBD00001".to_string(),
            disc_version: "1.00".to_string(),
            psp_system_ver: "6.60".to_string(),
            enable_64mb_ram: true,
        }
    }
}

fn align4(v: usize) -> usize {
    (v + 3) & !3
}

impl SfoBuilder {
    pub fn build(&self) -> Vec<u8> {
        let mut entries: BTreeMap<&'static str, (SfoValue, usize)> = BTreeMap::new();
        entries.insert("BOOTABLE", (SfoValue::U32(1), 4));
        entries.insert("CATEGORY", (SfoValue::Utf8("MG".to_string()), 4));
        entries.insert("DISC_ID", (SfoValue::Utf8(self.disc_id.clone()), 16));
        entries.insert(
            "DISC_VERSION",
            (SfoValue::Utf8(self.disc_version.clone()), 8),
        );
        if self.enable_64mb_ram {
            // Unlocks the extended 64MB main RAM partition on PSP-2000/3000/Go/Street
            entries.insert("MEMSIZE", (SfoValue::U32(1), 4));
        }
        entries.insert("PARENTAL_LEVEL", (SfoValue::U32(1), 4));
        entries.insert(
            "PSP_SYSTEM_VER",
            (SfoValue::Utf8(self.psp_system_ver.clone()), 8),
        );
        entries.insert("REGION", (SfoValue::U32(0x8000), 4));
        entries.insert("TITLE", (SfoValue::Utf8(self.title.clone()), 128));

        let entry_count = entries.len();
        let key_table_offset = 20 + entry_count * 16;

        let mut key_table = Vec::new();
        let mut data_table = Vec::new();
        let mut index_entries = Vec::with_capacity(entry_count * 16);

        for (key, (val, min_max_len)) in &entries {
            let key_offset = key_table.len() as u16;
            key_table.extend_from_slice(key.as_bytes());
            key_table.push(0);

            let data_offset = data_table.len() as u32;
            let (fmt, data_len, data_max_len) = match val {
                SfoValue::Utf8(s) => {
                    let mut bytes = s.as_bytes().to_vec();
                    bytes.push(0);
                    let len = bytes.len();
                    let max_len = align4(len.max(*min_max_len));
                    data_table.extend_from_slice(&bytes);
                    data_table.resize(data_table.len() + (max_len - len), 0);
                    (FMT_UTF8, len as u32, max_len as u32)
                }
                SfoValue::U32(n) => {
                    data_table.extend_from_slice(&n.to_le_bytes());
                    (FMT_U32, 4u32, 4u32)
                }
            };

            index_entries.extend_from_slice(&key_offset.to_le_bytes());
            index_entries.extend_from_slice(&fmt.to_le_bytes());
            index_entries.extend_from_slice(&data_len.to_le_bytes());
            index_entries.extend_from_slice(&data_max_len.to_le_bytes());
            index_entries.extend_from_slice(&data_offset.to_le_bytes());
        }

        while key_table.len() % 4 != 0 {
            key_table.push(0);
        }
        let data_table_offset = key_table_offset + key_table.len();

        let mut out = Vec::with_capacity(data_table_offset + data_table.len());
        out.extend_from_slice(&SFO_MAGIC);
        out.extend_from_slice(&SFO_VERSION.to_le_bytes());
        out.extend_from_slice(&(key_table_offset as u32).to_le_bytes());
        out.extend_from_slice(&(data_table_offset as u32).to_le_bytes());
        out.extend_from_slice(&(entry_count as u32).to_le_bytes());
        out.extend_from_slice(&index_entries);
        out.extend_from_slice(&key_table);
        out.extend_from_slice(&data_table);
        out
    }
}

fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

pub fn parse_sfo(bytes: &[u8]) -> Result<BTreeMap<String, SfoValue>, SfoError> {
    if bytes.len() < 20 {
        return Err(SfoError::TooSmall);
    }
    if bytes[0..4] != SFO_MAGIC {
        return Err(SfoError::BadMagic);
    }

    let key_table_offset = read_u32_le(bytes, 8) as usize;
    let data_table_offset = read_u32_le(bytes, 12) as usize;
    let entry_count = read_u32_le(bytes, 16) as usize;

    let index_end = 20usize
        .checked_add(entry_count.checked_mul(16).ok_or(SfoError::OutOfBounds)?)
        .ok_or(SfoError::OutOfBounds)?;
    if index_end > bytes.len() || key_table_offset > bytes.len() || data_table_offset > bytes.len()
    {
        return Err(SfoError::OutOfBounds);
    }

    let mut map = BTreeMap::new();
    for i in 0..entry_count {
        let base = 20 + i * 16;
        let key_off = read_u16_le(bytes, base) as usize;
        let fmt = read_u16_le(bytes, base + 2);
        let data_len = read_u32_le(bytes, base + 4) as usize;
        let data_off = read_u32_le(bytes, base + 12) as usize;

        let kstart = key_table_offset
            .checked_add(key_off)
            .ok_or(SfoError::OutOfBounds)?;
        if kstart >= bytes.len() {
            return Err(SfoError::OutOfBounds);
        }
        let kend = bytes[kstart..]
            .iter()
            .position(|&b| b == 0)
            .map(|p| kstart + p)
            .ok_or(SfoError::OutOfBounds)?;
        let key = String::from_utf8_lossy(&bytes[kstart..kend]).to_string();

        let dstart = data_table_offset
            .checked_add(data_off)
            .ok_or(SfoError::OutOfBounds)?;
        let dend = dstart.checked_add(data_len).ok_or(SfoError::OutOfBounds)?;
        if dend > bytes.len() {
            return Err(SfoError::OutOfBounds);
        }

        let value = match fmt {
            FMT_U32 if data_len >= 4 => SfoValue::U32(read_u32_le(bytes, dstart)),
            _ => {
                let raw = &bytes[dstart..dend];
                let nul = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
                SfoValue::Utf8(String::from_utf8_lossy(&raw[..nul]).to_string())
            }
        };
        map.insert(key, value);
    }

    Ok(map)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_and_decodes_param_sfo_with_memsize_64mb_flag() {
        let sfo = SfoBuilder::default().build();
        assert_eq!(&sfo[0..4], b"\0PSF");

        let parsed = parse_sfo(&sfo).expect("parse encoded sfo");
        assert_eq!(
            parsed.get("TITLE"),
            Some(&SfoValue::Utf8("Pokemon Unbound PSP".to_string()))
        );
        assert_eq!(
            parsed.get("CATEGORY"),
            Some(&SfoValue::Utf8("MG".to_string()))
        );
        assert_eq!(parsed.get("BOOTABLE"), Some(&SfoValue::U32(1)));
        assert_eq!(parsed.get("MEMSIZE"), Some(&SfoValue::U32(1)));
        assert_eq!(
            parsed.get("DISC_ID"),
            Some(&SfoValue::Utf8("UNBD00001".to_string()))
        );
    }

    #[test]
    fn omits_memsize_when_64mb_flag_disabled() {
        let sfo = SfoBuilder {
            enable_64mb_ram: false,
            ..Default::default()
        }
        .build();
        let parsed = parse_sfo(&sfo).expect("parse sfo");
        assert!(!parsed.contains_key("MEMSIZE"));
    }
}
