//! Pure-Rust Sony PSP EBOOT.PBP packer and parser.

use thiserror::Error;

pub const PBP_MAGIC: [u8; 4] = *b"\0PBP";
const PBP_VERSION: u32 = 0x0001_0000;
const PBP_HEADER_LEN: usize = 40;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum PbpError {
    #[error("PBP buffer too small (must be at least 40 bytes)")]
    TooSmall,
    #[error("invalid PBP magic (expected \\0PBP)")]
    BadMagic,
    #[error("invalid or non-monotonic PBP section offsets")]
    InvalidOffsets,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PbpSections {
    pub param_sfo: Vec<u8>,
    pub icon0_png: Vec<u8>,
    pub icon1_pmf: Vec<u8>,
    pub pic0_png: Vec<u8>,
    pub pic1_png: Vec<u8>,
    pub snd0_at3: Vec<u8>,
    pub data_psp: Vec<u8>,
    pub data_psar: Vec<u8>,
}

impl PbpSections {
    pub fn pack(&self) -> Vec<u8> {
        let slices: [&[u8]; 8] = [
            &self.param_sfo,
            &self.icon0_png,
            &self.icon1_pmf,
            &self.pic0_png,
            &self.pic1_png,
            &self.snd0_at3,
            &self.data_psp,
            &self.data_psar,
        ];

        let mut offsets = [0u32; 8];
        let mut cursor = PBP_HEADER_LEN;
        for (i, s) in slices.iter().enumerate() {
            offsets[i] = cursor as u32;
            cursor += s.len();
        }

        let mut out = Vec::with_capacity(cursor);
        out.extend_from_slice(&PBP_MAGIC);
        out.extend_from_slice(&PBP_VERSION.to_le_bytes());
        for off in offsets {
            out.extend_from_slice(&off.to_le_bytes());
        }
        for s in slices {
            out.extend_from_slice(s);
        }
        out
    }

    pub fn unpack(bytes: &[u8]) -> Result<Self, PbpError> {
        if bytes.len() < PBP_HEADER_LEN {
            return Err(PbpError::TooSmall);
        }
        if bytes[0..4] != PBP_MAGIC {
            return Err(PbpError::BadMagic);
        }

        let mut offsets = [0usize; 9];
        for (i, slot) in offsets.iter_mut().enumerate().take(8) {
            let base = 8 + i * 4;
            *slot = u32::from_le_bytes([
                bytes[base],
                bytes[base + 1],
                bytes[base + 2],
                bytes[base + 3],
            ]) as usize;
        }
        offsets[8] = bytes.len();

        if offsets[0] < PBP_HEADER_LEN {
            return Err(PbpError::InvalidOffsets);
        }
        for i in 0..8 {
            if offsets[i] > offsets[i + 1] || offsets[i + 1] > bytes.len() {
                return Err(PbpError::InvalidOffsets);
            }
        }

        Ok(Self {
            param_sfo: bytes[offsets[0]..offsets[1]].to_vec(),
            icon0_png: bytes[offsets[1]..offsets[2]].to_vec(),
            icon1_pmf: bytes[offsets[2]..offsets[3]].to_vec(),
            pic0_png: bytes[offsets[3]..offsets[4]].to_vec(),
            pic1_png: bytes[offsets[4]..offsets[5]].to_vec(),
            snd0_at3: bytes[offsets[5]..offsets[6]].to_vec(),
            data_psp: bytes[offsets[6]..offsets[7]].to_vec(),
            data_psar: bytes[offsets[7]..offsets[8]].to_vec(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packs_and_unpacks_all_8_eboot_pbp_sections() {
        let sections = PbpSections {
            param_sfo: b"\0PSFdummy".to_vec(),
            icon0_png: b"\x89PNGicon0".to_vec(),
            icon1_pmf: Vec::new(),
            pic0_png: Vec::new(),
            pic1_png: b"\x89PNGpic1data".to_vec(),
            snd0_at3: b"RIFFat3".to_vec(),
            data_psp: b"\x7fELFfakeprxpayload".to_vec(),
            data_psar: Vec::new(),
        };

        let packed = sections.pack();
        assert_eq!(&packed[0..4], b"\0PBP");
        let unpacked = PbpSections::unpack(&packed).expect("unpack pbp");
        assert_eq!(unpacked, sections);
    }
}
