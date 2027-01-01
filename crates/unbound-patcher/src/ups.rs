//! Spec-compliant UPS1 binary patch decoder, verifier, and encoder.

use thiserror::Error;

const UPS_MAGIC: &[u8; 4] = b"UPS1";
const UPS_TRAILER_LEN: usize = 12;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum UpsError {
    #[error("UPS patch is too small or truncated")]
    Truncated,
    #[error("invalid UPS magic header (expected 'UPS1')")]
    InvalidMagic,
    #[error("UPS patch file CRC32 mismatch (expected {expected:#010x}, got {actual:#010x})")]
    PatchCrcMismatch { expected: u32, actual: u32 },
    #[error("base ROM size mismatch (patch expects {expected} bytes, got {actual} bytes)")]
    InputSizeMismatch { expected: usize, actual: usize },
    #[error("base ROM CRC32 mismatch (patch expects {expected:#010x}, got {actual:#010x})")]
    InputCrcMismatch { expected: u32, actual: u32 },
    #[error("patched ROM CRC32 mismatch (expected {expected:#010x}, got {actual:#010x})")]
    OutputCrcMismatch { expected: u32, actual: u32 },
    #[error("UPS patch writes past declared output size")]
    OutOfBounds,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpsMetadata {
    pub input_size: usize,
    pub output_size: usize,
    pub input_crc32: u32,
    pub output_crc32: u32,
    pub patch_crc32: u32,
}

fn write_vluint(out: &mut Vec<u8>, mut value: u64) {
    loop {
        let byte = (value & 0x7F) as u8;
        value >>= 7;
        if value == 0 {
            out.push(0x80 | byte);
            break;
        }
        out.push(byte);
        value -= 1;
    }
}

fn read_vluint(buf: &[u8], pos: &mut usize) -> Result<usize, UpsError> {
    let mut data: u64 = 0;
    let mut shift: u64 = 1;
    loop {
        let x = *buf.get(*pos).ok_or(UpsError::Truncated)?;
        *pos += 1;
        let term = ((x & 0x7F) as u64)
            .checked_mul(shift)
            .ok_or(UpsError::OutOfBounds)?;
        data = data.checked_add(term).ok_or(UpsError::OutOfBounds)?;
        if (x & 0x80) != 0 {
            break;
        }
        shift = shift.checked_shl(7).ok_or(UpsError::OutOfBounds)?;
        data = data.checked_add(shift).ok_or(UpsError::OutOfBounds)?;
    }
    usize::try_from(data).map_err(|_| UpsError::OutOfBounds)
}

fn read_u32_le(buf: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        buf[offset],
        buf[offset + 1],
        buf[offset + 2],
        buf[offset + 3],
    ])
}

/// Encodes a standard UPS1 binary patch transforming `source` into `target`.
pub fn create_ups(source: &[u8], target: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(UPS_MAGIC);
    write_vluint(&mut out, source.len() as u64);
    write_vluint(&mut out, target.len() as u64);

    let max_len = source.len().max(target.len());
    let mut cursor = 0usize;
    while cursor < max_len {
        let mut i = cursor;
        while i < max_len {
            let s = source.get(i).copied().unwrap_or(0);
            let t = target.get(i).copied().unwrap_or(0);
            if s != t {
                break;
            }
            i += 1;
        }
        if i >= max_len {
            break;
        }
        write_vluint(&mut out, (i - cursor) as u64);
        while i < max_len {
            let s = source.get(i).copied().unwrap_or(0);
            let t = target.get(i).copied().unwrap_or(0);
            let diff = s ^ t;
            if diff == 0 {
                break;
            }
            out.push(diff);
            i += 1;
        }
        out.push(0x00);
        cursor = i + 1;
    }

    let in_crc = crc32fast::hash(source);
    let out_crc = crc32fast::hash(target);
    out.extend_from_slice(&in_crc.to_le_bytes());
    out.extend_from_slice(&out_crc.to_le_bytes());
    let patch_crc = crc32fast::hash(&out);
    out.extend_from_slice(&patch_crc.to_le_bytes());
    out
}

/// Parses and CRC-validates a UPS1 patch header and trailer without applying it.
pub fn inspect_ups(patch: &[u8]) -> Result<UpsMetadata, UpsError> {
    if patch.len() < UPS_MAGIC.len() + UPS_TRAILER_LEN + 2 {
        return Err(UpsError::Truncated);
    }
    if &patch[0..4] != UPS_MAGIC {
        return Err(UpsError::InvalidMagic);
    }

    let trailer = patch.len() - UPS_TRAILER_LEN;
    let input_crc32 = read_u32_le(patch, trailer);
    let output_crc32 = read_u32_le(patch, trailer + 4);
    let expected_patch_crc = read_u32_le(patch, trailer + 8);
    let actual_patch_crc = crc32fast::hash(&patch[..patch.len() - 4]);
    if actual_patch_crc != expected_patch_crc {
        return Err(UpsError::PatchCrcMismatch {
            expected: expected_patch_crc,
            actual: actual_patch_crc,
        });
    }

    let mut pos = 4;
    let input_size = read_vluint(patch, &mut pos)?;
    let output_size = read_vluint(patch, &mut pos)?;
    if pos > trailer {
        return Err(UpsError::Truncated);
    }

    Ok(UpsMetadata {
        input_size,
        output_size,
        input_crc32,
        output_crc32,
        patch_crc32: expected_patch_crc,
    })
}

/// Applies a UPS1 binary patch to `source`, verifying patch, input, and output CRC32 checksums.
pub fn apply_ups(source: &[u8], patch: &[u8]) -> Result<Vec<u8>, UpsError> {
    let meta = inspect_ups(patch)?;
    if source.len() != meta.input_size {
        return Err(UpsError::InputSizeMismatch {
            expected: meta.input_size,
            actual: source.len(),
        });
    }
    let actual_in_crc = crc32fast::hash(source);
    if actual_in_crc != meta.input_crc32 {
        return Err(UpsError::InputCrcMismatch {
            expected: meta.input_crc32,
            actual: actual_in_crc,
        });
    }

    let mut out = vec![0u8; meta.output_size];
    let copy_len = source.len().min(out.len());
    out[..copy_len].copy_from_slice(&source[..copy_len]);

    let trailer = patch.len() - UPS_TRAILER_LEN;
    let mut pos = 4;
    let _ = read_vluint(patch, &mut pos)?;
    let _ = read_vluint(patch, &mut pos)?;

    let mut cursor = 0usize;
    while pos < trailer {
        let rel = read_vluint(patch, &mut pos)?;
        cursor = cursor.checked_add(rel).ok_or(UpsError::OutOfBounds)?;
        loop {
            if pos >= trailer {
                return Err(UpsError::Truncated);
            }
            let diff = patch[pos];
            pos += 1;
            if diff == 0 {
                cursor = cursor.saturating_add(1);
                break;
            }
            if cursor >= out.len() {
                return Err(UpsError::OutOfBounds);
            }
            out[cursor] ^= diff;
            cursor += 1;
        }
    }

    let actual_out_crc = crc32fast::hash(&out);
    if actual_out_crc != meta.output_crc32 {
        return Err(UpsError::OutputCrcMismatch {
            expected: meta.output_crc32,
            actual: actual_out_crc,
        });
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ups_applies_expansion_patch_and_verifies_all_three_crcs() {
        let source: Vec<u8> = (0u8..16).collect();
        let mut target = source.clone();
        target[3] = 0xFE;
        target[4] = 0xED;
        target[15] = 0x99;
        target.extend_from_slice(&[
            0x00, 0x11, 0x22, 0x00, 0x00, 0x55, 0x66, 0x77, 0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xDD,
            0xEE, 0xFF,
        ]);

        let patch = create_ups(&source, &target);
        let meta = inspect_ups(&patch).expect("valid patch metadata");
        assert_eq!(meta.input_size, 16);
        assert_eq!(meta.output_size, 32);

        let patched = apply_ups(&source, &patch).expect("apply patch");
        assert_eq!(patched, target);

        let mut wrong_source = source.clone();
        wrong_source[0] ^= 0xFF;
        assert!(matches!(
            apply_ups(&wrong_source, &patch),
            Err(UpsError::InputCrcMismatch { .. })
        ));

        let mut bad_patch = patch.clone();
        bad_patch[5] ^= 0x01;
        assert!(matches!(
            apply_ups(&source, &bad_patch),
            Err(UpsError::PatchCrcMismatch { .. })
        ));
    }

    #[test]
    fn ups_handles_large_relative_offsets_requiring_multi_byte_vluint() {
        let source = vec![0xAAu8; 4096];
        let mut target = source.clone();
        target[2500] = 0x55;
        target[4095] = 0x12;

        let patch = create_ups(&source, &target);
        let patched = apply_ups(&source, &patch).expect("apply multi-byte offset patch");
        assert_eq!(patched, target);
    }
}
