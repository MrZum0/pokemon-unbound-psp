//! Open-source GBA BIOS HLE (LZ77, RLUnComp, CpuSet, Div, Sqrt, ArcTan, AffineSet).
//! Strict integer and single-precision (f32) arithmetic only (no f64 on PSP Allegrex).

pub fn swi_div(num: i32, den: i32) -> (i32, i32, u32) {
    if den == 0 {
        let q = if num < 0 { -1 } else { 1 };
        return (q, num, 1);
    }
    if num == i32::MIN && den == -1 {
        return (i32::MIN, 0, 0x8000_0000);
    }
    let q = num / den;
    let r = num % den;
    let abs_q = q.unsigned_abs();
    (q, r, abs_q)
}

pub fn swi_sqrt(val: u32) -> u32 {
    if val == 0 {
        return 0;
    }
    let mut bit = 1u32 << 30;
    let mut n = val;
    let mut res = 0u32;
    while bit > n {
        bit >>= 2;
    }
    while bit != 0 {
        if n >= res + bit {
            n -= res + bit;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    res
}

/// GBA BIOS SWI 0x09 ArcTan (input r0 = 1.14 fixed-point tan, returns 16-bit angle).
pub fn swi_arctan(tan_fp: i32) -> i16 {
    let a = -((tan_fp * tan_fp) >> 14);
    let mut b = ((0x00A9 * a) >> 14) + 0x0390;
    b = ((b * a) >> 14) + 0x091C;
    b = ((b * a) >> 14) + 0x0FB6;
    b = ((b * a) >> 14) + 0x16AA;
    b = ((b * a) >> 14) + 0x2081;
    b = ((b * a) >> 14) + 0x3651;
    b = ((b * a) >> 14) + 0xA2F9;
    ((tan_fp * b) >> 16) as i16
}

/// GBA BIOS SWI 0x0A ArcTan2 (returns 0x0000..0xFFFF angle).
pub fn swi_arctan2(x: i16, y: i16) -> u16 {
    if y == 0 {
        return if x >= 0 { 0 } else { 0x8000 };
    }
    if x == 0 {
        return if y >= 0 { 0x4000 } else { 0xC000 };
    }
    let xi = x as i32;
    let yi = y as i32;
    if yi.abs() > xi.abs() {
        let q = (xi << 14) / yi;
        let a = swi_arctan(q) as i32;
        if yi > 0 {
            (0x4000 - a) as u16
        } else {
            (0xC000 - a) as u16
        }
    } else {
        let q = (yi << 14) / xi;
        let a = swi_arctan(q) as i32;
        if xi > 0 {
            a as u16
        } else {
            (0x8000 + a) as u16
        }
    }
}

/// GBA BIOS LZ77 (header type 0x10) decompression into a byte slice.
pub fn lz77_decompress_to_slice(src: &[u8], dst: &mut [u8]) -> Option<usize> {
    if src.len() < 4 || (src[0] & 0xF0) != 0x10 {
        return None;
    }
    let decomp_size = (src[1] as usize) | ((src[2] as usize) << 8) | ((src[3] as usize) << 16);
    if decomp_size > dst.len() {
        return None;
    }

    let mut sp = 4usize;
    let mut dp = 0usize;

    while dp < decomp_size {
        let flags = *src.get(sp)?;
        sp += 1;
        for bit in (0..8).rev() {
            if dp >= decomp_size {
                break;
            }
            if (flags & (1 << bit)) == 0 {
                dst[dp] = *src.get(sp)?;
                sp += 1;
                dp += 1;
            } else {
                let b1 = *src.get(sp)? as usize;
                let b2 = *src.get(sp + 1)? as usize;
                sp += 2;
                let length = (b1 >> 4) + 3;
                let disp = (((b1 & 0x0F) << 8) | b2) + 1;
                if disp > dp {
                    return None;
                }
                for _ in 0..length {
                    if dp >= decomp_size {
                        break;
                    }
                    dst[dp] = dst[dp - disp];
                    dp += 1;
                }
            }
        }
    }

    Some(decomp_size)
}

/// GBA BIOS Run-Length (header type 0x30) decompression into a byte slice.
pub fn rl_decompress_to_slice(src: &[u8], dst: &mut [u8]) -> Option<usize> {
    if src.len() < 4 || (src[0] & 0xF0) != 0x30 {
        return None;
    }
    let decomp_size = (src[1] as usize) | ((src[2] as usize) << 8) | ((src[3] as usize) << 16);
    if decomp_size > dst.len() {
        return None;
    }

    let mut sp = 4usize;
    let mut dp = 0usize;

    while dp < decomp_size {
        let flag = *src.get(sp)?;
        sp += 1;
        if (flag & 0x80) != 0 {
            let len = ((flag & 0x7F) as usize) + 3;
            let val = *src.get(sp)?;
            sp += 1;
            for _ in 0..len {
                if dp >= decomp_size {
                    break;
                }
                dst[dp] = val;
                dp += 1;
            }
        } else {
            let len = ((flag & 0x7F) as usize) + 1;
            for _ in 0..len {
                if dp >= decomp_size {
                    break;
                }
                dst[dp] = *src.get(sp)?;
                sp += 1;
                dp += 1;
            }
        }
    }

    Some(decomp_size)
}

/// Pure integer sin/cos approximation for GBA BIOS BgAffineSet / ObjAffineSet (angle 0..0xFFFF -> Q8.8).
pub fn bios_sin_cos_q8(angle_u16: u16) -> (i32, i32) {
    // 16-entry quarter-wave sine table interpolated linearly (exact enough for GBA affine transforms, zero f64)
    const QUARTER: [i32; 17] = [
        0, 25, 50, 74, 98, 120, 142, 162, 181, 198, 213, 226, 237, 245, 251, 255, 256,
    ];
    fn eval_sin(a: u16) -> i32 {
        let quad = (a >> 14) & 3;
        let phase = (a & 0x3FFF) as i32;
        let p = if (quad & 1) != 0 {
            0x4000 - phase
        } else {
            phase
        };
        let idx = (p >> 10) as usize;
        let frac = p & 0x3FF;
        let v0 = QUARTER[idx.min(16)];
        let v1 = QUARTER[(idx + 1).min(16)];
        let mag = v0 + (((v1 - v0) * frac) >> 10);
        if quad >= 2 { -mag } else { mag }
    }
    (
        eval_sin(angle_u16),
        eval_sin(angle_u16.wrapping_add(0x4000)),
    )
}

/// GBA BIOS SWI 0x1F (`MidiKey2Freq`) used by Pokemon FireRed/Unbound's M4A music driver.
/// Computes `base_freq / 2^((180 - mk - fp / 256) / 12)` in pure integer arithmetic (zero f64).
pub fn swi_midi_key_to_freq(base_freq: u32, mk: u8, fp: u8) -> u32 {
    // 2^(-k/12) in Q16 fixed-point for k = 0..=12
    const INV_SEMITONE_Q16: [u32; 13] = [
        65536, 61858, 58386, 55109, 52016, 49097, 46341, 43740, 41285, 38968, 36781, 34716, 32768,
    ];
    let key_q8 = ((mk as i32) << 8) + (fp as i32);
    let diff_q8 = (180 << 8) - key_q8;
    if diff_q8 == 0 {
        return base_freq;
    }
    if diff_q8 > 0 {
        let total_semis = diff_q8 >> 8;
        let frac = (diff_q8 & 0xFF) as u32;
        let octaves = (total_semis / 12) as u32;
        let semi = (total_semis % 12) as usize;
        let scale0 = INV_SEMITONE_Q16[semi];
        let scale1 = INV_SEMITONE_Q16[semi + 1];
        let scale_q16 = scale0 - (((scale0 - scale1) * frac) >> 8);
        let scaled = ((base_freq as u64) * (scale_q16 as u64)) >> 16;
        if octaves >= 32 {
            0
        } else {
            (scaled >> octaves) as u32
        }
    } else {
        // Above note 180: scale upward by 2^(|diff|/12)
        let pos_q8 = -diff_q8;
        let total_semis = pos_q8 >> 8;
        let frac = (pos_q8 & 0xFF) as u32;
        let octaves = (total_semis / 12) as u32;
        let semi = (total_semis % 12) as usize;
        let inv0 = INV_SEMITONE_Q16[semi];
        let inv1 = INV_SEMITONE_Q16[semi + 1];
        let inv_q16 = (inv0 - (((inv0 - inv1) * frac) >> 8)).max(1);
        let scaled = ((base_freq as u64) << 16) / (inv_q16 as u64);
        scaled
            .checked_shl(octaves)
            .unwrap_or(u32::MAX as u64)
            .min(u32::MAX as u64) as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bios_div_and_sqrt_match_gba_hardware() {
        assert_eq!(swi_div(-100, 7), (-14, -2, 14));
        assert_eq!(swi_sqrt(65536), 256);
        assert_eq!(swi_sqrt(2), 1);
    }

    #[test]
    fn bios_lz77_decompresses_gba_type_10_stream() {
        let stream: [u8; 11] = [
            0x10, 0x08, 0x00, 0x00, 0x08, b'A', b'B', b'C', b'D', 0x10, 0x03,
        ];
        let mut out = [0u8; 16];
        let written = lz77_decompress_to_slice(&stream, &mut out).expect("decompress lz77");
        assert_eq!(written, 8);
        assert_eq!(&out[..8], b"ABCDABCD");
    }

    #[test]
    fn bios_rl_decompresses_gba_type_30_stream() {
        let stream: [u8; 9] = [0x30, 0x06, 0x00, 0x00, 0x81, 0x5A, 0x01, 0x11, 0x22];
        let mut out = [0u8; 16];
        let written = rl_decompress_to_slice(&stream, &mut out).expect("decompress rl");
        assert_eq!(written, 6);
        assert_eq!(&out[..6], &[0x5A, 0x5A, 0x5A, 0x5A, 0x11, 0x22]);
    }

    #[test]
    fn bios_midi_key_to_freq_scales_octaves_accurately() {
        // At mk=180, fp=0, exponent is 0 -> returns base_freq unchanged
        assert_eq!(swi_midi_key_to_freq(16_384_000, 180, 0), 16_384_000);
        // Dropping 12 semitones (1 octave: mk=168) halves frequency
        let half = swi_midi_key_to_freq(16_384_000, 168, 0);
        assert!((half as i64 - 8_192_000).abs() <= 16, "got {half}");
        // Dropping 24 semitones (2 octaves: mk=156) quarters frequency
        let quarter = swi_midi_key_to_freq(16_384_000, 156, 0);
        assert!((quarter as i64 - 4_096_000).abs() <= 16, "got {quarter}");
    }
}
