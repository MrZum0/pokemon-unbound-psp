//! Replaces GBA A/B button icons (`gKeypadIconTiles`) and Gen 3 text button prompts
//! in a patched Pokemon FireRed / Pokemon Unbound ROM with native Sony PSP Cross/Circle prompts
//! while preserving exact ROM byte lengths and pointer layout.

use unbound_core::psp_glyphs::{
    GBA_TILE_L_TOP, KEYPAD_SHEET_STRIDE_BYTES, apply_psp_keypad_tiles_at, matches_gba_keypad_sheet,
};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PromptPatchReport {
    pub keypad_sheets_patched: usize,
    pub first_keypad_sheet_offset: Option<u32>,
    pub text_prompts_patched: usize,
}

/// Encodes printable ASCII text into Pokemon Gen 3 (FireRed / Unbound) charmap bytes.
pub fn encode_gen3_ascii(text: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(text.len());
    for ch in text.chars() {
        let b = match ch {
            ' ' => 0x00,
            '0'..='9' => 0xA1 + (ch as u8 - b'0'),
            '!' => 0xAB,
            '?' => 0xAC,
            '.' => 0xAD,
            '-' => 0xAE,
            ',' => 0xB8,
            '/' => 0xBA,
            'A'..='Z' => 0xBB + (ch as u8 - b'A'),
            'a'..='z' => 0xD5 + (ch as u8 - b'a'),
            ':' => 0xF0,
            _ => 0x00,
        };
        out.push(b);
    }
    out
}

#[inline]
fn is_gen3_boundary_before(b: u8) -> bool {
    // Space, punctuation, newline/scroll/para, string terminator, or escape arg
    matches!(
        b,
        0x00 | 0xAB | 0xAC | 0xAD | 0xAE | 0xB8 | 0xF0 | 0xFA | 0xFB | 0xFE | 0xFF
    )
}

#[inline]
fn is_gen3_word_end(b: u8) -> bool {
    matches!(
        b,
        0x00 | 0xAB
            | 0xAC
            | 0xAD
            | 0xAE
            | 0xB8
            | 0xBA
            | 0xF0
            | 0xFA
            | 0xFB
            | 0xFC
            | 0xFD
            | 0xFE
            | 0xFF
    )
}

/// Confirms the bytes following a candidate match look like a valid Gen 3 string terminating in 0xFF
/// so we never accidentally mutate ARM/Thumb machine code or binary lookup tables.
fn looks_like_gen3_string_tail(rom: &[u8], start: usize) -> bool {
    let end = (start + 192).min(rom.len());
    let mut i = start;
    while i < end {
        let b = rom[i];
        if b == 0xFF {
            return true;
        }
        // Control codes take 1-2 argument bytes in Gen 3 text
        if b == 0xFC {
            let sub = rom.get(i + 1).copied().unwrap_or(0xFF);
            let skip = match sub {
                0x01..=0x06 | 0x08 | 0x0B | 0x0D | 0x0E | 0x10..=0x13 => 3,
                _ => 2,
            };
            i += skip;
            continue;
        }
        if matches!(b, 0xF7..=0xF9 | 0xFD) {
            i += 2;
            continue;
        }
        // Valid printable Gen 3 text, punctuation, digits, letters, line breaks
        let valid =
            b == 0x00 || (0xA1..=0xEE).contains(&b) || matches!(b, 0xF0 | 0xFA | 0xFB | 0xFE);
        if !valid {
            return false;
        }
        i += 1;
    }
    false
}

/// Patches all `gKeypadIconTiles` 4bpp sheets and safe same-length Gen 3 text button prompts
/// inside `rom` to display native Sony PSP Cross (✕) and Circle (○) button prompts.
pub fn patch_rom_psp_button_prompts(rom: &mut [u8], swap_ab: bool) -> PromptPatchReport {
    let mut report = PromptPatchReport::default();

    // 1. Locate and patch every 4-byte-aligned FireRed/Unbound `gKeypadIconTiles` sheet
    if rom.len() >= KEYPAD_SHEET_STRIDE_BYTES + 96 {
        let limit = rom.len() - (KEYPAD_SHEET_STRIDE_BYTES + 96);
        let mut off = 0xC0usize;
        while off <= limit {
            // Fast pre-filter on L-button top tile non-zero bytes at offset+80..offset+84
            if rom[off + 80..off + 84] == GBA_TILE_L_TOP[16..20]
                && matches_gba_keypad_sheet(rom, off)
                && apply_psp_keypad_tiles_at(rom, off, swap_ab)
            {
                if report.first_keypad_sheet_offset.is_none() {
                    report.first_keypad_sheet_offset = Some(off as u32);
                }
                report.keypad_sheets_patched += 1;
                off += KEYPAD_SHEET_STRIDE_BYTES;
                continue;
            }
            off += 4;
        }
    }

    // 2. Exact same-length Gen 3 text button prompt replacements
    // [F8 00] renders Tile 0 (PSP Cross, or Circle if swapped)
    // [F8 01] renders Tile 1 (PSP Circle, or Cross if swapped)
    const ICON_A: [u8; 2] = [0xF8, 0x00];
    const ICON_B: [u8; 2] = [0xF8, 0x01];
    let letter_a_psp: u8 = if swap_ab { 0xC9 } else { 0xD2 }; // 'O' or 'X'
    let letter_b_psp: u8 = if swap_ab { 0xD2 } else { 0xC9 }; // 'X' or 'O'

    let button_patterns: [([u8; 8], [u8; 2]); 6] = [
        // "A Button" -> [F8 00]"Button" (exact 8 bytes)
        ([0xBB, 0x00, 0xBC, 0xE9, 0xE8, 0xE8, 0xE3, 0xE2], ICON_A),
        // "B Button" -> [F8 01]"Button"
        ([0xBC, 0x00, 0xBC, 0xE9, 0xE8, 0xE8, 0xE3, 0xE2], ICON_B),
        // "A BUTTON" -> [F8 00]"BUTTON"
        ([0xBB, 0x00, 0xBC, 0xCF, 0xCE, 0xCE, 0xC9, 0xC8], ICON_A),
        // "B BUTTON" -> [F8 01]"BUTTON"
        ([0xBC, 0x00, 0xBC, 0xCF, 0xCE, 0xCE, 0xC9, 0xC8], ICON_B),
        // "A button" -> [F8 00]"button"
        ([0xBB, 0x00, 0xD6, 0xE9, 0xE8, 0xE8, 0xE3, 0xE2], ICON_A),
        // "B button" -> [F8 01]"button"
        ([0xBC, 0x00, 0xD6, 0xE9, 0xE8, 0xE8, 0xE3, 0xE2], ICON_B),
    ];

    let verb_patterns: [(&[u8], u8, u8); 9] = [
        // "Press A" / "press A" / "PRESS A"
        (&[0xCA, 0xE6, 0xD9, 0xE7, 0xE7, 0x00], 0xBB, letter_a_psp),
        (&[0xE4, 0xE6, 0xD9, 0xE7, 0xE7, 0x00], 0xBB, letter_a_psp),
        (&[0xCA, 0xCC, 0xBF, 0xCD, 0xCD, 0x00], 0xBB, letter_a_psp),
        // "Press B" / "press B" / "PRESS B"
        (&[0xCA, 0xE6, 0xD9, 0xE7, 0xE7, 0x00], 0xBC, letter_b_psp),
        (&[0xE4, 0xE6, 0xD9, 0xE7, 0xE7, 0x00], 0xBC, letter_b_psp),
        (&[0xCA, 0xCC, 0xBF, 0xCD, 0xCD, 0x00], 0xBC, letter_b_psp),
        // "Hold B" / "hold B" / "HOLD B"
        (&[0xC2, 0xE3, 0xE0, 0xD8, 0x00], 0xBC, letter_b_psp),
        (&[0xDC, 0xE3, 0xE0, 0xD8, 0x00], 0xBC, letter_b_psp),
        (&[0xC2, 0xC9, 0xC6, 0xBE, 0x00], 0xBC, letter_b_psp),
    ];

    let mut i = 0xC0usize;
    while i + 8 <= rom.len() {
        let mut matched = false;
        let b = rom[i];

        if (b == 0xBB || b == 0xBC) && is_gen3_boundary_before(rom[i - 1]) {
            for (pat, icon) in &button_patterns {
                if &rom[i..i + 8] == pat.as_slice() && looks_like_gen3_string_tail(rom, i + 8) {
                    rom[i..i + 2].copy_from_slice(icon);
                    report.text_prompts_patched += 1;
                    i += 8;
                    matched = true;
                    break;
                }
            }
        }
        if matched {
            continue;
        }

        if matches!(b, 0xCA | 0xE4 | 0xC2 | 0xDC) && is_gen3_boundary_before(rom[i - 1]) {
            for (prefix, target_btn, replacement) in &verb_patterns {
                let plen = prefix.len();
                if i + plen + 2 <= rom.len()
                    && &rom[i..i + plen] == *prefix
                    && rom[i + plen] == *target_btn
                    && is_gen3_word_end(rom[i + plen + 1])
                    && looks_like_gen3_string_tail(rom, i + plen + 1)
                {
                    // If followed by " Button" / " BUTTON", skip so the icon rule handles "A Button"
                    let is_followed_by_button = i + plen + 8 <= rom.len()
                        && button_patterns
                            .iter()
                            .any(|(pat, _)| &rom[i + plen..i + plen + 8] == pat.as_slice());
                    if !is_followed_by_button {
                        rom[i + plen] = *replacement;
                        report.text_prompts_patched += 1;
                        i += plen + 1;
                        matched = true;
                        break;
                    }
                }
            }
        }

        if !matched {
            i += 1;
        }
    }

    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use unbound_core::psp_glyphs::{
        GBA_TILE_A_BOT, GBA_TILE_A_TOP, GBA_TILE_B_BOT, GBA_TILE_B_TOP, GBA_TILE_L_BOT,
        GBA_TILE_L_TOP, PSP_TILE_CIRCLE_TOP, PSP_TILE_CROSS_TOP,
    };

    #[test]
    fn patches_keypad_icon_sheets_and_gen3_text_prompts_in_place_without_shifting_bytes() {
        let mut rom = vec![0xFFu8; 0x2000];

        let off = 0x400;
        rom[off..off + 32].copy_from_slice(&GBA_TILE_A_TOP);
        rom[off + 32..off + 64].copy_from_slice(&GBA_TILE_B_TOP);
        rom[off + 64..off + 96].copy_from_slice(&GBA_TILE_L_TOP);
        rom[off + 512..off + 544].copy_from_slice(&GBA_TILE_A_BOT);
        rom[off + 544..off + 576].copy_from_slice(&GBA_TILE_B_BOT);
        rom[off + 576..off + 608].copy_from_slice(&GBA_TILE_L_BOT);

        let s1 = encode_gen3_ascii("Press the A Button to confirm.");
        let s2 = encode_gen3_ascii("Hold the B Button or Press B!");
        let s3 = encode_gen3_ascii("PRESS A BUTTON");
        assert!(!s1.is_empty());

        rom[0x1000..0x1000 + s1.len()].copy_from_slice(&s1);
        rom[0x1000 + s1.len()] = 0xFF;

        rom[0x1100..0x1100 + s2.len()].copy_from_slice(&s2);
        rom[0x1100 + s2.len()] = 0xFF;

        rom[0x1200..0x1200 + s3.len()].copy_from_slice(&s3);
        rom[0x1200 + s3.len()] = 0xFF;

        let orig_len = rom.len();
        let report = patch_rom_psp_button_prompts(&mut rom, false);

        assert_eq!(rom.len(), orig_len);
        assert_eq!(report.keypad_sheets_patched, 1);
        assert_eq!(report.first_keypad_sheet_offset, Some(off as u32));
        assert!(report.text_prompts_patched >= 4);

        assert_eq!(&rom[off..off + 32], &PSP_TILE_CROSS_TOP);
        assert_eq!(&rom[off + 32..off + 64], &PSP_TILE_CIRCLE_TOP);

        let patched_s1 = &rom[0x1000..0x1000 + s1.len()];
        assert!(patched_s1.windows(2).any(|w| w == [0xF8, 0x00]));
        let patched_s2 = &rom[0x1100..0x1100 + s2.len()];
        assert!(patched_s2.windows(2).any(|w| w == [0xF8, 0x01]));
        let press_o = encode_gen3_ascii("Press O!");
        assert!(
            patched_s2
                .windows(press_o.len())
                .any(|w| w == press_o.as_slice())
        );
        let patched_s3 = &rom[0x1200..0x1200 + s3.len()];
        assert!(patched_s3.windows(2).any(|w| w == [0xF8, 0x00]));
    }
}
