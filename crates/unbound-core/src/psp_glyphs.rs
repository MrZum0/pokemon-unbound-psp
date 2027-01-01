//! GBA 4bpp keypad icon tile signatures (FireRed / Pokemon Unbound `gKeypadIconTiles`)
//! and crisp original GBA-style Sony PSP button glyphs (Cross, Circle, Triangle, Square).
//!
//! Shared between the host ROM patcher and the no_std PSP runtime so swapping X/O
//! in the in-game PSP settings overlay updates on-screen button icons live.

pub const KEYPAD_SHEET_STRIDE_BYTES: usize = 16 * 32; // 16 tiles/row * 32 bytes/tile = 512 bytes
pub const KEYPAD_SHEET_MIN_BYTES: usize = 2048;

/// Exact 4bpp tile bytes of Pokemon FireRed's `gKeypadIconTiles` top/bottom A, B, and L buttons
/// (192 verified bytes forming a collision-free fingerprint across the 32 MB ROM).
pub const GBA_TILE_A_TOP: [u8; 32] = [
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x10, 0x11, 0x11, 0x02, 0x11, 0x21, 0x11, 0x21, 0x11, 0x12, 0x12, 0x21, 0x11, 0x12, 0x12, 0x21,
];
pub const GBA_TILE_B_TOP: [u8; 32] = [
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x10, 0x11, 0x11, 0x02, 0x11, 0x22, 0x13, 0x21, 0x11, 0x12, 0x12, 0x21, 0x11, 0x22, 0x13, 0x21,
];
pub const GBA_TILE_L_TOP: [u8; 32] = [
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x11, 0x11, 0x11, 0x10, 0x11, 0x11, 0x12, 0x10, 0x11, 0x11, 0x12, 0x10, 0x11, 0x11, 0x12,
];
pub const GBA_TILE_A_BOT: [u8; 32] = [
    0x11, 0x22, 0x12, 0x21, 0x11, 0x12, 0x12, 0x21, 0x12, 0x11, 0x11, 0x02, 0x20, 0x22, 0x22, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];
pub const GBA_TILE_B_BOT: [u8; 32] = [
    0x11, 0x12, 0x12, 0x21, 0x11, 0x22, 0x13, 0x21, 0x12, 0x11, 0x11, 0x02, 0x20, 0x22, 0x22, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];
pub const GBA_TILE_L_BOT: [u8; 32] = [
    0x10, 0x11, 0x11, 0x12, 0x10, 0x11, 0x11, 0x22, 0x20, 0x11, 0x11, 0x11, 0x00, 0x22, 0x22, 0x22,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

/// Encodes an 8x8 ASCII art tile (`'.'`=0, `'1'`=button fill, `'2'`=dark ink, `'3'`=shade) to GBA 4bpp.
pub const fn encode_4bpp_tile(rows: [&[u8; 8]; 8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    let mut y = 0;
    while y < 8 {
        let mut x = 0;
        while x < 8 {
            let lo = match rows[y][x] {
                b'1' => 1,
                b'2' => 2,
                b'3' => 3,
                _ => 0,
            };
            let hi = match rows[y][x + 1] {
                b'1' => 1,
                b'2' => 2,
                b'3' => 3,
                _ => 0,
            };
            out[y * 4 + (x / 2)] = lo | (hi << 4);
            x += 2;
        }
        y += 1;
    }
    out
}

/// Original GBA-style 8x12 Sony PSP Cross (✕) button glyph.
pub const PSP_TILE_CROSS_TOP: [u8; 32] = encode_4bpp_tile([
    b"........",
    b"........",
    b"........",
    b"........",
    b".111112.",
    b"12111212",
    b"11212112",
    b"11121112",
]);
pub const PSP_TILE_CROSS_BOT: [u8; 32] = encode_4bpp_tile([
    b"11212112",
    b"12111212",
    b"2111112.",
    b".22222..",
    b"........",
    b"........",
    b"........",
    b"........",
]);

/// Original GBA-style 8x12 Sony PSP Circle (○) button glyph.
pub const PSP_TILE_CIRCLE_TOP: [u8; 32] = encode_4bpp_tile([
    b"........",
    b"........",
    b"........",
    b"........",
    b".111112.",
    b"11222112",
    b"12111212",
    b"12111212",
]);
pub const PSP_TILE_CIRCLE_BOT: [u8; 32] = encode_4bpp_tile([
    b"12111212",
    b"11222112",
    b"2111112.",
    b".22222..",
    b"........",
    b"........",
    b"........",
    b"........",
]);

/// Original GBA-style 8x12 Sony PSP Triangle (△) button glyph.
pub const PSP_TILE_TRIANGLE_TOP: [u8; 32] = encode_4bpp_tile([
    b"........",
    b"........",
    b"........",
    b"........",
    b".111112.",
    b"11121112",
    b"11212112",
    b"11212112",
]);
pub const PSP_TILE_TRIANGLE_BOT: [u8; 32] = encode_4bpp_tile([
    b"12111212",
    b"12222212",
    b"2111112.",
    b".22222..",
    b"........",
    b"........",
    b"........",
    b"........",
]);

/// Original GBA-style 8x12 Sony PSP Square (□) button glyph.
pub const PSP_TILE_SQUARE_TOP: [u8; 32] = encode_4bpp_tile([
    b"........",
    b"........",
    b"........",
    b"........",
    b".111112.",
    b"12222212",
    b"12111212",
    b"12111212",
]);
pub const PSP_TILE_SQUARE_BOT: [u8; 32] = encode_4bpp_tile([
    b"12111212",
    b"12222212",
    b"2111112.",
    b".22222..",
    b"........",
    b"........",
    b"........",
    b"........",
]);

/// Checks whether `rom[offset..]` matches FireRed / Pokemon Unbound's `gKeypadIconTiles`
/// (either original GBA A/B/L tiles or already-patched PSP Cross/Circle + L tiles).
pub fn matches_gba_keypad_sheet(rom: &[u8], offset: usize) -> bool {
    if offset + KEYPAD_SHEET_STRIDE_BYTES + 96 > rom.len() {
        return false;
    }
    // L button (tile 2 and tile 18) must always match
    if rom[offset + 64..offset + 96] != GBA_TILE_L_TOP
        || rom[offset + 576..offset + 608] != GBA_TILE_L_BOT
    {
        return false;
    }

    let is_gba = rom[offset..offset + 32] == GBA_TILE_A_TOP
        && rom[offset + 32..offset + 64] == GBA_TILE_B_TOP
        && rom[offset + 512..offset + 544] == GBA_TILE_A_BOT
        && rom[offset + 544..offset + 576] == GBA_TILE_B_BOT;

    let is_psp_std = rom[offset..offset + 32] == PSP_TILE_CROSS_TOP
        && rom[offset + 32..offset + 64] == PSP_TILE_CIRCLE_TOP
        && rom[offset + 512..offset + 544] == PSP_TILE_CROSS_BOT
        && rom[offset + 544..offset + 576] == PSP_TILE_CIRCLE_BOT;

    let is_psp_swapped = rom[offset..offset + 32] == PSP_TILE_CIRCLE_TOP
        && rom[offset + 32..offset + 64] == PSP_TILE_CROSS_TOP
        && rom[offset + 512..offset + 544] == PSP_TILE_CIRCLE_BOT
        && rom[offset + 544..offset + 576] == PSP_TILE_CROSS_BOT;

    is_gba || is_psp_std || is_psp_swapped
}

/// Replaces the A and B button tiles in `gKeypadIconTiles` at `sheet_offset` with PSP
/// Cross (✕) and Circle (○) tiles (`swap_ab = true` maps A -> ○ and B -> ✕).
pub fn apply_psp_keypad_tiles_at(rom: &mut [u8], sheet_offset: usize, swap_ab: bool) -> bool {
    if !matches_gba_keypad_sheet(rom, sheet_offset) {
        return false;
    }
    let (a_top, a_bot, b_top, b_bot) = if swap_ab {
        (
            &PSP_TILE_CIRCLE_TOP,
            &PSP_TILE_CIRCLE_BOT,
            &PSP_TILE_CROSS_TOP,
            &PSP_TILE_CROSS_BOT,
        )
    } else {
        (
            &PSP_TILE_CROSS_TOP,
            &PSP_TILE_CROSS_BOT,
            &PSP_TILE_CIRCLE_TOP,
            &PSP_TILE_CIRCLE_BOT,
        )
    };

    rom[sheet_offset..sheet_offset + 32].copy_from_slice(a_top);
    rom[sheet_offset + 512..sheet_offset + 544].copy_from_slice(a_bot);
    rom[sheet_offset + 32..sheet_offset + 64].copy_from_slice(b_top);
    rom[sheet_offset + 544..sheet_offset + 576].copy_from_slice(b_bot);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_fake_sheet_rom(offset: usize) -> alloc::vec::Vec<u8> {
        let mut rom = alloc::vec![0u8; offset + KEYPAD_SHEET_MIN_BYTES + 64];
        rom[offset..offset + 32].copy_from_slice(&GBA_TILE_A_TOP);
        rom[offset + 32..offset + 64].copy_from_slice(&GBA_TILE_B_TOP);
        rom[offset + 64..offset + 96].copy_from_slice(&GBA_TILE_L_TOP);
        rom[offset + 512..offset + 544].copy_from_slice(&GBA_TILE_A_BOT);
        rom[offset + 544..offset + 576].copy_from_slice(&GBA_TILE_B_BOT);
        rom[offset + 576..offset + 608].copy_from_slice(&GBA_TILE_L_BOT);
        rom
    }

    #[test]
    fn detects_firered_keypad_sheet_and_writes_psp_cross_and_circle_tiles() {
        let off = 0x200;
        let mut rom = make_fake_sheet_rom(off);
        assert!(matches_gba_keypad_sheet(&rom, off));
        assert!(!matches_gba_keypad_sheet(&rom, off + 4));

        assert!(apply_psp_keypad_tiles_at(&mut rom, off, false));
        assert_eq!(&rom[off..off + 32], &PSP_TILE_CROSS_TOP);
        assert_eq!(&rom[off + 512..off + 544], &PSP_TILE_CROSS_BOT);
        assert_eq!(&rom[off + 32..off + 64], &PSP_TILE_CIRCLE_TOP);
        assert_eq!(&rom[off + 544..off + 576], &PSP_TILE_CIRCLE_BOT);
        assert_ne!(PSP_TILE_CROSS_TOP, [0u8; 32]);
        assert_ne!(PSP_TILE_CROSS_TOP, PSP_TILE_CIRCLE_TOP);
        assert_eq!(&rom[off + 64..off + 96], &GBA_TILE_L_TOP);

        assert!(apply_psp_keypad_tiles_at(&mut rom, off, true));
        assert_eq!(&rom[off..off + 32], &PSP_TILE_CIRCLE_TOP);
        assert_eq!(&rom[off + 32..off + 64], &PSP_TILE_CROSS_TOP);
    }
}
