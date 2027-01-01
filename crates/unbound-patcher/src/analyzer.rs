//! Static ARM7TDMI & Thumb basic-block analyzer producing PSP dynarec hints.

use std::collections::BTreeMap;
use unbound_core::pak::{
    BlockHint, HINT_FLAG_ARM, HINT_FLAG_ENTRY, HINT_FLAG_LOOP, HINT_FLAG_THUMB,
};

const GBA_ROM_BASE: u32 = 0x0800_0000;

/// Scans the patched GBA ROM for entry points, ARM branch targets, Thumb function prologues,
/// and hot Thumb BL call targets so the PSP MIPS dynarec can pre-seed its block table.
pub fn analyze_rom_blocks(rom: &[u8], max_hints: usize) -> Vec<BlockHint> {
    if rom.len() < 4 || max_hints == 0 {
        return Vec::new();
    }

    // Track (flags, call_count) keyed by GBA ROM virtual address
    let mut discovered: BTreeMap<u32, (u32, u32)> = BTreeMap::new();

    // 1. Entry vector at 0x0800_0000
    discovered.insert(GBA_ROM_BASE, (HINT_FLAG_ARM | HINT_FLAG_ENTRY, u32::MAX));

    let entry_word = u32::from_le_bytes([rom[0], rom[1], rom[2], rom[3]]);
    if (entry_word & 0x0E00_0000) == 0x0A00_0000 {
        // ARM B / BL signed 24-bit word offset
        let imm24 = entry_word & 0x00FF_FFFF;
        let signed = ((imm24 << 8) as i32) >> 6; // sign-extend 24-bit then * 4
        let target = GBA_ROM_BASE.wrapping_add(8).wrapping_add(signed as u32);
        let offset = target.wrapping_sub(GBA_ROM_BASE) as usize;
        if offset + 4 <= rom.len() {
            discovered.insert(target, (HINT_FLAG_ARM | HINT_FLAG_ENTRY, u32::MAX - 1));
        }
    }

    // 2. Scan Thumb code regions for PUSH {..., lr} prologues and 32-bit Thumb BL targets
    // Bounded to scan the full ROM linearly in 16-bit steps (fast: 32MB = 16M halfwords ~15ms).
    let rom_end = GBA_ROM_BASE + rom.len() as u32;
    let mut i = 0xC0usize;
    while i + 4 <= rom.len() {
        let hw0 = u16::from_le_bytes([rom[i], rom[i + 1]]);
        let pc = GBA_ROM_BASE + i as u32;

        // Thumb PUSH {rlist, lr}: 1011 0101 rrrr rrrr (0xB500..0xB5FF)
        if (hw0 & 0xFF00) == 0xB500 {
            let entry = discovered.entry(pc).or_insert((HINT_FLAG_THUMB, 0));
            entry.0 |= HINT_FLAG_THUMB;
            entry.1 = entry.1.saturating_add(2);
        }

        // Thumb 32-bit BL pair: hw0 = 11110 S imm11 (0xF000..0xF7FF), hw1 = 11111 imm11 (0xF800..0xFFFF)
        if (hw0 & 0xF800) == 0xF000 {
            let hw1 = u16::from_le_bytes([rom[i + 2], rom[i + 3]]);
            if (hw1 & 0xF800) == 0xF800 {
                let hi = (hw0 & 0x07FF) as u32;
                let lo = (hw1 & 0x07FF) as u32;
                let raw = (hi << 12) | (lo << 1);
                // Sign-extend 23-bit offset
                let signed = ((raw << 9) as i32) >> 9;
                let target = pc.wrapping_add(4).wrapping_add(signed as u32);
                if target >= GBA_ROM_BASE + 0xC0 && target < rom_end && (target & 1) == 0 {
                    let target_off = (target - GBA_ROM_BASE) as usize;
                    let target_hw = u16::from_le_bytes([rom[target_off], rom[target_off + 1]]);
                    // Prioritize validated Thumb targets (e.g., PUSH/MOV/LDR/ADD/SUB)
                    let bonus = if (target_hw & 0xFF00) == 0xB500 { 8 } else { 1 };
                    let entry = discovered.entry(target).or_insert((HINT_FLAG_THUMB, 0));
                    entry.0 |= HINT_FLAG_THUMB;
                    if target <= pc {
                        entry.0 |= HINT_FLAG_LOOP;
                    }
                    entry.1 = entry.1.saturating_add(bonus);
                }
                i += 4;
                continue;
            }
        }

        i += 2;
    }

    // Rank by frequency/priority descending, then address ascending for determinism
    let mut ranked: Vec<(u32, u32, u32)> = discovered
        .into_iter()
        .map(|(addr, (flags, score))| (addr, flags, score))
        .collect();
    ranked.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
    ranked.truncate(max_hints);
    // Final output sorted by address for O(log N) binary search on PSP
    ranked.sort_by_key(|x| x.0);

    ranked
        .into_iter()
        .map(|(addr, flags, _)| BlockHint { addr, flags })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovers_arm_entry_and_thumb_function_prologues_and_bl_targets() {
        let mut rom = vec![0u8; 0x2000];
        // At 0x0800_0000: ARM B +0x100 (offset words = (0x100 - 8)/4 = 0x3E -> 0xEA00_003E)
        rom[0..4].copy_from_slice(&0xEA00_003Eu32.to_le_bytes());

        // At 0x0800_0200: Thumb PUSH {r4, lr} = 0xB510
        rom[0x200..0x202].copy_from_slice(&0xB510u16.to_le_bytes());
        // At 0x0800_0202: Thumb BL to 0x0800_0400 (delta = 0x0400 - (0x0202 + 4) = 0x1FA -> hi=0, lo=0xFD)
        rom[0x202..0x204].copy_from_slice(&0xF000u16.to_le_bytes());
        rom[0x204..0x206].copy_from_slice(&0xF8FDu16.to_le_bytes());
        // At 0x0800_0400: Thumb PUSH {r4-r7, lr} = 0xB5F0
        rom[0x400..0x402].copy_from_slice(&0xB5F0u16.to_le_bytes());

        let hints = analyze_rom_blocks(&rom, 64);
        assert!(hints.contains(&BlockHint {
            addr: 0x0800_0000,
            flags: HINT_FLAG_ARM | HINT_FLAG_ENTRY,
        }));
        assert!(hints.contains(&BlockHint {
            addr: 0x0800_0100,
            flags: HINT_FLAG_ARM | HINT_FLAG_ENTRY,
        }));
        assert!(
            hints
                .iter()
                .any(|h| h.addr == 0x0800_0200 && (h.flags & HINT_FLAG_THUMB) != 0)
        );
        assert!(
            hints
                .iter()
                .any(|h| h.addr == 0x0800_0400 && (h.flags & HINT_FLAG_THUMB) != 0)
        );
    }
}
