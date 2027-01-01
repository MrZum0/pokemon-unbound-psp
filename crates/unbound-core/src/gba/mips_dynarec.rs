//! High-coverage chained native MIPS Allegrex (R4000) JIT dynamic recompiler for GBA
//! Thumb AND ARM32 code across full 32 MB ROM (`0x08..0x09`) and IWRAM (`0x03`).
//!
//! Architecture inspired by Exophase's gpSP (`mips_stub.S` / `mips_emit.h`) and TempGBA:
//! - Persistent native MIPS Chained Dispatch Trampoline (`code_buf[0..64]`):
//!   GBA `r0..r7` stay pinned live in MIPS `$t0..$t7` and `CPSR` in `$a3` across dozens of
//!   chained blocks (`B`, `Bcc`, `BL`, `BX`, `POP {pc}`) without spilling to `CpuContext` or
//!   returning to Rust until the scanline budget expires or an uncompiled PC / I/O bailout hits!
//! - Full Thumb (Formats 1–16, 18–19) + ARM32 (Data Processing with rotated imm & imm-shifts,
//!   `MUL`/`MLA`, `LDR`/`STR`/`LDRB`/`STRB`/`LDRH`/`STRH`/`LDRSB`/`LDRSH` pre/post-index +
//!   writeback, `B`/`BL`/`BX`) covering `pokefirered` / Pokémon Unbound's `SoundMainRAM` mixer!
//! - 1 KB IWRAM code-page bitmask (`iwram_code_mask`) for zero-false-positive SMC safety
//! - Backward dead-flag elimination, constant-folded ROM `LDR [PC]`, native internal loops,
//!   automatic `WaitForVBlank` idle-loop fast-forwarding, and overflow-proof `EmittedBuf`.

use crate::gba::arm7tdmi::{CpuContext, FLAG_T};
use crate::gba::bus::JitMemMap;
use crate::pak::BlockHint;
use alloc::vec;
use alloc::vec::Vec;

pub const MAX_BLOCK_MIPS_INSNS: usize = 512;
const MAX_THUMB_BLOCK_OPS: usize = 24;
const MAX_ARM_BLOCK_OPS: usize = 24;
const LOOKUP_TABLE_LEN: usize = 4096;
const LOOKUP_TABLE_MASK: usize = LOOKUP_TABLE_LEN - 1;
const TRAMPOLINE_WORDS: usize = 64;

#[cfg(not(target_os = "psp"))]
const SIM_CODE_VA: u32 = 0x6000_0000;

// Conservative word budget reserved for a single GBA instruction + final exit stub
const MAX_SINGLE_OP_WORDS: usize = 72;
const MAX_EPILOGUE_WORDS: usize = 16;

// Flag liveness bitmask for backward dead-flag elimination
const FL_N: u8 = 1 << 0;
const FL_Z: u8 = 1 << 1;
const FL_C: u8 = 1 << 2;
const FL_V: u8 = 1 << 3;
const FL_NZ: u8 = FL_N | FL_Z;
const FL_NZC: u8 = FL_N | FL_Z | FL_C;
const FL_ALL: u8 = FL_N | FL_Z | FL_C | FL_V;

/// 8-byte C-ABI direct-mapped LUT entry read directly by the MIPS Chained Dispatch Stub.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LutEntry {
    /// `(gba_pc & !1) | u32::from(!is_thumb)`, or `u32::MAX` when empty.
    pub tag: u32,
    /// Native PSP code pointer (`code_buf.as_ptr() + offset`) or simulated VA on host tests.
    pub target_ptr: u32,
}

impl LutEntry {
    const EMPTY: Self = Self {
        tag: u32::MAX,
        target_ptr: 0,
    };
}

struct EmittedBuf {
    words: [u32; MAX_BLOCK_MIPS_INSNS],
    len: usize,
    overflowed: bool,
}

impl EmittedBuf {
    #[inline(always)]
    fn new() -> Self {
        Self {
            words: [0; MAX_BLOCK_MIPS_INSNS],
            len: 0,
            overflowed: false,
        }
    }

    #[inline(always)]
    fn push(&mut self, w: u32) {
        if self.len < MAX_BLOCK_MIPS_INSNS {
            self.words[self.len] = w;
            self.len += 1;
        } else {
            self.overflowed = true;
        }
    }

    #[inline(always)]
    fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    fn patch_branch(&mut self, branch_idx: usize, target_idx: usize) {
        if branch_idx < self.len {
            let rel = (target_idx as isize) - (branch_idx as isize) - 1;
            let imm = (rel as i16) as u16;
            self.words[branch_idx] = (self.words[branch_idx] & 0xFFFF_0000) | (imm as u32);
        }
    }

    #[inline(always)]
    fn as_slice(&self) -> &[u32] {
        &self.words[..self.len]
    }
}

// MIPS O32 register assignment inside compiled chained blocks:
const ZERO: u32 = 0;
const AT: u32 = 1; // scratch 0
const V0: u32 = 2; // remaining GBA cycles (signed i32, counts DOWN; exit when <= 0)
const V1: u32 = 3; // scratch 1 (effective address / ALU result)
const A0: u32 = 4; // persistent *mut CpuContext (preserved across all chained blocks)
const A1: u32 = 5; // persistent *const JitMemMap (preserved across all chained blocks)
const A2: u32 = 6; // scratch / next_gba_pc handed to DISPATCH ($s2) or EXIT ($s3)
const A3: u32 = 7; // live cached CPSR (preserved across all chained blocks)
// $t0..$t7 (8..15) = live cached GBA r0..r7 (preserved across all chained blocks!)
const S0: u32 = 16; // persistent *const LutEntry
const S1: u32 = 17; // persistent initial_budget
const S2: u32 = 18; // persistent &DISPATCH stub
const S3: u32 = 19; // persistent &EXIT stub
const T8: u32 = 24; // scratch 2
const T9: u32 = 25; // scratch 3
const SP: u32 = 29;
const RA: u32 = 31;

#[inline(always)]
const fn gba_low_reg(r: usize) -> u32 {
    8 + (r as u32)
}

#[inline(always)]
pub const fn make_block_tag(gba_pc: u32, is_thumb: bool) -> u32 {
    (gba_pc & !1) | if is_thumb { 0 } else { 1 }
}

// MIPS R4000 / Allegrex instruction encoders
#[inline(always)]
const fn mips_r(rs: u32, rt: u32, rd: u32, shamt: u32, funct: u32) -> u32 {
    (rs << 21) | (rt << 16) | (rd << 11) | (shamt << 6) | funct
}
#[inline(always)]
const fn mips_i(op: u32, rs: u32, rt: u32, imm: u16) -> u32 {
    (op << 26) | (rs << 21) | (rt << 16) | (imm as u32)
}

const fn mips_nop() -> u32 {
    0
}
const fn mips_bgezal(rs: u32, imm: i16) -> u32 {
    mips_i(0x01, rs, 0x11, imm as u16)
}
const fn mips_beq(rs: u32, rt: u32, offset: i16) -> u32 {
    mips_i(0x04, rs, rt, offset as u16)
}
const fn mips_bne(rs: u32, rt: u32, offset: i16) -> u32 {
    mips_i(0x05, rs, rt, offset as u16)
}
const fn mips_blez(rs: u32, offset: i16) -> u32 {
    mips_i(0x06, rs, 0, offset as u16)
}
const fn mips_bgtz(rs: u32, offset: i16) -> u32 {
    mips_i(0x07, rs, 0, offset as u16)
}
const fn mips_addiu(rt: u32, rs: u32, imm: i16) -> u32 {
    mips_i(0x09, rs, rt, imm as u16)
}
const fn mips_sltiu(rt: u32, rs: u32, imm: u16) -> u32 {
    mips_i(0x0B, rs, rt, imm)
}
const fn mips_andi(rt: u32, rs: u32, imm: u16) -> u32 {
    mips_i(0x0C, rs, rt, imm)
}
const fn mips_ori(rt: u32, rs: u32, imm: u16) -> u32 {
    mips_i(0x0D, rs, rt, imm)
}
const fn mips_lui(rt: u32, imm: u16) -> u32 {
    mips_i(0x0F, 0, rt, imm)
}
const fn mips_lb(rt: u32, offset: i16, base: u32) -> u32 {
    mips_i(0x20, base, rt, offset as u16)
}
const fn mips_lh(rt: u32, offset: i16, base: u32) -> u32 {
    mips_i(0x21, base, rt, offset as u16)
}
const fn mips_lw(rt: u32, offset: i16, base: u32) -> u32 {
    mips_i(0x23, base, rt, offset as u16)
}
const fn mips_lbu(rt: u32, offset: i16, base: u32) -> u32 {
    mips_i(0x24, base, rt, offset as u16)
}
const fn mips_lhu(rt: u32, offset: i16, base: u32) -> u32 {
    mips_i(0x25, base, rt, offset as u16)
}
const fn mips_sb(rt: u32, offset: i16, base: u32) -> u32 {
    mips_i(0x28, base, rt, offset as u16)
}
const fn mips_sh(rt: u32, offset: i16, base: u32) -> u32 {
    mips_i(0x29, base, rt, offset as u16)
}
const fn mips_sw(rt: u32, offset: i16, base: u32) -> u32 {
    mips_i(0x2B, base, rt, offset as u16)
}
const fn mips_sll(rd: u32, rt: u32, sa: u32) -> u32 {
    mips_r(0, rt, rd, sa & 31, 0x00)
}
const fn mips_srl(rd: u32, rt: u32, sa: u32) -> u32 {
    mips_r(0, rt, rd, sa & 31, 0x02)
}
const fn mips_sra(rd: u32, rt: u32, sa: u32) -> u32 {
    mips_r(0, rt, rd, sa & 31, 0x03)
}
const fn mips_srlv(rd: u32, rt: u32, rs: u32) -> u32 {
    mips_r(rs, rt, rd, 0, 0x06)
}
const fn mips_jr(rs: u32) -> u32 {
    mips_r(rs, 0, 0, 0, 0x08)
}
const fn mips_mflo(rd: u32) -> u32 {
    mips_r(0, 0, rd, 0, 0x12)
}
const fn mips_multu(rs: u32, rt: u32) -> u32 {
    mips_r(rs, rt, 0, 0, 0x19)
}
const fn mips_addu(rd: u32, rs: u32, rt: u32) -> u32 {
    mips_r(rs, rt, rd, 0, 0x21)
}
const fn mips_subu(rd: u32, rs: u32, rt: u32) -> u32 {
    mips_r(rs, rt, rd, 0, 0x23)
}
const fn mips_and(rd: u32, rs: u32, rt: u32) -> u32 {
    mips_r(rs, rt, rd, 0, 0x24)
}
const fn mips_or(rd: u32, rs: u32, rt: u32) -> u32 {
    mips_r(rs, rt, rd, 0, 0x25)
}
const fn mips_xor(rd: u32, rs: u32, rt: u32) -> u32 {
    mips_r(rs, rt, rd, 0, 0x26)
}
const fn mips_nor(rd: u32, rs: u32, rt: u32) -> u32 {
    mips_r(rs, rt, rd, 0, 0x27)
}
const fn mips_sltu(rd: u32, rs: u32, rt: u32) -> u32 {
    mips_r(rs, rt, rd, 0, 0x2B)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompiledBlock {
    pub gba_pc: u32,
    pub end_pc: u32,
    pub code_offset: usize,
    pub word_len: usize,
    pub gba_cycles: u32,
    pub is_thumb: bool,
    pub iwram_page_mask: u32,
}

#[derive(Clone, Copy)]
struct ScannedOp {
    pc: u32,
    op: u16,
    op2: u16,
    size: u32,
    cycles: u32,
    read_low: u8,
    write_low: u8,
    reads_flags: u8,
    writes_flags: u8,
    can_bail: bool,
    is_mem_write: bool,
    is_mem_read: bool,
    writes_hi_or_sp: bool,
    is_branch: bool,
    branch_cond: u8,
    branch_target: u32,
    is_bl: bool,
    is_bx: bool,
    is_pop_pc: bool,
    is_terminator: bool,
}

impl Default for ScannedOp {
    fn default() -> Self {
        Self {
            pc: 0,
            op: 0,
            op2: 0,
            size: 2,
            cycles: 1,
            read_low: 0,
            write_low: 0,
            reads_flags: 0,
            writes_flags: 0,
            can_bail: false,
            is_mem_write: false,
            is_mem_read: false,
            writes_hi_or_sp: false,
            is_branch: false,
            branch_cond: 14,
            branch_target: 0,
            is_bl: false,
            is_bx: false,
            is_pop_pc: false,
            is_terminator: false,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ArmKind {
    DataProc,
    Mul,
    SingleXfer,
    HalfXfer,
    Branch,
    Bx,
}

#[derive(Clone, Copy)]
struct ScannedArmOp {
    pc: u32,
    op: u32,
    cond: u8,
    kind: ArmKind,
    cycles: u32,
    reads_flags: u8,
    writes_flags: u8,
    can_bail: bool,
    is_branch: bool,
    branch_target: u32,
    is_terminator: bool,
}

impl Default for ScannedArmOp {
    fn default() -> Self {
        Self {
            pc: 0,
            op: 0,
            cond: 0xE,
            kind: ArmKind::DataProc,
            cycles: 1,
            reads_flags: 0,
            writes_flags: 0,
            can_bail: false,
            is_branch: false,
            branch_target: 0,
            is_terminator: false,
        }
    }
}

#[inline(always)]
fn cond_read_flags(cond: u8) -> u8 {
    match cond & 0xF {
        0x0 | 0x1 => FL_Z,
        0x2 | 0x3 => FL_C,
        0x4 | 0x5 => FL_N,
        0x6 | 0x7 => FL_V,
        0x8 | 0x9 => FL_C | FL_Z,
        0xA | 0xB => FL_N | FL_V,
        0xC | 0xD => FL_Z | FL_N | FL_V,
        _ => 0,
    }
}

/// Decodes static metadata of a single Thumb instruction for Pass 1 scanning & liveness.
fn scan_thumb_op(pc: u32, op: u16, next_op: Option<u16>, allow_pc_load: bool) -> Option<ScannedOp> {
    let mut info = ScannedOp {
        pc,
        op,
        ..Default::default()
    };
    let pc4 = pc.wrapping_add(4);

    match op >> 13 {
        // Format 1 & 2: Shift imm5, ADD/SUB reg/imm3
        0b000 => {
            let rd = (op & 7) as u8;
            let rs = ((op >> 3) & 7) as u8;
            if (op & 0x1800) == 0x1800 {
                let imm = (op & 0x0400) != 0;
                let rn = ((op >> 6) & 7) as u8;
                info.read_low = (1 << rs) | if imm { 0 } else { 1 << rn };
                info.write_low = 1 << rd;
                info.writes_flags = FL_ALL;
            } else {
                let stype = (op >> 11) & 3;
                let sa = (op >> 6) & 0x1F;
                info.read_low = 1 << rs;
                info.write_low = 1 << rd;
                info.writes_flags = if stype == 0 && sa == 0 { FL_NZ } else { FL_NZC };
            }
            Some(info)
        }
        // Format 3: MOV / CMP / ADD / SUB imm8
        0b001 => {
            let rd = ((op >> 8) & 7) as u8;
            match (op >> 11) & 3 {
                0 => {
                    info.write_low = 1 << rd;
                    info.writes_flags = FL_NZ;
                }
                1 => {
                    info.read_low = 1 << rd;
                    info.writes_flags = FL_ALL;
                }
                _ => {
                    info.read_low = 1 << rd;
                    info.write_low = 1 << rd;
                    info.writes_flags = FL_ALL;
                }
            }
            Some(info)
        }
        // Formats 4..8
        0b010 => {
            if (op & 0xFC00) == 0x4000 {
                let rd = (op & 7) as u8;
                let rs = ((op >> 3) & 7) as u8;
                match (op >> 6) & 0xF {
                    0x0 | 0x1 | 0xC | 0xD | 0xE => {
                        info.read_low = (1 << rd) | (1 << rs);
                        info.write_low = 1 << rd;
                        info.writes_flags = FL_NZ;
                        Some(info)
                    }
                    0x8 => {
                        info.read_low = (1 << rd) | (1 << rs);
                        info.writes_flags = FL_NZ;
                        Some(info)
                    }
                    0x9 => {
                        info.read_low = 1 << rs;
                        info.write_low = 1 << rd;
                        info.writes_flags = FL_ALL;
                        Some(info)
                    }
                    0xA | 0xB => {
                        info.read_low = (1 << rd) | (1 << rs);
                        info.writes_flags = FL_ALL;
                        Some(info)
                    }
                    0xF => {
                        info.read_low = 1 << rs;
                        info.write_low = 1 << rd;
                        info.writes_flags = FL_NZ;
                        Some(info)
                    }
                    0x5 | 0x6 => {
                        info.read_low = (1 << rd) | (1 << rs);
                        info.write_low = 1 << rd;
                        info.reads_flags = FL_C;
                        info.writes_flags = FL_ALL;
                        Some(info)
                    }
                    _ => None,
                }
            } else if (op & 0xFC00) == 0x4400 {
                let h1 = ((op >> 7) & 1) as u8;
                let h2 = ((op >> 6) & 1) as u8;
                let rd = (op & 7) as u8 | (h1 << 3);
                let rs = ((op >> 3) & 7) as u8 | (h2 << 3);
                match (op >> 8) & 3 {
                    0 => {
                        if rd == 15 {
                            return None;
                        }
                        if rd < 8 {
                            info.read_low |= 1 << rd;
                            info.write_low |= 1 << rd;
                        } else {
                            info.writes_hi_or_sp = true;
                        }
                        if rs < 8 {
                            info.read_low |= 1 << rs;
                        }
                        Some(info)
                    }
                    1 => {
                        if rd < 8 {
                            info.read_low |= 1 << rd;
                        }
                        if rs < 8 {
                            info.read_low |= 1 << rs;
                        }
                        info.writes_flags = FL_ALL;
                        Some(info)
                    }
                    2 => {
                        if rd == 15 {
                            return None;
                        }
                        if rs < 8 {
                            info.read_low |= 1 << rs;
                        }
                        if rd < 8 {
                            info.write_low |= 1 << rd;
                        } else {
                            info.writes_hi_or_sp = true;
                        }
                        Some(info)
                    }
                    _ => {
                        if rs < 8 {
                            info.read_low |= 1 << rs;
                        }
                        info.cycles = 3;
                        info.is_bx = true;
                        info.is_terminator = true;
                        Some(info)
                    }
                }
            } else if (op & 0xF800) == 0x4800 {
                if !allow_pc_load {
                    return None;
                }
                let rd = ((op >> 8) & 7) as u8;
                info.write_low = 1 << rd;
                info.cycles = 3;
                Some(info)
            } else {
                let rd = (op & 7) as u8;
                let rb = ((op >> 3) & 7) as u8;
                let ro = ((op >> 6) & 7) as u8;
                let sub = (op >> 9) & 7;
                let is_store = sub <= 0b010;
                info.read_low = (1 << rb) | (1 << ro) | if is_store { 1 << rd } else { 0 };
                info.write_low = if is_store { 0 } else { 1 << rd };
                info.cycles = 3;
                info.can_bail = true;
                info.is_mem_write = is_store;
                info.is_mem_read = !is_store;
                Some(info)
            }
        }
        // Format 9: Load/store immediate offset
        0b011 => {
            let rd = (op & 7) as u8;
            let rb = ((op >> 3) & 7) as u8;
            let load = (op & 0x0800) != 0;
            info.read_low = (1 << rb) | if load { 0 } else { 1 << rd };
            info.write_low = if load { 1 << rd } else { 0 };
            info.cycles = 3;
            info.can_bail = true;
            info.is_mem_write = !load;
            info.is_mem_read = load;
            Some(info)
        }
        // Format 10 & 11: Halfword load/store & SP-relative load/store
        0b100 => {
            let load = (op & 0x0800) != 0;
            if (op & 0xF000) == 0x8000 {
                let rd = (op & 7) as u8;
                let rb = ((op >> 3) & 7) as u8;
                info.read_low = (1 << rb) | if load { 0 } else { 1 << rd };
                info.write_low = if load { 1 << rd } else { 0 };
            } else {
                let rd = ((op >> 8) & 7) as u8;
                info.read_low = if load { 0 } else { 1 << rd };
                info.write_low = if load { 1 << rd } else { 0 };
            }
            info.cycles = 3;
            info.can_bail = true;
            info.is_mem_write = !load;
            info.is_mem_read = load;
            Some(info)
        }
        // Format 12, 13, 14: ADD PC/SP, ADD SP, PUSH/POP
        0b101 => {
            if (op & 0xF000) == 0xA000 {
                let rd = ((op >> 8) & 7) as u8;
                info.write_low = 1 << rd;
                Some(info)
            } else if (op & 0xFF00) == 0xB000 {
                info.writes_hi_or_sp = true;
                Some(info)
            } else if (op & 0xF600) == 0xB400 {
                let pop = (op & 0x0800) != 0;
                let r_bit = (op & 0x0100) != 0;
                let rlist = (op & 0xFF) as u8;
                if rlist == 0 && !r_bit {
                    return None;
                }
                info.writes_hi_or_sp = true;
                if pop {
                    info.write_low = rlist;
                    info.is_mem_read = true;
                    if r_bit {
                        info.is_pop_pc = true;
                        info.is_terminator = true;
                    }
                } else {
                    info.read_low = rlist;
                    info.is_mem_write = true;
                }
                info.cycles = 3;
                info.can_bail = true;
                Some(info)
            } else {
                None
            }
        }
        // Format 15, 16, 17: LDMIA/STMIA, Bcc, SWI
        0b110 => {
            if (op & 0xF000) == 0xC000 {
                // Format 15: LDMIA / STMIA (crucial for SoundMainRAM_NoReverb_Loop!)
                let load = (op & 0x0800) != 0;
                let rb = ((op >> 8) & 7) as u8;
                let rlist = (op & 0xFF) as u8;
                if rlist == 0 {
                    return None;
                }
                info.read_low = (1 << rb) | if load { 0 } else { rlist };
                info.write_low = (1 << rb) | if load { rlist } else { 0 };
                info.cycles = 3;
                info.can_bail = true;
                info.is_mem_write = !load;
                info.is_mem_read = load;
                Some(info)
            } else if (op & 0xFF00) == 0xDF00 {
                None
            } else {
                let cond = ((op >> 8) & 0xF) as u8;
                if cond >= 0xE {
                    return None;
                }
                let off = ((op & 0xFF) as i8 as i32) << 1;
                info.is_branch = true;
                info.branch_cond = cond;
                info.branch_target = pc4.wrapping_add(off as u32) & !1;
                info.reads_flags = cond_read_flags(cond);
                info.cycles = 1;
                Some(info)
            }
        }
        // Format 18 & 19: Unconditional B & BL pair
        _ => {
            if (op & 0xF800) == 0xE000 {
                let raw = (op & 0x07FF) as u32;
                let off = (((raw << 21) as i32) >> 20) as u32;
                info.is_branch = true;
                info.branch_cond = 14;
                info.branch_target = pc4.wrapping_add(off) & !1;
                info.cycles = 3;
                info.is_terminator = true;
                Some(info)
            } else if (op & 0xF800) == 0xF000 {
                let op2 = next_op?;
                if (op2 & 0xF800) != 0xF800 {
                    return None;
                }
                let raw1 = (op & 0x07FF) as u32;
                let hi = (((raw1 << 21) as i32) >> 9) as u32;
                let lo = ((op2 & 0x07FF) as u32) << 1;
                info.op2 = op2;
                info.size = 4;
                info.cycles = 4;
                info.is_bl = true;
                info.branch_target = pc4.wrapping_add(hi).wrapping_add(lo) & !1;
                info.is_terminator = true;
                Some(info)
            } else {
                None
            }
        }
    }
}

/// Decodes static metadata of a single ARM32 instruction for Pass 1 scanning & liveness.
fn scan_arm_op(pc: u32, op: u32) -> Option<ScannedArmOp> {
    let cond = ((op >> 28) & 0xF) as u8;
    if cond == 0xF {
        return None;
    }
    let cond_fl = cond_read_flags(cond);
    let mut info = ScannedArmOp {
        pc,
        op,
        cond,
        reads_flags: cond_fl,
        ..Default::default()
    };

    // BX Rm
    if (op & 0x0FFF_FFF0) == 0x012F_FF10 {
        info.kind = ArmKind::Bx;
        info.cycles = 3;
        info.is_terminator = cond == 0xE;
        return Some(info);
    }

    // SWI -> interpreter
    if (op & 0x0F00_0000) == 0x0F00_0000 {
        return None;
    }

    // B / BL
    if (op & 0x0E00_0000) == 0x0A00_0000 {
        let is_link = (op & 0x0100_0000) != 0;
        let signed = (((op & 0x00FF_FFFF) << 8) as i32) >> 6;
        let target = pc.wrapping_add(8).wrapping_add(signed as u32) & !3;
        info.kind = ArmKind::Branch;
        info.is_branch = !is_link;
        info.branch_target = target;
        info.cycles = if cond == 0xE || is_link { 3 } else { 1 };
        info.is_terminator = cond == 0xE;
        return Some(info);
    }

    // LDM / STM -> interpreter
    if (op & 0x0E00_0000) == 0x0800_0000 {
        return None;
    }

    // Single Data Transfer (LDR / STR / LDRB / STRB)
    if (op & 0x0C00_0000) == 0x0400_0000 {
        let reg_off = (op & (1 << 25)) != 0;
        let pre = (op & (1 << 24)) != 0;
        let writeback = (op & (1 << 21)) != 0;
        let rd = ((op >> 12) & 0xF) as usize;
        let rn = ((op >> 16) & 0xF) as usize;
        // Skip LDR/STR into PC, user-mode translate (P=0,W=1), or reg-shift offset
        if rd == 15 || (!pre && writeback) {
            return None;
        }
        if reg_off && (op & (1 << 4)) != 0 {
            return None;
        }
        if reg_off && ((op & 0xF) as usize == 15) {
            return None;
        }
        // Skip writeback onto PC or rm==rn ambiguity on reg-offset writeback
        if (!pre || writeback) && (rn == 15 || (reg_off && ((op & 0xF) as usize == rn))) {
            return None;
        }
        info.kind = ArmKind::SingleXfer;
        info.cycles = 3;
        info.can_bail = true;
        return Some(info);
    }

    // Multiply / Halfword-Signed Data Transfer
    if (op & 0x0E00_0000) == 0x0000_0000 && (op & 0x0000_0090) == 0x0000_0090 {
        // MUL / MLA
        if (op & 0x0FC0_00F0) == 0x0000_0090 {
            let rd = ((op >> 16) & 0xF) as usize;
            let rn = ((op >> 12) & 0xF) as usize;
            let rs = ((op >> 8) & 0xF) as usize;
            let rm = (op & 0xF) as usize;
            if rd == 15 || rn == 15 || rs == 15 || rm == 15 {
                return None;
            }
            let s = (op & (1 << 20)) != 0;
            info.kind = ArmKind::Mul;
            info.cycles = 3;
            info.writes_flags = if s { FL_NZ } else { 0 };
            return Some(info);
        }
        // Reject UMULL/SMULL/SWP
        if (op & 0x0F80_00F0) == 0x0080_0090 || (op & 0x0FB0_0FF0) == 0x0100_0090 {
            return None;
        }
        // Halfword / Signed Byte Transfer (LDRH / STRH / LDRSB / LDRSH)
        let pre = (op & (1 << 24)) != 0;
        let imm = (op & (1 << 22)) != 0;
        let writeback = (op & (1 << 21)) != 0;
        let load = (op & (1 << 20)) != 0;
        let rn = ((op >> 16) & 0xF) as usize;
        let rd = ((op >> 12) & 0xF) as usize;
        let sh = (op >> 5) & 3;
        if sh == 0 || (!load && sh != 1) || rd == 15 || (!pre && writeback) {
            return None;
        }
        if !imm && ((op & 0xF) as usize == 15) {
            return None;
        }
        if (!pre || writeback) && (rn == 15 || (!imm && ((op & 0xF) as usize == rn))) {
            return None;
        }
        info.kind = ArmKind::HalfXfer;
        info.cycles = 3;
        info.can_bail = true;
        return Some(info);
    }

    // MRS / MSR -> interpreter
    if (op & 0x0FBF_0FFF) == 0x010F_0000
        || ((op & 0x0DB0_F000) == 0x0120_F000 && ((op & (1 << 25)) != 0 || (op & 0x0000_0FF0) == 0))
    {
        return None;
    }

    // ARM Data Processing
    if (op & 0x0C00_0000) == 0x0000_0000 {
        let imm = (op & (1 << 25)) != 0;
        let opcode = (op >> 21) & 0xF;
        let s = (op & (1 << 20)) != 0;
        let rd = ((op >> 12) & 0xF) as usize;
        // Skip register-specified shift amounts (rare) and S=1 writes to PC (IRQ return)
        if !imm && (op & (1 << 4)) != 0 {
            return None;
        }
        if rd == 15 && (s || matches!(opcode, 0x8..=0xB)) {
            return None;
        }
        // Only allow simple MOV/ADD/SUB into PC when rd == 15 && !s
        if rd == 15 && !matches!(opcode, 0x2 | 0x4 | 0xD) {
            return None;
        }
        info.kind = ArmKind::DataProc;
        info.cycles = if rd == 15 { 3 } else { 1 };
        info.is_terminator = rd == 15 && cond == 0xE;
        if matches!(opcode, 0x5..=0x7) {
            info.reads_flags |= FL_C;
        }
        // RRX (imm==0, shift_type==3, shift_amt==0) reads FL_C!
        if !imm && ((op >> 5) & 3) == 3 && ((op >> 7) & 0x1F) == 0 {
            info.reads_flags |= FL_C;
        }
        if s || matches!(opcode, 0x8..=0xB) {
            info.writes_flags = match opcode {
                0x2 | 0x3 | 0x4 | 0x5 | 0x6 | 0x7 | 0xA | 0xB => FL_ALL,
                _ => FL_NZC,
            };
        }
        return Some(info);
    }

    None
}

pub struct MipsDynarec {
    code_buf: Vec<u32>,
    capacity_words: usize,
    lookup_table: Vec<Option<CompiledBlock>>,
    native_lut: Vec<LutEntry>,
    rejected_tags: Vec<u32>,
    hint_addrs: Vec<u32>,
    pub compiled_count: u32,
    pub executed_blocks: u64,
    pub iwram_code_mask: u32,
    pub has_iwram_blocks: bool,
    pub cache_flushed_since_sync: bool,
}

impl MipsDynarec {
    pub fn new(capacity_bytes: usize) -> Self {
        let capacity_words = (capacity_bytes / 4).max(1024);
        let mut code_buf = Vec::with_capacity(capacity_words);
        Self::emit_trampoline(&mut code_buf);
        Self {
            code_buf,
            capacity_words,
            lookup_table: vec![None; LOOKUP_TABLE_LEN],
            native_lut: vec![LutEntry::EMPTY; LOOKUP_TABLE_LEN],
            rejected_tags: vec![u32::MAX; LOOKUP_TABLE_LEN],
            hint_addrs: Vec::new(),
            compiled_count: 0,
            executed_blocks: 0,
            iwram_code_mask: 0,
            has_iwram_blocks: false,
            cache_flushed_since_sync: true, // Flush initial trampoline before first PSP run
        }
    }

    /// Emits the permanent 64-word position-independent MIPS Chained Runner Trampoline
    /// at `code_buf[0..TRAMPOLINE_WORDS]`:
    /// `extern "C" fn(*mut CpuContext, *const JitMemMap, *const LutEntry, i32) -> u32`
    fn emit_trampoline(buf: &mut Vec<u32>) {
        buf.clear();
        const BAL_RA_IDX: i16 = 11;
        const DISPATCH_IDX: i16 = 23;
        const EXIT_IDX: i16 = 40;

        // 0..12: O32 prologue + PIC load of $s2=&DISPATCH and $s3=&EXIT
        buf.push(mips_addiu(SP, SP, -32)); // 0
        buf.push(mips_sw(RA, 28, SP)); // 1
        buf.push(mips_sw(S0, 0, SP)); // 2
        buf.push(mips_sw(S1, 4, SP)); // 3
        buf.push(mips_sw(S2, 8, SP)); // 4
        buf.push(mips_sw(S3, 12, SP)); // 5
        buf.push(mips_or(S0, A2, ZERO)); // 6: $s0 = lut_ptr
        buf.push(mips_or(S1, A3, ZERO)); // 7: $s1 = initial_budget
        buf.push(mips_or(V0, A3, ZERO)); // 8: $v0 = remaining_cycles
        buf.push(mips_bgezal(ZERO, 1)); // 9: $ra = PC of index 11
        buf.push(mips_nop()); // 10: delay slot
        buf.push(mips_addiu(S2, RA, (DISPATCH_IDX - BAL_RA_IDX) * 4)); // 11: $s2 = &DISPATCH
        buf.push(mips_addiu(S3, RA, (EXIT_IDX - BAL_RA_IDX) * 4)); // 12: $s3 = &EXIT

        // 13..22: Load live GBA r0..r7, CPSR, and initial PC ONCE
        for r in 0..8usize {
            buf.push(mips_lw(gba_low_reg(r), (r as i16) * 4, A0)); // 13..20
        }
        buf.push(mips_lw(A3, 64, A0)); // 21: $a3 = live CPSR
        buf.push(mips_lw(A2, 60, A0)); // 22: $a2 = initial GBA PC

        // 23..39: DISPATCH ($s2) — 17-word block-to-block chainer (Thumb + ARM unified!)
        debug_assert_eq!(buf.len(), DISPATCH_IDX as usize);
        buf.push(mips_blez(V0, EXIT_IDX - DISPATCH_IDX - 1)); // 23: budget <= 0 -> EXIT
        buf.push(mips_andi(AT, A3, FLAG_T as u16)); // 24 (delay slot): CPSR & FLAG_T
        buf.push(mips_sltiu(AT, AT, 1)); // 25: 1 if ARM, 0 if Thumb
        buf.push(mips_or(V1, A2, AT)); // 26: tag = pc | is_arm
        buf.push(mips_srl(AT, V1, 1)); // 27
        buf.push(mips_srl(T8, V1, 13)); // 28
        buf.push(mips_xor(AT, AT, T8)); // 29
        buf.push(mips_srl(T8, V1, 22)); // 30: mix ROM/IWRAM region bits to avoid collisions
        buf.push(mips_xor(AT, AT, T8)); // 31
        buf.push(mips_andi(AT, AT, LOOKUP_TABLE_MASK as u16)); // 32: slot
        buf.push(mips_sll(AT, AT, 3)); // 33: slot * 8
        buf.push(mips_addu(AT, S0, AT)); // 34: &lut[slot]
        buf.push(mips_lw(T8, 0, AT)); // 35: entry.tag
        buf.push(mips_bne(T8, V1, EXIT_IDX - 36 - 1)); // 36: miss -> EXIT
        buf.push(mips_lw(T9, 4, AT)); // 37 (delay slot): entry.target_ptr
        buf.push(mips_jr(T9)); // 38: CHAIN!
        buf.push(mips_nop()); // 39

        // 40..57: EXIT ($s3) — flush live regs once & return cycles_consumed
        debug_assert_eq!(buf.len(), EXIT_IDX as usize);
        for r in 0..8usize {
            buf.push(mips_sw(gba_low_reg(r), (r as i16) * 4, A0)); // 38..45
        }
        buf.push(mips_sw(A2, 60, A0)); // 46: r[15] = current PC
        buf.push(mips_sw(A3, 64, A0)); // 47: CPSR
        buf.push(mips_subu(V0, S1, V0)); // 48: cycles_consumed = initial - remaining
        buf.push(mips_lw(S0, 0, SP)); // 49
        buf.push(mips_lw(S1, 4, SP)); // 50
        buf.push(mips_lw(S2, 8, SP)); // 51
        buf.push(mips_lw(S3, 12, SP)); // 52
        buf.push(mips_lw(RA, 28, SP)); // 53
        buf.push(mips_jr(RA)); // 54
        buf.push(mips_addiu(SP, SP, 32)); // 55 (delay slot)

        while buf.len() < TRAMPOLINE_WORDS {
            buf.push(mips_nop());
        }
    }

    #[inline(always)]
    fn ptr_for_offset(&self, offset: usize) -> u32 {
        #[cfg(target_os = "psp")]
        {
            unsafe { self.code_buf.as_ptr().add(offset) as u32 }
        }
        #[cfg(not(target_os = "psp"))]
        {
            SIM_CODE_VA.wrapping_add((offset as u32) * 4)
        }
    }

    #[inline(always)]
    fn hash_slot(tag: u32) -> usize {
        (((tag >> 1) ^ (tag >> 13) ^ (tag >> 22)) as usize) & LOOKUP_TABLE_MASK
    }

    #[inline(always)]
    pub fn is_rejected_mode(&self, gba_pc: u32, is_thumb: bool) -> bool {
        let tag = make_block_tag(gba_pc, is_thumb);
        self.rejected_tags[Self::hash_slot(tag)] == tag
    }

    #[inline(always)]
    pub fn is_rejected(&self, gba_pc: u32) -> bool {
        self.is_rejected_mode(gba_pc, true)
    }

    pub fn code_bytes_used(&self) -> usize {
        self.code_buf.len() * 4
    }

    pub fn code_buf_ptr(&self) -> *const u32 {
        self.code_buf.as_ptr()
    }

    pub fn code_buf_capacity_bytes(&self) -> usize {
        self.capacity_words * 4
    }

    pub fn seed_hints(&mut self, hints: &[BlockHint]) {
        self.hint_addrs.clear();
        for h in hints {
            self.hint_addrs.push(h.addr);
        }
    }

    pub fn hint_count(&self) -> usize {
        self.hint_addrs.len()
    }

    pub fn is_hinted(&self, gba_pc: u32) -> bool {
        self.hint_addrs.binary_search(&gba_pc).is_ok()
    }

    /// Emits MIPS code to load a 32-bit constant into `reg`.
    fn emit_li32(out: &mut EmittedBuf, reg: u32, val: u32) {
        if val <= 0xFFFF {
            out.push(mips_ori(reg, ZERO, val as u16));
        } else if (val as i32) >= -32768 && (val as i32) < 0 {
            out.push(mips_addiu(reg, ZERO, val as i16));
        } else {
            out.push(mips_lui(reg, (val >> 16) as u16));
            if (val & 0xFFFF) != 0 {
                out.push(mips_ori(reg, reg, (val & 0xFFFF) as u16));
            }
        }
    }

    /// Updates ONLY the live subset of CPSR N & Z in cached `$a3` from `res_reg`.
    fn emit_update_nz_live(out: &mut EmittedBuf, res_reg: u32, live: u8) {
        let mask = live & FL_NZ;
        if mask == 0 {
            return;
        }
        let clear_hi: u16 = !(if (mask & FL_N) != 0 { 0x8000 } else { 0 })
            & !(if (mask & FL_Z) != 0 { 0x4000 } else { 0 });
        out.push(mips_lui(AT, clear_hi));
        out.push(mips_ori(AT, AT, 0xFFFF));
        out.push(mips_and(A3, A3, AT));
        if (mask & FL_N) != 0 {
            out.push(mips_lui(AT, 0x8000));
            out.push(mips_and(AT, res_reg, AT));
            out.push(mips_or(A3, A3, AT));
        }
        if (mask & FL_Z) != 0 {
            out.push(mips_sltiu(AT, res_reg, 1));
            out.push(mips_sll(AT, AT, 30));
            out.push(mips_or(A3, A3, AT));
        }
    }

    /// Updates ONLY the live subset of CPSR N, Z, C (carry in bit 0 of `carry_reg`) in `$a3`.
    fn emit_update_nzc_live(out: &mut EmittedBuf, res_reg: u32, carry_reg: u32, live: u8) {
        let mask = live & FL_NZC;
        if mask == 0 {
            return;
        }
        let clear_hi: u16 = !(if (mask & FL_N) != 0 { 0x8000 } else { 0 })
            & !(if (mask & FL_Z) != 0 { 0x4000 } else { 0 })
            & !(if (mask & FL_C) != 0 { 0x2000 } else { 0 });
        out.push(mips_lui(AT, clear_hi));
        out.push(mips_ori(AT, AT, 0xFFFF));
        out.push(mips_and(A3, A3, AT));
        if (mask & FL_N) != 0 {
            out.push(mips_lui(AT, 0x8000));
            out.push(mips_and(AT, res_reg, AT));
            out.push(mips_or(A3, A3, AT));
        }
        if (mask & FL_Z) != 0 {
            out.push(mips_sltiu(AT, res_reg, 1));
            out.push(mips_sll(AT, AT, 30));
            out.push(mips_or(A3, A3, AT));
        }
        if (mask & FL_C) != 0 {
            out.push(mips_andi(AT, carry_reg, 1));
            out.push(mips_sll(AT, AT, 29));
            out.push(mips_or(A3, A3, AT));
        }
    }

    /// Updates ONLY the live subset of CPSR N, Z, C, V for `res = lhs + rhs` (`lhs=T8, rhs=T9, res=V1`).
    fn emit_update_nzcv_add_live(out: &mut EmittedBuf, live: u8) {
        let mask = live & FL_ALL;
        if mask == 0 {
            return;
        }
        let clear_hi: u16 = !(if (mask & FL_N) != 0 { 0x8000 } else { 0 })
            & !(if (mask & FL_Z) != 0 { 0x4000 } else { 0 })
            & !(if (mask & FL_C) != 0 { 0x2000 } else { 0 })
            & !(if (mask & FL_V) != 0 { 0x1000 } else { 0 });
        out.push(mips_lui(AT, clear_hi));
        out.push(mips_ori(AT, AT, 0xFFFF));
        out.push(mips_and(A3, A3, AT));
        if (mask & FL_N) != 0 {
            out.push(mips_lui(AT, 0x8000));
            out.push(mips_and(AT, V1, AT));
            out.push(mips_or(A3, A3, AT));
        }
        if (mask & FL_Z) != 0 {
            out.push(mips_sltiu(AT, V1, 1));
            out.push(mips_sll(AT, AT, 30));
            out.push(mips_or(A3, A3, AT));
        }
        if (mask & FL_C) != 0 {
            out.push(mips_sltu(AT, V1, T8));
            out.push(mips_sll(AT, AT, 29));
            out.push(mips_or(A3, A3, AT));
        }
        if (mask & FL_V) != 0 {
            out.push(mips_xor(AT, T8, T9));
            out.push(mips_nor(AT, AT, ZERO));
            out.push(mips_xor(T9, T8, V1));
            out.push(mips_and(AT, AT, T9));
            out.push(mips_srl(AT, AT, 31));
            out.push(mips_sll(AT, AT, 28));
            out.push(mips_or(A3, A3, AT));
        }
    }

    /// Updates ONLY the live subset of CPSR N, Z, C, V for `res = lhs - rhs` (`lhs=T8, rhs=T9, res=V1`).
    fn emit_update_nzcv_sub_live(out: &mut EmittedBuf, live: u8) {
        let mask = live & FL_ALL;
        if mask == 0 {
            return;
        }
        let clear_hi: u16 = !(if (mask & FL_N) != 0 { 0x8000 } else { 0 })
            & !(if (mask & FL_Z) != 0 { 0x4000 } else { 0 })
            & !(if (mask & FL_C) != 0 { 0x2000 } else { 0 })
            & !(if (mask & FL_V) != 0 { 0x1000 } else { 0 });
        out.push(mips_lui(AT, clear_hi));
        out.push(mips_ori(AT, AT, 0xFFFF));
        out.push(mips_and(A3, A3, AT));
        if (mask & FL_N) != 0 {
            out.push(mips_lui(AT, 0x8000));
            out.push(mips_and(AT, V1, AT));
            out.push(mips_or(A3, A3, AT));
        }
        if (mask & FL_Z) != 0 {
            out.push(mips_sltiu(AT, V1, 1));
            out.push(mips_sll(AT, AT, 30));
            out.push(mips_or(A3, A3, AT));
        }
        if (mask & FL_C) != 0 {
            out.push(mips_sltu(AT, T8, T9));
            out.push(mips_sltiu(AT, AT, 1));
            out.push(mips_sll(AT, AT, 29));
            out.push(mips_or(A3, A3, AT));
        }
        if (mask & FL_V) != 0 {
            out.push(mips_xor(AT, T8, T9));
            out.push(mips_xor(T9, T8, V1));
            out.push(mips_and(AT, AT, T9));
            out.push(mips_srl(AT, AT, 31));
            out.push(mips_sll(AT, AT, 28));
            out.push(mips_or(A3, A3, AT));
        }
    }

    /// Emits MIPS condition test setting `AT != 0` when ARM condition `cond` is TRUE (from `$a3`).
    fn emit_cond_test(out: &mut EmittedBuf, cond: u8) {
        match cond & 0xF {
            0x0 => {
                out.push(mips_srl(AT, A3, 30));
                out.push(mips_andi(AT, AT, 1));
            }
            0x1 => {
                out.push(mips_srl(AT, A3, 30));
                out.push(mips_andi(AT, AT, 1));
                out.push(mips_sltiu(AT, AT, 1));
            }
            0x2 => {
                out.push(mips_srl(AT, A3, 29));
                out.push(mips_andi(AT, AT, 1));
            }
            0x3 => {
                out.push(mips_srl(AT, A3, 29));
                out.push(mips_andi(AT, AT, 1));
                out.push(mips_sltiu(AT, AT, 1));
            }
            0x4 => {
                out.push(mips_srl(AT, A3, 31));
            }
            0x5 => {
                out.push(mips_srl(AT, A3, 31));
                out.push(mips_sltiu(AT, AT, 1));
            }
            0x6 => {
                out.push(mips_srl(AT, A3, 28));
                out.push(mips_andi(AT, AT, 1));
            }
            0x7 => {
                out.push(mips_srl(AT, A3, 28));
                out.push(mips_andi(AT, AT, 1));
                out.push(mips_sltiu(AT, AT, 1));
            }
            0x8 => {
                out.push(mips_srl(AT, A3, 29));
                out.push(mips_andi(AT, AT, 3));
                out.push(mips_addiu(AT, AT, -1));
                out.push(mips_sltiu(AT, AT, 1));
            }
            0x9 => {
                out.push(mips_srl(AT, A3, 29));
                out.push(mips_andi(AT, AT, 3));
                out.push(mips_addiu(AT, AT, -1));
            }
            0xA => {
                out.push(mips_srl(T8, A3, 31));
                out.push(mips_srl(T9, A3, 28));
                out.push(mips_xor(AT, T8, T9));
                out.push(mips_andi(AT, AT, 1));
                out.push(mips_sltiu(AT, AT, 1));
            }
            0xB => {
                out.push(mips_srl(T8, A3, 31));
                out.push(mips_srl(T9, A3, 28));
                out.push(mips_xor(AT, T8, T9));
                out.push(mips_andi(AT, AT, 1));
            }
            0xC => {
                out.push(mips_srl(T8, A3, 31));
                out.push(mips_srl(T9, A3, 28));
                out.push(mips_xor(AT, T8, T9));
                out.push(mips_srl(T8, A3, 30));
                out.push(mips_or(AT, AT, T8));
                out.push(mips_andi(AT, AT, 1));
                out.push(mips_sltiu(AT, AT, 1));
            }
            _ => {
                out.push(mips_srl(T8, A3, 31));
                out.push(mips_srl(T9, A3, 28));
                out.push(mips_xor(AT, T8, T9));
                out.push(mips_srl(T8, A3, 30));
                out.push(mips_or(AT, AT, T8));
                out.push(mips_andi(AT, AT, 1));
            }
        }
    }

    /// Emits inline fast-path memory load (`addr` in `V1`, result stored into `dst_reg`).
    /// Does NOT touch `$a2`, so ARM callers may pass `dst_reg == A2` for `r8..r14`.
    fn emit_fast_load(
        out: &mut EmittedBuf,
        dst_reg: u32,
        width: u8, // 1=u8, 2=u16, 4=u32, 0x81=i8, 0x82=i16
        bail_branches: &mut Vec<usize>,
    ) {
        let align_mask = match width & 0x0F {
            4 => 3u16,
            2 => 1u16,
            _ => 0u16,
        };
        if align_mask != 0 {
            out.push(mips_andi(AT, V1, align_mask));
            bail_branches.push(out.len());
            out.push(mips_bne(AT, ZERO, 0));
            out.push(mips_nop());
        }

        out.push(mips_srl(T8, V1, 24));

        // 1. IWRAM (region == 3)
        out.push(mips_addiu(AT, T8, -3));
        let not_iwram = out.len();
        out.push(mips_bne(AT, ZERO, 0));
        out.push(mips_nop());
        out.push(mips_lw(T9, 12, A1)); // iwram_ptr
        out.push(mips_andi(AT, V1, 0x7FFF));
        out.push(mips_addu(AT, T9, AT));
        Self::emit_load_insn(out, dst_reg, AT, width);
        let done_from_iwram = out.len();
        out.push(mips_beq(ZERO, ZERO, 0));
        out.push(mips_nop());

        // 2. EWRAM (region == 2)
        out.patch_branch(not_iwram, out.len());
        out.push(mips_addiu(AT, T8, -2));
        let not_ewram = out.len();
        out.push(mips_bne(AT, ZERO, 0));
        out.push(mips_nop());
        out.push(mips_lw(T9, 8, A1)); // ewram_ptr
        out.push(mips_lui(AT, 0x0003));
        out.push(mips_ori(AT, AT, 0xFFFF));
        out.push(mips_and(AT, V1, AT));
        out.push(mips_addu(AT, T9, AT));
        Self::emit_load_insn(out, dst_reg, AT, width);
        let done_from_ewram = out.len();
        out.push(mips_beq(ZERO, ZERO, 0));
        out.push(mips_nop());

        // 3. ROM (region == 8 or 9, rom_ptr != null, off >= 0x100, off + 3 < rom_len)
        out.patch_branch(not_ewram, out.len());
        out.push(mips_addiu(AT, T8, -8));
        out.push(mips_sltiu(AT, AT, 2));
        bail_branches.push(out.len());
        out.push(mips_beq(AT, ZERO, 0));
        out.push(mips_nop());
        out.push(mips_lw(T9, 0, A1)); // rom_ptr
        bail_branches.push(out.len());
        out.push(mips_beq(T9, ZERO, 0));
        out.push(mips_nop());
        out.push(mips_lui(AT, 0x01FF));
        out.push(mips_ori(AT, AT, 0xFFFF));
        out.push(mips_and(T8, V1, AT));
        out.push(mips_sltiu(AT, T8, 0x0100));
        bail_branches.push(out.len());
        out.push(mips_bne(AT, ZERO, 0));
        out.push(mips_nop());
        out.push(mips_lw(AT, 4, A1)); // rom_len
        out.push(mips_addiu(AT, AT, -3));
        out.push(mips_sltu(AT, T8, AT));
        bail_branches.push(out.len());
        out.push(mips_beq(AT, ZERO, 0));
        out.push(mips_nop());
        out.push(mips_addu(AT, T9, T8));
        Self::emit_load_insn(out, dst_reg, AT, width);

        let done_idx = out.len();
        out.patch_branch(done_from_iwram, done_idx);
        out.patch_branch(done_from_ewram, done_idx);
    }

    #[inline]
    fn emit_load_insn(out: &mut EmittedBuf, dst_reg: u32, ptr_reg: u32, width: u8) {
        match width {
            1 => out.push(mips_lbu(dst_reg, 0, ptr_reg)),
            2 => out.push(mips_lhu(dst_reg, 0, ptr_reg)),
            4 => out.push(mips_lw(dst_reg, 0, ptr_reg)),
            0x81 => out.push(mips_lb(dst_reg, 0, ptr_reg)),
            _ => out.push(mips_lh(dst_reg, 0, ptr_reg)),
        }
    }

    /// Emits 1 KB IWRAM SMC guard for an IWRAM address in `addr_reg`: bails cleanly to Rust
    /// if `(mem.iwram_code_mask >> ((addr >> 10) & 31)) & 1 != 0`. Uses `AT` and `T9`.
    fn emit_iwram_smc_guard(out: &mut EmittedBuf, addr_reg: u32, bail_branches: &mut Vec<usize>) {
        out.push(mips_lw(T9, 16, A1)); // iwram_code_mask
        let no_code = out.len();
        out.push(mips_beq(T9, ZERO, 0));
        out.push(mips_srl(AT, addr_reg, 10)); // delay slot
        out.push(mips_andi(AT, AT, 31));
        out.push(mips_srlv(T9, T9, AT));
        out.push(mips_andi(T9, T9, 1));
        bail_branches.push(out.len());
        out.push(mips_bne(T9, ZERO, 0));
        out.push(mips_nop());
        out.patch_branch(no_code, out.len());
    }

    /// Emits inline fast-path memory store (`addr` in `V1`, value in `src_reg`).
    /// Does NOT touch `$a2`, so ARM callers may pass `src_reg == A2` for `r8..r14`.
    fn emit_fast_store(
        out: &mut EmittedBuf,
        src_reg: u32,
        width: u8, // 1, 2, 4
        bail_branches: &mut Vec<usize>,
    ) {
        let align_mask = match width {
            4 => 3u16,
            2 => 1u16,
            _ => 0u16,
        };
        let aligned_v1 = align_mask != 0;
        out.push(mips_srl(T8, V1, 24));

        // 1. IWRAM (region == 3) with 1 KB code-page SMC guard
        out.push(mips_addiu(AT, T8, -3));
        let not_iwram = out.len();
        out.push(mips_bne(AT, ZERO, 0));
        out.push(mips_nop());
        Self::emit_iwram_smc_guard(out, V1, bail_branches);
        out.push(mips_lw(T9, 12, A1)); // iwram_ptr
        out.push(mips_andi(AT, V1, 0x7FFF & !align_mask));
        out.push(mips_addu(AT, T9, AT));
        Self::emit_store_insn(out, src_reg, AT, width);
        let done_from_iwram = out.len();
        out.push(mips_beq(ZERO, ZERO, 0));
        out.push(mips_nop());

        // 2. EWRAM (region == 2)
        out.patch_branch(not_iwram, out.len());
        out.push(mips_addiu(AT, T8, -2));
        bail_branches.push(out.len());
        out.push(mips_bne(AT, ZERO, 0));
        out.push(mips_nop());
        out.push(mips_lw(T9, 8, A1)); // ewram_ptr
        out.push(mips_lui(AT, 0x0003));
        out.push(mips_ori(
            AT,
            AT,
            if aligned_v1 { !align_mask } else { 0xFFFF },
        ));
        out.push(mips_and(AT, V1, AT));
        out.push(mips_addu(AT, T9, AT));
        Self::emit_store_insn(out, src_reg, AT, width);

        out.patch_branch(done_from_iwram, out.len());
    }

    #[inline]
    fn emit_store_insn(out: &mut EmittedBuf, src_reg: u32, ptr_reg: u32, width: u8) {
        match width {
            1 => out.push(mips_sb(src_reg, 0, ptr_reg)),
            2 => out.push(mips_sh(src_reg, 0, ptr_reg)),
            _ => out.push(mips_sw(src_reg, 0, ptr_reg)),
        }
    }

    /// Commits a compiled block into `code_buf`, `lookup_table`, and `native_lut`.
    fn commit_block(
        &mut self,
        gba_pc: u32,
        end_pc: u32,
        is_thumb: bool,
        total_straight_cycles: u32,
        out: &EmittedBuf,
    ) -> Option<CompiledBlock> {
        let tag = make_block_tag(gba_pc, is_thumb);
        let slot = Self::hash_slot(tag);
        if out.overflowed || out.len() + TRAMPOLINE_WORDS > self.capacity_words {
            self.rejected_tags[slot] = tag;
            return None;
        }

        let word_len = out.len();
        let aligned_len = (self.code_buf.len() + 15) & !15;
        if aligned_len + word_len > self.capacity_words {
            self.invalidate_all();
        }
        while (self.code_buf.len() & 15) != 0 {
            self.code_buf.push(mips_nop());
        }
        let start_offset = self.code_buf.len();
        self.code_buf.extend_from_slice(out.as_slice());

        let iwram_page_mask = if (gba_pc >> 24) == 0x03 {
            let p0 = ((gba_pc as usize) & 0x7FFF) >> 10;
            let p1 = ((end_pc.saturating_sub(1) as usize) & 0x7FFF) >> 10;
            let mut m = 0u32;
            for p in p0..=p1 {
                m |= 1u32 << (p & 31);
            }
            m
        } else {
            0
        };

        let block = CompiledBlock {
            gba_pc,
            end_pc,
            code_offset: start_offset,
            word_len,
            gba_cycles: total_straight_cycles.max(1),
            is_thumb,
            iwram_page_mask,
        };
        let target_ptr = self.ptr_for_offset(start_offset);
        self.lookup_table[slot] = Some(block);
        self.native_lut[slot] = LutEntry { tag, target_ptr };
        self.rejected_tags[slot] = u32::MAX;
        self.compiled_count += 1;
        if iwram_page_mask != 0 {
            self.iwram_code_mask |= iwram_page_mask;
            self.has_iwram_blocks = true;
        }
        Some(block)
    }

    /// Compiles a GBA Thumb basic block (in ROM `0x08..0x09` OR IWRAM `0x03`) into
    /// 64-byte-aligned chained MIPS Allegrex machine code with zero per-block register spills.
    pub fn compile_thumb_block_with_pool<F>(
        &mut self,
        gba_pc: u32,
        thumb_words: &[u16],
        mut read_rom32: F,
    ) -> Option<CompiledBlock>
    where
        F: FnMut(u32) -> u32,
    {
        if let Some(existing) = self.lookup_mode(gba_pc, true) {
            return Some(existing);
        }

        let region = gba_pc >> 24;
        let is_rom = matches!(region, 0x08 | 0x09);
        let is_iwram = region == 0x03;
        let tag = make_block_tag(gba_pc, true);

        let mut ops = [ScannedOp::default(); MAX_THUMB_BLOCK_OPS];
        let mut op_count = 0usize;
        let mut word_idx = 0usize;
        let mut cur_pc = gba_pc;

        while word_idx < thumb_words.len() && op_count < MAX_THUMB_BLOCK_OPS {
            let w0 = thumb_words[word_idx];
            let w1 = thumb_words.get(word_idx + 1).copied();
            let Some(scanned) = scan_thumb_op(cur_pc, w0, w1, is_rom || is_iwram) else {
                break;
            };
            ops[op_count] = scanned;
            op_count += 1;
            word_idx += (scanned.size / 2) as usize;
            cur_pc = cur_pc.wrapping_add(scanned.size);
            if scanned.is_terminator {
                break;
            }
        }

        if op_count == 0 {
            self.rejected_tags[Self::hash_slot(tag)] = tag;
            return None;
        }
        if op_count == 1 && ops[0].can_bail && !ops[0].is_terminator {
            self.rejected_tags[Self::hash_slot(tag)] = tag;
            return None;
        }

        let block_end_pc = cur_pc;

        // Map internal branch targets -> op index
        let mut internal_target = [usize::MAX; MAX_THUMB_BLOCK_OPS];
        let mut is_branch_target = [false; MAX_THUMB_BLOCK_OPS];
        for i in 0..op_count {
            if ops[i].is_branch {
                let tgt = ops[i].branch_target;
                if tgt >= gba_pc && tgt < block_end_pc {
                    for (j, cand) in ops.iter().enumerate().take(op_count) {
                        if cand.pc == tgt {
                            internal_target[i] = j;
                            is_branch_target[j] = true;
                            break;
                        }
                    }
                }
            }
        }

        // Backward dead-flag liveness pass
        let mut live_after = [FL_ALL; MAX_THUMB_BLOCK_OPS];
        let mut live = FL_ALL;
        for i in (0..op_count).rev() {
            if ops[i].is_branch || ops[i].can_bail || ops[i].is_terminator {
                live = FL_ALL;
            }
            live_after[i] = live;
            let op = &ops[i];
            live = (live & !op.writes_flags) | op.reads_flags;
            if is_branch_target[i] {
                live = FL_ALL;
            }
        }

        // Detect pure-read idle loops (WaitForVBlank / polling loops)
        let mut is_idle_backedge = [false; MAX_THUMB_BLOCK_OPS];
        for i in 0..op_count {
            let tgt = internal_target[i];
            if tgt != usize::MAX && tgt <= i {
                let mut has_write = false;
                let mut has_mem_read = false;
                let mut overwritten_before_read = 0u8;
                let mut loop_carried = false;
                let mut written_any = 0u8;
                for s in &ops[tgt..=i] {
                    if s.is_mem_write || s.writes_hi_or_sp || s.is_bl || s.is_bx || s.is_pop_pc {
                        has_write = true;
                        break;
                    }
                    if s.is_mem_read {
                        has_mem_read = true;
                    }
                    written_any |= s.write_low;
                    let read_before_write = s.read_low & !overwritten_before_read;
                    if (read_before_write & s.write_low) != 0 {
                        loop_carried = true;
                    }
                    overwritten_before_read |= s.write_low;
                }
                if !has_write && has_mem_read && !loop_carried {
                    let mut seen_written = 0u8;
                    for s in &ops[tgt..=i] {
                        if (s.read_low & written_any & !seen_written) != 0 {
                            loop_carried = true;
                            break;
                        }
                        seen_written |= s.write_low;
                    }
                    if !loop_carried {
                        is_idle_backedge[i] = true;
                    }
                }
            }
        }

        // Pass 2: Emit chained MIPS instructions (ZERO per-block prologue/epilogue!)
        let mut out = EmittedBuf::new();
        let mut op_mips_offset = [0usize; MAX_THUMB_BLOCK_OPS];
        let mut forward_patches: Vec<(usize, usize)> = Vec::new();
        let mut ext_exits: Vec<(usize, u32, bool)> = Vec::new();
        let mut bail_exits: Vec<(Vec<usize>, u32)> = Vec::new();
        let mut emitted_ops = 0usize;
        let mut total_straight_cycles = 0u32;
        let mut fell_through = true;

        for i in 0..op_count {
            if out.len() + MAX_SINGLE_OP_WORDS + MAX_EPILOGUE_WORDS > MAX_BLOCK_MIPS_INSNS {
                break;
            }
            op_mips_offset[i] = out.len();
            let s = &ops[i];
            let op = s.op;
            let live_fl = live_after[i];
            let mut op_bails: Vec<usize> = Vec::new();

            match op >> 13 {
                // Format 1 & 2
                0b000 => {
                    let rd = gba_low_reg((op & 7) as usize);
                    let rs = gba_low_reg(((op >> 3) & 7) as usize);
                    if (op & 0x1800) == 0x1800 {
                        let imm = (op & 0x0400) != 0;
                        let sub = (op & 0x0200) != 0;
                        let rn_or_imm = ((op >> 6) & 7) as u32;
                        if live_fl == 0 {
                            if imm {
                                let d = if sub {
                                    -(rn_or_imm as i16)
                                } else {
                                    rn_or_imm as i16
                                };
                                out.push(mips_addiu(rd, rs, d));
                            } else {
                                let rn = gba_low_reg(rn_or_imm as usize);
                                if sub {
                                    out.push(mips_subu(rd, rs, rn));
                                } else {
                                    out.push(mips_addu(rd, rs, rn));
                                }
                            }
                        } else {
                            out.push(mips_or(T8, rs, ZERO));
                            if imm {
                                out.push(mips_ori(T9, ZERO, rn_or_imm as u16));
                            } else {
                                out.push(mips_or(T9, gba_low_reg(rn_or_imm as usize), ZERO));
                            }
                            if sub {
                                out.push(mips_subu(V1, T8, T9));
                                out.push(mips_or(rd, V1, ZERO));
                                Self::emit_update_nzcv_sub_live(&mut out, live_fl);
                            } else {
                                out.push(mips_addu(V1, T8, T9));
                                out.push(mips_or(rd, V1, ZERO));
                                Self::emit_update_nzcv_add_live(&mut out, live_fl);
                            }
                        }
                    } else {
                        let stype = (op >> 11) & 3;
                        let sa = ((op >> 6) & 0x1F) as u32;
                        match stype {
                            0 => {
                                if sa == 0 {
                                    if rd != rs {
                                        out.push(mips_or(rd, rs, ZERO));
                                    }
                                    Self::emit_update_nz_live(&mut out, rd, live_fl);
                                } else {
                                    if (live_fl & FL_C) != 0 {
                                        out.push(mips_srl(T8, rs, 32 - sa));
                                    }
                                    out.push(mips_sll(rd, rs, sa));
                                    Self::emit_update_nzc_live(&mut out, rd, T8, live_fl);
                                }
                            }
                            1 => {
                                if sa == 0 {
                                    if (live_fl & FL_C) != 0 {
                                        out.push(mips_srl(T8, rs, 31));
                                    }
                                    out.push(mips_ori(rd, ZERO, 0));
                                    Self::emit_update_nzc_live(&mut out, rd, T8, live_fl);
                                } else {
                                    if (live_fl & FL_C) != 0 {
                                        out.push(mips_srl(T8, rs, sa - 1));
                                    }
                                    out.push(mips_srl(rd, rs, sa));
                                    Self::emit_update_nzc_live(&mut out, rd, T8, live_fl);
                                }
                            }
                            _ => {
                                if sa == 0 {
                                    if (live_fl & FL_C) != 0 {
                                        out.push(mips_srl(T8, rs, 31));
                                    }
                                    out.push(mips_sra(rd, rs, 31));
                                    Self::emit_update_nzc_live(&mut out, rd, T8, live_fl);
                                } else {
                                    if (live_fl & FL_C) != 0 {
                                        out.push(mips_srl(T8, rs, sa - 1));
                                    }
                                    out.push(mips_sra(rd, rs, sa));
                                    Self::emit_update_nzc_live(&mut out, rd, T8, live_fl);
                                }
                            }
                        }
                    }
                }
                // Format 3: MOV / CMP / ADD / SUB imm8
                0b001 => {
                    let rd = gba_low_reg(((op >> 8) & 7) as usize);
                    let imm = op & 0xFF;
                    match (op >> 11) & 3 {
                        0 => {
                            out.push(mips_ori(rd, ZERO, imm));
                            Self::emit_update_nz_live(&mut out, rd, live_fl);
                        }
                        1 => {
                            if live_fl != 0 {
                                out.push(mips_or(T8, rd, ZERO));
                                out.push(mips_ori(T9, ZERO, imm));
                                out.push(mips_subu(V1, T8, T9));
                                Self::emit_update_nzcv_sub_live(&mut out, live_fl);
                            }
                        }
                        2 => {
                            if live_fl == 0 {
                                out.push(mips_addiu(rd, rd, imm as i16));
                            } else {
                                out.push(mips_or(T8, rd, ZERO));
                                out.push(mips_ori(T9, ZERO, imm));
                                out.push(mips_addu(V1, T8, T9));
                                out.push(mips_or(rd, V1, ZERO));
                                Self::emit_update_nzcv_add_live(&mut out, live_fl);
                            }
                        }
                        _ => {
                            if live_fl == 0 {
                                out.push(mips_addiu(rd, rd, -(imm as i16)));
                            } else {
                                out.push(mips_or(T8, rd, ZERO));
                                out.push(mips_ori(T9, ZERO, imm));
                                out.push(mips_subu(V1, T8, T9));
                                out.push(mips_or(rd, V1, ZERO));
                                Self::emit_update_nzcv_sub_live(&mut out, live_fl);
                            }
                        }
                    }
                }
                // Formats 4..8
                0b010 => {
                    if (op & 0xFC00) == 0x4000 {
                        let rd = gba_low_reg((op & 7) as usize);
                        let rs = gba_low_reg(((op >> 3) & 7) as usize);
                        match (op >> 6) & 0xF {
                            0x0 => {
                                out.push(mips_and(rd, rd, rs));
                                Self::emit_update_nz_live(&mut out, rd, live_fl);
                            }
                            0x1 => {
                                out.push(mips_xor(rd, rd, rs));
                                Self::emit_update_nz_live(&mut out, rd, live_fl);
                            }
                            0x5 => {
                                out.push(mips_srl(AT, A3, 29));
                                out.push(mips_andi(AT, AT, 1));
                                out.push(mips_addu(T8, rd, rs));
                                out.push(mips_addu(V1, T8, AT));
                                if (live_fl & (FL_C | FL_V)) != 0 {
                                    out.push(mips_sltu(T9, T8, rd));
                                    out.push(mips_sltu(AT, V1, T8));
                                    out.push(mips_or(T9, T9, AT));
                                    if (live_fl & FL_V) != 0 {
                                        out.push(mips_xor(AT, rd, rs));
                                        out.push(mips_nor(AT, AT, ZERO));
                                        out.push(mips_xor(T8, rd, V1));
                                        out.push(mips_and(AT, AT, T8));
                                        out.push(mips_srl(AT, AT, 31));
                                        out.push(mips_sll(AT, AT, 28));
                                        out.push(mips_lui(T8, 0xEFFF));
                                        out.push(mips_ori(T8, T8, 0xFFFF));
                                        out.push(mips_and(A3, A3, T8));
                                        out.push(mips_or(A3, A3, AT));
                                    }
                                    out.push(mips_or(rd, V1, ZERO));
                                    Self::emit_update_nzc_live(&mut out, rd, T9, live_fl);
                                } else {
                                    out.push(mips_or(rd, V1, ZERO));
                                    Self::emit_update_nz_live(&mut out, rd, live_fl);
                                }
                            }
                            0x6 => {
                                out.push(mips_srl(AT, A3, 29));
                                out.push(mips_andi(AT, AT, 1));
                                out.push(mips_sltiu(AT, AT, 1));
                                out.push(mips_subu(T8, rd, rs));
                                out.push(mips_subu(V1, T8, AT));
                                if (live_fl & (FL_C | FL_V)) != 0 {
                                    out.push(mips_sltu(T9, rd, rs));
                                    out.push(mips_sltu(AT, T8, AT));
                                    out.push(mips_or(T9, T9, AT));
                                    out.push(mips_sltiu(T9, T9, 1));
                                    if (live_fl & FL_V) != 0 {
                                        out.push(mips_xor(AT, rd, rs));
                                        out.push(mips_xor(T8, rd, V1));
                                        out.push(mips_and(AT, AT, T8));
                                        out.push(mips_srl(AT, AT, 31));
                                        out.push(mips_sll(AT, AT, 28));
                                        out.push(mips_lui(T8, 0xEFFF));
                                        out.push(mips_ori(T8, T8, 0xFFFF));
                                        out.push(mips_and(A3, A3, T8));
                                        out.push(mips_or(A3, A3, AT));
                                    }
                                    out.push(mips_or(rd, V1, ZERO));
                                    Self::emit_update_nzc_live(&mut out, rd, T9, live_fl);
                                } else {
                                    out.push(mips_or(rd, V1, ZERO));
                                    Self::emit_update_nz_live(&mut out, rd, live_fl);
                                }
                            }
                            0x8 => {
                                if live_fl != 0 {
                                    out.push(mips_and(V1, rd, rs));
                                    Self::emit_update_nz_live(&mut out, V1, live_fl);
                                }
                            }
                            0x9 => {
                                if live_fl == 0 {
                                    out.push(mips_subu(rd, ZERO, rs));
                                } else {
                                    out.push(mips_ori(T8, ZERO, 0));
                                    out.push(mips_or(T9, rs, ZERO));
                                    out.push(mips_subu(V1, ZERO, T9));
                                    out.push(mips_or(rd, V1, ZERO));
                                    Self::emit_update_nzcv_sub_live(&mut out, live_fl);
                                }
                            }
                            0xA => {
                                if live_fl != 0 {
                                    out.push(mips_or(T8, rd, ZERO));
                                    out.push(mips_or(T9, rs, ZERO));
                                    out.push(mips_subu(V1, T8, T9));
                                    Self::emit_update_nzcv_sub_live(&mut out, live_fl);
                                }
                            }
                            0xB => {
                                if live_fl != 0 {
                                    out.push(mips_or(T8, rd, ZERO));
                                    out.push(mips_or(T9, rs, ZERO));
                                    out.push(mips_addu(V1, T8, T9));
                                    Self::emit_update_nzcv_add_live(&mut out, live_fl);
                                }
                            }
                            0xC => {
                                out.push(mips_or(rd, rd, rs));
                                Self::emit_update_nz_live(&mut out, rd, live_fl);
                            }
                            0xD => {
                                out.push(mips_multu(rd, rs));
                                out.push(mips_mflo(rd));
                                Self::emit_update_nz_live(&mut out, rd, live_fl);
                            }
                            0xE => {
                                out.push(mips_nor(AT, rs, ZERO));
                                out.push(mips_and(rd, rd, AT));
                                Self::emit_update_nz_live(&mut out, rd, live_fl);
                            }
                            _ => {
                                out.push(mips_nor(rd, rs, ZERO));
                                Self::emit_update_nz_live(&mut out, rd, live_fl);
                            }
                        }
                    } else if (op & 0xFC00) == 0x4400 {
                        let h1 = ((op >> 7) & 1) as usize;
                        let h2 = ((op >> 6) & 1) as usize;
                        let rd_i = ((op & 7) as usize) | (h1 << 3);
                        let rs_i = (((op >> 3) & 7) as usize) | (h2 << 3);
                        let pc4 = s.pc.wrapping_add(4);
                        if rs_i == 15 {
                            Self::emit_li32(&mut out, T9, pc4);
                        } else if rs_i < 8 {
                            out.push(mips_or(T9, gba_low_reg(rs_i), ZERO));
                        } else {
                            out.push(mips_lw(T9, (rs_i as i16) * 4, A0));
                        }
                        match (op >> 8) & 3 {
                            0 => {
                                if rd_i < 8 {
                                    out.push(mips_addu(gba_low_reg(rd_i), gba_low_reg(rd_i), T9));
                                } else {
                                    out.push(mips_lw(T8, (rd_i as i16) * 4, A0));
                                    out.push(mips_addu(T8, T8, T9));
                                    out.push(mips_sw(T8, (rd_i as i16) * 4, A0));
                                }
                            }
                            1 => {
                                if live_fl != 0 {
                                    if rd_i == 15 {
                                        Self::emit_li32(&mut out, T8, pc4);
                                    } else if rd_i < 8 {
                                        out.push(mips_or(T8, gba_low_reg(rd_i), ZERO));
                                    } else {
                                        out.push(mips_lw(T8, (rd_i as i16) * 4, A0));
                                    }
                                    out.push(mips_subu(V1, T8, T9));
                                    Self::emit_update_nzcv_sub_live(&mut out, live_fl);
                                }
                            }
                            2 => {
                                if rd_i < 8 {
                                    out.push(mips_or(gba_low_reg(rd_i), T9, ZERO));
                                } else {
                                    out.push(mips_sw(T9, (rd_i as i16) * 4, A0));
                                }
                            }
                            _ => {
                                // BX Rs: update CPSR.T and chain directly via DISPATCH ($s2)!
                                out.push(mips_andi(AT, T9, 1));
                                let bx_arm = out.len();
                                out.push(mips_beq(AT, ZERO, 0));
                                out.push(mips_nop());
                                out.push(mips_ori(A3, A3, FLAG_T as u16));
                                out.push(mips_addiu(AT, ZERO, -2));
                                out.push(mips_and(A2, T9, AT));
                                let bx_done = out.len();
                                out.push(mips_beq(ZERO, ZERO, 0));
                                out.push(mips_nop());
                                out.patch_branch(bx_arm, out.len());
                                out.push(mips_lui(AT, 0xFFFF));
                                out.push(mips_ori(AT, AT, !(FLAG_T as u16)));
                                out.push(mips_and(A3, A3, AT));
                                out.push(mips_addiu(AT, ZERO, -4));
                                out.push(mips_and(A2, T9, AT));
                                out.patch_branch(bx_done, out.len());
                                out.push(mips_jr(S2));
                                out.push(mips_addiu(V0, V0, -(s.cycles as i16)));
                                fell_through = false;
                            }
                        }
                    } else if (op & 0xF800) == 0x4800 {
                        // Format 6: PC-relative LDR Rd, [PC, #imm]
                        let rd = gba_low_reg(((op >> 8) & 7) as usize);
                        let pool_addr =
                            (s.pc.wrapping_add(4) & !3).wrapping_add(((op & 0xFF) as u32) << 2);
                        if is_rom {
                            let val = read_rom32(pool_addr);
                            Self::emit_li32(&mut out, rd, val);
                        } else {
                            // IWRAM dynamic inline load (off fits in positive i16 0..0x7FFC!)
                            out.push(mips_lw(T9, 12, A1));
                            out.push(mips_lw(rd, (pool_addr & 0x7FFC) as i16, T9));
                        }
                    } else {
                        let rd = gba_low_reg((op & 7) as usize);
                        let rb = gba_low_reg(((op >> 3) & 7) as usize);
                        let ro = gba_low_reg(((op >> 6) & 7) as usize);
                        out.push(mips_addu(V1, rb, ro));
                        match (op >> 9) & 7 {
                            0b000 => Self::emit_fast_store(&mut out, rd, 4, &mut op_bails),
                            0b001 => Self::emit_fast_store(&mut out, rd, 2, &mut op_bails),
                            0b010 => Self::emit_fast_store(&mut out, rd, 1, &mut op_bails),
                            0b011 => Self::emit_fast_load(&mut out, rd, 0x81, &mut op_bails),
                            0b100 => Self::emit_fast_load(&mut out, rd, 4, &mut op_bails),
                            0b101 => Self::emit_fast_load(&mut out, rd, 2, &mut op_bails),
                            0b110 => Self::emit_fast_load(&mut out, rd, 1, &mut op_bails),
                            _ => Self::emit_fast_load(&mut out, rd, 0x82, &mut op_bails),
                        }
                    }
                }
                // Format 9: Load/store immediate offset
                0b011 => {
                    let rd = gba_low_reg((op & 7) as usize);
                    let rb = gba_low_reg(((op >> 3) & 7) as usize);
                    let off = ((op >> 6) & 0x1F) as i16;
                    let byte = (op & 0x1000) != 0;
                    let load = (op & 0x0800) != 0;
                    out.push(mips_addiu(V1, rb, if byte { off } else { off << 2 }));
                    let w = if byte { 1 } else { 4 };
                    if load {
                        Self::emit_fast_load(&mut out, rd, w, &mut op_bails);
                    } else {
                        Self::emit_fast_store(&mut out, rd, w, &mut op_bails);
                    }
                }
                // Format 10 & 11: Halfword & SP-relative load/store
                0b100 => {
                    let load = (op & 0x0800) != 0;
                    if (op & 0xF000) == 0x8000 {
                        let rd = gba_low_reg((op & 7) as usize);
                        let rb = gba_low_reg(((op >> 3) & 7) as usize);
                        let off = (((op >> 6) & 0x1F) as i16) << 1;
                        out.push(mips_addiu(V1, rb, off));
                        if load {
                            Self::emit_fast_load(&mut out, rd, 2, &mut op_bails);
                        } else {
                            Self::emit_fast_store(&mut out, rd, 2, &mut op_bails);
                        }
                    } else {
                        let rd = gba_low_reg(((op >> 8) & 7) as usize);
                        let off = ((op & 0xFF) as i16) << 2;
                        out.push(mips_lw(V1, 52, A0));
                        out.push(mips_addiu(V1, V1, off));
                        if load {
                            Self::emit_fast_load(&mut out, rd, 4, &mut op_bails);
                        } else {
                            Self::emit_fast_store(&mut out, rd, 4, &mut op_bails);
                        }
                    }
                }
                // Format 12, 13, 14: ADD PC/SP, ADD SP, PUSH/POP
                0b101 => {
                    if (op & 0xF000) == 0xA000 {
                        let rd = gba_low_reg(((op >> 8) & 7) as usize);
                        let off = ((op & 0xFF) as u32) << 2;
                        if (op & 0x0800) != 0 {
                            out.push(mips_lw(T8, 52, A0));
                            out.push(mips_addiu(rd, T8, off as i16));
                        } else {
                            let val = (s.pc.wrapping_add(4) & !3).wrapping_add(off);
                            Self::emit_li32(&mut out, rd, val);
                        }
                    } else if (op & 0xFF00) == 0xB000 {
                        let off = ((op & 0x7F) as i16) << 2;
                        let signed = if (op & 0x0080) != 0 { -off } else { off };
                        out.push(mips_lw(T8, 52, A0));
                        out.push(mips_addiu(T8, T8, signed));
                        out.push(mips_sw(T8, 52, A0));
                    } else {
                        // Format 14: PUSH / POP on aligned IWRAM stack with SMC guard on PUSH
                        let pop = (op & 0x0800) != 0;
                        let r_bit = (op & 0x0100) != 0;
                        let rlist = op & 0xFF;
                        let count = rlist.count_ones() + u32::from(r_bit);
                        let bytes = (count * 4) as i16;

                        out.push(mips_lw(V1, 52, A0)); // SP
                        out.push(mips_andi(AT, V1, 3));
                        op_bails.push(out.len());
                        out.push(mips_bne(AT, ZERO, 0));
                        out.push(mips_nop());
                        out.push(mips_srl(T8, V1, 24));
                        out.push(mips_addiu(AT, T8, -3));
                        op_bails.push(out.len());
                        out.push(mips_bne(AT, ZERO, 0));
                        out.push(mips_nop());
                        out.push(mips_andi(T8, V1, 0x7FFF));
                        if pop {
                            out.push(mips_sltiu(AT, T8, 0x8000u16.saturating_sub(bytes as u16)));
                            op_bails.push(out.len());
                            out.push(mips_beq(AT, ZERO, 0));
                            out.push(mips_nop());
                            out.push(mips_lw(T9, 12, A1)); // iwram_ptr
                            out.push(mips_addu(T9, T9, T8));
                            let mut off = 0i16;
                            for r in 0..8usize {
                                if (rlist & (1 << r)) != 0 {
                                    out.push(mips_lw(gba_low_reg(r), off, T9));
                                    off += 4;
                                }
                            }
                            if r_bit {
                                out.push(mips_lw(A2, off, T9));
                                out.push(mips_addiu(AT, ZERO, -2));
                                out.push(mips_and(A2, A2, AT)); // next_pc = popped & !1
                            }
                            out.push(mips_addiu(V1, V1, bytes));
                            out.push(mips_sw(V1, 52, A0));
                            if r_bit {
                                // Chain directly back to caller via DISPATCH ($s2)!
                                out.push(mips_jr(S2));
                                out.push(mips_addiu(V0, V0, -(s.cycles as i16)));
                                fell_through = false;
                            }
                        } else {
                            out.push(mips_sltiu(AT, T8, bytes as u16));
                            op_bails.push(out.len());
                            out.push(mips_bne(AT, ZERO, 0));
                            out.push(mips_nop());
                            // SMC check on both start & end of pushed range before modifying SP!
                            out.push(mips_addiu(A2, V1, -bytes));
                            Self::emit_iwram_smc_guard(&mut out, A2, &mut op_bails);
                            out.push(mips_addiu(A2, V1, -4));
                            Self::emit_iwram_smc_guard(&mut out, A2, &mut op_bails);
                            out.push(mips_addiu(V1, V1, -bytes));
                            out.push(mips_sw(V1, 52, A0));
                            out.push(mips_addiu(T8, T8, -bytes));
                            out.push(mips_lw(T9, 12, A1));
                            out.push(mips_addu(T9, T9, T8));
                            let mut off = 0i16;
                            for r in 0..8usize {
                                if (rlist & (1 << r)) != 0 {
                                    out.push(mips_sw(gba_low_reg(r), off, T9));
                                    off += 4;
                                }
                            }
                            if r_bit {
                                out.push(mips_lw(T8, 56, A0));
                                out.push(mips_sw(T8, off, T9));
                            }
                        }
                    }
                }
                // Format 15 & 16: LDMIA/STMIA & Bcc
                0b110 => {
                    if (op & 0xF000) == 0xC000 {
                        // Format 15: LDMIA / STMIA Rb!, {rlist} on aligned IWRAM or EWRAM
                        let load = (op & 0x0800) != 0;
                        let rb_idx = ((op >> 8) & 7) as usize;
                        let rb_reg = gba_low_reg(rb_idx);
                        let rlist = op & 0xFF;
                        let bytes = (rlist.count_ones() * 4) as i16;

                        out.push(mips_or(V1, rb_reg, ZERO));
                        out.push(mips_andi(AT, V1, 3));
                        op_bails.push(out.len());
                        out.push(mips_bne(AT, ZERO, 0));
                        out.push(mips_nop());
                        out.push(mips_srl(T8, V1, 24));

                        // Check IWRAM (region == 3)
                        out.push(mips_addiu(AT, T8, -3));
                        let not_iwram = out.len();
                        out.push(mips_bne(AT, ZERO, 0));
                        out.push(mips_nop());
                        out.push(mips_andi(T8, V1, 0x7FFF));
                        out.push(mips_sltiu(AT, T8, 0x8000u16.saturating_sub(bytes as u16)));
                        op_bails.push(out.len());
                        out.push(mips_beq(AT, ZERO, 0));
                        out.push(mips_nop());
                        if !load {
                            Self::emit_iwram_smc_guard(&mut out, V1, &mut op_bails);
                            if bytes > 4 {
                                out.push(mips_addiu(A2, V1, bytes - 4));
                                Self::emit_iwram_smc_guard(&mut out, A2, &mut op_bails);
                            }
                        }
                        out.push(mips_lw(T9, 12, A1)); // iwram_ptr
                        out.push(mips_addu(T9, T9, T8));
                        let got_ptr = out.len();
                        out.push(mips_beq(ZERO, ZERO, 0));
                        out.push(mips_nop());

                        // Check EWRAM (region == 2)
                        out.patch_branch(not_iwram, out.len());
                        out.push(mips_addiu(AT, T8, -2));
                        op_bails.push(out.len());
                        out.push(mips_bne(AT, ZERO, 0));
                        out.push(mips_nop());
                        out.push(mips_lui(AT, 0x0003));
                        out.push(mips_ori(AT, AT, 0xFFFF));
                        out.push(mips_and(T8, V1, AT));
                        // Bounds check: off + bytes <= 0x40000
                        out.push(mips_lui(AT, 0x0004));
                        out.push(mips_addiu(AT, AT, -bytes));
                        out.push(mips_sltu(AT, T8, AT));
                        op_bails.push(out.len());
                        out.push(mips_beq(AT, ZERO, 0));
                        out.push(mips_nop());
                        out.push(mips_lw(T9, 8, A1)); // ewram_ptr
                        out.push(mips_addu(T9, T9, T8));

                        out.patch_branch(got_ptr, out.len());
                        let mut off = 0i16;
                        for r in 0..8usize {
                            if (rlist & (1 << r)) != 0 {
                                if load {
                                    out.push(mips_lw(gba_low_reg(r), off, T9));
                                } else {
                                    out.push(mips_sw(gba_low_reg(r), off, T9));
                                }
                                off += 4;
                            }
                        }
                        if !load || (rlist & (1 << rb_idx)) == 0 {
                            out.push(mips_addiu(rb_reg, rb_reg, bytes));
                        }
                    } else {
                        // Format 16: Bcc
                        Self::emit_cond_test(&mut out, s.branch_cond);
                        let tgt_idx = internal_target[i];
                        if tgt_idx != usize::MAX && tgt_idx <= i {
                            let not_taken = out.len();
                            out.push(mips_beq(AT, ZERO, 0));
                            out.push(mips_nop());
                            out.push(mips_addiu(V0, V0, -3));
                            if is_idle_backedge[i] {
                                ext_exits.push((out.len(), s.branch_target, true));
                                out.push(mips_beq(ZERO, ZERO, 0));
                                out.push(mips_nop());
                            } else {
                                let loop_back = out.len();
                                out.push(mips_bgtz(V0, 0));
                                out.push(mips_nop());
                                out.patch_branch(loop_back, op_mips_offset[tgt_idx]);
                                // Budget exhausted -> EXIT directly ($s3)
                                Self::emit_li32(&mut out, A2, s.branch_target);
                                out.push(mips_jr(S3));
                                out.push(mips_nop());
                            }
                            out.patch_branch(not_taken, out.len());
                        } else if tgt_idx != usize::MAX && tgt_idx > i {
                            let not_taken = out.len();
                            out.push(mips_beq(AT, ZERO, 0));
                            out.push(mips_nop());
                            out.push(mips_addiu(V0, V0, -3));
                            forward_patches.push((out.len(), tgt_idx));
                            out.push(mips_beq(ZERO, ZERO, 0));
                            out.push(mips_nop());
                            out.patch_branch(not_taken, out.len());
                        } else {
                            let not_taken = out.len();
                            out.push(mips_beq(AT, ZERO, 0));
                            out.push(mips_nop());
                            out.push(mips_addiu(V0, V0, -3));
                            ext_exits.push((out.len(), s.branch_target, false));
                            out.push(mips_beq(ZERO, ZERO, 0));
                            out.push(mips_nop());
                            out.patch_branch(not_taken, out.len());
                        }
                    }
                }
                // Format 18 & 19: Unconditional B & BL
                _ => {
                    if s.is_bl {
                        let ret_lr = s.pc.wrapping_add(4) | 1;
                        Self::emit_li32(&mut out, T8, ret_lr);
                        out.push(mips_sw(T8, 56, A0)); // LR = next_pc | 1
                        Self::emit_li32(&mut out, A2, s.branch_target);
                        out.push(mips_jr(S2)); // CHAIN straight into callee!
                        out.push(mips_addiu(V0, V0, -(s.cycles as i16)));
                        fell_through = false;
                    } else {
                        let tgt_idx = internal_target[i];
                        out.push(mips_addiu(V0, V0, -(s.cycles as i16)));
                        if tgt_idx != usize::MAX && tgt_idx <= i {
                            if is_idle_backedge[i] {
                                ext_exits.push((out.len(), s.branch_target, true));
                                out.push(mips_beq(ZERO, ZERO, 0));
                                out.push(mips_nop());
                            } else {
                                let loop_back = out.len();
                                out.push(mips_bgtz(V0, 0));
                                out.push(mips_nop());
                                out.patch_branch(loop_back, op_mips_offset[tgt_idx]);
                                Self::emit_li32(&mut out, A2, s.branch_target);
                                out.push(mips_jr(S3));
                                out.push(mips_nop());
                            }
                        } else {
                            Self::emit_li32(&mut out, A2, s.branch_target);
                            out.push(mips_jr(S2)); // CHAIN!
                            out.push(mips_nop());
                        }
                        fell_through = false;
                    }
                }
            }

            if !s.is_terminator {
                out.push(mips_addiu(V0, V0, -(s.cycles as i16)));
            }
            if !op_bails.is_empty() {
                bail_exits.push((op_bails, s.pc));
            }

            emitted_ops += 1;
            total_straight_cycles += s.cycles;
        }

        for (br_idx, tgt_idx) in forward_patches {
            if tgt_idx < emitted_ops {
                out.patch_branch(br_idx, op_mips_offset[tgt_idx]);
            } else {
                ext_exits.push((br_idx, ops[tgt_idx].pc, false));
            }
        }

        let end_pc = ops[emitted_ops - 1]
            .pc
            .wrapping_add(ops[emitted_ops - 1].size);

        if fell_through {
            Self::emit_li32(&mut out, A2, end_pc);
            out.push(mips_jr(S2)); // CHAIN into next sequential block!
            out.push(mips_nop());
        }

        for (br_idx, tgt_pc, is_idle) in ext_exits {
            if out.len() + 6 > MAX_BLOCK_MIPS_INSNS {
                out.overflowed = true;
                break;
            }
            out.patch_branch(br_idx, out.len());
            Self::emit_li32(&mut out, A2, tgt_pc);
            if is_idle {
                // Fast-forward: set remaining_cycles = 0 and EXIT immediately!
                out.push(mips_jr(S3));
                out.push(mips_or(V0, ZERO, ZERO));
            } else {
                out.push(mips_jr(S2)); // CHAIN!
                out.push(mips_nop());
            }
        }

        for (branches, bail_pc) in bail_exits {
            if out.len() + 5 > MAX_BLOCK_MIPS_INSNS {
                out.overflowed = true;
                break;
            }
            let target = out.len();
            for b in branches {
                out.patch_branch(b, target);
            }
            Self::emit_li32(&mut out, A2, bail_pc);
            out.push(mips_jr(S3)); // BAIL cleanly to Rust interpreter!
            out.push(mips_nop());
        }

        self.commit_block(gba_pc, end_pc, true, total_straight_cycles, &out)
    }

    /// Loads ARM register `reg` (`0..15`) into MIPS register `dst`.
    #[inline]
    fn emit_arm_get_reg(out: &mut EmittedBuf, reg: usize, dst: u32, pc8: u32) {
        if reg < 8 {
            let src = gba_low_reg(reg);
            if dst != src {
                out.push(mips_or(dst, src, ZERO));
            }
        } else if reg < 15 {
            out.push(mips_lw(dst, (reg as i16) * 4, A0));
        } else {
            Self::emit_li32(out, dst, pc8);
        }
    }

    /// Stores MIPS register `src` into ARM register `reg` (`0..14`).
    #[inline]
    fn emit_arm_put_reg(out: &mut EmittedBuf, reg: usize, src: u32) {
        if reg < 8 {
            let dst = gba_low_reg(reg);
            if dst != src {
                out.push(mips_or(dst, src, ZERO));
            }
        } else if reg < 15 {
            out.push(mips_sw(src, (reg as i16) * 4, A0));
        }
    }

    /// Evaluates an ARM32 immediate-shifted register operand (`rm`, `stype`, `amt`) into `T9`,
    /// and if `need_carry` is true, puts the shifter carry bit into bit 0 of `A2`.
    fn emit_arm_imm_shift(
        out: &mut EmittedBuf,
        rm: usize,
        stype: u32,
        amt: u32,
        pc8: u32,
        need_carry: bool,
    ) {
        Self::emit_arm_get_reg(out, rm, T9, pc8);
        match stype {
            0 => {
                // LSL
                if amt == 0 {
                    if need_carry {
                        out.push(mips_srl(A2, A3, 29));
                    }
                } else {
                    if need_carry {
                        out.push(mips_srl(A2, T9, 32 - amt));
                    }
                    out.push(mips_sll(T9, T9, amt));
                }
            }
            1 => {
                // LSR
                if amt == 0 {
                    if need_carry {
                        out.push(mips_srl(A2, T9, 31));
                    }
                    out.push(mips_ori(T9, ZERO, 0));
                } else {
                    if need_carry {
                        out.push(mips_srl(A2, T9, amt - 1));
                    }
                    out.push(mips_srl(T9, T9, amt));
                }
            }
            2 => {
                // ASR
                if amt == 0 {
                    if need_carry {
                        out.push(mips_srl(A2, T9, 31));
                    }
                    out.push(mips_sra(T9, T9, 31));
                } else {
                    if need_carry {
                        out.push(mips_srl(A2, T9, amt - 1));
                    }
                    out.push(mips_sra(T9, T9, amt));
                }
            }
            _ => {
                // ROR / RRX
                if amt == 0 {
                    // RRX: (old_c << 31) | (rm >> 1), carry = rm & 1
                    if need_carry {
                        out.push(mips_andi(A2, T9, 1));
                    }
                    out.push(mips_srl(AT, A3, 29));
                    out.push(mips_sll(AT, AT, 31));
                    out.push(mips_srl(T9, T9, 1));
                    out.push(mips_or(T9, T9, AT));
                } else {
                    if need_carry {
                        out.push(mips_srl(A2, T9, amt - 1));
                    }
                    out.push(mips_srl(AT, T9, amt));
                    out.push(mips_sll(T9, T9, 32 - amt));
                    out.push(mips_or(T9, T9, AT));
                }
            }
        }
    }

    /// Compiles a 32-bit ARM basic block (ROM `0x08..0x09` OR IWRAM `0x03` — including
    /// `SoundMainRAM_Reverb` and `_081DD0B0` audio mixing loops!) into chained MIPS Allegrex code.
    pub fn compile_arm_block(&mut self, gba_pc: u32, arm_words: &[u32]) -> Option<CompiledBlock> {
        let gba_pc = gba_pc & !3;
        if let Some(existing) = self.lookup_mode(gba_pc, false) {
            return Some(existing);
        }

        let tag = make_block_tag(gba_pc, false);
        let mut ops = [ScannedArmOp::default(); MAX_ARM_BLOCK_OPS];
        let mut op_count = 0usize;
        let mut cur_pc = gba_pc;

        for &w in arm_words.iter().take(MAX_ARM_BLOCK_OPS) {
            let Some(scanned) = scan_arm_op(cur_pc, w) else {
                break;
            };
            ops[op_count] = scanned;
            op_count += 1;
            cur_pc = cur_pc.wrapping_add(4);
            if scanned.is_terminator {
                break;
            }
        }

        if op_count == 0 {
            self.rejected_tags[Self::hash_slot(tag)] = tag;
            return None;
        }
        if op_count == 1 && ops[0].can_bail && !ops[0].is_terminator {
            self.rejected_tags[Self::hash_slot(tag)] = tag;
            return None;
        }

        let block_end_pc = cur_pc;

        // Map internal branch targets -> op index
        let mut internal_target = [usize::MAX; MAX_ARM_BLOCK_OPS];
        let mut is_branch_target = [false; MAX_ARM_BLOCK_OPS];
        for i in 0..op_count {
            if ops[i].is_branch {
                let tgt = ops[i].branch_target;
                if tgt >= gba_pc && tgt < block_end_pc {
                    for (j, cand) in ops.iter().enumerate().take(op_count) {
                        if cand.pc == tgt {
                            internal_target[i] = j;
                            is_branch_target[j] = true;
                            break;
                        }
                    }
                }
            }
        }

        // Backward dead-flag liveness pass
        let mut live_after = [FL_ALL; MAX_ARM_BLOCK_OPS];
        let mut live = FL_ALL;
        for i in (0..op_count).rev() {
            if ops[i].is_branch || ops[i].can_bail || ops[i].is_terminator {
                live = FL_ALL;
            }
            live_after[i] = live;
            let op = &ops[i];
            if op.cond == 0xE {
                live = (live & !op.writes_flags) | op.reads_flags;
            } else {
                // Conditional op may not execute, so previous flags stay live
                live |= op.reads_flags;
            }
            if is_branch_target[i] {
                live = FL_ALL;
            }
        }

        let mut out = EmittedBuf::new();
        let mut op_mips_offset = [0usize; MAX_ARM_BLOCK_OPS];
        let mut forward_patches: Vec<(usize, usize)> = Vec::new();
        let mut ext_exits: Vec<(usize, u32)> = Vec::new();
        let mut bail_exits: Vec<(Vec<usize>, u32)> = Vec::new();
        let mut emitted_ops = 0usize;
        let mut total_straight_cycles = 0u32;
        let mut fell_through = true;

        for i in 0..op_count {
            if out.len() + MAX_SINGLE_OP_WORDS + MAX_EPILOGUE_WORDS > MAX_BLOCK_MIPS_INSNS {
                break;
            }
            op_mips_offset[i] = out.len();
            let s = &ops[i];
            let op = s.op;
            let pc8 = s.pc.wrapping_add(8);
            let live_fl = live_after[i];
            let mut op_bails: Vec<usize> = Vec::new();

            // Conditional execution skip guard (0 instructions for unconditional 0xE!)
            let mut cond_skip_branch: Option<usize> = None;
            if s.cond != 0xE && s.kind != ArmKind::Branch {
                Self::emit_cond_test(&mut out, s.cond);
                cond_skip_branch = Some(out.len());
                out.push(mips_beq(AT, ZERO, 0));
                out.push(mips_nop());
            }

            match s.kind {
                ArmKind::DataProc => {
                    let imm = (op & (1 << 25)) != 0;
                    let opcode = (op >> 21) & 0xF;
                    let set_flags = (op & (1 << 20)) != 0 || matches!(opcode, 0x8..=0xB);
                    let rn = ((op >> 16) & 0xF) as usize;
                    let rd = ((op >> 12) & 0xF) as usize;
                    let eff_live = if set_flags { live_fl } else { 0 };
                    let is_logical =
                        matches!(opcode, 0x0 | 0x1 | 0x8 | 0x9 | 0xC | 0xD | 0xE | 0xF);
                    let need_shifter_c = is_logical && (eff_live & FL_C) != 0;

                    // Load op2 into T9 (and shifter carry into bit 0 of A2 if needed)
                    if imm {
                        let rot = ((op >> 8) & 0xF) * 2;
                        let val = (op & 0xFF).rotate_right(rot);
                        Self::emit_li32(&mut out, T9, val);
                        if need_shifter_c {
                            if rot == 0 {
                                out.push(mips_srl(A2, A3, 29));
                            } else {
                                out.push(mips_ori(A2, ZERO, u16::from((val & 0x8000_0000) != 0)));
                            }
                        }
                    } else {
                        let rm = (op & 0xF) as usize;
                        let stype = (op >> 5) & 3;
                        let amt = (op >> 7) & 0x1F;
                        Self::emit_arm_imm_shift(&mut out, rm, stype, amt, pc8, need_shifter_c);
                    }

                    // Load rn into T8 if opcode uses rn (everything except MOV 0xD and MVN 0xF)
                    if !matches!(opcode, 0xD | 0xF) {
                        Self::emit_arm_get_reg(&mut out, rn, T8, pc8);
                    }

                    let mut write_rd = true;
                    match opcode {
                        0x0 => {
                            out.push(mips_and(V1, T8, T9));
                            Self::emit_update_nzc_live(&mut out, V1, A2, eff_live);
                        }
                        0x1 => {
                            out.push(mips_xor(V1, T8, T9));
                            Self::emit_update_nzc_live(&mut out, V1, A2, eff_live);
                        }
                        0x2 => {
                            out.push(mips_subu(V1, T8, T9));
                            Self::emit_update_nzcv_sub_live(&mut out, eff_live);
                        }
                        0x3 => {
                            // RSB: op2 - rn (swap T8, T9 so emit_update_nzcv_sub_live has lhs=T8, rhs=T9!)
                            out.push(mips_or(AT, T8, ZERO));
                            out.push(mips_or(T8, T9, ZERO));
                            out.push(mips_or(T9, AT, ZERO));
                            out.push(mips_subu(V1, T8, T9));
                            Self::emit_update_nzcv_sub_live(&mut out, eff_live);
                        }
                        0x4 => {
                            out.push(mips_addu(V1, T8, T9));
                            Self::emit_update_nzcv_add_live(&mut out, eff_live);
                        }
                        0x5 => {
                            // ADC: T8 + T9 + C
                            out.push(mips_srl(AT, A3, 29));
                            out.push(mips_andi(AT, AT, 1));
                            out.push(mips_addu(A2, T8, T9));
                            out.push(mips_addu(V1, A2, AT));
                            if (eff_live & (FL_C | FL_V)) != 0 {
                                out.push(mips_sltu(AT, A2, T8));
                                out.push(mips_sltu(A2, V1, A2));
                                out.push(mips_or(A2, AT, A2)); // C in A2
                                if (eff_live & FL_V) != 0 {
                                    out.push(mips_xor(AT, T8, T9));
                                    out.push(mips_nor(AT, AT, ZERO));
                                    out.push(mips_xor(T9, T8, V1));
                                    out.push(mips_and(AT, AT, T9));
                                    out.push(mips_srl(AT, AT, 31));
                                    out.push(mips_sll(AT, AT, 28));
                                    out.push(mips_lui(T9, 0xEFFF));
                                    out.push(mips_ori(T9, T9, 0xFFFF));
                                    out.push(mips_and(A3, A3, T9));
                                    out.push(mips_or(A3, A3, AT));
                                }
                                Self::emit_update_nzc_live(&mut out, V1, A2, eff_live);
                            } else {
                                Self::emit_update_nz_live(&mut out, V1, eff_live);
                            }
                        }
                        0x6 | 0x7 => {
                            // SBC (T8 - T9 - borrow) / RSC (T9 - T8 - borrow)
                            if opcode == 0x7 {
                                out.push(mips_or(AT, T8, ZERO));
                                out.push(mips_or(T8, T9, ZERO));
                                out.push(mips_or(T9, AT, ZERO));
                            }
                            out.push(mips_srl(AT, A3, 29));
                            out.push(mips_andi(AT, AT, 1));
                            out.push(mips_sltiu(AT, AT, 1)); // borrow
                            out.push(mips_subu(A2, T8, T9));
                            out.push(mips_subu(V1, A2, AT));
                            if (eff_live & (FL_C | FL_V)) != 0 {
                                out.push(mips_sltu(AT, A2, AT));
                                out.push(mips_sltu(A2, T8, T9));
                                out.push(mips_or(A2, A2, AT));
                                out.push(mips_sltiu(A2, A2, 1)); // C = !borrow_out
                                if (eff_live & FL_V) != 0 {
                                    out.push(mips_xor(AT, T8, T9));
                                    out.push(mips_xor(T9, T8, V1));
                                    out.push(mips_and(AT, AT, T9));
                                    out.push(mips_srl(AT, AT, 31));
                                    out.push(mips_sll(AT, AT, 28));
                                    out.push(mips_lui(T9, 0xEFFF));
                                    out.push(mips_ori(T9, T9, 0xFFFF));
                                    out.push(mips_and(A3, A3, T9));
                                    out.push(mips_or(A3, A3, AT));
                                }
                                Self::emit_update_nzc_live(&mut out, V1, A2, eff_live);
                            } else {
                                Self::emit_update_nz_live(&mut out, V1, eff_live);
                            }
                        }
                        0x8 => {
                            write_rd = false;
                            if eff_live != 0 {
                                out.push(mips_and(V1, T8, T9));
                                Self::emit_update_nzc_live(&mut out, V1, A2, eff_live);
                            }
                        }
                        0x9 => {
                            write_rd = false;
                            if eff_live != 0 {
                                out.push(mips_xor(V1, T8, T9));
                                Self::emit_update_nzc_live(&mut out, V1, A2, eff_live);
                            }
                        }
                        0xA => {
                            write_rd = false;
                            if eff_live != 0 {
                                out.push(mips_subu(V1, T8, T9));
                                Self::emit_update_nzcv_sub_live(&mut out, eff_live);
                            }
                        }
                        0xB => {
                            write_rd = false;
                            if eff_live != 0 {
                                out.push(mips_addu(V1, T8, T9));
                                Self::emit_update_nzcv_add_live(&mut out, eff_live);
                            }
                        }
                        0xC => {
                            out.push(mips_or(V1, T8, T9));
                            Self::emit_update_nzc_live(&mut out, V1, A2, eff_live);
                        }
                        0xD => {
                            out.push(mips_or(V1, T9, ZERO));
                            Self::emit_update_nzc_live(&mut out, V1, A2, eff_live);
                        }
                        0xE => {
                            out.push(mips_nor(AT, T9, ZERO));
                            out.push(mips_and(V1, T8, AT));
                            Self::emit_update_nzc_live(&mut out, V1, A2, eff_live);
                        }
                        _ => {
                            out.push(mips_nor(V1, T9, ZERO));
                            Self::emit_update_nzc_live(&mut out, V1, A2, eff_live);
                        }
                    }

                    if write_rd {
                        if rd == 15 {
                            out.push(mips_addiu(AT, ZERO, -4));
                            out.push(mips_and(A2, V1, AT));
                            out.push(mips_jr(S2));
                            out.push(mips_addiu(V0, V0, -(s.cycles as i16)));
                            if s.cond == 0xE {
                                fell_through = false;
                            }
                        } else {
                            Self::emit_arm_put_reg(&mut out, rd, V1);
                        }
                    }
                }
                ArmKind::Mul => {
                    let acc = (op & (1 << 21)) != 0;
                    let set_flags = (op & (1 << 20)) != 0;
                    let rd = ((op >> 16) & 0xF) as usize;
                    let rn = ((op >> 12) & 0xF) as usize;
                    let rs = ((op >> 8) & 0xF) as usize;
                    let rm = (op & 0xF) as usize;
                    Self::emit_arm_get_reg(&mut out, rm, T8, pc8);
                    Self::emit_arm_get_reg(&mut out, rs, T9, pc8);
                    out.push(mips_multu(T8, T9));
                    out.push(mips_mflo(V1));
                    if acc {
                        Self::emit_arm_get_reg(&mut out, rn, T8, pc8);
                        out.push(mips_addu(V1, V1, T8));
                    }
                    Self::emit_arm_put_reg(&mut out, rd, V1);
                    if set_flags {
                        Self::emit_update_nz_live(&mut out, V1, live_fl);
                    }
                }
                ArmKind::SingleXfer => {
                    let reg_off = (op & (1 << 25)) != 0;
                    let pre = (op & (1 << 24)) != 0;
                    let up = (op & (1 << 23)) != 0;
                    let byte = (op & (1 << 22)) != 0;
                    let writeback = (op & (1 << 21)) != 0;
                    let load = (op & (1 << 20)) != 0;
                    let rn = ((op >> 16) & 0xF) as usize;
                    let rd = ((op >> 12) & 0xF) as usize;

                    // Compute effective address into V1
                    Self::emit_arm_get_reg(&mut out, rn, T8, pc8);
                    if pre {
                        if reg_off {
                            let rm = (op & 0xF) as usize;
                            let stype = (op >> 5) & 3;
                            let amt = (op >> 7) & 0x1F;
                            Self::emit_arm_imm_shift(&mut out, rm, stype, amt, pc8, false);
                            if up {
                                out.push(mips_addu(V1, T8, T9));
                            } else {
                                out.push(mips_subu(V1, T8, T9));
                            }
                        } else {
                            let imm12 = (op & 0xFFF) as i16;
                            if imm12 == 0 {
                                out.push(mips_or(V1, T8, ZERO));
                            } else {
                                out.push(mips_addiu(V1, T8, if up { imm12 } else { -imm12 }));
                            }
                        }
                    } else {
                        out.push(mips_or(V1, T8, ZERO));
                    }

                    let w = if byte { 1 } else { 4 };
                    if load {
                        let dst_reg = if rd < 8 { gba_low_reg(rd) } else { A2 };
                        Self::emit_fast_load(&mut out, dst_reg, w, &mut op_bails);
                        if rd >= 8 {
                            Self::emit_arm_put_reg(&mut out, rd, A2);
                        }
                    } else {
                        let src_reg = if rd < 8 {
                            gba_low_reg(rd)
                        } else {
                            Self::emit_arm_get_reg(&mut out, rd, A2, pc8);
                            A2
                        };
                        Self::emit_fast_store(&mut out, src_reg, w, &mut op_bails);
                    }

                    // Deferred writeback AFTER memory access succeeded (100% bailout-safe!)
                    let do_wb = (!pre || writeback) && (!load || rn != rd);
                    if do_wb {
                        if pre {
                            Self::emit_arm_put_reg(&mut out, rn, V1);
                        } else if reg_off {
                            let rm = (op & 0xF) as usize;
                            let stype = (op >> 5) & 3;
                            let amt = (op >> 7) & 0x1F;
                            Self::emit_arm_imm_shift(&mut out, rm, stype, amt, pc8, false);
                            if up {
                                out.push(mips_addu(V1, V1, T9));
                            } else {
                                out.push(mips_subu(V1, V1, T9));
                            }
                            Self::emit_arm_put_reg(&mut out, rn, V1);
                        } else {
                            let imm12 = (op & 0xFFF) as i16;
                            if imm12 != 0 {
                                out.push(mips_addiu(V1, V1, if up { imm12 } else { -imm12 }));
                                Self::emit_arm_put_reg(&mut out, rn, V1);
                            }
                        }
                    }
                }
                ArmKind::HalfXfer => {
                    let pre = (op & (1 << 24)) != 0;
                    let up = (op & (1 << 23)) != 0;
                    let imm = (op & (1 << 22)) != 0;
                    let writeback = (op & (1 << 21)) != 0;
                    let load = (op & (1 << 20)) != 0;
                    let rn = ((op >> 16) & 0xF) as usize;
                    let rd = ((op >> 12) & 0xF) as usize;
                    let sh = (op >> 5) & 3;
                    let off_imm = (((op >> 4) & 0xF0) | (op & 0x0F)) as i16;
                    let rm = (op & 0xF) as usize;

                    Self::emit_arm_get_reg(&mut out, rn, T8, pc8);
                    if pre {
                        if imm {
                            if off_imm == 0 {
                                out.push(mips_or(V1, T8, ZERO));
                            } else {
                                out.push(mips_addiu(V1, T8, if up { off_imm } else { -off_imm }));
                            }
                        } else {
                            Self::emit_arm_get_reg(&mut out, rm, T9, pc8);
                            if up {
                                out.push(mips_addu(V1, T8, T9));
                            } else {
                                out.push(mips_subu(V1, T8, T9));
                            }
                        }
                    } else {
                        out.push(mips_or(V1, T8, ZERO));
                    }

                    if load {
                        let w = match sh {
                            1 => 2u8,    // LDRH
                            2 => 0x81u8, // LDRSB
                            _ => 0x82u8, // LDRSH
                        };
                        let dst_reg = if rd < 8 { gba_low_reg(rd) } else { A2 };
                        Self::emit_fast_load(&mut out, dst_reg, w, &mut op_bails);
                        if rd >= 8 {
                            Self::emit_arm_put_reg(&mut out, rd, A2);
                        }
                    } else {
                        let src_reg = if rd < 8 {
                            gba_low_reg(rd)
                        } else {
                            Self::emit_arm_get_reg(&mut out, rd, A2, pc8);
                            A2
                        };
                        Self::emit_fast_store(&mut out, src_reg, 2, &mut op_bails);
                    }

                    let do_wb = (!pre || writeback) && (!load || rn != rd);
                    if do_wb {
                        if pre {
                            Self::emit_arm_put_reg(&mut out, rn, V1);
                        } else if imm {
                            if off_imm != 0 {
                                out.push(mips_addiu(V1, V1, if up { off_imm } else { -off_imm }));
                                Self::emit_arm_put_reg(&mut out, rn, V1);
                            }
                        } else {
                            Self::emit_arm_get_reg(&mut out, rm, T9, pc8);
                            if up {
                                out.push(mips_addu(V1, V1, T9));
                            } else {
                                out.push(mips_subu(V1, V1, T9));
                            }
                            Self::emit_arm_put_reg(&mut out, rn, V1);
                        }
                    }
                }
                ArmKind::Branch => {
                    let is_link = (op & 0x0100_0000) != 0;
                    let tgt = s.branch_target;
                    let mut not_taken: Option<usize> = None;
                    if s.cond != 0xE {
                        Self::emit_cond_test(&mut out, s.cond);
                        not_taken = Some(out.len());
                        out.push(mips_beq(AT, ZERO, 0));
                        out.push(mips_nop());
                    }
                    if is_link {
                        Self::emit_li32(&mut out, T8, s.pc.wrapping_add(4));
                        out.push(mips_sw(T8, 56, A0)); // LR = pc + 4
                        Self::emit_li32(&mut out, A2, tgt);
                        out.push(mips_jr(S2));
                        out.push(mips_addiu(V0, V0, -3));
                        if s.cond == 0xE {
                            fell_through = false;
                        }
                    } else {
                        let tgt_idx = internal_target[i];
                        out.push(mips_addiu(V0, V0, -3));
                        if tgt_idx != usize::MAX && tgt_idx <= i {
                            // Native ARM inner loop! (SoundMainRAM_Reverb / _081DD0B0!)
                            let loop_back = out.len();
                            out.push(mips_bgtz(V0, 0));
                            out.push(mips_nop());
                            out.patch_branch(loop_back, op_mips_offset[tgt_idx]);
                            Self::emit_li32(&mut out, A2, tgt);
                            out.push(mips_jr(S3));
                            out.push(mips_nop());
                        } else if tgt_idx != usize::MAX && tgt_idx > i {
                            forward_patches.push((out.len(), tgt_idx));
                            out.push(mips_beq(ZERO, ZERO, 0));
                            out.push(mips_nop());
                        } else {
                            ext_exits.push((out.len(), tgt));
                            out.push(mips_beq(ZERO, ZERO, 0));
                            out.push(mips_nop());
                        }
                        if s.cond == 0xE {
                            fell_through = false;
                        }
                    }
                    if let Some(nt) = not_taken {
                        out.patch_branch(nt, out.len());
                    }
                }
                ArmKind::Bx => {
                    let rm = (op & 0xF) as usize;
                    Self::emit_arm_get_reg(&mut out, rm, T9, pc8);
                    out.push(mips_andi(AT, T9, 1));
                    let bx_arm = out.len();
                    out.push(mips_beq(AT, ZERO, 0));
                    out.push(mips_nop());
                    // Switch to Thumb
                    out.push(mips_ori(A3, A3, FLAG_T as u16));
                    out.push(mips_addiu(AT, ZERO, -2));
                    out.push(mips_and(A2, T9, AT));
                    let bx_done = out.len();
                    out.push(mips_beq(ZERO, ZERO, 0));
                    out.push(mips_nop());
                    // Stay ARM
                    out.patch_branch(bx_arm, out.len());
                    out.push(mips_lui(AT, 0xFFFF));
                    out.push(mips_ori(AT, AT, !(FLAG_T as u16)));
                    out.push(mips_and(A3, A3, AT));
                    out.push(mips_addiu(AT, ZERO, -4));
                    out.push(mips_and(A2, T9, AT));
                    out.patch_branch(bx_done, out.len());
                    out.push(mips_jr(S2));
                    out.push(mips_addiu(V0, V0, -(s.cycles as i16)));
                    if s.cond == 0xE {
                        fell_through = false;
                    }
                }
            }

            if !s.is_terminator {
                out.push(mips_addiu(V0, V0, -(s.cycles as i16)));
            }
            if let Some(skip) = cond_skip_branch {
                // Skipped conditional op costs 1 cycle
                let skip_done = out.len();
                out.push(mips_beq(ZERO, ZERO, 0));
                out.push(mips_nop());
                out.patch_branch(skip, out.len());
                out.push(mips_addiu(V0, V0, -1));
                out.patch_branch(skip_done, out.len());
            }
            if !op_bails.is_empty() {
                bail_exits.push((op_bails, s.pc));
            }

            emitted_ops += 1;
            total_straight_cycles += s.cycles;
        }

        for (br_idx, tgt_idx) in forward_patches {
            if tgt_idx < emitted_ops {
                out.patch_branch(br_idx, op_mips_offset[tgt_idx]);
            } else {
                ext_exits.push((br_idx, ops[tgt_idx].pc));
            }
        }

        let end_pc = ops[emitted_ops - 1].pc.wrapping_add(4);

        if fell_through {
            Self::emit_li32(&mut out, A2, end_pc);
            out.push(mips_jr(S2));
            out.push(mips_nop());
        }

        for (br_idx, tgt_pc) in ext_exits {
            if out.len() + 5 > MAX_BLOCK_MIPS_INSNS {
                out.overflowed = true;
                break;
            }
            out.patch_branch(br_idx, out.len());
            Self::emit_li32(&mut out, A2, tgt_pc);
            out.push(mips_jr(S2));
            out.push(mips_nop());
        }

        for (branches, bail_pc) in bail_exits {
            if out.len() + 5 > MAX_BLOCK_MIPS_INSNS {
                out.overflowed = true;
                break;
            }
            let target = out.len();
            for b in branches {
                out.patch_branch(b, target);
            }
            Self::emit_li32(&mut out, A2, bail_pc);
            out.push(mips_jr(S3));
            out.push(mips_nop());
        }

        self.commit_block(gba_pc, end_pc, false, total_straight_cycles, &out)
    }

    /// Convenience wrapper for unit tests without a ROM pool (reads zero for PC-relative pools).
    pub fn compile_thumb_block(
        &mut self,
        gba_pc: u32,
        thumb_words: &[u16],
    ) -> Option<CompiledBlock> {
        self.compile_thumb_block_with_pool(gba_pc, thumb_words, |_| 0)
    }

    pub fn block_code(&self, block: &CompiledBlock) -> &[u32] {
        &self.code_buf[block.code_offset..block.code_offset + block.word_len]
    }

    pub fn block_ptr(&self, block: &CompiledBlock) -> *const u32 {
        unsafe { self.code_buf.as_ptr().add(block.code_offset) }
    }

    /// O(1) direct-mapped lookup for Thumb or ARM block at `gba_pc`.
    #[inline(always)]
    pub fn lookup_mode(&self, gba_pc: u32, is_thumb: bool) -> Option<CompiledBlock> {
        let tag = make_block_tag(gba_pc, is_thumb);
        let slot = Self::hash_slot(tag);
        let blk = self.lookup_table[slot]?;
        if blk.gba_pc == gba_pc && blk.is_thumb == is_thumb {
            Some(blk)
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn lookup(&self, gba_pc: u32) -> Option<CompiledBlock> {
        self.lookup_mode(gba_pc, true)
    }

    /// Invalidates ONLY compiled IWRAM blocks overlapping the 1 KB pages in `dirty_pages`,
    /// preserving all ROM blocks and all unaffected IWRAM code pages.
    pub fn invalidate_iwram_pages(&mut self, dirty_pages: u32) {
        if (self.iwram_code_mask & dirty_pages) == 0 {
            return;
        }
        let mut remaining_mask = 0u32;
        for slot in 0..LOOKUP_TABLE_LEN {
            if let Some(blk) = self.lookup_table[slot] {
                if (blk.iwram_page_mask & dirty_pages) != 0 {
                    self.lookup_table[slot] = None;
                    self.native_lut[slot] = LutEntry::EMPTY;
                } else {
                    remaining_mask |= blk.iwram_page_mask;
                }
            }
            let rtag = self.rejected_tags[slot];
            if rtag != u32::MAX && (rtag >> 24) == 0x03 {
                let page = ((rtag as usize) & 0x7FFF) >> 10;
                if (dirty_pages & (1u32 << page)) != 0 {
                    self.rejected_tags[slot] = u32::MAX;
                }
            }
        }
        self.iwram_code_mask = remaining_mask;
        self.has_iwram_blocks = remaining_mask != 0;
    }

    pub fn invalidate_all(&mut self) {
        self.lookup_table.fill(None);
        self.native_lut.fill(LutEntry::EMPTY);
        self.rejected_tags.fill(u32::MAX);
        self.code_buf.truncate(TRAMPOLINE_WORDS);
        self.iwram_code_mask = 0;
        self.has_iwram_blocks = false;
        self.cache_flushed_since_sync = true;
    }

    /// Enters the native MIPS Chained Runner Trampoline at `code_buf[0]`, executing chained
    /// Thumb & ARM blocks continuously until `cycles_budget` is consumed or an uncompiled PC /
    /// I/O bailout is reached.
    ///
    /// # Safety
    /// Caller must flush D-cache and invalidate I-cache for all emitted blocks and trampoline.
    #[cfg(target_os = "psp")]
    pub unsafe fn execute_chained_psp(
        &mut self,
        ctx: &mut CpuContext,
        mem: &JitMemMap,
        cycles_budget: i32,
    ) -> u32 {
        let entry: unsafe extern "C" fn(
            *mut CpuContext,
            *const JitMemMap,
            *const LutEntry,
            i32,
        ) -> u32 = unsafe { core::mem::transmute(self.code_buf.as_ptr()) };
        self.executed_blocks += 1;
        unsafe {
            entry(
                ctx as *mut CpuContext,
                mem as *const JitMemMap,
                self.native_lut.as_ptr(),
                cycles_budget,
            )
        }
    }

    /// Host reference MIPS R4000 / Allegrex simulator that executes the EXACT emitted
    /// Chained Trampoline (`code_buf[0..TRAMPOLINE_WORDS]`), `DISPATCH` LUT chaining,
    /// all compiled Thumb & ARM blocks, and `EXIT` stub with full branch delay slots and
    /// O32 ABI stack/callee-saved verification!
    #[cfg(not(target_os = "psp"))]
    pub fn verify_run_chained(
        &self,
        ctx: &mut CpuContext,
        mem: Option<&mut JitMemMap>,
        cycles_budget: i32,
    ) -> u32 {
        const CTX_BASE: u32 = 0x1000_0000;
        const MEM_BASE: u32 = 0x2000_0000;
        const ROM_VA: u32 = 0x3000_0000;
        const EWRAM_VA: u32 = 0x4000_0000;
        const IWRAM_VA: u32 = 0x5000_0000;
        const STACK_BASE: u32 = 0x7000_0000;
        const STACK_TOP: u32 = STACK_BASE + 1024;
        const LUT_VA: u32 = 0x8000_0000;
        const RET_SENTINEL: u32 = 0xFFFF_FFFC;

        let mut regs = [0u32; 32];
        let mut stack = [0u8; 1024];
        let mut lo = 0u32;

        // Seed sentinel values in callee-saved $s0..$s3 to prove O32 ABI preservation
        regs[S0 as usize] = 0xDEAD_0000;
        regs[S1 as usize] = 0xDEAD_0001;
        regs[S2 as usize] = 0xDEAD_0002;
        regs[S3 as usize] = 0xDEAD_0003;
        regs[SP as usize] = STACK_TOP;
        regs[RA as usize] = RET_SENTINEL;
        regs[A0 as usize] = CTX_BASE;
        regs[A1 as usize] = MEM_BASE;
        regs[A2 as usize] = LUT_VA;
        regs[A3 as usize] = cycles_budget as u32;

        let read_u8 = |mem: &Option<&mut JitMemMap>, stack: &[u8; 1024], addr: u32| -> u8 {
            if (STACK_BASE..STACK_TOP).contains(&addr) {
                return stack[(addr - STACK_BASE) as usize];
            }
            if let Some(m) = mem {
                if (IWRAM_VA..IWRAM_VA + 0x8000).contains(&addr) && !m.iwram_ptr.is_null() {
                    return unsafe { *m.iwram_ptr.add((addr - IWRAM_VA) as usize) };
                }
                if (EWRAM_VA..EWRAM_VA + 0x4_0000).contains(&addr) && !m.ewram_ptr.is_null() {
                    return unsafe { *m.ewram_ptr.add((addr - EWRAM_VA) as usize) };
                }
                if addr >= ROM_VA && (addr - ROM_VA) < m.rom_len && !m.rom_ptr.is_null() {
                    return unsafe { *m.rom_ptr.add((addr - ROM_VA) as usize) };
                }
            }
            panic!("unexpected simulated read8 at {addr:#010x}");
        };

        let write_u8 =
            |mem: &mut Option<&mut JitMemMap>, stack: &mut [u8; 1024], addr: u32, val: u8| {
                if (STACK_BASE..STACK_TOP).contains(&addr) {
                    stack[(addr - STACK_BASE) as usize] = val;
                    return;
                }
                if let Some(m) = mem {
                    if (IWRAM_VA..IWRAM_VA + 0x8000).contains(&addr) && !m.iwram_ptr.is_null() {
                        unsafe { *m.iwram_ptr.add((addr - IWRAM_VA) as usize) = val };
                        return;
                    }
                    if (EWRAM_VA..EWRAM_VA + 0x4_0000).contains(&addr) && !m.ewram_ptr.is_null() {
                        unsafe { *m.ewram_ptr.add((addr - EWRAM_VA) as usize) = val };
                        return;
                    }
                }
                panic!("unexpected simulated write8 at {addr:#010x}");
            };

        let lut = &self.native_lut;
        let read_u32 = |ctx: &CpuContext,
                        mem: &Option<&mut JitMemMap>,
                        stack: &[u8; 1024],
                        addr: u32|
         -> u32 {
            if (CTX_BASE..CTX_BASE + 72).contains(&addr) {
                let off = (addr - CTX_BASE) as usize;
                return if off < 64 {
                    ctx.r[off / 4]
                } else if off == 64 {
                    ctx.cpsr
                } else {
                    ctx.cycles_done
                };
            }
            if (MEM_BASE..MEM_BASE + 20).contains(&addr) {
                let off = addr - MEM_BASE;
                return match (off, mem) {
                    (0, Some(m)) => {
                        if m.rom_ptr.is_null() {
                            0
                        } else {
                            ROM_VA
                        }
                    }
                    (4, Some(m)) => m.rom_len,
                    (8, Some(m)) => {
                        if m.ewram_ptr.is_null() {
                            0
                        } else {
                            EWRAM_VA
                        }
                    }
                    (12, Some(m)) => {
                        if m.iwram_ptr.is_null() {
                            0
                        } else {
                            IWRAM_VA
                        }
                    }
                    (16, Some(m)) => m.iwram_code_mask,
                    _ => 0,
                };
            }
            let lut_bytes = (LOOKUP_TABLE_LEN * 8) as u32;
            if (LUT_VA..LUT_VA + lut_bytes).contains(&addr) {
                let off = (addr - LUT_VA) as usize;
                let entry = lut[off / 8];
                return if (off & 7) == 0 {
                    entry.tag
                } else {
                    entry.target_ptr
                };
            }
            let b0 = read_u8(mem, stack, addr) as u32;
            let b1 = read_u8(mem, stack, addr + 1) as u32;
            let b2 = read_u8(mem, stack, addr + 2) as u32;
            let b3 = read_u8(mem, stack, addr + 3) as u32;
            b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
        };

        let write_u32 = |ctx: &mut CpuContext,
                         mem: &mut Option<&mut JitMemMap>,
                         stack: &mut [u8; 1024],
                         addr: u32,
                         val: u32| {
            if (CTX_BASE..CTX_BASE + 72).contains(&addr) {
                let off = (addr - CTX_BASE) as usize;
                if off < 64 {
                    ctx.r[off / 4] = val;
                } else if off == 64 {
                    ctx.cpsr = val;
                } else if off == 68 {
                    ctx.cycles_done = val;
                }
                return;
            }
            let b = val.to_le_bytes();
            for (k, &byte) in b.iter().enumerate() {
                write_u8(mem, stack, addr + k as u32, byte);
            }
        };

        let exec_one = |w: u32,
                        regs: &mut [u32; 32],
                        lo: &mut u32,
                        ctx: &mut CpuContext,
                        mem: &mut Option<&mut JitMemMap>,
                        stack: &mut [u8; 1024],
                        next_pc: usize|
         -> (Option<usize>, bool) {
            if w == 0 {
                return (None, false);
            }
            let op = (w >> 26) & 0x3F;
            let rs = ((w >> 21) & 0x1F) as usize;
            let rt = ((w >> 16) & 0x1F) as usize;
            let rd = ((w >> 11) & 0x1F) as usize;
            let sa = (w >> 6) & 0x1F;
            let funct = w & 0x3F;
            let imm = (w & 0xFFFF) as u16;
            let simm = imm as i16 as i32 as u32;
            let mut branch_target: Option<usize> = None;
            let mut do_return = false;

            match op {
                0x00 => match funct {
                    0x00 => regs[rd] = regs[rt] << sa,
                    0x02 => regs[rd] = regs[rt] >> sa,
                    0x03 => regs[rd] = ((regs[rt] as i32) >> sa) as u32,
                    0x06 => regs[rd] = regs[rt] >> (regs[rs] & 31),
                    0x08 => {
                        let target = regs[rs];
                        if target == RET_SENTINEL {
                            do_return = true;
                        } else {
                            branch_target = Some(((target - SIM_CODE_VA) / 4) as usize);
                        }
                    }
                    0x12 => regs[rd] = *lo,
                    0x19 => *lo = regs[rs].wrapping_mul(regs[rt]),
                    0x21 => regs[rd] = regs[rs].wrapping_add(regs[rt]),
                    0x23 => regs[rd] = regs[rs].wrapping_sub(regs[rt]),
                    0x24 => regs[rd] = regs[rs] & regs[rt],
                    0x25 => regs[rd] = regs[rs] | regs[rt],
                    0x26 => regs[rd] = regs[rs] ^ regs[rt],
                    0x27 => regs[rd] = !(regs[rs] | regs[rt]),
                    0x2B => regs[rd] = u32::from(regs[rs] < regs[rt]),
                    _ => panic!("unexpected MIPS R-type funct {funct:#x}"),
                },
                0x01 => {
                    assert_eq!(rt, 0x11, "unexpected REGIMM rt {rt:#x}");
                    regs[RA as usize] = SIM_CODE_VA.wrapping_add(((next_pc + 1) as u32) * 4);
                    if (regs[rs] as i32) >= 0 {
                        branch_target = Some((next_pc as isize + (imm as i16) as isize) as usize);
                    }
                }
                0x04 => {
                    if regs[rs] == regs[rt] {
                        branch_target = Some((next_pc as isize + (imm as i16) as isize) as usize);
                    }
                }
                0x05 => {
                    if regs[rs] != regs[rt] {
                        branch_target = Some((next_pc as isize + (imm as i16) as isize) as usize);
                    }
                }
                0x06 => {
                    if (regs[rs] as i32) <= 0 {
                        branch_target = Some((next_pc as isize + (imm as i16) as isize) as usize);
                    }
                }
                0x07 => {
                    if (regs[rs] as i32) > 0 {
                        branch_target = Some((next_pc as isize + (imm as i16) as isize) as usize);
                    }
                }
                0x09 => regs[rt] = regs[rs].wrapping_add(simm),
                0x0A => regs[rt] = u32::from((regs[rs] as i32) < (simm as i32)),
                0x0B => regs[rt] = u32::from(regs[rs] < simm),
                0x0C => regs[rt] = regs[rs] & (imm as u32),
                0x0D => regs[rt] = regs[rs] | (imm as u32),
                0x0F => regs[rt] = (imm as u32) << 16,
                0x20 => {
                    let addr = regs[rs].wrapping_add(simm);
                    regs[rt] = read_u8(mem, stack, addr) as i8 as i32 as u32;
                }
                0x21 => {
                    let addr = regs[rs].wrapping_add(simm);
                    let lo_b = read_u8(mem, stack, addr) as u16;
                    let hi_b = read_u8(mem, stack, addr + 1) as u16;
                    regs[rt] = (lo_b | (hi_b << 8)) as i16 as i32 as u32;
                }
                0x23 => {
                    let addr = regs[rs].wrapping_add(simm);
                    regs[rt] = read_u32(ctx, mem, stack, addr);
                }
                0x24 => {
                    let addr = regs[rs].wrapping_add(simm);
                    regs[rt] = read_u8(mem, stack, addr) as u32;
                }
                0x25 => {
                    let addr = regs[rs].wrapping_add(simm);
                    let lo_b = read_u8(mem, stack, addr) as u32;
                    let hi_b = read_u8(mem, stack, addr + 1) as u32;
                    regs[rt] = lo_b | (hi_b << 8);
                }
                0x28 => {
                    let addr = regs[rs].wrapping_add(simm);
                    write_u8(mem, stack, addr, regs[rt] as u8);
                }
                0x29 => {
                    let addr = regs[rs].wrapping_add(simm);
                    write_u8(mem, stack, addr, regs[rt] as u8);
                    write_u8(mem, stack, addr + 1, (regs[rt] >> 8) as u8);
                }
                0x2B => {
                    let addr = regs[rs].wrapping_add(simm);
                    write_u32(ctx, mem, stack, addr, regs[rt]);
                }
                _ => panic!("unexpected MIPS opcode {op:#x} word {w:#010x}"),
            }
            regs[0] = 0;
            (branch_target, do_return)
        };

        let mut mem_opt = mem;
        let code = &self.code_buf;
        let mut pc = 0usize;
        let mut steps = 0usize;

        while pc < code.len() && steps < 400_000 {
            let w = code[pc];
            let next_pc = pc + 1;
            steps += 1;

            let (branch_target, do_return) = exec_one(
                w,
                &mut regs,
                &mut lo,
                ctx,
                &mut mem_opt,
                &mut stack,
                next_pc,
            );

            if do_return || branch_target.is_some() {
                if next_pc < code.len() {
                    let _ = exec_one(
                        code[next_pc],
                        &mut regs,
                        &mut lo,
                        ctx,
                        &mut mem_opt,
                        &mut stack,
                        next_pc + 1,
                    );
                }
                if do_return {
                    assert_eq!(regs[SP as usize], STACK_TOP, "O32 stack unbalanced");
                    assert_eq!(regs[S0 as usize], 0xDEAD_0000);
                    assert_eq!(regs[S1 as usize], 0xDEAD_0001);
                    assert_eq!(regs[S2 as usize], 0xDEAD_0002);
                    assert_eq!(regs[S3 as usize], 0xDEAD_0003);
                    return regs[V0 as usize];
                }
                pc = branch_target.unwrap();
            } else {
                pc = next_pc;
            }
        }

        panic!("simulated MIPS chained runner exceeded step cap or fell off end");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gba::arm7tdmi::{Arm7Tdmi, FLAG_C, FLAG_N, FLAG_V, FLAG_Z};
    use crate::gba::bus::{GbaBus, RomBacking};

    #[test]
    fn compiles_thumb_alu_block_to_valid_mips_allegrex_code_with_exact_parity() {
        let thumb: [u16; 5] = [0x200A, 0x2114, 0x1842, 0x0052, 0x3A05];
        let mut rom = alloc::vec![0u8; 0x100];
        for (i, w) in thumb.iter().enumerate() {
            rom[i * 2..i * 2 + 2].copy_from_slice(&w.to_le_bytes());
        }

        let mut bus = GbaBus::new(RomBacking::InMemory(rom));
        let mut ref_cpu = Arm7Tdmi::new();
        ref_cpu.reset_skip_bios();
        ref_cpu.ctx.cpsr |= FLAG_T;
        for _ in 0..5 {
            ref_cpu.step(&mut bus);
        }

        let mut jit = MipsDynarec::new(64 * 1024);
        let blk = jit
            .compile_thumb_block(0x0800_0000, &thumb)
            .expect("block compiles");
        assert!(blk.word_len > 0);

        let mut jit_ctx = CpuContext {
            cpsr: FLAG_T | 0x1F,
            ..CpuContext::default()
        };
        jit_ctx.r[15] = 0x0800_0000;
        let cycles = jit.verify_run_chained(&mut jit_ctx, None, 256);

        assert_eq!(cycles, 5);
        assert_eq!(jit_ctx.r[0], ref_cpu.ctx.r[0]);
        assert_eq!(jit_ctx.r[1], ref_cpu.ctx.r[1]);
        assert_eq!(jit_ctx.r[2], ref_cpu.ctx.r[2]);
        assert_eq!(jit_ctx.r[15], ref_cpu.ctx.r[15]);
        assert_eq!(
            jit_ctx.cpsr & (FLAG_N | FLAG_Z | FLAG_C | FLAG_V),
            ref_cpu.ctx.cpsr & (FLAG_N | FLAG_Z | FLAG_C | FLAG_V)
        );
    }

    #[test]
    fn dynarec_matches_arm7tdmi_carry_and_overflow_flags_and_bounds_code_cache() {
        let thumb: [u16; 3] = [0x1C00, 0x1842, 0x1A83];
        let mut rom = alloc::vec![0u8; 0x100];
        for (i, w) in thumb.iter().enumerate() {
            rom[i * 2..i * 2 + 2].copy_from_slice(&w.to_le_bytes());
        }

        let mut jit = MipsDynarec::new(16 * 1024);
        jit.compile_thumb_block(0x0800_0000, &thumb)
            .expect("block compiles");

        let cases: &[(u32, u32)] = &[
            (0x7FFF_FFFF, 1),
            (0xFFFF_FFFF, 1),
            (0x8000_0000, 0x8000_0000),
            (5, 10),
            (10, 10),
        ];

        for &(a, b) in cases {
            let mut bus = GbaBus::new(RomBacking::InMemory(rom.clone()));
            let mut ref_cpu = Arm7Tdmi::new();
            ref_cpu.reset_skip_bios();
            ref_cpu.ctx.cpsr |= FLAG_T;
            ref_cpu.ctx.r[0] = a;
            ref_cpu.ctx.r[1] = b;
            for _ in 0..3 {
                ref_cpu.step(&mut bus);
            }

            let mut jit_ctx = CpuContext {
                cpsr: FLAG_T | 0x1F,
                ..CpuContext::default()
            };
            jit_ctx.r[0] = a;
            jit_ctx.r[1] = b;
            jit_ctx.r[15] = 0x0800_0000;
            jit.verify_run_chained(&mut jit_ctx, None, 256);

            assert_eq!(jit_ctx.r[2], ref_cpu.ctx.r[2]);
            assert_eq!(jit_ctx.r[3], ref_cpu.ctx.r[3]);
            assert_eq!(
                jit_ctx.cpsr & (FLAG_N | FLAG_Z | FLAG_C | FLAG_V),
                ref_cpu.ctx.cpsr & (FLAG_N | FLAG_Z | FLAG_C | FLAG_V),
                "NZCV mismatch for a={a:#x} b={b:#x}"
            );
        }

        for n in 0..400u32 {
            let pc = 0x0800_0000 + n * 16;
            let _ = jit.compile_thumb_block(pc, &thumb);
            assert!(jit.code_bytes_used() <= 16 * 1024);
        }
    }

    #[test]
    fn dynarec_negative_cache_rejects_uncompilable_pc_without_recompiling() {
        let mut jit = MipsDynarec::new(16 * 1024);
        let swi_only: [u16; 1] = [0xDF05];
        assert!(jit.compile_thumb_block(0x0800_1234, &swi_only).is_none());
        assert!(jit.is_rejected(0x0800_1234));
    }

    #[test]
    fn dynarec_never_panics_on_long_alu_block_near_emitter_capacity() {
        let mut jit = MipsDynarec::new(64 * 1024);
        let long_subs: [u16; 24] = [0x1A40; 24];
        let blk = jit
            .compile_thumb_block(0x0800_4000, &long_subs)
            .expect("long ALU block must compile safely without panicking");
        assert!(blk.word_len <= MAX_BLOCK_MIPS_INSNS);
    }

    #[test]
    fn dynarec_runs_native_memory_copy_loop_and_push_pop_with_exact_arm7tdmi_parity() {
        let mut rom = alloc::vec![0u8; 0x400];
        for i in 0..16u32 {
            let w = 0x1111_0000 + i * 0x0101;
            let off = 0x200 + (i as usize) * 4;
            rom[off..off + 4].copy_from_slice(&w.to_le_bytes());
        }
        rom[0x040..0x044].copy_from_slice(&0x0800_0200u32.to_le_bytes());
        rom[0x044..0x048].copy_from_slice(&0x0200_0100u32.to_le_bytes());

        let thumb: [u16; 10] = [
            0xB510, // PUSH {r4, lr}
            0x480F, // LDR r0, [pc, #60] -> 0x0800_0200
            0x490F, // LDR r1, [pc, #60] -> 0x0200_0100
            0x2210, // MOV r2, #16
            0x6803, // LDR r3, [r0, #0]
            0x600B, // STR r3, [r1, #0]
            0x3004, // ADD r0, #4
            0x3104, // ADD r1, #4
            0x3A01, // SUB r2, #1
            0xD1F9, // BNE -14 (back to 0x08)
        ];
        for (i, w) in thumb.iter().enumerate() {
            rom[i * 2..i * 2 + 2].copy_from_slice(&w.to_le_bytes());
        }
        rom[20..22].copy_from_slice(&0xBD10u16.to_le_bytes()); // POP {r4, pc}

        let mut ref_bus = GbaBus::new(RomBacking::InMemory(rom.clone()));
        let mut ref_cpu = Arm7Tdmi::new();
        ref_cpu.reset_skip_bios();
        ref_cpu.ctx.cpsr |= FLAG_T;
        ref_cpu.ctx.r[4] = 0xCAFE_BABE;
        ref_cpu.ctx.r[14] = 0x0800_0301;
        while ref_cpu.ctx.r[15] != 0x0800_0300 {
            ref_cpu.step(&mut ref_bus);
        }

        let mut jit_bus = GbaBus::new(RomBacking::InMemory(rom));
        let mut jit = MipsDynarec::new(64 * 1024);
        let mut preview = [0u16; 11];
        preview[..10].copy_from_slice(&thumb);
        preview[10] = 0xBD10;
        jit.compile_thumb_block_with_pool(0x0800_0000, &preview, |addr| jit_bus.fetch32(addr))
            .expect("compile loop + push/pop");

        let mut jit_ctx = CpuContext {
            cpsr: FLAG_T | 0x1F,
            ..CpuContext::default()
        };
        jit_ctx.r[4] = 0xCAFE_BABE;
        jit_ctx.r[13] = 0x0300_7F00;
        jit_ctx.r[14] = 0x0800_0301;
        jit_ctx.r[15] = 0x0800_0000;
        let mut mem = jit_bus.jit_mem_map(jit.iwram_code_mask);
        let cycles = jit.verify_run_chained(&mut jit_ctx, Some(&mut mem), 5000);

        assert!((160..5000).contains(&cycles));
        assert_eq!(jit_ctx.r[15], 0x0800_0300);
        assert_eq!(jit_ctx.r[13], 0x0300_7F00);
        assert_eq!(jit_ctx.r[4], 0xCAFE_BABE);
        assert_eq!(jit_ctx.r[0], ref_cpu.ctx.r[0]);
        assert_eq!(jit_ctx.r[1], ref_cpu.ctx.r[1]);
        assert_eq!(jit_ctx.r[2], ref_cpu.ctx.r[2]);
        assert_eq!(&jit_bus.ewram[0x100..0x140], &ref_bus.ewram[0x100..0x140]);
    }

    #[test]
    fn dynarec_auto_detects_wait_for_vblank_idle_loop_and_fast_forwards_budget() {
        let thumb: [u16; 3] = [0x8808, 0x07C0, 0xD0FC];
        let mut bus = GbaBus::new(RomBacking::InMemory(alloc::vec![0u8; 0x200]));
        bus.write16(0x0300_310C, 0x0000);

        let mut jit = MipsDynarec::new(16 * 1024);
        jit.compile_thumb_block(0x0800_0890, &thumb)
            .expect("compile WaitForVBlank idle loop");

        let mut ctx = CpuContext {
            cpsr: FLAG_T | 0x1F,
            ..CpuContext::default()
        };
        ctx.r[1] = 0x0300_310C;
        ctx.r[15] = 0x0800_0890;
        let mut mem = bus.jit_mem_map(jit.iwram_code_mask);
        let cycles = jit.verify_run_chained(&mut ctx, Some(&mut mem), 960);

        assert_eq!(cycles, 960);
        assert_eq!(ctx.r[15], 0x0800_0890);

        bus.write16(0x0300_310C, 0x0001);
        let mut mem2 = bus.jit_mem_map(jit.iwram_code_mask);
        let cycles2 = jit.verify_run_chained(&mut ctx, Some(&mut mem2), 960);
        assert_eq!(cycles2, 5);
        assert_eq!(ctx.r[15], 0x0800_0896);
    }

    #[test]
    fn dynarec_bails_cleanly_at_exact_pc_on_io_register_access() {
        let thumb: [u16; 3] = [0x2007, 0x6811, 0x3001];
        let mut bus = GbaBus::new(RomBacking::InMemory(alloc::vec![0u8; 0x200]));
        let mut jit = MipsDynarec::new(16 * 1024);
        jit.compile_thumb_block(0x0800_0000, &thumb)
            .expect("compile block with IO bailout");

        let mut ctx = CpuContext {
            cpsr: FLAG_T | 0x1F,
            ..CpuContext::default()
        };
        ctx.r[2] = 0x0400_0000;
        ctx.r[15] = 0x0800_0000;
        let mut mem = bus.jit_mem_map(jit.iwram_code_mask);
        let cycles = jit.verify_run_chained(&mut ctx, Some(&mut mem), 960);

        assert_eq!(cycles, 1);
        assert_eq!(ctx.r[0], 7);
        assert_eq!(ctx.r[15], 0x0800_0002);
    }

    #[test]
    fn dynarec_matches_arm7tdmi_across_all_14_bcc_conditions_and_extended_alu_ops() {
        for cond in 0u16..14 {
            let bcc: u16 = 0xD000 | (cond << 8) | 0x01;
            let thumb: [u16; 4] = [bcc, 0x2001, 0x2002, 0x300A];
            let mut rom = alloc::vec![0u8; 0x100];
            for (i, w) in thumb.iter().enumerate() {
                rom[i * 2..i * 2 + 2].copy_from_slice(&w.to_le_bytes());
            }

            let mut jit = MipsDynarec::new(16 * 1024);
            jit.compile_thumb_block(0x0800_0000, &thumb)
                .expect("compile Bcc test");

            for flags_bits in 0u32..16 {
                let cpsr = (flags_bits << 28) | FLAG_T | 0x1F;
                let mut ref_bus = GbaBus::new(RomBacking::InMemory(rom.clone()));
                let mut ref_cpu = Arm7Tdmi::new();
                ref_cpu.reset_skip_bios();
                ref_cpu.ctx.cpsr = cpsr;
                ref_cpu.ctx.r[0] = 5;
                while ref_cpu.ctx.r[15] < 0x0800_0008 {
                    ref_cpu.step(&mut ref_bus);
                }

                let mut jit_ctx = CpuContext {
                    cpsr,
                    ..CpuContext::default()
                };
                jit_ctx.r[0] = 5;
                jit_ctx.r[15] = 0x0800_0000;
                jit.verify_run_chained(&mut jit_ctx, None, 256);

                assert_eq!(
                    jit_ctx.r[0], ref_cpu.ctx.r[0],
                    "Bcc cond={cond:#x} flags={flags_bits:#x} mismatch"
                );
                assert_eq!(jit_ctx.r[15], ref_cpu.ctx.r[15]);
            }
        }

        let alu_prog: [u16; 9] = [
            0x2080, 0x0600, 0x0801, 0x1002, 0x424B, 0x434B, 0x4383, 0x414B, 0x418B,
        ];
        let mut rom = alloc::vec![0u8; 0x100];
        for (i, w) in alu_prog.iter().enumerate() {
            rom[i * 2..i * 2 + 2].copy_from_slice(&w.to_le_bytes());
        }
        let mut ref_bus = GbaBus::new(RomBacking::InMemory(rom));
        let mut ref_cpu = Arm7Tdmi::new();
        ref_cpu.reset_skip_bios();
        ref_cpu.ctx.cpsr |= FLAG_T;
        for _ in 0..alu_prog.len() {
            ref_cpu.step(&mut ref_bus);
        }

        let mut jit = MipsDynarec::new(16 * 1024);
        jit.compile_thumb_block(0x0800_0000, &alu_prog)
            .expect("compile extended ALU block");
        let mut jit_ctx = CpuContext {
            cpsr: FLAG_T | 0x1F,
            ..CpuContext::default()
        };
        jit_ctx.r[15] = 0x0800_0000;
        jit.verify_run_chained(&mut jit_ctx, None, 256);

        assert_eq!(jit_ctx.r[..4], ref_cpu.ctx.r[..4]);
        assert_eq!(
            jit_ctx.cpsr & (FLAG_N | FLAG_Z | FLAG_C | FLAG_V),
            ref_cpu.ctx.cpsr & (FLAG_N | FLAG_Z | FLAG_C | FLAG_V)
        );
    }

    #[test]
    fn dynarec_chains_thumb_bl_to_callee_and_bx_to_iwram_arm_sound_main_ram_loop() {
        // Simulates pokefirered SoundMainRAM:
        // 1. ROM Thumb caller at 0x0800_0000: BL 0x0800_0020, then ADD r0, #1
        // 2. ROM Thumb trampoline at 0x0800_0020: PUSH {lr}; LDR r1, =0x0300_1000; BX r1
        // 3. IWRAM ARM inner PCM mixer loop at 0x0300_1000 (exact _081DD0B0 instructions!):
        //      ldrsb r0, [r3], #1
        //      mul   r1, r10, r0
        //      bic   r1, r1, #0xFF0000
        //      add   r6, r1, r6, ror #8
        //      adds  r5, r5, #0x40000000
        //      bcc   -24 (back to 0x0300_1000)
        //      bx    lr   (returns back to Thumb caller via LR = 0x0800_0005!)
        let mut rom = alloc::vec![0u8; 0x200];
        // 0x0800_0000: BL +0x20 (pc4=0x0800_0004, target=0x0800_0020 -> off = 0x1C -> hi=0, lo=0x0E)
        let caller: [u16; 3] = [0xF000, 0xF80E, 0x3005]; // BL 0x0800_0020; ADD r0, #5
        for (i, w) in caller.iter().enumerate() {
            rom[i * 2..i * 2 + 2].copy_from_slice(&w.to_le_bytes());
        }
        // 0x0800_0020: LDR r1, [pc, #4] (0x4901 -> pool at 0x0800_0028); BX r1 (0x4708)
        let callee: [u16; 2] = [0x4901, 0x4708];
        for (i, w) in callee.iter().enumerate() {
            rom[0x20 + i * 2..0x20 + i * 2 + 2].copy_from_slice(&w.to_le_bytes());
        }
        rom[0x28..0x2C].copy_from_slice(&0x0300_1000u32.to_le_bytes());

        // Exact SoundMainRAM ARM32 inner mixing loop placed in IWRAM 0x0300_1000
        let arm_mixer: [u32; 7] = [
            0xE0D3_00D1, // ldrsb r0, [r3], #1
            0xE001_009A, // mul   r1, r10, r0
            0xE3C1_18FF, // bic   r1, r1, #0xFF0000
            0xE081_6466, // add   r6, r1, r6, ror #8
            0xE295_5101, // adds  r5, r5, #0x40000000
            0x3AFF_FFF9, // bcc   0x0300_1000 (pc8 = 0x0300_101C; -7*4 = -28 -> 0x0300_1000)
            0xE12F_FF1E, // bx    lr
        ];

        // Seed signed PCM sample bytes at ROM 0x0800_0100
        rom[0x100] = 0x10;
        rom[0x101] = 0xF0; // -16
        rom[0x102] = 0x25;
        rom[0x103] = 0xE0; // -32

        let setup_bus = |rom_bytes: Vec<u8>| {
            let mut b = GbaBus::new(RomBacking::InMemory(rom_bytes));
            for (i, w) in arm_mixer.iter().enumerate() {
                b.write32(0x0300_1000 + (i as u32) * 4, *w);
            }
            b.iwram_dirty_pages = 0;
            b
        };

        // Reference ARM7TDMI execution
        let mut ref_bus = setup_bus(rom.clone());
        let mut ref_cpu = Arm7Tdmi::new();
        ref_cpu.reset_skip_bios();
        ref_cpu.ctx.cpsr |= FLAG_T;
        ref_cpu.ctx.r[3] = 0x0800_0100;
        ref_cpu.ctx.r[5] = 0x0000_0000;
        ref_cpu.ctx.r[6] = 0x1234_5678;
        ref_cpu.ctx.r[10] = 0x0040_0000;
        while ref_cpu.ctx.r[15] != 0x0800_0006 {
            ref_cpu.step(&mut ref_bus);
        }

        // Chained JIT execution across ALL 4 blocks (ROM Thumb -> ROM Thumb -> IWRAM ARM loop -> ROM Thumb)
        // in ONE single native trampoline invocation!
        let mut jit_bus = setup_bus(rom);
        let mut jit = MipsDynarec::new(64 * 1024);
        jit.compile_thumb_block_with_pool(0x0800_0000, &caller[..2], |a| jit_bus.fetch32(a))
            .unwrap();
        jit.compile_thumb_block_with_pool(0x0800_0004, &caller[2..], |a| jit_bus.fetch32(a))
            .unwrap();
        jit.compile_thumb_block_with_pool(0x0800_0020, &callee, |a| jit_bus.fetch32(a))
            .unwrap();
        jit.compile_arm_block(0x0300_1000, &arm_mixer).unwrap();
        assert_ne!(jit.iwram_code_mask & (1 << 4), 0); // 0x1000 >> 10 == page 4

        let mut jit_ctx = CpuContext {
            cpsr: FLAG_T | 0x1F,
            ..CpuContext::default()
        };
        jit_ctx.r[3] = 0x0800_0100;
        jit_ctx.r[5] = 0x0000_0000;
        jit_ctx.r[6] = 0x1234_5678;
        jit_ctx.r[10] = 0x0040_0000;
        jit_ctx.r[15] = 0x0800_0000;

        let mut mem = jit_bus.jit_mem_map(jit.iwram_code_mask);
        let cycles = jit.verify_run_chained(&mut jit_ctx, Some(&mut mem), 500);

        assert!(cycles > 20 && cycles < 500);
        assert_eq!(jit_ctx.r[15], 0x0800_0006);
        assert_ne!(jit_ctx.cpsr & FLAG_T, 0);
        assert_eq!(jit_ctx.r[0], ref_cpu.ctx.r[0]);
        assert_eq!(jit_ctx.r[1], ref_cpu.ctx.r[1]);
        assert_eq!(jit_ctx.r[3], ref_cpu.ctx.r[3]);
        assert_eq!(jit_ctx.r[5], ref_cpu.ctx.r[5]);
        assert_eq!(jit_ctx.r[6], ref_cpu.ctx.r[6]);
    }

    #[test]
    fn dynarec_iwram_smc_guard_bails_on_code_page_write_and_allows_data_page_write() {
        let mut bus = GbaBus::new(RomBacking::InMemory(alloc::vec![0u8; 0x200]));
        let mut jit = MipsDynarec::new(64 * 1024);
        // Compile a dummy ARM block in IWRAM page 4 (0x0300_1000)
        jit.compile_arm_block(0x0300_1000, &[0xE280_0001, 0xE12F_FF1E])
            .unwrap();
        assert_eq!(jit.iwram_code_mask, 1 << 4);

        // Compile a ROM Thumb block that writes r0 to [r1]: MOV r0, #9; STR r0, [r1]; ADD r0, #1
        let store_prog: [u16; 3] = [0x2009, 0x6008, 0x3001];
        jit.compile_thumb_block(0x0800_0000, &store_prog).unwrap();

        // 1. Writing to IWRAM DATA page 8 (0x0300_2000) MUST succeed inline without bailing!
        let mut ctx = CpuContext {
            cpsr: FLAG_T | 0x1F,
            ..CpuContext::default()
        };
        ctx.r[1] = 0x0300_2000;
        ctx.r[15] = 0x0800_0000;
        let mut mem = bus.jit_mem_map(jit.iwram_code_mask);
        let c1 = jit.verify_run_chained(&mut ctx, Some(&mut mem), 100);
        assert_eq!(c1, 5);
        assert_eq!(ctx.r[0], 10);
        assert_eq!(bus.read32(0x0300_2000), 9);

        // 2. Writing to IWRAM CODE page 4 (0x0300_1004) MUST bail cleanly at STR PC (0x0800_0002)!
        ctx.r[0] = 0;
        ctx.r[1] = 0x0300_1004;
        ctx.r[15] = 0x0800_0000;
        let mut mem2 = bus.jit_mem_map(jit.iwram_code_mask);
        let c2 = jit.verify_run_chained(&mut ctx, Some(&mut mem2), 100);
        assert_eq!(c2, 1);
        assert_eq!(ctx.r[15], 0x0800_0002);

        // 3. Invalidating page 4 removes only page 4's block and keeps ROM blocks alive!
        jit.invalidate_iwram_pages(1 << 4);
        assert_eq!(jit.iwram_code_mask, 0);
        assert!(jit.lookup_mode(0x0300_1000, false).is_none());
        assert!(jit.lookup_mode(0x0800_0000, true).is_some());
    }

    #[test]
    fn dynarec_compiles_thumb_stmia_no_reverb_loop_and_arm_reverb_loop_with_exact_parity() {
        // Test 1: Thumb Format 15 STMIA (SoundMainRAM_NoReverb_Loop)
        let mut bus = GbaBus::new(RomBacking::InMemory(alloc::vec![0u8; 0x200]));
        bus.write32(0x0300_2000, 0xAAAA_BBBB);
        bus.write32(0x0300_2004, 0xCCCC_DDDD);
        // MOV r0, #0; STMIA r5!, {r0}; STMIA r5!, {r0}
        let stmia_prog: [u16; 3] = [0x2000, 0xC501, 0xC501];
        let mut jit = MipsDynarec::new(64 * 1024);
        jit.compile_thumb_block(0x0800_0000, &stmia_prog).unwrap();
        let mut ctx = CpuContext {
            cpsr: FLAG_T | 0x1F,
            ..CpuContext::default()
        };
        ctx.r[5] = 0x0300_2000;
        ctx.r[15] = 0x0800_0000;
        let mut mem = bus.jit_mem_map(jit.iwram_code_mask);
        jit.verify_run_chained(&mut ctx, Some(&mut mem), 100);
        assert_eq!(ctx.r[5], 0x0300_2008);
        assert_eq!(bus.read32(0x0300_2000), 0);
        assert_eq!(bus.read32(0x0300_2004), 0);

        // Test 2: Exact pokefirered SoundMainRAM_Reverb ARM loop!
        let reverb_arm: [u32; 15] = [
            0xE195_00D6, // ldrsb r0, [r5, r6]
            0xE1D5_10D0, // ldrsb r1, [r5]
            0xE080_0001, // add   r0, r0, r1
            0xE197_10D6, // ldrsb r1, [r7, r6]
            0xE080_0001, // add   r0, r0, r1
            0xE0D7_10D1, // ldrsb r1, [r7], #1
            0xE080_0001, // add   r0, r0, r1
            0xE001_0390, // mul   r1, r0, r3
            0xE1A0_04C1, // mov   r0, r1, asr #9
            0xE310_0080, // tst   r0, #0x80
            0x1280_0001, // addne r0, r0, #1
            0xE7C5_0006, // strb  r0, [r5, r6]
            0xE4C5_0001, // strb  r0, [r5], #1
            0xE254_4001, // subs  r4, r4, #1
            0xCAFF_FFF0, // bgt   -64 (back to idx 0: pc8 = 14*4+8 = 64 -> -16*4 = -64 -> 0!)
        ];
        let mut ref_bus = GbaBus::new(RomBacking::InMemory(alloc::vec![0u8; 0x200]));
        for i in 0..8usize {
            ref_bus.write8(0x0300_3000 + i as u32, (i as u8).wrapping_mul(19));
            ref_bus.write8(0x0300_3040 + i as u32, 0xE0u8.wrapping_add(i as u8 * 7));
            ref_bus.write8(0x0300_3100 + i as u32, 0x12u8.wrapping_add(i as u8 * 5));
            ref_bus.write8(0x0300_3140 + i as u32, 0xF4u8.wrapping_sub(i as u8 * 3));
        }
        for (i, w) in reverb_arm.iter().enumerate() {
            ref_bus.write32(0x0300_1200 + (i as u32) * 4, *w);
        }

        let mut jit_bus = GbaBus::new(RomBacking::InMemory(alloc::vec![0u8; 0x200]));
        jit_bus.iwram.copy_from_slice(&ref_bus.iwram);

        let mut ref_cpu = Arm7Tdmi::new();
        ref_cpu.reset_skip_bios();
        ref_cpu.ctx.r[3] = 50; // reverb level
        ref_cpu.ctx.r[4] = 8; // 8 samples
        ref_cpu.ctx.r[5] = 0x0300_3000;
        ref_cpu.ctx.r[6] = 0x40;
        ref_cpu.ctx.r[7] = 0x0300_3100;
        ref_cpu.ctx.r[15] = 0x0300_1200;
        while ref_cpu.ctx.r[15] != 0x0300_1200 + 15 * 4 {
            ref_cpu.step(&mut ref_bus);
        }

        let mut jit2 = MipsDynarec::new(64 * 1024);
        jit2.compile_arm_block(0x0300_1200, &reverb_arm).unwrap();
        let mut jit_ctx = CpuContext::default();
        jit_ctx.r[3] = 50;
        jit_ctx.r[4] = 8;
        jit_ctx.r[5] = 0x0300_3000;
        jit_ctx.r[6] = 0x40;
        jit_ctx.r[7] = 0x0300_3100;
        jit_ctx.r[15] = 0x0300_1200;
        let mut mem2 = jit_bus.jit_mem_map(jit2.iwram_code_mask);
        jit2.verify_run_chained(&mut jit_ctx, Some(&mut mem2), 5000);

        assert_eq!(jit_ctx.r[15], ref_cpu.ctx.r[15]);
        assert_eq!(jit_ctx.r[4], 0);
        assert_eq!(jit_ctx.r[5], ref_cpu.ctx.r[5]);
        assert_eq!(jit_ctx.r[7], ref_cpu.ctx.r[7]);
        assert_eq!(
            &jit_bus.iwram[0x3000..0x3048],
            &ref_bus.iwram[0x3000..0x3048],
            "SoundMainRAM_Reverb ARM JIT diverged from ARM7TDMI"
        );
    }
}
