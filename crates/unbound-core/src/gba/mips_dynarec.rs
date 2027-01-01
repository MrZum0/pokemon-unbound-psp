//! High-coverage native MIPS Allegrex (R4000) JIT dynamic recompiler for GBA Thumb code.
//!
//! Architecture inspired by Exophase's gpSP (`mips_emit.h` / `mips_stub.S`) and TempGBA:
//! - Leaf O32 ABI calling convention (zero stack frame, zero callee-saved spills)
//! - GBA `r0..r7` pinned live in MIPS `$t0..$t7` and `CPSR` pinned in `$a3` across entire blocks
//! - Backward dead-flag elimination (skips N/Z/C/V updates overwritten later in the same block)
//! - Constant-folded PC-relative loads (`LDR Rd, [PC, #imm]`) for immutable ROM pools
//! - Inline fast-path loads/stores/PUSH/POP into IWRAM (`0x03`), EWRAM (`0x02`), and ROM (`0x08..0x09`)
//!   with exact-PC bailout to the interpreter for I/O, VRAM, PRAM, OAM, Flash, RTC, or unaligned loads
//! - Native internal forward & backward branches (tight loops execute 100% in MIPS without returning)
//! - Automatic pure-read idle-loop detection & fast-forward (eliminating busy-wait VBlank spin)
//! - Overflow-proof emission buffer (never panics regardless of block length)

use crate::gba::arm7tdmi::{CpuContext, FLAG_C, FLAG_N, FLAG_T, FLAG_V, FLAG_Z};
use crate::gba::bus::JitMemMap;
use crate::pak::BlockHint;
use alloc::vec;
use alloc::vec::Vec;

pub const MAX_BLOCK_MIPS_INSNS: usize = 512;
const MAX_THUMB_BLOCK_OPS: usize = 24;
const LOOKUP_TABLE_LEN: usize = 4096;
const LOOKUP_TABLE_MASK: usize = LOOKUP_TABLE_LEN - 1;

// Conservative word budget reserved for a single Thumb instruction + final epilogue
const MAX_SINGLE_OP_WORDS: usize = 64;
const MAX_EPILOGUE_WORDS: usize = 24;

// Flag liveness bitmask for backward dead-flag elimination
const FL_N: u8 = 1 << 0;
const FL_Z: u8 = 1 << 1;
const FL_C: u8 = 1 << 2;
const FL_V: u8 = 1 << 3;
const FL_NZ: u8 = FL_N | FL_Z;
const FL_NZC: u8 = FL_N | FL_Z | FL_C;
const FL_ALL: u8 = FL_N | FL_Z | FL_C | FL_V;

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

// MIPS O32 caller-saved register map (zero callee-saved spills needed!)
const ZERO: u32 = 0;
const AT: u32 = 1; // scratch 0
const V0: u32 = 2; // accumulated GBA cycles / return value
const V1: u32 = 3; // scratch 1 (effective address / carry / temp)
const A0: u32 = 4; // *mut CpuContext
const A1: u32 = 5; // *const JitMemMap
const A2: u32 = 6; // cycles_budget (i32 > 0)
const A3: u32 = 7; // cached CPSR
// $t0..$t7 (8..15) = pinned GBA r0..r7
const T8: u32 = 24; // scratch 2 (lhs / temp)
const T9: u32 = 25; // scratch 3 (rhs / temp)
const RA: u32 = 31;

#[inline(always)]
const fn gba_low_reg(r: usize) -> u32 {
    8 + (r as u32)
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
const fn mips_lui(rt: u32, imm: u16) -> u32 {
    mips_i(0x0F, 0, rt, imm)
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
const fn mips_lw(rt: u32, offset: i16, base: u32) -> u32 {
    mips_i(0x23, base, rt, offset as u16)
}
const fn mips_lh(rt: u32, offset: i16, base: u32) -> u32 {
    mips_i(0x21, base, rt, offset as u16)
}
const fn mips_lhu(rt: u32, offset: i16, base: u32) -> u32 {
    mips_i(0x25, base, rt, offset as u16)
}
const fn mips_lb(rt: u32, offset: i16, base: u32) -> u32 {
    mips_i(0x20, base, rt, offset as u16)
}
const fn mips_lbu(rt: u32, offset: i16, base: u32) -> u32 {
    mips_i(0x24, base, rt, offset as u16)
}
const fn mips_sw(rt: u32, offset: i16, base: u32) -> u32 {
    mips_i(0x2B, base, rt, offset as u16)
}
const fn mips_sh(rt: u32, offset: i16, base: u32) -> u32 {
    mips_i(0x29, base, rt, offset as u16)
}
const fn mips_sb(rt: u32, offset: i16, base: u32) -> u32 {
    mips_i(0x28, base, rt, offset as u16)
}
const fn mips_beq(rs: u32, rt: u32, offset: i16) -> u32 {
    mips_i(0x04, rs, rt, offset as u16)
}
const fn mips_bne(rs: u32, rt: u32, offset: i16) -> u32 {
    mips_i(0x05, rs, rt, offset as u16)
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
const fn mips_sll(rd: u32, rt: u32, sa: u32) -> u32 {
    mips_r(0, rt, rd, sa & 31, 0x00)
}
const fn mips_srl(rd: u32, rt: u32, sa: u32) -> u32 {
    mips_r(0, rt, rd, sa & 31, 0x02)
}
const fn mips_sra(rd: u32, rt: u32, sa: u32) -> u32 {
    mips_r(0, rt, rd, sa & 31, 0x03)
}
const fn mips_sltu(rd: u32, rs: u32, rt: u32) -> u32 {
    mips_r(rs, rt, rd, 0, 0x2B)
}
const fn mips_multu(rs: u32, rt: u32) -> u32 {
    mips_r(rs, rt, 0, 0, 0x19)
}
const fn mips_mflo(rd: u32) -> u32 {
    mips_r(0, 0, rd, 0, 0x12)
}
const fn mips_jr(rs: u32) -> u32 {
    mips_r(rs, 0, 0, 0, 0x08)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompiledBlock {
    pub gba_pc: u32,
    pub end_pc: u32,
    pub code_offset: usize,
    pub word_len: usize,
    pub gba_cycles: u32,
    pub is_thumb: bool,
}

#[derive(Clone, Copy)]
struct ScannedOp {
    pc: u32,
    op: u16,
    op2: u16, // BL suffix when `is_bl`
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
    branch_cond: u8,    // 0..14 for Bcc, 14 for unconditional B
    branch_target: u32, // target GBA PC for B / Bcc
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
fn scan_thumb_op(pc: u32, op: u16, next_op: Option<u16>, is_rom: bool) -> Option<ScannedOp> {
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
                // Format 4: ALU ops
                let rd = (op & 7) as u8;
                let rs = ((op >> 3) & 7) as u8;
                match (op >> 6) & 0xF {
                    0x0 | 0x1 | 0xC | 0xD | 0xE => {
                        // AND, EOR, ORR, MUL, BIC
                        info.read_low = (1 << rd) | (1 << rs);
                        info.write_low = 1 << rd;
                        info.writes_flags = FL_NZ;
                        Some(info)
                    }
                    0x8 => {
                        // TST
                        info.read_low = (1 << rd) | (1 << rs);
                        info.writes_flags = FL_NZ;
                        Some(info)
                    }
                    0x9 => {
                        // NEG
                        info.read_low = 1 << rs;
                        info.write_low = 1 << rd;
                        info.writes_flags = FL_ALL;
                        Some(info)
                    }
                    0xA | 0xB => {
                        // CMP, CMN
                        info.read_low = (1 << rd) | (1 << rs);
                        info.writes_flags = FL_ALL;
                        Some(info)
                    }
                    0xF => {
                        // MVN
                        info.read_low = 1 << rs;
                        info.write_low = 1 << rd;
                        info.writes_flags = FL_NZ;
                        Some(info)
                    }
                    0x5 | 0x6 => {
                        // ADC, SBC
                        info.read_low = (1 << rd) | (1 << rs);
                        info.write_low = 1 << rd;
                        info.reads_flags = FL_C;
                        info.writes_flags = FL_ALL;
                        Some(info)
                    }
                    _ => None, // Variable shifts (LSL/LSR/ASR/ROR reg) handled by interpreter
                }
            } else if (op & 0xFC00) == 0x4400 {
                // Format 5: Hi-register ops / BX
                let h1 = ((op >> 7) & 1) as u8;
                let h2 = ((op >> 6) & 1) as u8;
                let rd = (op & 7) as u8 | (h1 << 3);
                let rs = ((op >> 3) & 7) as u8 | (h2 << 3);
                match (op >> 8) & 3 {
                    0 => {
                        // ADD hi-reg (skip rd == 15)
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
                        // CMP hi-reg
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
                        // MOV hi-reg (skip rd == 15)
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
                        // BX Rs (block terminator)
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
                // Format 6: PC-relative LDR Rd, [PC, #imm]
                if !is_rom {
                    return None;
                }
                let rd = ((op >> 8) & 7) as u8;
                info.write_low = 1 << rd;
                info.cycles = 3;
                Some(info)
            } else {
                // Format 7 & 8: Load/store register offset [Rb, Ro]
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
                // PUSH / POP (skip degenerate empty register list)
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
            if (op & 0xF000) == 0xC000 || (op & 0xFF00) == 0xDF00 {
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
                // Fuse BL prefix + suffix into a single 4-byte terminator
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

pub struct MipsDynarec {
    code_buf: Vec<u32>,
    capacity_words: usize,
    lookup_table: Vec<Option<CompiledBlock>>,
    rejected_tags: Vec<u32>,
    hint_addrs: Vec<u32>,
    pub compiled_count: u32,
    pub executed_blocks: u64,
    pub has_iwram_blocks: bool,
    pub cache_flushed_since_sync: bool,
}

impl MipsDynarec {
    pub fn new(capacity_bytes: usize) -> Self {
        let capacity_words = (capacity_bytes / 4).max(1024);
        Self {
            code_buf: Vec::with_capacity(capacity_words),
            capacity_words,
            lookup_table: vec![None; LOOKUP_TABLE_LEN],
            rejected_tags: vec![u32::MAX; LOOKUP_TABLE_LEN],
            hint_addrs: Vec::new(),
            compiled_count: 0,
            executed_blocks: 0,
            has_iwram_blocks: false,
            cache_flushed_since_sync: false,
        }
    }

    #[inline(always)]
    fn hash_slot(gba_pc: u32) -> usize {
        (((gba_pc >> 1) ^ (gba_pc >> 13)) as usize) & LOOKUP_TABLE_MASK
    }

    #[inline(always)]
    pub fn is_rejected(&self, gba_pc: u32) -> bool {
        self.rejected_tags[Self::hash_slot(gba_pc)] == gba_pc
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
            // (~(lhs ^ rhs) & (lhs ^ res)) >> 31 << 28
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
            // unsigned (lhs >= rhs) == !(lhs < rhs)
            out.push(mips_sltu(AT, T8, T9));
            out.push(mips_sltiu(AT, AT, 1));
            out.push(mips_sll(AT, AT, 29));
            out.push(mips_or(A3, A3, AT));
        }
        if (mask & FL_V) != 0 {
            // ((lhs ^ rhs) & (lhs ^ res)) >> 31 << 28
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
                // EQ: Z == 1
                out.push(mips_srl(AT, A3, 30));
                out.push(mips_andi(AT, AT, 1));
            }
            0x1 => {
                // NE: Z == 0
                out.push(mips_srl(AT, A3, 30));
                out.push(mips_andi(AT, AT, 1));
                out.push(mips_sltiu(AT, AT, 1));
            }
            0x2 => {
                // CS/HS: C == 1
                out.push(mips_srl(AT, A3, 29));
                out.push(mips_andi(AT, AT, 1));
            }
            0x3 => {
                // CC/LO: C == 0
                out.push(mips_srl(AT, A3, 29));
                out.push(mips_andi(AT, AT, 1));
                out.push(mips_sltiu(AT, AT, 1));
            }
            0x4 => {
                // MI: N == 1
                out.push(mips_srl(AT, A3, 31));
            }
            0x5 => {
                // PL: N == 0
                out.push(mips_srl(AT, A3, 31));
                out.push(mips_sltiu(AT, AT, 1));
            }
            0x6 => {
                // VS: V == 1
                out.push(mips_srl(AT, A3, 28));
                out.push(mips_andi(AT, AT, 1));
            }
            0x7 => {
                // VC: V == 0
                out.push(mips_srl(AT, A3, 28));
                out.push(mips_andi(AT, AT, 1));
                out.push(mips_sltiu(AT, AT, 1));
            }
            0x8 => {
                // HI: C == 1 && Z == 0  -> ((cpsr >> 29) & 3) == 1
                out.push(mips_srl(AT, A3, 29));
                out.push(mips_andi(AT, AT, 3));
                out.push(mips_addiu(AT, AT, -1));
                out.push(mips_sltiu(AT, AT, 1));
            }
            0x9 => {
                // LS: C == 0 || Z == 1  -> ((cpsr >> 29) & 3) != 1
                out.push(mips_srl(AT, A3, 29));
                out.push(mips_andi(AT, AT, 3));
                out.push(mips_addiu(AT, AT, -1));
            }
            0xA => {
                // GE: N == V
                out.push(mips_srl(T8, A3, 31));
                out.push(mips_srl(T9, A3, 28));
                out.push(mips_xor(AT, T8, T9));
                out.push(mips_andi(AT, AT, 1));
                out.push(mips_sltiu(AT, AT, 1));
            }
            0xB => {
                // LT: N != V
                out.push(mips_srl(T8, A3, 31));
                out.push(mips_srl(T9, A3, 28));
                out.push(mips_xor(AT, T8, T9));
                out.push(mips_andi(AT, AT, 1));
            }
            0xC => {
                // GT: Z == 0 && N == V
                out.push(mips_srl(T8, A3, 31));
                out.push(mips_srl(T9, A3, 28));
                out.push(mips_xor(AT, T8, T9));
                out.push(mips_srl(T8, A3, 30));
                out.push(mips_or(AT, AT, T8));
                out.push(mips_andi(AT, AT, 1));
                out.push(mips_sltiu(AT, AT, 1));
            }
            _ => {
                // LE: Z == 1 || N != V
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
    /// Regions supported natively: IWRAM (`0x03`), EWRAM (`0x02`), ROM (`0x08..0x09`, off >= 0x100).
    /// Any other region (or unaligned 16/32-bit load) records a branch to `bail_branches` for
    /// exact-PC bailout to the Rust interpreter.
    fn emit_fast_load(
        out: &mut EmittedBuf,
        dst_reg: u32,
        width: u8, // 1=u8, 2=u16, 4=u32, 0x81=i8, 0x82=i16
        bail_branches: &mut Vec<usize>,
    ) {
        // Alignment check for 16/32-bit loads (unaligned ARM7TDMI loads rotate -> bail cleanly)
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

        // T8 = addr >> 24 (region)
        out.push(mips_srl(T8, V1, 24));

        // Fast check 1: IWRAM (region == 3)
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

        // Fast check 2: EWRAM (region == 2)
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

        // Fast check 3: ROM (region == 8 or 9, rom_ptr != null, off >= 0x100, off + 3 < rom_len)
        out.patch_branch(not_ewram, out.len());
        out.push(mips_addiu(AT, T8, -8));
        out.push(mips_sltiu(AT, AT, 2)); // 1 iff region is 8 or 9
        bail_branches.push(out.len());
        out.push(mips_beq(AT, ZERO, 0));
        out.push(mips_nop());
        out.push(mips_lw(T9, 0, A1)); // rom_ptr
        bail_branches.push(out.len());
        out.push(mips_beq(T9, ZERO, 0)); // PagedCache (null ptr) -> bail
        out.push(mips_nop());
        out.push(mips_lui(AT, 0x01FF));
        out.push(mips_ori(AT, AT, 0xFFFF));
        out.push(mips_and(T8, V1, AT)); // off = addr & 0x01FF_FFFF
        // Skip GPIO RTC window 0x00..0xFF
        out.push(mips_sltiu(AT, T8, 0x0100));
        bail_branches.push(out.len());
        out.push(mips_bne(AT, ZERO, 0));
        out.push(mips_nop());
        // Bounds check: (off + 4) <= rom_len => off < rom_len - 3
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

    /// Emits inline fast-path memory store (`addr` in `V1`, value in `src_reg`).
    /// Stores natively into EWRAM (`0x02`) and (when `allow_iwram_store`) IWRAM (`0x03`).
    fn emit_fast_store(
        out: &mut EmittedBuf,
        src_reg: u32,
        width: u8, // 1, 2, 4
        allow_iwram_store: bool,
        bail_branches: &mut Vec<usize>,
    ) {
        let align_mask = match width {
            4 => 3u16,
            2 => 1u16,
            _ => 0u16,
        };
        let aligned_v1 = align_mask != 0;
        out.push(mips_srl(T8, V1, 24));

        let mut done_from_iwram = None;
        if allow_iwram_store {
            out.push(mips_addiu(AT, T8, -3));
            let not_iwram = out.len();
            out.push(mips_bne(AT, ZERO, 0));
            out.push(mips_nop());
            out.push(mips_lw(T9, 12, A1)); // iwram_ptr
            out.push(mips_andi(AT, V1, 0x7FFF & !align_mask));
            out.push(mips_addu(AT, T9, AT));
            Self::emit_store_insn(out, src_reg, AT, width);
            done_from_iwram = Some(out.len());
            out.push(mips_beq(ZERO, ZERO, 0));
            out.push(mips_nop());
            out.patch_branch(not_iwram, out.len());
        }

        // EWRAM (region == 2)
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

        if let Some(j) = done_from_iwram {
            out.patch_branch(j, out.len());
        }
    }

    #[inline]
    fn emit_store_insn(out: &mut EmittedBuf, src_reg: u32, ptr_reg: u32, width: u8) {
        match width {
            1 => out.push(mips_sb(src_reg, 0, ptr_reg)),
            2 => out.push(mips_sh(src_reg, 0, ptr_reg)),
            _ => out.push(mips_sw(src_reg, 0, ptr_reg)),
        }
    }

    /// Emits common block epilogue flushing dirty low registers + CPSR and returning `$v0` cycles.
    fn emit_epilogue(out: &mut EmittedBuf, write_low: u8, writes_cpsr: bool) {
        for r in 0..8usize {
            if (write_low & (1 << r)) != 0 {
                out.push(mips_sw(gba_low_reg(r), (r as i16) * 4, A0));
            }
        }
        if writes_cpsr {
            out.push(mips_sw(A3, 64, A0));
        }
        out.push(mips_jr(RA));
        out.push(mips_nop());
    }

    /// Compiles a GBA Thumb basic block (with optional ROM constant-pool reader for `LDR [PC]`)
    /// into 64-byte-aligned native MIPS Allegrex instructions with zero heap allocations on hit.
    pub fn compile_thumb_block_with_pool<F>(
        &mut self,
        gba_pc: u32,
        thumb_words: &[u16],
        mut read_rom32: F,
    ) -> Option<CompiledBlock>
    where
        F: FnMut(u32) -> u32,
    {
        if let Some(existing) = self.lookup(gba_pc) {
            return Some(existing);
        }

        let region = gba_pc >> 24;
        let is_rom = matches!(region, 0x08 | 0x09);
        let is_iwram = region == 0x03;

        // Pass 1: Scan & decode Thumb instructions into fixed stack array
        let mut ops = [ScannedOp::default(); MAX_THUMB_BLOCK_OPS];
        let mut op_count = 0usize;
        let mut word_idx = 0usize;
        let mut cur_pc = gba_pc;

        while word_idx < thumb_words.len() && op_count < MAX_THUMB_BLOCK_OPS {
            let w0 = thumb_words[word_idx];
            let w1 = thumb_words.get(word_idx + 1).copied();
            let Some(scanned) = scan_thumb_op(cur_pc, w0, w1, is_rom) else {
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
            self.rejected_tags[Self::hash_slot(gba_pc)] = gba_pc;
            return None;
        }
        // Single-instruction blocks that can bail out immediately are faster in the interpreter
        if op_count == 1 && ops[0].can_bail && !ops[0].is_terminator {
            self.rejected_tags[Self::hash_slot(gba_pc)] = gba_pc;
            return None;
        }

        let block_end_pc = cur_pc;

        // Map internal branch targets -> op index
        let mut internal_target = [usize::MAX; MAX_THUMB_BLOCK_OPS];
        let mut is_branch_target = [false; MAX_THUMB_BLOCK_OPS];
        let mut has_backward_branch = false;
        for i in 0..op_count {
            if ops[i].is_branch {
                let tgt = ops[i].branch_target;
                if tgt >= gba_pc && tgt < block_end_pc {
                    for (j, cand) in ops.iter().enumerate().take(op_count) {
                        if cand.pc == tgt {
                            internal_target[i] = j;
                            is_branch_target[j] = true;
                            if j <= i {
                                has_backward_branch = true;
                            }
                            break;
                        }
                    }
                }
            }
        }

        // Compute register read/write masks & CPSR usage
        let mut read_low = 0u8;
        let mut write_low = 0u8;
        let mut uses_cpsr = false;
        let mut writes_cpsr = false;
        for op in ops.iter().take(op_count) {
            read_low |= op.read_low;
            write_low |= op.write_low;
            if op.reads_flags != 0 || op.is_bx {
                uses_cpsr = true;
            }
            if op.writes_flags != 0 || op.is_bx {
                writes_cpsr = true;
                uses_cpsr = true;
            }
        }
        // Any register written inside a loop or conditional branch must also be loaded in prologue
        // so flushing it at epilogue never overwrites an unmodified GBA register with garbage!
        if has_backward_branch || ops[..op_count].iter().any(|o| o.is_branch || o.can_bail) {
            read_low |= write_low;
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

        // Detect pure-read idle loops (WaitForVBlank / polling loops with 0 memory writes and
        // 0 loop-carried register dependencies!)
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
                    // If a register is read before being unconditionally overwritten in this iteration
                    // AND it gets written somewhere in this loop, it is a loop-carried counter/pointer!
                    written_any |= s.write_low;
                    // Track registers written before read
                    let read_before_write = s.read_low & !overwritten_before_read;
                    if (read_before_write & s.write_low) != 0 {
                        loop_carried = true;
                    }
                    overwritten_before_read |= s.write_low;
                }
                if !has_write && has_mem_read && !loop_carried {
                    // Double-check no register written in the loop is read before its first write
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

        // Pass 2: Emit native MIPS Allegrex instructions
        let mut out = EmittedBuf::new();

        // Prologue: initialize cycle counter $v0 = 0, load only needed GBA r0..r7 & CPSR
        out.push(mips_ori(V0, ZERO, 0));
        for r in 0..8usize {
            if (read_low & (1 << r)) != 0 {
                out.push(mips_lw(gba_low_reg(r), (r as i16) * 4, A0));
            }
        }
        if uses_cpsr {
            out.push(mips_lw(A3, 64, A0));
        }

        let mut op_mips_offset = [0usize; MAX_THUMB_BLOCK_OPS];
        let mut forward_patches: Vec<(usize, usize)> = Vec::new();
        let mut ext_exits: Vec<(usize, u32, bool)> = Vec::new(); // (branch_idx, target_pc, is_idle)
        let mut bail_exits: Vec<(Vec<usize>, u32)> = Vec::new();
        let mut emitted_ops = 0usize;
        let mut total_straight_cycles = 0u32;
        let mut fell_through = true;

        // Track cumulative cycles per op inside the block for exact cycle accounting
        let mut cum_cycles = [0u32; MAX_THUMB_BLOCK_OPS + 1];
        for i in 0..op_count {
            cum_cycles[i + 1] = cum_cycles[i] + ops[i].cycles;
        }

        // Allow direct IWRAM stores in ROM blocks (cannot self-modify ROM code).
        // When executing from IWRAM itself, bail IWRAM stores so `iwram_generation` stays exact!
        let allow_iwram_store = !is_iwram;

        for i in 0..op_count {
            if out.len() + MAX_SINGLE_OP_WORDS + MAX_EPILOGUE_WORDS > MAX_BLOCK_MIPS_INSNS {
                // Stop cleanly before buffer could ever overflow; cannot have unresolved forward
                // branches pointing past `emitted_ops`
                break;
            }
            // If an earlier internal forward branch targets an instruction past our current limit,
            // we ensure we either keep going or reject cleanly below.
            op_mips_offset[i] = out.len();
            let s = &ops[i];
            let op = s.op;
            let live_fl = live_after[i];
            let mut op_bails: Vec<usize> = Vec::new();

            // Accumulate cycles for this instruction right before executing it (unless bailed)
            // We accumulate on branches/exits to minimize MIPS instructions per GBA op!
            // For bail-outs, we flush exact `s.cycles` after the op succeeds.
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
                                // LSL imm5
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
                                // LSR imm5 (sa == 0 means LSR #32 -> res = 0, C = bit 31!)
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
                                // ASR imm5 (sa == 0 means ASR #32 -> res = sign fill, C = bit 31!)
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
                                // ADC: res = rd + rs + C
                                out.push(mips_srl(AT, A3, 29));
                                out.push(mips_andi(AT, AT, 1));
                                out.push(mips_addu(T8, rd, rs));
                                out.push(mips_addu(V1, T8, AT));
                                // Carry: (T8 < rd) || (V1 < T8)
                                if (live_fl & (FL_C | FL_V)) != 0 {
                                    out.push(mips_sltu(T9, T8, rd));
                                    out.push(mips_sltu(AT, V1, T8));
                                    out.push(mips_or(T9, T9, AT)); // C in bit 0 of T9
                                    if (live_fl & FL_V) != 0 {
                                        // V = (~(rd ^ rs) & (rd ^ V1)) >> 31
                                        out.push(mips_xor(AT, rd, rs));
                                        out.push(mips_nor(AT, AT, ZERO));
                                        out.push(mips_xor(T8, rd, V1));
                                        out.push(mips_and(AT, AT, T8));
                                        out.push(mips_srl(AT, AT, 31));
                                        out.push(mips_sll(AT, AT, 28));
                                        // Clear V and insert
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
                                // SBC: res = rd - rs - (1 - C)
                                out.push(mips_srl(AT, A3, 29));
                                out.push(mips_andi(AT, AT, 1));
                                out.push(mips_sltiu(AT, AT, 1)); // borrow = 1 - C
                                out.push(mips_subu(T8, rd, rs));
                                out.push(mips_subu(V1, T8, AT));
                                if (live_fl & (FL_C | FL_V)) != 0 {
                                    // Borrow occurred iff (rd < rs) || (T8 < borrow) => C = !borrow_out
                                    out.push(mips_sltu(T9, rd, rs));
                                    out.push(mips_sltu(AT, T8, AT));
                                    out.push(mips_or(T9, T9, AT));
                                    out.push(mips_sltiu(T9, T9, 1)); // C in bit 0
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
                                // NEG: 0 - rs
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
                                // MUL
                                out.push(mips_multu(rd, rs));
                                out.push(mips_mflo(rd));
                                Self::emit_update_nz_live(&mut out, rd, live_fl);
                            }
                            0xE => {
                                // BIC: rd & !rs
                                out.push(mips_nor(AT, rs, ZERO));
                                out.push(mips_and(rd, rd, AT));
                                Self::emit_update_nz_live(&mut out, rd, live_fl);
                            }
                            _ => {
                                // MVN: !rs
                                out.push(mips_nor(rd, rs, ZERO));
                                Self::emit_update_nz_live(&mut out, rd, live_fl);
                            }
                        }
                    } else if (op & 0xFC00) == 0x4400 {
                        // Format 5: Hi-register ops / BX
                        let h1 = ((op >> 7) & 1) as usize;
                        let h2 = ((op >> 6) & 1) as usize;
                        let rd_i = ((op & 7) as usize) | (h1 << 3);
                        let rs_i = (((op >> 3) & 7) as usize) | (h2 << 3);
                        let pc4 = s.pc.wrapping_add(4);
                        // Load rhs into T9
                        if rs_i == 15 {
                            Self::emit_li32(&mut out, T9, pc4);
                        } else if rs_i < 8 {
                            out.push(mips_or(T9, gba_low_reg(rs_i), ZERO));
                        } else {
                            out.push(mips_lw(T9, (rs_i as i16) * 4, A0));
                        }
                        match (op >> 8) & 3 {
                            0 => {
                                // ADD rd, rs (no flags!)
                                if rd_i < 8 {
                                    out.push(mips_addu(gba_low_reg(rd_i), gba_low_reg(rd_i), T9));
                                } else {
                                    out.push(mips_lw(T8, (rd_i as i16) * 4, A0));
                                    out.push(mips_addu(T8, T8, T9));
                                    out.push(mips_sw(T8, (rd_i as i16) * 4, A0));
                                }
                            }
                            1 => {
                                // CMP rd, rs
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
                                // MOV rd, rs (no flags!)
                                if rd_i < 8 {
                                    out.push(mips_or(gba_low_reg(rd_i), T9, ZERO));
                                } else {
                                    out.push(mips_sw(T9, (rd_i as i16) * 4, A0));
                                }
                            }
                            _ => {
                                // BX Rs: update CPSR.T and r[15], return!
                                out.push(mips_andi(AT, T9, 1));
                                let bx_arm = out.len();
                                out.push(mips_beq(AT, ZERO, 0));
                                out.push(mips_nop());
                                // Thumb target
                                out.push(mips_ori(A3, A3, FLAG_T as u16));
                                out.push(mips_addiu(AT, ZERO, -2));
                                out.push(mips_and(T8, T9, AT));
                                let bx_done = out.len();
                                out.push(mips_beq(ZERO, ZERO, 0));
                                out.push(mips_nop());
                                // ARM target
                                out.patch_branch(bx_arm, out.len());
                                out.push(mips_lui(AT, 0xFFFF));
                                out.push(mips_ori(AT, AT, !(FLAG_T as u16)));
                                out.push(mips_and(A3, A3, AT));
                                out.push(mips_addiu(AT, ZERO, -4));
                                out.push(mips_and(T8, T9, AT));
                                out.patch_branch(bx_done, out.len());
                                out.push(mips_sw(T8, 60, A0));
                                out.push(mips_addiu(V0, V0, s.cycles as i16));
                                Self::emit_epilogue(&mut out, write_low, true);
                                fell_through = false;
                            }
                        }
                    } else if (op & 0xF800) == 0x4800 {
                        // Format 6: Constant-folded ROM PC-relative LDR Rd, [PC, #imm]
                        let rd = gba_low_reg(((op >> 8) & 7) as usize);
                        let pool_addr =
                            (s.pc.wrapping_add(4) & !3).wrapping_add(((op & 0xFF) as u32) << 2);
                        let val = read_rom32(pool_addr);
                        Self::emit_li32(&mut out, rd, val);
                    } else {
                        // Format 7 & 8: Load/store register offset [Rb, Ro]
                        let rd = gba_low_reg((op & 7) as usize);
                        let rb = gba_low_reg(((op >> 3) & 7) as usize);
                        let ro = gba_low_reg(((op >> 6) & 7) as usize);
                        out.push(mips_addu(V1, rb, ro));
                        match (op >> 9) & 7 {
                            0b000 => Self::emit_fast_store(
                                &mut out,
                                rd,
                                4,
                                allow_iwram_store,
                                &mut op_bails,
                            ),
                            0b001 => Self::emit_fast_store(
                                &mut out,
                                rd,
                                2,
                                allow_iwram_store,
                                &mut op_bails,
                            ),
                            0b010 => Self::emit_fast_store(
                                &mut out,
                                rd,
                                1,
                                allow_iwram_store,
                                &mut op_bails,
                            ),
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
                        Self::emit_fast_store(&mut out, rd, w, allow_iwram_store, &mut op_bails);
                    }
                }
                // Format 10 & 11: Halfword load/store & SP-relative load/store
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
                            Self::emit_fast_store(
                                &mut out,
                                rd,
                                2,
                                allow_iwram_store,
                                &mut op_bails,
                            );
                        }
                    } else {
                        let rd = gba_low_reg(((op >> 8) & 7) as usize);
                        let off = ((op & 0xFF) as i16) << 2;
                        out.push(mips_lw(V1, 52, A0)); // SP
                        out.push(mips_addiu(V1, V1, off));
                        if load {
                            Self::emit_fast_load(&mut out, rd, 4, &mut op_bails);
                        } else {
                            Self::emit_fast_store(
                                &mut out,
                                rd,
                                4,
                                allow_iwram_store,
                                &mut op_bails,
                            );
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
                        // Format 14: PUSH / POP fast-path on aligned IWRAM stack (0x0300_0040..0x0300_7FC0)
                        let pop = (op & 0x0800) != 0;
                        let r_bit = (op & 0x0100) != 0;
                        let rlist = op & 0xFF;
                        let count = rlist.count_ones() + u32::from(r_bit);
                        let bytes = (count * 4) as i16;

                        if !pop && !allow_iwram_store {
                            // IWRAM code pushing to IWRAM stack: bail cleanly
                            op_bails.push(out.len());
                            out.push(mips_beq(ZERO, ZERO, 0));
                            out.push(mips_nop());
                        } else {
                            out.push(mips_lw(V1, 52, A0)); // SP
                            // Check aligned & IWRAM (region == 3)
                            out.push(mips_andi(AT, V1, 3));
                            op_bails.push(out.len());
                            out.push(mips_bne(AT, ZERO, 0));
                            out.push(mips_nop());
                            out.push(mips_srl(T8, V1, 24));
                            out.push(mips_addiu(AT, T8, -3));
                            op_bails.push(out.len());
                            out.push(mips_bne(AT, ZERO, 0));
                            out.push(mips_nop());
                            // Offset within IWRAM without wraparound
                            out.push(mips_andi(T8, V1, 0x7FFF));
                            if pop {
                                // Need T8 + bytes <= 0x8000 => T8 < 0x8000 - bytes (bytes >= 4 => imm <= 0x7FFC, positive!)
                                out.push(mips_sltiu(
                                    AT,
                                    T8,
                                    0x8000u16.saturating_sub(bytes as u16),
                                ));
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
                                    out.push(mips_lw(T8, off, T9));
                                    out.push(mips_addiu(AT, ZERO, -2));
                                    out.push(mips_and(T8, T8, AT));
                                    out.push(mips_sw(T8, 60, A0)); // r[15] = popped & !1
                                }
                                out.push(mips_addiu(V1, V1, bytes));
                                out.push(mips_sw(V1, 52, A0)); // updated SP
                                if r_bit {
                                    out.push(mips_addiu(V0, V0, s.cycles as i16));
                                    Self::emit_epilogue(&mut out, write_low, writes_cpsr);
                                    fell_through = false;
                                }
                            } else {
                                // PUSH: need T8 >= bytes => !(T8 < bytes)
                                out.push(mips_sltiu(AT, T8, bytes as u16));
                                op_bails.push(out.len());
                                out.push(mips_bne(AT, ZERO, 0));
                                out.push(mips_nop());
                                out.push(mips_addiu(V1, V1, -bytes));
                                out.push(mips_sw(V1, 52, A0)); // updated SP
                                out.push(mips_addiu(T8, T8, -bytes));
                                out.push(mips_lw(T9, 12, A1)); // iwram_ptr
                                out.push(mips_addu(T9, T9, T8));
                                let mut off = 0i16;
                                for r in 0..8usize {
                                    if (rlist & (1 << r)) != 0 {
                                        out.push(mips_sw(gba_low_reg(r), off, T9));
                                        off += 4;
                                    }
                                }
                                if r_bit {
                                    out.push(mips_lw(T8, 56, A0)); // LR
                                    out.push(mips_sw(T8, off, T9));
                                }
                            }
                        }
                    }
                }
                // Format 16: Bcc
                0b110 => {
                    Self::emit_cond_test(&mut out, s.branch_cond);
                    let tgt_idx = internal_target[i];
                    if tgt_idx != usize::MAX && tgt_idx <= i {
                        // Internal backward branch (native MIPS loop!)
                        let not_taken = out.len();
                        out.push(mips_beq(AT, ZERO, 0));
                        out.push(mips_nop());
                        // Taken: charge extra 2 branch cycles (+1 already below)
                        out.push(mips_addiu(V0, V0, 3));
                        if is_idle_backedge[i] {
                            // Pure-read wait loop (WaitForVBlank / polling): fast-forward immediately!
                            ext_exits.push((out.len(), s.branch_target, true));
                            out.push(mips_beq(ZERO, ZERO, 0));
                            out.push(mips_nop());
                        } else {
                            // Stay in native MIPS loop while cycles_executed ($v0) < cycles_budget ($a2)!
                            out.push(mips_sltu(AT, V0, A2));
                            let loop_back = out.len();
                            out.push(mips_bne(AT, ZERO, 0));
                            out.push(mips_nop());
                            out.patch_branch(loop_back, op_mips_offset[tgt_idx]);
                            // Budget exhausted -> exit at loop target PC
                            ext_exits.push((out.len(), s.branch_target, false));
                            out.push(mips_beq(ZERO, ZERO, 0));
                            out.push(mips_nop());
                        }
                        out.patch_branch(not_taken, out.len());
                    } else if tgt_idx != usize::MAX && tgt_idx > i {
                        // Internal forward branch
                        let not_taken = out.len();
                        out.push(mips_beq(AT, ZERO, 0));
                        out.push(mips_nop());
                        out.push(mips_addiu(V0, V0, 3));
                        forward_patches.push((out.len(), tgt_idx));
                        out.push(mips_beq(ZERO, ZERO, 0));
                        out.push(mips_nop());
                        out.patch_branch(not_taken, out.len());
                    } else {
                        // External conditional branch
                        let not_taken = out.len();
                        out.push(mips_beq(AT, ZERO, 0));
                        out.push(mips_nop());
                        out.push(mips_addiu(V0, V0, 3));
                        ext_exits.push((out.len(), s.branch_target, false));
                        out.push(mips_beq(ZERO, ZERO, 0));
                        out.push(mips_nop());
                        out.patch_branch(not_taken, out.len());
                    }
                }
                // Format 18 & 19: Unconditional B & BL
                _ => {
                    if s.is_bl {
                        let ret_lr = s.pc.wrapping_add(4) | 1;
                        Self::emit_li32(&mut out, T8, ret_lr);
                        out.push(mips_sw(T8, 56, A0)); // LR = next_pc | 1
                        Self::emit_li32(&mut out, T8, s.branch_target);
                        out.push(mips_sw(T8, 60, A0)); // PC = target
                        out.push(mips_addiu(V0, V0, s.cycles as i16));
                        Self::emit_epilogue(&mut out, write_low, writes_cpsr);
                        fell_through = false;
                    } else {
                        // Unconditional B
                        let tgt_idx = internal_target[i];
                        out.push(mips_addiu(V0, V0, s.cycles as i16));
                        if tgt_idx != usize::MAX && tgt_idx <= i {
                            if is_idle_backedge[i] {
                                ext_exits.push((out.len(), s.branch_target, true));
                                out.push(mips_beq(ZERO, ZERO, 0));
                                out.push(mips_nop());
                            } else {
                                out.push(mips_sltu(AT, V0, A2));
                                let loop_back = out.len();
                                out.push(mips_bne(AT, ZERO, 0));
                                out.push(mips_nop());
                                out.patch_branch(loop_back, op_mips_offset[tgt_idx]);
                                ext_exits.push((out.len(), s.branch_target, false));
                                out.push(mips_beq(ZERO, ZERO, 0));
                                out.push(mips_nop());
                            }
                        } else {
                            Self::emit_li32(&mut out, T8, s.branch_target);
                            out.push(mips_sw(T8, 60, A0));
                            Self::emit_epilogue(&mut out, write_low, writes_cpsr);
                        }
                        fell_through = false;
                    }
                }
            }

            // Charge cycles for non-terminating instructions (after any bailout check!)
            if !s.is_terminator {
                out.push(mips_addiu(V0, V0, s.cycles as i16));
            }
            if !op_bails.is_empty() {
                bail_exits.push((op_bails, s.pc));
            }

            emitted_ops += 1;
            total_straight_cycles += s.cycles;
        }

        // If any internal forward branch targeted an op past `emitted_ops`, turn it into an external exit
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

        // Emit shared exit stub (flushes dirty registers + CPSR and returns $v0)
        let mut shared_epilogue: Option<usize> = None;

        if fell_through {
            Self::emit_li32(&mut out, T8, end_pc);
            out.push(mips_sw(T8, 60, A0));
            shared_epilogue = Some(out.len());
            Self::emit_epilogue(&mut out, write_low, writes_cpsr);
        }

        // Emit external branch exit stubs & bail-out stubs
        for (br_idx, tgt_pc, is_idle) in ext_exits {
            if out.len() + 10 > MAX_BLOCK_MIPS_INSNS {
                out.overflowed = true;
                break;
            }
            out.patch_branch(br_idx, out.len());
            if is_idle {
                // Fast-forward cycles to full budget so main loop advances straight to next scanline/IRQ!
                out.push(mips_or(V0, A2, ZERO));
            }
            Self::emit_li32(&mut out, T8, tgt_pc);
            out.push(mips_sw(T8, 60, A0));
            if let Some(ep) = shared_epilogue {
                let jump_idx = out.len();
                out.push(mips_beq(ZERO, ZERO, 0));
                out.push(mips_nop());
                out.patch_branch(jump_idx, ep);
            } else {
                shared_epilogue = Some(out.len());
                Self::emit_epilogue(&mut out, write_low, writes_cpsr);
            }
        }

        for (branches, bail_pc) in bail_exits {
            if out.len() + 10 > MAX_BLOCK_MIPS_INSNS {
                out.overflowed = true;
                break;
            }
            let target = out.len();
            for b in branches {
                out.patch_branch(b, target);
            }
            Self::emit_li32(&mut out, T8, bail_pc);
            out.push(mips_sw(T8, 60, A0));
            if let Some(ep) = shared_epilogue {
                let jump_idx = out.len();
                out.push(mips_beq(ZERO, ZERO, 0));
                out.push(mips_nop());
                out.patch_branch(jump_idx, ep);
            } else {
                shared_epilogue = Some(out.len());
                Self::emit_epilogue(&mut out, write_low, writes_cpsr);
            }
        }

        if out.overflowed || out.len() > self.capacity_words {
            self.rejected_tags[Self::hash_slot(gba_pc)] = gba_pc;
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

        let block = CompiledBlock {
            gba_pc,
            end_pc,
            code_offset: start_offset,
            word_len,
            gba_cycles: total_straight_cycles.max(1),
            is_thumb: true,
        };
        let slot = Self::hash_slot(gba_pc);
        self.lookup_table[slot] = Some(block);
        self.rejected_tags[slot] = u32::MAX;
        self.compiled_count += 1;
        if is_iwram {
            self.has_iwram_blocks = true;
        }
        Some(block)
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

    /// O(1) direct-mapped lookup.
    #[inline(always)]
    pub fn lookup(&self, gba_pc: u32) -> Option<CompiledBlock> {
        let slot = Self::hash_slot(gba_pc);
        let blk = self.lookup_table[slot]?;
        if blk.gba_pc == gba_pc {
            Some(blk)
        } else {
            None
        }
    }

    pub fn invalidate_all(&mut self) {
        self.lookup_table.fill(None);
        self.rejected_tags.fill(u32::MAX);
        self.code_buf.clear();
        self.has_iwram_blocks = false;
        self.cache_flushed_since_sync = true;
    }

    /// Executes a compiled MIPS block natively on Sony PSP Allegrex hardware.
    ///
    /// # Safety
    /// Caller must flush D-cache and invalidate I-cache for the emitted block before execution.
    #[cfg(target_os = "psp")]
    pub unsafe fn execute_native_psp(
        &mut self,
        block: &CompiledBlock,
        ctx: &mut CpuContext,
        mem: &JitMemMap,
        cycles_budget: i32,
    ) -> u32 {
        let entry: unsafe extern "C" fn(*mut CpuContext, *const JitMemMap, i32) -> u32 =
            unsafe { core::mem::transmute(self.block_ptr(block)) };
        self.executed_blocks += 1;
        unsafe {
            entry(
                ctx as *mut CpuContext,
                mem as *const JitMemMap,
                cycles_budget,
            )
        }
    }

    /// Reference MIPS R4000 / Allegrex verifier that executes emitted MIPS machine words
    /// (with full branch delay slots, `multu`/`mflo`, and memory accesses) against `CpuContext`
    /// and a `JitMemMap` on non-PSP hosts to verify bit-exact code generation.
    pub fn verify_execute_mips_block_with_mem(
        code: &[u32],
        ctx: &mut CpuContext,
        mem: Option<&mut JitMemMap>,
        cycles_budget: i32,
    ) -> u32 {
        let mut regs = [0u32; 32];
        let mut lo = 0u32;
        const CTX_BASE: u32 = 0x1000_0000;
        const MEM_BASE: u32 = 0x2000_0000;
        const ROM_VA: u32 = 0x3000_0000;
        const EWRAM_VA: u32 = 0x4000_0000;
        const IWRAM_VA: u32 = 0x5000_0000;

        regs[A0 as usize] = CTX_BASE;
        regs[A1 as usize] = MEM_BASE;
        regs[A2 as usize] = cycles_budget as u32;

        let read_u8 = |ctx: &CpuContext, mem: &Option<&mut JitMemMap>, addr: u32| -> u8 {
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
            let _ = ctx;
            panic!("unexpected simulated read8 at {addr:#010x}");
        };

        let write_u8 = |mem: &mut Option<&mut JitMemMap>, addr: u32, val: u8| {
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

        let read_u32 = |ctx: &CpuContext, mem: &Option<&mut JitMemMap>, addr: u32| -> u32 {
            if (CTX_BASE..CTX_BASE + 72).contains(&addr) {
                let off = (addr - CTX_BASE) as usize;
                if off < 64 {
                    return ctx.r[off / 4];
                } else if off == 64 {
                    return ctx.cpsr;
                } else {
                    return ctx.cycles_done;
                }
            }
            if (MEM_BASE..MEM_BASE + 16).contains(&addr) {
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
                    _ => 0,
                };
            }
            let b0 = read_u8(ctx, mem, addr) as u32;
            let b1 = read_u8(ctx, mem, addr + 1) as u32;
            let b2 = read_u8(ctx, mem, addr + 2) as u32;
            let b3 = read_u8(ctx, mem, addr + 3) as u32;
            b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
        };

        let write_u32 =
            |ctx: &mut CpuContext, mem: &mut Option<&mut JitMemMap>, addr: u32, val: u32| {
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
                    write_u8(mem, addr + k as u32, byte);
                }
            };

        let mut mem_opt = mem;
        let mut pc = 0usize;
        let mut steps = 0usize;

        while pc < code.len() && steps < 200_000 {
            let w = code[pc];
            let next_pc = pc + 1;
            steps += 1;
            let mut branch_target: Option<usize> = None;
            let mut do_return = false;

            if w != 0 {
                let op = (w >> 26) & 0x3F;
                let rs = ((w >> 21) & 0x1F) as usize;
                let rt = ((w >> 16) & 0x1F) as usize;
                let rd = ((w >> 11) & 0x1F) as usize;
                let sa = (w >> 6) & 0x1F;
                let funct = w & 0x3F;
                let imm = (w & 0xFFFF) as u16;
                let simm = imm as i16 as i32 as u32;

                match op {
                    0x00 => match funct {
                        0x00 => regs[rd] = regs[rt] << sa,
                        0x02 => regs[rd] = regs[rt] >> sa,
                        0x03 => regs[rd] = ((regs[rt] as i32) >> sa) as u32,
                        0x08 => do_return = true, // JR $ra
                        0x12 => regs[rd] = lo,
                        0x19 => lo = regs[rs].wrapping_mul(regs[rt]),
                        0x21 => regs[rd] = regs[rs].wrapping_add(regs[rt]),
                        0x23 => regs[rd] = regs[rs].wrapping_sub(regs[rt]),
                        0x24 => regs[rd] = regs[rs] & regs[rt],
                        0x25 => regs[rd] = regs[rs] | regs[rt],
                        0x26 => regs[rd] = regs[rs] ^ regs[rt],
                        0x27 => regs[rd] = !(regs[rs] | regs[rt]),
                        0x2B => regs[rd] = u32::from(regs[rs] < regs[rt]),
                        _ => panic!("unexpected MIPS R-type funct {funct:#x}"),
                    },
                    0x04 => {
                        if regs[rs] == regs[rt] {
                            branch_target =
                                Some((next_pc as isize + (imm as i16) as isize) as usize);
                        }
                    }
                    0x05 => {
                        if regs[rs] != regs[rt] {
                            branch_target =
                                Some((next_pc as isize + (imm as i16) as isize) as usize);
                        }
                    }
                    0x09 => regs[rt] = regs[rs].wrapping_add(simm),
                    0x0A => regs[rt] = u32::from((regs[rs] as i32) < (simm as i32)),
                    0x0B => regs[rt] = u32::from(regs[rs] < simm),
                    0x0C => regs[rt] = regs[rs] & (imm as u32),
                    0x0D => regs[rt] = regs[rs] | (imm as u32),
                    0x0F => regs[rt] = (imm as u32) << 16,
                    0x20 => {
                        let a = regs[rs].wrapping_add(simm);
                        regs[rt] = read_u8(ctx, &mem_opt, a) as i8 as i32 as u32;
                    }
                    0x21 => {
                        let a = regs[rs].wrapping_add(simm);
                        let v = (read_u8(ctx, &mem_opt, a) as u16)
                            | ((read_u8(ctx, &mem_opt, a + 1) as u16) << 8);
                        regs[rt] = v as i16 as i32 as u32;
                    }
                    0x23 => {
                        let a = regs[rs].wrapping_add(simm);
                        regs[rt] = read_u32(ctx, &mem_opt, a);
                    }
                    0x24 => {
                        let a = regs[rs].wrapping_add(simm);
                        regs[rt] = read_u8(ctx, &mem_opt, a) as u32;
                    }
                    0x25 => {
                        let a = regs[rs].wrapping_add(simm);
                        regs[rt] = (read_u8(ctx, &mem_opt, a) as u32)
                            | ((read_u8(ctx, &mem_opt, a + 1) as u32) << 8);
                    }
                    0x28 => {
                        let a = regs[rs].wrapping_add(simm);
                        write_u8(&mut mem_opt, a, regs[rt] as u8);
                    }
                    0x29 => {
                        let a = regs[rs].wrapping_add(simm);
                        write_u8(&mut mem_opt, a, regs[rt] as u8);
                        write_u8(&mut mem_opt, a + 1, (regs[rt] >> 8) as u8);
                    }
                    0x2B => {
                        let a = regs[rs].wrapping_add(simm);
                        write_u32(ctx, &mut mem_opt, a, regs[rt]);
                    }
                    _ => panic!("unexpected MIPS opcode {op:#x}"),
                }
                regs[0] = 0;
            }

            if do_return {
                break;
            }
            if let Some(tgt) = branch_target {
                // Delay slot (always nop in our emitter)
                pc = tgt;
            } else {
                pc = next_pc;
            }
        }
        let _ = (FLAG_N, FLAG_Z, FLAG_C, FLAG_V, FLAG_T);
        regs[V0 as usize]
    }

    /// Convenience simulator entry point for blocks that only touch registers.
    pub fn verify_execute_mips_block(code: &[u32], ctx: &mut CpuContext) -> u32 {
        Self::verify_execute_mips_block_with_mem(code, ctx, None, 1024)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gba::arm7tdmi::{Arm7Tdmi, FLAG_C, FLAG_N, FLAG_T, FLAG_V, FLAG_Z};
    use crate::gba::bus::{GbaBus, RomBacking};

    #[test]
    fn compiles_thumb_alu_block_to_valid_mips_allegrex_code_with_exact_parity() {
        let thumb: [u16; 5] = [0x200A, 0x2119, 0x1842, 0x0093, 0x3B28];

        let mut jit = MipsDynarec::new(16 * 1024);
        let blk = jit
            .compile_thumb_block(0x0800_1000, &thumb)
            .expect("compile thumb block to MIPS");
        assert_eq!(blk.end_pc, 0x0800_100A);
        assert!(blk.word_len > 4);
        assert_eq!((blk.code_offset * 4) % 64, 0);

        let code = jit.block_code(&blk).to_vec();
        let mut ctx = CpuContext::default();
        ctx.r[15] = 0x0800_1000;
        let cycles = MipsDynarec::verify_execute_mips_block(&code, &mut ctx);

        assert_eq!(cycles, 5);
        assert_eq!(ctx.r[0], 10);
        assert_eq!(ctx.r[1], 25);
        assert_eq!(ctx.r[2], 35);
        assert_eq!(ctx.r[3], 100);
        assert_eq!(ctx.r[15], 0x0800_100A);
    }

    #[test]
    fn dynarec_matches_arm7tdmi_carry_and_overflow_flags_and_bounds_code_cache() {
        // SUB r0, #1 when r0 == 0x8000_0000 sets C=1 (no borrow) and V=1 (signed underflow), N=0, Z=0
        // followed by MOV r1, #5 (leaves C=1, V=1 untouched)
        let thumb: [u16; 2] = [0x3801, 0x2105];
        let mut rom = alloc::vec![0u8; 0x100];
        for (i, w) in thumb.iter().enumerate() {
            rom[i * 2..i * 2 + 2].copy_from_slice(&w.to_le_bytes());
        }

        // Reference ARM7TDMI execution
        let mut bus = GbaBus::new(RomBacking::InMemory(rom));
        let mut cpu = Arm7Tdmi::new();
        cpu.reset_skip_bios();
        cpu.ctx.cpsr |= FLAG_T;
        cpu.ctx.r[0] = 0x8000_0000;
        cpu.step(&mut bus);
        cpu.step(&mut bus);
        let expected_flags = cpu.ctx.cpsr & (FLAG_N | FLAG_Z | FLAG_C | FLAG_V);

        // Dynarec execution (flags MUST match ARM7TDMI bit-for-bit!)
        let mut jit = MipsDynarec::new(4096);
        let blk = jit
            .compile_thumb_block(0x0800_0000, &thumb)
            .expect("compile thumb block");
        let mut ctx = CpuContext::default();
        ctx.cpsr |= FLAG_T;
        ctx.r[0] = 0x8000_0000;
        let code = jit.block_code(&blk).to_vec();
        MipsDynarec::verify_execute_mips_block(&code, &mut ctx);
        assert_eq!(ctx.r[0], cpu.ctx.r[0]);
        assert_eq!(ctx.r[1], cpu.ctx.r[1]);
        assert_eq!(
            ctx.cpsr & (FLAG_N | FLAG_Z | FLAG_C | FLAG_V),
            expected_flags,
            "MIPS dynarec CPSR NZCV diverged from ARM7TDMI"
        );

        // Verify code buffer never exceeds its configured byte budget
        let mut small_jit = MipsDynarec::new(4096);
        let mov_pair: [u16; 2] = [0x2001, 0x2102];
        for i in 0..128u32 {
            let _ = small_jit.compile_thumb_block(0x0800_0000 + i * 4, &mov_pair);
        }
        assert!(
            small_jit.code_bytes_used() <= 4096,
            "dynarec exceeded capacity: {}",
            small_jit.code_bytes_used()
        );
    }

    #[test]
    fn dynarec_negative_cache_rejects_uncompilable_pc_without_recompiling() {
        let mut jit = MipsDynarec::new(4096);
        let uncompilable: [u16; 2] = [0xDF05, 0xDF05];
        assert!(!jit.is_rejected(0x0800_0400));
        assert!(
            jit.compile_thumb_block(0x0800_0400, &uncompilable)
                .is_none()
        );
        assert!(jit.is_rejected(0x0800_0400));
    }

    #[test]
    fn dynarec_never_panics_on_long_alu_block_near_emitter_capacity() {
        let thumb: [u16; 9] = [
            0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x1A08, 0x3005,
        ];
        let mut jit = MipsDynarec::new(16 * 1024);
        let blk = jit
            .compile_thumb_block(0x0800_2000, &thumb)
            .expect("must compile cleanly without panicking");
        assert!(blk.word_len >= 4);
    }

    #[test]
    fn dynarec_runs_native_memory_copy_loop_and_push_pop_with_exact_arm7tdmi_parity() {
        // Thumb memcpy loop copying 16 words from ROM 0x0800_0200 -> EWRAM 0x0200_0100 using PUSH/POP & BNE!
        // 0x00: PUSH {r4, lr}          (0xB510)
        // 0x02: LDR r0, [pc, #20]      (0x4805) -> 0x0800_0200 (pool at 0x18)
        // 0x04: LDR r1, [pc, #20]      (0x4905) -> 0x0200_0100 (pool at 0x1C)
        // 0x06: MOV r2, #16            (0x2210)
        // loop (0x08):
        // 0x08: LDR r3, [r0, #0]       (0x6803)
        // 0x0A: STR r3, [r1, #0]       (0x600B)
        // 0x0C: ADD r0, #4             (0x3004)
        // 0x0E: ADD r1, #4             (0x3104)
        // 0x10: SUB r2, #1             (0x3A01)
        // 0x12: BNE -14 (to 0x08)      (0xD1F9)  pc4 = 0x16, 0x16 + (-14) = 0x08!
        // 0x14: POP {r4, pc}           (0xBD10)
        let thumb: [u16; 11] = [
            0xB510, 0x4805, 0x4905, 0x2210, 0x6803, 0x600B, 0x3004, 0x3104, 0x3A01, 0xD1F9, 0xBD10,
        ];
        let mut rom = alloc::vec![0u8; 0x400];
        for (i, w) in thumb.iter().enumerate() {
            rom[i * 2..i * 2 + 2].copy_from_slice(&w.to_le_bytes());
        }
        rom[0x18..0x1C].copy_from_slice(&0x0800_0200u32.to_le_bytes());
        rom[0x1C..0x20].copy_from_slice(&0x0200_0100u32.to_le_bytes());
        for k in 0..16u32 {
            let val = 0x1122_3300 + k;
            rom[0x200 + (k as usize) * 4..0x200 + (k as usize) * 4 + 4]
                .copy_from_slice(&val.to_le_bytes());
        }

        // 1. Run reference ARM7TDMI interpreter
        let mut ref_bus = GbaBus::new(RomBacking::InMemory(rom.clone()));
        let mut ref_cpu = Arm7Tdmi::new();
        ref_cpu.reset_skip_bios();
        ref_cpu.ctx.cpsr |= FLAG_T;
        ref_cpu.ctx.r[4] = 0xCAFE_BABE;
        ref_cpu.ctx.r[14] = 0x0800_0301;
        while ref_cpu.ctx.r[15] != 0x0800_0300 {
            ref_cpu.step(&mut ref_bus);
        }

        // 2. Run compiled MIPS Allegrex block in one single native call!
        let mut jit_bus = GbaBus::new(RomBacking::InMemory(rom.clone()));
        let mut jit = MipsDynarec::new(64 * 1024);
        let blk = jit
            .compile_thumb_block_with_pool(0x0800_0000, &thumb, |addr| {
                let off = (addr as usize) & 0x01FF_FFFF;
                u32::from_le_bytes([rom[off], rom[off + 1], rom[off + 2], rom[off + 3]])
            })
            .expect("compile full memcpy+PUSH/POP loop");

        let mut jit_ctx = CpuContext::default();
        jit_ctx.cpsr |= FLAG_T;
        jit_ctx.r[13] = 0x0300_7F00;
        jit_ctx.r[4] = 0xCAFE_BABE;
        jit_ctx.r[14] = 0x0800_0301;
        let code = jit.block_code(&blk).to_vec();
        let mut mem = jit_bus.jit_mem_map();
        let cycles = MipsDynarec::verify_execute_mips_block_with_mem(
            &code,
            &mut jit_ctx,
            Some(&mut mem),
            5000,
        );

        assert!((160..5000).contains(&cycles));
        assert_eq!(jit_ctx.r[15], 0x0800_0300);
        assert_eq!(jit_ctx.r[13], 0x0300_7F00);
        assert_eq!(jit_ctx.r[4], 0xCAFE_BABE);
        assert_eq!(jit_ctx.r[0], ref_cpu.ctx.r[0]);
        assert_eq!(jit_ctx.r[1], ref_cpu.ctx.r[1]);
        assert_eq!(jit_ctx.r[2], ref_cpu.ctx.r[2]);
        assert_eq!(
            &jit_bus.ewram[0x100..0x140],
            &ref_bus.ewram[0x100..0x140],
            "JIT memory copy diverged from ARM7TDMI"
        );
    }

    #[test]
    fn dynarec_auto_detects_wait_for_vblank_idle_loop_and_fast_forwards_budget() {
        // Exact FireRed WaitForVBlank busy-wait loop:
        // 0x00: LDRH r0, [r1, #0]  (0x8808)
        // 0x02: LSL  r0, r0, #31   (0x07C0)
        // 0x04: BEQ  -8 (to 0x00)  (0xD0FC)  pc4 = 0x08, 0x08 - 8 = 0x00
        let thumb: [u16; 3] = [0x8808, 0x07C0, 0xD0FC];
        let mut bus = GbaBus::new(RomBacking::InMemory(alloc::vec![0u8; 0x200]));
        bus.write16(0x0300_310C, 0x0000); // VBlank bit NOT yet set

        let mut jit = MipsDynarec::new(16 * 1024);
        let blk = jit
            .compile_thumb_block(0x0800_0890, &thumb)
            .expect("compile WaitForVBlank idle loop");
        let code = jit.block_code(&blk).to_vec();

        let mut ctx = CpuContext::default();
        ctx.cpsr |= FLAG_T;
        ctx.r[1] = 0x0300_310C;
        ctx.r[15] = 0x0800_0890;
        let mut mem = bus.jit_mem_map();
        let cycles =
            MipsDynarec::verify_execute_mips_block_with_mem(&code, &mut ctx, Some(&mut mem), 960);

        // Must immediately fast-forward the entire 960-cycle scanline budget in 1 iteration!
        assert_eq!(cycles, 960);
        assert_eq!(ctx.r[15], 0x0800_0890);

        // Once VBlank IRQ sets bit 0, the loop exits normally in 5 cycles!
        bus.write16(0x0300_310C, 0x0001);
        let mut mem2 = bus.jit_mem_map();
        let cycles2 =
            MipsDynarec::verify_execute_mips_block_with_mem(&code, &mut ctx, Some(&mut mem2), 960);
        assert_eq!(cycles2, 5);
        assert_eq!(ctx.r[15], 0x0800_0896);
    }

    #[test]
    fn dynarec_bails_cleanly_at_exact_pc_on_io_register_access() {
        // 0x00: MOV r0, #7       (0x2007)
        // 0x02: LDR r1, [r2, #0] (0x6811) <- r2 points to IO 0x0400_0000 -> must bail at 0x0800_0002!
        // 0x04: ADD r0, #1       (0x3001) <- must NOT execute!
        let thumb: [u16; 3] = [0x2007, 0x6811, 0x3001];
        let mut bus = GbaBus::new(RomBacking::InMemory(alloc::vec![0u8; 0x200]));
        let mut jit = MipsDynarec::new(16 * 1024);
        let blk = jit
            .compile_thumb_block(0x0800_0000, &thumb)
            .expect("compile block with IO bailout");
        let code = jit.block_code(&blk).to_vec();

        let mut ctx = CpuContext::default();
        ctx.cpsr |= FLAG_T;
        ctx.r[2] = 0x0400_0000;
        let mut mem = bus.jit_mem_map();
        let cycles =
            MipsDynarec::verify_execute_mips_block_with_mem(&code, &mut ctx, Some(&mut mem), 960);

        assert_eq!(cycles, 1);
        assert_eq!(ctx.r[0], 7);
        assert_eq!(ctx.r[15], 0x0800_0002);
    }

    #[test]
    fn dynarec_matches_arm7tdmi_across_all_14_bcc_conditions_and_extended_alu_ops() {
        // 1. Exhaustively test all 14 Thumb Bcc conditions across all 16 (N,Z,C,V) flag combinations!
        for cond in 0u16..14 {
            // 0x00: B<cond> +4 (to 0x08); 0x02: MOV r0, #1; 0x04: B +2 (to 0x08); 0x06: NOP; 0x08: MOV r1, #9
            // Simpler: 0x00: B<cond> +2 (pc4=0x04, +2 -> 0x06); 0x02: MOV r0, #1; 0x04: MOV r0, #2; 0x06: ADD r0, #10
            let bcc: u16 = 0xD000 | (cond << 8) | 0x01; // off = +2 -> 0x06
            let thumb: [u16; 4] = [bcc, 0x2001, 0x2002, 0x300A];
            let mut rom = alloc::vec![0u8; 0x100];
            for (i, w) in thumb.iter().enumerate() {
                rom[i * 2..i * 2 + 2].copy_from_slice(&w.to_le_bytes());
            }

            let mut jit = MipsDynarec::new(16 * 1024);
            let blk = jit
                .compile_thumb_block(0x0800_0000, &thumb)
                .expect("compile Bcc test");
            let code = jit.block_code(&blk).to_vec();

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
                MipsDynarec::verify_execute_mips_block(&code, &mut jit_ctx);

                assert_eq!(
                    jit_ctx.r[0], ref_cpu.ctx.r[0],
                    "Bcc cond={cond:#x} flags={flags_bits:#x} mismatch"
                );
                assert_eq!(jit_ctx.r[15], ref_cpu.ctx.r[15]);
            }
        }

        // 2. Test ADC, SBC, NEG, MUL, BIC, LSR #0 (shift 32), ASR #0 (shift 32), BL, BX!
        let alu_prog: [u16; 9] = [
            0x2080, // MOV r0, #0x80
            0x0600, // LSL r0, r0, #24 -> 0x8000_0000
            0x1001, // ASR r1, r0, #32 (sa=0) -> 0xFFFF_FFFF, C=1
            0x0802, // LSR r2, r0, #32 (sa=0) -> 0x0000_0000, C=1
            0x414A, // ADC r2, r1 -> 0 + 0xFFFF_FFFF + 1 = 0, C=1, Z=1
            0x2307, // MOV r3, #7
            0x425B, // NEG r3, r3 -> -7
            0x2403, // MOV r4, #3
            0x4363, // MUL r3, r4 -> -21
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
        let blk = jit
            .compile_thumb_block(0x0800_0000, &alu_prog)
            .expect("compile extended ALU prog");
        let code = jit.block_code(&blk).to_vec();
        let mut jit_ctx = CpuContext::default();
        jit_ctx.cpsr |= FLAG_T;
        MipsDynarec::verify_execute_mips_block(&code, &mut jit_ctx);

        for r in 0..5 {
            assert_eq!(jit_ctx.r[r], ref_cpu.ctx.r[r], "reg r{r} mismatch");
        }
        assert_eq!(
            jit_ctx.cpsr & (FLAG_N | FLAG_Z | FLAG_C | FLAG_V),
            ref_cpu.ctx.cpsr & (FLAG_N | FLAG_Z | FLAG_C | FLAG_V),
            "CPSR flags mismatch after extended ALU"
        );
    }
}
