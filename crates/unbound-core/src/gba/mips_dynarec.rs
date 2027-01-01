//! Native MIPS Allegrex (R4000) JIT dynamic recompiler for hot GBA Thumb basic blocks.
//! Emits 64-byte PSP I-Cache-line-aligned MIPS machine words bounded for the PSP's 16KB I-Cache.

use crate::gba::arm7tdmi::{CpuContext, FLAG_N, FLAG_Z};
use crate::pak::BlockHint;
use alloc::vec;
use alloc::vec::Vec;

pub const MAX_BLOCK_MIPS_INSNS: usize = 128;
const LOOKUP_TABLE_LEN: usize = 1024;
const LOOKUP_TABLE_MASK: usize = LOOKUP_TABLE_LEN - 1;

struct EmittedBuf {
    words: [u32; MAX_BLOCK_MIPS_INSNS],
    len: usize,
}

impl EmittedBuf {
    #[inline(always)]
    fn new() -> Self {
        Self {
            words: [0; MAX_BLOCK_MIPS_INSNS],
            len: 0,
        }
    }

    #[inline(always)]
    fn push(&mut self, w: u32) {
        self.words[self.len] = w;
        self.len += 1;
    }

    #[inline(always)]
    fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    fn as_slice(&self) -> &[u32] {
        &self.words[..self.len]
    }
}

// MIPS O32 register indices
const ZERO: u32 = 0;
const V0: u32 = 2; // return value (cycles executed)
const A0: u32 = 4; // *mut CpuContext
const T0: u32 = 8;
const T1: u32 = 9;
const T2: u32 = 10;
const T3: u32 = 11;
const T4: u32 = 12;
const T5: u32 = 13;
const T6: u32 = 14;
const RA: u32 = 31;

// MIPS R4000 / Allegrex instruction encoders
#[inline]
const fn mips_r(rs: u32, rt: u32, rd: u32, shamt: u32, funct: u32) -> u32 {
    (rs << 21) | (rt << 16) | (rd << 11) | (shamt << 6) | funct
}
#[inline]
const fn mips_i(op: u32, rs: u32, rt: u32, imm: u16) -> u32 {
    (op << 26) | (rs << 21) | (rt << 16) | (imm as u32)
}

const fn mips_nop() -> u32 {
    0
}
const fn mips_lui(rt: u32, imm: u16) -> u32 {
    mips_i(0x0F, 0, rt, imm)
}
const fn mips_ori(rt: u32, rs: u32, imm: u16) -> u32 {
    mips_i(0x0D, rs, rt, imm)
}
const fn mips_lw(rt: u32, offset: i16, base: u32) -> u32 {
    mips_i(0x23, base, rt, offset as u16)
}
const fn mips_sw(rt: u32, offset: i16, base: u32) -> u32 {
    mips_i(0x2B, base, rt, offset as u16)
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
const fn mips_sltiu(rt: u32, rs: u32, imm: u16) -> u32 {
    mips_i(0x0B, rs, rt, imm)
}
const fn mips_sltu(rd: u32, rs: u32, rt: u32) -> u32 {
    mips_r(rs, rt, rd, 0, 0x2B)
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

pub struct MipsDynarec {
    code_buf: Vec<u32>,
    capacity_words: usize,
    lookup_table: Vec<Option<CompiledBlock>>,
    rejected_tags: Vec<u32>,
    hint_addrs: Vec<u32>,
    pub compiled_count: u32,
    pub executed_blocks: u64,
}

impl MipsDynarec {
    pub fn new(capacity_bytes: usize) -> Self {
        let capacity_words = (capacity_bytes / 4).max(256);
        Self {
            code_buf: Vec::with_capacity(capacity_words),
            capacity_words,
            lookup_table: vec![None; LOOKUP_TABLE_LEN],
            rejected_tags: vec![u32::MAX; LOOKUP_TABLE_LEN],
            hint_addrs: Vec::new(),
            compiled_count: 0,
            executed_blocks: 0,
        }
    }

    #[inline(always)]
    fn hash_slot(gba_pc: u32) -> usize {
        ((gba_pc >> 1) as usize) & LOOKUP_TABLE_MASK
    }

    #[inline(always)]
    pub fn is_rejected(&self, gba_pc: u32) -> bool {
        self.rejected_tags[Self::hash_slot(gba_pc)] == gba_pc
    }

    pub fn code_bytes_used(&self) -> usize {
        self.code_buf.len() * 4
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
        } else {
            out.push(mips_lui(reg, (val >> 16) as u16));
            if (val & 0xFFFF) != 0 {
                out.push(mips_ori(reg, reg, (val & 0xFFFF) as u16));
            }
        }
    }

    /// Emits MIPS sequence updating CPSR N & Z flags in `ctx.cpsr` (offset 64) from `res_reg`,
    /// preserving C and V flags untouched.
    fn emit_update_nz(out: &mut EmittedBuf, res_reg: u32) {
        out.push(mips_lw(T4, 64, A0));
        out.push(mips_lui(T5, 0x3FFF));
        out.push(mips_ori(T5, T5, 0xFFFF));
        out.push(mips_and(T4, T4, T5));
        out.push(mips_lui(T5, 0x8000));
        out.push(mips_and(T6, res_reg, T5));
        out.push(mips_or(T4, T4, T6));
        out.push(mips_sltiu(T6, res_reg, 1));
        out.push(mips_sll(T6, T6, 30));
        out.push(mips_or(T4, T4, T6));
        out.push(mips_sw(T4, 64, A0));
    }

    /// Updates CPSR N, Z, and C (from `carry_bit_reg` bit 0) while preserving V.
    fn emit_update_nzc(out: &mut EmittedBuf, res_reg: u32, carry_bit_reg: u32) {
        out.push(mips_lw(T4, 64, A0));
        out.push(mips_lui(T5, 0x1FFF));
        out.push(mips_ori(T5, T5, 0xFFFF));
        out.push(mips_and(T4, T4, T5));
        out.push(mips_lui(T5, 0x8000));
        out.push(mips_and(T6, res_reg, T5));
        out.push(mips_or(T4, T4, T6));
        out.push(mips_sltiu(T6, res_reg, 1));
        out.push(mips_sll(T6, T6, 30));
        out.push(mips_or(T4, T4, T6));
        out.push(mips_sll(T6, carry_bit_reg, 31));
        out.push(mips_srl(T6, T6, 2));
        out.push(mips_or(T4, T4, T6));
        out.push(mips_sw(T4, 64, A0));
    }

    /// Updates CPSR N, Z, C, and V for `res = lhs + rhs` (`lhs` in `T0`, `rhs` in `T1`, `res` in `T2`).
    fn emit_update_nzcv_add(out: &mut EmittedBuf) {
        out.push(mips_lw(T4, 64, A0));
        out.push(mips_lui(T5, 0x0FFF));
        out.push(mips_ori(T5, T5, 0xFFFF));
        out.push(mips_and(T4, T4, T5));
        // N
        out.push(mips_lui(T5, 0x8000));
        out.push(mips_and(T6, T2, T5));
        out.push(mips_or(T4, T4, T6));
        // Z
        out.push(mips_sltiu(T6, T2, 1));
        out.push(mips_sll(T6, T6, 30));
        out.push(mips_or(T4, T4, T6));
        // C: unsigned (res < lhs)
        out.push(mips_sltu(T6, T2, T0));
        out.push(mips_sll(T6, T6, 29));
        out.push(mips_or(T4, T4, T6));
        // V: (~(lhs ^ rhs) & (lhs ^ res)) >> 31 << 28
        out.push(mips_xor(T5, T0, T1));
        out.push(mips_nor(T5, T5, ZERO));
        out.push(mips_xor(T6, T0, T2));
        out.push(mips_and(T6, T5, T6));
        out.push(mips_srl(T6, T6, 31));
        out.push(mips_sll(T6, T6, 28));
        out.push(mips_or(T4, T4, T6));
        out.push(mips_sw(T4, 64, A0));
    }

    /// Updates CPSR N, Z, C, and V for `res = lhs - rhs` (`lhs` in `T0`, `rhs` in `T1`, `res` in `T2`).
    fn emit_update_nzcv_sub(out: &mut EmittedBuf) {
        out.push(mips_lw(T4, 64, A0));
        out.push(mips_lui(T5, 0x0FFF));
        out.push(mips_ori(T5, T5, 0xFFFF));
        out.push(mips_and(T4, T4, T5));
        // N
        out.push(mips_lui(T5, 0x8000));
        out.push(mips_and(T6, T2, T5));
        out.push(mips_or(T4, T4, T6));
        // Z
        out.push(mips_sltiu(T6, T2, 1));
        out.push(mips_sll(T6, T6, 30));
        out.push(mips_or(T4, T4, T6));
        // C: unsigned (lhs >= rhs) == !(lhs < rhs)
        out.push(mips_sltu(T6, T0, T1));
        out.push(mips_sltiu(T6, T6, 1));
        out.push(mips_sll(T6, T6, 29));
        out.push(mips_or(T4, T4, T6));
        // V: ((lhs ^ rhs) & (lhs ^ res)) >> 31 << 28
        out.push(mips_xor(T5, T0, T1));
        out.push(mips_xor(T6, T0, T2));
        out.push(mips_and(T6, T5, T6));
        out.push(mips_srl(T6, T6, 31));
        out.push(mips_sll(T6, T6, 28));
        out.push(mips_or(T4, T4, T6));
        out.push(mips_sw(T4, 64, A0));
    }

    /// Compiles a straight-line GBA Thumb ALU/shift/immediate basic block into 64-byte-aligned
    /// native MIPS R4000/Allegrex machine instructions with zero heap allocations.
    pub fn compile_thumb_block(
        &mut self,
        gba_pc: u32,
        thumb_words: &[u16],
    ) -> Option<CompiledBlock> {
        if let Some(existing) = self.lookup(gba_pc) {
            return Some(existing);
        }

        let mut emitted = EmittedBuf::new();
        let mut consumed = 0usize;

        for &op in thumb_words {
            if emitted.len() + 30 > MAX_BLOCK_MIPS_INSNS {
                break;
            }
            let handled = match op >> 11 {
                // Format 1: LSL / LSR / ASR imm5 (non-zero immediate or LSL #0)
                0b00000..=0b00010 => {
                    let stype = (op >> 11) & 3;
                    let sa = ((op >> 6) & 0x1F) as u32;
                    if stype != 0 && sa == 0 {
                        false
                    } else {
                        let rd = ((op & 7) as i16) * 4;
                        let rs = (((op >> 3) & 7) as i16) * 4;
                        emitted.push(mips_lw(T0, rs, A0));
                        match stype {
                            0 => {
                                emitted.push(mips_sll(T2, T0, sa));
                                emitted.push(mips_sw(T2, rd, A0));
                                if sa == 0 {
                                    Self::emit_update_nz(&mut emitted, T2);
                                } else {
                                    emitted.push(mips_srl(T3, T0, 32 - sa));
                                    Self::emit_update_nzc(&mut emitted, T2, T3);
                                }
                            }
                            1 => {
                                emitted.push(mips_srl(T2, T0, sa));
                                emitted.push(mips_sw(T2, rd, A0));
                                emitted.push(mips_srl(T3, T0, sa - 1));
                                Self::emit_update_nzc(&mut emitted, T2, T3);
                            }
                            _ => {
                                emitted.push(mips_sra(T2, T0, sa));
                                emitted.push(mips_sw(T2, rd, A0));
                                emitted.push(mips_srl(T3, T0, sa - 1));
                                Self::emit_update_nzc(&mut emitted, T2, T3);
                            }
                        }
                        true
                    }
                }
                // Format 2: ADD / SUB reg or 3-bit imm
                0b00011 => {
                    let imm = (op & 0x0400) != 0;
                    let sub = (op & 0x0200) != 0;
                    let rn_or_imm = ((op >> 6) & 7) as u32;
                    let rs = (((op >> 3) & 7) as i16) * 4;
                    let rd = ((op & 7) as i16) * 4;
                    emitted.push(mips_lw(T0, rs, A0));
                    if imm {
                        emitted.push(mips_ori(T1, ZERO, rn_or_imm as u16));
                    } else {
                        emitted.push(mips_lw(T1, (rn_or_imm as i16) * 4, A0));
                    }
                    if sub {
                        emitted.push(mips_subu(T2, T0, T1));
                        emitted.push(mips_sw(T2, rd, A0));
                        Self::emit_update_nzcv_sub(&mut emitted);
                    } else {
                        emitted.push(mips_addu(T2, T0, T1));
                        emitted.push(mips_sw(T2, rd, A0));
                        Self::emit_update_nzcv_add(&mut emitted);
                    }
                    true
                }
                // Format 3: MOV / CMP / ADD / SUB imm8
                0b00100 => {
                    let rd = (((op >> 8) & 7) as i16) * 4;
                    let imm = op & 0xFF;
                    emitted.push(mips_ori(T2, ZERO, imm));
                    emitted.push(mips_sw(T2, rd, A0));
                    Self::emit_update_nz(&mut emitted, T2);
                    true
                }
                0b00101 => {
                    let rd = (((op >> 8) & 7) as i16) * 4;
                    let imm = op & 0xFF;
                    emitted.push(mips_lw(T0, rd, A0));
                    emitted.push(mips_ori(T1, ZERO, imm));
                    emitted.push(mips_subu(T2, T0, T1));
                    Self::emit_update_nzcv_sub(&mut emitted);
                    true
                }
                0b00110 => {
                    let rd = (((op >> 8) & 7) as i16) * 4;
                    let imm = op & 0xFF;
                    emitted.push(mips_lw(T0, rd, A0));
                    emitted.push(mips_ori(T1, ZERO, imm));
                    emitted.push(mips_addu(T2, T0, T1));
                    emitted.push(mips_sw(T2, rd, A0));
                    Self::emit_update_nzcv_add(&mut emitted);
                    true
                }
                0b00111 => {
                    let rd = (((op >> 8) & 7) as i16) * 4;
                    let imm = op & 0xFF;
                    emitted.push(mips_lw(T0, rd, A0));
                    emitted.push(mips_ori(T1, ZERO, imm));
                    emitted.push(mips_subu(T2, T0, T1));
                    emitted.push(mips_sw(T2, rd, A0));
                    Self::emit_update_nzcv_sub(&mut emitted);
                    true
                }
                // Format 4 subset: AND, EOR, ORR, BIC, MVN
                0b01000 if (op & 0xFC00) == 0x4000 => {
                    let rd = ((op & 7) as i16) * 4;
                    let rs = (((op >> 3) & 7) as i16) * 4;
                    match (op >> 6) & 0xF {
                        0x0 => {
                            emitted.push(mips_lw(T0, rd, A0));
                            emitted.push(mips_lw(T1, rs, A0));
                            emitted.push(mips_and(T2, T0, T1));
                            emitted.push(mips_sw(T2, rd, A0));
                            Self::emit_update_nz(&mut emitted, T2);
                            true
                        }
                        0x1 => {
                            emitted.push(mips_lw(T0, rd, A0));
                            emitted.push(mips_lw(T1, rs, A0));
                            emitted.push(mips_xor(T2, T0, T1));
                            emitted.push(mips_sw(T2, rd, A0));
                            Self::emit_update_nz(&mut emitted, T2);
                            true
                        }
                        0xC => {
                            emitted.push(mips_lw(T0, rd, A0));
                            emitted.push(mips_lw(T1, rs, A0));
                            emitted.push(mips_or(T2, T0, T1));
                            emitted.push(mips_sw(T2, rd, A0));
                            Self::emit_update_nz(&mut emitted, T2);
                            true
                        }
                        0xF => {
                            emitted.push(mips_lw(T1, rs, A0));
                            emitted.push(mips_nor(T2, T1, ZERO));
                            emitted.push(mips_sw(T2, rd, A0));
                            Self::emit_update_nz(&mut emitted, T2);
                            true
                        }
                        _ => false,
                    }
                }
                _ => false,
            };

            if !handled {
                break;
            }
            consumed += 1;
        }

        if consumed < 2 {
            self.rejected_tags[Self::hash_slot(gba_pc)] = gba_pc;
            return None;
        }

        let end_pc = gba_pc.wrapping_add((consumed as u32) * 2);
        let cycles = consumed as u32;

        // Epilogue: store new GBA PC (r[15] at offset 60), set $v0 = cycles, JR $ra + NOP delay slot
        Self::emit_li32(&mut emitted, T0, end_pc);
        emitted.push(mips_sw(T0, 60, A0));
        emitted.push(mips_ori(V0, ZERO, cycles as u16));
        emitted.push(mips_jr(RA));
        emitted.push(mips_nop());

        let word_len = emitted.len();
        if word_len > self.capacity_words {
            return None;
        }
        // Flush code cache cleanly before exceeding fixed byte budget (prevents reallocation/OOM)
        let aligned_len = (self.code_buf.len() + 15) & !15;
        if aligned_len + word_len > self.capacity_words {
            self.invalidate_all();
        }
        while (self.code_buf.len() & 15) != 0 {
            self.code_buf.push(mips_nop());
        }
        let start_offset = self.code_buf.len();
        self.code_buf.extend_from_slice(emitted.as_slice());

        let block = CompiledBlock {
            gba_pc,
            end_pc,
            code_offset: start_offset,
            word_len,
            gba_cycles: cycles,
            is_thumb: true,
        };
        let slot = Self::hash_slot(gba_pc);
        self.lookup_table[slot] = Some(block);
        self.rejected_tags[slot] = u32::MAX;
        self.compiled_count += 1;
        Some(block)
    }

    pub fn block_code(&self, block: &CompiledBlock) -> &[u32] {
        &self.code_buf[block.code_offset..block.code_offset + block.word_len]
    }

    pub fn block_ptr(&self, block: &CompiledBlock) -> *const u32 {
        unsafe { self.code_buf.as_ptr().add(block.code_offset) }
    }

    /// O(1) direct-mapped lookup (3 MIPS instructions instead of scanning all blocks).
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
    }

    /// Executes a compiled MIPS block natively on Sony PSP Allegrex hardware.
    ///
    /// # Safety
    /// Caller must flush D-cache and invalidate I-cache for the emitted block before first execution.
    #[cfg(target_os = "psp")]
    pub unsafe fn execute_native_psp(
        &mut self,
        block: &CompiledBlock,
        ctx: &mut CpuContext,
    ) -> u32 {
        let entry: unsafe extern "C" fn(*mut CpuContext) -> u32 =
            unsafe { core::mem::transmute(self.block_ptr(block)) };
        self.executed_blocks += 1;
        unsafe { entry(ctx as *mut CpuContext) }
    }

    /// Reference MIPS R4000 subset verifier that executes emitted MIPS machine words
    /// against `CpuContext` on non-PSP hosts to verify bit-exact code generation.
    pub fn verify_execute_mips_block(code: &[u32], ctx: &mut CpuContext) -> u32 {
        let mut regs = [0u32; 32];
        const CTX_BASE: u32 = 0x1000_0000;
        regs[A0 as usize] = CTX_BASE;

        let read_ctx = |ctx: &CpuContext, addr: u32| -> u32 {
            let off = addr.wrapping_sub(CTX_BASE) as usize;
            if off < 64 {
                ctx.r[off / 4]
            } else if off == 64 {
                ctx.cpsr
            } else {
                ctx.cycles_done
            }
        };
        let write_ctx = |ctx: &mut CpuContext, addr: u32, val: u32| {
            let off = addr.wrapping_sub(CTX_BASE) as usize;
            if off < 64 {
                ctx.r[off / 4] = val;
            } else if off == 64 {
                ctx.cpsr = val;
            } else if off == 68 {
                ctx.cycles_done = val;
            }
        };

        let mut pc = 0usize;
        while pc < code.len() {
            let w = code[pc];
            pc += 1;
            if w == 0 {
                continue;
            }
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
                    0x08 => break, // JR $ra
                    0x21 => regs[rd] = regs[rs].wrapping_add(regs[rt]),
                    0x23 => regs[rd] = regs[rs].wrapping_sub(regs[rt]),
                    0x24 => regs[rd] = regs[rs] & regs[rt],
                    0x25 => regs[rd] = regs[rs] | regs[rt],
                    0x26 => regs[rd] = regs[rs] ^ regs[rt],
                    0x27 => regs[rd] = !(regs[rs] | regs[rt]),
                    0x2B => regs[rd] = u32::from(regs[rs] < regs[rt]),
                    _ => panic!("unexpected MIPS R-type funct {funct:#x}"),
                },
                0x09 => regs[rt] = regs[rs].wrapping_add(simm),
                0x0B => regs[rt] = u32::from(regs[rs] < simm),
                0x0C => regs[rt] = regs[rs] & (imm as u32),
                0x0D => regs[rt] = regs[rs] | (imm as u32),
                0x0F => regs[rt] = (imm as u32) << 16,
                0x23 => regs[rt] = read_ctx(ctx, regs[rs].wrapping_add(simm)),
                0x2B => write_ctx(ctx, regs[rs].wrapping_add(simm), regs[rt]),
                _ => panic!("unexpected MIPS opcode {op:#x}"),
            }
            regs[0] = 0;
        }
        let _ = (FLAG_N, FLAG_Z);
        regs[V0 as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        use crate::gba::arm7tdmi::{Arm7Tdmi, FLAG_C, FLAG_N, FLAG_T, FLAG_V, FLAG_Z};
        use crate::gba::bus::{GbaBus, RomBacking};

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

        // Dynarec execution (if compiled, flags MUST match ARM7TDMI bit-for-bit!)
        let mut jit = MipsDynarec::new(2048);
        if let Some(blk) = jit.compile_thumb_block(0x0800_0000, &thumb) {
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
        }

        // Verify code buffer never exceeds its configured byte budget
        let mut small_jit = MipsDynarec::new(1024);
        let mov_pair: [u16; 2] = [0x2001, 0x2102];
        for i in 0..64u32 {
            let _ = small_jit.compile_thumb_block(0x0800_0000 + i * 4, &mov_pair);
        }
        assert!(
            small_jit.code_bytes_used() <= 1024,
            "dynarec exceeded capacity: {}",
            small_jit.code_bytes_used()
        );
    }

    #[test]
    fn dynarec_negative_cache_rejects_uncompilable_pc_without_recompiling() {
        let mut jit = MipsDynarec::new(4096);
        // SWI + SWI is not JIT-compilable
        let uncompilable: [u16; 2] = [0xDF05, 0xDF05];
        assert!(!jit.is_rejected(0x0800_0400));
        assert!(
            jit.compile_thumb_block(0x0800_0400, &uncompilable)
                .is_none()
        );
        assert!(jit.is_rejected(0x0800_0400));
    }
}
