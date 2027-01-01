//! Full ARM7TDMI (ARM + Thumb) CPU core with 64-byte aligned CpuContext for PSP Scratchpad & MIPS JIT.

use crate::gba::bios_hle::{
    bios_sin_cos_q8, swi_arctan, swi_arctan2, swi_div, swi_midi_key_to_freq, swi_sqrt,
};
use crate::gba::bus::GbaBus;

pub const FLAG_N: u32 = 1 << 31;
pub const FLAG_Z: u32 = 1 << 30;
pub const FLAG_C: u32 = 1 << 29;
pub const FLAG_V: u32 = 1 << 28;
pub const FLAG_I: u32 = 1 << 7;
pub const FLAG_F: u32 = 1 << 6;
pub const FLAG_T: u32 = 1 << 5;

pub const MODE_USR: u32 = 0x10;
pub const MODE_FIQ: u32 = 0x11;
pub const MODE_IRQ: u32 = 0x12;
pub const MODE_SVC: u32 = 0x13;
pub const MODE_ABT: u32 = 0x17;
pub const MODE_UND: u32 = 0x1B;
pub const MODE_SYS: u32 = 0x1F;

/// Fixed-layout C-ABI register file accessed directly by the MIPS Allegrex JIT at constant offsets.
/// Offsets: r[0..16] = 0..64, cpsr = 64, cycles_done = 68.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct CpuContext {
    pub r: [u32; 16],
    pub cpsr: u32,
    pub cycles_done: u32,
}

impl Default for CpuContext {
    fn default() -> Self {
        Self {
            r: [0; 16],
            cpsr: MODE_SYS,
            cycles_done: 0,
        }
    }
}

pub struct Arm7Tdmi {
    pub ctx: CpuContext,
    pub banked_r13: [u32; 6],
    pub banked_r14: [u32; 6],
    pub banked_spsr: [u32; 6],
    pub fiq_r8_12: [u32; 5],
    pub usr_r8_12: [u32; 5],
}

impl Default for Arm7Tdmi {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
fn mode_bank_idx(mode: u32) -> usize {
    match mode & 0x1F {
        MODE_FIQ => 1,
        MODE_IRQ => 2,
        MODE_SVC => 3,
        MODE_ABT => 4,
        MODE_UND => 5,
        _ => 0, // USR / SYS
    }
}

impl Arm7Tdmi {
    pub fn new() -> Self {
        Self {
            ctx: CpuContext::default(),
            banked_r13: [0; 6],
            banked_r14: [0; 6],
            banked_spsr: [0; 6],
            fiq_r8_12: [0; 5],
            usr_r8_12: [0; 5],
        }
    }

    /// Initializes CPU post-BIOS state directly at GBA cartridge entry (0x0800_0000).
    pub fn reset_skip_bios(&mut self) {
        self.ctx = CpuContext::default();
        self.ctx.r[13] = 0x0300_7F00;
        self.ctx.r[15] = 0x0800_0000;
        self.ctx.cpsr = MODE_SYS;
        self.banked_r13 = [
            0x0300_7F00,
            0x0300_7F00,
            0x0300_7FA0,
            0x0300_7FE0,
            0x0300_7F00,
            0x0300_7F00,
        ];
        self.banked_r14 = [0; 6];
        self.banked_spsr = [MODE_SYS; 6];
    }

    #[inline(always)]
    pub fn is_thumb(&self) -> bool {
        (self.ctx.cpsr & FLAG_T) != 0
    }

    fn switch_mode(&mut self, new_mode: u32) {
        let old_idx = mode_bank_idx(self.ctx.cpsr);
        let new_idx = mode_bank_idx(new_mode);
        if old_idx != new_idx {
            self.banked_r13[old_idx] = self.ctx.r[13];
            self.banked_r14[old_idx] = self.ctx.r[14];
            if old_idx == 1 {
                self.fiq_r8_12.copy_from_slice(&self.ctx.r[8..13]);
                self.ctx.r[8..13].copy_from_slice(&self.usr_r8_12);
            } else if new_idx == 1 {
                self.usr_r8_12.copy_from_slice(&self.ctx.r[8..13]);
                self.ctx.r[8..13].copy_from_slice(&self.fiq_r8_12);
            }
            self.ctx.r[13] = self.banked_r13[new_idx];
            self.ctx.r[14] = self.banked_r14[new_idx];
        }
        self.ctx.cpsr = (self.ctx.cpsr & !0x1F) | (new_mode & 0x1F);
    }

    fn set_cpsr(&mut self, val: u32) {
        self.switch_mode(val & 0x1F);
        self.ctx.cpsr = val;
    }

    fn spsr(&self) -> u32 {
        let idx = mode_bank_idx(self.ctx.cpsr);
        if idx == 0 {
            self.ctx.cpsr
        } else {
            self.banked_spsr[idx]
        }
    }

    fn set_spsr(&mut self, val: u32) {
        let idx = mode_bank_idx(self.ctx.cpsr);
        if idx != 0 {
            self.banked_spsr[idx] = val;
        }
    }

    pub fn trigger_irq(&mut self, bus: &mut GbaBus) {
        if (self.ctx.cpsr & FLAG_I) != 0 || !bus.pending_irq() {
            return;
        }
        bus.halted = false;
        let old_cpsr = self.ctx.cpsr;
        let ret_addr = self.ctx.r[15].wrapping_add(4);
        self.switch_mode(MODE_IRQ);
        self.banked_spsr[2] = old_cpsr;
        self.ctx.r[14] = ret_addr;
        self.ctx.cpsr = (self.ctx.cpsr & !FLAG_T) | FLAG_I;
        self.ctx.r[15] = 0x0000_0018;
    }

    #[inline(always)]
    fn check_cond(&self, cond: u32) -> bool {
        let cpsr = self.ctx.cpsr;
        let n = (cpsr & FLAG_N) != 0;
        let z = (cpsr & FLAG_Z) != 0;
        let c = (cpsr & FLAG_C) != 0;
        let v = (cpsr & FLAG_V) != 0;
        match cond & 0xF {
            0x0 => z,
            0x1 => !z,
            0x2 => c,
            0x3 => !c,
            0x4 => n,
            0x5 => !n,
            0x6 => v,
            0x7 => !v,
            0x8 => c && !z,
            0x9 => !c || z,
            0xA => n == v,
            0xB => n != v,
            0xC => !z && (n == v),
            0xD => z || (n != v),
            0xE => true,
            _ => false,
        }
    }

    #[inline(always)]
    fn set_nz(&mut self, res: u32) {
        self.ctx.cpsr = (self.ctx.cpsr & !(FLAG_N | FLAG_Z))
            | (if (res & 0x8000_0000) != 0 { FLAG_N } else { 0 })
            | (if res == 0 { FLAG_Z } else { 0 });
    }

    #[inline(always)]
    fn set_c(&mut self, carry: bool) {
        if carry {
            self.ctx.cpsr |= FLAG_C;
        } else {
            self.ctx.cpsr &= !FLAG_C;
        }
    }

    #[inline(always)]
    fn set_v(&mut self, ovf: bool) {
        if ovf {
            self.ctx.cpsr |= FLAG_V;
        } else {
            self.ctx.cpsr &= !FLAG_V;
        }
    }

    #[inline(always)]
    fn alu_add(&mut self, a: u32, b: u32, carry_in: u32, set_flags: bool) -> u32 {
        let sum = (a as u64) + (b as u64) + (carry_in as u64);
        let res = sum as u32;
        if set_flags {
            self.set_nz(res);
            self.set_c(sum > 0xFFFF_FFFF);
            let ovf = (!(a ^ b) & (a ^ res) & 0x8000_0000) != 0;
            self.set_v(ovf);
        }
        res
    }

    #[inline(always)]
    fn alu_sub(&mut self, a: u32, b: u32, borrow: u32, set_flags: bool) -> u32 {
        let sub = (b as u64) + (borrow as u64);
        let res = (a as u64).wrapping_sub(sub) as u32;
        if set_flags {
            self.set_nz(res);
            self.set_c((a as u64) >= sub);
            let ovf = ((a ^ b) & (a ^ res) & 0x8000_0000) != 0;
            self.set_v(ovf);
        }
        res
    }

    #[inline(always)]
    pub fn at_intr_wait_point(&self, bus: &GbaBus) -> bool {
        bus.intr_wait_mask != 0
            && self.ctx.r[15] == bus.intr_wait_pc
            && self.ctx.r[13] == bus.intr_wait_sp
            && (self.ctx.cpsr & 0x3F) == bus.intr_wait_mode
    }

    /// Evaluates pending `SWI 0x04`/`0x05` (`IntrWait`/`VBlankIntrWait`) ONLY when execution
    /// has returned to the caller's exact return point (`PC`, `SP`, and mode/Thumb state),
    /// so `pokefirered`'s `intr_main` can safely switch from `MODE_IRQ` to `MODE_SYS` while
    /// servicing interrupts without being prematurely halted.
    /// Returns `true` if the CPU should stay halted waiting for the next IRQ.
    #[inline(always)]
    pub fn poll_intr_wait(&mut self, bus: &mut GbaBus) -> bool {
        if !self.at_intr_wait_point(bus) {
            return false;
        }
        let bios_if = bus.read16(0x0300_7FF8);
        if (bios_if & bus.intr_wait_mask) != 0 {
            bus.write16(0x0300_7FF8, bios_if & !bus.intr_wait_mask);
            bus.intr_wait_mask = 0;
            bus.halted = false;
            if bus.intr_wait_saved_i {
                self.ctx.cpsr |= FLAG_I;
                bus.intr_wait_saved_i = false;
            }
            false
        } else {
            bus.halted = true;
            true
        }
    }

    pub fn step(&mut self, bus: &mut GbaBus) -> u32 {
        if bus.pending_irq() && (self.ctx.cpsr & FLAG_I) == 0 {
            self.trigger_irq(bus);
            return 4;
        }
        if self.poll_intr_wait(bus) {
            return 8;
        }
        if bus.halted {
            return 8;
        }
        if self.is_thumb() {
            self.step_thumb(bus)
        } else {
            self.step_arm(bus)
        }
    }

    fn barrel_shift(&self, val: u32, shift_type: u32, amount: u32, reg_shift: bool) -> (u32, bool) {
        let old_c = (self.ctx.cpsr & FLAG_C) != 0;
        if reg_shift {
            if amount == 0 {
                return (val, old_c);
            }
            match shift_type {
                0 => {
                    if amount < 32 {
                        (val << amount, ((val >> (32 - amount)) & 1) != 0)
                    } else if amount == 32 {
                        (0, (val & 1) != 0)
                    } else {
                        (0, false)
                    }
                }
                1 => {
                    if amount < 32 {
                        (val >> amount, ((val >> (amount - 1)) & 1) != 0)
                    } else if amount == 32 {
                        (0, (val & 0x8000_0000) != 0)
                    } else {
                        (0, false)
                    }
                }
                2 => {
                    if amount < 32 {
                        (
                            ((val as i32) >> amount) as u32,
                            ((val >> (amount - 1)) & 1) != 0,
                        )
                    } else {
                        let sign = (val & 0x8000_0000) != 0;
                        (if sign { 0xFFFF_FFFF } else { 0 }, sign)
                    }
                }
                _ => {
                    let amt = amount & 31;
                    if amt == 0 {
                        (val, (val & 0x8000_0000) != 0)
                    } else {
                        let res = val.rotate_right(amt);
                        (res, (res & 0x8000_0000) != 0)
                    }
                }
            }
        } else {
            match shift_type {
                0 => {
                    if amount == 0 {
                        (val, old_c)
                    } else {
                        (val << amount, ((val >> (32 - amount)) & 1) != 0)
                    }
                }
                1 => {
                    if amount == 0 {
                        (0, (val & 0x8000_0000) != 0)
                    } else {
                        (val >> amount, ((val >> (amount - 1)) & 1) != 0)
                    }
                }
                2 => {
                    if amount == 0 {
                        let sign = (val & 0x8000_0000) != 0;
                        (if sign { 0xFFFF_FFFF } else { 0 }, sign)
                    } else {
                        (
                            ((val as i32) >> amount) as u32,
                            ((val >> (amount - 1)) & 1) != 0,
                        )
                    }
                }
                _ => {
                    if amount == 0 {
                        // RRX
                        let res = (u32::from(old_c) << 31) | (val >> 1);
                        (res, (val & 1) != 0)
                    } else {
                        let res = val.rotate_right(amount);
                        (res, (res & 0x8000_0000) != 0)
                    }
                }
            }
        }
    }

    fn read_reg_arm(&self, idx: usize, pc_plus8: u32) -> u32 {
        if idx == 15 { pc_plus8 } else { self.ctx.r[idx] }
    }

    #[inline(always)]
    fn step_arm(&mut self, bus: &mut GbaBus) -> u32 {
        let pc = self.ctx.r[15] & !3;
        let op = bus.fetch32(pc);
        self.ctx.r[15] = pc.wrapping_add(4);
        let pc8 = pc.wrapping_add(8);

        if !self.check_cond(op >> 28) {
            return 1;
        }

        // Branch and Exchange (BX)
        if (op & 0x0FFF_FFF0) == 0x012F_FF10 {
            let rm = (op & 0xF) as usize;
            let target = self.read_reg_arm(rm, pc8);
            if (target & 1) != 0 {
                self.ctx.cpsr |= FLAG_T;
                self.ctx.r[15] = target & !1;
            } else {
                self.ctx.cpsr &= !FLAG_T;
                self.ctx.r[15] = target & !3;
            }
            return 3;
        }

        // Software Interrupt (SWI)
        if (op & 0x0F00_0000) == 0x0F00_0000 {
            let comment = ((op >> 16) & 0xFF) as u8;
            self.handle_swi(comment, bus);
            return 6;
        }

        // Branch / Branch with Link (B / BL)
        if (op & 0x0E00_0000) == 0x0A00_0000 {
            if (op & 0x0100_0000) != 0 {
                self.ctx.r[14] = pc.wrapping_add(4);
            }
            let signed = (((op & 0x00FF_FFFF) << 8) as i32) >> 6;
            self.ctx.r[15] = pc8.wrapping_add(signed as u32) & !3;
            return 3;
        }

        // Block Data Transfer (LDM / STM)
        if (op & 0x0E00_0000) == 0x0800_0000 {
            return self.arm_block_transfer(op, pc8, bus);
        }

        // Single Data Transfer (LDR / STR / LDRB / STRB)
        if (op & 0x0C00_0000) == 0x0400_0000 {
            return self.arm_single_transfer(op, pc8, bus);
        }

        // Multiply / Multiply-Long / SWP / Halfword-Signed Data Transfer
        if (op & 0x0E00_0000) == 0x0000_0000 && (op & 0x0000_0090) == 0x0000_0090 {
            if (op & 0x0FC0_00F0) == 0x0000_0090 {
                // MUL / MLA
                let acc = (op & (1 << 21)) != 0;
                let set_flags = (op & (1 << 20)) != 0;
                let rd = ((op >> 16) & 0xF) as usize;
                let rn = ((op >> 12) & 0xF) as usize;
                let rs = ((op >> 8) & 0xF) as usize;
                let rm = (op & 0xF) as usize;
                let mut res = self.ctx.r[rm].wrapping_mul(self.ctx.r[rs]);
                if acc {
                    res = res.wrapping_add(self.ctx.r[rn]);
                }
                self.ctx.r[rd] = res;
                if set_flags {
                    self.set_nz(res);
                }
                return 3;
            }
            if (op & 0x0F80_00F0) == 0x0080_0090 {
                // UMULL / UMLAL / SMULL / SMLAL
                let signed = (op & (1 << 22)) != 0;
                let acc = (op & (1 << 21)) != 0;
                let set_flags = (op & (1 << 20)) != 0;
                let rd_hi = ((op >> 16) & 0xF) as usize;
                let rd_lo = ((op >> 12) & 0xF) as usize;
                let rs = ((op >> 8) & 0xF) as usize;
                let rm = (op & 0xF) as usize;
                let mut res: u64 = if signed {
                    (self.ctx.r[rm] as i32 as i64).wrapping_mul(self.ctx.r[rs] as i32 as i64) as u64
                } else {
                    (self.ctx.r[rm] as u64).wrapping_mul(self.ctx.r[rs] as u64)
                };
                if acc {
                    let prev = ((self.ctx.r[rd_hi] as u64) << 32) | (self.ctx.r[rd_lo] as u64);
                    res = res.wrapping_add(prev);
                }
                self.ctx.r[rd_lo] = res as u32;
                self.ctx.r[rd_hi] = (res >> 32) as u32;
                if set_flags {
                    self.ctx.cpsr = (self.ctx.cpsr & !(FLAG_N | FLAG_Z))
                        | (if (res & (1u64 << 63)) != 0 { FLAG_N } else { 0 })
                        | (if res == 0 { FLAG_Z } else { 0 });
                }
                return 4;
            }
            if (op & 0x0FB0_0FF0) == 0x0100_0090 {
                // SWP / SWPB
                let byte = (op & (1 << 22)) != 0;
                let rn = ((op >> 16) & 0xF) as usize;
                let rd = ((op >> 12) & 0xF) as usize;
                let rm = (op & 0xF) as usize;
                let addr = self.ctx.r[rn];
                if byte {
                    let old = bus.read8(addr) as u32;
                    bus.write8(addr, self.ctx.r[rm] as u8);
                    self.ctx.r[rd] = old;
                } else {
                    let old = bus.read32(addr).rotate_right((addr & 3) * 8);
                    bus.write32(addr, self.ctx.r[rm]);
                    self.ctx.r[rd] = old;
                }
                return 4;
            }
            return self.arm_halfword_transfer(op, pc8, bus);
        }

        // MRS / MSR
        if (op & 0x0FBF_0FFF) == 0x010F_0000 {
            let use_spsr = (op & (1 << 22)) != 0;
            let rd = ((op >> 12) & 0xF) as usize;
            self.ctx.r[rd] = if use_spsr { self.spsr() } else { self.ctx.cpsr };
            return 1;
        }
        if (op & 0x0DB0_F000) == 0x0120_F000 && ((op & (1 << 25)) != 0 || (op & 0x0000_0FF0) == 0) {
            let use_spsr = (op & (1 << 22)) != 0;
            let imm = (op & (1 << 25)) != 0;
            let val = if imm {
                let rot = ((op >> 8) & 0xF) * 2;
                (op & 0xFF).rotate_right(rot)
            } else {
                self.ctx.r[(op & 0xF) as usize]
            };
            let mut mask = 0u32;
            if (op & (1 << 16)) != 0 {
                mask |= 0x0000_00FF;
            }
            if (op & (1 << 17)) != 0 {
                mask |= 0x0000_FF00;
            }
            if (op & (1 << 18)) != 0 {
                mask |= 0x00FF_0000;
            }
            if (op & (1 << 19)) != 0 {
                mask |= 0xFF00_0000;
            }
            if use_spsr {
                let s = (self.spsr() & !mask) | (val & mask);
                self.set_spsr(s);
            } else {
                let c = (self.ctx.cpsr & !mask) | (val & mask);
                self.set_cpsr(c);
            }
            return 1;
        }

        // ARM Data Processing
        if (op & 0x0C00_0000) == 0x0000_0000 {
            return self.arm_data_processing(op, pc8);
        }

        1
    }

    fn arm_data_processing(&mut self, op: u32, pc8: u32) -> u32 {
        let imm = (op & (1 << 25)) != 0;
        let opcode = (op >> 21) & 0xF;
        let s = (op & (1 << 20)) != 0;
        let rn_idx = ((op >> 16) & 0xF) as usize;
        let rd_idx = ((op >> 12) & 0xF) as usize;

        let (op2, shifter_carry) = if imm {
            let rot = ((op >> 8) & 0xF) * 2;
            let v = (op & 0xFF).rotate_right(rot);
            let c = if rot == 0 {
                (self.ctx.cpsr & FLAG_C) != 0
            } else {
                (v & 0x8000_0000) != 0
            };
            (v, c)
        } else {
            let rm_idx = (op & 0xF) as usize;
            let reg_shift = (op & (1 << 4)) != 0;
            let rm_val = if rm_idx == 15 {
                if reg_shift { pc8.wrapping_add(4) } else { pc8 }
            } else {
                self.ctx.r[rm_idx]
            };
            let stype = (op >> 5) & 3;
            let amt = if reg_shift {
                self.ctx.r[((op >> 8) & 0xF) as usize] & 0xFF
            } else {
                (op >> 7) & 0x1F
            };
            self.barrel_shift(rm_val, stype, amt, reg_shift)
        };

        let rn = if rn_idx == 15 {
            if !imm && (op & (1 << 4)) != 0 {
                pc8.wrapping_add(4)
            } else {
                pc8
            }
        } else {
            self.ctx.r[rn_idx]
        };

        let old_c = u32::from((self.ctx.cpsr & FLAG_C) != 0);
        let update_flags = s && rd_idx != 15;
        let mut write_rd = true;
        let res = match opcode {
            0x0 => {
                let r = rn & op2;
                if update_flags {
                    self.set_nz(r);
                    self.set_c(shifter_carry);
                }
                r
            }
            0x1 => {
                let r = rn ^ op2;
                if update_flags {
                    self.set_nz(r);
                    self.set_c(shifter_carry);
                }
                r
            }
            0x2 => self.alu_sub(rn, op2, 0, update_flags),
            0x3 => self.alu_sub(op2, rn, 0, update_flags),
            0x4 => self.alu_add(rn, op2, 0, update_flags),
            0x5 => self.alu_add(rn, op2, old_c, update_flags),
            0x6 => self.alu_sub(rn, op2, 1 - old_c, update_flags),
            0x7 => self.alu_sub(op2, rn, 1 - old_c, update_flags),
            0x8 => {
                write_rd = false;
                let r = rn & op2;
                self.set_nz(r);
                self.set_c(shifter_carry);
                r
            }
            0x9 => {
                write_rd = false;
                let r = rn ^ op2;
                self.set_nz(r);
                self.set_c(shifter_carry);
                r
            }
            0xA => {
                write_rd = false;
                self.alu_sub(rn, op2, 0, true)
            }
            0xB => {
                write_rd = false;
                self.alu_add(rn, op2, 0, true)
            }
            0xC => {
                let r = rn | op2;
                if update_flags {
                    self.set_nz(r);
                    self.set_c(shifter_carry);
                }
                r
            }
            0xD => {
                if update_flags {
                    self.set_nz(op2);
                    self.set_c(shifter_carry);
                }
                op2
            }
            0xE => {
                let r = rn & !op2;
                if update_flags {
                    self.set_nz(r);
                    self.set_c(shifter_carry);
                }
                r
            }
            _ => {
                let r = !op2;
                if update_flags {
                    self.set_nz(r);
                    self.set_c(shifter_carry);
                }
                r
            }
        };

        if write_rd {
            if rd_idx == 15 {
                if s {
                    let spsr = self.spsr();
                    self.set_cpsr(spsr);
                }
                self.ctx.r[15] = if self.is_thumb() { res & !1 } else { res & !3 };
                return 3;
            } else {
                self.ctx.r[rd_idx] = res;
            }
        }
        1
    }

    fn arm_single_transfer(&mut self, op: u32, pc8: u32, bus: &mut GbaBus) -> u32 {
        let reg_off = (op & (1 << 25)) != 0;
        let pre = (op & (1 << 24)) != 0;
        let up = (op & (1 << 23)) != 0;
        let byte = (op & (1 << 22)) != 0;
        let writeback = (op & (1 << 21)) != 0;
        let load = (op & (1 << 20)) != 0;
        let rn = ((op >> 16) & 0xF) as usize;
        let rd = ((op >> 12) & 0xF) as usize;

        let offset = if reg_off {
            let rm = self.ctx.r[(op & 0xF) as usize];
            let stype = (op >> 5) & 3;
            let amt = (op >> 7) & 0x1F;
            self.barrel_shift(rm, stype, amt, false).0
        } else {
            op & 0xFFF
        };

        let base = self.read_reg_arm(rn, pc8);
        let eff = if up {
            base.wrapping_add(offset)
        } else {
            base.wrapping_sub(offset)
        };
        let addr = if pre { eff } else { base };

        if load {
            let val = if byte {
                bus.read8(addr) as u32
            } else {
                bus.read32(addr).rotate_right((addr & 3) * 8)
            };
            if (!pre || writeback) && rn != rd {
                self.ctx.r[rn] = eff;
            }
            self.ctx.r[rd] = if rd == 15 { val & !3 } else { val };
        } else {
            let val = if rd == 15 {
                pc8.wrapping_add(4)
            } else {
                self.ctx.r[rd]
            };
            if byte {
                bus.write8(addr, val as u8);
            } else {
                bus.write32(addr, val);
            }
            if !pre || writeback {
                self.ctx.r[rn] = eff;
            }
        }
        3
    }

    fn arm_halfword_transfer(&mut self, op: u32, pc8: u32, bus: &mut GbaBus) -> u32 {
        let pre = (op & (1 << 24)) != 0;
        let up = (op & (1 << 23)) != 0;
        let imm = (op & (1 << 22)) != 0;
        let writeback = (op & (1 << 21)) != 0;
        let load = (op & (1 << 20)) != 0;
        let rn = ((op >> 16) & 0xF) as usize;
        let rd = ((op >> 12) & 0xF) as usize;
        let sh = (op >> 5) & 3;

        let offset = if imm {
            ((op >> 4) & 0xF0) | (op & 0x0F)
        } else {
            self.ctx.r[(op & 0xF) as usize]
        };

        let base = self.read_reg_arm(rn, pc8);
        let eff = if up {
            base.wrapping_add(offset)
        } else {
            base.wrapping_sub(offset)
        };
        let addr = if pre { eff } else { base };

        if load {
            let val = match sh {
                1 => {
                    let v = bus.read16(addr) as u32;
                    if (addr & 1) != 0 {
                        v.rotate_right(8)
                    } else {
                        v
                    }
                }
                2 => bus.read8(addr) as i8 as i32 as u32,
                3 => {
                    if (addr & 1) != 0 {
                        bus.read8(addr) as i8 as i32 as u32
                    } else {
                        bus.read16(addr) as i16 as i32 as u32
                    }
                }
                _ => 0,
            };
            if (!pre || writeback) && rn != rd {
                self.ctx.r[rn] = eff;
            }
            self.ctx.r[rd] = val;
        } else if sh == 1 {
            let val = if rd == 15 {
                pc8.wrapping_add(4)
            } else {
                self.ctx.r[rd]
            };
            bus.write16(addr, val as u16);
            if !pre || writeback {
                self.ctx.r[rn] = eff;
            }
        }
        3
    }

    fn arm_block_transfer(&mut self, op: u32, pc8: u32, bus: &mut GbaBus) -> u32 {
        let pre = (op & (1 << 24)) != 0;
        let up = (op & (1 << 23)) != 0;
        let psr_force = (op & (1 << 22)) != 0;
        let writeback = (op & (1 << 21)) != 0;
        let load = (op & (1 << 20)) != 0;
        let rn = ((op >> 16) & 0xF) as usize;
        let rlist = op & 0xFFFF;
        let count = rlist.count_ones();
        if count == 0 {
            return 2;
        }

        let base = self.ctx.r[rn];
        let mut addr = if up {
            if pre { base.wrapping_add(4) } else { base }
        } else if pre {
            base.wrapping_sub(count * 4)
        } else {
            base.wrapping_sub(count * 4).wrapping_add(4)
        };
        let final_base = if up {
            base.wrapping_add(count * 4)
        } else {
            base.wrapping_sub(count * 4)
        };

        if load {
            if writeback && (rlist & (1 << rn)) == 0 {
                self.ctx.r[rn] = final_base;
            }
            for reg in 0..16usize {
                if (rlist & (1 << reg)) != 0 {
                    let v = bus.read32(addr);
                    addr = addr.wrapping_add(4);
                    if reg == 15 {
                        if psr_force {
                            let spsr = self.spsr();
                            self.set_cpsr(spsr);
                        }
                        self.ctx.r[15] = if self.is_thumb() { v & !1 } else { v & !3 };
                    } else {
                        self.ctx.r[reg] = v;
                    }
                }
            }
        } else {
            for (reg, &val_reg) in self.ctx.r.iter().enumerate() {
                if (rlist & (1 << reg)) != 0 {
                    let v = if reg == 15 {
                        pc8.wrapping_add(4)
                    } else {
                        val_reg
                    };
                    bus.write32(addr, v);
                    addr = addr.wrapping_add(4);
                }
            }
            if writeback {
                self.ctx.r[rn] = final_base;
            }
        }
        2 + count
    }

    #[inline(always)]
    fn step_thumb(&mut self, bus: &mut GbaBus) -> u32 {
        let pc = self.ctx.r[15] & !1;
        let op = bus.fetch16(pc);
        self.ctx.r[15] = pc.wrapping_add(2);
        let pc4 = pc.wrapping_add(4);

        match op >> 13 {
            // Format 1 & 2: Move shifted register / Add / Subtract
            0b000 => {
                let rd = (op & 7) as usize;
                let rs = ((op >> 3) & 7) as usize;
                if (op & 0x1800) == 0x1800 {
                    let imm = (op & 0x0400) != 0;
                    let sub = (op & 0x0200) != 0;
                    let rn_or_imm = ((op >> 6) & 7) as u32;
                    let rhs = if imm {
                        rn_or_imm
                    } else {
                        self.ctx.r[rn_or_imm as usize]
                    };
                    let lhs = self.ctx.r[rs];
                    self.ctx.r[rd] = if sub {
                        self.alu_sub(lhs, rhs, 0, true)
                    } else {
                        self.alu_add(lhs, rhs, 0, true)
                    };
                } else {
                    let stype = ((op >> 11) & 3) as u32;
                    let amt = ((op >> 6) & 0x1F) as u32;
                    let (res, c) = self.barrel_shift(self.ctx.r[rs], stype, amt, false);
                    self.ctx.r[rd] = res;
                    self.set_nz(res);
                    self.set_c(c);
                }
                1
            }
            // Format 3: MOV / CMP / ADD / SUB immediate
            0b001 => {
                let rd = ((op >> 8) & 7) as usize;
                let imm = (op & 0xFF) as u32;
                match (op >> 11) & 3 {
                    0 => {
                        self.ctx.r[rd] = imm;
                        self.set_nz(imm);
                    }
                    1 => {
                        self.alu_sub(self.ctx.r[rd], imm, 0, true);
                    }
                    2 => {
                        self.ctx.r[rd] = self.alu_add(self.ctx.r[rd], imm, 0, true);
                    }
                    _ => {
                        self.ctx.r[rd] = self.alu_sub(self.ctx.r[rd], imm, 0, true);
                    }
                }
                1
            }
            // Formats 4, 5, 6, 7, 8
            0b010 => {
                if (op & 0xFC00) == 0x4000 {
                    // Format 4: ALU operations
                    let rd = (op & 7) as usize;
                    let rs = ((op >> 3) & 7) as usize;
                    let a = self.ctx.r[rd];
                    let b = self.ctx.r[rs];
                    let old_c = u32::from((self.ctx.cpsr & FLAG_C) != 0);
                    match (op >> 6) & 0xF {
                        0x0 => {
                            let r = a & b;
                            self.ctx.r[rd] = r;
                            self.set_nz(r);
                        }
                        0x1 => {
                            let r = a ^ b;
                            self.ctx.r[rd] = r;
                            self.set_nz(r);
                        }
                        0x2 => {
                            let (r, c) = self.barrel_shift(a, 0, b & 0xFF, true);
                            self.ctx.r[rd] = r;
                            self.set_nz(r);
                            self.set_c(c);
                        }
                        0x3 => {
                            let (r, c) = self.barrel_shift(a, 1, b & 0xFF, true);
                            self.ctx.r[rd] = r;
                            self.set_nz(r);
                            self.set_c(c);
                        }
                        0x4 => {
                            let (r, c) = self.barrel_shift(a, 2, b & 0xFF, true);
                            self.ctx.r[rd] = r;
                            self.set_nz(r);
                            self.set_c(c);
                        }
                        0x5 => self.ctx.r[rd] = self.alu_add(a, b, old_c, true),
                        0x6 => self.ctx.r[rd] = self.alu_sub(a, b, 1 - old_c, true),
                        0x7 => {
                            let (r, c) = self.barrel_shift(a, 3, b & 0xFF, true);
                            self.ctx.r[rd] = r;
                            self.set_nz(r);
                            self.set_c(c);
                        }
                        0x8 => self.set_nz(a & b),
                        0x9 => self.ctx.r[rd] = self.alu_sub(0, b, 0, true),
                        0xA => {
                            self.alu_sub(a, b, 0, true);
                        }
                        0xB => {
                            self.alu_add(a, b, 0, true);
                        }
                        0xC => {
                            let r = a | b;
                            self.ctx.r[rd] = r;
                            self.set_nz(r);
                        }
                        0xD => {
                            let r = a.wrapping_mul(b);
                            self.ctx.r[rd] = r;
                            self.set_nz(r);
                        }
                        0xE => {
                            let r = a & !b;
                            self.ctx.r[rd] = r;
                            self.set_nz(r);
                        }
                        _ => {
                            let r = !b;
                            self.ctx.r[rd] = r;
                            self.set_nz(r);
                        }
                    }
                    1
                } else if (op & 0xFC00) == 0x4400 {
                    // Format 5: Hi register ops / BX
                    let h1 = ((op >> 7) & 1) as usize;
                    let h2 = ((op >> 6) & 1) as usize;
                    let rd = ((op & 7) as usize) | (h1 << 3);
                    let rs = (((op >> 3) & 7) as usize) | (h2 << 3);
                    let rhs = if rs == 15 { pc4 } else { self.ctx.r[rs] };
                    match (op >> 8) & 3 {
                        0 => {
                            let lhs = if rd == 15 { pc4 } else { self.ctx.r[rd] };
                            let v = lhs.wrapping_add(rhs);
                            self.ctx.r[rd] = if rd == 15 { v & !1 } else { v };
                        }
                        1 => {
                            let lhs = if rd == 15 { pc4 } else { self.ctx.r[rd] };
                            self.alu_sub(lhs, rhs, 0, true);
                        }
                        2 => {
                            self.ctx.r[rd] = if rd == 15 { rhs & !1 } else { rhs };
                        }
                        _ => {
                            if (rhs & 1) != 0 {
                                self.ctx.cpsr |= FLAG_T;
                                self.ctx.r[15] = rhs & !1;
                            } else {
                                self.ctx.cpsr &= !FLAG_T;
                                self.ctx.r[15] = rhs & !3;
                            }
                            return 3;
                        }
                    }
                    1
                } else if (op & 0xF800) == 0x4800 {
                    // Format 6: PC-relative load
                    let rd = ((op >> 8) & 7) as usize;
                    let addr = (pc4 & !3).wrapping_add(((op & 0xFF) as u32) << 2);
                    self.ctx.r[rd] = bus.read32(addr);
                    3
                } else {
                    // Format 7 & 8: Load/store with register offset
                    let rd = (op & 7) as usize;
                    let rb = ((op >> 3) & 7) as usize;
                    let ro = ((op >> 6) & 7) as usize;
                    let addr = self.ctx.r[rb].wrapping_add(self.ctx.r[ro]);
                    match (op >> 9) & 7 {
                        0b000 => bus.write32(addr, self.ctx.r[rd]),
                        0b001 => bus.write16(addr, self.ctx.r[rd] as u16),
                        0b010 => bus.write8(addr, self.ctx.r[rd] as u8),
                        0b011 => self.ctx.r[rd] = bus.read8(addr) as i8 as i32 as u32,
                        0b100 => self.ctx.r[rd] = bus.read32(addr).rotate_right((addr & 3) * 8),
                        0b101 => {
                            let v = bus.read16(addr) as u32;
                            self.ctx.r[rd] = if (addr & 1) != 0 {
                                v.rotate_right(8)
                            } else {
                                v
                            };
                        }
                        0b110 => self.ctx.r[rd] = bus.read8(addr) as u32,
                        _ => {
                            self.ctx.r[rd] = if (addr & 1) != 0 {
                                bus.read8(addr) as i8 as i32 as u32
                            } else {
                                bus.read16(addr) as i16 as i32 as u32
                            };
                        }
                    }
                    3
                }
            }
            // Format 9: Load/store with immediate offset
            0b011 => {
                let rd = (op & 7) as usize;
                let rb = ((op >> 3) & 7) as usize;
                let off = ((op >> 6) & 0x1F) as u32;
                let byte = (op & 0x1000) != 0;
                let load = (op & 0x0800) != 0;
                let addr = self.ctx.r[rb].wrapping_add(if byte { off } else { off << 2 });
                match (byte, load) {
                    (false, false) => bus.write32(addr, self.ctx.r[rd]),
                    (false, true) => self.ctx.r[rd] = bus.read32(addr).rotate_right((addr & 3) * 8),
                    (true, false) => bus.write8(addr, self.ctx.r[rd] as u8),
                    (true, true) => self.ctx.r[rd] = bus.read8(addr) as u32,
                }
                3
            }
            // Format 10 & 11: Halfword load/store & SP-relative load/store
            0b100 => {
                if (op & 0xF000) == 0x8000 {
                    let rd = (op & 7) as usize;
                    let rb = ((op >> 3) & 7) as usize;
                    let off = (((op >> 6) & 0x1F) as u32) << 1;
                    let addr = self.ctx.r[rb].wrapping_add(off);
                    if (op & 0x0800) != 0 {
                        let v = bus.read16(addr) as u32;
                        self.ctx.r[rd] = if (addr & 1) != 0 {
                            v.rotate_right(8)
                        } else {
                            v
                        };
                    } else {
                        bus.write16(addr, self.ctx.r[rd] as u16);
                    }
                } else {
                    let rd = ((op >> 8) & 7) as usize;
                    let addr = self.ctx.r[13].wrapping_add(((op & 0xFF) as u32) << 2);
                    if (op & 0x0800) != 0 {
                        self.ctx.r[rd] = bus.read32(addr).rotate_right((addr & 3) * 8);
                    } else {
                        bus.write32(addr, self.ctx.r[rd]);
                    }
                }
                3
            }
            // Format 12, 13, 14: Load address, Add offset to SP, PUSH / POP
            0b101 => {
                if (op & 0xF000) == 0xA000 {
                    let rd = ((op >> 8) & 7) as usize;
                    let off = ((op & 0xFF) as u32) << 2;
                    self.ctx.r[rd] = if (op & 0x0800) != 0 {
                        self.ctx.r[13].wrapping_add(off)
                    } else {
                        (pc4 & !3).wrapping_add(off)
                    };
                    1
                } else if (op & 0xFF00) == 0xB000 {
                    let off = ((op & 0x7F) as u32) << 2;
                    if (op & 0x0080) != 0 {
                        self.ctx.r[13] = self.ctx.r[13].wrapping_sub(off);
                    } else {
                        self.ctx.r[13] = self.ctx.r[13].wrapping_add(off);
                    }
                    1
                } else {
                    let pop = (op & 0x0800) != 0;
                    let r_bit = (op & 0x0100) != 0;
                    let rlist = op & 0xFF;
                    if pop {
                        let mut sp = self.ctx.r[13];
                        for (reg, slot) in self.ctx.r.iter_mut().enumerate().take(8) {
                            if (rlist & (1 << reg)) != 0 {
                                *slot = bus.read32(sp);
                                sp = sp.wrapping_add(4);
                            }
                        }
                        if r_bit {
                            self.ctx.r[15] = bus.read32(sp) & !1;
                            sp = sp.wrapping_add(4);
                        }
                        self.ctx.r[13] = sp;
                    } else {
                        let count = rlist.count_ones() + u32::from(r_bit);
                        let mut sp = self.ctx.r[13].wrapping_sub(count * 4);
                        self.ctx.r[13] = sp;
                        for (reg, &val_reg) in self.ctx.r.iter().enumerate().take(8) {
                            if (rlist & (1 << reg)) != 0 {
                                bus.write32(sp, val_reg);
                                sp = sp.wrapping_add(4);
                            }
                        }
                        if r_bit {
                            bus.write32(sp, self.ctx.r[14]);
                        }
                    }
                    3
                }
            }
            // Format 15, 16, 17: LDMIA/STMIA, Conditional branch, SWI
            0b110 => {
                if (op & 0xF000) == 0xC000 {
                    let load = (op & 0x0800) != 0;
                    let rb = ((op >> 8) & 7) as usize;
                    let rlist = op & 0xFF;
                    let mut addr = self.ctx.r[rb];
                    for (reg, slot) in self.ctx.r.iter_mut().enumerate().take(8) {
                        if (rlist & (1 << reg)) != 0 {
                            if load {
                                *slot = bus.read32(addr);
                            } else {
                                bus.write32(addr, *slot);
                            }
                            addr = addr.wrapping_add(4);
                        }
                    }
                    if !load || (rlist & (1 << rb)) == 0 {
                        self.ctx.r[rb] = addr;
                    }
                    3
                } else if (op & 0xFF00) == 0xDF00 {
                    self.handle_swi((op & 0xFF) as u8, bus);
                    6
                } else {
                    let cond = ((op >> 8) & 0xF) as u32;
                    if self.check_cond(cond) {
                        let off = ((op & 0xFF) as i8 as i32) << 1;
                        self.ctx.r[15] = pc4.wrapping_add(off as u32) & !1;
                        3
                    } else {
                        1
                    }
                }
            }
            // Format 18 & 19: Unconditional branch & Long branch with link (BL)
            _ => {
                if (op & 0xF800) == 0xE000 {
                    let raw = (op & 0x07FF) as u32;
                    let off = (((raw << 21) as i32) >> 20) as u32;
                    self.ctx.r[15] = pc4.wrapping_add(off) & !1;
                    3
                } else if (op & 0xF800) == 0xF000 {
                    // BL prefix: LR = PC + 4 + (sign_ext(imm11) << 12)
                    let raw = (op & 0x07FF) as u32;
                    let off = (((raw << 21) as i32) >> 9) as u32;
                    self.ctx.r[14] = pc4.wrapping_add(off);
                    1
                } else if (op & 0xF800) == 0xF800 {
                    // BL suffix
                    let next_pc = self.ctx.r[15];
                    let target = self.ctx.r[14].wrapping_add(((op & 0x07FF) as u32) << 1);
                    self.ctx.r[14] = next_pc | 1;
                    self.ctx.r[15] = target & !1;
                    3
                } else {
                    1
                }
            }
        }
    }

    fn handle_swi(&mut self, swi: u8, bus: &mut GbaBus) {
        match swi {
            0x00 => {
                // SoftReset
                let flag = bus.read8(0x0300_7FFA);
                self.reset_skip_bios();
                self.ctx.r[15] = if flag != 0 { 0x0200_0000 } else { 0x0800_0000 };
            }
            0x01 => {
                // RegisterRamReset
                let flags = self.ctx.r[0];
                if (flags & 0x01) != 0 {
                    bus.ewram.fill(0);
                }
                if (flags & 0x02) != 0 {
                    let len = bus.iwram.len() - 0x200;
                    bus.iwram[..len].fill(0);
                }
                if (flags & 0x04) != 0 {
                    bus.pram.fill(0);
                }
                if (flags & 0x08) != 0 {
                    bus.vram.fill(0);
                    bus.dirty_vram_mask = 0x00FF_FFFF;
                }
                if (flags & 0x10) != 0 {
                    bus.oam.fill(0);
                }
                if (flags & 0x20) != 0 {
                    bus.reset_sio_regs();
                }
                if (flags & 0x40) != 0 {
                    bus.reset_sound_regs();
                }
                if (flags & 0x80) != 0 {
                    bus.reset_other_io_regs();
                }
            }
            0x02 => {
                // Halt: wakes immediately if any enabled IRQ is already pending (regardless of IME/CPSR.I)
                if (bus.ie & bus.irq_flags) == 0 {
                    bus.halted = true;
                }
            }
            0x04 | 0x05 => {
                // IntrWait / VBlankIntrWait: keep waiting across unrelated IRQs until wait_mask
                // arrives. Records exact return point (PC, SP, mode/Thumb) so pokefirered's
                // intr_main can switch to MODE_SYS during IRQ handling without halting prematurely.
                let wait_mask = if swi == 0x05 {
                    1u16
                } else {
                    self.ctx.r[1] as u16
                };
                let discard = swi == 0x05 || self.ctx.r[0] != 0;
                bus.ime = 1;
                let bios_if = bus.read16(0x0300_7FF8);
                if discard {
                    bus.write16(0x0300_7FF8, bios_if & !wait_mask);
                    bus.intr_wait_mask = wait_mask;
                    bus.intr_wait_pc = self.ctx.r[15];
                    bus.intr_wait_sp = self.ctx.r[13];
                    bus.intr_wait_mode = self.ctx.cpsr & 0x3F;
                    bus.intr_wait_saved_i = (self.ctx.cpsr & FLAG_I) != 0;
                    self.ctx.cpsr &= !FLAG_I;
                    bus.halted = true;
                } else if (bios_if & wait_mask) == 0 {
                    bus.intr_wait_mask = wait_mask;
                    bus.intr_wait_pc = self.ctx.r[15];
                    bus.intr_wait_sp = self.ctx.r[13];
                    bus.intr_wait_mode = self.ctx.cpsr & 0x3F;
                    bus.intr_wait_saved_i = (self.ctx.cpsr & FLAG_I) != 0;
                    self.ctx.cpsr &= !FLAG_I;
                    bus.halted = true;
                } else {
                    bus.write16(0x0300_7FF8, bios_if & !wait_mask);
                    bus.intr_wait_mask = 0;
                }
            }
            0x06 => {
                let (q, r, aq) = swi_div(self.ctx.r[0] as i32, self.ctx.r[1] as i32);
                self.ctx.r[0] = q as u32;
                self.ctx.r[1] = r as u32;
                self.ctx.r[3] = aq;
            }
            0x07 => {
                let (q, r, aq) = swi_div(self.ctx.r[1] as i32, self.ctx.r[0] as i32);
                self.ctx.r[0] = q as u32;
                self.ctx.r[1] = r as u32;
                self.ctx.r[3] = aq;
            }
            0x08 => {
                self.ctx.r[0] = swi_sqrt(self.ctx.r[0]);
            }
            0x09 => {
                self.ctx.r[0] = swi_arctan(self.ctx.r[0] as i32) as i32 as u32;
            }
            0x0A => {
                self.ctx.r[0] = swi_arctan2(self.ctx.r[0] as i16, self.ctx.r[1] as i16) as u32;
            }
            0x0B | 0x0C => {
                // CpuSet / CpuFastSet
                let mut src = self.ctx.r[0];
                let mut dst = self.ctx.r[1];
                let ctrl = self.ctx.r[2];
                let fixed_src = (ctrl & (1 << 24)) != 0;
                let word_32 = swi == 0x0C || (ctrl & (1 << 26)) != 0;
                let mut count = ctrl & 0x001F_FFFF;
                if swi == 0x0C {
                    count = (count + 7) & !7;
                }
                if word_32 {
                    let fill_val = bus.read32(src);
                    for _ in 0..count {
                        let v = if fixed_src { fill_val } else { bus.read32(src) };
                        bus.write32(dst, v);
                        if !fixed_src {
                            src = src.wrapping_add(4);
                        }
                        dst = dst.wrapping_add(4);
                    }
                } else {
                    let fill_val = bus.read16(src);
                    for _ in 0..count {
                        let v = if fixed_src { fill_val } else { bus.read16(src) };
                        bus.write16(dst, v);
                        if !fixed_src {
                            src = src.wrapping_add(2);
                        }
                        dst = dst.wrapping_add(2);
                    }
                }
            }
            0x0D => {
                // GetBiosChecksum (official GBA BIOS checksum)
                self.ctx.r[0] = 0xBAAE_187F;
            }
            0x0E => {
                // BgAffineSet
                let mut src = self.ctx.r[0];
                let mut dst = self.ctx.r[1];
                let count = self.ctx.r[2];
                for _ in 0..count {
                    let ox = bus.read32(src) as i32;
                    let oy = bus.read32(src + 4) as i32;
                    let dx = bus.read16(src + 8) as i16 as i32;
                    let dy = bus.read16(src + 10) as i16 as i32;
                    let sx = bus.read16(src + 12) as i16 as i32;
                    let sy = bus.read16(src + 14) as i16 as i32;
                    let angle = bus.read16(src + 16);
                    let (sin_a, cos_a) = bios_sin_cos_q8(angle);
                    let pa = (cos_a * sx) >> 8;
                    let pb = (-sin_a * sx) >> 8;
                    let pc = (sin_a * sy) >> 8;
                    let pd = (cos_a * sy) >> 8;
                    let rx = ox - (pa * dx + pb * dy);
                    let ry = oy - (pc * dx + pd * dy);
                    bus.write16(dst, pa as u16);
                    bus.write16(dst + 2, pb as u16);
                    bus.write16(dst + 4, pc as u16);
                    bus.write16(dst + 6, pd as u16);
                    bus.write32(dst + 8, rx as u32);
                    bus.write32(dst + 12, ry as u32);
                    src = src.wrapping_add(20);
                    dst = dst.wrapping_add(16);
                }
            }
            0x0F => {
                // ObjAffineSet
                let mut src = self.ctx.r[0];
                let mut dst = self.ctx.r[1];
                let count = self.ctx.r[2];
                let stride = self.ctx.r[3];
                for _ in 0..count {
                    let sx = bus.read16(src) as i16 as i32;
                    let sy = bus.read16(src + 2) as i16 as i32;
                    let angle = bus.read16(src + 4);
                    let (sin_a, cos_a) = bios_sin_cos_q8(angle);
                    let pa = (cos_a * sx) >> 8;
                    let pb = (-sin_a * sx) >> 8;
                    let pc = (sin_a * sy) >> 8;
                    let pd = (cos_a * sy) >> 8;
                    bus.write16(dst, pa as u16);
                    bus.write16(dst + stride, pb as u16);
                    bus.write16(dst + stride * 2, pc as u16);
                    bus.write16(dst + stride * 3, pd as u16);
                    src = src.wrapping_add(8);
                    dst = dst.wrapping_add(stride * 4);
                }
            }
            0x10 => {
                // BitUnPack(src, dst, info)
                let mut src = self.ctx.r[0];
                let mut dst = self.ctx.r[1];
                let info = self.ctx.r[2];
                let src_len = (bus.read8(info) as usize) | ((bus.read8(info + 1) as usize) << 8);
                let src_w = bus.read8(info + 2) as u32;
                let dst_w = bus.read8(info + 3) as u32;
                let data_off_raw = (bus.read8(info + 4) as u32)
                    | ((bus.read8(info + 5) as u32) << 8)
                    | ((bus.read8(info + 6) as u32) << 16)
                    | ((bus.read8(info + 7) as u32) << 24);
                let zero_flag = (data_off_raw & 0x8000_0000) != 0;
                let data_off = data_off_raw & 0x7FFF_FFFF;

                if matches!(src_w, 1 | 2 | 4 | 8) && matches!(dst_w, 1 | 2 | 4 | 8 | 16 | 32) {
                    let src_mask = (1u32 << src_w) - 1;
                    let mut out_word = 0u32;
                    let mut out_bits = 0u32;
                    for _ in 0..src_len {
                        let byte = bus.read8(src) as u32;
                        src = src.wrapping_add(1);
                        let mut bit = 0u32;
                        while bit < 8 {
                            let mut val = (byte >> bit) & src_mask;
                            if val != 0 || zero_flag {
                                val = val.wrapping_add(data_off);
                            }
                            out_word |= val << out_bits;
                            out_bits += dst_w;
                            if out_bits >= 32 {
                                bus.write32(dst, out_word);
                                dst = dst.wrapping_add(4);
                                out_word = 0;
                                out_bits = 0;
                            }
                            bit += src_w;
                        }
                    }
                    if out_bits > 0 {
                        bus.write32(dst, out_word);
                    }
                }
            }
            0x11 | 0x12 => {
                // Zero-allocation streaming LZ77UnCompWram (8-bit) / LZ77UnCompVram (16-bit)
                // Reads header byte-by-byte so unaligned compressed ROM assets decompress cleanly.
                let mut src = self.ctx.r[0];
                let mut dst = self.ctx.r[1];
                let h0 = bus.read8(src) as u32;
                let h1 = bus.read8(src.wrapping_add(1)) as u32;
                let h2 = bus.read8(src.wrapping_add(2)) as u32;
                let h3 = bus.read8(src.wrapping_add(3)) as u32;
                src = src.wrapping_add(4);
                let out_len = (h1 | (h2 << 8) | (h3 << 16)) as usize;
                if (h0 & 0xF0) == 0x10 && out_len > 0 && out_len <= 256 * 1024 {
                    let vram_16 = swi == 0x12;
                    let mut ring = [0u8; 4096];
                    let mut written = 0usize;
                    let mut pending_lo = 0u8;

                    let emit_byte = |b: u8,
                                     written: &mut usize,
                                     ring: &mut [u8; 4096],
                                     pending_lo: &mut u8,
                                     dst: &mut u32,
                                     bus: &mut GbaBus| {
                        ring[*written & 4095] = b;
                        if vram_16 {
                            if (*written & 1) == 0 {
                                *pending_lo = b;
                            } else {
                                bus.write16(*dst, (*pending_lo as u16) | ((b as u16) << 8));
                                *dst = dst.wrapping_add(2);
                            }
                        } else {
                            bus.write8(*dst, b);
                            *dst = dst.wrapping_add(1);
                        }
                        *written += 1;
                    };

                    while written < out_len {
                        let flags = bus.read8(src);
                        src = src.wrapping_add(1);
                        for bit in (0..8).rev() {
                            if written >= out_len {
                                break;
                            }
                            if (flags & (1 << bit)) == 0 {
                                let b = bus.read8(src);
                                src = src.wrapping_add(1);
                                emit_byte(
                                    b,
                                    &mut written,
                                    &mut ring,
                                    &mut pending_lo,
                                    &mut dst,
                                    bus,
                                );
                            } else {
                                let b1 = bus.read8(src) as usize;
                                let b2 = bus.read8(src.wrapping_add(1)) as usize;
                                src = src.wrapping_add(2);
                                let length = (b1 >> 4) + 3;
                                let disp = (((b1 & 0x0F) << 8) | b2) + 1;
                                for _ in 0..length {
                                    if written >= out_len {
                                        break;
                                    }
                                    let b = if disp <= written {
                                        ring[(written - disp) & 4095]
                                    } else {
                                        0
                                    };
                                    emit_byte(
                                        b,
                                        &mut written,
                                        &mut ring,
                                        &mut pending_lo,
                                        &mut dst,
                                        bus,
                                    );
                                }
                            }
                        }
                    }
                    if vram_16 && (written & 1) != 0 {
                        bus.write16(dst, pending_lo as u16);
                    }
                }
            }
            0x13 => {
                // HuffUnComp (4-bit or 8-bit GBA BIOS Huffman decompression)
                let src0 = self.ctx.r[0];
                let mut dst = self.ctx.r[1];
                let h0 = bus.read8(src0);
                let bit_depth = (h0 & 0x0F) as u32;
                let out_len = (bus.read8(src0.wrapping_add(1)) as usize)
                    | ((bus.read8(src0.wrapping_add(2)) as usize) << 8)
                    | ((bus.read8(src0.wrapping_add(3)) as usize) << 16);
                if (h0 & 0xF0) == 0x20
                    && matches!(bit_depth, 4 | 8)
                    && out_len > 0
                    && out_len <= 256 * 1024
                {
                    let tree_size = ((bus.read8(src0.wrapping_add(4)) as u32) + 1) * 2;
                    let tree_root = src0.wrapping_add(5);
                    let mut stream = src0.wrapping_add(4 + tree_size);
                    let mut written = 0usize;
                    let mut out_word = 0u32;
                    let mut out_bits = 0u32;
                    let mut node_addr = tree_root;
                    let mut bits_left = 0u32;
                    let mut cur_bits = 0u32;

                    while written < out_len {
                        if bits_left == 0 {
                            cur_bits = (bus.read8(stream) as u32)
                                | ((bus.read8(stream.wrapping_add(1)) as u32) << 8)
                                | ((bus.read8(stream.wrapping_add(2)) as u32) << 16)
                                | ((bus.read8(stream.wrapping_add(3)) as u32) << 24);
                            stream = stream.wrapping_add(4);
                            bits_left = 32;
                        }
                        let bit = (cur_bits >> 31) & 1;
                        cur_bits <<= 1;
                        bits_left -= 1;

                        let node = bus.read8(node_addr);
                        let is_leaf = if bit == 0 {
                            (node & 0x80) != 0
                        } else {
                            (node & 0x40) != 0
                        };
                        let next_addr = (node_addr & !1)
                            .wrapping_add((((node & 0x3F) as u32) + 1) * 2)
                            .wrapping_add(bit);
                        if is_leaf {
                            let val = bus.read8(next_addr) as u32;
                            out_word |= (val & ((1 << bit_depth) - 1)) << out_bits;
                            out_bits += bit_depth;
                            if out_bits == 32 {
                                bus.write32(dst, out_word);
                                dst = dst.wrapping_add(4);
                                written += 4;
                                out_word = 0;
                                out_bits = 0;
                            }
                            node_addr = tree_root;
                        } else {
                            node_addr = next_addr;
                        }
                    }
                    if out_bits > 0 {
                        bus.write32(dst, out_word);
                    }
                }
            }
            0x14 | 0x15 => {
                // Zero-allocation streaming RLUnCompWram (8-bit) / RLUnCompVram (16-bit)
                let mut src = self.ctx.r[0];
                let mut dst = self.ctx.r[1];
                let h0 = bus.read8(src) as u32;
                let h1 = bus.read8(src.wrapping_add(1)) as u32;
                let h2 = bus.read8(src.wrapping_add(2)) as u32;
                let h3 = bus.read8(src.wrapping_add(3)) as u32;
                src = src.wrapping_add(4);
                let out_len = (h1 | (h2 << 8) | (h3 << 16)) as usize;
                if (h0 & 0xF0) == 0x30 && out_len > 0 && out_len <= 256 * 1024 {
                    let vram_16 = swi == 0x15;
                    let mut written = 0usize;
                    let mut pending_lo = 0u8;

                    let emit_byte = |b: u8,
                                     written: &mut usize,
                                     pending_lo: &mut u8,
                                     dst: &mut u32,
                                     bus: &mut GbaBus| {
                        if vram_16 {
                            if (*written & 1) == 0 {
                                *pending_lo = b;
                            } else {
                                bus.write16(*dst, (*pending_lo as u16) | ((b as u16) << 8));
                                *dst = dst.wrapping_add(2);
                            }
                        } else {
                            bus.write8(*dst, b);
                            *dst = dst.wrapping_add(1);
                        }
                        *written += 1;
                    };

                    while written < out_len {
                        let flag = bus.read8(src);
                        src = src.wrapping_add(1);
                        if (flag & 0x80) != 0 {
                            let len = ((flag & 0x7F) as usize) + 3;
                            let val = bus.read8(src);
                            src = src.wrapping_add(1);
                            for _ in 0..len {
                                if written >= out_len {
                                    break;
                                }
                                emit_byte(val, &mut written, &mut pending_lo, &mut dst, bus);
                            }
                        } else {
                            let len = ((flag & 0x7F) as usize) + 1;
                            for _ in 0..len {
                                if written >= out_len {
                                    break;
                                }
                                let val = bus.read8(src);
                                src = src.wrapping_add(1);
                                emit_byte(val, &mut written, &mut pending_lo, &mut dst, bus);
                            }
                        }
                    }
                    if vram_16 && (written & 1) != 0 {
                        bus.write16(dst, pending_lo as u16);
                    }
                }
            }
            0x16 | 0x17 => {
                // Diff8bitUnFilterWram / Diff8bitUnFilterVram
                let mut src = self.ctx.r[0];
                let mut dst = self.ctx.r[1];
                let h0 = bus.read8(src);
                let out_len = (bus.read8(src.wrapping_add(1)) as usize)
                    | ((bus.read8(src.wrapping_add(2)) as usize) << 8)
                    | ((bus.read8(src.wrapping_add(3)) as usize) << 16);
                src = src.wrapping_add(4);
                if (h0 & 0xF0) == 0x80 && out_len > 0 && out_len <= 256 * 1024 {
                    let vram_16 = swi == 0x17;
                    let mut acc = 0u8;
                    let mut pending_lo = 0u8;
                    for i in 0..out_len {
                        acc = acc.wrapping_add(bus.read8(src));
                        src = src.wrapping_add(1);
                        if vram_16 {
                            if (i & 1) == 0 {
                                pending_lo = acc;
                            } else {
                                bus.write16(dst, (pending_lo as u16) | ((acc as u16) << 8));
                                dst = dst.wrapping_add(2);
                            }
                        } else {
                            bus.write8(dst, acc);
                            dst = dst.wrapping_add(1);
                        }
                    }
                }
            }
            0x18 => {
                // Diff16bitUnFilter
                let mut src = self.ctx.r[0];
                let mut dst = self.ctx.r[1];
                let h0 = bus.read8(src);
                let out_len = (bus.read8(src.wrapping_add(1)) as usize)
                    | ((bus.read8(src.wrapping_add(2)) as usize) << 8)
                    | ((bus.read8(src.wrapping_add(3)) as usize) << 16);
                src = src.wrapping_add(4);
                if (h0 & 0xF0) == 0x80 && out_len > 0 && out_len <= 256 * 1024 {
                    let mut acc = 0u16;
                    for _ in 0..(out_len / 2) {
                        let d = (bus.read8(src) as u16)
                            | ((bus.read8(src.wrapping_add(1)) as u16) << 8);
                        src = src.wrapping_add(2);
                        acc = acc.wrapping_add(d);
                        bus.write16(dst, acc);
                        dst = dst.wrapping_add(2);
                    }
                }
            }
            0x1F => {
                // MidiKey2Freq(WaveData *wa, u8 mk, u8 fp) -> u32
                let wave_ptr = self.ctx.r[0];
                let base_freq = (bus.read8(wave_ptr.wrapping_add(4)) as u32)
                    | ((bus.read8(wave_ptr.wrapping_add(5)) as u32) << 8)
                    | ((bus.read8(wave_ptr.wrapping_add(6)) as u32) << 16)
                    | ((bus.read8(wave_ptr.wrapping_add(7)) as u32) << 24);
                let mk = (self.ctx.r[1] & 0xFF) as u8;
                let fp = (self.ctx.r[2] & 0xFF) as u8;
                self.ctx.r[0] = swi_midi_key_to_freq(base_freq, mk, fp);
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gba::bus::RomBacking;

    #[test]
    fn arm_switches_to_thumb_and_runs_alu_and_swi_div() {
        let mut rom = alloc::vec![0u8; 0x200];
        rom[0..4].copy_from_slice(&0xE3A0_0408u32.to_le_bytes());
        rom[4..8].copy_from_slice(&0xE280_0021u32.to_le_bytes());
        rom[8..12].copy_from_slice(&0xE12F_FF10u32.to_le_bytes());

        rom[0x20..0x22].copy_from_slice(&0x2064u16.to_le_bytes());
        rom[0x22..0x24].copy_from_slice(&0x2107u16.to_le_bytes());
        rom[0x24..0x26].copy_from_slice(&0xDF06u16.to_le_bytes());

        let mut bus = GbaBus::new(RomBacking::InMemory(rom));
        let mut cpu = Arm7Tdmi::new();
        cpu.reset_skip_bios();

        for _ in 0..6 {
            cpu.step(&mut bus);
        }

        assert_ne!(cpu.ctx.cpsr & FLAG_T, 0);
        assert_eq!(cpu.ctx.r[0], 14);
        assert_eq!(cpu.ctx.r[1], 2);
        assert_eq!(cpu.ctx.r[3], 14);
    }

    #[test]
    fn vblank_intr_wait_stays_halted_across_non_vblank_irq_until_vblank_fires() {
        let mut rom = alloc::vec![0u8; 0x200];
        // ARM entry: switch to Thumb at 0x0800_0020
        rom[0..4].copy_from_slice(&0xE3A0_0408u32.to_le_bytes()); // MOV r0, #0x08000000
        rom[4..8].copy_from_slice(&0xE280_0021u32.to_le_bytes()); // ADD r0, r0, #0x21
        rom[8..12].copy_from_slice(&0xE12F_FF10u32.to_le_bytes()); // BX r0
        // Thumb at 0x0800_0020: SWI 0x05 (VBlankIntrWait), then MOV r4, #0x77
        rom[0x20..0x22].copy_from_slice(&0xDF05u16.to_le_bytes());
        rom[0x22..0x24].copy_from_slice(&0x2477u16.to_le_bytes());
        // ARM IRQ handler at 0x0800_0080: acknowledges REG_IF (0x04000202) and copies to BIOS IF (0x03007FF8), then BX lr
        // Simple handler: LDR r0, =0x04000202; LDRH r1, [r0]; STRH r1, [r0]; LDR r2, =0x03007FF8; LDRH r3, [r2]; ORR r3, r3, r1; STRH r3, [r2]; BX lr
        let irq_handler: [u32; 10] = [
            0xE59F_0018, // LDR r0, [pc, #24] -> 0x04000202
            0xE1D0_10B0, // LDRH r1, [r0]
            0xE1C0_10B0, // STRH r1, [r0]
            0xE59F_2010, // LDR r2, [pc, #16] -> 0x03007FF8
            0xE1D2_30B0, // LDRH r3, [r2]
            0xE183_3001, // ORR r3, r3, r1
            0xE1C2_30B0, // STRH r3, [r2]
            0xE12F_FF1E, // BX lr
            0x0400_0202,
            0x0300_7FF8,
        ];
        for (i, w) in irq_handler.iter().enumerate() {
            rom[0x80 + i * 4..0x80 + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }

        let mut bus = GbaBus::new(RomBacking::InMemory(rom));
        bus.write32(0x0300_7FFC, 0x0800_0080); // User IRQ handler
        bus.ie = crate::gba::bus::IRQ_VBLANK | crate::gba::bus::IRQ_HBLANK;
        bus.ime = 1;

        let mut cpu = Arm7Tdmi::new();
        cpu.reset_skip_bios();

        // Execute up through SWI 0x05
        for _ in 0..4 {
            cpu.step(&mut bus);
        }
        assert!(bus.halted);
        assert_eq!(cpu.ctx.r[4], 0);

        // Fire HBlank IRQ first (NOT VBlank) -> handler runs, then CPU must STILL wait for VBlank!
        bus.raise_irq(crate::gba::bus::IRQ_HBLANK);
        for _ in 0..32 {
            cpu.step(&mut bus);
        }
        assert_eq!(
            cpu.ctx.r[4], 0,
            "VBlankIntrWait resumed prematurely on non-VBlank IRQ"
        );
        assert!(bus.halted);

        // Now fire VBlank IRQ -> handler sets BIOS_IF bit 0 -> VBlankIntrWait resumes and executes MOV r4, #0x77!
        bus.raise_irq(crate::gba::bus::IRQ_VBLANK);
        for _ in 0..32 {
            cpu.step(&mut bus);
        }
        assert_eq!(cpu.ctx.r[4], 0x77);
    }

    #[test]
    fn swi_lz77_unaligned_src_bitunpack_checksum_and_halt_with_ime_zero() {
        let mut rom = alloc::vec![0u8; 0x400];
        // Place valid LZ77 stream at UNALIGNED offset 0x102 (mod 4 == 2!)
        let lz_stream: [u8; 11] = [
            0x10, 0x08, 0x00, 0x00, 0x08, b'A', b'B', b'C', b'D', 0x10, 0x03,
        ];
        rom[0x102..0x102 + lz_stream.len()].copy_from_slice(&lz_stream);

        let mut bus = GbaBus::new(RomBacking::InMemory(rom));
        let mut cpu = Arm7Tdmi::new();
        cpu.reset_skip_bios();

        // 1. SWI 0x11 LZ77UnCompWram from unaligned ROM address 0x0800_0102 -> EWRAM 0x0200_0000
        cpu.ctx.r[0] = 0x0800_0102;
        cpu.ctx.r[1] = 0x0200_0000;
        cpu.handle_swi(0x11, &mut bus);
        assert_eq!(&bus.ewram[..8], b"ABCDABCD");

        // 2. SWI 0x0D GetBiosChecksum -> standard GBA BIOS checksum 0xBAAE_187F
        cpu.handle_swi(0x0D, &mut bus);
        assert_eq!(cpu.ctx.r[0], 0xBAAE_187F);

        // 3. SWI 0x10 BitUnPack (1bpp -> 4bpp with data_offset=1)
        bus.ewram[0x100] = 0b0000_0101;
        bus.write16(0x0200_0200, 1);
        bus.write8(0x0200_0202, 1);
        bus.write8(0x0200_0203, 4);
        bus.write32(0x0200_0204, 1);
        cpu.ctx.r[0] = 0x0200_0100;
        cpu.ctx.r[1] = 0x0200_0300;
        cpu.ctx.r[2] = 0x0200_0200;
        cpu.handle_swi(0x10, &mut bus);
        assert_eq!(bus.read32(0x0200_0300), 0x0000_0202);

        // 4. SWI 0x02 Halt must NOT stay halted when (IE & IF) != 0 even if IME == 0
        bus.ime = 0;
        bus.ie = crate::gba::bus::IRQ_VBLANK;
        bus.irq_flags = crate::gba::bus::IRQ_VBLANK;
        cpu.handle_swi(0x02, &mut bus);
        assert!(!bus.halted);
    }

    #[test]
    fn vblank_intr_wait_allows_pokefirered_intr_main_to_run_in_sys_mode() {
        let mut rom = alloc::vec![0u8; 0x200];
        // ARM entry: switch to Thumb at 0x0800_0020
        rom[0..4].copy_from_slice(&0xE3A0_0408u32.to_le_bytes()); // MOV r0, #0x08000000
        rom[4..8].copy_from_slice(&0xE280_0021u32.to_le_bytes()); // ADD r0, r0, #0x21
        rom[8..12].copy_from_slice(&0xE12F_FF10u32.to_le_bytes()); // BX r0
        // Thumb at 0x0800_0020: SWI 0x05 (VBlankIntrWait), then MOV r4, #0x5A
        rom[0x20..0x22].copy_from_slice(&0xDF05u16.to_le_bytes());
        rom[0x22..0x24].copy_from_slice(&0x245Au16.to_le_bytes());

        // Emulate pokefirered src/crt0.s intr_main:
        // Saves spsr/lr on sp_irq, switches to MODE_SYS (0x1F) with I=0, updates BIOS_IF (0x03007FF8)
        // and sets [0x03000100] = 0x1234, switches back to MODE_IRQ (0x92), restores spsr/lr, BX lr.
        let irq_handler: [u32; 17] = [
            0xE14F_0000, // 0x80: MRS r0, spsr
            0xE92D_4001, // 0x84: STMDB sp!, {r0, lr}
            0xE59F_0030, // 0x88: LDR r0, [pc, #48] -> 0x04000202 (at 0x88+8+48 = 0xC0)
            0xE1D0_10B0, // 0x8C: LDRH r1, [r0]
            0xE1C0_10B0, // 0x90: STRH r1, [r0]
            0xE321_F01F, // 0x94: MSR cpsr_c, #0x1F (MODE_SYS, I=0, exact crt0.s transition!)
            0xE92D_4000, // 0x98: STMDB sp!, {lr}
            0xE59F_2020, // 0x9C: LDR r2, [pc, #32] -> 0x03007FF8 (at 0x9C+8+32 = 0xC4)
            0xE1D2_30B0, // 0xA0: LDRH r3, [r2]
            0xE183_3001, // 0xA4: ORR r3, r3, r1
            0xE1C2_30B0, // 0xA8: STRH r3, [r2]
            0xE8BD_4000, // 0xAC: LDMIA sp!, {lr}
            0xE321_F092, // 0xB0: MSR cpsr_c, #0x92 (back to MODE_IRQ, I=1)
            0xE8BD_4001, // 0xB4: LDMIA sp!, {r0, lr}
            0xE169_F000, // 0xB8: MSR spsr_cf, r0
            0xE12F_FF1E, // 0xBC: BX lr
            0x0400_0202, // 0xC0
        ];
        for (i, w) in irq_handler.iter().enumerate() {
            rom[0x80 + i * 4..0x80 + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        rom[0xC4..0xC8].copy_from_slice(&0x0300_7FF8u32.to_le_bytes());

        let mut bus = GbaBus::new(RomBacking::InMemory(rom));
        bus.write32(0x0300_7FFC, 0x0800_0080);
        bus.ie = crate::gba::bus::IRQ_VBLANK | crate::gba::bus::IRQ_HBLANK;
        bus.ime = 1;

        let mut cpu = Arm7Tdmi::new();
        cpu.reset_skip_bios();

        for _ in 0..4 {
            cpu.step(&mut bus);
        }
        assert!(bus.halted);

        // Fire HBlank first: intr_main switches to MODE_SYS, runs completely, returns to VBlankIntrWait -> stays halted!
        bus.raise_irq(crate::gba::bus::IRQ_HBLANK);
        for _ in 0..40 {
            cpu.step(&mut bus);
        }
        assert_eq!(cpu.ctx.r[4], 0);
        assert!(bus.halted);

        // Fire VBlank: intr_main switches to MODE_SYS, writes BIOS_IF bit 0, returns -> main resumes MOV r4, #0x5A!
        bus.raise_irq(crate::gba::bus::IRQ_VBLANK);
        for _ in 0..40 {
            cpu.step(&mut bus);
        }
        assert_eq!(
            cpu.ctx.r[4], 0x5A,
            "VBlankIntrWait froze pokefirered intr_main after MODE_SYS switch!"
        );
        assert!(!bus.halted);
    }
}
