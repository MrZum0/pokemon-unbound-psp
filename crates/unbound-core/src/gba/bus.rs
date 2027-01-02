//! GBA memory bus: dual-mode ROM (InMemory 64MB Slim+ / LRU PageCache 32MB Phat),
//! DMA 0-3, Timers 0-3, IRQ, Keypad, Flash1M, GPIO RTC, and dirty-page VRAM tracking.

use crate::gba::apu::GbaApu;
use crate::gba::fast_mem::{copy_bytes_fast, fill_bytes_u32_pattern};
use crate::gba::flash::Flash1M;
use crate::gba::ppu::{OAM_SIZE, PRAM_SIZE, PpuFrameSnapshot, ScanlineRegs, VRAM_SIZE};
use crate::gba::rtc::{GpioRtc, RtcDateTime};
use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

pub const ROM_PAGE_SIZE: usize = 16 * 1024;
pub const IRQ_VBLANK: u16 = 1 << 0;
pub const IRQ_HBLANK: u16 = 1 << 1;
pub const IRQ_VCOUNT: u16 = 1 << 2;
pub const IRQ_TIMER0: u16 = 1 << 3;
pub const IRQ_DMA0: u16 = 1 << 8;

/// Built-in open-source GBA BIOS IRQ trampoline at 0x0000_0018:
/// Saves {r0-r3, r12, lr}, loads user IRQ handler from [0x03FFFFFC] (mirrors 0x03007FFC),
/// calls it, restores registers, and returns via SUBS pc, lr, #4.
const BIOS_IRQ_STUB: [u32; 7] = [
    0xE92D_500F, // 0x18: STMFD sp!, {r0-r3, r12, lr}
    0xE3A0_0301, // 0x1C: MOV r0, #0x04000000
    0xE28F_E000, // 0x20: ADD lr, pc, #0 -> points to 0x28
    0xE510_F004, // 0x24: LDR pc, [r0, #-4] -> reads [0x03FFFFFC] = [0x03007FFC]
    0xE8BD_500F, // 0x28: LDMFD sp!, {r0-r3, r12, lr}
    0xE25E_F004, // 0x2C: SUBS pc, lr, #4
    0xEAFF_FFFE, // 0x30: B .
];

pub trait RomPageReader {
    fn rom_len(&self) -> usize;
    fn read_page(&mut self, offset: usize, dst: &mut [u8]);
}

pub struct RomPageCache {
    reader: Box<dyn RomPageReader>,
    rom_len: usize,
    pages: Vec<u8>,
    slots: usize,
    tags: Vec<u32>,
    stamp: Vec<u64>,
    clock: u64,
    pub hits: u64,
    pub misses: u64,
}

impl RomPageCache {
    pub fn new(reader: Box<dyn RomPageReader>, num_slots: usize) -> Self {
        Self::try_new(reader, num_slots).expect("failed to allocate RomPageCache slab")
    }

    /// Fallible single-slab LRU ROM page cache constructor (1 contiguous allocation instead of N).
    pub fn try_new(reader: Box<dyn RomPageReader>, num_slots: usize) -> Option<Self> {
        let slots = num_slots.max(4);
        let slab_bytes = slots.checked_mul(ROM_PAGE_SIZE)?;
        let mut pages = Vec::new();
        pages.try_reserve_exact(slab_bytes).ok()?;
        pages.resize(slab_bytes, 0);

        let mut tags = Vec::new();
        tags.try_reserve_exact(slots).ok()?;
        tags.resize(slots, u32::MAX);

        let mut stamp = Vec::new();
        stamp.try_reserve_exact(slots).ok()?;
        stamp.resize(slots, 0);

        let rom_len = reader.rom_len();
        Some(Self {
            reader,
            rom_len,
            pages,
            slots,
            tags,
            stamp,
            clock: 0,
            hits: 0,
            misses: 0,
        })
    }

    pub fn rom_len(&self) -> usize {
        self.rom_len
    }

    pub fn slab_bytes(&self) -> usize {
        self.pages.len()
    }

    fn fetch_page(&mut self, page_idx: u32) -> usize {
        self.clock = self.clock.wrapping_add(1);
        for (i, &tag) in self.tags.iter().enumerate() {
            if tag == page_idx {
                self.stamp[i] = self.clock;
                self.hits += 1;
                return i;
            }
        }
        // Evict least-recently-used slot
        let mut lru_slot = 0usize;
        let mut min_stamp = u64::MAX;
        for (i, &st) in self.stamp.iter().enumerate().take(self.slots) {
            if st < min_stamp {
                min_stamp = st;
                lru_slot = i;
            }
        }
        let byte_off = (page_idx as usize) * ROM_PAGE_SIZE;
        let slab_off = lru_slot * ROM_PAGE_SIZE;
        self.reader.read_page(
            byte_off,
            &mut self.pages[slab_off..slab_off + ROM_PAGE_SIZE],
        );
        self.tags[lru_slot] = page_idx;
        self.stamp[lru_slot] = self.clock;
        self.misses += 1;
        lru_slot
    }

    pub fn read_byte(&mut self, offset: usize) -> u8 {
        if offset >= self.rom_len {
            return 0;
        }
        let page_idx = (offset / ROM_PAGE_SIZE) as u32;
        let inner = offset & (ROM_PAGE_SIZE - 1);
        let slot = self.fetch_page(page_idx);
        self.pages[slot * ROM_PAGE_SIZE + inner]
    }

    pub fn read_u16(&mut self, offset: usize) -> u16 {
        let lo = self.read_byte(offset) as u16;
        let hi = self.read_byte(offset + 1) as u16;
        lo | (hi << 8)
    }

    pub fn read_u32(&mut self, offset: usize) -> u32 {
        let b0 = self.read_byte(offset) as u32;
        let b1 = self.read_byte(offset + 1) as u32;
        let b2 = self.read_byte(offset + 2) as u32;
        let b3 = self.read_byte(offset + 3) as u32;
        b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
    }
}

pub enum RomBacking {
    InMemory(Vec<u8>),
    PagedCache(RomPageCache),
}

impl RomBacking {
    pub fn len(&self) -> usize {
        match self {
            Self::InMemory(v) => v.len(),
            Self::PagedCache(c) => c.rom_len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline(always)]
    pub fn read8(&mut self, off: usize) -> u8 {
        match self {
            Self::InMemory(v) => v.get(off).copied().unwrap_or(0),
            Self::PagedCache(c) => c.read_byte(off),
        }
    }

    #[inline(always)]
    pub fn read16(&mut self, off: usize) -> u16 {
        match self {
            Self::InMemory(v) => {
                if off + 1 < v.len() {
                    // SAFETY: `off + 1 < v.len()` verified; little-endian unaligned read compiles to single `lhu`
                    unsafe { core::ptr::read_unaligned(v.as_ptr().add(off) as *const u16) }.to_le()
                } else {
                    ((off >> 1) & 0xFFFF) as u16
                }
            }
            Self::PagedCache(c) => c.read_u16(off),
        }
    }

    #[inline(always)]
    pub fn read32(&mut self, off: usize) -> u32 {
        match self {
            Self::InMemory(v) => {
                if off + 3 < v.len() {
                    // SAFETY: `off + 3 < v.len()` verified; little-endian unaligned read compiles to single `lw`
                    unsafe { core::ptr::read_unaligned(v.as_ptr().add(off) as *const u32) }.to_le()
                } else {
                    let lo = ((off >> 1) & 0xFFFF) as u32;
                    let hi = (((off + 2) >> 1) & 0xFFFF) as u32;
                    lo | (hi << 16)
                }
            }
            Self::PagedCache(c) => c.read_u32(off),
        }
    }
}

/// Direct raw-pointer table handed to native MIPS Allegrex JIT blocks and shared out-of-line
/// memory stubs so loads/stores into ROM, EWRAM, IWRAM, PRAM, VRAM, and OAM execute natively
/// with zero Rust round-trips.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct JitMemMap {
    pub rom_ptr: *const u8, // offset 0
    pub rom_len: u32,       // offset 4
    pub ewram_ptr: *mut u8, // offset 8
    pub iwram_ptr: *mut u8, // offset 12
    /// Bitmask of 1 KB IWRAM pages (`0..32`) that currently hold compiled JIT blocks.
    pub iwram_code_mask: u32, // offset 16
    pub pram_ptr: *mut u8,  // offset 20
    pub vram_ptr: *mut u8,  // offset 24
    pub oam_ptr: *mut u8,   // offset 28
    /// Accumulates 4 KB VRAM dirty pages written natively by JIT VRAM store stubs.
    pub vram_dirty_mask: u32, // offset 32
}

#[derive(Clone, Copy, Default)]
struct DmaChannel {
    sad: u32,
    dad: u32,
    cnt_l: u16,
    cnt_h: u16,
    int_sad: u32,
    int_dad: u32,
    int_count: u32,
}

#[derive(Clone, Copy, Default)]
struct TimerChannel {
    reload: u16,
    counter: u16,
    ctrl: u16,
    sub_cycles: u32,
}

pub struct GbaBus {
    pub rom: RomBacking,
    pub ewram: Vec<u8>,
    pub iwram: Vec<u8>,
    pub pram: [u8; PRAM_SIZE],
    pub vram: Vec<u8>,
    pub oam: [u8; OAM_SIZE],
    pub dirty_vram_mask: u32,
    pub iwram_generation: u32,
    pub iwram_dirty_pages: u32,
    pub flash: Flash1M,
    pub rtc: GpioRtc,
    pub apu: GbaApu,
    pub lcd: ScanlineRegs,
    pub dispstat: u16,
    pub vcount: u16,
    pub keyinput: u16,
    pub keycnt: u16,
    pub ie: u16,
    pub irq_flags: u16,
    pub ime: u16,
    pub halted: bool,
    pub intr_wait_mask: u16,
    pub intr_wait_pc: u32,
    pub intr_wait_sp: u32,
    pub intr_wait_mode: u32,
    pub intr_wait_saved_i: bool,
    pub waitcnt: u16,
    pub postflg: u8,
    siodata32: u32,
    siocnt: u16,
    siodata8: u16,
    rcnt: u16,
    bg2x_latch: i32,
    bg2y_latch: i32,
    bg3x_latch: i32,
    bg3y_latch: i32,
    dma: [DmaChannel; 4],
    timers: [TimerChannel; 4],
    active_timers: u8,
}

impl GbaBus {
    pub fn new(rom: RomBacking) -> Self {
        Self {
            rom,
            ewram: vec![0u8; 256 * 1024],
            iwram: vec![0u8; 32 * 1024],
            pram: [0u8; PRAM_SIZE],
            vram: vec![0u8; VRAM_SIZE],
            oam: [0u8; OAM_SIZE],
            dirty_vram_mask: 0x00FF_FFFF,
            iwram_generation: 0,
            iwram_dirty_pages: 0,
            flash: Flash1M::new(),
            rtc: GpioRtc::new(RtcDateTime::default()),
            apu: GbaApu::new(),
            lcd: ScanlineRegs::default(),
            dispstat: 0,
            vcount: 0,
            keyinput: 0x03FF,
            keycnt: 0,
            ie: 0,
            irq_flags: 0,
            ime: 0,
            halted: false,
            intr_wait_mask: 0,
            intr_wait_pc: 0,
            intr_wait_sp: 0,
            intr_wait_mode: 0,
            intr_wait_saved_i: false,
            waitcnt: 0,
            postflg: 1,
            siodata32: 0,
            siocnt: 0,
            siodata8: 0,
            rcnt: 0x8000,
            bg2x_latch: 0,
            bg2y_latch: 0,
            bg3x_latch: 0,
            bg3y_latch: 0,
            dma: [DmaChannel::default(); 4],
            timers: [TimerChannel::default(); 4],
            active_timers: 0,
        }
    }

    /// Returns a C-ABI memory pointer map for the MIPS Allegrex JIT.
    #[inline(always)]
    pub fn jit_mem_map(&mut self, iwram_code_mask: u32) -> JitMemMap {
        let (rom_ptr, rom_len) = match &self.rom {
            RomBacking::InMemory(v) if v.len() >= 4 => (v.as_ptr(), v.len() as u32),
            _ => (core::ptr::null(), 0),
        };
        JitMemMap {
            rom_ptr,
            rom_len,
            ewram_ptr: self.ewram.as_mut_ptr(),
            iwram_ptr: self.iwram.as_mut_ptr(),
            iwram_code_mask,
            pram_ptr: self.pram.as_mut_ptr(),
            vram_ptr: self.vram.as_mut_ptr(),
            oam_ptr: self.oam.as_mut_ptr(),
            vram_dirty_mask: 0,
        }
    }

    pub fn reset_sio_regs(&mut self) {
        self.siodata32 = 0;
        self.siocnt = 0;
        self.siodata8 = 0;
        self.rcnt = 0x8000;
    }

    pub fn reset_sound_regs(&mut self) {
        self.apu = GbaApu::new();
    }

    pub fn reset_other_io_regs(&mut self) {
        self.lcd = ScanlineRegs::default();
        self.dispstat = 0;
        self.ie = 0;
        self.irq_flags = 0;
        self.ime = 0;
        self.dma = [DmaChannel::default(); 4];
        self.timers = [TimerChannel::default(); 4];
        self.active_timers = 0;
    }

    pub fn reset(&mut self) {
        self.ewram.fill(0);
        self.iwram.fill(0);
        self.pram.fill(0);
        self.vram.fill(0);
        self.oam.fill(0);
        self.dirty_vram_mask = 0x00FF_FFFF;
        self.iwram_dirty_pages = 0;
        self.lcd = ScanlineRegs::default();
        self.dispstat = 0;
        self.vcount = 0;
        self.keyinput = 0x03FF;
        self.ie = 0;
        self.irq_flags = 0;
        self.ime = 0;
        self.halted = false;
        self.intr_wait_mask = 0;
        self.intr_wait_pc = 0;
        self.intr_wait_sp = 0;
        self.intr_wait_mode = 0;
        self.intr_wait_saved_i = false;
        self.dma = [DmaChannel::default(); 4];
        self.timers = [TimerChannel::default(); 4];
        self.active_timers = 0;
    }

    #[inline]
    fn vram_index(addr: u32) -> usize {
        let off = (addr as usize) & 0x1_FFFF;
        if off >= VRAM_SIZE { off - 0x8000 } else { off }
    }

    #[inline]
    fn mark_vram_dirty(&mut self, vram_off: usize) {
        let page = (vram_off >> 12).min(23);
        self.dirty_vram_mask |= 1u32 << page;
    }

    fn read_bios32(&self, addr: u32) -> u32 {
        let off = (addr & 0x3FFC) as usize;
        if (0x18..0x34).contains(&off) {
            BIOS_IRQ_STUB[(off - 0x18) / 4]
        } else {
            0xE129_F000
        }
    }

    /// Fast instruction fetch bypassing RTC GPIO checks for ROM & IWRAM execution.
    #[inline(always)]
    pub fn fetch16(&mut self, addr: u32) -> u16 {
        let a = addr & !1;
        match a >> 24 {
            0x08..=0x0D => self.rom.read16((a as usize) & 0x01FF_FFFF),
            0x03 => {
                let i = (a as usize) & 0x7FFF;
                unsafe { core::ptr::read_unaligned(self.iwram.as_ptr().add(i) as *const u16) }
                    .to_le()
            }
            0x02 => {
                let i = (a as usize) & 0x3_FFFF;
                unsafe { core::ptr::read_unaligned(self.ewram.as_ptr().add(i) as *const u16) }
                    .to_le()
            }
            _ => self.read16(a),
        }
    }

    #[inline(always)]
    pub fn fetch32(&mut self, addr: u32) -> u32 {
        let a = addr & !3;
        match a >> 24 {
            0x08..=0x0D => self.rom.read32((a as usize) & 0x01FF_FFFF),
            0x03 => {
                let i = (a as usize) & 0x7FFF;
                unsafe { core::ptr::read_unaligned(self.iwram.as_ptr().add(i) as *const u32) }
                    .to_le()
            }
            0x02 => {
                let i = (a as usize) & 0x3_FFFF;
                unsafe { core::ptr::read_unaligned(self.ewram.as_ptr().add(i) as *const u32) }
                    .to_le()
            }
            0x00 => self.read_bios32(a),
            _ => self.read32(a),
        }
    }

    #[inline(always)]
    pub fn read8(&mut self, addr: u32) -> u8 {
        match addr >> 24 {
            0x00 => {
                let w = self.read_bios32(addr);
                (w >> ((addr & 3) * 8)) as u8
            }
            0x02 => self.ewram[(addr as usize) & 0x3_FFFF],
            0x03 => self.iwram[(addr as usize) & 0x7FFF],
            0x04 => {
                let hw = self.read_io16(addr & !1);
                if (addr & 1) == 0 {
                    hw as u8
                } else {
                    (hw >> 8) as u8
                }
            }
            0x05 => self.pram[(addr as usize) & 0x3FF],
            0x06 => self.vram[Self::vram_index(addr)],
            0x07 => self.oam[(addr as usize) & 0x3FF],
            0x08..=0x0D => {
                let off = (addr as usize) & 0x01FF_FFFF;
                if (0xC4..0xCA).contains(&off) && self.rtc.is_readable() {
                    let v = self.rtc.read_register(addr & !1);
                    return if (addr & 1) == 0 {
                        v as u8
                    } else {
                        (v >> 8) as u8
                    };
                }
                self.rom.read8(off)
            }
            0x0E | 0x0F => self.flash.read((addr & 0xFFFF) as u16),
            _ => 0,
        }
    }

    #[inline(always)]
    pub fn read16(&mut self, addr: u32) -> u16 {
        let a = addr & !1;
        match a >> 24 {
            0x00 => {
                let w = self.read_bios32(a);
                (w >> ((a & 2) * 8)) as u16
            }
            0x02 => {
                let i = (a as usize) & 0x3_FFFF;
                unsafe { core::ptr::read_unaligned(self.ewram.as_ptr().add(i) as *const u16) }
                    .to_le()
            }
            0x03 => {
                let i = (a as usize) & 0x7FFF;
                unsafe { core::ptr::read_unaligned(self.iwram.as_ptr().add(i) as *const u16) }
                    .to_le()
            }
            0x04 => self.read_io16(a),
            0x05 => {
                let i = (a as usize) & 0x3FF;
                unsafe { core::ptr::read_unaligned(self.pram.as_ptr().add(i) as *const u16) }
                    .to_le()
            }
            0x06 => {
                let i = Self::vram_index(a);
                unsafe { core::ptr::read_unaligned(self.vram.as_ptr().add(i) as *const u16) }
                    .to_le()
            }
            0x07 => {
                let i = (a as usize) & 0x3FF;
                unsafe { core::ptr::read_unaligned(self.oam.as_ptr().add(i) as *const u16) }.to_le()
            }
            0x08..=0x0D => {
                let off = (a as usize) & 0x01FF_FFFF;
                if off < 0xCA && matches!(off, 0xC4 | 0xC6 | 0xC8) && self.rtc.is_readable() {
                    return self.rtc.read_register(a);
                }
                self.rom.read16(off)
            }
            0x0E | 0x0F => {
                let b = self.flash.read((a & 0xFFFF) as u16) as u16;
                b | (b << 8)
            }
            _ => 0,
        }
    }

    #[inline(always)]
    pub fn read32(&mut self, addr: u32) -> u32 {
        let a = addr & !3;
        match a >> 24 {
            0x00 => self.read_bios32(a),
            0x02 => {
                let i = (a as usize) & 0x3_FFFF;
                unsafe { core::ptr::read_unaligned(self.ewram.as_ptr().add(i) as *const u32) }
                    .to_le()
            }
            0x03 => {
                let i = (a as usize) & 0x7FFF;
                unsafe { core::ptr::read_unaligned(self.iwram.as_ptr().add(i) as *const u32) }
                    .to_le()
            }
            0x04 => {
                let lo = self.read_io16(a) as u32;
                let hi = self.read_io16(a + 2) as u32;
                lo | (hi << 16)
            }
            0x05 => {
                let i = (a as usize) & 0x3FF;
                unsafe { core::ptr::read_unaligned(self.pram.as_ptr().add(i) as *const u32) }
                    .to_le()
            }
            0x06 => {
                let i = Self::vram_index(a);
                unsafe { core::ptr::read_unaligned(self.vram.as_ptr().add(i) as *const u32) }
                    .to_le()
            }
            0x07 => {
                let i = (a as usize) & 0x3FF;
                unsafe { core::ptr::read_unaligned(self.oam.as_ptr().add(i) as *const u32) }.to_le()
            }
            0x08..=0x0D => self.rom.read32((a as usize) & 0x01FF_FFFF),
            0x0E | 0x0F => {
                let b = self.flash.read((a & 0xFFFF) as u16) as u32;
                b * 0x0101_0101
            }
            _ => 0,
        }
    }

    pub fn write8(&mut self, addr: u32, val: u8) {
        match addr >> 24 {
            0x02 => self.ewram[(addr as usize) & 0x3_FFFF] = val,
            0x03 => {
                let i = (addr as usize) & 0x7FFF;
                self.iwram[i] = val;
                self.iwram_generation = self.iwram_generation.wrapping_add(1);
                self.iwram_dirty_pages |= 1u32 << (i >> 10);
            }
            0x04 => {
                let reg = addr & 0xFFFF;
                match reg {
                    0x0301 => {
                        if (self.ie & self.irq_flags) == 0 {
                            self.halted = true;
                        }
                        return;
                    }
                    0x0300 => {
                        self.postflg = val;
                        return;
                    }
                    // Write-1-to-clear REG_IF must only clear the addressed byte!
                    0x0202 => {
                        self.irq_flags &= !(val as u16);
                        return;
                    }
                    0x0203 => {
                        self.irq_flags &= !((val as u16) << 8);
                        return;
                    }
                    // Byte writes to SOUNDCNT_H must not accidentally re-trigger FIFO resets
                    0x0082 => {
                        self.apu.soundcnt_h = (self.apu.soundcnt_h & 0xFF00) | (val as u16);
                        return;
                    }
                    0x0083 => {
                        let next = (self.apu.soundcnt_h & 0x00FF) | ((val as u16) << 8);
                        self.write_io16(0x0082, next);
                        return;
                    }
                    _ => {}
                }
                let a = addr & !1;
                let cur = self.peek_io16_for_byte_write(a);
                let next = if (addr & 1) == 0 {
                    (cur & 0xFF00) | (val as u16)
                } else {
                    (cur & 0x00FF) | ((val as u16) << 8)
                };
                self.write_io16(a, next);
            }
            0x05 => {
                // GBA hardware mirrors 8-bit writes to PRAM across both bytes of the halfword
                let i = (addr as usize) & 0x3FE;
                self.pram[i] = val;
                self.pram[i + 1] = val;
            }
            0x06 => {
                // GBA mirrors 8-bit writes to BG VRAM (up to 0x10000 in tile modes, 0x14000 in bitmap modes)
                let i = Self::vram_index(addr) & !1;
                let limit = if (self.lcd.dispcnt & 7) >= 3 {
                    0x14000
                } else {
                    0x10000
                };
                if i < limit {
                    self.vram[i] = val;
                    self.vram[i + 1] = val;
                    self.mark_vram_dirty(i);
                }
            }
            0x08..=0x0D => {
                let off = (addr as usize) & 0x01FF_FFFF;
                if matches!(off, 0xC4..=0xC9) {
                    self.rtc.write_register(addr & !1, val as u16);
                }
            }
            0x0E | 0x0F => self.flash.write((addr & 0xFFFF) as u16, val),
            _ => {}
        }
    }

    pub fn write16(&mut self, addr: u32, val: u16) {
        let a = addr & !1;
        match a >> 24 {
            0x02 => {
                let i = (a as usize) & 0x3_FFFF;
                let b = val.to_le_bytes();
                self.ewram[i] = b[0];
                self.ewram[i + 1] = b[1];
            }
            0x03 => {
                let i = (a as usize) & 0x7FFF;
                let b = val.to_le_bytes();
                self.iwram[i] = b[0];
                self.iwram[i + 1] = b[1];
                self.iwram_generation = self.iwram_generation.wrapping_add(1);
                self.iwram_dirty_pages |= 1u32 << (i >> 10);
            }
            0x04 => self.write_io16(a, val),
            0x05 => {
                let i = (a as usize) & 0x3FF;
                let b = val.to_le_bytes();
                self.pram[i] = b[0];
                self.pram[i + 1] = b[1];
            }
            0x06 => {
                let i = Self::vram_index(a);
                let b = val.to_le_bytes();
                self.vram[i] = b[0];
                self.vram[i + 1] = b[1];
                self.mark_vram_dirty(i);
            }
            0x07 => {
                let i = (a as usize) & 0x3FF;
                let b = val.to_le_bytes();
                self.oam[i] = b[0];
                self.oam[i + 1] = b[1];
            }
            0x08..=0x0D => {
                let off = (a as usize) & 0x01FF_FFFF;
                if matches!(off, 0xC4 | 0xC6 | 0xC8) {
                    self.rtc.write_register(a, val);
                }
            }
            0x0E | 0x0F => self.flash.write((a & 0xFFFF) as u16, val as u8),
            _ => {}
        }
    }

    pub fn write32(&mut self, addr: u32, val: u32) {
        let a = addr & !3;
        match a >> 24 {
            0x02 => {
                let i = (a as usize) & 0x3_FFFF;
                self.ewram[i..i + 4].copy_from_slice(&val.to_le_bytes());
            }
            0x03 => {
                let i = (a as usize) & 0x7FFF;
                self.iwram[i..i + 4].copy_from_slice(&val.to_le_bytes());
                self.iwram_generation = self.iwram_generation.wrapping_add(1);
                self.iwram_dirty_pages |= 1u32 << (i >> 10);
            }
            0x04 => match a & 0xFFFF {
                0x00A0 => self.apu.push_fifo_a(val),
                0x00A4 => self.apu.push_fifo_b(val),
                0x00B0 => self.dma[0].sad = val & 0x07FF_FFFF,
                0x00B4 => self.dma[0].dad = val & 0x07FF_FFFF,
                0x00BC => self.dma[1].sad = val & 0x0FFF_FFFF,
                0x00C0 => self.dma[1].dad = val & 0x07FF_FFFF,
                0x00C8 => self.dma[2].sad = val & 0x0FFF_FFFF,
                0x00CC => self.dma[2].dad = val & 0x07FF_FFFF,
                0x00D4 => self.dma[3].sad = val & 0x0FFF_FFFF,
                0x00D8 => self.dma[3].dad = val & 0x0FFF_FFFF,
                0x0028 => {
                    let s = ((val << 4) as i32) >> 4;
                    self.bg2x_latch = s;
                    self.lcd.bg2x = s;
                }
                0x002C => {
                    let s = ((val << 4) as i32) >> 4;
                    self.bg2y_latch = s;
                    self.lcd.bg2y = s;
                }
                0x0038 => {
                    let s = ((val << 4) as i32) >> 4;
                    self.bg3x_latch = s;
                    self.lcd.bg3x = s;
                }
                0x003C => {
                    let s = ((val << 4) as i32) >> 4;
                    self.bg3y_latch = s;
                    self.lcd.bg3y = s;
                }
                _ => {
                    self.write_io16(a, val as u16);
                    self.write_io16(a + 2, (val >> 16) as u16);
                }
            },
            0x05 => {
                let i = (a as usize) & 0x3FF;
                self.pram[i..i + 4].copy_from_slice(&val.to_le_bytes());
            }
            0x06 => {
                let i = Self::vram_index(a);
                self.vram[i..i + 4].copy_from_slice(&val.to_le_bytes());
                self.mark_vram_dirty(i);
            }
            0x07 => {
                let i = (a as usize) & 0x3FF;
                self.oam[i..i + 4].copy_from_slice(&val.to_le_bytes());
            }
            0x0E | 0x0F => self.flash.write((a & 0xFFFF) as u16, val as u8),
            _ => {}
        }
    }

    /// Internal full register shadow read used ONLY for 8-bit read-modify-write so byte
    /// writes to write-only GBA I/O registers (`WIN0H`, `BGxHOFS`, `BLDY`, etc.) never clobber
    /// the sibling byte.
    fn peek_io16_for_byte_write(&self, addr: u32) -> u16 {
        match addr & 0xFFFF {
            0x0010 => self.lcd.bghofs[0],
            0x0012 => self.lcd.bgvofs[0],
            0x0014 => self.lcd.bghofs[1],
            0x0016 => self.lcd.bgvofs[1],
            0x0018 => self.lcd.bghofs[2],
            0x001A => self.lcd.bgvofs[2],
            0x001C => self.lcd.bghofs[3],
            0x001E => self.lcd.bgvofs[3],
            0x0020 => self.lcd.bg2pa as u16,
            0x0022 => self.lcd.bg2pb as u16,
            0x0024 => self.lcd.bg2pc as u16,
            0x0026 => self.lcd.bg2pd as u16,
            0x0028 => self.bg2x_latch as u16,
            0x002A => ((self.bg2x_latch as u32) >> 16) as u16,
            0x002C => self.bg2y_latch as u16,
            0x002E => ((self.bg2y_latch as u32) >> 16) as u16,
            0x0030 => self.lcd.bg3pa as u16,
            0x0032 => self.lcd.bg3pb as u16,
            0x0034 => self.lcd.bg3pc as u16,
            0x0036 => self.lcd.bg3pd as u16,
            0x0038 => self.bg3x_latch as u16,
            0x003A => ((self.bg3x_latch as u32) >> 16) as u16,
            0x003C => self.bg3y_latch as u16,
            0x003E => ((self.bg3y_latch as u32) >> 16) as u16,
            0x0040 => self.lcd.win0h,
            0x0042 => self.lcd.win1h,
            0x0044 => self.lcd.win0v,
            0x0046 => self.lcd.win1v,
            0x004C => self.lcd.mosaic,
            0x0054 => self.lcd.bldy,
            0x00B8 => self.dma[0].cnt_l,
            0x00C4 => self.dma[1].cnt_l,
            0x00D0 => self.dma[2].cnt_l,
            0x00DC => self.dma[3].cnt_l,
            0x0100 => self.timers[0].reload,
            0x0104 => self.timers[1].reload,
            0x0108 => self.timers[2].reload,
            0x010C => self.timers[3].reload,
            _ => self.read_io16(addr),
        }
    }

    fn read_io16(&self, addr: u32) -> u16 {
        match addr & 0xFFFF {
            0x0000 => self.lcd.dispcnt,
            0x0004 => self.dispstat,
            0x0006 => self.vcount,
            0x0008 => self.lcd.bgcnt[0],
            0x000A => self.lcd.bgcnt[1],
            0x000C => self.lcd.bgcnt[2],
            0x000E => self.lcd.bgcnt[3],
            0x0048 => self.lcd.winin,
            0x004A => self.lcd.winout,
            0x0050 => self.lcd.bldcnt,
            0x0052 => self.lcd.bldalpha,
            0x0080 => self.apu.soundcnt_l,
            0x0082 => self.apu.soundcnt_h,
            0x0084 => self.apu.soundcnt_x_with_status(),
            0x00BA => self.dma[0].cnt_h,
            0x00C6 => self.dma[1].cnt_h,
            0x00D2 => self.dma[2].cnt_h,
            0x00DE => self.dma[3].cnt_h,
            0x0100 => self.timers[0].counter,
            0x0102 => self.timers[0].ctrl,
            0x0104 => self.timers[1].counter,
            0x0106 => self.timers[1].ctrl,
            0x0108 => self.timers[2].counter,
            0x010A => self.timers[2].ctrl,
            0x010C => self.timers[3].counter,
            0x010E => self.timers[3].ctrl,
            0x0120 => self.siodata32 as u16,
            0x0122 => (self.siodata32 >> 16) as u16,
            0x0128 => self.siocnt,
            0x012A => self.siodata8,
            0x0130 => self.keyinput,
            0x0132 => self.keycnt,
            0x0134 => self.rcnt,
            0x0200 => self.ie,
            0x0202 => self.irq_flags,
            0x0204 => self.waitcnt,
            0x0208 => self.ime,
            0x0300 => self.postflg as u16,
            _ => 0,
        }
    }

    fn write_io16(&mut self, addr: u32, val: u16) {
        match addr & 0xFFFF {
            0x0000 => self.lcd.dispcnt = val,
            0x0004 => self.dispstat = (self.dispstat & 0x0007) | (val & 0xFFF8),
            0x0008 => self.lcd.bgcnt[0] = val,
            0x000A => self.lcd.bgcnt[1] = val,
            0x000C => self.lcd.bgcnt[2] = val,
            0x000E => self.lcd.bgcnt[3] = val,
            0x0010 => self.lcd.bghofs[0] = val & 0x01FF,
            0x0012 => self.lcd.bgvofs[0] = val & 0x01FF,
            0x0014 => self.lcd.bghofs[1] = val & 0x01FF,
            0x0016 => self.lcd.bgvofs[1] = val & 0x01FF,
            0x0018 => self.lcd.bghofs[2] = val & 0x01FF,
            0x001A => self.lcd.bgvofs[2] = val & 0x01FF,
            0x001C => self.lcd.bghofs[3] = val & 0x01FF,
            0x001E => self.lcd.bgvofs[3] = val & 0x01FF,
            0x0020 => self.lcd.bg2pa = val as i16,
            0x0022 => self.lcd.bg2pb = val as i16,
            0x0024 => self.lcd.bg2pc = val as i16,
            0x0026 => self.lcd.bg2pd = val as i16,
            0x0028 => {
                self.bg2x_latch = (self.bg2x_latch & !0xFFFF) | (val as i32);
                self.lcd.bg2x = self.bg2x_latch;
            }
            0x002A => {
                let raw = ((val as u32) << 16) | ((self.bg2x_latch as u32) & 0xFFFF);
                self.bg2x_latch = ((raw << 4) as i32) >> 4;
                self.lcd.bg2x = self.bg2x_latch;
            }
            0x002C => {
                self.bg2y_latch = (self.bg2y_latch & !0xFFFF) | (val as i32);
                self.lcd.bg2y = self.bg2y_latch;
            }
            0x002E => {
                let raw = ((val as u32) << 16) | ((self.bg2y_latch as u32) & 0xFFFF);
                self.bg2y_latch = ((raw << 4) as i32) >> 4;
                self.lcd.bg2y = self.bg2y_latch;
            }
            0x0030 => self.lcd.bg3pa = val as i16,
            0x0032 => self.lcd.bg3pb = val as i16,
            0x0034 => self.lcd.bg3pc = val as i16,
            0x0036 => self.lcd.bg3pd = val as i16,
            0x0038 => {
                self.bg3x_latch = (self.bg3x_latch & !0xFFFF) | (val as i32);
                self.lcd.bg3x = self.bg3x_latch;
            }
            0x003A => {
                let raw = ((val as u32) << 16) | ((self.bg3x_latch as u32) & 0xFFFF);
                self.bg3x_latch = ((raw << 4) as i32) >> 4;
                self.lcd.bg3x = self.bg3x_latch;
            }
            0x003C => {
                self.bg3y_latch = (self.bg3y_latch & !0xFFFF) | (val as i32);
                self.lcd.bg3y = self.bg3y_latch;
            }
            0x003E => {
                let raw = ((val as u32) << 16) | ((self.bg3y_latch as u32) & 0xFFFF);
                self.bg3y_latch = ((raw << 4) as i32) >> 4;
                self.lcd.bg3y = self.bg3y_latch;
            }
            0x0040 => self.lcd.win0h = val,
            0x0042 => self.lcd.win1h = val,
            0x0044 => self.lcd.win0v = val,
            0x0046 => self.lcd.win1v = val,
            0x0048 => self.lcd.winin = val,
            0x004A => self.lcd.winout = val,
            0x004C => self.lcd.mosaic = val,
            0x0050 => self.lcd.bldcnt = val,
            0x0052 => self.lcd.bldalpha = val,
            0x0054 => self.lcd.bldy = val,
            0x0062 => self.apu.write_sq_cnt_h(0, val),
            0x0064 => self.apu.write_sq_cnt_x(0, val),
            0x0068 => self.apu.write_sq_cnt_h(1, val),
            0x006C => self.apu.write_sq_cnt_x(1, val),
            0x0078 => self.apu.write_noise_cnt_l(val),
            0x007C => self.apu.write_noise_cnt_h(val),
            0x0080 => self.apu.soundcnt_l = val,
            0x0082 => {
                self.apu.soundcnt_h = val;
                if (val & (1 << 11)) != 0 {
                    self.apu.reset_fifo_a();
                }
                if (val & (1 << 15)) != 0 {
                    self.apu.reset_fifo_b();
                }
            }
            0x0084 => self.apu.soundcnt_x = (self.apu.soundcnt_x & 0x000F) | (val & 0x0080),
            0x00B0 => self.dma[0].sad = (self.dma[0].sad & 0xFFFF_0000) | (val as u32),
            0x00B2 => {
                self.dma[0].sad = ((self.dma[0].sad & 0xFFFF) | ((val as u32) << 16)) & 0x07FF_FFFF
            }
            0x00B4 => self.dma[0].dad = (self.dma[0].dad & 0xFFFF_0000) | (val as u32),
            0x00B6 => {
                self.dma[0].dad = ((self.dma[0].dad & 0xFFFF) | ((val as u32) << 16)) & 0x07FF_FFFF
            }
            0x00B8 => self.dma[0].cnt_l = val,
            0x00BA => self.write_dma_cnt_h(0, val),
            0x00BC => self.dma[1].sad = (self.dma[1].sad & 0xFFFF_0000) | (val as u32),
            0x00BE => {
                self.dma[1].sad = ((self.dma[1].sad & 0xFFFF) | ((val as u32) << 16)) & 0x0FFF_FFFF
            }
            0x00C0 => self.dma[1].dad = (self.dma[1].dad & 0xFFFF_0000) | (val as u32),
            0x00C2 => {
                self.dma[1].dad = ((self.dma[1].dad & 0xFFFF) | ((val as u32) << 16)) & 0x07FF_FFFF
            }
            0x00C4 => self.dma[1].cnt_l = val,
            0x00C6 => self.write_dma_cnt_h(1, val),
            0x00C8 => self.dma[2].sad = (self.dma[2].sad & 0xFFFF_0000) | (val as u32),
            0x00CA => {
                self.dma[2].sad = ((self.dma[2].sad & 0xFFFF) | ((val as u32) << 16)) & 0x0FFF_FFFF
            }
            0x00CC => self.dma[2].dad = (self.dma[2].dad & 0xFFFF_0000) | (val as u32),
            0x00CE => {
                self.dma[2].dad = ((self.dma[2].dad & 0xFFFF) | ((val as u32) << 16)) & 0x07FF_FFFF
            }
            0x00D0 => self.dma[2].cnt_l = val,
            0x00D2 => self.write_dma_cnt_h(2, val),
            0x00D4 => self.dma[3].sad = (self.dma[3].sad & 0xFFFF_0000) | (val as u32),
            0x00D6 => {
                self.dma[3].sad = ((self.dma[3].sad & 0xFFFF) | ((val as u32) << 16)) & 0x0FFF_FFFF
            }
            0x00D8 => self.dma[3].dad = (self.dma[3].dad & 0xFFFF_0000) | (val as u32),
            0x00DA => {
                self.dma[3].dad = ((self.dma[3].dad & 0xFFFF) | ((val as u32) << 16)) & 0x0FFF_FFFF
            }
            0x00DC => self.dma[3].cnt_l = val,
            0x00DE => self.write_dma_cnt_h(3, val),
            0x0100 => self.timers[0].reload = val,
            0x0102 => self.write_timer_ctrl(0, val),
            0x0104 => self.timers[1].reload = val,
            0x0106 => self.write_timer_ctrl(1, val),
            0x0108 => self.timers[2].reload = val,
            0x010A => self.write_timer_ctrl(2, val),
            0x010C => self.timers[3].reload = val,
            0x010E => self.write_timer_ctrl(3, val),
            0x0120 => self.siodata32 = (self.siodata32 & 0xFFFF_0000) | (val as u32),
            0x0122 => self.siodata32 = (self.siodata32 & 0xFFFF) | ((val as u32) << 16),
            0x0128 => {
                // Auto-clear Start/Busy bit 7 when no link cable is connected
                self.siocnt = val & !0x0080;
                if (val & 0x4080) == 0x4080 {
                    self.raise_irq(1 << 7); // IRQ_SERIAL
                }
            }
            0x012A => self.siodata8 = val,
            0x0132 => self.keycnt = val,
            0x0134 => self.rcnt = val,
            0x0200 => self.ie = val,
            0x0202 => self.irq_flags &= !val, // write-1-to-clear
            0x0204 => self.waitcnt = val,
            0x0208 => self.ime = val & 1,
            0x0300 => {
                self.postflg = val as u8;
                if (val >> 8) != 0 && (self.ie & self.irq_flags) == 0 {
                    self.halted = true;
                }
            }
            _ => {}
        }
    }

    fn write_dma_cnt_h(&mut self, ch: usize, val: u16) {
        let was_enabled = (self.dma[ch].cnt_h & 0x8000) != 0;
        let now_enabled = (val & 0x8000) != 0;
        self.dma[ch].cnt_h = val;

        if !was_enabled && now_enabled {
            self.dma[ch].int_sad = self.dma[ch].sad;
            self.dma[ch].int_dad = self.dma[ch].dad;
            let raw_cnt = self.dma[ch].cnt_l as u32;
            self.dma[ch].int_count = if raw_cnt == 0 {
                if ch == 3 { 0x1_0000 } else { 0x4000 }
            } else {
                raw_cnt
            };
            let timing = (val >> 12) & 3;
            if timing == 0 {
                self.execute_dma(ch, false);
            }
        }
    }

    fn execute_dma(&mut self, ch: usize, is_fifo: bool) {
        let ctrl = self.dma[ch].cnt_h;
        if (ctrl & 0x8000) == 0 {
            return;
        }
        let word_32 = is_fifo || (ctrl & 0x0400) != 0;
        let step = if word_32 { 4u32 } else { 2u32 };
        let count = if is_fifo { 4 } else { self.dma[ch].int_count };
        let dst_mode = if is_fifo { 2 } else { (ctrl >> 5) & 3 };
        let src_mode = (ctrl >> 7) & 3;

        let mut sad = self.dma[ch].int_sad;
        let mut dad = self.dma[ch].int_dad;

        // Bulk fast path for contiguous linear DMA copies (e.g. VRAM/PRAM/OAM/EWRAM/IWRAM
        // uploads & fills in Pokemon Unbound, eliminating tens of thousands of per-word matches).
        let byte_len = (count as usize).saturating_mul(step as usize);
        let handled_bulk = if !is_fifo && count >= 8 && (dst_mode == 0 || dst_mode == 3) {
            let align_mask = step - 1;
            let s_addr = sad & !align_mask;
            let d_addr = dad & !align_mask;
            if src_mode == 0 {
                // Contiguous copy: src_region -> dst_region (no wraparound & no self-overlap)
                let src_slice: Option<&[u8]> = match s_addr >> 24 {
                    0x02 => {
                        let off = (s_addr as usize) & 0x3_FFFF;
                        (off + byte_len <= self.ewram.len())
                            .then(|| &self.ewram[off..off + byte_len])
                    }
                    0x03 => {
                        let off = (s_addr as usize) & 0x7FFF;
                        (off + byte_len <= self.iwram.len())
                            .then(|| &self.iwram[off..off + byte_len])
                    }
                    0x08..=0x0D => {
                        let off = (s_addr as usize) & 0x01FF_FFFF;
                        match &self.rom {
                            RomBacking::InMemory(v)
                                if off + byte_len <= v.len()
                                    && !(off < 0xCA && self.rtc.is_readable()) =>
                            {
                                Some(&v[off..off + byte_len])
                            }
                            _ => None,
                        }
                    }
                    _ => None,
                };
                if let Some(src_bytes) = src_slice {
                    let s_ptr = src_bytes.as_ptr();
                    let s_reg = s_addr >> 24;
                    let d_reg = d_addr >> 24;
                    let mut ok = false;
                    if s_reg != d_reg {
                        match d_reg {
                            0x02 => {
                                let off = (d_addr as usize) & 0x3_FFFF;
                                if off + byte_len <= self.ewram.len() {
                                    unsafe {
                                        copy_bytes_fast(
                                            self.ewram.as_mut_ptr().add(off),
                                            s_ptr,
                                            byte_len,
                                        );
                                    }
                                    ok = true;
                                }
                            }
                            0x03 => {
                                let off = (d_addr as usize) & 0x7FFF;
                                if off + byte_len <= self.iwram.len() {
                                    unsafe {
                                        copy_bytes_fast(
                                            self.iwram.as_mut_ptr().add(off),
                                            s_ptr,
                                            byte_len,
                                        );
                                    }
                                    let p0 = off >> 10;
                                    let p1 = (off + byte_len - 1) >> 10;
                                    for p in p0..=p1 {
                                        self.iwram_dirty_pages |= 1u32 << (p & 31);
                                    }
                                    self.iwram_generation = self.iwram_generation.wrapping_add(1);
                                    ok = true;
                                }
                            }
                            0x05 => {
                                let off = (d_addr as usize) & 0x3FF;
                                if off + byte_len <= self.pram.len() {
                                    unsafe {
                                        copy_bytes_fast(
                                            self.pram.as_mut_ptr().add(off),
                                            s_ptr,
                                            byte_len,
                                        );
                                    }
                                    ok = true;
                                }
                            }
                            0x06 => {
                                let off = Self::vram_index(d_addr);
                                if off + byte_len <= self.vram.len() {
                                    unsafe {
                                        copy_bytes_fast(
                                            self.vram.as_mut_ptr().add(off),
                                            s_ptr,
                                            byte_len,
                                        );
                                    }
                                    let p0 = (off >> 12).min(23);
                                    let p1 = ((off + byte_len - 1) >> 12).min(23);
                                    for p in p0..=p1 {
                                        self.dirty_vram_mask |= 1u32 << p;
                                    }
                                    ok = true;
                                }
                            }
                            0x07 => {
                                let off = (d_addr as usize) & 0x3FF;
                                if off + byte_len <= self.oam.len() {
                                    unsafe {
                                        copy_bytes_fast(
                                            self.oam.as_mut_ptr().add(off),
                                            s_ptr,
                                            byte_len,
                                        );
                                    }
                                    ok = true;
                                }
                            }
                            _ => {}
                        }
                    }
                    if ok {
                        sad = sad.wrapping_add(byte_len as u32);
                        dad = dad.wrapping_add(byte_len as u32);
                    }
                    ok
                } else {
                    false
                }
            } else if src_mode == 2 {
                // Fast fixed-source fill (DmaFill16 / DmaFill32 — ANY 32-bit pattern or zero!)
                let fill_val = if word_32 {
                    self.read32(s_addr)
                } else {
                    let h = self.read16(s_addr) as u32;
                    h | (h << 16)
                };
                if (byte_len & 3) == 0 && (d_addr & 3) == 0 {
                    let mut ok = false;
                    match d_addr >> 24 {
                        0x02 => {
                            let off = (d_addr as usize) & 0x3_FFFF;
                            if off + byte_len <= self.ewram.len() {
                                fill_bytes_u32_pattern(
                                    &mut self.ewram[off..off + byte_len],
                                    fill_val,
                                );
                                ok = true;
                            }
                        }
                        0x03 => {
                            let off = (d_addr as usize) & 0x7FFF;
                            if off + byte_len <= self.iwram.len() {
                                fill_bytes_u32_pattern(
                                    &mut self.iwram[off..off + byte_len],
                                    fill_val,
                                );
                                let p0 = off >> 10;
                                let p1 = (off + byte_len - 1) >> 10;
                                for p in p0..=p1 {
                                    self.iwram_dirty_pages |= 1u32 << (p & 31);
                                }
                                self.iwram_generation = self.iwram_generation.wrapping_add(1);
                                ok = true;
                            }
                        }
                        0x05 => {
                            let off = (d_addr as usize) & 0x3FF;
                            if off + byte_len <= self.pram.len() {
                                fill_bytes_u32_pattern(
                                    &mut self.pram[off..off + byte_len],
                                    fill_val,
                                );
                                ok = true;
                            }
                        }
                        0x06 => {
                            let off = Self::vram_index(d_addr);
                            if off + byte_len <= self.vram.len() {
                                fill_bytes_u32_pattern(
                                    &mut self.vram[off..off + byte_len],
                                    fill_val,
                                );
                                let p0 = (off >> 12).min(23);
                                let p1 = ((off + byte_len - 1) >> 12).min(23);
                                for p in p0..=p1 {
                                    self.dirty_vram_mask |= 1u32 << p;
                                }
                                ok = true;
                            }
                        }
                        0x07 => {
                            let off = (d_addr as usize) & 0x3FF;
                            if off + byte_len <= self.oam.len() {
                                fill_bytes_u32_pattern(
                                    &mut self.oam[off..off + byte_len],
                                    fill_val,
                                );
                                ok = true;
                            }
                        }
                        _ => {}
                    }
                    if ok {
                        dad = dad.wrapping_add(byte_len as u32);
                    }
                    ok
                } else {
                    false
                }
            } else {
                false
            }
        } else {
            false
        };

        if !handled_bulk {
            for _ in 0..count {
                if word_32 {
                    let v = self.read32(sad);
                    self.write32(dad, v);
                } else {
                    let v = self.read16(sad);
                    self.write16(dad, v);
                }
                match src_mode {
                    0 => sad = sad.wrapping_add(step),
                    1 => sad = sad.wrapping_sub(step),
                    _ => {}
                }
                match dst_mode {
                    0 | 3 => dad = dad.wrapping_add(step),
                    1 => dad = dad.wrapping_sub(step),
                    _ => {}
                }
            }
        }

        self.dma[ch].int_sad = sad;
        if dst_mode == 3 {
            self.dma[ch].int_dad = self.dma[ch].dad;
        } else {
            self.dma[ch].int_dad = dad;
        }

        if (ctrl & 0x4000) != 0 {
            self.raise_irq(IRQ_DMA0 << ch);
        }

        let repeat = (ctrl & 0x0200) != 0;
        let timing = (ctrl >> 12) & 3;
        if !repeat || timing == 0 {
            self.dma[ch].cnt_h &= !0x8000;
        } else {
            let raw_cnt = self.dma[ch].cnt_l as u32;
            self.dma[ch].int_count = if raw_cnt == 0 {
                if ch == 3 { 0x1_0000 } else { 0x4000 }
            } else {
                raw_cnt
            };
        }
    }

    pub fn run_vblank_dmas(&mut self) {
        self.lcd.bg2x = self.bg2x_latch;
        self.lcd.bg2y = self.bg2y_latch;
        self.lcd.bg3x = self.bg3x_latch;
        self.lcd.bg3y = self.bg3y_latch;
        for ch in 0..4 {
            if (self.dma[ch].cnt_h & 0x8000) != 0 && ((self.dma[ch].cnt_h >> 12) & 3) == 1 {
                self.execute_dma(ch, false);
            }
        }
    }

    pub fn run_hblank_dmas(&mut self) {
        self.lcd.bg2x = self.lcd.bg2x.wrapping_add(self.lcd.bg2pb as i32);
        self.lcd.bg2y = self.lcd.bg2y.wrapping_add(self.lcd.bg2pd as i32);
        self.lcd.bg3x = self.lcd.bg3x.wrapping_add(self.lcd.bg3pb as i32);
        self.lcd.bg3y = self.lcd.bg3y.wrapping_add(self.lcd.bg3pd as i32);
        for ch in 0..4 {
            if (self.dma[ch].cnt_h & 0x8000) != 0 && ((self.dma[ch].cnt_h >> 12) & 3) == 2 {
                self.execute_dma(ch, false);
            }
        }
    }

    fn write_timer_ctrl(&mut self, ch: usize, val: u16) {
        let was_en = (self.timers[ch].ctrl & 0x0080) != 0;
        let now_en = (val & 0x0080) != 0;
        self.timers[ch].ctrl = val;
        if now_en {
            self.active_timers |= 1 << ch;
        } else {
            self.active_timers &= !(1 << ch);
        }
        if !was_en && now_en {
            self.timers[ch].counter = self.timers[ch].reload;
            self.timers[ch].sub_cycles = 0;
        }
    }

    /// Returns the exact number of GBA cycles until the earliest active non-cascade timer
    /// overflows (or `u32::MAX` if no free-running timer is active).
    #[inline(always)]
    pub fn cycles_until_next_timer_overflow(&self) -> u32 {
        if self.active_timers == 0 {
            return u32::MAX;
        }
        const PRESCALER_SHIFTS: [u32; 4] = [0, 6, 8, 10];
        let mut min_cyc = u32::MAX;
        for ch in 0..4 {
            if (self.active_timers & (1 << ch)) == 0 {
                continue;
            }
            let ctrl = self.timers[ch].ctrl;
            if ch > 0 && (ctrl & 0x0004) != 0 {
                continue; // cascade timer depends on ch - 1 overflow
            }
            let ticks_left = 0x1_0000u32 - (self.timers[ch].counter as u32);
            let shift = PRESCALER_SHIFTS[(ctrl & 3) as usize];
            let cyc = (ticks_left << shift).saturating_sub(self.timers[ch].sub_cycles);
            if cyc < min_cyc {
                min_cyc = cyc;
            }
        }
        min_cyc
    }

    #[inline(always)]
    pub fn step_timers(&mut self, cycles: u32) {
        if self.active_timers == 0 {
            return;
        }
        const PRESCALER_SHIFTS: [u32; 4] = [0, 6, 8, 10];
        let mut prev_overflows = 0u32;

        for ch in 0..4 {
            if (self.active_timers & (1 << ch)) == 0 {
                prev_overflows = 0;
                continue;
            }
            let ctrl = self.timers[ch].ctrl;
            let cascade = ch > 0 && (ctrl & 0x0004) != 0;
            let ticks = if cascade {
                prev_overflows
            } else {
                let shift = PRESCALER_SHIFTS[(ctrl & 3) as usize];
                if shift == 0 {
                    cycles
                } else {
                    let total = self.timers[ch].sub_cycles + cycles;
                    self.timers[ch].sub_cycles = total & ((1 << shift) - 1);
                    total >> shift
                }
            };

            let mut overflows = 0u32;
            if ticks > 0 {
                let sum = (self.timers[ch].counter as u32) + ticks;
                if sum >= 0x1_0000 {
                    let reload = self.timers[ch].reload as u32;
                    let span = (0x1_0000 - reload).max(1);
                    let excess = sum - 0x1_0000;
                    if excess < span {
                        overflows = 1;
                        self.timers[ch].counter = (reload + excess) as u16;
                    } else {
                        overflows = 1 + excess / span;
                        self.timers[ch].counter = (reload + (excess % span)) as u16;
                    }
                } else {
                    self.timers[ch].counter = sum as u16;
                }
            }

            if overflows > 0 {
                if (ctrl & 0x0040) != 0 {
                    self.raise_irq(IRQ_TIMER0 << ch);
                }
                if ch <= 1 {
                    for _ in 0..overflows {
                        let (req_a, req_b) = self.apu.on_timer_overflow(ch);
                        if req_a
                            && (self.dma[1].cnt_h & 0x8000) != 0
                            && ((self.dma[1].cnt_h >> 12) & 3) == 3
                            && self.dma[1].dad == 0x0400_00A0
                        {
                            self.execute_dma(1, true);
                        }
                        if req_b
                            && (self.dma[2].cnt_h & 0x8000) != 0
                            && ((self.dma[2].cnt_h >> 12) & 3) == 3
                            && self.dma[2].dad == 0x0400_00A4
                        {
                            self.execute_dma(2, true);
                        }
                    }
                }
            }
            prev_overflows = overflows;
        }
    }

    pub fn raise_irq(&mut self, bit: u16) {
        self.irq_flags |= bit;
        if (self.ie & bit) != 0 {
            self.halted = false;
        }
    }

    #[inline(always)]
    pub fn pending_irq(&self) -> bool {
        self.ime != 0 && (self.ie & self.irq_flags) != 0
    }

    /// Copies only modified 4KB VRAM pages (plus PRAM & OAM) into `PpuFrameSnapshot`
    /// using word-wide fast copies to minimize bus traffic to the Sony PSP Media Engine.
    pub fn sync_snapshot_memory(&mut self, snap: &mut PpuFrameSnapshot) {
        let mask = self.dirty_vram_mask;
        if mask != 0 {
            for page in 0..24usize {
                if (mask & (1u32 << page)) != 0 {
                    let start = page * 4096;
                    unsafe {
                        copy_bytes_fast(
                            snap.vram.as_mut_ptr().add(start),
                            self.vram.as_ptr().add(start),
                            4096,
                        );
                    }
                }
            }
        }
        unsafe {
            copy_bytes_fast(snap.pram.as_mut_ptr(), self.pram.as_ptr(), PRAM_SIZE);
            copy_bytes_fast(snap.oam.as_mut_ptr(), self.oam.as_ptr(), OAM_SIZE);
        }
        snap.dirty_vram_mask = mask;
        self.dirty_vram_mask = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MemReader(Vec<u8>);
    impl RomPageReader for MemReader {
        fn rom_len(&self) -> usize {
            self.0.len()
        }
        fn read_page(&mut self, offset: usize, dst: &mut [u8]) {
            dst.fill(0);
            if offset < self.0.len() {
                let n = dst.len().min(self.0.len() - offset);
                dst[..n].copy_from_slice(&self.0[offset..offset + n]);
            }
        }
    }

    #[test]
    fn paged_rom_cache_streams_32mb_style_pages_with_lru_tracking() {
        let mut backing = vec![0u8; ROM_PAGE_SIZE * 8];
        for page in 0..8 {
            backing[page * ROM_PAGE_SIZE + 42] = (page as u8) + 0xA0;
        }
        let mut cache = RomPageCache::new(Box::new(MemReader(backing)), 4);
        assert_eq!(cache.read_byte(42), 0xA0);
        assert_eq!(cache.read_byte(42), 0xA0);
        assert_eq!(cache.hits, 1);
        assert_eq!(cache.misses, 1);
        for p in 1..6 {
            assert_eq!(cache.read_byte(p * ROM_PAGE_SIZE + 42), (p as u8) + 0xA0);
        }
        assert_eq!(cache.misses, 6);
    }

    #[test]
    fn dma3_immediate_copies_words_from_rom_to_ewram_and_raises_irq() {
        let mut rom = vec![0u8; 0x200];
        rom[0x100..0x104].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        rom[0x104..0x108].copy_from_slice(&0xCAFE_BABEu32.to_le_bytes());
        let mut bus = GbaBus::new(RomBacking::InMemory(rom));

        bus.write32(0x0400_00D4, 0x0800_0100);
        bus.write32(0x0400_00D8, 0x0200_0000);
        bus.write16(0x0400_00DC, 2);
        bus.write16(0x0400_00DE, 0xC400);

        assert_eq!(bus.read32(0x0200_0000), 0xDEAD_BEEF);
        assert_eq!(bus.read32(0x0200_0004), 0xCAFE_BABE);
        assert_ne!(bus.irq_flags & (1 << 11), 0);
    }

    #[test]
    fn gba_bus_fits_compactly_on_psp_stack_and_flat_cache_uses_single_slab() {
        assert!(
            core::mem::size_of::<GbaBus>() <= 16 * 1024,
            "GbaBus is {} bytes on stack, risking PSP thread stack overflow",
            core::mem::size_of::<GbaBus>()
        );
        let backing = vec![0x5Au8; ROM_PAGE_SIZE * 6];
        let cache = RomPageCache::try_new(Box::new(MemReader(backing)), 4)
            .expect("flat slab cache allocation");
        assert_eq!(cache.slab_bytes(), 4 * ROM_PAGE_SIZE);
    }

    #[test]
    fn multi_overflow_timer_step_pops_every_direct_sound_fifo_sample() {
        let rom = vec![0u8; 0x100];
        let mut bus = GbaBus::new(RomBacking::InMemory(rom));
        bus.write16(0x0400_0084, 0x0080); // master sound enable
        bus.write16(0x0400_0082, 0x0B0C); // FIFO A -> Timer 0
        bus.write32(0x0400_00A0, 0x40_30_20_10); // push 4 samples: 0x10, 0x20, 0x30, 0x40
        // Timer 0 reload = 0xFF00 (period = 256 cycles, prescaler 1)
        bus.write16(0x0400_0100, 0xFF00);
        bus.write16(0x0400_0102, 0x0080);

        // Step 768 cycles = 3 exact overflows -> must pop 0x10, 0x20, then 0x30!
        bus.step_timers(768);
        assert_eq!(bus.apu.latched_a_sample(), 0x30);
    }

    #[test]
    fn byte_writes_to_write_only_io_and_reg_if_do_not_clobber_sibling_byte() {
        let mut bus = GbaBus::new(RomBacking::InMemory(vec![0u8; 0x100]));

        // Writing WIN0H via two STRB writes must preserve both bytes
        bus.write8(0x0400_0040, 0xF0);
        bus.write8(0x0400_0041, 0x10);
        assert_eq!(bus.lcd.win0h, 0x10F0);

        // Acknowledging VBlank via STRB to REG_IF low byte must NOT clear DMA3 in high byte
        bus.irq_flags = IRQ_VBLANK | (IRQ_DMA0 << 3);
        bus.write8(0x0400_0202, IRQ_VBLANK as u8);
        assert_eq!(bus.irq_flags, IRQ_DMA0 << 3);

        // 16-bit writes to DMA3SAD / BG3X must work properly
        bus.write16(0x0400_00D4, 0x1234);
        bus.write16(0x0400_00D6, 0x0801);
        assert_eq!(bus.dma[3].sad, 0x0801_1234);
        bus.write16(0x0400_0038, 0x0100);
        bus.write16(0x0400_003A, 0x0002);
        assert_eq!(bus.lcd.bg3x, 0x0002_0100);
    }

    #[test]
    fn bulk_dma3_copy_and_zero_fill_update_vram_and_iwram_dirty_pages() {
        let mut rom = vec![0u8; 0x400];
        for i in 0..64u32 {
            rom[0x100 + (i as usize) * 4..0x104 + (i as usize) * 4]
                .copy_from_slice(&(0xA500_0000 | i).to_le_bytes());
        }
        let mut bus = GbaBus::new(RomBacking::InMemory(rom));
        bus.iwram_dirty_pages = 0;

        // 1. Bulk DMA3 copy: 64 words (256 B) ROM 0x0800_0100 -> IWRAM 0x0300_1000 (page 4)
        bus.write32(0x0400_00D4, 0x0800_0100);
        bus.write32(0x0400_00D8, 0x0300_1000);
        bus.write16(0x0400_00DC, 64);
        bus.write16(0x0400_00DE, 0x8400); // enable + 32-bit + immediate
        assert_eq!(bus.read32(0x0300_1000), 0xA500_0000);
        assert_eq!(bus.read32(0x0300_10FC), 0xA500_003F);
        assert_ne!(bus.iwram_dirty_pages & (1 << 4), 0);

        // 2. Bulk DMA3 zero-fill: clear 256 bytes of VRAM via fixed zero source
        bus.vram[..256].fill(0x77);
        bus.write32(0x0200_0000, 0);
        bus.write32(0x0400_00D4, 0x0200_0000);
        bus.write32(0x0400_00D8, 0x0600_0000);
        bus.write16(0x0400_00DC, 64);
        bus.write16(0x0400_00DE, 0x8500); // enable + 32-bit + src_mode=2 (fixed)
        assert!(bus.vram[..256].iter().all(|&b| b == 0));

        // 3. Bulk DMA3 non-zero 32-bit pattern fill (e.g. sky backdrop / tilemap clear)
        bus.write32(0x0200_0004, 0x1234_5678);
        bus.write32(0x0400_00D4, 0x0200_0004);
        bus.write32(0x0400_00D8, 0x0600_0200);
        bus.write16(0x0400_00DC, 32);
        bus.write16(0x0400_00DE, 0x8500);
        assert_eq!(bus.read32(0x0600_0200), 0x1234_5678);
        assert_eq!(bus.read32(0x0600_027C), 0x1234_5678);
    }

    #[test]
    fn cycles_until_next_timer_overflow_returns_exact_cycle_distance() {
        let mut bus = GbaBus::new(RomBacking::InMemory(vec![0u8; 0x100]));
        assert_eq!(bus.cycles_until_next_timer_overflow(), u32::MAX);

        // Timer 0: prescaler 1 (shift 0), reload = 0xFC00 -> 1024 cycles to overflow
        bus.write16(0x0400_0100, 0xFC00);
        bus.write16(0x0400_0102, 0x0080);
        assert_eq!(bus.cycles_until_next_timer_overflow(), 1024);

        // Timer 1: prescaler 64 (shift 6), reload = 0xFFF8 -> 8 * 64 = 512 cycles (sooner!)
        bus.write16(0x0400_0104, 0xFFF8);
        bus.write16(0x0400_0106, 0x0081);
        assert_eq!(bus.cycles_until_next_timer_overflow(), 512);

        // Step 100 cycles -> Timer 1 has 412 cycles left (with sub_cycles = 36)
        bus.step_timers(100);
        assert_eq!(bus.cycles_until_next_timer_overflow(), 412);

        // Timer 2: cascade mode (bit 2) must NOT be treated as a free-running timer
        bus.write16(0x0400_0108, 0xFFFF);
        bus.write16(0x0400_010A, 0x0084);
        assert_eq!(bus.cycles_until_next_timer_overflow(), 412);
    }
}
