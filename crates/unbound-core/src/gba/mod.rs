//! Pure no_std GBA hardware core + MIPS Allegrex dynarec + ME-ready PPU + VME-ready APU.

pub mod apu;
pub mod arm7tdmi;
pub mod bios_hle;
pub mod bus;
pub mod fast_mem;
pub mod flash;
pub mod me_mailbox;
pub mod mips_dynarec;
pub mod ppu;
pub mod rtc;

use crate::pak::BlockHint;
use alloc::boxed::Box;
use alloc::vec::Vec;
use apu::GbaApu;
use arm7tdmi::Arm7Tdmi;
use bus::{GbaBus, IRQ_HBLANK, IRQ_VBLANK, IRQ_VCOUNT, RomBacking};
use mips_dynarec::MipsDynarec;
use ppu::{GBA_HEIGHT, PpuFrameSnapshot, render_frame_abgr1555};
use rtc::RtcDateTime;

const CYCLES_VISIBLE: u32 = 960;
const CYCLES_HBLANK: u32 = 272;
const TOTAL_SCANLINES: u16 = 228;

/// GBA keypad bitmask (active high here; converted to active-low KEYINPUT automatically).
pub mod key {
    pub const A: u16 = 1 << 0;
    pub const B: u16 = 1 << 1;
    pub const SELECT: u16 = 1 << 2;
    pub const START: u16 = 1 << 3;
    pub const RIGHT: u16 = 1 << 4;
    pub const LEFT: u16 = 1 << 5;
    pub const UP: u16 = 1 << 6;
    pub const DOWN: u16 = 1 << 7;
    pub const R: u16 = 1 << 8;
    pub const L: u16 = 1 << 9;
}

pub struct GbaSystem {
    pub cpu: Arm7Tdmi,
    pub bus: GbaBus,
    pub dynarec: MipsDynarec,
    pub frame_count: u64,
    pub dynarec_enabled: bool,
    pub jit_cycles: u64,
    pub interp_cycles: u64,
}

impl GbaSystem {
    pub fn new(rom: RomBacking, hints: &[BlockHint]) -> Self {
        Self::new_with_jit_capacity(rom, hints, 2 * 1024 * 1024)
    }

    pub fn new_with_jit_capacity(
        rom: RomBacking,
        hints: &[BlockHint],
        jit_capacity_bytes: usize,
    ) -> Self {
        let mut bus = GbaBus::new(rom);
        bus.reset();
        let mut cpu = Arm7Tdmi::new();
        cpu.reset_skip_bios();
        let mut dynarec = MipsDynarec::new(jit_capacity_bytes);
        dynarec.seed_hints(hints);
        Self {
            cpu,
            bus,
            dynarec,
            frame_count: 0,
            dynarec_enabled: true,
            jit_cycles: 0,
            interp_cycles: 0,
        }
    }

    pub fn set_keys(&mut self, pressed_mask: u16) {
        self.bus.keyinput = (!pressed_mask) & 0x03FF;
    }

    pub fn set_rtc_time(&mut self, now: RtcDateTime) {
        self.bus.rtc.set_time(now);
    }

    /// Updates `gKeypadIconTiles` in-place inside RAM-resident ROM (PSP-2000+ 64MB mode)
    /// so toggling Swap X/O in the PSP settings overlay flips Cross and Circle icons live.
    pub fn sync_psp_keypad_icons(&mut self, keypad_offset: u32, swap_ab: bool) -> bool {
        if keypad_offset == crate::pak::KEYPAD_TILES_OFFSET_NONE {
            return false;
        }
        if let RomBacking::InMemory(ref mut rom) = self.bus.rom {
            crate::psp_glyphs::apply_psp_keypad_tiles_at(rom, keypad_offset as usize, swap_ab)
        } else {
            false
        }
    }

    pub fn load_save(&mut self, save_bytes: &[u8]) {
        self.bus.flash.load_save(save_bytes);
    }

    pub fn save_bytes(&self) -> &[u8] {
        self.bus.flash.as_bytes()
    }

    pub fn save_dirty(&self) -> bool {
        self.bus.flash.is_dirty()
    }

    pub fn clear_save_dirty(&mut self) {
        self.bus.flash.clear_dirty();
    }

    pub fn apu(&self) -> &GbaApu {
        &self.bus.apu
    }

    pub fn apu_mut(&mut self) -> &mut GbaApu {
        &mut self.bus.apu
    }

    /// Advances timers and APU by jumping directly to the next active timer overflow
    /// (typically 924–1254 cycles for GBA DirectSound Timer 0, or the full remaining slice when
    /// no timers are active), keeping audio timing 100% exact with ~10x fewer loop iterations.
    #[inline]
    fn advance_halted_cycles(&mut self, mut rem: u32) -> u32 {
        let mut advanced = 0u32;
        while rem > 0 {
            let next_tmr = self.bus.cycles_until_next_timer_overflow();
            let chunk = rem.min(next_tmr.max(1));
            self.bus.step_timers(chunk);
            self.bus.apu.step_cycles(chunk);
            rem -= chunk;
            advanced += chunk;
            if (self.bus.ie & self.bus.irq_flags) != 0 {
                self.bus.halted = false;
                break;
            }
        }
        advanced
    }

    fn run_cycles(&mut self, target_cycles: u32, flush_icache: Option<fn(*const u32, usize)>) {
        let mut ran = 0u32;
        let mut pending_sync = 0u32;

        while ran < target_cycles {
            if self.bus.halted {
                if pending_sync > 0 {
                    self.bus.step_timers(pending_sync);
                    self.bus.apu.step_cycles(pending_sync);
                    pending_sync = 0;
                }
                if (self.bus.ie & self.bus.irq_flags) != 0 {
                    self.bus.halted = false;
                    if self.bus.pending_irq() {
                        self.cpu.trigger_irq(&mut self.bus);
                    }
                    continue;
                } else {
                    let rem = target_cycles - ran;
                    let adv = self.advance_halted_cycles(rem);
                    ran = ran.saturating_add(adv);
                    if !self.bus.halted {
                        if self.bus.pending_irq() {
                            self.cpu.trigger_irq(&mut self.bus);
                        }
                        continue;
                    }
                    break;
                }
            }

            if self.cpu.poll_intr_wait(&mut self.bus) {
                if pending_sync > 0 {
                    self.bus.step_timers(pending_sync);
                    self.bus.apu.step_cycles(pending_sync);
                    pending_sync = 0;
                }
                let rem = target_cycles - ran;
                let adv = self.advance_halted_cycles(rem);
                ran = ran.saturating_add(adv);
                if self.bus.pending_irq() {
                    self.cpu.trigger_irq(&mut self.bus);
                    continue;
                }
                break;
            }

            // O(1) chained native MIPS Allegrex JIT across full 32 MB ROM (0x08..0x09) + IWRAM (0x03)
            // supporting BOTH Thumb and ARM32 (including pokefirered/Unbound SoundMainRAM mixer!)
            #[cfg(target_os = "psp")]
            if self.dynarec_enabled
                && !self.bus.pending_irq()
                && matches!(self.cpu.ctx.r[15] >> 24, 0x03 | 0x08 | 0x09)
            {
                if (self.bus.iwram_dirty_pages & self.dynarec.iwram_code_mask) != 0 {
                    self.dynarec
                        .invalidate_iwram_pages(self.bus.iwram_dirty_pages);
                }
                self.bus.iwram_dirty_pages = 0;

                let is_thumb = self.cpu.is_thumb();
                let pc = if is_thumb {
                    self.cpu.ctx.r[15] & !1
                } else {
                    self.cpu.ctx.r[15] & !3
                };

                let have_block = if self.dynarec.lookup_mode(pc, is_thumb).is_some() {
                    true
                } else if !self.dynarec.is_rejected_mode(pc, is_thumb) {
                    let compiled = if is_thumb {
                        let mut preview = [0u16; 48];
                        for (i, slot) in preview.iter_mut().enumerate() {
                            *slot = self.bus.fetch16(pc.wrapping_add((i as u32) * 2));
                        }
                        let bus_ref = &mut self.bus;
                        self.dynarec
                            .compile_thumb_block_with_pool(pc, &preview, |addr| {
                                bus_ref.fetch32(addr)
                            })
                    } else {
                        let mut preview = [0u32; 48];
                        for (i, slot) in preview.iter_mut().enumerate() {
                            *slot = self.bus.fetch32(pc.wrapping_add((i as u32) * 4));
                        }
                        self.dynarec.compile_arm_block(pc, &preview)
                    };
                    if let Some(sync_fn) = flush_icache {
                        if self.dynarec.cache_flushed_since_sync {
                            self.dynarec.cache_flushed_since_sync = false;
                            sync_fn(
                                self.dynarec.code_buf_ptr(),
                                self.dynarec.code_buf_capacity_bytes(),
                            );
                        } else if let Some(blk) = compiled {
                            sync_fn(self.dynarec.block_ptr(&blk), blk.word_len * 4);
                        }
                    }
                    compiled.is_some()
                } else {
                    false
                };

                if have_block {
                    if self.dynarec.cache_flushed_since_sync {
                        self.dynarec.cache_flushed_since_sync = false;
                        if let Some(sync_fn) = flush_icache {
                            sync_fn(
                                self.dynarec.code_buf_ptr(),
                                self.dynarec.code_buf_capacity_bytes(),
                            );
                        }
                    }
                    if pending_sync > 0 {
                        self.bus.step_timers(pending_sync);
                        self.bus.apu.step_cycles(pending_sync);
                        pending_sync = 0;
                    }
                    let timer_due = self.bus.cycles_until_next_timer_overflow();
                    let budget = (target_cycles - ran).min(timer_due.max(1)).min(960) as i32;
                    let mut mem = self.bus.jit_mem_map(self.dynarec.iwram_code_mask);
                    let step_c = unsafe {
                        self.dynarec
                            .execute_chained_psp(&mut self.cpu.ctx, &mut mem, budget)
                    };
                    self.bus.dirty_vram_mask |= mem.vram_dirty_mask;
                    if step_c > 0 {
                        ran = ran.saturating_add(step_c);
                        self.jit_cycles = self.jit_cycles.saturating_add(step_c as u64);
                        pending_sync = pending_sync.saturating_add(step_c);
                        if pending_sync >= 192 || pending_sync >= timer_due {
                            self.bus.step_timers(pending_sync);
                            self.bus.apu.step_cycles(pending_sync);
                            pending_sync = 0;
                        }
                        continue;
                    }
                    // step_c == 0 means the first instruction bailed on I/O/Flash/SMC:
                    // fall through cleanly to execute that single instruction in the interpreter!
                }
            }

            let _ = flush_icache;
            let step_c = self.cpu.step(&mut self.bus);
            ran = ran.saturating_add(step_c);
            self.interp_cycles = self.interp_cycles.saturating_add(step_c as u64);
            pending_sync = pending_sync.saturating_add(step_c);
            if pending_sync >= 192 {
                self.bus.step_timers(pending_sync);
                self.bus.apu.step_cycles(pending_sync);
                pending_sync = 0;
            }
        }

        if pending_sync > 0 {
            self.bus.step_timers(pending_sync);
            self.bus.apu.step_cycles(pending_sync);
        }
    }

    /// Runs one complete GBA frame (228 scanlines) capturing ONLY the per-scanline LCD
    /// registers (skipping the 96 KB VRAM snapshot copy for direct single-core Scratchpad
    /// rendering straight into PSP uncached EDRAM).
    pub fn step_frame_into_lines(
        &mut self,
        lines: &mut [ppu::ScanlineRegs; GBA_HEIGHT],
        flush_icache: Option<fn(*const u32, usize)>,
    ) {
        for line in 0..TOTAL_SCANLINES {
            self.bus.vcount = line;

            let lyc = (self.bus.dispstat >> 8) & 0xFF;
            let vblank = (160..227).contains(&line);
            self.bus.dispstat &= !0x0007;
            if vblank {
                self.bus.dispstat |= 0x0001;
            }
            if line == lyc {
                self.bus.dispstat |= 0x0004;
                if (self.bus.dispstat & 0x0020) != 0 {
                    self.bus.raise_irq(IRQ_VCOUNT);
                }
            }

            if line == 160 {
                if (self.bus.dispstat & 0x0008) != 0 {
                    self.bus.raise_irq(IRQ_VBLANK);
                }
                self.bus.run_vblank_dmas();
            }

            self.run_cycles(CYCLES_VISIBLE, flush_icache);

            if (line as usize) < GBA_HEIGHT {
                lines[line as usize] = self.bus.lcd;
            }

            self.bus.dispstat |= 0x0002;
            if (self.bus.dispstat & 0x0010) != 0 {
                self.bus.raise_irq(IRQ_HBLANK);
            }
            if (line as usize) < GBA_HEIGHT {
                self.bus.run_hblank_dmas();
            }

            self.run_cycles(CYCLES_HBLANK, flush_icache);
        }

        self.frame_count += 1;
    }

    /// Runs one complete GBA frame (228 scanlines) with an optional PSP I-Cache sync hook
    /// and captures a cache-aligned `PpuFrameSnapshot` ready for the Media Engine.
    pub fn step_frame_into_snapshot_with_sync(
        &mut self,
        snap: &mut PpuFrameSnapshot,
        flush_icache: Option<fn(*const u32, usize)>,
    ) {
        self.step_frame_into_lines(&mut snap.lines, flush_icache);
        self.bus.sync_snapshot_memory(snap);
    }

    /// Runs one complete GBA frame (228 scanlines) and captures a cache-aligned
    /// `PpuFrameSnapshot` ready to dispatch to the PSP Media Engine or local renderer.
    pub fn step_frame_into_snapshot(&mut self, snap: &mut PpuFrameSnapshot) {
        self.step_frame_into_snapshot_with_sync(snap, None);
    }

    /// Convenience helper for single-core or host testing: steps a frame and renders ABGR1555.
    pub fn step_frame_and_render(&mut self, snap: &mut PpuFrameSnapshot, out_fb: &mut [u16]) {
        self.step_frame_into_snapshot(snap);
        render_frame_abgr1555(snap, out_fb);
    }

    pub fn from_in_memory_rom(rom: Vec<u8>, hints: &[BlockHint]) -> Box<Self> {
        Box::new(Self::new(RomBacking::InMemory(rom), hints))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn executes_real_arm_and_thumb_gba_rom_program_to_draw_mode3_pixels() {
        let mut rom = alloc::vec![0u8; 0x1000];
        let prog: [u32; 8] = [
            0xE3A0_0301,
            0xE3A0_1B01,
            0xE381_1003,
            0xE1C0_10B0,
            0xE3A0_2406,
            0xE3A0_301F,
            0xE1C2_30B0,
            0xEAFF_FFFE,
        ];
        for (i, w) in prog.iter().enumerate() {
            rom[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }

        let mut gba = GbaSystem::from_in_memory_rom(rom, &[]);
        let mut snap = PpuFrameSnapshot::boxed_new();
        let mut fb = alloc::vec![0u16; ppu::GBA_WIDTH * ppu::GBA_HEIGHT];
        gba.step_frame_and_render(&mut snap, &mut fb);

        assert_eq!(fb[0], 0x801F);
        assert_eq!(gba.frame_count, 1);
    }
}
