//! Pokemon Unbound PSP — Native Sony PSP Rust Runtime (`AndrewAltimit/rust-psp`).
//!
//! Hardware-Accelerated Architecture (guided by TheMrIron2's PSP Survival Guide):
//! - User-mode EBOOT (`SceKernelPrimaryUserPartition`) unlocking full 64 MB RAM (`MEMSIZE=1`)
//!   on PSP-2000/3000/Go/Street & PPSSPP, with single-slab adaptive LRU ROM cache on PSP-1000
//! - Allegrex 333 MHz CPU + VFPU (`lv.q`/`sv.q`) + 16 KB Scratchpad SRAM (`0x00010000`) + O(1) MIPS Dynarec
//! - Tile-batched zero-division PPU + single-pass active-160-row PSP swizzler + double-buffered GE
//! - Dedicated background PSP audio thread + lock-free SPSC ring buffer (exact 44.1 kHz, zero truncation)
//! - Adaptive 4 MB / 2 MB EDRAM + hardware PSP RTC + 3 atomic Flash1M save slots + PSP X/O prompts
//!
//! AI NOTICE: Built with AI assistance; see README.md and LICENSE for disclosures & attributions.

#![no_std]
#![no_main]
#![feature(asm_experimental_arch)]

extern crate alloc;

mod hw_audio;
mod hw_edram;
mod hw_ge;
mod hw_me_mist;
mod hw_rom_cache;
mod hw_rtc;
mod hw_saves;
mod hw_scratchpad;
mod hw_vfpu;
mod hw_vme;

use alloc::boxed::Box;
use core::ffi::c_void;
use hw_audio::PspAudioEngine;
use hw_edram::init_edram;
use hw_ge::GeRenderer;
use hw_me_mist::{MeBackend, MediaEnginePipeline};
use hw_rom_cache::load_unbound_pak;
use hw_rtc::current_psp_rtc;
use hw_saves::{load_save_slot, load_settings, save_settings, write_save_slot};
use hw_scratchpad::{init_ppu_scratch, init_scratchpad};
use psp::input::{self, Controller};
use psp::sys::{self, CtrlButtons};
use unbound_core::config::{ClockProfile, DisplayMode, RuntimeConfig, TurboSpeed};
use unbound_core::gba::ppu::{GBA_HEIGHT, PSP_TEX_WIDTH, ScanlineRegs, WIDE_TEX_WIDTH};
use unbound_core::gba::{GbaSystem, key};

// Standard user-mode PSP module (0x0000) so Rust's global allocator targets User Partition 2
// (up to 52 MB with MEMSIZE=1) instead of the tiny ~512 KB Kernel Partition 1.
#[cfg(not(feature = "kernel-hw"))]
psp::module!("PokemonUnboundPSP", 1, 0);
#[cfg(feature = "kernel-hw")]
psp::module_kernel!("PokemonUnboundPSP", 1, 0);

const ANALOG_DEADZONE: f32 = 0.35;
const TARGET_FRAME_US: u32 = 16_743; // 1 / 59.7275 Hz GBA frame time in microseconds

fn flush_jit_icache(ptr: *const u32, byte_len: usize) {
    unsafe {
        sys::sceKernelDcacheWritebackRange(ptr as *const c_void, byte_len as u32);
        sys::sceKernelIcacheInvalidateRange(ptr as *const c_void, byte_len as u32);
    }
}

fn apply_clock_profile(profile: ClockProfile) {
    let (cpu, pll, bus) = profile.clocks_mhz();
    let _ = psp::power::set_clock_frequency(cpu, bus, pll);
}

fn map_psp_buttons_to_gba(ctrl: &Controller, swap_ab: bool) -> (u16, bool, bool) {
    let mut gba_keys = 0u16;

    let a_btn = if swap_ab {
        CtrlButtons::CIRCLE
    } else {
        CtrlButtons::CROSS
    };
    let b_btn = if swap_ab {
        CtrlButtons::CROSS
    } else {
        CtrlButtons::CIRCLE
    };

    if ctrl.is_held(a_btn) {
        gba_keys |= key::A;
    }
    if ctrl.is_held(b_btn) {
        gba_keys |= key::B;
    }
    if ctrl.is_held(CtrlButtons::START) {
        gba_keys |= key::START;
    }
    if ctrl.is_held(CtrlButtons::SELECT) {
        gba_keys |= key::SELECT;
    }
    if ctrl.is_held(CtrlButtons::LTRIGGER) {
        gba_keys |= key::L;
    }
    if ctrl.is_held(CtrlButtons::RTRIGGER) {
        gba_keys |= key::R;
    }

    let ax = ctrl.analog_x_f32(ANALOG_DEADZONE);
    let ay = ctrl.analog_y_f32(ANALOG_DEADZONE);

    if ctrl.is_held(CtrlButtons::UP) || ay < -ANALOG_DEADZONE {
        gba_keys |= key::UP;
    }
    if ctrl.is_held(CtrlButtons::DOWN) || ay > ANALOG_DEADZONE {
        gba_keys |= key::DOWN;
    }
    if ctrl.is_held(CtrlButtons::LEFT) || ax < -ANALOG_DEADZONE {
        gba_keys |= key::LEFT;
    }
    if ctrl.is_held(CtrlButtons::RIGHT) || ax > ANALOG_DEADZONE {
        gba_keys |= key::RIGHT;
    }

    // Hold Square for Turbo (matching Pokemon-FireRed-PSP controls)
    let turbo = ctrl.is_held(CtrlButtons::SQUARE);

    // SELECT+TRIANGLE (works on all PSPs & PPSSPP) or NOTE button opens Settings Overlay
    let open_menu = ctrl.is_pressed(CtrlButtons::NOTE)
        || (ctrl.is_held(CtrlButtons::SELECT) && ctrl.is_pressed(CtrlButtons::TRIANGLE));

    (gba_keys, turbo, open_menu)
}

fn cycle_display_mode(mode: DisplayMode) -> DisplayMode {
    match mode {
        DisplayMode::Integer240x160 => DisplayMode::Aspect408x272,
        DisplayMode::Aspect408x272 => DisplayMode::WideFit480x272,
        DisplayMode::WideFit480x272 => DisplayMode::SmartWide282x160,
        DisplayMode::SmartWide282x160 => DisplayMode::Integer240x160,
    }
}

fn cycle_clock(c: ClockProfile) -> ClockProfile {
    match c {
        ClockProfile::Mhz222 => ClockProfile::Mhz266,
        ClockProfile::Mhz266 => ClockProfile::Mhz333,
        ClockProfile::Mhz333 => ClockProfile::Mhz222,
    }
}

fn halt_with_error(msg: &str) -> ! {
    psp::dprintln!("Pokemon Unbound PSP — Startup Error:");
    psp::dprintln!("  {}", msg);
    psp::dprintln!("Build UNBOUND.PAK using Unbound PSP Builder and copy PSP/GAME/UNBOUND_PSP/.");
    loop {
        psp::display::wait_vblank();
    }
}

fn psp_main() {
    psp::callback::setup_exit_callback().unwrap();
    input::enable_analog();

    let (scratch, sram_ok) = init_scratchpad();
    let (ppu_scratch_ptr, _ppu_scratch_heap) = init_ppu_scratch(sram_ok);

    // 1. Load UNBOUND.PAK into User Partition 2 (Full 32 MB RAM on PSP-2000+/PPSSPP or adaptive LRU slab)
    let pak = match load_unbound_pak() {
        Ok(p) => p,
        Err(msg) => halt_with_error(msg),
    };

    let mut cfg: RuntimeConfig = load_settings(pak.header.default_config);
    apply_clock_profile(cfg.clock_profile);

    // 2. Initialize 16-bit PSM_5551 EDRAM layout & GE double-buffered renderer
    let edram = init_edram(cfg.unlock_4mb_vram);
    let mut ge = GeRenderer::init(edram);

    // 3. Initialize zero-copy Scratchpad-to-EDRAM PPU & 4 KB audio scratch in User Partition 2
    let mut me = match MediaEnginePipeline::init(edram.psp_model, cfg.use_media_engine) {
        Some(p) => p,
        None => halt_with_error("Failed to allocate audio scratch buffer in user memory"),
    };
    unsafe {
        (*scratch).active_me_backend = match me.backend {
            MeBackend::AllegrexUserMode => 0,
            MeBackend::MistInjectedSyscall => 2,
        };
    }

    // 4. Start dedicated background PSP 44.1 kHz stereo audio thread with SPSC ring buffer
    let audio_engine = PspAudioEngine::start();

    // 5. Boot GBA hardware core + full MIPS Allegrex JIT + Flash1M save slot + PSP RTC
    let keypad_tiles_offset = pak.header.keypad_tiles_offset;
    let mut gba = Box::new(GbaSystem::new(pak.rom, &pak.hints));
    gba.dynarec_enabled = cfg.use_mips_dynarec;
    if cfg.psp_button_prompts {
        gba.sync_psp_keypad_icons(keypad_tiles_offset, cfg.swap_ab);
    }
    if let Some(save_data) = load_save_slot(cfg.active_save_slot) {
        gba.load_save(&save_data);
    }

    // Allocate per-scanline LCD register table (10 KB) on heap without staging on PSP stack
    let mut scanlines: Box<[ScanlineRegs; GBA_HEIGHT]> = {
        let layout = alloc::alloc::Layout::new::<[ScanlineRegs; GBA_HEIGHT]>();
        let raw = unsafe { alloc::alloc::alloc_zeroed(layout) as *mut [ScanlineRegs; GBA_HEIGHT] };
        if raw.is_null() {
            halt_with_error("Failed to allocate scanline register table in user memory");
        }
        unsafe {
            (*raw).fill(ScanlineRegs::default());
            Box::from_raw(raw)
        }
    };
    let mut ctrl = Controller::new();
    let mut settings_open = false;
    let mut settings_dirty = false;
    let mut menu_cursor: usize = 0;
    let mut rtc_sync_counter: u32 = 0;
    let mut save_flush_cooldown: u32 = 0;
    let mut consecutive_skips: u8 = 0;
    let mut last_frame_us: u32 = TARGET_FRAME_US;
    let mut fps_x10: u32 = 600;

    loop {
        let frame_start_us = unsafe { sys::sceKernelGetSystemTimeLow() };

        ctrl.update();
        let (gba_keys, turbo, toggle_menu) = map_psp_buttons_to_gba(&ctrl, cfg.swap_ab);

        if toggle_menu {
            settings_open = !settings_open;
            if settings_open {
                audio_engine.clear();
                settings_dirty = true;
            } else {
                save_settings(&cfg);
                ge.restore_display();
            }
        }

        if settings_open {
            if ctrl.is_pressed(CtrlButtons::UP) {
                menu_cursor = if menu_cursor == 0 { 8 } else { menu_cursor - 1 };
                settings_dirty = true;
            } else if ctrl.is_pressed(CtrlButtons::DOWN) {
                menu_cursor = (menu_cursor + 1) % 9;
                settings_dirty = true;
            } else if ctrl.is_pressed(CtrlButtons::CROSS) || ctrl.is_pressed(CtrlButtons::RIGHT) {
                settings_dirty = true;
                match menu_cursor {
                    0 => cfg.display_mode = cycle_display_mode(cfg.display_mode),
                    1 => cfg.bilinear_filter = !cfg.bilinear_filter,
                    2 => {
                        cfg.swap_ab = !cfg.swap_ab;
                        if cfg.psp_button_prompts {
                            gba.sync_psp_keypad_icons(keypad_tiles_offset, cfg.swap_ab);
                        }
                    }
                    3 => {
                        cfg.turbo_speed = match cfg.turbo_speed {
                            TurboSpeed::X2 => TurboSpeed::X3,
                            TurboSpeed::X3 => TurboSpeed::X2,
                        };
                    }
                    4 => {
                        cfg.clock_profile = cycle_clock(cfg.clock_profile);
                        apply_clock_profile(cfg.clock_profile);
                    }
                    5 => cfg.use_mips_dynarec = !cfg.use_mips_dynarec,
                    6 => cfg.psp_button_prompts = !cfg.psp_button_prompts,
                    7 => {
                        let next_slot = (cfg.active_save_slot % 3) + 1;
                        if gba.save_dirty() {
                            let _ = write_save_slot(cfg.active_save_slot, gba.save_bytes());
                            gba.clear_save_dirty();
                        }
                        cfg.active_save_slot = next_slot;
                        if let Some(data) = load_save_slot(cfg.active_save_slot) {
                            gba.load_save(&data);
                        }
                    }
                    _ => {
                        settings_open = false;
                        save_settings(&cfg);
                        ge.restore_display();
                        continue;
                    }
                }
                gba.dynarec_enabled = cfg.use_mips_dynarec;
            } else if ctrl.is_pressed(CtrlButtons::CIRCLE) {
                settings_open = false;
                save_settings(&cfg);
                ge.restore_display();
                continue;
            }

            if settings_dirty {
                settings_dirty = false;
                let (cpu_mhz, _, _) = cfg.clock_profile.clocks_mhz();
                psp::dprintln!(
                    "\n=== POKEMON UNBOUND PSP SETTINGS ===\n\
                     HW: VRAM={}MB{} (16b) | SRAM={} | RAM={} ({}KB)\n\
                     Perf: {}.{} FPS ({}ms) | JIT={} ({} blks)\n\
                     [{}] 0:Display={} | 1:Filter={} | 2:Swap={}\n\
                     3:Turbo={}x | 4:Clock={}MHz | 5:JIT={} | 6:Prompts={} | 7:Slot={}\n\
                     (D-Pad: Move | X: Toggle | O or SELECT+TRIANGLE: Resume)",
                    edram.total_bytes / (1024 * 1024),
                    if edram.unlocked_4mb { " (4MB)" } else { "" },
                    if sram_ok { "16KB" } else { "Heap" },
                    if pak.resident_in_ram {
                        "64MB Full-ROM"
                    } else {
                        "LRU Cache"
                    },
                    if pak.resident_in_ram {
                        pak.detected_free_kb
                    } else {
                        pak.lru_cache_kb
                    },
                    fps_x10 / 10,
                    fps_x10 % 10,
                    last_frame_us / 1000,
                    if cfg.use_mips_dynarec { "ON" } else { "OFF" },
                    gba.dynarec.compiled_count,
                    menu_cursor,
                    cfg.display_mode.label(),
                    if cfg.bilinear_filter {
                        "Linear"
                    } else {
                        "Sharp"
                    },
                    if cfg.swap_ab { "O=A/X=B" } else { "X=A/O=B" },
                    cfg.turbo_speed.multiplier(),
                    cpu_mhz,
                    if cfg.use_mips_dynarec { "ON" } else { "OFF" },
                    if cfg.psp_button_prompts { "PSP" } else { "GBA" },
                    cfg.active_save_slot,
                );
            }
            psp::display::wait_vblank();
            continue;
        }

        // Periodic hardware RTC sync (every 30 frames = 0.5s) for Pokemon Unbound day/night & events
        if rtc_sync_counter == 0 {
            gba.set_rtc_time(current_psp_rtc());
            rtc_sync_counter = 30;
        } else {
            rtc_sync_counter -= 1;
        }

        gba.set_keys(gba_keys);
        let wide_mode = cfg.display_mode == DisplayMode::SmartWide282x160;
        let tex_stride = if wide_mode {
            WIDE_TEX_WIDTH
        } else {
            PSP_TEX_WIDTH
        };

        // Execute 1 frame normally, or 2x/3x frames when holding Square (Turbo).
        // Captures only the 10 KB per-scanline LCD register table (skipping the 96 KB VRAM copy).
        let steps = if turbo {
            cfg.turbo_speed.multiplier()
        } else {
            1
        };
        for s in 0..steps {
            if s > 0 {
                gba.apu_mut().clear_batch();
            }
            gba.step_frame_into_lines(&mut scanlines, Some(flush_jit_icache));
        }

        // Adaptive frameskip (max 2 consecutive skips) ONLY if previous frame exceeded 20 ms,
        // keeping audio 100% continuous and gameplay at full real-time speed on real 333 MHz PSPs.
        let skip_video = !turbo && last_frame_us > 20_000 && consecutive_skips < 2;

        let vme_used = if skip_video {
            consecutive_skips += 1;
            let (stereo_pcm, used_vme) = me.mix_audio_only(&gba.apu().batch, cfg.use_vme_audio);
            audio_engine.push_stereo(stereo_pcm);
            gba.apu_mut().clear_batch();
            used_vme
        } else {
            consecutive_skips = 0;
            let edram_dst = ge.back_tex_uncached_ptr();
            let (stereo_pcm, used_vme) = me.render_direct_to_edram(
                &gba.bus.vram,
                &gba.bus.pram,
                &gba.bus.oam,
                &scanlines,
                wide_mode,
                unsafe { &mut *ppu_scratch_ptr },
                edram_dst,
                tex_stride,
                &gba.apu().batch,
                cfg.use_vme_audio,
            );
            audio_engine.push_stereo(stereo_pcm);
            gba.apu_mut().clear_batch();

            let elapsed_before_vsync =
                unsafe { sys::sceKernelGetSystemTimeLow() }.wrapping_sub(frame_start_us);
            let wait_vblank = !turbo && elapsed_before_vsync < 15_000;
            ge.present_edram_texture(
                tex_stride,
                cfg.display_mode,
                cfg.bilinear_filter,
                wait_vblank,
            );
            used_vme
        };

        let frame_us = unsafe { sys::sceKernelGetSystemTimeLow() }
            .wrapping_sub(frame_start_us)
            .max(1);
        last_frame_us = (last_frame_us * 3 + frame_us) / 4;
        fps_x10 = (10_000_000u32 / last_frame_us.max(1000)).min(999);

        // Update 16 KB Scratchpad SRAM telemetry counters
        unsafe {
            (*scratch).frame_counter = (*scratch).frame_counter.wrapping_add(1);
            (*scratch).allegrex_us = frame_us;
            (*scratch).fps_x10 = fps_x10;
            (*scratch).active_vme_audio = u32::from(vme_used);
            (*scratch).jit_blocks_compiled = gba.dynarec.compiled_count;
        }

        // Debounced atomic Flash1M save flush
        if gba.save_dirty() {
            if save_flush_cooldown == 0 {
                save_flush_cooldown = 45;
            } else {
                save_flush_cooldown -= 1;
                if save_flush_cooldown == 0 {
                    if write_save_slot(cfg.active_save_slot, gba.save_bytes()).is_ok() {
                        gba.clear_save_dirty();
                    }
                }
            }
        }
    }
}
