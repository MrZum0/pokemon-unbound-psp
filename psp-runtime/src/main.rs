//! Pokemon Unbound PSP — Native Sony PSP Rust Runtime (`AndrewAltimit/rust-psp`).
//!
//! Hardware-Accelerated Dual-Core Architecture (guided by TheMrIron2's PSP Survival Guide,
//! mcidclan's MIT Media Engine & 4 MB EDRAM docs, and gpSP's MIPS dynarec design):
//! - User-mode EBOOT (`SceKernelPrimaryUserPartition`, `MEMSIZE=1`) unlocking full 52 MB RAM
//!   on PSP-2000/3000/Go/Street & PPSSPP, with single-slab adaptive LRU ROM cache on PSP-1000
//! - Companion Kernel PRX (`unbound_me.prx`) on real CFW PSPs: unlocks 4 MB EDRAM and runs
//!   100% of GBA PPU rendering + VME/scalar audio mixing on the secondary 333 MHz Media Engine
//!   core completely in parallel with Allegrex CPU emulation
//! - gpSP-class Chained MIPS Allegrex JIT (2 MB cache, 16,384-entry LUT, shared out-of-line
//!   IWRAM/EWRAM/ROM/VRAM/PRAM/OAM stubs, full Thumb + ARM32 `LDM`/`STM`/`UMULL`/`SoundMainRAM`)
//! - 4-word unrolled MIPS `fast_mem` bypassing `rust-psp`'s byte-loop `memset`/`memcpy`,
//!   16 KB Scratchpad SRAM (`0x00010000`), VFPU (`lv.q`/`sv.q`) direct-to-EDRAM streaming
//! - Adaptive 60->20 FPS / Steady 30 FPS / Performance 20 FPS frame pacing + live perf HUD
//! - Dedicated background PSP 44.1 kHz stereo audio thread + lock-free SPSC ring buffer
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
use unbound_core::config::{ClockProfile, DisplayMode, FramePace, RuntimeConfig, TurboSpeed};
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

fn cycle_frame_pace(p: FramePace) -> FramePace {
    match p {
        FramePace::Auto60 => FramePace::Steady30,
        FramePace::Steady30 => FramePace::Perf20,
        FramePace::Perf20 => FramePace::Auto60,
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

    // 2. Boot companion Media Engine Kernel PRX (unbound_me.prx) BEFORE init_edram() so any
    //    4 MB EDRAM unlock performed in kernel mode is picked up by GeRenderer immediately!
    let mut me = match MediaEnginePipeline::init(cfg.use_media_engine) {
        Some(p) => p,
        None => halt_with_error("Failed to allocate Media Engine / audio buffers in user memory"),
    };
    unsafe {
        (*scratch).active_me_backend = match me.backend {
            MeBackend::AllegrexUserMode => 0,
            MeBackend::DualCoreMediaEngine => 2,
        };
    }

    // 3. Initialize 16-bit PSM_5551 EDRAM layout (4 MB split if unlocked, else 2 MB) & GE renderer
    let edram = init_edram(cfg.unlock_4mb_vram);
    let mut ge = GeRenderer::init(edram);

    // 4. Start dedicated background PSP 44.1 kHz stereo audio thread with SPSC ring buffer
    let audio_engine = PspAudioEngine::start();

    // 5. Boot GBA hardware core + 2 MB gpSP-class MIPS Allegrex JIT (1 MB on 32 MB PSP-1000)
    let keypad_tiles_offset = pak.header.keypad_tiles_offset;
    let jit_bytes = if pak.resident_in_ram {
        2 * 1024 * 1024
    } else {
        1024 * 1024
    };
    let mut gba = Box::new(GbaSystem::new_with_jit_capacity(
        pak.rom, &pak.hints, jit_bytes,
    ));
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
    let mut pace_counter: u32 = 0;
    let mut last_frame_us: u32 = TARGET_FRAME_US;
    let mut last_cpu_us: u32 = 0;
    let mut last_ppu_us: u32 = 0;
    let mut last_ge_us: u32 = 0;
    let mut fps_x10: u32 = 600;
    let mut rendered_frames_win: u32 = 0;
    let mut vis_fps: u32 = 60;
    let mut win_start_us: u32 = unsafe { sys::sceKernelGetSystemTimeLow() };

    const MENU_ITEMS: usize = 10;

    loop {
        let frame_start_us = unsafe { sys::sceKernelGetSystemTimeLow() };

        ctrl.update();
        let (gba_keys, turbo, toggle_menu) = map_psp_buttons_to_gba(&ctrl, cfg.swap_ab);

        if toggle_menu {
            settings_open = !settings_open;
            if settings_open {
                // Drain any in-flight Media Engine job cleanly before pausing in Settings
                let _ = me.wait_inflight();
                audio_engine.clear();
                settings_dirty = true;
            } else {
                save_settings(&cfg);
                ge.restore_display();
                win_start_us = unsafe { sys::sceKernelGetSystemTimeLow() };
                rendered_frames_win = 0;
            }
        }

        if settings_open {
            if ctrl.is_pressed(CtrlButtons::UP) {
                menu_cursor = if menu_cursor == 0 {
                    MENU_ITEMS - 1
                } else {
                    menu_cursor - 1
                };
                settings_dirty = true;
            } else if ctrl.is_pressed(CtrlButtons::DOWN) {
                menu_cursor = (menu_cursor + 1) % MENU_ITEMS;
                settings_dirty = true;
            } else if ctrl.is_pressed(CtrlButtons::CROSS) || ctrl.is_pressed(CtrlButtons::RIGHT) {
                settings_dirty = true;
                match menu_cursor {
                    0 => cfg.display_mode = cycle_display_mode(cfg.display_mode),
                    1 => cfg.frame_pace = cycle_frame_pace(cfg.frame_pace),
                    2 => cfg.bilinear_filter = !cfg.bilinear_filter,
                    3 => {
                        cfg.swap_ab = !cfg.swap_ab;
                        if cfg.psp_button_prompts {
                            gba.sync_psp_keypad_icons(keypad_tiles_offset, cfg.swap_ab);
                        }
                    }
                    4 => {
                        cfg.turbo_speed = match cfg.turbo_speed {
                            TurboSpeed::X2 => TurboSpeed::X3,
                            TurboSpeed::X3 => TurboSpeed::X2,
                        };
                    }
                    5 => {
                        cfg.clock_profile = cycle_clock(cfg.clock_profile);
                        apply_clock_profile(cfg.clock_profile);
                    }
                    6 => cfg.use_mips_dynarec = !cfg.use_mips_dynarec,
                    7 => cfg.psp_button_prompts = !cfg.psp_button_prompts,
                    8 => {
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
                let total_cyc = gba.jit_cycles.saturating_add(gba.interp_cycles).max(1);
                let jit_pct = ((gba.jit_cycles.saturating_mul(100)) / total_cyc) as u32;
                psp::dprintln!(
                    "\n=== POKEMON UNBOUND PSP v0.4.0 SETTINGS ===\n\
                     HW: VRAM={}MB{} | SRAM={} | RAM={} ({}KB) | ME={}\n\
                     Perf: {}.{} game FPS (vis {} FPS) | CPU={}ms PPU={}ms GE={}ms\n\
                     JIT: {}% ({} blks, {} wraps, {}KB cache)\n\
                     [{}] 0:Display={} | 1:Pace={} | 2:Filter={}\n\
                     3:Swap={} | 4:Turbo={}x | 5:Clock={}MHz | 6:JIT={} | 7:Prompts={} | 8:Slot={}\n\
                     (D-Pad: Move | X: Toggle | O or SELECT+TRIANGLE: Resume)",
                    edram.total_bytes / (1024 * 1024),
                    if edram.unlocked_4mb || me.edram_4mb_unlocked_by_prx() {
                        " (4MB)"
                    } else {
                        ""
                    },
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
                    if me.is_dual_core() {
                        "DUAL-CORE 333MHz"
                    } else {
                        "Allegrex"
                    },
                    fps_x10 / 10,
                    fps_x10 % 10,
                    vis_fps,
                    last_cpu_us / 1000,
                    if me.is_dual_core() {
                        me.last_me_render_us() / 1000
                    } else {
                        last_ppu_us / 1000
                    },
                    last_ge_us / 1000,
                    jit_pct,
                    gba.dynarec.compiled_count,
                    gba.dynarec.cache_wraps,
                    gba.dynarec.code_bytes_used() / 1024,
                    menu_cursor,
                    cfg.display_mode.label(),
                    cfg.frame_pace.label(),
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

        // 1. Run GBA CPU on Allegrex (runs IN PARALLEL with previous frame's Media Engine PPU!)
        let cpu_t0 = unsafe { sys::sceKernelGetSystemTimeLow() };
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
        let cpu_us = unsafe { sys::sceKernelGetSystemTimeLow() }.wrapping_sub(cpu_t0);
        last_cpu_us = (last_cpu_us * 3 + cpu_us) / 4;

        // 2. Decide whether to skip PPU video render this frame according to FramePace
        //    (GBA CPU logic + audio ALWAYS run at 100% speed even when video frames are skipped!)
        pace_counter = pace_counter.wrapping_add(1);
        let skip_video = if turbo {
            false
        } else {
            match cfg.frame_pace {
                FramePace::Auto60 => last_frame_us > 17_500 && consecutive_skips < 2,
                FramePace::Steady30 => (pace_counter & 1) != 0,
                FramePace::Perf20 => (pace_counter % 3) != 0,
            }
        };
        if skip_video {
            consecutive_skips = consecutive_skips.saturating_add(1);
        } else {
            consecutive_skips = 0;
        }

        // 3. Dual-Core Media Engine Pipeline vs Single-Core Allegrex Scratchpad+VFPU Pipeline
        let mut vme_used = false;
        if me.is_dual_core() {
            // Collect previous frame finished in parallel on the secondary 333 MHz Media Engine
            let ge_t0 = unsafe { sys::sceKernelGetSystemTimeLow() };
            if let Some((stereo_pcm, used_vme, rendered_video, prev_stride)) = me.wait_inflight() {
                vme_used = used_vme;
                audio_engine.push_stereo(stereo_pcm);
                if rendered_video {
                    rendered_frames_win += 1;
                    let elapsed_before_vsync =
                        unsafe { sys::sceKernelGetSystemTimeLow() }.wrapping_sub(frame_start_us);
                    let wait_vblank = !turbo
                        && cfg.frame_pace == FramePace::Auto60
                        && elapsed_before_vsync < 15_000;
                    ge.present_edram_texture(
                        prev_stride,
                        cfg.display_mode,
                        cfg.bilinear_filter,
                        wait_vblank,
                    );
                }
            }
            let ge_us = unsafe { sys::sceKernelGetSystemTimeLow() }.wrapping_sub(ge_t0);
            last_ge_us = (last_ge_us * 3 + ge_us) / 4;

            // Submit THIS frame asynchronously to the Media Engine (returns immediately!)
            let edram_dst = ge.back_tex_uncached_ptr();
            if me.submit_async_frame(
                &mut gba.bus,
                &scanlines,
                wide_mode,
                edram_dst,
                tex_stride,
                cfg.use_vme_audio,
                skip_video,
            ) {
                gba.apu_mut().clear_batch();
            }
        } else if skip_video {
            let ppu_t0 = unsafe { sys::sceKernelGetSystemTimeLow() };
            let (stereo_pcm, used_vme) = me.mix_audio_only(&gba.apu().batch, cfg.use_vme_audio);
            audio_engine.push_stereo(stereo_pcm);
            gba.apu_mut().clear_batch();
            vme_used = used_vme;
            let ppu_us = unsafe { sys::sceKernelGetSystemTimeLow() }.wrapping_sub(ppu_t0);
            last_ppu_us = (last_ppu_us * 3 + ppu_us) / 4;
        } else {
            let ppu_t0 = unsafe { sys::sceKernelGetSystemTimeLow() };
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
            vme_used = used_vme;
            let ppu_us = unsafe { sys::sceKernelGetSystemTimeLow() }.wrapping_sub(ppu_t0);
            last_ppu_us = (last_ppu_us * 3 + ppu_us) / 4;

            let ge_t0 = unsafe { sys::sceKernelGetSystemTimeLow() };
            rendered_frames_win += 1;
            let elapsed_before_vsync =
                unsafe { sys::sceKernelGetSystemTimeLow() }.wrapping_sub(frame_start_us);
            let wait_vblank =
                !turbo && cfg.frame_pace == FramePace::Auto60 && elapsed_before_vsync < 15_000;
            ge.present_edram_texture(
                tex_stride,
                cfg.display_mode,
                cfg.bilinear_filter,
                wait_vblank,
            );
            let ge_us = unsafe { sys::sceKernelGetSystemTimeLow() }.wrapping_sub(ge_t0);
            last_ge_us = (last_ge_us * 3 + ge_us) / 4;
        }

        let now_us = unsafe { sys::sceKernelGetSystemTimeLow() };
        let frame_us = now_us.wrapping_sub(frame_start_us).max(1);
        last_frame_us = (last_frame_us * 3 + frame_us) / 4;
        fps_x10 = (10_000_000u32 / last_frame_us.max(1000)).min(999);

        let win_us = now_us.wrapping_sub(win_start_us);
        if win_us >= 1_000_000 {
            vis_fps = (rendered_frames_win.saturating_mul(1_000_000)) / win_us;
            rendered_frames_win = 0;
            win_start_us = now_us;
        }

        // Update 16 KB Scratchpad SRAM telemetry counters
        unsafe {
            (*scratch).frame_counter = (*scratch).frame_counter.wrapping_add(1);
            (*scratch).allegrex_us = last_cpu_us;
            (*scratch).me_render_us = if me.is_dual_core() {
                me.last_me_render_us()
            } else {
                last_ppu_us
            };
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
