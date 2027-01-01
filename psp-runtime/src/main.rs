//! Pokemon Unbound PSP — Native Sony PSP Rust Runtime (`AndrewAltimit/rust-psp`).
//!
//! Hardware-Accelerated Architecture (guided by TheMrIron2's PSP Survival Guide):
//! - User-mode EBOOT (`SceKernelPrimaryUserPartition`) unlocking full 64 MB RAM (`MEMSIZE=1`)
//!   on PSP-2000/3000/Go/Street & PPSSPP, with single-slab adaptive LRU ROM cache on PSP-1000
//! - Allegrex 333 MHz CPU + VFPU (`lv.q`/`sv.q`) + 16 KB Scratchpad SRAM (`0x00010000`) + MIPS Dynarec
//! - Double-buffered GE command lists + always-swizzled `PSM_5551` textures + 64-byte vertical `GU_SPRITES`
//! - Adaptive 4 MB / 2 MB EDRAM layout + hardware PSP RTC + 3 atomic Flash1M save slots + PSP X/O prompts
//!
//! AI NOTICE: Built with AI assistance; see README.md and LICENSE for disclosures & attributions.

#![no_std]
#![no_main]
#![feature(asm_experimental_arch)]

extern crate alloc;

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
use hw_edram::init_edram;
use hw_ge::GeRenderer;
use hw_me_mist::{MeBackend, MediaEnginePipeline};
use hw_rom_cache::load_unbound_pak;
use hw_rtc::current_psp_rtc;
use hw_saves::{load_save_slot, load_settings, save_settings, write_save_slot};
use hw_scratchpad::init_scratchpad;
use psp::audio::{AudioChannel, AudioFormat};
use psp::input::{self, Controller};
use psp::sys::{self, AUDIO_VOLUME_MAX, CtrlButtons};
use unbound_core::config::{ClockProfile, DisplayMode, RuntimeConfig, TurboSpeed};
use unbound_core::gba::apu::AUDIO_BATCH_SAMPLES;
use unbound_core::gba::ppu::PpuFrameSnapshot;
use unbound_core::gba::{GbaSystem, key};

// Standard user-mode PSP module (0x0000) so Rust's global allocator targets User Partition 2
// (up to 52 MB with MEMSIZE=1) instead of the tiny ~512 KB Kernel Partition 1.
#[cfg(not(feature = "kernel-hw"))]
psp::module!("PokemonUnboundPSP", 1, 0);
#[cfg(feature = "kernel-hw")]
psp::module_kernel!("PokemonUnboundPSP", 1, 0);

const ANALOG_DEADZONE: f32 = 0.35;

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

    let scratch = init_scratchpad();

    // 1. Load UNBOUND.PAK into User Partition 2 (Full 32 MB RAM on PSP-2000+/PPSSPP or adaptive LRU slab)
    let pak = match load_unbound_pak() {
        Ok(p) => p,
        Err(msg) => halt_with_error(msg),
    };

    let mut cfg: RuntimeConfig = load_settings(pak.header.default_config);
    apply_clock_profile(cfg.clock_profile);

    // 2. Initialize EDRAM layout (uses 4 MB if exposed by firmware, clean 2 MB layout otherwise)
    let edram = init_edram(cfg.unlock_4mb_vram);
    let mut ge = GeRenderer::init(edram);

    // 3. Initialize PPU/Swizzle/Audio pipeline in User Partition 2
    let mut me = match MediaEnginePipeline::init(edram.psp_model, cfg.use_media_engine) {
        Some(p) => p,
        None => halt_with_error("Failed to allocate PPU render buffer in user memory"),
    };
    unsafe {
        (*scratch).active_me_backend = match me.backend {
            MeBackend::AllegrexUserMode => 0,
            MeBackend::MistInjectedSyscall => 2,
        };
    }

    // 4. Reserve PSP 44.1 kHz stereo hardware audio channel (512 samples)
    let audio_ch = AudioChannel::reserve(AUDIO_BATCH_SAMPLES as i32, AudioFormat::Stereo).ok();

    // 5. Boot GBA hardware core + MIPS Allegrex JIT + Flash1M save slot + PSP RTC
    let keypad_tiles_offset = pak.header.keypad_tiles_offset;
    let mut gba = Box::new(GbaSystem::new(pak.rom, &pak.hints));
    gba.dynarec_enabled = cfg.use_mips_dynarec;
    if cfg.psp_button_prompts {
        gba.sync_psp_keypad_icons(keypad_tiles_offset, cfg.swap_ab);
    }
    if let Some(save_data) = load_save_slot(cfg.active_save_slot) {
        gba.load_save(&save_data);
    }

    let mut snap = PpuFrameSnapshot::boxed_new();
    let mut ctrl = Controller::new();
    let mut settings_open = false;
    let mut settings_dirty = false;
    let mut menu_cursor: usize = 0;
    let mut rtc_sync_counter: u32 = 0;
    let mut save_flush_cooldown: u32 = 0;

    loop {
        ctrl.update();
        let (gba_keys, turbo, toggle_menu) = map_psp_buttons_to_gba(&ctrl, cfg.swap_ab);

        if toggle_menu {
            settings_open = !settings_open;
            if settings_open {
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
                     HW: VRAM={}MB{} | RAM={} ({}KB free)\n\
                     [{}] 0:Display={} | 1:Filter={} | 2:Swap={}\n\
                     3:Turbo={}x | 4:Clock={}MHz | 5:JIT={} | 6:Prompts={} | 7:Slot={}\n\
                     (D-Pad: Move | X: Toggle | O or SELECT+TRIANGLE: Resume)",
                    edram.total_bytes / (1024 * 1024),
                    if edram.unlocked_4mb { " (4MB)" } else { "" },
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
        snap.wide_mode = u32::from(cfg.display_mode == DisplayMode::SmartWide282x160);

        // Execute 1 frame normally, or 2x/3x frames when holding Square (Turbo)
        let steps = if turbo {
            cfg.turbo_speed.multiplier()
        } else {
            1
        };
        for s in 0..steps {
            if s > 0 {
                gba.apu_mut().clear_batch();
            }
            gba.step_frame_into_snapshot_with_sync(&mut snap, Some(flush_jit_icache));
        }

        // Render GBA frame, swizzle to PSP PSM_5551, mix audio batch, and present via GE
        let audio_batch = gba.apu().batch.clone();
        gba.apu_mut().clear_batch();
        me.submit_frame(&snap, &audio_batch, cfg.use_media_engine, cfg.use_vme_audio);

        let (swizzled_tex, stereo_pcm, vme_used) = me.wait_and_get_output();
        ge.present_frame(swizzled_tex, cfg.display_mode, cfg.bilinear_filter);

        if let Some(ref ch) = audio_ch {
            if stereo_pcm.len() >= AUDIO_BATCH_SAMPLES * 2 {
                let _ = ch.output_blocking(AUDIO_VOLUME_MAX as i32, stereo_pcm);
            }
        }

        // Update 16 KB Scratchpad SRAM telemetry counters
        unsafe {
            (*scratch).frame_counter = (*scratch).frame_counter.wrapping_add(1);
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
