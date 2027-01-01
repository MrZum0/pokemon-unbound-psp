//! Pokemon Unbound PSP — Native Kernel-Mode Rust Runtime (`AndrewAltimit/rust-psp`).
//!
//! Three-Pipeline Hardware Architecture (guided by TheMrIron2's PSP Survival Guide):
//! 1. Allegrex 333MHz CPU + VFPU (`lv.q`/`sv.q`) + 16KB Scratchpad SRAM (`0x00010000`) + MIPS Dynarec
//! 2. Media Engine (MIST DMACPLUS / MeExecutor) Parallel PPU Renderer + VME 4-PE 24-bit Audio Mixer
//! 3. Graphics Engine (GE) Double-Buffered Command Lists + 4MB EDRAM Unlock (PSP-2000+) + Swizzled PSM_5551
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

// Kernel-mode module (0x1000) required for 4MB EDRAM unlock, Media Engine MIST/ME-Core,
// VME registers, and direct ♪ Note button access on CFW (ARK-4 / PRO / ME).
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
    // psp::power::set_clock_frequency(cpu, bus, pll)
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

    // Note button (kernel mode) OR SELECT+TRIANGLE (PPSSPP-friendly) opens Settings Overlay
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

fn psp_main() {
    psp::callback::setup_exit_callback().unwrap();
    input::enable_analog();

    let scratch = init_scratchpad();

    // 1. Load UNBOUND.PAK (auto-selects Full 32MB RAM on PSP-2000+ or 16KB LRU cache on PSP-1000)
    let pak = match load_unbound_pak() {
        Ok(p) => p,
        Err(msg) => {
            psp::dprintln!("Pokemon Unbound PSP — Startup Error:");
            psp::dprintln!("  {}", msg);
            psp::dprintln!(
                "Build UNBOUND.PAK using Unbound PSP Builder and copy PSP/GAME/UNBOUND_PSP/."
            );
            loop {
                psp::display::wait_vblank();
            }
        }
    };

    let mut cfg: RuntimeConfig = load_settings(pak.header.default_config);
    apply_clock_profile(cfg.clock_profile);

    // 2. Unlock 4 MB EDRAM on PSP-2000/3000/Go/Street (falls back cleanly to 2 MB on PSP-1000)
    let edram = init_edram(cfg.unlock_4mb_vram);
    let mut ge = GeRenderer::init(edram);

    // 3. Initialize Dual-Core Media Engine pipeline (MIST -> MeExecutor -> Allegrex fallback)
    let mut me = MediaEnginePipeline::init(edram.psp_model, cfg.use_media_engine);
    unsafe {
        (*scratch).active_me_backend = match me.backend {
            MeBackend::AllegrexFallback => 0,
            MeBackend::RustPspMeExecutor => 1,
            MeBackend::MistInjectedSyscall => 2,
        };
    }

    // 4. Reserve PSP 44.1 kHz stereo hardware audio channel (512 samples matching VME batch)
    let audio_ch = AudioChannel::reserve(AUDIO_BATCH_SAMPLES as i32, AudioFormat::Stereo).ok();

    // 5. Boot GBA hardware core + MIPS Allegrex JIT + Flash1M save slot + PSP RTC
    let keypad_tiles_offset = pak.header.keypad_tiles_offset;
    let mut gba = GbaSystem::new(pak.rom, &pak.hints);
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
    let mut menu_cursor: usize = 0;
    let mut rtc_sync_counter: u32 = 0;
    let mut save_flush_cooldown: u32 = 0;
    let mut me_in_flight = false;

    loop {
        ctrl.update();
        let (gba_keys, turbo, toggle_menu) = map_psp_buttons_to_gba(&ctrl, cfg.swap_ab);

        if toggle_menu {
            if me_in_flight {
                let _ = me.wait_and_get_output();
                me_in_flight = false;
            }
            settings_open = !settings_open;
            if !settings_open {
                save_settings(&cfg);
            }
        }

        if settings_open {
            // Simple, responsive on-screen PSP settings & hardware telemetry menu
            if ctrl.is_pressed(CtrlButtons::UP) {
                menu_cursor = if menu_cursor == 0 { 8 } else { menu_cursor - 1 };
            } else if ctrl.is_pressed(CtrlButtons::DOWN) {
                menu_cursor = (menu_cursor + 1) % 9;
            } else if ctrl.is_pressed(CtrlButtons::CROSS) || ctrl.is_pressed(CtrlButtons::RIGHT) {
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
                    5 => cfg.use_media_engine = !cfg.use_media_engine,
                    6 => cfg.use_vme_audio = !cfg.use_vme_audio,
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
                    }
                }
            } else if ctrl.is_pressed(CtrlButtons::CIRCLE) {
                settings_open = false;
                save_settings(&cfg);
            }

            let me_label = match me.backend {
                MeBackend::MistInjectedSyscall => "MIST (Dual-Core)",
                MeBackend::RustPspMeExecutor => "ME-Exec (Dual-Core)",
                MeBackend::AllegrexFallback => "Allegrex Fallback",
            };
            let (cpu_mhz, _, _) = cfg.clock_profile.clocks_mhz();
            psp::dprintln!(
                "=== POKEMON UNBOUND PSP SETTINGS ===\n\
                 HW: Model={} | VRAM={}MB{} | RAM={} | ME={}\n\
                 [{}] Display: {} | Filter: {} | A/B Swap: {}\n\
                 Turbo: {}x | Clock: {}MHz | ME: {} | VME: {} | Slot: {}\n\
                 (D-Pad: Select | X: Toggle | O/Note: Resume)",
                edram.psp_model,
                edram.total_bytes / (1024 * 1024),
                if edram.unlocked_4mb {
                    " (4MB Unlocked)"
                } else {
                    ""
                },
                if pak.resident_in_ram {
                    "64MB Full-ROM"
                } else {
                    "32MB LRU Cache"
                },
                me_label,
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
                if cfg.use_media_engine { "ON" } else { "OFF" },
                if cfg.use_vme_audio { "ON" } else { "OFF" },
                cfg.active_save_slot,
            );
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
                // Keep audio tempo normal during turbo by discarding extra turbo-step samples
                gba.apu_mut().clear_batch();
            }
            gba.step_frame_into_snapshot_with_sync(&mut snap, Some(flush_jit_icache));
        }

        // TRUE THREE-PIPELINE PARALLELISM (PSP Survival Guide / GBAdhoc architecture):
        // While Allegrex just finished stepping Frame N above, the Media Engine + VME
        // were concurrently rendering, swizzling, and mixing Frame N-1 in parallel!
        // Collect Frame N-1 output, submit it to the double-buffered GE, then immediately
        // dispatch Frame N to the Media Engine so ME renders Frame N while Allegrex runs N+1!
        let mut vme_used = false;
        if me_in_flight {
            let (swizzled_tex, stereo_pcm, used_vme) = me.wait_and_get_output();
            vme_used = used_vme;
            ge.present_frame(swizzled_tex, cfg.display_mode, cfg.bilinear_filter);

            if let Some(ref ch) = audio_ch {
                if stereo_pcm.len() >= AUDIO_BATCH_SAMPLES * 2 {
                    let _ = ch.output_blocking(AUDIO_VOLUME_MAX as i32, stereo_pcm);
                }
            }
        }

        // Kick off Frame N on the Media Engine (+ VME CGRA) asynchronously
        let audio_batch = gba.apu().batch.clone();
        gba.apu_mut().clear_batch();
        me.submit_frame(&snap, &audio_batch, cfg.use_media_engine, cfg.use_vme_audio);
        me_in_flight = true;

        // If running single-core Allegrex fallback, present immediately so there is zero extra latency
        if me.backend == MeBackend::AllegrexFallback || !cfg.use_media_engine {
            let (swizzled_tex, stereo_pcm, used_vme) = me.wait_and_get_output();
            vme_used = used_vme;
            ge.present_frame(swizzled_tex, cfg.display_mode, cfg.bilinear_filter);
            if let Some(ref ch) = audio_ch {
                if stereo_pcm.len() >= AUDIO_BATCH_SAMPLES * 2 {
                    let _ = ch.output_blocking(AUDIO_VOLUME_MAX as i32, stereo_pcm);
                }
            }
        }

        // Update Scratchpad SRAM telemetry counters
        unsafe {
            (*scratch).frame_counter = (*scratch).frame_counter.wrapping_add(1);
            (*scratch).active_vme_audio = u32::from(vme_used);
            (*scratch).jit_blocks_compiled = gba.dynarec.compiled_count;
        }

        // Debounced atomic Flash1M save flush (avoids thrashing Memory Stick on rapid sector writes)
        if gba.save_dirty() {
            if save_flush_cooldown == 0 {
                save_flush_cooldown = 45; // flush ~0.75s after last flash write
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
