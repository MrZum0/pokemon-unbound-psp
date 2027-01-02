//! Cross-platform native desktop GUI (macOS, Windows, Linux) using eframe/egui + rfd.

use eframe::egui::{self, Color32, CornerRadius, RichText, Stroke, TextureHandle, Vec2};
use psp_pack::artwork::{
    ICON0_HEIGHT, ICON0_WIDTH, PIC1_HEIGHT, PIC1_WIDTH, generate_default_icon0_png,
    generate_default_pic1_png, prepare_custom_png,
};
use psp_pack::deploy::{
    BuildReport, BuildRequest, MePrxSource, PatchSource, PspDrive, RuntimeSource,
    copy_build_to_psp, detect_psp_drives, execute_build_pipeline,
};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::mpsc::{self, Receiver};
use unbound_core::config::{ClockProfile, DisplayMode, FramePace, RuntimeConfig, TurboSpeed};
use unbound_patcher::rom::{RomKind, extract_ups_from_zip, inspect_gba_rom};
use unbound_patcher::ups::inspect_ups;

#[derive(Clone, Copy, PartialEq, Eq)]
enum GuiRuntimeMode {
    EmbeddedRuntime,
    CompileCargoPsp,
    PrebuiltBinary,
}

enum WorkerEvent {
    Progress(f32, String),
    Done(Result<BuildReport, String>),
}

struct ValidationBadge {
    ok: bool,
    warning: bool,
    message: String,
}

pub struct UnboundBuilderApp {
    rom_path: Option<PathBuf>,
    rom_badge: Option<ValidationBadge>,
    patch_path: Option<PathBuf>,
    patch_badge: Option<ValidationBadge>,
    already_patched: bool,
    allow_non_squirrels: bool,

    output_dir: PathBuf,
    folder_name: String,
    xmb_title: String,
    custom_icon0: Option<PathBuf>,
    custom_pic1: Option<PathBuf>,
    custom_snd0: Option<PathBuf>,

    runtime_mode: GuiRuntimeMode,
    runtime_crate_dir: PathBuf,
    prebuilt_runtime_path: Option<PathBuf>,
    cargo_psp_detected: bool,

    config: RuntimeConfig,
    psp_drives: Vec<PspDrive>,
    selected_drive: usize,

    building: bool,
    progress: f32,
    status_line: String,
    logs: Vec<String>,
    worker_rx: Option<Receiver<WorkerEvent>>,
    last_report: Option<BuildReport>,
    copy_status: Option<String>,

    icon0_tex: Option<TextureHandle>,
    pic1_tex: Option<TextureHandle>,
    art_dirty: bool,
    show_about: bool,
}

fn find_default_runtime_dir() -> PathBuf {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let direct = cwd.join("psp-runtime");
    if direct.join("Cargo.toml").is_file() {
        return direct;
    }
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors().take(5) {
            let cand = anc.join("psp-runtime");
            if cand.join("Cargo.toml").is_file() {
                return cand;
            }
        }
    }
    PathBuf::from("psp-runtime")
}

fn detect_cargo_psp() -> bool {
    Command::new("cargo-psp")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn decode_png_to_color_image(png_bytes: &[u8]) -> Option<egui::ColorImage> {
    let img = image::load_from_memory(png_bytes).ok()?.to_rgba8();
    let size = [img.width() as usize, img.height() as usize];
    Some(egui::ColorImage::from_rgba_unmultiplied(size, img.as_raw()))
}

impl Default for UnboundBuilderApp {
    fn default() -> Self {
        let output_dir = std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join("out");
        let runtime_crate_dir = find_default_runtime_dir();
        let cargo_psp_detected = detect_cargo_psp();
        let psp_drives = detect_psp_drives();

        Self {
            rom_path: None,
            rom_badge: None,
            patch_path: None,
            patch_badge: None,
            already_patched: false,
            allow_non_squirrels: false,
            output_dir,
            folder_name: "UNBOUND_PSP".to_string(),
            xmb_title: "Pokemon Unbound PSP".to_string(),
            custom_icon0: None,
            custom_pic1: None,
            custom_snd0: None,
            runtime_mode: if crate::EMBEDDED_RUNTIME_PBP.is_some() {
                GuiRuntimeMode::EmbeddedRuntime
            } else if cargo_psp_detected {
                GuiRuntimeMode::CompileCargoPsp
            } else {
                GuiRuntimeMode::PrebuiltBinary
            },
            runtime_crate_dir,
            prebuilt_runtime_path: None,
            cargo_psp_detected,
            config: RuntimeConfig::default(),
            psp_drives,
            selected_drive: 0,
            building: false,
            progress: 0.0,
            status_line: "Drop your FireRed 1.0 (Squirrels) ROM and Pokemon Unbound .ups/.zip patch to begin.".to_string(),
            logs: Vec::new(),
            worker_rx: None,
            last_report: None,
            copy_status: None,
            icon0_tex: None,
            pic1_tex: None,
            art_dirty: true,
            show_about: false,
        }
    }
}

impl UnboundBuilderApp {
    fn set_rom_path(&mut self, path: PathBuf) {
        self.rom_badge = match std::fs::read(&path) {
            Ok(bytes) => match inspect_gba_rom(&bytes) {
                Ok(info) => match info.kind {
                    RomKind::FireRed10Squirrels => Some(ValidationBadge {
                        ok: true,
                        warning: false,
                        message: format!(
                            "Verified: Pokemon FireRed 1.0 Squirrels ({:.1} MB, CRC32 {:#010x})",
                            info.size as f64 / (1024.0 * 1024.0),
                            info.crc32
                        ),
                    }),
                    RomKind::FireRed11Unsupported => Some(ValidationBadge {
                        ok: false,
                        warning: true,
                        message: "Detected FireRed v1.1 — Pokemon Unbound requires FireRed v1.0 (USA, Squirrels #1636).".to_string(),
                    }),
                    RomKind::PokemonUnboundPatched => {
                        self.already_patched = true;
                        Some(ValidationBadge {
                            ok: true,
                            warning: false,
                            message: format!(
                                "Detected pre-patched Pokemon Unbound ROM ({:.1} MB, RTC={}, Flash1M={})",
                                info.size as f64 / (1024.0 * 1024.0),
                                info.has_rtc_gpio,
                                info.has_flash_1m_marker
                            ),
                        })
                    }
                    _ => Some(ValidationBadge {
                        ok: false,
                        warning: true,
                        message: format!(
                            "Non-Squirrels GBA ROM '{}' ({}) — SHA-1 {}",
                            info.title,
                            String::from_utf8_lossy(&info.game_code),
                            &info.sha1_hex[..12]
                        ),
                    }),
                },
                Err(e) => Some(ValidationBadge {
                    ok: false,
                    warning: false,
                    message: format!("Invalid GBA ROM: {e}"),
                }),
            },
            Err(e) => Some(ValidationBadge {
                ok: false,
                warning: false,
                message: format!("Could not read file: {e}"),
            }),
        };
        self.rom_path = Some(path);
    }

    fn set_patch_path(&mut self, path: PathBuf) {
        self.already_patched = false;
        self.patch_badge = match std::fs::read(&path) {
            Ok(bytes) => {
                let ups_res = if bytes.starts_with(b"PK\x03\x04") {
                    extract_ups_from_zip(&bytes).map(|(n, b)| (Some(n), b))
                } else {
                    Ok((None, bytes))
                };
                match ups_res {
                    Ok((inner_name, ups_bytes)) => match inspect_ups(&ups_bytes) {
                        Ok(meta) => Some(ValidationBadge {
                            ok: true,
                            warning: false,
                            message: format!(
                                "Valid UPS1 patch{} ({:.0} MB -> {:.0} MB, output CRC32 {:#010x})",
                                inner_name.map(|n| format!(" [{n}]")).unwrap_or_default(),
                                meta.input_size as f64 / (1024.0 * 1024.0),
                                meta.output_size as f64 / (1024.0 * 1024.0),
                                meta.output_crc32
                            ),
                        }),
                        Err(e) => Some(ValidationBadge {
                            ok: false,
                            warning: false,
                            message: format!("Invalid UPS patch: {e}"),
                        }),
                    },
                    Err(e) => Some(ValidationBadge {
                        ok: false,
                        warning: false,
                        message: format!("ZIP error: {e}"),
                    }),
                }
            }
            Err(e) => Some(ValidationBadge {
                ok: false,
                warning: false,
                message: format!("Could not read file: {e}"),
            }),
        };
        self.patch_path = Some(path);
    }

    fn refresh_art_previews(&mut self, ctx: &egui::Context) {
        if !self.art_dirty {
            return;
        }
        self.art_dirty = false;

        let icon_png = self
            .custom_icon0
            .as_ref()
            .and_then(|p| std::fs::read(p).ok())
            .and_then(|b| prepare_custom_png(&b, ICON0_WIDTH, ICON0_HEIGHT).ok())
            .or_else(|| generate_default_icon0_png().ok());

        if let Some(png) = icon_png
            && let Some(img) = decode_png_to_color_image(&png)
        {
            self.icon0_tex = Some(ctx.load_texture("icon0", img, egui::TextureOptions::LINEAR));
        }

        let pic1_png = self
            .custom_pic1
            .as_ref()
            .and_then(|p| std::fs::read(p).ok())
            .and_then(|b| prepare_custom_png(&b, PIC1_WIDTH, PIC1_HEIGHT).ok())
            .or_else(|| generate_default_pic1_png().ok());

        if let Some(png) = pic1_png
            && let Some(img) = decode_png_to_color_image(&png)
        {
            self.pic1_tex = Some(ctx.load_texture("pic1", img, egui::TextureOptions::LINEAR));
        }
    }

    fn start_build(&mut self, ctx: &egui::Context) {
        let Some(rom_path) = self.rom_path.clone() else {
            self.status_line = "Please select a Pokemon FireRed 1.0 ROM first.".to_string();
            return;
        };

        let patch_source = if self.already_patched {
            PatchSource::AlreadyPatchedUnboundRom
        } else {
            let Some(patch_path) = self.patch_path.clone() else {
                self.status_line =
                    "Please select the Pokemon Unbound .ups (or .zip) patch.".to_string();
                return;
            };
            PatchSource::UpsPatchFile(patch_path)
        };

        let runtime_source = match self.runtime_mode {
            GuiRuntimeMode::EmbeddedRuntime => {
                if let Some(bytes) = crate::EMBEDDED_RUNTIME_PBP {
                    RuntimeSource::EmbeddedPbp(bytes)
                } else {
                    self.status_line =
                        "No built-in PSP runtime embedded in this dev build; select a prebuilt EBOOT.PBP or compile with cargo-psp."
                            .to_string();
                    return;
                }
            }
            GuiRuntimeMode::CompileCargoPsp => RuntimeSource::CompileWithCargoPsp {
                runtime_crate_dir: self.runtime_crate_dir.clone(),
            },
            GuiRuntimeMode::PrebuiltBinary => {
                let Some(path) = self.prebuilt_runtime_path.clone() else {
                    self.status_line =
                        "Select a prebuilt runtime EBOOT.PBP/DATA.PSP or switch to Compile with cargo-psp."
                            .to_string();
                    return;
                };
                RuntimeSource::PrebuiltPbpOrPrx(path)
            }
        };

        let me_prx_source = match crate::EMBEDDED_ME_PRX {
            Some(bytes) => MePrxSource::Embedded(bytes),
            None => MePrxSource::None,
        };

        let req = BuildRequest {
            firered_rom_path: rom_path,
            patch_source,
            output_dir: self.output_dir.clone(),
            folder_name: self.folder_name.clone(),
            xmb_title: self.xmb_title.clone(),
            custom_icon0: self.custom_icon0.clone(),
            custom_pic1: self.custom_pic1.clone(),
            custom_snd0: self.custom_snd0.clone(),
            allow_non_squirrels_base: self.allow_non_squirrels,
            runtime_config: self.config,
            runtime_source,
            me_prx_source,
        };

        self.building = true;
        self.progress = 0.02;
        self.logs.clear();
        self.last_report = None;
        self.copy_status = None;
        self.status_line = "Starting PSP port build...".to_string();

        let (tx, rx) = mpsc::channel();
        self.worker_rx = Some(rx);
        let repaint_ctx = ctx.clone();

        std::thread::spawn(move || {
            let tx_prog = tx.clone();
            let ctx_prog = repaint_ctx.clone();
            let res = execute_build_pipeline(&req, move |p, msg| {
                let _ = tx_prog.send(WorkerEvent::Progress(p, msg.to_string()));
                ctx_prog.request_repaint();
            })
            .map_err(|e| e.to_string());

            let _ = tx.send(WorkerEvent::Done(res));
            repaint_ctx.request_repaint();
        });
    }

    fn poll_worker(&mut self) {
        if let Some(rx) = &self.worker_rx {
            while let Ok(ev) = rx.try_recv() {
                match ev {
                    WorkerEvent::Progress(p, msg) => {
                        self.progress = p;
                        self.status_line = msg.clone();
                        self.logs
                            .push(format!("[{:>3}%] {}", (p * 100.0) as u32, msg));
                    }
                    WorkerEvent::Done(Ok(report)) => {
                        self.building = false;
                        self.progress = 1.0;
                        self.status_line =
                            format!("Ready! Output written to {}", report.game_folder.display());
                        self.logs.push(format!(
                            "Done: EBOOT.PBP + UNBOUND.PAK ({:.1} MB ROM, {} dynarec hints, {} PSP icon sheet(s), {} text prompt(s))",
                            report.patched_rom_size as f64 / (1024.0 * 1024.0),
                            report.block_hint_count,
                            report.keypad_sheets_patched,
                            report.text_prompts_patched,
                        ));
                        self.last_report = Some(report);
                    }
                    WorkerEvent::Done(Err(err)) => {
                        self.building = false;
                        self.status_line = format!("Build failed: {err}");
                        self.logs.push(format!("ERROR: {err}"));
                    }
                }
            }
        }
        if !self.building {
            self.worker_rx = None;
        }
    }

    fn handle_dropped_files(&mut self, ctx: &egui::Context) {
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .filter_map(|f| f.path.clone())
                .collect()
        });
        for path in dropped {
            let ext = path
                .extension()
                .map(|e| e.to_string_lossy().to_ascii_lowercase())
                .unwrap_or_default();
            match ext.as_str() {
                "gba" => self.set_rom_path(path),
                "ups" | "zip" => self.set_patch_path(path),
                "pbp" | "prx" | "psp" => {
                    self.prebuilt_runtime_path = Some(path);
                    self.runtime_mode = GuiRuntimeMode::PrebuiltBinary;
                }
                _ => {}
            }
        }
    }
}

fn render_badge(ui: &mut egui::Ui, badge: &ValidationBadge) {
    let color = if badge.ok {
        Color32::from_rgb(108, 232, 152)
    } else if badge.warning {
        Color32::from_rgb(245, 198, 92)
    } else {
        Color32::from_rgb(245, 108, 118)
    };
    ui.label(RichText::new(&badge.message).color(color).size(12.0));
}

fn card_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(Color32::from_rgb(23, 26, 42))
        .stroke(Stroke::new(1.0_f32, Color32::from_rgb(56, 62, 98)))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(egui::Margin::same(12))
}

fn display_path_or_none(path: &Option<PathBuf>) -> String {
    path.as_ref()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "Not selected".to_string())
}

fn open_folder_in_os(path: &Path) {
    #[cfg(target_os = "macos")]
    let _ = Command::new("open").arg(path).spawn();
    #[cfg(target_os = "linux")]
    let _ = Command::new("xdg-open").arg(path).spawn();
    #[cfg(target_os = "windows")]
    let _ = Command::new("explorer").arg(path).spawn();
}

impl eframe::App for UnboundBuilderApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_worker();
        self.handle_dropped_files(ctx);
        self.refresh_art_previews(ctx);

        let mut style = (*ctx.style()).clone();
        style.visuals = egui::Visuals::dark();
        style.visuals.panel_fill = Color32::from_rgb(14, 16, 28);
        style.visuals.window_fill = Color32::from_rgb(18, 20, 34);
        ctx.set_style(style);

        // Top Header Bar
        egui::TopBottomPanel::top("header")
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgb(18, 20, 36))
                    .inner_margin(egui::Margin::symmetric(16, 12)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        ui.label(
                            RichText::new("POKEMON UNBOUND PSP BUILDER")
                                .size(20.0)
                                .strong()
                                .color(Color32::from_rgb(248, 214, 124)),
                        );
                        ui.label(
                            RichText::new(
                                "Native Rust PSP Port Packager — Media Engine (MIST) • VME Audio • 4MB VRAM • GE Double-List • MIPS Dynarec",
                            )
                            .size(11.5)
                            .color(Color32::from_rgb(174, 180, 218)),
                        );
                    });
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("About & AI Disclosure").clicked() {
                            self.show_about = !self.show_about;
                        }
                    });
                });
            });

        // Bottom Disclosure & Action Footer
        egui::TopBottomPanel::bottom("footer")
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgb(18, 20, 36))
                    .inner_margin(egui::Margin::symmetric(16, 8)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(
                            "AI Disclosure: Built with AI assistance. Bring your own legal FireRed ROM & Unbound patch — no copyrighted assets included.",
                        )
                        .size(11.0)
                        .color(Color32::from_rgb(156, 162, 198)),
                    );
                });
            });

        egui::CentralPanel::default().show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                ui.spacing_mut().item_spacing = Vec2::new(10.0, 10.0);

                // STEP 1: ROM & PATCH INPUTS
                card_frame().show(ui, |ui| {
                    ui.label(
                        RichText::new("1. Game Inputs (Drag & Drop .gba / .ups / .zip)")
                            .strong()
                            .size(14.5)
                            .color(Color32::from_rgb(228, 224, 255)),
                    );
                    ui.add_space(4.0);

                    ui.horizontal(|ui| {
                        ui.label("FireRed 1.0 (Squirrels) ROM:");
                        if ui.button("Browse .gba...").clicked()
                            && let Some(p) = rfd::FileDialog::new()
                                .add_filter("GBA ROM", &["gba"])
                                .pick_file()
                        {
                            self.set_rom_path(p);
                        }
                        ui.label(
                            RichText::new(display_path_or_none(&self.rom_path))
                                .monospace()
                                .size(11.5),
                        );
                    });
                    if let Some(badge) = &self.rom_badge {
                        render_badge(ui, badge);
                    }

                    ui.add_space(4.0);
                    ui.checkbox(
                        &mut self.already_patched,
                        "Input ROM is already a patched Pokemon Unbound .gba file",
                    );

                    if !self.already_patched {
                        ui.horizontal(|ui| {
                            ui.label("Pokemon Unbound Patch:");
                            if ui.button("Browse .ups / .zip...").clicked()
                                && let Some(p) = rfd::FileDialog::new()
                                    .add_filter("UPS Patch or ZIP", &["ups", "zip"])
                                    .pick_file()
                            {
                                self.set_patch_path(p);
                            }
                            ui.label(
                                RichText::new(display_path_or_none(&self.patch_path))
                                    .monospace()
                                    .size(11.5),
                            );
                        });
                        if let Some(badge) = &self.patch_badge {
                            render_badge(ui, badge);
                        }
                        ui.checkbox(
                            &mut self.allow_non_squirrels,
                            "Allow non-Squirrels base ROM (advanced / custom patches only)",
                        );
                    }
                });

                // STEP 2: PSP HARDWARE & DISPLAY PROFILE
                card_frame().show(ui, |ui| {
                    ui.label(
                        RichText::new("2. PSP Hardware Acceleration & Display Profile")
                            .strong()
                            .size(14.5)
                            .color(Color32::from_rgb(228, 224, 255)),
                    );
                    ui.add_space(4.0);

                    ui.columns(2, |cols| {
                        cols[0].checkbox(
                            &mut self.config.use_media_engine,
                            "Media Engine (MIST / ME-Core) Parallel PPU",
                        );
                        cols[0].checkbox(
                            &mut self.config.use_vme_audio,
                            "Virtual Mobile Engine (VME) 4-PE Audio Mixer",
                        );
                        cols[0].checkbox(
                            &mut self.config.unlock_4mb_vram,
                            "Unlock 4 MB EDRAM on PSP-2000/3000/Go",
                        );
                        cols[0].checkbox(
                            &mut self.config.use_mips_dynarec,
                            "MIPS Allegrex JIT Dynarec (16 KB I-Cache safe)",
                        );
                        cols[0].checkbox(
                            &mut self.config.psp_button_prompts,
                            "Replace GBA A/B button prompts with PSP Cross/Circle icons & text",
                        );

                        cols[1].horizontal(|ui| {
                            ui.label("Display:");
                            egui::ComboBox::from_id_salt("display_mode")
                                .selected_text(self.config.display_mode.label())
                                .show_ui(ui, |ui| {
                                    for m in [
                                        DisplayMode::SmartWide282x160,
                                        DisplayMode::Aspect408x272,
                                        DisplayMode::WideFit480x272,
                                        DisplayMode::Integer240x160,
                                    ] {
                                        ui.selectable_value(
                                            &mut self.config.display_mode,
                                            m,
                                            m.label(),
                                        );
                                    }
                                });
                        });

                        cols[1].horizontal(|ui| {
                            ui.label("Frame Pace:");
                            egui::ComboBox::from_id_salt("frame_pace")
                                .selected_text(self.config.frame_pace.label())
                                .show_ui(ui, |ui| {
                                    for p in
                                        [FramePace::Auto60, FramePace::Steady30, FramePace::Perf20]
                                    {
                                        ui.selectable_value(
                                            &mut self.config.frame_pace,
                                            p,
                                            p.label(),
                                        );
                                    }
                                });
                        });

                        cols[1].horizontal(|ui| {
                            ui.label("CPU Clock:");
                            egui::ComboBox::from_id_salt("clock_profile")
                                .selected_text(match self.config.clock_profile {
                                    ClockProfile::Mhz333 => "333 MHz (Max Performance)",
                                    ClockProfile::Mhz266 => "266 MHz (Balanced)",
                                    ClockProfile::Mhz222 => "222 MHz (Battery / Profiling)",
                                })
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(
                                        &mut self.config.clock_profile,
                                        ClockProfile::Mhz333,
                                        "333 MHz (Max Performance)",
                                    );
                                    ui.selectable_value(
                                        &mut self.config.clock_profile,
                                        ClockProfile::Mhz266,
                                        "266 MHz (Balanced)",
                                    );
                                    ui.selectable_value(
                                        &mut self.config.clock_profile,
                                        ClockProfile::Mhz222,
                                        "222 MHz (Battery / Profiling)",
                                    );
                                });
                        });

                        cols[1].horizontal(|ui| {
                            ui.checkbox(&mut self.config.bilinear_filter, "Smooth Filter");
                            ui.checkbox(&mut self.config.swap_ab, "Swap X/O");
                            ui.label("Turbo:");
                            egui::ComboBox::from_id_salt("turbo")
                                .selected_text(format!("{}x", self.config.turbo_speed.multiplier()))
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(
                                        &mut self.config.turbo_speed,
                                        TurboSpeed::X2,
                                        "2x",
                                    );
                                    ui.selectable_value(
                                        &mut self.config.turbo_speed,
                                        TurboSpeed::X3,
                                        "3x",
                                    );
                                });
                        });
                    });
                });

                // STEP 3: XMB ARTWORK & RUNTIME SOURCE
                card_frame().show(ui, |ui| {
                    ui.label(
                        RichText::new("3. PSP XMB Packaging & Runtime Binary")
                            .strong()
                            .size(14.5)
                            .color(Color32::from_rgb(228, 224, 255)),
                    );
                    ui.add_space(4.0);

                    ui.columns(2, |cols| {
                        cols[0].horizontal(|ui| {
                            ui.label("XMB Title:");
                            ui.text_edit_singleline(&mut self.xmb_title);
                        });
                        cols[0].horizontal(|ui| {
                            ui.label("Game Folder:");
                            ui.text_edit_singleline(&mut self.folder_name);
                        });

                        cols[0].add_space(4.0);
                        cols[0].horizontal(|ui| {
                            if ui.button("Custom ICON0.PNG...").clicked()
                                && let Some(p) = rfd::FileDialog::new()
                                    .add_filter("PNG", &["png"])
                                    .pick_file()
                            {
                                self.custom_icon0 = Some(p);
                                self.art_dirty = true;
                            }
                            if ui.button("Custom PIC1.PNG...").clicked()
                                && let Some(p) = rfd::FileDialog::new()
                                    .add_filter("PNG", &["png"])
                                    .pick_file()
                            {
                                self.custom_pic1 = Some(p);
                                self.art_dirty = true;
                            }
                            if (self.custom_icon0.is_some() || self.custom_pic1.is_some())
                                && ui.button("Reset Art").clicked()
                            {
                                self.custom_icon0 = None;
                                self.custom_pic1 = None;
                                self.art_dirty = true;
                            }
                        });

                        cols[0].add_space(6.0);
                        if let Some(embedded) = crate::EMBEDDED_RUNTIME_PBP {
                            cols[0].radio_value(
                                &mut self.runtime_mode,
                                GuiRuntimeMode::EmbeddedRuntime,
                                format!(
                                    "Built-in native Rust PSP runtime ({} KB — ready to go!)",
                                    embedded.len() / 1024
                                ),
                            );
                        }
                        cols[0].radio_value(
                            &mut self.runtime_mode,
                            GuiRuntimeMode::CompileCargoPsp,
                            format!(
                                "Compile Rust PSP runtime with cargo-psp {}",
                                if self.cargo_psp_detected {
                                    "(detected)"
                                } else {
                                    "(not on PATH)"
                                }
                            ),
                        );
                        cols[0].radio_value(
                            &mut self.runtime_mode,
                            GuiRuntimeMode::PrebuiltBinary,
                            "Pack with prebuilt runtime EBOOT.PBP / DATA.PSP (fast)",
                        );

                        if self.runtime_mode == GuiRuntimeMode::PrebuiltBinary {
                            cols[0].horizontal(|ui| {
                                if ui.button("Select Prebuilt Runtime...").clicked()
                                    && let Some(p) = rfd::FileDialog::new()
                                        .add_filter("PSP Binary", &["pbp", "PBP", "prx", "psp"])
                                        .pick_file()
                                {
                                    self.prebuilt_runtime_path = Some(p);
                                }
                                ui.label(
                                    RichText::new(display_path_or_none(
                                        &self.prebuilt_runtime_path,
                                    ))
                                    .size(11.0),
                                );
                            });
                        }

                        // Live XMB preview thumbnails
                        cols[1].label(
                            RichText::new("Live PSP XMB Preview (ICON0 144x80 & PIC1 480x272)")
                                .size(11.5)
                                .color(Color32::from_rgb(176, 182, 220)),
                        );
                        cols[1].horizontal(|ui| {
                            if let Some(tex) = &self.icon0_tex {
                                ui.image((tex.id(), Vec2::new(108.0, 60.0)));
                            }
                            if let Some(tex) = &self.pic1_tex {
                                ui.image((tex.id(), Vec2::new(192.0, 108.0)));
                            }
                        });
                    });
                });

                // STEP 4: OUTPUT, BUILD & PSP DEPLOYMENT
                card_frame().show(ui, |ui| {
                    ui.label(
                        RichText::new("4. Build & Copy to PSP Memory Stick")
                            .strong()
                            .size(14.5)
                            .color(Color32::from_rgb(228, 224, 255)),
                    );
                    ui.add_space(4.0);

                    ui.horizontal(|ui| {
                        ui.label("Output Folder:");
                        if ui.button("Choose Folder...").clicked()
                            && let Some(d) = rfd::FileDialog::new().pick_folder()
                        {
                            self.output_dir = d;
                        }
                        ui.label(RichText::new(self.output_dir.display().to_string()).monospace());
                    });

                    ui.horizontal(|ui| {
                        ui.label("Connected PSP USB:");
                        if ui.button("Refresh").clicked() {
                            self.psp_drives = detect_psp_drives();
                            self.selected_drive = 0;
                        }
                        if self.psp_drives.is_empty() {
                            ui.label(
                                RichText::new("No PSP Memory Stick detected (optional)")
                                    .color(Color32::from_rgb(155, 160, 190)),
                            );
                        } else {
                            let label = self.psp_drives[self.selected_drive].label.clone();
                            egui::ComboBox::from_id_salt("psp_drive")
                                .selected_text(label)
                                .show_ui(ui, |ui| {
                                    for (i, d) in self.psp_drives.iter().enumerate() {
                                        ui.selectable_value(
                                            &mut self.selected_drive,
                                            i,
                                            format!("{} ({})", d.label, d.root.display()),
                                        );
                                    }
                                });
                        }
                    });

                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        let build_btn = egui::Button::new(
                            RichText::new(if self.building {
                                "Building PSP Port..."
                            } else {
                                "Build Native PSP Port"
                            })
                            .strong()
                            .size(15.0)
                            .color(Color32::from_rgb(18, 16, 28)),
                        )
                        .fill(Color32::from_rgb(245, 206, 114))
                        .min_size(Vec2::new(210.0, 34.0));

                        if ui.add_enabled(!self.building, build_btn).clicked() {
                            self.start_build(ctx);
                        }

                        if let Some(report) = self.last_report.clone() {
                            if ui.button("Open Output Folder").clicked() {
                                open_folder_in_os(&report.game_folder);
                            }
                            if let Some(drive) = self.psp_drives.get(self.selected_drive).cloned()
                                && ui.button("Copy to PSP Memory Stick").clicked()
                            {
                                match copy_build_to_psp(&report.game_folder, &drive) {
                                    Ok(dst) => {
                                        self.copy_status = Some(format!(
                                            "Copied to {} (existing saves preserved!)",
                                            dst.display()
                                        ));
                                    }
                                    Err(e) => {
                                        self.copy_status = Some(format!("Copy failed: {e}"));
                                    }
                                }
                            }
                        }
                    });

                    ui.add_space(6.0);
                    ui.add(
                        egui::ProgressBar::new(self.progress)
                            .text(&self.status_line)
                            .animate(self.building),
                    );

                    if let Some(cs) = &self.copy_status {
                        ui.label(
                            RichText::new(cs)
                                .color(Color32::from_rgb(120, 232, 164))
                                .size(12.0),
                        );
                    }

                    if !self.logs.is_empty() {
                        ui.add_space(4.0);
                        egui::ScrollArea::vertical()
                            .max_height(110.0)
                            .stick_to_bottom(true)
                            .show(ui, |ui| {
                                for line in &self.logs {
                                    ui.label(
                                        RichText::new(line)
                                            .monospace()
                                            .size(11.0)
                                            .color(Color32::from_rgb(196, 202, 232)),
                                    );
                                }
                            });
                    }
                });
            });
        });

        if self.show_about {
            egui::Window::new("About Pokemon Unbound PSP")
                .collapsible(false)
                .resizable(false)
                .show(ctx, |ui| {
                    ui.label(
                        RichText::new("AI-Assisted Creation Disclaimer")
                            .strong()
                            .color(Color32::from_rgb(248, 214, 124)),
                    );
                    ui.label(
                        "AI was used in the creation of this software (architecture, Rust desktop GUI/CLI, \
                         no_std GBA core, MIPS dynarec, and PSP hardware pipelines). Review and test builds \
                         carefully on custom-firmware PSP hardware.",
                    );
                    ui.separator();
                    ui.label(RichText::new("Credits & Open-Source Attributions").strong());
                    ui.label("• mcidclan (MIT) — PSP Media Engine Custom Core, MIST, VME, & 4MB EDRAM unlock");
                    ui.label("• AndrewAltimit & overdrivenpotato (MIT) — rust-psp modernized Rust PSP SDK");
                    ui.label("• TheMrIron2 — PSP Survival Guide (Hardware Optimisation)");
                    ui.label("• JustKidding23 — Pokemon-FireRed-PSP standalone PSP UX inspiration");
                    ui.label("• ShoshinFauteux (GBAdhoc) — Dual-core Media Engine GBA renderer inspiration");
                    ui.label("• Skeli & Pokemon Unbound Team — Pokemon Unbound & CFRU");
                    ui.add_space(8.0);
                    if ui.button("Close").clicked() {
                        self.show_about = false;
                    }
                });
        }
    }
}

pub fn launch_gui() -> anyhow::Result<()> {
    let icon_img = psp_pack::artwork::generate_app_icon_rgba(64);
    let icon = egui::IconData {
        rgba: icon_img.into_raw(),
        width: 64,
        height: 64,
    };

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([860.0, 760.0])
            .with_min_inner_size([720.0, 620.0])
            .with_title("Pokemon Unbound PSP Builder")
            .with_icon(std::sync::Arc::new(icon)),
        ..Default::default()
    };

    eframe::run_native(
        "Pokemon Unbound PSP Builder",
        options,
        Box::new(|_cc| Ok(Box::new(UnboundBuilderApp::default()))),
    )
    .map_err(|e| anyhow::anyhow!("GUI error: {e}"))
}
