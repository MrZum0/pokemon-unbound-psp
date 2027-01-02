//! CLI subcommands (`build`, `inspect`, `drives`) for headless / automated PSP packaging.

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand, ValueEnum};
use psp_pack::deploy::{
    BuildRequest, MePrxSource, PatchSource, RuntimeSource, detect_psp_drives,
    execute_build_pipeline,
};
use std::path::PathBuf;
use unbound_core::config::{ClockProfile, DisplayMode, RuntimeConfig, TurboSpeed};
use unbound_patcher::rom::{extract_ups_from_zip, inspect_gba_rom};
use unbound_patcher::ups::inspect_ups;

#[derive(Debug, Parser)]
#[command(
    name = "unbound-psp-builder",
    version,
    about = "Cross-platform GUI & CLI builder producing a native Rust PSP port of Pokemon Unbound (AI-assisted project)"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Option<Command>,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Patch FireRed + Unbound and package a ready-to-copy PSP/GAME/UNBOUND_PSP folder
    Build(Box<BuildArgs>),
    /// Inspect and validate a GBA ROM or UPS patch file
    Inspect(InspectArgs),
    /// List connected PSP USB Memory Sticks detected on this system
    Drives,
    /// Export the procedural Borrius app icon PNG (used by desktop packaging)
    ExportIcon(ExportIconArgs),
    /// Verify a compiled PSP EBOOT.PBP has valid single-LOAD PRX section alignment and user mode
    VerifyEboot(VerifyEbootArgs),
    /// Patch a compiled standalone EBOOT.PBP's PARAM.SFO in-place to set MEMSIZE=1 (64 MB RAM)
    PatchEbootSfo(PatchEbootSfoArgs),
    /// Validate a compiled kernel PRX (unbound_me.prx) and ensure PHDR p_paddr kernel bit is set
    FinalizeKernelPrx(FinalizeKernelPrxArgs),
}

#[derive(Debug, Args)]
pub struct FinalizeKernelPrxArgs {
    /// Path to raw .prx file built by cargo-psp
    pub path: PathBuf,
    /// Optional output path (defaults to overwriting <path> in-place)
    #[arg(long)]
    pub out: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub struct VerifyEbootArgs {
    /// Path to EBOOT.PBP to validate
    pub path: PathBuf,
    /// Allow kernel-mode PRX modules (disabled by default to catch Partition 1 OOM regressions)
    #[arg(long, default_value_t = false)]
    pub allow_kernel: bool,
    /// Require PARAM.SFO to contain MEMSIZE=1 (64 MB Slim+/PPSSPP RAM)
    #[arg(long, default_value_t = false)]
    pub require_memsize: bool,
}

#[derive(Debug, Args)]
pub struct PatchEbootSfoArgs {
    /// Path to EBOOT.PBP to update in-place (or source when --out is given)
    pub path: PathBuf,
    /// Optional output path (defaults to overwriting <path> in-place)
    #[arg(long)]
    pub out: Option<PathBuf>,
    /// XMB title written into PARAM.SFO
    #[arg(long, default_value = "Pokemon Unbound PSP")]
    pub title: String,
}

#[derive(Debug, Args)]
pub struct ExportIconArgs {
    /// Destination icon file path (.png or .icns with --icns)
    #[arg(long)]
    pub out: PathBuf,
    /// Square PNG icon size in pixels (e.g. 256 or 512; ignored when --icns is set)
    #[arg(long, default_value_t = 512)]
    pub size: u32,
    /// Write a multi-resolution macOS .icns container instead of a single PNG
    #[arg(long, default_value_t = false)]
    pub icns: bool,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum CliDisplayMode {
    Integer,
    Aspect,
    WideFit,
    SmartWide,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum CliClock {
    Mhz222,
    Mhz266,
    Mhz333,
}

#[derive(Debug, Args)]
pub struct BuildArgs {
    /// Path to clean Pokemon FireRed 1.0 (USA, Squirrels) .gba ROM (or pre-patched Unbound ROM with --already-patched)
    #[arg(long)]
    pub rom: PathBuf,
    /// Path to Pokemon Unbound .ups patch (or .zip archive containing the .ups file)
    #[arg(long)]
    pub patch: Option<PathBuf>,
    /// Treat --rom as an already-patched Pokemon Unbound .gba ROM
    #[arg(long, default_value_t = false)]
    pub already_patched: bool,
    /// Output directory where PSP/GAME/<folder> will be written
    #[arg(long, default_value = "out")]
    pub out: PathBuf,
    /// PSP/GAME folder name
    #[arg(long, default_value = "UNBOUND_PSP")]
    pub folder_name: String,
    /// XMB display title written to PARAM.SFO
    #[arg(long, default_value = "Pokemon Unbound PSP")]
    pub title: String,
    /// Path to prebuilt runtime EBOOT.PBP or DATA.PSP (skips compiling psp-runtime with cargo-psp)
    #[arg(long)]
    pub prebuilt_runtime: Option<PathBuf>,
    /// Optional path to companion Media Engine kernel PRX (unbound_me.prx)
    #[arg(long)]
    pub me_prx: Option<PathBuf>,
    /// Path to psp-runtime crate directory when compiling from source via cargo-psp
    #[arg(long, default_value = "psp-runtime")]
    pub runtime_dir: PathBuf,
    /// Custom ICON0.PNG override (auto-resized to 144x80)
    #[arg(long)]
    pub icon0: Option<PathBuf>,
    /// Custom PIC1.PNG override (auto-resized to 480x272)
    #[arg(long)]
    pub pic1: Option<PathBuf>,
    /// Custom SND0.AT3 XMB music override
    #[arg(long)]
    pub snd0: Option<PathBuf>,
    /// Allow non-Squirrels base ROM (advanced / custom testing only)
    #[arg(long, default_value_t = false)]
    pub allow_non_squirrels: bool,
    /// Display mode preset
    #[arg(long, value_enum, default_value_t = CliDisplayMode::Aspect)]
    pub display: CliDisplayMode,
    /// Default PSP CPU clock frequency
    #[arg(long, value_enum, default_value_t = CliClock::Mhz333)]
    pub clock: CliClock,
    /// Disable Media Engine parallel renderer in default config
    #[arg(long, default_value_t = false)]
    pub no_me: bool,
    /// Disable VME DSP audio acceleration in default config
    #[arg(long, default_value_t = false)]
    pub no_vme: bool,
    /// Disable 4MB EDRAM unlock in default config
    #[arg(long, default_value_t = false)]
    pub no_4mb_vram: bool,
    /// Keep original GBA A/B button prompts instead of replacing with PSP Cross/Circle icons & text
    #[arg(long, default_value_t = false)]
    pub no_psp_prompts: bool,
    /// Internal testing flag: pack with a test DATA.PSP stub
    #[arg(long, hide = true, default_value_t = false)]
    pub test_stub_runtime: bool,
}

#[derive(Debug, Args)]
pub struct InspectArgs {
    /// Path to a .gba ROM, .ups patch, or .zip archive
    pub path: PathBuf,
}

pub fn map_display_mode(m: CliDisplayMode) -> DisplayMode {
    match m {
        CliDisplayMode::Integer => DisplayMode::Integer240x160,
        CliDisplayMode::Aspect => DisplayMode::Aspect408x272,
        CliDisplayMode::WideFit => DisplayMode::WideFit480x272,
        CliDisplayMode::SmartWide => DisplayMode::SmartWide282x160,
    }
}

pub fn map_clock(c: CliClock) -> ClockProfile {
    match c {
        CliClock::Mhz222 => ClockProfile::Mhz222,
        CliClock::Mhz266 => ClockProfile::Mhz266,
        CliClock::Mhz333 => ClockProfile::Mhz333,
    }
}

pub fn build_request_from_args(args: &BuildArgs) -> Result<BuildRequest> {
    let patch_source = if args.already_patched {
        PatchSource::AlreadyPatchedUnboundRom
    } else {
        match &args.patch {
            Some(p) => PatchSource::UpsPatchFile(p.clone()),
            None => bail!("--patch <UNBOUND.ups|zip> is required unless --already-patched is set"),
        }
    };

    let runtime_source = if args.test_stub_runtime {
        RuntimeSource::PlaceholderStubForTesting
    } else if let Some(prebuilt) = &args.prebuilt_runtime {
        RuntimeSource::PrebuiltPbpOrPrx(prebuilt.clone())
    } else if let Some(embedded) = crate::EMBEDDED_RUNTIME_PBP {
        RuntimeSource::EmbeddedPbp(embedded)
    } else {
        RuntimeSource::CompileWithCargoPsp {
            runtime_crate_dir: args.runtime_dir.clone(),
        }
    };

    let runtime_config = RuntimeConfig {
        display_mode: map_display_mode(args.display),
        bilinear_filter: true,
        swap_ab: false,
        turbo_speed: TurboSpeed::X2,
        clock_profile: map_clock(args.clock),
        frame_pace: unbound_core::config::FramePace::Auto60,
        use_media_engine: !args.no_me,
        use_vme_audio: !args.no_vme,
        unlock_4mb_vram: !args.no_4mb_vram,
        use_mips_dynarec: true,
        show_hud: false,
        psp_button_prompts: !args.no_psp_prompts,
        active_save_slot: 1,
    };

    let me_prx_source = if let Some(path) = &args.me_prx {
        MePrxSource::File(path.clone())
    } else if let Some(embedded) = crate::EMBEDDED_ME_PRX {
        MePrxSource::Embedded(embedded)
    } else {
        MePrxSource::None
    };

    Ok(BuildRequest {
        firered_rom_path: args.rom.clone(),
        patch_source,
        output_dir: args.out.clone(),
        folder_name: args.folder_name.clone(),
        xmb_title: args.title.clone(),
        custom_icon0: args.icon0.clone(),
        custom_pic1: args.pic1.clone(),
        custom_snd0: args.snd0.clone(),
        allow_non_squirrels_base: args.allow_non_squirrels,
        runtime_config,
        runtime_source,
        me_prx_source,
    })
}

pub fn run_cli_command(cmd: Command) -> Result<()> {
    match cmd {
        Command::Build(args) => {
            let req = build_request_from_args(&args)?;
            let report = execute_build_pipeline(&req, |progress, msg| {
                println!("[{:>3}%] {}", (progress * 100.0) as u32, msg);
            })
            .context("PSP build pipeline failed")?;

            println!("\nBuild succeeded!");
            println!("  Game Folder : {}", report.game_folder.display());
            println!("  EBOOT.PBP   : {}", report.eboot_path.display());
            println!("  UNBOUND.PAK : {}", report.pak_path.display());
            println!(
                "  Patched ROM : {} bytes (CRC32 {:#010x})",
                report.patched_rom_size, report.patched_rom_crc32
            );
            println!("  Block Hints : {}", report.block_hint_count);
            println!(
                "  PSP Prompts : {} icon sheet(s), {} text prompt(s)",
                report.keypad_sheets_patched, report.text_prompts_patched
            );
            Ok(())
        }
        Command::Inspect(args) => {
            let bytes = std::fs::read(&args.path)
                .with_context(|| format!("failed to read {}", args.path.display()))?;
            if bytes.starts_with(b"UPS1") {
                let meta = inspect_ups(&bytes)?;
                println!("UPS1 Patch: {}", args.path.display());
                println!(
                    "  Input Size : {} bytes (CRC32 {:#010x})",
                    meta.input_size, meta.input_crc32
                );
                println!(
                    "  Output Size: {} bytes (CRC32 {:#010x})",
                    meta.output_size, meta.output_crc32
                );
                println!("  Patch CRC32: {:#010x} (OK)", meta.patch_crc32);
            } else if bytes.starts_with(b"PK\x03\x04") {
                let (name, ups) = extract_ups_from_zip(&bytes)?;
                let meta = inspect_ups(&ups)?;
                println!("ZIP Archive containing UPS1 Patch: {}", name);
                println!(
                    "  Input Size : {} bytes (CRC32 {:#010x})",
                    meta.input_size, meta.input_crc32
                );
                println!(
                    "  Output Size: {} bytes (CRC32 {:#010x})",
                    meta.output_size, meta.output_crc32
                );
            } else {
                let info = inspect_gba_rom(&bytes)?;
                println!("GBA ROM: {}", args.path.display());
                println!("  Title     : {}", info.title);
                println!("  Game Code : {}", String::from_utf8_lossy(&info.game_code));
                println!("  Version   : 1.{}", info.version);
                println!("  Size      : {} bytes", info.size);
                println!("  SHA-1     : {}", info.sha1_hex);
                println!("  CRC32     : {:#010x}", info.crc32);
                println!("  Detected  : {:?}", info.kind);
                println!("  Flash 1M  : {}", info.has_flash_1m_marker);
                println!("  RTC GPIO  : {}", info.has_rtc_gpio);
            }
            Ok(())
        }
        Command::Drives => {
            let drives = detect_psp_drives();
            if drives.is_empty() {
                println!("No PSP Memory Stick detected (connect PSP via USB mode).");
            } else {
                for d in drives {
                    println!("{} -> {}", d.label, d.game_dir.display());
                }
            }
            Ok(())
        }
        Command::ExportIcon(args) => {
            if let Some(parent) = args.out.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            if args.icns {
                let icns = psp_pack::artwork::generate_app_icon_icns()?;
                std::fs::write(&args.out, icns)?;
                println!("Wrote {} (Apple ICNS)", args.out.display());
            } else {
                let png = psp_pack::artwork::generate_app_icon_png(args.size.clamp(32, 1024))?;
                std::fs::write(&args.out, png)?;
                println!("Wrote {} ({}x{})", args.out.display(), args.size, args.size);
            }
            Ok(())
        }
        Command::VerifyEboot(args) => {
            let bytes = std::fs::read(&args.path)
                .with_context(|| format!("failed to read {}", args.path.display()))?;
            psp_pack::pbp::validate_eboot_prx_layout(&bytes, !args.allow_kernel)
                .with_context(|| format!("PRX layout check failed for {}", args.path.display()))?;
            if args.require_memsize {
                psp_pack::pbp::validate_eboot_memsize_64mb(&bytes).with_context(|| {
                    format!(
                        "PARAM.SFO MEMSIZE=1 check failed for {}",
                        args.path.display()
                    )
                })?;
            }
            println!(
                "OK: {} passed PRX ELF layout verification{}",
                args.path.display(),
                if args.require_memsize {
                    " + MEMSIZE=1"
                } else {
                    ""
                }
            );
            Ok(())
        }
        Command::PatchEbootSfo(args) => {
            let bytes = std::fs::read(&args.path)
                .with_context(|| format!("failed to read {}", args.path.display()))?;
            let patched = psp_pack::pbp::patch_eboot_sfo(&bytes, &args.title, true)
                .with_context(|| format!("failed to patch PARAM.SFO in {}", args.path.display()))?;
            let dst = args.out.as_deref().unwrap_or(&args.path);
            std::fs::write(dst, &patched)
                .with_context(|| format!("failed to write {}", dst.display()))?;
            println!(
                "OK: wrote {} with PARAM.SFO MEMSIZE=1 (title='{}')",
                dst.display(),
                args.title
            );
            Ok(())
        }
        Command::FinalizeKernelPrx(args) => {
            let bytes = std::fs::read(&args.path)
                .with_context(|| format!("failed to read {}", args.path.display()))?;
            let finalized = psp_pack::pbp::finalize_kernel_prx(&bytes).with_context(|| {
                format!("failed to finalize kernel PRX {}", args.path.display())
            })?;
            let dst = args.out.as_deref().unwrap_or(&args.path);
            std::fs::write(dst, &finalized)
                .with_context(|| format!("failed to write {}", dst.display()))?;
            println!(
                "OK: finalized kernel PRX {} ({} bytes)",
                dst.display(),
                finalized.len()
            );
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_parses_build_arguments_and_constructs_valid_request() {
        let cli = Cli::try_parse_from([
            "unbound-psp-builder",
            "build",
            "--rom",
            "firered.gba",
            "--patch",
            "unbound.ups",
            "--out",
            "dist",
            "--display",
            "aspect",
            "--clock",
            "mhz222",
            "--test-stub-runtime",
        ])
        .expect("parse cli");

        let Command::Build(args) = cli.command.expect("subcommand") else {
            panic!("expected build command");
        };
        let req = build_request_from_args(&args).expect("build request");
        assert_eq!(req.runtime_config.display_mode, DisplayMode::Aspect408x272);
        assert_eq!(req.runtime_config.clock_profile, ClockProfile::Mhz222);
        assert!(matches!(req.patch_source, PatchSource::UpsPatchFile(_)));
        assert!(matches!(
            req.runtime_source,
            RuntimeSource::PlaceholderStubForTesting
        ));
    }

    #[test]
    fn cli_rejects_missing_patch_when_not_already_patched() {
        let cli = Cli::try_parse_from(["unbound-psp-builder", "build", "--rom", "firered.gba"])
            .expect("parse cli");
        let Command::Build(args) = cli.command.unwrap() else {
            panic!("expected build");
        };
        assert!(build_request_from_args(&args).is_err());
    }

    #[test]
    fn cli_parses_export_icon_icns_flag() {
        let cli = Cli::try_parse_from([
            "unbound-psp-builder",
            "export-icon",
            "--out",
            "AppIcon.icns",
            "--icns",
        ])
        .expect("parse export-icon --icns");
        let Command::ExportIcon(args) = cli.command.unwrap() else {
            panic!("expected export-icon");
        };
        assert!(args.icns);
        assert_eq!(args.out, PathBuf::from("AppIcon.icns"));
    }

    #[test]
    fn cli_parses_verify_eboot_command() {
        let cli = Cli::try_parse_from([
            "unbound-psp-builder",
            "verify-eboot",
            "EBOOT.PBP",
            "--require-memsize",
        ])
        .expect("parse verify-eboot");
        let Command::VerifyEboot(args) = cli.command.unwrap() else {
            panic!("expected verify-eboot");
        };
        assert!(!args.allow_kernel);
        assert!(args.require_memsize);
        assert_eq!(args.path, PathBuf::from("EBOOT.PBP"));
    }

    #[test]
    fn cli_parses_patch_eboot_sfo_command() {
        let cli = Cli::try_parse_from([
            "unbound-psp-builder",
            "patch-eboot-sfo",
            "EBOOT.PBP",
            "--title",
            "Pokemon Unbound PSP",
        ])
        .expect("parse patch-eboot-sfo");
        let Command::PatchEbootSfo(args) = cli.command.unwrap() else {
            panic!("expected patch-eboot-sfo");
        };
        assert_eq!(args.path, PathBuf::from("EBOOT.PBP"));
        assert_eq!(args.title, "Pokemon Unbound PSP");
    }
}
