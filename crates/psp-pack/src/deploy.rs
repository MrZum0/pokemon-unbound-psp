//! End-to-end build pipeline and cross-platform PSP USB Memory Stick detector/deployer.

use crate::artwork::{
    ICON0_HEIGHT, ICON0_WIDTH, PIC1_HEIGHT, PIC1_WIDTH, generate_default_icon0_png,
    generate_default_pic1_png, prepare_custom_png,
};
use crate::pbp::PbpSections;
use crate::sfo::SfoBuilder;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::Command;
use thiserror::Error;
use unbound_core::config::RuntimeConfig;
use unbound_core::pak::{
    KEYPAD_TILES_OFFSET_NONE, PAK_FLAG_FLASH_1M, PAK_FLAG_HAS_BLOCK_HINTS, PAK_FLAG_HAS_RTC,
    PAK_FLAG_IS_UNBOUND_CFRU, PAK_FLAG_PSP_BUTTON_PROMPTS, build_pak_with_keypad_offset,
};
use unbound_patcher::analyzer::analyze_rom_blocks;
use unbound_patcher::psp_prompts::patch_rom_psp_button_prompts;
use unbound_patcher::rom::{RomKind, extract_ups_from_zip, inspect_gba_rom};
use unbound_patcher::ups::apply_ups;

#[derive(Debug, Error)]
pub enum DeployError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("patch error: {0}")]
    Patch(#[from] unbound_patcher::ups::UpsError),
    #[error("ROM validation error: {0}")]
    Rom(#[from] unbound_patcher::rom::RomError),
    #[error("PBP packaging error: {0}")]
    Pbp(#[from] crate::pbp::PbpError),
    #[error("artwork error: {0}")]
    Art(#[from] crate::artwork::ArtError),
    #[error("PSP runtime build failed: {0}")]
    RuntimeBuild(String),
    #[error("input validation failed: {0}")]
    Validation(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PspDrive {
    pub label: String,
    pub root: PathBuf,
    pub game_dir: PathBuf,
}

#[derive(Debug, Clone)]
pub enum PatchSource {
    UpsPatchFile(PathBuf),
    AlreadyPatchedUnboundRom,
}

#[derive(Debug, Clone)]
pub enum RuntimeSource {
    EmbeddedPbp(&'static [u8]),
    PrebuiltPbpOrPrx(PathBuf),
    CompileWithCargoPsp { runtime_crate_dir: PathBuf },
    PlaceholderStubForTesting,
}

#[derive(Debug, Clone)]
pub enum MePrxSource {
    None,
    Embedded(&'static [u8]),
    File(PathBuf),
}

#[derive(Debug, Clone)]
pub struct BuildRequest {
    pub firered_rom_path: PathBuf,
    pub patch_source: PatchSource,
    pub output_dir: PathBuf,
    pub folder_name: String,
    pub xmb_title: String,
    pub custom_icon0: Option<PathBuf>,
    pub custom_pic1: Option<PathBuf>,
    pub custom_snd0: Option<PathBuf>,
    pub allow_non_squirrels_base: bool,
    pub runtime_config: RuntimeConfig,
    pub runtime_source: RuntimeSource,
    pub me_prx_source: MePrxSource,
}

#[derive(Debug, Clone)]
pub struct BuildReport {
    pub game_folder: PathBuf,
    pub eboot_path: PathBuf,
    pub pak_path: PathBuf,
    pub me_prx_path: Option<PathBuf>,
    pub patched_rom_size: usize,
    pub patched_rom_crc32: u32,
    pub block_hint_count: usize,
    pub keypad_sheets_patched: usize,
    pub text_prompts_patched: usize,
    pub used_real_runtime: bool,
}

fn check_candidate_psp_root(root: PathBuf) -> Option<PspDrive> {
    let psp_dir = root.join("PSP");
    let game_dir = psp_dir.join("GAME");
    if psp_dir.is_dir() && (game_dir.is_dir() || root.join("MEMSTICK.IND").is_file()) {
        let label = root
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| root.display().to_string());
        Some(PspDrive {
            label,
            root,
            game_dir,
        })
    } else {
        None
    }
}

/// Scans standard OS mount points on macOS, Linux, and Windows for a connected PSP Memory Stick.
pub fn detect_psp_drives() -> Vec<PspDrive> {
    let mut found: Vec<PspDrive> = Vec::new();

    #[cfg(target_os = "macos")]
    {
        if let Ok(entries) = std::fs::read_dir("/Volumes") {
            for entry in entries.flatten() {
                if let Some(drive) = check_candidate_psp_root(entry.path()) {
                    found.push(drive);
                }
            }
        }
    }

    #[cfg(target_os = "linux")]
    {
        let mut bases = vec![
            PathBuf::from("/media"),
            PathBuf::from("/run/media"),
            PathBuf::from("/mnt"),
        ];
        if let Ok(user) = std::env::var("USER") {
            bases.push(PathBuf::from(format!("/media/{user}")));
            bases.push(PathBuf::from(format!("/run/media/{user}")));
        }
        for base in bases {
            if let Ok(entries) = std::fs::read_dir(base) {
                for entry in entries.flatten() {
                    if let Some(drive) = check_candidate_psp_root(entry.path())
                        && !found.iter().any(|d| d.root == drive.root)
                    {
                        found.push(drive);
                    }
                }
            }
        }
    }

    #[cfg(target_os = "windows")]
    {
        for letter in b'D'..=b'Z' {
            let root = PathBuf::from(format!("{}:\\", letter as char));
            if let Some(drive) = check_candidate_psp_root(root) {
                found.push(drive);
            }
        }
    }

    found
}

fn load_or_compile_data_psp<F>(
    source: &RuntimeSource,
    on_progress: &mut F,
) -> Result<(Vec<u8>, bool), DeployError>
where
    F: FnMut(f32, &str),
{
    match source {
        RuntimeSource::EmbeddedPbp(bytes) => {
            on_progress(0.65, "Using built-in native Rust PSP runtime...");
            if bytes.len() >= 4 && bytes[0..4] == crate::pbp::PBP_MAGIC {
                let pbp = PbpSections::unpack(bytes)?;
                if pbp.data_psp.is_empty() {
                    return Err(DeployError::RuntimeBuild(
                        "embedded EBOOT.PBP contains an empty DATA.PSP section".to_string(),
                    ));
                }
                Ok((pbp.data_psp, true))
            } else {
                Ok((bytes.to_vec(), true))
            }
        }
        RuntimeSource::PrebuiltPbpOrPrx(path) => {
            on_progress(0.65, "Loading prebuilt Rust PSP runtime binary...");
            let bytes = std::fs::read(path)?;
            if bytes.len() >= 4 && bytes[0..4] == crate::pbp::PBP_MAGIC {
                let pbp = PbpSections::unpack(&bytes)?;
                if pbp.data_psp.is_empty() {
                    return Err(DeployError::RuntimeBuild(
                        "prebuilt EBOOT.PBP contains an empty DATA.PSP section".to_string(),
                    ));
                }
                Ok((pbp.data_psp, true))
            } else {
                Ok((bytes, true))
            }
        }
        RuntimeSource::CompileWithCargoPsp { runtime_crate_dir } => {
            on_progress(
                0.55,
                "Compiling native Rust PSP runtime via cargo-psp (mipsel-sony-psp)...",
            );
            let output = Command::new("cargo")
                .args(["psp", "--release"])
                .current_dir(runtime_crate_dir)
                .output()
                .map_err(|e| {
                    DeployError::RuntimeBuild(format!(
                        "failed to launch `cargo psp --release` (install via `cargo install --git https://github.com/AndrewAltimit/rust-psp cargo-psp --locked`): {e}"
                    ))
                })?;

            if !output.status.success() {
                let stderr = String::from_utf8_lossy(&output.stderr);
                return Err(DeployError::RuntimeBuild(format!(
                    "`cargo psp --release` exited with {}: {}",
                    output.status,
                    stderr.trim()
                )));
            }

            let eboot_path = runtime_crate_dir.join("target/mipsel-sony-psp/release/EBOOT.PBP");
            let eboot_bytes = std::fs::read(&eboot_path).map_err(|e| {
                DeployError::RuntimeBuild(format!(
                    "expected compiled EBOOT.PBP at {}: {e}",
                    eboot_path.display()
                ))
            })?;
            crate::pbp::validate_eboot_prx_layout(&eboot_bytes, true)?;
            let pbp = PbpSections::unpack(&eboot_bytes)?;
            Ok((pbp.data_psp, true))
        }
        RuntimeSource::PlaceholderStubForTesting => {
            on_progress(
                0.65,
                "Using test DATA.PSP stub (non-executable test build)...",
            );
            Ok((b"\x7fELF_UNBOUND_PSP_TEST_STUB".to_vec(), false))
        }
    }
}

pub fn execute_build_pipeline<F>(
    req: &BuildRequest,
    mut on_progress: F,
) -> Result<BuildReport, DeployError>
where
    F: FnMut(f32, &str),
{
    on_progress(0.05, "Reading and validating FireRed / input GBA ROM...");
    let input_rom = std::fs::read(&req.firered_rom_path)?;
    let input_info = inspect_gba_rom(&input_rom)?;

    let mut patched_rom = match &req.patch_source {
        PatchSource::AlreadyPatchedUnboundRom => {
            on_progress(0.25, "Using pre-patched Pokemon Unbound GBA ROM...");
            input_rom
        }
        PatchSource::UpsPatchFile(patch_path) => {
            if !req.allow_non_squirrels_base {
                match input_info.kind {
                    RomKind::FireRed10Squirrels => {}
                    RomKind::FireRed11Unsupported => {
                        return Err(DeployError::Validation(
                            "Detected Pokemon FireRed v1.1. Pokemon Unbound requires Pokemon FireRed v1.0 (USA) (Squirrels / #1636)."
                                .to_string(),
                        ));
                    }
                    _ => {
                        return Err(DeployError::Validation(format!(
                            "Input ROM '{}' (SHA-1 {}) does not match Pokemon FireRed 1.0 Squirrels. Enable 'Allow non-Squirrels base ROM' only if using a custom patch.",
                            input_info.title, input_info.sha1_hex
                        )));
                    }
                }
            }

            on_progress(0.15, "Reading Pokemon Unbound UPS patch...");
            let raw_patch = std::fs::read(patch_path)?;
            let ups_bytes = if patch_path
                .extension()
                .map(|e| e.eq_ignore_ascii_case("zip"))
                .unwrap_or(false)
                || raw_patch.starts_with(b"PK\x03\x04")
            {
                let (inner_name, extracted) = extract_ups_from_zip(&raw_patch)?;
                on_progress(
                    0.20,
                    &format!("Extracted UPS patch '{}' from ZIP archive", inner_name),
                );
                extracted
            } else {
                raw_patch
            };

            on_progress(0.28, "Applying UPS1 binary patch and verifying CRC32...");
            apply_ups(&input_rom, &ups_bytes)?
        }
    };

    on_progress(0.38, "Inspecting patched Pokemon Unbound ROM...");
    let patched_info = inspect_gba_rom(&patched_rom)?;

    let mut keypad_sheets_patched = 0usize;
    let mut text_prompts_patched = 0usize;
    let mut keypad_tiles_offset = KEYPAD_TILES_OFFSET_NONE;

    if req.runtime_config.psp_button_prompts {
        on_progress(
            0.42,
            "Replacing GBA A/B button icons and text prompts with PSP Cross/Circle prompts...",
        );
        let prompt_report =
            patch_rom_psp_button_prompts(&mut patched_rom, req.runtime_config.swap_ab);
        keypad_sheets_patched = prompt_report.keypad_sheets_patched;
        text_prompts_patched = prompt_report.text_prompts_patched;
        keypad_tiles_offset = prompt_report
            .first_keypad_sheet_offset
            .unwrap_or(KEYPAD_TILES_OFFSET_NONE);
        on_progress(
            0.44,
            &format!(
                "Patched {} keypad icon sheet(s) & {} in-game text prompt(s) for PSP buttons",
                keypad_sheets_patched, text_prompts_patched
            ),
        );
    }

    on_progress(
        0.46,
        "Running static ARM/Thumb block analysis for PSP MIPS dynarec hints...",
    );
    let hints = analyze_rom_blocks(&patched_rom, 4096);

    let mut pak_flags = PAK_FLAG_FLASH_1M | PAK_FLAG_HAS_RTC;
    if patched_info.is_cfru_unbound {
        pak_flags |= PAK_FLAG_IS_UNBOUND_CFRU;
    }
    if !hints.is_empty() {
        pak_flags |= PAK_FLAG_HAS_BLOCK_HINTS;
    }
    if req.runtime_config.psp_button_prompts {
        pak_flags |= PAK_FLAG_PSP_BUTTON_PROMPTS;
    }

    on_progress(0.52, "Building 64-byte cache-aligned UNBOUND.PAK...");
    let pak_bytes = build_pak_with_keypad_offset(
        "POKEMON UNBOUND",
        patched_info.game_code,
        pak_flags,
        req.runtime_config,
        keypad_tiles_offset,
        &hints,
        &patched_rom,
    );

    let (data_psp, used_real_runtime) =
        load_or_compile_data_psp(&req.runtime_source, &mut on_progress)?;

    on_progress(0.75, "Preparing PSP XMB artwork (ICON0.PNG & PIC1.PNG)...");
    let icon0_png = match &req.custom_icon0 {
        Some(path) => prepare_custom_png(&std::fs::read(path)?, ICON0_WIDTH, ICON0_HEIGHT)?,
        None => generate_default_icon0_png()?,
    };
    let pic1_png = match &req.custom_pic1 {
        Some(path) => prepare_custom_png(&std::fs::read(path)?, PIC1_WIDTH, PIC1_HEIGHT)?,
        None => generate_default_pic1_png()?,
    };
    let snd0_at3 = match &req.custom_snd0 {
        Some(path) => std::fs::read(path)?,
        None => Vec::new(),
    };

    on_progress(
        0.85,
        "Encoding PARAM.SFO (MEMSIZE=1 for 64MB Slim+ RAM) and packing EBOOT.PBP...",
    );
    let param_sfo = SfoBuilder {
        title: req.xmb_title.clone(),
        enable_64mb_ram: true,
        ..Default::default()
    }
    .build();

    let pbp = PbpSections {
        param_sfo,
        icon0_png,
        pic1_png,
        snd0_at3,
        data_psp,
        ..Default::default()
    };
    let eboot_bytes = pbp.pack();

    on_progress(
        0.92,
        "Writing PSP/GAME folder, UNBOUND.PAK, and settings.bin...",
    );
    let game_folder = req
        .output_dir
        .join("PSP")
        .join("GAME")
        .join(&req.folder_name);
    std::fs::create_dir_all(game_folder.join("saves"))?;

    let eboot_path = game_folder.join("EBOOT.PBP");
    let pak_path = game_folder.join("UNBOUND.PAK");
    let settings_path = game_folder.join("settings.bin");

    std::fs::write(&eboot_path, &eboot_bytes)?;
    std::fs::write(&pak_path, &pak_bytes)?;
    std::fs::write(&settings_path, req.runtime_config.to_bytes())?;

    let me_prx_path = match &req.me_prx_source {
        MePrxSource::Embedded(bytes) if !bytes.is_empty() => {
            let p = game_folder.join("unbound_me.prx");
            std::fs::write(&p, bytes)?;
            Some(p)
        }
        MePrxSource::File(src) => {
            let bytes = std::fs::read(src)?;
            let p = game_folder.join("unbound_me.prx");
            std::fs::write(&p, &bytes)?;
            Some(p)
        }
        _ => None,
    };

    on_progress(1.0, "PSP build complete!");
    Ok(BuildReport {
        game_folder,
        eboot_path,
        pak_path,
        me_prx_path,
        patched_rom_size: patched_rom.len(),
        patched_rom_crc32: crc32fast::hash(&patched_rom),
        block_hint_count: hints.len(),
        keypad_sheets_patched,
        text_prompts_patched,
        used_real_runtime,
    })
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), std::io::Error> {
    std::fs::create_dir_all(dst)?;
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let src_path = entry.path();
        let dst_path = dst.join(entry.file_name());
        if src_path.is_dir() {
            copy_dir_recursive(&src_path, &dst_path)?;
        } else {
            std::fs::copy(&src_path, &dst_path)?;
        }
    }
    Ok(())
}

/// Copies a built `PSP/GAME/<folder>` directory onto a mounted PSP Memory Stick,
/// preserving any existing `saves/` directory already on the PSP.
pub fn copy_build_to_psp(
    source_game_folder: &Path,
    psp_drive: &PspDrive,
) -> Result<PathBuf, DeployError> {
    let folder_name = source_game_folder
        .file_name()
        .ok_or_else(|| DeployError::Validation("invalid source game folder".to_string()))?;
    let target_dir = psp_drive.game_dir.join(folder_name);
    std::fs::create_dir_all(&target_dir)?;

    for entry in std::fs::read_dir(source_game_folder)? {
        let entry = entry?;
        let name = entry.file_name();
        let src_path = entry.path();
        let dst_path = target_dir.join(&name);

        // Preserve existing saves on the user's PSP memory stick
        if name == "saves" && dst_path.is_dir() {
            continue;
        }
        if src_path.is_dir() {
            copy_dir_recursive(&src_path, &dst_path)?;
        } else {
            std::fs::copy(&src_path, &dst_path)?;
        }
    }

    Ok(target_dir)
}

#[cfg(test)]
mod tests {
    use super::*;
    use unbound_patcher::rom::compute_gba_header_checksum;
    use unbound_patcher::ups::create_ups;

    #[test]
    fn end_to_end_pipeline_patches_analyzes_and_packs_psp_game_folder() {
        let tmp = std::env::temp_dir().join(format!("unbound_psp_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let mut base = vec![0u8; 0x4000];
        base[0..4].copy_from_slice(&0xEA00_002Eu32.to_le_bytes());
        base[0xA0..0xAC].copy_from_slice(b"POKEMON FIRE");
        base[0xAC..0xB0].copy_from_slice(b"BPRE");
        base[0xB0..0xB2].copy_from_slice(b"01");
        base[0xB2] = 0x96;
        base[0xBD] = compute_gba_header_checksum(&base);

        let mut target = base.clone();
        target.resize(0x8000, 0);
        target[0x1000..0x100C].copy_from_slice(b"FLASH1M_V103");
        target[0x1100..0x110F].copy_from_slice(b"Pokemon Unbound");
        target[0x200..0x202].copy_from_slice(&0xB510u16.to_le_bytes());
        // Include FireRed gKeypadIconTiles and a Gen 3 "A Button" prompt to test PSP prompt patching
        let k_off = 0x2000;
        target[k_off..k_off + 32].copy_from_slice(&unbound_core::psp_glyphs::GBA_TILE_A_TOP);
        target[k_off + 32..k_off + 64].copy_from_slice(&unbound_core::psp_glyphs::GBA_TILE_B_TOP);
        target[k_off + 64..k_off + 96].copy_from_slice(&unbound_core::psp_glyphs::GBA_TILE_L_TOP);
        target[k_off + 512..k_off + 544].copy_from_slice(&unbound_core::psp_glyphs::GBA_TILE_A_BOT);
        target[k_off + 544..k_off + 576].copy_from_slice(&unbound_core::psp_glyphs::GBA_TILE_B_BOT);
        target[k_off + 576..k_off + 608].copy_from_slice(&unbound_core::psp_glyphs::GBA_TILE_L_BOT);
        let msg = unbound_patcher::psp_prompts::encode_gen3_ascii("Press the A Button.");
        target[0x3000] = 0xFF;
        target[0x3001..0x3001 + msg.len()].copy_from_slice(&msg);
        target[0x3001 + msg.len()] = 0xFF;

        let ups_bytes = create_ups(&base, &target);
        let rom_path = tmp.join("firered.gba");
        let patch_path = tmp.join("unbound.ups");
        let out_dir = tmp.join("out");
        std::fs::write(&rom_path, &base).unwrap();
        std::fs::write(&patch_path, &ups_bytes).unwrap();

        let req = BuildRequest {
            firered_rom_path: rom_path,
            patch_source: PatchSource::UpsPatchFile(patch_path),
            output_dir: out_dir.clone(),
            folder_name: "UNBOUND_PSP".to_string(),
            xmb_title: "Pokemon Unbound PSP".to_string(),
            custom_icon0: None,
            custom_pic1: None,
            custom_snd0: None,
            allow_non_squirrels_base: true,
            runtime_config: RuntimeConfig::default(),
            runtime_source: RuntimeSource::PlaceholderStubForTesting,
            me_prx_source: MePrxSource::None,
        };

        let mut logs = Vec::new();
        let report = execute_build_pipeline(&req, |p, msg| {
            logs.push((p, msg.to_string()));
        })
        .expect("pipeline succeeds");

        assert!(report.eboot_path.exists());
        assert!(report.pak_path.exists());
        assert!(report.game_folder.join("saves").is_dir());
        assert!(report.game_folder.join("settings.bin").exists());
        assert_eq!(report.patched_rom_size, 0x8000);
        assert!(report.block_hint_count >= 2);
        assert_eq!(report.keypad_sheets_patched, 1);
        assert!(report.text_prompts_patched >= 1);
        assert!(!logs.is_empty());

        let eboot_bytes = std::fs::read(&report.eboot_path).unwrap();
        let sections = crate::pbp::PbpSections::unpack(&eboot_bytes).expect("valid eboot");
        let sfo = crate::sfo::parse_sfo(&sections.param_sfo).expect("valid sfo");
        assert_eq!(
            sfo.get("TITLE"),
            Some(&crate::sfo::SfoValue::Utf8(
                "Pokemon Unbound PSP".to_string()
            ))
        );
        assert_eq!(sfo.get("MEMSIZE"), Some(&crate::sfo::SfoValue::U32(1)));
        assert!(!sections.icon0_png.is_empty());
        assert!(!sections.pic1_png.is_empty());

        // Verify RuntimeSource::EmbeddedPbp extracts DATA.PSP cleanly
        let embedded_bytes: &'static [u8] = Box::leak(eboot_bytes.into_boxed_slice());
        let (extracted_data, is_real) =
            load_or_compile_data_psp(&RuntimeSource::EmbeddedPbp(embedded_bytes), &mut |_, _| {})
                .expect("extract embedded pbp");
        assert!(is_real);
        assert_eq!(extracted_data, sections.data_psp);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
