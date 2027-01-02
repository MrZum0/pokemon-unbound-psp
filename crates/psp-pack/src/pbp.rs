//! Pure-Rust Sony PSP EBOOT.PBP packer and parser.

use thiserror::Error;

pub const PBP_MAGIC: [u8; 4] = *b"\0PBP";
const PBP_VERSION: u32 = 0x0001_0000;
const PBP_HEADER_LEN: usize = 40;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum PbpError {
    #[error("PBP buffer too small (must be at least 40 bytes)")]
    TooSmall,
    #[error("invalid PBP magic (expected \\0PBP)")]
    BadMagic,
    #[error("invalid or non-monotonic PBP section offsets")]
    InvalidOffsets,
    #[error("invalid PSP PRX ELF header or program header")]
    InvalidPrxElf,
    #[error(
        "PRX section alignment mismatch (section {section_index} addr={vaddr:#x} off={offset:#x} align={align}, expected off={expected_offset:#x})"
    )]
    MisalignedPrxSection {
        section_index: usize,
        vaddr: u32,
        offset: u32,
        align: u32,
        expected_offset: u32,
    },
    #[error("PRX PT_LOAD filesz ({filesz:#x}) overlaps .bss at {bss_vaddr:#x}")]
    BssOverwrittenByFileData { filesz: u32, bss_vaddr: u32 },
    #[error("PRX module is flagged as kernel-mode (p_paddr={paddr:#x})")]
    UnexpectedKernelMode { paddr: u32 },
    #[error("EBOOT PARAM.SFO is missing MEMSIZE=1 (64 MB Slim+ RAM would be disabled!)")]
    MissingMemsize64Mb,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PbpSections {
    pub param_sfo: Vec<u8>,
    pub icon0_png: Vec<u8>,
    pub icon1_pmf: Vec<u8>,
    pub pic0_png: Vec<u8>,
    pub pic1_png: Vec<u8>,
    pub snd0_at3: Vec<u8>,
    pub data_psp: Vec<u8>,
    pub data_psar: Vec<u8>,
}

impl PbpSections {
    pub fn pack(&self) -> Vec<u8> {
        let slices: [&[u8]; 8] = [
            &self.param_sfo,
            &self.icon0_png,
            &self.icon1_pmf,
            &self.pic0_png,
            &self.pic1_png,
            &self.snd0_at3,
            &self.data_psp,
            &self.data_psar,
        ];

        let mut offsets = [0u32; 8];
        let mut cursor = PBP_HEADER_LEN;
        for (i, s) in slices.iter().enumerate() {
            offsets[i] = cursor as u32;
            cursor += s.len();
        }

        let mut out = Vec::with_capacity(cursor);
        out.extend_from_slice(&PBP_MAGIC);
        out.extend_from_slice(&PBP_VERSION.to_le_bytes());
        for off in offsets {
            out.extend_from_slice(&off.to_le_bytes());
        }
        for s in slices {
            out.extend_from_slice(s);
        }
        out
    }

    pub fn unpack(bytes: &[u8]) -> Result<Self, PbpError> {
        if bytes.len() < PBP_HEADER_LEN {
            return Err(PbpError::TooSmall);
        }
        if bytes[0..4] != PBP_MAGIC {
            return Err(PbpError::BadMagic);
        }

        let mut offsets = [0usize; 9];
        for (i, slot) in offsets.iter_mut().enumerate().take(8) {
            let base = 8 + i * 4;
            *slot = u32::from_le_bytes([
                bytes[base],
                bytes[base + 1],
                bytes[base + 2],
                bytes[base + 3],
            ]) as usize;
        }
        offsets[8] = bytes.len();

        if offsets[0] < PBP_HEADER_LEN {
            return Err(PbpError::InvalidOffsets);
        }
        for i in 0..8 {
            if offsets[i] > offsets[i + 1] || offsets[i + 1] > bytes.len() {
                return Err(PbpError::InvalidOffsets);
            }
        }

        Ok(Self {
            param_sfo: bytes[offsets[0]..offsets[1]].to_vec(),
            icon0_png: bytes[offsets[1]..offsets[2]].to_vec(),
            icon1_pmf: bytes[offsets[2]..offsets[3]].to_vec(),
            pic0_png: bytes[offsets[3]..offsets[4]].to_vec(),
            pic1_png: bytes[offsets[4]..offsets[5]].to_vec(),
            snd0_at3: bytes[offsets[5]..offsets[6]].to_vec(),
            data_psp: bytes[offsets[6]..offsets[7]].to_vec(),
            data_psar: bytes[offsets[7]..offsets[8]].to_vec(),
        })
    }
}

fn read_u16_le(bytes: &[u8], off: usize) -> Option<u16> {
    let slice = bytes.get(off..off + 2)?;
    Some(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(bytes: &[u8], off: usize) -> Option<u32> {
    let slice = bytes.get(off..off + 4)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Validates a PSP PRX ELF's single-LOAD layout invariants.
///
/// `prxgen` merges all `PT_LOAD` segments into one segment starting at `p_offset` (`0x120`,
/// `p_align = 0x10`) with `p_vaddr = 0`. If any `SHF_ALLOC` section has alignment > `p_align`
/// (e.g., `#[repr(C, align(64))]` on a `static`), `lld` shifts `.data`/`.bss` file offsets by
/// `±0x20` bytes relative to `p_offset + sh_addr`, silently corrupting `.data` and causing
/// `p_filesz` to overwrite the start of `.bss` (`psp::alloc_impl::HEAP`).
pub fn validate_prx_elf_layout(elf: &[u8], require_user_mode: bool) -> Result<(), PbpError> {
    if elf.len() < 52 || &elf[0..4] != b"\x7fELF" || elf[4] != 1 || elf[5] != 1 {
        return Err(PbpError::InvalidPrxElf);
    }

    let e_type = read_u16_le(elf, 16).ok_or(PbpError::InvalidPrxElf)?;
    let e_machine = read_u16_le(elf, 18).ok_or(PbpError::InvalidPrxElf)?;
    if e_type != 0xFFA0 || e_machine != 8 {
        return Err(PbpError::InvalidPrxElf);
    }

    let e_phoff = read_u32_le(elf, 28).ok_or(PbpError::InvalidPrxElf)? as usize;
    let e_shoff = read_u32_le(elf, 32).ok_or(PbpError::InvalidPrxElf)? as usize;
    let e_phentsize = read_u16_le(elf, 42).ok_or(PbpError::InvalidPrxElf)? as usize;
    let e_phnum = read_u16_le(elf, 44).ok_or(PbpError::InvalidPrxElf)? as usize;
    let e_shentsize = read_u16_le(elf, 46).ok_or(PbpError::InvalidPrxElf)? as usize;
    let e_shnum = read_u16_le(elf, 48).ok_or(PbpError::InvalidPrxElf)? as usize;

    if e_phnum == 0 || e_phentsize < 32 || e_shentsize < 40 {
        return Err(PbpError::InvalidPrxElf);
    }

    let p_type = read_u32_le(elf, e_phoff).ok_or(PbpError::InvalidPrxElf)?;
    let p_offset = read_u32_le(elf, e_phoff + 4).ok_or(PbpError::InvalidPrxElf)?;
    let p_vaddr = read_u32_le(elf, e_phoff + 8).ok_or(PbpError::InvalidPrxElf)?;
    let p_paddr = read_u32_le(elf, e_phoff + 12).ok_or(PbpError::InvalidPrxElf)?;
    let p_filesz = read_u32_le(elf, e_phoff + 16).ok_or(PbpError::InvalidPrxElf)?;
    let p_memsz = read_u32_le(elf, e_phoff + 20).ok_or(PbpError::InvalidPrxElf)?;
    let p_align = read_u32_le(elf, e_phoff + 28).ok_or(PbpError::InvalidPrxElf)?;

    if p_type != 1 || p_vaddr != 0 || p_filesz > p_memsz {
        return Err(PbpError::InvalidPrxElf);
    }
    if require_user_mode && (p_paddr & 0x8000_0000) != 0 {
        return Err(PbpError::UnexpectedKernelMode { paddr: p_paddr });
    }

    const SHT_NOBITS: u32 = 8;
    const SHF_ALLOC: u32 = 0x2;

    for i in 0..e_shnum {
        let base = e_shoff
            .checked_add(i.checked_mul(e_shentsize).ok_or(PbpError::InvalidPrxElf)?)
            .ok_or(PbpError::InvalidPrxElf)?;
        let sh_type = read_u32_le(elf, base + 4).ok_or(PbpError::InvalidPrxElf)?;
        let sh_flags = read_u32_le(elf, base + 8).ok_or(PbpError::InvalidPrxElf)?;
        let sh_addr = read_u32_le(elf, base + 12).ok_or(PbpError::InvalidPrxElf)?;
        let sh_offset = read_u32_le(elf, base + 16).ok_or(PbpError::InvalidPrxElf)?;
        let sh_size = read_u32_le(elf, base + 20).ok_or(PbpError::InvalidPrxElf)?;
        let sh_addralign = read_u32_le(elf, base + 32).ok_or(PbpError::InvalidPrxElf)?;

        if (sh_flags & SHF_ALLOC) == 0 {
            continue;
        }

        let expected_offset = p_offset
            .checked_add(sh_addr)
            .ok_or(PbpError::InvalidPrxElf)?;
        if sh_offset != expected_offset || (p_align > 0 && sh_addralign > p_align) {
            return Err(PbpError::MisalignedPrxSection {
                section_index: i,
                vaddr: sh_addr,
                offset: sh_offset,
                align: sh_addralign,
                expected_offset,
            });
        }

        if sh_type == SHT_NOBITS {
            if p_filesz > sh_addr {
                return Err(PbpError::BssOverwrittenByFileData {
                    filesz: p_filesz,
                    bss_vaddr: sh_addr,
                });
            }
            if sh_addr.saturating_add(sh_size) > p_memsz {
                return Err(PbpError::InvalidPrxElf);
            }
        }
    }

    Ok(())
}

/// Validates a compiled kernel PRX ELF and guarantees `PHDR[0].p_paddr` has bit 31 set
/// (`0x8000_0000`) when `.rodata.sceModuleInfo` declares `mod_attribute & 0x1000` (kernel mode),
/// working around `prxgen` versions that only check `sh_flags & 0x100`.
pub fn finalize_kernel_prx(prx_bytes: &[u8]) -> Result<Vec<u8>, PbpError> {
    validate_prx_elf_layout(prx_bytes, false)?;
    let e_phoff = read_u32_le(prx_bytes, 28).ok_or(PbpError::InvalidPrxElf)? as usize;
    let p_paddr = read_u32_le(prx_bytes, e_phoff + 12).ok_or(PbpError::InvalidPrxElf)?;
    let minfo_off = (p_paddr & 0x7FFF_FFFF) as usize;
    let mod_attr = read_u16_le(prx_bytes, minfo_off).ok_or(PbpError::InvalidPrxElf)?;
    if (mod_attr & 0x1000) == 0 {
        return Err(PbpError::InvalidPrxElf);
    }
    let mut out = prx_bytes.to_vec();
    let new_paddr = p_paddr | 0x8000_0000;
    out[e_phoff + 12..e_phoff + 16].copy_from_slice(&new_paddr.to_le_bytes());
    validate_prx_elf_layout(&out, false)?;
    Ok(out)
}
/// Unpacks an `EBOOT.PBP` and validates its embedded `DATA.PSP` PRX ELF layout.
pub fn validate_eboot_prx_layout(
    pbp_bytes: &[u8],
    require_user_mode: bool,
) -> Result<(), PbpError> {
    let sections = PbpSections::unpack(pbp_bytes)?;
    validate_prx_elf_layout(&sections.data_psp, require_user_mode)
}

/// Validates that an `EBOOT.PBP`'s `PARAM.SFO` declares `MEMSIZE=1` so PSP-2000/3000/Go/Street
/// and PPSSPP expose the full 64 MB RAM partition instead of capping the process at 24 MB.
pub fn validate_eboot_memsize_64mb(pbp_bytes: &[u8]) -> Result<(), PbpError> {
    let sections = PbpSections::unpack(pbp_bytes)?;
    let sfo =
        crate::sfo::parse_sfo(&sections.param_sfo).map_err(|_| PbpError::MissingMemsize64Mb)?;
    match sfo.get("MEMSIZE") {
        Some(crate::sfo::SfoValue::U32(1)) => Ok(()),
        _ => Err(PbpError::MissingMemsize64Mb),
    }
}

/// Rewrites the `PARAM.SFO` inside a compiled `EBOOT.PBP` (such as `cargo-psp`'s raw output)
/// to set the XMB title and `MEMSIZE=1` while preserving `DATA.PSP` and all artwork verbatim.
pub fn patch_eboot_sfo(
    pbp_bytes: &[u8],
    title: &str,
    enable_64mb_ram: bool,
) -> Result<Vec<u8>, PbpError> {
    let mut sections = PbpSections::unpack(pbp_bytes)?;
    validate_prx_elf_layout(&sections.data_psp, true)?;
    sections.param_sfo = crate::sfo::SfoBuilder {
        title: title.to_string(),
        enable_64mb_ram,
        ..Default::default()
    }
    .build();
    Ok(sections.pack())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_synthetic_prx_elf(
        p_paddr: u32,
        p_filesz: u32,
        p_memsz: u32,
        data_off: u32,
        data_align: u32,
        bss_off: u32,
    ) -> Vec<u8> {
        let mut elf = vec![0u8; 0x300];
        // ELF32 little-endian header (52 bytes)
        elf[0..4].copy_from_slice(b"\x7fELF");
        elf[4] = 1; // ELFCLASS32
        elf[5] = 1; // ELFDATA2LSB
        elf[6] = 1; // EV_CURRENT
        elf[16..18].copy_from_slice(&0xFFA0u16.to_le_bytes()); // ET_PSP_PRX
        elf[18..20].copy_from_slice(&8u16.to_le_bytes()); // EM_MIPS
        elf[28..32].copy_from_slice(&52u32.to_le_bytes()); // e_phoff
        elf[32..36].copy_from_slice(&0x180u32.to_le_bytes()); // e_shoff
        elf[42..44].copy_from_slice(&32u16.to_le_bytes()); // e_phentsize
        elf[44..46].copy_from_slice(&1u16.to_le_bytes()); // e_phnum
        elf[46..48].copy_from_slice(&40u16.to_le_bytes()); // e_shentsize
        elf[48..50].copy_from_slice(&4u16.to_le_bytes()); // e_shnum

        // PHDR[0] at offset 52 (32 bytes)
        let ph = 52;
        elf[ph..ph + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
        elf[ph + 4..ph + 8].copy_from_slice(&0x120u32.to_le_bytes()); // p_offset
        elf[ph + 8..ph + 12].copy_from_slice(&0u32.to_le_bytes()); // p_vaddr
        elf[ph + 12..ph + 16].copy_from_slice(&p_paddr.to_le_bytes()); // p_paddr
        elf[ph + 16..ph + 20].copy_from_slice(&p_filesz.to_le_bytes()); // p_filesz
        elf[ph + 20..ph + 24].copy_from_slice(&p_memsz.to_le_bytes()); // p_memsz
        elf[ph + 24..ph + 28].copy_from_slice(&5u32.to_le_bytes()); // PF_R | PF_X
        elf[ph + 28..ph + 32].copy_from_slice(&0x10u32.to_le_bytes()); // p_align

        let write_sh = |buf: &mut [u8],
                        idx: usize,
                        sh_type: u32,
                        flags: u32,
                        addr: u32,
                        off: u32,
                        size: u32,
                        align: u32| {
            let base = 0x180 + idx * 40;
            buf[base + 4..base + 8].copy_from_slice(&sh_type.to_le_bytes());
            buf[base + 8..base + 12].copy_from_slice(&flags.to_le_bytes());
            buf[base + 12..base + 16].copy_from_slice(&addr.to_le_bytes());
            buf[base + 16..base + 20].copy_from_slice(&off.to_le_bytes());
            buf[base + 20..base + 24].copy_from_slice(&size.to_le_bytes());
            buf[base + 32..base + 36].copy_from_slice(&align.to_le_bytes());
        };
        // SHDR[0]: SHT_NULL
        // SHDR[1]: .text (SHT_PROGBITS=1, SHF_ALLOC|EXEC=6)
        write_sh(&mut elf, 1, 1, 6, 0x0, 0x120, 0x2FF68, 16);
        // SHDR[2]: .data (SHT_PROGBITS=1, SHF_ALLOC|WRITE=3)
        write_sh(&mut elf, 2, 1, 3, 0x2FF80, data_off, 0x8C, data_align);
        // SHDR[3]: .bss (SHT_NOBITS=8, SHF_ALLOC|WRITE=3)
        write_sh(&mut elf, 3, 8, 3, 0x30030, bss_off, 0xCE84, 16);
        elf
    }

    #[test]
    fn packs_and_unpacks_all_8_eboot_pbp_sections() {
        let sections = PbpSections {
            param_sfo: b"\0PSFdummy".to_vec(),
            icon0_png: b"\x89PNGicon0".to_vec(),
            icon1_pmf: Vec::new(),
            pic0_png: Vec::new(),
            pic1_png: b"\x89PNGpic1data".to_vec(),
            snd0_at3: b"RIFFat3".to_vec(),
            data_psp: b"\x7fELFfakeprxpayload".to_vec(),
            data_psar: Vec::new(),
        };

        let packed = sections.pack();
        assert_eq!(&packed[0..4], b"\0PBP");
        let unpacked = PbpSections::unpack(&packed).expect("unpack pbp");
        assert_eq!(unpacked, sections);
    }

    #[test]
    fn rejects_prx_with_misaligned_data_overwriting_bss() {
        // Exact v0.1.2 failure geometry: align(64) static pushed .data to off=0x300c0 (vaddr+0x140)
        // and filesz=0x30050 overlapped .bss at 0x30030 (corrupting rust-psp HEAP).
        let bad_elf = build_synthetic_prx_elf(0x2B2B0, 0x30050, 0x3CED4, 0x300C0, 64, 0x30170);
        let err = validate_prx_elf_layout(&bad_elf, true)
            .expect_err("misaligned align(64) .data section must be rejected");
        assert!(matches!(
            err,
            PbpError::MisalignedPrxSection {
                section_index: 2,
                ..
            }
        ));
    }

    #[test]
    fn rejects_prx_where_filesz_overlaps_bss() {
        let bad_elf = build_synthetic_prx_elf(0x2B2B0, 0x30050, 0x3CED4, 0x300A0, 16, 0x30150);
        let err = validate_prx_elf_layout(&bad_elf, true)
            .expect_err("filesz overlapping .bss must be rejected");
        assert_eq!(
            err,
            PbpError::BssOverwrittenByFileData {
                filesz: 0x30050,
                bss_vaddr: 0x30030,
            }
        );
    }

    #[test]
    fn rejects_kernel_mode_prx_when_user_mode_required() {
        let kernel_elf =
            build_synthetic_prx_elf(0x8002B2B0, 0x30030, 0x3CEB4, 0x300A0, 16, 0x30150);
        let err = validate_prx_elf_layout(&kernel_elf, true)
            .expect_err("kernel-mode PRX must be rejected when user mode required");
        assert_eq!(err, PbpError::UnexpectedKernelMode { paddr: 0x8002B2B0 });
    }

    #[test]
    fn accepts_properly_aligned_user_mode_prx_elf() {
        let good_elf = build_synthetic_prx_elf(0x2B2B0, 0x30030, 0x3CEB4, 0x300A0, 16, 0x30150);
        validate_prx_elf_layout(&good_elf, true).expect("aligned user-mode PRX should pass");
    }

    #[test]
    fn patches_standalone_eboot_sfo_to_enable_64mb_memsize_and_validates() {
        let good_elf = build_synthetic_prx_elf(0x2B2B0, 0x30030, 0x3CEB4, 0x300A0, 16, 0x30150);
        let sfo_no_memsize = crate::sfo::SfoBuilder {
            title: "Raw cargo-psp".to_string(),
            enable_64mb_ram: false,
            ..Default::default()
        }
        .build();
        let raw_pbp = PbpSections {
            param_sfo: sfo_no_memsize,
            data_psp: good_elf.clone(),
            ..Default::default()
        }
        .pack();

        assert!(
            validate_eboot_memsize_64mb(&raw_pbp).is_err(),
            "EBOOT without MEMSIZE=1 must fail memsize validation"
        );

        let patched =
            patch_eboot_sfo(&raw_pbp, "Pokemon Unbound PSP", true).expect("patch sfo succeeds");
        validate_eboot_prx_layout(&patched, true).expect("patched PRX layout valid");
        validate_eboot_memsize_64mb(&patched).expect("patched EBOOT has MEMSIZE=1");

        let unpacked = PbpSections::unpack(&patched).unwrap();
        assert_eq!(unpacked.data_psp, good_elf);
        let sfo = crate::sfo::parse_sfo(&unpacked.param_sfo).unwrap();
        assert_eq!(
            sfo.get("TITLE"),
            Some(&crate::sfo::SfoValue::Utf8(
                "Pokemon Unbound PSP".to_string()
            ))
        );
        assert_eq!(sfo.get("MEMSIZE"), Some(&crate::sfo::SfoValue::U32(1)));
    }

    #[test]
    fn finalizes_kernel_prx_sets_p_paddr_high_bit_when_module_is_kernel() {
        let mut elf = build_synthetic_prx_elf(0x0000_0220, 0x30030, 0x3CEB4, 0x300A0, 16, 0x30150);
        // Place MODULE_INFO.mod_attribute = 0x1000 (kernel) at file offset 0x220
        elf[0x220..0x222].copy_from_slice(&0x1000u16.to_le_bytes());

        let finalized = finalize_kernel_prx(&elf).expect("kernel PRX finalizes");
        let p_paddr = read_u32_le(&finalized, 52 + 12).unwrap();
        assert_eq!(p_paddr, 0x8000_0220);

        // User-mode PRX (mod_attribute = 0x0000) must be rejected by finalize_kernel_prx
        elf[0x220..0x222].copy_from_slice(&0x0000u16.to_le_bytes());
        assert!(finalize_kernel_prx(&elf).is_err());
    }
}
