//! Adaptive PSP-2000+ (64 MB RAM) vs PSP-1000 (32 MB RAM) UNBOUND.PAK loader.
//!
//! When `MEMSIZE=1` in PARAM.SFO unlocks 64 MB main RAM on PSP-2000/3000/Go/Street,
//! the entire 32 MB Pokemon Unbound ROM is loaded directly into main RAM for zero-stutter
//! execution. On PSP-1000 (32 MB total RAM), falls back to a 16 KB LRU Memory Stick page cache.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::ffi::c_void;
use psp::sys::{self, IoOpenFlags, IoWhence, SceUid};
use unbound_core::gba::bus::{ROM_PAGE_SIZE, RomBacking, RomPageCache, RomPageReader};
use unbound_core::pak::{BlockHint, PakHeader, extract_pak_hints, parse_pak_header};

pub const PAK_FILE_PATH: &str = "UNBOUND.PAK\0";

struct PspIoRomReader {
    fd: SceUid,
    rom_offset: usize,
    rom_len: usize,
}

impl RomPageReader for PspIoRomReader {
    fn rom_len(&self) -> usize {
        self.rom_len
    }

    fn read_page(&mut self, offset: usize, dst: &mut [u8]) {
        dst.fill(0);
        if offset >= self.rom_len {
            return;
        }
        let to_read = dst.len().min(self.rom_len - offset);
        unsafe {
            sys::sceIoLseek(self.fd, (self.rom_offset + offset) as i64, IoWhence::Set);
            sys::sceIoRead(self.fd, dst.as_mut_ptr() as *mut c_void, to_read as u32);
        }
    }
}

impl Drop for PspIoRomReader {
    fn drop(&mut self) {
        unsafe {
            sys::sceIoClose(self.fd);
        }
    }
}

pub struct LoadedUnboundPak {
    pub header: PakHeader,
    pub hints: Vec<BlockHint>,
    pub rom: RomBacking,
    pub resident_in_ram: bool,
}

pub fn load_unbound_pak() -> Result<LoadedUnboundPak, &'static str> {
    let fd = unsafe { sys::sceIoOpen(PAK_FILE_PATH.as_ptr(), IoOpenFlags::RD_ONLY, 0o777) };
    if fd.0 < 0 {
        return Err("UNBOUND.PAK not found next to EBOOT.PBP");
    }

    // Read 128-byte header
    let mut hdr_buf = [0u8; 128];
    let n = unsafe { sys::sceIoRead(fd, hdr_buf.as_mut_ptr() as *mut c_void, 128) };
    if n < 128 {
        unsafe { sys::sceIoClose(fd) };
        return Err("UNBOUND.PAK header truncated");
    }
    let header = parse_pak_header(&hdr_buf).map_err(|_| {
        unsafe { sys::sceIoClose(fd) };
        "Invalid UNBOUND.PAK header or checksum"
    })?;

    // Read pre-analyzed ARM/Thumb block hints
    let hints_byte_len = (header.hint_count as usize) * 8;
    let mut hints = Vec::new();
    if hints_byte_len > 0 {
        let mut full_prefix = vec![0u8; (header.hints_offset as usize) + hints_byte_len];
        full_prefix[..128].copy_from_slice(&hdr_buf);
        unsafe {
            sys::sceIoLseek(fd, header.hints_offset as i64, IoWhence::Set);
            sys::sceIoRead(
                fd,
                full_prefix[header.hints_offset as usize..].as_mut_ptr() as *mut c_void,
                hints_byte_len as u32,
            );
        }
        if let Ok(parsed) = extract_pak_hints(&full_prefix, &header) {
            hints = parsed;
        }
    }

    // Decide between Full-RAM preload (PSP-2000+ 64MB) vs 16KB LRU Page Cache (PSP-1000 32MB)
    let free_mem = unsafe { sys::sceKernelMaxFreeMemSize() } as usize;
    let rom_size = header.rom_size as usize;
    let need_for_ram = rom_size + 6 * 1024 * 1024; // Keep 6MB headroom for EWRAM/JIT/ME/heap

    if free_mem >= need_for_ram {
        let mut rom_vec = vec![0u8; rom_size];
        unsafe {
            sys::sceIoLseek(fd, header.rom_offset as i64, IoWhence::Set);
            let mut read_total = 0usize;
            while read_total < rom_size {
                let chunk = (rom_size - read_total).min(256 * 1024);
                let got = sys::sceIoRead(
                    fd,
                    rom_vec[read_total..].as_mut_ptr() as *mut c_void,
                    chunk as u32,
                );
                if got <= 0 {
                    break;
                }
                read_total += got as usize;
            }
            sys::sceIoClose(fd);
        }
        Ok(LoadedUnboundPak {
            header,
            hints,
            rom: RomBacking::InMemory(rom_vec),
            resident_in_ram: true,
        })
    } else {
        // PSP-1000 mode: dedicate 8 MB (512 x 16KB pages) to LRU ROM streaming cache
        let cache_slots = (8 * 1024 * 1024) / ROM_PAGE_SIZE;
        let reader = PspIoRomReader {
            fd,
            rom_offset: header.rom_offset as usize,
            rom_len: rom_size,
        };
        Ok(LoadedUnboundPak {
            header,
            hints,
            rom: RomBacking::PagedCache(RomPageCache::new(Box::new(reader), cache_slots)),
            resident_in_ram: false,
        })
    }
}
