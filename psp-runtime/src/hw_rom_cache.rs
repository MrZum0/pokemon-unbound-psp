//! Adaptive PSP-2000+ (64 MB RAM) vs PSP-1000 (32 MB RAM) UNBOUND.PAK loader.
//!
//! Uses fallible `try_reserve_exact` allocations in User Partition 2 (`SceKernelPrimaryUserPartition`)
//! so the runtime never triggers Rust's OOM abort handler. When `MEMSIZE=1` unlocks 64 MB RAM
//! on PSP-2000/3000/Go/Street or PPSSPP, the full 32 MB Pokemon Unbound ROM is loaded directly
//! into RAM for zero-stutter execution; on 32 MB PSP-1000 systems, falls back cleanly to a
//! single-slab adaptive 16 KB LRU Memory Stick page cache.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::ffi::c_void;
use psp::sys::{self, IoOpenFlags, IoWhence, SceUid};
use unbound_core::gba::bus::{ROM_PAGE_SIZE, RomBacking, RomPageCache, RomPageReader};
use unbound_core::pak::{BlockHint, PakHeader, parse_pak_header};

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
    pub lru_cache_kb: usize,
    pub detected_free_kb: usize,
}

fn read_hints(fd: SceUid, header: &PakHeader) -> Vec<BlockHint> {
    let count = (header.hint_count as usize).min(4096);
    let byte_len = count * 8;
    if byte_len == 0 {
        return Vec::new();
    }

    let mut raw = Vec::new();
    if raw.try_reserve_exact(byte_len).is_err() {
        return Vec::new();
    }
    raw.resize(byte_len, 0);

    let got = unsafe {
        sys::sceIoLseek(fd, header.hints_offset as i64, IoWhence::Set);
        sys::sceIoRead(fd, raw.as_mut_ptr() as *mut c_void, byte_len as u32)
    };
    if got < byte_len as i32 {
        return Vec::new();
    }

    let mut hints = Vec::new();
    if hints.try_reserve_exact(count).is_err() {
        return Vec::new();
    }
    for chunk in raw.chunks_exact(8) {
        let addr = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let flags = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        hints.push(BlockHint { addr, flags });
    }
    hints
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

    // Read pre-analyzed ARM/Thumb block hints (initializes rust-psp's 8 MB user arena if needed)
    let hints = read_hints(fd, &header);

    // Measure largest contiguous free block remaining in User Partition 2 AFTER arena init.
    // Keep at least 5 MB headroom outside the 8 MB arena for the 2 MB MIPS JIT cache,
    // 16K-entry LUT, double-buffered ME PpuFrameSnapshots, EWRAM, and OS allocations.
    // On 64 MB PSP-2000+/PPSSPP with MEMSIZE=1, free_mem is ~43-44 MB (>> 37 MB needed for 32 MB ROM).
    let free_mem = unsafe { sys::sceKernelMaxFreeMemSize() } as usize;
    let rom_size = header.rom_size as usize;
    let need_for_ram = rom_size.saturating_add(5 * 1024 * 1024);

    if free_mem >= need_for_ram {
        let mut rom_vec = Vec::new();
        if rom_vec.try_reserve_exact(rom_size).is_ok() {
            rom_vec.resize(rom_size, 0);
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
            return Ok(LoadedUnboundPak {
                header,
                hints,
                rom: RomBacking::InMemory(rom_vec),
                resident_in_ram: true,
                lru_cache_kb: 0,
                detected_free_kb: free_mem / 1024,
            });
        }
    }

    // PSP-1000 / 32 MB RAM mode: adaptively allocate a single flat contiguous LRU ROM cache slab
    // (trying 6 MB -> 4 MB -> 2 MB -> 1 MB -> 512 KB via fallible allocation, never aborting!)
    let mut reader = Some(Box::new(PspIoRomReader {
        fd,
        rom_offset: header.rom_offset as usize,
        rom_len: rom_size,
    }));

    const CANDIDATE_SLAB_BYTES: [usize; 5] = [
        6 * 1024 * 1024,
        4 * 1024 * 1024,
        2 * 1024 * 1024,
        1024 * 1024,
        512 * 1024,
    ];

    for &slab_bytes in &CANDIDATE_SLAB_BYTES {
        if free_mem < slab_bytes + 2 * 1024 * 1024 && slab_bytes > 512 * 1024 {
            continue;
        }
        let slots = slab_bytes / ROM_PAGE_SIZE;
        let boxed_reader = reader.take().unwrap();
        if let Some(cache) = RomPageCache::try_new(boxed_reader, slots) {
            return Ok(LoadedUnboundPak {
                header,
                hints,
                rom: RomBacking::PagedCache(cache),
                resident_in_ram: false,
                lru_cache_kb: slab_bytes / 1024,
                detected_free_kb: free_mem / 1024,
            });
        }
        // Re-open fd if allocation failed (Box<PspIoRomReader> was dropped cleanly)
        let new_fd = unsafe { sys::sceIoOpen(PAK_FILE_PATH.as_ptr(), IoOpenFlags::RD_ONLY, 0o777) };
        if new_fd.0 < 0 {
            return Err("Failed to reopen UNBOUND.PAK during cache fallback");
        }
        reader = Some(Box::new(PspIoRomReader {
            fd: new_fd,
            rom_offset: header.rom_offset as usize,
            rom_len: rom_size,
        }));
    }

    Err("Insufficient free PSP user memory to initialize ROM cache")
}
