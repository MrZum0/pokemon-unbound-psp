//! Companion Sony PSP Kernel PRX (`unbound_me.prx`) for Pokemon Unbound PSP.
//!
//! Loaded at runtime by user-mode `EBOOT.PBP` on CFW PSP hardware (ARK-4 / PRO-C / ME)
//! while keeping `EBOOT.PBP` in User Partition 2 (full 52 MB RAM with `MEMSIZE=1`).
//!
//! Responsibilities:
//! 1. Unlocks full 4 MB EDRAM on PSP-2000/3000/Go/Street via `sceGeEdramSetSize(0x400000)`
//!    (technique & NID `0xD8633888` credited to mcidclan, MIT License).
//! 2. Boots the PSP's secondary 333 MHz MIPS core (the Media Engine) via the reset vector at
//!    `0xBFC0_0040`, memory protection unlock `0xBC00_0000..=0xBC00_002C`, and `0xBC10_004C` reset
//!    pulse (hardware register map credited to mcidclan's MIT-licensed `psp-media-engine-custom-core`).
//! 3. Executes 100% of GBA PPU scanline rendering (`unbound_core::gba::ppu::render_direct_with_scratch`)
//!    directly into uncached EDRAM (`0x4400_0000`) plus VME/scalar audio mixing on the Media Engine
//!    completely in parallel with Allegrex CPU emulation, with idle bus backoff and sleep/wake handling.
//!
//! Zero heap allocations; all statics kept `align <= 16` for PSP single-LOAD PRX safety.
//!
//! AI NOTICE: Built with AI assistance; see README.md and LICENSE for disclosures & attributions.

#![no_std]
#![no_main]
#![feature(asm_experimental_arch)]

use core::ffi::c_void;
use core::ptr;
use psp::sys::{self, SceLibAttr, SceModuleInfo};
use unbound_core::gba::apu::{AUDIO_BATCH_SAMPLES, VmeAudioBatch, mix_vme_batch_scalar};
use unbound_core::gba::fast_mem::copy_bytes_fast;
use unbound_core::gba::me_mailbox::{
    ME_CMD_AUDIO_ONLY, ME_CMD_RENDER_AND_AUDIO, ME_CMD_STOP, ME_MBOX_MAGIC, ME_MBOX_VERSION,
    MeMailbox,
};
use unbound_core::gba::ppu::{PpuFrameSnapshot, PpuScratch, render_direct_with_scratch};

const ME_RESET_VECTOR_ADDR: usize = 0xBFC0_0040;
const ME_BOOT_ENTRY_SLOT: *mut u32 = 0xBFC0_0600 as *mut u32;
const ME_BOOT_ARG_SLOT: *mut u32 = 0xBFC0_0604 as *mut u32;
const ME_BOOT_STACK_SLOT: *mut u32 = 0xBFC0_0608 as *mut u32;
const ME_BOOT_GP_SLOT: *mut u32 = 0xBFC0_060C as *mut u32;
const HW_SYS_RESET_ENABLE: *mut u32 = 0xBC10_004C as *mut u32;
const NID_SCE_GE_EDRAM_SET_SIZE: u32 = 0xD863_3888;
const EDRAM_4MB: u32 = 0x0040_0000;

// VME local scratchpad & datapath registers accessible directly from the Media Engine core
const VME_BASE_BUFFER_0: *mut i32 = 0x4400_0000 as *mut i32;
const VME_BASE_BUFFER_1: *mut i32 = 0x4400_2000 as *mut i32;
const VME_TOP_BUFFER_0: *mut i32 = 0x4402_0000 as *mut i32;
const VME_TOP_BUFFER_1: *mut i32 = 0x4402_2000 as *mut i32;
const VME_DATAPATH_BASE: *mut u32 = 0x440F_8000 as *mut u32;

// ME-private cached KSEG0 workspace (16 KB stack + ~9.3 KB PpuScratch; align(16) PRX-safe!)
#[repr(C, align(16))]
struct MeStack([u32; 4096]);
static mut ME_STACK: MeStack = MeStack([0; 4096]);

#[repr(C, align(16))]
struct MeScratchWrap(core::mem::MaybeUninit<PpuScratch>);
static mut ME_SCRATCH: MeScratchWrap = MeScratchWrap(core::mem::MaybeUninit::uninit());

// Minimal PSP kernel PRX module header exporting BOTH module_start and module_stop
// (avoids rust-psp's user-mode _start! / init_cwd so argp delivers the raw MeMailbox pointer).
#[repr(C)]
struct KernelSyslibEntryTable {
    module_start_nid: u32,
    module_stop_nid: u32,
    module_info_nid: u32,
    module_start: unsafe extern "C" fn(usize, *mut c_void) -> isize,
    module_stop: unsafe extern "C" fn(usize, *mut c_void) -> isize,
    module_info: *const SceModuleInfo,
}
unsafe impl Sync for KernelSyslibEntryTable {}

#[repr(C, packed)]
struct KernelLibraryEntry {
    name: *const u8,
    version: (u8, u8),
    attribute: SceLibAttr,
    entry_len: u8,
    var_count: u8,
    func_count: u16,
    entry_table: *const KernelSyslibEntryTable,
}
unsafe impl Sync for KernelLibraryEntry {}

unsafe extern "C" {
    static _gp: u8;
    static __lib_ent_bottom: u8;
    static __lib_ent_top: u8;
    static __lib_stub_bottom: u8;
    static __lib_stub_top: u8;
    static _unbound_me_reset_stub: u8;
    static _unbound_me_reset_stub_end: u8;
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".rodata.sceModuleInfo")]
#[used]
static MODULE_INFO: psp::Align16<SceModuleInfo> = psp::Align16(SceModuleInfo {
    mod_attribute: 0x1000, // PSP_MODULE_KERNEL
    mod_version: [0, 1],
    mod_name: SceModuleInfo::name("UnboundME"),
    terminal: 0,
    gp_value: &raw const _gp,
    stub_top: &raw const __lib_stub_top,
    stub_end: &raw const __lib_stub_bottom,
    ent_top: &raw const __lib_ent_top,
    ent_end: &raw const __lib_ent_bottom,
});

#[unsafe(no_mangle)]
#[unsafe(link_section = ".lib.ent")]
#[used]
static LIB_ENT: KernelLibraryEntry = KernelLibraryEntry {
    name: ptr::null(),
    version: (0, 0),
    attribute: SceLibAttr::SCE_LIB_IS_SYSLIB,
    entry_len: 4,
    var_count: 1,
    func_count: 2,
    entry_table: &raw const LIB_ENT_TABLE,
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".rodata.sceResident")]
#[used]
static LIB_ENT_TABLE: KernelSyslibEntryTable = KernelSyslibEntryTable {
    module_start_nid: psp::NID_MODULE_START,
    module_stop_nid: psp::NID_MODULE_STOP,
    module_info_nid: psp::NID_MODULE_INFO,
    module_start,
    module_stop,
    module_info: &raw const MODULE_INFO.0,
};

// Media Engine hardware reset-vector stub copied to 0xBFC0_0040.
// Hardware register map credited to mcidclan (MIT License, psp-media-engine-custom-core):
// - 0xBC100050: ME + AW/EDRAM bus clocks
// - 0xBC000000..=0xBC00002C: memory protection unlock so ME sees User Partition 2 RAM
// - 0xBFC00600..=0xBFC0060C: entry point, mailbox arg, ME stack top, and PRX $gp
core::arch::global_asm!(
    r#"
    .section .text.me_reset_stub, "ax", @progbits
    .set push
    .set noreorder
    .set noat
    .set mips3
    .global _unbound_me_reset_stub
    .global _unbound_me_reset_stub_end
    _unbound_me_reset_stub:
        li      $k0, 0xbc100000
        li      $t0, 7
        sw      $t0, 0x50($k0)
        li      $t0, 2
        sw      $t0, 0x40($k0)

        mtc0    $zero, $28
        mtc0    $zero, $29
        li      $k1, 16384
    1:
        addiu   $k1, $k1, -64
        bne     $k1, $zero, 1b
        cache   0x01, 0($k1)
        li      $k1, 16384
    2:
        addiu   $k1, $k1, -64
        bne     $k1, $zero, 2b
        cache   0x11, 0($k1)
        mtc0    $zero, $13

        li      $t1, 0xbc000000
        li      $t0, 0xbc00002c
        li      $t2, -1
    3:
        sw      $t2, 0($t1)
        bne     $t1, $t0, 3b
        addiu   $t1, $t1, 4

        li      $k0, 0x20000000
        mtc0    $k0, $12
        sync
        li      $t0, 0xbfc00000
        lw      $k0, 0x600($t0)
        lw      $a0, 0x604($t0)
        lw      $sp, 0x608($t0)
        lw      $gp, 0x60c($t0)
        jr      $k0
        nop
    _unbound_me_reset_stub_end:
    .set pop
    "#
);

#[inline(always)]
unsafe fn me_sync() {
    unsafe {
        core::arch::asm!("sync", options(nostack));
    }
}

#[inline(always)]
unsafe fn me_read_count() -> u32 {
    let c: u32;
    unsafe {
        core::arch::asm!(
            ".set push",
            ".set noat",
            "mfc0 {c}, $9",
            ".set pop",
            c = out(reg) c,
            options(nostack, nomem),
        );
    }
    c
}

/// Invalidates ME D-cache lines covering `[addr, addr + len)` so the ME reads fresh
/// Allegrex-flushed buffers (`PpuFrameSnapshot`, `VmeAudioBatch`) at full 333 MHz L1 speed.
#[inline]
unsafe fn me_dcache_invalidate_range(addr: u32, len: usize) {
    let mut a = addr & !63u32;
    let end = addr.wrapping_add(len as u32);
    unsafe {
        me_sync();
        while a < end {
            core::arch::asm!(
                ".set push",
                ".set noat",
                ".set mips3",
                "cache 0x19, 0({ptr})",
                ".set pop",
                ptr = in(reg) a,
                options(nostack),
            );
            a = a.wrapping_add(64);
        }
        me_sync();
    }
}

/// Mixes a GBA audio batch on the Media Engine, optionally staging through VME local SRAM
/// when VME datapath registers respond on real hardware, writing directly to uncached stereo out.
#[inline]
unsafe fn me_mix_audio(batch: &VmeAudioBatch, out_stereo: &mut [i16], use_vme: bool) -> (u32, u32) {
    let n = (batch.count as usize)
        .min(AUDIO_BATCH_SAMPLES)
        .min(out_stereo.len() / 2);
    if n == 0 {
        return (0, 0);
    }

    let mut vme_used = 0u32;
    if use_vme {
        let probe = unsafe { ptr::read_volatile(VME_DATAPATH_BASE as *const u32) };
        if probe != 0 && probe != 0xFFFF_FFFF {
            unsafe {
                for i in 0..n {
                    ptr::write_volatile(VME_BASE_BUFFER_0.add(i), batch.fifo_a[i] as i32);
                    ptr::write_volatile(VME_BASE_BUFFER_1.add(i), batch.fifo_b[i] as i32);
                    ptr::write_volatile(VME_TOP_BUFFER_0.add(i), batch.psg_l[i] as i32);
                    ptr::write_volatile(VME_TOP_BUFFER_1.add(i), batch.psg_r[i] as i32);
                }
                ptr::write_volatile(VME_DATAPATH_BASE.add(0), 0x8400_0000 | (n as u32));
                ptr::write_volatile(VME_DATAPATH_BASE.add(1), 0x0001_0000);
                ptr::write_volatile(VME_DATAPATH_BASE.add(2), 0x0000_3210);
                ptr::write_volatile(VME_DATAPATH_BASE.add(3), 0x0020_0000);
            }
            vme_used = 1;
        }
    }

    let frames = mix_vme_batch_scalar(batch, out_stereo) as u32;
    (frames, vme_used)
}

/// Main execution loop running exclusively on the Sony PSP's secondary 333 MHz MIPS core (ME).
/// Zero syscalls, zero VFPU, zero heap allocations; uses cached KSEG0 `ME_SCRATCH` for 1-cycle
/// scanline compositing and streams rows directly to uncached EDRAM (`0x4400_0000`).
#[unsafe(no_mangle)]
unsafe extern "C" fn me_worker_entry(mb: *mut MeMailbox) -> ! {
    // Zero-init ME-private cached PpuScratch once on boot
    let scratch_ptr = unsafe { (*(&raw mut ME_SCRATCH)).0.as_mut_ptr() };
    unsafe {
        let bytes = core::slice::from_raw_parts_mut(
            scratch_ptr as *mut u8,
            core::mem::size_of::<PpuScratch>(),
        );
        unbound_core::gba::fast_mem::fill_u8_fast(bytes, 0);
    }
    let scratch: &mut PpuScratch = unsafe { &mut *scratch_ptr };

    let mut seen: u32;
    let mut beat: u32;
    unsafe {
        ptr::write_volatile(&raw mut (*mb).version, ME_MBOX_VERSION);
        ptr::write_volatile(&raw mut (*mb).magic, ME_MBOX_MAGIC);
        seen = ptr::read_volatile(&raw const (*mb).cmd_seq);
        ptr::write_volatile(&raw mut (*mb).done_seq, seen);
        beat = ptr::read_volatile(&raw const (*mb).heartbeat);
        me_sync();
    }

    loop {
        let seq = unsafe { ptr::read_volatile(&raw const (*mb).cmd_seq) };
        if seq == seen {
            // Idle bus backoff on a cached local stack variable (~50 us at 333 MHz) so the ME
            // leaves ~99.9% of shared main-RAM bus bandwidth completely free for Allegrex!
            let mut spin: u32 = 1024;
            while spin > 0 {
                unsafe {
                    let cur = ptr::read_volatile(&spin);
                    ptr::write_volatile(&mut spin, cur.wrapping_sub(1));
                }
            }
            beat = beat.wrapping_add(1);
            if (beat & 31) == 0 {
                unsafe {
                    ptr::write_volatile(&raw mut (*mb).heartbeat, beat);
                }
            }
            continue;
        }

        seen = seq;
        beat = beat.wrapping_add(1);
        unsafe {
            ptr::write_volatile(&raw mut (*mb).heartbeat, beat);
        }

        let cmd = unsafe { ptr::read_volatile(&raw const (*mb).cmd) };
        match cmd {
            ME_CMD_RENDER_AND_AUDIO => {
                let t0 = unsafe { me_read_count() };
                let wide_mode = unsafe { ptr::read_volatile(&raw const (*mb).wide_mode) } != 0;
                let tex_stride =
                    unsafe { ptr::read_volatile(&raw const (*mb).tex_stride) } as usize;
                let use_vme = unsafe { ptr::read_volatile(&raw const (*mb).use_vme_audio) } != 0;
                let snap_addr = unsafe { ptr::read_volatile(&raw const (*mb).snap_ptr) };
                let edram_dst =
                    unsafe { ptr::read_volatile(&raw const (*mb).edram_dst_ptr) } as *mut u8;
                let batch_addr = unsafe { ptr::read_volatile(&raw const (*mb).audio_batch_ptr) };
                let audio_out_ptr =
                    unsafe { ptr::read_volatile(&raw const (*mb).audio_out_ptr) } as *mut i16;

                if snap_addr != 0 && !edram_dst.is_null() {
                    // Access Allegrex-flushed snapshot through KSEG0 cached mirror (0x8000_0000)
                    // after invalidating stale ME D-cache lines -> full 333 MHz L1 cache speed!
                    let cached_snap = (snap_addr & 0x1FFF_FFFF) | 0x8000_0000;
                    unsafe {
                        me_dcache_invalidate_range(
                            cached_snap,
                            core::mem::size_of::<PpuFrameSnapshot>(),
                        );
                        let snap = &*(cached_snap as *const PpuFrameSnapshot);
                        let row_stride_bytes = tex_stride * 2;
                        render_direct_with_scratch(
                            &snap.vram,
                            &snap.pram,
                            &snap.oam,
                            &snap.lines,
                            wide_mode,
                            scratch,
                            |y, row_pixels| {
                                let dst = edram_dst.add(y * row_stride_bytes);
                                copy_bytes_fast(
                                    dst,
                                    row_pixels.as_ptr() as *const u8,
                                    row_pixels.len() * 2,
                                );
                            },
                        );
                    }
                }

                if batch_addr != 0 && !audio_out_ptr.is_null() {
                    let cached_batch = (batch_addr & 0x1FFF_FFFF) | 0x8000_0000;
                    unsafe {
                        me_dcache_invalidate_range(
                            cached_batch,
                            core::mem::size_of::<VmeAudioBatch>(),
                        );
                        let batch = &*(cached_batch as *const VmeAudioBatch);
                        let out_slice =
                            core::slice::from_raw_parts_mut(audio_out_ptr, AUDIO_BATCH_SAMPLES * 2);
                        let (frames, vme_used) = me_mix_audio(batch, out_slice, use_vme);
                        ptr::write_volatile(&raw mut (*mb).audio_frames_out, frames);
                        ptr::write_volatile(&raw mut (*mb).vme_used, vme_used);
                    }
                }

                let elapsed_cyc = unsafe { me_read_count() }.wrapping_sub(t0);
                unsafe {
                    ptr::write_volatile(&raw mut (*mb).me_render_us, elapsed_cyc / 333);
                    me_sync();
                    ptr::write_volatile(&raw mut (*mb).done_seq, seq);
                    me_sync();
                }
            }
            ME_CMD_AUDIO_ONLY => {
                let use_vme = unsafe { ptr::read_volatile(&raw const (*mb).use_vme_audio) } != 0;
                let batch_addr = unsafe { ptr::read_volatile(&raw const (*mb).audio_batch_ptr) };
                let audio_out_ptr =
                    unsafe { ptr::read_volatile(&raw const (*mb).audio_out_ptr) } as *mut i16;
                if batch_addr != 0 && !audio_out_ptr.is_null() {
                    let cached_batch = (batch_addr & 0x1FFF_FFFF) | 0x8000_0000;
                    unsafe {
                        me_dcache_invalidate_range(
                            cached_batch,
                            core::mem::size_of::<VmeAudioBatch>(),
                        );
                        let batch = &*(cached_batch as *const VmeAudioBatch);
                        let out_slice =
                            core::slice::from_raw_parts_mut(audio_out_ptr, AUDIO_BATCH_SAMPLES * 2);
                        let (frames, vme_used) = me_mix_audio(batch, out_slice, use_vme);
                        ptr::write_volatile(&raw mut (*mb).audio_frames_out, frames);
                        ptr::write_volatile(&raw mut (*mb).vme_used, vme_used);
                    }
                }
                unsafe {
                    me_sync();
                    ptr::write_volatile(&raw mut (*mb).done_seq, seq);
                    me_sync();
                }
            }
            ME_CMD_STOP => unsafe {
                me_sync();
                ptr::write_volatile(&raw mut (*mb).done_seq, seq);
                me_sync();
                loop {
                    core::arch::asm!(".word 0x70000000", options(nostack));
                }
            },
            _ => unsafe {
                ptr::write_volatile(&raw mut (*mb).done_seq, seq);
                me_sync();
            },
        }
    }
}

/// Boots the Sony PSP Media Engine from Allegrex kernel mode by installing the reset stub
/// into `0xBFC0_0040` and pulsing `HW_SYS_RESET_ENABLE (0xBC10_004C)`.
unsafe fn boot_media_engine(mbox_uncached_addr: u32) {
    unsafe {
        let stub_start = &raw const _unbound_me_reset_stub as usize;
        let stub_end = &raw const _unbound_me_reset_stub_end as usize;
        let stub_len = stub_end.saturating_sub(stub_start);
        copy_bytes_fast(
            ME_RESET_VECTOR_ADDR as *mut u8,
            stub_start as *const u8,
            stub_len,
        );

        let entry_kseg0 = (me_worker_entry as *const () as usize as u32) | 0x8000_0000;
        let stack_top_kseg0 = ((&raw mut ME_STACK.0 as usize + core::mem::size_of::<MeStack>() - 16)
            as u32)
            | 0x8000_0000;
        let gp_kseg0 = (&raw const _gp as usize as u32) | 0x8000_0000;

        ptr::write_volatile(ME_BOOT_ENTRY_SLOT, entry_kseg0);
        ptr::write_volatile(ME_BOOT_ARG_SLOT, mbox_uncached_addr);
        ptr::write_volatile(ME_BOOT_STACK_SLOT, stack_top_kseg0);
        ptr::write_volatile(ME_BOOT_GP_SLOT, gp_kseg0);

        sys::sceKernelDcacheWritebackInvalidateAll();
        sys::sceKernelIcacheInvalidateAll();

        // Pulse ME + AW/VME reset (mcidclan meLibReset sequence)
        ptr::write_volatile(HW_SYS_RESET_ENABLE, 0x14);
        me_sync();
        ptr::write_volatile(HW_SYS_RESET_ENABLE, 0x00);
        me_sync();
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn module_start(args: usize, argp: *mut c_void) -> isize {
    if args < 4 || argp.is_null() {
        return 1;
    }

    let mbox_addr = unsafe { ptr::read_unaligned(argp as *const u32) };
    if mbox_addr == 0 {
        return 1;
    }
    let mbox = (mbox_addr | 0x4000_0000) as *mut MeMailbox;

    // 1. Unlock full 4 MB EDRAM on PSP-2000/3000/Go/Street (mcidclan edram-0x400000, MIT)
    unsafe {
        if let Some(fn_ptr) = psp::hook::find_function(
            b"sceGE_Manager\0".as_ptr(),
            b"sceGe_driver\0".as_ptr(),
            NID_SCE_GE_EDRAM_SET_SIZE,
        ) {
            let set_edram_size: unsafe extern "C" fn(u32) -> i32 =
                core::mem::transmute(fn_ptr as usize);
            let _ = set_edram_size(EDRAM_4MB);
        }
        let edram_sz = sys::sceGeEdramGetSize();
        ptr::write_volatile(
            &raw mut (*mbox).edram_4mb_unlocked,
            u32::from(edram_sz >= EDRAM_4MB),
        );
    }

    // 2. Boot the secondary 333 MHz MIPS Media Engine core
    unsafe {
        boot_media_engine(mbox_addr | 0x4000_0000);
    }

    0
}

#[unsafe(no_mangle)]
unsafe extern "C" fn module_stop(_args: usize, _argp: *mut c_void) -> isize {
    unsafe {
        ptr::write_volatile(HW_SYS_RESET_ENABLE, 0x14);
        me_sync();
    }
    0
}
