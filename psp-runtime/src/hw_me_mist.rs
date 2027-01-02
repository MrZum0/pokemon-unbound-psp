//! Dual-Core Media Engine Companion PRX Host Driver + Zero-Copy Scratchpad Fallback.
//!
//! Architecture guided by mcidclan (`psp-media-engine-custom-core` & `edram-0x400000`, MIT)
//! and TheMrIron2's PSP Survival Guide:
//! - **Real PSP CFW (`unbound_me.prx` present):** Loads companion kernel PRX via `KUBridge`
//!   while keeping main `EBOOT.PBP` in User Mode (`MEMSIZE=1` = full 52 MB User Partition 2).
//!   Unlocks 4 MB EDRAM and runs 100% of GBA PPU rendering + VME/scalar audio mixing on the
//!   PSP's secondary 333 MHz MIPS core (Media Engine) in parallel with Allegrex CPU emulation
//!   using double-buffered snapshots and a cache-line-isolated uncached `MeMailbox`.
//! - **PPSSPP / OFW / Fallback:** Cleanly detects PPSSPP (`kemulator:`) or missing KUBridge/ME
//!   handshake (50 ms timeout) and runs zero-copy 16 KB Scratchpad SRAM -> VFPU -> uncached EDRAM
//!   rendering on Allegrex with zero overhead or crash risk.

use crate::hw_vfpu::memcpy_vfpu;
use crate::hw_vme::mix_audio_batch;
use alloc::boxed::Box;
use core::ffi::c_void;
use core::ptr;
use psp::sys::{self, IoOpenFlags, SceUid};
use unbound_core::gba::apu::{AUDIO_BATCH_SAMPLES, VmeAudioBatch};
use unbound_core::gba::bus::GbaBus;
use unbound_core::gba::me_mailbox::{
    ME_CMD_AUDIO_ONLY, ME_CMD_RENDER_AND_AUDIO, ME_CMD_STOP, ME_MBOX_MAGIC, MeMailbox,
};
use unbound_core::gba::ppu::{
    GBA_HEIGHT, OAM_SIZE, PRAM_SIZE, PpuFrameSnapshot, PpuScratch, ScanlineRegs,
    render_direct_with_scratch,
};

const ME_PRX_PATH: &str = "unbound_me.prx\0";
const ME_BOOT_TIMEOUT_MS: u32 = 50;
const ME_FRAME_WATCHDOG_US: u32 = 150_000; // 150 ms watchdog -> auto-fallback to Allegrex

unsafe extern "C" {
    #[link_name = "__kuKernelLoadModule_stub"]
    static KU_LOAD_MOD_STUB: [u32; 2];
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum MeBackend {
    AllegrexUserMode,
    DualCoreMediaEngine,
}

/// Compact 4 KB stereo audio mixing scratch allocated once on the heap (zero per-frame allocs).
#[repr(C, align(16))]
pub struct AudioMixScratch {
    pub audio_stereo_out: [i16; AUDIO_BATCH_SAMPLES * 2],
    pub audio_frames_out: usize,
    pub vme_used: bool,
}

struct InFlightJob {
    slot: usize,
    seq: u32,
    rendered_video: bool,
    tex_stride: usize,
}

struct DualCoreState {
    mod_id: SceUid,
    _mbox_backing: Box<[u8; 256]>,
    mbox_uncached: *mut MeMailbox,
    snaps: [Box<PpuFrameSnapshot>; 2],
    pending_vram_dirty: [u32; 2],
    batches: [Box<VmeAudioBatch>; 2],
    _audio_out_backing: [Box<[u8; AUDIO_BATCH_SAMPLES * 4 + 128]>; 2],
    audio_out_uncached: [*mut i16; 2],
    next_slot: usize,
    cmd_seq: u32,
    in_flight: Option<InFlightJob>,
    last_me_us: u32,
    edram_4mb_unlocked: bool,
}

pub struct MediaEnginePipeline {
    pub backend: MeBackend,
    buf: Box<AudioMixScratch>,
    dual: Option<DualCoreState>,
}

fn is_ppsspp_emulator() -> bool {
    let mut ver: u32 = 0;
    let ret = unsafe {
        sys::sceIoDevctl(
            b"kemulator:\0".as_ptr(),
            0x0000_0003,
            ptr::null_mut(),
            0,
            &mut ver as *mut u32 as *mut c_void,
            4,
        )
    };
    ret >= 0
}

fn ku_bridge_resolved() -> bool {
    unsafe {
        let w0 = ptr::read_volatile(&raw const KU_LOAD_MOD_STUB[0]);
        let w1 = ptr::read_volatile(&raw const KU_LOAD_MOD_STUB[1]);
        // Firmware patches resolved user syscall stubs to `jr $ra` (0x03E00008) + `syscall N`
        w0 == 0x03E0_0008 && (w1 & 0x3F) == 0x0C
    }
}

fn alloc_zeroed_box<T>() -> Option<Box<T>> {
    let layout = alloc::alloc::Layout::new::<T>();
    let raw = unsafe { alloc::alloc::alloc_zeroed(layout) as *mut T };
    if raw.is_null() {
        return None;
    }
    Some(unsafe { Box::from_raw(raw) })
}

#[inline(always)]
fn align_up_64(addr: usize) -> usize {
    (addr + 63) & !63
}

fn try_init_dual_core_me() -> Option<DualCoreState> {
    if is_ppsspp_emulator() || !ku_bridge_resolved() {
        return None;
    }

    // Verify unbound_me.prx exists next to EBOOT.PBP before invoking KUBridge
    let fd = unsafe { sys::sceIoOpen(ME_PRX_PATH.as_ptr(), IoOpenFlags::RD_ONLY, 0o777) };
    if fd.0 < 0 {
        return None;
    }
    unsafe {
        sys::sceIoClose(fd);
    }

    // Allocate 64-byte cache-line-isolated MeMailbox on heap (zero align(64) statics in .bss!)
    let mut mbox_backing = alloc_zeroed_box::<[u8; 256]>()?;
    let mbox_aligned = align_up_64(mbox_backing.as_mut_ptr() as usize);
    unsafe {
        sys::sceKernelDcacheWritebackInvalidateRange(mbox_aligned as *const c_void, 128);
    }
    let mbox_uncached = (mbox_aligned | 0x4000_0000) as *mut MeMailbox;
    unsafe {
        ptr::write_volatile(mbox_uncached, MeMailbox::default());
        core::arch::asm!("sync", options(nostack));
    }

    let mod_id =
        unsafe { sys::kubridge::kuKernelLoadModule(ME_PRX_PATH.as_ptr(), 0, ptr::null_mut()) };
    if mod_id.0 < 0 {
        return None;
    }

    let mut status: i32 = 0;
    let mut arg: u32 = mbox_uncached as u32;
    let start_ret = unsafe {
        sys::sceKernelStartModule(
            mod_id,
            4,
            &mut arg as *mut u32 as *mut c_void,
            &mut status,
            ptr::null_mut(),
        )
    };
    if start_ret < 0 {
        unsafe {
            sys::sceKernelUnloadModule(mod_id);
        }
        return None;
    }

    // Wait up to 50 ms for the secondary 333 MHz Media Engine core to answer handshake
    let mut ready = false;
    for _ in 0..ME_BOOT_TIMEOUT_MS {
        let magic = unsafe { ptr::read_volatile(&raw const (*mbox_uncached).magic) };
        if magic == ME_MBOX_MAGIC {
            ready = true;
            break;
        }
        unsafe {
            sys::sceKernelDelayThread(1_000);
        }
    }

    if !ready {
        let mut stop_status: i32 = 0;
        unsafe {
            sys::sceKernelStopModule(
                mod_id,
                0,
                ptr::null_mut(),
                &mut stop_status,
                ptr::null_mut(),
            );
            sys::sceKernelUnloadModule(mod_id);
        }
        return None;
    }

    let edram_4mb_unlocked =
        unsafe { ptr::read_volatile(&raw const (*mbox_uncached).edram_4mb_unlocked) } != 0;

    // Allocate double-buffered snapshots & audio batches + uncached stereo out buffers
    let snap0 = PpuFrameSnapshot::boxed_new();
    let snap1 = PpuFrameSnapshot::boxed_new();
    let batch0 = alloc_zeroed_box::<VmeAudioBatch>()?;
    let batch1 = alloc_zeroed_box::<VmeAudioBatch>()?;
    let mut out0 = alloc_zeroed_box::<[u8; AUDIO_BATCH_SAMPLES * 4 + 128]>()?;
    let mut out1 = alloc_zeroed_box::<[u8; AUDIO_BATCH_SAMPLES * 4 + 128]>()?;
    let out0_addr = align_up_64(out0.as_mut_ptr() as usize);
    let out1_addr = align_up_64(out1.as_mut_ptr() as usize);
    unsafe {
        sys::sceKernelDcacheWritebackInvalidateRange(
            out0_addr as *const c_void,
            (AUDIO_BATCH_SAMPLES * 4) as u32,
        );
        sys::sceKernelDcacheWritebackInvalidateRange(
            out1_addr as *const c_void,
            (AUDIO_BATCH_SAMPLES * 4) as u32,
        );
    }

    Some(DualCoreState {
        mod_id,
        _mbox_backing: mbox_backing,
        mbox_uncached,
        snaps: [snap0, snap1],
        pending_vram_dirty: [0x00FF_FFFF, 0x00FF_FFFF],
        batches: [batch0, batch1],
        _audio_out_backing: [out0, out1],
        audio_out_uncached: [
            (out0_addr | 0x4000_0000) as *mut i16,
            (out1_addr | 0x4000_0000) as *mut i16,
        ],
        next_slot: 0,
        cmd_seq: 0,
        in_flight: None,
        last_me_us: 0,
        edram_4mb_unlocked,
    })
}

impl MediaEnginePipeline {
    pub fn init(enable_me: bool) -> Option<Self> {
        let buf = alloc_zeroed_box::<AudioMixScratch>()?;
        let dual = if enable_me {
            try_init_dual_core_me()
        } else {
            None
        };
        let backend = if dual.is_some() {
            MeBackend::DualCoreMediaEngine
        } else {
            MeBackend::AllegrexUserMode
        };
        Some(Self { backend, buf, dual })
    }

    #[inline(always)]
    pub fn is_dual_core(&self) -> bool {
        self.dual.is_some()
    }

    #[inline(always)]
    pub fn edram_4mb_unlocked_by_prx(&self) -> bool {
        self.dual
            .as_ref()
            .map(|d| d.edram_4mb_unlocked)
            .unwrap_or(false)
    }

    #[inline(always)]
    pub fn last_me_render_us(&self) -> u32 {
        self.dual.as_ref().map(|d| d.last_me_us).unwrap_or(0)
    }

    fn shutdown_dual_core(&mut self) {
        if let Some(dual) = self.dual.take() {
            unsafe {
                let mb = dual.mbox_uncached;
                ptr::write_volatile(&raw mut (*mb).cmd, ME_CMD_STOP);
                core::arch::asm!("sync", options(nostack));
                let next_seq = dual.cmd_seq.wrapping_add(1);
                ptr::write_volatile(&raw mut (*mb).cmd_seq, next_seq);
                core::arch::asm!("sync", options(nostack));
                sys::sceKernelDelayThread(2_000);
                let mut stop_status: i32 = 0;
                sys::sceKernelStopModule(
                    dual.mod_id,
                    0,
                    ptr::null_mut(),
                    &mut stop_status,
                    ptr::null_mut(),
                );
                sys::sceKernelUnloadModule(dual.mod_id);
            }
        }
        self.backend = MeBackend::AllegrexUserMode;
    }

    /// Waits for any in-flight Media Engine job (with a 150 ms watchdog).
    /// Returns `Some((stereo_pcm, vme_used, rendered_video, tex_stride))` if a job completed,
    /// or `None` if no job was in flight (or if the ME watchdog tripped and fell back to Allegrex).
    pub fn wait_inflight(&mut self) -> Option<(&[i16], bool, bool, usize)> {
        let Some(dual) = self.dual.as_mut() else {
            return None;
        };
        let job = dual.in_flight.take()?;
        let mb = dual.mbox_uncached;
        let t0 = unsafe { sys::sceKernelGetSystemTimeLow() };

        loop {
            let done = unsafe { ptr::read_volatile(&raw const (*mb).done_seq) };
            if done == job.seq {
                break;
            }
            let elapsed = unsafe { sys::sceKernelGetSystemTimeLow() }.wrapping_sub(t0);
            if elapsed > ME_FRAME_WATCHDOG_US {
                // Watchdog fallback: cleanly disable ME and continue on Allegrex with zero crash
                self.shutdown_dual_core();
                return None;
            }
            unsafe {
                sys::sceKernelDelayThread(200);
            }
        }

        let frames = (unsafe { ptr::read_volatile(&raw const (*mb).audio_frames_out) } as usize)
            .min(AUDIO_BATCH_SAMPLES);
        let vme_used = unsafe { ptr::read_volatile(&raw const (*mb).vme_used) } != 0;
        dual.last_me_us = unsafe { ptr::read_volatile(&raw const (*mb).me_render_us) };

        let out_ptr = dual.audio_out_uncached[job.slot];
        let pcm = unsafe { core::slice::from_raw_parts(out_ptr as *const i16, frames * 2) };
        Some((pcm, vme_used, job.rendered_video, job.tex_stride))
    }

    /// Submits a frame asynchronously to the secondary 333 MHz Media Engine core so Allegrex
    /// immediately proceeds to emulate the next GBA frame in parallel.
    #[allow(clippy::too_many_arguments)]
    pub fn submit_async_frame(
        &mut self,
        bus: &mut GbaBus,
        lines: &[ScanlineRegs; GBA_HEIGHT],
        wide_mode: bool,
        edram_uncached_dst: *mut u8,
        tex_stride: usize,
        use_vme: bool,
        skip_video: bool,
    ) -> bool {
        let Some(dual) = self.dual.as_mut() else {
            return false;
        };
        let slot = dual.next_slot;
        dual.next_slot ^= 1;

        let snap = &mut dual.snaps[slot];
        let batch = &mut dual.batches[slot];

        if !skip_video {
            // Track dirty 4 KB VRAM pages independently per double-buffer slot so neither
            // snapshot ever misses a page update from the previous frame!
            let new_dirty = bus.dirty_vram_mask;
            bus.dirty_vram_mask = 0;
            dual.pending_vram_dirty[0] |= new_dirty;
            dual.pending_vram_dirty[1] |= new_dirty;
            let copy_mask = dual.pending_vram_dirty[slot];
            dual.pending_vram_dirty[slot] = 0;
            if copy_mask != 0 {
                for page in 0..24usize {
                    if (copy_mask & (1u32 << page)) != 0 {
                        let start = page * 4096;
                        unsafe {
                            unbound_core::gba::fast_mem::copy_bytes_fast(
                                snap.vram.as_mut_ptr().add(start),
                                bus.vram.as_ptr().add(start),
                                4096,
                            );
                        }
                    }
                }
            }
            unsafe {
                unbound_core::gba::fast_mem::copy_bytes_fast(
                    snap.pram.as_mut_ptr(),
                    bus.pram.as_ptr(),
                    PRAM_SIZE,
                );
                unbound_core::gba::fast_mem::copy_bytes_fast(
                    snap.oam.as_mut_ptr(),
                    bus.oam.as_ptr(),
                    OAM_SIZE,
                );
                unbound_core::gba::fast_mem::copy_bytes_fast(
                    snap.lines.as_mut_ptr() as *mut u8,
                    lines.as_ptr() as *const u8,
                    core::mem::size_of::<[ScanlineRegs; GBA_HEIGHT]>(),
                );
            }
            snap.dirty_vram_mask = copy_mask;
            snap.wide_mode = u32::from(wide_mode);
            unsafe {
                sys::sceKernelDcacheWritebackRange(
                    (&**snap) as *const PpuFrameSnapshot as *const c_void,
                    core::mem::size_of::<PpuFrameSnapshot>() as u32,
                );
            }
        }

        // Copy only the active audio batch header + samples into the double-buffered slot
        let src_batch = &bus.apu.batch;
        let cnt = (src_batch.count as usize).min(AUDIO_BATCH_SAMPLES);
        batch.count = cnt as u32;
        batch.gain_a_l = src_batch.gain_a_l;
        batch.gain_a_r = src_batch.gain_a_r;
        batch.gain_b_l = src_batch.gain_b_l;
        batch.gain_b_r = src_batch.gain_b_r;
        batch.psg_gain = src_batch.psg_gain;
        if cnt > 0 {
            unsafe {
                unbound_core::gba::fast_mem::copy_bytes_fast(
                    batch.fifo_a.as_mut_ptr() as *mut u8,
                    src_batch.fifo_a.as_ptr() as *const u8,
                    cnt * 2,
                );
                unbound_core::gba::fast_mem::copy_bytes_fast(
                    batch.fifo_b.as_mut_ptr() as *mut u8,
                    src_batch.fifo_b.as_ptr() as *const u8,
                    cnt * 2,
                );
                unbound_core::gba::fast_mem::copy_bytes_fast(
                    batch.psg_l.as_mut_ptr() as *mut u8,
                    src_batch.psg_l.as_ptr() as *const u8,
                    cnt * 2,
                );
                unbound_core::gba::fast_mem::copy_bytes_fast(
                    batch.psg_r.as_mut_ptr() as *mut u8,
                    src_batch.psg_r.as_ptr() as *const u8,
                    cnt * 2,
                );
            }
        }
        unsafe {
            sys::sceKernelDcacheWritebackRange(
                (&**batch) as *const VmeAudioBatch as *const c_void,
                core::mem::size_of::<VmeAudioBatch>() as u32,
            );
        }

        let mb = dual.mbox_uncached;
        let next_seq = dual.cmd_seq.wrapping_add(1);
        dual.cmd_seq = next_seq;
        unsafe {
            ptr::write_volatile(
                &raw mut (*mb).cmd,
                if skip_video {
                    ME_CMD_AUDIO_ONLY
                } else {
                    ME_CMD_RENDER_AND_AUDIO
                },
            );
            ptr::write_volatile(&raw mut (*mb).wide_mode, u32::from(wide_mode));
            ptr::write_volatile(&raw mut (*mb).tex_stride, tex_stride as u32);
            ptr::write_volatile(&raw mut (*mb).use_vme_audio, u32::from(use_vme));
            ptr::write_volatile(
                &raw mut (*mb).snap_ptr,
                (&**snap) as *const PpuFrameSnapshot as u32,
            );
            ptr::write_volatile(&raw mut (*mb).edram_dst_ptr, edram_uncached_dst as u32);
            ptr::write_volatile(
                &raw mut (*mb).audio_batch_ptr,
                (&**batch) as *const VmeAudioBatch as u32,
            );
            ptr::write_volatile(
                &raw mut (*mb).audio_out_ptr,
                dual.audio_out_uncached[slot] as u32,
            );
            core::arch::asm!("sync", options(nostack));
            ptr::write_volatile(&raw mut (*mb).cmd_seq, next_seq);
            core::arch::asm!("sync", options(nostack));
        }

        dual.in_flight = Some(InFlightJob {
            slot,
            seq: next_seq,
            rendered_video: !skip_video,
            tex_stride,
        });
        true
    }

    /// Mixes only the audio batch on Allegrex (used on skipped video frames in single-core mode).
    pub fn mix_audio_only(&mut self, audio: &VmeAudioBatch, use_vme: bool) -> (&[i16], bool) {
        let allow_vme = cfg!(feature = "kernel-hw") && use_vme;
        let (frames, used_vme) = mix_audio_batch(audio, &mut self.buf.audio_stereo_out, allow_vme);
        self.buf.audio_frames_out = frames;
        self.buf.vme_used = used_vme;
        (&self.buf.audio_stereo_out[..frames * 2], used_vme)
    }

    /// Single-core fallback: renders every scanline inside 1-cycle 16 KB Scratchpad SRAM and
    /// streams it directly into uncached EDRAM via VFPU `lv.q`/`sv.q` bursts, then mixes audio.
    #[allow(clippy::too_many_arguments)]
    pub fn render_direct_to_edram(
        &mut self,
        vram: &[u8],
        pram: &[u8; PRAM_SIZE],
        oam: &[u8; OAM_SIZE],
        lines: &[ScanlineRegs; GBA_HEIGHT],
        wide_mode: bool,
        ppu_scratch: &mut PpuScratch,
        edram_uncached_dst: *mut u8,
        tex_stride: usize,
        audio: &VmeAudioBatch,
        use_vme: bool,
    ) -> (&[i16], bool) {
        let row_stride_bytes = tex_stride * 2;
        render_direct_with_scratch(
            vram,
            pram,
            oam,
            lines,
            wide_mode,
            ppu_scratch,
            |y, row_pixels| unsafe {
                let dst = edram_uncached_dst.add(y * row_stride_bytes);
                memcpy_vfpu(dst, row_pixels.as_ptr() as *const u8, row_pixels.len() * 2);
            },
        );

        let allow_vme = cfg!(feature = "kernel-hw") && use_vme;
        let (frames, used_vme) = mix_audio_batch(audio, &mut self.buf.audio_stereo_out, allow_vme);
        self.buf.audio_frames_out = frames;
        self.buf.vme_used = used_vme;
        (&self.buf.audio_stereo_out[..frames * 2], used_vme)
    }
}

impl Drop for MediaEnginePipeline {
    fn drop(&mut self) {
        self.shutdown_dual_core();
    }
}
