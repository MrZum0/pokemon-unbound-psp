//! Dual-Core Media Engine (ME) Parallel GBA PPU & Audio Pipeline.
//!
//! Incorporates mcidclan's MIT-licensed MIST (Media Engine Injected Syscall using Transfer)
//! DMACPLUS architecture (`0xBC800180`..`0xBC800190`, syscall tables `0x003CE870` Slim /
//! `0x0018A210` Phat) preserving Sony ME syscalls and sleep/wake support:
//! - https://github.com/mcidclan/psp-media-engine-mist
//! - https://github.com/mcidclan/psp-media-engine-custom-core
//!
//! Falls back seamlessly to `AndrewAltimit/rust-psp`'s `psp::me::MeExecutor`, and then to
//! single-core Allegrex rendering (e.g. under PPSSPP where custom ME tasks are unemulated).
//! Parallel ME PPU pipeline inspired by GBAdhoc & TheMrIron2's PSP Survival Guide.

use crate::hw_vfpu::memcpy_vfpu;
use crate::hw_vme::mix_audio_batch;
use psp::me::{MeExecutor, MeHandle, me_alloc, to_uncached};
use psp::sys;
use unbound_core::gba::apu::{AUDIO_BATCH_SAMPLES, VmeAudioBatch};
use unbound_core::gba::ppu::{
    GBA_HEIGHT, GBA_WIDTH, PpuFrameSnapshot, WIDE_TEX_WIDTH, WIDE_WIDTH, render_frame_abgr1555,
    swizzle_16bpp_to_psp,
};

// mcidclan DMACPLUS SC->ME hardware registers (MIT License, psp-media-engine-custom-core/dmacplus.h)
const DMACPLUS_SRC: u32 = 0xBC80_0180;
const DMACPLUS_DST: u32 = 0xBC80_0184;
const DMACPLUS_LLI: u32 = 0xBC80_0188;
const DMACPLUS_CTRL: u32 = 0xBC80_018C;
const DMACPLUS_STATUS: u32 = 0xBC80_0190;

// mcidclan MIST syscall table addresses (MIT License, psp-media-engine-mist/me-mist.c)
const MIST_SYSCALL_TABLE_SLIM: u32 = 0x003C_E870;
const MIST_SYSCALL_TABLE_PHAT: u32 = 0x0018_A210;
const MIST_SYSCALL_PARAMS_BASE: u32 = 0xBFC0_0600;
const MIST_CUSTOM_MAGIC: u32 = 0x00C0_FFEE;
const MIST_INJECT_INDEX: u32 = 0x1E0; // Unused H.264 slot in Game mode

const TEX_STRIDE_PIXELS: usize = WIDE_TEX_WIDTH; // 512 (covers both 240 and 282 wide cleanly)
const TEX_HEIGHT_PIXELS: usize = 256;
pub const SWIZZLED_TEX_U16_LEN: usize = TEX_STRIDE_PIXELS * TEX_HEIGHT_PIXELS;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum MeBackend {
    AllegrexFallback,
    RustPspMeExecutor,
    MistInjectedSyscall,
}

/// Uncached shared job packet living in ME-accessible kernel Partition 3 (`addr | 0x4000_0000`).
#[repr(C, align(64))]
pub struct MeSharedJob {
    pub snapshot: PpuFrameSnapshot,
    pub linear_fb: [u16; WIDE_WIDTH * GBA_HEIGHT],
    pub padded_tex: [u16; SWIZZLED_TEX_U16_LEN],
    pub swizzled_tex: [u16; SWIZZLED_TEX_U16_LEN],
    pub audio_batch: VmeAudioBatch,
    pub audio_stereo_out: [i16; AUDIO_BATCH_SAMPLES * 2],
    pub audio_frames_out: u32,
    pub use_vme: u32,
    pub vme_used: u32,
    pub render_us: u32,
    pub done_flag: u32,
}

/// Executed directly on the Sony PSP Media Engine coprocessor (no PSP syscalls, no heap allocs).
unsafe extern "C" fn me_render_and_mix_task(job_addr: i32) -> i32 {
    let job = unsafe { &mut *(job_addr as *mut MeSharedJob) };

    // 1. Render GBA frame (Modes 0-5, OAM sprites, windows, blending, optional 282x160 Smart Wide)
    let out_w = if job.snapshot.wide_mode != 0 {
        WIDE_WIDTH
    } else {
        GBA_WIDTH
    };
    render_frame_abgr1555(&job.snapshot, &mut job.linear_fb[..out_w * GBA_HEIGHT]);

    // 2. Pack linear rows into 512x256 staging buffer & swizzle for PSP GE texture cache
    for y in 0..GBA_HEIGHT {
        let src_row = &job.linear_fb[y * out_w..(y + 1) * out_w];
        let dst_row = &mut job.padded_tex[y * TEX_STRIDE_PIXELS..y * TEX_STRIDE_PIXELS + out_w];
        dst_row.copy_from_slice(src_row);
    }
    swizzle_16bpp_to_psp(
        &job.padded_tex,
        &mut job.swizzled_tex,
        TEX_STRIDE_PIXELS,
        TEX_HEIGHT_PIXELS,
    );

    // 3. Process 512-sample GBA audio batch through VME CGRA (or ME scalar fallback)
    let (frames, used_vme) = mix_audio_batch(
        &job.audio_batch,
        &mut job.audio_stereo_out,
        job.use_vme != 0,
    );
    job.audio_frames_out = frames as u32;
    job.vme_used = u32::from(used_vme);

    unsafe {
        core::ptr::write_volatile(&raw mut job.done_flag, 1);
    }
    frames as i32
}

/// Attempts mcidclan's MIST DMACPLUS syscall-table injection on real PSP hardware.
/// Safely returns `false` under PPSSPP where ME hardware registers are not emulated.
unsafe fn try_init_mist(psp_model: i32) -> bool {
    let me_clk = unsafe { sys::scePowerGetMeClockFrequency() };
    if me_clk <= 0 {
        return false;
    }

    // Verify ME scratchpad / syscall param window at 0xBFC0_0600 responds on real hardware
    let param_ptr = MIST_SYSCALL_PARAMS_BASE as *mut u32;
    let prev = unsafe { core::ptr::read_volatile(param_ptr.add(4)) };
    unsafe {
        core::ptr::write_volatile(param_ptr.add(4), MIST_CUSTOM_MAGIC);
    }
    let readback = unsafe { core::ptr::read_volatile(param_ptr.add(4)) };
    unsafe {
        core::ptr::write_volatile(param_ptr.add(4), prev);
    }
    if readback != MIST_CUSTOM_MAGIC {
        return false;
    }

    // Inject our ME task address into the ME syscall table via DMACPLUS SC->ME word transfer
    let table_base = if psp_model >= 1 {
        MIST_SYSCALL_TABLE_SLIM
    } else {
        MIST_SYSCALL_TABLE_PHAT
    };
    let target_slot = table_base + (MIST_INJECT_INDEX * 4);
    let task_addr = (me_render_and_mix_task as *const () as usize) as u32;

    if let Ok((aligned_ptr, blk_uid)) = unsafe { me_alloc(64, b"MistInject\0".as_ptr()) } {
        unsafe {
            core::ptr::write_volatile(aligned_ptr as *mut u32, task_addr);
            sys::sceKernelDcacheWritebackInvalidateAll();

            // DMACPLUS word transfer: SC -> ME (width=2 => 4 bytes, count=1)
            let ctrl: u32 =
                (1 << 31) | (1 << 25) | (2 << 21) | (2 << 18) | (1 << 15) | (1 << 12) | 1;
            psp::hw::hw_write32(DMACPLUS_SRC, (aligned_ptr as u32) & 0x1FFF_FFFF);
            psp::hw::hw_write32(DMACPLUS_DST, target_slot);
            psp::hw::hw_write32(DMACPLUS_LLI, 0);
            psp::hw::hw_write32(DMACPLUS_CTRL, ctrl);
            psp::hw::hw_write32(DMACPLUS_STATUS, 1);

            // Brief bounded wait for DMACPLUS channel completion
            for _ in 0..4096 {
                if (psp::hw::hw_read32(DMACPLUS_STATUS) & 1) == 0 {
                    break;
                }
            }
            sys::sceKernelFreePartitionMemory(blk_uid);
        }
        return true;
    }

    false
}

pub struct MediaEnginePipeline {
    pub backend: MeBackend,
    executor: Option<MeExecutor>,
    active_handle: Option<MeHandle>,
    job_ptr: *mut MeSharedJob,
    job_block: Option<sys::SceUid>,
    fallback_job: Option<alloc::boxed::Box<MeSharedJob>>,
}

impl MediaEnginePipeline {
    pub fn init(psp_model: i32, enable_me: bool) -> Self {
        if enable_me {
            let job_size = core::mem::size_of::<MeSharedJob>() as u32;
            if let Ok((uncached_ptr, job_block)) =
                unsafe { me_alloc(job_size, b"UnboundMeJob\0".as_ptr()) }
            {
                unsafe {
                    core::ptr::write_bytes(uncached_ptr, 0, job_size as usize);
                }
                let mist_ok = unsafe { try_init_mist(psp_model) };
                if let Ok(executor) = MeExecutor::new(16 * 1024) {
                    return Self {
                        backend: if mist_ok {
                            MeBackend::MistInjectedSyscall
                        } else {
                            MeBackend::RustPspMeExecutor
                        },
                        executor: Some(executor),
                        active_handle: None,
                        job_ptr: uncached_ptr as *mut MeSharedJob,
                        job_block: Some(job_block),
                        fallback_job: None,
                    };
                }
                unsafe {
                    sys::sceKernelFreePartitionMemory(job_block);
                }
            }
        }

        // Fallback heap-allocated job (used on PPSSPP or when ME toggle is disabled)
        let mut boxed = unsafe {
            let layout = alloc::alloc::Layout::new::<MeSharedJob>();
            let raw = alloc::alloc::alloc_zeroed(layout) as *mut MeSharedJob;
            alloc::boxed::Box::from_raw(raw)
        };
        let ptr = &mut *boxed as *mut MeSharedJob;
        Self {
            backend: MeBackend::AllegrexFallback,
            executor: None,
            active_handle: None,
            job_ptr: ptr,
            job_block: None,
            fallback_job: Some(boxed),
        }
    }

    /// Copies the latest GBA frame snapshot and audio batch into the uncached ME job
    /// using VFPU `lv.q`/`sv.q` transfers and kicks off parallel execution on the Media Engine.
    pub fn submit_frame(
        &mut self,
        snap: &PpuFrameSnapshot,
        audio: &VmeAudioBatch,
        use_me: bool,
        use_vme: bool,
    ) {
        unsafe {
            let job = &mut *self.job_ptr;
            // VFPU 16-byte aligned copy of only dirty 4KB VRAM pages (GBAdhoc-style optimization!)
            let dirty = snap.dirty_vram_mask;
            for page in 0..24usize {
                if (dirty & (1u32 << page)) != 0 {
                    let off = page * 4096;
                    memcpy_vfpu(
                        job.snapshot.vram.as_mut_ptr().add(off),
                        snap.vram.as_ptr().add(off),
                        4096,
                    );
                }
            }
            memcpy_vfpu(
                job.snapshot.pram.as_mut_ptr(),
                snap.pram.as_ptr(),
                snap.pram.len(),
            );
            memcpy_vfpu(
                job.snapshot.oam.as_mut_ptr(),
                snap.oam.as_ptr(),
                snap.oam.len(),
            );
            job.snapshot.lines = snap.lines;
            job.snapshot.dirty_vram_mask = dirty;
            job.snapshot.wide_mode = snap.wide_mode;
            job.audio_batch = audio.clone();
            job.use_vme = u32::from(use_vme);
            core::ptr::write_volatile(&raw mut job.done_flag, 0);
        }

        if use_me && self.backend != MeBackend::AllegrexFallback {
            if let Some(ref mut exec) = self.executor {
                let job_uncached = to_uncached(self.job_ptr) as i32;
                let handle = unsafe { exec.submit(me_render_and_mix_task, job_uncached) };
                self.active_handle = Some(handle);
                return;
            }
        }

        // Synchronous Allegrex fallback (PPSSPP / ME disabled)
        unsafe {
            me_render_and_mix_task(self.job_ptr as i32);
        }
    }

    /// Waits for the in-flight Media Engine render+mix job to finish and returns
    /// `(swizzled_texture_slice, mixed_audio_stereo_slice, vme_used)`.
    pub fn wait_and_get_output(&mut self) -> (&[u16], &[i16], bool) {
        if let (Some(exec), Some(handle)) = (self.executor.as_mut(), self.active_handle.take()) {
            let _ = exec.wait(&handle);
            exec.reset();
        }
        unsafe {
            let job = &*self.job_ptr;
            let frames = (job.audio_frames_out as usize).min(AUDIO_BATCH_SAMPLES);
            (
                &job.swizzled_tex,
                &job.audio_stereo_out[..frames * 2],
                job.vme_used != 0,
            )
        }
    }
}

impl Drop for MediaEnginePipeline {
    fn drop(&mut self) {
        if let Some(uid) = self.job_block.take() {
            unsafe {
                sys::sceKernelFreePartitionMemory(uid);
            }
        }
        let _ = self.fallback_job.take();
    }
}
