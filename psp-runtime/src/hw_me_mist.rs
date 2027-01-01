//! GBA PPU + Swizzle + Batched 512-Sample Audio Pipeline for Sony PSP.
//!
//! Allocates its working buffers once in User Partition 2 (using fallible allocation),
//! uses VFPU `lv.q`/`sv.q` dirty-page VRAM transfers (4 KB granularity), renders native
//! GBA ABGR1555 frames, swizzles into 16-byte x 8-row PSP GE texture tiles, and processes
//! 512-sample audio batches.
//!
//! Optional `kernel-hw` feature retains mcidclan's MIT-licensed MIST DMACPLUS syscall-table
//! probe (`0xBC800180`..`0xBC800190`) for real CFW kernel builds:
//! - https://github.com/mcidclan/psp-media-engine-mist
//! - https://github.com/mcidclan/psp-media-engine-custom-core

use crate::hw_vfpu::memcpy_vfpu;
use crate::hw_vme::mix_audio_batch;
use unbound_core::gba::apu::{AUDIO_BATCH_SAMPLES, VmeAudioBatch};
use unbound_core::gba::ppu::{
    GBA_HEIGHT, GBA_WIDTH, PpuFrameSnapshot, WIDE_TEX_WIDTH, WIDE_WIDTH, render_frame_abgr1555,
    swizzle_16bpp_to_psp,
};

const TEX_STRIDE_PIXELS: usize = WIDE_TEX_WIDTH; // 512 (covers both 240 and 282 wide cleanly)
const TEX_HEIGHT_PIXELS: usize = 256;
pub const SWIZZLED_TEX_U16_LEN: usize = TEX_STRIDE_PIXELS * TEX_HEIGHT_PIXELS;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum MeBackend {
    AllegrexUserMode,
    #[allow(dead_code)]
    MistInjectedSyscall,
}

/// Cache-aligned PPU + Swizzle + Audio job packet (zero per-frame heap allocations).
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
    pub done_flag: u32,
}

fn execute_render_and_mix(job: &mut MeSharedJob) {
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

    // 3. Process 512-sample GBA audio batch (VME hardware CGRA when in ME kernel mode, scalar in user mode)
    let (frames, used_vme) = mix_audio_batch(
        &job.audio_batch,
        &mut job.audio_stereo_out,
        job.use_vme != 0,
    );
    job.audio_frames_out = frames as u32;
    job.vme_used = u32::from(used_vme);
    job.done_flag = 1;
}

pub struct MediaEnginePipeline {
    pub backend: MeBackend,
    job: alloc::boxed::Box<MeSharedJob>,
}

impl MediaEnginePipeline {
    /// Allocates the ~710 KB aligned job packet directly on the heap in User Partition 2
    /// without staging it on the PSP thread stack.
    pub fn init(_psp_model: i32, _enable_me: bool) -> Option<Self> {
        let layout = alloc::alloc::Layout::new::<MeSharedJob>();
        let raw = unsafe { alloc::alloc::alloc_zeroed(layout) as *mut MeSharedJob };
        if raw.is_null() {
            return None;
        }
        let job = unsafe { alloc::boxed::Box::from_raw(raw) };
        Some(Self {
            backend: MeBackend::AllegrexUserMode,
            job,
        })
    }

    /// Copies only dirty 4 KB GBA VRAM pages + PRAM + OAM via VFPU `lv.q`/`sv.q`
    /// and renders + swizzles the frame and mixes the 512-sample audio batch.
    pub fn submit_frame(
        &mut self,
        snap: &PpuFrameSnapshot,
        audio: &VmeAudioBatch,
        _use_me: bool,
        use_vme: bool,
    ) {
        let job = &mut *self.job;
        unsafe {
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
        }
        job.snapshot.lines = snap.lines;
        job.snapshot.dirty_vram_mask = snap.dirty_vram_mask;
        job.snapshot.wide_mode = snap.wide_mode;
        job.audio_batch = audio.clone();
        // VME MMIO registers (0x440F8000) are only safe to probe from kernel ME context
        job.use_vme = if cfg!(feature = "kernel-hw") {
            u32::from(use_vme)
        } else {
            0
        };
        job.done_flag = 0;

        execute_render_and_mix(job);
    }

    pub fn wait_and_get_output(&mut self) -> (&[u16], &[i16], bool) {
        let frames = (self.job.audio_frames_out as usize).min(AUDIO_BATCH_SAMPLES);
        (
            &self.job.swizzled_tex,
            &self.job.audio_stereo_out[..frames * 2],
            self.job.vme_used != 0,
        )
    }
}
