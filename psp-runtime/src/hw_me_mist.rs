//! Zero-Double-Copy GBA PPU + Single-Pass PSP Texture Swizzle + Batched Audio Pipeline.
//!
//! Renders directly from `&PpuFrameSnapshot` (eliminating the redundant 96 KB VRAM copy),
//! swizzles only the active 160 scanlines in a single pass (`256x160` = 80 KB in standard
//! modes, `512x160` = 160 KB in SmartWide), and mixes the full ~738-sample GBA frame batch.

use crate::hw_vme::mix_audio_batch;
use unbound_core::gba::apu::{AUDIO_BATCH_SAMPLES, VmeAudioBatch};
use unbound_core::gba::ppu::{
    GBA_HEIGHT, GBA_WIDTH, PSP_TEX_WIDTH, PpuFrameSnapshot, WIDE_TEX_WIDTH, WIDE_WIDTH,
    render_frame_abgr1555, swizzle_linear_rows_to_psp,
};

pub const MAX_SWIZZLED_ACTIVE_U16: usize = WIDE_TEX_WIDTH * GBA_HEIGHT; // 512 * 160 = 160 KB

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum MeBackend {
    AllegrexUserMode,
    #[allow(dead_code)]
    MistInjectedSyscall,
}

/// Cache-aligned working buffers allocated once in User Partition 2 (zero per-frame heap allocs).
#[repr(C, align(64))]
pub struct RenderScratch {
    pub linear_fb: [u16; WIDE_WIDTH * GBA_HEIGHT],
    pub swizzled_tex: [u16; MAX_SWIZZLED_ACTIVE_U16],
    pub audio_stereo_out: [i16; AUDIO_BATCH_SAMPLES * 2],
    pub active_tex_stride: usize,
    pub active_tex_u16_len: usize,
    pub audio_frames_out: usize,
    pub vme_used: bool,
}

pub struct MediaEnginePipeline {
    pub backend: MeBackend,
    buf: alloc::boxed::Box<RenderScratch>,
}

impl MediaEnginePipeline {
    pub fn init(_psp_model: i32, _enable_me: bool) -> Option<Self> {
        let layout = alloc::alloc::Layout::new::<RenderScratch>();
        let raw = unsafe { alloc::alloc::alloc_zeroed(layout) as *mut RenderScratch };
        if raw.is_null() {
            return None;
        }
        let buf = unsafe { alloc::boxed::Box::from_raw(raw) };
        Some(Self {
            backend: MeBackend::AllegrexUserMode,
            buf,
        })
    }

    /// Mixes only the audio batch (used on skipped video frames to keep audio 100% continuous).
    pub fn mix_audio_only(&mut self, audio: &VmeAudioBatch, use_vme: bool) -> (&[i16], bool) {
        let allow_vme = cfg!(feature = "kernel-hw") && use_vme;
        let (frames, used_vme) = mix_audio_batch(audio, &mut self.buf.audio_stereo_out, allow_vme);
        self.buf.audio_frames_out = frames;
        self.buf.vme_used = used_vme;
        (&self.buf.audio_stereo_out[..frames * 2], used_vme)
    }

    /// Renders `snap` directly (no second 96 KB VRAM copy), swizzles only the active 160 rows
    /// directly into `swizzled_tex` (80 KB for 240x160, 160 KB for 282x160), and mixes audio.
    pub fn render_and_mix(
        &mut self,
        snap: &PpuFrameSnapshot,
        audio: &VmeAudioBatch,
        use_vme: bool,
    ) {
        let wide = snap.wide_mode != 0;
        let src_w = if wide { WIDE_WIDTH } else { GBA_WIDTH };
        let tex_stride = if wide { WIDE_TEX_WIDTH } else { PSP_TEX_WIDTH };
        let active_len = tex_stride * GBA_HEIGHT;

        render_frame_abgr1555(snap, &mut self.buf.linear_fb[..src_w * GBA_HEIGHT]);
        swizzle_linear_rows_to_psp(
            &self.buf.linear_fb[..src_w * GBA_HEIGHT],
            src_w,
            GBA_HEIGHT,
            &mut self.buf.swizzled_tex[..active_len],
            tex_stride,
        );

        let allow_vme = cfg!(feature = "kernel-hw") && use_vme;
        let (frames, used_vme) = mix_audio_batch(audio, &mut self.buf.audio_stereo_out, allow_vme);
        self.buf.active_tex_stride = tex_stride;
        self.buf.active_tex_u16_len = active_len;
        self.buf.audio_frames_out = frames;
        self.buf.vme_used = used_vme;
    }

    /// Returns `(swizzled_tex_slice, tex_stride, stereo_pcm_slice, vme_used)`.
    pub fn output(&self) -> (&[u16], usize, &[i16], bool) {
        (
            &self.buf.swizzled_tex[..self.buf.active_tex_u16_len],
            self.buf.active_tex_stride,
            &self.buf.audio_stereo_out[..self.buf.audio_frames_out * 2],
            self.buf.vme_used,
        )
    }
}
