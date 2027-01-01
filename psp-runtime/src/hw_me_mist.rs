//! Zero-Copy Scratchpad-to-Uncached-EDRAM GBA PPU + Batched Audio Pipeline.
//!
//! Architecture guided by ShoshinFauteux/GBAdhoc (ADR-0034) and TheMrIron2's PSP Survival Guide:
//! - Renders directly from GBA bus VRAM/PRAM/OAM using `PpuScratch` in 1-cycle 16 KB Scratchpad SRAM
//! - Streams each finished scanline via VFPU quad-word (`lv.q`/`sv.q`) bursts directly into
//!   uncached EDRAM (`0x4400_0000 | tex_off`), eliminating the 96 KB VRAM snapshot copy,
//!   intermediate 90 KB linear framebuffer, 160 KB swizzle pass, and D-Cache writebacks
//! - Mixes the full ~738-sample GBA frame batch into a compact 4 KB stereo output buffer.

use crate::hw_vfpu::memcpy_vfpu;
use crate::hw_vme::mix_audio_batch;
use unbound_core::gba::apu::{AUDIO_BATCH_SAMPLES, VmeAudioBatch};
use unbound_core::gba::ppu::{
    GBA_HEIGHT, OAM_SIZE, PRAM_SIZE, PpuScratch, ScanlineRegs, render_direct_with_scratch,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum MeBackend {
    AllegrexUserMode,
    #[allow(dead_code)]
    MistInjectedSyscall,
}

/// Compact 4 KB stereo audio mixing scratch allocated once on the heap (zero per-frame allocs).
#[repr(C, align(16))]
pub struct AudioMixScratch {
    pub audio_stereo_out: [i16; AUDIO_BATCH_SAMPLES * 2],
    pub audio_frames_out: usize,
    pub vme_used: bool,
}

pub struct MediaEnginePipeline {
    pub backend: MeBackend,
    buf: alloc::boxed::Box<AudioMixScratch>,
}

impl MediaEnginePipeline {
    pub fn init(_psp_model: i32, _enable_me: bool) -> Option<Self> {
        let layout = alloc::alloc::Layout::new::<AudioMixScratch>();
        let raw = unsafe { alloc::alloc::alloc_zeroed(layout) as *mut AudioMixScratch };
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

    /// Renders every scanline inside 1-cycle 16 KB Scratchpad SRAM and streams it directly
    /// into uncached EDRAM (`edram_uncached_dst`) via VFPU `lv.q`/`sv.q` bursts, then mixes audio.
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
            |y, row_pixels| {
                // SAFETY: `edram_uncached_dst` points to a 256 KB EDRAM texture buffer whose
                // stride is 512 bytes (standard) or 1024 bytes (SmartWide), both 64-byte aligned,
                // and `row_pixels` begins at offset 0 of 16-byte-aligned `PpuScratch`.
                unsafe {
                    let dst = edram_uncached_dst.add(y * row_stride_bytes);
                    memcpy_vfpu(dst, row_pixels.as_ptr() as *const u8, row_pixels.len() * 2);
                }
            },
        );

        let allow_vme = cfg!(feature = "kernel-hw") && use_vme;
        let (frames, used_vme) = mix_audio_batch(audio, &mut self.buf.audio_stereo_out, allow_vme);
        self.buf.audio_frames_out = frames;
        self.buf.vme_used = used_vme;
        (&self.buf.audio_stereo_out[..frames * 2], used_vme)
    }
}
