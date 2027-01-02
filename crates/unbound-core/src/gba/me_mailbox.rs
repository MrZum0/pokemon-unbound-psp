//! Shared cache-line-isolated C-ABI mailbox protocol between Allegrex (`EBOOT.PBP`, User Mode)
//! and the companion Sony PSP Media Engine Kernel PRX (`unbound_me.prx`).
//!
//! All reads/writes to `MeMailbox` on PSP hardware MUST go through its uncached mirror
//! (`addr | 0x4000_0000`) using volatile accesses and `sync` barriers.

pub const ME_MBOX_MAGIC: u32 = 0x5542_4D45; // "UBME"
pub const ME_MBOX_VERSION: u32 = 1;

pub const ME_CMD_NOP: u32 = 0;
pub const ME_CMD_RENDER_AND_AUDIO: u32 = 1;
pub const ME_CMD_AUDIO_ONLY: u32 = 2;
pub const ME_CMD_STOP: u32 = 3;

/// 128-byte (2 PSP cache lines) C-ABI shared mailbox between Allegrex and the 333 MHz Media Engine.
/// Kept `align(16)` (never `align(64)` on statics to satisfy PSP PRX single-LOAD alignment);
/// heap allocations in `psp-runtime` pad to a 64-byte cache-line boundary dynamically.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct MeMailbox {
    pub magic: u32,              // Written by ME once booted (= ME_MBOX_MAGIC)
    pub version: u32,            // Written by ME (= ME_MBOX_VERSION)
    pub heartbeat: u32,          // Periodically incremented by ME (liveness watchdog)
    pub edram_4mb_unlocked: u32, // Written by kernel PRX if sceGeEdramSetSize(4MB) succeeded
    pub cmd_seq: u32,            // Incremented by Allegrex to submit a job
    pub done_seq: u32,           // Set equal to cmd_seq by ME upon job completion
    pub cmd: u32,                // ME_CMD_*
    pub wide_mode: u32,          // 0 = 240x160, 1 = 282x160 SmartWide
    pub tex_stride: u32,         // 256 or 512 pixels
    pub use_vme_audio: u32,      // 1 = probe/stage VME CGRA on ME
    pub snap_ptr: u32,           // Cached address of PpuFrameSnapshot (written back by Allegrex)
    pub edram_dst_ptr: u32,      // Uncached EDRAM dest pointer (0x4400_0000 | tex_off)
    pub audio_batch_ptr: u32,    // Cached address of VmeAudioBatch (written back by Allegrex)
    pub audio_out_ptr: u32,      // Uncached address of [i16; AUDIO_BATCH_SAMPLES * 2]
    pub audio_frames_out: u32,   // Written by ME: number of stereo frames mixed
    pub vme_used: u32,           // Written by ME: 1 if VME hardware responded
    pub me_render_us: u32,       // Written by ME: approximate job time in microseconds
    pub _pad: [u32; 15],         // Pad to exact 128 bytes (2 x 64-byte PSP cache lines)
}

const _: () = assert!(core::mem::size_of::<MeMailbox>() == 128);
const _: () = assert!(core::mem::align_of::<MeMailbox>() == 16);

impl Default for MeMailbox {
    fn default() -> Self {
        Self {
            magic: 0,
            version: 0,
            heartbeat: 0,
            edram_4mb_unlocked: 0,
            cmd_seq: 0,
            done_seq: 0,
            cmd: ME_CMD_NOP,
            wide_mode: 0,
            tex_stride: 256,
            use_vme_audio: 1,
            snap_ptr: 0,
            edram_dst_ptr: 0,
            audio_batch_ptr: 0,
            audio_out_ptr: 0,
            audio_frames_out: 0,
            vme_used: 0,
            me_render_us: 0,
            _pad: [0; 15],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn me_mailbox_is_exact_two_cache_lines_and_prx_align16_safe() {
        assert_eq!(core::mem::size_of::<MeMailbox>(), 128);
        assert_eq!(core::mem::align_of::<MeMailbox>(), 16);
        assert_eq!(core::mem::offset_of!(MeMailbox, magic), 0);
        assert_eq!(core::mem::offset_of!(MeMailbox, cmd_seq), 16);
        assert_eq!(core::mem::offset_of!(MeMailbox, done_seq), 20);
        assert_eq!(core::mem::offset_of!(MeMailbox, snap_ptr), 40);
        assert_eq!(core::mem::offset_of!(MeMailbox, edram_dst_ptr), 44);
        assert_eq!(core::mem::offset_of!(MeMailbox, audio_out_ptr), 52);
    }
}
