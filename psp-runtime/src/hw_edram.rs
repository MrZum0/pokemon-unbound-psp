//! Adaptive 4 MB / 2 MB EDRAM layout detector for PSP-1000/2000/3000/Go/Street & PPSSPP.
//!
//! Hardware 4 MB unlock technique credited to mcidclan (MIT License):
//! https://github.com/mcidclan/psp-undocumented-sorcery/tree/main/edram-0x400000
//! NID 0xD8633888 (`sceGeEdramSetSize`) in `sceGe_driver`.

use psp::sys;

pub const EDRAM_2MB: u32 = 0x0020_0000;
pub const EDRAM_4MB: u32 = 0x0040_0000;

#[cfg(feature = "kernel-hw")]
const NID_SCE_GE_EDRAM_SET_SIZE: u32 = 0xD863_3888;

#[derive(Clone, Copy)]
pub struct EdramLayout {
    #[allow(dead_code)]
    pub psp_model: i32,
    pub total_bytes: u32,
    pub unlocked_4mb: bool,
    pub draw_buf0_off: u32,
    pub draw_buf1_off: u32,
    pub depth_buf_off: u32,
    pub tex_buf0_off: u32,
    pub tex_buf1_off: u32,
}

/// Probes available EDRAM size safely in user mode (and optionally invokes `sceGeEdramSetSize`
/// in `kernel-hw` builds). Automatically uses the upper/lower 4 MB split when 4 MB EDRAM is
/// available (PSP-2000+ with CFW/unlock) and the compact non-overlapping 2 MB layout otherwise.
pub fn init_edram(request_4mb: bool) -> EdramLayout {
    // Infer 64MB Slim+ (model >= 1) safely from user memory size without calling weak KUBridge stubs
    let total_user_free = unsafe { sys::sceKernelTotalFreeMemSize() } as usize;
    let model = if total_user_free > 26 * 1024 * 1024 {
        1
    } else {
        0
    };

    #[cfg(feature = "kernel-hw")]
    if request_4mb && model >= 1 {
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
        }
    }
    let _ = request_4mb;

    let total_bytes = unsafe { sys::sceGeEdramGetSize() }.max(EDRAM_2MB);
    let unlocked_4mb = request_4mb && total_bytes >= EDRAM_4MB;

    // Native 16-bit PSM_5551 framebuffer size (512 * 272 * 2 bytes = 0x44000 = 272 KB each)
    // Halves GE framebuffer bandwidth while matching GBA's native 15-bit ABGR1555 color depth.
    if unlocked_4mb {
        EdramLayout {
            psp_model: model,
            total_bytes,
            unlocked_4mb: true,
            draw_buf0_off: 0x0020_0000, // Upper 2 MB avoids EDRAM bank contention with textures
            draw_buf1_off: 0x0024_4000,
            depth_buf_off: 0x0028_8000,
            tex_buf0_off: 0x0000_0000, // 512x256x2 = 256 KB direct uncached EDRAM texture 0
            tex_buf1_off: 0x0004_0000, // 512x256x2 = 256 KB direct uncached EDRAM texture 1
        }
    } else {
        // Non-overlapping 2 MB layout (PSP-1000 / standard user-mode / PPSSPP):
        // 0x000000..0x044000 draw0 (272 KB), 0x044000..0x088000 draw1 (272 KB),
        // 0x088000..0x0CC000 depth (272 KB), 0x0D0000..0x110000 tex0 (256 KB),
        // 0x110000..0x150000 tex1 (256 KB). Total = 1.31 MB (< 2 MB).
        EdramLayout {
            psp_model: model,
            total_bytes,
            unlocked_4mb: false,
            draw_buf0_off: 0x0000_0000,
            draw_buf1_off: 0x0004_4000,
            depth_buf_off: 0x0008_8000,
            tex_buf0_off: 0x000D_0000,
            tex_buf1_off: 0x0011_0000,
        }
    }
}
