//! Double-Buffered 16-bit (`PSM_5551`) GE Display List Renderer with Direct Uncached EDRAM
//! Scanline Textures (GBAdhoc ADR-0034) and 10-Byte 32-Pixel Vertical `GU_SPRITES` Strips.
//!
//! Eliminates intermediate main-RAM framebuffers, CPU texture swizzling, and D-Cache flushes:
//! the Scratchpad PPU streams each finished scanline straight into uncached EDRAM (`0x4400_0000`)
//! via VFPU quad-word bursts, and the GE blits directly from that EDRAM texture into 16-bit
//! `PSM_5551` draw/display buffers (halving EDRAM bandwidth with 100% native GBA color fidelity).

use crate::hw_edram::EdramLayout;
use core::ffi::c_void;
use core::ptr;
use psp::sys::{
    self, ClearBuffer, DisplayPixelFormat, GuContextType, GuPrimitive, GuState, GuSyncBehavior,
    GuSyncMode, MipmapLevel, TextureColorComponent, TextureEffect, TextureFilter,
    TexturePixelFormat, VertexType,
};
use psp::{Align16, BUF_WIDTH, SCREEN_HEIGHT, SCREEN_WIDTH};
use unbound_core::config::DisplayMode;
use unbound_core::gba::ppu::{GBA_HEIGHT, GBA_WIDTH, WIDE_WIDTH};

// Double-buffered 16 KB GE command lists (16-byte aligned; 2D sprite blits use <512 bytes/frame)
static mut LIST_A: Align16<[u32; 4096]> = Align16([0; 4096]);
static mut LIST_B: Align16<[u32; 4096]> = Align16([0; 4096]);

/// Exact PSP GE hardware vertex layout for `TEXTURE_16BIT | VERTEX_16BIT | TRANSFORM_2D`:
/// 2 x i16 UV (4 bytes) + 3 x i16 XYZ (6 bytes) = 10 bytes, 2-byte aligned (NO tail padding!).
#[repr(C, align(2))]
#[derive(Clone, Copy)]
struct SpriteVert2D {
    u: i16,
    v: i16,
    x: i16,
    y: i16,
    z: i16,
}

const _: () = assert!(core::mem::size_of::<SpriteVert2D>() == 10);

const VERT_TYPE_2D: VertexType = VertexType::from_bits_truncate(
    VertexType::TEXTURE_16BIT.bits()
        | VertexType::VERTEX_16BIT.bits()
        | VertexType::TRANSFORM_2D.bits(),
);

pub struct GeRenderer {
    layout: EdramLayout,
    active_list: usize,
    active_tex: usize,
    vram_base: *mut u8,
}

impl GeRenderer {
    pub fn init(layout: EdramLayout) -> Self {
        let vram_base = unsafe { sys::sceGeEdramGetAddr() };
        unsafe {
            sys::sceGuInit();
            sys::sceGuStart(GuContextType::Direct, &raw mut LIST_A.0 as *mut c_void);
            sys::sceGuDrawBuffer(
                DisplayPixelFormat::Psm5551,
                layout.draw_buf0_off as *mut c_void,
                BUF_WIDTH as i32,
            );
            sys::sceGuDispBuffer(
                SCREEN_WIDTH as i32,
                SCREEN_HEIGHT as i32,
                layout.draw_buf1_off as *mut c_void,
                BUF_WIDTH as i32,
            );
            sys::sceGuDepthBuffer(layout.depth_buf_off as *mut c_void, BUF_WIDTH as i32);
            sys::sceGuOffset(2048 - (SCREEN_WIDTH / 2), 2048 - (SCREEN_HEIGHT / 2));
            sys::sceGuViewport(2048, 2048, SCREEN_WIDTH as i32, SCREEN_HEIGHT as i32);
            sys::sceGuScissor(0, 0, SCREEN_WIDTH as i32, SCREEN_HEIGHT as i32);
            sys::sceGuEnable(GuState::ScissorTest);
            sys::sceGuDisable(GuState::DepthTest);
            sys::sceGuDisable(GuState::Blend);
            sys::sceGuEnable(GuState::Texture2D);
            sys::sceGuFinish();
            sys::sceGuSync(GuSyncMode::Finish, GuSyncBehavior::Wait);
            sys::sceDisplayWaitVblankStart();
            sys::sceGuDisplay(true);
        }

        Self {
            layout,
            active_list: 0,
            active_tex: 0,
            vram_base,
        }
    }

    /// Re-establishes 16-bit `PSM_5551` draw/display buffers after closing the `psp::dprintln!`
    /// Settings overlay (which switches the display controller to `PSM_8888`).
    pub fn restore_display(&mut self) {
        let list_ptr = unsafe { &raw mut LIST_A.0 as *mut c_void };
        unsafe {
            sys::sceGuSync(GuSyncMode::Finish, GuSyncBehavior::Wait);
            sys::sceGuStart(GuContextType::Direct, list_ptr);
            sys::sceGuDrawBuffer(
                DisplayPixelFormat::Psm5551,
                self.layout.draw_buf0_off as *mut c_void,
                BUF_WIDTH as i32,
            );
            sys::sceGuDispBuffer(
                SCREEN_WIDTH as i32,
                SCREEN_HEIGHT as i32,
                self.layout.draw_buf1_off as *mut c_void,
                BUF_WIDTH as i32,
            );
            sys::sceGuClearColor(0xFF00_0000);
            sys::sceGuClear(ClearBuffer::COLOR_BUFFER_BIT);
            sys::sceGuFinish();
            sys::sceGuSync(GuSyncMode::Finish, GuSyncBehavior::Wait);
            sys::sceDisplayWaitVblankStart();
            sys::sceGuDisplay(true);
        }
    }

    /// Returns the uncached EDRAM mirror (`0x4400_0000 | tex_off`) for the current back
    /// texture buffer so the Scratchpad PPU can stream scanlines directly into VRAM with
    /// zero D-Cache pollution and zero `sceKernelDcacheWritebackRange` calls.
    #[inline(always)]
    pub fn back_tex_uncached_ptr(&self) -> *mut u8 {
        let tex_off = if self.active_tex == 0 {
            self.layout.tex_buf0_off
        } else {
            self.layout.tex_buf1_off
        };
        (((self.vram_base as usize) + (tex_off as usize)) | 0x4000_0000) as *mut u8
    }

    /// Presents the linear 16-bit `PSM_5551` texture already written directly into back EDRAM
    /// using double-buffered GE command lists and 32-pixel vertical texture-cache-friendly strips.
    pub fn present_edram_texture(
        &mut self,
        tex_stride: usize,
        mode: DisplayMode,
        bilinear: bool,
        wait_vblank: bool,
    ) {
        let tex_off = if self.active_tex == 0 {
            self.layout.tex_buf0_off
        } else {
            self.layout.tex_buf1_off
        };
        let tex_vram_ptr = unsafe { self.vram_base.add(tex_off as usize) };

        let list_ptr = unsafe {
            if self.active_list == 0 {
                &raw mut LIST_A.0 as *mut c_void
            } else {
                &raw mut LIST_B.0 as *mut c_void
            }
        };

        let (src_w, dst_x0, dst_y0, dst_w, dst_h, needs_clear) = match mode {
            DisplayMode::Integer240x160 => (GBA_WIDTH as i16, 120i16, 56i16, 240i16, 160i16, true),
            DisplayMode::Aspect408x272 => (GBA_WIDTH as i16, 36i16, 0i16, 408i16, 272i16, true),
            DisplayMode::WideFit480x272 => (GBA_WIDTH as i16, 0i16, 0i16, 480i16, 272i16, false),
            DisplayMode::SmartWide282x160 => (WIDE_WIDTH as i16, 0i16, 0i16, 480i16, 272i16, false),
        };

        let (min_filter, mag_filter) = if bilinear {
            (TextureFilter::Linear, TextureFilter::Linear)
        } else {
            (TextureFilter::Nearest, TextureFilter::Nearest)
        };

        unsafe {
            sys::sceGuSync(GuSyncMode::Finish, GuSyncBehavior::Wait);

            sys::sceGuStart(GuContextType::Direct, list_ptr);
            if needs_clear {
                sys::sceGuClearColor(0xFF00_0000);
                sys::sceGuClear(ClearBuffer::COLOR_BUFFER_BIT);
            }

            // Bind direct linear PSM_5551 EDRAM texture (swizzle = 0; zero CPU swizzle/flush!)
            sys::sceGuTexMode(TexturePixelFormat::Psm5551, 0, 0, 0);
            sys::sceGuTexImage(
                MipmapLevel::None,
                tex_stride as i32,
                256,
                tex_stride as i32,
                tex_vram_ptr as *const c_void,
            );
            sys::sceGuTexFlush();
            sys::sceGuTexFunc(TextureEffect::Replace, TextureColorComponent::Rgb);
            sys::sceGuTexFilter(min_filter, mag_filter);

            // Split screen into 32-pixel (64-byte) vertical texture-cache-friendly strips
            const STRIP_W: i16 = 32;
            let num_strips = ((src_w + STRIP_W - 1) / STRIP_W) as usize;
            let verts =
                sys::sceGuGetMemory((num_strips * 2 * core::mem::size_of::<SpriteVert2D>()) as i32)
                    as *mut SpriteVert2D;

            let scale_x = (dst_w as f32) / (src_w as f32);
            for s in 0..num_strips {
                let u0 = (s as i16) * STRIP_W;
                let u1 = (u0 + STRIP_W).min(src_w);
                let x0 = dst_x0 + ((u0 as f32) * scale_x) as i16;
                let x1 = dst_x0 + ((u1 as f32) * scale_x) as i16;
                *verts.add(s * 2) = SpriteVert2D {
                    u: u0,
                    v: 0,
                    x: x0,
                    y: dst_y0,
                    z: 0,
                };
                *verts.add(s * 2 + 1) = SpriteVert2D {
                    u: u1,
                    v: GBA_HEIGHT as i16,
                    x: x1,
                    y: dst_y0 + dst_h,
                    z: 0,
                };
            }

            sys::sceGuDrawArray(
                GuPrimitive::Sprites,
                VERT_TYPE_2D,
                (num_strips * 2) as i32,
                ptr::null_mut(),
                verts as *const c_void,
            );

            sys::sceGuFinish();
            if wait_vblank {
                sys::sceDisplayWaitVblankStart();
            }
            sys::sceGuSwapBuffers();
        }

        self.active_list ^= 1;
        self.active_tex ^= 1;
    }
}
