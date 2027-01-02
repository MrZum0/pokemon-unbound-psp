//! High-speed tile-batched GBA PPU renderer + single-pass PSP 16-bit texture swizzler.
//! Zero heap allocations and zero integer divisions inside the scanline loops so rendering
//! runs comfortably at 60 FPS on Sony PSP Allegrex (and on the Media Engine when enabled).

use crate::gba::fast_mem::{fill_u8_fast, fill_u16_fast};
use alloc::boxed::Box;

pub const GBA_WIDTH: usize = 240;
pub const GBA_HEIGHT: usize = 160;
pub const WIDE_WIDTH: usize = 282;
pub const WIDE_MARGIN: usize = 21;
pub const PSP_TEX_WIDTH: usize = 256;
pub const PSP_TEX_HEIGHT: usize = 256;
pub const WIDE_TEX_WIDTH: usize = 512;
pub const VRAM_SIZE: usize = 96 * 1024;
pub const PRAM_SIZE: usize = 1024;
pub const OAM_SIZE: usize = 1024;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ScanlineRegs {
    pub dispcnt: u16,
    pub bgcnt: [u16; 4],
    pub bghofs: [u16; 4],
    pub bgvofs: [u16; 4],
    pub bg2pa: i16,
    pub bg2pb: i16,
    pub bg2pc: i16,
    pub bg2pd: i16,
    pub bg2x: i32,
    pub bg2y: i32,
    pub bg3pa: i16,
    pub bg3pb: i16,
    pub bg3pc: i16,
    pub bg3pd: i16,
    pub bg3x: i32,
    pub bg3y: i32,
    pub win0h: u16,
    pub win1h: u16,
    pub win0v: u16,
    pub win1v: u16,
    pub winin: u16,
    pub winout: u16,
    pub mosaic: u16,
    pub bldcnt: u16,
    pub bldalpha: u16,
    pub bldy: u16,
}

impl Default for ScanlineRegs {
    fn default() -> Self {
        Self {
            dispcnt: 0x0080,
            bgcnt: [0; 4],
            bghofs: [0; 4],
            bgvofs: [0; 4],
            bg2pa: 0x0100,
            bg2pb: 0,
            bg2pc: 0,
            bg2pd: 0x0100,
            bg2x: 0,
            bg2y: 0,
            bg3pa: 0x0100,
            bg3pb: 0,
            bg3pc: 0,
            bg3pd: 0x0100,
            bg3x: 0,
            bg3y: 0,
            win0h: 0,
            win1h: 0,
            win0v: 0,
            win1v: 0,
            winin: 0,
            winout: 0,
            mosaic: 0,
            bldcnt: 0,
            bldalpha: 0,
            bldy: 0,
        }
    }
}

#[repr(C, align(64))]
pub struct PpuFrameSnapshot {
    pub vram: [u8; VRAM_SIZE],
    pub pram: [u8; PRAM_SIZE],
    pub oam: [u8; OAM_SIZE],
    pub lines: [ScanlineRegs; GBA_HEIGHT],
    pub dirty_vram_mask: u32,
    pub wide_mode: u32,
}

impl PpuFrameSnapshot {
    /// Allocates directly on the heap without staging ~110 KB on the PSP thread stack.
    pub fn boxed_new() -> Box<Self> {
        let layout = alloc::alloc::Layout::new::<Self>();
        let raw = unsafe { alloc::alloc::alloc_zeroed(layout) as *mut Self };
        if raw.is_null() {
            alloc::alloc::handle_alloc_error(layout);
        }
        unsafe {
            (*raw).lines.fill(ScanlineRegs::default());
            (*raw).dirty_vram_mask = 0x00FF_FFFF;
            (*raw).wide_mode = 0;
            Box::from_raw(raw)
        }
    }
}

#[inline(always)]
fn read_u16_fast(buf: &[u8], off: usize) -> u16 {
    if off + 1 < buf.len() {
        u16::from_le_bytes([buf[off], buf[off + 1]])
    } else {
        0
    }
}

#[inline(always)]
fn blend_alpha(top: u16, bot: u16, eva: u32, evb: u32) -> u16 {
    let r = ((((top & 0x1F) as u32) * eva + ((bot & 0x1F) as u32) * evb) >> 4).min(31);
    let g =
        (((((top >> 5) & 0x1F) as u32) * eva + (((bot >> 5) & 0x1F) as u32) * evb) >> 4).min(31);
    let b =
        (((((top >> 10) & 0x1F) as u32) * eva + (((bot >> 10) & 0x1F) as u32) * evb) >> 4).min(31);
    0x8000 | (r as u16) | ((g as u16) << 5) | ((b as u16) << 10)
}

#[inline(always)]
fn blend_brighten(c: u16, evy: u32) -> u16 {
    let r = (c & 0x1F) as u32;
    let g = ((c >> 5) & 0x1F) as u32;
    let b = ((c >> 10) & 0x1F) as u32;
    let nr = r + (((31 - r) * evy) >> 4);
    let ng = g + (((31 - g) * evy) >> 4);
    let nb = b + (((31 - b) * evy) >> 4);
    0x8000 | (nr as u16) | ((ng as u16) << 5) | ((nb as u16) << 10)
}

#[inline(always)]
fn blend_darken(c: u16, evy: u32) -> u16 {
    let r = (c & 0x1F) as u32;
    let g = ((c >> 5) & 0x1F) as u32;
    let b = ((c >> 10) & 0x1F) as u32;
    let nr = r - ((r * evy) >> 4);
    let ng = g - ((g * evy) >> 4);
    let nb = b - ((b * evy) >> 4);
    0x8000 | (nr as u16) | ((ng as u16) << 5) | ((nb as u16) << 10)
}

const LAYER_BG0: u8 = 0;
const LAYER_OBJ: u8 = 4;
const LAYER_BD: u8 = 5;

#[inline(always)]
fn in_window_y(y: i32, winv: u16) -> bool {
    let y1 = ((winv >> 8) & 0xFF) as i32;
    let y2 = (winv & 0xFF) as i32;
    if y1 <= y2 {
        y >= y1 && y < y2
    } else {
        y >= y1 || y < y2
    }
}

#[inline(always)]
fn fill_window_x(dst: &mut [u8; GBA_WIDTH], winh: u16, mask: u8) {
    let x1 = (((winh >> 8) & 0xFF) as usize).min(GBA_WIDTH);
    let x2 = ((winh & 0xFF) as usize).min(GBA_WIDTH);
    if x1 <= x2 {
        fill_u8_fast(&mut dst[x1..x2], mask);
    } else {
        fill_u8_fast(&mut dst[x1..GBA_WIDTH], mask);
        fill_u8_fast(&mut dst[0..x2], mask);
    }
}

/// Draws a single text BG scanline in 8-pixel tile batches using pure bitmask wrapping
/// (zero hardware divisions!) and unrolled 32-bit word tile blitting for full 8-pixel tiles.
#[inline]
#[allow(clippy::too_many_arguments)]
fn draw_text_bg_line(
    vram: &[u8],
    pal: &[u16; 512],
    regs: &ScanlineRegs,
    bg: usize,
    y: i32,
    x_offset: i32,
    out: &mut [u16],
) {
    let cnt = regs.bgcnt[bg];
    let char_base = (((cnt >> 2) & 3) as usize) * 0x4000;
    let screen_base = (((cnt >> 8) & 0x1F) as usize) * 0x0800;
    let is_8bpp = (cnt & 0x0080) != 0;
    let size_mode = (cnt >> 14) & 3;
    let map_w_mask: usize = if (size_mode & 1) != 0 { 511 } else { 255 };
    let map_h_mask: usize = if (size_mode & 2) != 0 { 511 } else { 255 };
    let wide_map = map_w_mask == 511;

    let sy = (y.wrapping_add(regs.bgvofs[bg] as i32) as usize) & map_h_mask;
    let ty = (sy & 255) >> 3;
    let py_raw = sy & 7;
    let y_block_off = if sy >= 256 {
        if wide_map { 0x1000 } else { 0x0800 }
    } else {
        0
    };
    let row_map_base = screen_base + y_block_off + ty * 64;

    let out_w = out.len();
    let mut ox = 0usize;
    let mut sx_raw = (regs.bghofs[bg] as i32).wrapping_sub(x_offset);

    while ox < out_w {
        let sx = (sx_raw as usize) & map_w_mask;
        let in_tile_x = sx & 7;
        let run = (8 - in_tile_x).min(out_w - ox);

        let x_block_off = if sx >= 256 { 0x0800 } else { 0 };
        let tx = (sx & 255) >> 3;
        let entry_addr = (row_map_base + x_block_off + tx * 2) & 0xFFFF;
        let entry = u16::from_le_bytes([vram[entry_addr], vram[entry_addr + 1]]);
        let tile_id = (entry & 0x03FF) as usize;
        let hflip = (entry & 0x0400) != 0;
        let vflip = (entry & 0x0800) != 0;
        let py = if vflip { 7 - py_raw } else { py_raw };

        if is_8bpp {
            let row_addr = char_base + tile_id * 64 + py * 8;
            if row_addr + 8 <= 0x10000 {
                let tile_row = &vram[row_addr..row_addr + 8];
                if !hflip {
                    for k in 0..run {
                        let idx = tile_row[in_tile_x + k] as usize;
                        if idx != 0 {
                            out[ox + k] = pal[idx];
                        }
                    }
                } else {
                    for k in 0..run {
                        let idx = tile_row[7 - (in_tile_x + k)] as usize;
                        if idx != 0 {
                            out[ox + k] = pal[idx];
                        }
                    }
                }
            }
        } else {
            let pal_base = (((entry >> 12) & 0x0F) as usize) * 16;
            let row_addr = char_base + tile_id * 32 + py * 4;
            if row_addr + 4 <= 0x10000 {
                let word = u32::from_le_bytes([
                    vram[row_addr],
                    vram[row_addr + 1],
                    vram[row_addr + 2],
                    vram[row_addr + 3],
                ]);
                if word != 0 {
                    let sub_pal = &pal[pal_base..pal_base + 16];
                    if in_tile_x == 0 && run == 8 {
                        // Unrolled 8-pixel tile blit (common case for 29/30 tiles per scanline!)
                        let dst = &mut out[ox..ox + 8];
                        if !hflip {
                            let p0 = (word & 0xF) as usize;
                            let p1 = ((word >> 4) & 0xF) as usize;
                            let p2 = ((word >> 8) & 0xF) as usize;
                            let p3 = ((word >> 12) & 0xF) as usize;
                            let p4 = ((word >> 16) & 0xF) as usize;
                            let p5 = ((word >> 20) & 0xF) as usize;
                            let p6 = ((word >> 24) & 0xF) as usize;
                            let p7 = (word >> 28) as usize;
                            if p0 != 0 {
                                dst[0] = sub_pal[p0];
                            }
                            if p1 != 0 {
                                dst[1] = sub_pal[p1];
                            }
                            if p2 != 0 {
                                dst[2] = sub_pal[p2];
                            }
                            if p3 != 0 {
                                dst[3] = sub_pal[p3];
                            }
                            if p4 != 0 {
                                dst[4] = sub_pal[p4];
                            }
                            if p5 != 0 {
                                dst[5] = sub_pal[p5];
                            }
                            if p6 != 0 {
                                dst[6] = sub_pal[p6];
                            }
                            if p7 != 0 {
                                dst[7] = sub_pal[p7];
                            }
                        } else {
                            let p0 = (word & 0xF) as usize;
                            let p1 = ((word >> 4) & 0xF) as usize;
                            let p2 = ((word >> 8) & 0xF) as usize;
                            let p3 = ((word >> 12) & 0xF) as usize;
                            let p4 = ((word >> 16) & 0xF) as usize;
                            let p5 = ((word >> 20) & 0xF) as usize;
                            let p6 = ((word >> 24) & 0xF) as usize;
                            let p7 = (word >> 28) as usize;
                            if p7 != 0 {
                                dst[0] = sub_pal[p7];
                            }
                            if p6 != 0 {
                                dst[1] = sub_pal[p6];
                            }
                            if p5 != 0 {
                                dst[2] = sub_pal[p5];
                            }
                            if p4 != 0 {
                                dst[3] = sub_pal[p4];
                            }
                            if p3 != 0 {
                                dst[4] = sub_pal[p3];
                            }
                            if p2 != 0 {
                                dst[5] = sub_pal[p2];
                            }
                            if p1 != 0 {
                                dst[6] = sub_pal[p1];
                            }
                            if p0 != 0 {
                                dst[7] = sub_pal[p0];
                            }
                        }
                    } else if !hflip {
                        for k in 0..run {
                            let idx = ((word >> ((in_tile_x + k) * 4)) & 0xF) as usize;
                            if idx != 0 {
                                out[ox + k] = sub_pal[idx];
                            }
                        }
                    } else {
                        for k in 0..run {
                            let idx = ((word >> ((7 - (in_tile_x + k)) * 4)) & 0xF) as usize;
                            if idx != 0 {
                                out[ox + k] = sub_pal[idx];
                            }
                        }
                    }
                }
            }
        }

        ox += run;
        sx_raw = sx_raw.wrapping_add(run as i32);
    }
}

#[inline]
fn draw_affine_bg_line(
    vram: &[u8],
    pal: &[u16; 512],
    regs: &ScanlineRegs,
    bg: usize,
    x_offset: i32,
    out: &mut [u16],
) {
    let cnt = regs.bgcnt[bg];
    let char_base = (((cnt >> 2) & 3) as usize) * 0x4000;
    let screen_base = (((cnt >> 8) & 0x1F) as usize) * 0x0800;
    let wrap = (cnt & 0x2000) != 0;
    let size = 128i32 << ((cnt >> 14) & 3);
    let size_mask = (size - 1) as usize;
    let tiles_per_row = (size >> 3) as usize;

    let (pa, pc, rx0, ry0) = if bg == 2 {
        (regs.bg2pa as i32, regs.bg2pc as i32, regs.bg2x, regs.bg2y)
    } else {
        (regs.bg3pa as i32, regs.bg3pc as i32, regs.bg3x, regs.bg3y)
    };

    let mut cur_x = rx0.wrapping_sub(x_offset.wrapping_mul(pa));
    let mut cur_y = ry0.wrapping_sub(x_offset.wrapping_mul(pc));

    for dst in out.iter_mut() {
        let tx = cur_x >> 8;
        let ty = cur_y >> 8;
        cur_x = cur_x.wrapping_add(pa);
        cur_y = cur_y.wrapping_add(pc);

        let (ux, uy) = if wrap {
            ((tx as usize) & size_mask, (ty as usize) & size_mask)
        } else if tx < 0 || ty < 0 || tx >= size || ty >= size {
            continue;
        } else {
            (tx as usize, ty as usize)
        };

        let map_idx = screen_base + (uy >> 3) * tiles_per_row + (ux >> 3);
        if map_idx < VRAM_SIZE {
            let tile_id = vram[map_idx] as usize;
            let addr = char_base + tile_id * 64 + (uy & 7) * 8 + (ux & 7);
            if addr < VRAM_SIZE {
                let idx = vram[addr] as usize;
                if idx != 0 {
                    *dst = pal[idx];
                }
            }
        }
    }
}

const OBJ_SIZES: [[(i32, i32); 4]; 3] = [
    [(8, 8), (16, 16), (32, 32), (64, 64)],
    [(16, 8), (32, 8), (32, 16), (64, 32)],
    [(8, 16), (8, 32), (16, 32), (32, 64)],
];

/// Compact working workspace (~9.5 KB) sized to live entirely inside Sony PSP's
/// 1-cycle 16 KB Scratchpad SRAM (`0x0001_0000`) to eliminate Allegrex D-cache thrashing
/// during per-scanline tile and sprite compositing.
#[repr(C, align(16))]
pub struct PpuScratch {
    /// Placed at offset 0 so `row_scratch` is guaranteed 16-byte aligned for VFPU `lv.q`
    /// whether `PpuScratch` lives in PSP Scratchpad SRAM (`0x0001_0040`) or heap fallback.
    pub row_scratch: [u16; WIDE_TEX_WIDTH],
    pal: [u16; 512],
    parsed_oam: [ParsedSprite; 128],
    bg_bufs: [[u16; WIDE_WIDTH]; 4],
    obj_color: [u16; GBA_WIDTH],
    obj_prio: [u8; GBA_WIDTH],
    obj_semi: [u8; GBA_WIDTH],
    obj_win: [u8; GBA_WIDTH],
    win_mask_line: [u8; GBA_WIDTH],
}

const _PPU_SCRATCH_FITS_SRAM: () = assert!(core::mem::size_of::<PpuScratch>() + 64 <= 16 * 1024);
const _ROW_SCRATCH_ALIGN16: () = assert!(core::mem::offset_of!(PpuScratch, row_scratch) == 0);

impl PpuScratch {
    pub fn boxed_new() -> Box<Self> {
        let layout = alloc::alloc::Layout::new::<Self>();
        let raw = unsafe { alloc::alloc::alloc_zeroed(layout) as *mut Self };
        if raw.is_null() {
            alloc::alloc::handle_alloc_error(layout);
        }
        unsafe { Box::from_raw(raw) }
    }
}

#[derive(Clone, Copy)]
struct ParsedSprite {
    oy: i16,
    oy_end: i16,
    ox: i16,
    w: i16,
    h: i16,
    bw: i16,
    bh: i16,
    tile_num: u16,
    pal_base: u16,
    pa: i16,
    pb: i16,
    pc: i16,
    pd: i16,
    prio: u8,
    flags: u8, // bit0=8bpp, bit1=affine, bit2=hflip, bit3=vflip, bit4=semi, bit5=is_win
}

const SP_8BPP: u8 = 1 << 0;
const SP_AFFINE: u8 = 1 << 1;
const SP_HFLIP: u8 = 1 << 2;
const SP_VFLIP: u8 = 1 << 3;
const SP_SEMI: u8 = 1 << 4;
const SP_WIN: u8 = 1 << 5;

impl Default for ParsedSprite {
    fn default() -> Self {
        Self {
            oy: 0,
            oy_end: 0,
            ox: 0,
            w: 0,
            h: 0,
            bw: 0,
            bh: 0,
            tile_num: 0,
            pal_base: 256,
            pa: 0x100,
            pb: 0,
            pc: 0,
            pd: 0x100,
            prio: 0,
            flags: 0,
        }
    }
}

fn parse_active_oam(oam: &[u8; OAM_SIZE], out: &mut [ParsedSprite; 128]) -> usize {
    let mut count = 0usize;
    for i in 0..128usize {
        let base = i * 8;
        let attr0 = u16::from_le_bytes([oam[base], oam[base + 1]]);
        let obj_mode = (attr0 >> 8) & 3;
        if obj_mode == 2 {
            continue;
        }
        let gfx_mode = (attr0 >> 10) & 3;
        if gfx_mode == 3 {
            continue;
        }
        let shape = ((attr0 >> 14) & 3) as usize;
        if shape == 3 {
            continue;
        }
        let attr1 = u16::from_le_bytes([oam[base + 2], oam[base + 3]]);
        let size = ((attr1 >> 14) & 3) as usize;
        let (w, h) = OBJ_SIZES[shape][size];
        let double_size = obj_mode == 3;
        let (bw, bh) = if double_size { (w * 2, h * 2) } else { (w, h) };

        let mut oy = (attr0 & 0xFF) as i32;
        if oy >= 160 {
            oy -= 256;
        }
        let oy_end = oy + bh;
        if oy_end <= 0 || oy >= GBA_HEIGHT as i32 {
            continue;
        }

        let mut ox = (attr1 & 0x01FF) as i32;
        if ox >= 240 {
            ox -= 512;
        }
        if ox + bw <= 0 || ox >= GBA_WIDTH as i32 {
            continue;
        }

        let attr2 = u16::from_le_bytes([oam[base + 4], oam[base + 5]]);
        let affine = (attr0 & 0x0100) != 0;
        let (pa, pb, pc, pd) = if affine {
            let p_base = (((attr1 >> 9) & 0x1F) as usize) * 32;
            (
                read_u16_fast(oam, p_base + 6) as i16,
                read_u16_fast(oam, p_base + 14) as i16,
                read_u16_fast(oam, p_base + 22) as i16,
                read_u16_fast(oam, p_base + 30) as i16,
            )
        } else {
            (0x100, 0, 0, 0x100)
        };

        let mut flags = 0u8;
        if (attr0 & 0x2000) != 0 {
            flags |= SP_8BPP;
        }
        if affine {
            flags |= SP_AFFINE;
        } else {
            if (attr1 & 0x1000) != 0 {
                flags |= SP_HFLIP;
            }
            if (attr1 & 0x2000) != 0 {
                flags |= SP_VFLIP;
            }
        }
        if gfx_mode == 1 {
            flags |= SP_SEMI;
        }
        if gfx_mode == 2 {
            flags |= SP_WIN;
        }

        out[count] = ParsedSprite {
            oy: oy as i16,
            oy_end: oy_end as i16,
            ox: ox as i16,
            w: w as i16,
            h: h as i16,
            bw: bw as i16,
            bh: bh as i16,
            tile_num: attr2 & 0x03FF,
            pal_base: 256 + ((attr2 >> 12) & 0x0F) * 16,
            pa,
            pb,
            pc,
            pd,
            prio: ((attr2 >> 10) & 3) as u8,
            flags,
        };
        count += 1;
    }
    count
}

#[allow(clippy::too_many_arguments)]
fn render_sprites_on_line(
    vram: &[u8],
    pal: &[u16; 512],
    sprites: &[ParsedSprite],
    regs: &ScanlineRegs,
    y: i32,
    obj_color: &mut [u16; GBA_WIDTH],
    obj_prio: &mut [u8; GBA_WIDTH],
    obj_semi: &mut [u8; GBA_WIDTH],
    obj_win: &mut [u8; GBA_WIDTH],
) -> bool {
    let mapping_1d = (regs.dispcnt & 0x0040) != 0;
    let mode = regs.dispcnt & 7;
    let mut any_semi = false;

    for sp in sprites {
        let oy = sp.oy as i32;
        if y < oy || y >= sp.oy_end as i32 {
            continue;
        }
        let tile_num = sp.tile_num as usize;
        if mode >= 3 && tile_num < 512 {
            continue;
        }

        let ox = sp.ox as i32;
        let w = sp.w as i32;
        let h = sp.h as i32;
        let bw = sp.bw as i32;
        let bh = sp.bh as i32;
        let is_8bpp = (sp.flags & SP_8BPP) != 0;
        let affine = (sp.flags & SP_AFFINE) != 0;
        let hflip = (sp.flags & SP_HFLIP) != 0;
        let vflip = (sp.flags & SP_VFLIP) != 0;
        let semi = (sp.flags & SP_SEMI) != 0;
        let is_win = (sp.flags & SP_WIN) != 0;
        let pal_base = sp.pal_base as usize;

        let start_x = ox.max(0);
        let end_x = (ox + bw).min(GBA_WIDTH as i32);
        let local_y = y - oy;

        if !affine {
            let v = if vflip { h - 1 - local_y } else { local_y } as usize;
            let tile_y = v >> 3;
            let py = v & 7;
            let row_tile_base = if is_8bpp {
                if mapping_1d {
                    tile_num + tile_y * ((w as usize) >> 2)
                } else {
                    (tile_num & !1) + tile_y * 32
                }
            } else if mapping_1d {
                tile_num + tile_y * ((w as usize) >> 3)
            } else {
                tile_num + tile_y * 32
            };

            if !is_8bpp && !is_win {
                // Fast 4bpp non-affine tile-word blitter (95% of Pokemon Unbound sprites!):
                // skips fully transparent 8-pixel tile rows in a single word==0 check!
                let sub_pal = &pal[pal_base..pal_base + 16];
                let semi_u8 = u8::from(semi);
                let mut sx = start_x;
                while sx < end_x {
                    let local_x = sx - ox;
                    let u = if hflip { w - 1 - local_x } else { local_x } as usize;
                    let tile_x = u >> 3;
                    let px_start = u & 7;
                    let run = if !hflip {
                        (8 - px_start).min((end_x - sx) as usize)
                    } else {
                        (px_start + 1).min((end_x - sx) as usize)
                    };

                    let t = row_tile_base + tile_x;
                    let row_addr = 0x10000 + ((t & 0x3FF) * 32 + py * 4);
                    if row_addr + 4 <= VRAM_SIZE {
                        let word = u32::from_le_bytes([
                            vram[row_addr],
                            vram[row_addr + 1],
                            vram[row_addr + 2],
                            vram[row_addr + 3],
                        ]);
                        if word != 0 {
                            let ux0 = sx as usize;
                            for k in 0..run {
                                let ux = ux0 + k;
                                if sp.prio < obj_prio[ux] {
                                    let px = if !hflip { px_start + k } else { px_start - k };
                                    let idx = ((word >> (px * 4)) & 0xF) as usize;
                                    if idx != 0 {
                                        obj_color[ux] = sub_pal[idx];
                                        obj_prio[ux] = sp.prio;
                                        obj_semi[ux] = semi_u8;
                                        if semi {
                                            any_semi = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    sx += run as i32;
                }
            } else {
                for sx in start_x..end_x {
                    let ux = sx as usize;
                    if !is_win && sp.prio >= obj_prio[ux] {
                        continue;
                    }
                    let local_x = sx - ox;
                    let u = if hflip { w - 1 - local_x } else { local_x } as usize;
                    let tile_x = u >> 3;
                    let px = u & 7;

                    let color = if is_8bpp {
                        let t = row_tile_base + tile_x * 2;
                        let addr = 0x10000 + ((t & 0x3FF) * 32 + py * 8 + px);
                        if addr >= VRAM_SIZE {
                            continue;
                        }
                        let idx = vram[addr] as usize;
                        if idx == 0 {
                            continue;
                        }
                        pal[256 + idx]
                    } else {
                        let t = row_tile_base + tile_x;
                        let addr = 0x10000 + ((t & 0x3FF) * 32 + py * 4 + (px >> 1));
                        if addr >= VRAM_SIZE {
                            continue;
                        }
                        let byte = vram[addr];
                        let idx = if (px & 1) == 0 {
                            byte & 0x0F
                        } else {
                            byte >> 4
                        } as usize;
                        if idx == 0 {
                            continue;
                        }
                        pal[pal_base + idx]
                    };

                    if is_win {
                        obj_win[ux] = 1;
                    } else {
                        obj_color[ux] = color;
                        obj_prio[ux] = sp.prio;
                        obj_semi[ux] = u8::from(semi);
                        if semi {
                            any_semi = true;
                        }
                    }
                }
            }
        } else {
            let ry = local_y - bh / 2;
            let pa = sp.pa as i32;
            let pb = sp.pb as i32;
            let pc = sp.pc as i32;
            let pd = sp.pd as i32;
            for sx in start_x..end_x {
                let ux = sx as usize;
                if !is_win && sp.prio >= obj_prio[ux] {
                    continue;
                }
                let rx = (sx - ox) - bw / 2;
                let u = ((pa * rx + pb * ry) >> 8) + w / 2;
                let v = ((pc * rx + pd * ry) >> 8) + h / 2;
                if u < 0 || v < 0 || u >= w || v >= h {
                    continue;
                }
                let tx = u as usize;
                let ty = v as usize;
                let tile_x = tx >> 3;
                let tile_y = ty >> 3;
                let px = tx & 7;
                let py = ty & 7;

                let color = if is_8bpp {
                    let t = if mapping_1d {
                        tile_num + tile_y * ((w as usize) >> 2) + tile_x * 2
                    } else {
                        (tile_num & !1) + tile_y * 32 + tile_x * 2
                    };
                    let addr = 0x10000 + ((t & 0x3FF) * 32 + py * 8 + px);
                    if addr >= VRAM_SIZE {
                        continue;
                    }
                    let idx = vram[addr] as usize;
                    if idx == 0 {
                        continue;
                    }
                    pal[256 + idx]
                } else {
                    let t = if mapping_1d {
                        tile_num + tile_y * ((w as usize) >> 3) + tile_x
                    } else {
                        tile_num + tile_y * 32 + tile_x
                    };
                    let addr = 0x10000 + ((t & 0x3FF) * 32 + py * 4 + (px >> 1));
                    if addr >= VRAM_SIZE {
                        continue;
                    }
                    let byte = vram[addr];
                    let idx = if (px & 1) == 0 {
                        byte & 0x0F
                    } else {
                        byte >> 4
                    } as usize;
                    if idx == 0 {
                        continue;
                    }
                    pal[pal_base + idx]
                };

                if is_win {
                    obj_win[ux] = 1;
                } else {
                    obj_color[ux] = color;
                    obj_prio[ux] = sp.prio;
                    obj_semi[ux] = u8::from(semi);
                    if semi {
                        any_semi = true;
                    }
                }
            }
        }
    }

    any_semi
}

/// Renders a complete GBA frame directly from bus VRAM/PRAM/OAM + per-scanline registers
/// using `scratch` (pinned in PSP's 1-cycle 16 KB Scratchpad SRAM on hardware) and invokes
/// `emit_row(y, row_pixels)` for each finished scanline (allowing direct VFPU burst writes
/// into uncached PSP EDRAM with zero intermediate framebuffer, zero swizzle pass, and zero
/// D-cache flushes!).
pub fn render_direct_with_scratch<F>(
    vram: &[u8],
    pram: &[u8; PRAM_SIZE],
    oam: &[u8; OAM_SIZE],
    lines: &[ScanlineRegs; GBA_HEIGHT],
    wide_mode: bool,
    scratch: &mut PpuScratch,
    mut emit_row: F,
) where
    F: FnMut(usize, &[u16]),
{
    let out_w = if wide_mode { WIDE_WIDTH } else { GBA_WIDTH };
    let x_offset = if wide_mode { WIDE_MARGIN as i32 } else { 0 };

    // Pre-convert 512 BGR555 palette entries to ABGR1555 once per frame into Scratchpad SRAM
    for (i, slot) in scratch.pal.iter_mut().enumerate() {
        *slot = u16::from_le_bytes([pram[i * 2], pram[i * 2 + 1]]) | 0x8000;
    }
    let backdrop = scratch.pal[0];

    // Pre-filter active OAM sprites once per frame into Scratchpad SRAM
    let sprite_count = parse_active_oam(oam, &mut scratch.parsed_oam);

    for (y, regs) in lines.iter().enumerate() {
        let row_out = &mut scratch.row_scratch[..out_w];

        // Forced blank -> white
        if (regs.dispcnt & 0x0080) != 0 {
            fill_u16_fast(row_out, 0xFFFF);
            emit_row(y, row_out);
            continue;
        }

        let mode = regs.dispcnt & 7;
        let obj_enabled = (regs.dispcnt & 0x1000) != 0 && sprite_count > 0;
        let win0_en = (regs.dispcnt & 0x2000) != 0;
        let win1_en = (regs.dispcnt & 0x4000) != 0;
        let objw_en = (regs.dispcnt & 0x8000) != 0;
        let any_win = win0_en || win1_en || objw_en;
        let bld_mode = (regs.bldcnt >> 6) & 3;
        let evy = ((regs.bldy & 0x1F) as u32).min(16);
        let eff_bld_mode = if (bld_mode == 2 || bld_mode == 3) && evy == 0 {
            0
        } else {
            bld_mode
        };

        // Full-black / full-white uniform screen fade shortcut (skip all BG & sprite rendering!)
        if !any_win && (regs.bldcnt & 0x3F) == 0x3F && evy == 16 && !obj_enabled {
            if eff_bld_mode == 2 {
                fill_u16_fast(row_out, 0xFFFF);
                emit_row(y, row_out);
                continue;
            } else if eff_bld_mode == 3 {
                fill_u16_fast(row_out, 0x8000);
                emit_row(y, row_out);
                continue;
            }
        }

        let mut any_semi = false;
        if obj_enabled {
            fill_u16_fast(&mut scratch.obj_color, 0);
            fill_u8_fast(&mut scratch.obj_prio, 4);
            fill_u8_fast(&mut scratch.obj_semi, 0);
            if objw_en {
                fill_u8_fast(&mut scratch.obj_win, 0);
            }
            any_semi = render_sprites_on_line(
                vram,
                &scratch.pal,
                &scratch.parsed_oam[..sprite_count],
                regs,
                y as i32,
                &mut scratch.obj_color,
                &mut scratch.obj_prio,
                &mut scratch.obj_semi,
                &mut scratch.obj_win,
            );
        }

        // ULTRA-FAST PATH: Mode 0 without windows or semi-transparent sprites, and either
        // no color effect OR uniform all-layer brightness fade (used on title/intro/map fades!)
        let uniform_fade = (eff_bld_mode == 2 || eff_bld_mode == 3) && (regs.bldcnt & 0x3F) == 0x3F;
        if mode == 0 && !any_win && !any_semi && (eff_bld_mode == 0 || uniform_fade) {
            if uniform_fade && evy == 16 {
                fill_u16_fast(row_out, if eff_bld_mode == 2 { 0xFFFF } else { 0x8000 });
                emit_row(y, row_out);
                continue;
            }
            fill_u16_fast(row_out, backdrop);
            for prio in (0u8..4).rev() {
                for bg in (0..4usize).rev() {
                    if (regs.dispcnt & (1 << (8 + bg))) != 0 && ((regs.bgcnt[bg] & 3) as u8) == prio
                    {
                        draw_text_bg_line(
                            vram,
                            &scratch.pal,
                            regs,
                            bg,
                            y as i32,
                            x_offset,
                            row_out,
                        );
                    }
                }
                if obj_enabled {
                    let dst_base = x_offset as usize;
                    for gx in 0..GBA_WIDTH {
                        if scratch.obj_prio[gx] == prio && scratch.obj_color[gx] != 0 {
                            row_out[dst_base + gx] = scratch.obj_color[gx];
                        }
                    }
                }
            }
            if eff_bld_mode == 2 {
                for px in row_out.iter_mut() {
                    *px = blend_brighten(*px, evy);
                }
            } else if eff_bld_mode == 3 {
                for px in row_out.iter_mut() {
                    *px = blend_darken(*px, evy);
                }
            }
            emit_row(y, row_out);
            continue;
        }

        // FULL COMPOSITING PATH (windows, selective fades, alpha blending, semi-transparent sprites,
        // or Modes 1-5) — pre-computes window mask & priority order ONCE per scanline!
        if any_win {
            let winout_lo = (regs.winout & 0x3F) as u8;
            fill_u8_fast(&mut scratch.win_mask_line, winout_lo);
            if objw_en {
                let obj_m = ((regs.winout >> 8) & 0x3F) as u8;
                for gx in 0..GBA_WIDTH {
                    if scratch.obj_win[gx] != 0 {
                        scratch.win_mask_line[gx] = obj_m;
                    }
                }
            }
            if win1_en && in_window_y(y as i32, regs.win1v) {
                fill_window_x(
                    &mut scratch.win_mask_line,
                    regs.win1h,
                    ((regs.winin >> 8) & 0x3F) as u8,
                );
            }
            if win0_en && in_window_y(y as i32, regs.win0v) {
                fill_window_x(
                    &mut scratch.win_mask_line,
                    regs.win0h,
                    (regs.winin & 0x3F) as u8,
                );
            }
        }

        let mut sorted_bgs = [(0u8, 0u8); 4]; // (prio, bg_idx)
        let mut sorted_count = 0usize;

        match mode {
            0..=2 => {
                for bg in 0..4usize {
                    if (regs.dispcnt & (1 << (8 + bg))) == 0 {
                        continue;
                    }
                    if (mode == 1 && bg == 3) || (mode == 2 && bg < 2) {
                        continue;
                    }
                    let prio = (regs.bgcnt[bg] & 3) as u8;
                    sorted_bgs[sorted_count] = (prio, bg as u8);
                    sorted_count += 1;

                    fill_u16_fast(&mut scratch.bg_bufs[bg][..out_w], 0);
                    let is_affine = (mode == 1 && bg == 2) || (mode == 2 && bg >= 2);
                    if is_affine {
                        draw_affine_bg_line(
                            vram,
                            &scratch.pal,
                            regs,
                            bg,
                            x_offset,
                            &mut scratch.bg_bufs[bg][..out_w],
                        );
                    } else {
                        draw_text_bg_line(
                            vram,
                            &scratch.pal,
                            regs,
                            bg,
                            y as i32,
                            x_offset,
                            &mut scratch.bg_bufs[bg][..out_w],
                        );
                    }
                }
            }
            3 => {
                if (regs.dispcnt & 0x0400) != 0 {
                    sorted_bgs[0] = ((regs.bgcnt[2] & 3) as u8, 2);
                    sorted_count = 1;
                    fill_u16_fast(&mut scratch.bg_bufs[2][..out_w], 0);
                    let row_off = y * GBA_WIDTH * 2;
                    let dst_base = x_offset as usize;
                    for gx in 0..GBA_WIDTH {
                        let off = row_off + gx * 2;
                        scratch.bg_bufs[2][dst_base + gx] =
                            u16::from_le_bytes([vram[off], vram[off + 1]]) | 0x8000;
                    }
                }
            }
            4 => {
                if (regs.dispcnt & 0x0400) != 0 {
                    sorted_bgs[0] = ((regs.bgcnt[2] & 3) as u8, 2);
                    sorted_count = 1;
                    fill_u16_fast(&mut scratch.bg_bufs[2][..out_w], 0);
                    let page = if (regs.dispcnt & 0x0010) != 0 {
                        0xA000
                    } else {
                        0
                    };
                    let row_off = page + y * GBA_WIDTH;
                    let dst_base = x_offset as usize;
                    for gx in 0..GBA_WIDTH {
                        let idx = vram[row_off + gx] as usize;
                        if idx != 0 {
                            scratch.bg_bufs[2][dst_base + gx] = scratch.pal[idx];
                        }
                    }
                }
            }
            5 if y < 128 && (regs.dispcnt & 0x0400) != 0 => {
                sorted_bgs[0] = ((regs.bgcnt[2] & 3) as u8, 2);
                sorted_count = 1;
                scratch.bg_bufs[2][..out_w].fill(0);
                let page = if (regs.dispcnt & 0x0010) != 0 {
                    0xA000
                } else {
                    0
                };
                let row_off = page + y * 160 * 2;
                let dst_base = x_offset as usize;
                for gx in 0..160 {
                    let off = row_off + gx * 2;
                    scratch.bg_bufs[2][dst_base + gx] =
                        u16::from_le_bytes([vram[off], vram[off + 1]]) | 0x8000;
                }
            }
            _ => {}
        }

        // Stable insertion sort by `(prio, bg_idx)` (at most 4 elements!)
        for a in 1..sorted_count {
            let key = sorted_bgs[a];
            let mut b = a;
            while b > 0 && sorted_bgs[b - 1] > key {
                sorted_bgs[b] = sorted_bgs[b - 1];
                b -= 1;
            }
            sorted_bgs[b] = key;
        }

        // Fast Sub-Path A: Windows or Modes 1-5 with NO blending and NO semi-transparent sprites!
        // Only needs the single highest-priority non-zero pixel (zero `bot` tracking!).
        if eff_bld_mode == 0 && !any_semi {
            for (ox, out_px) in row_out.iter_mut().enumerate().take(out_w) {
                let x = (ox as i32) - x_offset;
                let in_gba = x >= 0 && x < GBA_WIDTH as i32;
                let win_mask = if any_win && in_gba {
                    scratch.win_mask_line[x as usize]
                } else {
                    0x3F
                };
                let (obj_c, obj_p) = if obj_enabled && in_gba && (win_mask & 0x10) != 0 {
                    let gx = x as usize;
                    let c = scratch.obj_color[gx];
                    (c, if c != 0 { scratch.obj_prio[gx] } else { 255 })
                } else {
                    (0u16, 255u8)
                };

                let mut pixel = backdrop;
                let mut found = false;
                for &(bg_prio, bg) in sorted_bgs.iter().take(sorted_count) {
                    if obj_p <= bg_prio {
                        pixel = obj_c;
                        found = true;
                        break;
                    }
                    if (win_mask & (1 << bg)) != 0 {
                        let c = scratch.bg_bufs[bg as usize][ox];
                        if c != 0 {
                            pixel = c;
                            found = true;
                            break;
                        }
                    }
                }
                if !found && obj_p != 255 {
                    pixel = obj_c;
                }
                *out_px = pixel;
            }
            emit_row(y, row_out);
            continue;
        }

        // Fast Sub-Path B: Alpha blending, selective brightness fade, or semi-transparent sprites.
        // Walks layers strictly front-to-back and exits immediately once `top` (and `bot`, ONLY
        // when this pixel actually needs alpha blending!) are resolved.
        let eva = ((regs.bldalpha & 0x1F) as u32).min(16);
        let evb = (((regs.bldalpha >> 8) & 0x1F) as u32).min(16);
        let bldcnt = regs.bldcnt;

        for (ox, out_px) in row_out.iter_mut().enumerate().take(out_w) {
            let x = (ox as i32) - x_offset;
            let in_gba = x >= 0 && x < GBA_WIDTH as i32;
            let win_mask = if any_win && in_gba {
                scratch.win_mask_line[x as usize]
            } else {
                0x3F
            };
            let allow_fx = (win_mask & 0x20) != 0;

            let (obj_c, obj_p, obj_s) = if obj_enabled && in_gba && (win_mask & 0x10) != 0 {
                let gx = x as usize;
                let c = scratch.obj_color[gx];
                if c != 0 {
                    (c, scratch.obj_prio[gx], scratch.obj_semi[gx] != 0)
                } else {
                    (0u16, 255u8, false)
                }
            } else {
                (0u16, 255u8, false)
            };

            let mut top_c = backdrop;
            let mut top_layer = LAYER_BD;
            let mut top_semi = false;
            let mut has_top = false;
            let mut need_bot = false;
            let mut bot_c = backdrop;
            let mut bot_layer = LAYER_BD;
            let mut has_bot = false;
            let mut obj_done = obj_p == 255;

            for &(bg_prio, bg) in sorted_bgs.iter().take(sorted_count) {
                if !obj_done && obj_p <= bg_prio {
                    obj_done = true;
                    if !has_top {
                        top_c = obj_c;
                        top_layer = LAYER_OBJ;
                        top_semi = obj_s;
                        has_top = true;
                        need_bot =
                            top_semi || (allow_fx && eff_bld_mode == 1 && (bldcnt & (1 << 4)) != 0);
                        if !need_bot {
                            break;
                        }
                    } else {
                        bot_c = obj_c;
                        bot_layer = LAYER_OBJ;
                        has_bot = true;
                        break;
                    }
                }
                if (win_mask & (1 << bg)) != 0 {
                    let c = scratch.bg_bufs[bg as usize][ox];
                    if c != 0 {
                        if !has_top {
                            top_c = c;
                            top_layer = LAYER_BG0 + bg;
                            has_top = true;
                            need_bot =
                                allow_fx && eff_bld_mode == 1 && (bldcnt & (1 << top_layer)) != 0;
                            if !need_bot {
                                break;
                            }
                        } else {
                            bot_c = c;
                            bot_layer = LAYER_BG0 + bg;
                            has_bot = true;
                            break;
                        }
                    }
                }
            }

            if !obj_done && (!has_top || (need_bot && !has_bot)) {
                if !has_top {
                    top_c = obj_c;
                    top_layer = LAYER_OBJ;
                    top_semi = obj_s;
                } else {
                    bot_c = obj_c;
                    bot_layer = LAYER_OBJ;
                }
            }

            let top_target = (bldcnt & (1 << top_layer)) != 0;
            let bot_target = (bldcnt & (1 << (8 + bot_layer))) != 0;

            *out_px = if top_semi && bot_target {
                blend_alpha(top_c, bot_c, eva, evb)
            } else if allow_fx && top_target {
                match eff_bld_mode {
                    1 if bot_target => blend_alpha(top_c, bot_c, eva, evb),
                    2 => blend_brighten(top_c, evy),
                    3 => blend_darken(top_c, evy),
                    _ => top_c,
                }
            } else {
                top_c
            };
        }

        emit_row(y, row_out);
    }
}

/// Renders a complete GBA frame from `snap` into a linear ABGR1555 framebuffer.
pub fn render_frame_abgr1555(snap: &PpuFrameSnapshot, out_fb: &mut [u16]) {
    let wide = snap.wide_mode != 0 && out_fb.len() >= WIDE_WIDTH * GBA_HEIGHT;
    let out_w = if wide { WIDE_WIDTH } else { GBA_WIDTH };
    if out_fb.len() < out_w * GBA_HEIGHT {
        return;
    }
    let mut scratch = PpuScratch::boxed_new();
    render_direct_with_scratch(
        &snap.vram,
        &snap.pram,
        &snap.oam,
        &snap.lines,
        wide,
        &mut scratch,
        |y, row| {
            out_fb[y * out_w..(y + 1) * out_w].copy_from_slice(row);
        },
    );
}

/// Swizzles a linear 16-bit texture (`width` pixels wide, `height` rows; `width` multiple of 8,
/// `height` multiple of 8) into Sony PSP GE hardware swizzle layout (16-byte x 8-row blocks).
pub fn swizzle_16bpp_to_psp(src: &[u16], dst: &mut [u16], width: usize, height: usize) {
    debug_assert!(width % 8 == 0 && height % 8 == 0);
    let blocks_x = width / 8;
    let blocks_y = height / 8;
    let mut out_idx = 0usize;

    for by in 0..blocks_y {
        let base_y = by * 8;
        for bx in 0..blocks_x {
            let base_x = bx * 8;
            for row in 0..8 {
                let src_off = (base_y + row) * width + base_x;
                dst[out_idx..out_idx + 8].copy_from_slice(&src[src_off..src_off + 8]);
                out_idx += 8;
            }
        }
    }
}

/// Single-pass direct swizzle from a tight linear framebuffer (`src_w` x `active_h`, e.g. 240x160)
/// into a PSP GE swizzled texture (`tex_stride` x `active_h`, e.g. 256x160 = 80 KB instead of 256 KB),
/// eliminating intermediate padded copies and skipping invisible bottom rows `160..256`.
pub fn swizzle_linear_rows_to_psp(
    src: &[u16],
    src_w: usize,
    active_h: usize,
    dst: &mut [u16],
    tex_stride: usize,
) {
    debug_assert!(tex_stride % 8 == 0 && active_h % 8 == 0);
    let blocks_x = tex_stride / 8;
    let blocks_y = active_h / 8;
    let mut out_idx = 0usize;

    for by in 0..blocks_y {
        let base_y = by * 8;
        for bx in 0..blocks_x {
            let base_x = bx * 8;
            if base_x + 8 <= src_w {
                for row in 0..8 {
                    let src_off = (base_y + row) * src_w + base_x;
                    dst[out_idx..out_idx + 8].copy_from_slice(&src[src_off..src_off + 8]);
                    out_idx += 8;
                }
            } else if base_x < src_w {
                let avail = src_w - base_x;
                for row in 0..8 {
                    let src_off = (base_y + row) * src_w + base_x;
                    dst[out_idx..out_idx + avail].copy_from_slice(&src[src_off..src_off + avail]);
                    dst[out_idx + avail..out_idx + 8].fill(0);
                    out_idx += 8;
                }
            } else {
                dst[out_idx..out_idx + 64].fill(0);
                out_idx += 64;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_mode3_bitmap_and_preserves_native_abgr1555_color() {
        let mut snap = PpuFrameSnapshot::boxed_new();
        for line in &mut snap.lines {
            line.dispcnt = 0x0403;
        }
        let idx = (3 * GBA_WIDTH + 5) * 2;
        snap.vram[idx..idx + 2].copy_from_slice(&0x03E0u16.to_le_bytes());

        let mut fb = alloc::vec![0u16; GBA_WIDTH * GBA_HEIGHT];
        render_frame_abgr1555(&snap, &mut fb);
        assert_eq!(fb[3 * GBA_WIDTH + 5], 0x83E0);
    }

    #[test]
    fn renders_mode0_4bpp_tile_and_oam_sprite_priority() {
        let mut snap = PpuFrameSnapshot::boxed_new();
        for line in &mut snap.lines {
            line.dispcnt = 0x1140;
            line.bgcnt[0] = 0x0800;
        }
        snap.pram[2..4].copy_from_slice(&0x001Fu16.to_le_bytes());
        snap.pram[512 + 2..512 + 4].copy_from_slice(&0x7C00u16.to_le_bytes());

        snap.vram[32..64].fill(0x11);
        snap.vram[0x4000..0x4002].copy_from_slice(&1u16.to_le_bytes());

        snap.vram[0x10020..0x10040].fill(0x11);
        snap.oam[0..2].copy_from_slice(&0u16.to_le_bytes());
        snap.oam[2..4].copy_from_slice(&2u16.to_le_bytes());
        snap.oam[4..6].copy_from_slice(&1u16.to_le_bytes());

        let mut fb = alloc::vec![0u16; GBA_WIDTH * GBA_HEIGHT];
        render_frame_abgr1555(&snap, &mut fb);
        assert_eq!(fb[0], 0x801F);
        assert_eq!(fb[2], 0xFC00);
    }

    #[test]
    fn psp_16bpp_swizzle_places_8x8_blocks_in_16_byte_by_8_row_tiles() {
        let width = 16;
        let height = 8;
        let mut src = alloc::vec![0u16; width * height];
        for y in 0..height {
            for x in 0..width {
                src[y * width + x] = ((y * 100 + x) as u16) | 0x8000;
            }
        }
        let mut dst = alloc::vec![0u16; width * height];
        swizzle_16bpp_to_psp(&src, &mut dst, width, height);

        assert_eq!(dst[0], src[0]);
        assert_eq!(dst[8], src[width]);
        assert_eq!(dst[64], src[8]);
    }

    #[test]
    fn direct_row_swizzle_matches_padded_full_swizzle_for_active_160_rows() {
        let mut linear = alloc::vec![0u16; GBA_WIDTH * GBA_HEIGHT];
        for y in 0..GBA_HEIGHT {
            for x in 0..GBA_WIDTH {
                linear[y * GBA_WIDTH + x] = (((x * 7 + y * 13) as u16) & 0x7FFF) | 0x8000;
            }
        }
        let mut padded = alloc::vec![0u16; PSP_TEX_WIDTH * GBA_HEIGHT];
        for y in 0..GBA_HEIGHT {
            padded[y * PSP_TEX_WIDTH..y * PSP_TEX_WIDTH + GBA_WIDTH]
                .copy_from_slice(&linear[y * GBA_WIDTH..(y + 1) * GBA_WIDTH]);
        }
        let mut expected = alloc::vec![0u16; PSP_TEX_WIDTH * GBA_HEIGHT];
        swizzle_16bpp_to_psp(&padded, &mut expected, PSP_TEX_WIDTH, GBA_HEIGHT);

        let mut direct = alloc::vec![0u16; PSP_TEX_WIDTH * GBA_HEIGHT];
        swizzle_linear_rows_to_psp(&linear, GBA_WIDTH, GBA_HEIGHT, &mut direct, PSP_TEX_WIDTH);
        assert_eq!(direct, expected);
    }

    #[test]
    fn tile_batched_mode0_fast_path_matches_priority_hflip_vflip_and_scroll() {
        let mut snap = PpuFrameSnapshot::boxed_new();
        for line in &mut snap.lines {
            line.dispcnt = 0x0300; // Mode 0, BG0 + BG1 enabled, no windows, no blend
            line.bgcnt[0] = 0x0101; // screen base 1 (0x0800), prio 1
            line.bgcnt[1] = 0x0200; // screen base 2 (0x1000), prio 0 (in front of BG0)
            line.bghofs[0] = 5;
            line.bgvofs[0] = 3;
        }
        snap.pram[2..4].copy_from_slice(&0x001Fu16.to_le_bytes());
        snap.pram[4..6].copy_from_slice(&0x03E0u16.to_le_bytes());
        snap.vram[32..64].fill(0x11);
        snap.vram[64] = 0x02;
        for ty in 0..4usize {
            for tx in 0..4usize {
                let off = 0x0800 + (ty * 32 + tx) * 2;
                snap.vram[off..off + 2].copy_from_slice(&1u16.to_le_bytes());
            }
        }
        snap.vram[0x1000..0x1002].copy_from_slice(&(2u16 | 0x0400).to_le_bytes());

        let mut fb = alloc::vec![0u16; GBA_WIDTH * GBA_HEIGHT];
        render_frame_abgr1555(&snap, &mut fb);
        assert_eq!(fb[0], 0x801F);
        assert_eq!(fb[7], 0x83E0);
    }

    #[test]
    fn direct_scratchpad_renderer_matches_snapshot_renderer_in_standard_and_wide_modes() {
        let mut snap = PpuFrameSnapshot::boxed_new();
        for line in &mut snap.lines {
            line.dispcnt = 0x1340; // Mode 0, BG0 + BG1 + OBJ 1D
            line.bgcnt[0] = 0x0101;
            line.bgcnt[1] = 0x0200;
            line.bghofs[0] = 8;
        }
        snap.pram[2..4].copy_from_slice(&0x001Fu16.to_le_bytes());
        snap.pram[4..6].copy_from_slice(&0x03E0u16.to_le_bytes());
        snap.pram[512 + 2..512 + 4].copy_from_slice(&0x7C00u16.to_le_bytes());
        snap.vram[32..64].fill(0x11);
        snap.vram[64..96].fill(0x22);
        snap.vram[0x10020..0x10040].fill(0x11);
        for tx in 0..32usize {
            let off = 0x0800 + tx * 2;
            snap.vram[off..off + 2].copy_from_slice(&1u16.to_le_bytes());
        }
        snap.vram[0x1000..0x1002].copy_from_slice(&2u16.to_le_bytes());
        snap.oam[0..2].copy_from_slice(&0u16.to_le_bytes());
        snap.oam[2..4].copy_from_slice(&16u16.to_le_bytes());
        snap.oam[4..6].copy_from_slice(&1u16.to_le_bytes());

        let mut scratch = PpuScratch::boxed_new();

        // Standard 240x160
        snap.wide_mode = 0;
        let mut expected = alloc::vec![0u16; GBA_WIDTH * GBA_HEIGHT];
        render_frame_abgr1555(&snap, &mut expected);
        let mut direct = alloc::vec![0u16; GBA_WIDTH * GBA_HEIGHT];
        render_direct_with_scratch(
            &snap.vram,
            &snap.pram,
            &snap.oam,
            &snap.lines,
            false,
            &mut scratch,
            |y, row| direct[y * GBA_WIDTH..(y + 1) * GBA_WIDTH].copy_from_slice(row),
        );
        assert_eq!(direct, expected);

        // SmartWide 282x160
        snap.wide_mode = 1;
        let mut expected_w = alloc::vec![0u16; WIDE_WIDTH * GBA_HEIGHT];
        render_frame_abgr1555(&snap, &mut expected_w);
        let mut direct_w = alloc::vec![0u16; WIDE_WIDTH * GBA_HEIGHT];
        render_direct_with_scratch(
            &snap.vram,
            &snap.pram,
            &snap.oam,
            &snap.lines,
            true,
            &mut scratch,
            |y, row| direct_w[y * WIDE_WIDTH..(y + 1) * WIDE_WIDTH].copy_from_slice(row),
        );
        assert_eq!(direct_w, expected_w);
    }

    #[test]
    fn fast_compositor_handles_windows_semi_transparent_sprites_and_brightness_fades() {
        let mut snap = PpuFrameSnapshot::boxed_new();
        // Palette: BG0 color 1 = pure red (0x001F), OBJ color 1 = pure blue (0x7C00)
        snap.pram[2..4].copy_from_slice(&0x001Fu16.to_le_bytes());
        snap.pram[512 + 2..512 + 4].copy_from_slice(&0x7C00u16.to_le_bytes());
        snap.vram[32..64].fill(0x11); // BG tile 1
        snap.vram[0x10020..0x10040].fill(0x11); // OBJ tile 1
        for tx in 0..30usize {
            snap.vram[0x0800 + tx * 2..0x0802 + tx * 2].copy_from_slice(&1u16.to_le_bytes());
        }
        // Semi-transparent 8x8 sprite at (x=8, y=0): attr0 bit 10 = semi-transparent (0x0400)
        snap.oam[0..2].copy_from_slice(&0x0400u16.to_le_bytes());
        snap.oam[2..4].copy_from_slice(&8u16.to_le_bytes());
        snap.oam[4..6].copy_from_slice(&1u16.to_le_bytes());

        // 1. Title-screen style semi-transparent OBJ (blue) blended 50/50 over BG0 (red) + WIN0 masking!
        for line in &mut snap.lines {
            line.dispcnt = 0x3140; // Mode 0, BG0 + OBJ 1D + WIN0
            line.bgcnt[0] = 0x0100; // screen base 1 (0x0800), prio 0
            line.win0h = (4 << 8) | 20; // x in [4, 20)
            line.win0v = 8; // y in [0, 8)
            line.winin = 0x003F; // inside WIN0: BG0 + OBJ + FX
            line.winout = 0x0001; // outside WIN0: BG0 only
            line.bldcnt = 0x0100; // 2nd target = BG0 (semi-transparent OBJ always forces alpha!)
            line.bldalpha = (8 << 8) | 8; // 50% / 50%
        }
        let mut fb = alloc::vec![0u16; GBA_WIDTH * GBA_HEIGHT];
        render_frame_abgr1555(&snap, &mut fb);
        // x=0 (outside WIN0): pure red BG0
        assert_eq!(fb[0], 0x801F);
        // x=10 (inside WIN0, semi-transparent blue OBJ over red BG0): 50% R (15) + 50% B (15)
        let blended = fb[10];
        assert_eq!(blended & 0x1F, 15);
        assert_eq!((blended >> 10) & 0x1F, 15);

        // 2. Uniform darken fade (evy=16 -> full black 0x8000; evy=8 -> half red)
        snap.oam.fill(0);
        for line in &mut snap.lines {
            line.dispcnt = 0x0100; // Mode 0, BG0 only, no windows
            line.bldcnt = 0x00FF; // darken (mode=3) all layers (0x3F)
            line.bldy = 8;
        }
        render_frame_abgr1555(&snap, &mut fb);
        assert_eq!(fb[0] & 0x1F, 16); // 31 - ((31*8)>>4) = 31 - 15 = 16

        for line in &mut snap.lines {
            line.bldy = 16;
        }
        render_frame_abgr1555(&snap, &mut fb);
        assert_eq!(fb[0], 0x8000);
    }
}
