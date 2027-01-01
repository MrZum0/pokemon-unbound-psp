//! Dual-core Media-Engine-ready GBA PPU renderer + PSP 16-bit texture swizzler.
//! Zero heap allocations inside `render_frame_abgr1555` and `swizzle_16bpp_to_psp`
//! so both routines run safely directly on the Sony PSP Media Engine coprocessor.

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
fn read_u16(buf: &[u8], off: usize) -> u16 {
    if off + 1 < buf.len() {
        u16::from_le_bytes([buf[off], buf[off + 1]])
    } else {
        0
    }
}

#[inline(always)]
fn bgr555_to_abgr1555(c: u16) -> u16 {
    c | 0x8000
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

#[derive(Clone, Copy)]
struct PixelSlot {
    color: u16,
    prio: u8,
    layer: u8,
    semi_transparent: bool,
}

#[inline(always)]
fn layer_tie_rank(layer: u8) -> u8 {
    // On GBA hardware, at equal priority: OBJ beats BG0 > BG1 > BG2 > BG3 > Backdrop.
    match layer {
        LAYER_OBJ => 0,
        0 => 1,
        1 => 2,
        2 => 3,
        3 => 4,
        _ => 5,
    }
}

#[inline(always)]
fn push_layer(top: &mut PixelSlot, bot: &mut PixelSlot, cand: PixelSlot) {
    let cand_rank = layer_tie_rank(cand.layer);
    let top_rank = layer_tie_rank(top.layer);
    let cand_beats_top = cand.prio < top.prio || (cand.prio == top.prio && cand_rank < top_rank);
    if cand_beats_top {
        *bot = *top;
        *top = cand;
    } else {
        let bot_rank = layer_tie_rank(bot.layer);
        let cand_beats_bot =
            cand.prio < bot.prio || (cand.prio == bot.prio && cand_rank < bot_rank);
        if cand_beats_bot {
            *bot = cand;
        }
    }
}

fn sample_text_bg(
    snap: &PpuFrameSnapshot,
    regs: &ScanlineRegs,
    bg: usize,
    x: i32,
    y: i32,
) -> Option<u16> {
    let cnt = regs.bgcnt[bg];
    let char_base = (((cnt >> 2) & 3) as usize) * 0x4000;
    let screen_base = (((cnt >> 8) & 0x1F) as usize) * 0x0800;
    let is_8bpp = (cnt & 0x0080) != 0;
    let size_mode = (cnt >> 14) & 3;
    let (map_w, map_h) = match size_mode {
        0 => (256, 256),
        1 => (512, 256),
        2 => (256, 512),
        _ => (512, 512),
    };

    let sx = (x + (regs.bghofs[bg] as i32)).rem_euclid(map_w) as usize;
    let sy = (y + (regs.bgvofs[bg] as i32)).rem_euclid(map_h) as usize;

    let mut block = 0usize;
    if sx >= 256 {
        block += 1;
    }
    if sy >= 256 {
        block += if map_w == 512 { 2 } else { 1 };
    }
    let tx = (sx & 255) >> 3;
    let ty = (sy & 255) >> 3;
    let entry_addr = screen_base + block * 0x800 + (ty * 32 + tx) * 2;
    let entry = read_u16(&snap.vram, entry_addr);
    let tile_id = (entry & 0x03FF) as usize;
    let hflip = (entry & 0x0400) != 0;
    let vflip = (entry & 0x0800) != 0;
    let px = if hflip { 7 - (sx & 7) } else { sx & 7 };
    let py = if vflip { 7 - (sy & 7) } else { sy & 7 };

    if is_8bpp {
        let addr = char_base + tile_id * 64 + py * 8 + px;
        let idx = *snap.vram.get(addr)? as usize;
        if idx == 0 {
            None
        } else {
            Some(read_u16(&snap.pram, idx * 2))
        }
    } else {
        let pal_bank = ((entry >> 12) & 0x0F) as usize;
        let addr = char_base + tile_id * 32 + py * 4 + (px >> 1);
        let byte = *snap.vram.get(addr)?;
        let idx = if (px & 1) == 0 {
            byte & 0x0F
        } else {
            byte >> 4
        } as usize;
        if idx == 0 {
            None
        } else {
            Some(read_u16(&snap.pram, (pal_bank * 16 + idx) * 2))
        }
    }
}

fn sample_affine_bg(
    snap: &PpuFrameSnapshot,
    regs: &ScanlineRegs,
    bg: usize,
    x: i32,
) -> Option<u16> {
    let cnt = regs.bgcnt[bg];
    let char_base = (((cnt >> 2) & 3) as usize) * 0x4000;
    let screen_base = (((cnt >> 8) & 0x1F) as usize) * 0x0800;
    let wrap = (cnt & 0x2000) != 0;
    let size = 128i32 << ((cnt >> 14) & 3);

    let (pa, pc, rx, ry) = if bg == 2 {
        (regs.bg2pa as i32, regs.bg2pc as i32, regs.bg2x, regs.bg2y)
    } else {
        (regs.bg3pa as i32, regs.bg3pc as i32, regs.bg3x, regs.bg3y)
    };

    let mut tx = (rx + x * pa) >> 8;
    let mut ty = (ry + x * pc) >> 8;
    if wrap {
        tx = tx.rem_euclid(size);
        ty = ty.rem_euclid(size);
    } else if tx < 0 || ty < 0 || tx >= size || ty >= size {
        return None;
    }

    let tiles_per_row = (size >> 3) as usize;
    let map_idx = screen_base + ((ty as usize) >> 3) * tiles_per_row + ((tx as usize) >> 3);
    let tile_id = *snap.vram.get(map_idx)? as usize;
    let px = (tx as usize) & 7;
    let py = (ty as usize) & 7;
    let color_idx = *snap.vram.get(char_base + tile_id * 64 + py * 8 + px)? as usize;
    if color_idx == 0 {
        None
    } else {
        Some(read_u16(&snap.pram, color_idx * 2))
    }
}

const OBJ_SIZES: [[(i32, i32); 4]; 3] = [
    [(8, 8), (16, 16), (32, 32), (64, 64)],
    [(16, 8), (32, 8), (32, 16), (64, 32)],
    [(8, 16), (8, 32), (16, 32), (32, 64)],
];

fn render_sprites_on_line(
    snap: &PpuFrameSnapshot,
    regs: &ScanlineRegs,
    y: i32,
    obj_line: &mut [Option<(u16, u8, bool)>; GBA_WIDTH],
    obj_win: &mut [bool; GBA_WIDTH],
) {
    let mapping_1d = (regs.dispcnt & 0x0040) != 0;
    let mode = regs.dispcnt & 7;

    for i in 0..128usize {
        let base = i * 8;
        let attr0 = read_u16(&snap.oam, base);
        let attr1 = read_u16(&snap.oam, base + 2);
        let attr2 = read_u16(&snap.oam, base + 4);

        let obj_mode = (attr0 >> 8) & 3;
        if obj_mode == 2 {
            continue; // hidden
        }
        let affine = (attr0 & 0x0100) != 0;
        let double_size = obj_mode == 3;
        let gfx_mode = (attr0 >> 10) & 3;
        if gfx_mode == 3 {
            continue;
        }
        let shape = ((attr0 >> 14) & 3) as usize;
        if shape == 3 {
            continue;
        }
        let size = ((attr1 >> 14) & 3) as usize;
        let (w, h) = OBJ_SIZES[shape][size];
        let (bw, bh) = if double_size { (w * 2, h * 2) } else { (w, h) };

        let mut oy = (attr0 & 0xFF) as i32;
        if oy >= 160 {
            oy -= 256;
        }
        if y < oy || y >= oy + bh {
            continue;
        }

        let mut ox = (attr1 & 0x01FF) as i32;
        if ox >= 240 {
            ox -= 512;
        }
        if ox + bw <= 0 || ox >= GBA_WIDTH as i32 {
            continue;
        }

        let tile_num = (attr2 & 0x03FF) as usize;
        if mode >= 3 && tile_num < 512 {
            continue;
        }
        let prio = ((attr2 >> 10) & 3) as u8;
        let pal_bank = ((attr2 >> 12) & 0x0F) as usize;
        let is_8bpp = (attr0 & 0x2000) != 0;
        let semi = gfx_mode == 1;
        let is_win = gfx_mode == 2;

        let (pa, pb, pc, pd) = if affine {
            let p_idx = ((attr1 >> 9) & 0x1F) as usize;
            let p_base = p_idx * 32;
            (
                read_u16(&snap.oam, p_base + 6) as i16 as i32,
                read_u16(&snap.oam, p_base + 14) as i16 as i32,
                read_u16(&snap.oam, p_base + 22) as i16 as i32,
                read_u16(&snap.oam, p_base + 30) as i16 as i32,
            )
        } else {
            (0x100, 0, 0, 0x100)
        };
        let hflip = !affine && (attr1 & 0x1000) != 0;
        let vflip = !affine && (attr1 & 0x2000) != 0;

        let start_x = ox.max(0);
        let end_x = (ox + bw).min(GBA_WIDTH as i32);
        let local_y = y - oy;

        for sx in start_x..end_x {
            let local_x = sx - ox;
            let (tx, ty) = if affine {
                let rx = local_x - bw / 2;
                let ry = local_y - bh / 2;
                let u = ((pa * rx + pb * ry) >> 8) + w / 2;
                let v = ((pc * rx + pd * ry) >> 8) + h / 2;
                if u < 0 || v < 0 || u >= w || v >= h {
                    continue;
                }
                (u as usize, v as usize)
            } else {
                let u = if hflip { w - 1 - local_x } else { local_x } as usize;
                let v = if vflip { h - 1 - local_y } else { local_y } as usize;
                (u, v)
            };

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
                let idx = snap.vram.get(addr).copied().unwrap_or(0) as usize;
                if idx == 0 {
                    continue;
                }
                read_u16(&snap.pram, 512 + idx * 2)
            } else {
                let t = if mapping_1d {
                    tile_num + tile_y * ((w as usize) >> 3) + tile_x
                } else {
                    tile_num + tile_y * 32 + tile_x
                };
                let addr = 0x10000 + ((t & 0x3FF) * 32 + py * 4 + (px >> 1));
                let byte = snap.vram.get(addr).copied().unwrap_or(0);
                let idx = if (px & 1) == 0 {
                    byte & 0x0F
                } else {
                    byte >> 4
                } as usize;
                if idx == 0 {
                    continue;
                }
                read_u16(&snap.pram, 512 + (pal_bank * 16 + idx) * 2)
            };

            let ux = sx as usize;
            if is_win {
                obj_win[ux] = true;
            } else if obj_line[ux].map(|(_, p, _)| prio < p).unwrap_or(true) {
                obj_line[ux] = Some((color, prio, semi));
            }
        }
    }
}

#[inline(always)]
fn in_window(x: i32, y: i32, winh: u16, winv: u16) -> bool {
    let x1 = ((winh >> 8) & 0xFF) as i32;
    let x2 = (winh & 0xFF) as i32;
    let y1 = ((winv >> 8) & 0xFF) as i32;
    let y2 = (winv & 0xFF) as i32;
    let in_x = if x1 <= x2 {
        x >= x1 && x < x2
    } else {
        x >= x1 || x < x2
    };
    let in_y = if y1 <= y2 {
        y >= y1 && y < y2
    } else {
        y >= y1 || y < y2
    };
    in_x && in_y
}

/// Renders a complete GBA frame from `snap` into a linear ABGR1555 framebuffer.
/// Supports both standard `240x160` (`out_fb.len() >= 240*160`) and Smart Wide `282x160`
/// (`snap.wide_mode != 0 && out_fb.len() >= 282*160`).
pub fn render_frame_abgr1555(snap: &PpuFrameSnapshot, out_fb: &mut [u16]) {
    let wide = snap.wide_mode != 0 && out_fb.len() >= WIDE_WIDTH * GBA_HEIGHT;
    let out_w = if wide { WIDE_WIDTH } else { GBA_WIDTH };
    let x_offset = if wide { WIDE_MARGIN as i32 } else { 0 };

    if out_fb.len() < out_w * GBA_HEIGHT {
        return;
    }

    let mut obj_line: [Option<(u16, u8, bool)>; GBA_WIDTH] = [None; GBA_WIDTH];
    let mut obj_win: [bool; GBA_WIDTH] = [false; GBA_WIDTH];

    for y in 0..GBA_HEIGHT {
        let regs = &snap.lines[y];
        let row_out = &mut out_fb[y * out_w..(y + 1) * out_w];

        // Forced blank -> white
        if (regs.dispcnt & 0x0080) != 0 {
            row_out.fill(0xFFFF);
            continue;
        }

        let mode = regs.dispcnt & 7;
        let backdrop = read_u16(&snap.pram, 0);
        let obj_enabled = (regs.dispcnt & 0x1000) != 0;
        let win0_en = (regs.dispcnt & 0x2000) != 0;
        let win1_en = (regs.dispcnt & 0x4000) != 0;
        let objw_en = (regs.dispcnt & 0x8000) != 0;
        let any_win = win0_en || win1_en || objw_en;

        obj_line.fill(None);
        obj_win.fill(false);
        if obj_enabled {
            render_sprites_on_line(snap, regs, y as i32, &mut obj_line, &mut obj_win);
        }

        let bld_mode = (regs.bldcnt >> 6) & 3;
        let eva = ((regs.bldalpha & 0x1F) as u32).min(16);
        let evb = (((regs.bldalpha >> 8) & 0x1F) as u32).min(16);
        let evy = ((regs.bldy & 0x1F) as u32).min(16);

        for (ox, out_px) in row_out.iter_mut().enumerate().take(out_w) {
            let x = (ox as i32) - x_offset; // -21..261 in wide mode, 0..240 in standard mode
            let in_gba = x >= 0 && x < GBA_WIDTH as i32;

            let win_mask: u8 = if any_win && in_gba {
                if win0_en && in_window(x, y as i32, regs.win0h, regs.win0v) {
                    (regs.winin & 0x3F) as u8
                } else if win1_en && in_window(x, y as i32, regs.win1h, regs.win1v) {
                    ((regs.winin >> 8) & 0x3F) as u8
                } else if objw_en && obj_win[x as usize] {
                    ((regs.winout >> 8) & 0x3F) as u8
                } else {
                    (regs.winout & 0x3F) as u8
                }
            } else {
                0x3F
            };

            let mut top = PixelSlot {
                color: backdrop,
                prio: 4,
                layer: LAYER_BD,
                semi_transparent: false,
            };
            let mut bot = top;

            match mode {
                0..=2 => {
                    for bg in 0..4usize {
                        if (regs.dispcnt & (1 << (8 + bg))) == 0 || (win_mask & (1 << bg)) == 0 {
                            continue;
                        }
                        let is_affine = (mode == 1 && bg == 2) || (mode == 2 && bg >= 2);
                        if (mode == 1 && bg == 3) || (mode == 2 && bg < 2) {
                            continue;
                        }
                        let color = if is_affine {
                            sample_affine_bg(snap, regs, bg, x)
                        } else {
                            sample_text_bg(snap, regs, bg, x, y as i32)
                        };
                        if let Some(c) = color {
                            let prio = (regs.bgcnt[bg] & 3) as u8;
                            push_layer(
                                &mut top,
                                &mut bot,
                                PixelSlot {
                                    color: c,
                                    prio,
                                    layer: LAYER_BG0 + (bg as u8),
                                    semi_transparent: false,
                                },
                            );
                        }
                    }
                }
                3 => {
                    if in_gba && (regs.dispcnt & 0x0400) != 0 && (win_mask & 0x04) != 0 {
                        let c = read_u16(&snap.vram, (y * GBA_WIDTH + x as usize) * 2);
                        push_layer(
                            &mut top,
                            &mut bot,
                            PixelSlot {
                                color: c,
                                prio: (regs.bgcnt[2] & 3) as u8,
                                layer: 2,
                                semi_transparent: false,
                            },
                        );
                    }
                }
                4 => {
                    if in_gba && (regs.dispcnt & 0x0400) != 0 && (win_mask & 0x04) != 0 {
                        let page = if (regs.dispcnt & 0x0010) != 0 {
                            0xA000
                        } else {
                            0
                        };
                        let idx = snap.vram[page + y * GBA_WIDTH + x as usize] as usize;
                        if idx != 0 {
                            let c = read_u16(&snap.pram, idx * 2);
                            push_layer(
                                &mut top,
                                &mut bot,
                                PixelSlot {
                                    color: c,
                                    prio: (regs.bgcnt[2] & 3) as u8,
                                    layer: 2,
                                    semi_transparent: false,
                                },
                            );
                        }
                    }
                }
                5 if in_gba && x < 160 && y < 128 && (regs.dispcnt & 0x0400) != 0 => {
                    let page = if (regs.dispcnt & 0x0010) != 0 {
                        0xA000
                    } else {
                        0
                    };
                    let c = read_u16(&snap.vram, page + (y * 160 + x as usize) * 2);
                    push_layer(
                        &mut top,
                        &mut bot,
                        PixelSlot {
                            color: c,
                            prio: (regs.bgcnt[2] & 3) as u8,
                            layer: 2,
                            semi_transparent: false,
                        },
                    );
                }
                _ => {}
            }

            if obj_enabled
                && in_gba
                && (win_mask & 0x10) != 0
                && let Some((oc, prio, semi)) = obj_line[x as usize]
            {
                push_layer(
                    &mut top,
                    &mut bot,
                    PixelSlot {
                        color: oc,
                        prio,
                        layer: LAYER_OBJ,
                        semi_transparent: semi,
                    },
                );
            }

            let allow_fx = (win_mask & 0x20) != 0;
            let top_target = (regs.bldcnt & (1 << top.layer)) != 0;
            let bot_target = (regs.bldcnt & (1 << (8 + bot.layer))) != 0;

            let final_color = if top.semi_transparent && bot_target {
                blend_alpha(top.color, bot.color, eva, evb)
            } else if allow_fx && top_target {
                match bld_mode {
                    1 if bot_target => blend_alpha(top.color, bot.color, eva, evb),
                    2 => blend_brighten(top.color, evy),
                    3 => blend_darken(top.color, evy),
                    _ => bgr555_to_abgr1555(top.color),
                }
            } else {
                bgr555_to_abgr1555(top.color)
            };

            *out_px = final_color;
        }
    }
}

/// Swizzles a linear 16-bit texture (`width` pixels wide, `height` rows; `width` multiple of 8,
/// `height` multiple of 8) into Sony PSP GE hardware swizzle layout (16-byte x 8-row blocks).
pub fn swizzle_16bpp_to_psp(src: &[u16], dst: &mut [u16], width: usize, height: usize) {
    debug_assert!(width % 8 == 0 && height % 8 == 0);
    let blocks_x = width / 8; // 8 u16s = 16 bytes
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
}
