//! Procedural Borrius-themed PSP XMB artwork generator and custom PNG resizer.
//! Generates original ICON0.PNG (144x80) and PIC1.PNG (480x272) assets with zero
//! copyrighted third-party images included in the repository.

use image::imageops::FilterType;
use image::{ImageFormat, Rgba, RgbaImage};
use std::io::Cursor;
use thiserror::Error;

pub const ICON0_WIDTH: u32 = 144;
pub const ICON0_HEIGHT: u32 = 80;
pub const PIC1_WIDTH: u32 = 480;
pub const PIC1_HEIGHT: u32 = 272;

#[derive(Debug, Error)]
pub enum ArtError {
    #[error("failed to decode or encode PNG image: {0}")]
    Image(#[from] image::ImageError),
}

fn lerp_u8(a: u8, b: u8, t: f32) -> u8 {
    let v = (a as f32) + ((b as f32) - (a as f32)) * t.clamp(0.0, 1.0);
    v.round().clamp(0.0, 255.0) as u8
}

fn blend_px(dst: Rgba<u8>, src: Rgba<u8>) -> Rgba<u8> {
    let a = src[3] as f32 / 255.0;
    let inv = 1.0 - a;
    Rgba([
        ((src[0] as f32) * a + (dst[0] as f32) * inv)
            .round()
            .clamp(0.0, 255.0) as u8,
        ((src[1] as f32) * a + (dst[1] as f32) * inv)
            .round()
            .clamp(0.0, 255.0) as u8,
        ((src[2] as f32) * a + (dst[2] as f32) * inv)
            .round()
            .clamp(0.0, 255.0) as u8,
        255,
    ])
}

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0E],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        _ => [0x00; 7],
    }
}

fn draw_text(img: &mut RgbaImage, text: &str, x0: i32, y0: i32, scale: i32, color: Rgba<u8>) {
    let w = img.width() as i32;
    let h = img.height() as i32;
    for (idx, ch) in text.chars().enumerate() {
        let rows = glyph_5x7(ch);
        let cx = x0 + (idx as i32) * (6 * scale);
        for (ry, bits) in rows.iter().enumerate() {
            for rx in 0..5 {
                if (bits & (1 << (4 - rx))) != 0 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            let px = cx + rx * scale + sx;
                            let py = y0 + (ry as i32) * scale + sy;
                            if px >= 0 && px < w && py >= 0 && py < h {
                                let dst = *img.get_pixel(px as u32, py as u32);
                                img.put_pixel(px as u32, py as u32, blend_px(dst, color));
                            }
                        }
                    }
                }
            }
        }
    }
}

fn draw_eclipse_ring(img: &mut RgbaImage, cx: f32, cy: f32, radius: f32, thickness: f32) {
    for y in 0..img.height() {
        for x in 0..img.width() {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let dist = (dx * dx + dy * dy).sqrt();
            let ring_dist = (dist - radius).abs();
            if ring_dist < thickness * 3.5 {
                let glow = (1.0 - ring_dist / (thickness * 3.5)).powi(2);
                let core = (1.0 - (ring_dist / thickness).clamp(0.0, 1.0)).powi(2);
                let r = lerp_u8(165, 255, core);
                let g = lerp_u8(48, 212, core);
                let b = lerp_u8(240, 110, core);
                let a = ((glow * 180.0 + core * 75.0).clamp(0.0, 255.0)) as u8;
                let dst = *img.get_pixel(x, y);
                img.put_pixel(x, y, blend_px(dst, Rgba([r, g, b, a])));
            }
            // Inner hyperspace dark-violet core aura
            if dist < radius - thickness * 0.5 {
                let t = (dist / radius).clamp(0.0, 1.0);
                let a = ((1.0 - t) * 70.0) as u8;
                let dst = *img.get_pixel(x, y);
                img.put_pixel(x, y, blend_px(dst, Rgba([24, 8, 48, a])));
            }
        }
    }
}

fn encode_png(img: &RgbaImage) -> Result<Vec<u8>, ArtError> {
    let mut out = Cursor::new(Vec::new());
    img.write_to(&mut out, ImageFormat::Png)?;
    Ok(out.into_inner())
}

pub fn generate_default_icon0_png() -> Result<Vec<u8>, ArtError> {
    let mut img = RgbaImage::new(ICON0_WIDTH, ICON0_HEIGHT);
    for y in 0..ICON0_HEIGHT {
        let ty = y as f32 / (ICON0_HEIGHT - 1) as f32;
        for x in 0..ICON0_WIDTH {
            let tx = x as f32 / (ICON0_WIDTH - 1) as f32;
            let r = lerp_u8(18, 62, ty * 0.8 + tx * 0.2);
            let g = lerp_u8(14, 24, ty);
            let b = lerp_u8(44, 108, ty * 0.6 + (1.0 - tx) * 0.4);
            img.put_pixel(x, y, Rgba([r, g, b, 255]));
        }
    }

    draw_eclipse_ring(&mut img, 104.0, 38.0, 22.0, 3.2);

    // Subtle metallic border
    let border = Rgba([210, 165, 255, 190]);
    for x in 0..ICON0_WIDTH {
        img.put_pixel(x, 0, border);
        img.put_pixel(x, ICON0_HEIGHT - 1, border);
    }
    for y in 0..ICON0_HEIGHT {
        img.put_pixel(0, y, border);
        img.put_pixel(ICON0_WIDTH - 1, y, border);
    }

    // Shadow + foreground typography
    draw_text(&mut img, "UNBOUND", 10, 22, 2, Rgba([10, 6, 20, 220]));
    draw_text(&mut img, "UNBOUND", 9, 21, 2, Rgba([255, 232, 164, 255]));
    draw_text(
        &mut img,
        "NATIVE PSP",
        11,
        46,
        1,
        Rgba([220, 205, 255, 240]),
    );

    encode_png(&img)
}

pub fn generate_default_pic1_png() -> Result<Vec<u8>, ArtError> {
    let mut img = RgbaImage::new(PIC1_WIDTH, PIC1_HEIGHT);
    for y in 0..PIC1_HEIGHT {
        let ty = y as f32 / (PIC1_HEIGHT - 1) as f32;
        for x in 0..PIC1_WIDTH {
            let tx = x as f32 / (PIC1_WIDTH - 1) as f32;
            let wave = ((tx * core::f32::consts::TAU) + ty * 2.5).sin() * 0.5 + 0.5;
            let r = lerp_u8(10, 58, ty * 0.75 + wave * 0.12);
            let g = lerp_u8(10, 26, ty * 0.65 + wave * 0.18);
            let b = lerp_u8(28, 102, ty * 0.55 + tx * 0.30 + wave * 0.15);
            img.put_pixel(x, y, Rgba([r, g, b, 255]));
        }
    }

    // Starfield (deterministic hash, no RNG dependency)
    for idx in 0u32..140 {
        let h = idx.wrapping_mul(2_654_435_761);
        let sx = (h >> 16) % PIC1_WIDTH;
        let sy = (h & 0xFFFF) % (PIC1_HEIGHT * 2 / 3);
        let bright = (160 + (h & 0x5F)) as u8;
        img.put_pixel(sx, sy, Rgba([bright, bright, 255, 255]));
    }

    // Borrius mountain ridge silhouette across the lower third
    for x in 0..PIC1_WIDTH {
        let xf = x as f32;
        let ridge =
            205.0 - (xf * 0.022).sin().abs() * 34.0 - ((xf + 90.0) * 0.055).cos().abs() * 16.0;
        let ridge_y = (ridge as u32).min(PIC1_HEIGHT - 1);
        for y in ridge_y..PIC1_HEIGHT {
            let depth = (y - ridge_y) as f32 / (PIC1_HEIGHT - ridge_y).max(1) as f32;
            let c = Rgba([
                lerp_u8(24, 10, depth),
                lerp_u8(16, 8, depth),
                lerp_u8(46, 22, depth),
                255,
            ]);
            img.put_pixel(x, y, c);
        }
    }

    // Right-side glowing Borrius eclipse ring (keeps left XMB area clear & legible)
    draw_eclipse_ring(&mut img, 362.0, 118.0, 56.0, 5.5);

    draw_text(&mut img, "POKEMON", 244, 198, 2, Rgba([10, 6, 20, 210]));
    draw_text(&mut img, "POKEMON", 242, 196, 2, Rgba([225, 210, 255, 240]));
    draw_text(&mut img, "UNBOUND", 232, 220, 3, Rgba([10, 6, 20, 230]));
    draw_text(&mut img, "UNBOUND", 230, 218, 3, Rgba([255, 220, 132, 255]));
    draw_text(
        &mut img,
        "NATIVE PSP // ME + VME + GE",
        244,
        248,
        1,
        Rgba([196, 182, 235, 220]),
    );

    encode_png(&img)
}

/// Generates a square RGBA app icon (256x256) for macOS .icns, Linux AppImage, and GUI window chrome.
pub fn generate_app_icon_rgba(size: u32) -> RgbaImage {
    let mut img = RgbaImage::new(size, size);
    let max_coord = (size - 1).max(1) as f32;
    for y in 0..size {
        let ty = y as f32 / max_coord;
        for x in 0..size {
            let tx = x as f32 / max_coord;
            let r = lerp_u8(16, 56, ty * 0.75 + tx * 0.25);
            let g = lerp_u8(12, 22, ty);
            let b = lerp_u8(42, 112, ty * 0.55 + (1.0 - tx) * 0.45);
            img.put_pixel(x, y, Rgba([r, g, b, 255]));
        }
    }
    let s = size as f32;
    draw_eclipse_ring(&mut img, s * 0.5, s * 0.46, s * 0.30, (s * 0.038).max(2.0));
    let text_scale = (size / 64).max(1) as i32;
    let label_w = 7 * 6 * text_scale;
    let tx = ((size as i32) - label_w) / 2;
    let ty = (size as i32 * 76) / 100;
    draw_text(
        &mut img,
        "UNBOUND",
        tx + 1,
        ty + 1,
        text_scale,
        Rgba([10, 6, 20, 230]),
    );
    draw_text(
        &mut img,
        "UNBOUND",
        tx,
        ty,
        text_scale,
        Rgba([255, 228, 148, 255]),
    );
    img
}

pub fn generate_app_icon_png(size: u32) -> Result<Vec<u8>, ArtError> {
    encode_png(&generate_app_icon_rgba(size))
}

/// Generates a multi-resolution Apple `.icns` icon container (128/256/512/1024 px PNG chunks)
/// without depending on macOS `sips` or `iconutil`.
pub fn generate_app_icon_icns() -> Result<Vec<u8>, ArtError> {
    let entries: [(&[u8; 4], u32); 4] = [
        (b"ic07", 128),
        (b"ic08", 256),
        (b"ic09", 512),
        (b"ic10", 1024),
    ];
    let mut body = Vec::new();
    for (tag, size) in entries {
        let png = generate_app_icon_png(size)?;
        let chunk_len = (png.len() + 8) as u32;
        body.extend_from_slice(tag);
        body.extend_from_slice(&chunk_len.to_be_bytes());
        body.extend_from_slice(&png);
    }
    let total_len = (body.len() + 8) as u32;
    let mut out = Vec::with_capacity(total_len as usize);
    out.extend_from_slice(b"icns");
    out.extend_from_slice(&total_len.to_be_bytes());
    out.extend_from_slice(&body);
    Ok(out)
}

pub fn prepare_custom_png(input_png: &[u8], width: u32, height: u32) -> Result<Vec<u8>, ArtError> {
    let img = image::load_from_memory(input_png)?;
    let resized = img
        .resize_exact(width, height, FilterType::Lanczos3)
        .to_rgba8();
    encode_png(&resized)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generates_valid_144x80_icon0_and_480x272_pic1_pngs() {
        let icon = generate_default_icon0_png().expect("icon0");
        let decoded_icon = image::load_from_memory(&icon).expect("decode icon0");
        assert_eq!(decoded_icon.width(), ICON0_WIDTH);
        assert_eq!(decoded_icon.height(), ICON0_HEIGHT);

        let pic1 = generate_default_pic1_png().expect("pic1");
        let decoded_pic1 = image::load_from_memory(&pic1).expect("decode pic1");
        assert_eq!(decoded_pic1.width(), PIC1_WIDTH);
        assert_eq!(decoded_pic1.height(), PIC1_HEIGHT);
    }

    #[test]
    fn resizes_custom_png_to_exact_xmb_dimensions() {
        let icon = generate_default_icon0_png().expect("icon0");
        let resized = prepare_custom_png(&icon, PIC1_WIDTH, PIC1_HEIGHT).expect("resize");
        let img = image::load_from_memory(&resized).expect("decode resized");
        assert_eq!(img.width(), PIC1_WIDTH);
        assert_eq!(img.height(), PIC1_HEIGHT);
    }

    #[test]
    fn generates_valid_apple_icns_container_with_png_chunks() {
        let icns = generate_app_icon_icns().expect("icns");
        assert_eq!(&icns[0..4], b"icns");
        let total_len = u32::from_be_bytes(icns[4..8].try_into().unwrap()) as usize;
        assert_eq!(total_len, icns.len());

        let mut offset = 8usize;
        let mut found = Vec::new();
        while offset < icns.len() {
            let tag = [
                icns[offset],
                icns[offset + 1],
                icns[offset + 2],
                icns[offset + 3],
            ];
            let chunk_len =
                u32::from_be_bytes(icns[offset + 4..offset + 8].try_into().unwrap()) as usize;
            assert!(chunk_len >= 8 && offset + chunk_len <= icns.len());
            let payload = &icns[offset + 8..offset + chunk_len];
            let img = image::load_from_memory(payload).expect("decode chunk png");
            found.push((tag, img.width(), img.height()));
            offset += chunk_len;
        }
        assert_eq!(
            found,
            vec![
                (*b"ic07", 128, 128),
                (*b"ic08", 256, 256),
                (*b"ic09", 512, 512),
                (*b"ic10", 1024, 1024),
            ]
        );
    }
}
