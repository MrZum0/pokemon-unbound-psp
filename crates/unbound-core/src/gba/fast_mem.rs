//! Word-wide (32-bit, 4-word unrolled) fill and copy routines bypassing `rust-psp`'s
//! byte-by-byte C runtime `memset`/`memcpy` (`alloc_impl.rs`).
//!
//! On `target_os = "psp"`, uses 4-word unrolled MIPS `sw`/`lw` inline assembly so LLVM's
//! `LoopIdiomRecognize` pass cannot fold the loops back into calls to byte-wise `memset`/`memcpy`.
//! Uses pure integer MIPS32 instructions (zero VFPU) so it is 100% safe on both the main Allegrex
//! core and the secondary Media Engine core.

#[cfg(target_os = "psp")]
#[inline(always)]
unsafe fn fill_u32_words_raw(mut dst: *mut u32, mut count: usize, val: u32) {
    let blocks = count >> 2;
    if blocks > 0 {
        let end = unsafe { dst.add(blocks << 2) };
        unsafe {
            core::arch::asm!(
                ".set push",
                ".set noreorder",
                ".set noat",
                "1:",
                "sw {val}, 0({ptr})",
                "sw {val}, 4({ptr})",
                "sw {val}, 8({ptr})",
                "addiu {ptr}, {ptr}, 16",
                "bne {ptr}, {end}, 1b",
                "sw {val}, -4({ptr})",
                ".set pop",
                ptr = inout(reg) dst,
                end = in(reg) end,
                val = in(reg) val,
                options(nostack),
            );
        }
        count &= 3;
    }
    while count > 0 {
        unsafe {
            core::ptr::write_volatile(dst, val);
            dst = dst.add(1);
        }
        count -= 1;
    }
}

#[cfg(not(target_os = "psp"))]
#[inline(always)]
unsafe fn fill_u32_words_raw(mut dst: *mut u32, mut count: usize, val: u32) {
    while count >= 4 {
        unsafe {
            *dst = val;
            *dst.add(1) = val;
            *dst.add(2) = val;
            *dst.add(3) = val;
            dst = dst.add(4);
        }
        count -= 4;
    }
    while count > 0 {
        unsafe {
            *dst = val;
            dst = dst.add(1);
        }
        count -= 1;
    }
}

#[cfg(target_os = "psp")]
#[inline(always)]
unsafe fn copy_u32_words_raw(mut dst: *mut u32, mut src: *const u32, mut count: usize) {
    let blocks = count >> 2;
    if blocks > 0 {
        let end = unsafe { src.add(blocks << 2) };
        unsafe {
            core::arch::asm!(
                ".set push",
                ".set noreorder",
                ".set noat",
                "1:",
                "lw {t0}, 0({src})",
                "lw {t1}, 4({src})",
                "lw {t2}, 8({src})",
                "lw {t3}, 12({src})",
                "addiu {src}, {src}, 16",
                "sw {t0}, 0({dst})",
                "sw {t1}, 4({dst})",
                "sw {t2}, 8({dst})",
                "addiu {dst}, {dst}, 16",
                "bne {src}, {end}, 1b",
                "sw {t3}, -4({dst})",
                ".set pop",
                dst = inout(reg) dst,
                src = inout(reg) src,
                end = in(reg) end,
                t0 = out(reg) _,
                t1 = out(reg) _,
                t2 = out(reg) _,
                t3 = out(reg) _,
                options(nostack),
            );
        }
        count &= 3;
    }
    while count > 0 {
        unsafe {
            let v = core::ptr::read_volatile(src);
            core::ptr::write_volatile(dst, v);
            src = src.add(1);
            dst = dst.add(1);
        }
        count -= 1;
    }
}

#[cfg(not(target_os = "psp"))]
#[inline(always)]
unsafe fn copy_u32_words_raw(dst: *mut u32, src: *const u32, count: usize) {
    unsafe {
        core::ptr::copy_nonoverlapping(src, dst, count);
    }
}

/// Fills a `u8` slice with `val` using 4-word unrolled 32-bit stores.
#[inline]
pub fn fill_u8_fast(dst: &mut [u8], val: u8) {
    let mut ptr = dst.as_mut_ptr();
    let mut len = dst.len();
    while len > 0 && ((ptr as usize) & 3) != 0 {
        unsafe {
            *ptr = val;
            ptr = ptr.add(1);
        }
        len -= 1;
    }
    let words = len >> 2;
    if words > 0 {
        let val32 = (val as u32) * 0x0101_0101;
        unsafe {
            fill_u32_words_raw(ptr as *mut u32, words, val32);
            ptr = ptr.add(words << 2);
        }
        len &= 3;
    }
    while len > 0 {
        unsafe {
            *ptr = val;
            ptr = ptr.add(1);
        }
        len -= 1;
    }
}

/// Fills a `u16` slice with `val` using 4-word unrolled 32-bit stores.
#[inline]
pub fn fill_u16_fast(dst: &mut [u16], val: u16) {
    let mut ptr = dst.as_mut_ptr();
    let mut len = dst.len();
    if len > 0 && ((ptr as usize) & 3) != 0 {
        unsafe {
            *ptr = val;
            ptr = ptr.add(1);
        }
        len -= 1;
    }
    let words = len >> 1;
    if words > 0 {
        let val32 = (val as u32) | ((val as u32) << 16);
        unsafe {
            fill_u32_words_raw(ptr as *mut u32, words, val32);
            ptr = ptr.add(words << 1);
        }
        len &= 1;
    }
    if len != 0 {
        unsafe {
            *ptr = val;
        }
    }
}

/// Fills a 4-byte-aligned byte slice (whose length is a multiple of 4) with a 32-bit little-endian
/// word pattern `val` (used by `DMA3` `DmaFill32` / `DmaFill16`).
#[inline]
pub fn fill_bytes_u32_pattern(dst: &mut [u8], val: u32) {
    let ptr = dst.as_mut_ptr();
    let len = dst.len();
    if ((ptr as usize) & 3) == 0 && (len & 3) == 0 {
        unsafe {
            fill_u32_words_raw(ptr as *mut u32, len >> 2, val.to_le());
        }
    } else {
        let bytes = val.to_le_bytes();
        let (chunks, _) = dst.as_chunks_mut::<4>();
        for chunk in chunks {
            *chunk = bytes;
        }
    }
}

/// Copies `len` non-overlapping bytes from `src` to `dst` using 4-word unrolled 32-bit
/// loads/stores whenever `src` and `dst` share 4-byte alignment.
///
/// # Safety
/// `src` and `dst` must be valid for reads/writes of `len` bytes and must not overlap.
#[inline]
pub unsafe fn copy_bytes_fast(mut dst: *mut u8, mut src: *const u8, mut len: usize) {
    if len >= 16 && (((dst as usize) ^ (src as usize)) & 3) == 0 {
        while len > 0 && ((dst as usize) & 3) != 0 {
            unsafe {
                *dst = *src;
                dst = dst.add(1);
                src = src.add(1);
            }
            len -= 1;
        }
        let words = len >> 2;
        if words > 0 {
            unsafe {
                copy_u32_words_raw(dst as *mut u32, src as *const u32, words);
                dst = dst.add(words << 2);
                src = src.add(words << 2);
            }
            len &= 3;
        }
    }
    while len > 0 {
        unsafe {
            *dst = *src;
            dst = dst.add(1);
            src = src.add(1);
        }
        len -= 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn fast_fills_and_copies_handle_all_alignments_and_tail_lengths() {
        for off in 0..4usize {
            for len in [
                0usize, 1, 2, 3, 4, 5, 7, 15, 16, 17, 31, 32, 63, 64, 240, 282,
            ] {
                let mut buf = vec![0xAAu8; off + len + 4];
                fill_u8_fast(&mut buf[off..off + len], 0x5A);
                assert!(buf[..off].iter().all(|&b| b == 0xAA));
                assert!(buf[off..off + len].iter().all(|&b| b == 0x5A));
                assert!(buf[off + len..].iter().all(|&b| b == 0xAA));

                let mut src = vec![0u8; off + len + 4];
                for (i, b) in src.iter_mut().enumerate() {
                    *b = (i.wrapping_mul(37).wrapping_add(11)) as u8;
                }
                let mut dst = vec![0xFFu8; off + len + 4];
                unsafe {
                    copy_bytes_fast(dst.as_mut_ptr().add(off), src.as_ptr().add(off), len);
                }
                assert_eq!(&dst[off..off + len], &src[off..off + len]);
                assert!(dst[..off].iter().all(|&b| b == 0xFF));
                assert!(dst[off + len..].iter().all(|&b| b == 0xFF));
            }
        }

        for off in 0..2usize {
            for len in [0usize, 1, 2, 3, 7, 8, 9, 15, 16, 240, 282] {
                let mut buf = vec![0xBEEFu16; off + len + 2];
                fill_u16_fast(&mut buf[off..off + len], 0x83E0);
                assert!(buf[..off].iter().all(|&v| v == 0xBEEF));
                assert!(buf[off..off + len].iter().all(|&v| v == 0x83E0));
                assert!(buf[off + len..].iter().all(|&v| v == 0xBEEF));
            }
        }

        let mut pat = vec![0u8; 64];
        fill_bytes_u32_pattern(&mut pat, 0xCAFE_BABE);
        let (chunks, _) = pat.as_chunks::<4>();
        for chunk in chunks {
            assert_eq!(chunk, &0xCAFE_BABEu32.to_le_bytes());
        }
    }
}
