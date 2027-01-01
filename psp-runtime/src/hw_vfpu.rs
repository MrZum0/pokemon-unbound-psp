//! VFPU 16-byte aligned fast memory copy (`lv.q` / `sv.q`).
//!
//! Technique credited to DaedalusX64 and TheMrIron2's PSP Survival Guide:
//! https://themriron2.github.io/psp-survival-guide/optimisation.html#vfpu-memory
//! Moves 16 bytes per pair of instructions (vs 8 instructions scalar MIPS).

/// Copies `len` bytes from `src` to `dst` using VFPU quad-word loads/stores when
/// both pointers are 16-byte aligned and `len >= 64`. Falls back to scalar copy otherwise.
///
/// # Safety
/// `src` and `dst` must be valid, non-overlapping slices of at least `len` bytes.
#[inline(never)]
pub unsafe fn memcpy_vfpu(dst: *mut u8, src: *const u8, len: usize) {
    let aligned = ((dst as usize) & 15) == 0 && ((src as usize) & 15) == 0;
    if !aligned || len < 64 {
        unsafe {
            core::ptr::copy_nonoverlapping(src, dst, len);
        }
        return;
    }

    let chunks_64 = len / 64;
    let mut s = src;
    let mut d = dst;
    for _ in 0..chunks_64 {
        unsafe {
            // Direct Allegrex VFPU lv.q / sv.q encodings pinned to $a0 ($4=dst) / $a1 ($5=src):
            // lv.q C0n0, off($5) = 0xD8A0_0000 | (n << 16) | off
            // sv.q C0n0, off($4) = 0xF880_0000 | (n << 16) | off
            core::arch::asm!(
                ".set push",
                ".set noreorder",
                ".word 0xD8A00000", // lv.q C000,  0($a1)
                ".word 0xD8A10010", // lv.q C010, 16($a1)
                ".word 0xD8A20020", // lv.q C020, 32($a1)
                ".word 0xD8A30030", // lv.q C030, 48($a1)
                ".word 0xF8800000", // sv.q C000,  0($a0)
                ".word 0xF8810010", // sv.q C010, 16($a0)
                ".word 0xF8820020", // sv.q C020, 32($a0)
                ".word 0xF8830030", // sv.q C030, 48($a0)
                ".set pop",
                in("$4") d,
                in("$5") s,
                options(nostack),
            );
            s = s.add(64);
            d = d.add(64);
        }
    }

    let mut rem = len & 63;
    while rem >= 16 {
        unsafe {
            core::arch::asm!(
                ".set push",
                ".set noreorder",
                ".word 0xD8A00000", // lv.q C000, 0($a1)
                ".word 0xF8800000", // sv.q C000, 0($a0)
                ".set pop",
                in("$4") d,
                in("$5") s,
                options(nostack),
            );
            s = s.add(16);
            d = d.add(16);
            rem -= 16;
        }
    }
    if rem > 0 {
        unsafe {
            core::ptr::copy_nonoverlapping(s, d, rem);
        }
    }
}
