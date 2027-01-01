//! PSP 16 KB Scratchpad SRAM (`0x0001_0000`) direct access.
//!
//! Per TheMrIron2's PSP Survival Guide, `THREAD_ATTR_SCRATCH_SRAM` is a historical
//! PSPSDK bug that never existed in Sony firmware; the 16 KB SRAM is accessed directly
//! at physical/virtual address `0x0001_0000` (16,384 bytes) to reduce D-Cache/I-Cache pressure.

pub const SCRATCHPAD_ADDR: usize = 0x0001_0000;
const _SCRATCHPAD_SIZE_ASSERT: () =
    assert!(core::mem::size_of::<ScratchpadHotState>() <= 16 * 1024);

/// Hot per-frame telemetry & timing counters pinned in 16 KB Scratchpad SRAM
/// to avoid polluting Allegrex's tiny 16 KB Data Cache during GBA execution.
///
/// NOTE: Keep static alignment `<= 16` (`align(16)`). `rust-psp`'s `prxgen` merges all
/// `PT_LOAD` segments into a single segment at `p_offset = 0x120, p_align = 0x10`; any
/// `static` with `align(64)` forces `lld` to shift `.data`/`.bss` file offsets by `±0x20`
/// bytes relative to `p_offset + vaddr`, corrupting `.data` and overwriting `.bss` (`HEAP`).
/// Hardware Scratchpad SRAM at `0x0001_0000` is already 64 KB aligned regardless.
#[repr(C, align(16))]
pub struct ScratchpadHotState {
    pub magic: u32,
    pub frame_counter: u32,
    pub allegrex_us: u32,
    pub me_render_us: u32,
    pub vme_audio_us: u32,
    pub fps_x10: u32,
    pub jit_blocks_compiled: u32,
    pub rom_cache_hits: u32,
    pub rom_cache_misses: u32,
    pub active_me_backend: u32, // 0=Allegrex fallback, 1=MeExecutor, 2=MIST
    pub active_vme_audio: u32,  // 0=Scalar, 1=VME hardware CGRA
}

const SCRATCH_MAGIC: u32 = 0x5542_5350; // "UBSP"

/// Initializes the Scratchpad SRAM state block if accessible on hardware.
/// Returns a raw pointer to Scratchpad (or fallback static buffer if unavailable).
pub fn init_scratchpad() -> *mut ScratchpadHotState {
    static mut FALLBACK_HOT: ScratchpadHotState = ScratchpadHotState {
        magic: SCRATCH_MAGIC,
        frame_counter: 0,
        allegrex_us: 0,
        me_render_us: 0,
        vme_audio_us: 0,
        fps_x10: 600,
        jit_blocks_compiled: 0,
        rom_cache_hits: 0,
        rom_cache_misses: 0,
        active_me_backend: 0,
        active_vme_audio: 0,
    };

    // On real PSP hardware (and PPSSPP with scratchpad), 0x0001_0000 is writable 16KB SRAM.
    let ptr = SCRATCHPAD_ADDR as *mut ScratchpadHotState;
    unsafe {
        core::ptr::write_volatile(&raw mut (*ptr).magic, SCRATCH_MAGIC);
        if core::ptr::read_volatile(&raw const (*ptr).magic) == SCRATCH_MAGIC {
            core::ptr::write_volatile(&raw mut (*ptr).frame_counter, 0);
            core::ptr::write_volatile(&raw mut (*ptr).allegrex_us, 0);
            core::ptr::write_volatile(&raw mut (*ptr).me_render_us, 0);
            core::ptr::write_volatile(&raw mut (*ptr).vme_audio_us, 0);
            core::ptr::write_volatile(&raw mut (*ptr).fps_x10, 600);
            return ptr;
        }
    }

    &raw mut FALLBACK_HOT
}
