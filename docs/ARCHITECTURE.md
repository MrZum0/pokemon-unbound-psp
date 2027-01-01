# Architecture & PSP Hardware Pipelines

## Three-Pipeline PSP Frame Execution Model

```text
Frame N-1  ──▶ [ Graphics Engine (GE) ]     Double-buffered command list A/B,
                                             swizzled PSM_5551 texture in 4MB EDRAM,
                                             64-byte vertical GU_SPRITES blitting

Frame N    ──▶ [ Media Engine (ME) + VME ]  Concurrently rasterizes GBA Modes 0-5 + OAM
                                             into ABGR1555 + swizzles 16x8 tiles;
                                             VME 4-PE CGRA mixes 512-sample audio batch

Frame N+1  ──▶ [ Allegrex CPU + VFPU + SRAM ] Executes ARM7TDMI + MIPS JIT dynarec,
                                             ticks DMA/Timers/RTC/Flash1M, captures
                                             dirty 4KB VRAM pages via VFPU lv.q/sv.q
```

## Memory Layout

### PSP-2000 / 3000 / Go / Street (64 MB Main RAM + 4 MB EDRAM)
- `PARAM.SFO` sets `MEMSIZE = 1`, unlocking ~52 MB of user RAM.
- The full 32 MB patched Pokémon Unbound ROM from `UNBOUND.PAK` loads straight into main RAM (`RomBacking::InMemory`), eliminating Memory Stick read stalls.
- Kernel-mode `sceGeEdramSetSize(0x400000)` (`NID 0xD8633888` in `sceGe_driver`, crediting mcidclan) unlocks 4 MB EDRAM:
  - `0x000000..0x040000`: Swizzled GBA front texture (`512×256` `PSM_5551`, 256 KB)
  - `0x00040000..0x00080000`: Swizzled GBA back texture (`512×256` `PSM_5551`, 256 KB)
  - `0x00200000..0x00288000`: GE Draw Buffer 0 (`512×272` `PSM_8888`, 544 KB)
  - `0x00288000..0x00310000`: GE Draw Buffer 1 (`512×272` `PSM_8888`, 544 KB)
  - `0x00310000..0x00354000`: Depth Buffer (`512×272` `PSM_4444`, 272 KB)

### PSP-1000 (32 MB Main RAM + 2 MB EDRAM)
- Automatically detects lower free RAM via `sceKernelMaxFreeMemSize()` and activates `RomBacking::PagedCache` (512 × 16 KB = 8 MB LRU page cache streaming from 64-byte-aligned `UNBOUND.PAK`).
- Keeps draw, display, depth, and ping-pong textures cleanly packed within 2 MB EDRAM (`0x000000..0x1E0000`).

## `UNBOUND.PAK` Binary Format

All payload sections are aligned to 64-byte Sony PSP CPU cache lines:
- `0x00..0x80`: 128-byte header (`UBPK`, version 1, feature flags, ROM size & CRC32, block-hint count & offset, ROM offset, title, game code, embedded default `RuntimeConfig`, header CRC32).
- `hints_offset`: Sorted `(addr: u32, flags: u32)` array of statically analyzed ARM/Thumb entry points & hot `BL` call targets for O(log N) dynarec lookup on boot.
- `rom_offset`: Patched 32 MB Pokémon Unbound GBA ROM image.

## Save Files & Hardware RTC

- Saves are stored as standard 128 KB GBA Flash1M images at `saves/slot1.sav`, `saves/slot2.sav`, and `saves/slot3.sav` — directly portable with mGBA and GBA flash carts.
- Writes use atomic `slotN.sav.tmp` → delete `slotN.sav.bak` → rename `slotN.sav` to `slotN.sav.bak` → rename `slotN.sav.tmp` to `slotN.sav` because PSP `sceIoRename` does not overwrite existing destinations.
- PSP hardware wall-clock time (`psp::rtc::Tick::now()`) is synced every 30 frames into the emulated Seiko S-3511A 3-wire GPIO RTC (`0x080000C4..0x080000C8`).
