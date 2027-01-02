# Pokémon Unbound PSP (`pokemon-unbound-psp`)

> [!IMPORTANT]
> **AI-Assisted Creation Disclaimer:** AI was used extensively in the creation of this project—including its architecture, cross-platform Rust GUI/CLI builder, `no_std` GBA hardware core, MIPS Allegrex dynamic recompiler, and native Sony PSP kernel-mode hardware pipelines. AI-written low-level hardware code can contain bugs; please review the code and test carefully on custom-firmware PSP hardware before relying on it.

> [!NOTE]
> **No Game Files Included:** This repository contains **zero** Pokémon ROMs, **zero** Pokémon Unbound patches, **zero** Nintendo GBA BIOS files, and **zero** copyrighted artwork. Bring your own legally dumped **Pokémon FireRed (USA) v1.0 (Squirrels / #1636)** `.gba` ROM and official **Pokémon Unbound** `.ups` patch.

A cross-platform desktop GUI & CLI builder (**macOS, Windows, and Linux**) and **native Rust Sony PSP runtime** (built on [`AndrewAltimit/rust-psp`](https://github.com/AndrewAltimit/rust-psp)) that transforms your Pokémon FireRed ROM + Pokémon Unbound `.ups` patch into a standalone, XMB-ready Sony PSP game taking full advantage of the PSP's hardware pipelines.

---

## Why This Architecture?

[`JustKidding23/Pokemon-FireRed-PSP`](https://github.com/JustKidding23/Pokemon-FireRed-PSP) inspired the standalone XMB experience here (direct-boot `EBOOT.PBP`, custom XMB artwork, wide-view display, 3 save slots, hold-`□` turbo, `♪` settings overlay, zero emulator menus).

However, vanilla FireRed has an open-source C decompilation (`pret/pokefirered`), whereas **Pokémon Unbound is closed-source**—distributed only as a `.ups` binary patch over FireRed 1.0 (Squirrels) producing a 32 MB ARM7TDMI ROM built on Skeli's CFRU/DPE engine. To run Pokémon Unbound natively as a dedicated, high-performance PSP XMB title without relying on external emulators or WSL:

1. **Cross-Platform Desktop GUI & CLI (`unbound-psp-builder`)** patches FireRed + Unbound (`.ups` or `.zip`), verifies all 3 UPS CRC32 checksums, runs a static ARM7TDMI/Thumb basic-block analyzer to pre-seed dynarec jump hints, generates Borrius-themed XMB artwork (`ICON0.PNG` & `PIC1.PNG`), encodes `PARAM.SFO` (`MEMSIZE=1`), and packs a standalone `PSP/GAME/UNBOUND_PSP/` folder (`EBOOT.PBP` + 64-byte cache-aligned `UNBOUND.PAK` + `settings.bin` + `saves/`).
2. **Native Kernel-Mode Rust PSP Runtime (`psp-runtime`)** executes Pokémon Unbound directly on the PSP using a **three-pipeline hardware design** guided by [TheMrIron2's PSP Survival Guide](https://themriron2.github.io/psp-survival-guide/optimisation.html) and [mcidclan's Media Engine / VME / 4MB EDRAM research](https://github.com/mcidclan/psp-media-engine-mist).

---

## PSP Hardware Optimizations Implemented

Following the PSP Survival Guide's **"three active pipelines"** rule (*Allegrex CPU + VFPU*, *Media Engine + VME*, and *Graphics Engine GE*):

| PSP Hardware Feature | How `pokemon-unbound-psp` Uses It |
|---|---|
| **Media Engine (Second 333 MHz MIPS Core)** | True double-buffered 1-frame overlapped dual-core pipeline via a tiny `91 KB` companion Kernel PRX (`unbound_me.prx`, loaded via `KUBridge` while keeping `EBOOT.PBP` in User Partition 2 for full 52 MB RAM): while Allegrex runs GBA Frame `N+1` CPU, the Media Engine concurrently renders 100% of GBA Frame `N` (Modes 0–5, OAM sprites, windows, blending, Smart Wide 282×160) straight into uncached EDRAM + mixes audio, with idle bus backoff and a 150 ms watchdog. Automatically detects PPSSPP (`kemulator:`) and falls back cleanly to single-core Allegrex. |
| **Virtual Mobile Engine (VME)** | Batched 1024-sample GBA DirectSound A/B + PSG (512 Hz length/envelope/noise) audio mixing routed through the VME 4-PE 24-bit CGRA datapath (`0x44000000` / `0x44020000` / `0x440F8000`) on the Media Engine, with pure 32-bit `u32` Bresenham resampling and bit-exact scalar fallback. |
| **4 MB EDRAM Unlock (PSP-2000+)** | Companion kernel PRX (`unbound_me.prx`) invokes `sceGeEdramSetSize(0x400000)` (NID `0xD8633888` in `sceGe_driver`, credited to mcidclan, MIT) before GE init, placing double 16-bit framebuffers in the upper 2 MB bank and double-buffered textures in the lower 2 MB bank. Cleanly falls back to 2 MB on PSP-1000 / PPSSPP. |
| **64 MB RAM Unlock (`MEMSIZE=1`)** | Sets and CI-verifies `MEMSIZE=1` in `PARAM.SFO` on BOTH desktop-packed and standalone `EBOOT.PBP` builds so PSP-2000+ / PPSSPP loads the **entire 32 MB Pokémon Unbound ROM into RAM** with zero Memory Stick hitching. On PSP-1000 (32 MB RAM), automatically switches to an adaptive single-slab LRU ROM page cache. |
| **GE Double-Buffered Command Lists & 16-bit `PSM_5551` Direct EDRAM** | Ping-pongs two 16 KB GE display lists and two EDRAM texture buffers into native 16-bit `PSM_5551` draw/display buffers (halving EDRAM bandwidth while matching GBA BGR555 bit-for-bit). Scanlines stream straight from 16 KB Scratchpad SRAM (or ME cached KSEG0 scratch) into uncached EDRAM (`0x44000000`) via VFPU quad-word bursts / 4-word unrolled MIPS stores, then blit as 10-byte 32-pixel vertical `GU_SPRITES` strips. |
| **gpSP-Class Chained MIPS Allegrex JIT (2 MB Cache + Shared Stubs)** | Translates GBA Thumb (Formats 1–16, 18–19 including variable shifts & `ADD/MOV pc` switch tables) AND ARM32 (`DataProc`, `MUL`/`MLA`, `UMULL`/`SMULL`/`UMLAL`/`SMLAL`, `LDR`/`STR`/`LDRH`/`STRH`/`LDRSB`/`LDRSH`, `LDM`/`STM`, `B`/`BL`/`BX` covering `SoundMainRAM`) across 32 MB ROM + IWRAM into a **2 MB MIPS R4000 code cache** (`16,384`-entry LUT). Uses 8 shared out-of-line memory stubs (`$s4..$s7`, `$fp`) covering IWRAM, EWRAM, ROM, VRAM (with mirror & dirty-page tracking), PRAM, and OAM (shrinking every memory op from 42 words → 4–5 words), persistent `$t0..$t7`/`$a3` block-to-block chaining, 1 KB IWRAM SMC masks, and exact timer-jump halts. |
| **4-Word Unrolled MIPS `fast_mem` + VFPU `lv.q`/`sv.q`** | Bypasses `rust-psp`'s byte-by-byte C runtime `memset`/`memcpy` with 4-word unrolled MIPS `sw`/`lw` inline assembly loops (9–13× faster on PSP across PPU scanline clears, `DMA3` bulk copies/fills, and ME VRAM snapshots) plus Allegrex VFPU quad-word transfers into uncached EDRAM. |
| **Selectable Frame Pacing (`Auto 60→20` / `30` / `20 FPS`) & Perf HUD** | Defaults to adaptive 60→20 FPS pacing (full 60 FPS whenever within budget, smoothly skipping up to 2 PPU frames on heavy scenes so gameplay speed & audio stay 100% real-time), plus selectable `Steady 30 FPS` and `Perf 20 FPS` modes and a live per-stage profiler (`CPU ms / PPU ms / GE ms / JIT % / Wraps / ME / RAM`) inside `SELECT + △`. |
| **16 KB Scratchpad SRAM (`0x00010000`)** | Accesses SRAM directly at `0x00010000` (avoiding the historical invalid `THREAD_ATTR_SCRATCH_SRAM` PSPSDK bug) to host both hot per-frame telemetry (`0x00010000`) and the entire ~9.1 KB `PpuScratch` compositing workspace (`0x00010040`), eliminating Allegrex 16 KB D-Cache thrashing. |
| **Single-Precision Only & 222 MHz Profiling Mode** | Zero `f64` math in the PSP runtime (avoiding Allegrex software double-precision stalls). Includes a 222 MHz clock mode in the in-game overlay for battery life and memory-pressure profiling alongside 266 MHz and 333 MHz modes. |
| **Native PSP Button Prompts (`✕` / `○`)** | Automatically locates FireRed/Unbound's `gKeypadIconTiles` 4bpp sheet in the patched ROM and replaces GBA `A` and `B` button icons with original GBA-style Sony PSP `✕` and `○` icons, rewrites safe same-length Gen 3 text prompts (`"A Button"` → `[✕]Button`, `"B Button"` → `[○]Button`, `"Press A/B"`, `"Hold B"`), and dynamically swaps `✕`/`○` icons live in RAM when toggling Swap `✕`/`○` in the PSP settings overlay. |
| **Native Standalone PSP Polish** | Hardware PSP RTC mapped to GBA Seiko S-3511A GPIO RTC (essential for Unbound's day/night cycle & daily events), 3 standard 128 KB `.sav` slots with atomic `.tmp` → `.bak` → `.sav` rotation, hold-`□` Turbo (2×/3×, tempo-safe), `♪` / `SELECT+△` Settings Overlay, and original procedural Borrius XMB artwork. |

---

## Controls on PSP

| PSP Input | Action |
|---|---|
| `✕`, `○` | GBA `A`, `B` (swappable in settings) |
| D-Pad or Analog Stick | GBA D-Pad |
| `L`, `R`, `START`, `SELECT` | GBA `L`, `R`, `Start`, `Select` |
| Hold `□` | Turbo speed (`2×` or `3×`, keeps music tempo normal) |
| `♪` (Note) or `SELECT + △` | In-game Settings & Hardware Telemetry Overlay |
| `HOME` | Return to PSP XMB |

---

## Quick Start

### 0. Download Ready-to-Run Apps (macOS, Windows, Linux)

Download the prebuilt desktop application for your OS from the **[GitHub Releases](https://github.com/MrZum0/pokemon-unbound-psp/releases/latest)** page—every release app already embeds the compiled native Sony PSP runtime (`EBOOT.PBP`), so no Rust toolchain or WSL is required:

- **macOS (Apple Silicon & Intel Universal):** `Pokemon-Unbound-PSP-Builder-macOS-Universal.dmg` (or `.zip`)
- **Windows (64-bit):** `Pokemon-Unbound-PSP-Builder-Windows-x86_64.exe` (or `.zip`)
- **Linux (64-bit):** `Pokemon-Unbound-PSP-Builder-Linux-x86_64.AppImage` (or `.tar.gz`)

### 1. Run the Desktop GUI from Source (macOS, Windows, Linux)

```bash
cargo run --release -p unbound-psp-builder
```

1. Drag and drop your clean **Pokémon FireRed 1.0 (USA, Squirrels)** `.gba` ROM (SHA-1 `41cb23d8dccc8ebd7c649cd8fbb58eeace6e2fdc`) and your **Pokémon Unbound** `.ups` patch (or `.zip` archive).
2. Configure PSP hardware acceleration, display mode, and optional custom `ICON0.PNG` / `PIC1.PNG` artwork.
3. Choose either **Compile Rust PSP runtime with `cargo-psp`** or **Pack with prebuilt `EBOOT.PBP` / `DATA.PSP`** (from GitHub Releases).
4. Click **Build Native PSP Port**, then either click **Copy to PSP Memory Stick** (preserves existing `saves/`) or copy `out/PSP/GAME/UNBOUND_PSP/` to `ms0:/PSP/GAME/UNBOUND_PSP/`.

### 2. CLI Usage

```bash
# Inspect and verify a ROM or UPS patch
cargo run --release -p unbound-psp-builder -- inspect path/to/FireRed.gba
cargo run --release -p unbound-psp-builder -- inspect path/to/Unbound.ups

# Build using cargo-psp (compiles psp-runtime from source)
cargo run --release -p unbound-psp-builder -- build \
  --rom path/to/FireRed_1.0_Squirrels.gba \
  --patch path/to/Pokemon_Unbound.ups \
  --out ./out

# Or package in <2 seconds with a prebuilt runtime EBOOT.PBP / DATA.PSP
cargo run --release -p unbound-psp-builder -- build \
  --rom path/to/FireRed_1.0_Squirrels.gba \
  --patch path/to/Pokemon_Unbound.zip \
  --prebuilt-runtime path/to/runtime_EBOOT.PBP \
  --out ./out
```

### 3. Compiling `psp-runtime/` Directly (`mipsel-sony-psp`)

Follow [`AndrewAltimit/rust-psp`](https://github.com/AndrewAltimit/rust-psp)'s pinned toolchain:

```bash
# 1. Install pinned nightly + rust-src (matches psp-runtime/rust-toolchain.toml)
rustup toolchain install nightly-2026-04-13 --component rust-src

# 2. Install cargo-psp + prxgen + mksfo + pack-pbp from AndrewAltimit/rust-psp
cargo install --git https://github.com/AndrewAltimit/rust-psp --tag v1.1.2 cargo-psp --locked

# 3. Compile the native kernel-mode PSP EBOOT.PBP
cd psp-runtime
cargo psp --release
# Output: psp-runtime/target/mipsel-sony-psp/release/EBOOT.PBP
```

> **CFW Requirement:** Running kernel-mode features (4 MB EDRAM unlock, Media Engine MIST/ME-Core, VME DSP, `♪` button) requires Custom Firmware (such as **ARK-4**, **PRO-C**, or **ME** on 6.60/6.61). On PPSSPP, custom ME/VME hardware registers are not emulated, so the runtime detects this automatically and falls back cleanly to single-core Allegrex rendering.

---

## Repository Structure

```text
pokemon-unbound-psp/
├── crates/
│   ├── unbound-core/        # no_std GBA core (ARM7TDMI, MIPS JIT, PPU+swizzler, APU, Flash1M, S-3511A RTC, BIOS HLE, UNBOUND.PAK)
│   ├── unbound-patcher/     # FireRed 1.0 Squirrels validator, spec-compliant UPS1 patcher, ZIP extractor, ARM/Thumb block analyzer
│   ├── psp-pack/            # Pure-Rust PARAM.SFO (MEMSIZE=1), EBOOT.PBP packer/parser, Borrius XMB art generator, USB PSP deployer
│   └── unbound-psp-builder/ # Cross-platform eframe/egui desktop GUI + clap CLI (macOS, Windows, Linux)
├── psp-runtime/             # Native mipsel-sony-psp user-mode runtime (AndrewAltimit/rust-psp v1.1.2)
├── psp-me-prx/              # Companion kernel PRX (unbound_me.prx) booting the 333 MHz Media Engine + 4 MB EDRAM unlock
├── docs/
│   └── ARCHITECTURE.md      # Detailed hardware pipeline & memory layout documentation
└── .github/workflows/       # Cross-platform CI (macOS/Windows/Linux + real PSP EBOOT build) and Release workflows
```

---

## Credits & Acknowledgments

- **[mcidclan (m-c/d, m-cid)](https://github.com/mcidclan)** (MIT License) — PSP Media Engine Custom Core (`me-core-mapper`, `vme-lib`, `dmacplus`), PSP Media Engine MIST (`psp-media-engine-mist`), and 4 MB EDRAM unlock (`edram-0x400000`).
- **[AndrewAltimit](https://github.com/AndrewAltimit/rust-psp) & [overdrivenpotato](https://github.com/overdrivenpotato/rust-psp)** (MIT License) — Modernized `rust-psp` SDK with Rust 2024 edition, kernel mode, `psp::me`, `psp::hw`, `psp::hook`, `psp::vfpu_asm!`, and `cargo-psp`.
- **[TheMrIron2 (Daniel Welch)](https://themriron2.github.io/psp-survival-guide/optimisation.html)** — *PSP Survival Guide (Optimisation)* documenting the three-pipeline model, ME/VME batching, 4 MB EDRAM, VFPU memcpy, 16 KB Scratchpad SRAM, I-Cache locality, swizzled textures, double-buffered GE lists, and 222 MHz profiling.
- **[JustKidding23](https://github.com/JustKidding23/Pokemon-FireRed-PSP)** — Standalone PSP XMB UX, wide-view, 3-save-slot atomic rotation, turbo, and settings menu inspiration.
- **[ShoshinFauteux (GBAdhoc)](https://gbadhoc.rayquaza.ca/docs/media-engine-renderer/)** — Direct uncached-EDRAM linear scanline rendering (ADR-0034) and dual-core PSP Media Engine GBA PPU architecture.
- **[Exophase (`gpSP` / `libretro/gpsp`)](https://github.com/libretro/gpsp)** — MIPS Allegrex register-cached Thumb JIT design, fast-memory inline paths, and idle-loop elimination concepts.
- **Skeli & the Pokémon Unbound Team** — Creators of Pokémon Unbound and the Complete FireRed Upgrade (CFRU).

---

## License

Released under the **MIT License** — see [`LICENSE`](LICENSE). Not affiliated with or endorsed by Nintendo, Game Freak, The Pokémon Company, or Sony.
