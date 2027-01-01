//! Dedicated PSP Background Audio Thread with Lock-Free SPSC Stereo Ring Buffer.
//!
//! Decouples GBA frame execution from `sceAudioOutputBlocking` so the main emulation loop
//! never stalls waiting for the PSP audio hardware, zero samples are truncated from each
//! ~738-sample GBA frame, and any momentary underrun ramps smoothly to silence without pops.

use core::ffi::c_void;
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use psp::audio::{AudioChannel, AudioFormat};
use psp::sys::{self, AUDIO_VOLUME_MAX, ThreadAttributes};

/// PSP hardware output chunk size (512 stereo frames = 11.6 ms at 44.1 kHz).
pub const PSP_AUDIO_CHUNK_FRAMES: usize = 512;
/// Ring capacity in stereo frames (4096 frames = 92.8 ms; power of 2 for bitmask wrap).
const RING_FRAMES: usize = 4096;
const RING_MASK: usize = RING_FRAMES - 1;
/// Soft latency cap (~3.5 GBA frames = 58 ms) so turbo/fast frames never build runaway audio lag.
const MAX_QUEUED_FRAMES: usize = 2560;

struct AudioRing {
    // Interleaved stereo L,R samples: 4096 * 2 = 8192 i16s = 16 KB
    buf: [i16; RING_FRAMES * 2],
    read_pos: AtomicUsize,
    write_pos: AtomicUsize,
    running: AtomicBool,
}

static mut AUDIO_RING: AudioRing = AudioRing {
    buf: [0; RING_FRAMES * 2],
    read_pos: AtomicUsize::new(0),
    write_pos: AtomicUsize::new(0),
    running: AtomicBool::new(false),
};

unsafe extern "C" fn audio_thread_entry(_args: usize, _argp: *mut c_void) -> i32 {
    let ch = match AudioChannel::reserve(PSP_AUDIO_CHUNK_FRAMES as i32, AudioFormat::Stereo) {
        Ok(c) => c,
        Err(_) => return -1,
    };

    let mut out = [0i16; PSP_AUDIO_CHUNK_FRAMES * 2];
    let mut last_l: i32 = 0;
    let mut last_r: i32 = 0;

    while unsafe { (*(&raw const AUDIO_RING)).running.load(Ordering::Acquire) } {
        let r = unsafe { (*(&raw const AUDIO_RING)).read_pos.load(Ordering::Relaxed) };
        let w = unsafe { (*(&raw const AUDIO_RING)).write_pos.load(Ordering::Acquire) };
        let avail = w.wrapping_sub(r);

        if avail >= PSP_AUDIO_CHUNK_FRAMES {
            for i in 0..PSP_AUDIO_CHUNK_FRAMES {
                let slot = ((r + i) & RING_MASK) * 2;
                let (l, r_s) = unsafe {
                    let base = (*(&raw const AUDIO_RING)).buf.as_ptr().add(slot);
                    (ptr::read_volatile(base), ptr::read_volatile(base.add(1)))
                };
                out[i * 2] = l;
                out[i * 2 + 1] = r_s;
            }
            last_l = out[(PSP_AUDIO_CHUNK_FRAMES - 1) * 2] as i32;
            last_r = out[(PSP_AUDIO_CHUNK_FRAMES - 1) * 2 + 1] as i32;
            unsafe {
                (*(&raw const AUDIO_RING))
                    .read_pos
                    .store(r.wrapping_add(PSP_AUDIO_CHUNK_FRAMES), Ordering::Release);
            }
        } else {
            // Drain whatever is ready, then smoothly decay to zero (anti-pop underrun fade)
            for i in 0..avail {
                let slot = ((r + i) & RING_MASK) * 2;
                let (l, r_s) = unsafe {
                    let base = (*(&raw const AUDIO_RING)).buf.as_ptr().add(slot);
                    (ptr::read_volatile(base), ptr::read_volatile(base.add(1)))
                };
                out[i * 2] = l;
                out[i * 2 + 1] = r_s;
                last_l = l as i32;
                last_r = r_s as i32;
            }
            if avail > 0 {
                unsafe {
                    (*(&raw const AUDIO_RING))
                        .read_pos
                        .store(r.wrapping_add(avail), Ordering::Release);
                }
            }
            for i in avail..PSP_AUDIO_CHUNK_FRAMES {
                last_l = (last_l * 15) >> 4;
                last_r = (last_r * 15) >> 4;
                out[i * 2] = last_l as i16;
                out[i * 2 + 1] = last_r as i16;
            }
        }

        if ch.output_blocking(AUDIO_VOLUME_MAX as i32, &out).is_err() {
            unsafe {
                sys::sceKernelDelayThread(10_000);
            }
        }
    }

    0
}

pub struct PspAudioEngine {
    started: bool,
}

impl PspAudioEngine {
    pub fn start() -> Self {
        unsafe {
            let ring = &raw mut AUDIO_RING;
            (*ring).read_pos.store(0, Ordering::Relaxed);
            (*ring).write_pos.store(0, Ordering::Relaxed);
            (*ring).running.store(true, Ordering::Release);

            let thid = sys::sceKernelCreateThread(
                b"unbound_audio\0".as_ptr(),
                audio_thread_entry,
                18,        // Higher priority than main thread (32) so audio never starves
                16 * 1024, // 16 KB stack
                ThreadAttributes::USER,
                ptr::null_mut(),
            );
            if thid.0 >= 0 {
                let started = sys::sceKernelStartThread(thid, 0, ptr::null_mut()) >= 0;
                return Self { started };
            }
            (*ring).running.store(false, Ordering::Release);
        }
        Self { started: false }
    }

    /// Non-blocking push of interleaved stereo samples (`L, R, L, R, ...`) into the ring buffer.
    pub fn push_stereo(&self, stereo: &[i16]) {
        if !self.started || stereo.len() < 2 {
            return;
        }
        let frames = stereo.len() / 2;
        let w = unsafe { (*(&raw const AUDIO_RING)).write_pos.load(Ordering::Relaxed) };
        let r = unsafe { (*(&raw const AUDIO_RING)).read_pos.load(Ordering::Acquire) };
        let queued = w.wrapping_sub(r);
        if queued >= MAX_QUEUED_FRAMES {
            // Latency cap reached (e.g. during Turbo) — drop newest excess smoothly
            return;
        }
        let free = (RING_FRAMES - 1).saturating_sub(queued);
        let to_write = frames.min(free);
        if to_write == 0 {
            return;
        }

        for i in 0..to_write {
            let slot = ((w + i) & RING_MASK) * 2;
            unsafe {
                let base = (*(&raw mut AUDIO_RING)).buf.as_mut_ptr().add(slot);
                ptr::write_volatile(base, stereo[i * 2]);
                ptr::write_volatile(base.add(1), stereo[i * 2 + 1]);
            }
        }
        unsafe {
            (*(&raw const AUDIO_RING))
                .write_pos
                .store(w.wrapping_add(to_write), Ordering::Release);
        }
    }

    /// Clears queued audio (called when opening the pause/settings menu).
    pub fn clear(&self) {
        if !self.started {
            return;
        }
        let w = unsafe { (*(&raw const AUDIO_RING)).write_pos.load(Ordering::Relaxed) };
        unsafe {
            (*(&raw const AUDIO_RING))
                .read_pos
                .store(w, Ordering::Release);
        }
    }
}

impl Drop for PspAudioEngine {
    fn drop(&mut self) {
        if self.started {
            unsafe {
                (*(&raw const AUDIO_RING))
                    .running
                    .store(false, Ordering::Release);
            }
        }
    }
}
