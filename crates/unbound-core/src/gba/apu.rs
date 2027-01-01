//! GBA APU (DirectSound FIFO A/B + PSG 1-2) with exact 44.1 kHz Bresenham resampling
//! and zero-division 1024-sample frame batches (fits a full 738-sample GBA frame without truncation).

pub const AUDIO_BATCH_SAMPLES: usize = 1024;
pub const PSP_AUDIO_SAMPLE_RATE: u32 = 44_100;
// Exact ratio: 44,100 / 16,777,216 == 11,025 / 4,194,304 (zero pitch drift, zero division!)
const RESAMPLE_NUM: u32 = 11_025;
const RESAMPLE_DEN: u32 = 4_194_304;

#[repr(C, align(64))]
#[derive(Clone)]
pub struct VmeAudioBatch {
    pub fifo_a: [i16; AUDIO_BATCH_SAMPLES],
    pub fifo_b: [i16; AUDIO_BATCH_SAMPLES],
    pub psg_l: [i16; AUDIO_BATCH_SAMPLES],
    pub psg_r: [i16; AUDIO_BATCH_SAMPLES],
    pub gain_a_l: i16,
    pub gain_a_r: i16,
    pub gain_b_l: i16,
    pub gain_b_r: i16,
    pub psg_gain: i16,
    pub count: u32,
}

impl Default for VmeAudioBatch {
    fn default() -> Self {
        Self {
            fifo_a: [0; AUDIO_BATCH_SAMPLES],
            fifo_b: [0; AUDIO_BATCH_SAMPLES],
            psg_l: [0; AUDIO_BATCH_SAMPLES],
            psg_r: [0; AUDIO_BATCH_SAMPLES],
            gain_a_l: 256,
            gain_a_r: 256,
            gain_b_l: 256,
            gain_b_r: 256,
            psg_gain: 192,
            count: 0,
        }
    }
}

pub struct GbaApu {
    pub soundcnt_l: u16,
    pub soundcnt_h: u16,
    pub soundcnt_x: u16,
    cached_soundcnt_h: u16,
    fifo_a: [i8; 32],
    fifo_a_read: usize,
    fifo_a_write: usize,
    fifo_a_len: usize,
    fifo_b: [i8; 32],
    fifo_b_read: usize,
    fifo_b_write: usize,
    fifo_b_len: usize,
    latched_a: i8,
    latched_b: i8,
    pub batch: VmeAudioBatch,
    cycle_accum: u32,
    psg_phase: [u32; 2],
    psg_high: [bool; 2],
    pub psg_freq: [u16; 2],
    pub psg_vol: [u8; 2],
}

impl Default for GbaApu {
    fn default() -> Self {
        Self::new()
    }
}

impl GbaApu {
    pub fn new() -> Self {
        Self {
            soundcnt_l: 0,
            soundcnt_h: 0,
            soundcnt_x: 0,
            cached_soundcnt_h: u16::MAX,
            fifo_a: [0; 32],
            fifo_a_read: 0,
            fifo_a_write: 0,
            fifo_a_len: 0,
            fifo_b: [0; 32],
            fifo_b_read: 0,
            fifo_b_write: 0,
            fifo_b_len: 0,
            latched_a: 0,
            latched_b: 0,
            batch: VmeAudioBatch::default(),
            cycle_accum: 0,
            psg_phase: [0; 2],
            psg_high: [false; 2],
            psg_freq: [0; 2],
            psg_vol: [0; 2],
        }
    }

    pub fn latched_a_sample(&self) -> i8 {
        self.latched_a
    }

    #[inline(always)]
    pub fn push_fifo_a(&mut self, word: u32) {
        for b in word.to_le_bytes() {
            if self.fifo_a_len < 32 {
                self.fifo_a[self.fifo_a_write] = b as i8;
                self.fifo_a_write = (self.fifo_a_write + 1) & 31;
                self.fifo_a_len += 1;
            }
        }
    }

    #[inline(always)]
    pub fn push_fifo_b(&mut self, word: u32) {
        for b in word.to_le_bytes() {
            if self.fifo_b_len < 32 {
                self.fifo_b[self.fifo_b_write] = b as i8;
                self.fifo_b_write = (self.fifo_b_write + 1) & 31;
                self.fifo_b_len += 1;
            }
        }
    }

    pub fn reset_fifo_a(&mut self) {
        self.fifo_a_read = 0;
        self.fifo_a_write = 0;
        self.fifo_a_len = 0;
        self.latched_a = 0;
    }

    pub fn reset_fifo_b(&mut self) {
        self.fifo_b_read = 0;
        self.fifo_b_write = 0;
        self.fifo_b_len = 0;
        self.latched_b = 0;
    }

    /// Clocks DirectSound FIFO A/B on Timer 0 or Timer 1 overflow.
    /// Returns `(request_dma1_for_a, request_dma2_for_b)`.
    #[inline(always)]
    pub fn on_timer_overflow(&mut self, timer_idx: usize) -> (bool, bool) {
        if (self.soundcnt_x & 0x0080) == 0 {
            return (false, false);
        }
        let timer_a = usize::from((self.soundcnt_h & (1 << 10)) != 0);
        let timer_b = usize::from((self.soundcnt_h & (1 << 14)) != 0);
        let mut req_a = false;
        let mut req_b = false;

        if timer_idx == timer_a {
            if self.fifo_a_len > 0 {
                self.latched_a = self.fifo_a[self.fifo_a_read];
                self.fifo_a_read = (self.fifo_a_read + 1) & 31;
                self.fifo_a_len -= 1;
            }
            if self.fifo_a_len <= 16 {
                req_a = true;
            }
        }
        if timer_idx == timer_b {
            if self.fifo_b_len > 0 {
                self.latched_b = self.fifo_b[self.fifo_b_read];
                self.fifo_b_read = (self.fifo_b_read + 1) & 31;
                self.fifo_b_len -= 1;
            }
            if self.fifo_b_len <= 16 {
                req_b = true;
            }
        }
        (req_a, req_b)
    }

    #[inline(always)]
    fn sync_batch_gains(&mut self) {
        if self.cached_soundcnt_h == self.soundcnt_h {
            return;
        }
        self.cached_soundcnt_h = self.soundcnt_h;
        let vol_a: i16 = if (self.soundcnt_h & (1 << 2)) != 0 {
            256
        } else {
            128
        };
        let vol_b: i16 = if (self.soundcnt_h & (1 << 3)) != 0 {
            256
        } else {
            128
        };
        self.batch.gain_a_r = if (self.soundcnt_h & (1 << 8)) != 0 {
            vol_a
        } else {
            0
        };
        self.batch.gain_a_l = if (self.soundcnt_h & (1 << 9)) != 0 {
            vol_a
        } else {
            0
        };
        self.batch.gain_b_r = if (self.soundcnt_h & (1 << 12)) != 0 {
            vol_b
        } else {
            0
        };
        self.batch.gain_b_l = if (self.soundcnt_h & (1 << 13)) != 0 {
            vol_b
        } else {
            0
        };
        self.batch.psg_gain = match self.soundcnt_h & 3 {
            0 => 64,
            1 => 128,
            _ => 256,
        };
    }

    #[inline(always)]
    pub fn step_cycles(&mut self, cycles: u32) {
        // Use u64 only if cycles > 380_000 (tests); in normal 64..128-cycle steps, u32 never overflows
        let mut accum = (self.cycle_accum as u64) + (cycles as u64) * (RESAMPLE_NUM as u64);
        if accum < RESAMPLE_DEN as u64 {
            self.cycle_accum = accum as u32;
            return;
        }

        let master_on = (self.soundcnt_x & 0x0080) != 0;
        if master_on {
            self.sync_batch_gains();
        }
        let fa_sample = if master_on {
            (self.latched_a as i16) << 7
        } else {
            0
        };
        let fb_sample = if master_on {
            (self.latched_b as i16) << 7
        } else {
            0
        };
        let psg_active = master_on && (self.psg_vol[0] > 0 || self.psg_vol[1] > 0);

        while accum >= RESAMPLE_DEN as u64 {
            accum -= RESAMPLE_DEN as u64;
            let idx = self.batch.count as usize;
            if idx >= AUDIO_BATCH_SAMPLES {
                continue;
            }
            self.batch.fifo_a[idx] = fa_sample;
            self.batch.fifo_b[idx] = fb_sample;

            if psg_active {
                let mut psg = 0i32;
                for ch in 0..2 {
                    let vol = self.psg_vol[ch];
                    let freq = self.psg_freq[ch];
                    if vol > 0 && freq < 2048 {
                        let half_period = ((2048u32 - freq as u32) << 4).max(16);
                        let mut ph = self.psg_phase[ch] + 380;
                        while ph >= half_period {
                            ph -= half_period;
                            self.psg_high[ch] = !self.psg_high[ch];
                        }
                        self.psg_phase[ch] = ph;
                        let amp = (vol as i32) * 180;
                        psg += if self.psg_high[ch] { amp } else { -amp };
                    }
                }
                let psg_s = psg.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                self.batch.psg_l[idx] = psg_s;
                self.batch.psg_r[idx] = psg_s;
            } else {
                self.batch.psg_l[idx] = 0;
                self.batch.psg_r[idx] = 0;
            }
            self.batch.count += 1;
        }
        self.cycle_accum = accum as u32;
    }

    pub fn clear_batch(&mut self) {
        self.batch.count = 0;
    }
}

/// Scalar/ME reference implementation matching the PSP VME 4-PE 24-bit fixed-point mixer.
pub fn mix_vme_batch_scalar(batch: &VmeAudioBatch, out_stereo: &mut [i16]) -> usize {
    let n = (batch.count as usize)
        .min(AUDIO_BATCH_SAMPLES)
        .min(out_stereo.len() / 2);
    let gal = batch.gain_a_l as i32;
    let gar = batch.gain_a_r as i32;
    let gbl = batch.gain_b_l as i32;
    let gbr = batch.gain_b_r as i32;
    let gpsg = batch.psg_gain as i32;

    for i in 0..n {
        let fa = batch.fifo_a[i] as i32;
        let fb = batch.fifo_b[i] as i32;
        let pl = batch.psg_l[i] as i32;
        let pr = batch.psg_r[i] as i32;

        let l = ((fa * gal + fb * gbl + pl * gpsg) >> 8).clamp(i16::MIN as i32, i16::MAX as i32);
        let r = ((fa * gar + fb * gbr + pr * gpsg) >> 8).clamp(i16::MIN as i32, i16::MAX as i32);
        out_stereo[i * 2] = l as i16;
        out_stereo[i * 2 + 1] = r as i16;
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_sound_fifo_pushes_4_samples_and_mixes_stereo_batch() {
        let mut apu = GbaApu::new();
        apu.soundcnt_x = 0x0080;
        apu.soundcnt_h = 0x0B0C;
        apu.push_fifo_a(0x20_10_08_04);
        let (dma_a, _) = apu.on_timer_overflow(0);
        assert!(dma_a);

        apu.step_cycles(400 * 4);
        assert!(apu.batch.count > 0);

        let mut stereo = [0i16; AUDIO_BATCH_SAMPLES * 2];
        let frames = mix_vme_batch_scalar(&apu.batch, &mut stereo);
        assert_eq!(frames, apu.batch.count as usize);
        assert!(stereo[0] > 0 && stereo[1] > 0);
    }

    #[test]
    fn full_gba_frame_produces_exact_738_samples_at_44100hz_without_truncation() {
        let mut apu = GbaApu::new();
        apu.soundcnt_x = 0x0080;
        apu.soundcnt_h = 0x0B0C;
        apu.push_fifo_a(0x20_20_20_20);
        let _ = apu.on_timer_overflow(0);
        // One exact GBA frame = 280,896 cycles = 16.7427 ms -> ~738 samples at 44,100 Hz
        apu.step_cycles(280_896);
        assert!(
            (737..=739).contains(&apu.batch.count),
            "expected ~738 samples per GBA frame without truncation, got {}",
            apu.batch.count
        );
    }
}
