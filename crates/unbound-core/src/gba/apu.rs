//! GBA APU (DirectSound FIFO A/B + PSG Square 1–2 & Noise 4 with 512 Hz envelope/length
//! sequencer and L/R panning) with exact 44.1 kHz Bresenham resampling and zero-division
//! 1024-sample frame batches (fits a full ~738-sample GBA frame without truncation).

pub const AUDIO_BATCH_SAMPLES: usize = 1024;
pub const PSP_AUDIO_SAMPLE_RATE: u32 = 44_100;
// Exact ratio: 44,100 / 16,777,216 == 11,025 / 4,194,304 (zero pitch drift, zero division!)
const RESAMPLE_NUM: u32 = 11_025;
const RESAMPLE_DEN: u32 = 4_194_304;
// 512 Hz PSG frame sequencer period = 16,777,216 / 512 = 32,768 GBA cycles
const FRAME_SEQ_PERIOD: u32 = 32_768;

const DUTY_TABLE: [[u8; 8]; 4] = [
    [0, 0, 0, 0, 0, 0, 0, 1], // 12.5%
    [1, 0, 0, 0, 0, 0, 0, 1], // 25%
    [1, 0, 0, 0, 0, 1, 1, 1], // 50%
    [0, 1, 1, 1, 1, 1, 1, 0], // 75%
];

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

#[derive(Clone, Copy, Default)]
struct PsgSquare {
    enabled: bool,
    dac_on: bool,
    duty: u8,
    duty_step: u8,
    length: u16,
    length_en: bool,
    init_vol: u8,
    vol: u8,
    env_inc: bool,
    env_period: u8,
    env_timer: u8,
    freq: u16,
    phase: u32,
}

impl PsgSquare {
    fn write_cnt_h(&mut self, val: u16) {
        self.length = 64 - (val & 0x3F);
        self.duty = ((val >> 6) & 3) as u8;
        self.env_period = ((val >> 8) & 7) as u8;
        self.env_inc = (val & (1 << 11)) != 0;
        self.init_vol = ((val >> 12) & 0xF) as u8;
        self.dac_on = (val & 0xF800) != 0;
        if !self.dac_on {
            self.enabled = false;
            self.vol = 0;
        }
    }

    fn write_cnt_x(&mut self, val: u16) {
        self.freq = val & 0x07FF;
        self.length_en = (val & (1 << 14)) != 0;
        if (val & (1 << 15)) != 0 {
            if self.length == 0 {
                self.length = 64;
            }
            self.vol = self.init_vol;
            self.env_timer = self.env_period;
            self.phase = 0;
            self.enabled = self.dac_on;
        }
    }

    #[inline(always)]
    fn tick_length(&mut self) {
        if self.length_en && self.length > 0 {
            self.length -= 1;
            if self.length == 0 {
                self.enabled = false;
            }
        }
    }

    #[inline(always)]
    fn tick_envelope(&mut self) {
        if !self.enabled || self.env_period == 0 {
            return;
        }
        if self.env_timer > 0 {
            self.env_timer -= 1;
        }
        if self.env_timer == 0 {
            self.env_timer = self.env_period;
            if self.env_inc {
                if self.vol < 15 {
                    self.vol += 1;
                }
            } else if self.vol > 0 {
                self.vol -= 1;
            }
        }
    }

    #[inline(always)]
    fn next_sample(&mut self) -> i32 {
        if !self.enabled || self.vol == 0 || self.freq >= 2048 {
            return 0;
        }
        // Step period at 16.78 MHz for 1/8 duty step: (2048 - freq) * 16; one 44.1kHz tick = ~380 cyc
        let step_cyc = ((2048u32 - self.freq as u32) << 4).max(16);
        let mut ph = self.phase + 380;
        while ph >= step_cyc {
            ph -= step_cyc;
            self.duty_step = (self.duty_step + 1) & 7;
        }
        self.phase = ph;
        let amp = (self.vol as i32) * 120;
        if DUTY_TABLE[self.duty as usize][self.duty_step as usize] != 0 {
            amp
        } else {
            -amp
        }
    }
}

#[derive(Clone, Copy)]
struct PsgNoise {
    enabled: bool,
    dac_on: bool,
    length: u16,
    length_en: bool,
    init_vol: u8,
    vol: u8,
    env_inc: bool,
    env_period: u8,
    env_timer: u8,
    width_7bit: bool,
    period_cyc: u32,
    phase: u32,
    lfsr: u16,
}

impl Default for PsgNoise {
    fn default() -> Self {
        Self {
            enabled: false,
            dac_on: false,
            length: 0,
            length_en: false,
            init_vol: 0,
            vol: 0,
            env_inc: false,
            env_period: 0,
            env_timer: 0,
            width_7bit: false,
            period_cyc: 128,
            phase: 0,
            lfsr: 0x7FFF,
        }
    }
}

impl PsgNoise {
    fn write_cnt_l(&mut self, val: u16) {
        self.length = 64 - (val & 0x3F);
        self.env_period = ((val >> 8) & 7) as u8;
        self.env_inc = (val & (1 << 11)) != 0;
        self.init_vol = ((val >> 12) & 0xF) as u8;
        self.dac_on = (val & 0xF800) != 0;
        if !self.dac_on {
            self.enabled = false;
            self.vol = 0;
        }
    }

    fn write_cnt_h(&mut self, val: u16) {
        let r = (val & 7) as u32;
        let s = ((val >> 4) & 0xF) as u32;
        self.width_7bit = (val & (1 << 3)) != 0;
        let base = if r == 0 { 16 } else { r * 32 };
        self.period_cyc = (base << s.min(13)).max(32);
        self.length_en = (val & (1 << 14)) != 0;
        if (val & (1 << 15)) != 0 {
            if self.length == 0 {
                self.length = 64;
            }
            self.vol = self.init_vol;
            self.env_timer = self.env_period;
            self.lfsr = 0x7FFF;
            self.phase = 0;
            self.enabled = self.dac_on;
        }
    }

    #[inline(always)]
    fn tick_length(&mut self) {
        if self.length_en && self.length > 0 {
            self.length -= 1;
            if self.length == 0 {
                self.enabled = false;
            }
        }
    }

    #[inline(always)]
    fn tick_envelope(&mut self) {
        if !self.enabled || self.env_period == 0 {
            return;
        }
        if self.env_timer > 0 {
            self.env_timer -= 1;
        }
        if self.env_timer == 0 {
            self.env_timer = self.env_period;
            if self.env_inc {
                if self.vol < 15 {
                    self.vol += 1;
                }
            } else if self.vol > 0 {
                self.vol -= 1;
            }
        }
    }

    #[inline(always)]
    fn next_sample(&mut self) -> i32 {
        if !self.enabled || self.vol == 0 {
            return 0;
        }
        let mut ph = self.phase + 380;
        let per = self.period_cyc;
        let mut ticks = 0u32;
        while ph >= per && ticks < 8 {
            ph -= per;
            ticks += 1;
            let xor_bit = (self.lfsr ^ (self.lfsr >> 1)) & 1;
            self.lfsr = (self.lfsr >> 1) | (xor_bit << 14);
            if self.width_7bit {
                self.lfsr = (self.lfsr & !(1 << 6)) | (xor_bit << 6);
            }
        }
        if ph >= per {
            ph %= per;
        }
        self.phase = ph;
        let amp = (self.vol as i32) * 110;
        if (self.lfsr & 1) == 0 { amp } else { -amp }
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
    frame_seq_accum: u32,
    frame_seq_step: u8,
    sq: [PsgSquare; 2],
    noise: PsgNoise,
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
            frame_seq_accum: 0,
            frame_seq_step: 0,
            sq: [PsgSquare::default(); 2],
            noise: PsgNoise::default(),
        }
    }

    pub fn latched_a_sample(&self) -> i8 {
        self.latched_a
    }

    pub fn write_sq_cnt_h(&mut self, ch: usize, val: u16) {
        self.sq[ch].write_cnt_h(val);
    }

    pub fn write_sq_cnt_x(&mut self, ch: usize, val: u16) {
        self.sq[ch].write_cnt_x(val);
    }

    pub fn write_noise_cnt_l(&mut self, val: u16) {
        self.noise.write_cnt_l(val);
    }

    pub fn write_noise_cnt_h(&mut self, val: u16) {
        self.noise.write_cnt_h(val);
    }

    pub fn soundcnt_x_with_status(&self) -> u16 {
        let mut s = self.soundcnt_x & 0x0080;
        if s != 0 {
            if self.sq[0].enabled {
                s |= 1 << 0;
            }
            if self.sq[1].enabled {
                s |= 1 << 1;
            }
            if self.noise.enabled {
                s |= 1 << 3;
            }
        }
        s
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
    fn tick_frame_sequencer(&mut self) {
        let step = self.frame_seq_step;
        if (step & 1) == 0 {
            self.sq[0].tick_length();
            self.sq[1].tick_length();
            self.noise.tick_length();
        }
        if step == 7 {
            self.sq[0].tick_envelope();
            self.sq[1].tick_envelope();
            self.noise.tick_envelope();
        }
        self.frame_seq_step = (step + 1) & 7;
    }

    #[inline(always)]
    pub fn step_cycles(&mut self, cycles: u32) {
        let master_on = (self.soundcnt_x & 0x0080) != 0;
        let psg_any = master_on && (self.sq[0].enabled || self.sq[1].enabled || self.noise.enabled);
        if psg_any {
            self.frame_seq_accum = self.frame_seq_accum.wrapping_add(cycles);
            while self.frame_seq_accum >= FRAME_SEQ_PERIOD {
                self.frame_seq_accum -= FRAME_SEQ_PERIOD;
                self.tick_frame_sequencer();
            }
        }

        // Pure 32-bit Bresenham fast path (eliminates 64-bit software helper calls on 32-bit MIPS):
        // Since cycle_accum < 4_194_304 and 300_000 * 11_025 = 3_307_500_000 < u32::MAX, u32 never overflows!
        let mut accum_u32: u32 = 0;
        let mut accum_u64: u64 = 0;
        let use_u32 = cycles <= 300_000;
        if use_u32 {
            accum_u32 = self.cycle_accum + cycles * RESAMPLE_NUM;
            if accum_u32 < RESAMPLE_DEN {
                self.cycle_accum = accum_u32;
                return;
            }
        } else {
            accum_u64 = (self.cycle_accum as u64) + (cycles as u64) * (RESAMPLE_NUM as u64);
            if accum_u64 < RESAMPLE_DEN as u64 {
                self.cycle_accum = accum_u64 as u32;
                return;
            }
        }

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

        let psg_active = master_on
            && ((self.sq[0].enabled && self.sq[0].vol > 0)
                || (self.sq[1].enabled && self.sq[1].vol > 0)
                || (self.noise.enabled && self.noise.vol > 0));
        let cnt_l = self.soundcnt_l;
        let vol_r = ((cnt_l & 7) as i32) + 1;
        let vol_l = (((cnt_l >> 4) & 7) as i32) + 1;

        loop {
            if use_u32 {
                if accum_u32 < RESAMPLE_DEN {
                    break;
                }
                accum_u32 -= RESAMPLE_DEN;
            } else {
                if accum_u64 < RESAMPLE_DEN as u64 {
                    break;
                }
                accum_u64 -= RESAMPLE_DEN as u64;
            }
            let idx = self.batch.count as usize;
            if idx >= AUDIO_BATCH_SAMPLES {
                continue;
            }
            self.batch.fifo_a[idx] = fa_sample;
            self.batch.fifo_b[idx] = fb_sample;

            if psg_active {
                let s0 = self.sq[0].next_sample();
                let s1 = self.sq[1].next_sample();
                let s3 = self.noise.next_sample();
                let mut l = 0i32;
                let mut r = 0i32;
                if (cnt_l & (1 << 12)) != 0 {
                    l += s0;
                }
                if (cnt_l & (1 << 13)) != 0 {
                    l += s1;
                }
                if (cnt_l & (1 << 15)) != 0 {
                    l += s3;
                }
                if (cnt_l & (1 << 8)) != 0 {
                    r += s0;
                }
                if (cnt_l & (1 << 9)) != 0 {
                    r += s1;
                }
                if (cnt_l & (1 << 11)) != 0 {
                    r += s3;
                }
                self.batch.psg_l[idx] =
                    ((l * vol_l) >> 3).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                self.batch.psg_r[idx] =
                    ((r * vol_r) >> 3).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
            } else {
                self.batch.psg_l[idx] = 0;
                self.batch.psg_r[idx] = 0;
            }
            self.batch.count += 1;
        }
        self.cycle_accum = if use_u32 { accum_u32 } else { accum_u64 as u32 };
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

    #[test]
    fn psg_square_and_noise_decay_and_silence_cleanly_via_length_and_envelope() {
        let mut apu = GbaApu::new();
        apu.soundcnt_x = 0x0080;
        apu.soundcnt_h = 0x0002; // PSG full volume
        apu.soundcnt_l = 0xFF77; // All channels L+R, max volume

        // Trigger Square 1 with length = 4 ticks (val=60 -> 64-60=4), vol=12, decay=1
        apu.write_sq_cnt_h(0, 0xC1BC);
        apu.write_sq_cnt_x(0, 0xC400); // trigger + length_en + freq=0x400
        assert_ne!(apu.soundcnt_x_with_status() & 1, 0);

        // Trigger Noise 4 with length = 2 ticks, vol=10
        apu.write_noise_cnt_l(0xA1BE);
        apu.write_noise_cnt_h(0xC020);
        assert_ne!(apu.soundcnt_x_with_status() & 8, 0);

        // Initial samples must be non-zero
        apu.step_cycles(4096);
        let active_l = apu.batch.psg_l[..apu.batch.count as usize]
            .iter()
            .any(|&s| s != 0);
        assert!(active_l, "triggered PSG channels should produce audio");

        // After ~0.05s (838,860 cycles > 4 length ticks at 256 Hz), both channels must auto-silence!
        apu.clear_batch();
        for _ in 0..8 {
            apu.step_cycles(120_000);
            apu.clear_batch();
        }
        assert_eq!(
            apu.soundcnt_x_with_status() & 0x0F,
            0,
            "PSG channels must silence cleanly instead of droning forever"
        );
    }
}
