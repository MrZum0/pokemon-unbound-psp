//! Seiko S-3511A GPIO Real-Time Clock (0x080000C4..0x080000C8) for Pokemon Unbound day/night & events.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RtcDateTime {
    pub year: u8,        // 0..99 (2000..2099)
    pub month: u8,       // 1..12
    pub day: u8,         // 1..31
    pub day_of_week: u8, // 0..6
    pub hour: u8,        // 0..23
    pub minute: u8,      // 0..59
    pub second: u8,      // 0..59
}

impl Default for RtcDateTime {
    fn default() -> Self {
        Self {
            year: 27,
            month: 1,
            day: 1,
            day_of_week: 5,
            hour: 12,
            minute: 0,
            second: 0,
        }
    }
}

#[inline]
fn to_bcd(v: u8) -> u8 {
    let v = v % 100;
    ((v / 10) << 4) | (v % 10)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RtcState {
    Idle,
    ReadCommand,
    OutputData,
    InputData,
}

pub struct GpioRtc {
    pub now: RtcDateTime,
    data_reg: u16,
    dir_reg: u16,
    ctrl_reg: u16,
    status: u8,
    state: RtcState,
    prev_cs: bool,
    prev_sck: bool,
    bit_count: u8,
    shift_byte: u8,
    cmd: u8,
    buf: [u8; 7],
    buf_len: usize,
    buf_idx: usize,
}

impl GpioRtc {
    pub fn new(now: RtcDateTime) -> Self {
        Self {
            now,
            data_reg: 0,
            dir_reg: 0,
            ctrl_reg: 0,
            status: 0x40, // 24-hour mode bit set
            state: RtcState::Idle,
            prev_cs: false,
            prev_sck: true,
            bit_count: 0,
            shift_byte: 0,
            cmd: 0,
            buf: [0; 7],
            buf_len: 0,
            buf_idx: 0,
        }
    }

    pub fn set_time(&mut self, now: RtcDateTime) {
        self.now = now;
    }

    pub fn is_readable(&self) -> bool {
        (self.ctrl_reg & 1) != 0
    }

    pub fn read_register(&self, addr: u32) -> u16 {
        if !self.is_readable() {
            return 0;
        }
        match addr & 0xFFFF {
            0x00C4 => self.data_reg & 0x0F,
            0x00C6 => self.dir_reg & 0x0F,
            0x00C8 => self.ctrl_reg & 0x01,
            _ => 0,
        }
    }

    pub fn write_register(&mut self, addr: u32, val: u16) {
        match addr & 0xFFFF {
            0x00C4 => {
                // Only update bits configured as output in dir_reg (plus track pins)
                let mask = self.dir_reg & 0x07;
                self.data_reg = (self.data_reg & !mask) | (val & mask);
                let sck = (val & 0x01) != 0;
                let sio = (val & 0x02) != 0;
                let cs = (val & 0x04) != 0;
                self.clock_pins(sck, sio, cs);
            }
            0x00C6 => self.dir_reg = val & 0x0F,
            0x00C8 => self.ctrl_reg = val & 0x01,
            _ => {}
        }
    }

    fn clock_pins(&mut self, sck: bool, sio: bool, cs: bool) {
        if !cs {
            self.state = RtcState::Idle;
            self.bit_count = 0;
            self.shift_byte = 0;
            self.prev_cs = false;
            self.prev_sck = sck;
            return;
        }

        if !self.prev_cs && cs {
            self.state = RtcState::ReadCommand;
            self.bit_count = 0;
            self.shift_byte = 0;
        }

        let rising = !self.prev_sck && sck;
        if rising {
            match self.state {
                RtcState::Idle => {}
                RtcState::ReadCommand => {
                    // Command bits arrive MSB-first (matching 0x60..0x67, or LSB-reversed 0x06..0xE6)
                    self.shift_byte = (self.shift_byte << 1) | u8::from(sio);
                    self.bit_count += 1;
                    if self.bit_count == 8 {
                        let cmd = if (self.shift_byte & 0xF0) == 0x60 {
                            self.shift_byte
                        } else {
                            self.shift_byte.reverse_bits()
                        };
                        self.start_command(cmd);
                    }
                }
                RtcState::OutputData => {
                    if self.buf_idx < self.buf_len {
                        let bit = (self.buf[self.buf_idx] >> self.bit_count) & 1;
                        if bit != 0 {
                            self.data_reg |= 0x02;
                        } else {
                            self.data_reg &= !0x02;
                        }
                        self.bit_count += 1;
                        if self.bit_count == 8 {
                            self.bit_count = 0;
                            self.buf_idx += 1;
                            if self.buf_idx >= self.buf_len {
                                self.state = RtcState::Idle;
                            }
                        }
                    }
                }
                RtcState::InputData => {
                    self.shift_byte |= u8::from(sio) << self.bit_count;
                    self.bit_count += 1;
                    if self.bit_count == 8 {
                        if self.buf_idx < self.buf_len {
                            self.buf[self.buf_idx] = self.shift_byte;
                            self.buf_idx += 1;
                        }
                        self.bit_count = 0;
                        self.shift_byte = 0;
                        if self.buf_idx >= self.buf_len {
                            if self.cmd == 0x62 {
                                self.status = self.buf[0] & 0x4A;
                            }
                            self.state = RtcState::Idle;
                        }
                    }
                }
            }
        }

        self.prev_cs = cs;
        self.prev_sck = sck;
    }

    fn start_command(&mut self, cmd: u8) {
        self.cmd = cmd;
        self.bit_count = 0;
        self.shift_byte = 0;
        self.buf_idx = 0;
        match cmd {
            0x60 => {
                // Reset
                self.status = 0x40;
                self.state = RtcState::Idle;
            }
            0x62 => {
                // Write status (1 byte)
                self.buf_len = 1;
                self.state = RtcState::InputData;
            }
            0x63 => {
                // Read status (1 byte)
                self.buf[0] = self.status;
                self.buf_len = 1;
                self.state = RtcState::OutputData;
            }
            0x64 => {
                // Write DateTime (7 bytes, ignored against wall clock)
                self.buf_len = 7;
                self.state = RtcState::InputData;
            }
            0x65 => {
                // Read DateTime (7 BCD bytes: Y, M, D, DoW, H, Min, S)
                let pm_flag = if self.now.hour >= 12 { 0x80 } else { 0x00 };
                let hour_bcd = if (self.status & 0x40) != 0 {
                    to_bcd(self.now.hour)
                } else {
                    to_bcd(self.now.hour % 12) | pm_flag
                };
                self.buf = [
                    to_bcd(self.now.year),
                    to_bcd(self.now.month),
                    to_bcd(self.now.day),
                    to_bcd(self.now.day_of_week),
                    hour_bcd,
                    to_bcd(self.now.minute),
                    to_bcd(self.now.second),
                ];
                self.buf_len = 7;
                self.state = RtcState::OutputData;
            }
            0x66 => {
                // Write Time (3 bytes)
                self.buf_len = 3;
                self.state = RtcState::InputData;
            }
            0x67 => {
                // Read Time (3 BCD bytes: H, Min, S)
                let pm_flag = if self.now.hour >= 12 { 0x80 } else { 0x00 };
                let hour_bcd = if (self.status & 0x40) != 0 {
                    to_bcd(self.now.hour)
                } else {
                    to_bcd(self.now.hour % 12) | pm_flag
                };
                self.buf[0] = hour_bcd;
                self.buf[1] = to_bcd(self.now.minute);
                self.buf[2] = to_bcd(self.now.second);
                self.buf_len = 3;
                self.state = RtcState::OutputData;
            }
            _ => {
                self.state = RtcState::Idle;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn send_byte(rtc: &mut GpioRtc, byte: u8) {
        for i in (0..8).rev() {
            let bit = ((byte >> i) & 1) as u16;
            rtc.write_register(0x0800_00C4, 0x04 | (bit << 1));
            rtc.write_register(0x0800_00C4, 0x04 | (bit << 1) | 0x01);
        }
    }

    fn read_byte(rtc: &mut GpioRtc) -> u8 {
        let mut out = 0u8;
        for i in 0..8 {
            rtc.write_register(0x0800_00C4, 0x04);
            rtc.write_register(0x0800_00C4, 0x05);
            let bit = ((rtc.read_register(0x0800_00C4) >> 1) & 1) as u8;
            out |= bit << i;
        }
        out
    }

    #[test]
    fn serial_protocol_reads_bcd_datetime_from_s3511a_rtc() {
        let mut rtc = GpioRtc::new(RtcDateTime {
            year: 27,
            month: 11,
            day: 23,
            day_of_week: 2,
            hour: 15,
            minute: 42,
            second: 9,
        });
        rtc.write_register(0x0800_00C8, 0x0001);
        rtc.write_register(0x0800_00C6, 0x0007);
        rtc.write_register(0x0800_00C4, 0x0001);
        rtc.write_register(0x0800_00C4, 0x0005);

        send_byte(&mut rtc, 0x65);
        rtc.write_register(0x0800_00C6, 0x0005);

        let mut bytes = [0u8; 7];
        for b in &mut bytes {
            *b = read_byte(&mut rtc);
        }
        assert_eq!(bytes[0], 0x27);
        assert_eq!(bytes[1], 0x11);
        assert_eq!(bytes[2], 0x23);
        assert_eq!(bytes[3], 0x02);
        assert_eq!(bytes[4] & 0x3F, 0x15);
        assert_eq!(bytes[5], 0x42);
        assert_eq!(bytes[6], 0x09);
    }
}
