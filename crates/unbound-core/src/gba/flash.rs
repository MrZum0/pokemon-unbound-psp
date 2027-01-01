//! 128 KB Flash1M save controller (Sanyo 0x6213 / Macronix 0xC209) for Pokemon FireRed & Unbound.

use alloc::vec;
use alloc::vec::Vec;

pub const FLASH_1M_SIZE: usize = 128 * 1024;
const SANYO_MANUFACTURER_ID: u8 = 0x62;
const SANYO_DEVICE_ID: u8 = 0x13;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FlashState {
    Ready,
    Cmd1,
    Cmd2,
    WriteByte,
    SelectBank,
    EraseReady,
    EraseCmd1,
    EraseCmd2,
}

pub struct Flash1M {
    data: Vec<u8>,
    bank: usize,
    id_mode: bool,
    state: FlashState,
    dirty: bool,
}

impl Default for Flash1M {
    fn default() -> Self {
        Self::new()
    }
}

impl Flash1M {
    pub fn new() -> Self {
        Self {
            data: vec![0xFFu8; FLASH_1M_SIZE],
            bank: 0,
            id_mode: false,
            state: FlashState::Ready,
            dirty: false,
        }
    }

    pub fn load_save(&mut self, bytes: &[u8]) {
        let len = bytes.len().min(FLASH_1M_SIZE);
        self.data.fill(0xFF);
        self.data[..len].copy_from_slice(&bytes[..len]);
        self.bank = 0;
        self.id_mode = false;
        self.state = FlashState::Ready;
        self.dirty = false;
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.data
    }

    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    pub fn clear_dirty(&mut self) {
        self.dirty = false;
    }

    pub fn read(&self, offset: u16) -> u8 {
        if self.id_mode {
            return match offset {
                0x0000 => SANYO_MANUFACTURER_ID,
                0x0001 => SANYO_DEVICE_ID,
                _ => 0x00,
            };
        }
        let idx = (self.bank << 16) | (offset as usize);
        self.data[idx]
    }

    pub fn write(&mut self, offset: u16, val: u8) {
        match self.state {
            FlashState::WriteByte => {
                let idx = (self.bank << 16) | (offset as usize);
                self.data[idx] = val;
                self.dirty = true;
                self.state = FlashState::Ready;
            }
            FlashState::SelectBank => {
                if offset == 0x0000 {
                    self.bank = (val & 1) as usize;
                }
                self.state = FlashState::Ready;
            }
            FlashState::Ready => {
                if val == 0xF0 {
                    // Single-byte reset command (used by agb_flash error recovery & Sanyo/Macronix)
                    self.id_mode = false;
                } else if offset == 0x5555 && val == 0xAA {
                    self.state = FlashState::Cmd1;
                }
            }
            FlashState::Cmd1 => {
                if val == 0xF0 {
                    self.id_mode = false;
                    self.state = FlashState::Ready;
                } else if offset == 0x2AAA && val == 0x55 {
                    self.state = FlashState::Cmd2;
                } else {
                    self.state = FlashState::Ready;
                }
            }
            FlashState::Cmd2 => {
                if offset == 0x5555 {
                    match val {
                        0x90 => {
                            self.id_mode = true;
                            self.state = FlashState::Ready;
                        }
                        0xF0 => {
                            self.id_mode = false;
                            self.state = FlashState::Ready;
                        }
                        0x80 => {
                            self.state = FlashState::EraseReady;
                        }
                        0xA0 => {
                            self.state = FlashState::WriteByte;
                        }
                        0xB0 => {
                            self.state = FlashState::SelectBank;
                        }
                        _ => {
                            self.state = FlashState::Ready;
                        }
                    }
                } else {
                    self.state = FlashState::Ready;
                }
            }
            FlashState::EraseReady => {
                if offset == 0x5555 && val == 0xAA {
                    self.state = FlashState::EraseCmd1;
                } else {
                    self.state = FlashState::Ready;
                }
            }
            FlashState::EraseCmd1 => {
                if offset == 0x2AAA && val == 0x55 {
                    self.state = FlashState::EraseCmd2;
                } else {
                    self.state = FlashState::Ready;
                }
            }
            FlashState::EraseCmd2 => {
                if offset == 0x5555 && val == 0x10 {
                    // Chip erase
                    self.data.fill(0xFF);
                    self.dirty = true;
                } else if val == 0x30 {
                    // 4KB sector erase
                    let sector_start = (self.bank << 16) | ((offset as usize) & 0xF000);
                    self.data[sector_start..sector_start + 0x1000].fill(0xFF);
                    self.dirty = true;
                }
                self.state = FlashState::Ready;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cmd(flash: &mut Flash1M, c: u8) {
        flash.write(0x5555, 0xAA);
        flash.write(0x2AAA, 0x55);
        flash.write(0x5555, c);
    }

    #[test]
    fn supports_chip_id_bank_switch_sector_erase_and_byte_program() {
        let mut flash = Flash1M::new();

        cmd(&mut flash, 0x90);
        assert_eq!(flash.read(0x0000), 0x62);
        assert_eq!(flash.read(0x0001), 0x13);
        cmd(&mut flash, 0xF0);

        cmd(&mut flash, 0xB0);
        flash.write(0x0000, 0x01);
        cmd(&mut flash, 0xA0);
        flash.write(0x1234, 0x42);
        assert!(flash.is_dirty());
        assert_eq!(flash.read(0x1234), 0x42);
        assert_eq!(flash.as_bytes()[0x10000 + 0x1234], 0x42);

        cmd(&mut flash, 0x80);
        flash.write(0x5555, 0xAA);
        flash.write(0x2AAA, 0x55);
        flash.write(0x1000, 0x30);
        assert_eq!(flash.read(0x1234), 0xFF);
    }

    #[test]
    fn single_byte_f0_exits_id_mode_and_resets_state() {
        let mut flash = Flash1M::new();
        cmd(&mut flash, 0x90);
        // Enter ID mode returns manufacturer/device ID (not 0xFF)
        assert_ne!(flash.read(0x0000), 0xFF);
        // Single-byte 0xF0 reset used by agb_flash error recovery & Sanyo/Macronix chips
        flash.write(0x5555, 0xF0);
        assert_eq!(flash.read(0x0000), 0xFF);
    }
}
