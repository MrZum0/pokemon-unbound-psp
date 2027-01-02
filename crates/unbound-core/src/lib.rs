#![cfg_attr(not(feature = "std"), no_std)]
#![cfg_attr(target_os = "psp", feature(asm_experimental_arch))]

extern crate alloc;

pub mod config;
pub mod crc32;
pub mod gba;
pub mod pak;
pub mod psp_glyphs;
