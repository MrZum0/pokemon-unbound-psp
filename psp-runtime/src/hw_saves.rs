//! 3-slot 128 KB GBA Flash1M save manager with atomic .tmp -> .bak -> .sav rotation,
//! matching Pokemon-FireRed-PSP's safe PSP `sceIoRename` semantics.

use alloc::format;
use psp::sys;
use unbound_core::config::RuntimeConfig;

fn slot_path(slot: u8, ext: &str) -> alloc::string::String {
    let s = slot.clamp(1, 3);
    format!("saves/slot{s}.{ext}")
}

fn cstr_path(path: &str) -> alloc::vec::Vec<u8> {
    let mut v = path.as_bytes().to_vec();
    v.push(0);
    v
}

pub fn load_save_slot(slot: u8) -> Option<alloc::vec::Vec<u8>> {
    let primary = slot_path(slot, "sav");
    if let Ok(data) = psp::io::read_to_vec(&primary) {
        return Some(data);
    }
    let backup = slot_path(slot, "sav.bak");
    psp::io::read_to_vec(&backup).ok()
}

/// Atomically writes 128 KB save data to `saves/slotN.sav` while preserving `saves/slotN.sav.bak`.
/// Uses `sceIoRemove` before `sceIoRename` because PSP firmware `sceIoRename` does not overwrite.
pub fn write_save_slot(slot: u8, data: &[u8]) -> Result<(), ()> {
    let tmp = slot_path(slot, "sav.tmp");
    let sav = slot_path(slot, "sav");
    let bak = slot_path(slot, "sav.bak");

    psp::io::write_bytes(&tmp, data).map_err(|_| ())?;

    let c_tmp = cstr_path(&tmp);
    let c_sav = cstr_path(&sav);
    let c_bak = cstr_path(&bak);

    unsafe {
        sys::sceIoRemove(c_bak.as_ptr());
        let _ = sys::sceIoRename(c_sav.as_ptr(), c_bak.as_ptr());
        if sys::sceIoRename(c_tmp.as_ptr(), c_sav.as_ptr()) < 0 {
            return Err(());
        }
    }
    Ok(())
}

pub fn load_settings(fallback: RuntimeConfig) -> RuntimeConfig {
    if let Ok(bytes) = psp::io::read_to_vec("settings.bin") {
        if let Some(cfg) = RuntimeConfig::from_bytes(&bytes) {
            return cfg;
        }
    }
    fallback
}

pub fn save_settings(cfg: &RuntimeConfig) {
    let _ = psp::io::write_bytes("settings.bin", &cfg.to_bytes());
}
