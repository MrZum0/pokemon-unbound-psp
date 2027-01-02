use std::env;
use std::fs;
use std::path::PathBuf;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(has_embedded_runtime)");
    println!("cargo::rustc-check-cfg=cfg(has_embedded_me_prx)");
    println!("cargo::rerun-if-env-changed=UNBOUND_EMBED_RUNTIME_EBOOT");
    println!("cargo::rerun-if-env-changed=UNBOUND_EMBED_ME_PRX");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR set by cargo"));

    if let Ok(path_str) = env::var("UNBOUND_EMBED_RUNTIME_EBOOT") {
        let path = PathBuf::from(&path_str);
        if path.is_file() {
            println!("cargo::rerun-if-changed={}", path.display());
            let dst = out_dir.join("embedded_runtime.pbp");
            fs::copy(&path, &dst).unwrap_or_else(|e| {
                panic!(
                    "failed to copy UNBOUND_EMBED_RUNTIME_EBOOT ({}) to {}: {e}",
                    path.display(),
                    dst.display()
                )
            });
            println!("cargo::rustc-cfg=has_embedded_runtime");
        } else if !path_str.is_empty() {
            panic!(
                "UNBOUND_EMBED_RUNTIME_EBOOT points to missing file: {}",
                path.display()
            );
        }
    }

    if let Ok(path_str) = env::var("UNBOUND_EMBED_ME_PRX") {
        let path = PathBuf::from(&path_str);
        if path.is_file() {
            println!("cargo::rerun-if-changed={}", path.display());
            let dst = out_dir.join("embedded_me.prx");
            fs::copy(&path, &dst).unwrap_or_else(|e| {
                panic!(
                    "failed to copy UNBOUND_EMBED_ME_PRX ({}) to {}: {e}",
                    path.display(),
                    dst.display()
                )
            });
            println!("cargo::rustc-cfg=has_embedded_me_prx");
        } else if !path_str.is_empty() {
            panic!(
                "UNBOUND_EMBED_ME_PRX points to missing file: {}",
                path.display()
            );
        }
    }
}
