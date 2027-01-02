#![cfg_attr(
    all(target_os = "windows", not(debug_assertions)),
    windows_subsystem = "windows"
)]

mod cli;
mod gui;

use anyhow::Result;
use clap::Parser;

#[cfg(has_embedded_runtime)]
pub const EMBEDDED_RUNTIME_PBP: Option<&'static [u8]> = Some(include_bytes!(concat!(
    env!("OUT_DIR"),
    "/embedded_runtime.pbp"
)));

#[cfg(not(has_embedded_runtime))]
pub const EMBEDDED_RUNTIME_PBP: Option<&'static [u8]> = None;

#[cfg(has_embedded_me_prx)]
pub const EMBEDDED_ME_PRX: Option<&'static [u8]> =
    Some(include_bytes!(concat!(env!("OUT_DIR"), "/embedded_me.prx")));

#[cfg(not(has_embedded_me_prx))]
pub const EMBEDDED_ME_PRX: Option<&'static [u8]> = None;

fn main() -> Result<()> {
    let parsed = cli::Cli::parse();
    match parsed.command {
        Some(cmd) => cli::run_cli_command(cmd),
        None => gui::launch_gui(),
    }
}
