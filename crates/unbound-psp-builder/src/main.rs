mod cli;
mod gui;

use anyhow::Result;
use clap::Parser;

fn main() -> Result<()> {
    let parsed = cli::Cli::parse();
    match parsed.command {
        Some(cmd) => cli::run_cli_command(cmd),
        None => gui::launch_gui(),
    }
}
