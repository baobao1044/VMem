// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! `vmem-shell.exe` — Zero-console-flash Windows Explorer Context Menu Handler (WinRAR / 7-Zip style).
//!
//! Invoked directly by Windows Explorer when the user clicks any item under `VMem Turbo > ...`.
//! Runs completely silently in the `windows` GUI subsystem (`0` black terminal window flash) and
//! renders a crisp dark-mode live progress/confirmation popup.

#![cfg_attr(windows, windows_subsystem = "windows")]

use std::env;
use std::path::Path;
use std::process;

use vmem_dimm::run_explorer_shell_popup;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        process::exit(1);
    }
    let op = args[1].as_str();
    let target = Path::new(&args[2]);
    let smoke_ms = args
        .iter()
        .position(|a| a == "--smoke-ms")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse::<u32>().ok());

    if run_explorer_shell_popup(op, target, smoke_ms).is_err() {
        process::exit(1);
    }
}
