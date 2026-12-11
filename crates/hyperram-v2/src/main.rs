// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

use std::env;

use hyperram_v2::{adaptive_sim, apps, duel_competitors, verify_v11};

fn print_usage() {
    println!("HyperRAM v2 Master Verification, Competitor Duel & Applications CLI");
    println!("Usage:");
    println!("  hyperram-v2 <subcommand>");
    println!("Subcommands:");
    println!("  verify-v11         Unassailable v1.1 verification (60s RAPL, 4GiB scale, AMAC, CoW, SSD, Win11)");
    println!("  duel-competitors   256 MiB logical arena vs NativeU8/16/32, FastLanes-1024, BsiColumn, Vortex, JIT");
    println!("  adaptive-sim       Self-optimizing cost model & 2-competitive Ski-Rental simulation");
    println!("  apps               Real-world apps: HyperColumnDB (50M events) + HyperVectorKV (131K x 512d)");
    println!("  run-all            Run all 4 suites sequentially with strict anti-paging drop discipline");
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        return;
    }

    match args[1].as_str() {
        "verify-v11" => verify_v11::run(),
        "duel-competitors" => duel_competitors::run(),
        "adaptive-sim" => adaptive_sim::run(),
        "apps" => apps::run(),
        "run-all" => {
            verify_v11::run();
            println!();
            duel_competitors::run();
            println!();
            adaptive_sim::run();
            println!();
            apps::run();
        }
        "-h" | "--help" | "help" => print_usage(),
        other => {
            eprintln!("Unknown subcommand: {other}");
            print_usage();
            std::process::exit(1);
        }
    }
}
