// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

use std::env;
use std::path::{Path, PathBuf};
use std::process;

use hyperram_engine::optimize::DEFAULT_MIN_WORKING_SET_MB;
use hyperram_engine::{
    run_all_benchmarks, run_optimize_command, run_status_command, OptimizeConfig,
};

fn print_usage() {
    eprintln!("HyperRAM Engine CLI v0.1.0 — Unified 4-Tier Memory Accelerator & Windows 11 Optimizer");
    eprintln!("Usage:");
    eprintln!("  hyperram-engine status");
    eprintln!("  hyperram-engine optimize [--dry-run] [--apply] [--min-mb <N>]");
    eprintln!("  hyperram-engine benchmark-all");
}

fn find_workspace_root() -> PathBuf {
    let cwd = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    if cwd.join("crates").is_dir() {
        return cwd;
    }
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .map(Path::to_path_buf)
        .unwrap_or(cwd)
}

fn parse_optimize_args(args: &[String]) -> Result<OptimizeConfig, String> {
    let mut apply = false;
    let mut min_working_set_mb = DEFAULT_MIN_WORKING_SET_MB;
    let mut i = 0usize;

    while i < args.len() {
        match args[i].as_str() {
            "--apply" => {
                apply = true;
                i += 1;
            }
            "--dry-run" => {
                apply = false;
                i += 1;
            }
            "--min-mb" => {
                let Some(val_str) = args.get(i + 1) else {
                    return Err("missing numeric value after `--min-mb`".to_string());
                };
                min_working_set_mb = val_str
                    .parse::<u64>()
                    .map_err(|e| format!("invalid `--min-mb` integer '{val_str}': {e}"))?;
                i += 2;
            }
            flag if flag.starts_with("--min-mb=") => {
                let val_str = &flag["--min-mb=".len()..];
                min_working_set_mb = val_str
                    .parse::<u64>()
                    .map_err(|e| format!("invalid `--min-mb` integer '{val_str}': {e}"))?;
                i += 1;
            }
            unknown => {
                return Err(format!("unrecognized optimize argument: '{unknown}'"));
            }
        }
    }

    Ok(OptimizeConfig {
        apply,
        min_working_set_mb,
    })
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        process::exit(1);
    }

    match args[1].as_str() {
        "--help" | "-h" | "help" => {
            print_usage();
        }
        "status" => {
            if args.len() != 2 {
                print_usage();
                process::exit(1);
            }
            if let Err(e) = run_status_command() {
                eprintln!("Error: {e}");
                process::exit(1);
            }
        }
        "optimize" => {
            let cfg = match parse_optimize_args(&args[2..]) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("Error: {e}");
                    print_usage();
                    process::exit(1);
                }
            };
            if let Err(e) = run_optimize_command(cfg) {
                eprintln!("Error: {e}");
                process::exit(1);
            }
        }
        "benchmark-all" => {
            if args.len() != 2 {
                print_usage();
                process::exit(1);
            }
            let root = find_workspace_root();
            let bench_tmp = root.join("bench_tmp");
            let res = run_all_benchmarks(&root);
            // Defensive double-check that bench_tmp is removed before process exit
            if bench_tmp.exists() {
                let _ = std::fs::remove_dir_all(&bench_tmp);
            }
            if let Err(e) = res {
                eprintln!("Benchmark failed: {e}");
                process::exit(1);
            }
        }
        _ => {
            print_usage();
            process::exit(1);
        }
    }
}
