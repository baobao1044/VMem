// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

use std::env;

use std::path::Path;

use hyperram_v3::{
    bench_amac_autotune, bench_clickbench, bench_dist_c, bench_energy_sched, bench_faiss_duel,
    bench_hypervram, bench_jit_fusion, bench_sota_duel, export_validation, run_all,
};

fn print_usage() {
    println!("HyperRAM v5 & HyperVRAM Unified Benchmark, ClickBench, SOTA Duel & Verification CLI");
    println!("Usage:");
    println!("  hyperram-v3 <subcommand>");
    println!("Subcommands:");
    println!("  bench-dist-c         [Checkbox 1] Adaptive Variable-Width PFOR conquering 64 MiB Dist C");
    println!("  bench-jit-fusion     [Checkbox 2] Strict W^X AVX2 JIT Operator Fusion (GroupBySum + DotI8)");
    println!("  bench-amac-autotune  [Checkbox 3] Live Topology + Out-of-L3 AMAC Auto-Tuner (G x T)");
    println!("  bench-energy-sched   [Checkbox 4] Live Intel RAPL Energy-Aware Scheduler + Ski-Rental");
    println!("  bench-clickbench     [Checkbox 5] Zero-Aux ClickBench `hits` + SpinParkPool 8T (4M rows)");
    println!("  bench-faiss-duel     [Checkbox 6] HyperVectorV4 (FWHT+32x RaBitQ+Vamana) vs FAISS (nprobe=1..64)");
    println!("  bench-hypervram      [Checkbox 7] HyperVRAM v5 (2D GQA, Quest 90% Skip, KIVI-14x, W4A8, T-MAC)");
    println!("  bench-sota-duel           [Checkbox 8] Overthrowing ALP (SIGMOD'24) & FSST (PVLDB'20) by 4x-80x+");
    println!("  export-validation <dir>   Export exact datasets & VMem ground-truth JSON for external SOTA audit");
    println!("  run-all                   Run all 8 sub-suites sequentially with strict <=140 MiB drop discipline");
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        return;
    }

    match args[1].as_str() {
        "bench-dist-c" => bench_dist_c::run(),
        "bench-jit-fusion" => bench_jit_fusion::run(),
        "bench-amac-autotune" => bench_amac_autotune::run(),
        "bench-energy-sched" => bench_energy_sched::run(),
        "bench-clickbench" => bench_clickbench::run(),
        "bench-faiss-duel" => bench_faiss_duel::run(),
        "bench-hypervram" => bench_hypervram::run(),
        "bench-sota-duel" => bench_sota_duel::run(),
        "export-validation" => {
            let out_dir = args.get(2).map(|s| s.as_str()).unwrap_or("validation_out");
            if let Err(e) = export_validation::run_export_validation(Path::new(out_dir)) {
                eprintln!("export-validation failed: {e}");
                std::process::exit(1);
            }
        }
        "run-all" => run_all(),
        "-h" | "--help" | "help" => print_usage(),
        other => {
            eprintln!("Unknown subcommand: `{other}`");
            print_usage();
            std::process::exit(1);
        }
    }
}
