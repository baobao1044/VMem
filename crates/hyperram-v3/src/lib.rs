// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Master **HyperRAM v3/v5 & HyperVRAM** Unified Benchmark, ClickBench Analytics, SOTA Duel & Verification Suite.
//!
//! Pure `std` Rust (`edition = "2021"`, zero external crates.io dependencies) integrating all 8
//! HyperRAM v3/v5 & HyperVRAM architectural pillars under a strict `<= 140 MiB` per-suite virtual-commit
//! ceiling with sequential `drop()` discipline.

pub mod bench_amac_autotune;
pub mod bench_clickbench;
pub mod bench_dist_c;
pub mod bench_energy_sched;
pub mod bench_faiss_duel;
pub mod bench_hypervram;
pub mod bench_jit_fusion;
pub mod bench_sota_duel;
pub mod common;
pub mod export_validation;

pub use bench_sota_duel::{
    AlpResidualBackend, HyperAlpHomomorphic, HyperSymbolOrderPreservingJit, SotaDuelQueryRow,
    SotaDuelSuiteReport,
};

/// Runs all 8 HyperRAM v3/v5 & HyperVRAM sub-suites strictly sequentially, releasing every allocation
/// before entering the next sub-suite.
pub fn run_all() {
    println!("################################################################################");
    println!("  HYPERRAM v5 & HYPERVRAM — MASTER UNIFIED BENCHMARK & VERIFICATION (`run-all`)");
    println!("  Low-Commit Guard Active: Sequential execution, peak commit delta <= 140 MiB");
    println!("################################################################################\n");

    bench_dist_c::run();
    println!();

    bench_jit_fusion::run();
    println!();

    bench_amac_autotune::run();
    println!();

    bench_energy_sched::run();
    println!();

    bench_clickbench::run();
    println!();

    bench_faiss_duel::run();
    println!();

    bench_hypervram::run();
    println!();

    bench_sota_duel::run();
    println!();

    common::print_mem_checkpoint("run-all COMPLETE (all 8 suites verified & dropped)");
}

#[cfg(test)]
mod tests;
