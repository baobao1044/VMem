// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Unified HyperRAM 4-Tier Engine (`hyperram_engine`):
//! - Tier 1: Hardware CPU Cache Hierarchy Telemetry (`L1d / L2 / 6 MiB Shared L3`)
//! - Tier 2: In-Register AVX2 Memory Bandwidth Accelerator (`hyperram_simd`)
//! - Tier 3: Random-Access Virtual RAM Expander & Safe Windows 11 Optimizer (`hyperram_pool` + `hyperram_win11`)
//! - Tier 4: Sequential 2 MiB Superblock + MiDAS 4-Stream FDP + QLC WOM-v Cold Spill Store (`delta_lz` + `midas_store` + `nand_womv`)
//!
//! Pure `std` Rust (`edition = "2021"`), zero external crates.io dependencies, and `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

pub mod bench;
pub mod optimize;
pub mod spill;
pub mod status;

pub use bench::{run_all_benchmarks, BenchmarkSuiteSummary};
pub use optimize::{run_optimize_command, OptimizeConfig, OptimizeExecution};
pub use spill::{
    FinalizedSpillStats, HyperRamSpillReader, HyperRamSpillStore, SpillBatchStats,
    SPILL_ENTROPY_THRESHOLD,
};
pub use status::{collect_live_status, render_status_report, run_status_command, LiveStatusReport};
