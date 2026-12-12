// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! HyperRAM v3 Autonomous Runtime Scheduler (`hyperram_sched`).
//!
//! Pure `std` Rust (`edition = "2021"`, zero external crates.io dependencies) implementing:
//! 1. **`AmacAutoTuner` (Checkbox 3)**:
//!    Queries live Win32 CPU cache topology (`L1d`, `L2`, `L3`, `physical_cores`, `logical_cpus`),
//!    derives the analytical L1d VIPT set-capacity upper bound `G_max_analytic` and Little's Law
//!    Memory-Level Parallelism (`MLP`) estimate, and executes a `<= 15 ms` empirical sweep over an
//!    out-of-L3 `CompactBdiArena` across `G in [1, 2, 4, 8, 16, 32]` (`chase_serial_arena` for `G=1`
//!    and `chase_amac_prefetched::<2/4/8/16/32>`) and `threads in [1, 2, 4, 8]` to auto-select
//!    `(optimal_group_width, optimal_threads)` minimizing `P50` / `mean_ns` or maximizing `Mops/s`.
//! 2. **`EnergyAwareScheduler` (Checkbox 4)**:
//!    Couples `hyperram_profiler` live Intel RAPL (`DRAM` + `PP0` + `PKG` Joules & Watts) across
//!    `(CodecVariant, ThreadCount)` operating points under 4 optimization policies:
//!    - [`EnergyPolicy::MaxThroughput`] (`min T_sec`),
//!    - [`EnergyPolicy::MinEnergy`] (`min E_pkg`),
//!    - [`EnergyPolicy::MinEdp`] (`min E_pkg * T_sec`, Pareto-optimal Energy-Delay Product),
//!    - [`EnergyPolicy::SlaBounded`] (`min E_pkg` subject to `T_ms <= max_latency_ms`),
//!    governed by a 2-competitive Ski-Rental hysteresis state machine against oscillation thrashing.

pub mod amac_tuner;
pub mod energy_sched;
pub mod v5_kernels;

pub use amac_tuner::{
    AmacAnalyticModel, AmacAutoTuneReport, AmacAutoTuner, AmacGridPoint, AmacGroupMeasurement,
    TuneObjective, AMAC_GROUP_WIDTHS, AMAC_THREAD_COUNTS,
};
pub use energy_sched::{
    mark_hetero_pareto_frontier, mark_pareto_frontier, profile_corpus_grid_live,
    profile_hetero_corpus_grid_live, CodecCorpus, CodecQueryKind, CodecVariant, ComputeBackend,
    EnergyAwareScheduler, EnergyEpochDecision, EnergyPolicy, EnergyProfilePoint, HeteroConfigPoint,
    HeteroEnergyScheduler, HeteroEpochDecision, HeteroProfilePoint, SchedConfigPoint, ThreadCount,
};
pub use v5_kernels::{
    detect_hetero_accelerators, CompactVarPforSegment, HeteroTopologyInfo, WxJitFusedSegment,
    WX_FORBIDDEN_RWX, WX_PAGE_EXECUTE_READ, WX_PAGE_READWRITE,
};

#[cfg(test)]
mod tests;
