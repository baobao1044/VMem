// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Sub-Suite 3 (`bench-amac-autotune` — Checkbox 3):
//! Hardware-Topology-Guided + Empirical `<= 15 ms` AMAC Auto-Tuner (`AmacAutoTuner`).
//!
//! Queries live Win32 CPU cache hierarchy on `Intel Core i5-8250U`, prints the analytical
//! L1d VIPT set-associativity & Little's-Law MLP bounds, executes the live empirical sweep
//! over an out-of-L3 `CompactBdiArena` across `G in [1, 2, 4, 8, 16, 32]` x `T in [1, 2, 4, 8]`,
//! verifies bit-exact pointer-chase checksums, and reports auto-selected `(G*, T*)`.

use hyperram_sched::{
    AmacAutoTuneReport, AmacAutoTuner, TuneObjective, AMAC_GROUP_WIDTHS, AMAC_THREAD_COUNTS,
};

use crate::common::{SuiteMemGuard, KIB, MIB};

pub fn run_amac_suite(guard: &mut SuiteMemGuard) -> AmacAutoTuneReport {
    let tuner = AmacAutoTuner::from_live_topology()
        .expect("AmacAutoTuner::from_live_topology failed to query Win32 CPU caches");
    let arena = tuner.build_out_of_l3_probe_arena();
    guard.sample("AMAC out-of-L3 CompactBdiArena built");

    let report = tuner.tune_on_arena(&arena, TuneObjective::MinP50Latency);
    guard.sample("AMAC 24-point grid sweep complete");

    // Verify invariants before dropping the arena.
    assert!(report.arena_physical_bytes > 0);
    if report.analytic.l3_total_bytes < 10 * 1024 * 1024 {
        assert!(
            report.is_out_of_l3,
            "Expected out-of-L3 CompactBdiArena (phys={} <= L3={})",
            report.arena_physical_bytes,
            report.analytic.l3_total_bytes
        );
    }
    let ref_chk = report.curve_by_g[0].checksum;
    for pt in &report.curve_by_g {
        assert_eq!(
            pt.checksum, ref_chk,
            "AMAC pointer-chase checksum mismatch at G={}",
            pt.group_width
        );
    }

    drop(arena);
    report
}

pub fn print_amac_report(rep: &AmacAutoTuneReport) {
    let m = &rep.analytic;
    println!("\n--- 1. Live Win32 CPU Cache Topology & Analytical VIPT / Little's-Law Model ---");
    println!(
        "  CPU Topology     : {} Physical Cores / {} Logical CPUs",
        m.topology.physical_cores, m.topology.logical_cpus
    );
    println!(
        "  Cache Hierarchy  : L1d = {} KiB total ({} KiB/core, {}-way, {} VIPT sets) | L2 = {} KiB ({} KiB/core) | L3 = {} KiB ({:.2} MiB)",
        m.topology.l1d_total_kb,
        m.l1d_per_core_bytes / KIB,
        m.l1d_ways,
        m.l1d_vipt_sets,
        m.topology.l2_total_kb,
        m.l2_per_core_bytes / KIB,
        m.topology.l3_total_kb,
        m.l3_total_bytes as f64 / MIB as f64,
    );
    println!(
        "  Analytical Model : Lines/Lane = {} | LFB/Core = {} | L1d VIPT Set Bound G <= {} | Snapped G_max_analytic = {} | Little's-Law MLP = {:.2}x",
        m.lines_per_amac_lane,
        m.lfb_entries_per_core,
        m.l1d_vipt_set_bound,
        m.g_max_analytic,
        m.littles_law_mlp,
    );
    println!(
        "  Out-of-L3 Arena  : {} logical 4KB BDI pages | {:.2} MiB physical compressed slab (out_of_l3 = {})",
        rep.arena_logical_pages,
        rep.arena_physical_bytes as f64 / MIB as f64,
        rep.is_out_of_l3,
    );
    println!(
        "  Sweep Overhead   : {:.2} ms wall-clock across all 24 (G x T) operating points (budget <= 15.00 ms)",
        rep.sweep_elapsed_ms
    );

    println!("\n--- 2. Single-Thread (1T) Empirical Latency & MLP Curve across G in [1, 2, 4, 8, 16, 32] ---");
    println!(
        "  {:>4} | {:>9} | {:>9} | {:>9} | {:>9} | {:>10} | {:>11} | {:>18}",
        "G", "Min (ns)", "P50 (ns)", "Mean (ns)", "P99 (ns)", "1T Mops/s", "MLP Speedup", "64-bit Checksum"
    );
    println!(
        "  -----+-----------+-----------+-----------+-----------+------------+-------------+-------------------"
    );
    for pt in &rep.curve_by_g {
        println!(
            "  {:>4} | {:>9.2} | {:>9.2} | {:>9.2} | {:>9.2} | {:>10.2} | {:>10.2}x | 0x{:016x}",
            pt.group_width,
            pt.latency.min_ns,
            pt.latency.p50_ns,
            pt.latency.mean_ns,
            pt.latency.p99_ns,
            pt.mops_per_sec,
            pt.mlp_speedup_vs_serial,
            pt.checksum,
        );
    }

    println!("\n--- 3. Full 24-Point 2D Empirical Grid: G in [1, 2, 4, 8, 16, 32] x T in [1, 2, 4, 8] ---");
    println!(
        "  {:>4} | {:>23} | {:>23} | {:>23} | {:>23}",
        "G",
        "T=1 (P50/Mean ns, Mops)",
        "T=2 (P50/Mean ns, Mops)",
        "T=4 (P50/Mean ns, Mops)",
        "T=8 (P50/Mean ns, Mops)"
    );
    println!(
        "  -----+-------------------------+-------------------------+-------------------------+------------------------"
    );
    for &g in &AMAC_GROUP_WIDTHS {
        let mut cells = [String::new(), String::new(), String::new(), String::new()];
        for (ti, &t) in AMAC_THREAD_COUNTS.iter().enumerate() {
            if let Some(p) = rep
                .grid_points
                .iter()
                .find(|pt| pt.group_width == g && pt.threads == t)
            {
                cells[ti] = format!("{:>5.1}/{:>5.1}ns {:>5.2}M", p.p50_ns, p.mean_ns, p.mops_per_sec);
            }
        }
        println!(
            "  {:>4} | {:>23} | {:>23} | {:>23} | {:>23}",
            g, cells[0], cells[1], cells[2], cells[3]
        );
    }

    println!("\n--- 4. Auto-Selected Optimal Operating Points (G*, T*) ---");
    println!(
        "  * MinP50Latency     -> (G* = {:>2}, T* = {})",
        rep.optimal_p50_latency_config.0, rep.optimal_p50_latency_config.1
    );
    println!(
        "  * MinMeanLatency    -> (G* = {:>2}, T* = {}) | Single-Thread Peak Empirical MLP Speedup = {:.2}x",
        rep.optimal_mean_latency_config.0,
        rep.optimal_mean_latency_config.1,
        rep.empirical_mlp_speedup
    );
    println!(
        "  * MaxThroughputMops -> (G* = {:>2}, T* = {})",
        rep.optimal_throughput_config.0, rep.optimal_throughput_config.1
    );
}

pub fn run() {
    println!("================================================================================");
    println!("  [CHECKBOX 3] `bench-amac-autotune` — Live Topology + Out-of-L3 AMAC Auto-Tuner");
    println!("================================================================================");
    let mut guard = SuiteMemGuard::enter("bench-amac-autotune");
    let rep = run_amac_suite(&mut guard);
    print_amac_report(&rep);
    drop(rep);
    let _ = guard.finish();
}
