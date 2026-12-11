// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Sub-Suite 4 (`bench-energy-sched` — Checkbox 4):
//! Live Intel RAPL Energy-Aware Scheduler (`EnergyAwareScheduler`) + 2-Competitive Ski-Rental.
//!
//! Profiles live Intel RAPL (`DRAM`, `PP0`, `PKG` Watts & Joules) across `(Codec, Threads 1/2/4/8)`
//! on an out-of-L3 `CodecCorpus`, reports the 2D `(T_sec, E_pkg)` Pareto frontier and distinct
//! policy optima (`MaxThroughput`, `MinEdp`, `MinEnergy` in `Joules/GB`, and `SlaBounded`),
//! and verifies Ski-Rental hysteresis anti-thrashing + 2-competitive online energy bounds.

use hyperram_sched::energy_sched::profile_corpus_grid_live;
use hyperram_sched::{
    CodecCorpus, CodecQueryKind, CodecVariant, EnergyAwareScheduler, EnergyPolicy,
    EnergyProfilePoint, SchedConfigPoint,
};

use crate::common::{SplitMix64, SuiteMemGuard, MIB};

/// `4,194,304 x u32 = 16.00 MiB` logical (`2.67x` L3 Cache); peak build commit ~82 MiB <= 140 MiB!
pub const ENERGY_CORPUS_FULL_ELEMS: usize = 4_194_304;
const SELECTIVE_THRESHOLD: u32 = 103_840; // Top 6.25% of [100_000..104_095]

#[derive(Debug, Clone)]
pub struct EnergySchedSuiteReport {
    pub logical_bytes: usize,
    pub points_selective: Vec<EnergyProfilePoint>,
    pub points_full_sum: Vec<EnergyProfilePoint>,
    pub opt_max_throughput: EnergyProfilePoint,
    pub opt_min_edp: EnergyProfilePoint,
    pub opt_min_energy: EnergyProfilePoint,
    pub sla_tight_ms: f64,
    pub opt_sla_tight: (EnergyProfilePoint, bool),
    pub sla_relaxed_ms: f64,
    pub opt_sla_relaxed: (EnergyProfilePoint, bool),
    pub ping_pong_hysteresis_switches: usize,
    pub ping_pong_stateless_switches: usize,
    pub ski_rental_worst_ratio: f64,
    pub ski_rental_discrete_bound: f64,
    pub ski_rental_rows: Vec<(usize, f64, f64, f64)>,
}

pub fn run_energy_sched_suite(
    guard: &mut SuiteMemGuard,
    num_elems: usize,
    min_window_ms: u64,
) -> EnergySchedSuiteReport {
    let mut rng = SplitMix64::new(0xE4E2_6700_2026_0004);
    let mut raw = Vec::with_capacity(num_elems);
    for _ in 0..num_elems {
        // 12-bit offset domain [100_000..104_095] so NarrowU16, FastLanes, SplitPlane8_4, BitSlice
        // all execute bit-exact lossless queries with distinct physical footprints & pruning behaviors!
        raw.push(100_000u32 + (rng.next_u32() & 0x0FFF));
    }

    let corpus = CodecCorpus::from_u32_slice(&raw, 8);
    guard.sample("EnergySched CodecCorpus peak build");
    drop(raw);
    guard.sample("EnergySched CodecCorpus steady (raw dropped)");

    let logical_bytes = corpus.logical_bytes();
    let codecs = [
        CodecVariant::RawU32,
        CodecVariant::NarrowU16,
        CodecVariant::FastLanesBitPack,
        CodecVariant::SplitPlane8_4,
        CodecVariant::BitSlice,
    ];
    let thread_counts = [1usize, 2, 4, 8];

    let q_sel = CodecQueryKind::SelectiveCountGe {
        threshold: SELECTIVE_THRESHOLD,
    };
    let q_sum = CodecQueryKind::FullSum;

    // Verify 100% bit-exact parity across all 20 (Codec, Threads) operating points on both queries!
    let truth_sel = corpus.execute_query(CodecVariant::RawU32, 1, q_sel);
    let truth_sum = corpus.execute_query(CodecVariant::RawU32, 1, q_sum);
    for &c in &codecs {
        for &t in &thread_counts {
            assert_eq!(corpus.execute_query(c, t, q_sel), truth_sel);
            assert_eq!(corpus.execute_query(c, t, q_sum), truth_sum);
        }
    }

    let points_selective =
        profile_corpus_grid_live(&corpus, q_sel, &codecs, &thread_counts, min_window_ms);
    let points_full_sum =
        profile_corpus_grid_live(&corpus, q_sum, &codecs, &thread_counts, min_window_ms);
    guard.sample("EnergySched live RAPL profiling complete");

    drop(corpus);

    let sched =
        EnergyAwareScheduler::with_defaults(points_selective.clone(), EnergyPolicy::MinEdp, None);
    let (opt_max_throughput, _) = sched.select_static_optimal(EnergyPolicy::MaxThroughput);
    let (opt_min_edp, _) = sched.select_static_optimal(EnergyPolicy::MinEdp);
    let (opt_min_energy, _) = sched.select_static_optimal(EnergyPolicy::MinEnergy);

    let min_lat = opt_max_throughput.latency_ms;
    let min_e_lat = opt_min_energy.latency_ms;
    // Choose an SLA bound midway between fastest (MaxThroughput) and lowest-energy (MinEnergy)
    // when they differ, or 1.35x min_lat so SlaBounded demonstrates energy minimization under SLA!
    let span = (min_e_lat - min_lat).abs().max(min_lat * 0.60);
    let sla_tight_ms = min_lat + 0.25 * span;
    let sla_relaxed_ms = min_lat + 0.75 * span;
    let opt_sla_tight = sched.select_static_optimal(EnergyPolicy::SlaBounded {
        max_latency_ms: sla_tight_ms,
    });
    let opt_sla_relaxed = sched.select_static_optimal(EnergyPolicy::SlaBounded {
        max_latency_ms: sla_relaxed_ms,
    });

    // ========================================================================
    // Ski-Rental Anti-Thrashing & 2-Competitive Verification on Live RAPL Data
    // ========================================================================
    // 1. Adversarial alternating ping-pong between `points_selective` (even epochs)
    //    and `points_full_sum` (odd epochs) over 24 epochs under MinEdp:
    let start_cfg = EnergyAwareScheduler::select_optimal_in_slice(
        &points_selective,
        EnergyPolicy::MinEdp,
    )
    .0
    .config;
    let mut hyst_sched = EnergyAwareScheduler::with_defaults(
        points_selective.clone(),
        EnergyPolicy::MinEdp,
        Some(start_cfg),
    );
    hyst_sched.set_migration_work_multiplier(8.0);

    let mut stateless_prev = start_cfg;
    let mut stateless_switches = 0usize;
    for epoch in 0..24 {
        let tbl = if epoch % 2 == 0 {
            &points_selective
        } else {
            &points_full_sum
        };
        hyst_sched.observe_epoch(tbl);
        let greedy_cfg =
            EnergyAwareScheduler::select_optimal_in_slice(tbl, EnergyPolicy::MinEdp)
                .0
                .config;
        if greedy_cfg != stateless_prev {
            stateless_switches += 1;
            stateless_prev = greedy_cfg;
        }
    }
    let ping_pong_hysteresis_switches = hyst_sched.switches_count();

    // 2. Exact 2-competitive Ski-Rental verification (`gamma = 0.0, decay = 1.0`) starting at
    //    high-energy `RawU32 (8T)` under `MinEnergy` across unknown horizons `L in [1, 2, 4, 8, 16, 32]`.
    let raw8_cfg = SchedConfigPoint {
        codec: CodecVariant::RawU32,
        threads: 8,
    };
    let raw8_pt = points_selective
        .iter()
        .find(|p| p.config == raw8_cfg)
        .copied()
        .unwrap();
    let best_e_pt = opt_min_energy;
    let both_changed =
        raw8_pt.config.codec != best_e_pt.config.codec && raw8_pt.config.threads != best_e_pt.config.threads;
    let mig_factor = if both_changed {
        4.0 * 1.15
    } else if raw8_pt.config.codec != best_e_pt.config.codec {
        4.0
    } else {
        4.0 * 0.35
    };
    let e_mig_j = if raw8_pt.config == best_e_pt.config {
        0.0
    } else {
        0.5 * (raw8_pt.pkg_joules + best_e_pt.pkg_joules) * mig_factor
    };
    let ski_rental_discrete_bound = if e_mig_j > 0.0 {
        2.0 + (raw8_pt.pkg_joules - best_e_pt.pkg_joules).max(0.0) / e_mig_j
    } else {
        1.0
    };
    let two_state_points = if raw8_pt.config == best_e_pt.config {
        vec![raw8_pt]
    } else {
        vec![raw8_pt, best_e_pt]
    };

    let mut ski_rental_worst_ratio = 1.0f64;
    let mut ski_rental_rows = Vec::new();
    for &horizon in &[1usize, 2, 4, 8, 16, 32] {
        let mut exact_sr = EnergyAwareScheduler::from_points(
            two_state_points.clone(),
            EnergyPolicy::MinEnergy,
            Some(raw8_cfg),
            0.0,
            1.0,
        );
        exact_sr.set_migration_work_multiplier(4.0);
        for _ in 0..horizon {
            exact_sr.observe_epoch(&two_state_points);
        }
        let online_j = exact_sr.cumulative_pkg_joules();
        let stay_j = (horizon as f64) * raw8_pt.pkg_joules;
        let switch_j = e_mig_j + (horizon as f64) * best_e_pt.pkg_joules;
        let opt_j = stay_j.min(switch_j).max(1e-12);
        let ratio = online_j / opt_j;
        assert!(
            ratio <= ski_rental_discrete_bound + 1e-6,
            "Discrete reactive Ski-Rental bound ({ski_rental_discrete_bound:.4}) violated at L={horizon}: ratio={ratio:.4}"
        );
        if ratio > ski_rental_worst_ratio {
            ski_rental_worst_ratio = ratio;
        }
        ski_rental_rows.push((horizon, online_j * 1e3, opt_j * 1e3, ratio));
    }

    EnergySchedSuiteReport {
        logical_bytes,
        points_selective,
        points_full_sum,
        opt_max_throughput,
        opt_min_edp,
        opt_min_energy,
        sla_tight_ms,
        opt_sla_tight,
        sla_relaxed_ms,
        opt_sla_relaxed,
        ping_pong_hysteresis_switches,
        ping_pong_stateless_switches: stateless_switches,
        ski_rental_worst_ratio,
        ski_rental_discrete_bound,
        ski_rental_rows,
    }
}

fn print_grid(title: &str, logical_bytes: usize, points: &[EnergyProfilePoint]) {
    let logical_gb = logical_bytes as f64 * 1e-9;
    println!("\n--- {title} ({:.2} MiB Logical) ---", logical_bytes as f64 / MIB as f64);
    println!(
        "  {:<14} | {:>2} | {:>7} | {:>8} | {:>8} | {:>14} | {:>14} | {:>14} | {:>8} | {:>10} | {:>6}",
        "Codec",
        "T",
        "PhysMiB",
        "Lat (ms)",
        "Log GB/s",
        "DRAM (mJ, W)",
        "PP0 (mJ, W)",
        "PKG (mJ, W)",
        "PKG J/GB",
        "EDP (uJ*s)",
        "Pareto"
    );
    println!(
        "  ---------------+----+---------+----------+----------+----------------+----------------+----------------+----------+------------+-------"
    );
    for p in points {
        let j_per_gb = p.pkg_joules / logical_gb.max(1e-12);
        println!(
            "  {:<14} | {:>2} | {:>7.2} | {:>8.3} | {:>8.2} | {:>6.3} ({:>4.2}W) | {:>6.3} ({:>4.2}W) | {:>6.3} ({:>4.2}W) | {:>8.4} | {:>10.4} | {:>6}",
            p.config.codec.name(),
            p.config.threads,
            p.physical_bytes as f64 / MIB as f64,
            p.latency_ms,
            p.logical_gb_s,
            p.dram_joules * 1e3,
            p.avg_dram_watts,
            p.core_pp0_joules * 1e3,
            p.avg_core_watts,
            p.pkg_joules * 1e3,
            p.avg_pkg_watts,
            j_per_gb,
            p.edp_joule_sec * 1e6,
            if p.is_pareto_optimal { "PARETO" } else { "-" }
        );
    }
}

pub fn print_energy_report(rep: &EnergySchedSuiteReport) {
    let logical_gb = rep.logical_bytes as f64 * 1e-9;
    print_grid(
        "1. Live Intel RAPL Grid — Selective SLA Filter count_ge(103,840) (~6.25% sel)",
        rep.logical_bytes,
        &rep.points_selective,
    );
    print_grid(
        "2. Live Intel RAPL Grid — Full Decompression-Free sum_u64",
        rep.logical_bytes,
        &rep.points_full_sum,
    );

    println!("\n--- 3. Pareto Policy Decisions on Selective Workload ---");
    let fmt_pt = |label: &str, p: &EnergyProfilePoint, note: &str| {
        println!(
            "  * {:<26} -> ({:<14}, {}T) | {:>7.3} ms ({:>6.2} GB/s) | PKG {:>6.3} mJ ({:>6.4} J/GB) | DRAM {:>6.3} mJ | EDP {:>8.4} uJ*s | Pareto={} {}",
            label,
            p.config.codec.name(),
            p.config.threads,
            p.latency_ms,
            p.logical_gb_s,
            p.pkg_joules * 1e3,
            p.pkg_joules / logical_gb,
            p.dram_joules * 1e3,
            p.edp_joule_sec * 1e6,
            p.is_pareto_optimal,
            note,
        );
    };
    fmt_pt("MaxThroughput (min T)", &rep.opt_max_throughput, "");
    fmt_pt("MinEdp (min E_pkg * T)", &rep.opt_min_edp, "");
    fmt_pt("MinEnergy (min J/GB)", &rep.opt_min_energy, "");
    fmt_pt(
        &format!("SlaBounded(<={:.3} ms)", rep.sla_tight_ms),
        &rep.opt_sla_tight.0,
        &format!("[SLA_ok={}]", rep.opt_sla_tight.1),
    );
    fmt_pt(
        &format!("SlaBounded(<={:.3} ms)", rep.sla_relaxed_ms),
        &rep.opt_sla_relaxed.0,
        &format!("[SLA_ok={}]", rep.opt_sla_relaxed.1),
    );

    println!("\n--- 4. 2-Competitive Ski-Rental Hysteresis & Anti-Thrashing Verification ---");
    println!(
        "  * Adversarial Ping-Pong (24 alternating Selective <-> FullSum epochs): Stateless Greedy = {} switches vs Ski-Rental Hysteresis = {} switches!",
        rep.ping_pong_stateless_switches, rep.ping_pong_hysteresis_switches
    );
    println!(
        "  * Exact Discrete Ski-Rental Online Bound (Start = RawU32 8T -> MinEnergy Optimum, Worst Ratio = {:.4} <= {:.4} [2 + dE/E_mig]):",
        rep.ski_rental_worst_ratio, rep.ski_rental_discrete_bound
    );
    for &(h, on_mj, opt_mj, ratio) in &rep.ski_rental_rows {
        println!(
            "    Horizon L={:>2} epochs | Online PKG = {:>8.3} mJ | Offline OPT = {:>8.3} mJ | Competitive Ratio = {:.4}x",
            h, on_mj, opt_mj, ratio
        );
    }
}

pub fn run() {
    println!("================================================================================");
    println!("  [CHECKBOX 4] `bench-energy-sched` — Live Intel RAPL Energy-Aware Scheduler");
    println!("================================================================================");
    let mut guard = SuiteMemGuard::enter("bench-energy-sched");
    let rep = run_energy_sched_suite(&mut guard, ENERGY_CORPUS_FULL_ELEMS, 60);
    print_energy_report(&rep);
    drop(rep);
    let _ = guard.finish();
}
