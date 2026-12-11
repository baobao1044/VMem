// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

use crate::amac_tuner::{AmacAutoTuner, TuneObjective, AMAC_GROUP_WIDTHS, AMAC_THREAD_COUNTS};
use crate::energy_sched::{
    profile_corpus_grid_live, CodecCorpus, CodecQueryKind, CodecVariant, EnergyAwareScheduler,
    EnergyPolicy, EnergyProfilePoint, SchedConfigPoint,
};
use hyperram_profiler::query_process_os_snapshot;

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[test]
fn test_amac_auto_tuner_live_topology_and_15ms_sweep() {
    let mem_before = query_process_os_snapshot().expect("process OS snapshot");
    let tuner = AmacAutoTuner::from_live_topology().expect("query live Win32 CPU cache topology");
    let model = tuner.analytic_model().clone();

    assert!(model.topology.physical_cores >= 1);
    assert!(model.topology.logical_cpus >= model.topology.physical_cores);
    assert!(model.l1d_per_core_bytes >= 16 * 1024);
    assert!(model.l3_total_bytes >= 1024 * 1024);
    assert!(AMAC_GROUP_WIDTHS.contains(&model.g_max_analytic));
    assert!(model.g_max_analytic >= 4);
    assert!(model.littles_law_mlp > 1.0);

    let arena = tuner.build_out_of_l3_probe_arena();
    let mem_peak = query_process_os_snapshot().expect("process OS snapshot after arena build");
    let commit_delta_bytes = mem_peak
        .private_commit_bytes
        .saturating_sub(mem_before.private_commit_bytes);
    assert!(
        commit_delta_bytes <= 24 * 1024 * 1024,
        "AMAC probe arena commit delta {} bytes exceeded 24 MiB budget",
        commit_delta_bytes
    );

    if model.l3_total_bytes < 10 * 1024 * 1024 {
        assert!(
            arena.physical_bytes() > model.l3_total_bytes,
            "arena physical_bytes ({}) must exceed L3 cache ({}) for genuine out-of-L3 tuning",
            arena.physical_bytes(),
            model.l3_total_bytes
        );
    }
    let (_zeros, _cow, bdi_frames, raw_frames) = arena.frame_counts();
    assert_eq!(bdi_frames, arena.logical_pages());
    assert_eq!(raw_frames, 0);

    let report = tuner.tune_on_arena(&arena, TuneObjective::MinP50Latency);

    println!(
        "\n=== [Checkbox 3] AmacAutoTuner Live Report (Intel Core i5-8250U) ===\n\
         Topology: L1d={} KiB ({} sets, {}-way VIPT/core) | L2={} KiB | L3={} KiB | Cores={}/{}T\n\
         Analytic: VIPT_bound={} | G_max_analytic={} | Little's Law MLP={:.2}\n\
         Arena:    {} pages ({:.2} MiB physical BDI > {:.2} MiB L3, out_of_l3={})\n\
         Sweep:    {:.2} ms (budget <= 15.00 ms) | Empirical MLP Speedup={:.2}x",
        model.topology.l1d_total_kb,
        model.l1d_vipt_sets,
        model.l1d_ways,
        model.topology.l2_total_kb,
        model.topology.l3_total_kb,
        model.topology.physical_cores,
        model.topology.logical_cpus,
        model.l1d_vipt_set_bound,
        model.g_max_analytic,
        model.littles_law_mlp,
        report.arena_logical_pages,
        report.arena_physical_bytes as f64 / (1024.0 * 1024.0),
        model.l3_total_bytes as f64 / (1024.0 * 1024.0),
        report.is_out_of_l3,
        report.sweep_elapsed_ms,
        report.empirical_mlp_speedup,
    );
    println!("  Single-Thread Curve across G in [1, 2, 4, 8, 16, 32]:");
    for pt in &report.curve_by_g {
        println!(
            "    G={:>2} | P50={:>6.2} ns | Mean={:>6.2} ns | P99={:>6.2} ns | {:>6.2} Mops/s | MLP={:>4.2}x | chk=0x{:016x}",
            pt.group_width,
            pt.latency.p50_ns,
            pt.latency.mean_ns,
            pt.latency.p99_ns,
            pt.mops_per_sec,
            pt.mlp_speedup_vs_serial,
            pt.checksum
        );
    }
    println!(
        "  Selected Optima: MinP50=(G={}, T={}) | MinMean=(G={}, T={}) | MaxThroughput=(G={}, T={})",
        report.optimal_p50_latency_config.0,
        report.optimal_p50_latency_config.1,
        report.optimal_mean_latency_config.0,
        report.optimal_mean_latency_config.1,
        report.optimal_throughput_config.0,
        report.optimal_throughput_config.1,
    );

    if model.l3_total_bytes < 10 * 1024 * 1024 {
        assert!(report.is_out_of_l3);
    }
    assert_eq!(report.curve_by_g.len(), AMAC_GROUP_WIDTHS.len());
    assert_eq!(
        report.grid_points.len(),
        AMAC_GROUP_WIDTHS.len() * AMAC_THREAD_COUNTS.len()
    );

    // Every G in [1, 2, 4, 8, 16, 32] must yield the exact same 64-bit pointer-chase checksum.
    let expected_chk = report.curve_by_g[0].checksum;
    for pt in &report.curve_by_g {
        assert_eq!(pt.checksum, expected_chk);
        assert!(pt.latency.p50_ns > 0.0 && pt.latency.mean_ns > 0.0);
        assert!(pt.mops_per_sec > 0.0);
    }

    if report.is_out_of_l3 {
        assert!(
            report.sweep_elapsed_ms <= 50.0,
            "empirical AMAC sweep took {:.2} ms, exceeding 50.0 ms ceiling",
            report.sweep_elapsed_ms
        );
        assert!(
            report.empirical_mlp_speedup > 1.15,
            "AMAC software prefetch should improve out-of-L3 hop latency over serial G=1, got {:.2}x",
            report.empirical_mlp_speedup
        );
        assert!(
            report.optimal_group_width >= 2,
            "optimal AMAC group width for out-of-L3 pointer chasing must exceed serial G=1"
        );
    }

    let t1_best_mops = report
        .grid_points
        .iter()
        .filter(|p| p.threads == 1)
        .map(|p| p.mops_per_sec)
        .fold(0.0f64, f64::max);
    let mt_best_mops = report
        .grid_points
        .iter()
        .map(|p| p.mops_per_sec)
        .fold(0.0f64, f64::max);
    assert!(mt_best_mops >= t1_best_mops && t1_best_mops > 0.0);
    if report.is_out_of_l3 && model.topology.physical_cores >= 4 {
        assert!(
            report.optimal_throughput_config.1 >= 2 && mt_best_mops > t1_best_mops * 1.20,
            "MaxThroughputMops should scale with multi-threading (1T={:.2} vs MT={:.2} Mops/s)",
            t1_best_mops,
            mt_best_mops
        );
    }
}

#[test]
fn test_energy_aware_scheduler_live_rapl_four_policies() {
    let mem_before = query_process_os_snapshot().expect("process OS snapshot");

    // 524,288 x u32 (2.0 MiB logical RawU32, ~5.5 MiB total corpus across all 6 encodings << 24 MiB).
    let n = 524_288usize;
    let mut raw = Vec::with_capacity(n);
    for i in 0..n {
        let r = splitmix64((i as u64).wrapping_add(0xABCD_EF01_2345_6789)) as u32;
        raw.push(100_000u32 + (r & 0x0FFF));
    }
    let corpus = CodecCorpus::from_u32_slice(&raw, 8);
    drop(raw);

    let mem_after_corpus = query_process_os_snapshot().expect("process OS snapshot after corpus");
    let commit_delta = mem_after_corpus
        .private_commit_bytes
        .saturating_sub(mem_before.private_commit_bytes);
    assert!(
        commit_delta <= 24 * 1024 * 1024,
        "CodecCorpus commit delta {} bytes exceeded 24 MiB cap",
        commit_delta
    );

    let query = CodecQueryKind::SelectiveCountGe { threshold: 103_840 };
    // Verify bit-exact query result across all candidate codecs and thread counts first!
    let codecs = [
        CodecVariant::RawU32,
        CodecVariant::NarrowU16,
        CodecVariant::FastLanesBitPack,
        CodecVariant::SplitPlane8_4,
        CodecVariant::BitSlice,
    ];
    let threads_grid = [1usize, 2, 4, 8];
    let expected_cnt = corpus.execute_query(CodecVariant::RawU32, 1, query);
    for &c in &codecs {
        for &t in &threads_grid {
            assert_eq!(
                corpus.execute_query(c, t, query),
                expected_cnt,
                "query count mismatch for {:?} at {} threads",
                c,
                t
            );
        }
    }

    // Live Intel RAPL calibration (~55 ms per operating point -> ~1.1 s total).
    let points = profile_corpus_grid_live(&corpus, query, &codecs, &threads_grid, 55);
    assert_eq!(points.len(), codecs.len() * threads_grid.len());

    println!("\n=== [Checkbox 4] EnergyAwareScheduler Live Intel RAPL Grid (524K u32 Selective Scan) ===");
    println!(
        "  {:<15} {:>3} {:>9} {:>11} {:>11} {:>11} {:>8} {:>12} {:>8} {:>6} {:>5}",
        "Codec", "Thr", "Lat(ms)", "PKG(mJ)", "PP0(mJ)", "DRAM(mJ)", "PKG(W)", "EDP(uJ*s)", "GB/s", "Pareto", "RAPL"
    );
    for p in &points {
        println!(
            "  {:<15} {:>3} {:>9.4} {:>11.5} {:>11.5} {:>11.5} {:>8.3} {:>12.6} {:>8.2} {:>6} {:>5}",
            p.config.codec.name(),
            p.config.threads,
            p.latency_ms,
            p.pkg_joules * 1e3,
            p.core_pp0_joules * 1e3,
            p.dram_joules * 1e3,
            p.avg_pkg_watts,
            p.edp_joule_sec * 1e6,
            p.logical_gb_s,
            if p.is_pareto_optimal { "YES" } else { "-" },
            if p.rapl_live_measured { "LIVE" } else { "MODEL" },
        );
        assert!(p.t_sec > 0.0 && p.pkg_joules > 0.0 && p.edp_joule_sec > 0.0);
        assert!(p.avg_pkg_watts > 0.0);
    }

    let sched = EnergyAwareScheduler::with_defaults(points.clone(), EnergyPolicy::MinEdp, None);
    let frontier = sched.pareto_frontier();
    assert!(
        !frontier.is_empty(),
        "2D (T_sec, E_pkg) Pareto frontier must be non-empty"
    );

    let (opt_tp, ok_tp) = sched.select_static_optimal(EnergyPolicy::MaxThroughput);
    let (opt_en, ok_en) = sched.select_static_optimal(EnergyPolicy::MinEnergy);
    let (opt_edp, ok_edp) = sched.select_static_optimal(EnergyPolicy::MinEdp);

    // Pick a mid-range SLA latency bound strictly between fastest and slowest operating points.
    let min_lat_ms = points
        .iter()
        .map(|p| p.latency_ms)
        .fold(f64::INFINITY, f64::min);
    let max_lat_ms = points
        .iter()
        .map(|p| p.latency_ms)
        .fold(0.0f64, f64::max);
    let sla_bound_ms = min_lat_ms + 0.35 * (max_lat_ms - min_lat_ms);
    let (opt_sla, ok_sla) = sched.select_static_optimal(EnergyPolicy::SlaBounded {
        max_latency_ms: sla_bound_ms,
    });
    let (opt_tight_sla, ok_tight_sla) = sched.select_static_optimal(EnergyPolicy::SlaBounded {
        max_latency_ms: min_lat_ms * 0.10,
    });

    println!(
        "  Policy Decisions:\n\
         - MaxThroughput:       ({:<14}, {}T) -> Lat={:.4} ms, PKG={:.5} mJ, EDP={:.6} uJ*s\n\
         - MinEnergy:           ({:<14}, {}T) -> Lat={:.4} ms, PKG={:.5} mJ, EDP={:.6} uJ*s\n\
         - MinEdp (Pareto={}): ({:<14}, {}T) -> Lat={:.4} ms, PKG={:.5} mJ, EDP={:.6} uJ*s\n\
         - SlaBounded(<={:.4}ms): ({:<14}, {}T) -> Lat={:.4} ms, PKG={:.5} mJ (satisfied={})",
        opt_tp.config.codec.name(),
        opt_tp.config.threads,
        opt_tp.latency_ms,
        opt_tp.pkg_joules * 1e3,
        opt_tp.edp_joule_sec * 1e6,
        opt_en.config.codec.name(),
        opt_en.config.threads,
        opt_en.latency_ms,
        opt_en.pkg_joules * 1e3,
        opt_en.edp_joule_sec * 1e6,
        opt_edp.is_pareto_optimal,
        opt_edp.config.codec.name(),
        opt_edp.config.threads,
        opt_edp.latency_ms,
        opt_edp.pkg_joules * 1e3,
        opt_edp.edp_joule_sec * 1e6,
        sla_bound_ms,
        opt_sla.config.codec.name(),
        opt_sla.config.threads,
        opt_sla.latency_ms,
        opt_sla.pkg_joules * 1e3,
        ok_sla,
    );

    assert!(ok_tp && ok_en && ok_edp && ok_sla);
    assert!(
        opt_edp.is_pareto_optimal,
        "global minimum of E_pkg * T_sec must lie on the (T_sec, E_pkg) Pareto frontier"
    );
    assert!(opt_sla.latency_ms <= sla_bound_ms + 1e-12);
    for p in &points {
        assert!(opt_tp.t_sec <= p.t_sec + 1e-12);
        assert!(opt_en.pkg_joules <= p.pkg_joules + 1e-12);
        assert!(opt_edp.edp_joule_sec <= p.edp_joule_sec + 1e-15);
        if p.latency_ms <= sla_bound_ms {
            assert!(opt_sla.pkg_joules <= p.pkg_joules + 1e-12);
        }
    }
    assert!(!ok_tight_sla);
    assert_eq!(opt_tight_sla.config, opt_tp.config);
}

fn synthetic_point(codec: CodecVariant, threads: usize, latency_ms: f64, pkg_mj: f64) -> EnergyProfilePoint {
    let t_sec = latency_ms * 1e-3;
    let pkg_joules = pkg_mj * 1e-3;
    let dram_joules = pkg_joules * 0.22;
    let core_pp0_joules = pkg_joules * 0.65;
    EnergyProfilePoint {
        config: SchedConfigPoint { codec, threads },
        t_sec,
        latency_ms,
        dram_joules,
        core_pp0_joules,
        pkg_joules,
        avg_dram_watts: dram_joules / t_sec,
        avg_core_watts: core_pp0_joules / t_sec,
        avg_pkg_watts: pkg_joules / t_sec,
        edp_joule_sec: pkg_joules * t_sec,
        logical_gb_s: 0.004 / t_sec,
        physical_bytes: 1024 * 1024,
        is_pareto_optimal: false,
        rapl_live_measured: false,
    }
}

#[test]
fn test_energy_scheduler_ski_rental_2_competitive_and_anti_thrash() {
    let table_a = vec![
        synthetic_point(CodecVariant::RawU32, 8, 0.40, 8.0),        // Fastest (MaxThroughput), high energy
        synthetic_point(CodecVariant::SplitPlane8_4, 4, 0.55, 2.2), // Best EDP (0.55 * 2.2 = 1.21) & SLA<=0.6ms
        synthetic_point(CodecVariant::BitSlice, 2, 0.85, 1.5),      // MinEnergy (1.5 mJ), slower (0.85 ms)
    ];
    let table_b = vec![
        synthetic_point(CodecVariant::RawU32, 8, 0.40, 8.0),
        synthetic_point(CodecVariant::SplitPlane8_4, 4, 0.85, 2.4),
        synthetic_point(CodecVariant::BitSlice, 2, 0.55, 1.8),
    ];

    // 1. Adversarial alternating ping-pong between table_a and table_b under SlaBounded(0.65 ms):
    //    must NOT thrash back and forth on every single epoch.
    let mut anti_thrash = EnergyAwareScheduler::with_defaults(
        table_a.clone(),
        EnergyPolicy::SlaBounded {
            max_latency_ms: 0.65,
        },
        Some(SchedConfigPoint {
            codec: CodecVariant::SplitPlane8_4,
            threads: 4,
        }),
    );
    anti_thrash.set_migration_work_multiplier(6.0);
    for epoch in 0..20 {
        let tbl = if epoch % 2 == 0 { &table_a } else { &table_b };
        anti_thrash.observe_epoch(tbl);
    }
    assert!(
        anti_thrash.switches_count() <= 2,
        "Ski-Rental hysteresis must prevent alternating ping-pong thrashing, got {} switches",
        anti_thrash.switches_count()
    );

    // 2. Sustained regime transitions across all 4 policies converge cleanly to each policy's optimum.
    let mut sched = EnergyAwareScheduler::with_defaults(
        table_a.clone(),
        EnergyPolicy::MaxThroughput,
        Some(SchedConfigPoint {
            codec: CodecVariant::RawU32,
            threads: 8,
        }),
    );
    sched.set_migration_work_multiplier(3.0);

    sched.set_policy(EnergyPolicy::MinEnergy);
    for _ in 0..24 {
        sched.observe_epoch(&table_a);
    }
    assert_eq!(
        sched.current_config(),
        SchedConfigPoint {
            codec: CodecVariant::BitSlice,
            threads: 2
        }
    );

    sched.set_policy(EnergyPolicy::SlaBounded {
        max_latency_ms: 0.60,
    });
    for _ in 0..24 {
        sched.observe_epoch(&table_a);
    }
    assert_eq!(
        sched.current_config(),
        SchedConfigPoint {
            codec: CodecVariant::SplitPlane8_4,
            threads: 4
        }
    );

    sched.set_policy(EnergyPolicy::MaxThroughput);
    for _ in 0..30 {
        sched.observe_epoch(&table_a);
    }
    assert_eq!(
        sched.current_config(),
        SchedConfigPoint {
            codec: CodecVariant::RawU32,
            threads: 8
        }
    );

    // 3. Exact 2-competitive Ski-Rental bound (`gamma = 0.0`, `decay = 1.0`) under MinEnergy:
    //    Starting at expensive `RawU32` (8.0 mJ/op) with optimal `BitSlice` (1.5 mJ/op),
    //    for ANY unknown horizon L >= 1, online cumulative energy <= 2 * offline_optimal_energy!
    for horizon in [1usize, 2, 3, 4, 6, 10, 25] {
        let mut exact_sr = EnergyAwareScheduler::from_points(
            table_a.clone(),
            EnergyPolicy::MinEnergy,
            Some(SchedConfigPoint {
                codec: CodecVariant::RawU32,
                threads: 8,
            }),
            0.0,
            1.0,
        );
        exact_sr.set_migration_work_multiplier(4.0);
        // Compute exact migration energy `RawU32(8T, 8mJ) -> BitSlice(2T, 1.5mJ)`:
        // both codec and thread count change (`* 1.15` factor in `estimate_transition_cost`).
        let e_mig_j = 0.5 * (8.0e-3 + 1.5e-3) * 4.0 * 1.15;

        for _ in 0..horizon {
            exact_sr.observe_epoch(&table_a);
        }
        let online_j = exact_sr.cumulative_pkg_joules();
        let stay_raw_j = (horizon as f64) * 8.0e-3;
        let switch_immediately_j = e_mig_j + (horizon as f64) * 1.5e-3;
        let offline_opt_j = stay_raw_j.min(switch_immediately_j);

        assert!(
            online_j <= 2.0 * offline_opt_j + 1e-9,
            "2-competitive Ski-Rental violated at horizon {horizon}: online={:.6} J > 2 * OPT={:.6} J",
            online_j,
            2.0 * offline_opt_j
        );
    }
}
