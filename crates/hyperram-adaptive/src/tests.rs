// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

use crate::{
    estimate_codec_cost, estimate_migration_cost_ns, rank_codecs, AdaptiveBlockController,
    CodecKind, DataProfile, HardwareCostParams, WorkloadWindow,
};

fn sample_12bit_with_outliers_profile(len: usize) -> DataProfile {
    let mut data = Vec::with_capacity(len);
    for i in 0..len {
        if i % 200 == 0 {
            // 0.5% outliers > 12 bits (18-bit spikes)
            data.push(10_000 + ((i as u32 * 73) & 0x3_FFFF));
        } else {
            // 99.5% 12-bit values in [10_000, 14_095]
            data.push(10_000 + ((i as u32 * 37) & 0x0FFF));
        }
    }
    DataProfile::from_slice(&data)
}

#[test]
fn live_hardware_micro_calibration_completes_under_15ms() {
    let hw = HardwareCostParams::calibrate();
    println!(
        "\n[Live HardwareCostParams::calibrate()] elapsed = {:.2} ms (limit <= 15.0 ms)\n  dram = {:.4} ns/B ({:.1} GB/s) | l3 = {:.4} ns/B ({:.1} GB/s)\n  simd_unpack = {:.4} ns/elem | algebra = {:.4} ns/elem\n  bdi_random_read = {:.1} ns | flashstream_spill = {:.0} ns/4KB-page",
        hw.calibration_elapsed_ms,
        hw.dram_ns_per_byte,
        1.0 / hw.dram_ns_per_byte,
        hw.l3_ns_per_byte,
        1.0 / hw.l3_ns_per_byte,
        hw.simd_unpack_ns_per_elem,
        hw.algebra_ns_per_elem,
        hw.bdi_random_read_ns,
        hw.flashstream_spill_ns_per_page,
    );

    assert!(
        hw.calibration_elapsed_ms <= 15.0,
        "calibration took {:.2} ms, exceeding 15 ms SLA",
        hw.calibration_elapsed_ms
    );
    assert!(hw.l3_ns_per_byte > 0.0 && hw.l3_ns_per_byte < hw.dram_ns_per_byte);
    assert!(hw.algebra_ns_per_elem > 0.0 && hw.algebra_ns_per_elem < hw.simd_unpack_ns_per_elem);
    assert!(hw.bdi_random_read_ns >= 15.0);
    assert!(hw.flashstream_spill_ns_per_page >= 400.0);
}

#[test]
fn explicit_four_term_cost_equation_invariants_and_regime_rankings() {
    let hw = HardwareCostParams::deterministic_i5_8250u();
    let profile = sample_12bit_with_outliers_profile(65_536);

    assert_eq!(profile.len, 65_536);
    assert_eq!(profile.p99_bit_width, 12);
    assert_eq!(profile.max_bit_width, 18);
    assert!((profile.outlier_ratio - 0.005).abs() < 0.002);

    let filter_workload = WorkloadWindow {
        full_scans: 0,
        selective_filters: 16,
        avg_selectivity: 0.04,
        random_point_reads: 0,
        random_writes: 0,
        ram_pressure_ratio: 0.35,
    };

    let ranked = rank_codecs(&hw, &profile, &filter_workload, CodecKind::RawU32);
    for est in &ranked {
        let sum = est.t_memory_ns + est.t_compute_ns + est.t_metadata_ns + est.t_migration_ns;
        assert!(
            (est.t_total_ns - sum).abs() < 1e-6,
            "T_total equation mismatch for {:?}",
            est.codec
        );
        if est.codec == CodecKind::RawU32 {
            assert_eq!(est.t_migration_ns, 0.0);
        } else {
            assert!(est.t_migration_ns > 0.0);
        }
    }

    // Under 16 selective filters (4% selectivity) on 12-bit + 0.5% outliers,
    // plane-pruning SplitPlane8_4 or MSB early-exit BitSlice(18) must beat RawU32 even INCLUDING migration!
    let top_filter_codec = ranked[0].codec;
    assert!(
        matches!(top_filter_codec, CodecKind::SplitPlane8_4 | CodecKind::BitSlice(_)),
        "expected SplitPlane8_4 or BitSlice at rank 0 for selective filters, got {top_filter_codec:?}"
    );

    // Under pure random writes, RawU32 and BdiRandom4K must beat read-compressed columnar codecs
    let write_workload = WorkloadWindow {
        full_scans: 0,
        selective_filters: 0,
        avg_selectivity: 0.0,
        random_point_reads: 16,
        random_writes: 64,
        ram_pressure_ratio: 0.40,
    };
    let raw_w = estimate_codec_cost(&hw, &profile, &write_workload, CodecKind::RawU32, CodecKind::RawU32);
    let bdi_w = estimate_codec_cost(&hw, &profile, &write_workload, CodecKind::BdiRandom4K, CodecKind::BdiRandom4K);
    let sp_w = estimate_codec_cost(&hw, &profile, &write_workload, CodecKind::SplitPlane8_4, CodecKind::SplitPlane8_4);
    assert!(raw_w.t_exec_ns() < sp_w.t_exec_ns() * 0.10);
    assert!(bdi_w.t_exec_ns() < sp_w.t_exec_ns() * 0.25);
    assert!(bdi_w.physical_bytes < raw_w.physical_bytes);
}

#[test]
fn adversarial_alternating_scan_write_oscillation_triggers_zero_migrations() {
    let hw = HardwareCostParams::deterministic_i5_8250u();
    let profile = sample_12bit_with_outliers_profile(65_536);

    let scan_epoch = WorkloadWindow {
        full_scans: 1,
        selective_filters: 0,
        avg_selectivity: 1.0,
        random_point_reads: 0,
        random_writes: 0,
        ram_pressure_ratio: 0.40,
    };
    let write_epoch = WorkloadWindow {
        full_scans: 0,
        selective_filters: 0,
        avg_selectivity: 0.0,
        random_point_reads: 0,
        random_writes: 1,
        ram_pressure_ratio: 0.40,
    };

    // Test BOTH dueling codecs (RawU32 = write-optimal, SplitPlane8_4 = scan-optimal)
    // across 1,000 alternating 1-scan / 1-write epochs: BOTH must trigger strictly 0 migrations!
    for &start_codec in &[CodecKind::RawU32, CodecKind::SplitPlane8_4] {
        let mut ctrl = AdaptiveBlockController::with_defaults(hw, profile, start_codec);

        // Compare against a naive hysteresis-free greedy switcher that migrates whenever t_exec improves
        let mut greedy_codec = start_codec;
        let mut greedy_migrations = 0usize;
        let mut greedy_total_ns = 0.0f64;

        for epoch in 0..1_000usize {
            let w = if epoch % 2 == 0 {
                &scan_epoch
            } else {
                &write_epoch
            };
            let dec = ctrl.observe_epoch(w);
            assert!(
                !dec.migrated,
                "unexpected ping-pong migration at epoch {epoch} from {start_codec:?}: {dec:?}"
            );

            // Simulate naive greedy baseline (no Ski-Rental barrier)
            let cur_exec = estimate_codec_cost(&hw, &profile, w, greedy_codec, greedy_codec).t_exec_ns();
            let best_exec_cand = [CodecKind::RawU32, CodecKind::SplitPlane8_4, CodecKind::BdiRandom4K]
                .into_iter()
                .min_by(|&a, &b| {
                    let ea = estimate_codec_cost(&hw, &profile, w, a, a).t_exec_ns();
                    let eb = estimate_codec_cost(&hw, &profile, w, b, b).t_exec_ns();
                    ea.total_cmp(&eb)
                })
                .unwrap();
            if best_exec_cand != greedy_codec {
                let mig = estimate_migration_cost_ns(&hw, &profile, greedy_codec, best_exec_cand);
                greedy_total_ns += cur_exec + mig;
                greedy_codec = best_exec_cand;
                greedy_migrations += 1;
            } else {
                greedy_total_ns += cur_exec;
            }
        }

        println!(
            "\n[Adversarial 1-Scan / 1-Write Oscillation (1,000 epochs, init={:?})]\n  Ski-Rental Hysteresis : migrations = {:4} | total = {:8.3} ms\n  Naive Greedy Switcher : migrations = {:4} | total = {:8.3} ms ({:.2}x thrash penalty avoided!)",
            start_codec,
            ctrl.migrations_count(),
            ctrl.cumulative_runtime_ns() / 1e6,
            greedy_migrations,
            greedy_total_ns / 1e6,
            greedy_total_ns / ctrl.cumulative_runtime_ns(),
        );

        assert_eq!(ctrl.epochs_observed(), 1_000);
        assert_eq!(
            ctrl.migrations_count(),
            0,
            "MUST achieve 0 ping-pong migrations over 1,000 alternating epochs"
        );
        assert!(greedy_migrations >= 900);
        assert!(ctrl.cumulative_runtime_ns() < greedy_total_ns * 0.35);
    }
}

#[test]
fn genuine_regime_shift_write_to_filter_and_emergency_eviction() {
    let hw = HardwareCostParams::deterministic_i5_8250u();
    let profile = sample_12bit_with_outliers_profile(65_536);

    // Test smooth migration from BOTH RawU32 and BdiRandom4K under a genuine regime shift
    for &initial_codec in &[CodecKind::RawU32, CodecKind::BdiRandom4K] {
        let mut ctrl = AdaptiveBlockController::with_defaults(hw, profile, initial_codec);
        let mut static_baseline_ns = 0.0f64;

        let write_heavy = WorkloadWindow {
            full_scans: 0,
            selective_filters: 0,
            avg_selectivity: 0.0,
            random_point_reads: 24,
            random_writes: 32,
            ram_pressure_ratio: 0.45,
        };
        let filter_heavy = WorkloadWindow {
            full_scans: 1,
            selective_filters: 6,
            avg_selectivity: 0.03,
            random_point_reads: 0,
            random_writes: 0,
            ram_pressure_ratio: 0.45,
        };

        // Phase 1 (Epochs 0..40): Write-heavy OLTP phase
        for _ in 0..40 {
            ctrl.observe_epoch(&write_heavy);
            static_baseline_ns +=
                estimate_codec_cost(&hw, &profile, &write_heavy, initial_codec, initial_codec)
                    .t_exec_ns();
        }
        assert!(
            matches!(ctrl.current_codec(), CodecKind::RawU32 | CodecKind::BdiRandom4K),
            "expected write-friendly codec during write phase, got {:?}",
            ctrl.current_codec()
        );
        let migrations_after_phase1 = ctrl.migrations_count();

        // Phase 2 (Epochs 40..200): Genuine sustained shift to Filter + Scan analytical workload
        let mut phase2_transitions = Vec::new();
        for ep in 40..200 {
            let dec = ctrl.observe_epoch(&filter_heavy);
            static_baseline_ns +=
                estimate_codec_cost(&hw, &profile, &filter_heavy, initial_codec, initial_codec)
                    .t_exec_ns();
            if dec.migrated {
                phase2_transitions.push((
                    ep,
                    dec.previous_codec,
                    dec.active_codec,
                    dec.t_migration_paid_ns,
                ));
            }
        }

        assert!(
            !phase2_transitions.is_empty() && phase2_transitions.len() <= 2,
            "controller must smoothly migrate in 1..=2 forward steps without oscillation, got {phase2_transitions:?}"
        );
        let &(first_ep, from_c, _, _) = &phase2_transitions[0];
        let &(last_ep, _, final_c, _) = phase2_transitions.last().unwrap();
        let total_phase2_mig_ns: f64 = phase2_transitions.iter().map(|t| t.3).sum();

        assert!(
            matches!(final_c, CodecKind::SplitPlane8_4 | CodecKind::BitSlice(_)),
            "expected migration to SplitPlane8_4 or BitSlice on filter-heavy shift, got {final_c:?}"
        );
        // Zero migrations in the final 100 steady-state epochs (complete post-shift stability!)
        assert!(
            last_ep < 100,
            "expected controller to lock into steady-state analytical codec well before epoch 100 (last_ep={last_ep})"
        );
        assert_eq!(
            ctrl.migrations_count() - migrations_after_phase1,
            phase2_transitions.len()
        );

        println!(
            "\n[Regime Shift: Write-Heavy ({from_c:?}) -> Filter-Heavy ({final_c:?})]\n  Migrated smoothly at epoch {first_ep} (steps={}, total migration paid = {:.1} us)\n  Adaptive Total = {:.3} ms vs Static {initial_codec:?} = {:.3} ms ({:.2}x runtime speedup, {:.1}% physical RAM reduction!)",
            phase2_transitions.len(),
            total_phase2_mig_ns / 1e3,
            ctrl.cumulative_runtime_ns() / 1e6,
            static_baseline_ns / 1e6,
            static_baseline_ns / ctrl.cumulative_runtime_ns(),
            (1.0 - (ctrl.current_physical_bytes() as f64)
                / (estimate_codec_cost(&hw, &profile, &filter_heavy, initial_codec, initial_codec).physical_bytes as f64))
                * 100.0,
        );

        assert!(
            ctrl.cumulative_runtime_ns() < static_baseline_ns * 0.55,
            "adaptive runtime ({:.3} ms) must significantly beat static {initial_codec:?} ({:.3} ms)",
            ctrl.cumulative_runtime_ns() / 1e6,
            static_baseline_ns / 1e6
        );

        // Phase 3: Emergency RAM pressure (> 0.90) forces immediate FlashStreamCold spill!
        let bytes_before_spill = ctrl.current_physical_bytes();
        let emergency_window = WorkloadWindow {
            full_scans: 0,
            selective_filters: 0,
            avg_selectivity: 0.0,
            random_point_reads: 0,
            random_writes: 0,
            ram_pressure_ratio: 0.95,
        };
        let evict_dec = ctrl.observe_epoch(&emergency_window);
        assert!(evict_dec.migrated && evict_dec.emergency_eviction);
        assert_eq!(ctrl.current_codec(), CodecKind::FlashStreamCold);
        assert_eq!(ctrl.emergency_evictions(), 1);
        assert!(ctrl.current_physical_bytes() * 50 < bytes_before_spill);
    }
}

#[test]
fn multi_epoch_gradual_regret_accumulation_before_ski_rental_trigger() {
    let hw = HardwareCostParams::deterministic_i5_8250u();
    // Pure 12-bit column where single-filter epoch savings (~11-13 us) are strictly smaller than
    // `(1 + gamma) * t_migration` (~38-47 us), requiring multiple sustained epochs before migrating!
    let data: Vec<u32> = (0..65_536).map(|i| 50_000 + ((i as u32 * 41) & 0x0FFF)).collect();
    let profile = DataProfile::from_slice(&data);
    assert_eq!(profile.max_bit_width, 12);

    let mut ctrl = AdaptiveBlockController::with_defaults(hw, profile, CodecKind::RawU32);
    let single_filter_epoch = WorkloadWindow {
        full_scans: 0,
        selective_filters: 1,
        avg_selectivity: 0.01,
        random_point_reads: 0,
        random_writes: 0,
        ram_pressure_ratio: 0.30,
    };

    let mut trigger_epoch = None;
    for ep in 0..120usize {
        let dec = ctrl.observe_epoch(&single_filter_epoch);
        if dec.migrated && trigger_epoch.is_none() {
            trigger_epoch = Some((ep, dec.active_codec, dec.peak_candidate_regret_ns, dec.required_threshold_ns));
        }
    }

    let (ep, chosen, win_regret, req_thresh) =
        trigger_epoch.expect("sustained single-filter epochs must eventually cross Ski-Rental barrier");
    println!(
        "\n[Multi-Epoch Ski-Rental Regret Integration (1 filter/epoch)]\n  Accumulated across {} epochs before migrating RawU32 -> {:?} (regret {:.0} ns >= threshold {:.0} ns)",
        ep + 1,
        chosen,
        win_regret,
        req_thresh
    );

    // Must NOT migrate greedily on epoch 0 or 1; must wait multiple epochs until cumulative regret >= threshold!
    assert!(
        ep >= 2 && ep <= 15,
        "expected multi-epoch accumulation (2..=15 epochs), got epoch {ep}"
    );
    assert!(win_regret >= req_thresh);
    assert!(matches!(chosen, CodecKind::SplitPlane8_4 | CodecKind::BitSlice(12)));
}

#[test]
fn v5_for_slope_wx_jit_and_hetero_device_ski_rental_routing() {
    use crate::{
        estimate_hetero_cost, rank_codecs_v5, rank_hetero_pareto, DataProfileV5,
        HardwareCostParamsV5, HeteroBlockController, HeteroDevice, HeteroObjective,
    };

    // 1. Monotonic timestamp/ID column (`262,144` u32 = `1.0 MiB` logical) with 3-bit local jitter + 0.5% outliers:
    let n = 262_144usize;
    let mut trend_col = Vec::with_capacity(n);
    for i in 0..n {
        let jitter = ((i * 37) & 0x07) as u32;
        let spike = if i % 200 == 0 { 16_384u32 } else { 0 };
        trend_col.push(1_700_000_000u32 + (i as u32) * 5 + jitter + spike);
    }
    let prof_v5 = DataProfileV5::from_slice(&trend_col);
    assert!(prof_v5.has_linear_trend);
    assert!(prof_v5.sloped_block_ratio >= 0.90);
    assert!(
        prof_v5.slope_p99_bit_width <= 5,
        "expected FOR+Slope residual width <= 5 bits, got {}",
        prof_v5.slope_p99_bit_width
    );

    let hw_v5 = HardwareCostParamsV5::deterministic_i5_8250u_tri_engine();
    let scan_filter_win = WorkloadWindow {
        full_scans: 4,
        selective_filters: 12,
        avg_selectivity: 0.02,
        random_point_reads: 0,
        random_writes: 0,
        ram_pressure_ratio: 0.40,
    };

    let ranked_v5 = rank_codecs_v5(&hw_v5, &prof_v5, &scan_filter_win, CodecKind::RawU32);
    let best_v5 = ranked_v5[0];
    assert!(
        matches!(
            best_v5.codec,
            CodecKind::ForSlope(_) | CodecKind::VarWidthPfor(_) | CodecKind::WxJitFused
        ),
        "expected v5 codec (ForSlope / VarWidthPfor / WxJitFused) at rank 0, got {:?}",
        best_v5.codec
    );
    let slope_est = ranked_v5
        .iter()
        .find(|e| matches!(e.codec, CodecKind::ForSlope(_)))
        .expect("ForSlope candidate present");
    let sp_est = ranked_v5
        .iter()
        .find(|e| e.codec == CodecKind::SplitPlane8_4)
        .expect("SplitPlane8_4 candidate present");
    assert!(
        slope_est.physical_bytes * 2 < sp_est.physical_bytes,
        "ForSlope ({}) must compress >2x smaller than fixed SplitPlane8_4 ({})",
        slope_est.physical_bytes,
        sp_est.physical_bytes
    );

    // 2. Heterogeneous `(CPU-SIMD, UMA-iGPU, Discrete-dGPU)` Pareto & 2-Competitive Ski-Rental:
    let pareto_ranked = rank_hetero_pareto(
        &hw_v5,
        &prof_v5,
        &scan_filter_win,
        CodecKind::RawU32,
        HeteroDevice::CpuSimd,
        HeteroObjective::MinEdp,
    );
    assert!(pareto_ranked[0].is_pareto_optimal);

    // Sustained heavy multi-scan batch on Cloud T4 (`244 GB/s` GDDR6) must amortize PCIe upload
    // and migrate from `(RawU32, CpuSimd)` onto `DiscreteDgpu` (with compressed v5 format!),
    // while alternating 1-write / 1-scan ping-pong must trigger 0 thrashing switches!
    let hw_t4 = HardwareCostParamsV5::deterministic_cloud_t4();
    let heavy_batch_scans = WorkloadWindow {
        full_scans: 24,
        selective_filters: 8,
        avg_selectivity: 0.25,
        random_point_reads: 0,
        random_writes: 0,
        ram_pressure_ratio: 0.45,
    };
    let mut het_ctrl = HeteroBlockController::with_defaults(
        hw_t4,
        prof_v5,
        HeteroObjective::MinLatency,
        (CodecKind::RawU32, HeteroDevice::CpuSimd),
    );
    for _ in 0..25 {
        het_ctrl.observe_epoch(&heavy_batch_scans);
    }
    assert_eq!(
        het_ctrl.current_state().1,
        HeteroDevice::DiscreteDgpu,
        "sustained 24-scan batches on Cloud T4 must amortize PCIe upload and migrate to DiscreteDgpu, got {:?}",
        het_ctrl.current_state()
    );
    assert_ne!(het_ctrl.current_state().0, CodecKind::RawU32);

    // Exact 2-competitive Ski-Rental (`gamma = 0.0, decay = 1.0`) under `MinEnergy` across horizons `1..=16`:
    let uma_energy_win = WorkloadWindow {
        full_scans: 8,
        selective_filters: 0,
        avg_selectivity: 1.0,
        random_point_reads: 0,
        random_writes: 0,
        ram_pressure_ratio: 0.35,
    };
    let init_st = (CodecKind::RawU32, HeteroDevice::CpuSimd);
    let init_cost = estimate_hetero_cost(
        &hw_v5,
        &prof_v5,
        &uma_energy_win,
        init_st.0,
        init_st.1,
        init_st.0,
        init_st.1,
    );
    let best_e_cand = rank_hetero_pareto(
        &hw_v5,
        &prof_v5,
        &uma_energy_win,
        init_st.0,
        init_st.1,
        HeteroObjective::MinEnergy,
    )[0];

    for horizon in [1usize, 2, 4, 8, 16] {
        let mut sr = HeteroBlockController::new(
            hw_v5,
            prof_v5,
            HeteroObjective::MinEnergy,
            init_st,
            0.0,
            1.0,
        );
        for _ in 0..horizon {
            sr.observe_epoch(&uma_energy_win);
        }
        let online_e = sr.cumulative_e_nj();
        // Compare against staying at `init_st` vs switching immediately to `best_e_cand`:
        let stay_e = (horizon as f64) * init_cost.e_exec_nj;
        let sw_e = best_e_cand.e_migration_nj + (horizon as f64) * best_e_cand.e_exec_nj;
        let opt_two_e = stay_e.min(sw_e).max(1.0);
        let discrete_bound = 2.0
            + (init_cost.e_exec_nj - best_e_cand.e_exec_nj).max(0.0)
                / best_e_cand.e_migration_nj.max(1.0);
        assert!(
            online_e <= discrete_bound * opt_two_e + 1e-3,
            "HeteroBlockController 2-competitive energy bound violated at L={horizon}: online={online_e} > {discrete_bound} * {opt_two_e}"
        );
    }

    // Emergency pressure > 0.90 must immediately spill off DiscreteDgpu to FlashStreamCold!
    let evict = het_ctrl.observe_epoch(&WorkloadWindow {
        full_scans: 0,
        selective_filters: 0,
        avg_selectivity: 0.0,
        random_point_reads: 0,
        random_writes: 0,
        ram_pressure_ratio: 0.95,
    });
    assert!(evict.emergency_eviction);
    assert_eq!(
        het_ctrl.current_state(),
        (CodecKind::FlashStreamCold, HeteroDevice::CpuSimd)
    );

    // 3. Verify `AdaptiveBlockController::with_v5_defaults` retains and applies `HardwareCostParamsV5`
    //    (`varpfor_ns_per_elem`, `wx_jit_fused_ns_per_elem`) and `DataProfileV5` (`sloped_block_ratio`, `constant_block_ratio`):
    let mut hw_slow_var = hw_v5;
    hw_slow_var.varpfor_ns_per_elem = hw_v5.varpfor_ns_per_elem * 4.0;
    let c_fast = crate::estimate_codec_cost_v5(
        &hw_v5,
        &prof_v5,
        &scan_filter_win,
        CodecKind::VarWidthPfor(4),
        CodecKind::VarWidthPfor(4),
    );
    let c_slow = crate::estimate_codec_cost_v5(
        &hw_slow_var,
        &prof_v5,
        &scan_filter_win,
        CodecKind::VarWidthPfor(4),
        CodecKind::VarWidthPfor(4),
    );
    assert!(
        c_slow.t_compute_ns > c_fast.t_compute_ns * 2.5,
        "estimate_codec_cost_v5 must reflect calibrated varpfor_ns_per_elem ({} vs {})",
        c_slow.t_compute_ns,
        c_fast.t_compute_ns
    );

    let mut ctrl_fast =
        AdaptiveBlockController::with_v5_defaults(hw_v5, prof_v5, CodecKind::ForSlope(4));
    let mut ctrl_slow =
        AdaptiveBlockController::with_v5_defaults(hw_slow_var, prof_v5, CodecKind::ForSlope(4));
    let d_fast = ctrl_fast.observe_epoch(&scan_filter_win);
    let d_slow = ctrl_slow.observe_epoch(&scan_filter_win);
    assert!(
        d_slow.t_exec_ns > d_fast.t_exec_ns,
        "AdaptiveBlockController::with_v5_defaults must evaluate v5 cost parameters ({} vs {})",
        d_slow.t_exec_ns,
        d_fast.t_exec_ns
    );
    let mut half_slope_prof = prof_v5;
    half_slope_prof.sloped_block_ratio = 0.30;
    let ctrl_half_slope =
        AdaptiveBlockController::with_v5_defaults(hw_v5, half_slope_prof, CodecKind::ForSlope(4));
    assert!(
        ctrl_half_slope.current_physical_bytes() > ctrl_fast.current_physical_bytes(),
        "Partially-sloped column must model higher ForSlope physical bytes than 99%-sloped column"
    );
}
