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
