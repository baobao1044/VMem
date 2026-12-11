// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Suite 3: `adaptive-sim` — Self-Optimizing Cost Model & Ski-Rental Benchmark.
//!
//! Multi-phase shifting workload:
//!   Phase 1: Write-Burst (40 epochs)
//!   Phase 2: Point-Lookup (40 epochs)
//!   Phase 3: Selective-Analytics (40 epochs)
//!   Phase 4: Adversarial Alternating Ping-Pong (40 epochs)
//!   Phase 5: High-RAM-Pressure Spill (20 epochs, ram_pressure_ratio = 0.94)
//!
//! Compares Static-Raw, Static-Compressed (SplitPlane8_4), Naive Greedy Re-Encoder,
//! and AdaptiveBlockController (Ski-Rental 2-Competitive).

use hyperram_adaptive::{
    estimate_codec_cost, estimate_migration_cost_ns, rank_codecs, AdaptiveBlockController,
    CodecKind, DataProfile, HardwareCostParams, WorkloadWindow,
};

use crate::common::SplitMix64;

struct PhaseSpec {
    name: &'static str,
    epochs: usize,
    window: WorkloadWindow,
}

pub fn run() {
    println!("================================================================================");
    println!("  HYPERRAM v2 — SUITE 3: `adaptive-sim` SKI-RENTAL COST MODEL BENCHMARK");
    println!("================================================================================");

    let hw = HardwareCostParams::calibrate();
    println!(
        "  Calibrated Host Params ({:.2} ms): DRAM_BW={:.2} GB/s | L3_BW={:.2} GB/s | Unpack={:.3} ns/elem | Homomorphic={:.3} ns/elem",
        hw.calibration_elapsed_ms,
        1.0 / hw.dram_ns_per_byte.max(1e-9),
        1.0 / hw.l3_ns_per_byte.max(1e-9),
        hw.simd_unpack_ns_per_elem,
        hw.algebra_ns_per_elem
    );

    // Build representative 12-bit 65,536-element DataProfile (256 KiB logical block)
    let mut sample = Vec::with_capacity(65_536);
    let mut rng = SplitMix64::new(0xAD49_71FE);
    for _ in 0..65_536 {
        sample.push(100_000u32 + (rng.next_u32() & 0x0FFF));
    }
    let profile = DataProfile::from_slice(&sample);
    drop(sample);

    let phases = [
        PhaseSpec {
            name: "1. Write-Burst",
            epochs: 40,
            window: WorkloadWindow {
                full_scans: 0,
                selective_filters: 0,
                avg_selectivity: 0.5,
                random_point_reads: 200,
                random_writes: 2000,
                ram_pressure_ratio: 0.45,
            },
        },
        PhaseSpec {
            name: "2. Point-Lookup",
            epochs: 40,
            window: WorkloadWindow {
                full_scans: 0,
                selective_filters: 0,
                avg_selectivity: 0.5,
                random_point_reads: 4000,
                random_writes: 10,
                ram_pressure_ratio: 0.50,
            },
        },
        PhaseSpec {
            name: "3. Selective-Analytics",
            epochs: 40,
            window: WorkloadWindow {
                full_scans: 4,
                selective_filters: 16,
                avg_selectivity: 0.02,
                random_point_reads: 20,
                random_writes: 0,
                ram_pressure_ratio: 0.55,
            },
        },
        PhaseSpec {
            name: "4. Adversarial Ping-Pong",
            epochs: 40,
            window: WorkloadWindow {
                full_scans: 0,
                selective_filters: 0,
                avg_selectivity: 0.05,
                random_point_reads: 0,
                random_writes: 0,
                ram_pressure_ratio: 0.55,
            },
        },
        PhaseSpec {
            name: "5. High-RAM-Pressure Spill",
            epochs: 20,
            window: WorkloadWindow {
                full_scans: 1,
                selective_filters: 2,
                avg_selectivity: 0.10,
                random_point_reads: 50,
                random_writes: 50,
                ram_pressure_ratio: 0.94,
            },
        },
    ];

    let mut adaptive = AdaptiveBlockController::with_defaults(hw, profile, CodecKind::RawU32);
    let mut greedy_codec = CodecKind::RawU32;
    let mut greedy_migrations = 0usize;
    let mut greedy_total_ns = 0.0f64;

    let mut static_raw_total_ns = 0.0f64;
    let mut static_comp_total_ns = 0.0f64;

    println!("\n  Phase                      | Static-Raw ms | Static-Comp ms | Naive-Greedy ms (Mig) | Ski-Rental ms (Mig)");
    println!("  ---------------------------+---------------+----------------+-----------------------+--------------------");

    for (p_idx, phase) in phases.iter().enumerate() {
        let mut p_raw_ns = 0.0f64;
        let mut p_comp_ns = 0.0f64;
        let mut p_greedy_ns = 0.0f64;
        let mut p_greedy_mig = 0usize;
        let mut p_adapt_ns = 0.0f64;
        let mut p_adapt_mig = 0usize;

        for e in 0..phase.epochs {
            let win = if p_idx == 3 {
                // Adversarial alternating: even = random write burst, odd = full scan
                if e % 2 == 0 {
                    WorkloadWindow {
                        full_scans: 0,
                        selective_filters: 0,
                        avg_selectivity: 0.5,
                        random_point_reads: 16,
                        random_writes: 64,
                        ram_pressure_ratio: 0.55,
                    }
                } else {
                    WorkloadWindow {
                        full_scans: 1,
                        selective_filters: 0,
                        avg_selectivity: 1.0,
                        random_point_reads: 0,
                        random_writes: 0,
                        ram_pressure_ratio: 0.55,
                    }
                }
            } else {
                phase.window
            };

            // 1. Static-Raw
            let c_raw = estimate_codec_cost(&hw, &profile, &win, CodecKind::RawU32, CodecKind::RawU32);
            p_raw_ns += c_raw.t_exec_ns();

            // 2. Static-Compressed (SplitPlane8_4)
            let c_comp = estimate_codec_cost(
                &hw,
                &profile,
                &win,
                CodecKind::SplitPlane8_4,
                CodecKind::SplitPlane8_4,
            );
            p_comp_ns += c_comp.t_exec_ns();

            // 3. Naive Greedy Re-Encoder (switches immediately to lowest t_exec_ns)
            let cur_est = estimate_codec_cost(&hw, &profile, &win, greedy_codec, greedy_codec);
            p_greedy_ns += cur_est.t_exec_ns();
            let ranked = rank_codecs(&hw, &profile, &win, greedy_codec);
            if let Some(best) = ranked.iter().min_by(|a, b| a.t_exec_ns().total_cmp(&b.t_exec_ns())) {
                if best.codec != greedy_codec {
                    let mig_ns = estimate_migration_cost_ns(&hw, &profile, greedy_codec, best.codec);
                    p_greedy_ns += mig_ns;
                    greedy_codec = best.codec;
                    p_greedy_mig += 1;
                }
            }

            // 4. AdaptiveBlockController (2-Competitive Ski-Rental)
            let dec = adaptive.observe_epoch(&win);
            p_adapt_ns += dec.epoch_total_ns;
            if dec.migrated {
                p_adapt_mig += 1;
            }
        }

        static_raw_total_ns += p_raw_ns;
        static_comp_total_ns += p_comp_ns;
        greedy_total_ns += p_greedy_ns;
        greedy_migrations += p_greedy_mig;

        println!(
            "  {:<26} | {:>13.3} | {:>14.3} | {:>14.3} ({:>4}) | {:>13.3} ({:>3})",
            phase.name,
            p_raw_ns * 1e-6,
            p_comp_ns * 1e-6,
            p_greedy_ns * 1e-6,
            p_greedy_mig,
            p_adapt_ns * 1e-6,
            p_adapt_mig
        );
    }

    println!("  ---------------------------+---------------+----------------+-----------------------+--------------------");
    println!(
        "  TOTAL (180 Epochs)         | {:>13.3} | {:>14.3} | {:>14.3} ({:>4}) | {:>13.3} ({:>3})",
        static_raw_total_ns * 1e-6,
        static_comp_total_ns * 1e-6,
        greedy_total_ns * 1e-6,
        greedy_migrations,
        (adaptive.cumulative_runtime_ns() + adaptive.cumulative_migration_ns()) * 1e-6,
        adaptive.migrations_count()
    );
    println!(
        "  Adaptive Final Codec: {:?} | Emergency Evictions: {} | Migration Overhead: {:.3} ms",
        adaptive.current_codec(),
        adaptive.emergency_evictions(),
        adaptive.cumulative_migration_ns() * 1e-6
    );
}
