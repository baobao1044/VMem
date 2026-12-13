// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Suite 2: `duel-competitors` — Research & Narrow-Type Arena (256 MiB Logical = 42.6x L3, 1T & 8T + RAPL).
//!
//! Head-to-head across 4 distributions:
//! - Dist A: Uniform 8-bit [0..255]
//! - Dist B: 12-bit Offset [100_000..104_095]
//! - Dist C: Skewed + 0.5% 32-bit Outliers
//! - Dist D: Selective Filter x >= T @ 1%, 10%, 50% selectivity + Fused Filter-Sum

use hyperram_algebra::SplitPlanePfor;
use hyperram_bitslice::BsiColumn;
use hyperram_competitors::{
    FastLanes1024, NativeU16Column, NativeU32Column, NativeU8Column, VortexCascadeColumn,
};
use hyperram_jit::{
    FusedExprSpecU8, JitBitPackSum, JitFusedExprU8, JitSplitPlaneFilterSum, JitSplitPlaneQuery,
    SplitPlane8_4Blocks,
};
use hyperram_profiler::ProfilerSession;
use hyperram_simd::SimdForArray;

use crate::common::{parallel_map_slices, print_mem_checkpoint, SplitMix64, MIB};

const TOTAL_ELEMS: usize = 67_108_864; // 67,108,864 u32 = 256 MiB logical
const LOGICAL_BYTES: usize = TOTAL_ELEMS * 4;
const SHARDS: usize = 8;
const SHARD_ELEMS: usize = TOTAL_ELEMS / SHARDS;
const ITERS: usize = 8; // 8 * 256 MiB = 2.0 GiB logical per measurement for clean RAPL delta

pub fn run() {
    println!("================================================================================");
    println!("  HYPERRAM v2 — SUITE 2: `duel-competitors` (256 MiB Logical = 42.6x L3, 1T & 8T)");
    println!("================================================================================");
    print_mem_checkpoint("duel-competitors start");

    run_dist_a();
    print_mem_checkpoint("after Dist A");

    run_dist_b();
    print_mem_checkpoint("after Dist B");

    run_dist_c();
    print_mem_checkpoint("after Dist C");

    run_dist_d();
    print_mem_checkpoint("after Dist D");
}

fn bench_1t_8t<T, F1, F8>(
    session: &mut ProfilerSession,
    name: &str,
    phys_bytes: usize,
    shards: &[T],
    expected: u64,
    op_1t: F1,
    op_8t: F8,
) where
    T: Sync,
    F1: Fn(&T) -> u64 + Sync,
    F8: Fn(&T) -> u64 + Sync,
{
    let total_logical = LOGICAL_BYTES * ITERS;
    // Warmup 1 pass
    let warm: u64 = shards.iter().map(&op_1t).sum();
    assert_eq!(warm, expected, "{name} warmup mismatch");

    let (res1, prof1) = session.profile(|| {
        let mut acc = 0u64;
        for _ in 0..ITERS {
            let s: u64 = shards.iter().map(&op_1t).sum();
            assert_eq!(s, expected, "{name} 1T mismatch");
            acc ^= s;
        }
        acc
    });
    std::hint::black_box(res1);

    let (res8, prof8) = session.profile(|| {
        let mut acc = 0u64;
        for _ in 0..ITERS {
            let parts = parallel_map_slices(shards, SHARDS, |_, sh| op_8t(sh));
            let s: u64 = parts.into_iter().sum();
            assert_eq!(s, expected, "{name} 8T mismatch");
            acc ^= s;
        }
        acc
    });
    std::hint::black_box(res8);

    let gb1 = (total_logical as f64 * 1e-9) / prof1.wall_sec.max(1e-9);
    let gb8 = (total_logical as f64 * 1e-9) / prof8.wall_sec.max(1e-9);
    let ratio = LOGICAL_BYTES as f64 / phys_bytes.max(1) as f64;

    println!(
        "  {:<28} | {:>6.1} MiB ({:>4.2}x) | 1T: {:>6.2} GB/s ({:>5.3} J) | 8T: {:>6.2} GB/s ({:>5.3} J)",
        name,
        phys_bytes as f64 / MIB as f64,
        ratio,
        gb1,
        prof1.pkg_joules,
        gb8,
        prof8.pkg_joules
    );
}

fn print_duel_header(title: &str) {
    println!("\n{title}");
    println!(
        "  {:<28} | {:<15} | {:<23} | {:<23}",
        "Competitor", "Phys RAM (Comp)", "1-Thread (GB/s, Pkg J)", "8-Thread (GB/s, Pkg J)"
    );
    println!(
        "  -----------------------------+-----------------+-------------------------+------------------------"
    );
}

// ============================================================================
// Dist A: Uniform 8-bit [0..255]
// ============================================================================
fn run_dist_a() {
    let mut raw = Vec::with_capacity(TOTAL_ELEMS);
    let mut rng = SplitMix64::new(0xA111_2222_3333_4444);
    let mut expected_sum = 0u64;
    let mut expected_cnt_230 = 0u64;
    for _ in 0..TOTAL_ELEMS {
        let v = (rng.next_u32() & 0xFF) as u32;
        expected_sum += v as u64;
        if v >= 230 {
            expected_cnt_230 += 1;
        }
        raw.push(v);
    }

    let mut session = ProfilerSession::new();
    print_duel_header("[Dist A] Uniform 8-bit [0..255] — Full sum_u64 (256 MiB Logical)");

    // NativeU8Column
    {
        let shards: Vec<NativeU8Column> = raw
            .chunks(SHARD_ELEMS)
            .map(|c| NativeU8Column::from_slice(c))
            .collect();
        let phys: usize = shards.iter().map(|s| s.compressed_bytes()).sum();
        bench_1t_8t(
            &mut session,
            "NativeU8Column",
            phys,
            &shards,
            expected_sum,
            |s| s.sum_u64(),
            |s| s.sum_u64(),
        );
    }
    // NativeU16Column
    {
        let shards: Vec<NativeU16Column> = raw
            .chunks(SHARD_ELEMS)
            .map(|c| NativeU16Column::from_slice(c))
            .collect();
        let phys: usize = shards.iter().map(|s| s.compressed_bytes()).sum();
        bench_1t_8t(
            &mut session,
            "NativeU16Column",
            phys,
            &shards,
            expected_sum,
            |s| s.sum_u64(),
            |s| s.sum_u64(),
        );
    }
    // NativeU32Column
    {
        let shards: Vec<NativeU32Column> = raw
            .chunks(SHARD_ELEMS)
            .map(|c| NativeU32Column::from_slice(c))
            .collect();
        let phys: usize = shards.iter().map(|s| s.compressed_bytes()).sum();
        bench_1t_8t(
            &mut session,
            "NativeU32Column",
            phys,
            &shards,
            expected_sum,
            |s| s.sum_u64(),
            |s| s.sum_u64(),
        );
    }
    // HyperRAM v1 (SimdForArray)
    {
        let shards: Vec<SimdForArray> = raw
            .chunks(SHARD_ELEMS)
            .map(|c| SimdForArray::from_slice(c))
            .collect();
        let phys: usize = shards.iter().map(|s| s.compressed_bytes()).sum();
        bench_1t_8t(
            &mut session,
            "HyperRAM v1 (SimdForArray)",
            phys,
            &shards,
            expected_sum,
            |s| s.sum_u64(),
            |s| s.sum_u64(),
        );
    }
    // FastLanes-1024
    {
        let shards: Vec<FastLanes1024> = raw
            .chunks(SHARD_ELEMS)
            .map(|c| FastLanes1024::from_slice(c))
            .collect();
        let phys: usize = shards.iter().map(|s| s.compressed_bytes()).sum();
        bench_1t_8t(
            &mut session,
            "FastLanes-1024",
            phys,
            &shards,
            expected_sum,
            |s| s.sum_u64(),
            |s| s.sum_u64(),
        );
    }
    // BitWeaving-V / BsiColumn
    {
        let shards: Vec<BsiColumn> = raw
            .chunks(SHARD_ELEMS)
            .map(|c| BsiColumn::from_slice(c))
            .collect();
        let phys: usize = shards.iter().map(|s| s.compressed_bytes()).sum();
        bench_1t_8t(
            &mut session,
            "BitWeaving-V (BsiColumn)",
            phys,
            &shards,
            expected_sum,
            |s| s.sum_u64(),
            |s| s.sum_u64(),
        );
    }
    // VortexCascade
    {
        let shards: Vec<VortexCascadeColumn> = raw
            .chunks(SHARD_ELEMS)
            .map(|c| VortexCascadeColumn::from_slice(c))
            .collect();
        let phys: usize = shards.iter().map(|s| s.compressed_bytes()).sum();
        bench_1t_8t(
            &mut session,
            "VortexCascade",
            phys,
            &shards,
            expected_sum,
            |s| s.sum_u64(),
            |s| s.sum_u64(),
        );
    }
    // HyperRAM v2 SplitPlanePfor
    {
        let shards: Vec<SplitPlanePfor> = raw
            .chunks(SHARD_ELEMS)
            .map(|c| SplitPlanePfor::from_slice(c))
            .collect();
        let phys: usize = shards.iter().map(|s| s.compressed_bytes()).sum();
        bench_1t_8t(
            &mut session,
            "HyperRAM v2 SplitPlanePfor",
            phys,
            &shards,
            expected_sum,
            |s| s.sum_u64(),
            |s| s.sum_u64(),
        );
    }
    // HyperRAM v2 W^X AVX2 JIT (JitBitPackSum 8-bit)
    {
        let jit = JitBitPackSum::compile(8, 0).expect("JIT 8-bit compile");
        let shards: Vec<Vec<u8>> = raw
            .chunks(SHARD_ELEMS)
            .map(|c| jit.pack_slice(c))
            .collect();
        let phys: usize = shards.iter().map(|s| s.len()).sum();
        bench_1t_8t(
            &mut session,
            "HyperRAM v2 JIT (BitPack8)",
            phys,
            &shards,
            expected_sum,
            |s| jit.sum_packed(s, SHARD_ELEMS),
            |s| jit.sum_packed(s, SHARD_ELEMS),
        );
    }

    // Also quick 10% selective filter on Dist A (x >= 230) comparing NativeU8 vs JitFusedExprU8
    println!("  [Dist A Bonus] Selective Filter (x >= 230, ~10% sel) — NativeU8 vs W^X JitFusedExprU8:");
    {
        let shards: Vec<NativeU8Column> = raw
            .chunks(SHARD_ELEMS)
            .map(|c| NativeU8Column::from_slice(c))
            .collect();
        let phys: usize = shards.iter().map(|s| s.compressed_bytes()).sum();
        bench_1t_8t(
            &mut session,
            "NativeU8 count_ge(230)",
            phys,
            &shards,
            expected_cnt_230,
            |s| s.count_ge(230) as u64,
            |s| s.count_ge(230) as u64,
        );
        let jit_expr = JitFusedExprU8::compile_count_only(FusedExprSpecU8 {
            lo: 230,
            hi: 255,
            bit_mask: 0,
            bit_pat: 0,
        })
        .expect("JitFusedExprU8 compile_count_only");
        bench_1t_8t(
            &mut session,
            "W^X JitFusedExprU8(>=230)",
            phys,
            &shards,
            expected_cnt_230,
            |s| jit_expr.execute_count(s.as_bytes()),
            |s| jit_expr.execute_count(s.as_bytes()),
        );
    }

    drop(raw);
}

// ============================================================================
// Dist B: 12-bit Offset [100_000..104_095]
// ============================================================================
fn run_dist_b() {
    let mut raw = Vec::with_capacity(TOTAL_ELEMS);
    let mut rng = SplitMix64::new(0xB111_2222_3333_4444);
    let mut expected_sum = 0u64;
    for _ in 0..TOTAL_ELEMS {
        let v = 100_000u32 + (rng.next_u32() & 0x0FFF);
        expected_sum += v as u64;
        raw.push(v);
    }

    let mut session = ProfilerSession::new();
    print_duel_header("[Dist B] 12-bit Offset [100_000..104_095] — Full sum_u64 (256 MiB Logical)");

    // NativeU8Column cannot represent 12-bit range without overflow -> explicitly noted
    println!(
        "  {:<28} | N/A (12-bit > u8) | Overflows 8-bit native   | Overflows 8-bit native",
        "NativeU8Column"
    );

    {
        let shards: Vec<NativeU16Column> = raw
            .chunks(SHARD_ELEMS)
            .map(|c| NativeU16Column::from_slice(c))
            .collect();
        let phys: usize = shards.iter().map(|s| s.compressed_bytes()).sum();
        bench_1t_8t(
            &mut session,
            "NativeU16Column (+base)",
            phys,
            &shards,
            expected_sum,
            |s| s.sum_u64(),
            |s| s.sum_u64(),
        );
    }
    {
        let shards: Vec<NativeU32Column> = raw
            .chunks(SHARD_ELEMS)
            .map(|c| NativeU32Column::from_slice(c))
            .collect();
        let phys: usize = shards.iter().map(|s| s.compressed_bytes()).sum();
        bench_1t_8t(
            &mut session,
            "NativeU32Column",
            phys,
            &shards,
            expected_sum,
            |s| s.sum_u64(),
            |s| s.sum_u64(),
        );
    }
    {
        let shards: Vec<SimdForArray> = raw
            .chunks(SHARD_ELEMS)
            .map(|c| SimdForArray::from_slice(c))
            .collect();
        let phys: usize = shards.iter().map(|s| s.compressed_bytes()).sum();
        bench_1t_8t(
            &mut session,
            "HyperRAM v1 (SimdForArray)",
            phys,
            &shards,
            expected_sum,
            |s| s.sum_u64(),
            |s| s.sum_u64(),
        );
    }
    {
        let shards: Vec<FastLanes1024> = raw
            .chunks(SHARD_ELEMS)
            .map(|c| FastLanes1024::from_slice(c))
            .collect();
        let phys: usize = shards.iter().map(|s| s.compressed_bytes()).sum();
        bench_1t_8t(
            &mut session,
            "FastLanes-1024",
            phys,
            &shards,
            expected_sum,
            |s| s.sum_u64(),
            |s| s.sum_u64(),
        );
    }
    {
        let shards: Vec<BsiColumn> = raw
            .chunks(SHARD_ELEMS)
            .map(|c| BsiColumn::from_slice(c))
            .collect();
        let phys: usize = shards.iter().map(|s| s.compressed_bytes()).sum();
        bench_1t_8t(
            &mut session,
            "BitWeaving-V (BsiColumn)",
            phys,
            &shards,
            expected_sum,
            |s| s.sum_u64(),
            |s| s.sum_u64(),
        );
    }
    {
        let shards: Vec<VortexCascadeColumn> = raw
            .chunks(SHARD_ELEMS)
            .map(|c| VortexCascadeColumn::from_slice(c))
            .collect();
        let phys: usize = shards.iter().map(|s| s.compressed_bytes()).sum();
        bench_1t_8t(
            &mut session,
            "VortexCascade",
            phys,
            &shards,
            expected_sum,
            |s| s.sum_u64(),
            |s| s.sum_u64(),
        );
    }
    {
        let shards: Vec<SplitPlanePfor> = raw
            .chunks(SHARD_ELEMS)
            .map(|c| SplitPlanePfor::from_slice(c))
            .collect();
        let phys: usize = shards.iter().map(|s| s.compressed_bytes()).sum();
        bench_1t_8t(
            &mut session,
            "HyperRAM v2 SplitPlanePfor",
            phys,
            &shards,
            expected_sum,
            |s| s.sum_u64(),
            |s| s.sum_u64(),
        );
    }
    {
        let shards: Vec<SplitPlane8_4Blocks> = raw
            .chunks(SHARD_ELEMS)
            .map(|c| SplitPlane8_4Blocks::from_u32_with_base(c, 100_000))
            .collect();
        let phys: usize = shards
            .iter()
            .map(|s| s.high_nibbles().len() + s.low_bytes().len())
            .sum();
        let jit = JitSplitPlaneFilterSum::compile(JitSplitPlaneQuery::for_absolute_range(
            100_000, 100_000, 104_095, 1, 0,
        ))
        .expect("JIT SplitPlane full sum");
        bench_1t_8t(
            &mut session,
            "HyperRAM v2 W^X JIT (8+4)",
            phys,
            &shards,
            expected_sum,
            |s| jit.execute(s).transformed_sum,
            |s| jit.execute(s).transformed_sum,
        );
    }

    drop(raw);
}

// ============================================================================
// Dist C: Skewed + 0.5% 32-bit Outliers
// ============================================================================
fn run_dist_c() {
    let mut raw = Vec::with_capacity(TOTAL_ELEMS);
    let mut rng = SplitMix64::new(0xC111_2222_3333_4444);
    let mut expected_sum = 0u64;
    for i in 0..TOTAL_ELEMS {
        let v = if (i % 200) == 0 {
            1_000_000u32 + (rng.next_u32() % 49_000_000)
        } else {
            100_000u32 + (rng.next_u32() & 0xFF)
        };
        expected_sum += v as u64;
        raw.push(v);
    }

    let mut session = ProfilerSession::new();
    print_duel_header("[Dist C] Skewed + 0.5% 32-bit Outliers — Full sum_u64 (256 MiB Logical)");
    println!(
        "  {:<28} | N/A (32-bit outliers) | Overflows 8/16-bit native | Overflows 8/16-bit native",
        "NativeU8 / NativeU16"
    );

    {
        let shards: Vec<NativeU32Column> = raw
            .chunks(SHARD_ELEMS)
            .map(|c| NativeU32Column::from_slice(c))
            .collect();
        let phys: usize = shards.iter().map(|s| s.compressed_bytes()).sum();
        bench_1t_8t(
            &mut session,
            "NativeU32Column",
            phys,
            &shards,
            expected_sum,
            |s| s.sum_u64(),
            |s| s.sum_u64(),
        );
    }
    {
        let shards: Vec<SimdForArray> = raw
            .chunks(SHARD_ELEMS)
            .map(|c| SimdForArray::from_slice(c))
            .collect();
        let phys: usize = shards.iter().map(|s| s.compressed_bytes()).sum();
        bench_1t_8t(
            &mut session,
            "HyperRAM v1 (SimdForArray)",
            phys,
            &shards,
            expected_sum,
            |s| s.sum_u64(),
            |s| s.sum_u64(),
        );
    }
    {
        let shards: Vec<FastLanes1024> = raw
            .chunks(SHARD_ELEMS)
            .map(|c| FastLanes1024::from_slice(c))
            .collect();
        let phys: usize = shards.iter().map(|s| s.compressed_bytes()).sum();
        bench_1t_8t(
            &mut session,
            "FastLanes-1024 (PFOR)",
            phys,
            &shards,
            expected_sum,
            |s| s.sum_u64(),
            |s| s.sum_u64(),
        );
    }
    {
        let shards: Vec<BsiColumn> = raw
            .chunks(SHARD_ELEMS)
            .map(|c| BsiColumn::from_slice(c))
            .collect();
        let phys: usize = shards.iter().map(|s| s.compressed_bytes()).sum();
        bench_1t_8t(
            &mut session,
            "BitWeaving-V (BsiColumn)",
            phys,
            &shards,
            expected_sum,
            |s| s.sum_u64(),
            |s| s.sum_u64(),
        );
    }
    {
        let shards: Vec<VortexCascadeColumn> = raw
            .chunks(SHARD_ELEMS)
            .map(|c| VortexCascadeColumn::from_slice(c))
            .collect();
        let phys: usize = shards.iter().map(|s| s.compressed_bytes()).sum();
        bench_1t_8t(
            &mut session,
            "VortexCascade",
            phys,
            &shards,
            expected_sum,
            |s| s.sum_u64(),
            |s| s.sum_u64(),
        );
    }
    {
        let shards: Vec<SplitPlanePfor> = raw
            .chunks(SHARD_ELEMS)
            .map(|c| SplitPlanePfor::from_slice(c))
            .collect();
        let phys: usize = shards.iter().map(|s| s.compressed_bytes()).sum();
        bench_1t_8t(
            &mut session,
            "HyperRAM v2 SplitPlanePfor",
            phys,
            &shards,
            expected_sum,
            |s| s.sum_u64(),
            |s| s.sum_u64(),
        );
    }

    drop(raw);
}

// ============================================================================
// Dist D: Selective Filter x >= T @ 1%, 10%, 50% + Fused Filter-Sum
// ============================================================================
fn run_dist_d() {
    // 12-bit Uniform [100_000..104_095]
    let mut raw = Vec::with_capacity(TOTAL_ELEMS);
    let mut rng = SplitMix64::new(0xD111_2222_3333_4444);
    for _ in 0..TOTAL_ELEMS {
        raw.push(100_000u32 + (rng.next_u32() & 0x0FFF));
    }

    // Thresholds for ~1%, ~10%, ~50% selectivity over [100_000..104_095]
    let specs: [(&str, u32); 3] = [
        ("1% Selectivity", 104_055),
        ("10% Selectivity", 103_686),
        ("50% Selectivity", 102_048),
    ];

    let mut session = ProfilerSession::new();

    for &(sel_label, thresh) in &specs {
        let mut expected_cnt = 0u64;
        let mut expected_fsum = 0u64;
        for &v in &raw {
            if v >= thresh {
                expected_cnt += 1;
                expected_fsum += v as u64;
            }
        }

        print_duel_header(&format!(
            "[Dist D — {sel_label}] count_ge({thresh}) (256 MiB Logical)"
        ));

        {
            let shards: Vec<NativeU16Column> = raw
                .chunks(SHARD_ELEMS)
                .map(|c| NativeU16Column::from_slice(c))
                .collect();
            let phys: usize = shards.iter().map(|s| s.compressed_bytes()).sum();
            bench_1t_8t(
                &mut session,
                "NativeU16 count_ge",
                phys,
                &shards,
                expected_cnt,
                |s| s.count_ge(thresh) as u64,
                |s| s.count_ge(thresh) as u64,
            );
        }
        {
            let shards: Vec<NativeU32Column> = raw
                .chunks(SHARD_ELEMS)
                .map(|c| NativeU32Column::from_slice(c))
                .collect();
            let phys: usize = shards.iter().map(|s| s.compressed_bytes()).sum();
            bench_1t_8t(
                &mut session,
                "NativeU32 count_ge",
                phys,
                &shards,
                expected_cnt,
                |s| s.count_ge(thresh) as u64,
                |s| s.count_ge(thresh) as u64,
            );
        }
        {
            let shards: Vec<SimdForArray> = raw
                .chunks(SHARD_ELEMS)
                .map(|c| SimdForArray::from_slice(c))
                .collect();
            let phys: usize = shards.iter().map(|s| s.compressed_bytes()).sum();
            bench_1t_8t(
                &mut session,
                "HyperRAM v1 count_ge",
                phys,
                &shards,
                expected_cnt,
                |s| s.count_ge(thresh) as u64,
                |s| s.count_ge(thresh) as u64,
            );
        }
        {
            let shards: Vec<FastLanes1024> = raw
                .chunks(SHARD_ELEMS)
                .map(|c| FastLanes1024::from_slice(c))
                .collect();
            let phys: usize = shards.iter().map(|s| s.compressed_bytes()).sum();
            bench_1t_8t(
                &mut session,
                "FastLanes-1024 count_ge",
                phys,
                &shards,
                expected_cnt,
                |s| s.count_ge(thresh) as u64,
                |s| s.count_ge(thresh) as u64,
            );
        }
        {
            let shards: Vec<BsiColumn> = raw
                .chunks(SHARD_ELEMS)
                .map(|c| BsiColumn::from_slice(c))
                .collect();
            let phys: usize = shards.iter().map(|s| s.compressed_bytes()).sum();
            bench_1t_8t(
                &mut session,
                "BitWeaving-V Bsi count_ge",
                phys,
                &shards,
                expected_cnt,
                |s| s.count_ge(thresh).0 as u64,
                |s| s.count_ge(thresh).0 as u64,
            );
        }
        {
            let shards: Vec<VortexCascadeColumn> = raw
                .chunks(SHARD_ELEMS)
                .map(|c| VortexCascadeColumn::from_slice(c))
                .collect();
            let phys: usize = shards.iter().map(|s| s.compressed_bytes()).sum();
            bench_1t_8t(
                &mut session,
                "VortexCascade count_ge",
                phys,
                &shards,
                expected_cnt,
                |s| s.count_ge(thresh) as u64,
                |s| s.count_ge(thresh) as u64,
            );
        }
        {
            let shards: Vec<SplitPlanePfor> = raw
                .chunks(SHARD_ELEMS)
                .map(|c| SplitPlanePfor::from_slice(c))
                .collect();
            let phys: usize = shards.iter().map(|s| s.compressed_bytes()).sum();
            bench_1t_8t(
                &mut session,
                "SplitPlanePfor count_ge",
                phys,
                &shards,
                expected_cnt,
                |s| s.count_ge(thresh).0 as u64,
                |s| s.count_ge(thresh).0 as u64,
            );
        }
        {
            let shards: Vec<SplitPlane8_4Blocks> = raw
                .chunks(SHARD_ELEMS)
                .map(|c| SplitPlane8_4Blocks::from_u32_with_base(c, 100_000))
                .collect();
            let phys: usize = shards
                .iter()
                .map(|s| s.high_nibbles().len() + s.low_bytes().len())
                .sum();
            let jit = JitSplitPlaneFilterSum::compile(JitSplitPlaneQuery::for_absolute_range(
                100_000, thresh, 104_095, 1, 0,
            ))
            .expect("JIT SplitPlane filter");
            bench_1t_8t(
                &mut session,
                "W^X JIT Fused Filter-Count",
                phys,
                &shards,
                expected_cnt,
                |s| jit.execute(s).count,
                |s| jit.execute(s).count,
            );
            bench_1t_8t(
                &mut session,
                "W^X JIT Fused Filter-Sum",
                phys,
                &shards,
                expected_fsum,
                |s| jit.execute(s).transformed_sum,
                |s| jit.execute(s).transformed_sum,
            );
        }
    }

    drop(raw);
}
