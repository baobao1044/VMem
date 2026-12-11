// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Sub-Suite 1 (`bench-dist-c` — Checkbox 1):
//! Adaptive Variable-Width PFOR (`VarWidthPforColumn`) Conquering `Dist C`
//! (`64.00 MiB` = `16,777,216 x u32` = `10.67x` L3 Cache).
//!
//! Evaluates TWO canonical `Dist C` outlier regimes:
//! 1. **Dist C1**: Skewed `4-6 bit` core (`50%` 4-bit, `25%` 5-bit, `25%` 6-bit) + `0.5%` 32-bit outliers.
//! 2. **Dist C2**: Multi-Regime Mixed `0/2/4/6/8/12-bit` blocks + `0.5%` 32-bit outliers.
//!
//! Compares head-to-head (building and dropping one competitor at a time so peak host RAM stays
//! `<= 75 MiB << 140 MiB`):
//! - `NativeU32Column`
//! - `HyperRAM v2 SplitPlanePfor (fixed 8+4)`
//! - `FastLanes-1024 PFOR`
//! - `VortexCascade`
//! - **`HyperRAM v3 VarWidthPforColumn`**

use hyperram_algebra::SplitPlanePfor;
use hyperram_competitors::{FastLanes1024, NativeU32Column, VortexCascadeColumn};
use hyperram_profiler::ProfilerSession;
use hyperram_varpfor::{VarWidthPforColumn, CANDIDATE_WIDTHS};

use crate::common::{
    parallel_map_slices, profile_window_rapl, SplitMix64, SuiteMemGuard, WindowProfile, MIB,
};

pub const DIST_C_FULL_ELEMS: usize = 16_777_216; // 64.00 MiB = 10.67x L3 Cache (6 MiB)
const SHARDS: usize = 8;
const BASE_OFFSET: u32 = 100_000;
const COUNT_GE_THRESHOLD: u32 = 100_020;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistCRegime {
    /// Skewed 4-6 bit core (50% 4b, 25% 5b, 25% 6b) + 0.5% 32-bit outliers.
    Skewed4To6BitOutliers,
    /// Multi-Regime Mixed 0/2/4/6/8/12-bit blocks + 0.5% overall 32-bit outliers.
    MultiRegimeMixed0To12BitOutliers,
}

impl DistCRegime {
    pub const fn title(self) -> &'static str {
        match self {
            Self::Skewed4To6BitOutliers => {
                "Dist C1: Skewed 4-6 bit Core + 0.5% 32-bit Outliers"
            }
            Self::MultiRegimeMixed0To12BitOutliers => {
                "Dist C2: Multi-Regime Mixed 0/2/4/6/8/12-bit + 0.5% 32-bit Outliers"
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct CompetitorDistCRow {
    pub name: &'static str,
    pub physical_bytes: usize,
    pub compression_ratio: f64,
    pub sum_1t: WindowProfile,
    pub sum_8t: WindowProfile,
    pub count_ge_1t: WindowProfile,
    pub count_ge_8t: WindowProfile,
}

#[derive(Debug, Clone)]
pub struct DistCRegimeReport {
    pub regime: DistCRegime,
    pub total_elems: usize,
    pub logical_bytes: usize,
    pub truth_sum: u64,
    pub truth_count_ge: usize,
    pub rows: Vec<CompetitorDistCRow>,
    pub varpfor_width_histogram: [usize; 33],
    pub varpfor_exceptions: usize,
}

/// Deterministically fills one shard (`shard_elems` `u32`s starting at `global_start`)
/// so `8.00 MiB` shards can be streamed without holding a simultaneous `64 MiB` raw buffer
/// alongside `64 MiB` `NativeU32Column`.
fn fill_dist_c_shard(
    regime: DistCRegime,
    global_start: usize,
    out: &mut [u32],
) -> (u64, usize) {
    let mut sum = 0u64;
    let mut cnt_ge = 0usize;

    for (local_i, slot) in out.iter_mut().enumerate() {
        let i = global_start + local_i;
        let blk = i >> 10;
        let mut rng = SplitMix64::new((i as u64).wrapping_add(0xD157_C003_2026_0001));
        let r = rng.next_u32();

        let v = match regime {
            DistCRegime::Skewed4To6BitOutliers => {
                if (i % 200) == 0 {
                    // Exact 0.5% 32-bit outliers
                    1_000_000u32 + (r % 500_000_000)
                } else {
                    let mask = match blk & 3 {
                        0 | 1 => 0x0F, // 4-bit core [0..15]
                        2 => 0x1F,     // 5-bit core [0..31]
                        _ => 0x3F,     // 6-bit core [0..63]
                    };
                    BASE_OFFSET + (r & mask)
                }
            }
            DistCRegime::MultiRegimeMixed0To12BitOutliers => {
                let mode = blk % 6;
                if mode == 0 {
                    // Constant 0-bit idle regime (0 payload bytes, O(1) Constant block!)
                    BASE_OFFSET + 8
                } else if (i % 167) == 0 {
                    // ~0.6% outliers on the 5/6 active blocks => ~0.50% overall 32-bit outliers!
                    1_500_000u32 + (r % 750_000_000)
                } else {
                    let hi = match mode {
                        1 => 0x003, // 2-bit [0..3]
                        2 => 0x00F, // 4-bit [0..15]
                        3 => 0x03F, // 6-bit [0..63]
                        4 => 0x0FF, // 8-bit [0..255]
                        _ => 0xFFF, // 12-bit [0..4095]
                    };
                    // Ensure upper half of each regime's dynamic range is populated cleanly.
                    let delta = match local_i & 3 {
                        0 => 0,
                        1 => hi,
                        _ => r & hi,
                    };
                    BASE_OFFSET + delta
                }
            }
        };

        *slot = v;
        sum += v as u64;
        if v >= COUNT_GE_THRESHOLD {
            cnt_ge += 1;
        }
    }

    (sum, cnt_ge)
}

#[allow(clippy::too_many_arguments)]
fn profile_sharded_competitor<T, FS, FC>(
    session: &mut ProfilerSession,
    name: &'static str,
    logical_bytes: usize,
    phys_bytes: usize,
    shards: &[T],
    truth_sum: u64,
    truth_cnt_ge: usize,
    min_window_ms: u64,
    sum_fn: FS,
    cnt_fn: FC,
) -> CompetitorDistCRow
where
    T: Sync,
    FS: Fn(&T) -> u64 + Sync,
    FC: Fn(&T, u32) -> usize + Sync,
{
    assert_eq!(
        shards.iter().map(&sum_fn).sum::<u64>(),
        truth_sum,
        "{name} 1T sum_u64 mismatch"
    );
    assert_eq!(
        parallel_map_slices(shards, SHARDS, |_, s| sum_fn(s))
            .into_iter()
            .sum::<u64>(),
        truth_sum,
        "{name} 8T sum_u64 mismatch"
    );
    assert_eq!(
        shards
            .iter()
            .map(|s| cnt_fn(s, COUNT_GE_THRESHOLD))
            .sum::<usize>(),
        truth_cnt_ge,
        "{name} 1T count_ge mismatch"
    );
    assert_eq!(
        parallel_map_slices(shards, SHARDS, |_, s| cnt_fn(s, COUNT_GE_THRESHOLD))
            .into_iter()
            .sum::<usize>(),
        truth_cnt_ge,
        "{name} 8T count_ge mismatch"
    );

    let sum_1t = profile_window_rapl(session, logical_bytes, min_window_ms, 2, || {
        shards.iter().map(&sum_fn).sum::<u64>()
    });
    let sum_8t = profile_window_rapl(session, logical_bytes, min_window_ms, 2, || {
        parallel_map_slices(shards, SHARDS, |_, s| sum_fn(s))
            .into_iter()
            .sum::<u64>()
    });
    let count_ge_1t = profile_window_rapl(session, logical_bytes, min_window_ms, 2, || {
        shards
            .iter()
            .map(|s| cnt_fn(s, COUNT_GE_THRESHOLD) as u64)
            .sum::<u64>()
    });
    let count_ge_8t = profile_window_rapl(session, logical_bytes, min_window_ms, 2, || {
        parallel_map_slices(shards, SHARDS, |_, s| cnt_fn(s, COUNT_GE_THRESHOLD) as u64)
            .into_iter()
            .sum::<u64>()
    });

    CompetitorDistCRow {
        name,
        physical_bytes: phys_bytes,
        compression_ratio: logical_bytes as f64 / phys_bytes.max(1) as f64,
        sum_1t,
        sum_8t,
        count_ge_1t,
        count_ge_8t,
    }
}

pub fn run_dist_c_regime(
    guard: &mut SuiteMemGuard,
    session: &mut ProfilerSession,
    regime: DistCRegime,
    total_elems: usize,
    min_window_ms: u64,
) -> DistCRegimeReport {
    assert!(total_elems >= SHARDS && total_elems % SHARDS == 0);
    let shard_elems = total_elems / SHARDS;
    let logical_bytes = total_elems * 4;
    let mut rows = Vec::with_capacity(5);

    let mut truth_sum = 0u64;
    let mut truth_count_ge = 0usize;

    // 1. NativeU32Column (streamed 1 shard at a time: 64 MiB + 8 MiB temp = 72 MiB peak!)
    {
        let mut tmp = vec![0u32; shard_elems];
        let mut shards = Vec::with_capacity(SHARDS);
        for s in 0..SHARDS {
            let (ps, pc) = fill_dist_c_shard(regime, s * shard_elems, &mut tmp);
            truth_sum += ps;
            truth_count_ge += pc;
            shards.push(NativeU32Column::from_slice(&tmp));
        }
        drop(tmp);
        guard.sample("DistC NativeU32 built");
        let phys: usize = shards.iter().map(|c| c.compressed_bytes()).sum();
        rows.push(profile_sharded_competitor(
            session,
            "NativeU32Column",
            logical_bytes,
            phys,
            &shards,
            truth_sum,
            truth_count_ge,
            min_window_ms,
            |c| c.sum_u64(),
            |c, thr| c.count_ge(thr),
        ));
        drop(shards);
    }

    // 2. HyperRAM v2 SplitPlanePfor (fixed 8+4)
    {
        let mut tmp = vec![0u32; shard_elems];
        let mut shards = Vec::with_capacity(SHARDS);
        for s in 0..SHARDS {
            let _ = fill_dist_c_shard(regime, s * shard_elems, &mut tmp);
            shards.push(SplitPlanePfor::from_slice(&tmp));
        }
        drop(tmp);
        guard.sample("DistC SplitPlanePfor built");
        let phys: usize = shards.iter().map(|c| c.compressed_bytes()).sum();
        rows.push(profile_sharded_competitor(
            session,
            "HyperRAM v2 SplitPlanePfor",
            logical_bytes,
            phys,
            &shards,
            truth_sum,
            truth_count_ge,
            min_window_ms,
            |c| c.sum_u64(),
            |c, thr| c.count_ge(thr).0,
        ));
        drop(shards);
    }

    // 3. FastLanes-1024 PFOR
    {
        let mut tmp = vec![0u32; shard_elems];
        let mut shards = Vec::with_capacity(SHARDS);
        for s in 0..SHARDS {
            let _ = fill_dist_c_shard(regime, s * shard_elems, &mut tmp);
            shards.push(FastLanes1024::from_slice(&tmp));
        }
        drop(tmp);
        guard.sample("DistC FastLanes-1024 built");
        let phys: usize = shards.iter().map(|c| c.compressed_bytes()).sum();
        rows.push(profile_sharded_competitor(
            session,
            "FastLanes-1024 PFOR",
            logical_bytes,
            phys,
            &shards,
            truth_sum,
            truth_count_ge,
            min_window_ms,
            |c| c.sum_u64(),
            |c, thr| c.count_ge(thr),
        ));
        drop(shards);
    }

    // 4. VortexCascade
    {
        let mut tmp = vec![0u32; shard_elems];
        let mut shards = Vec::with_capacity(SHARDS);
        for s in 0..SHARDS {
            let _ = fill_dist_c_shard(regime, s * shard_elems, &mut tmp);
            shards.push(VortexCascadeColumn::from_slice(&tmp));
        }
        drop(tmp);
        guard.sample("DistC VortexCascade built");
        let phys: usize = shards.iter().map(|c| c.compressed_bytes()).sum();
        rows.push(profile_sharded_competitor(
            session,
            "VortexCascade",
            logical_bytes,
            phys,
            &shards,
            truth_sum,
            truth_count_ge,
            min_window_ms,
            |c| c.sum_u64(),
            |c, thr| c.count_ge(thr),
        ));
        drop(shards);
    }

    // 5. HyperRAM v3 VarWidthPforColumn (built across 8 shards OR single column — let's build
    //    8 shards for zero-64MiB-raw-buffer parity AND aggregate exact width histogram, OR test
    //    VarWidthPforColumn's native `_mt(8)` directly on a single column!
    //    Wait: single `raw` (64 MiB) + `VarWidthPforColumn` (~10 MiB, zero Vec doubling) = 74 MiB <= 140 MiB!
    //    Using a single monolithic `VarWidthPforColumn` exercises `col.sum_u64()`, `col.sum_u64_mt(8)`,
    //    `col.count_ge()`, `col.count_ge_mt(8)`, and `col.width_histogram()` directly!)
    let (varpfor_row, varpfor_width_histogram, varpfor_exceptions) = {
        let mut raw = vec![0u32; total_elems];
        for s in 0..SHARDS {
            let start = s * shard_elems;
            let _ = fill_dist_c_shard(regime, start, &mut raw[start..start + shard_elems]);
        }
        let col = VarWidthPforColumn::from_slice(&raw);
        // Spot-check O(1) random access before immediately freeing the 64 MiB raw buffer!
        for idx in [0usize, 1, 200, 1023, 1024, total_elems / 2, total_elems - 1] {
            assert_eq!(col.get(idx), raw[idx]);
        }
        guard.sample("DistC VarWidthPforColumn peak (with raw)");
        drop(raw);
        guard.sample("DistC VarWidthPforColumn steady (raw dropped)");

        assert_eq!(col.sum_u64(), truth_sum);
        assert_eq!(col.sum_u64_mt(8), truth_sum);
        assert_eq!(col.count_ge(COUNT_GE_THRESHOLD), truth_count_ge);
        assert_eq!(col.count_ge_mt(COUNT_GE_THRESHOLD, 8), truth_count_ge);

        let phys = col.compressed_bytes();
        let hist = col.width_histogram();
        let exc = col.total_exceptions();

        let sum_1t = profile_window_rapl(session, logical_bytes, min_window_ms, 2, || {
            col.sum_u64()
        });
        let sum_8t = profile_window_rapl(session, logical_bytes, min_window_ms, 2, || {
            col.sum_u64_mt(8)
        });
        let count_ge_1t = profile_window_rapl(session, logical_bytes, min_window_ms, 2, || {
            col.count_ge(COUNT_GE_THRESHOLD) as u64
        });
        let count_ge_8t = profile_window_rapl(session, logical_bytes, min_window_ms, 2, || {
            col.count_ge_mt(COUNT_GE_THRESHOLD, 8) as u64
        });

        let row = CompetitorDistCRow {
            name: "HyperRAM v3 VarWidthPfor",
            physical_bytes: phys,
            compression_ratio: col.compression_ratio(),
            sum_1t,
            sum_8t,
            count_ge_1t,
            count_ge_8t,
        };
        drop(col);
        (row, hist, exc)
    };
    rows.push(varpfor_row);

    DistCRegimeReport {
        regime,
        total_elems,
        logical_bytes,
        truth_sum,
        truth_count_ge,
        rows,
        varpfor_width_histogram,
        varpfor_exceptions,
    }
}

fn print_regime_report(rep: &DistCRegimeReport) {
    println!(
        "\n--- {} ({:.2} MiB Logical = {} x u32, count_ge >= {}) ---",
        rep.regime.title(),
        rep.logical_bytes as f64 / MIB as f64,
        rep.total_elems,
        COUNT_GE_THRESHOLD
    );
    println!(
        "  Verified Ground Truth: sum_u64 = {} | count_ge({}) = {} ({:.2}% sel)",
        rep.truth_sum,
        COUNT_GE_THRESHOLD,
        rep.truth_count_ge,
        (rep.truth_count_ge as f64 * 100.0) / (rep.total_elems as f64)
    );
    println!(
        "  {:<26} | {:>15} | {:>21} | {:>21} | {:>21} | {:>21}",
        "Codec / Engine",
        "Phys MiB (Comp)",
        "sum_u64 1T (GB/s, mJ)",
        "sum_u64 8T (GB/s, mJ)",
        "cnt_ge 1T (GB/s, mJ)",
        "cnt_ge 8T (GB/s, mJ)"
    );
    println!(
        "  ---------------------------+-----------------+-----------------------+-----------------------+-----------------------+----------------------"
    );
    for r in &rep.rows {
        println!(
            "  {:<26} | {:>6.2} ({:>5.2}x) | {:>6.2} GB/s ({:>5.1}mJ) | {:>6.2} GB/s ({:>5.1}mJ) | {:>6.2} GB/s ({:>5.1}mJ) | {:>6.2} GB/s ({:>5.1}mJ)",
            r.name,
            r.physical_bytes as f64 / MIB as f64,
            r.compression_ratio,
            r.sum_1t.logical_gbps,
            r.sum_1t.pkg_mj,
            r.sum_8t.logical_gbps,
            r.sum_8t.pkg_mj,
            r.count_ge_1t.logical_gbps,
            r.count_ge_1t.pkg_mj,
            r.count_ge_8t.logical_gbps,
            r.count_ge_8t.pkg_mj,
        );
    }

    let mut hist_parts = Vec::new();
    for &bw in &CANDIDATE_WIDTHS {
        let cnt = rep.varpfor_width_histogram[bw as usize];
        if cnt > 0 {
            hist_parts.push(format!("b={bw}: {cnt} blks"));
        }
    }
    println!(
        "  VarWidthPfor Width Histogram ({} exceptions = {:.3}%): [{}]",
        rep.varpfor_exceptions,
        (rep.varpfor_exceptions as f64 * 100.0) / (rep.total_elems as f64),
        hist_parts.join(", ")
    );
}

pub fn run() {
    println!("================================================================================");
    println!("  [CHECKBOX 1] `bench-dist-c` — Adaptive Variable-Width PFOR Conquering Dist C");
    println!("  Dataset: 64.00 MiB (16,777,216 x u32 = 10.67x L3 Cache) | Live Intel RAPL");
    println!("================================================================================");
    let mut guard = SuiteMemGuard::enter("bench-dist-c");
    let mut session = ProfilerSession::new();

    let rep1 = run_dist_c_regime(
        &mut guard,
        &mut session,
        DistCRegime::Skewed4To6BitOutliers,
        DIST_C_FULL_ELEMS,
        70,
    );
    print_regime_report(&rep1);
    drop(rep1);

    let rep2 = run_dist_c_regime(
        &mut guard,
        &mut session,
        DistCRegime::MultiRegimeMixed0To12BitOutliers,
        DIST_C_FULL_ELEMS,
        70,
    );
    print_regime_report(&rep2);
    drop(rep2);
    drop(session);

    let _ = guard.finish();
}
