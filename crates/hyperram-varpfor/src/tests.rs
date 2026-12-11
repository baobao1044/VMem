// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

use crate::{
    max_packed_value, VarWidthPforColumn, CANDIDATE_WIDTHS, VARPFOR_BLOCK_LEN,
};
use std::hint::black_box;
use std::time::Instant;

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }
}

#[test]
fn test_all_13_candidate_widths_pure_and_with_outliers() {
    let mut rng = SplitMix64::new(0x50ED_2026_0001_ABCD);

    for &bw in &CANDIDATE_WIDTHS {
        // 1 full 1024-block + 1 partial 333-element tail block
        let len = VARPFOR_BLOCK_LEN + 333;
        let base = 10_000u32;
        let mut data = Vec::with_capacity(len);

        for i in 0..len {
            let delta = if bw == 0 {
                0
            } else if bw == 32 {
                match i % 8 {
                    0 => 0,
                    1 => u32::MAX - base,
                    2 => 0x8000_0000 - base,
                    _ => rng.next_u32() % (u32::MAX - base),
                }
            } else {
                let hi = (1u32 << bw) - 1;
                // Keep >= 25% of elements in the upper half `[2^(bw-1)..2^bw - 1]` so no narrower
                // candidate width can win via PFOR exceptions!
                match i % 4 {
                    0 => 0,
                    1 => hi,
                    _ => rng.next_u32() & hi,
                }
            };
            data.push(base + delta);
        }

        let col = VarWidthPforColumn::from_slice(&data);
        assert_eq!(col.len(), len);
        assert_eq!(
            col.block_metas()[0].bit_width,
            bw,
            "expected selector to pick exact candidate width bw={}",
            bw
        );
        let hist = col.width_histogram();
        assert_eq!(hist[bw as usize], 2, "expected both blocks at bw={}", bw);
        assert_eq!(col.to_vec(), data, "roundtrip mismatch at pure bw={}", bw);

        let exp_sum: u64 = data.iter().map(|&x| x as u64).sum();
        assert_eq!(col.sum_u64(), exp_sum, "AVX2 sum mismatch at bw={}", bw);
        assert_eq!(col.sum_u64_scalar(), exp_sum, "scalar sum mismatch at bw={}", bw);
        assert_eq!(col.sum_u64_mt(4), exp_sum, "mt sum mismatch at bw={}", bw);

        let max_slot = max_packed_value(bw);
        let mid = base.saturating_add(max_slot / 2);
        let top = base.saturating_add(max_slot);
        let thresholds = [
            0u32,
            base - 1,
            base,
            base + 1,
            mid,
            top.saturating_sub(1),
            top,
            top.saturating_add(1),
            0x8000_0000,
            u32::MAX,
        ];

        for &th in &thresholds {
            let exp_ge = data.iter().filter(|&&x| x >= th).count();
            assert_eq!(col.count_ge(th), exp_ge, "count_ge AVX2 bw={} th={}", bw, th);
            assert_eq!(
                col.count_ge_scalar(th),
                exp_ge,
                "count_ge scalar bw={} th={}",
                bw,
                th
            );
            assert_eq!(
                col.count_ge_mt(th, 4),
                exp_ge,
                "count_ge_mt bw={} th={}",
                bw,
                th
            );
        }

        for (i, &lo) in thresholds.iter().enumerate() {
            for &hi in thresholds.iter().skip(i) {
                let exp_btw = data.iter().filter(|&&x| x >= lo && x <= hi).count();
                assert_eq!(
                    col.count_between(lo, hi),
                    exp_btw,
                    "count_between AVX2 bw={} [{}..={}]",
                    bw,
                    lo,
                    hi
                );
                assert_eq!(
                    col.count_between_scalar(lo, hi),
                    exp_btw,
                    "count_between scalar bw={} [{}..={}]",
                    bw,
                    lo,
                    hi
                );
                assert_eq!(
                    col.count_between_mt(lo, hi, 3),
                    exp_btw,
                    "count_between_mt bw={} [{}..={}]",
                    bw,
                    lo,
                    hi
                );
            }
        }

        // Now inject ~0.6% huge 32-bit outliers into non-0, non-32 blocks and verify saturated-sentinel
        // patching + boundary predicates around `base + M_b`!
        if bw >= 1 && bw <= 16 {
            for k in (17..len).step_by(173) {
                data[k] = if k % 2 == 0 {
                    u32::MAX - (k as u32 % 19)
                } else {
                    base + max_slot + 1 + (rng.next_u32() % 5_000_000)
                };
            }
            let col_exc = VarWidthPforColumn::from_slice(&data);
            assert_eq!(
                col_exc.block_metas()[0].bit_width,
                bw,
                "expected width bw={} preserved under 0.6% outliers",
                bw
            );
            assert!(col_exc.total_exceptions() > 0);
            assert_eq!(col_exc.to_vec(), data, "outlier roundtrip mismatch bw={}", bw);

            let exp_sum_exc: u64 = data.iter().map(|&x| x as u64).sum();
            assert_eq!(col_exc.sum_u64(), exp_sum_exc);
            assert_eq!(col_exc.sum_u64_scalar(), exp_sum_exc);
            assert_eq!(col_exc.sum_u64_mt(4), exp_sum_exc);

            let exc_thresholds = [
                0u32,
                base,
                base + 1,
                mid,
                base + max_slot - 1,
                base + max_slot,
                base + max_slot + 1,
                base + max_slot + 2,
                base + 2_500_000,
                u32::MAX - 10,
                u32::MAX,
            ];
            for (i, &lo) in exc_thresholds.iter().enumerate() {
                let exp_ge = data.iter().filter(|&&x| x >= lo).count();
                assert_eq!(col_exc.count_ge(lo), exp_ge, "exc count_ge bw={} th={}", bw, lo);
                assert_eq!(col_exc.count_ge_scalar(lo), exp_ge);
                for &hi in exc_thresholds.iter().skip(i) {
                    let exp_btw = data.iter().filter(|&&x| x >= lo && x <= hi).count();
                    assert_eq!(
                        col_exc.count_between(lo, hi),
                        exp_btw,
                        "exc count_between bw={} [{}..={}]",
                        bw,
                        lo,
                        hi
                    );
                    assert_eq!(col_exc.count_between_scalar(lo, hi), exp_btw);
                }
            }
        }
    }
}

#[test]
fn test_edge_lengths_empty_and_mixed_heterogeneous_blocks() {
    let empty = VarWidthPforColumn::from_slice(&[]);
    assert_eq!(empty.len(), 0);
    assert!(empty.is_empty());
    assert_eq!(empty.compressed_bytes(), 0);
    assert_eq!(empty.sum_u64(), 0);
    assert_eq!(empty.count_ge(0), 0);
    assert_eq!(empty.count_between(0, u32::MAX), 0);
    assert_eq!(empty.count_between(100, 50), 0);

    let mut rng = SplitMix64::new(0xED6E_CA5E_9999);
    for &len in &[1usize, 7, 15, 31, 32, 33, 127, 255, 512, 1023, 1024, 1025, 2049] {
        let data: Vec<u32> = (0..len)
            .map(|i| {
                if i % 199 == 0 {
                    u32::MAX - (i as u32 % 7)
                } else {
                    500 + (rng.next_u32() & 0x1F)
                }
            })
            .collect();
        let col = VarWidthPforColumn::from_slice(&data);
        assert_eq!(col.to_vec(), data);
        assert_eq!(col.sum_u64(), data.iter().map(|&x| x as u64).sum::<u64>());
        assert_eq!(
            col.count_between(500, 515),
            data.iter().filter(|&&x| (500..=515).contains(&x)).count()
        );
        assert_eq!(col.count_between(600, 100), 0);
    }
}

#[test]
fn test_dist_c_16mib_compression_ratio_and_avx2_throughput() {
    // 16.00 MiB logical (`4,194,304` u32s).
    // Peak memory guard: `data` (16.00 MiB) + `col` (~2.6 MiB, zero Vec doubling!) = ~18.6 MiB <= 24 MiB!
    const N: usize = 4_194_304;
    let logical_bytes = (N * 4) as f64;
    let mut rng = SplitMix64::new(0xD157_C000_2026_0003);

    // Dist C: Skewed 4-6 bit core + 0.5% 32-bit outliers across blocks:
    // - 50% of blocks: 4-bit core (`0..16`) + 0.5% 32-bit outliers
    // - 25% of blocks: 5-bit core (`0..32`) + 0.5% 32-bit outliers
    // - 25% of blocks: 6-bit core (`0..64`) + 0.5% 32-bit outliers
    let mut data = Vec::with_capacity(N);
    let mut truth_sum = 0u64;
    let mut truth_ge = 0usize;
    let mut truth_btw = 0usize;
    let thr_ge = 100_020u32;
    let (btw_lo, btw_hi) = (100_005u32, 100_030u32);

    for i in 0..N {
        let blk = i >> 10;
        let r = rng.next_u32();
        let v = if (i % 200) == 0 {
            // 0.5% 32-bit outliers
            1_000_000u32 + (r % 500_000_000)
        } else {
            let core_mask = match blk & 3 {
                0 | 1 => 0x0F, // 4-bit core
                2 => 0x1F,     // 5-bit core
                _ => 0x3F,     // 6-bit core
            };
            100_000u32 + (r & core_mask)
        };
        truth_sum += v as u64;
        if v >= thr_ge {
            truth_ge += 1;
        }
        if v >= btw_lo && v <= btw_hi {
            truth_btw += 1;
        }
        data.push(v);
    }

    let col = VarWidthPforColumn::from_slice(&data);
    // Spot-check random access before immediately dropping the 16 MiB raw buffer to keep RAM minimal!
    for idx in [0usize, 1, 200, 1023, 1024, 2048, N / 2, N - 200, N - 1] {
        assert_eq!(col.get(idx), data[idx]);
    }
    drop(data);

    let ratio = col.compression_ratio();
    let hist = col.width_histogram();

    // Verify 100% bit-exactness across 1T, scalar, and 4T multi-threaded kernels!
    assert_eq!(col.sum_u64(), truth_sum);
    assert_eq!(col.sum_u64_scalar(), truth_sum);
    assert_eq!(col.sum_u64_mt(4), truth_sum);
    assert_eq!(col.count_ge(thr_ge), truth_ge);
    assert_eq!(col.count_ge_scalar(thr_ge), truth_ge);
    assert_eq!(col.count_ge_mt(thr_ge, 4), truth_ge);
    assert_eq!(col.count_between(btw_lo, btw_hi), truth_btw);
    assert_eq!(col.count_between_scalar(btw_lo, btw_hi), truth_btw);
    assert_eq!(col.count_between_mt(btw_lo, btw_hi, 4), truth_btw);

    let iters = 24usize;

    let t0 = Instant::now();
    let mut acc_s = 0u64;
    for _ in 0..iters {
        acc_s = acc_s.wrapping_add(black_box(&col).sum_u64());
    }
    let sum_1t_gbs = (logical_bytes * iters as f64) / t0.elapsed().as_secs_f64() / 1e9;
    black_box(acc_s);

    let t1 = Instant::now();
    let mut acc_smt = 0u64;
    for _ in 0..iters {
        acc_smt = acc_smt.wrapping_add(black_box(&col).sum_u64_mt(4));
    }
    let sum_4t_gbs = (logical_bytes * iters as f64) / t1.elapsed().as_secs_f64() / 1e9;
    black_box(acc_smt);

    let t2 = Instant::now();
    let mut acc_c = 0usize;
    for _ in 0..iters {
        acc_c = acc_c.wrapping_add(black_box(&col).count_ge(black_box(thr_ge)));
    }
    let ge_1t_gbs = (logical_bytes * iters as f64) / t2.elapsed().as_secs_f64() / 1e9;
    black_box(acc_c);

    let t3 = Instant::now();
    let mut acc_cmt = 0usize;
    for _ in 0..iters {
        acc_cmt = acc_cmt.wrapping_add(black_box(&col).count_ge_mt(black_box(thr_ge), 4));
    }
    let ge_4t_gbs = (logical_bytes * iters as f64) / t3.elapsed().as_secs_f64() / 1e9;
    black_box(acc_cmt);

    let t4 = Instant::now();
    let mut acc_b = 0usize;
    for _ in 0..iters {
        acc_b = acc_b.wrapping_add(
            black_box(&col).count_between(black_box(btw_lo), black_box(btw_hi)),
        );
    }
    let btw_1t_gbs = (logical_bytes * iters as f64) / t4.elapsed().as_secs_f64() / 1e9;
    black_box(acc_b);

    println!(
        "\n=== HyperRAM v3 VarWidthPforColumn on 16.00 MiB Dist C (4-6 bit core + 0.5% 32-bit outliers) ==="
    );
    println!(
        "  Compressed: {:.2} MiB / 16.00 MiB = {:.2}x (exceptions={}) | vs SplitPlanePfor fixed ~2.51x",
        col.compressed_bytes() as f64 / (1024.0 * 1024.0),
        ratio,
        col.total_exceptions()
    );
    println!(
        "  Width Histogram: b=4: {} blks, b=5: {} blks, b=6: {} blks",
        hist[4], hist[5], hist[6]
    );
    println!(
        "  Throughput (logical GB/s): sum_u64 1T={:.2} GB/s, 4T={:.2} GB/s | count_ge 1T={:.2} GB/s, 4T={:.2} GB/s | count_between 1T={:.2} GB/s",
        sum_1t_gbs, sum_4t_gbs, ge_1t_gbs, ge_4t_gbs, btw_1t_gbs
    );

    assert!(
        ratio >= 3.8,
        "Dist C compression ratio {:.3}x must be >= 3.8x",
        ratio
    );
    assert!(hist[4] > 0 && hist[5] > 0 && hist[6] > 0);
}
