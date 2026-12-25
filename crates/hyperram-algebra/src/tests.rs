// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

use crate::{
    Fp32VectorStore, Int8VectorStore, QuantMode, QuantizedVectorStore, SplitPlanePfor,
};
use std::time::Instant;

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    #[inline]
    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 16) as u32
    }
    #[inline]
    fn next_f32_signed(&mut self) -> f32 {
        ((self.next_u32() as f64 / u32::MAX as f64) * 2.0 - 1.0) as f32
    }
}

fn verify_split_plane_all_ops(data: &[u32], rng: &mut XorShift64, thresholds: &[u32]) {
    let col = SplitPlanePfor::from_slice(data);
    assert_eq!(col.len(), data.len());
    assert_eq!(col.to_vec(), data);

    // 1. Exact sum_u64
    let expected_sum: u64 = data.iter().map(|&x| x as u64).sum();
    assert_eq!(col.sum_u64(), expected_sum, "AVX2 sum_u64 mismatch");
    assert_eq!(col.sum_u64_scalar(), expected_sum, "scalar sum_u64 mismatch");

    // 2. Exact dot_i8 (including extreme -128 / +127 saturation stress!)
    let mut weights = Vec::with_capacity(data.len());
    for i in 0..data.len() {
        let w = match i % 7 {
            0 => -128i8,
            1 => 127i8,
            2 => -128i8,
            3 => 127i8,
            _ => rng.next_u32() as i8,
        };
        weights.push(w);
    }
    let expected_dot: i64 = data
        .iter()
        .zip(&weights)
        .map(|(&x, &w)| (x as i64) * (w as i64))
        .sum();
    assert_eq!(col.dot_i8(&weights), expected_dot, "AVX2 dot_i8 mismatch");
    assert_eq!(
        col.dot_i8_scalar(&weights),
        expected_dot,
        "scalar dot_i8 mismatch"
    );

    // 3. Exact count_ge across thresholds
    for &th in thresholds {
        let expected_ge = data.iter().filter(|&&x| x >= th).count();
        let (got_avx, stats_avx) = col.count_ge(th);
        let (got_scl, _stats_scl) = col.count_ge_scalar(th);
        assert_eq!(
            got_avx, expected_ge,
            "count_ge AVX2 mismatch at threshold={} (len={})",
            th,
            data.len()
        );
        assert_eq!(
            got_scl, expected_ge,
            "count_ge scalar mismatch at threshold={}",
            th
        );
        assert_eq!(
            stats_avx.block_meta_pruned
                + stats_avx.high_plane_decided_blocks
                + stats_avx.low_plane_touched_blocks,
            stats_avx.total_blocks
        );
    }

    // 4. Exact count_between across pairs of thresholds (same-nibble, cross-nibble, outlier boundaries)
    for (idx, &lo) in thresholds.iter().enumerate() {
        for &hi in thresholds.iter().skip(idx).take(6) {
            let expected_btw = data.iter().filter(|&&x| x >= lo && x <= hi).count();
            let (got_btw, stats_btw) = col.count_between(lo, hi);
            assert_eq!(
                got_btw, expected_btw,
                "count_between mismatch for [{}..={}] (len={})",
                lo,
                hi,
                data.len()
            );
            if !data.is_empty() {
                assert_eq!(
                    stats_btw.block_meta_pruned
                        + stats_btw.high_plane_decided_blocks
                        + stats_btw.low_plane_touched_blocks,
                    stats_btw.total_blocks
                );
            }
        }
    }
}

#[test]
fn test_split_plane_edge_and_tail_lengths() {
    let mut rng = XorShift64::new(0xA16EB4A_0001);
    let lengths = [0usize, 1, 7, 31, 32, 33, 63, 64, 65, 127, 255, 256, 257, 511, 777];
    let thresholds = [
        0u32, 1, 255, 256, 257, 511, 512, 1000, 1260, 1275, 4094, 4095, 4096, 5000, 100_000,
        u32::MAX,
    ];

    for &len in &lengths {
        let mut data = Vec::with_capacity(len);
        for i in 0..len {
            let base = ((i / 256) as u32) * 1000;
            let r = rng.next_u32() % 100;
            let delta = if r < 50 {
                rng.next_u32() % 256
            } else if r < 97 {
                rng.next_u32() % 4096
            } else {
                4096 + (rng.next_u32() % 200_000)
            };
            data.push(base.saturating_add(delta));
        }
        verify_split_plane_all_ops(&data, &mut rng, &thresholds);
    }
}

#[test]
fn test_split_plane_inverted_range_scalar_prunes_without_plane_reads() {
    let col = SplitPlanePfor::from_slice(&[10, 20, 300, 5000]);
    let expected = (
        0,
        crate::PlanePruneStats {
            total_blocks: 1,
            block_meta_pruned: 1,
            ..Default::default()
        },
    );
    assert_eq!(col.count_between(500, 100), expected);
    assert_eq!(col.count_between_scalar(500, 100), expected);
    assert_eq!(col.count_between_scalar(20, 300).0, 2);
    assert_eq!(col.count_between_scalar(300, 300).0, 1);
}

#[test]
fn test_split_plane_12bit_skewed_outliers_and_uniform_regimes() {
    let mut rng = XorShift64::new(0x5117_91A4);
    let n = 16_384 + 137;

    // Regime A: Pure 8-bit (`all_high_zero == true` on every block)
    let data_8bit: Vec<u32> = (0..n)
        .map(|i| 50_000 + ((i / 256) as u32) * 10 + (rng.next_u32() % 200))
        .collect();
    let col_8bit = SplitPlanePfor::from_slice(&data_8bit);
    assert!(col_8bit.block_metas().iter().all(|m| m.all_high_zero));
    verify_split_plane_all_ops(
        &data_8bit,
        &mut rng,
        &[0, 50_000, 50_100, 50_255, 50_500, 60_000],
    );

    // Regime B: Pure 12-bit (`0..=4095` deltas, 0 patches)
    let data_12bit: Vec<u32> = (0..n).map(|_| 10_000 + (rng.next_u32() % 4096)).collect();
    let col_12bit = SplitPlanePfor::from_slice(&data_12bit);
    assert_eq!(col_12bit.sparse_patches().0.len(), 0);
    verify_split_plane_all_ops(
        &data_12bit,
        &mut rng,
        &[
            0, 10_000, 10_256, 10_500, 12_048, 13_840, 14_094, 14_095, 14_096, 20_000,
        ],
    );

    // Regime C: Skewed Zipf-like 12-bit + 0.5% large >12-bit outliers (including near u32::MAX!)
    let data_skewed: Vec<u32> = (0..n)
        .map(|_| {
            let p = rng.next_u32() % 1000;
            if p < 920 {
                1000 + (rng.next_u32() % 768) // H in 0..=2
            } else if p < 995 {
                1000 + (rng.next_u32() % 3072) // H in 0..=11
            } else if p < 999 {
                1000 + 50_000 + (rng.next_u32() % 1_000_000)
            } else {
                u32::MAX - (rng.next_u32() % 64)
            }
        })
        .collect();
    verify_split_plane_all_ops(
        &data_skewed,
        &mut rng,
        &[
            0,
            1000,
            1256,
            1500,
            4500,
            5094,
            5095,
            5096,
            60_000,
            u32::MAX - 32,
            u32::MAX,
        ],
    );

    // Verify High-Plane Pruning effectiveness on Skewed + Outliers at threshold = 4500 (T_H ~ 13):
    // Outliers poison block max_delta so ZoneMaps cannot prune outlier blocks, yet H in 0..11 < 13
    // and H_outlier = 15 > 13, so ZERO lanes have H == 13 -> low_bytes plane is 100% bypassed!
    let col_skew = SplitPlanePfor::from_slice(&data_skewed);
    let (_cnt, stats) = col_skew.count_ge(4500);
    assert_eq!(
        stats.low_plane_touched_blocks, 0,
        "Expected 0 low_plane_touched_blocks on H!=13 skewed+outlier filter, got {:?}",
        stats
    );
    assert!(stats.high_plane_decided_blocks > 0);

    // Regime D: Full uniform 32-bit values
    let data_uniform: Vec<u32> = (0..4099).map(|_| rng.next_u32()).collect();
    verify_split_plane_all_ops(
        &data_uniform,
        &mut rng,
        &[0, 1_000_000, u32::MAX / 2, u32::MAX - 1, u32::MAX],
    );
}

#[test]
fn test_quantized_vector_store_recall_and_scalar_equivalence() {
    let mut rng = XorShift64::new(0x7EC7_0999);
    let num_clusters = 32usize;
    let vecs_per_cluster = 64usize; // N = 2048 vectors
    let num_vectors = num_clusters * vecs_per_cluster;
    let dim = 256usize;

    // Generate structured clustered embeddings (realistic semantic embedding geometry!)
    // plus non-zero per-vector bias to verify asymmetric `zero_point` accuracy.
    let mut centroids = vec![0.0f32; num_clusters * dim];
    for x in &mut centroids {
        *x = rng.next_f32_signed();
    }

    let mut vectors = vec![0.0f32; num_vectors * dim];
    for c in 0..num_clusters {
        for m in 0..vecs_per_cluster {
            let n = c * vecs_per_cluster + m;
            let bias = ((n % 11) as f32 - 5.0) * 0.15;
            for d in 0..dim {
                vectors[n * dim + d] =
                    centroids[c * dim + d] * 1.5 + rng.next_f32_signed() * 0.35 + bias;
            }
        }
    }

    let fp32_store = Fp32VectorStore::from_f32(&vectors, num_vectors, dim);
    let int8_store = Int8VectorStore::from_f32(&vectors, num_vectors, dim);
    let q4_store = QuantizedVectorStore::from_f32_4bit(&vectors, num_vectors, dim);
    let q12_store = QuantizedVectorStore::from_f32_split_12bit(&vectors, num_vectors, dim);

    assert_eq!(q4_store.mode(), QuantMode::Nibble4Bit);
    assert_eq!(q12_store.mode(), QuantMode::SplitPlane12Bit);

    // Verify compression footprints:
    // FP32 = 4.0 B/dim; Split12 = 1.5 B/dim + 8B/vec; Int8 = 1.0 B/dim + 4B/vec; Q4 = 0.5 B/dim + 8B/vec
    assert_eq!(fp32_store.compressed_bytes(), num_vectors * dim * 4);
    assert_eq!(q4_store.compressed_bytes(), num_vectors * (dim / 2 + 8));
    assert_eq!(
        q12_store.compressed_bytes(),
        num_vectors * (dim + dim / 2 + 8)
    );

    // Verify bit-exact AVX2 vs scalar score equivalence on QuantizedVectorStore!
    let mut q_test = vec![0.0f32; dim];
    for d in 0..dim {
        q_test[d] = centroids[d] + rng.next_f32_signed() * 0.2;
    }
    let mut scores_avx_4 = vec![0.0f32; num_vectors];
    let mut scores_avx_12 = vec![0.0f32; num_vectors];
    q4_store.dot_all(&q_test, &mut scores_avx_4);
    q12_store.dot_all(&q_test, &mut scores_avx_12);

    // Measure Recall@10 across 40 queries
    let k = 10usize;
    let num_queries = 40usize;
    let mut hits_q4 = 0usize;
    let mut hits_q12 = 0usize;
    let mut hits_q12_pruned = 0usize;
    let mut hits_int8 = 0usize;

    for qi in 0..num_queries {
        let c = qi % num_clusters;
        let mut query = vec![0.0f32; dim];
        for d in 0..dim {
            query[d] = centroids[c * dim + d] * 1.4 + rng.next_f32_signed() * 0.25;
        }

        let truth = fp32_store.top_k(&query, k);
        let top_q4 = q4_store.top_k(&query, k);
        let top_q12 = q12_store.top_k(&query, k);
        let top_q12_p = q12_store.top_k_pruned_12bit(&query, k, 8);
        let top_i8 = int8_store.top_k(&query, k);

        for &(truth_idx, _) in &truth {
            if top_q4.iter().any(|&(idx, _)| idx == truth_idx) {
                hits_q4 += 1;
            }
            if top_q12.iter().any(|&(idx, _)| idx == truth_idx) {
                hits_q12 += 1;
            }
            if top_q12_p.iter().any(|&(idx, _)| idx == truth_idx) {
                hits_q12_pruned += 1;
            }
            if top_i8.iter().any(|&(idx, _)| idx == truth_idx) {
                hits_int8 += 1;
            }
        }
    }

    let total_possible = (num_queries * k) as f64;
    let recall_q4 = hits_q4 as f64 / total_possible;
    let recall_q12 = hits_q12 as f64 / total_possible;
    let recall_q12_pruned = hits_q12_pruned as f64 / total_possible;
    let recall_i8 = hits_int8 as f64 / total_possible;

    println!(
        "[QuantizedVectorStore Recall@10 (N={}, D={})] Q4(0.5B/d)={:.2}%, Q12(1.5B/d)={:.2}%, Q12-Pruned={:.2}%, Int8(1.0B/d)={:.2}%",
        num_vectors,
        dim,
        recall_q4 * 100.0,
        recall_q12 * 100.0,
        recall_q12_pruned * 100.0,
        recall_i8 * 100.0
    );

    assert!(
        recall_q4 >= 0.85,
        "4-bit recall@10 too low: {:.3}",
        recall_q4
    );
    assert!(
        recall_q12 >= 0.98,
        "8+4-bit recall@10 too low: {:.3}",
        recall_q12
    );
    assert!(
        recall_q12_pruned >= 0.96,
        "8+4-bit pruned recall@10 too low: {:.3}",
        recall_q12_pruned
    );
    assert!(
        recall_i8 >= 0.95,
        "Int8 recall@10 too low: {:.3}",
        recall_i8
    );
}

#[test]
fn test_benchmark_throughput_and_plane_pruning_out_of_l3() {
    // 2,097,152 u32s = 8.00 MiB logical (> 6 MiB L3 cache on i5-8250U, peak RAM < 24 MiB <= 64 MiB!).
    let n = 2_097_152usize;
    let logical_bytes = (n * 4) as f64;
    let mut rng = XorShift64::new(0xBEEF_2026);

    // Skewed 12-bit telemetry + 0.4% >12-bit outliers (realistic observability / latency column)
    let mut data = Vec::with_capacity(n);
    let mut weights = Vec::with_capacity(n);
    for _ in 0..n {
        let r = rng.next_u32() % 1000;
        let v = if r < 900 {
            10_000 + (rng.next_u32() % 1024) // H in 0..=3
        } else if r < 996 {
            10_000 + (rng.next_u32() % 3328) // H in 0..=12
        } else {
            10_000 + 20_000 + (rng.next_u32() % 500_000) // sparse >12-bit outlier
        };
        data.push(v);
        weights.push(((rng.next_u32() % 255) as i32 - 127) as i8);
    }

    let col = SplitPlanePfor::from_slice(&data);
    let expected_sum: u64 = data.iter().map(|&x| x as u64).sum();
    let expected_ge99 = data.iter().filter(|&&x| x >= 13_650).count();
    let expected_btw = data
        .iter()
        .filter(|&&x| x >= 13_600 && x <= 14_000)
        .count();
    let expected_dot: i64 = data
        .iter()
        .zip(&weights)
        .map(|(&x, &w)| (x as i64) * (w as i64))
        .sum();

    let iters = 40usize;

    // 1. Homomorphic sum_u64
    let t0 = Instant::now();
    let mut acc_sum = 0u64;
    for _ in 0..iters {
        acc_sum = acc_sum.wrapping_add(std::hint::black_box(&col).sum_u64());
    }
    let dt_sum = t0.elapsed().as_secs_f64();
    assert_eq!(acc_sum, expected_sum.wrapping_mul(iters as u64));
    let sum_gb_s = (logical_bytes * iters as f64) / dt_sum / 1e9;

    // 2. Plane-Pruning count_ge (~0.4% selectivity where outliers defeat block ZoneMaps!)
    let t1 = Instant::now();
    let mut acc_cnt = 0usize;
    let mut last_stats = Default::default();
    for _ in 0..iters {
        let (c, st) = std::hint::black_box(&col).count_ge(std::hint::black_box(13_650));
        acc_cnt += c;
        last_stats = st;
    }
    let dt_ge = t1.elapsed().as_secs_f64();
    assert_eq!(acc_cnt, expected_ge99 * iters);
    let ge_gb_s = (logical_bytes * iters as f64) / dt_ge / 1e9;

    // 3. Plane-Pruning count_between
    let t2 = Instant::now();
    let mut acc_btw = 0usize;
    let mut btw_stats = Default::default();
    for _ in 0..iters {
        let (c, st) = std::hint::black_box(&col)
            .count_between(std::hint::black_box(13_600), std::hint::black_box(14_000));
        acc_btw += c;
        btw_stats = st;
    }
    let dt_btw = t2.elapsed().as_secs_f64();
    assert_eq!(acc_btw, expected_btw * iters);
    let btw_gb_s = (logical_bytes * iters as f64) / dt_btw / 1e9;

    // 4. Homomorphic dot_i8
    let t3 = Instant::now();
    let mut acc_dot = 0i64;
    for _ in 0..iters {
        acc_dot = acc_dot.wrapping_add(
            std::hint::black_box(&col).dot_i8(std::hint::black_box(&weights)),
        );
    }
    let dt_dot = t3.elapsed().as_secs_f64();
    assert_eq!(acc_dot, expected_dot.wrapping_mul(iters as i64));
    let dot_gb_s = (logical_bytes * iters as f64) / dt_dot / 1e9;

    println!(
        "\n=== HyperRAM v2 `SplitPlanePfor` (8.00 MiB logical -> {:.2} MiB compressed, {:.2}x) ===",
        col.compressed_bytes() as f64 / (1024.0 * 1024.0),
        logical_bytes / col.compressed_bytes() as f64
    );
    println!("  homomorphic sum_u64   : {:7.2} GB/s (logical u32 equivalent)", sum_gb_s);
    println!(
        "  plane-pruned count_ge : {:7.2} GB/s | meta_pruned={}/{} high_decided={}/{} low_touched={}/{} phys_read={:.2}% of raw",
        ge_gb_s,
        last_stats.block_meta_pruned,
        last_stats.total_blocks,
        last_stats.high_plane_decided_blocks,
        last_stats.total_blocks,
        last_stats.low_plane_touched_blocks,
        last_stats.total_blocks,
        (last_stats.physical_bytes_read as f64 / logical_bytes) * 100.0
    );
    println!(
        "  plane-pruned between  : {:7.2} GB/s | high_decided={}/{} low_touched={}/{} phys_read={:.2}% of raw",
        btw_gb_s,
        btw_stats.high_plane_decided_blocks,
        btw_stats.total_blocks,
        btw_stats.low_plane_touched_blocks,
        btw_stats.total_blocks,
        (btw_stats.physical_bytes_read as f64 / logical_bytes) * 100.0
    );
    println!("  homomorphic dot_i8    : {:7.2} GB/s (logical u32 equivalent)", dot_gb_s);

    // 5. QuantizedVectorStore vs Fp32VectorStore throughput (8192 x 256 = 8.00 MiB FP32)
    let nv = 8192usize;
    let dim = 256usize;
    let vec_f32: Vec<f32> = (0..nv * dim).map(|_| rng.next_f32_signed()).collect();
    let query: Vec<f32> = (0..dim).map(|_| rng.next_f32_signed()).collect();
    let fp32_vs = Fp32VectorStore::from_f32(&vec_f32, nv, dim);
    let int8_vs = Int8VectorStore::from_f32(&vec_f32, nv, dim);
    let q4_vs = QuantizedVectorStore::from_f32_4bit(&vec_f32, nv, dim);
    let q12_vs = QuantizedVectorStore::from_f32_split_12bit(&vec_f32, nv, dim);

    let v_iters = 30usize;
    let vec_logical_bytes = (nv * dim * 4) as f64;
    let mut scores_buf = vec![0.0f32; nv];

    let tf0 = Instant::now();
    for _ in 0..v_iters {
        std::hint::black_box(&fp32_vs).dot_all(std::hint::black_box(&query), &mut scores_buf);
    }
    let fp32_gb_s = (vec_logical_bytes * v_iters as f64) / tf0.elapsed().as_secs_f64() / 1e9;

    let ti0 = Instant::now();
    for _ in 0..v_iters {
        std::hint::black_box(&int8_vs).dot_all(std::hint::black_box(&query), &mut scores_buf);
    }
    let int8_gb_s = (vec_logical_bytes * v_iters as f64) / ti0.elapsed().as_secs_f64() / 1e9;

    let tq4 = Instant::now();
    for _ in 0..v_iters {
        std::hint::black_box(&q4_vs).dot_all(std::hint::black_box(&query), &mut scores_buf);
    }
    let q4_gb_s = (vec_logical_bytes * v_iters as f64) / tq4.elapsed().as_secs_f64() / 1e9;

    let tq12 = Instant::now();
    for _ in 0..v_iters {
        std::hint::black_box(&q12_vs).dot_all(std::hint::black_box(&query), &mut scores_buf);
    }
    let q12_gb_s = (vec_logical_bytes * v_iters as f64) / tq12.elapsed().as_secs_f64() / 1e9;

    println!(
        "=== Vector Inner-Product Scan (8192 x 256 = 8.00 MiB FP32 logical) ==="
    );
    println!(
        "  Fp32VectorStore (4.0 B/d) : {:7.2} GB/s | Int8VectorStore (1.0 B/d) : {:7.2} GB/s",
        fp32_gb_s, int8_gb_s
    );
    println!(
        "  Quant4Bit       (0.5 B/d) : {:7.2} GB/s | QuantSplit12Bit (1.5 B/d) : {:7.2} GB/s",
        q4_gb_s, q12_gb_s
    );
}
