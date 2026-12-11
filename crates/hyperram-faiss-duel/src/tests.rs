// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

use crate::common::{dot_f32, dot_f32_scalar, l2_sq_f32, l2_sq_f32_scalar, MetricType};
use crate::duel::{run_faiss_vs_hyper_duel, DuelDataset};
use crate::faiss_flat_sq::{FaissFlatFp32, FaissSq4, FaissSq8};
use crate::faiss_pq_ivf::{FaissIvfSq8, FaissPqAdc};
use crate::hyper_vector_v3::{HyperSearchParams, HyperVectorV3, PlaneLayout};

#[test]
fn test_avx2_distance_and_adc_lut_exactness() {
    // Test non-multiple-of-32 dimension (D = 96, M = 12 -> dsub = 8) to exercise AVX2 + tails!
    let ds = DuelDataset::generate_clustered(512, 16, 96, 16, 0xCAFE_BABE_1234);
    let dim = ds.dim;

    // 1. Verify AVX2 L2 & InnerProduct match scalar reference within FP32 rounding.
    for q_idx in 0..ds.num_queries {
        let q = &ds.queries[q_idx * dim..(q_idx + 1) * dim];
        for i in 0..32 {
            let v = &ds.vectors[i * dim..(i + 1) * dim];
            let l2_simd = l2_sq_f32(q, v);
            let l2_ref = l2_sq_f32_scalar(q, v);
            assert!(
                (l2_simd - l2_ref).abs() <= 1e-4 * l2_ref.abs().max(1.0),
                "L2 mismatch: simd={l2_simd} vs ref={l2_ref}"
            );

            let ip_simd = dot_f32(q, v);
            let ip_ref = dot_f32_scalar(q, v);
            assert!(
                (ip_simd - ip_ref).abs() <= 1e-4 * ip_ref.abs().max(1.0),
                "IP mismatch: simd={ip_simd} vs ref={ip_ref}"
            );
        }
    }

    // 2. Verify FaissPqAdc ADC LUT distance equals exact distance to reconstructed PQ vector!
    for metric in [MetricType::L2, MetricType::InnerProduct] {
        let pq = FaissPqAdc::train_and_add(&ds.vectors, ds.num_vectors, dim, 12, metric, 10, 0x7777);
        let q = &ds.queries[0..dim];
        let top = pq.search(q, 10);
        assert_eq!(top.len(), 10);
        for &(id, adc_score) in &top {
            let recon = pq.reconstruct(id);
            let exact_to_recon = match metric {
                MetricType::L2 => l2_sq_f32_scalar(q, &recon),
                MetricType::InnerProduct => dot_f32_scalar(q, &recon),
            };
            assert!(
                (adc_score - exact_to_recon).abs() <= 1e-3 * exact_to_recon.abs().max(1.0),
                "PQ ADC score ({adc_score}) must match exact distance to reconstructed PQ vector ({exact_to_recon})"
            );
        }
    }

    // 3. Verify FaissSq8 & FaissSq4 distances match exact distance to their reconstructed vectors!
    for metric in [MetricType::L2, MetricType::InnerProduct] {
        let sq8 = FaissSq8::train_and_add(&ds.vectors, ds.num_vectors, dim, metric);
        let sq4 = FaissSq4::train_and_add(&ds.vectors, ds.num_vectors, dim, metric);
        let q = &ds.queries[dim..2 * dim];

        for &(id, score) in &sq8.search(q, 5) {
            let recon = sq8.reconstruct(id);
            let expected = match metric {
                MetricType::L2 => l2_sq_f32_scalar(q, &recon),
                MetricType::InnerProduct => dot_f32_scalar(q, &recon),
            };
            assert!(
                (score - expected).abs() <= 1e-3 * expected.abs().max(1.0),
                "SQ8 score {score} != expected {expected}"
            );
        }

        for &(id, score) in &sq4.search(q, 5) {
            let recon = sq4.reconstruct(id);
            let expected = match metric {
                MetricType::L2 => l2_sq_f32_scalar(q, &recon),
                MetricType::InnerProduct => dot_f32_scalar(q, &recon),
            };
            assert!(
                (score - expected).abs() <= 1e-3 * expected.abs().max(1.0),
                "SQ4 score {score} != expected {expected}"
            );
        }
    }
}

#[test]
fn test_hyper_vector_v3_plane_pruning_telemetry_and_non64_dim() {
    let ds = DuelDataset::generate_clustered(600, 24, 96, 16, 0x9988_7766);
    let flat = FaissFlatFp32::new(&ds.vectors, ds.num_vectors, ds.dim, MetricType::L2);

    let hyper = HyperVectorV3::train_and_add(
        &ds.vectors,
        ds.num_vectors,
        ds.dim,
        16,
        PlaneLayout::Split8Plus4,
        MetricType::L2,
        HyperSearchParams {
            nprobe: 6,
            shortlist_rerank: 20,
        },
        12,
        0x4242,
    );

    let q = &ds.queries[0..ds.dim];
    let gt = flat.search(q, 10);
    let (res, tel) = hyper.search_with_params(
        q,
        10,
        HyperSearchParams {
            nprobe: 6,
            shortlist_rerank: 20,
        },
    );
    assert_eq!(res.len(), 10);
    assert!(tel.candidates_scanned_high_plane > 20);
    assert_eq!(tel.candidates_refined_low_plane, 20);
    assert!(
        tel.low_plane_skip_ratio > 0.75,
        "expected >75% Low-Plane DRAM skip ratio, got {:.3}",
        tel.low_plane_skip_ratio
    );

    // Pure Stage-2 High-Plane mode (`shortlist_rerank = 0`) must touch 0 Low-Plane bytes!
    let (res_stage2_only, tel0) = hyper.search_with_params(
        q,
        10,
        HyperSearchParams {
            nprobe: 6,
            shortlist_rerank: 0,
        },
    );
    assert_eq!(res_stage2_only.len(), 10);
    assert_eq!(tel0.low_plane_bytes_read, 0);
    assert!((tel0.low_plane_skip_ratio - 1.0).abs() < 1e-12);

    // Full probe + rerank on Split8+4 should recover exact top-1 neighbor on non-64 dim.
    let (res_full, _) = hyper.search_with_params(
        q,
        10,
        HyperSearchParams {
            nprobe: 16,
            shortlist_rerank: 128,
        },
    );
    assert_eq!(res_full[0].0, gt[0].0);
}

#[test]
fn test_full_faiss_vs_hyper_vector_v3_iso_recall_duel_l2_and_ip() {
    // 4,096 x 128-dim FP32 vectors = 2.00 MiB ground truth; total simultaneous RAM across all 6 indexes < 9 MiB (<< 24 MiB low-commit guard!).
    let ds = DuelDataset::generate_clustered(4_096, 120, 128, 32, 0x2026_1211_FA15_5003);

    for metric in [MetricType::L2, MetricType::InnerProduct] {
        let report = run_faiss_vs_hyper_duel(&ds, metric, 16, 32, 12, 0xBEEF_1337);
        println!("\n{}", report.format_table());

        assert_eq!(report.rows[0].metrics.recall_at_1, 1.0);
        assert_eq!(report.rows[0].metrics.recall_at_10, 1.0);
        assert_eq!(report.rows[0].metrics.precision_at_10, 1.0);

        // Check memory compression ordering (including full M*256*dsub PQ float32 codebook):
        // FP32 (2,097,152 B) > SQ8 (525,312 B = 3.99x) > SQ4 (263,168 B = 7.97x) > PQ-16 (65,536 B codes + 131,072 B codebook = 196,608 B = 10.67x),
        // and HyperVectorV3 Split8+4 (868,352 B = 2.42x) & Split4+4 (606,208 B = 3.46x).
        let sq8_row = &report.rows[1];
        let sq4_row = &report.rows[2];
        let pq_row = &report.rows[3];
        assert!(sq8_row.compression_ratio_vs_fp32 > 3.8);
        assert!(sq4_row.compression_ratio_vs_fp32 > 7.5);
        assert!(pq_row.compression_ratio_vs_fp32 > 10.0);
        assert!(sq8_row.metrics.recall_at_10 >= 0.90);
        assert!(pq_row.metrics.recall_at_10 >= 0.35);

        // Verify Iso-Recall curve [0.85, 0.95, 0.99, 1.00] on HyperVectorV3!
        assert_eq!(report.iso_recall_points.len(), 4);
        let r85 = &report.iso_recall_points[0];
        let r95 = &report.iso_recall_points[1];
        let r99 = &report.iso_recall_points[2];
        let r100 = &report.iso_recall_points[3];

        assert!(
            r85.hyper_8plus4.metrics.recall_at_10 >= 0.85,
            "HyperV3-8+4 failed R@10>=0.85 ({:?}): got {:.4}",
            metric,
            r85.hyper_8plus4.metrics.recall_at_10
        );
        assert!(
            r95.hyper_8plus4.metrics.recall_at_10 >= 0.95,
            "HyperV3-8+4 failed R@10>=0.95 ({:?}): got {:.4}",
            metric,
            r95.hyper_8plus4.metrics.recall_at_10
        );
        assert!(
            r99.hyper_8plus4.metrics.recall_at_10 >= 0.99,
            "HyperV3-8+4 failed R@10>=0.99 ({:?}): got {:.4}",
            metric,
            r99.hyper_8plus4.metrics.recall_at_10
        );
        assert!(
            r100.hyper_8plus4.metrics.recall_at_10 >= 0.998,
            "HyperV3-8+4 failed R@10~1.00 ({:?}): got {:.4}",
            metric,
            r100.hyper_8plus4.metrics.recall_at_10
        );

        // Verify Split4+4 also hits 0.85 and 0.95+ iso-recall points with smaller memory than Split8+4!
        assert!(r85.hyper_4plus4.metrics.recall_at_10 >= 0.85);
        assert!(r95.hyper_4plus4.metrics.recall_at_10 >= 0.95);
        assert!(r95.hyper_4plus4.metrics.memory_bytes < r95.hyper_8plus4.metrics.memory_bytes);
        assert!(r95.hyper_8plus4.metrics.memory_bytes < report.fp32_memory_bytes);

        // Verify Stage-2 High-Nibble plane pruning genuinely skips >50% of Low-Plane bytes at R@10=0.85 & 0.95!
        assert!(
            r85.hyper_8plus4.telemetry.low_plane_skip_ratio >= 0.50,
            "expected >=50% low-plane DRAM skip at R@10=0.85, got {:.2}%",
            r85.hyper_8plus4.telemetry.low_plane_skip_ratio * 100.0
        );
        assert!(
            r95.hyper_8plus4.telemetry.low_plane_skip_ratio >= 0.50,
            "expected >=50% low-plane DRAM skip at R@10=0.95, got {:.2}%",
            r95.hyper_8plus4.telemetry.low_plane_skip_ratio * 100.0
        );

        // Verify QPS, P50/P99 latency, Precision@10 are all positive and consistent.
        for row in &report.rows {
            assert!(row.metrics.qps > 0.0);
            assert!(row.metrics.p50_us > 0.0 && row.metrics.p99_us >= row.metrics.p50_us);
            assert!((row.metrics.precision_at_10 - row.metrics.recall_at_10).abs() <= 1e-6);
        }
    }

    // Also verify FaissIvfSq8 nprobe monotonicity independently.
    let ivf = FaissIvfSq8::train_and_add(
        &ds.vectors,
        ds.num_vectors,
        ds.dim,
        32,
        1,
        MetricType::L2,
        10,
        0x1234,
    );
    let q0 = &ds.queries[0..ds.dim];
    let r_np1 = ivf.search_with_nprobe(q0, 10, 1);
    let r_np32 = ivf.search_with_nprobe(q0, 10, 32);
    assert!(r_np32[0].1 <= r_np1[0].1 + 1e-5);
}
