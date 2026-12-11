// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Sub-Suite 6 (`bench-faiss-duel` — Checkbox 6):
//! Quantized Vector Search vs FAISS at Iso-Recall & Precision (`16,384 x 128-dim` = `8.00 MiB` FP32).
//!
//! Evaluates across BOTH `MetricType::InnerProduct` and `MetricType::L2`:
//! - `FaissFlatFp32` (exact AVX2 ground truth)
//! - `FaissSq8` (`QT_8bit`)
//! - `FaissSq4` (`QT_4bit`)
//! - `FaissPqAdc` (`M=16 x K=256` Asymmetric Distance Computation LUT)
//! - `FaissIvfSq8` (`nlist` coarse centroids + residual `QT_8bit`)
//! - **`HyperVectorV3`** (`Split 4+4` and `Split 8+4` Coarse High-Nibble `vpmaddubsw` Pruning + Sub-Plane Refinement)
//! across matched `Recall@10` tiers **`[0.90, 0.95, 0.99, 1.00]`**, reporting `Recall@1`, `Recall@10`,
//! `Precision@10`, `QPS`, `P50/P99 us`, `Memory KiB`, and `% Low-Plane Pruned`.

use hyperram_faiss_duel::{
    evaluate_search_batch, DuelDataset, EvalMetrics, FaissFlatFp32, FaissIvfSq8, FaissPqAdc,
    FaissSq4, FaissSq8, HyperSearchParams, HyperVectorV3, IsoRecallOperatingPoint, MetricType,
    PlaneLayout,
};

use crate::common::{SuiteMemGuard, KIB};

pub const FAISS_FULL_VECTORS: usize = 16_384; // 16,384 x 128 x 4B = 8.00 MiB FP32
pub const FAISS_FULL_QUERIES: usize = 160;
pub const FAISS_DIM: usize = 128;
pub const MATCHED_RECALL_TIERS: [f64; 4] = [0.90, 0.95, 0.99, 1.00];

#[derive(Debug, Clone)]
pub struct BaselineVectorRow {
    pub name: String,
    pub metrics: EvalMetrics,
    pub compression_ratio: f64,
    pub low_plane_pruned_pct: Option<f64>,
    pub note: String,
}

#[derive(Debug, Clone)]
pub struct MatchedRecallRow {
    pub target_recall_10: f64,
    pub ivf_nprobe: usize,
    pub ivf_metrics: EvalMetrics,
    pub hyper_4plus4: IsoRecallOperatingPoint,
    pub hyper_8plus4: IsoRecallOperatingPoint,
}

#[derive(Debug, Clone)]
pub struct MetricDuelResult {
    pub metric: MetricType,
    pub num_vectors: usize,
    pub num_queries: usize,
    pub dim: usize,
    pub fp32_bytes: usize,
    pub baseline_rows: Vec<BaselineVectorRow>,
    pub matched_tiers: Vec<MatchedRecallRow>,
}

fn eval_single_metric(
    guard: &mut SuiteMemGuard,
    ds: &DuelDataset,
    metric: MetricType,
    pq_subspaces: usize,
    ivf_nlist: usize,
    kmeans_iters: usize,
) -> MetricDuelResult {
    let n = ds.num_vectors;
    let nq = ds.num_queries;
    let dim = ds.dim;
    let mut baseline_rows = Vec::with_capacity(9);

    // 1. FaissFlatFp32 ground truth
    let (fp32_bytes, gt_top10) = {
        let flat = FaissFlatFp32::new(&ds.vectors, n, dim, metric);
        guard.sample("FaissDuel FaissFlatFp32 built");
        let bytes = flat.memory_bytes();
        let gt: Vec<Vec<usize>> = (0..nq)
            .map(|qi| {
                let q = &ds.queries[qi * dim..(qi + 1) * dim];
                flat.search(q, 10).into_iter().map(|(id, _)| id).collect()
            })
            .collect();
        let m = evaluate_search_batch(&ds.queries, nq, dim, &gt, bytes, |q, k| flat.search(q, k));
        baseline_rows.push(BaselineVectorRow {
            name: "FaissFlatFp32".to_string(),
            metrics: m,
            compression_ratio: 1.0,
            low_plane_pruned_pct: None,
            note: "Exact AVX2 FP32 scan".to_string(),
        });
        drop(flat);
        (bytes, gt)
    };

    // 2. FaissSq8
    {
        let sq8 = FaissSq8::train_and_add(&ds.vectors, n, dim, metric);
        let bytes = sq8.memory_bytes();
        let m = evaluate_search_batch(&ds.queries, nq, dim, &gt_top10, bytes, |q, k| {
            sq8.search(q, k)
        });
        baseline_rows.push(BaselineVectorRow {
            name: "FaissSq8 (QT_8bit)".to_string(),
            metrics: m,
            compression_ratio: fp32_bytes as f64 / bytes.max(1) as f64,
            low_plane_pruned_pct: None,
            note: "Full scan 8-bit scalar quant".to_string(),
        });
        drop(sq8);
    }

    // 3. FaissSq4
    {
        let sq4 = FaissSq4::train_and_add(&ds.vectors, n, dim, metric);
        let bytes = sq4.memory_bytes();
        let m = evaluate_search_batch(&ds.queries, nq, dim, &gt_top10, bytes, |q, k| {
            sq4.search(q, k)
        });
        baseline_rows.push(BaselineVectorRow {
            name: "FaissSq4 (QT_4bit)".to_string(),
            metrics: m,
            compression_ratio: fp32_bytes as f64 / bytes.max(1) as f64,
            low_plane_pruned_pct: None,
            note: "Full scan 4-bit packed nibbles".to_string(),
        });
        drop(sq4);
    }

    // 4. FaissPqAdc
    {
        let pq = FaissPqAdc::train_and_add(
            &ds.vectors,
            n,
            dim,
            pq_subspaces,
            metric,
            kmeans_iters,
            0x70A1_2026,
        );
        let bytes = pq.memory_bytes();
        let m = evaluate_search_batch(&ds.queries, nq, dim, &gt_top10, bytes, |q, k| {
            pq.search(q, k)
        });
        baseline_rows.push(BaselineVectorRow {
            name: format!("FaissPqAdc (M={pq_subspaces}x256)"),
            metrics: m,
            compression_ratio: fp32_bytes as f64 / bytes.max(1) as f64,
            low_plane_pruned_pct: None,
            note: format!("ADC {pq_subspaces}x256 LUT scan"),
        });
        drop(pq);
    }

    // 5. FaissIvfSq8 & 6. HyperVectorV3 (Split 4+4 and Split 8+4)
    let default_np = (ivf_nlist / 8).max(2).min(ivf_nlist);
    let ivf_sq8 = FaissIvfSq8::train_and_add(
        &ds.vectors,
        n,
        dim,
        ivf_nlist,
        default_np,
        metric,
        kmeans_iters,
        0x8899_AABB,
    );
    let hyper_44 = HyperVectorV3::train_and_add(
        &ds.vectors,
        n,
        dim,
        ivf_nlist,
        PlaneLayout::Split4Plus4,
        metric,
        HyperSearchParams {
            nprobe: default_np,
            shortlist_rerank: 32,
        },
        kmeans_iters,
        0x8899_AABB,
    );
    let hyper_84 = HyperVectorV3::train_and_add(
        &ds.vectors,
        n,
        dim,
        ivf_nlist,
        PlaneLayout::Split8Plus4,
        metric,
        HyperSearchParams {
            nprobe: default_np,
            shortlist_rerank: 32,
        },
        kmeans_iters,
        0x8899_AABB,
    );
    guard.sample("FaissDuel IVF + HyperVectorV3 indexes built");

    let ivf_bytes = ivf_sq8.memory_bytes();
    let ivf_default_m = evaluate_search_batch(&ds.queries, nq, dim, &gt_top10, ivf_bytes, |q, k| {
        ivf_sq8.search(q, k)
    });
    baseline_rows.push(BaselineVectorRow {
        name: format!("FaissIvfSq8 (L={ivf_nlist})"),
        metrics: ivf_default_m,
        compression_ratio: fp32_bytes as f64 / ivf_bytes.max(1) as f64,
        low_plane_pruned_pct: None,
        note: format!("Default nprobe={default_np}"),
    });

    let curve_44 =
        hyper_44.tune_iso_recall_curve(&ds.queries, nq, &gt_top10, &MATCHED_RECALL_TIERS);
    let curve_84 =
        hyper_84.tune_iso_recall_curve(&ds.queries, nq, &gt_top10, &MATCHED_RECALL_TIERS);

    let mut matched_tiers = Vec::with_capacity(MATCHED_RECALL_TIERS.len());
    for (idx, &target) in MATCHED_RECALL_TIERS.iter().enumerate() {
        let ivf_np = ivf_sq8.tune_nprobe_for_recall(&ds.queries, nq, &gt_top10, target);
        let ivf_m = evaluate_search_batch(&ds.queries, nq, dim, &gt_top10, ivf_bytes, |q, k| {
            ivf_sq8.search_with_nprobe(q, k, ivf_np)
        });
        let pt44 = curve_44[idx];
        let pt84 = curve_84[idx];

        baseline_rows.push(BaselineVectorRow {
            name: format!("HyperVectorV3-8+4 @R{:.2}", target),
            metrics: pt84.metrics,
            compression_ratio: fp32_bytes as f64 / pt84.metrics.memory_bytes.max(1) as f64,
            low_plane_pruned_pct: Some(pt84.telemetry.low_plane_skip_ratio * 100.0),
            note: format!(
                "nprobe={}, rerank={}",
                pt84.params.nprobe, pt84.params.shortlist_rerank
            ),
        });

        matched_tiers.push(MatchedRecallRow {
            target_recall_10: target,
            ivf_nprobe: ivf_np,
            ivf_metrics: ivf_m,
            hyper_4plus4: pt44,
            hyper_8plus4: pt84,
        });
    }

    drop(hyper_84);
    drop(hyper_44);
    drop(ivf_sq8);

    MetricDuelResult {
        metric,
        num_vectors: n,
        num_queries: nq,
        dim,
        fp32_bytes,
        baseline_rows,
        matched_tiers,
    }
}

pub fn run_faiss_duel_suite(
    guard: &mut SuiteMemGuard,
    num_vectors: usize,
    num_queries: usize,
    dim: usize,
    num_clusters: usize,
    pq_subspaces: usize,
    ivf_nlist: usize,
    kmeans_iters: usize,
) -> (MetricDuelResult, MetricDuelResult) {
    let ds = DuelDataset::generate_clustered(
        num_vectors,
        num_queries,
        dim,
        num_clusters,
        0xFA15_2026_0006_ABCD,
    );
    guard.sample("FaissDuel DuelDataset generated");

    let ip_res = eval_single_metric(guard, &ds, MetricType::InnerProduct, pq_subspaces, ivf_nlist, kmeans_iters);
    let l2_res = eval_single_metric(guard, &ds, MetricType::L2, pq_subspaces, ivf_nlist, kmeans_iters);

    drop(ds);
    (ip_res, l2_res)
}

pub fn print_metric_duel(res: &MetricDuelResult) {
    println!(
        "\n--- Metric: {:?} ({} x {}-dim = {:.1} KiB FP32, {} Queries) ---",
        res.metric,
        res.num_vectors,
        res.dim,
        res.fp32_bytes as f64 / KIB as f64,
        res.num_queries
    );
    println!(
        "  {:<26} | {:>6} | {:>6} | {:>6} | {:>9} | {:>7} | {:>7} | {:>9} | {:>5} | {:>8} | {}",
        "Index",
        "R@1",
        "R@10",
        "P@10",
        "QPS",
        "P50(us)",
        "P99(us)",
        "Mem (KiB)",
        "Comp",
        "Pruned%",
        "Config"
    );
    println!(
        "  ---------------------------+--------+--------+--------+-----------+---------+---------+-----------+-------+----------+---------------------"
    );
    for r in &res.baseline_rows {
        let prune_str = match r.low_plane_pruned_pct {
            Some(p) => format!("{:>7.1}%", p),
            None => "     N/A".to_string(),
        };
        println!(
            "  {:<26} | {:>6.4} | {:>6.4} | {:>6.4} | {:>9.1} | {:>7.2} | {:>7.2} | {:>9.1} | {:>4.2}x | {} | {}",
            r.name,
            r.metrics.recall_at_1,
            r.metrics.recall_at_10,
            r.metrics.precision_at_10,
            r.metrics.qps,
            r.metrics.p50_us,
            r.metrics.p99_us,
            r.metrics.memory_bytes as f64 / KIB as f64,
            r.compression_ratio,
            prune_str,
            r.note,
        );
    }

    println!("  [Matched Iso-Recall Duel Tiers: Recall@10 ~ 0.90, 0.95, 0.99, 1.00]");
    for t in &res.matched_tiers {
        let sp_44 = t.hyper_4plus4.metrics.qps / t.ivf_metrics.qps.max(1e-9);
        let sp_84 = t.hyper_8plus4.metrics.qps / t.ivf_metrics.qps.max(1e-9);
        println!(
            "    Tier R@10>={:.2} | FaissIvfSq8(np={:>2})          : R@1={:.4}, R@10={:.4}, P@10={:.4} | {:>9.1} QPS | P50={:>6.2}us, P99={:>6.2}us | {:>7.1} KiB",
            t.target_recall_10,
            t.ivf_nprobe,
            t.ivf_metrics.recall_at_1,
            t.ivf_metrics.recall_at_10,
            t.ivf_metrics.precision_at_10,
            t.ivf_metrics.qps,
            t.ivf_metrics.p50_us,
            t.ivf_metrics.p99_us,
            t.ivf_metrics.memory_bytes as f64 / KIB as f64,
        );
        println!(
            "                  | HyperVectorV3-4+4(np={:>2},rr={:>3}) : R@1={:.4}, R@10={:.4}, P@10={:.4} | {:>9.1} QPS ({:>4.2}x) | P50={:>6.2}us, P99={:>6.2}us | {:>7.1} KiB | LowPruned={:>5.1}%",
            t.hyper_4plus4.params.nprobe,
            t.hyper_4plus4.params.shortlist_rerank,
            t.hyper_4plus4.metrics.recall_at_1,
            t.hyper_4plus4.metrics.recall_at_10,
            t.hyper_4plus4.metrics.precision_at_10,
            t.hyper_4plus4.metrics.qps,
            sp_44,
            t.hyper_4plus4.metrics.p50_us,
            t.hyper_4plus4.metrics.p99_us,
            t.hyper_4plus4.metrics.memory_bytes as f64 / KIB as f64,
            t.hyper_4plus4.telemetry.low_plane_skip_ratio * 100.0,
        );
        println!(
            "                  | HyperVectorV3-8+4(np={:>2},rr={:>3}) : R@1={:.4}, R@10={:.4}, P@10={:.4} | {:>9.1} QPS ({:>4.2}x) | P50={:>6.2}us, P99={:>6.2}us | {:>7.1} KiB | LowPruned={:>5.1}%",
            t.hyper_8plus4.params.nprobe,
            t.hyper_8plus4.params.shortlist_rerank,
            t.hyper_8plus4.metrics.recall_at_1,
            t.hyper_8plus4.metrics.recall_at_10,
            t.hyper_8plus4.metrics.precision_at_10,
            t.hyper_8plus4.metrics.qps,
            sp_84,
            t.hyper_8plus4.metrics.p50_us,
            t.hyper_8plus4.metrics.p99_us,
            t.hyper_8plus4.metrics.memory_bytes as f64 / KIB as f64,
            t.hyper_8plus4.telemetry.low_plane_skip_ratio * 100.0,
        );
    }
}

pub fn run() {
    println!("================================================================================");
    println!("  [CHECKBOX 6] `bench-faiss-duel` — Quantized Vector Search vs FAISS (16,384 x 128d)");
    println!("================================================================================");
    let mut guard = SuiteMemGuard::enter("bench-faiss-duel");
    let (ip_res, l2_res) = run_faiss_duel_suite(
        &mut guard,
        FAISS_FULL_VECTORS,
        FAISS_FULL_QUERIES,
        FAISS_DIM,
        64,
        16,
        64,
        12,
    );
    print_metric_duel(&ip_res);
    print_metric_duel(&l2_res);
    drop(ip_res);
    drop(l2_res);
    let _ = guard.finish();
}
