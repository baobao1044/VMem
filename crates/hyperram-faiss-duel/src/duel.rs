// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Head-to-Head Iso-Recall & Precision Benchmark Harness:
//! FAISS Canonical Quantization Indexes vs `HyperVectorV3` Multi-Stage Split-Plane Index.

use crate::common::{evaluate_search_batch, EvalMetrics, MetricType, SplitMix64};
use crate::faiss_flat_sq::{FaissFlatFp32, FaissSq4, FaissSq8};
use crate::faiss_pq_ivf::{FaissIvfSq8, FaissPqAdc};
use crate::hyper_vector_v3::{
    HyperSearchParams, HyperVectorV3, IsoRecallOperatingPoint, PlaneLayout,
};

/// Canonical Iso-Recall target tiers (`Recall@10 ~ 0.85, 0.95, 0.99, 1.00`).
pub const ISO_RECALL_TARGETS: [f64; 4] = [0.85, 0.95, 0.99, 1.00];

/// Clustered multi-manifold `D`-dimensional `f32` embedding dataset + queries.
#[derive(Debug, Clone)]
pub struct DuelDataset {
    pub num_vectors: usize,
    pub num_queries: usize,
    pub dim: usize,
    pub vectors: Vec<f32>,
    pub queries: Vec<f32>,
}

impl DuelDataset {
    /// Generates a deterministic clustered embedding dataset (`num_clusters` latent semantic centers
    /// + anisotropic per-dimension variance + local perturbation queries) mirroring real dense
    /// retrieval workloads while keeping memory compact (`<= 4 MiB` for `4096 x 128`).
    pub fn generate_clustered(
        num_vectors: usize,
        num_queries: usize,
        dim: usize,
        num_clusters: usize,
        seed: u64,
    ) -> Self {
        assert!(num_vectors > 0 && num_queries > 0 && dim > 0 && num_clusters > 0);
        let mut rng = SplitMix64::new(seed);

        // Per-dimension anisotropic singular-value spectrum (steep decay + tail dims, realistic for embeddings).
        let dim_weights: Vec<f32> = (0..dim)
            .map(|d| 0.35 + 1.65 / (1.0 + (d as f32) * 0.06))
            .collect();

        let mut centers = vec![0.0f32; num_clusters * dim];
        for c in 0..num_clusters {
            for d in 0..dim {
                centers[c * dim + d] = rng.next_signed_f32() * 2.4 * dim_weights[d];
            }
        }

        let mut vectors = vec![0.0f32; num_vectors * dim];
        for i in 0..num_vectors {
            let c = (rng.next_u64() as usize) % num_clusters;
            let cen = &centers[c * dim..(c + 1) * dim];
            let dst = &mut vectors[i * dim..(i + 1) * dim];
            for d in 0..dim {
                // Sum of 2 uniform draws gives triangular bell-shaped intra-cluster residual.
                let noise = (rng.next_signed_f32() + rng.next_signed_f32()) * 0.28 * dim_weights[d];
                dst[d] = cen[d] + noise;
            }
        }

        let mut queries = vec![0.0f32; num_queries * dim];
        for q in 0..num_queries {
            let anchor = (rng.next_u64() as usize) % num_vectors;
            let base = &vectors[anchor * dim..(anchor + 1) * dim];
            let dst = &mut queries[q * dim..(q + 1) * dim];
            for d in 0..dim {
                let jitter = (rng.next_signed_f32() + rng.next_signed_f32()) * 0.16 * dim_weights[d];
                dst[d] = base[d] + jitter;
            }
        }

        Self {
            num_vectors,
            num_queries,
            dim,
            vectors,
            queries,
        }
    }
}

/// Summary row for a single index / operating point in [`FaissDuelReport`].
#[derive(Debug, Clone, PartialEq)]
pub struct IndexDuelRow {
    pub index_name: String,
    pub metrics: EvalMetrics,
    pub compression_ratio_vs_fp32: f64,
    pub config_note: String,
}

/// Matched Iso-Recall comparison pairing `FaissIvfSq8` against `HyperVectorV3` (`4+4` and `8+4`)
/// at the same target `Recall@10`.
#[derive(Debug, Clone, PartialEq)]
pub struct IsoRecallComparison {
    pub target_recall_at_10: f64,
    pub faiss_ivf_sq8_nprobe: usize,
    pub faiss_ivf_sq8_metrics: EvalMetrics,
    pub hyper_4plus4: IsoRecallOperatingPoint,
    pub hyper_8plus4: IsoRecallOperatingPoint,
}

/// Full duel report comparing all 6 vector index families across Recall, Precision, QPS, Tail Latency, and RAM.
#[derive(Debug, Clone, PartialEq)]
pub struct FaissDuelReport {
    pub metric: MetricType,
    pub num_vectors: usize,
    pub num_queries: usize,
    pub dim: usize,
    pub fp32_memory_bytes: usize,
    pub rows: Vec<IndexDuelRow>,
    pub iso_recall_points: Vec<IsoRecallComparison>,
}

impl FaissDuelReport {
    /// Formats a clean human-readable multi-table summary for console/benchmark output.
    pub fn format_table(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "=== [Checkbox 6] FAISS vs HyperVectorV3 Duel ({:?}, N={}, Q={}, D={}) ===\n",
            self.metric, self.num_vectors, self.num_queries, self.dim
        ));
        out.push_str(&format!(
            "  {:<28} {:>7} {:>7} {:>7} {:>10} {:>8} {:>8} {:>10} {:>6}  {}\n",
            "Index", "R@1", "R@10", "P@10", "QPS", "P50(us)", "P99(us)", "Mem(B)", "Comp", "Config"
        ));
        for r in &self.rows {
            out.push_str(&format!(
                "  {:<28} {:>7.4} {:>7.4} {:>7.4} {:>10.1} {:>8.2} {:>8.2} {:>10} {:>5.2}x  {}\n",
                r.index_name,
                r.metrics.recall_at_1,
                r.metrics.recall_at_10,
                r.metrics.precision_at_10,
                r.metrics.qps,
                r.metrics.p50_us,
                r.metrics.p99_us,
                r.metrics.memory_bytes,
                r.compression_ratio_vs_fp32,
                r.config_note
            ));
        }

        out.push_str("  --- Matched Iso-Recall Curve (Target Recall@10 = 0.85, 0.95, 0.99, 1.00) ---\n");
        for pt in &self.iso_recall_points {
            out.push_str(&format!(
                "  Target R@10={:.2} | FaissIvfSq8(nprobe={:>2}): R@10={:.4}, QPS={:>9.1}, P50={:>6.2}us, Mem={}B\n\
                                   | HyperV3-4+4(np={:>2}, rr={:>3}, skip={:>5.1}%): R@1={:.4}, R@10={:.4}, P@10={:.4}, QPS={:>9.1}, P50={:>6.2}us, P99={:>6.2}us, Mem={}B\n\
                                   | HyperV3-8+4(np={:>2}, rr={:>3}, skip={:>5.1}%): R@1={:.4}, R@10={:.4}, P@10={:.4}, QPS={:>9.1}, P50={:>6.2}us, P99={:>6.2}us, Mem={}B\n",
                pt.target_recall_at_10,
                pt.faiss_ivf_sq8_nprobe,
                pt.faiss_ivf_sq8_metrics.recall_at_10,
                pt.faiss_ivf_sq8_metrics.qps,
                pt.faiss_ivf_sq8_metrics.p50_us,
                pt.faiss_ivf_sq8_metrics.memory_bytes,
                pt.hyper_4plus4.params.nprobe,
                pt.hyper_4plus4.params.shortlist_rerank,
                pt.hyper_4plus4.telemetry.low_plane_skip_ratio * 100.0,
                pt.hyper_4plus4.metrics.recall_at_1,
                pt.hyper_4plus4.metrics.recall_at_10,
                pt.hyper_4plus4.metrics.precision_at_10,
                pt.hyper_4plus4.metrics.qps,
                pt.hyper_4plus4.metrics.p50_us,
                pt.hyper_4plus4.metrics.p99_us,
                pt.hyper_4plus4.metrics.memory_bytes,
                pt.hyper_8plus4.params.nprobe,
                pt.hyper_8plus4.params.shortlist_rerank,
                pt.hyper_8plus4.telemetry.low_plane_skip_ratio * 100.0,
                pt.hyper_8plus4.metrics.recall_at_1,
                pt.hyper_8plus4.metrics.recall_at_10,
                pt.hyper_8plus4.metrics.precision_at_10,
                pt.hyper_8plus4.metrics.qps,
                pt.hyper_8plus4.metrics.p50_us,
                pt.hyper_8plus4.metrics.p99_us,
                pt.hyper_8plus4.metrics.memory_bytes,
            ));
        }
        out
    }
}

/// Executes the complete 6-index FAISS vs `HyperVectorV3` duel across `ISO_RECALL_TARGETS`.
pub fn run_faiss_vs_hyper_duel(
    dataset: &DuelDataset,
    metric: MetricType,
    pq_subspaces: usize,
    ivf_nlist: usize,
    kmeans_iters: usize,
    seed: u64,
) -> FaissDuelReport {
    let n = dataset.num_vectors;
    let nq = dataset.num_queries;
    let dim = dataset.dim;

    // 1. Exact Ground Truth: FaissFlatFp32
    let flat = FaissFlatFp32::new(&dataset.vectors, n, dim, metric);
    let fp32_bytes = flat.memory_bytes();
    let gt_top10: Vec<Vec<usize>> = (0..nq)
        .map(|qi| {
            let q = &dataset.queries[qi * dim..(qi + 1) * dim];
            flat.search(q, 10).into_iter().map(|(id, _)| id).collect()
        })
        .collect();

    let mut rows = Vec::with_capacity(12);
    let flat_metrics = evaluate_search_batch(
        &dataset.queries,
        nq,
        dim,
        &gt_top10,
        fp32_bytes,
        |q, k| flat.search(q, k),
    );
    rows.push(IndexDuelRow {
        index_name: "1. FaissFlatFp32".to_string(),
        metrics: flat_metrics,
        compression_ratio_vs_fp32: 1.0,
        config_note: "Exact AVX2 FP32 ground truth".to_string(),
    });

    // 2. FaissSq8 (QT_8bit)
    let sq8 = FaissSq8::train_and_add(&dataset.vectors, n, dim, metric);
    let sq8_bytes = sq8.memory_bytes();
    let sq8_metrics = evaluate_search_batch(
        &dataset.queries,
        nq,
        dim,
        &gt_top10,
        sq8_bytes,
        |q, k| sq8.search(q, k),
    );
    rows.push(IndexDuelRow {
        index_name: "2. FaissSq8 (QT_8bit)".to_string(),
        metrics: sq8_metrics,
        compression_ratio_vs_fp32: fp32_bytes as f64 / sq8_bytes.max(1) as f64,
        config_note: "Per-dim [min, step] + AVX2".to_string(),
    });

    // 3. FaissSq4 (QT_4bit)
    let sq4 = FaissSq4::train_and_add(&dataset.vectors, n, dim, metric);
    let sq4_bytes = sq4.memory_bytes();
    let sq4_metrics = evaluate_search_batch(
        &dataset.queries,
        nq,
        dim,
        &gt_top10,
        sq4_bytes,
        |q, k| sq4.search(q, k),
    );
    rows.push(IndexDuelRow {
        index_name: "3. FaissSq4 (QT_4bit)".to_string(),
        metrics: sq4_metrics,
        compression_ratio_vs_fp32: fp32_bytes as f64 / sq4_bytes.max(1) as f64,
        config_note: "Packed 4-bit nibbles + AVX2".to_string(),
    });

    // 4. FaissPqAdc (M subspaces x K=256 + ADC)
    let pq = FaissPqAdc::train_and_add(
        &dataset.vectors,
        n,
        dim,
        pq_subspaces,
        metric,
        kmeans_iters,
        seed ^ 0x1111,
    );
    let pq_bytes = pq.memory_bytes();
    let pq_metrics = evaluate_search_batch(
        &dataset.queries,
        nq,
        dim,
        &gt_top10,
        pq_bytes,
        |q, k| pq.search(q, k),
    );
    rows.push(IndexDuelRow {
        index_name: format!("4. FaissPqAdc (M={pq_subspaces}x256)"),
        metrics: pq_metrics,
        compression_ratio_vs_fp32: fp32_bytes as f64 / pq_bytes.max(1) as f64,
        config_note: format!("ADC {}x256 LUT + {}-byte codes", pq_subspaces, pq_subspaces),
    });

    // 5. FaissIvfSq8 (nlist coarse centroids + residual QT_8bit)
    let default_np = (ivf_nlist / 8).max(2).min(ivf_nlist);
    let ivf_sq8 = FaissIvfSq8::train_and_add(
        &dataset.vectors,
        n,
        dim,
        ivf_nlist,
        default_np,
        metric,
        kmeans_iters,
        seed ^ 0x2222,
    );
    let ivf_bytes = ivf_sq8.memory_bytes();
    let ivf_metrics = evaluate_search_batch(
        &dataset.queries,
        nq,
        dim,
        &gt_top10,
        ivf_bytes,
        |q, k| ivf_sq8.search(q, k),
    );
    rows.push(IndexDuelRow {
        index_name: format!("5. FaissIvfSq8 (L={ivf_nlist})"),
        metrics: ivf_metrics,
        compression_ratio_vs_fp32: fp32_bytes as f64 / ivf_bytes.max(1) as f64,
        config_note: format!("Residual SQ8, nprobe={default_np}"),
    });

    // 6a & 6b. HyperVectorV3 (Split4+4 and Split8+4) + Iso-Recall Auto-Tuning
    let default_hyper = HyperSearchParams {
        nprobe: default_np,
        shortlist_rerank: 32,
    };
    let hyper_44 = HyperVectorV3::train_and_add(
        &dataset.vectors,
        n,
        dim,
        ivf_nlist,
        PlaneLayout::Split4Plus4,
        metric,
        default_hyper,
        kmeans_iters,
        seed ^ 0x2222,
    );
    let hyper_84 = HyperVectorV3::train_and_add(
        &dataset.vectors,
        n,
        dim,
        ivf_nlist,
        PlaneLayout::Split8Plus4,
        metric,
        default_hyper,
        kmeans_iters,
        seed ^ 0x2222,
    );

    let curve_44 =
        hyper_44.tune_iso_recall_curve(&dataset.queries, nq, &gt_top10, &ISO_RECALL_TARGETS);
    let curve_84 =
        hyper_84.tune_iso_recall_curve(&dataset.queries, nq, &gt_top10, &ISO_RECALL_TARGETS);

    let mut iso_recall_points = Vec::with_capacity(ISO_RECALL_TARGETS.len());
    for (idx, &target) in ISO_RECALL_TARGETS.iter().enumerate() {
        let ivf_np = ivf_sq8.tune_nprobe_for_recall(&dataset.queries, nq, &gt_top10, target);
        let ivf_m = evaluate_search_batch(
            &dataset.queries,
            nq,
            dim,
            &gt_top10,
            ivf_bytes,
            |q, k| ivf_sq8.search_with_nprobe(q, k, ivf_np),
        );

        let pt44 = curve_44[idx];
        let pt84 = curve_84[idx];

        // Add primary HyperVectorV3 Iso-Recall operating points into summary table too.
        rows.push(IndexDuelRow {
            index_name: format!("6. HyperV3-8+4 @R{:.2}", target),
            metrics: pt84.metrics,
            compression_ratio_vs_fp32: fp32_bytes as f64 / pt84.metrics.memory_bytes.max(1) as f64,
            config_note: format!(
                "nprobe={}, rerank={}, low_skip={:.1}%",
                pt84.params.nprobe,
                pt84.params.shortlist_rerank,
                pt84.telemetry.low_plane_skip_ratio * 100.0
            ),
        });

        iso_recall_points.push(IsoRecallComparison {
            target_recall_at_10: target,
            faiss_ivf_sq8_nprobe: ivf_np,
            faiss_ivf_sq8_metrics: ivf_m,
            hyper_4plus4: pt44,
            hyper_8plus4: pt84,
        });
    }

    // Also record the 4+4 95% recall row in the main summary table for easy comparison.
    let pt44_95 = curve_44[1];
    rows.push(IndexDuelRow {
        index_name: "6b. HyperV3-4+4 @R0.95".to_string(),
        metrics: pt44_95.metrics,
        compression_ratio_vs_fp32: fp32_bytes as f64 / pt44_95.metrics.memory_bytes.max(1) as f64,
        config_note: format!(
            "nprobe={}, rerank={}, low_skip={:.1}%",
            pt44_95.params.nprobe,
            pt44_95.params.shortlist_rerank,
            pt44_95.telemetry.low_plane_skip_ratio * 100.0
        ),
    });

    FaissDuelReport {
        metric,
        num_vectors: n,
        num_queries: nq,
        dim,
        fp32_memory_bytes: fp32_bytes,
        rows,
        iso_recall_points,
    }
}
