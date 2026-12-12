// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! HyperRAM v3 vs FAISS Quantized Vector Search Duel (`hyperram_faiss_duel` — Checkbox 6).
//!
//! Pure `std` Rust (`edition = "2021"`, zero external crates.io dependencies) implementing
//! faithful, AVX2-accelerated algorithmic equivalents of FAISS's canonical quantization indexes
//! head-to-head against HyperRAM v3's Multi-Stage Split-Plane Index on `D`-dim `f32` vectors
//! under both `MetricType::L2` and `MetricType::InnerProduct`:
//! 1. [`FaissFlatFp32`] (`IndexFlatL2` / `IndexFlatIP` exact AVX2 ground truth)
//! 2. [`FaissSq8`] (`IndexScalarQuantizer` `QT_8bit` per-dim `[min_d, step_d]` + AVX2)
//! 3. [`FaissSq4`] (`IndexScalarQuantizer` `QT_4bit` packed nibbles + AVX2)
//! 4. [`FaissPqAdc`] (`IndexPQ` Product Quantization: `M` subspaces x `K=256` k-means centroids
//!    + **Asymmetric Distance Computation (`ADC`)** `M x 256` per-query lookup tables)
//! 5. [`FaissIvfSq8`] (`IndexIVFScalarQuantizer`: `nlist` coarse k-means centroids + residual
//!    `QT_8bit` inverted lists + tunable `nprobe`)
//! 6. [`HyperVectorV3`] (`IVF` + Split-Plane `4+4` / `8+4` Coarse High-Nibble AVX2 `vpmaddubsw`
//!    Pruning + Sub-Plane Refinement, auto-tuning `(nprobe, shortlist_rerank)` across matched
//!    Iso-Recall targets `Recall@10 ~ 0.85, 0.95, 0.99, 1.00` and reporting `Recall@1`,
//!    `Recall@10`, `Precision@10`, `QPS`, `P50/P99 us`, and `Memory Bytes`).

pub mod common;
pub mod duel;
pub mod faiss_flat_sq;
pub mod faiss_pq_ivf;
pub mod hyper_vector_v3;
pub mod hyper_vector_v4;
pub mod rabitq_fwht;
pub mod spin_pool;
pub mod vamana;

pub use common::{
    dot_f32, evaluate_search_batch, l2_sq_f32, train_kmeans_l2, EvalMetrics, MetricType,
    SplitMix64, TopKAccumulator,
};
pub use duel::{
    run_faiss_vs_hyper_duel, DuelDataset, FaissDuelReport, IndexDuelRow, IsoRecallComparison,
    ISO_RECALL_TARGETS,
};
pub use faiss_flat_sq::{FaissFlatFp32, FaissSq4, FaissSq8};
pub use faiss_pq_ivf::{FaissIvfSq8, FaissPqAdc, PQ_SUBSPACE_CENTROIDS};
pub use hyper_vector_v3::{
    HyperPruneTelemetry, HyperSearchParams, HyperVectorV3, IsoRecallOperatingPoint, PlaneLayout,
};
pub use hyper_vector_v4::{
    HyperSearchParamsV4, HyperV4Mode, HyperV4Telemetry, HyperVectorV4, IsoRecallOperatingPointV4,
};
pub use rabitq_fwht::{
    fwht_butterfly_inplace, fwht_butterfly_inplace_scalar, FwhtRotator, RaBitQQueryLut,
    RaBitQTransposedCell,
};
pub use spin_pool::{global_vector_pool, SpinParkVectorPool, MAX_VECTOR_POOL_THREADS};
pub use vamana::{AlignedNeighborBlock, AmacVamanaGraph, VAMANA_MAX_DEGREE};

#[cfg(test)]
mod tests;
