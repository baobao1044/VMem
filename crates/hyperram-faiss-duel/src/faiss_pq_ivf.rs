// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! FAISS Product Quantization (`FaissPqAdc`) & Inverted-File Scalar Quantizer (`FaissIvfSq8`).
//!
//! 1. [`FaissPqAdc`] (`IndexPQ`): Decomposes `D`-dim vectors into `M` subspaces (`dsub = D / M`),
//!    trains `K = 256` centroids per subspace via deterministic k-means++ / Lloyd iterations,
//!    encodes every database vector into an `M`-byte PQ code, and executes **Asymmetric Distance
//!    Computation (`ADC`)** at query time by building an L1d-resident `M x 256` `f32` lookup table
//!    per query and scanning the `M`-byte codes (`4x` vector-interleaved dual-load-port loop).
//! 2. [`FaissIvfSq8`] (`IndexIVFScalarQuantizer`, `by_residual = true`): Partitions `D`-dim space
//!    into `nlist` Voronoi cells via deterministic k-means, quantizes intra-cell residuals
//!    `r = x - C_c` with `QT_8bit` per-dimension `[r_min_d, r_step_d]`, and probes tunable `nprobe`
//!    inverted lists using AVX2 residual scoring.

use crate::common::{
    evaluate_search_batch, l2_sq_f32, metric_distance, train_kmeans_l2, MetricType,
    TopKAccumulator,
};
use crate::faiss_flat_sq::{
    encode_sq8_vector, sq8_ip_avx2, sq8_ip_scalar, sq8_l2_avx2, sq8_l2_scalar,
    train_per_dim_bounds,
};

/// Number of centroids per PQ subspace (`K = 256` -> 1 byte per subspace).
pub const PQ_SUBSPACE_CENTROIDS: usize = 256;

/// FAISS `IndexPQ` with `K = 256` centroids per subspace and Asymmetric Distance Computation (`ADC`).
#[derive(Debug, Clone)]
pub struct FaissPqAdc {
    num_vectors: usize,
    dim: usize,
    m_subspaces: usize,
    dsub: usize,
    metric: MetricType,
    /// Flat `[m_subspaces * 256 * dsub]` codebook array.
    codebooks: Vec<f32>,
    /// Compact `[num_vectors * m_subspaces]` 8-bit centroid indices (`M` bytes per vector).
    codes: Vec<u8>,
}

impl FaissPqAdc {
    /// Trains `m_subspaces x 256` subspace centroids via `kmeans_iters` deterministic k-means
    /// rounds and encodes all `num_vectors` database vectors into `m_subspaces`-byte PQ codes.
    pub fn train_and_add(
        vectors: &[f32],
        num_vectors: usize,
        dim: usize,
        m_subspaces: usize,
        metric: MetricType,
        kmeans_iters: usize,
        seed: u64,
    ) -> Self {
        assert!(dim > 0 && m_subspaces > 0, "dim and m_subspaces must be > 0");
        assert_eq!(
            dim % m_subspaces,
            0,
            "FaissPqAdc: dim ({dim}) must be divisible by m_subspaces ({m_subspaces})"
        );
        assert_eq!(vectors.len(), num_vectors * dim);

        let dsub = dim / m_subspaces;
        let mut codebooks = vec![0.0f32; m_subspaces * PQ_SUBSPACE_CENTROIDS * dsub];
        let mut codes = vec![0u8; num_vectors * m_subspaces];

        if num_vectors == 0 {
            return Self {
                num_vectors,
                dim,
                m_subspaces,
                dsub,
                metric,
                codebooks,
                codes,
            };
        }

        let mut sub_train = vec![0.0f32; num_vectors * dsub];
        for m in 0..m_subspaces {
            let d_start = m * dsub;
            for i in 0..num_vectors {
                sub_train[i * dsub..(i + 1) * dsub].copy_from_slice(
                    &vectors[i * dim + d_start..i * dim + d_start + dsub],
                );
            }

            let sub_seed = seed ^ ((m as u64).wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let (centroids_m, assign_m) = train_kmeans_l2(
                &sub_train,
                num_vectors,
                dsub,
                PQ_SUBSPACE_CENTROIDS,
                kmeans_iters,
                sub_seed,
            );

            let cb_off = m * PQ_SUBSPACE_CENTROIDS * dsub;
            codebooks[cb_off..cb_off + PQ_SUBSPACE_CENTROIDS * dsub].copy_from_slice(&centroids_m);

            for i in 0..num_vectors {
                codes[i * m_subspaces + m] = assign_m[i] as u8;
            }
        }

        Self {
            num_vectors,
            dim,
            m_subspaces,
            dsub,
            metric,
            codebooks,
            codes,
        }
    }

    #[inline]
    pub fn m_subspaces(&self) -> usize {
        self.m_subspaces
    }

    #[inline]
    pub fn dsub(&self) -> usize {
        self.dsub
    }

    /// Physical in-RAM storage footprint in bytes (`N * M` PQ codes + `M * 256 * dsub * 4` codebook).
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.codes.len() + self.codebooks.len() * core::mem::size_of::<f32>()
    }

    /// Reconstructs the PQ approximation $\hat{x}_{\text{id}} \in \mathbb{R}^D$ by concatenating
    /// its `M` subspace centroids.
    pub fn reconstruct(&self, id: usize) -> Vec<f32> {
        assert!(id < self.num_vectors);
        let mut out = vec![0.0f32; self.dim];
        let code = &self.codes[id * self.m_subspaces..(id + 1) * self.m_subspaces];
        for m in 0..self.m_subspaces {
            let k = code[m] as usize;
            let cb_off = (m * PQ_SUBSPACE_CENTROIDS + k) * self.dsub;
            out[m * self.dsub..(m + 1) * self.dsub]
                .copy_from_slice(&self.codebooks[cb_off..cb_off + self.dsub]);
        }
        out
    }

    /// Builds the `M x 256` Asymmetric Distance Computation (`ADC`) lookup table for an unquantized
    /// query `q` (`lut[m * 256 + k] = dist(q^(m), C_{m, k})`).
    pub fn build_adc_lut(&self, query: &[f32], lut: &mut [f32]) {
        assert_eq!(query.len(), self.dim);
        assert_eq!(lut.len(), self.m_subspaces * PQ_SUBSPACE_CENTROIDS);

        for m in 0..self.m_subspaces {
            let q_sub = &query[m * self.dsub..(m + 1) * self.dsub];
            let cb_base = m * PQ_SUBSPACE_CENTROIDS * self.dsub;
            let lut_base = m * PQ_SUBSPACE_CENTROIDS;

            match self.metric {
                MetricType::L2 => {
                    for k in 0..PQ_SUBSPACE_CENTROIDS {
                        let c_sub =
                            &self.codebooks[cb_base + k * self.dsub..cb_base + (k + 1) * self.dsub];
                        lut[lut_base + k] = l2_sq_f32(q_sub, c_sub);
                    }
                }
                MetricType::InnerProduct => {
                    for k in 0..PQ_SUBSPACE_CENTROIDS {
                        let c_sub =
                            &self.codebooks[cb_base + k * self.dsub..cb_base + (k + 1) * self.dsub];
                        lut[lut_base + k] = crate::common::dot_f32(q_sub, c_sub);
                    }
                }
            }
        }
    }

    /// Asymmetric Distance Computation (`ADC`) top-`k` search: precomputes the `M x 256` LUT once,
    /// then scans `N` compact `M`-byte PQ codes in 4-vector unrolled L1d-resident batches.
    pub fn search(&self, query: &[f32], k: usize) -> Vec<(usize, f32)> {
        assert_eq!(query.len(), self.dim);
        if k == 0 || self.num_vectors == 0 {
            return Vec::new();
        }

        let mut lut = vec![0.0f32; self.m_subspaces * PQ_SUBSPACE_CENTROIDS];
        self.build_adc_lut(query, &mut lut);

        let mut acc = TopKAccumulator::new(k.min(self.num_vectors), self.metric);
        let m_sub = self.m_subspaces;
        let lut_ptr = lut.as_ptr();
        let codes_ptr = self.codes.as_ptr();

        let mut i = 0usize;
        // 4-vector interleaved scan saturates dual L1d load ports on Intel Kaby Lake-R (i5-8250U).
        while i + 4 <= self.num_vectors {
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut s3 = 0.0f32;

            // SAFETY: `i + 3 < self.num_vectors`, `codes` has `num_vectors * m_sub` bytes,
            // and `lut` has `m_sub * 256` floats so `m * 256 + (byte as usize)` is always `< lut.len()`.
            unsafe {
                let p0 = codes_ptr.add(i * m_sub);
                let p1 = p0.add(m_sub);
                let p2 = p1.add(m_sub);
                let p3 = p2.add(m_sub);

                for m in 0..m_sub {
                    let row = lut_ptr.add(m * PQ_SUBSPACE_CENTROIDS);
                    s0 += *row.add(*p0.add(m) as usize);
                    s1 += *row.add(*p1.add(m) as usize);
                    s2 += *row.add(*p2.add(m) as usize);
                    s3 += *row.add(*p3.add(m) as usize);
                }
            }

            acc.push(i, s0);
            acc.push(i + 1, s1);
            acc.push(i + 2, s2);
            acc.push(i + 3, s3);
            i += 4;
        }

        while i < self.num_vectors {
            let mut s = 0.0f32;
            let code = &self.codes[i * m_sub..(i + 1) * m_sub];
            for m in 0..m_sub {
                s += lut[m * PQ_SUBSPACE_CENTROIDS + (code[m] as usize)];
            }
            acc.push(i, s);
            i += 1;
        }

        acc.into_sorted_vec()
    }
}

#[derive(Debug, Clone, Default)]
struct IvfSq8List {
    ids: Vec<u32>,
    codes: Vec<u8>,
}

/// FAISS `IndexIVFScalarQuantizer` (`QT_8bit`, `by_residual = true`):
/// `nlist` coarse k-means centroids + inverted lists of 8-bit residual codes + tunable `nprobe`.
#[derive(Debug, Clone)]
pub struct FaissIvfSq8 {
    num_vectors: usize,
    dim: usize,
    nlist: usize,
    default_nprobe: usize,
    metric: MetricType,
    coarse_centroids: Vec<f32>,
    r_min: Vec<f32>,
    r_step: Vec<f32>,
    lists: Vec<IvfSq8List>,
}

impl FaissIvfSq8 {
    pub fn train_and_add(
        vectors: &[f32],
        num_vectors: usize,
        dim: usize,
        nlist: usize,
        default_nprobe: usize,
        metric: MetricType,
        kmeans_iters: usize,
        seed: u64,
    ) -> Self {
        assert!(dim > 0 && nlist > 0);
        assert_eq!(vectors.len(), num_vectors * dim);
        let eff_nlist = nlist.min(num_vectors.max(1));

        if num_vectors == 0 {
            return Self {
                num_vectors: 0,
                dim,
                nlist: eff_nlist,
                default_nprobe: default_nprobe.clamp(1, eff_nlist),
                metric,
                coarse_centroids: vec![0.0; eff_nlist * dim],
                r_min: vec![0.0; dim],
                r_step: vec![0.0; dim],
                lists: vec![IvfSq8List::default(); eff_nlist],
            };
        }

        let (coarse_centroids, assignments) = train_kmeans_l2(
            vectors,
            num_vectors,
            dim,
            eff_nlist,
            kmeans_iters,
            seed,
        );

        // Compute residuals `r_i = x_i - C_{assign[i]}` and fit per-dim QT_8bit bounds `[r_min, r_step]`.
        let mut residuals = vec![0.0f32; num_vectors * dim];
        let mut list_counts = vec![0usize; eff_nlist];
        for i in 0..num_vectors {
            let c = assignments[i];
            list_counts[c] += 1;
            let x = &vectors[i * dim..(i + 1) * dim];
            let cen = &coarse_centroids[c * dim..(c + 1) * dim];
            let r = &mut residuals[i * dim..(i + 1) * dim];
            for d in 0..dim {
                r[d] = x[d] - cen[d];
            }
        }

        let (r_min, r_step) = train_per_dim_bounds(&residuals, num_vectors, dim, 255.0);

        let mut lists: Vec<IvfSq8List> = list_counts
            .iter()
            .map(|&cnt| IvfSq8List {
                ids: Vec::with_capacity(cnt),
                codes: Vec::with_capacity(cnt * dim),
            })
            .collect();

        let mut tmp_code = vec![0u8; dim];
        for i in 0..num_vectors {
            let c = assignments[i];
            encode_sq8_vector(
                &residuals[i * dim..(i + 1) * dim],
                &r_min,
                &r_step,
                &mut tmp_code,
            );
            lists[c].ids.push(i as u32);
            lists[c].codes.extend_from_slice(&tmp_code);
        }

        Self {
            num_vectors,
            dim,
            nlist: eff_nlist,
            default_nprobe: default_nprobe.clamp(1, eff_nlist),
            metric,
            coarse_centroids,
            r_min,
            r_step,
            lists,
        }
    }

    #[inline]
    pub fn nlist(&self) -> usize {
        self.nlist
    }

    #[inline]
    pub fn default_nprobe(&self) -> usize {
        self.default_nprobe
    }

    pub fn set_default_nprobe(&mut self, nprobe: usize) {
        self.default_nprobe = nprobe.clamp(1, self.nlist);
    }

    /// Physical in-RAM storage footprint in bytes (coarse centroids + residual SQ8 bounds + inverted lists).
    pub fn memory_bytes(&self) -> usize {
        let meta = (self.coarse_centroids.len() + self.r_min.len() + self.r_step.len())
            * core::mem::size_of::<f32>();
        let inv: usize = self
            .lists
            .iter()
            .map(|l| l.ids.len() * core::mem::size_of::<u32>() + l.codes.len())
            .sum();
        meta + inv
    }

    #[inline]
    pub fn search(&self, query: &[f32], k: usize) -> Vec<(usize, f32)> {
        self.search_with_nprobe(query, k, self.default_nprobe)
    }

    /// Probes top `nprobe` coarse Voronoi cells and evaluates residual `QT_8bit` distances via AVX2.
    pub fn search_with_nprobe(&self, query: &[f32], k: usize, nprobe: usize) -> Vec<(usize, f32)> {
        assert_eq!(query.len(), self.dim);
        if k == 0 || self.num_vectors == 0 {
            return Vec::new();
        }
        let probes = nprobe.clamp(1, self.nlist);

        // Coarse centroid selection under the index metric.
        let mut coarse_acc = TopKAccumulator::new(probes, self.metric);
        for c in 0..self.nlist {
            let cen = &self.coarse_centroids[c * self.dim..(c + 1) * self.dim];
            coarse_acc.push(c, metric_distance(self.metric, query, cen));
        }
        let selected_cells = coarse_acc.into_sorted_vec();

        let mut acc = TopKAccumulator::new(k.min(self.num_vectors), self.metric);

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let use_avx2 = std::is_x86_feature_detected!("avx2");
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        let use_avx2 = false;

        match self.metric {
            MetricType::L2 => {
                let mut q_shift = vec![0.0f32; self.dim];
                for (cell_id, _) in selected_cells {
                    let list = &self.lists[cell_id];
                    if list.ids.is_empty() {
                        continue;
                    }
                    let cen = &self.coarse_centroids[cell_id * self.dim..(cell_id + 1) * self.dim];
                    for d in 0..self.dim {
                        q_shift[d] = (query[d] - cen[d]) - self.r_min[d];
                    }

                    if use_avx2 {
                        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                        unsafe {
                            for (j, &id_u32) in list.ids.iter().enumerate() {
                                let c_slice = &list.codes[j * self.dim..(j + 1) * self.dim];
                                acc.push(id_u32 as usize, sq8_l2_avx2(c_slice, &q_shift, &self.r_step));
                            }
                        }
                    } else {
                        for (j, &id_u32) in list.ids.iter().enumerate() {
                            let c_slice = &list.codes[j * self.dim..(j + 1) * self.dim];
                            acc.push(id_u32 as usize, sq8_l2_scalar(c_slice, &q_shift, &self.r_step));
                        }
                    }
                }
            }
            MetricType::InnerProduct => {
                let mut q_rmin_dot = 0.0f32;
                let mut q_scaled = Vec::with_capacity(self.dim);
                for d in 0..self.dim {
                    q_rmin_dot += query[d] * self.r_min[d];
                    q_scaled.push(query[d] * self.r_step[d]);
                }

                for (cell_id, qc_dot) in selected_cells {
                    let list = &self.lists[cell_id];
                    if list.ids.is_empty() {
                        continue;
                    }
                    let cell_base = qc_dot + q_rmin_dot;

                    if use_avx2 {
                        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                        unsafe {
                            for (j, &id_u32) in list.ids.iter().enumerate() {
                                let c_slice = &list.codes[j * self.dim..(j + 1) * self.dim];
                                acc.push(
                                    id_u32 as usize,
                                    sq8_ip_avx2(c_slice, &q_scaled, cell_base),
                                );
                            }
                        }
                    } else {
                        for (j, &id_u32) in list.ids.iter().enumerate() {
                            let c_slice = &list.codes[j * self.dim..(j + 1) * self.dim];
                            acc.push(
                                id_u32 as usize,
                                sq8_ip_scalar(c_slice, &q_scaled, cell_base),
                            );
                        }
                    }
                }
            }
        }

        acc.into_sorted_vec()
    }

    /// Selects the smallest `nprobe in 1..=nlist` achieving `Recall@10 >= target_recall`
    /// (or `nlist` if `target_recall` exceeds full-scan SQ8 ceiling).
    pub fn tune_nprobe_for_recall(
        &self,
        queries: &[f32],
        num_queries: usize,
        ground_truth_top10: &[Vec<usize>],
        target_recall: f64,
    ) -> usize {
        for nprobe in 1..=self.nlist {
            let m = evaluate_search_batch(
                queries,
                num_queries,
                self.dim,
                ground_truth_top10,
                self.memory_bytes(),
                |q, k| self.search_with_nprobe(q, k, nprobe),
            );
            if m.recall_at_10 + 1e-12 >= target_recall {
                return nprobe;
            }
        }
        self.nlist
    }
}
