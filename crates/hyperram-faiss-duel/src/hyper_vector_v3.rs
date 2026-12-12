// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Checkbox 6: `HyperVectorV3` — Multi-Stage IVF + Split-Plane (`4+4` / `8+4`) Vector Index
//! with Coarse High-Nibble AVX2 `vpmaddubsw` Pruning & Sub-Plane Refinement.
//!
//! ### 3-Stage Compressed-Domain Search Architecture
//! 1. **Stage 1 — Coarse IVF Voronoi Cell Routing**:
//!    Evaluates `nlist` k-means centroids against query `q` (`MetricType::L2` or `MetricType::InnerProduct`)
//!    and routes to the top `nprobe` inverted lists.
//! 2. **Stage 2 — Coarse High-Nibble Plane (`0.5 B/dim`) AVX2 `vpmaddubsw` Pruning**:
//!    Each intra-cell residual $r_i = x_i - C_c$ is decomposed into physically separated planes:
//!    - [`PlaneLayout::Split4Plus4`] (`1.0 B/dim`): `4-bit High Nibble` (`0.5 B/dim`) + `4-bit Low Nibble` (`0.5 B/dim`).
//!    - [`PlaneLayout::Split8Plus4`] (`1.5 B/dim`): `4-bit High Nibble` (`0.5 B/dim`) + `8-bit Low Byte` (`1.0 B/dim`).
//!    Stage 2 quantizes the cell query $\tilde{q}$ (`q - C_c` for `L2`, `q` for `InnerProduct`) into `i8` once
//!    per cell and scans **ONLY** the contiguous `0.5 B/dim` High-Nibble Plane using saturation-free
//!    AVX2 `_mm256_maddubs_epi16` (`vpmaddubsw`, 64 dimensions per two instructions!) with centered
//!    mid-bucket bias (`+7.5` for `4+4`, `+127.5` for `8+4`) to shortlist `shortlist_rerank` candidates.
//! 3. **Stage 3 — Sub-Plane Refinement**:
//!    Touches the Low Plane **ONLY** for the `shortlist_rerank` survivors (skipping 85%–100% of Low-Plane
//!    DRAM bytes!), reconstructing exact 8-bit (`4+4`) or 12-bit (`8+4`) coordinates in AVX2 registers
//!    against exact `f32` $\tilde{q}$ to hit `Recall@10` operating points `~0.85, 0.95, 0.99, 1.00`.

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use crate::common::{
    evaluate_search_batch, hsum_ps_avx2, metric_distance, train_kmeans_l2, EvalMetrics,
    MetricType, TopKAccumulator,
};

/// Physically separated bit-plane decomposition layout for [`HyperVectorV3`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaneLayout {
    /// `8-bit` residual split into `4-bit High Plane` (`0.5 B/dim`) + `4-bit Low Plane` (`0.5 B/dim`).
    Split4Plus4,
    /// `12-bit` residual split into `4-bit High Plane` (`0.5 B/dim`) + `8-bit Low Plane` (`1.0 B/dim`).
    Split8Plus4,
}

impl PlaneLayout {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Split4Plus4 => "Split4+4(8b)",
            Self::Split8Plus4 => "Split8+4(12b)",
        }
    }
}

/// Tunable multi-stage search parameters `(nprobe, shortlist_rerank)` for [`HyperVectorV3`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HyperSearchParams {
    /// Number of IVF Voronoi lists probed in Stage 1 (`1..=nlist`).
    pub nprobe: usize,
    /// Number of top Stage-2 High-Plane candidates whose Low Plane is touched in Stage 3.
    /// When `0`, Stage 3 is skipped completely (`100%` Low-Plane DRAM skip).
    pub shortlist_rerank: usize,
}

/// Per-query / batch plane-pruning DRAM bandwidth savings telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct HyperPruneTelemetry {
    pub candidates_scanned_high_plane: usize,
    pub candidates_refined_low_plane: usize,
    pub high_plane_bytes_read: usize,
    pub low_plane_bytes_read: usize,
    pub low_plane_bytes_skipped: usize,
    pub low_plane_skip_ratio: f64,
}

/// Matched Iso-Recall operating point returned by [`HyperVectorV3::tune_iso_recall_curve`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IsoRecallOperatingPoint {
    pub target_recall_at_10: f64,
    pub params: HyperSearchParams,
    pub metrics: EvalMetrics,
    pub telemetry: HyperPruneTelemetry,
}

#[derive(Debug, Clone, Default)]
struct HyperIvfCell {
    ids: Vec<u32>,
    /// Contiguous 4-bit High-Nibble Plane (`len = count * (padded_dim / 2)`):
    /// In each 64-dim chunk `c`, byte `j in 0..32` packs `h[64*c + j] | (h[64*c + 32 + j] << 4)`.
    high_plane: Vec<u8>,
    /// Physically separated Low Plane:
    /// - `Split4Plus4`: `count * (padded_dim / 2)` packed 4-bit low nibbles (`l[64*c + j] | (l[64*c + 32 + j] << 4)`).
    /// - `Split8Plus4`: `count * padded_dim` contiguous 8-bit low bytes.
    low_plane: Vec<u8>,
    scales: Vec<f32>,
    zero_points: Vec<f32>,
    /// Precomputed $\|\hat{r}_i\|_2^2$ over `0..dim` (allocated ONLY for `MetricType::L2`, empty for `InnerProduct`).
    res_norm_sq: Vec<f32>,
}

/// HyperRAM v3 Multi-Stage IVF + Split-Plane Vector Index (`HyperVectorV3`).
#[derive(Debug, Clone)]
pub struct HyperVectorV3 {
    num_vectors: usize,
    dim: usize,
    padded_dim: usize,
    chunks64: usize,
    nlist: usize,
    layout: PlaneLayout,
    metric: MetricType,
    default_params: HyperSearchParams,
    coarse_centroids: Vec<f32>,
    cells: Vec<HyperIvfCell>,
}

impl HyperVectorV3 {
    /// Trains `nlist` IVF coarse centroids via deterministic k-means and encodes intra-cell
    /// residuals into physically separated High-Nibble (`0.5 B/dim`) and Low (`0.5` or `1.0 B/dim`) planes.
    #[allow(clippy::too_many_arguments)]
    pub fn train_and_add(
        vectors: &[f32],
        num_vectors: usize,
        dim: usize,
        nlist: usize,
        layout: PlaneLayout,
        metric: MetricType,
        default_params: HyperSearchParams,
        kmeans_iters: usize,
        seed: u64,
    ) -> Self {
        assert!(dim > 0 && nlist > 0, "dim and nlist must be > 0");
        assert_eq!(vectors.len(), num_vectors * dim);

        let chunks64 = (dim + 63) / 64;
        let padded_dim = chunks64 * 64;
        let half_padded = padded_dim / 2;
        let low_stride = match layout {
            PlaneLayout::Split4Plus4 => half_padded,
            PlaneLayout::Split8Plus4 => padded_dim,
        };
        let eff_nlist = nlist.min(num_vectors.max(1));

        if num_vectors == 0 {
            return Self {
                num_vectors: 0,
                dim,
                padded_dim,
                chunks64,
                nlist: eff_nlist,
                layout,
                metric,
                default_params: HyperSearchParams {
                    nprobe: default_params.nprobe.clamp(1, eff_nlist),
                    shortlist_rerank: default_params.shortlist_rerank,
                },
                coarse_centroids: vec![0.0; eff_nlist * dim],
                cells: vec![HyperIvfCell::default(); eff_nlist],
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

        let mut counts = vec![0usize; eff_nlist];
        for &c in &assignments {
            counts[c] += 1;
        }

        let mut cells: Vec<HyperIvfCell> = counts
            .iter()
            .map(|&cnt| HyperIvfCell {
                ids: Vec::with_capacity(cnt),
                high_plane: Vec::with_capacity(cnt * half_padded),
                low_plane: Vec::with_capacity(cnt * low_stride),
                scales: Vec::with_capacity(cnt),
                zero_points: Vec::with_capacity(cnt),
                res_norm_sq: if metric == MetricType::L2 {
                    Vec::with_capacity(cnt)
                } else {
                    Vec::new()
                },
            })
            .collect();

        let q_max = match layout {
            PlaneLayout::Split4Plus4 => 255.0f32,
            PlaneLayout::Split8Plus4 => 4095.0f32,
        };
        let q_max_u32 = q_max as u32;

        let mut res_buf = vec![0.0f32; padded_dim];
        let mut u_codes = vec![0u16; padded_dim];
        let mut h_tmp = vec![0u8; half_padded];
        let mut l_tmp = vec![0u8; low_stride];

        for i in 0..num_vectors {
            let c = assignments[i];
            let x = &vectors[i * dim..(i + 1) * dim];
            let cen = &coarse_centroids[c * dim..(c + 1) * dim];

            let mut min_r = f32::INFINITY;
            let mut max_r = f32::NEG_INFINITY;
            for d in 0..dim {
                let r = x[d] - cen[d];
                res_buf[d] = r;
                if r < min_r {
                    min_r = r;
                }
                if r > max_r {
                    max_r = r;
                }
            }
            for d in dim..padded_dim {
                res_buf[d] = 0.0;
            }

            let zp = min_r;
            let span = max_r - min_r;
            let (scale, inv_scale) = if span > 1e-20 {
                (span / q_max, q_max / span)
            } else {
                (0.0f32, 0.0f32)
            };

            u_codes.fill(0);
            let mut norm_sq = 0.0f32;
            for d in 0..dim {
                let u = (((res_buf[d] - zp) * inv_scale).round().clamp(0.0, q_max) as u32)
                    .min(q_max_u32) as u16;
                u_codes[d] = u;
                if metric == MetricType::L2 {
                    let r_hat = zp + scale * (u as f32);
                    norm_sq += r_hat * r_hat;
                }
            }

            // Pack 64-dim chunks into High-Nibble Plane (`0.5 B/dim`) + separate Low Plane.
            match layout {
                PlaneLayout::Split4Plus4 => {
                    for ch in 0..chunks64 {
                        let base_d = ch * 64;
                        let base_b = ch * 32;
                        for j in 0..32 {
                            let u0 = u_codes[base_d + j] as u8;
                            let u1 = u_codes[base_d + 32 + j] as u8;
                            let h0 = (u0 >> 4) & 0x0F;
                            let h1 = (u1 >> 4) & 0x0F;
                            let l0 = u0 & 0x0F;
                            let l1 = u1 & 0x0F;
                            h_tmp[base_b + j] = h0 | (h1 << 4);
                            l_tmp[base_b + j] = l0 | (l1 << 4);
                        }
                    }
                }
                PlaneLayout::Split8Plus4 => {
                    for ch in 0..chunks64 {
                        let base_d = ch * 64;
                        let base_b = ch * 32;
                        for j in 0..32 {
                            let u0 = u_codes[base_d + j];
                            let u1 = u_codes[base_d + 32 + j];
                            let h0 = ((u0 >> 8) & 0x0F) as u8;
                            let h1 = ((u1 >> 8) & 0x0F) as u8;
                            h_tmp[base_b + j] = h0 | (h1 << 4);
                            l_tmp[base_d + j] = (u0 & 0xFF) as u8;
                            l_tmp[base_d + 32 + j] = (u1 & 0xFF) as u8;
                        }
                    }
                }
            }

            let cell = &mut cells[c];
            cell.ids.push(i as u32);
            cell.high_plane.extend_from_slice(&h_tmp);
            cell.low_plane.extend_from_slice(&l_tmp);
            cell.scales.push(scale);
            cell.zero_points.push(zp);
            if metric == MetricType::L2 {
                cell.res_norm_sq.push(norm_sq);
            }
        }

        Self {
            num_vectors,
            dim,
            padded_dim,
            chunks64,
            nlist: eff_nlist,
            layout,
            metric,
            default_params: HyperSearchParams {
                nprobe: default_params.nprobe.clamp(1, eff_nlist),
                shortlist_rerank: default_params.shortlist_rerank,
            },
            coarse_centroids,
            cells,
        }
    }

    #[inline]
    pub fn layout(&self) -> PlaneLayout {
        self.layout
    }

    #[inline]
    pub fn nlist(&self) -> usize {
        self.nlist
    }

    #[inline]
    pub fn default_params(&self) -> HyperSearchParams {
        self.default_params
    }

    pub fn set_default_params(&mut self, params: HyperSearchParams) {
        self.default_params = HyperSearchParams {
            nprobe: params.nprobe.clamp(1, self.nlist),
            shortlist_rerank: params.shortlist_rerank,
        };
    }

    /// Physical in-RAM storage footprint in bytes (coarse centroids + separated planes + per-vector metadata).
    pub fn memory_bytes(&self) -> usize {
        let coarse = self.coarse_centroids.len() * core::mem::size_of::<f32>();
        let cells_bytes: usize = self
            .cells
            .iter()
            .map(|c| {
                c.ids.len() * core::mem::size_of::<u32>()
                    + c.high_plane.len()
                    + c.low_plane.len()
                    + (c.scales.len() + c.zero_points.len() + c.res_norm_sq.len())
                        * core::mem::size_of::<f32>()
            })
            .sum();
        coarse + cells_bytes
    }

    #[inline]
    pub fn search(&self, query: &[f32], k: usize) -> Vec<(usize, f32)> {
        self.search_with_params(query, k, self.default_params).0
    }

    /// Executes 3-stage IVF + High-Nibble AVX2 `vpmaddubsw` Pruning + Sub-Plane Refinement,
    /// returning `(top_k_results, plane_prune_telemetry)`.
    pub fn search_with_params(
        &self,
        query: &[f32],
        k: usize,
        params: HyperSearchParams,
    ) -> (Vec<(usize, f32)>, HyperPruneTelemetry) {
        assert_eq!(query.len(), self.dim);
        if k == 0 || self.num_vectors == 0 {
            return (Vec::new(), HyperPruneTelemetry::default());
        }

        let probes = params.nprobe.clamp(1, self.nlist);
        let half_padded = self.padded_dim / 2;
        let low_stride = match self.layout {
            PlaneLayout::Split4Plus4 => half_padded,
            PlaneLayout::Split8Plus4 => self.padded_dim,
        };

        // Stage 1: Coarse IVF cell selection (zero-alloc argbest fast-path for `nprobe == 1`).
        let mut single_cell_buf = [(0usize, 0.0f32); 1];
        let multi_cell_vec;
        let selected_cells: &[(usize, f32)] = if probes == 1 {
            let mut best_c = 0usize;
            let mut best_v = metric_distance(
                self.metric,
                query,
                &self.coarse_centroids[0..self.dim],
            );
            for c in 1..self.nlist {
                let cen = &self.coarse_centroids[c * self.dim..(c + 1) * self.dim];
                let d = metric_distance(self.metric, query, cen);
                let better = match self.metric {
                    MetricType::L2 => d < best_v,
                    MetricType::InnerProduct => d > best_v,
                };
                if better {
                    best_v = d;
                    best_c = c;
                }
            }
            single_cell_buf[0] = (best_c, best_v);
            &single_cell_buf
        } else {
            let mut coarse_acc = TopKAccumulator::new(probes, self.metric);
            for c in 0..self.nlist {
                let cen = &self.coarse_centroids[c * self.dim..(c + 1) * self.dim];
                coarse_acc.push(c, metric_distance(self.metric, query, cen));
            }
            multi_cell_vec = coarse_acc.into_sorted_vec();
            &multi_cell_vec
        };

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let use_avx2 = std::is_x86_feature_detected!("avx2");
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        let use_avx2 = false;

        let shortlist_cap = if params.shortlist_rerank == 0 {
            k.min(self.num_vectors)
        } else {
            params.shortlist_rerank.max(k).min(self.num_vectors)
        };

        // Encode `(cell_slot << 32) | local_idx` as `usize` inside `TopKAccumulator` (64-bit host)
        // so Stage 2 requires ZERO heap allocations per candidate!
        let mut stage2_acc = TopKAccumulator::new(shortlist_cap, self.metric);

        // Stack fast-path (`<= 512` dims, `<= 4` probes) eliminates 3 per-query heap allocations!
        let mut q_i8_stack = [0i8; 512];
        let mut q_i8_heap = Vec::new();
        let q_i8: &mut [i8] = if self.padded_dim <= 512 {
            &mut q_i8_stack[..self.padded_dim]
        } else {
            q_i8_heap.resize(self.padded_dim, 0);
            &mut q_i8_heap
        };

        let needed_qf32 = selected_cells.len() * self.padded_dim;
        let mut cell_q_stack = [0.0f32; 4 * 512];
        let mut cell_q_heap = Vec::new();
        let cell_q_f32: &mut [f32] = if needed_qf32 <= cell_q_stack.len() {
            &mut cell_q_stack[..needed_qf32]
        } else {
            cell_q_heap.resize(needed_qf32, 0.0);
            &mut cell_q_heap
        };

        let mut base_stack = [0.0f32; 8];
        let mut base_heap = Vec::new();
        let cell_base_scalar: &mut [f32] = if selected_cells.len() <= base_stack.len() {
            &mut base_stack[..selected_cells.len()]
        } else {
            base_heap.resize(selected_cells.len(), 0.0);
            &mut base_heap
        };

        let (high_shift, mid_low_center): (u32, f32) = match self.layout {
            PlaneLayout::Split4Plus4 => (4, 7.5),
            PlaneLayout::Split8Plus4 => (8, 127.5),
        };
        let high_mult = (1u32 << high_shift) as f32;

        let mut scanned_high = 0usize;

        // Shared `i8` quantization for InnerProduct (where `q_tilde == query` across all cells).
        let ip_shared_qi8 = if self.metric == MetricType::InnerProduct {
            Some(quantize_padded_i8(query, self.padded_dim, q_i8))
        } else {
            None
        };

        for (slot_idx, &(cell_id, coarse_val)) in selected_cells.iter().enumerate() {
            let cell = &self.cells[cell_id];
            let cnt = cell.ids.len();
            if cnt == 0 {
                continue;
            }
            scanned_high += cnt;

            let q_cell = &mut cell_q_f32[slot_idx * self.padded_dim..(slot_idx + 1) * self.padded_dim];
            let (q_scale, q_i8_sum_active, q_sum_hat_active) = match self.metric {
                MetricType::L2 => {
                    let cen = &self.coarse_centroids[cell_id * self.dim..(cell_id + 1) * self.dim];
                    let mut qc_norm_sq = 0.0f32;
                    for d in 0..self.dim {
                        let diff = query[d] - cen[d];
                        q_cell[d] = diff;
                        qc_norm_sq += diff * diff;
                    }
                    for d in self.dim..self.padded_dim {
                        q_cell[d] = 0.0;
                    }
                    cell_base_scalar[slot_idx] = qc_norm_sq;
                    quantize_padded_i8(&q_cell[..self.dim], self.padded_dim, q_i8)
                }
                MetricType::InnerProduct => {
                    q_cell[..self.dim].copy_from_slice(query);
                    for d in self.dim..self.padded_dim {
                        q_cell[d] = 0.0;
                    }
                    cell_base_scalar[slot_idx] = coarse_val; // `<query, C_c>`
                    ip_shared_qi8.unwrap()
                }
            };

            let mid_bias = mid_low_center * (q_i8_sum_active as f32);

            // Stage 2: Scan ONLY the `0.5 B/dim` High-Nibble Plane via inlined AVX2 `vpmaddubsw`
            // (zero per-candidate function call / `vzeroupper` transitions; 4-candidate `vphaddd` batching for 128d)!
            if use_avx2 && q_scale != 0.0 {
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                unsafe {
                    scan_cell_high_plane_avx2(
                        cell,
                        q_i8,
                        self.chunks64,
                        half_padded,
                        slot_idx,
                        self.metric,
                        cell_base_scalar[slot_idx],
                        q_scale,
                        q_sum_hat_active,
                        high_mult,
                        mid_bias,
                        &mut stage2_acc,
                    );
                }
            } else {
                for local_idx in 0..cnt {
                    let hp_off = local_idx * half_padded;
                    let high_dot = if q_scale == 0.0 {
                        0i32
                    } else {
                        dot_nibble4_scalar(
                            &cell.high_plane[hp_off..hp_off + half_padded],
                            q_i8,
                            self.chunks64,
                        )
                    };

                    let approx_qr_dot = cell.zero_points[local_idx] * q_sum_hat_active
                        + (cell.scales[local_idx] * q_scale)
                            * ((high_dot as f32) * high_mult + mid_bias);

                    let coarse_score = match self.metric {
                        MetricType::L2 => {
                            cell_base_scalar[slot_idx] + cell.res_norm_sq[local_idx]
                                - 2.0 * approx_qr_dot
                        }
                        MetricType::InnerProduct => cell_base_scalar[slot_idx] + approx_qr_dot,
                    };

                    let packed_token = (slot_idx << 32) | local_idx;
                    stage2_acc.push(packed_token, coarse_score);
                }
            }
        }

        let shortlisted = stage2_acc.into_sorted_vec();

        // Fast-path when `shortlist_rerank == 0`: pure 4-bit High-Plane mode (`100%` Low Plane skipped!).
        if params.shortlist_rerank == 0 {
            let out: Vec<(usize, f32)> = shortlisted
                .into_iter()
                .take(k)
                .map(|(tok, score)| {
                    let slot_idx = tok >> 32;
                    let local_idx = tok & 0xFFFF_FFFF;
                    let cell_id = selected_cells[slot_idx].0;
                    (self.cells[cell_id].ids[local_idx] as usize, score)
                })
                .collect();

            let total_low_bytes = scanned_high * low_stride;
            return (
                out,
                HyperPruneTelemetry {
                    candidates_scanned_high_plane: scanned_high,
                    candidates_refined_low_plane: 0,
                    high_plane_bytes_read: scanned_high * half_padded,
                    low_plane_bytes_read: 0,
                    low_plane_bytes_skipped: total_low_bytes,
                    low_plane_skip_ratio: if scanned_high > 0 { 1.0 } else { 0.0 },
                },
            );
        }

        // Stage 3: Sub-Plane Refinement — touches `low_plane` ONLY for the shortlisted survivors!
        let refined_count = shortlisted.len();
        let mut final_acc = TopKAccumulator::new(k.min(refined_count), self.metric);

        for (tok, _) in shortlisted {
            let slot_idx = tok >> 32;
            let local_idx = tok & 0xFFFF_FFFF;
            let cell_id = selected_cells[slot_idx].0;
            let cell = &self.cells[cell_id];

            let hp = &cell.high_plane[local_idx * half_padded..(local_idx + 1) * half_padded];
            let lp = &cell.low_plane[local_idx * low_stride..(local_idx + 1) * low_stride];
            let q_cell =
                &cell_q_f32[slot_idx * self.padded_dim..(slot_idx + 1) * self.padded_dim];
            let zp = cell.zero_points[local_idx];
            let scale = cell.scales[local_idx];

            let qr_dot = if use_avx2 {
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                unsafe {
                    refine_subplanes_dot_f32_avx2(
                        self.layout,
                        hp,
                        lp,
                        q_cell,
                        self.dim,
                        self.chunks64,
                        zp,
                        scale,
                    )
                }
                #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
                {
                    0.0
                }
            } else {
                refine_subplanes_dot_f32_scalar(
                    self.layout,
                    hp,
                    lp,
                    q_cell,
                    self.dim,
                    self.chunks64,
                    zp,
                    scale,
                )
            };

            let exact_quant_score = match self.metric {
                MetricType::L2 => {
                    (cell_base_scalar[slot_idx] + cell.res_norm_sq[local_idx] - 2.0 * qr_dot)
                        .max(0.0)
                }
                MetricType::InnerProduct => cell_base_scalar[slot_idx] + qr_dot,
            };

            final_acc.push(cell.ids[local_idx] as usize, exact_quant_score);
        }

        let total_low = scanned_high * low_stride;
        let read_low = refined_count * low_stride;
        let skipped_low = total_low.saturating_sub(read_low);
        let skip_ratio = if total_low > 0 {
            (skipped_low as f64) / (total_low as f64)
        } else {
            0.0
        };

        (
            final_acc.into_sorted_vec(),
            HyperPruneTelemetry {
                candidates_scanned_high_plane: scanned_high,
                candidates_refined_low_plane: refined_count,
                high_plane_bytes_read: scanned_high * half_padded,
                low_plane_bytes_read: read_low,
                low_plane_bytes_skipped: skipped_low,
                low_plane_skip_ratio: skip_ratio,
            },
        )
    }

    /// Auto-tunes `(nprobe, shortlist_rerank)` to hit matched Iso-Recall operating points
    /// (e.g. `target_recalls = &[0.85, 0.95, 0.99, 1.00]`), choosing the lowest-bandwidth /
    /// highest-QPS parameter pair achieving each target `Recall@10`.
    pub fn tune_iso_recall_curve(
        &self,
        queries: &[f32],
        num_queries: usize,
        ground_truth_top10: &[Vec<usize>],
        target_recalls: &[f64],
    ) -> Vec<IsoRecallOperatingPoint> {
        let mut nprobe_grid = Vec::new();
        let mut p = 1usize;
        while p < self.nlist {
            nprobe_grid.push(p);
            p = if p < 4 { p + 1 } else { (p * 3 + 1) / 2 };
        }
        nprobe_grid.push(self.nlist);
        nprobe_grid.dedup();

        let rerank_grid = [0usize, 12, 20, 32, 48, 64, 96, 160, 256];
        let avg_cell_len = (self.num_vectors + self.nlist - 1) / self.nlist.max(1);
        let half_padded = self.padded_dim / 2;
        let low_stride = match self.layout {
            PlaneLayout::Split4Plus4 => half_padded,
            PlaneLayout::Split8Plus4 => self.padded_dim,
        };

        // Enumerate candidate `(nprobe, shortlist_rerank)` pairs ordered by ascending DRAM byte traffic!
        let mut candidates: Vec<(usize, HyperSearchParams)> = Vec::new();
        for &np in &nprobe_grid {
            let est_scanned = (np * avg_cell_len).min(self.num_vectors);
            for &rr in &rerank_grid {
                if rr > est_scanned && rr > 12 {
                    continue;
                }
                let est_bytes = est_scanned * half_padded + rr.min(est_scanned) * low_stride;
                candidates.push((
                    est_bytes,
                    HyperSearchParams {
                        nprobe: np,
                        shortlist_rerank: rr,
                    },
                ));
            }
            // Also include full-cell refinement at high nprobe so Recall@10 = 1.00 is always reachable.
            let full_bytes = est_scanned * (half_padded + low_stride);
            candidates.push((
                full_bytes,
                HyperSearchParams {
                    nprobe: np,
                    shortlist_rerank: est_scanned.max(10),
                },
            ));
        }
        candidates.sort_by_key(|(cost, prm)| (*cost, prm.nprobe, prm.shortlist_rerank));
        candidates.dedup_by_key(|(_, prm)| (prm.nprobe, prm.shortlist_rerank));

        // Measure `(Recall@10, EvalMetrics, Telemetry)` across candidate schedule lazily / cached.
        let mut evaluated: Vec<(HyperSearchParams, EvalMetrics, HyperPruneTelemetry)> =
            Vec::with_capacity(candidates.len());
        for (_, prm) in candidates {
            let mut sum_tel = HyperPruneTelemetry::default();
            let metrics = evaluate_search_batch(
                queries,
                num_queries,
                self.dim,
                ground_truth_top10,
                self.memory_bytes(),
                |q, k| {
                    let (res, tel) = self.search_with_params(q, k, prm);
                    sum_tel.candidates_scanned_high_plane += tel.candidates_scanned_high_plane;
                    sum_tel.candidates_refined_low_plane += tel.candidates_refined_low_plane;
                    sum_tel.high_plane_bytes_read += tel.high_plane_bytes_read;
                    sum_tel.low_plane_bytes_read += tel.low_plane_bytes_read;
                    sum_tel.low_plane_bytes_skipped += tel.low_plane_bytes_skipped;
                    res
                },
            );
            let nq = num_queries.max(1);
            let total_low = sum_tel.low_plane_bytes_read + sum_tel.low_plane_bytes_skipped;
            let avg_tel = HyperPruneTelemetry {
                candidates_scanned_high_plane: sum_tel.candidates_scanned_high_plane / nq,
                candidates_refined_low_plane: sum_tel.candidates_refined_low_plane / nq,
                high_plane_bytes_read: sum_tel.high_plane_bytes_read / nq,
                low_plane_bytes_read: sum_tel.low_plane_bytes_read / nq,
                low_plane_bytes_skipped: sum_tel.low_plane_bytes_skipped / nq,
                low_plane_skip_ratio: if total_low > 0 {
                    (sum_tel.low_plane_bytes_skipped as f64) / (total_low as f64)
                } else {
                    0.0
                },
            };
            let reached_perfect = metrics.recall_at_10 >= 1.0 - 1e-12;
            evaluated.push((prm, metrics, avg_tel));
            if reached_perfect {
                break;
            }
        }

        let max_recall = evaluated
            .iter()
            .map(|(_, m, _)| m.recall_at_10)
            .fold(0.0f64, f64::max);

        let mut out = Vec::with_capacity(target_recalls.len());
        for &target in target_recalls {
            // Choose the lowest-DRAM-cost (first in byte-sorted schedule) configuration meeting `target`,
            // or the lowest-DRAM-cost configuration achieving `max_recall` if quantization saturates just shy of `target`.
            let eff_target = target.min(max_recall);
            let chosen = evaluated
                .iter()
                .find(|(_, m, _)| m.recall_at_10 + 1e-9 >= eff_target)
                .copied()
                .unwrap();

            out.push(IsoRecallOperatingPoint {
                target_recall_at_10: target,
                params: chosen.0,
                metrics: chosen.1,
                telemetry: chosen.2,
            });
        }
        out
    }
}

/// Quantizes active `q_active` (`len = dim`) into zero-padded `out_i8` (`len = padded_dim`),
/// returning `(q_scale, sum_active_qi8, q_sum_hat_active)`.
#[inline]
fn quantize_padded_i8(q_active: &[f32], padded_dim: usize, out_i8: &mut [i8]) -> (f32, i32, f32) {
    let dim = q_active.len();
    let mut amax = 0.0f32;
    for &x in q_active {
        let a = x.abs();
        if a > amax {
            amax = a;
        }
    }
    if amax <= 1e-20 {
        out_i8[..padded_dim].fill(0);
        return (0.0, 0, 0.0);
    }
    let q_scale = amax / 127.0;
    let inv = 127.0 / amax;
    let mut sum_i32 = 0i32;
    for d in 0..dim {
        let qi = (q_active[d] * inv).round().clamp(-127.0, 127.0) as i8;
        out_i8[d] = qi;
        sum_i32 += qi as i32;
    }
    for d in dim..padded_dim {
        out_i8[d] = 0;
    }
    (q_scale, sum_i32, (sum_i32 as f32) * q_scale)
}

#[inline]
fn dot_nibble4_scalar(hp: &[u8], q_i8: &[i8], chunks64: usize) -> i32 {
    let mut sum = 0i32;
    for c in 0..chunks64 {
        let base_d = c * 64;
        let base_b = c * 32;
        for j in 0..32 {
            let byte = hp[base_b + j];
            let h0 = (byte & 0x0F) as i32;
            let h1 = (byte >> 4) as i32;
            sum += h0 * (q_i8[base_d + j] as i32) + h1 * (q_i8[base_d + 32 + j] as i32);
        }
    }
    sum
}

/// Saturation-free AVX2 `_mm256_maddubs_epi16` (`vpmaddubsw`) 4-bit High-Nibble inner product.
/// Processes 64 dimensions per iteration (`max_abs` over 4 chunks = `4 * 2 * 15 * 127 = 15,240 <= 32,767`).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn dot_nibble4_avx2(hp: *const u8, q_ptr: *const i8, chunks64: usize) -> i32 {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let ones_i16 = _mm256_set1_epi16(1);
    let mut acc_i32 = _mm256_setzero_si256();
    let mut c = 0usize;

    while c + 4 <= chunks64 {
        let mut acc_i16 = _mm256_setzero_si256();
        for step in 0..4 {
            let cc = c + step;
            let vh = _mm256_loadu_si256(hp.add(cc * 32) as *const __m256i);
            let u0 = _mm256_and_si256(vh, mask_0f);
            let u1 = _mm256_and_si256(_mm256_srli_epi16(vh, 4), mask_0f);
            let q0 = _mm256_loadu_si256(q_ptr.add(cc * 64) as *const __m256i);
            let q1 = _mm256_loadu_si256(q_ptr.add(cc * 64 + 32) as *const __m256i);
            acc_i16 = _mm256_add_epi16(acc_i16, _mm256_maddubs_epi16(u0, q0));
            acc_i16 = _mm256_add_epi16(acc_i16, _mm256_maddubs_epi16(u1, q1));
        }
        acc_i32 = _mm256_add_epi32(acc_i32, _mm256_madd_epi16(acc_i16, ones_i16));
        c += 4;
    }

    if c < chunks64 {
        let mut acc_i16 = _mm256_setzero_si256();
        while c < chunks64 {
            let vh = _mm256_loadu_si256(hp.add(c * 32) as *const __m256i);
            let u0 = _mm256_and_si256(vh, mask_0f);
            let u1 = _mm256_and_si256(_mm256_srli_epi16(vh, 4), mask_0f);
            let q0 = _mm256_loadu_si256(q_ptr.add(c * 64) as *const __m256i);
            let q1 = _mm256_loadu_si256(q_ptr.add(c * 64 + 32) as *const __m256i);
            acc_i16 = _mm256_add_epi16(acc_i16, _mm256_maddubs_epi16(u0, q0));
            acc_i16 = _mm256_add_epi16(acc_i16, _mm256_maddubs_epi16(u1, q1));
            c += 1;
        }
        acc_i32 = _mm256_add_epi32(acc_i32, _mm256_madd_epi16(acc_i16, ones_i16));
    }

    let hi = _mm256_extracti128_si256(acc_i32, 1);
    let lo = _mm256_castsi256_si128(acc_i32);
    let s128 = _mm_add_epi32(lo, hi);
    let sh1 = _mm_shuffle_epi32(s128, 0b01_00_11_10);
    let s2 = _mm_add_epi32(s128, sh1);
    let sh2 = _mm_shuffle_epi32(s2, 0b10_11_00_01);
    _mm_cvtsi128_si32(_mm_add_epi32(s2, sh2))
}

/// Whole-cell AVX2 Stage-2 High-Plane scanner: keeps `q_i8` vector registers resident across the
/// entire cell (`0` per-candidate `vzeroupper` transitions!) and batches 4 candidates per `vphaddd`
/// reduction when `chunks64 == 2` (`128d`).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn scan_cell_high_plane_avx2(
    cell: &HyperIvfCell,
    q_i8: &[i8],
    chunks64: usize,
    half_padded: usize,
    slot_idx: usize,
    metric: MetricType,
    base_scalar: f32,
    q_scale: f32,
    q_sum_hat_active: f32,
    high_mult: f32,
    mid_bias: f32,
    stage2_acc: &mut TopKAccumulator,
) {
    let cnt = cell.ids.len();
    let hp_base = cell.high_plane.as_ptr();
    let q_ptr = q_i8.as_ptr();
    let slot_hi = slot_idx << 32;

    if chunks64 == 2 {
        let mask_0f = _mm256_set1_epi8(0x0F);
        let ones_i16 = _mm256_set1_epi16(1);
        let q0 = _mm256_loadu_si256(q_ptr as *const __m256i);
        let q1 = _mm256_loadu_si256(q_ptr.add(32) as *const __m256i);
        let q2 = _mm256_loadu_si256(q_ptr.add(64) as *const __m256i);
        let q3 = _mm256_loadu_si256(q_ptr.add(96) as *const __m256i);

        macro_rules! eval_one_128d {
            ($p:expr) => {{
                let vh0 = _mm256_loadu_si256($p as *const __m256i);
                let vh1 = _mm256_loadu_si256(($p).add(32) as *const __m256i);
                let s0 = _mm256_add_epi16(
                    _mm256_maddubs_epi16(_mm256_and_si256(vh0, mask_0f), q0),
                    _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(vh0, 4), mask_0f), q1),
                );
                let s1 = _mm256_add_epi16(
                    _mm256_maddubs_epi16(_mm256_and_si256(vh1, mask_0f), q2),
                    _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(vh1, 4), mask_0f), q3),
                );
                _mm256_madd_epi16(_mm256_add_epi16(s0, s1), ones_i16)
            }};
        }

        let mut i = 0usize;
        while i + 4 <= cnt {
            let p = hp_base.add(i * 64);
            let v0 = eval_one_128d!(p);
            let v1 = eval_one_128d!(p.add(64));
            let v2 = eval_one_128d!(p.add(128));
            let v3 = eval_one_128d!(p.add(192));

            let h01 = _mm256_hadd_epi32(v0, v1);
            let h23 = _mm256_hadd_epi32(v2, v3);
            let h0123 = _mm256_hadd_epi32(h01, h23);
            let sums4 = _mm_add_epi32(
                _mm256_castsi256_si128(h0123),
                _mm256_extracti128_si256(h0123, 1),
            );
            let mut dots = [0i32; 4];
            _mm_storeu_si128(dots.as_mut_ptr() as *mut __m128i, sums4);

            for u in 0..4 {
                let idx = i + u;
                let approx_qr = cell.zero_points[idx] * q_sum_hat_active
                    + (cell.scales[idx] * q_scale) * ((dots[u] as f32) * high_mult + mid_bias);
                let score = match metric {
                    MetricType::L2 => base_scalar + cell.res_norm_sq[idx] - 2.0 * approx_qr,
                    MetricType::InnerProduct => base_scalar + approx_qr,
                };
                stage2_acc.push(slot_hi | idx, score);
            }
            i += 4;
        }
        while i < cnt {
            let hd = dot_nibble4_avx2(hp_base.add(i * 64), q_ptr, 2);
            let approx_qr = cell.zero_points[i] * q_sum_hat_active
                + (cell.scales[i] * q_scale) * ((hd as f32) * high_mult + mid_bias);
            let score = match metric {
                MetricType::L2 => base_scalar + cell.res_norm_sq[i] - 2.0 * approx_qr,
                MetricType::InnerProduct => base_scalar + approx_qr,
            };
            stage2_acc.push(slot_hi | i, score);
            i += 1;
        }
        return;
    }

    for local_idx in 0..cnt {
        let hd = dot_nibble4_avx2(hp_base.add(local_idx * half_padded), q_ptr, chunks64);
        let approx_qr = cell.zero_points[local_idx] * q_sum_hat_active
            + (cell.scales[local_idx] * q_scale) * ((hd as f32) * high_mult + mid_bias);
        let score = match metric {
            MetricType::L2 => base_scalar + cell.res_norm_sq[local_idx] - 2.0 * approx_qr,
            MetricType::InnerProduct => base_scalar + approx_qr,
        };
        stage2_acc.push(slot_hi | local_idx, score);
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn refine_subplanes_dot_f32_scalar(
    layout: PlaneLayout,
    hp: &[u8],
    lp: &[u8],
    q_cell: &[f32],
    dim: usize,
    chunks64: usize,
    zp: f32,
    scale: f32,
) -> f32 {
    let mut q_sum = 0.0f32;
    for &x in &q_cell[..dim] {
        q_sum += x;
    }
    let mut u_dot_q = 0.0f32;
    match layout {
        PlaneLayout::Split4Plus4 => {
            for ch in 0..chunks64 {
                let base_d = ch * 64;
                let base_b = ch * 32;
                for j in 0..32 {
                    let hb = hp[base_b + j];
                    let lb = lp[base_b + j];
                    let u0 = (((hb & 0x0F) << 4) | (lb & 0x0F)) as f32;
                    let u1 = (((hb >> 4) << 4) | (lb >> 4)) as f32;
                    u_dot_q += u0 * q_cell[base_d + j] + u1 * q_cell[base_d + 32 + j];
                }
            }
        }
        PlaneLayout::Split8Plus4 => {
            for ch in 0..chunks64 {
                let base_d = ch * 64;
                let base_b = ch * 32;
                for j in 0..32 {
                    let hb = hp[base_b + j];
                    let u0 = ((((hb & 0x0F) as u16) << 8) | (lp[base_d + j] as u16)) as f32;
                    let u1 = ((((hb >> 4) as u16) << 8) | (lp[base_d + 32 + j] as u16)) as f32;
                    u_dot_q += u0 * q_cell[base_d + j] + u1 * q_cell[base_d + 32 + j];
                }
            }
        }
    }
    // Note: `q_cell[dim..padded_dim]` is zero-filled so padded coordinates contribute 0.0.
    zp * q_sum + scale * u_dot_q
}

/// Stage-3 in-register AVX2 Sub-Plane Refinement: fuses High-Nibble + Low-Plane directly in
/// `__m256i -> __m256` registers against exact `f32` `q_cell` (`q_cell[dim..padded_dim] == 0.0`).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn refine_subplanes_dot_f32_avx2(
    layout: PlaneLayout,
    hp: &[u8],
    lp: &[u8],
    q_cell: &[f32],
    dim: usize,
    chunks64: usize,
    zp: f32,
    scale: f32,
) -> f32 {
    let qp = q_cell.as_ptr();

    // Sum active `q_cell[0..dim]` in AVX2 for `zp * sum(q_cell)`.
    let mut qsum_v = _mm256_setzero_ps();
    let mut d = 0usize;
    while d + 8 <= dim {
        qsum_v = _mm256_add_ps(qsum_v, _mm256_loadu_ps(qp.add(d)));
        d += 8;
    }
    let mut q_sum = hsum_ps_avx2(qsum_v);
    while d < dim {
        q_sum += *qp.add(d);
        d += 1;
    }

    let mask_0f = _mm256_set1_epi8(0x0F);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let hp_ptr = hp.as_ptr();
    let lp_ptr = lp.as_ptr();

    match layout {
        PlaneLayout::Split4Plus4 => {
            for ch in 0..chunks64 {
                let base_d = ch * 64;
                let vh = _mm256_loadu_si256(hp_ptr.add(ch * 32) as *const __m256i);
                let vl = _mm256_loadu_si256(lp_ptr.add(ch * 32) as *const __m256i);

                let h_lo = _mm256_slli_epi16(_mm256_and_si256(vh, mask_0f), 4);
                let l_lo = _mm256_and_si256(vl, mask_0f);
                let u_0_31 = _mm256_or_si256(h_lo, l_lo); // 32 x u8 for dims [0..32]

                let h_hi = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(vh, 4), mask_0f), 4);
                let l_hi = _mm256_and_si256(_mm256_srli_epi16(vl, 4), mask_0f);
                let u_32_63 = _mm256_or_si256(h_hi, l_hi); // 32 x u8 for dims [32..64]

                let u_0_15 = _mm256_castsi256_si128(u_0_31);
                let u_16_31 = _mm256_extracti128_si256(u_0_31, 1);
                let u_32_47 = _mm256_castsi256_si128(u_32_63);
                let u_48_63 = _mm256_extracti128_si256(u_32_63, 1);

                acc0 = _mm256_add_ps(
                    acc0,
                    _mm256_mul_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(u_0_15)),
                        _mm256_loadu_ps(qp.add(base_d)),
                    ),
                );
                acc1 = _mm256_add_ps(
                    acc1,
                    _mm256_mul_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(u_0_15, 8))),
                        _mm256_loadu_ps(qp.add(base_d + 8)),
                    ),
                );
                acc0 = _mm256_add_ps(
                    acc0,
                    _mm256_mul_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(u_16_31)),
                        _mm256_loadu_ps(qp.add(base_d + 16)),
                    ),
                );
                acc1 = _mm256_add_ps(
                    acc1,
                    _mm256_mul_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(u_16_31, 8))),
                        _mm256_loadu_ps(qp.add(base_d + 24)),
                    ),
                );

                acc0 = _mm256_add_ps(
                    acc0,
                    _mm256_mul_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(u_32_47)),
                        _mm256_loadu_ps(qp.add(base_d + 32)),
                    ),
                );
                acc1 = _mm256_add_ps(
                    acc1,
                    _mm256_mul_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(u_32_47, 8))),
                        _mm256_loadu_ps(qp.add(base_d + 40)),
                    ),
                );
                acc0 = _mm256_add_ps(
                    acc0,
                    _mm256_mul_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(u_48_63)),
                        _mm256_loadu_ps(qp.add(base_d + 48)),
                    ),
                );
                acc1 = _mm256_add_ps(
                    acc1,
                    _mm256_mul_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(u_48_63, 8))),
                        _mm256_loadu_ps(qp.add(base_d + 56)),
                    ),
                );
            }
        }
        PlaneLayout::Split8Plus4 => {
            for ch in 0..chunks64 {
                let base_d = ch * 64;
                let vh = _mm256_loadu_si256(hp_ptr.add(ch * 32) as *const __m256i);
                let h_0_31 = _mm256_and_si256(vh, mask_0f);
                let h_32_63 = _mm256_and_si256(_mm256_srli_epi16(vh, 4), mask_0f);

                let h_0_15 = _mm256_castsi256_si128(h_0_31);
                let h_16_31 = _mm256_extracti128_si256(h_0_31, 1);
                let h_32_47 = _mm256_castsi256_si128(h_32_63);
                let h_48_63 = _mm256_extracti128_si256(h_32_63, 1);

                let l_0_15 = _mm_loadu_si128(lp_ptr.add(base_d) as *const __m128i);
                let l_16_31 = _mm_loadu_si128(lp_ptr.add(base_d + 16) as *const __m128i);
                let l_32_47 = _mm_loadu_si128(lp_ptr.add(base_d + 32) as *const __m128i);
                let l_48_63 = _mm_loadu_si128(lp_ptr.add(base_d + 48) as *const __m128i);

                let fuse8 = |h8: __m128i, l8: __m128i, q_off: usize| -> __m256 {
                    let hi32 = _mm256_slli_epi32(_mm256_cvtepu8_epi32(h8), 8);
                    let lo32 = _mm256_cvtepu8_epi32(l8);
                    let u_f32 = _mm256_cvtepi32_ps(_mm256_or_si256(hi32, lo32));
                    _mm256_mul_ps(u_f32, _mm256_loadu_ps(qp.add(q_off)))
                };

                acc0 = _mm256_add_ps(acc0, fuse8(h_0_15, l_0_15, base_d));
                acc1 = _mm256_add_ps(
                    acc1,
                    fuse8(_mm_srli_si128(h_0_15, 8), _mm_srli_si128(l_0_15, 8), base_d + 8),
                );
                acc0 = _mm256_add_ps(acc0, fuse8(h_16_31, l_16_31, base_d + 16));
                acc1 = _mm256_add_ps(
                    acc1,
                    fuse8(_mm_srli_si128(h_16_31, 8), _mm_srli_si128(l_16_31, 8), base_d + 24),
                );
                acc0 = _mm256_add_ps(acc0, fuse8(h_32_47, l_32_47, base_d + 32));
                acc1 = _mm256_add_ps(
                    acc1,
                    fuse8(_mm_srli_si128(h_32_47, 8), _mm_srli_si128(l_32_47, 8), base_d + 40),
                );
                acc0 = _mm256_add_ps(acc0, fuse8(h_48_63, l_48_63, base_d + 48));
                acc1 = _mm256_add_ps(
                    acc1,
                    fuse8(_mm_srli_si128(h_48_63, 8), _mm_srli_si128(l_48_63, 8), base_d + 56),
                );
            }
        }
    }

    let u_dot_q = hsum_ps_avx2(_mm256_add_ps(acc0, acc1));
    zp * q_sum + scale * u_dot_q
}
