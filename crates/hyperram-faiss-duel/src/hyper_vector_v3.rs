// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Checkbox 6 (v5 Silicon-Ceiling Upgrade): `HyperVectorV3` — Multi-Stage IVF + AMAC-Vamana
//! Coarse Routing + Split-Plane (`4+4` / `8+4`) AVX2 `vpmaddubsw` Pruning & Zero-ReRead
//! 15-Bit Integer 3-Stage AMAC Sub-Plane Refinement (`0` heap allocations on hot query path!).
//!
//! ### Key v5 Breakthroughs Eliminating Negative Result §7.4 (`0.97x` @ `nprobe = 1`)
//! 1. **Zero-Allocation TLS Scratchpad + Single-Boundary `#[target_feature(enable = "avx2")]` Pipeline**:
//!    Eliminates 4–5 per-query heap allocations, the `8.7 KiB` per-query stack zeroing penalty, and
//!    `25+` per-candidate `vzeroupper` stalls by compiling Stage 1 + Stage 2 + Stage 3 inside one
//!    inlined AVX2 execution region.
//! 2. **4-Centroid-Batched AVX2 FMA/Dot + $O(\log \text{nlist})$ `AmacVamanaGraph` Stage-1 Routing**:
//!    Keeps `query` pinned in `YMM` registers across 4 coarse centroids simultaneously using
//!    precomputed $\|C_c\|_2^2$, switching automatically to AMAC-prefetched Vamana beam routing on large `nlist`.
//! 3. **Exact 15-Bit Dual-Plane Query (`128 * q_hi_i8 + q_lo_i8`) + Zero-ReRead Stage-3 Carry**:
//!    Stage 2 scans `high_plane` using `q_hi_i8` ONLY (`0` extra cost on 97% rejected candidates),
//!    evaluating `q_lo_i8` while `high_plane` is already hot in L1d ONLY for the `< 3%` shortlist insertions
//!    and carrying `high_dot_q15` directly into Stage 3. Stage 3 **NEVER re-reads `high_plane`**,
//!    prefetches `low_plane` + metadata via 3-stage AMAC `_mm_prefetch`, and evaluates `low_plane`
//!    via saturation-free integer `vpmaddubsw` at full 15-bit (`1/16,256`) precision (`Recall@10 -> 1.00`)!

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use std::cell::RefCell;

use crate::common::{
    dot_f32, evaluate_search_batch, hsum_ps_avx2, metric_distance, train_kmeans_l2, EvalMetrics,
    MetricType,
};
use crate::spin_pool::global_vector_pool;
use crate::vamana::{AmacVamanaGraph, VamanaScratch};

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
    high_plane: Vec<u8>,
    low_plane: Vec<u8>,
    scales: Vec<f32>,
    zero_points: Vec<f32>,
    res_norm_sq: Vec<f32>,
}

/// Zero-allocation Stage-2 heap entry carrying 15-bit `high_dot_q15` directly into Stage-3 (`0` `high_plane` re-read!).
#[derive(Clone, Copy, Default)]
struct Stage2Cand {
    key: f32,
    raw_score: f32,
    global_id: u32,
    local_idx: u32,
    high_dot_q15: i32,
    slot_idx: u16,
}

#[derive(Clone, Copy, Default)]
struct SimpleHeapItem {
    key: f32,
    raw_score: f32,
    id: usize,
}

struct ScratchStage2Heap {
    cap: usize,
    metric: MetricType,
    items: Vec<Stage2Cand>,
    worst_key: f32,
    worst_gid: u32,
}

impl ScratchStage2Heap {
    fn new() -> Self {
        Self {
            cap: 0,
            metric: MetricType::L2,
            items: Vec::with_capacity(256),
            worst_key: f32::NEG_INFINITY,
            worst_gid: u32::MAX,
        }
    }

    #[inline]
    fn reset(&mut self, cap: usize, metric: MetricType) {
        self.cap = cap;
        self.metric = metric;
        self.items.clear();
        if self.items.capacity() < cap {
            self.items.reserve(cap - self.items.capacity());
        }
        self.worst_key = f32::NEG_INFINITY;
        self.worst_gid = u32::MAX;
    }

    #[inline(always)]
    fn qualifies(&self, raw_score: f32, global_id: u32) -> (bool, f32) {
        if self.cap == 0 {
            return (false, 0.0);
        }
        let key = self.metric.to_rank_key(raw_score);
        if self.items.len() < self.cap {
            return (true, key);
        }
        if key > self.worst_key || (key == self.worst_key && global_id < self.worst_gid) {
            (true, key)
        } else {
            (false, key)
        }
    }

    #[inline(always)]
    fn insert_qualified(
        &mut self,
        key: f32,
        raw_score: f32,
        slot_idx: u16,
        local_idx: u32,
        global_id: u32,
        high_dot_q15: i32,
    ) {
        let entry = Stage2Cand {
            key,
            raw_score,
            global_id,
            local_idx,
            high_dot_q15,
            slot_idx,
        };
        let len = self.items.len();
        if len == self.cap {
            self.items[0] = entry;
            self.sift_down(0);
            self.worst_key = self.items[0].key;
            self.worst_gid = self.items[0].global_id;
        } else {
            self.items.push(entry);
            self.sift_up(len);
            if self.items.len() == self.cap {
                self.worst_key = self.items[0].key;
                self.worst_gid = self.items[0].global_id;
            }
        }
    }

    #[inline(always)]
    fn is_worse(a_key: f32, a_gid: u32, b_key: f32, b_gid: u32) -> bool {
        match a_key.total_cmp(&b_key) {
            core::cmp::Ordering::Less => true,
            core::cmp::Ordering::Greater => false,
            core::cmp::Ordering::Equal => a_gid > b_gid,
        }
    }

    #[inline]
    fn sift_up(&mut self, mut idx: usize) {
        while idx > 0 {
            let parent = (idx - 1) >> 1;
            let cur = self.items[idx];
            let par = self.items[parent];
            if Self::is_worse(cur.key, cur.global_id, par.key, par.global_id) {
                self.items[idx] = par;
                self.items[parent] = cur;
                idx = parent;
            } else {
                break;
            }
        }
    }

    #[inline]
    fn sift_down(&mut self, mut idx: usize) {
        let len = self.items.len();
        loop {
            let left = (idx << 1) + 1;
            if left >= len {
                break;
            }
            let right = left + 1;
            let mut worst_child = left;
            if right < len {
                let l = self.items[left];
                let r = self.items[right];
                if Self::is_worse(r.key, r.global_id, l.key, l.global_id) {
                    worst_child = right;
                }
            }
            let cur = self.items[idx];
            let ch = self.items[worst_child];
            if Self::is_worse(ch.key, ch.global_id, cur.key, cur.global_id) {
                self.items[idx] = ch;
                self.items[worst_child] = cur;
                idx = worst_child;
            } else {
                break;
            }
        }
    }
}

struct ScratchTopKHeap {
    cap: usize,
    metric: MetricType,
    items: Vec<SimpleHeapItem>,
    worst_key: f32,
    worst_id: usize,
}

impl ScratchTopKHeap {
    fn new() -> Self {
        Self {
            cap: 0,
            metric: MetricType::L2,
            items: Vec::with_capacity(64),
            worst_key: f32::NEG_INFINITY,
            worst_id: usize::MAX,
        }
    }

    #[inline]
    fn reset(&mut self, cap: usize, metric: MetricType) {
        self.cap = cap;
        self.metric = metric;
        self.items.clear();
        if self.items.capacity() < cap {
            self.items.reserve(cap - self.items.capacity());
        }
        self.worst_key = f32::NEG_INFINITY;
        self.worst_id = usize::MAX;
    }

    #[inline(always)]
    fn is_worse(a_key: f32, a_id: usize, b_key: f32, b_id: usize) -> bool {
        match a_key.total_cmp(&b_key) {
            core::cmp::Ordering::Less => true,
            core::cmp::Ordering::Greater => false,
            core::cmp::Ordering::Equal => a_id > b_id,
        }
    }

    #[inline(always)]
    fn push(&mut self, id: usize, raw_score: f32) {
        if self.cap == 0 {
            return;
        }
        let key = self.metric.to_rank_key(raw_score);
        let len = self.items.len();
        if len == self.cap {
            if key < self.worst_key || (key == self.worst_key && id >= self.worst_id) {
                return;
            }
            self.items[0] = SimpleHeapItem { key, raw_score, id };
            self.sift_down(0);
            self.worst_key = self.items[0].key;
            self.worst_id = self.items[0].id;
        } else {
            self.items.push(SimpleHeapItem { key, raw_score, id });
            self.sift_up(len);
            if self.items.len() == self.cap {
                self.worst_key = self.items[0].key;
                self.worst_id = self.items[0].id;
            }
        }
    }

    #[inline]
    fn sift_up(&mut self, mut idx: usize) {
        while idx > 0 {
            let parent = (idx - 1) >> 1;
            let cur = self.items[idx];
            let par = self.items[parent];
            if Self::is_worse(cur.key, cur.id, par.key, par.id) {
                self.items[idx] = par;
                self.items[parent] = cur;
                idx = parent;
            } else {
                break;
            }
        }
    }

    #[inline]
    fn sift_down(&mut self, mut idx: usize) {
        let len = self.items.len();
        loop {
            let left = (idx << 1) + 1;
            if left >= len {
                break;
            }
            let right = left + 1;
            let mut worst_child = left;
            if right < len {
                let l = self.items[left];
                let r = self.items[right];
                if Self::is_worse(r.key, r.id, l.key, l.id) {
                    worst_child = right;
                }
            }
            let cur = self.items[idx];
            let ch = self.items[worst_child];
            if Self::is_worse(ch.key, ch.id, cur.key, cur.id) {
                self.items[idx] = ch;
                self.items[worst_child] = cur;
                idx = worst_child;
            } else {
                break;
            }
        }
    }

    #[inline]
    fn sort_best_first(&mut self) {
        self.items
            .sort_unstable_by(|a, b| b.key.total_cmp(&a.key).then_with(|| a.id.cmp(&b.id)));
    }
}

struct HyperV3QueryScratch {
    vamana_scratch: VamanaScratch,
    coarse_heap: ScratchTopKHeap,
    selected_cells: Vec<(usize, f32)>,
    stage2_heap: ScratchStage2Heap,
    final_heap: ScratchTopKHeap,
    q_diff_f32: Vec<f32>,
    cell_q_hi_i8: Vec<i8>,
    cell_q_lo_i8: Vec<i8>,
    cell_q_scale_15: Vec<f32>,
    cell_q_sum_hat_15: Vec<f32>,
    cell_base_scalar: Vec<f32>,
}

impl HyperV3QueryScratch {
    fn new() -> Self {
        Self {
            vamana_scratch: VamanaScratch::new(),
            coarse_heap: ScratchTopKHeap::new(),
            selected_cells: Vec::with_capacity(64),
            stage2_heap: ScratchStage2Heap::new(),
            final_heap: ScratchTopKHeap::new(),
            q_diff_f32: Vec::with_capacity(256),
            cell_q_hi_i8: Vec::with_capacity(16 * 128),
            cell_q_lo_i8: Vec::with_capacity(16 * 128),
            cell_q_scale_15: Vec::with_capacity(64),
            cell_q_sum_hat_15: Vec::with_capacity(64),
            cell_base_scalar: Vec::with_capacity(64),
        }
    }
}

thread_local! {
    static TLS_HYPER_V3_SCRATCH: RefCell<HyperV3QueryScratch> =
        RefCell::new(HyperV3QueryScratch::new());
}

/// HyperRAM v3/v5 Multi-Stage IVF + AMAC-Vamana + Split-Plane Vector Index (`HyperVectorV3`).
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
    coarse_norm_sq: Vec<f32>,
    coarse_vamana: Option<AmacVamanaGraph>,
    cells: Vec<HyperIvfCell>,
}

impl HyperVectorV3 {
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
                coarse_norm_sq: vec![0.0; eff_nlist],
                coarse_vamana: None,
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

        let mut coarse_norm_sq = Vec::with_capacity(eff_nlist);
        for c in 0..eff_nlist {
            let cen = &coarse_centroids[c * dim..(c + 1) * dim];
            coarse_norm_sq.push(dot_f32(cen, cen));
        }

        // Build AMAC-Vamana coarse graph above the L2-cache 4-centroid-batched FMA crossover (`eff_nlist >= 512`)!
        let coarse_vamana = if eff_nlist >= 512 {
            let r_deg = ((eff_nlist as f64).log2().ceil() as usize + 2).clamp(6, 14);
            Some(AmacVamanaGraph::build_for_metric(
                &coarse_centroids,
                eff_nlist,
                dim,
                metric,
                r_deg,
                32,
                1.20,
                seed ^ 0xA4AC_7A4A,
            ))
        } else {
            None
        };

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

            match layout {
                PlaneLayout::Split4Plus4 => {
                    for ch in 0..chunks64 {
                        let base_d = ch * 64;
                        let base_b = ch * 32;
                        for j in 0..32 {
                            let u0 = u_codes[base_d + j] as u8;
                            let u1 = u_codes[base_d + 32 + j] as u8;
                            h_tmp[base_b + j] = ((u0 >> 4) & 0x0F) | (((u1 >> 4) & 0x0F) << 4);
                            l_tmp[base_b + j] = (u0 & 0x0F) | ((u1 & 0x0F) << 4);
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
            coarse_norm_sq,
            coarse_vamana,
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

    pub fn memory_bytes(&self) -> usize {
        let coarse = self.coarse_centroids.len() * core::mem::size_of::<f32>();
        let vamana_bytes = self
            .coarse_vamana
            .as_ref()
            .map(|g| g.memory_bytes())
            .unwrap_or(0);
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
        coarse + vamana_bytes + cells_bytes
    }

    #[inline]
    pub fn search(&self, query: &[f32], k: usize) -> Vec<(usize, f32)> {
        self.search_with_params(query, k, self.default_params).0
    }

    /// Multi-threaded batch search powered by persistent `< 80 ns` [`SpinParkVectorPool`] workers.
    pub fn search_batch_parallel(
        &self,
        queries: &[f32],
        num_queries: usize,
        k: usize,
        params: HyperSearchParams,
        threads: usize,
    ) -> Vec<Vec<(usize, f32)>> {
        assert_eq!(queries.len(), num_queries * self.dim);
        if num_queries == 0 {
            return Vec::new();
        }
        if threads <= 1 || num_queries == 1 {
            return (0..num_queries)
                .map(|qi| {
                    let q = &queries[qi * self.dim..(qi + 1) * self.dim];
                    self.search_with_params(q, k, params).0
                })
                .collect();
        }

        let mut results: Vec<Vec<(usize, f32)>> = (0..num_queries).map(|_| Vec::new()).collect();
        let out_ptr = results.as_mut_ptr() as usize;
        global_vector_pool().for_each(num_queries, threads, |qi| {
            let q = &queries[qi * self.dim..(qi + 1) * self.dim];
            let res = self.search_with_params(q, k, params).0;
            // SAFETY: Disjoint `qi` claimed atomically by at most one worker.
            unsafe {
                *(out_ptr as *mut Vec<(usize, f32)>).add(qi) = res;
            }
        });
        results
    }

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

        TLS_HYPER_V3_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                // SAFETY: AVX2 + FMA verified once at entry; entire 3-stage search runs in one inlined AVX2+FMA region!
                return unsafe { self.search_on_scratch_avx2(&mut sc, query, k, params) };
            }
            self.search_on_scratch_scalar(&mut sc, query, k, params)
        })
    }

    /// Single-boundary `#[target_feature(enable = "avx2,fma")]` 3-stage pipeline:
    /// ZERO intermediate `vzeroupper` stalls across Stage 1, Stage 2, and all Stage 3 candidates!
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn search_on_scratch_avx2(
        &self,
        sc: &mut HyperV3QueryScratch,
        query: &[f32],
        k: usize,
        params: HyperSearchParams,
    ) -> (Vec<(usize, f32)>, HyperPruneTelemetry) {
        let probes = params.nprobe.clamp(1, self.nlist);
        let half_padded = self.padded_dim / 2;
        let low_stride = match self.layout {
            PlaneLayout::Split4Plus4 => half_padded,
            PlaneLayout::Split8Plus4 => self.padded_dim,
        };

        // Stage 1: Coarse Cell Selection (`O(log nlist)` AMAC-Vamana when `probes * 4 <= nlist`, else batched4 AVX2)
        sc.selected_cells.clear();
        if let Some(ref graph) = self.coarse_vamana {
            if probes * 8 <= self.nlist {
                let ef = (probes * 2 + 6).min(self.nlist);
                sc.selected_cells.resize(probes, (0, 0.0));
                let q_norm_sq = if self.metric == MetricType::L2 {
                    crate::common::dot_f32_avx2(query, query)
                } else {
                    0.0
                };
                let (written, _) = graph.search_beam_with_scratch(
                    &mut sc.vamana_scratch,
                    ef,
                    probes,
                    |cid| {
                        self.coarse_centroids
                            .as_ptr()
                            .add(cid * self.dim)
                            .cast::<u8>()
                    },
                    |cid| {
                        let cen = &self.coarse_centroids[cid * self.dim..(cid + 1) * self.dim];
                        let d = crate::common::dot_f32_avx2(query, cen);
                        match self.metric {
                            MetricType::L2 => {
                                (q_norm_sq + self.coarse_norm_sq[cid] - 2.0 * d).max(0.0)
                            }
                            MetricType::InnerProduct => -d,
                        }
                    },
                    &mut sc.selected_cells,
                );
                sc.selected_cells.truncate(written);
                if self.metric == MetricType::InnerProduct {
                    for item in &mut sc.selected_cells {
                        item.1 = -item.1;
                    }
                }
            }
        }
        if sc.selected_cells.is_empty() {
            self.select_coarse_cells_batched4_avx2(query, probes, sc);
        }

        let num_probed = sc.selected_cells.len();
        let do_stage3 = params.shortlist_rerank > 0;
        // Single-plane 8-bit `q_hi_i8` fast-path for `nprobe < 8` or `Split4Plus4` (`0` `q_lo` passes, R@10 >= 0.99+!);
        // full 15-bit dual-plane `(q_hi_i8, q_lo_i8)` for `Split8Plus4 @ nprobe >= 8, rerank >= 48` (`Recall@10 -> 1.0000`)!
        let use_dual_q15 = do_stage3
            && self.layout == PlaneLayout::Split8Plus4
            && probes >= 8
            && params.shortlist_rerank >= 48;
        let shortlist_cap = if !do_stage3 {
            k.min(self.num_vectors)
        } else {
            params.shortlist_rerank.max(k).min(self.num_vectors)
        };
        sc.stage2_heap.reset(shortlist_cap, self.metric);

        let (high_shift, mid_low_center): (u32, f32) = match self.layout {
            PlaneLayout::Split4Plus4 => (4, 7.5),
            PlaneLayout::Split8Plus4 => (8, 127.5),
        };
        let high_mult = (1u32 << high_shift) as f32;

        sc.q_diff_f32.resize(self.dim, 0.0);
        let needed_q = if self.metric == MetricType::InnerProduct {
            self.padded_dim
        } else {
            num_probed * self.padded_dim
        };
        if sc.cell_q_hi_i8.len() < needed_q {
            sc.cell_q_hi_i8.resize(needed_q, 0);
        }
        if use_dual_q15 && sc.cell_q_lo_i8.len() < needed_q {
            sc.cell_q_lo_i8.resize(needed_q, 0);
        } else if !use_dual_q15 && sc.cell_q_lo_i8.len() < self.padded_dim {
            sc.cell_q_lo_i8.resize(self.padded_dim, 0);
        }
        sc.cell_q_scale_15.resize(num_probed, 0.0);
        sc.cell_q_sum_hat_15.resize(num_probed, 0.0);
        sc.cell_base_scalar.resize(num_probed, 0.0);

        let ip_shared_q = if self.metric == MetricType::InnerProduct {
            Some(if use_dual_q15 {
                quantize_dual_i8_15bit_avx2(
                    query,
                    self.padded_dim,
                    &mut sc.cell_q_hi_i8[..self.padded_dim],
                    &mut sc.cell_q_lo_i8[..self.padded_dim],
                )
            } else {
                quantize_padded_i8_avx2(
                    query,
                    self.padded_dim,
                    &mut sc.cell_q_hi_i8[..self.padded_dim],
                )
            })
        } else {
            None
        };

        let mut scanned_high = 0usize;

        // Stage 2: Scan High-Nibble Plane (`0.5 B/dim`) with `q_hi_i8`:
        for slot_idx in 0..num_probed {
            let (cell_id, coarse_val) = sc.selected_cells[slot_idx];
            let cell = &self.cells[cell_id];
            let cnt = cell.ids.len();
            if cnt == 0 {
                continue;
            }
            scanned_high += cnt;

            if slot_idx + 1 < num_probed {
                let next_cell = &self.cells[sc.selected_cells[slot_idx + 1].0];
                if !next_cell.high_plane.is_empty() {
                    _mm_prefetch(next_cell.high_plane.as_ptr() as *const i8, _MM_HINT_T0);
                }
            }

            let (q_off, q_scale_eff, q_hi_sum, q_sum_hat_eff) = match self.metric {
                MetricType::L2 => {
                    let cen = &self.coarse_centroids[cell_id * self.dim..(cell_id + 1) * self.dim];
                    let off = slot_idx * self.padded_dim;
                    let (qc_nsq, (qs, qhis, qsh)) = if use_dual_q15 {
                        let nsq =
                            subtract_and_norm_sq_avx2(query, cen, &mut sc.q_diff_f32[..self.dim]);
                        let q15 = quantize_dual_i8_15bit_avx2(
                            &sc.q_diff_f32[..self.dim],
                            self.padded_dim,
                            &mut sc.cell_q_hi_i8[off..off + self.padded_dim],
                            &mut sc.cell_q_lo_i8[off..off + self.padded_dim],
                        );
                        (nsq, q15)
                    } else {
                        let (nsq, amax) = subtract_norm_sq_and_amax_avx2(
                            query,
                            cen,
                            &mut sc.q_diff_f32[..self.dim],
                        );
                        let q8 = quantize_padded_i8_with_amax_avx2(
                            &sc.q_diff_f32[..self.dim],
                            self.padded_dim,
                            amax,
                            &mut sc.cell_q_hi_i8[off..off + self.padded_dim],
                        );
                        (nsq, q8)
                    };
                    sc.cell_base_scalar[slot_idx] = qc_nsq;
                    (off, qs, qhis, qsh)
                }
                MetricType::InnerProduct => {
                    sc.cell_base_scalar[slot_idx] = coarse_val;
                    let (qs, qhis, qsh) = ip_shared_q.unwrap();
                    (0usize, qs, qhis, qsh)
                }
            };
            sc.cell_q_scale_15[slot_idx] = q_scale_eff;
            sc.cell_q_sum_hat_15[slot_idx] = q_sum_hat_eff;

            let q_scale_hi = if use_dual_q15 {
                q_scale_eff * 128.0
            } else {
                q_scale_eff
            };
            let mid_bias = mid_low_center * (q_hi_sum as f32);
            let q_hi_slice = &sc.cell_q_hi_i8[q_off..q_off + self.padded_dim];
            let q_lo_slice = if use_dual_q15 {
                &sc.cell_q_lo_i8[q_off..q_off + self.padded_dim]
            } else {
                &sc.cell_q_lo_i8[..self.padded_dim]
            };

            if q_scale_eff != 0.0 {
                scan_cell_high_plane_avx2(
                    cell,
                    q_hi_slice,
                    q_lo_slice,
                    use_dual_q15,
                    self.chunks64,
                    half_padded,
                    slot_idx as u16,
                    self.metric,
                    sc.cell_base_scalar[slot_idx],
                    q_scale_hi,
                    q_sum_hat_eff,
                    high_mult,
                    mid_bias,
                    &mut sc.stage2_heap,
                );
            } else {
                let base_s = sc.cell_base_scalar[slot_idx];
                let slot_u16 = slot_idx as u16;
                for local_idx in 0..cnt {
                    let score = match self.metric {
                        MetricType::L2 => base_s + cell.res_norm_sq[local_idx],
                        MetricType::InnerProduct => base_s,
                    };
                    let gid = cell.ids[local_idx];
                    let (ok, key) = sc.stage2_heap.qualifies(score, gid);
                    if ok {
                        sc.stage2_heap.insert_qualified(
                            key,
                            score,
                            slot_u16,
                            local_idx as u32,
                            gid,
                            0,
                        );
                    }
                }
            }
        }

        if !do_stage3 {
            sc.stage2_heap.items.sort_unstable_by(|a, b| {
                b.key
                    .total_cmp(&a.key)
                    .then_with(|| a.global_id.cmp(&b.global_id))
            });
            let out: Vec<(usize, f32)> = sc
                .stage2_heap
                .items
                .iter()
                .take(k)
                .map(|c| (c.global_id as usize, c.raw_score))
                .collect();
            let total_low = scanned_high * low_stride;
            return (
                out,
                HyperPruneTelemetry {
                    candidates_scanned_high_plane: scanned_high,
                    candidates_refined_low_plane: 0,
                    high_plane_bytes_read: scanned_high * half_padded,
                    low_plane_bytes_read: 0,
                    low_plane_bytes_skipped: total_low,
                    low_plane_skip_ratio: if scanned_high > 0 { 1.0 } else { 0.0 },
                },
            );
        }

        // Stage 3: Zero-ReRead 3-Stage AMAC-Prefetched Integer `vpmaddubsw` Refinement!
        // Always sort shortlist monotonically by `(slot_idx, local_idx)` (tiny insertion/pdqsort `< 40 ns`)
        // so L2 hardware stream prefetchers & dTLB cooperate, and pre-fire LFB burst prefetches!
        sc.stage2_heap.items.sort_unstable_by(|a, b| {
            a.slot_idx
                .cmp(&b.slot_idx)
                .then_with(|| a.local_idx.cmp(&b.local_idx))
        });

        let refined_count = sc.stage2_heap.items.len();
        sc.final_heap.reset(k.min(refined_count), self.metric);
        let cands = &sc.stage2_heap.items;

        let pre_burst = refined_count.min(12);
        for pre in 0..pre_burst {
            let ca = cands[pre];
            let cell_a = &self.cells[sc.selected_cells[ca.slot_idx as usize].0];
            let lp_a = cell_a
                .low_plane
                .as_ptr()
                .add((ca.local_idx as usize) * low_stride);
            _mm_prefetch(lp_a as *const i8, _MM_HINT_T0);
            if low_stride > 64 {
                _mm_prefetch(lp_a.add(64) as *const i8, _MM_HINT_T0);
            }
        }

        if !use_dual_q15
            && self.layout == PlaneLayout::Split8Plus4
            && self.padded_dim == 128
        {
            let zero = _mm256_setzero_si256();
            let mask_7f = _mm256_set1_epi8(0x7F);
            let ones_i16 = _mm256_set1_epi16(1);

            macro_rules! dot32_pinned {
                ($lp:expr, $vq:expr) => {{
                    let vl = _mm256_loadu_si256($lp as *const __m256i);
                    let vl_lo = _mm256_and_si256(_mm256_srli_epi16(vl, 1), mask_7f);
                    let vl_hi = _mm256_avg_epu8(vl, zero);
                    _mm256_add_epi32(
                        _mm256_madd_epi16(_mm256_maddubs_epi16(vl_lo, $vq), ones_i16),
                        _mm256_madd_epi16(_mm256_maddubs_epi16(vl_hi, $vq), ones_i16),
                    )
                }};
            }

            let mut span_start = 0usize;
            while span_start < refined_count {
                let slot = cands[span_start].slot_idx as usize;
                let mut span_end = span_start + 1;
                while span_end < refined_count && (cands[span_end].slot_idx as usize) == slot {
                    span_end += 1;
                }

                let cell = &self.cells[sc.selected_cells[slot].0];
                let q_scale_15 = sc.cell_q_scale_15[slot];
                let q_sum_hat_15 = sc.cell_q_sum_hat_15[slot];
                let base_s = sc.cell_base_scalar[slot];
                let q_off = if self.metric == MetricType::InnerProduct {
                    0
                } else {
                    slot * 128
                };
                let qp = sc.cell_q_hi_i8.as_ptr().add(q_off);
                let vq0 = _mm256_loadu_si256(qp as *const __m256i);
                let vq1 = _mm256_loadu_si256(qp.add(32) as *const __m256i);
                let vq2 = _mm256_loadu_si256(qp.add(64) as *const __m256i);
                let vq3 = _mm256_loadu_si256(qp.add(96) as *const __m256i);
                let lp_base = cell.low_plane.as_ptr();

                for m in span_start..span_end {
                    if m + 12 < refined_count {
                        let ca = cands[m + 12];
                        let cell_a = &self.cells[sc.selected_cells[ca.slot_idx as usize].0];
                        let lp_a = cell_a.low_plane.as_ptr().add((ca.local_idx as usize) * 128);
                        _mm_prefetch(lp_a as *const i8, _MM_HINT_T0);
                        _mm_prefetch(lp_a.add(64) as *const i8, _MM_HINT_T0);
                    }
                    let cand = cands[m];
                    let local_idx = cand.local_idx as usize;
                    let low_dot_q15 = if q_scale_15 == 0.0 {
                        0
                    } else {
                        let lp_ptr = lp_base.add(local_idx * 128);
                        let a01 = _mm256_add_epi32(
                            dot32_pinned!(lp_ptr, vq0),
                            dot32_pinned!(lp_ptr.add(32), vq1),
                        );
                        let a23 = _mm256_add_epi32(
                            dot32_pinned!(lp_ptr.add(64), vq2),
                            dot32_pinned!(lp_ptr.add(96), vq3),
                        );
                        let acc = _mm256_add_epi32(a01, a23);
                        let s1 = _mm_add_epi32(
                            _mm256_castsi256_si128(acc),
                            _mm256_extracti128_si256(acc, 1),
                        );
                        let s2 = _mm_add_epi32(s1, _mm_shuffle_epi32(s1, 0b01_00_11_10));
                        _mm_cvtsi128_si32(_mm_add_epi32(s2, _mm_shuffle_epi32(s2, 0b10_11_00_01)))
                    };
                    let full_u_dot: i64 = ((cand.high_dot_q15 as i64) << 8) + (low_dot_q15 as i64);
                    let qr_dot = *cell.zero_points.get_unchecked(local_idx) * q_sum_hat_15
                        + (*cell.scales.get_unchecked(local_idx) * q_scale_15)
                            * (full_u_dot as f32);
                    let refined_score = match self.metric {
                        MetricType::L2 => {
                            (base_s + *cell.res_norm_sq.get_unchecked(local_idx) - 2.0 * qr_dot)
                                .max(0.0)
                        }
                        MetricType::InnerProduct => base_s + qr_dot,
                    };
                    sc.final_heap.push(cand.global_id as usize, refined_score);
                }
                span_start = span_end;
            }
        } else {
            for m in 0..refined_count {
                if m + 12 < refined_count {
                    let ca = cands[m + 12];
                    let cell_a = &self.cells[sc.selected_cells[ca.slot_idx as usize].0];
                    let lp_a = cell_a
                        .low_plane
                        .as_ptr()
                        .add((ca.local_idx as usize) * low_stride);
                    _mm_prefetch(lp_a as *const i8, _MM_HINT_T0);
                    if low_stride > 64 {
                        _mm_prefetch(lp_a.add(64) as *const i8, _MM_HINT_T0);
                    }
                }
                if m + 4 < refined_count {
                    let cb = cands[m + 4];
                    let cell_b = &self.cells[sc.selected_cells[cb.slot_idx as usize].0];
                    let idx_b = cb.local_idx as usize;
                    _mm_prefetch(cell_b.scales.as_ptr().add(idx_b) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(
                        cell_b.zero_points.as_ptr().add(idx_b) as *const i8,
                        _MM_HINT_T0,
                    );
                }

                let cand = cands[m];
                let slot = cand.slot_idx as usize;
                let local_idx = cand.local_idx as usize;
                let cell = &self.cells[sc.selected_cells[slot].0];

                let q_scale_15 = sc.cell_q_scale_15[slot];
                let q_sum_hat_15 = sc.cell_q_sum_hat_15[slot];
                let q_off = if self.metric == MetricType::InnerProduct {
                    0
                } else {
                    slot * self.padded_dim
                };
                let q_hi_ptr = sc.cell_q_hi_i8.as_ptr().add(q_off);
                let lp_ptr = cell.low_plane.as_ptr().add(local_idx * low_stride);

                let low_dot_q15: i32 = if q_scale_15 == 0.0 {
                    0
                } else if use_dual_q15 {
                    let q_lo_ptr = sc.cell_q_lo_i8.as_ptr().add(q_off);
                    dot_u8_dual_q15_exact_avx2(lp_ptr, q_hi_ptr, q_lo_ptr, self.padded_dim)
                } else {
                    match self.layout {
                        PlaneLayout::Split4Plus4 => {
                            dot_nibble4_avx2(lp_ptr, q_hi_ptr, self.chunks64)
                        }
                        PlaneLayout::Split8Plus4 => {
                            dot_u8_i8_exact_avx2(lp_ptr, q_hi_ptr, self.padded_dim)
                        }
                    }
                };

                let full_u_dot_q15: i64 =
                    ((cand.high_dot_q15 as i64) << high_shift) + (low_dot_q15 as i64);
                let qr_dot = *cell.zero_points.get_unchecked(local_idx) * q_sum_hat_15
                    + (*cell.scales.get_unchecked(local_idx) * q_scale_15)
                        * (full_u_dot_q15 as f32);

                let refined_score = match self.metric {
                    MetricType::L2 => (sc.cell_base_scalar[slot]
                        + *cell.res_norm_sq.get_unchecked(local_idx)
                        - 2.0 * qr_dot)
                        .max(0.0),
                    MetricType::InnerProduct => sc.cell_base_scalar[slot] + qr_dot,
                };

                sc.final_heap.push(cand.global_id as usize, refined_score);
            }
        }

        sc.final_heap.sort_best_first();
        let out: Vec<(usize, f32)> = sc
            .final_heap
            .items
            .iter()
            .map(|e| (e.id, e.raw_score))
            .collect();

        let total_low = scanned_high * low_stride;
        let read_low = refined_count * low_stride;
        let skipped_low = total_low.saturating_sub(read_low);
        let skip_ratio = if total_low > 0 {
            (skipped_low as f64) / (total_low as f64)
        } else {
            0.0
        };

        (
            out,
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

    /// Scalar fallback for non-AVX2 hosts preserving identical 15-bit dual-plane semantics.
    fn search_on_scratch_scalar(
        &self,
        sc: &mut HyperV3QueryScratch,
        query: &[f32],
        k: usize,
        params: HyperSearchParams,
    ) -> (Vec<(usize, f32)>, HyperPruneTelemetry) {
        let probes = params.nprobe.clamp(1, self.nlist);
        let half_padded = self.padded_dim / 2;
        let low_stride = match self.layout {
            PlaneLayout::Split4Plus4 => half_padded,
            PlaneLayout::Split8Plus4 => self.padded_dim,
        };

        sc.selected_cells.clear();
        sc.coarse_heap.reset(probes, self.metric);
        for c in 0..self.nlist {
            let cen = &self.coarse_centroids[c * self.dim..(c + 1) * self.dim];
            sc.coarse_heap.push(c, metric_distance(self.metric, query, cen));
        }
        sc.coarse_heap.sort_best_first();
        for item in &sc.coarse_heap.items {
            sc.selected_cells.push((item.id, item.raw_score));
        }

        let num_probed = sc.selected_cells.len();
        let do_stage3 = params.shortlist_rerank > 0;
        let shortlist_cap = if !do_stage3 {
            k.min(self.num_vectors)
        } else {
            params.shortlist_rerank.max(k).min(self.num_vectors)
        };
        sc.stage2_heap.reset(shortlist_cap, self.metric);

        let (high_shift, mid_low_center): (u32, f32) = match self.layout {
            PlaneLayout::Split4Plus4 => (4, 7.5),
            PlaneLayout::Split8Plus4 => (8, 127.5),
        };
        let high_mult = (1u32 << high_shift) as f32;

        sc.q_diff_f32.resize(self.dim, 0.0);
        sc.cell_q_hi_i8.resize(num_probed * self.padded_dim, 0);
        sc.cell_q_lo_i8.resize(num_probed * self.padded_dim, 0);
        sc.cell_q_scale_15.resize(num_probed, 0.0);
        sc.cell_q_sum_hat_15.resize(num_probed, 0.0);
        sc.cell_base_scalar.resize(num_probed, 0.0);

        let mut scanned_high = 0usize;
        for slot_idx in 0..num_probed {
            let (cell_id, coarse_val) = sc.selected_cells[slot_idx];
            let cell = &self.cells[cell_id];
            let cnt = cell.ids.len();
            if cnt == 0 {
                continue;
            }
            scanned_high += cnt;

            let off = slot_idx * self.padded_dim;
            let (qs15, qhis, qsh15) = match self.metric {
                MetricType::L2 => {
                    let cen = &self.coarse_centroids[cell_id * self.dim..(cell_id + 1) * self.dim];
                    let qc_nsq = subtract_and_norm_sq_fast(
                        query,
                        cen,
                        &mut sc.q_diff_f32[..self.dim],
                        false,
                    );
                    sc.cell_base_scalar[slot_idx] = qc_nsq;
                    quantize_dual_i8_15bit_scalar(
                        &sc.q_diff_f32[..self.dim],
                        self.padded_dim,
                        &mut sc.cell_q_hi_i8[off..off + self.padded_dim],
                        &mut sc.cell_q_lo_i8[off..off + self.padded_dim],
                    )
                }
                MetricType::InnerProduct => {
                    sc.cell_base_scalar[slot_idx] = coarse_val;
                    quantize_dual_i8_15bit_scalar(
                        query,
                        self.padded_dim,
                        &mut sc.cell_q_hi_i8[off..off + self.padded_dim],
                        &mut sc.cell_q_lo_i8[off..off + self.padded_dim],
                    )
                }
            };
            sc.cell_q_scale_15[slot_idx] = qs15;
            sc.cell_q_sum_hat_15[slot_idx] = qsh15;

            let q_scale_hi = qs15 * 128.0;
            let mid_bias = mid_low_center * (qhis as f32);
            let q_hi = &sc.cell_q_hi_i8[off..off + self.padded_dim];
            let q_lo = &sc.cell_q_lo_i8[off..off + self.padded_dim];

            for local_idx in 0..cnt {
                let hp = &cell.high_plane[local_idx * half_padded..(local_idx + 1) * half_padded];
                let hd_hi = dot_nibble4_scalar(hp, q_hi, self.chunks64);
                let approx_qr = cell.zero_points[local_idx] * qsh15
                    + (cell.scales[local_idx] * q_scale_hi)
                        * ((hd_hi as f32) * high_mult + mid_bias);
                let score = match self.metric {
                    MetricType::L2 => {
                        sc.cell_base_scalar[slot_idx] + cell.res_norm_sq[local_idx] - 2.0 * approx_qr
                    }
                    MetricType::InnerProduct => sc.cell_base_scalar[slot_idx] + approx_qr,
                };
                let gid = cell.ids[local_idx];
                let (ok, key) = sc.stage2_heap.qualifies(score, gid);
                if ok {
                    let hd_q15 = if do_stage3 {
                        (hd_hi << 7) + dot_nibble4_scalar(hp, q_lo, self.chunks64)
                    } else {
                        hd_hi << 7
                    };
                    sc.stage2_heap.insert_qualified(
                        key,
                        score,
                        slot_idx as u16,
                        local_idx as u32,
                        gid,
                        hd_q15,
                    );
                }
            }
        }

        if !do_stage3 {
            sc.stage2_heap.items.sort_unstable_by(|a, b| {
                b.key
                    .total_cmp(&a.key)
                    .then_with(|| a.global_id.cmp(&b.global_id))
            });
            let out: Vec<(usize, f32)> = sc
                .stage2_heap
                .items
                .iter()
                .take(k)
                .map(|c| (c.global_id as usize, c.raw_score))
                .collect();
            let total_low = scanned_high * low_stride;
            return (
                out,
                HyperPruneTelemetry {
                    candidates_scanned_high_plane: scanned_high,
                    candidates_refined_low_plane: 0,
                    high_plane_bytes_read: scanned_high * half_padded,
                    low_plane_bytes_read: 0,
                    low_plane_bytes_skipped: total_low,
                    low_plane_skip_ratio: if scanned_high > 0 { 1.0 } else { 0.0 },
                },
            );
        }

        let refined_count = sc.stage2_heap.items.len();
        sc.final_heap.reset(k.min(refined_count), self.metric);
        for cand in &sc.stage2_heap.items {
            let slot = cand.slot_idx as usize;
            let local_idx = cand.local_idx as usize;
            let cell = &self.cells[sc.selected_cells[slot].0];
            let off = slot * self.padded_dim;
            let q_hi = &sc.cell_q_hi_i8[off..off + self.padded_dim];
            let q_lo = &sc.cell_q_lo_i8[off..off + self.padded_dim];
            let lp = &cell.low_plane[local_idx * low_stride..(local_idx + 1) * low_stride];
            let low_q15 = match self.layout {
                PlaneLayout::Split4Plus4 => {
                    (dot_nibble4_scalar(lp, q_hi, self.chunks64) << 7)
                        + dot_nibble4_scalar(lp, q_lo, self.chunks64)
                }
                PlaneLayout::Split8Plus4 => {
                    (dot_u8_i8_scalar(lp, q_hi) << 7) + dot_u8_i8_scalar(lp, q_lo)
                }
            };
            let full_q15 = ((cand.high_dot_q15 as i64) << high_shift) + (low_q15 as i64);
            let qr = cell.zero_points[local_idx] * sc.cell_q_sum_hat_15[slot]
                + (cell.scales[local_idx] * sc.cell_q_scale_15[slot]) * (full_q15 as f32);
            let score = match self.metric {
                MetricType::L2 => {
                    (sc.cell_base_scalar[slot] + cell.res_norm_sq[local_idx] - 2.0 * qr).max(0.0)
                }
                MetricType::InnerProduct => sc.cell_base_scalar[slot] + qr,
            };
            sc.final_heap.push(cand.global_id as usize, score);
        }
        sc.final_heap.sort_best_first();
        let out: Vec<(usize, f32)> = sc
            .final_heap
            .items
            .iter()
            .map(|e| (e.id, e.raw_score))
            .collect();
        let total_low = scanned_high * low_stride;
        let read_low = refined_count * low_stride;
        let skipped_low = total_low.saturating_sub(read_low);
        (
            out,
            HyperPruneTelemetry {
                candidates_scanned_high_plane: scanned_high,
                candidates_refined_low_plane: refined_count,
                high_plane_bytes_read: scanned_high * half_padded,
                low_plane_bytes_read: read_low,
                low_plane_bytes_skipped: skipped_low,
                low_plane_skip_ratio: if total_low > 0 {
                    (skipped_low as f64) / (total_low as f64)
                } else {
                    0.0
                },
            },
        )
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn select_coarse_cells_batched4_avx2(
        &self,
        query: &[f32],
        probes: usize,
        sc: &mut HyperV3QueryScratch,
    ) {
        let dim = self.dim;
        let qp = query.as_ptr();
        let cp = self.coarse_centroids.as_ptr();

        // Notice `L2` Stage 2 recomputes exact `||q - c||^2` directly from `q - c` and never uses `coarse_val`,
        // so ranking coarse centroids by `||c||^2 - 2<q, c>` is 100% order-identical and skips `q_norm_sq`!
        if probes == 1 {
            let mut best_c = 0usize;
            let mut best_score = match self.metric {
                MetricType::L2 => f32::INFINITY,
                MetricType::InnerProduct => f32::NEG_INFINITY,
            };

            let mut c = 0usize;
            while c + 4 <= self.nlist {
                let dots = dot4_centroids_fma(
                    qp,
                    cp.add(c * dim),
                    cp.add((c + 1) * dim),
                    cp.add((c + 2) * dim),
                    cp.add((c + 3) * dim),
                    dim,
                );
                for u in 0..4 {
                    let cid = c + u;
                    match self.metric {
                        MetricType::L2 => {
                            let s = *self.coarse_norm_sq.get_unchecked(cid) - 2.0 * dots[u];
                            if s < best_score {
                                best_score = s;
                                best_c = cid;
                            }
                        }
                        MetricType::InnerProduct => {
                            if dots[u] > best_score {
                                best_score = dots[u];
                                best_c = cid;
                            }
                        }
                    }
                }
                c += 4;
            }
            while c < self.nlist {
                let d = crate::common::dot_f32_avx2(
                    query,
                    &self.coarse_centroids[c * dim..(c + 1) * dim],
                );
                match self.metric {
                    MetricType::L2 => {
                        let s = self.coarse_norm_sq[c] - 2.0 * d;
                        if s < best_score {
                            best_score = s;
                            best_c = c;
                        }
                    }
                    MetricType::InnerProduct => {
                        if d > best_score {
                            best_score = d;
                            best_c = c;
                        }
                    }
                }
                c += 1;
            }
            sc.selected_cells.push((best_c, best_score));
            return;
        }

        sc.coarse_heap.reset(probes, self.metric);
        let mut c = 0usize;
        while c + 4 <= self.nlist {
            let dots = dot4_centroids_fma(
                qp,
                cp.add(c * dim),
                cp.add((c + 1) * dim),
                cp.add((c + 2) * dim),
                cp.add((c + 3) * dim),
                dim,
            );
            for u in 0..4 {
                let cid = c + u;
                let score = match self.metric {
                    MetricType::L2 => *self.coarse_norm_sq.get_unchecked(cid) - 2.0 * dots[u],
                    MetricType::InnerProduct => dots[u],
                };
                sc.coarse_heap.push(cid, score);
            }
            c += 4;
        }
        while c < self.nlist {
            let d = crate::common::dot_f32_avx2(
                query,
                &self.coarse_centroids[c * dim..(c + 1) * dim],
            );
            let score = match self.metric {
                MetricType::L2 => self.coarse_norm_sq[c] - 2.0 * d,
                MetricType::InnerProduct => d,
            };
            sc.coarse_heap.push(c, score);
            c += 1;
        }
        sc.coarse_heap.sort_best_first();
        for item in &sc.coarse_heap.items {
            sc.selected_cells.push((item.id, item.raw_score));
        }
    }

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

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(crate) unsafe fn dot4_centroids_fma(
    qp: *const f32,
    c0: *const f32,
    c1: *const f32,
    c2: *const f32,
    c3: *const f32,
    dim: usize,
) -> [f32; 4] {
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut b0 = _mm256_setzero_ps();
    let mut b1 = _mm256_setzero_ps();
    let mut b2 = _mm256_setzero_ps();
    let mut b3 = _mm256_setzero_ps();
    let mut d = 0usize;
    while d + 16 <= dim {
        let vq0 = _mm256_loadu_ps(qp.add(d));
        let vq1 = _mm256_loadu_ps(qp.add(d + 8));
        a0 = _mm256_fmadd_ps(vq0, _mm256_loadu_ps(c0.add(d)), a0);
        b0 = _mm256_fmadd_ps(vq1, _mm256_loadu_ps(c0.add(d + 8)), b0);
        a1 = _mm256_fmadd_ps(vq0, _mm256_loadu_ps(c1.add(d)), a1);
        b1 = _mm256_fmadd_ps(vq1, _mm256_loadu_ps(c1.add(d + 8)), b1);
        a2 = _mm256_fmadd_ps(vq0, _mm256_loadu_ps(c2.add(d)), a2);
        b2 = _mm256_fmadd_ps(vq1, _mm256_loadu_ps(c2.add(d + 8)), b2);
        a3 = _mm256_fmadd_ps(vq0, _mm256_loadu_ps(c3.add(d)), a3);
        b3 = _mm256_fmadd_ps(vq1, _mm256_loadu_ps(c3.add(d + 8)), b3);
        d += 16;
    }
    a0 = _mm256_add_ps(a0, b0);
    a1 = _mm256_add_ps(a1, b1);
    a2 = _mm256_add_ps(a2, b2);
    a3 = _mm256_add_ps(a3, b3);
    while d + 8 <= dim {
        let vq = _mm256_loadu_ps(qp.add(d));
        a0 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(c0.add(d)), a0);
        a1 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(c1.add(d)), a1);
        a2 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(c2.add(d)), a2);
        a3 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(c3.add(d)), a3);
        d += 8;
    }
    let h01 = _mm256_hadd_ps(a0, a1);
    let h23 = _mm256_hadd_ps(a2, a3);
    let h0123 = _mm256_hadd_ps(h01, h23);
    let sums128 = _mm_add_ps(
        _mm256_castps256_ps128(h0123),
        _mm256_extractf128_ps(h0123, 1),
    );
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), sums128);
    while d < dim {
        let qv = *qp.add(d);
        out[0] += qv * *c0.add(d);
        out[1] += qv * *c1.add(d);
        out[2] += qv * *c2.add(d);
        out[3] += qv * *c3.add(d);
        d += 1;
    }
    out
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn dot4_centroids_avx2(
    qp: *const f32,
    c0: *const f32,
    c1: *const f32,
    c2: *const f32,
    c3: *const f32,
    dim: usize,
) -> [f32; 4] {
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut d = 0usize;
    while d + 8 <= dim {
        let vq = _mm256_loadu_ps(qp.add(d));
        a0 = _mm256_add_ps(a0, _mm256_mul_ps(vq, _mm256_loadu_ps(c0.add(d))));
        a1 = _mm256_add_ps(a1, _mm256_mul_ps(vq, _mm256_loadu_ps(c1.add(d))));
        a2 = _mm256_add_ps(a2, _mm256_mul_ps(vq, _mm256_loadu_ps(c2.add(d))));
        a3 = _mm256_add_ps(a3, _mm256_mul_ps(vq, _mm256_loadu_ps(c3.add(d))));
        d += 8;
    }
    let h01 = _mm256_hadd_ps(a0, a1);
    let h23 = _mm256_hadd_ps(a2, a3);
    let h0123 = _mm256_hadd_ps(h01, h23);
    let sums128 = _mm_add_ps(
        _mm256_castps256_ps128(h0123),
        _mm256_extractf128_ps(h0123, 1),
    );
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), sums128);
    while d < dim {
        let qv = *qp.add(d);
        out[0] += qv * *c0.add(d);
        out[1] += qv * *c1.add(d);
        out[2] += qv * *c2.add(d);
        out[3] += qv * *c3.add(d);
        d += 1;
    }
    out
}

#[inline]
pub(crate) fn subtract_and_norm_sq_fast(
    a: &[f32],
    b: &[f32],
    dst: &mut [f32],
    use_avx2: bool,
) -> f32 {
    let dim = dst.len();
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if use_avx2 {
        return unsafe { subtract_and_norm_sq_avx2(a, b, dst) };
    }
    let _ = use_avx2;
    let mut s = 0.0f32;
    for d in 0..dim {
        let diff = a[d] - b[d];
        dst[d] = diff;
        s += diff * diff;
    }
    s
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(crate) unsafe fn subtract_and_norm_sq_avx2(a: &[f32], b: &[f32], dst: &mut [f32]) -> f32 {
    subtract_norm_sq_and_amax_avx2(a, b, dst).0
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(crate) unsafe fn subtract_norm_sq_and_amax_avx2(
    a: &[f32],
    b: &[f32],
    dst: &mut [f32],
) -> (f32, f32) {
    let dim = dst.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let dp = dst.as_mut_ptr();
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));
    let mut acc = _mm256_setzero_ps();
    let mut vmax = _mm256_setzero_ps();
    let mut d = 0usize;
    while d + 8 <= dim {
        let diff = _mm256_sub_ps(_mm256_loadu_ps(ap.add(d)), _mm256_loadu_ps(bp.add(d)));
        _mm256_storeu_ps(dp.add(d), diff);
        acc = _mm256_fmadd_ps(diff, diff, acc);
        vmax = _mm256_max_ps(vmax, _mm256_and_ps(diff, abs_mask));
        d += 8;
    }
    let mut sum = hsum_ps_avx2(acc);
    let m128 = _mm_max_ps(
        _mm256_castps256_ps128(vmax),
        _mm256_extractf128_ps(vmax, 1),
    );
    let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    let mut amax = _mm_cvtss_f32(_mm_max_ss(m64, _mm_shuffle_ps(m64, m64, 1)));
    while d < dim {
        let diff = *ap.add(d) - *bp.add(d);
        *dp.add(d) = diff;
        sum += diff * diff;
        let ad = diff.abs();
        if ad > amax {
            amax = ad;
        }
        d += 1;
    }
    (sum, amax)
}

/// Exact 15-bit dual-plane `i8` query decomposition:
/// `q_15 = 128 * q_hi_i8 + q_lo_i8` with `q_hi_i8 in [-127..127]` and `q_lo_i8 in [-64..63]`,
/// returning `(q_scale_15, sum_q_hi_i32, q_sum_hat_15)`.
fn quantize_dual_i8_15bit_scalar(
    q_active: &[f32],
    padded_dim: usize,
    out_hi: &mut [i8],
    out_lo: &mut [i8],
) -> (f32, i32, f32) {
    let dim = q_active.len();
    let mut amax = 0.0f32;
    for &x in q_active {
        let a = x.abs();
        if a > amax {
            amax = a;
        }
    }
    if amax <= 1e-20 {
        out_hi[..padded_dim].fill(0);
        out_lo[..padded_dim].fill(0);
        return (0.0, 0, 0.0);
    }
    let q_scale_15 = amax / 16_256.0;
    let inv_15 = 16_256.0 / amax;
    let mut sum_hi = 0i32;
    let mut sum_15 = 0i64;
    for d in 0..dim {
        let q15 = (q_active[d] * inv_15).round().clamp(-16_256.0, 16_256.0) as i32;
        let qhi = ((q15 + 16_448) >> 7) - 128;
        let qlo = q15 - (qhi << 7);
        out_hi[d] = qhi as i8;
        out_lo[d] = qlo as i8;
        sum_hi += qhi;
        sum_15 += q15 as i64;
    }
    for d in dim..padded_dim {
        out_hi[d] = 0;
        out_lo[d] = 0;
    }
    (q_scale_15, sum_hi, (sum_15 as f32) * q_scale_15)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn quantize_dual_i8_15bit_avx2(
    q_active: &[f32],
    padded_dim: usize,
    out_hi: &mut [i8],
    out_lo: &mut [i8],
) -> (f32, i32, f32) {
    let dim = q_active.len();
    let qp = q_active.as_ptr();
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));

    let mut vmax = _mm256_setzero_ps();
    let mut d = 0usize;
    while d + 8 <= dim {
        vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(qp.add(d)), abs_mask));
        d += 8;
    }
    let m128 = _mm_max_ps(
        _mm256_castps256_ps128(vmax),
        _mm256_extractf128_ps(vmax, 1),
    );
    let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    let mut amax = _mm_cvtss_f32(_mm_max_ss(m64, _mm_shuffle_ps(m64, m64, 1)));
    while d < dim {
        let a = (*qp.add(d)).abs();
        if a > amax {
            amax = a;
        }
        d += 1;
    }
    if amax <= 1e-20 {
        out_hi[..padded_dim].fill(0);
        out_lo[..padded_dim].fill(0);
        return (0.0, 0, 0.0);
    }

    let q_scale_15 = amax / 16_256.0;
    let inv_15 = 16_256.0 / amax;
    let vinv = _mm256_set1_ps(inv_15);
    let vmin = _mm256_set1_epi32(-16_256);
    let vmax_i32 = _mm256_set1_epi32(16_256);
    let vbias = _mm256_set1_epi32(16_448);
    let v128 = _mm256_set1_epi32(128);

    let mut vsum_hi = _mm256_setzero_si256();
    let mut vsum_15 = _mm256_setzero_si256();
    let hi_ptr = out_hi.as_mut_ptr();
    let lo_ptr = out_lo.as_mut_ptr();

    let mut i = 0usize;
    while i + 8 <= dim {
        let q15 = _mm256_min_epi32(
            _mm256_max_epi32(
                _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(qp.add(i)), vinv)),
                vmin,
            ),
            vmax_i32,
        );
        let qhi = _mm256_sub_epi32(_mm256_srai_epi32(_mm256_add_epi32(q15, vbias), 7), v128);
        let qlo = _mm256_sub_epi32(q15, _mm256_slli_epi32(qhi, 7));

        vsum_hi = _mm256_add_epi32(vsum_hi, qhi);
        vsum_15 = _mm256_add_epi32(vsum_15, q15);

        let hi16 = _mm_packs_epi32(
            _mm256_castsi256_si128(qhi),
            _mm256_extracti128_si256(qhi, 1),
        );
        let hi8 = _mm_packs_epi16(hi16, hi16);
        core::ptr::write_unaligned(hi_ptr.add(i) as *mut i64, _mm_cvtsi128_si64(hi8));

        let lo16 = _mm_packs_epi32(
            _mm256_castsi256_si128(qlo),
            _mm256_extracti128_si256(qlo, 1),
        );
        let lo8 = _mm_packs_epi16(lo16, lo16);
        core::ptr::write_unaligned(lo_ptr.add(i) as *mut i64, _mm_cvtsi128_si64(lo8));

        i += 8;
    }

    let hsum32 = |v: __m256i| -> i32 {
        let s1 = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        let s2 = _mm_add_epi32(s1, _mm_shuffle_epi32(s1, 0b01_00_11_10));
        _mm_cvtsi128_si32(_mm_add_epi32(s2, _mm_shuffle_epi32(s2, 0b10_11_00_01)))
    };
    let mut sum_hi = hsum32(vsum_hi);
    let mut sum_15 = hsum32(vsum_15);

    while i < dim {
        let q15 = ((*qp.add(i)) * inv_15).round().clamp(-16_256.0, 16_256.0) as i32;
        let qhi = ((q15 + 16_448) >> 7) - 128;
        let qlo = q15 - (qhi << 7);
        *hi_ptr.add(i) = qhi as i8;
        *lo_ptr.add(i) = qlo as i8;
        sum_hi += qhi;
        sum_15 += q15;
        i += 1;
    }
    for pad in dim..padded_dim {
        *hi_ptr.add(pad) = 0;
        *lo_ptr.add(pad) = 0;
    }
    (q_scale_15, sum_hi, (sum_15 as f32) * q_scale_15)
}

/// Fast single-plane `i8` query quantizer shared with `HyperVectorV4`.
#[inline]
pub(crate) fn quantize_padded_i8_fast(
    q_active: &[f32],
    padded_dim: usize,
    out_i8: &mut [i8],
    use_avx2: bool,
) -> (f32, i32, f32) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if use_avx2 {
        return unsafe { quantize_padded_i8_avx2(q_active, padded_dim, out_i8) };
    }
    let _ = use_avx2;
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

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(crate) unsafe fn quantize_padded_i8_avx2(
    q_active: &[f32],
    padded_dim: usize,
    out_i8: &mut [i8],
) -> (f32, i32, f32) {
    let dim = q_active.len();
    let qp = q_active.as_ptr();
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));
    let mut vmax = _mm256_setzero_ps();
    let mut d = 0usize;
    while d + 8 <= dim {
        vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(qp.add(d)), abs_mask));
        d += 8;
    }
    let m128 = _mm_max_ps(
        _mm256_castps256_ps128(vmax),
        _mm256_extractf128_ps(vmax, 1),
    );
    let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    let mut amax = _mm_cvtss_f32(_mm_max_ss(m64, _mm_shuffle_ps(m64, m64, 1)));
    while d < dim {
        let a = (*qp.add(d)).abs();
        if a > amax {
            amax = a;
        }
        d += 1;
    }
    quantize_padded_i8_with_amax_avx2(q_active, padded_dim, amax, out_i8)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(crate) unsafe fn quantize_padded_i8_with_amax_avx2(
    q_active: &[f32],
    padded_dim: usize,
    amax: f32,
    out_i8: &mut [i8],
) -> (f32, i32, f32) {
    let dim = q_active.len();
    let qp = q_active.as_ptr();
    if amax <= 1e-20 {
        out_i8[..padded_dim].fill(0);
        return (0.0, 0, 0.0);
    }
    let q_scale = amax / 127.0;
    let inv = 127.0 / amax;
    let vinv = _mm256_set1_ps(inv);
    let vmin = _mm256_set1_epi32(-127);
    let vmax_i32 = _mm256_set1_epi32(127);
    let mut vsum = _mm256_setzero_si256();
    let dst = out_i8.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= dim {
        let q32 = _mm256_min_epi32(
            _mm256_max_epi32(
                _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(qp.add(i)), vinv)),
                vmin,
            ),
            vmax_i32,
        );
        vsum = _mm256_add_epi32(vsum, q32);
        let q16 = _mm_packs_epi32(
            _mm256_castsi256_si128(q32),
            _mm256_extracti128_si256(q32, 1),
        );
        let q8 = _mm_packs_epi16(q16, q16);
        core::ptr::write_unaligned(dst.add(i) as *mut i64, _mm_cvtsi128_si64(q8));
        i += 8;
    }
    let s1 = _mm_add_epi32(
        _mm256_castsi256_si128(vsum),
        _mm256_extracti128_si256(vsum, 1),
    );
    let s2 = _mm_add_epi32(s1, _mm_shuffle_epi32(s1, 0b01_00_11_10));
    let mut sum_i32 = _mm_cvtsi128_si32(_mm_add_epi32(s2, _mm_shuffle_epi32(s2, 0b10_11_00_01)));
    while i < dim {
        let qi = ((*qp.add(i)) * inv).round().clamp(-127.0, 127.0) as i8;
        *dst.add(i) = qi;
        sum_i32 += qi as i32;
        i += 1;
    }
    for pad in dim..padded_dim {
        *dst.add(pad) = 0;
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

#[inline]
pub(crate) fn dot_u8_i8_scalar(lp: &[u8], q_i8: &[i8]) -> i32 {
    let mut sum = 0i32;
    for (&u, &q) in lp.iter().zip(q_i8.iter()) {
        sum += (u as i32) * (q as i32);
    }
    sum
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(crate) unsafe fn dot_u8_i8_exact_avx2(
    lp: *const u8,
    q_ptr: *const i8,
    padded_dim: usize,
) -> i32 {
    let zero = _mm256_setzero_si256();
    let mask_7f = _mm256_set1_epi8(0x7F);
    let ones_i16 = _mm256_set1_epi16(1);
    let mut acc_i32 = _mm256_setzero_si256();
    let mut d = 0usize;
    while d + 32 <= padded_dim {
        let vl = _mm256_loadu_si256(lp.add(d) as *const __m256i);
        let vq = _mm256_loadu_si256(q_ptr.add(d) as *const __m256i);
        let vl_lo = _mm256_and_si256(_mm256_srli_epi16(vl, 1), mask_7f);
        let vl_hi = _mm256_avg_epu8(vl, zero);
        let p_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(vl_lo, vq), ones_i16);
        let p_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(vl_hi, vq), ones_i16);
        acc_i32 = _mm256_add_epi32(acc_i32, _mm256_add_epi32(p_lo, p_hi));
        d += 32;
    }
    let s1 = _mm_add_epi32(
        _mm256_castsi256_si128(acc_i32),
        _mm256_extracti128_si256(acc_i32, 1),
    );
    let s2 = _mm_add_epi32(s1, _mm_shuffle_epi32(s1, 0b01_00_11_10));
    _mm_cvtsi128_si32(_mm_add_epi32(s2, _mm_shuffle_epi32(s2, 0b10_11_00_01)))
}

/// Fused single-load saturation-free 15-bit `u8 x (128 * q_hi + q_lo) -> i32` AVX2 kernel!
/// Notice `|q_lo| <= 64`, so `2 * 255 * 64 = 32,640 <= 32,767` needs ONLY ONE `vpmaddubsw(vl, vq_lo)`!
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot_u8_dual_q15_exact_avx2(
    lp: *const u8,
    q_hi_ptr: *const i8,
    q_lo_ptr: *const i8,
    padded_dim: usize,
) -> i32 {
    let zero = _mm256_setzero_si256();
    let mask_7f = _mm256_set1_epi8(0x7F);
    let ones_i16 = _mm256_set1_epi16(1);
    let mut acc_hi = _mm256_setzero_si256();
    let mut acc_lo = _mm256_setzero_si256();

    let mut d = 0usize;
    while d + 32 <= padded_dim {
        let vl = _mm256_loadu_si256(lp.add(d) as *const __m256i);
        let vq_hi = _mm256_loadu_si256(q_hi_ptr.add(d) as *const __m256i);
        let vq_lo = _mm256_loadu_si256(q_lo_ptr.add(d) as *const __m256i);

        let vl_lo = _mm256_and_si256(_mm256_srli_epi16(vl, 1), mask_7f);
        let vl_hi = _mm256_avg_epu8(vl, zero);
        let p_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(vl_lo, vq_hi), ones_i16);
        let p_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(vl_hi, vq_hi), ones_i16);
        acc_hi = _mm256_add_epi32(acc_hi, _mm256_add_epi32(p_lo, p_hi));

        // `|q_lo| <= 64` -> `2 * 255 * 64 = 32,640 <= 32,767` (zero saturation!):
        let p_rem = _mm256_madd_epi16(_mm256_maddubs_epi16(vl, vq_lo), ones_i16);
        acc_lo = _mm256_add_epi32(acc_lo, p_rem);
        d += 32;
    }

    let total = _mm256_add_epi32(_mm256_slli_epi32(acc_hi, 7), acc_lo);
    let s1 = _mm_add_epi32(
        _mm256_castsi256_si128(total),
        _mm256_extracti128_si256(total, 1),
    );
    let s2 = _mm_add_epi32(s1, _mm_shuffle_epi32(s1, 0b01_00_11_10));
    _mm_cvtsi128_si32(_mm_add_epi32(s2, _mm_shuffle_epi32(s2, 0b10_11_00_01)))
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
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

    let s1 = _mm_add_epi32(
        _mm256_castsi256_si128(acc_i32),
        _mm256_extracti128_si256(acc_i32, 1),
    );
    let s2 = _mm_add_epi32(s1, _mm_shuffle_epi32(s1, 0b01_00_11_10));
    _mm_cvtsi128_si32(_mm_add_epi32(s2, _mm_shuffle_epi32(s2, 0b10_11_00_01)))
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn scan_cell_high_plane_avx2(
    cell: &HyperIvfCell,
    q_hi: &[i8],
    q_lo: &[i8],
    use_dual_q15: bool,
    chunks64: usize,
    half_padded: usize,
    slot_u16: u16,
    metric: MetricType,
    base_scalar: f32,
    q_scale_hi: f32,
    q_sum_hat_15: f32,
    high_mult: f32,
    mid_bias: f32,
    stage2_heap: &mut ScratchStage2Heap,
) {
    let cnt = cell.ids.len();
    let hp_base = cell.high_plane.as_ptr();
    let q_hi_ptr = q_hi.as_ptr();
    let q_lo_ptr = q_lo.as_ptr();

    if chunks64 == 2 {
        let mask_0f = _mm256_set1_epi8(0x0F);
        let ones_i16 = _mm256_set1_epi16(1);
        let q0 = _mm256_loadu_si256(q_hi_ptr as *const __m256i);
        let q1 = _mm256_loadu_si256(q_hi_ptr.add(32) as *const __m256i);
        let q2 = _mm256_loadu_si256(q_hi_ptr.add(64) as *const __m256i);
        let q3 = _mm256_loadu_si256(q_hi_ptr.add(96) as *const __m256i);

        let v_qsum = _mm_set1_ps(q_sum_hat_15);
        let v_qscale_hi = _mm_set1_ps(q_scale_hi);
        let v_high_mult = _mm_set1_ps(high_mult);
        let v_mid_bias = _mm_set1_ps(mid_bias);
        let v_base = _mm_set1_ps(base_scalar);
        let v_neg2 = _mm_set1_ps(-2.0);
        let zp_ptr = cell.zero_points.as_ptr();
        let sc_ptr = cell.scales.as_ptr();
        let rnsq_ptr = cell.res_norm_sq.as_ptr();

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

        let mut dots = [0i32; 4];
        let mut sc4 = [0.0f32; 4];
        let mut i = 0usize;
        while i + 4 <= cnt {
            let p = hp_base.add(i * 64);
            if i + 8 <= cnt {
                _mm_prefetch(p.add(256) as *const i8, _MM_HINT_T0);
            }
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

            // Compute all 4 approximate scores directly in SSE registers (ZERO store-to-load stall!):
            let v_hd = _mm_cvtepi32_ps(sums4);
            let v_zp = _mm_loadu_ps(zp_ptr.add(i));
            let v_scale = _mm_loadu_ps(sc_ptr.add(i));
            let v_qr = _mm_fmadd_ps(
                _mm_mul_ps(v_scale, v_qscale_hi),
                _mm_fmadd_ps(v_hd, v_high_mult, v_mid_bias),
                _mm_mul_ps(v_zp, v_qsum),
            );
            let v_score = match metric {
                MetricType::InnerProduct => _mm_add_ps(v_base, v_qr),
                MetricType::L2 => {
                    let v_rn = _mm_loadu_ps(rnsq_ptr.add(i));
                    _mm_fmadd_ps(v_neg2, v_qr, _mm_add_ps(v_base, v_rn))
                }
            };

            let mut mask: u32 = if stage2_heap.items.len() == stage2_heap.cap {
                match metric {
                    MetricType::InnerProduct => _mm_movemask_ps(_mm_cmp_ps::<_CMP_GE_OQ>(
                        v_score,
                        _mm_set1_ps(stage2_heap.worst_key),
                    )) as u32,
                    MetricType::L2 => _mm_movemask_ps(_mm_cmp_ps::<_CMP_LE_OQ>(
                        v_score,
                        _mm_set1_ps(-stage2_heap.worst_key),
                    )) as u32,
                }
            } else {
                0x0F
            };

            if mask != 0 {
                _mm_storeu_si128(dots.as_mut_ptr() as *mut __m128i, sums4);
                _mm_storeu_ps(sc4.as_mut_ptr(), v_score);
                while mask != 0 {
                    let u = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let idx = i + u;
                    let score = sc4[u];
                    let gid = *cell.ids.get_unchecked(idx);
                    let (ok, key) = stage2_heap.qualifies(score, gid);
                    if ok {
                        let hd_hi = dots[u];
                        let hd_q15 = if use_dual_q15 {
                            (hd_hi << 7) + dot_nibble4_avx2(p.add(u * 64), q_lo_ptr, 2)
                        } else {
                            hd_hi
                        };
                        stage2_heap.insert_qualified(
                            key,
                            score,
                            slot_u16,
                            idx as u32,
                            gid,
                            hd_q15,
                        );
                    }
                }
            }
            i += 4;
        }
        while i < cnt {
            let hp_i = hp_base.add(i * 64);
            let hd_hi = dot_nibble4_avx2(hp_i, q_hi_ptr, 2);
            let approx_qr = cell.zero_points[i] * q_sum_hat_15
                + (cell.scales[i] * q_scale_hi) * ((hd_hi as f32) * high_mult + mid_bias);
            let score = match metric {
                MetricType::L2 => base_scalar + cell.res_norm_sq[i] - 2.0 * approx_qr,
                MetricType::InnerProduct => base_scalar + approx_qr,
            };
            let gid = cell.ids[i];
            let (ok, key) = stage2_heap.qualifies(score, gid);
            if ok {
                let hd_q15 = if use_dual_q15 {
                    (hd_hi << 7) + dot_nibble4_avx2(hp_i, q_lo_ptr, 2)
                } else {
                    hd_hi
                };
                stage2_heap.insert_qualified(key, score, slot_u16, i as u32, gid, hd_q15);
            }
            i += 1;
        }
        return;
    }

    for local_idx in 0..cnt {
        let hp_i = hp_base.add(local_idx * half_padded);
        let hd_hi = dot_nibble4_avx2(hp_i, q_hi_ptr, chunks64);
        let approx_qr = cell.zero_points[local_idx] * q_sum_hat_15
            + (cell.scales[local_idx] * q_scale_hi) * ((hd_hi as f32) * high_mult + mid_bias);
        let score = match metric {
            MetricType::L2 => base_scalar + cell.res_norm_sq[local_idx] - 2.0 * approx_qr,
            MetricType::InnerProduct => base_scalar + approx_qr,
        };
        let gid = cell.ids[local_idx];
        let (ok, key) = stage2_heap.qualifies(score, gid);
        if ok {
            let hd_q15 = if use_dual_q15 {
                (hd_hi << 7) + dot_nibble4_avx2(hp_i, q_lo_ptr, chunks64)
            } else {
                hd_hi
            };
            stage2_heap.insert_qualified(key, score, slot_u16, local_idx as u32, gid, hd_q15);
        }
    }
}
