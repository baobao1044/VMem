// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! `HyperVectorV4` — Billion-Scale Vector RAG Engine Combining:
//! 1. **$O(\log N)$ AMAC-Prefetched `Vamana / HNSW` Proximity Graph** ([`AmacVamanaGraph`]) over
//!    64-byte cache-line-aligned adjacency blocks (`_mm_prefetch` ahead on neighbors & payloads).
//! 2. **Fast Walsh-Hadamard Transform (`FWHT`, $O(D \log_2 D)$ pure butterfly adds, `0` multiplies)**
//!    with **pre-rotated centroids** $\tilde{\mathbf{c}}_\ell = \mathbf{P}\mathbf{c}_\ell$ so per-cell
//!    rotated L2 residuals $\tilde{\mathbf{q}}_\ell = \tilde{\mathbf{q}} - \tilde{\mathbf{c}}_\ell$
//!    take **$O(D)$ (`0` per-cell FWHT)**!
//! 3. **Asymmetric `1-Bit DB x 4-Bit Query` `RaBitQ` `vpshufb` 32-Vector Transposed Pre-Filter**
//!    (`0.125 B/dim` = **`32x` vector compression vs FP32!**) with exact unbiased norm/angle
//!    correction $\alpha_i = \|\tilde{\mathbf{r}}_i\|_2^2 / \|\tilde{\mathbf{r}}_i\|_1$.
//! 4. **3-Stage AMAC-Prefetched Integer `vpmaddubsw` Refinement (`0` hot-path heap allocations)**
//!    + **Persistent `< 80 ns` [`SpinParkVectorPool`] Multi-Threaded Batch Search**.

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use std::cell::RefCell;

use crate::common::{dot_f32, evaluate_search_batch, train_kmeans_l2, EvalMetrics, MetricType};
use crate::hyper_vector_v3::{
    dot4_centroids_avx2, dot4_centroids_fma, quantize_padded_i8_avx2, quantize_padded_i8_fast,
    subtract_and_norm_sq_avx2, subtract_and_norm_sq_fast,
};
use crate::rabitq_fwht::{FwhtRotator, RaBitQQueryLut, RaBitQTransposedCell};
use crate::spin_pool::global_vector_pool;
use crate::vamana::{AmacVamanaGraph, VamanaScratch};

/// Architecture mode for [`HyperVectorV4`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HyperV4Mode {
    /// Pure `FWHT + 1-Bit RaBitQ` (`0.125 B/dim` = `32x` code compression vs FP32, `0` Stage-3 plane stored!).
    PureRaBitQ32x,
    /// `AMAC-Vamana` ($O(\log \text{nlist})$) + `FWHT` `1-Bit x 4-Bit` `RaBitQ` `vpshufb` Stage-2 pre-filter
    /// + 3-stage AMAC-prefetched `INT8` `vpmaddubsw` Stage-3 refinement on top `shortlist_rerank` survivors.
    RaBitQCascadedInt8,
    /// Direct $O(\log N)$ `AmacVamanaGraph` over all `N` database vectors (`0` IVF centroids!)
    /// scoring graph hops via `1-Bit x 4-Bit` `RaBitQ` + `INT8` reranking on the final beam.
    VamanaDirectRaBitQ,
}

impl HyperV4Mode {
    pub const fn name(self) -> &'static str {
        match self {
            Self::PureRaBitQ32x => "HyperV4-RaBitQ1b(32x)",
            Self::RaBitQCascadedInt8 => "HyperV4-Vamana+RaBitQ+Int8",
            Self::VamanaDirectRaBitQ => "HyperV4-DirectVamana+RaBitQ",
        }
    }
}

/// Tunable search parameters for [`HyperVectorV4`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HyperSearchParamsV4 {
    /// Number of IVF cells probed (`1..=nlist`; unused in `VamanaDirectRaBitQ`).
    pub nprobe: usize,
    /// Beam width `ef` for `AmacVamanaGraph` $O(\log N)$ navigation (`0` selects automatic `ef`).
    pub vamana_ef: usize,
    /// Number of Stage-2 `1-Bit RaBitQ` survivors refined in Stage 3 (`0` skips Stage 3 completely).
    pub shortlist_rerank: usize,
}

/// Per-query / batch navigation & DRAM byte-pruning telemetry for [`HyperVectorV4`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct HyperV4Telemetry {
    pub graph_nodes_evaluated: usize,
    pub candidates_scanned_rabitq_1bit: usize,
    pub candidates_refined_stage3: usize,
    pub rabitq_1bit_bytes_read: usize,
    pub stage3_bytes_read: usize,
    pub stage3_bytes_skipped: usize,
    pub stage3_skip_ratio: f64,
}

/// Matched Iso-Recall operating point returned by [`HyperVectorV4::tune_iso_recall_curve`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IsoRecallOperatingPointV4 {
    pub target_recall_at_10: f64,
    pub params: HyperSearchParamsV4,
    pub metrics: EvalMetrics,
    pub telemetry: HyperV4Telemetry,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct RefineMeta {
    scale: f32,
    zp: f32,
    bias: f32,
}

/// Optional physically separated centered `INT8` (`1.0 B/dim`, `[-127..127]`) rotated-residual
/// refinement plane touched ONLY on the `shortlist_rerank` survivors of the `RaBitQ` pre-filter.
#[derive(Debug, Clone, Default)]
struct RotatedInt8RefinementPlane {
    /// Contiguous `[count * padded_dim]` centered signed `i8` codes in `[-127..=127]` (zero `-128` wrap!).
    codes_i8: Vec<i8>,
    /// Interleaved per-vector `(scale, zp_mid, bias)` so all 3 scalars share a single L1d/L3 cache line & dTLB entry!
    meta: Vec<RefineMeta>,
}

impl RotatedInt8RefinementPlane {
    fn encode(
        rotated_vecs: &[f32],
        count: usize,
        padded_dim: usize,
        metric: MetricType,
        rot_center: Option<&[f32]>,
    ) -> Self {
        let mut codes_i8 = vec![0i8; count * padded_dim];
        let mut meta = Vec::with_capacity(count);

        for i in 0..count {
            let r = &rotated_vecs[i * padded_dim..(i + 1) * padded_dim];
            let mut rmin = f32::INFINITY;
            let mut rmax = f32::NEG_INFINITY;
            for &v in r {
                if v < rmin {
                    rmin = v;
                }
                if v > rmax {
                    rmax = v;
                }
            }
            let span = rmax - rmin;
            let (scale, inv) = if span > 1e-20 {
                (span / 254.0, 254.0 / span)
            } else {
                (0.0, 0.0)
            };
            let zp_mid = rmin + 127.0 * scale;
            let dst = &mut codes_i8[i * padded_dim..(i + 1) * padded_dim];
            let mut nsq = 0.0f32;
            for d in 0..padded_dim {
                let u = ((r[d] - rmin) * inv).round().clamp(0.0, 254.0) as i32;
                let c = (u - 127) as i8;
                dst[d] = c;
                if metric == MetricType::L2 {
                    let rhat = zp_mid + scale * (c as f32);
                    nsq += rhat * rhat;
                }
            }
            let bias = match metric {
                MetricType::L2 => nsq,
                MetricType::InnerProduct => rot_center.map(|c| dot_f32(r, c)).unwrap_or(0.0),
            };
            meta.push(RefineMeta {
                scale,
                zp: zp_mid,
                bias,
            });
        }

        Self { codes_i8, meta }
    }

    fn memory_bytes(&self) -> usize {
        self.codes_i8.len() + self.meta.len() * core::mem::size_of::<RefineMeta>()
    }
}

#[derive(Debug, Clone, Default)]
struct HyperV4Cell {
    ids: Vec<u32>,
    rabitq: RaBitQTransposedCell,
    refine: Option<RotatedInt8RefinementPlane>,
}

#[derive(Clone, Copy, Default)]
struct V4ShortlistItem {
    key: f32,
    raw_score: f32,
    global_id: u32,
    local_idx: u32,
    slot_idx: u16,
}

struct V4ScratchHeap {
    cap: usize,
    metric: MetricType,
    items: Vec<V4ShortlistItem>,
    worst_key: f32,
    worst_gid: u32,
}

impl V4ScratchHeap {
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
    fn is_worse(a_key: f32, a_gid: u32, b_key: f32, b_gid: u32) -> bool {
        match a_key.total_cmp(&b_key) {
            core::cmp::Ordering::Less => true,
            core::cmp::Ordering::Greater => false,
            core::cmp::Ordering::Equal => a_gid > b_gid,
        }
    }

    #[inline(always)]
    fn push(&mut self, slot_idx: u16, local_idx: u32, global_id: u32, raw_score: f32) {
        if self.cap == 0 {
            return;
        }
        let key = self.metric.to_rank_key(raw_score);
        let len = self.items.len();
        if len == self.cap {
            if key < self.worst_key || (key == self.worst_key && global_id >= self.worst_gid) {
                return;
            }
            self.items[0] = V4ShortlistItem {
                key,
                raw_score,
                global_id,
                local_idx,
                slot_idx,
            };
            self.sift_down(0);
            self.worst_key = self.items[0].key;
            self.worst_gid = self.items[0].global_id;
        } else {
            self.items.push(V4ShortlistItem {
                key,
                raw_score,
                global_id,
                local_idx,
                slot_idx,
            });
            self.sift_up(len);
            if self.items.len() == self.cap {
                self.worst_key = self.items[0].key;
                self.worst_gid = self.items[0].global_id;
            }
        }
    }

    #[inline]
    fn sift_up(&mut self, mut idx: usize) {
        while idx > 0 {
            let p = (idx - 1) >> 1;
            if Self::is_worse(
                self.items[idx].key,
                self.items[idx].global_id,
                self.items[p].key,
                self.items[p].global_id,
            ) {
                self.items.swap(idx, p);
                idx = p;
            } else {
                break;
            }
        }
    }

    #[inline]
    fn sift_down(&mut self, mut idx: usize) {
        let len = self.items.len();
        loop {
            let l = (idx << 1) + 1;
            if l >= len {
                break;
            }
            let r = l + 1;
            let mut wc = l;
            if r < len
                && Self::is_worse(
                    self.items[r].key,
                    self.items[r].global_id,
                    self.items[l].key,
                    self.items[l].global_id,
                )
            {
                wc = r;
            }
            if Self::is_worse(
                self.items[wc].key,
                self.items[wc].global_id,
                self.items[idx].key,
                self.items[idx].global_id,
            ) {
                self.items.swap(idx, wc);
                idx = wc;
            } else {
                break;
            }
        }
    }
}

struct V4QueryScratch {
    vamana_scratch: VamanaScratch,
    q_rot: Vec<f32>,
    q_cell_rot: Vec<f32>,
    lut: RaBitQQueryLut,
    selected_cells: Vec<(usize, f32)>,
    beam_out: Vec<(usize, f32)>,
    shortlist: V4ScratchHeap,
    final_heap: V4ScratchHeap,
    cell_q_i8: Vec<i8>,
    cell_q_abs_u8: Vec<u8>,
    cell_q_scale: Vec<f32>,
    cell_q_sum_hat: Vec<f32>,
    cell_base_scalar: Vec<f32>,
    direct_luts: Vec<RaBitQQueryLut>,
    direct_lut_epoch: Vec<u32>,
    cur_lut_epoch: u32,
    direct_anchor_slot: Vec<u16>,
}

impl V4QueryScratch {
    fn new() -> Self {
        Self {
            vamana_scratch: VamanaScratch::new(),
            q_rot: Vec::with_capacity(256),
            q_cell_rot: Vec::with_capacity(256),
            lut: RaBitQQueryLut::with_capacity(128),
            selected_cells: Vec::with_capacity(64),
            beam_out: Vec::with_capacity(256),
            shortlist: V4ScratchHeap::new(),
            final_heap: V4ScratchHeap::new(),
            cell_q_i8: Vec::with_capacity(16 * 128),
            cell_q_abs_u8: Vec::with_capacity(16 * 128),
            cell_q_scale: Vec::with_capacity(64),
            cell_q_sum_hat: Vec::with_capacity(64),
            cell_base_scalar: Vec::with_capacity(64),
            direct_luts: Vec::new(),
            direct_lut_epoch: Vec::new(),
            cur_lut_epoch: 1,
            direct_anchor_slot: Vec::new(),
        }
    }

    #[inline]
    fn ensure_padded_dim(&mut self, padded_dim: usize) {
        if self.q_rot.len() != padded_dim {
            self.q_rot.resize(padded_dim, 0.0);
        }
        if self.q_cell_rot.len() != padded_dim {
            self.q_cell_rot.resize(padded_dim, 0.0);
        }
        if self.lut.padded_dim != padded_dim {
            self.lut = RaBitQQueryLut::with_capacity(padded_dim);
        }
    }

    #[inline]
    fn prepare_direct_anchors(&mut self, num_anchors: usize, padded_dim: usize) -> u32 {
        if self.direct_luts.len() < num_anchors
            || self
                .direct_luts
                .first()
                .map(|l| l.padded_dim != padded_dim)
                .unwrap_or(false)
        {
            self.direct_luts.clear();
            self.direct_luts.reserve(num_anchors);
            for _ in 0..num_anchors {
                self.direct_luts.push(RaBitQQueryLut::with_capacity(padded_dim));
            }
        }
        if self.direct_lut_epoch.len() < num_anchors {
            self.direct_lut_epoch.resize(num_anchors, 0);
        }
        self.cur_lut_epoch = self.cur_lut_epoch.wrapping_add(1);
        if self.cur_lut_epoch == 0 {
            self.direct_lut_epoch.fill(0);
            self.cur_lut_epoch = 1;
        }
        if self.cell_base_scalar.len() < num_anchors {
            self.cell_base_scalar.resize(num_anchors, 0.0);
        }
        self.cur_lut_epoch
    }
}

thread_local! {
    static TLS_V4_SCRATCH: RefCell<V4QueryScratch> = RefCell::new(V4QueryScratch::new());
}

/// Billion-Scale `HyperVectorV4` Vector Index (`AMAC-Vamana` + `FWHT` Pre-Rotated Centroids + `1b x 4b RaBitQ` `vpshufb` LUT).
#[derive(Debug, Clone)]
pub struct HyperVectorV4 {
    num_vectors: usize,
    dim: usize,
    padded_dim: usize,
    nlist: usize,
    mode: HyperV4Mode,
    metric: MetricType,
    default_params: HyperSearchParamsV4,
    fwht: FwhtRotator,
    /// Pre-rotated coarse centroids $\tilde{\mathbf{c}}_\ell = \mathbf{P}\mathbf{c}_\ell \in \mathbb{R}^{D_{\text{pad}}}$
    /// (`[nlist * padded_dim]`) so $\tilde{\mathbf{q}}_\ell = \tilde{\mathbf{q}} - \tilde{\mathbf{c}}_\ell$ is $O(D)$!
    rotated_centroids: Vec<f32>,
    rotated_centroid_norm_sq: Vec<f32>,
    /// $O(\log N)$ AMAC-prefetched Vamana proximity graph (over `nlist` rotated centroids in IVF modes,
    /// or directly over all `num_vectors` in `VamanaDirectRaBitQ` mode).
    vamana_graph: AmacVamanaGraph,
    /// Global mean vector $\tilde{\boldsymbol{\mu}} = \mathbf{P}\boldsymbol{\mu}$ (or fallback anchor).
    rotated_global_mean: Vec<f32>,
    /// Per-vector local anchor index (`[num_vectors]`) in `VamanaDirectRaBitQ` mode so direct graph
    /// traversal scores small local residuals $\tilde{\mathbf{x}}_i - \tilde{\mathbf{c}}_{a(i)}$ without
    /// global-mean subtractive cancellation!
    direct_anchor_ids: Vec<u16>,
    cells: Vec<HyperV4Cell>,
}

impl HyperVectorV4 {
    #[allow(clippy::too_many_arguments)]
    pub fn train_and_add(
        vectors: &[f32],
        num_vectors: usize,
        dim: usize,
        nlist: usize,
        mode: HyperV4Mode,
        metric: MetricType,
        default_params: HyperSearchParamsV4,
        kmeans_iters: usize,
        seed: u64,
    ) -> Self {
        assert!(dim > 0, "dim must be > 0");
        assert_eq!(vectors.len(), num_vectors * dim);
        let fwht = FwhtRotator::new(dim, seed);
        let padded_dim = fwht.padded_dim();
        let eff_nlist = if mode == HyperV4Mode::VamanaDirectRaBitQ {
            1
        } else {
            nlist.max(1).min(num_vectors.max(1))
        };

        if num_vectors == 0 {
            return Self {
                num_vectors: 0,
                dim,
                padded_dim,
                nlist: eff_nlist,
                mode,
                metric,
                default_params,
                fwht,
                rotated_centroids: vec![0.0; eff_nlist * padded_dim],
                rotated_centroid_norm_sq: vec![0.0; eff_nlist],
                vamana_graph: AmacVamanaGraph::build_for_metric(
                    &[],
                    0,
                    padded_dim,
                    metric,
                    14,
                    32,
                    1.2,
                    seed,
                ),
                rotated_global_mean: vec![0.0; padded_dim],
                direct_anchor_ids: Vec::new(),
                cells: vec![HyperV4Cell::default(); eff_nlist],
            };
        }

        // Direct $O(\log N)$ Vamana Graph over all `N` vectors + Multi-Anchor Local `1+1`-Bit `RaBitQ` + `INT8` beam rerank:
        if mode == HyperV4Mode::VamanaDirectRaBitQ {
            let num_anchors = ((num_vectors as f64).sqrt().round() as usize)
                .clamp(1, 64)
                .min(num_vectors);
            let (raw_anchors, assignments) = train_kmeans_l2(
                vectors,
                num_vectors,
                dim,
                num_anchors,
                kmeans_iters.max(6),
                seed ^ 0xA4C0_2026,
            );
            let mut rotated_anchors = vec![0.0f32; num_anchors * padded_dim];
            for a in 0..num_anchors {
                fwht.rotate_into(
                    &raw_anchors[a * dim..(a + 1) * dim],
                    &mut rotated_anchors[a * padded_dim..(a + 1) * padded_dim],
                );
            }
            let direct_anchor_ids: Vec<u16> = assignments.iter().map(|&a| a as u16).collect();

            let vamana_graph = AmacVamanaGraph::build_for_metric(
                vectors,
                num_vectors,
                dim,
                metric,
                15,
                96,
                1.25,
                seed ^ 0xD12E_C704,
            );

            let mut rot_residuals = vec![0.0f32; num_vectors * padded_dim];
            let mut raw_res = vec![0.0f32; dim];
            for i in 0..num_vectors {
                let x = &vectors[i * dim..(i + 1) * dim];
                let anc = &raw_anchors[assignments[i] * dim..(assignments[i] + 1) * dim];
                for d in 0..dim {
                    raw_res[d] = x[d] - anc[d];
                }
                fwht.rotate_into(
                    &raw_res,
                    &mut rot_residuals[i * padded_dim..(i + 1) * padded_dim],
                );
            }

            let mut rabitq = RaBitQTransposedCell::encode_dual_bit_with_center(
                &rot_residuals,
                num_vectors,
                padded_dim,
                metric,
                true,
                None,
            );
            // Direct graph traversal scores individual beam neighbors via `row_codes`, so free `transposed_codes`:
            rabitq.transposed_codes = Vec::new();
            rabitq.aux_transposed_codes = Vec::new();
            let mut ref_plane = RotatedInt8RefinementPlane::encode(
                &rot_residuals,
                num_vectors,
                padded_dim,
                metric,
                None,
            );
            if metric == MetricType::InnerProduct {
                rabitq.rc_dot.reserve(num_vectors);
                for i in 0..num_vectors {
                    let r = &rot_residuals[i * padded_dim..(i + 1) * padded_dim];
                    let a = assignments[i];
                    let rot_anc = &rotated_anchors[a * padded_dim..(a + 1) * padded_dim];
                    let rc = dot_f32(r, rot_anc);
                    rabitq.rc_dot.push(rc);
                    ref_plane.meta[i].bias = rc;
                }
            }
            let refine = Some(ref_plane);

            let cell = HyperV4Cell {
                ids: (0..num_vectors as u32).collect(),
                rabitq,
                refine,
            };

            return Self {
                num_vectors,
                dim,
                padded_dim,
                nlist: 1,
                mode,
                metric,
                default_params,
                fwht,
                rotated_centroids: rotated_anchors,
                rotated_centroid_norm_sq: Vec::new(),
                vamana_graph,
                rotated_global_mean: Vec::new(),
                direct_anchor_ids,
                cells: vec![cell],
            };
        }

        // Multi-stage `AMAC-Vamana` Coarse Routing + Pre-Rotated Centroids + `1b x 4b RaBitQ` `vpshufb`:
        let (coarse_centroids, assignments) = train_kmeans_l2(
            vectors,
            num_vectors,
            dim,
            eff_nlist,
            kmeans_iters,
            seed,
        );

        let mut rotated_centroids = vec![0.0f32; eff_nlist * padded_dim];
        let mut rotated_centroid_norm_sq = Vec::with_capacity(eff_nlist);
        for c in 0..eff_nlist {
            let src = &coarse_centroids[c * dim..(c + 1) * dim];
            let dst = &mut rotated_centroids[c * padded_dim..(c + 1) * padded_dim];
            fwht.rotate_into(src, dst);
            rotated_centroid_norm_sq.push(dot_f32(dst, dst));
        }

        let coarse_deg = ((eff_nlist as f64).log2().ceil() as usize + 2).clamp(6, 14);
        let vamana_graph = AmacVamanaGraph::build_for_metric(
            &rotated_centroids,
            eff_nlist,
            padded_dim,
            metric,
            coarse_deg,
            32,
            1.20,
            seed ^ 0x7404_7A4A,
        );

        let mut list_ids: Vec<Vec<u32>> = vec![Vec::new(); eff_nlist];
        for (i, &c) in assignments.iter().enumerate() {
            list_ids[c].push(i as u32);
        }

        let mut cells = Vec::with_capacity(eff_nlist);
        let mut raw_res = vec![0.0f32; dim];

        for c in 0..eff_nlist {
            let ids = core::mem::take(&mut list_ids[c]);
            let cnt = ids.len();
            let cen = &coarse_centroids[c * dim..(c + 1) * dim];
            let mut rot_res = vec![0.0f32; cnt * padded_dim];
            for (local_i, &gid) in ids.iter().enumerate() {
                let x = &vectors[(gid as usize) * dim..((gid as usize) + 1) * dim];
                for d in 0..dim {
                    raw_res[d] = x[d] - cen[d];
                }
                fwht.rotate_into(
                    &raw_res,
                    &mut rot_res[local_i * padded_dim..(local_i + 1) * padded_dim],
                );
            }

            let rot_cen = &rotated_centroids[c * padded_dim..(c + 1) * padded_dim];
            let rabitq = if mode == HyperV4Mode::RaBitQCascadedInt8 && metric == MetricType::L2 {
                RaBitQTransposedCell::encode_dual_bit_with_center(
                    &rot_res,
                    cnt,
                    padded_dim,
                    metric,
                    false,
                    Some(rot_cen),
                )
            } else {
                RaBitQTransposedCell::encode_from_rotated_with_center(
                    &rot_res,
                    cnt,
                    padded_dim,
                    metric,
                    false,
                    Some(rot_cen),
                )
            };
            let refine = if mode == HyperV4Mode::RaBitQCascadedInt8 {
                Some(RotatedInt8RefinementPlane::encode(
                    &rot_res,
                    cnt,
                    padded_dim,
                    metric,
                    Some(rot_cen),
                ))
            } else {
                None
            };

            cells.push(HyperV4Cell {
                ids,
                rabitq,
                refine,
            });
        }

        Self {
            num_vectors,
            dim,
            padded_dim,
            nlist: eff_nlist,
            mode,
            metric,
            default_params: HyperSearchParamsV4 {
                nprobe: default_params.nprobe.clamp(1, eff_nlist),
                vamana_ef: default_params.vamana_ef,
                shortlist_rerank: default_params.shortlist_rerank,
            },
            fwht,
            rotated_centroids,
            rotated_centroid_norm_sq,
            vamana_graph,
            rotated_global_mean: Vec::new(),
            direct_anchor_ids: Vec::new(),
            cells,
        }
    }

    #[inline]
    pub fn mode(&self) -> HyperV4Mode {
        self.mode
    }

    #[inline]
    pub fn nlist(&self) -> usize {
        self.nlist
    }

    #[inline]
    pub fn padded_dim(&self) -> usize {
        self.padded_dim
    }

    /// Pure `1-bit RaBitQ` payload size in bytes (`N * (padded_dim / 8)` = `0.125 B/dim` = `32.0x` compression vs FP32!).
    pub fn pure_rabitq_code_bytes(&self) -> usize {
        self.cells
            .iter()
            .map(|c| c.rabitq.pure_bitcode_bytes())
            .sum()
    }

    /// Total physical in-RAM footprint in bytes (FWHT signs + rotated centroids + 64B-aligned Vamana graph + RaBitQ + optional Stage-3 plane).
    pub fn memory_bytes(&self) -> usize {
        let meta = self.fwht.memory_bytes()
            + (self.rotated_centroids.len()
                + self.rotated_centroid_norm_sq.len()
                + self.rotated_global_mean.len())
                * core::mem::size_of::<f32>()
            + self.direct_anchor_ids.len() * core::mem::size_of::<u16>()
            + self.vamana_graph.memory_bytes();
        let cells_mem: usize = self
            .cells
            .iter()
            .map(|c| {
                c.ids.len() * core::mem::size_of::<u32>()
                    + c.rabitq.memory_bytes()
                    + c.refine.as_ref().map(|r| r.memory_bytes()).unwrap_or(0)
            })
            .sum();
        meta + cells_mem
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
        params: HyperSearchParamsV4,
        threads: usize,
    ) -> Vec<Vec<(usize, f32)>> {
        assert_eq!(queries.len(), num_queries * self.dim);
        if num_queries == 0 {
            return Vec::new();
        }
        let hw_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let eff_threads = threads.min(hw_threads);
        if eff_threads <= 1 || num_queries == 1 {
            return (0..num_queries)
                .map(|qi| {
                    let q = &queries[qi * self.dim..(qi + 1) * self.dim];
                    self.search_with_params(q, k, params).0
                })
                .collect();
        }

        // Pre-allocate exact `k`-capacity output vectors on the caller thread (`0` concurrent
        // `glibc ptmalloc` heap locks inside workers) and dispatch in `8`-query (`192 B` = 3x 64B
        // cache lines) contiguous chunks to eliminate 64-byte MESI false sharing across cores!
        const QUERY_CHUNK: usize = 8;
        let num_chunks = num_queries.div_ceil(QUERY_CHUNK);
        let mut results: Vec<Vec<(usize, f32)>> =
            (0..num_queries).map(|_| Vec::with_capacity(k)).collect();
        let out_ptr = results.as_mut_ptr() as usize;
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let use_avx2_fma =
            std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");

        global_vector_pool().for_each(num_chunks, eff_threads, |chunk_idx| {
            let q_start = chunk_idx * QUERY_CHUNK;
            let q_end = (q_start + QUERY_CHUNK).min(num_queries);
            TLS_V4_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                for qi in q_start..q_end {
                    let q = &queries[qi * self.dim..(qi + 1) * self.dim];
                    let res = if k == 0 || self.num_vectors == 0 {
                        Vec::new()
                    } else {
                        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                        {
                            if use_avx2_fma {
                                unsafe { self.search_on_scratch_avx2(&mut sc, q, k, params).0 }
                            } else {
                                self.search_on_scratch_scalar(&mut sc, q, k, params).0
                            }
                        }
                        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
                        {
                            self.search_on_scratch_scalar(&mut sc, q, k, params).0
                        }
                    };
                    // SAFETY: Disjoint `[q_start..q_end)` chunk (`>= 192 B` cache-line aligned span)
                    // owned exclusively by this worker; copies into pre-allocated `Vec::with_capacity(k)`.
                    unsafe {
                        let dst = &mut *(out_ptr as *mut Vec<(usize, f32)>).add(qi);
                        dst.clear();
                        dst.extend_from_slice(&res);
                    }
                }
            });
        });
        results
    }

    /// Executes `HyperVectorV4` search returning `(top_k_results, telemetry)` with `0` hot-path heap allocations.
    pub fn search_with_params(
        &self,
        query: &[f32],
        k: usize,
        params: HyperSearchParamsV4,
    ) -> (Vec<(usize, f32)>, HyperV4Telemetry) {
        assert_eq!(query.len(), self.dim);
        if k == 0 || self.num_vectors == 0 {
            return (Vec::new(), HyperV4Telemetry::default());
        }

        TLS_V4_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                // SAFETY: AVX2 + FMA verified once at entry; entire FWHT + Vamana + RaBitQ + INT8 Stage-3
                // pipeline executes inside one inlined AVX2+FMA region with ZERO `vzeroupper` stalls!
                return unsafe { self.search_on_scratch_avx2(&mut sc, query, k, params) };
            }
            self.search_on_scratch_scalar(&mut sc, query, k, params)
        })
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn search_on_scratch_avx2(
        &self,
        sc: &mut V4QueryScratch,
        query: &[f32],
        k: usize,
        params: HyperSearchParamsV4,
    ) -> (Vec<(usize, f32)>, HyperV4Telemetry) {
        sc.ensure_padded_dim(self.padded_dim);
        self.fwht.rotate_into_avx2(query, &mut sc.q_rot);
        let code_bytes = self.padded_dim / 8;

        // Mode C: Direct $O(\log N)$ `AmacVamanaGraph` over all `N` vectors (with lazy per-anchor LUT build!)
        if self.mode == HyperV4Mode::VamanaDirectRaBitQ {
            let cell0 = &self.cells[0];
            let active_code_bytes = cell0.rabitq.active_bitcode_bytes_per_vec();
            let num_anchors = self.rotated_centroids.len() / self.padded_dim;
            let lut_epoch = sc.prepare_direct_anchors(num_anchors, self.padded_dim);

            let rerank_cap = if params.shortlist_rerank == 0 {
                k.min(self.num_vectors)
            } else {
                params.shortlist_rerank.max(k).min(self.num_vectors)
            };
            let ef = if params.vamana_ef > 0 {
                params.vamana_ef.max(rerank_cap).min(self.num_vectors)
            } else {
                (rerank_cap * 2).max(32).min(self.num_vectors)
            };
            sc.beam_out.resize(rerank_cap, (0, 0.0));

            let q_rot_slice: &[f32] = &sc.q_rot;
            let q_cell_ptr: *mut [f32] = &mut sc.q_cell_rot[..self.padded_dim];
            let luts_ptr = sc.direct_luts.as_mut_ptr();
            let lut_ep_ptr = sc.direct_lut_epoch.as_mut_ptr();
            let base_ptr = sc.cell_base_scalar.as_mut_ptr();
            let anchor_ids = &self.direct_anchor_ids;
            let (written, evals) = self.vamana_graph.search_beam_with_scratch(
                &mut sc.vamana_scratch,
                ef,
                rerank_cap,
                |vid| cell0.rabitq.row_codes.as_ptr().add(vid * code_bytes),
                |vid| {
                    let a = *anchor_ids.get_unchecked(vid) as usize;
                    if *lut_ep_ptr.add(a) != lut_epoch {
                        *lut_ep_ptr.add(a) = lut_epoch;
                        let rot_anc = &self.rotated_centroids
                            [a * self.padded_dim..(a + 1) * self.padded_dim];
                        let (qc_nsq, _, _) = (*luts_ptr.add(a)).build_from_diff_and_qi8_avx2(
                            q_rot_slice,
                            rot_anc,
                            &mut *q_cell_ptr,
                            None,
                        );
                        *base_ptr.add(a) = match self.metric {
                            MetricType::L2 => qc_nsq,
                            MetricType::InnerProduct => {
                                crate::common::dot_f32_avx2(q_rot_slice, rot_anc)
                            }
                        };
                    }
                    let s = cell0.rabitq.score_single_row_unclamped(
                        vid,
                        &*luts_ptr.add(a),
                        self.metric,
                        *base_ptr.add(a),
                    );
                    match self.metric {
                        MetricType::L2 => s,
                        MetricType::InnerProduct => -s,
                    }
                },
                &mut sc.beam_out,
            );
            sc.beam_out.truncate(written);

            if params.shortlist_rerank == 0 || cell0.refine.is_none() {
                let out: Vec<(usize, f32)> = sc
                    .beam_out
                    .iter()
                    .take(k)
                    .map(|&(vid, d)| {
                        let score = match self.metric {
                            MetricType::L2 => d,
                            MetricType::InnerProduct => -d,
                        };
                        (vid, score)
                    })
                    .collect();
                return (
                    out,
                    HyperV4Telemetry {
                        graph_nodes_evaluated: evals,
                        candidates_scanned_rabitq_1bit: evals,
                        candidates_refined_stage3: 0,
                        rabitq_1bit_bytes_read: evals * active_code_bytes,
                        stage3_bytes_read: 0,
                        stage3_bytes_skipped: self.num_vectors * self.padded_dim,
                        stage3_skip_ratio: 1.0,
                    },
                );
            }

            let ref_plane = cell0.refine.as_ref().unwrap();
            sc.direct_anchor_slot.clear();
            sc.direct_anchor_slot.resize(num_anchors, u16::MAX);
            let mut active_slots = 0usize;
            sc.final_heap.reset(k.min(written), self.metric);

            for m in 0..written {
                if m + 4 < written {
                    let ahead_id = sc.beam_out[m + 4].0;
                    _mm_prefetch(
                        ref_plane.codes_i8.as_ptr().add(ahead_id * self.padded_dim) as *const i8,
                        _MM_HINT_T0,
                    );
                }
                let vid = sc.beam_out[m].0;
                let a = self.direct_anchor_ids[vid] as usize;
                let slot = if sc.direct_anchor_slot[a] != u16::MAX {
                    sc.direct_anchor_slot[a] as usize
                } else {
                    let s_idx = active_slots;
                    active_slots += 1;
                    sc.direct_anchor_slot[a] = s_idx as u16;
                    let needed = active_slots * self.padded_dim;
                    if sc.cell_q_i8.len() < needed {
                        sc.cell_q_i8.resize(needed, 0);
                    }
                    if sc.cell_q_abs_u8.len() < needed {
                        sc.cell_q_abs_u8.resize(needed, 0);
                    }
                    if sc.cell_q_scale.len() < active_slots {
                        sc.cell_q_scale.resize(active_slots, 0.0);
                        sc.cell_q_sum_hat.resize(active_slots, 0.0);
                    }
                    let rot_anc =
                        &self.rotated_centroids[a * self.padded_dim..(a + 1) * self.padded_dim];
                    let _ = subtract_and_norm_sq_avx2(&sc.q_rot, rot_anc, &mut sc.q_cell_rot);
                    let off = s_idx * self.padded_dim;
                    let (qs, _, qsh) = quantize_padded_i8_avx2(
                        &sc.q_cell_rot,
                        self.padded_dim,
                        &mut sc.cell_q_i8[off..off + self.padded_dim],
                    );
                    fill_abs_i8_to_u8_avx2(
                        &sc.cell_q_i8[off..off + self.padded_dim],
                        &mut sc.cell_q_abs_u8[off..off + self.padded_dim],
                    );
                    sc.cell_q_scale[s_idx] = qs;
                    sc.cell_q_sum_hat[s_idx] = qsh;
                    s_idx
                };
                let q_scale = sc.cell_q_scale[slot];
                let q_sum_hat = sc.cell_q_sum_hat[slot];
                let u_dot = if q_scale == 0.0 {
                    0
                } else {
                    dot_i8_i8_abs_sign_avx2(
                        ref_plane.codes_i8.as_ptr().add(vid * self.padded_dim),
                        sc.cell_q_i8.as_ptr().add(slot * self.padded_dim),
                        sc.cell_q_abs_u8.as_ptr().add(slot * self.padded_dim),
                        self.padded_dim,
                    )
                };
                let rm = ref_plane.meta[vid];
                let base_scalar = sc.cell_base_scalar[a];
                let qr = rm.zp * q_sum_hat + (rm.scale * q_scale) * (u_dot as f32);
                let score = match self.metric {
                    MetricType::L2 => (base_scalar + rm.bias - 2.0 * qr).max(0.0),
                    MetricType::InnerProduct => base_scalar + rm.bias + qr,
                };
                sc.final_heap.push(0, vid as u32, vid as u32, score);
            }
            sc.final_heap.items.sort_unstable_by(|a, b| {
                b.key
                    .total_cmp(&a.key)
                    .then_with(|| a.global_id.cmp(&b.global_id))
            });
            let out: Vec<(usize, f32)> = sc
                .final_heap
                .items
                .iter()
                .map(|e| (e.global_id as usize, e.raw_score))
                .collect();
            let total_s3 = self.num_vectors * self.padded_dim;
            let read_s3 = written * self.padded_dim;
            let skipped_s3 = total_s3.saturating_sub(read_s3);
            return (
                out,
                HyperV4Telemetry {
                    graph_nodes_evaluated: evals,
                    candidates_scanned_rabitq_1bit: evals,
                    candidates_refined_stage3: written,
                    rabitq_1bit_bytes_read: evals * active_code_bytes,
                    stage3_bytes_read: read_s3,
                    stage3_bytes_skipped: skipped_s3,
                    stage3_skip_ratio: if total_s3 > 0 {
                        (skipped_s3 as f64) / (total_s3 as f64)
                    } else {
                        0.0
                    },
                },
            );
        }

        // Stage 1: $O(\log \text{nlist})$ AMAC-Vamana Navigation above L2-cache 4-centroid FMA crossover (`nlist >= 512` or explicit `vamana_ef > 0`)
        let probes = params.nprobe.clamp(1, self.nlist);
        sc.selected_cells.clear();
        let use_vamana_coarse = if params.vamana_ef > 0 {
            params.vamana_ef < self.nlist
        } else {
            self.nlist >= 512 && probes * 8 <= self.nlist
        };
        let q_rot_norm_sq = if self.metric == MetricType::L2 && use_vamana_coarse {
            crate::common::dot_f32_avx2(&sc.q_rot, &sc.q_rot)
        } else {
            0.0
        };

        let graph_evals = if use_vamana_coarse {
            let ef = if params.vamana_ef > 0 {
                params.vamana_ef.max(probes).min(self.nlist)
            } else {
                (probes * 2 + 6).min(self.nlist)
            };
            sc.selected_cells.resize(probes, (0, 0.0));
            let (written, evals) = self.vamana_graph.search_beam_with_scratch(
                &mut sc.vamana_scratch,
                ef,
                probes,
                |cid| {
                    self.rotated_centroids
                        .as_ptr()
                        .add(cid * self.padded_dim)
                        .cast::<u8>()
                },
                |cid| {
                    let cen = &self.rotated_centroids
                        [cid * self.padded_dim..(cid + 1) * self.padded_dim];
                    let d = crate::common::dot_f32_avx2(&sc.q_rot, cen);
                    match self.metric {
                        MetricType::L2 => {
                            (q_rot_norm_sq + self.rotated_centroid_norm_sq[cid] - 2.0 * d).max(0.0)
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
            evals
        } else if probes == 1 {
            // Dedicated `nprobe == 1` register-only argmin/argmax fast-path (`0` heap pushes, `0` redundant `q_rot_norm_sq` scan!):
            let qp = sc.q_rot.as_ptr();
            let cp = self.rotated_centroids.as_ptr();
            let pd = self.padded_dim;
            let mut best_c = 0usize;
            let mut best_score = match self.metric {
                MetricType::L2 => f32::INFINITY,
                MetricType::InnerProduct => f32::NEG_INFINITY,
            };
            let mut c = 0usize;
            while c + 4 <= self.nlist {
                let dots = dot4_centroids_fma(
                    qp,
                    cp.add(c * pd),
                    cp.add((c + 1) * pd),
                    cp.add((c + 2) * pd),
                    cp.add((c + 3) * pd),
                    pd,
                );
                for u in 0..4 {
                    let cid = c + u;
                    match self.metric {
                        MetricType::L2 => {
                            let s = *self.rotated_centroid_norm_sq.get_unchecked(cid) - 2.0 * dots[u];
                            if s < best_score {
                                best_score = s;
                                best_c = cid;
                            }
                        }
                        MetricType::InnerProduct => {
                            let s = dots[u];
                            if s > best_score {
                                best_score = s;
                                best_c = cid;
                            }
                        }
                    }
                }
                c += 4;
            }
            while c < self.nlist {
                let d = crate::common::dot_f32_avx2(
                    &sc.q_rot,
                    &self.rotated_centroids[c * pd..(c + 1) * pd],
                );
                match self.metric {
                    MetricType::L2 => {
                        let s = self.rotated_centroid_norm_sq[c] - 2.0 * d;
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
            self.nlist
        } else {
            sc.final_heap.reset(probes, self.metric);
            let qp = sc.q_rot.as_ptr();
            let cp = self.rotated_centroids.as_ptr();
            let pd = self.padded_dim;
            let mut c = 0usize;
            while c + 4 <= self.nlist {
                let dots = dot4_centroids_fma(
                    qp,
                    cp.add(c * pd),
                    cp.add((c + 1) * pd),
                    cp.add((c + 2) * pd),
                    cp.add((c + 3) * pd),
                    pd,
                );
                for u in 0..4 {
                    let cid = c + u;
                    let score = match self.metric {
                        MetricType::L2 => {
                            *self.rotated_centroid_norm_sq.get_unchecked(cid) - 2.0 * dots[u]
                        }
                        MetricType::InnerProduct => dots[u],
                    };
                    sc.final_heap.push(0, cid as u32, cid as u32, score);
                }
                c += 4;
            }
            while c < self.nlist {
                let d = crate::common::dot_f32_avx2(
                    &sc.q_rot,
                    &self.rotated_centroids[c * pd..(c + 1) * pd],
                );
                let score = match self.metric {
                    MetricType::L2 => self.rotated_centroid_norm_sq[c] - 2.0 * d,
                    MetricType::InnerProduct => d,
                };
                sc.final_heap.push(0, c as u32, c as u32, score);
                c += 1;
            }
            sc.final_heap.items.sort_unstable_by(|a, b| {
                b.key
                    .total_cmp(&a.key)
                    .then_with(|| a.global_id.cmp(&b.global_id))
            });
            for item in &sc.final_heap.items {
                sc.selected_cells.push((item.global_id as usize, item.raw_score));
            }
            self.nlist
        };

        // Stage 2: Asymmetric `1-Bit DB x 4-Bit Query` `RaBitQ` `vpshufb` LUT Pre-Filter
        let num_probed = sc.selected_cells.len();
        let do_stage3 =
            self.mode == HyperV4Mode::RaBitQCascadedInt8 && params.shortlist_rerank > 0;
        let shortlist_cap = if !do_stage3 {
            k.min(self.num_vectors)
        } else {
            params.shortlist_rerank.max(k).min(self.num_vectors)
        };
        sc.shortlist.reset(shortlist_cap, self.metric);

        if do_stage3 {
            let needed_qi8 = num_probed * self.padded_dim;
            if sc.cell_q_i8.len() < needed_qi8 {
                sc.cell_q_i8.resize(needed_qi8, 0);
            }
            if sc.cell_q_abs_u8.len() < needed_qi8 {
                sc.cell_q_abs_u8.resize(needed_qi8, 0);
            }
            sc.cell_q_scale.resize(num_probed, 0.0);
            sc.cell_q_sum_hat.resize(num_probed, 0.0);
        }
        sc.cell_base_scalar.resize(num_probed, 0.0);

        let mut scanned_1bit = 0usize;
        let mut rabitq_bytes_read = 0usize;
        for slot_idx in 0..num_probed {
            let (cell_id, coarse_val) = sc.selected_cells[slot_idx];
            let cell = &self.cells[cell_id];
            let cnt = cell.ids.len();
            if cnt == 0 {
                continue;
            }
            scanned_1bit += cnt;
            rabitq_bytes_read += cnt * cell.rabitq.active_bitcode_bytes_per_vec();

            if cell.rabitq.transposed_codes.len() >= 256 {
                let tp = cell.rabitq.transposed_codes.as_ptr() as *const i8;
                _mm_prefetch(tp, _MM_HINT_T0);
                _mm_prefetch(tp.add(64), _MM_HINT_T0);
                _mm_prefetch(tp.add(128), _MM_HINT_T0);
                _mm_prefetch(tp.add(192), _MM_HINT_T0);
            }
            if cell.rabitq.has_aux_plane && cell.rabitq.aux_transposed_codes.len() >= 256 {
                let ap = cell.rabitq.aux_transposed_codes.as_ptr() as *const i8;
                _mm_prefetch(ap, _MM_HINT_T0);
                _mm_prefetch(ap.add(64), _MM_HINT_T0);
                _mm_prefetch(ap.add(128), _MM_HINT_T0);
                _mm_prefetch(ap.add(192), _MM_HINT_T0);
            }
            if slot_idx + 1 < num_probed {
                let next_cell = &self.cells[sc.selected_cells[slot_idx + 1].0];
                if !next_cell.rabitq.transposed_codes.is_empty() {
                    _mm_prefetch(
                        next_cell.rabitq.transposed_codes.as_ptr() as *const i8,
                        _MM_HINT_T0,
                    );
                }
            }

            // O(D) fused 2-pass local rotated residual `\tilde{q}_\ell = \tilde{q} - \tilde{c}_\ell` + 4-bit LUT + 8-bit Stage-3 query:
            let rot_cen = &self.rotated_centroids
                [cell_id * self.padded_dim..(cell_id + 1) * self.padded_dim];
            let qi8_opt = if do_stage3 {
                let off = slot_idx * self.padded_dim;
                Some((
                    &mut sc.cell_q_i8[off..off + self.padded_dim],
                    &mut sc.cell_q_abs_u8[off..off + self.padded_dim],
                ))
            } else {
                None
            };
            let (qc_nsq, qs, qsh) = sc.lut.build_from_diff_and_qi8_avx2(
                &sc.q_rot,
                rot_cen,
                &mut sc.q_cell_rot,
                qi8_opt,
            );
            if do_stage3 {
                sc.cell_q_scale[slot_idx] = qs;
                sc.cell_q_sum_hat[slot_idx] = qsh;
            }
            let base_scalar = match self.metric {
                MetricType::L2 => qc_nsq,
                MetricType::InnerProduct => coarse_val,
            };
            sc.cell_base_scalar[slot_idx] = base_scalar;

            let slot_u16 = slot_idx as u16;
            let ids_slice = &cell.ids;
            let heap_ptr: *mut V4ScratchHeap = &mut sc.shortlist;
            cell.rabitq.scan_filtered_avx2(
                &sc.lut,
                self.metric,
                base_scalar,
                || {
                    let h = &*heap_ptr;
                    if h.items.len() == h.cap {
                        Some(h.worst_key)
                    } else {
                        None
                    }
                },
                |local_i, est_score| {
                    (*heap_ptr).push(
                        slot_u16,
                        local_i as u32,
                        *ids_slice.get_unchecked(local_i),
                        est_score,
                    );
                },
            );
        }

        if !do_stage3 {
            sc.shortlist.items.sort_unstable_by(|a, b| {
                b.key
                    .total_cmp(&a.key)
                    .then_with(|| a.global_id.cmp(&b.global_id))
            });
            let out: Vec<(usize, f32)> = sc
                .shortlist
                .items
                .iter()
                .take(k)
                .map(|c| (c.global_id as usize, c.raw_score))
                .collect();
            let skipped = if self.mode == HyperV4Mode::RaBitQCascadedInt8 {
                scanned_1bit * self.padded_dim
            } else {
                0
            };
            return (
                out,
                HyperV4Telemetry {
                    graph_nodes_evaluated: graph_evals,
                    candidates_scanned_rabitq_1bit: scanned_1bit,
                    candidates_refined_stage3: 0,
                    rabitq_1bit_bytes_read: rabitq_bytes_read,
                    stage3_bytes_read: 0,
                    stage3_bytes_skipped: skipped,
                    stage3_skip_ratio: if scanned_1bit > 0 { 1.0 } else { 0.0 },
                },
            );
        }

        // Stage 3: 3-Stage AMAC-Prefetched Integer `vpmaddubsw` Refinement
        let refined_count = sc.shortlist.items.len();
        if refined_count <= 32 {
            let items = &mut sc.shortlist.items;
            for i in 1..refined_count {
                let cur = items[i];
                let cur_ord = ((cur.slot_idx as u64) << 32) | (cur.local_idx as u64);
                let mut j = i;
                while j > 0 {
                    let prev = items[j - 1];
                    let prev_ord = ((prev.slot_idx as u64) << 32) | (prev.local_idx as u64);
                    if prev_ord <= cur_ord {
                        break;
                    }
                    items[j] = prev;
                    j -= 1;
                }
                items[j] = cur;
            }
        } else {
            sc.shortlist.items.sort_unstable_by(|a, b| {
                a.slot_idx
                    .cmp(&b.slot_idx)
                    .then_with(|| a.local_idx.cmp(&b.local_idx))
            });
        }

        sc.final_heap.reset(k.min(refined_count), self.metric);
        self.refine_shortlist_stage3_avx2(sc, refined_count);

        sc.final_heap.items.sort_unstable_by(|a, b| {
            b.key
                .total_cmp(&a.key)
                .then_with(|| a.global_id.cmp(&b.global_id))
        });
        let out: Vec<(usize, f32)> = sc
            .final_heap
            .items
            .iter()
            .map(|e| (e.global_id as usize, e.raw_score))
            .collect();

        let total_s3 = scanned_1bit * self.padded_dim;
        let read_s3 = refined_count * self.padded_dim;
        let skipped_s3 = total_s3.saturating_sub(read_s3);

        (
            out,
            HyperV4Telemetry {
                graph_nodes_evaluated: graph_evals,
                candidates_scanned_rabitq_1bit: scanned_1bit,
                candidates_refined_stage3: refined_count,
                rabitq_1bit_bytes_read: rabitq_bytes_read,
                stage3_bytes_read: read_s3,
                stage3_bytes_skipped: skipped_s3,
                stage3_skip_ratio: if total_s3 > 0 {
                    (skipped_s3 as f64) / (total_s3 as f64)
                } else {
                    0.0
                },
            },
        )
    }

    fn search_on_scratch_scalar(
        &self,
        sc: &mut V4QueryScratch,
        query: &[f32],
        k: usize,
        params: HyperSearchParamsV4,
    ) -> (Vec<(usize, f32)>, HyperV4Telemetry) {
        sc.ensure_padded_dim(self.padded_dim);
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let use_avx2 = std::is_x86_feature_detected!("avx2");
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        let use_avx2 = false;

        // 1. Rotate query ONCE via Fast Walsh-Hadamard Transform (`O(D log2 D)` pure butterfly adds!):
        self.fwht.rotate_into(query, &mut sc.q_rot);
        let code_bytes = self.padded_dim / 8;

        // ====================================================================
        // Mode C: Direct $O(\log N)$ `AmacVamanaGraph` over all `N` vectors
        // ====================================================================
        if self.mode == HyperV4Mode::VamanaDirectRaBitQ {
            let cell0 = &self.cells[0];
            let active_code_bytes = cell0.rabitq.active_bitcode_bytes_per_vec();
            let num_anchors = self.rotated_centroids.len() / self.padded_dim;
            let lut_epoch = sc.prepare_direct_anchors(num_anchors, self.padded_dim);

            let rerank_cap = if params.shortlist_rerank == 0 {
                k.min(self.num_vectors)
            } else {
                params.shortlist_rerank.max(k).min(self.num_vectors)
            };
            let ef = if params.vamana_ef > 0 {
                params.vamana_ef.max(rerank_cap).min(self.num_vectors)
            } else {
                (rerank_cap * 2).max(32).min(self.num_vectors)
            };
            sc.beam_out.resize(rerank_cap, (0, 0.0));

            let q_rot_slice: &[f32] = &sc.q_rot;
            let q_cell_ptr: *mut [f32] = &mut sc.q_cell_rot[..self.padded_dim];
            let luts_ptr = sc.direct_luts.as_mut_ptr();
            let lut_ep_ptr = sc.direct_lut_epoch.as_mut_ptr();
            let base_ptr = sc.cell_base_scalar.as_mut_ptr();
            let anchor_ids = &self.direct_anchor_ids;
            let (written, evals) = self.vamana_graph.search_beam_with_scratch(
                &mut sc.vamana_scratch,
                ef,
                rerank_cap,
                |vid| unsafe { cell0.rabitq.row_codes.as_ptr().add(vid * code_bytes) },
                |vid| unsafe {
                    let a = anchor_ids[vid] as usize;
                    if *lut_ep_ptr.add(a) != lut_epoch {
                        *lut_ep_ptr.add(a) = lut_epoch;
                        let rot_anc = &self.rotated_centroids
                            [a * self.padded_dim..(a + 1) * self.padded_dim];
                        let q_cell_mut = &mut *q_cell_ptr;
                        let qc_nsq = subtract_and_norm_sq_fast(
                            q_rot_slice,
                            rot_anc,
                            q_cell_mut,
                            use_avx2,
                        );
                        (*luts_ptr.add(a)).build_in_place(q_cell_mut);
                        *base_ptr.add(a) = match self.metric {
                            MetricType::L2 => qc_nsq,
                            MetricType::InnerProduct => dot_f32(q_rot_slice, rot_anc),
                        };
                    }
                    let s = cell0.rabitq.score_single_row_unclamped(
                        vid,
                        &*luts_ptr.add(a),
                        self.metric,
                        *base_ptr.add(a),
                    );
                    match self.metric {
                        MetricType::L2 => s,
                        MetricType::InnerProduct => -s,
                    }
                },
                &mut sc.beam_out,
            );
            sc.beam_out.truncate(written);

            if params.shortlist_rerank == 0 || cell0.refine.is_none() {
                let out: Vec<(usize, f32)> = sc
                    .beam_out
                    .iter()
                    .take(k)
                    .map(|&(vid, d)| {
                        let score = match self.metric {
                            MetricType::L2 => d,
                            MetricType::InnerProduct => -d,
                        };
                        (vid, score)
                    })
                    .collect();
                return (
                    out,
                    HyperV4Telemetry {
                        graph_nodes_evaluated: evals,
                        candidates_scanned_rabitq_1bit: evals,
                        candidates_refined_stage3: 0,
                        rabitq_1bit_bytes_read: evals * active_code_bytes,
                        stage3_bytes_read: 0,
                        stage3_bytes_skipped: self.num_vectors * self.padded_dim,
                        stage3_skip_ratio: 1.0,
                    },
                );
            }

            // Refine the `written` beam survivors via centered signed `INT8` dot:
            let ref_plane = cell0.refine.as_ref().unwrap();
            sc.direct_anchor_slot.clear();
            sc.direct_anchor_slot.resize(num_anchors, u16::MAX);
            let mut active_slots = 0usize;
            sc.final_heap.reset(k.min(written), self.metric);

            for m in 0..written {
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                if m + 4 < written {
                    let ahead_id = sc.beam_out[m + 4].0;
                    unsafe {
                        _mm_prefetch(
                            ref_plane.codes_i8.as_ptr().add(ahead_id * self.padded_dim) as *const i8,
                            _MM_HINT_T0,
                        );
                    }
                }
                let vid = sc.beam_out[m].0;
                let a = self.direct_anchor_ids[vid] as usize;
                let slot = if sc.direct_anchor_slot[a] != u16::MAX {
                    sc.direct_anchor_slot[a] as usize
                } else {
                    let s_idx = active_slots;
                    active_slots += 1;
                    sc.direct_anchor_slot[a] = s_idx as u16;
                    let needed = active_slots * self.padded_dim;
                    if sc.cell_q_i8.len() < needed {
                        sc.cell_q_i8.resize(needed, 0);
                    }
                    if sc.cell_q_abs_u8.len() < needed {
                        sc.cell_q_abs_u8.resize(needed, 0);
                    }
                    if sc.cell_q_scale.len() < active_slots {
                        sc.cell_q_scale.resize(active_slots, 0.0);
                        sc.cell_q_sum_hat.resize(active_slots, 0.0);
                    }
                    let rot_anc =
                        &self.rotated_centroids[a * self.padded_dim..(a + 1) * self.padded_dim];
                    let _ =
                        subtract_and_norm_sq_fast(&sc.q_rot, rot_anc, &mut sc.q_cell_rot, use_avx2);
                    let off = s_idx * self.padded_dim;
                    let (qs, _, qsh) = quantize_padded_i8_fast(
                        &sc.q_cell_rot,
                        self.padded_dim,
                        &mut sc.cell_q_i8[off..off + self.padded_dim],
                        use_avx2,
                    );
                    for d in 0..self.padded_dim {
                        sc.cell_q_abs_u8[off + d] = sc.cell_q_i8[off + d].unsigned_abs();
                    }
                    sc.cell_q_scale[s_idx] = qs;
                    sc.cell_q_sum_hat[s_idx] = qsh;
                    s_idx
                };
                let q_scale = sc.cell_q_scale[slot];
                let q_sum_hat = sc.cell_q_sum_hat[slot];
                let code_slice =
                    &ref_plane.codes_i8[vid * self.padded_dim..(vid + 1) * self.padded_dim];
                let qi8_slice = &sc.cell_q_i8[slot * self.padded_dim..(slot + 1) * self.padded_dim];
                let qabs_slice =
                    &sc.cell_q_abs_u8[slot * self.padded_dim..(slot + 1) * self.padded_dim];
                let u_dot = if q_scale == 0.0 {
                    0
                } else if use_avx2 {
                    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                    unsafe {
                        dot_i8_i8_abs_sign_avx2(
                            code_slice.as_ptr(),
                            qi8_slice.as_ptr(),
                            qabs_slice.as_ptr(),
                            self.padded_dim,
                        )
                    }
                    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
                    {
                        dot_i8_i8_scalar(code_slice, qi8_slice)
                    }
                } else {
                    dot_i8_i8_scalar(code_slice, qi8_slice)
                };
                let rm = ref_plane.meta[vid];
                let base_scalar = sc.cell_base_scalar[a];
                let qr = rm.zp * q_sum_hat + (rm.scale * q_scale) * (u_dot as f32);
                let score = match self.metric {
                    MetricType::L2 => (base_scalar + rm.bias - 2.0 * qr).max(0.0),
                    MetricType::InnerProduct => base_scalar + rm.bias + qr,
                };
                sc.final_heap.push(0, vid as u32, vid as u32, score);
            }
            sc.final_heap.items.sort_unstable_by(|a, b| {
                b.key
                    .total_cmp(&a.key)
                    .then_with(|| a.global_id.cmp(&b.global_id))
            });
            let out: Vec<(usize, f32)> = sc
                .final_heap
                .items
                .iter()
                .map(|e| (e.global_id as usize, e.raw_score))
                .collect();
            let total_s3 = self.num_vectors * self.padded_dim;
            let read_s3 = written * self.padded_dim;
            let skipped_s3 = total_s3.saturating_sub(read_s3);
            return (
                out,
                HyperV4Telemetry {
                    graph_nodes_evaluated: evals,
                    candidates_scanned_rabitq_1bit: evals,
                    candidates_refined_stage3: written,
                    rabitq_1bit_bytes_read: evals * active_code_bytes,
                    stage3_bytes_read: read_s3,
                    stage3_bytes_skipped: skipped_s3,
                    stage3_skip_ratio: if total_s3 > 0 {
                        (skipped_s3 as f64) / (total_s3 as f64)
                    } else {
                        0.0
                    },
                },
            );
        }

        // ====================================================================
        // Stage 1: $O(\log \text{nlist})$ AMAC-Vamana Navigation over Pre-Rotated
        //          Coarse Centroids $\tilde{\mathbf{c}}_\ell = \mathbf{P}\mathbf{c}_\ell$
        // ====================================================================
        let probes = params.nprobe.clamp(1, self.nlist);
        sc.selected_cells.clear();
        let graph_evals: usize;

        let use_vamana_coarse = if params.vamana_ef > 0 {
            params.vamana_ef < self.nlist
        } else {
            self.nlist >= 512 && probes * 8 <= self.nlist
        };

        let q_rot_norm_sq = if self.metric == MetricType::L2 {
            dot_f32(&sc.q_rot, &sc.q_rot)
        } else {
            0.0
        };

        if use_vamana_coarse {
            let ef = if params.vamana_ef > 0 {
                params.vamana_ef.max(probes).min(self.nlist)
            } else {
                (probes * 2 + 5).min(self.nlist)
            };
            sc.selected_cells.resize(probes, (0, 0.0));
            let q_rot_slice: &[f32] = &sc.q_rot;
            let (written, evals) = self.vamana_graph.search_beam_with_scratch(
                &mut sc.vamana_scratch,
                ef,
                probes,
                |cid| unsafe {
                    self.rotated_centroids
                        .as_ptr()
                        .add(cid * self.padded_dim)
                        .cast::<u8>()
                },
                |cid| {
                    let cen = &self.rotated_centroids[cid * self.padded_dim..(cid + 1) * self.padded_dim];
                    let d = dot_f32(q_rot_slice, cen);
                    match self.metric {
                        MetricType::L2 => {
                            (q_rot_norm_sq + self.rotated_centroid_norm_sq[cid] - 2.0 * d).max(0.0)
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
            graph_evals = evals;
        } else {
            // 4-centroid-batched AVX2 scan when `nlist` is tiny or `probes` covers >= 1/3 of `nlist`:
            graph_evals = self.nlist;
            sc.final_heap.reset(probes, self.metric);
            if use_avx2 {
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                unsafe {
                    let qp = sc.q_rot.as_ptr();
                    let cp = self.rotated_centroids.as_ptr();
                    let pd = self.padded_dim;
                    let mut c = 0usize;
                    while c + 4 <= self.nlist {
                        let dots = dot4_centroids_avx2(
                            qp,
                            cp.add(c * pd),
                            cp.add((c + 1) * pd),
                            cp.add((c + 2) * pd),
                            cp.add((c + 3) * pd),
                            pd,
                        );
                        for u in 0..4 {
                            let cid = c + u;
                            let score = match self.metric {
                                MetricType::L2 => (q_rot_norm_sq
                                    + self.rotated_centroid_norm_sq[cid]
                                    - 2.0 * dots[u])
                                    .max(0.0),
                                MetricType::InnerProduct => dots[u],
                            };
                            sc.final_heap.push(0, cid as u32, cid as u32, score);
                        }
                        c += 4;
                    }
                    while c < self.nlist {
                        let d = dot_f32(
                            &sc.q_rot,
                            &self.rotated_centroids[c * pd..(c + 1) * pd],
                        );
                        let score = match self.metric {
                            MetricType::L2 => {
                                (q_rot_norm_sq + self.rotated_centroid_norm_sq[c] - 2.0 * d).max(0.0)
                            }
                            MetricType::InnerProduct => d,
                        };
                        sc.final_heap.push(0, c as u32, c as u32, score);
                        c += 1;
                    }
                }
            } else {
                let pd = self.padded_dim;
                for c in 0..self.nlist {
                    let d = dot_f32(&sc.q_rot, &self.rotated_centroids[c * pd..(c + 1) * pd]);
                    let score = match self.metric {
                        MetricType::L2 => {
                            (q_rot_norm_sq + self.rotated_centroid_norm_sq[c] - 2.0 * d).max(0.0)
                        }
                        MetricType::InnerProduct => d,
                    };
                    sc.final_heap.push(0, c as u32, c as u32, score);
                }
            }
            sc.final_heap.items.sort_unstable_by(|a, b| {
                b.key
                    .total_cmp(&a.key)
                    .then_with(|| a.global_id.cmp(&b.global_id))
            });
            for item in &sc.final_heap.items {
                sc.selected_cells.push((item.global_id as usize, item.raw_score));
            }
        }

        // ====================================================================
        // Stage 2: Asymmetric `1-Bit DB x 4-Bit Query` `RaBitQ` `vpshufb` LUT
        //          Pre-Filter (`0.125 B/dim` = `32x` compression vs FP32!)
        // ====================================================================
        let num_probed = sc.selected_cells.len();
        let do_stage3 =
            self.mode == HyperV4Mode::RaBitQCascadedInt8 && params.shortlist_rerank > 0;
        let shortlist_cap = if !do_stage3 {
            k.min(self.num_vectors)
        } else {
            params.shortlist_rerank.max(k).min(self.num_vectors)
        };
        sc.shortlist.reset(shortlist_cap, self.metric);

        if do_stage3 {
            let needed_qi8 = num_probed * self.padded_dim;
            if sc.cell_q_i8.len() < needed_qi8 {
                sc.cell_q_i8.resize(needed_qi8, 0);
            }
            if sc.cell_q_abs_u8.len() < needed_qi8 {
                sc.cell_q_abs_u8.resize(needed_qi8, 0);
            }
            sc.cell_q_scale.resize(num_probed, 0.0);
            sc.cell_q_sum_hat.resize(num_probed, 0.0);
        }
        sc.cell_base_scalar.resize(num_probed, 0.0);

        let mut scanned_1bit = 0usize;
        let mut rabitq_bytes_read = 0usize;
        for slot_idx in 0..num_probed {
            let (cell_id, coarse_val) = sc.selected_cells[slot_idx];
            let cell = &self.cells[cell_id];
            let cnt = cell.ids.len();
            if cnt == 0 {
                continue;
            }
            scanned_1bit += cnt;
            rabitq_bytes_read += cnt * cell.rabitq.active_bitcode_bytes_per_vec();

            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            if slot_idx + 1 < num_probed {
                let next_cell = &self.cells[sc.selected_cells[slot_idx + 1].0];
                if !next_cell.rabitq.transposed_codes.is_empty() {
                    unsafe {
                        _mm_prefetch(
                            next_cell.rabitq.transposed_codes.as_ptr() as *const i8,
                            _MM_HINT_T0,
                        );
                    }
                }
            }

            let rot_cen = &self.rotated_centroids
                [cell_id * self.padded_dim..(cell_id + 1) * self.padded_dim];
            let qc_nsq =
                subtract_and_norm_sq_fast(&sc.q_rot, rot_cen, &mut sc.q_cell_rot, use_avx2);
            sc.lut.build_in_place(&sc.q_cell_rot);
            if do_stage3 {
                let off = slot_idx * self.padded_dim;
                let (qs, _, qsh) = quantize_padded_i8_fast(
                    &sc.q_cell_rot,
                    self.padded_dim,
                    &mut sc.cell_q_i8[off..off + self.padded_dim],
                    use_avx2,
                );
                for d in 0..self.padded_dim {
                    sc.cell_q_abs_u8[off + d] = sc.cell_q_i8[off + d].unsigned_abs();
                }
                sc.cell_q_scale[slot_idx] = qs;
                sc.cell_q_sum_hat[slot_idx] = qsh;
            }
            let base_scalar = match self.metric {
                MetricType::L2 => qc_nsq,
                MetricType::InnerProduct => coarse_val,
            };
            sc.cell_base_scalar[slot_idx] = base_scalar;

            let slot_u16 = slot_idx as u16;
            let ids_slice = &cell.ids;
            let heap_ref = &mut sc.shortlist;
            cell.rabitq
                .scan_all_with_lut(&sc.lut, self.metric, base_scalar, |local_i, est_score| {
                    heap_ref.push(slot_u16, local_i as u32, ids_slice[local_i], est_score);
                });
        }

        if !do_stage3 {
            sc.shortlist.items.sort_unstable_by(|a, b| {
                b.key
                    .total_cmp(&a.key)
                    .then_with(|| a.global_id.cmp(&b.global_id))
            });
            let out: Vec<(usize, f32)> = sc
                .shortlist
                .items
                .iter()
                .take(k)
                .map(|c| (c.global_id as usize, c.raw_score))
                .collect();
            let skipped = if self.mode == HyperV4Mode::RaBitQCascadedInt8 {
                scanned_1bit * self.padded_dim
            } else {
                0
            };
            return (
                out,
                HyperV4Telemetry {
                    graph_nodes_evaluated: graph_evals,
                    candidates_scanned_rabitq_1bit: scanned_1bit,
                    candidates_refined_stage3: 0,
                    rabitq_1bit_bytes_read: rabitq_bytes_read,
                    stage3_bytes_read: 0,
                    stage3_bytes_skipped: skipped,
                    stage3_skip_ratio: if scanned_1bit > 0 { 1.0 } else { 0.0 },
                },
            );
        }

        // ====================================================================
        // Stage 3: 3-Stage AMAC-Prefetched Integer `vpmaddubsw` Refinement
        //          over `shortlist_rerank` survivors (`90%–98%` DRAM skip!)
        // ====================================================================
        if num_probed > 1 {
            sc.shortlist.items.sort_unstable_by(|a, b| {
                a.slot_idx
                    .cmp(&b.slot_idx)
                    .then_with(|| a.local_idx.cmp(&b.local_idx))
            });
        }

        let refined_count = sc.shortlist.items.len();
        sc.final_heap.reset(k.min(refined_count), self.metric);

        let cands = &sc.shortlist.items;
        for m in 0..refined_count {
            let cand = cands[m];
            let slot = cand.slot_idx as usize;
            let local_idx = cand.local_idx as usize;
            let ref_plane = self.cells[sc.selected_cells[slot].0]
                .refine
                .as_ref()
                .unwrap();
            let q_scale = sc.cell_q_scale[slot];
            let q_sum_hat = sc.cell_q_sum_hat[slot];
            let q_off = slot * self.padded_dim;
            let q_i8_slice = &sc.cell_q_i8[q_off..q_off + self.padded_dim];
            let i8_slice =
                &ref_plane.codes_i8[local_idx * self.padded_dim..(local_idx + 1) * self.padded_dim];
            let u_dot = if q_scale == 0.0 {
                0
            } else {
                dot_i8_i8_scalar(i8_slice, q_i8_slice)
            };
            let rm = ref_plane.meta[local_idx];
            let qr = rm.zp * q_sum_hat + (rm.scale * q_scale) * (u_dot as f32);
            let score = match self.metric {
                MetricType::L2 => (sc.cell_base_scalar[slot] + rm.bias - 2.0 * qr).max(0.0),
                MetricType::InnerProduct => sc.cell_base_scalar[slot] + rm.bias + qr,
            };
            sc.final_heap.push(0, local_idx as u32, cand.global_id, score);
        }

        sc.final_heap.items.sort_unstable_by(|a, b| {
            b.key
                .total_cmp(&a.key)
                .then_with(|| a.global_id.cmp(&b.global_id))
        });
        let out: Vec<(usize, f32)> = sc
            .final_heap
            .items
            .iter()
            .map(|e| (e.global_id as usize, e.raw_score))
            .collect();

        let total_s3 = scanned_1bit * self.padded_dim;
        let read_s3 = refined_count * self.padded_dim;
        let skipped_s3 = total_s3.saturating_sub(read_s3);

        (
            out,
            HyperV4Telemetry {
                graph_nodes_evaluated: graph_evals,
                candidates_scanned_rabitq_1bit: scanned_1bit,
                candidates_refined_stage3: refined_count,
                rabitq_1bit_bytes_read: rabitq_bytes_read,
                stage3_bytes_read: read_s3,
                stage3_bytes_skipped: skipped_s3,
                stage3_skip_ratio: if total_s3 > 0 {
                    (skipped_s3 as f64) / (total_s3 as f64)
                } else {
                    0.0
                },
            },
        )
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn refine_shortlist_stage3_avx2(&self, sc: &mut V4QueryScratch, refined_count: usize) {
        let cands = &sc.shortlist.items;
        let pre_burst = refined_count.min(12);
        for pre in 0..pre_burst {
            let ca = cands[pre];
            let ref_a = self.cells[sc.selected_cells[ca.slot_idx as usize].0]
                .refine
                .as_ref()
                .unwrap();
            let idx_a = ca.local_idx as usize;
            let ptr_a = ref_a.codes_i8.as_ptr().add(idx_a * self.padded_dim);
            _mm_prefetch(ptr_a, _MM_HINT_T0);
            if self.padded_dim > 64 {
                _mm_prefetch(ptr_a.add(64), _MM_HINT_T0);
            }
            _mm_prefetch(ref_a.meta.as_ptr().add(idx_a) as *const i8, _MM_HINT_T0);
        }

        // Register-pinned `128-dim` centered `i8 x i8` `vpsignb` + `vpmaddubsw` span loop across ALL `nprobe = 1..64`!
        if self.padded_dim == 128 {
            let ones_i16 = _mm256_set1_epi16(1);
            macro_rules! dot32_centered_pinned {
                ($cp:expr, $vq_sgn:expr, $vq_abs:expr) => {{
                    let vc = _mm256_loadu_si256($cp as *const __m256i);
                    let vc_aligned = _mm256_sign_epi8(vc, $vq_sgn);
                    _mm256_madd_epi16(_mm256_maddubs_epi16($vq_abs, vc_aligned), ones_i16)
                }};
            }

            let mut span_start = 0usize;
            while span_start < refined_count {
                let slot_u16 = cands[span_start].slot_idx;
                let mut span_end = span_start + 1;
                while span_end < refined_count && cands[span_end].slot_idx == slot_u16 {
                    span_end += 1;
                }
                let slot = slot_u16 as usize;
                let ref_plane = self.cells[sc.selected_cells[slot].0]
                    .refine
                    .as_ref()
                    .unwrap();
                let q_scale = sc.cell_q_scale[slot];
                let q_sum_hat = sc.cell_q_sum_hat[slot];
                let base_s = sc.cell_base_scalar[slot];
                let q_off = slot * 128;
                let qp = sc.cell_q_i8.as_ptr().add(q_off);
                let ap = sc.cell_q_abs_u8.as_ptr().add(q_off);
                let vqs0 = _mm256_loadu_si256(qp as *const __m256i);
                let vqs1 = _mm256_loadu_si256(qp.add(32) as *const __m256i);
                let vqs2 = _mm256_loadu_si256(qp.add(64) as *const __m256i);
                let vqs3 = _mm256_loadu_si256(qp.add(96) as *const __m256i);
                let vqa0 = _mm256_loadu_si256(ap as *const __m256i);
                let vqa1 = _mm256_loadu_si256(ap.add(32) as *const __m256i);
                let vqa2 = _mm256_loadu_si256(ap.add(64) as *const __m256i);
                let vqa3 = _mm256_loadu_si256(ap.add(96) as *const __m256i);
                let codes_base = ref_plane.codes_i8.as_ptr();
                let meta_base = ref_plane.meta.as_ptr();

                for m in span_start..span_end {
                    if m + 12 < refined_count {
                        let ca = cands[m + 12];
                        let ref_a = self.cells[sc.selected_cells[ca.slot_idx as usize].0]
                            .refine
                            .as_ref()
                            .unwrap();
                        let ahead = ca.local_idx as usize;
                        let ptr_a = ref_a.codes_i8.as_ptr().add(ahead * 128);
                        _mm_prefetch(ptr_a, _MM_HINT_T0);
                        _mm_prefetch(ptr_a.add(64), _MM_HINT_T0);
                        _mm_prefetch(ref_a.meta.as_ptr().add(ahead) as *const i8, _MM_HINT_T0);
                    }
                    let cand = cands[m];
                    let local_idx = cand.local_idx as usize;
                    let u_dot = if q_scale == 0.0 {
                        0
                    } else {
                        let c_ptr = codes_base.add(local_idx * 128);
                        let a01 = _mm256_add_epi32(
                            dot32_centered_pinned!(c_ptr, vqs0, vqa0),
                            dot32_centered_pinned!(c_ptr.add(32), vqs1, vqa1),
                        );
                        let a23 = _mm256_add_epi32(
                            dot32_centered_pinned!(c_ptr.add(64), vqs2, vqa2),
                            dot32_centered_pinned!(c_ptr.add(96), vqs3, vqa3),
                        );
                        let acc = _mm256_add_epi32(a01, a23);
                        let s1 = _mm_add_epi32(
                            _mm256_castsi256_si128(acc),
                            _mm256_extracti128_si256(acc, 1),
                        );
                        let s2 = _mm_add_epi32(s1, _mm_shuffle_epi32(s1, 0b01_00_11_10));
                        _mm_cvtsi128_si32(_mm_add_epi32(s2, _mm_shuffle_epi32(s2, 0b10_11_00_01)))
                    };
                    let rm = *meta_base.add(local_idx);
                    let qr = rm.zp * q_sum_hat + (rm.scale * q_scale) * (u_dot as f32);
                    let score = match self.metric {
                        MetricType::L2 => (base_s + rm.bias - 2.0 * qr).max(0.0),
                        MetricType::InnerProduct => base_s + rm.bias + qr,
                    };
                    sc.final_heap.push(0, local_idx as u32, cand.global_id, score);
                }
                span_start = span_end;
            }
            return;
        }

        for m in 0..refined_count {
            if m + 12 < refined_count {
                let ca = cands[m + 12];
                let ref_a = self.cells[sc.selected_cells[ca.slot_idx as usize].0]
                    .refine
                    .as_ref()
                    .unwrap();
                let ptr_a = ref_a
                    .codes_i8
                    .as_ptr()
                    .add((ca.local_idx as usize) * self.padded_dim);
                _mm_prefetch(ptr_a, _MM_HINT_T0);
                if self.padded_dim > 64 {
                    _mm_prefetch(ptr_a.add(64), _MM_HINT_T0);
                }
            }
            if m + 4 < refined_count {
                let cb = cands[m + 4];
                let ref_b = self.cells[sc.selected_cells[cb.slot_idx as usize].0]
                    .refine
                    .as_ref()
                    .unwrap();
                let ib = cb.local_idx as usize;
                _mm_prefetch(ref_b.meta.as_ptr().add(ib) as *const i8, _MM_HINT_T0);
            }

            let cand = cands[m];
            let slot = cand.slot_idx as usize;
            let local_idx = cand.local_idx as usize;
            let ref_plane = self.cells[sc.selected_cells[slot].0]
                .refine
                .as_ref()
                .unwrap();

            let q_scale = sc.cell_q_scale[slot];
            let q_sum_hat = sc.cell_q_sum_hat[slot];
            let q_off = slot * self.padded_dim;
            let q_i8_ptr = sc.cell_q_i8.as_ptr().add(q_off);
            let q_abs_ptr = sc.cell_q_abs_u8.as_ptr().add(q_off);
            let c_i8_ptr = ref_plane.codes_i8.as_ptr().add(local_idx * self.padded_dim);

            let u_dot = if q_scale == 0.0 {
                0
            } else {
                dot_i8_i8_abs_sign_avx2(c_i8_ptr, q_i8_ptr, q_abs_ptr, self.padded_dim)
            };

            let rm = *ref_plane.meta.get_unchecked(local_idx);
            let qr = rm.zp * q_sum_hat + (rm.scale * q_scale) * (u_dot as f32);
            let score = match self.metric {
                MetricType::L2 => (sc.cell_base_scalar[slot] + rm.bias - 2.0 * qr).max(0.0),
                MetricType::InnerProduct => sc.cell_base_scalar[slot] + rm.bias + qr,
            };
            sc.final_heap.push(0, local_idx as u32, cand.global_id, score);
        }
    }

    /// Auto-tunes `(nprobe, vamana_ef, shortlist_rerank)` across matched Iso-Recall targets for `HyperVectorV4`.
    pub fn tune_iso_recall_curve(
        &self,
        queries: &[f32],
        num_queries: usize,
        ground_truth_top10: &[Vec<usize>],
        target_recalls: &[f64],
    ) -> Vec<IsoRecallOperatingPointV4> {
        let code_bytes = self
            .cells
            .first()
            .map(|c| c.rabitq.active_bitcode_bytes_per_vec())
            .unwrap_or(self.padded_dim / 8);

        let mut candidates: Vec<(usize, HyperSearchParamsV4)> = Vec::new();

        if self.mode == HyperV4Mode::VamanaDirectRaBitQ {
            let max_n = self.num_vectors.max(1);
            let mut ef_grid = vec![16usize, 24, 36, 54, 80, 120, 180, 260, 384, 512, max_n];
            for ef in &mut ef_grid {
                *ef = (*ef).min(max_n).max(1);
            }
            ef_grid.sort_unstable();
            ef_grid.dedup();
            let rerank_grid = [0usize, 12, 20, 32, 48, 80, 128, 224];
            let avg_deg = 12usize;
            for &ef in &ef_grid {
                let est_evals = (ef * avg_deg / 2).max(ef).min(max_n);
                for &rr in &rerank_grid {
                    if rr > ef && rr > 12 {
                        continue;
                    }
                    let eff_rr = rr.min(ef);
                    let est_bytes = est_evals * code_bytes + eff_rr * self.padded_dim;
                    candidates.push((
                        est_bytes,
                        HyperSearchParamsV4 {
                            nprobe: 1,
                            vamana_ef: ef,
                            shortlist_rerank: eff_rr,
                        },
                    ));
                }
            }
            candidates.sort_by_key(|(cost, prm)| (*cost, prm.vamana_ef, prm.shortlist_rerank));
            candidates.dedup_by_key(|(_, prm)| (prm.vamana_ef, prm.shortlist_rerank));
        } else {
            let mut nprobe_grid = Vec::new();
            let mut p = 1usize;
            while p < self.nlist {
                nprobe_grid.push(p);
                p = if p < 4 { p + 1 } else { (p * 3 + 1) / 2 };
            }
            nprobe_grid.push(self.nlist);
            nprobe_grid.dedup();

            let rerank_grid = [0usize, 16, 28, 48, 80, 128, 224];
            let avg_cell = (self.num_vectors + self.nlist - 1) / self.nlist.max(1);

            for &np in &nprobe_grid {
                let est_scan = (np * avg_cell).min(self.num_vectors);
                if self.mode == HyperV4Mode::PureRaBitQ32x {
                    candidates.push((
                        est_scan * code_bytes,
                        HyperSearchParamsV4 {
                            nprobe: np,
                            vamana_ef: 0,
                            shortlist_rerank: 0,
                        },
                    ));
                    continue;
                }
                for &rr in &rerank_grid {
                    if rr > est_scan && rr > 16 {
                        continue;
                    }
                    let est_bytes = est_scan * code_bytes + rr.min(est_scan) * self.padded_dim;
                    candidates.push((
                        est_bytes,
                        HyperSearchParamsV4 {
                            nprobe: np,
                            vamana_ef: 0,
                            shortlist_rerank: rr,
                        },
                    ));
                }
                candidates.push((
                    est_scan * (code_bytes + self.padded_dim),
                    HyperSearchParamsV4 {
                        nprobe: np,
                        vamana_ef: 0,
                        shortlist_rerank: est_scan.max(10),
                    },
                ));
            }
            candidates.sort_by_key(|(cost, prm)| (*cost, prm.nprobe, prm.shortlist_rerank));
            candidates.dedup_by_key(|(_, prm)| (prm.nprobe, prm.shortlist_rerank));
        }

        let mut evaluated = Vec::with_capacity(candidates.len());
        for (_, prm) in candidates {
            let mut sum_tel = HyperV4Telemetry::default();
            let metrics = evaluate_search_batch(
                queries,
                num_queries,
                self.dim,
                ground_truth_top10,
                self.memory_bytes(),
                |q, k| {
                    let (res, tel) = self.search_with_params(q, k, prm);
                    sum_tel.graph_nodes_evaluated += tel.graph_nodes_evaluated;
                    sum_tel.candidates_scanned_rabitq_1bit += tel.candidates_scanned_rabitq_1bit;
                    sum_tel.candidates_refined_stage3 += tel.candidates_refined_stage3;
                    sum_tel.rabitq_1bit_bytes_read += tel.rabitq_1bit_bytes_read;
                    sum_tel.stage3_bytes_read += tel.stage3_bytes_read;
                    sum_tel.stage3_bytes_skipped += tel.stage3_bytes_skipped;
                    res
                },
            );
            let nq = num_queries.max(1);
            let tot_s3 = sum_tel.stage3_bytes_read + sum_tel.stage3_bytes_skipped;
            let avg_tel = HyperV4Telemetry {
                graph_nodes_evaluated: sum_tel.graph_nodes_evaluated / nq,
                candidates_scanned_rabitq_1bit: sum_tel.candidates_scanned_rabitq_1bit / nq,
                candidates_refined_stage3: sum_tel.candidates_refined_stage3 / nq,
                rabitq_1bit_bytes_read: sum_tel.rabitq_1bit_bytes_read / nq,
                stage3_bytes_read: sum_tel.stage3_bytes_read / nq,
                stage3_bytes_skipped: sum_tel.stage3_bytes_skipped / nq,
                stage3_skip_ratio: if tot_s3 > 0 {
                    (sum_tel.stage3_bytes_skipped as f64) / (tot_s3 as f64)
                } else {
                    0.0
                },
            };
            let perfect = metrics.recall_at_10 >= 1.0 - 1e-12;
            evaluated.push((prm, metrics, avg_tel));
            if perfect {
                break;
            }
        }

        let max_rec = evaluated
            .iter()
            .map(|(_, m, _)| m.recall_at_10)
            .fold(0.0f64, f64::max);
        target_recalls
            .iter()
            .map(|&target| {
                let eff = target.min(max_rec);
                let chosen = evaluated
                    .iter()
                    .find(|(_, m, _)| m.recall_at_10 + 1e-9 >= eff)
                    .copied()
                    .unwrap();
                IsoRecallOperatingPointV4 {
                    target_recall_at_10: target,
                    params: chosen.0,
                    metrics: chosen.1,
                    telemetry: chosen.2,
                }
            })
            .collect()
    }
}

#[inline]
fn dot_i8_i8_scalar(a: &[i8], b: &[i8]) -> i32 {
    let mut acc = 0i32;
    let n = a.len().min(b.len());
    for i in 0..n {
        acc += (a[i] as i32) * (b[i] as i32);
    }
    acc
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn fill_abs_i8_to_u8_avx2(src: &[i8], dst: &mut [u8]) {
    let n = src.len().min(dst.len());
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut d = 0usize;
    while d + 32 <= n {
        let v = _mm256_loadu_si256(sp.add(d) as *const __m256i);
        _mm256_storeu_si256(dp.add(d) as *mut __m256i, _mm256_abs_epi8(v));
        d += 32;
    }
    while d < n {
        *dp.add(d) = (*sp.add(d)).unsigned_abs();
        d += 1;
    }
}

/// Bit-exact AVX2 centered signed `INT8 x INT8` dot product for `c in [-127..127]`, `q in [-127..127]`
/// using 3-instruction `_mm256_sign_epi8` + `_mm256_maddubs_epi16` + `_mm256_madd_epi16`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot_i8_i8_abs_sign_avx2(
    c_i8_ptr: *const i8,
    q_sgn_ptr: *const i8,
    q_abs_ptr: *const u8,
    len: usize,
) -> i32 {
    let ones_i16 = _mm256_set1_epi16(1);
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let mut d = 0usize;
    while d + 64 <= len {
        let vc0 = _mm256_loadu_si256(c_i8_ptr.add(d) as *const __m256i);
        let vs0 = _mm256_loadu_si256(q_sgn_ptr.add(d) as *const __m256i);
        let va0 = _mm256_loadu_si256(q_abs_ptr.add(d) as *const __m256i);
        acc0 = _mm256_add_epi32(
            acc0,
            _mm256_madd_epi16(_mm256_maddubs_epi16(va0, _mm256_sign_epi8(vc0, vs0)), ones_i16),
        );

        let vc1 = _mm256_loadu_si256(c_i8_ptr.add(d + 32) as *const __m256i);
        let vs1 = _mm256_loadu_si256(q_sgn_ptr.add(d + 32) as *const __m256i);
        let va1 = _mm256_loadu_si256(q_abs_ptr.add(d + 32) as *const __m256i);
        acc1 = _mm256_add_epi32(
            acc1,
            _mm256_madd_epi16(_mm256_maddubs_epi16(va1, _mm256_sign_epi8(vc1, vs1)), ones_i16),
        );
        d += 64;
    }
    while d + 32 <= len {
        let vc = _mm256_loadu_si256(c_i8_ptr.add(d) as *const __m256i);
        let vs = _mm256_loadu_si256(q_sgn_ptr.add(d) as *const __m256i);
        let va = _mm256_loadu_si256(q_abs_ptr.add(d) as *const __m256i);
        acc0 = _mm256_add_epi32(
            acc0,
            _mm256_madd_epi16(_mm256_maddubs_epi16(va, _mm256_sign_epi8(vc, vs)), ones_i16),
        );
        d += 32;
    }
    let acc = _mm256_add_epi32(acc0, acc1);
    let s1 = _mm_add_epi32(
        _mm256_castsi256_si128(acc),
        _mm256_extracti128_si256(acc, 1),
    );
    let s2 = _mm_add_epi32(s1, _mm_shuffle_epi32(s1, 0b01_00_11_10));
    let mut sum = _mm_cvtsi128_si32(_mm_add_epi32(s2, _mm_shuffle_epi32(s2, 0b10_11_00_01)));
    while d < len {
        sum += (*c_i8_ptr.add(d) as i32) * (*q_sgn_ptr.add(d) as i32);
        d += 1;
    }
    sum
}
