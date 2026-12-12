// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! $O(\log N)$ AMAC-Prefetched Compressed `Vamana / HNSW` Proximity Graph (`AmacVamanaGraph`).
//!
//! Supports both `MetricType::L2` (Delaunay/RNG Vamana `RobustPrune` from medoid + farthest landmarks)
//! and `MetricType::InnerProduct` (Maximum Inner Product Search `MIPS` outer-hull landmarks + angular/IP
//! diversity pruning so non-normalized high-norm hull centroids are reached in $O(\log N)$ hops!).

#[cfg(target_arch = "x86")]
use core::arch::x86::{_mm_prefetch, _MM_HINT_T0};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};

use std::cell::RefCell;

use crate::common::{dot_f32, l2_sq_f32, MetricType, SplitMix64};

/// Maximum out-degree stored inside a single 64-byte cache-line-aligned [`AlignedNeighborBlock`].
pub const VAMANA_MAX_DEGREE: usize = 15;
const NUM_ENTRY_SEEDS: usize = 8;

/// Exact 64-byte (`1` CPU cache line) neighbor list for a single Vamana graph vertex.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy)]
pub struct AlignedNeighborBlock {
    pub degree: u16,
    pub flags: u16,
    pub neighbors: [u32; VAMANA_MAX_DEGREE],
}

const _: () = assert!(core::mem::size_of::<AlignedNeighborBlock>() == 64);
const _: () = assert!(core::mem::align_of::<AlignedNeighborBlock>() == 64);

impl Default for AlignedNeighborBlock {
    #[inline]
    fn default() -> Self {
        Self {
            degree: 0,
            flags: 0,
            neighbors: [0u32; VAMANA_MAX_DEGREE],
        }
    }
}

impl AlignedNeighborBlock {
    #[inline(always)]
    pub fn as_slice(&self) -> &[u32] {
        &self.neighbors[..(self.degree as usize).min(VAMANA_MAX_DEGREE)]
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct BeamCandidate {
    pub id: u32,
    pub dist: f32,
    pub expanded: bool,
}

pub(crate) struct VamanaScratch {
    pub visited_epoch: Vec<u32>,
    pub cur_epoch: u32,
    pub beam: Vec<BeamCandidate>,
    pub unvisited_buf: [u32; VAMANA_MAX_DEGREE],
}

impl VamanaScratch {
    pub fn new() -> Self {
        Self {
            visited_epoch: Vec::new(),
            cur_epoch: 1,
            beam: Vec::with_capacity(128),
            unvisited_buf: [0u32; VAMANA_MAX_DEGREE],
        }
    }

    #[inline(always)]
    pub fn prepare(&mut self, num_nodes: usize, ef: usize) -> u32 {
        if self.visited_epoch.len() < num_nodes {
            self.visited_epoch.resize(num_nodes, 0);
        }
        self.cur_epoch = self.cur_epoch.wrapping_add(1);
        if self.cur_epoch == 0 {
            self.visited_epoch.fill(0);
            self.cur_epoch = 1;
        }
        self.beam.clear();
        if self.beam.capacity() < ef {
            self.beam.reserve(ef - self.beam.capacity());
        }
        self.cur_epoch
    }
}

thread_local! {
    static TLS_VAMANA_SCRATCH: RefCell<VamanaScratch> = RefCell::new(VamanaScratch::new());
}

/// Cache-line-aligned $O(\log N)$ Vamana proximity graph with 2-stage AMAC software prefetching.
#[derive(Debug, Clone)]
pub struct AmacVamanaGraph {
    num_nodes: usize,
    max_degree: usize,
    entry_seeds: [u32; NUM_ENTRY_SEEDS],
    num_seeds: usize,
    adj: Vec<AlignedNeighborBlock>,
}

impl AmacVamanaGraph {
    /// Builds a 2-pass L2 Vamana `RobustPrune` proximity graph over `num_nodes` `dim`-dim `f32` points.
    pub fn build(
        points: &[f32],
        num_nodes: usize,
        dim: usize,
        max_degree: usize,
        build_beam: usize,
        alpha: f32,
        seed: u64,
    ) -> Self {
        Self::build_for_metric(
            points,
            num_nodes,
            dim,
            MetricType::L2,
            max_degree,
            build_beam,
            alpha,
            seed,
        )
    }

    /// Metric-aware Vamana / MIPS proximity graph constructor:
    /// - `MetricType::L2`: Euclidean medoid + farthest-point seeds + DiskANN `RobustPrune`.
    /// - `MetricType::InnerProduct`: Outer norm-hull directional landmarks + MIPS cone-diversity
    ///   edges so non-normalized maximum-inner-product centroids on the convex hull are reached
    ///   reliably in $O(\log N)$ beam steps!
    #[allow(clippy::too_many_arguments)]
    pub fn build_for_metric(
        points: &[f32],
        num_nodes: usize,
        dim: usize,
        metric: MetricType,
        max_degree: usize,
        build_beam: usize,
        alpha: f32,
        seed: u64,
    ) -> Self {
        assert!(dim > 0);
        assert_eq!(points.len(), num_nodes * dim);
        let r_cap = max_degree.clamp(2, VAMANA_MAX_DEGREE);

        if num_nodes == 0 {
            return Self {
                num_nodes: 0,
                max_degree: r_cap,
                entry_seeds: [0; NUM_ENTRY_SEEDS],
                num_seeds: 0,
                adj: Vec::new(),
            };
        }
        if num_nodes == 1 {
            return Self {
                num_nodes: 1,
                max_degree: r_cap,
                entry_seeds: [0; NUM_ENTRY_SEEDS],
                num_seeds: 1,
                adj: vec![AlignedNeighborBlock::default(); 1],
            };
        }

        // Compute Xbox-Tree / Neyshabur-Srebro (D+1)-dimensional hemisphere lifting for MIPS:
        // `\hat{x}_i = [x_i, sqrt(M_max^2 - ||x_i||^2)]` so `||\hat{q} - \hat{x}_i||^2 = ||q||^2 + M_max^2 - 2 <q, x_i>`
        // is strictly monotone-equivalent to `-<q, x_i>` AND satisfies the exact Euclidean triangle inequality!
        let mut norm_sq = vec![0.0f32; num_nodes];
        let mut max_norm_sq = 0.0f32;
        if metric == MetricType::InnerProduct {
            for i in 0..num_nodes {
                let p = &points[i * dim..(i + 1) * dim];
                let n2 = dot_f32(p, p);
                norm_sq[i] = n2;
                if n2 > max_norm_sq {
                    max_norm_sq = n2;
                }
            }
        }
        let lift_dim = if metric == MetricType::InnerProduct {
            dim + 1
        } else {
            dim
        };
        let lifted_pts = if metric == MetricType::InnerProduct {
            let mut buf = vec![0.0f32; num_nodes * lift_dim];
            for i in 0..num_nodes {
                buf[i * lift_dim..i * lift_dim + dim]
                    .copy_from_slice(&points[i * dim..(i + 1) * dim]);
                buf[i * lift_dim + dim] = (max_norm_sq - norm_sq[i]).max(0.0).sqrt();
            }
            buf
        } else {
            Vec::new()
        };

        // 1. Entry seed selection:
        let target_seeds = if num_nodes <= 128 {
            3.min(num_nodes)
        } else {
            NUM_ENTRY_SEEDS.min(num_nodes)
        };
        let mut entry_seeds = [0u32; NUM_ENTRY_SEEDS];
        let mut num_seeds = 1usize;

        if metric == MetricType::InnerProduct {
            // Seed 0 = highest-norm equator node (`z_{D+1} = 0`); subsequent seeds = farthest equator poles in R^{D+1}!
            let mut best0 = 0usize;
            for i in 1..num_nodes {
                if norm_sq[i] > norm_sq[best0] {
                    best0 = i;
                }
            }
            entry_seeds[0] = best0 as u32;
            let mut min_landmark_d = vec![f32::INFINITY; num_nodes];
            for i in 0..num_nodes {
                min_landmark_d[i] = l2_sq_f32(
                    &lifted_pts[i * lift_dim..(i + 1) * lift_dim],
                    &lifted_pts[best0 * lift_dim..(best0 + 1) * lift_dim],
                );
            }
            let max_nsq = max_norm_sq.max(1e-12);
            while num_seeds < target_seeds {
                let mut best_pole = 0usize;
                let mut best_val = -1.0f32;
                for (i, &d) in min_landmark_d.iter().enumerate() {
                    if entry_seeds[..num_seeds].contains(&(i as u32)) {
                        continue;
                    }
                    // Favor well-separated poles near the MIPS equator (`norm_sq / max_nsq -> 1`):
                    let score = d * (0.4 + 0.6 * (norm_sq[i] / max_nsq));
                    if score > best_val {
                        best_val = score;
                        best_pole = i;
                    }
                }
                if best_val <= 1e-12 {
                    break;
                }
                entry_seeds[num_seeds] = best_pole as u32;
                num_seeds += 1;
                for i in 0..num_nodes {
                    let d = l2_sq_f32(
                        &lifted_pts[i * lift_dim..(i + 1) * lift_dim],
                        &lifted_pts[best_pole * lift_dim..(best_pole + 1) * lift_dim],
                    );
                    if d < min_landmark_d[i] {
                        min_landmark_d[i] = d;
                    }
                }
            }
        } else {
            let mut center = vec![0.0f64; dim];
            for i in 0..num_nodes {
                let p = &points[i * dim..(i + 1) * dim];
                for d in 0..dim {
                    center[d] += p[d] as f64;
                }
            }
            let inv_n = 1.0 / (num_nodes as f64);
            let center_f32: Vec<f32> = center.into_iter().map(|v| (v * inv_n) as f32).collect();

            let mut medoid = 0usize;
            let mut best_med_d = f32::INFINITY;
            for i in 0..num_nodes {
                let d = l2_sq_f32(&points[i * dim..(i + 1) * dim], &center_f32);
                if d < best_med_d {
                    best_med_d = d;
                    medoid = i;
                }
            }
            entry_seeds[0] = medoid as u32;
            let mut min_landmark_d = vec![f32::INFINITY; num_nodes];
            for i in 0..num_nodes {
                min_landmark_d[i] = l2_sq_f32(
                    &points[i * dim..(i + 1) * dim],
                    &points[medoid * dim..(medoid + 1) * dim],
                );
            }
            while num_seeds < target_seeds {
                let mut farthest = 0usize;
                let mut max_d = -1.0f32;
                for (i, &d) in min_landmark_d.iter().enumerate() {
                    if d > max_d {
                        max_d = d;
                        farthest = i;
                    }
                }
                if max_d <= 1e-12 {
                    break;
                }
                entry_seeds[num_seeds] = farthest as u32;
                num_seeds += 1;
                for i in 0..num_nodes {
                    let d = l2_sq_f32(
                        &points[i * dim..(i + 1) * dim],
                        &points[farthest * dim..(farthest + 1) * dim],
                    );
                    if d < min_landmark_d[i] {
                        min_landmark_d[i] = d;
                    }
                }
            }
        }

        let mut adj = vec![AlignedNeighborBlock::default(); num_nodes];

        let prune_pts: &[f32] = if metric == MetricType::InnerProduct {
            &lifted_pts
        } else {
            points
        };
        let pdim = lift_dim;
        let hwy_slots: usize = if metric == MetricType::L2 {
            if r_cap >= 12 {
                3
            } else if r_cap >= 8 {
                2
            } else if r_cap >= 5 {
                1
            } else {
                0
            }
        } else if r_cap >= 8 {
            1
        } else {
            0
        };
        let back_hwy_slots: usize = if metric == MetricType::L2 {
            hwy_slots
        } else {
            0
        };

        // Exact all-pairs Vamana / lifted-MIPS graph construction for `num_nodes <= 1536` (e.g. coarse IVF centroids & medium direct graphs!):
        if num_nodes <= 1536 {
            let mut cands: Vec<(u32, f32)> = Vec::with_capacity(num_nodes);
            for u in 0..num_nodes {
                cands.clear();
                let pu = &prune_pts[u * pdim..(u + 1) * pdim];
                for v in 0..num_nodes {
                    if u != v {
                        let d = l2_sq_f32(pu, &prune_pts[v * pdim..(v + 1) * pdim]);
                        cands.push((v as u32, d));
                    }
                }
                Self::robust_prune_node(
                    u,
                    &mut cands,
                    prune_pts,
                    pdim,
                    r_cap,
                    alpha.max(1.15),
                    hwy_slots,
                    &mut adj[u],
                );
            }
            let snapshot = adj.clone();
            for u in 0..num_nodes {
                for &v_u32 in snapshot[u].as_slice() {
                    let v = v_u32 as usize;
                    Self::try_insert_back_edge(
                        v,
                        u as u32,
                        prune_pts,
                        pdim,
                        r_cap,
                        alpha.max(1.15),
                        back_hwy_slots,
                        &mut adj[v],
                    );
                }
            }
            return Self {
                num_nodes,
                max_degree: r_cap,
                entry_seeds,
                num_seeds,
                adj,
            };
        }

        // Large-graph 2-pass Vamana construction (`num_nodes > 384`):
        let mut rng = SplitMix64::new(seed ^ 0x7A4A_4A20_2026);
        let r_init = r_cap.min(num_nodes - 1);
        for u in 0..num_nodes {
            let mut deg = 0usize;
            let mut tries = 0usize;
            while deg < r_init && tries < r_init * 6 {
                tries += 1;
                let v = (rng.next_u64() as usize) % num_nodes;
                if v == u {
                    continue;
                }
                let v32 = v as u32;
                if !adj[u].neighbors[..deg].contains(&v32) {
                    adj[u].neighbors[deg] = v32;
                    deg += 1;
                }
            }
            adj[u].degree = deg as u16;
        }

        let mut graph = Self {
            num_nodes,
            max_degree: r_cap,
            entry_seeds,
            num_seeds,
            adj,
        };

        let ef_build = build_beam.max(r_cap * 6).max(80).min(num_nodes);
        let mut order: Vec<usize> = (0..num_nodes).collect();
        let mut visited_pool: Vec<(u32, f32)> = Vec::with_capacity(ef_build * 2 + r_cap + 4);
        let mut build_scratch = VamanaScratch::new();

        for pass_alpha in [1.0f32, alpha.max(1.25)] {
            for i in (1..num_nodes).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                order.swap(i, j);
            }
            for &u in &order {
                let pu = &prune_pts[u * pdim..(u + 1) * pdim];
                visited_pool.clear();
                let _ = graph.run_beam_on_scratch(
                    &mut build_scratch,
                    ef_build,
                    |id| prune_pts[id * pdim..].as_ptr() as *const u8,
                    |id| l2_sq_f32(pu, &prune_pts[id * pdim..(id + 1) * pdim]),
                    Some(&mut visited_pool),
                );
                for &old_nbr in graph.adj[u].as_slice() {
                    if old_nbr as usize != u && !visited_pool.iter().any(|&(id, _)| id == old_nbr) {
                        let d = l2_sq_f32(
                            pu,
                            &prune_pts[(old_nbr as usize) * pdim..((old_nbr as usize) + 1) * pdim],
                        );
                        visited_pool.push((old_nbr, d));
                    }
                }
                visited_pool.retain(|&(id, _)| id as usize != u);

                let mut new_blk = AlignedNeighborBlock::default();
                Self::robust_prune_node(
                    u,
                    &mut visited_pool,
                    prune_pts,
                    pdim,
                    r_cap,
                    pass_alpha,
                    hwy_slots,
                    &mut new_blk,
                );
                graph.adj[u] = new_blk;

                for &v_u32 in new_blk.as_slice() {
                    let v = v_u32 as usize;
                    Self::try_insert_back_edge(
                        v,
                        u as u32,
                        prune_pts,
                        pdim,
                        r_cap,
                        pass_alpha,
                        back_hwy_slots,
                        &mut graph.adj[v],
                    );
                }
            }
        }

        graph
    }

    #[allow(clippy::too_many_arguments)]
    fn robust_prune_node(
        u: usize,
        cands: &mut Vec<(u32, f32)>,
        points: &[f32],
        dim: usize,
        r_cap: usize,
        alpha: f32,
        r_hwy_budget: usize,
        out_blk: &mut AlignedNeighborBlock,
    ) {
        cands.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        cands.dedup_by_key(|x| x.0);

        let mut selected: [u32; VAMANA_MAX_DEGREE] = [0; VAMANA_MAX_DEGREE];
        let mut deg = 0usize;
        let r_hwy = r_hwy_budget.min(r_cap.saturating_sub(1));
        let r_local = r_cap.saturating_sub(r_hwy).max(1);
        let mut d_local_end = 0.0f32;

        // Step 1: Local DiskANN Delaunay neighborhood (`r_local` slots) for crisp intra-cluster convergence.
        for &(p_id, d_up) in cands.iter() {
            let p = p_id as usize;
            if p == u {
                continue;
            }
            let pp = &points[p * dim..(p + 1) * dim];
            let mut occluded = false;
            for &s_id in &selected[..deg] {
                let ps = &points[(s_id as usize) * dim..((s_id as usize) + 1) * dim];
                let d_sp = l2_sq_f32(ps, pp);
                if alpha * d_sp <= d_up {
                    occluded = true;
                    break;
                }
            }
            if !occluded {
                selected[deg] = p_id;
                d_local_end = d_up;
                deg += 1;
                if deg == r_local {
                    break;
                }
            }
        }

        // Step 2: Horizon-jumping small-world Voronoi highway bridges (`r_hwy` slots beyond `4 * d_local_end`)
        // so multi-cluster manifolds remain 100% globally connected in O(log N) hops without intra-cluster clique saturation!
        if deg < r_cap && !cands.is_empty() {
            let hwy_deg_start = deg;
            let horizon = (4.0f32 * d_local_end).max(1e-6);
            let mut hwy_start = cands.partition_point(|&(_, d)| d <= horizon);
            if hwy_start >= cands.len() {
                hwy_start = (cands.len() / 3).max(deg).min(cands.len());
            }
            for &(p_id, d_up) in &cands[hwy_start..] {
                let p = p_id as usize;
                if p == u || selected[..deg].contains(&p_id) {
                    continue;
                }
                let pp = &points[p * dim..(p + 1) * dim];
                let mut occluded = false;
                for &s_id in &selected[hwy_deg_start..deg] {
                    let ps = &points[(s_id as usize) * dim..((s_id as usize) + 1) * dim];
                    let d_sp = l2_sq_f32(ps, pp);
                    if alpha * d_sp <= d_up {
                        occluded = true;
                        break;
                    }
                }
                if !occluded {
                    selected[deg] = p_id;
                    deg += 1;
                    if deg == r_cap {
                        break;
                    }
                }
            }
        }

        // Step 3: Backfill any unused highway slots with remaining local Delaunay neighbors.
        if deg < r_cap {
            for &(p_id, d_up) in cands.iter() {
                let p = p_id as usize;
                if p == u || selected[..deg].contains(&p_id) {
                    continue;
                }
                let pp = &points[p * dim..(p + 1) * dim];
                let mut occluded = false;
                for &s_id in &selected[..deg] {
                    let ps = &points[(s_id as usize) * dim..((s_id as usize) + 1) * dim];
                    let d_sp = l2_sq_f32(ps, pp);
                    if alpha * d_sp <= d_up {
                        occluded = true;
                        break;
                    }
                }
                if !occluded {
                    selected[deg] = p_id;
                    deg += 1;
                    if deg == r_cap {
                        break;
                    }
                }
            }
        }

        let min_deg = 4.min(r_cap).min(cands.len());
        if deg < min_deg {
            for &(p_id, _) in cands.iter() {
                if p_id as usize != u && !selected[..deg].contains(&p_id) {
                    selected[deg] = p_id;
                    deg += 1;
                    if deg >= min_deg {
                        break;
                    }
                }
            }
        }

        out_blk.degree = deg as u16;
        out_blk.neighbors[..deg].copy_from_slice(&selected[..deg]);
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn try_insert_back_edge(
        v: usize,
        u_id: u32,
        points: &[f32],
        dim: usize,
        r_cap: usize,
        alpha: f32,
        back_hwy_slots: usize,
        blk_v: &mut AlignedNeighborBlock,
    ) {
        let cur_deg = blk_v.degree as usize;
        if blk_v.neighbors[..cur_deg].contains(&u_id) {
            return;
        }
        if cur_deg < r_cap {
            blk_v.neighbors[cur_deg] = u_id;
            blk_v.degree = (cur_deg + 1) as u16;
            return;
        }
        let pv = &points[v * dim..(v + 1) * dim];
        let mut cands = Vec::with_capacity(cur_deg + 1);
        for &nbr in &blk_v.neighbors[..cur_deg] {
            cands.push((
                nbr,
                l2_sq_f32(pv, &points[(nbr as usize) * dim..((nbr as usize) + 1) * dim]),
            ));
        }
        cands.push((
            u_id,
            l2_sq_f32(
                pv,
                &points[(u_id as usize) * dim..((u_id as usize) + 1) * dim],
            ),
        ));
        Self::robust_prune_node(v, &mut cands, points, dim, r_cap, alpha, back_hwy_slots, blk_v);
    }

    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    #[inline]
    pub fn max_degree(&self) -> usize {
        self.max_degree
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.adj.len() * core::mem::size_of::<AlignedNeighborBlock>()
    }

    /// Public beam search wrapper using TLS scratchpad.
    #[inline]
    pub fn search_beam_into<P, D>(
        &self,
        ef_search: usize,
        top_k: usize,
        payload_ptr_fn: P,
        dist_fn: D,
        out: &mut [(usize, f32)],
    ) -> (usize, usize)
    where
        P: Fn(usize) -> *const u8,
        D: FnMut(usize) -> f32,
    {
        if self.num_nodes == 0 || top_k == 0 || out.is_empty() {
            return (0, 0);
        }
        TLS_VAMANA_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            self.search_beam_with_scratch(&mut sc, ef_search, top_k, payload_ptr_fn, dist_fn, out)
        })
    }

    /// Direct zero-TLS-overhead beam search using caller-owned [`VamanaScratch`].
    #[inline(always)]
    pub(crate) fn search_beam_with_scratch<P, D>(
        &self,
        sc: &mut VamanaScratch,
        ef_search: usize,
        top_k: usize,
        payload_ptr_fn: P,
        dist_fn: D,
        out: &mut [(usize, f32)],
    ) -> (usize, usize)
    where
        P: Fn(usize) -> *const u8,
        D: FnMut(usize) -> f32,
    {
        if self.num_nodes == 0 || top_k == 0 || out.is_empty() {
            return (0, 0);
        }
        let eff_k = top_k.min(out.len()).min(self.num_nodes);
        let eff_ef = ef_search.max(eff_k).min(self.num_nodes);
        let evals = self.run_beam_on_scratch(sc, eff_ef, payload_ptr_fn, dist_fn, None);
        let n_out = eff_k.min(sc.beam.len());
        for i in 0..n_out {
            out[i] = (sc.beam[i].id as usize, sc.beam[i].dist);
        }
        (n_out, evals)
    }

    #[inline(always)]
    pub(crate) fn run_beam_on_scratch<P, D>(
        &self,
        sc: &mut VamanaScratch,
        ef_search: usize,
        payload_ptr_fn: P,
        mut dist_fn: D,
        mut visited_out: Option<&mut Vec<(u32, f32)>>,
    ) -> usize
    where
        P: Fn(usize) -> *const u8,
        D: FnMut(usize) -> f32,
    {
        let epoch = sc.prepare(self.num_nodes, ef_search);
        let mut evals = 0usize;

        for s_idx in 0..self.num_seeds {
            let sid = self.entry_seeds[s_idx] as usize;
            if sc.visited_epoch[sid] == epoch {
                continue;
            }
            sc.visited_epoch[sid] = epoch;
            let d = dist_fn(sid);
            evals += 1;
            if let Some(ref mut vo) = visited_out {
                vo.push((sid as u32, d));
            }
            insert_sorted_beam(
                &mut sc.beam,
                ef_search,
                BeamCandidate {
                    id: sid as u32,
                    dist: d,
                    expanded: false,
                },
            );
        }

        loop {
            let Some(best_pos) = sc.beam.iter().position(|c| !c.expanded) else {
                break;
            };
            sc.beam[best_pos].expanded = true;
            let u = sc.beam[best_pos].id as usize;
            let blk = unsafe { self.adj.get_unchecked(u) };
            let deg = (blk.degree as usize).min(VAMANA_MAX_DEGREE);

            let mut m = 0usize;
            for j in 0..deg {
                let v = blk.neighbors[j] as usize;
                let vp = unsafe { sc.visited_epoch.get_unchecked_mut(v) };
                if *vp != epoch {
                    *vp = epoch;
                    sc.unvisited_buf[m] = v as u32;
                    m += 1;
                }
            }
            if m == 0 {
                continue;
            }

            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            unsafe {
                for pre in 0..m.min(3) {
                    let pv = sc.unvisited_buf[pre] as usize;
                    _mm_prefetch(payload_ptr_fn(pv) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(self.adj.as_ptr().add(pv).cast::<i8>(), _MM_HINT_T0);
                }
            }

            for j in 0..m {
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                if j + 3 < m {
                    unsafe {
                        let ahead = sc.unvisited_buf[j + 3] as usize;
                        _mm_prefetch(payload_ptr_fn(ahead) as *const i8, _MM_HINT_T0);
                        _mm_prefetch(self.adj.as_ptr().add(ahead).cast::<i8>(), _MM_HINT_T0);
                    }
                }

                let v = sc.unvisited_buf[j] as usize;
                let d = dist_fn(v);
                evals += 1;
                if let Some(ref mut vo) = visited_out {
                    vo.push((v as u32, d));
                }
                if sc.beam.len() < ef_search || d < sc.beam[sc.beam.len() - 1].dist {
                    insert_sorted_beam(
                        &mut sc.beam,
                        ef_search,
                        BeamCandidate {
                            id: v as u32,
                            dist: d,
                            expanded: false,
                        },
                    );
                }
            }
        }

        evals
    }
}

#[inline(always)]
fn insert_sorted_beam(beam: &mut Vec<BeamCandidate>, cap: usize, cand: BeamCandidate) {
    let len = beam.len();
    if len == cap {
        let last = beam[len - 1];
        if cand.dist > last.dist || (cand.dist == last.dist && cand.id >= last.id) {
            return;
        }
    }
    let pos = beam
        .partition_point(|x| x.dist < cand.dist || (x.dist == cand.dist && x.id < cand.id));
    if len < cap {
        beam.insert(pos, cand);
    } else if pos < cap {
        beam.copy_within(pos..cap - 1, pos + 1);
        beam[pos] = cand;
    }
}
