// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Shared AVX2 distance kernels, deterministic k-means++ / Lloyd clustering,
//! bounded zero-allocation top-`k` selection, and Recall / Precision / QPS evaluation.

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use std::time::Instant;

/// Vector similarity / distance metric matching FAISS `MetricType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetricType {
    /// Squared Euclidean distance $\|q - x\|_2^2 = \sum_d (q_d - x_d)^2$ (smaller is better).
    L2,
    /// Inner product $\langle q, x \rangle = \sum_d q_d x_d$ (larger is better).
    InnerProduct,
}

impl MetricType {
    /// Converts a raw distance/similarity score into a monotonic key where **larger is always better**.
    #[inline(always)]
    pub fn to_rank_key(self, raw_score: f32) -> f32 {
        match self {
            Self::L2 => -raw_score,
            Self::InnerProduct => raw_score,
        }
    }
}

/// Deterministic `SplitMix64` PRNG for reproducible k-means++ seeding and benchmark datasets.
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform `f64` in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Uniform `f32` in `[-1.0, 1.0)`.
    #[inline]
    pub fn next_signed_f32(&mut self) -> f32 {
        (self.next_f64() * 2.0 - 1.0) as f32
    }
}

#[derive(Clone, Copy)]
struct HeapEntry {
    key: f32,
    raw_score: f32,
    id: usize,
}

/// Bounded top-`k` accumulator maintaining a min-heap over `rank_key` (root = worst of top-`k`)
/// so candidate rejection executes a single register comparison on 99%+ of scanned vectors.
pub struct TopKAccumulator {
    k: usize,
    metric: MetricType,
    entries: Vec<HeapEntry>,
    worst_key: f32,
    worst_id: usize,
}

impl TopKAccumulator {
    #[inline]
    pub fn new(k: usize, metric: MetricType) -> Self {
        Self {
            k,
            metric,
            entries: Vec::with_capacity(k),
            worst_key: f32::NEG_INFINITY,
            worst_id: usize::MAX,
        }
    }

    #[inline(always)]
    fn is_worse(a_key: f32, a_id: usize, b_key: f32, b_id: usize) -> bool {
        match a_key.total_cmp(&b_key) {
            core::cmp::Ordering::Less => true,
            core::cmp::Ordering::Greater => false,
            // Smaller ID wins ties, so larger ID is worse.
            core::cmp::Ordering::Equal => a_id > b_id,
        }
    }

    #[inline(always)]
    pub fn push(&mut self, id: usize, raw_score: f32) {
        if self.k == 0 {
            return;
        }
        let key = self.metric.to_rank_key(raw_score);
        if self.entries.len() == self.k {
            if key < self.worst_key || (key == self.worst_key && id >= self.worst_id) {
                return;
            }
            self.entries[0] = HeapEntry {
                key,
                raw_score,
                id,
            };
            self.sift_down(0);
            self.worst_key = self.entries[0].key;
            self.worst_id = self.entries[0].id;
        } else {
            let idx = self.entries.len();
            self.entries.push(HeapEntry {
                key,
                raw_score,
                id,
            });
            self.sift_up(idx);
            if self.entries.len() == self.k {
                self.worst_key = self.entries[0].key;
                self.worst_id = self.entries[0].id;
            }
        }
    }

    #[inline]
    fn sift_up(&mut self, mut idx: usize) {
        while idx > 0 {
            let parent = (idx - 1) >> 1;
            let cur = self.entries[idx];
            let par = self.entries[parent];
            if Self::is_worse(cur.key, cur.id, par.key, par.id) {
                self.entries[idx] = par;
                self.entries[parent] = cur;
                idx = parent;
            } else {
                break;
            }
        }
    }

    #[inline]
    fn sift_down(&mut self, mut idx: usize) {
        let len = self.entries.len();
        loop {
            let left = (idx << 1) + 1;
            if left >= len {
                break;
            }
            let right = left + 1;
            let mut worst_child = left;
            if right < len {
                let l = self.entries[left];
                let r = self.entries[right];
                if Self::is_worse(r.key, r.id, l.key, l.id) {
                    worst_child = right;
                }
            }
            let cur = self.entries[idx];
            let ch = self.entries[worst_child];
            if Self::is_worse(ch.key, ch.id, cur.key, cur.id) {
                self.entries[idx] = ch;
                self.entries[worst_child] = cur;
                idx = worst_child;
            } else {
                break;
            }
        }
    }

    /// Consumes the accumulator and returns `(id, raw_score)` ordered from best (`rank 0`) to `k - 1`.
    pub fn into_sorted_vec(mut self) -> Vec<(usize, f32)> {
        self.entries.sort_unstable_by(|a, b| {
            b.key
                .total_cmp(&a.key)
                .then_with(|| a.id.cmp(&b.id))
        });
        self.entries
            .into_iter()
            .map(|e| (e.id, e.raw_score))
            .collect()
    }
}

/// Computes exact squared L2 distance $\|a - b\|_2^2$ with AVX2 acceleration.
#[inline]
pub fn l2_sq_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 checked at runtime and slice lengths match.
            return unsafe { l2_sq_f32_avx2(a, b) };
        }
    }
    l2_sq_f32_scalar(a, b)
}

#[inline]
pub fn l2_sq_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x - y;
        sum += d * d;
    }
    sum
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
pub unsafe fn l2_sq_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let ap = a.as_ptr();
    let bp = b.as_ptr();

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    let mut d = 0usize;
    while d + 32 <= n {
        let d0 = _mm256_sub_ps(_mm256_loadu_ps(ap.add(d)), _mm256_loadu_ps(bp.add(d)));
        let d1 = _mm256_sub_ps(
            _mm256_loadu_ps(ap.add(d + 8)),
            _mm256_loadu_ps(bp.add(d + 8)),
        );
        let d2 = _mm256_sub_ps(
            _mm256_loadu_ps(ap.add(d + 16)),
            _mm256_loadu_ps(bp.add(d + 16)),
        );
        let d3 = _mm256_sub_ps(
            _mm256_loadu_ps(ap.add(d + 24)),
            _mm256_loadu_ps(bp.add(d + 24)),
        );

        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(d0, d0));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(d1, d1));
        acc2 = _mm256_add_ps(acc2, _mm256_mul_ps(d2, d2));
        acc3 = _mm256_add_ps(acc3, _mm256_mul_ps(d3, d3));
        d += 32;
    }

    let mut acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    while d + 8 <= n {
        let dv = _mm256_sub_ps(_mm256_loadu_ps(ap.add(d)), _mm256_loadu_ps(bp.add(d)));
        acc = _mm256_add_ps(acc, _mm256_mul_ps(dv, dv));
        d += 8;
    }

    let mut sum = hsum_ps_avx2(acc);
    while d < n {
        let diff = *ap.add(d) - *bp.add(d);
        sum += diff * diff;
        d += 1;
    }
    sum
}

/// Computes inner product $\langle a, b \rangle$ with AVX2 acceleration.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 checked at runtime and slice lengths match.
            return unsafe { dot_f32_avx2(a, b) };
        }
    }
    dot_f32_scalar(a, b)
}

#[inline]
pub fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    sum
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
pub unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let ap = a.as_ptr();
    let bp = b.as_ptr();

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    let mut d = 0usize;
    while d + 32 <= n {
        acc0 = _mm256_add_ps(
            acc0,
            _mm256_mul_ps(_mm256_loadu_ps(ap.add(d)), _mm256_loadu_ps(bp.add(d))),
        );
        acc1 = _mm256_add_ps(
            acc1,
            _mm256_mul_ps(
                _mm256_loadu_ps(ap.add(d + 8)),
                _mm256_loadu_ps(bp.add(d + 8)),
            ),
        );
        acc2 = _mm256_add_ps(
            acc2,
            _mm256_mul_ps(
                _mm256_loadu_ps(ap.add(d + 16)),
                _mm256_loadu_ps(bp.add(d + 16)),
            ),
        );
        acc3 = _mm256_add_ps(
            acc3,
            _mm256_mul_ps(
                _mm256_loadu_ps(ap.add(d + 24)),
                _mm256_loadu_ps(bp.add(d + 24)),
            ),
        );
        d += 32;
    }

    let mut acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    while d + 8 <= n {
        acc = _mm256_add_ps(
            acc,
            _mm256_mul_ps(_mm256_loadu_ps(ap.add(d)), _mm256_loadu_ps(bp.add(d))),
        );
        d += 8;
    }

    let mut sum = hsum_ps_avx2(acc);
    while d < n {
        sum += *ap.add(d) * *bp.add(d);
        d += 1;
    }
    sum
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
pub unsafe fn hsum_ps_avx2(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let s128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s128);
    let s64 = _mm_add_ps(s128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, s64);
    _mm_cvtss_f32(_mm_add_ss(s64, shuf2))
}

#[inline]
pub fn metric_distance(metric: MetricType, a: &[f32], b: &[f32]) -> f32 {
    match metric {
        MetricType::L2 => l2_sq_f32(a, b),
        MetricType::InnerProduct => dot_f32(a, b),
    }
}

/// Deterministic Lloyd k-means with k-means++ `D^2` seeding and FAISS-style empty-cluster splitting.
///
/// Returns `(centroids [k_clusters * dim], final_assignments [num_vectors])`.
pub fn train_kmeans_l2(
    data: &[f32],
    num_vectors: usize,
    dim: usize,
    k_clusters: usize,
    n_iter: usize,
    seed: u64,
) -> (Vec<f32>, Vec<usize>) {
    assert!(num_vectors > 0 && dim > 0 && k_clusters > 0);
    assert_eq!(data.len(), num_vectors * dim);

    let mut rng = SplitMix64::new(seed);
    let mut centroids = vec![0.0f32; k_clusters * dim];

    if num_vectors <= k_clusters {
        for c in 0..k_clusters {
            let src_idx = c % num_vectors;
            let dst = &mut centroids[c * dim..(c + 1) * dim];
            dst.copy_from_slice(&data[src_idx * dim..(src_idx + 1) * dim]);
            if c >= num_vectors {
                for val in dst.iter_mut() {
                    *val += rng.next_signed_f32() * 1e-4;
                }
            }
        }
    } else {
        // k-means++ D^2 initialization
        let first = (rng.next_u64() as usize) % num_vectors;
        centroids[..dim].copy_from_slice(&data[first * dim..(first + 1) * dim]);

        let mut min_d2 = vec![0.0f64; num_vectors];
        for i in 0..num_vectors {
            min_d2[i] = l2_sq_f32(&data[i * dim..(i + 1) * dim], &centroids[..dim]) as f64;
        }

        for c in 1..k_clusters {
            let total_d2: f64 = min_d2.iter().copied().sum();
            let chosen = if total_d2 <= 1e-24 {
                (c * 997 + (rng.next_u64() as usize)) % num_vectors
            } else {
                let target = rng.next_f64() * total_d2;
                let mut acc = 0.0f64;
                let mut pick = num_vectors - 1;
                for (i, &w) in min_d2.iter().enumerate() {
                    acc += w;
                    if acc >= target {
                        pick = i;
                        break;
                    }
                }
                pick
            };
            centroids[c * dim..(c + 1) * dim]
                .copy_from_slice(&data[chosen * dim..(chosen + 1) * dim]);

            let new_c = &centroids[c * dim..(c + 1) * dim];
            for i in 0..num_vectors {
                let d2 = l2_sq_f32(&data[i * dim..(i + 1) * dim], new_c) as f64;
                if d2 < min_d2[i] {
                    min_d2[i] = d2;
                }
            }
        }
    }

    let mut assignments = vec![0usize; num_vectors];
    let mut dists = vec![0.0f32; num_vectors];
    let mut sums = vec![0.0f64; k_clusters * dim];
    let mut counts = vec![0usize; k_clusters];

    let rounds = n_iter.max(1);
    for iter in 0..rounds {
        let mut changed = 0usize;
        for i in 0..num_vectors {
            let x = &data[i * dim..(i + 1) * dim];
            let mut best_c = 0usize;
            let mut best_d = f32::INFINITY;
            for c in 0..k_clusters {
                let d = l2_sq_f32(x, &centroids[c * dim..(c + 1) * dim]);
                if d < best_d {
                    best_d = d;
                    best_c = c;
                }
            }
            if assignments[i] != best_c || iter == 0 {
                assignments[i] = best_c;
                changed += 1;
            }
            dists[i] = best_d;
        }

        sums.fill(0.0);
        counts.fill(0);
        for i in 0..num_vectors {
            let c = assignments[i];
            counts[c] += 1;
            let x = &data[i * dim..(i + 1) * dim];
            let s = &mut sums[c * dim..(c + 1) * dim];
            for d in 0..dim {
                s[d] += x[d] as f64;
            }
        }

        for c in 0..k_clusters {
            if counts[c] > 0 {
                let inv = 1.0 / (counts[c] as f64);
                let dst = &mut centroids[c * dim..(c + 1) * dim];
                let s = &sums[c * dim..(c + 1) * dim];
                for d in 0..dim {
                    dst[d] = (s[d] * inv) as f32;
                }
            } else {
                // Re-seed empty cluster from current highest-distortion data point.
                let mut worst_i = 0usize;
                let mut worst_d = -1.0f32;
                for (i, &d) in dists.iter().enumerate() {
                    if d > worst_d {
                        worst_d = d;
                        worst_i = i;
                    }
                }
                centroids[c * dim..(c + 1) * dim]
                    .copy_from_slice(&data[worst_i * dim..(worst_i + 1) * dim]);
                dists[worst_i] = 0.0;
            }
        }

        if iter > 0 && changed == 0 {
            break;
        }
    }

    // Final exact assignment pass against converged centroids.
    for i in 0..num_vectors {
        let x = &data[i * dim..(i + 1) * dim];
        let mut best_c = 0usize;
        let mut best_d = f32::INFINITY;
        for c in 0..k_clusters {
            let d = l2_sq_f32(x, &centroids[c * dim..(c + 1) * dim]);
            if d < best_d {
                best_d = d;
                best_c = c;
            }
        }
        assignments[i] = best_c;
    }

    (centroids, assignments)
}

/// Search quality, throughput, tail latency, and memory summary across a query batch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EvalMetrics {
    pub recall_at_1: f64,
    pub recall_at_10: f64,
    pub precision_at_10: f64,
    pub qps: f64,
    pub p50_us: f64,
    pub p99_us: f64,
    pub mean_us: f64,
    pub memory_bytes: usize,
}

/// Evaluates `search_fn(query, 10)` across `queries` (`[num_queries * dim]`) against exact
/// `ground_truth_top10` neighbor ID lists.
pub fn evaluate_search_batch<F>(
    queries: &[f32],
    num_queries: usize,
    dim: usize,
    ground_truth_top10: &[Vec<usize>],
    memory_bytes: usize,
    mut search_fn: F,
) -> EvalMetrics
where
    F: FnMut(&[f32], usize) -> Vec<(usize, f32)>,
{
    assert_eq!(queries.len(), num_queries * dim);
    assert_eq!(ground_truth_top10.len(), num_queries);
    if num_queries == 0 {
        return EvalMetrics {
            recall_at_1: 0.0,
            recall_at_10: 0.0,
            precision_at_10: 0.0,
            qps: 0.0,
            p50_us: 0.0,
            p99_us: 0.0,
            mean_us: 0.0,
            memory_bytes,
        };
    }

    // Warm up 2 queries so instruction caches settle before latency sampling.
    for w in 0..num_queries.min(2) {
        let _ = search_fn(&queries[w * dim..(w + 1) * dim], 10);
    }

    let mut all_preds: Vec<Vec<(usize, f32)>> = Vec::with_capacity(num_queries);
    let mut latencies_us = Vec::with_capacity(num_queries);

    let batch_t0 = Instant::now();
    for q_idx in 0..num_queries {
        let q = &queries[q_idx * dim..(q_idx + 1) * dim];
        let q_t0 = Instant::now();
        let pred = search_fn(q, 10);
        latencies_us.push(q_t0.elapsed().as_secs_f64() * 1e6);
        all_preds.push(pred);
    }
    let total_sec = batch_t0.elapsed().as_secs_f64().max(1e-9);

    let mut hit1_sum = 0.0f64;
    let mut recall10_sum = 0.0f64;
    let mut prec10_sum = 0.0f64;

    for (pred, gt) in all_preds.iter().zip(ground_truth_top10.iter()) {
        if !pred.is_empty() && !gt.is_empty() && pred[0].0 == gt[0] {
            hit1_sum += 1.0;
        }
        let gt_k = gt.len().min(10);
        if gt_k > 0 && !pred.is_empty() {
            let take = pred.len().min(10);
            let mut hits = 0usize;
            for &(pid, _) in &pred[..take] {
                if gt[..gt_k].contains(&pid) {
                    hits += 1;
                }
            }
            recall10_sum += (hits as f64) / (gt_k as f64);
            prec10_sum += (hits as f64) / (take as f64);
        }
    }

    latencies_us.sort_unstable_by(f64::total_cmp);
    let pct = |q: f64| -> f64 {
        let idx = (((latencies_us.len() - 1) as f64) * q).round() as usize;
        latencies_us[idx.min(latencies_us.len() - 1)]
    };
    let mean_us = latencies_us.iter().copied().sum::<f64>() / (num_queries as f64);

    EvalMetrics {
        recall_at_1: hit1_sum / (num_queries as f64),
        recall_at_10: recall10_sum / (num_queries as f64),
        precision_at_10: prec10_sum / (num_queries as f64),
        qps: (num_queries as f64) / total_sec,
        p50_us: pct(0.50),
        p99_us: pct(0.99),
        mean_us,
        memory_bytes,
    }
}
