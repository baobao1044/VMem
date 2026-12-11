// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! `QuantizedVectorStore` + Fair AVX2 `Fp32VectorStore` and `Int8VectorStore` Baselines.
//!
//! Supports decompression-free quantized inner-product search (`top_k`, `dot_all`) for
//! Embedding Retrieval and LLM KV-Cache Attention Scoring:
//! - [`QuantMode::Nibble4Bit`]: `0.5 B/dim` packed 4-bit nibbles + `(scale, zero_point)` (`8 B/vec`).
//! - [`QuantMode::SplitPlane12Bit`]: `1.5 B/dim` physically separated 4-bit `high_nibbles`
//!   (`0.5 B/dim`) and 8-bit `low_bytes` (`1.0 B/dim`) + `(scale, zero_point)`, supporting both
//!   full homomorphic 12-bit scoring and two-stage high-plane-pruned `top_k_pruned_12bit`!

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Quantization layout mode for [`QuantizedVectorStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantMode {
    /// 4-bit asymmetric affine nibble-packed (`0.5 B/dim` + `8 B/vec` metadata).
    Nibble4Bit,
    /// 8+4-bit physically separated high-4-bit and low-8-bit planes (`1.5 B/dim` + `8 B/vec` metadata).
    SplitPlane12Bit,
}

/// Decompression-free AVX2 `vpmaddubsw` quantized vector store.
#[derive(Debug, Clone)]
pub struct QuantizedVectorStore {
    mode: QuantMode,
    num_vectors: usize,
    dim: usize,
    /// Packed 4-bit plane (`num_vectors * (dim / 2)` bytes):
    /// In each 64-dim block `c`, byte `j in 0..32` holds `u[64*c + j] | (u[64*c + 32 + j] << 4)`.
    high_nibbles: Vec<u8>,
    /// Contiguous 8-bit low plane (`num_vectors * dim` bytes in `SplitPlane12Bit`, `0` in `Nibble4Bit`).
    low_bytes: Vec<u8>,
    scales: Vec<f32>,
    zero_points: Vec<f32>,
}

impl QuantizedVectorStore {
    /// Quantizes `num_vectors` contiguous `f32` vectors of dimension `dim` (multiple of 64)
    /// into `4-bit` nibble-packed format (`0.5 B/dim`).
    pub fn from_f32_4bit(vectors: &[f32], num_vectors: usize, dim: usize) -> Self {
        Self::build(vectors, num_vectors, dim, QuantMode::Nibble4Bit)
    }

    /// Quantizes `num_vectors` contiguous `f32` vectors of dimension `dim` (multiple of 64)
    /// into physically separated `8+4-bit` split-plane format (`1.5 B/dim`).
    pub fn from_f32_split_12bit(vectors: &[f32], num_vectors: usize, dim: usize) -> Self {
        Self::build(vectors, num_vectors, dim, QuantMode::SplitPlane12Bit)
    }

    fn build(vectors: &[f32], num_vectors: usize, dim: usize, mode: QuantMode) -> Self {
        assert!(
            dim > 0 && dim % 64 == 0,
            "QuantizedVectorStore: dim ({}) must be a positive multiple of 64",
            dim
        );
        assert_eq!(
            vectors.len(),
            num_vectors * dim,
            "QuantizedVectorStore: vectors.len() {} != num_vectors * dim {}",
            vectors.len(),
            num_vectors * dim
        );

        let half_dim = dim / 2;
        let chunks64 = dim / 64;
        let mut high_nibbles = vec![0u8; num_vectors * half_dim];
        let mut low_bytes = match mode {
            QuantMode::Nibble4Bit => Vec::new(),
            QuantMode::SplitPlane12Bit => vec![0u8; num_vectors * dim],
        };
        let mut scales = Vec::with_capacity(num_vectors);
        let mut zero_points = Vec::with_capacity(num_vectors);

        let q_max = match mode {
            QuantMode::Nibble4Bit => 15.0f32,
            QuantMode::SplitPlane12Bit => 4095.0f32,
        };
        let q_max_u32 = q_max as u32;

        for n in 0..num_vectors {
            let v = &vectors[n * dim..(n + 1) * dim];
            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            for &x in v {
                if x < min_v {
                    min_v = x;
                }
                if x > max_v {
                    max_v = x;
                }
            }
            let zp = min_v;
            let range = max_v - min_v;
            let (scale, inv_scale) = if range > 1e-20 {
                (range / q_max, q_max / range)
            } else {
                (0.0f32, 0.0f32)
            };
            scales.push(scale);
            zero_points.push(zp);

            let h_out = &mut high_nibbles[n * half_dim..(n + 1) * half_dim];
            match mode {
                QuantMode::Nibble4Bit => {
                    for c in 0..chunks64 {
                        let base_d = c * 64;
                        let base_b = c * 32;
                        for j in 0..32 {
                            let u0 = (((v[base_d + j] - zp) * inv_scale).round() as u32)
                                .min(q_max_u32) as u8;
                            let u1 = (((v[base_d + 32 + j] - zp) * inv_scale).round() as u32)
                                .min(q_max_u32) as u8;
                            h_out[base_b + j] = (u0 & 0x0F) | ((u1 & 0x0F) << 4);
                        }
                    }
                }
                QuantMode::SplitPlane12Bit => {
                    let l_out = &mut low_bytes[n * dim..(n + 1) * dim];
                    for c in 0..chunks64 {
                        let base_d = c * 64;
                        let base_b = c * 32;
                        for j in 0..32 {
                            let u0 = (((v[base_d + j] - zp) * inv_scale).round() as u32)
                                .min(q_max_u32);
                            let u1 = (((v[base_d + 32 + j] - zp) * inv_scale).round() as u32)
                                .min(q_max_u32);
                            l_out[base_d + j] = (u0 & 0xFF) as u8;
                            l_out[base_d + 32 + j] = (u1 & 0xFF) as u8;
                            let h0 = ((u0 >> 8) & 0x0F) as u8;
                            let h1 = ((u1 >> 8) & 0x0F) as u8;
                            h_out[base_b + j] = h0 | (h1 << 4);
                        }
                    }
                }
            }
        }

        Self {
            mode,
            num_vectors,
            dim,
            high_nibbles,
            low_bytes,
            scales,
            zero_points,
        }
    }

    #[inline]
    pub fn mode(&self) -> QuantMode {
        self.mode
    }

    #[inline]
    pub fn num_vectors(&self) -> usize {
        self.num_vectors
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Physical in-RAM storage footprint in bytes (packed planes + `scale`/`zero_point` metadata).
    #[inline]
    pub fn compressed_bytes(&self) -> usize {
        self.high_nibbles.len()
            + self.low_bytes.len()
            + self.scales.len() * std::mem::size_of::<f32>()
            + self.zero_points.len() * std::mem::size_of::<f32>()
    }

    /// Computes approximate inner-product scores against all `N` vectors without decompressing.
    pub fn dot_all(&self, query_f32: &[f32], out_scores: &mut [f32]) {
        assert_eq!(query_f32.len(), self.dim);
        assert_eq!(out_scores.len(), self.num_vectors);
        if self.num_vectors == 0 {
            return;
        }

        let (q_i8, q_scale, q_sum_hat) = quantize_query_i8(query_f32);
        if q_scale == 0.0 {
            out_scores.fill(0.0);
            return;
        }

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 verified at runtime.
                unsafe {
                    self.dot_all_avx2(&q_i8, q_scale, q_sum_hat, out_scores);
                }
                return;
            }
        }
        self.dot_all_scalar(&q_i8, q_scale, q_sum_hat, out_scores);
    }

    pub fn dot_all_scalar(
        &self,
        q_i8: &[i8],
        q_scale: f32,
        q_sum_hat: f32,
        out_scores: &mut [f32],
    ) {
        let half_dim = self.dim / 2;
        let chunks64 = self.dim / 64;

        for n in 0..self.num_vectors {
            let h_in = &self.high_nibbles[n * half_dim..(n + 1) * half_dim];
            let mut high_dot = 0i64;
            for c in 0..chunks64 {
                let base_d = c * 64;
                let base_b = c * 32;
                for j in 0..32 {
                    let byte = h_in[base_b + j];
                    let u0 = (byte & 0x0F) as i64;
                    let u1 = (byte >> 4) as i64;
                    high_dot += u0 * (q_i8[base_d + j] as i64)
                        + u1 * (q_i8[base_d + 32 + j] as i64);
                }
            }

            let int_dot = match self.mode {
                QuantMode::Nibble4Bit => high_dot,
                QuantMode::SplitPlane12Bit => {
                    let l_in = &self.low_bytes[n * self.dim..(n + 1) * self.dim];
                    let mut low_dot = 0i64;
                    for d in 0..self.dim {
                        low_dot += (l_in[d] as i64) * (q_i8[d] as i64);
                    }
                    (high_dot << 8) + low_dot
                }
            };

            out_scores[n] =
                self.zero_points[n] * q_sum_hat + (self.scales[n] * q_scale) * (int_dot as f32);
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn dot_all_avx2(
        &self,
        q_i8: &[i8],
        q_scale: f32,
        q_sum_hat: f32,
        out_scores: &mut [f32],
    ) {
        let half_dim = self.dim / 2;
        let chunks64 = self.dim / 64;
        let q_ptr = q_i8.as_ptr();

        match self.mode {
            QuantMode::Nibble4Bit => {
                for n in 0..self.num_vectors {
                    let hp = self.high_nibbles.as_ptr().add(n * half_dim);
                    let int_dot = dot_nibble4_avx2(hp, q_ptr, chunks64);
                    out_scores[n] = self.zero_points[n] * q_sum_hat
                        + (self.scales[n] * q_scale) * (int_dot as f32);
                }
            }
            QuantMode::SplitPlane12Bit => {
                for n in 0..self.num_vectors {
                    let hp = self.high_nibbles.as_ptr().add(n * half_dim);
                    let lp = self.low_bytes.as_ptr().add(n * self.dim);
                    let high_dot = dot_nibble4_avx2(hp, q_ptr, chunks64) as i64;
                    let low_dot = dot_u8_i8_avx2(lp, q_ptr, chunks64) as i64;
                    let int_dot = (high_dot << 8) + low_dot;
                    out_scores[n] = self.zero_points[n] * q_sum_hat
                        + (self.scales[n] * q_scale) * (int_dot as f32);
                }
            }
        }
    }

    /// Decompression-free top-`k` inner-product search returning `(vector_idx, score)` sorted
    /// in descending score order.
    pub fn top_k(&self, query_f32: &[f32], k: usize) -> Vec<(usize, f32)> {
        assert_eq!(query_f32.len(), self.dim);
        if k == 0 || self.num_vectors == 0 {
            return Vec::new();
        }
        let mut scores = vec![0.0f32; self.num_vectors];
        self.dot_all(query_f32, &mut scores);
        select_top_k(&scores, k)
    }

    /// Two-stage High-Plane-Pruned `8+4-bit` search:
    /// Stage 1 scans ONLY the `0.5 B/dim` 4-bit `high_nibbles` plane across all `N` vectors to
    /// shortlist `min(N, k * oversample)` candidates, then Stage 2 reads `low_bytes` ONLY for
    /// shortlisted candidates! Falls back to `top_k` if `self.mode == QuantMode::Nibble4Bit`.
    pub fn top_k_pruned_12bit(
        &self,
        query_f32: &[f32],
        k: usize,
        oversample: usize,
    ) -> Vec<(usize, f32)> {
        assert_eq!(query_f32.len(), self.dim);
        if k == 0 || self.num_vectors == 0 {
            return Vec::new();
        }
        if self.mode == QuantMode::Nibble4Bit {
            return self.top_k(query_f32, k);
        }

        let shortlist_k = k.saturating_mul(oversample.max(1)).min(self.num_vectors);
        let (q_i8, q_scale, q_sum_hat) = quantize_query_i8(query_f32);
        if q_scale == 0.0 {
            return (0..k.min(self.num_vectors)).map(|i| (i, 0.0)).collect();
        }

        let half_dim = self.dim / 2;
        let chunks64 = self.dim / 64;
        let mut coarse_scores = vec![0.0f32; self.num_vectors];

        // Stage 1: Scan ONLY `high_nibbles` (0.5 B/dim, mid-bucket center +128 offset).
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let use_avx2 = std::is_x86_feature_detected!("avx2");
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        let use_avx2 = false;

        let q_i8_sum: i64 = q_i8.iter().map(|&x| x as i64).sum();
        let mid_low_bias = (128 * q_i8_sum) as f32;

        if use_avx2 {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            unsafe {
                let q_ptr = q_i8.as_ptr();
                for n in 0..self.num_vectors {
                    let hp = self.high_nibbles.as_ptr().add(n * half_dim);
                    let high_dot = dot_nibble4_avx2(hp, q_ptr, chunks64) as i64;
                    let approx_int = ((high_dot << 8) as f32) + mid_low_bias;
                    coarse_scores[n] = self.zero_points[n] * q_sum_hat
                        + (self.scales[n] * q_scale) * approx_int;
                }
            }
        } else {
            for n in 0..self.num_vectors {
                let h_in = &self.high_nibbles[n * half_dim..(n + 1) * half_dim];
                let mut high_dot = 0i64;
                for c in 0..chunks64 {
                    let base_d = c * 64;
                    let base_b = c * 32;
                    for j in 0..32 {
                        let byte = h_in[base_b + j];
                        high_dot += ((byte & 0x0F) as i64) * (q_i8[base_d + j] as i64)
                            + ((byte >> 4) as i64) * (q_i8[base_d + 32 + j] as i64);
                    }
                }
                let approx_int = ((high_dot << 8) as f32) + mid_low_bias;
                coarse_scores[n] =
                    self.zero_points[n] * q_sum_hat + (self.scales[n] * q_scale) * approx_int;
            }
        }

        let candidates = select_top_k(&coarse_scores, shortlist_k);

        // Stage 2: Touch `low_bytes` ONLY for the shortlisted candidates!
        let mut refined = Vec::with_capacity(candidates.len());
        for (idx, _) in candidates {
            let exact_score = if use_avx2 {
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                unsafe {
                    let hp = self.high_nibbles.as_ptr().add(idx * half_dim);
                    let lp = self.low_bytes.as_ptr().add(idx * self.dim);
                    let high_dot = dot_nibble4_avx2(hp, q_i8.as_ptr(), chunks64) as i64;
                    let low_dot = dot_u8_i8_avx2(lp, q_i8.as_ptr(), chunks64) as i64;
                    self.zero_points[idx] * q_sum_hat
                        + (self.scales[idx] * q_scale) * (((high_dot << 8) + low_dot) as f32)
                }
                #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
                {
                    0.0
                }
            } else {
                let h_in = &self.high_nibbles[idx * half_dim..(idx + 1) * half_dim];
                let l_in = &self.low_bytes[idx * self.dim..(idx + 1) * self.dim];
                let mut high_dot = 0i64;
                for c in 0..chunks64 {
                    let base_d = c * 64;
                    let base_b = c * 32;
                    for j in 0..32 {
                        let byte = h_in[base_b + j];
                        high_dot += ((byte & 0x0F) as i64) * (q_i8[base_d + j] as i64)
                            + ((byte >> 4) as i64) * (q_i8[base_d + 32 + j] as i64);
                    }
                }
                let low_dot: i64 = l_in
                    .iter()
                    .zip(q_i8.iter())
                    .map(|(&l, &q)| (l as i64) * (q as i64))
                    .sum();
                self.zero_points[idx] * q_sum_hat
                    + (self.scales[idx] * q_scale) * (((high_dot << 8) + low_dot) as f32)
            };
            refined.push((idx, exact_score));
        }

        refined.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        refined.truncate(k.min(self.num_vectors));
        refined
    }
}

/// Fair AVX2 `f32` (`4.0 B/dim`) uncompressed vector store baseline.
#[derive(Debug, Clone)]
pub struct Fp32VectorStore {
    num_vectors: usize,
    dim: usize,
    data: Vec<f32>,
}

impl Fp32VectorStore {
    pub fn from_f32(vectors: &[f32], num_vectors: usize, dim: usize) -> Self {
        assert!(dim > 0 && dim % 64 == 0);
        assert_eq!(vectors.len(), num_vectors * dim);
        Self {
            num_vectors,
            dim,
            data: vectors.to_vec(),
        }
    }

    #[inline]
    pub fn compressed_bytes(&self) -> usize {
        self.data.len() * std::mem::size_of::<f32>()
    }

    pub fn dot_all(&self, query_f32: &[f32], out_scores: &mut [f32]) {
        assert_eq!(query_f32.len(), self.dim);
        assert_eq!(out_scores.len(), self.num_vectors);

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                unsafe {
                    self.dot_all_avx2(query_f32, out_scores);
                }
                return;
            }
        }
        for n in 0..self.num_vectors {
            let v = &self.data[n * self.dim..(n + 1) * self.dim];
            out_scores[n] = v.iter().zip(query_f32).map(|(&a, &b)| a * b).sum();
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn dot_all_avx2(&self, query_f32: &[f32], out_scores: &mut [f32]) {
        let q_ptr = query_f32.as_ptr();
        for n in 0..self.num_vectors {
            let vp = self.data.as_ptr().add(n * self.dim);
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut acc3 = _mm256_setzero_ps();
            let mut d = 0usize;
            while d + 32 <= self.dim {
                let x0 = _mm256_loadu_ps(vp.add(d));
                let x1 = _mm256_loadu_ps(vp.add(d + 8));
                let x2 = _mm256_loadu_ps(vp.add(d + 16));
                let x3 = _mm256_loadu_ps(vp.add(d + 24));

                let q0 = _mm256_loadu_ps(q_ptr.add(d));
                let q1 = _mm256_loadu_ps(q_ptr.add(d + 8));
                let q2 = _mm256_loadu_ps(q_ptr.add(d + 16));
                let q3 = _mm256_loadu_ps(q_ptr.add(d + 24));

                acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(x0, q0));
                acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(x1, q1));
                acc2 = _mm256_add_ps(acc2, _mm256_mul_ps(x2, q2));
                acc3 = _mm256_add_ps(acc3, _mm256_mul_ps(x3, q3));
                d += 32;
            }
            let sum_v = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
            let hi = _mm256_extractf128_ps(sum_v, 1);
            let lo = _mm256_castps256_ps128(sum_v);
            let s128 = _mm_add_ps(lo, hi);
            let shuf = _mm_movehdup_ps(s128);
            let s64 = _mm_add_ps(s128, shuf);
            let shuf2 = _mm_movehl_ps(shuf, s64);
            let s32 = _mm_add_ss(s64, shuf2);
            out_scores[n] = _mm_cvtss_f32(s32);
        }
    }

    pub fn top_k(&self, query_f32: &[f32], k: usize) -> Vec<(usize, f32)> {
        assert_eq!(query_f32.len(), self.dim);
        if k == 0 || self.num_vectors == 0 {
            return Vec::new();
        }
        let mut scores = vec![0.0f32; self.num_vectors];
        self.dot_all(query_f32, &mut scores);
        select_top_k(&scores, k)
    }
}

/// Fair AVX2 `i8` (`1.0 B/dim` + per-vector `scale: f32`) quantized baseline.
#[derive(Debug, Clone)]
pub struct Int8VectorStore {
    num_vectors: usize,
    dim: usize,
    data: Vec<i8>,
    scales: Vec<f32>,
}

impl Int8VectorStore {
    pub fn from_f32(vectors: &[f32], num_vectors: usize, dim: usize) -> Self {
        assert!(dim > 0 && dim % 64 == 0);
        assert_eq!(vectors.len(), num_vectors * dim);
        let mut data = vec![0i8; num_vectors * dim];
        let mut scales = Vec::with_capacity(num_vectors);

        for n in 0..num_vectors {
            let v = &vectors[n * dim..(n + 1) * dim];
            let mut amax = 0.0f32;
            for &x in v {
                let a = x.abs();
                if a > amax {
                    amax = a;
                }
            }
            let (scale, inv_scale) = if amax > 1e-20 {
                (amax / 127.0, 127.0 / amax)
            } else {
                (0.0, 0.0)
            };
            scales.push(scale);
            let out = &mut data[n * dim..(n + 1) * dim];
            for d in 0..dim {
                out[d] = (v[d] * inv_scale).round().clamp(-127.0, 127.0) as i8;
            }
        }

        Self {
            num_vectors,
            dim,
            data,
            scales,
        }
    }

    #[inline]
    pub fn compressed_bytes(&self) -> usize {
        self.data.len() + self.scales.len() * std::mem::size_of::<f32>()
    }

    pub fn dot_all(&self, query_f32: &[f32], out_scores: &mut [f32]) {
        assert_eq!(query_f32.len(), self.dim);
        assert_eq!(out_scores.len(), self.num_vectors);
        if self.num_vectors == 0 {
            return;
        }
        let (q_i8, q_scale, _) = quantize_query_i8(query_f32);
        if q_scale == 0.0 {
            out_scores.fill(0.0);
            return;
        }

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                unsafe {
                    self.dot_all_avx2(&q_i8, q_scale, out_scores);
                }
                return;
            }
        }
        for n in 0..self.num_vectors {
            let v = &self.data[n * self.dim..(n + 1) * self.dim];
            let dot: i32 = v
                .iter()
                .zip(&q_i8)
                .map(|(&a, &b)| (a as i32) * (b as i32))
                .sum();
            out_scores[n] = (self.scales[n] * q_scale) * (dot as f32);
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn dot_all_avx2(&self, q_i8: &[i8], q_scale: f32, out_scores: &mut [f32]) {
        let q_ptr = q_i8.as_ptr();
        for n in 0..self.num_vectors {
            let vp = self.data.as_ptr().add(n * self.dim);
            let mut acc0 = _mm256_setzero_si256();
            let mut acc1 = _mm256_setzero_si256();
            let mut d = 0usize;
            while d + 32 <= self.dim {
                let vx0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(vp.add(d) as *const __m128i));
                let vq0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(q_ptr.add(d) as *const __m128i));
                let vx1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(vp.add(d + 16) as *const __m128i));
                let vq1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(q_ptr.add(d + 16) as *const __m128i));

                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(vx0, vq0));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(vx1, vq1));
                d += 32;
            }
            let dot = hsum_i32_avx2(_mm256_add_epi32(acc0, acc1));
            out_scores[n] = (self.scales[n] * q_scale) * (dot as f32);
        }
    }

    pub fn top_k(&self, query_f32: &[f32], k: usize) -> Vec<(usize, f32)> {
        assert_eq!(query_f32.len(), self.dim);
        if k == 0 || self.num_vectors == 0 {
            return Vec::new();
        }
        let mut scores = vec![0.0f32; self.num_vectors];
        self.dot_all(query_f32, &mut scores);
        select_top_k(&scores, k)
    }
}

fn quantize_query_i8(query_f32: &[f32]) -> (Vec<i8>, f32, f32) {
    let mut amax = 0.0f32;
    for &x in query_f32 {
        let a = x.abs();
        if a > amax {
            amax = a;
        }
    }
    if amax <= 1e-20 {
        return (vec![0i8; query_f32.len()], 0.0, 0.0);
    }
    let q_scale = amax / 127.0;
    let inv = 127.0 / amax;
    let mut q_i8 = Vec::with_capacity(query_f32.len());
    let mut q_sum_i32 = 0i32;
    for &x in query_f32 {
        let qi = (x * inv).round().clamp(-127.0, 127.0) as i8;
        q_i8.push(qi);
        q_sum_i32 += qi as i32;
    }
    let q_sum_hat = (q_sum_i32 as f32) * q_scale;
    (q_i8, q_scale, q_sum_hat)
}

fn select_top_k(scores: &[f32], k: usize) -> Vec<(usize, f32)> {
    let take = k.min(scores.len());
    let mut pairs: Vec<(usize, f32)> = scores.iter().copied().enumerate().collect();
    let cmp = |a: &(usize, f32), b: &(usize, f32)| {
        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
    };
    if take < pairs.len() {
        pairs.select_nth_unstable_by(take - 1, cmp);
        pairs.truncate(take);
    }
    pairs.sort_unstable_by(cmp);
    pairs
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn dot_nibble4_avx2(hp: *const u8, q_ptr: *const i8, chunks64: usize) -> i32 {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let ones_i16 = _mm256_set1_epi16(1);
    let mut acc_i32 = _mm256_setzero_si256();
    let mut c = 0usize;

    // Accumulate 4 chunks of 64 dims (= 256 dims, max abs 4 * 7620 = 30480 <= 32767) in i16!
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

    hsum_i32_avx2(acc_i32)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn dot_u8_i8_avx2(lp: *const u8, q_ptr: *const i8, chunks64: usize) -> i32 {
    let mask_7f = _mm256_set1_epi8(0x7F);
    let mask_01 = _mm256_set1_epi8(0x01);
    let ones_i16 = _mm256_set1_epi16(1);

    let mut low7_i32 = _mm256_setzero_si256();
    let mut msb_i32 = _mm256_setzero_si256();

    let mut c = 0usize;
    while c < chunks64 {
        let batch_end = (c + 32).min(chunks64);
        let mut msb_i16 = _mm256_setzero_si256();
        while c < batch_end {
            let off0 = c * 64;
            let off1 = off0 + 32;

            let vl0 = _mm256_loadu_si256(lp.add(off0) as *const __m256i);
            let q0 = _mm256_loadu_si256(q_ptr.add(off0) as *const __m256i);
            let l0_7 = _mm256_and_si256(vl0, mask_7f);
            let l0_m = _mm256_and_si256(_mm256_srli_epi16(vl0, 7), mask_01);
            low7_i32 = _mm256_add_epi32(
                low7_i32,
                _mm256_madd_epi16(_mm256_maddubs_epi16(l0_7, q0), ones_i16),
            );
            msb_i16 = _mm256_add_epi16(msb_i16, _mm256_maddubs_epi16(l0_m, q0));

            let vl1 = _mm256_loadu_si256(lp.add(off1) as *const __m256i);
            let q1 = _mm256_loadu_si256(q_ptr.add(off1) as *const __m256i);
            let l1_7 = _mm256_and_si256(vl1, mask_7f);
            let l1_m = _mm256_and_si256(_mm256_srli_epi16(vl1, 7), mask_01);
            low7_i32 = _mm256_add_epi32(
                low7_i32,
                _mm256_madd_epi16(_mm256_maddubs_epi16(l1_7, q1), ones_i16),
            );
            msb_i16 = _mm256_add_epi16(msb_i16, _mm256_maddubs_epi16(l1_m, q1));
            c += 1;
        }
        msb_i32 = _mm256_add_epi32(msb_i32, _mm256_madd_epi16(msb_i16, ones_i16));
    }

    hsum_i32_avx2(low7_i32) + (hsum_i32_avx2(msb_i32) << 7)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_i32_avx2(v: __m256i) -> i32 {
    let hi = _mm256_extracti128_si256(v, 1);
    let lo = _mm256_castsi256_si128(v);
    let sum128 = _mm_add_epi32(lo, hi);
    let shuf1 = _mm_shuffle_epi32(sum128, 0b01_00_11_10);
    let sum2 = _mm_add_epi32(sum128, shuf1);
    let shuf2 = _mm_shuffle_epi32(sum2, 0b10_11_00_01);
    let sum3 = _mm_add_epi32(sum2, shuf2);
    _mm_cvtsi128_si32(sum3)
}
