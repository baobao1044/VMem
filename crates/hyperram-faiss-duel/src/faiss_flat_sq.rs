// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! FAISS Canonical Flat & Scalar Quantization Indexes (`FaissFlatFp32`, `FaissSq8`, `FaissSq4`).
//!
//! Faithful AVX2-accelerated equivalents of FAISS:
//! 1. [`FaissFlatFp32`] (`IndexFlatL2` / `IndexFlatIP`): exact FP32 AVX2 ground truth (`4.0 B/dim`).
//! 2. [`FaissSq8`] (`IndexScalarQuantizer` `QT_8bit`): per-dimension `[vmin_d, vstep_d]` uniform 8-bit
//!    quantizer (`1.0 B/dim` + `8*D` metadata bytes) with AVX2 `u8 -> f32` zero-copy scoring.
//! 3. [`FaissSq4`] (`IndexScalarQuantizer` `QT_4bit`): per-dimension `[vmin_d, vstep_d]` packed 4-bit
//!    nibbles (`0.5 B/dim` + `8*D` metadata bytes) with AVX2 16-dim-per-64bit-load nibble unpacking.

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use crate::common::{
    dot_f32_avx2, dot_f32_scalar, hsum_ps_avx2, l2_sq_f32_avx2, l2_sq_f32_scalar, MetricType,
    TopKAccumulator,
};

/// Exact FP32 flat vector index (`IndexFlatL2` / `IndexFlatIP`) serving as ground truth.
#[derive(Debug, Clone)]
pub struct FaissFlatFp32 {
    num_vectors: usize,
    dim: usize,
    metric: MetricType,
    data: Vec<f32>,
}

impl FaissFlatFp32 {
    pub fn new(vectors: &[f32], num_vectors: usize, dim: usize, metric: MetricType) -> Self {
        assert!(dim > 0, "dim must be > 0");
        assert_eq!(vectors.len(), num_vectors * dim);
        Self {
            num_vectors,
            dim,
            metric,
            data: vectors.to_vec(),
        }
    }

    #[inline]
    pub fn num_vectors(&self) -> usize {
        self.num_vectors
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    pub fn metric(&self) -> MetricType {
        self.metric
    }

    /// Physical in-RAM storage footprint in bytes (`4 * N * D`).
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.data.len() * core::mem::size_of::<f32>()
    }

    /// Exact top-`k` search returning `(vector_id, raw_score)` ordered from best to `k - 1`.
    pub fn search(&self, query: &[f32], k: usize) -> Vec<(usize, f32)> {
        assert_eq!(query.len(), self.dim);
        if k == 0 || self.num_vectors == 0 {
            return Vec::new();
        }
        let mut acc = TopKAccumulator::new(k.min(self.num_vectors), self.metric);

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let use_avx2 = std::is_x86_feature_detected!("avx2");
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        let use_avx2 = false;

        if use_avx2 {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            unsafe {
                match self.metric {
                    MetricType::L2 => {
                        for i in 0..self.num_vectors {
                            let v = &self.data[i * self.dim..(i + 1) * self.dim];
                            acc.push(i, l2_sq_f32_avx2(query, v));
                        }
                    }
                    MetricType::InnerProduct => {
                        for i in 0..self.num_vectors {
                            let v = &self.data[i * self.dim..(i + 1) * self.dim];
                            acc.push(i, dot_f32_avx2(query, v));
                        }
                    }
                }
            }
        } else {
            match self.metric {
                MetricType::L2 => {
                    for i in 0..self.num_vectors {
                        let v = &self.data[i * self.dim..(i + 1) * self.dim];
                        acc.push(i, l2_sq_f32_scalar(query, v));
                    }
                }
                MetricType::InnerProduct => {
                    for i in 0..self.num_vectors {
                        let v = &self.data[i * self.dim..(i + 1) * self.dim];
                        acc.push(i, dot_f32_scalar(query, v));
                    }
                }
            }
        }

        acc.into_sorted_vec()
    }
}

/// Computes per-dimension `[vmin_d, vstep_d]` over `[num_vectors * dim]` with `max_code` (`255.0` or `15.0`).
pub(crate) fn train_per_dim_bounds(
    vectors: &[f32],
    num_vectors: usize,
    dim: usize,
    max_code: f32,
) -> (Vec<f32>, Vec<f32>) {
    let mut vmin = vec![f32::INFINITY; dim];
    let mut vmax = vec![f32::NEG_INFINITY; dim];

    if num_vectors == 0 {
        return (vec![0.0; dim], vec![0.0; dim]);
    }

    for i in 0..num_vectors {
        let row = &vectors[i * dim..(i + 1) * dim];
        for d in 0..dim {
            let x = row[d];
            if x < vmin[d] {
                vmin[d] = x;
            }
            if x > vmax[d] {
                vmax[d] = x;
            }
        }
    }

    let mut vstep = vec![0.0f32; dim];
    for d in 0..dim {
        let span = vmax[d] - vmin[d];
        vstep[d] = if span > 1e-20 { span / max_code } else { 0.0 };
    }
    (vmin, vstep)
}

#[inline]
pub(crate) fn encode_sq8_vector(
    src: &[f32],
    vmin: &[f32],
    vstep: &[f32],
    dst: &mut [u8],
) {
    for d in 0..src.len() {
        let step = vstep[d];
        dst[d] = if step > 1e-20 {
            ((src[d] - vmin[d]) / step).round().clamp(0.0, 255.0) as u8
        } else {
            0
        };
    }
}

#[inline]
pub(crate) fn sq8_l2_scalar(codes: &[u8], q_shift: &[f32], vstep: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for d in 0..codes.len() {
        let diff = q_shift[d] - (codes[d] as f32) * vstep[d];
        sum += diff * diff;
    }
    sum
}

#[inline]
pub(crate) fn sq8_ip_scalar(codes: &[u8], q_scaled: &[f32], q_base: f32) -> f32 {
    let mut sum = 0.0f32;
    for d in 0..codes.len() {
        sum += (codes[d] as f32) * q_scaled[d];
    }
    q_base + sum
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn sq8_l2_avx2(codes: &[u8], q_shift: &[f32], vstep: &[f32]) -> f32 {
    let dim = codes.len();
    let cp = codes.as_ptr();
    let qp = q_shift.as_ptr();
    let sp = vstep.as_ptr();

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut d = 0usize;

    while d + 16 <= dim {
        let raw16 = _mm_loadu_si128(cp.add(d) as *const __m128i);
        let c0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(raw16));
        let c1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(raw16, 8)));

        let diff0 = _mm256_sub_ps(
            _mm256_loadu_ps(qp.add(d)),
            _mm256_mul_ps(c0, _mm256_loadu_ps(sp.add(d))),
        );
        let diff1 = _mm256_sub_ps(
            _mm256_loadu_ps(qp.add(d + 8)),
            _mm256_mul_ps(c1, _mm256_loadu_ps(sp.add(d + 8))),
        );

        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(diff0, diff0));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(diff1, diff1));
        d += 16;
    }

    if d + 8 <= dim {
        let raw8 = _mm_loadl_epi64(cp.add(d) as *const __m128i);
        let c0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(raw8));
        let diff0 = _mm256_sub_ps(
            _mm256_loadu_ps(qp.add(d)),
            _mm256_mul_ps(c0, _mm256_loadu_ps(sp.add(d))),
        );
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(diff0, diff0));
        d += 8;
    }

    let mut sum = hsum_ps_avx2(_mm256_add_ps(acc0, acc1));
    while d < dim {
        let diff = *qp.add(d) - (*cp.add(d) as f32) * (*sp.add(d));
        sum += diff * diff;
        d += 1;
    }
    sum
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn sq8_ip_avx2(codes: &[u8], q_scaled: &[f32], q_base: f32) -> f32 {
    let dim = codes.len();
    let cp = codes.as_ptr();
    let qp = q_scaled.as_ptr();

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut d = 0usize;

    while d + 16 <= dim {
        let raw16 = _mm_loadu_si128(cp.add(d) as *const __m128i);
        let c0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(raw16));
        let c1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(raw16, 8)));

        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(c0, _mm256_loadu_ps(qp.add(d))));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(c1, _mm256_loadu_ps(qp.add(d + 8))));
        d += 16;
    }

    if d + 8 <= dim {
        let raw8 = _mm_loadl_epi64(cp.add(d) as *const __m128i);
        let c0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(raw8));
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(c0, _mm256_loadu_ps(qp.add(d))));
        d += 8;
    }

    let mut sum = hsum_ps_avx2(_mm256_add_ps(acc0, acc1));
    while d < dim {
        sum += (*cp.add(d) as f32) * (*qp.add(d));
        d += 1;
    }
    q_base + sum
}

/// FAISS `IndexScalarQuantizer` (`QT_8bit`): per-dimension `[vmin_d, vstep_d]` uniform 8-bit index.
#[derive(Debug, Clone)]
pub struct FaissSq8 {
    num_vectors: usize,
    dim: usize,
    metric: MetricType,
    vmin: Vec<f32>,
    vstep: Vec<f32>,
    codes: Vec<u8>,
}

impl FaissSq8 {
    pub fn train_and_add(
        vectors: &[f32],
        num_vectors: usize,
        dim: usize,
        metric: MetricType,
    ) -> Self {
        assert!(dim > 0, "dim must be > 0");
        assert_eq!(vectors.len(), num_vectors * dim);

        let (vmin, vstep) = train_per_dim_bounds(vectors, num_vectors, dim, 255.0);
        let mut codes = vec![0u8; num_vectors * dim];
        for i in 0..num_vectors {
            encode_sq8_vector(
                &vectors[i * dim..(i + 1) * dim],
                &vmin,
                &vstep,
                &mut codes[i * dim..(i + 1) * dim],
            );
        }

        Self {
            num_vectors,
            dim,
            metric,
            vmin,
            vstep,
            codes,
        }
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.codes.len() + (self.vmin.len() + self.vstep.len()) * core::mem::size_of::<f32>()
    }

    /// Reconstructs the 8-bit quantized approximation of vector `id`.
    pub fn reconstruct(&self, id: usize) -> Vec<f32> {
        assert!(id < self.num_vectors);
        let c = &self.codes[id * self.dim..(id + 1) * self.dim];
        (0..self.dim)
            .map(|d| self.vmin[d] + (c[d] as f32) * self.vstep[d])
            .collect()
    }

    pub fn search(&self, query: &[f32], k: usize) -> Vec<(usize, f32)> {
        assert_eq!(query.len(), self.dim);
        if k == 0 || self.num_vectors == 0 {
            return Vec::new();
        }
        let mut acc = TopKAccumulator::new(k.min(self.num_vectors), self.metric);

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let use_avx2 = std::is_x86_feature_detected!("avx2");
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        let use_avx2 = false;

        match self.metric {
            MetricType::L2 => {
                let q_shift: Vec<f32> = (0..self.dim).map(|d| query[d] - self.vmin[d]).collect();
                if use_avx2 {
                    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                    unsafe {
                        for i in 0..self.num_vectors {
                            let c = &self.codes[i * self.dim..(i + 1) * self.dim];
                            acc.push(i, sq8_l2_avx2(c, &q_shift, &self.vstep));
                        }
                    }
                } else {
                    for i in 0..self.num_vectors {
                        let c = &self.codes[i * self.dim..(i + 1) * self.dim];
                        acc.push(i, sq8_l2_scalar(c, &q_shift, &self.vstep));
                    }
                }
            }
            MetricType::InnerProduct => {
                let mut q_base = 0.0f32;
                let mut q_scaled = Vec::with_capacity(self.dim);
                for d in 0..self.dim {
                    q_base += query[d] * self.vmin[d];
                    q_scaled.push(query[d] * self.vstep[d]);
                }
                if use_avx2 {
                    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                    unsafe {
                        for i in 0..self.num_vectors {
                            let c = &self.codes[i * self.dim..(i + 1) * self.dim];
                            acc.push(i, sq8_ip_avx2(c, &q_scaled, q_base));
                        }
                    }
                } else {
                    for i in 0..self.num_vectors {
                        let c = &self.codes[i * self.dim..(i + 1) * self.dim];
                        acc.push(i, sq8_ip_scalar(c, &q_scaled, q_base));
                    }
                }
            }
        }

        acc.into_sorted_vec()
    }
}

/// FAISS `IndexScalarQuantizer` (`QT_4bit`): per-dimension `[vmin_d, vstep_d]` packed 4-bit nibble index.
///
/// Packs each 16-dimension SIMD block into 8 bytes (`byte[j] = code[b + j] | (code[b + 8 + j] << 4)`)
/// so AVX2 unpacks 16 `f32` coordinates directly from one 64-bit load without cross-lane shuffles.
#[derive(Debug, Clone)]
pub struct FaissSq4 {
    num_vectors: usize,
    dim: usize,
    stride_bytes: usize,
    metric: MetricType,
    vmin: Vec<f32>,
    vstep: Vec<f32>,
    codes: Vec<u8>,
}

impl FaissSq4 {
    pub fn train_and_add(
        vectors: &[f32],
        num_vectors: usize,
        dim: usize,
        metric: MetricType,
    ) -> Self {
        assert!(dim > 0, "dim must be > 0");
        assert_eq!(vectors.len(), num_vectors * dim);

        let (vmin, vstep) = train_per_dim_bounds(vectors, num_vectors, dim, 15.0);
        let stride_bytes = (dim + 1) / 2;
        let mut codes = vec![0u8; num_vectors * stride_bytes];

        let blocks16 = dim / 16;
        let tail_start = blocks16 * 16;

        for i in 0..num_vectors {
            let row = &vectors[i * dim..(i + 1) * dim];
            let dst = &mut codes[i * stride_bytes..(i + 1) * stride_bytes];

            let q_nibble = |d: usize| -> u8 {
                let step = vstep[d];
                if step > 1e-20 {
                    ((row[d] - vmin[d]) / step).round().clamp(0.0, 15.0) as u8
                } else {
                    0
                }
            };

            for b in 0..blocks16 {
                let d_off = b * 16;
                let b_off = b * 8;
                for j in 0..8 {
                    let lo = q_nibble(d_off + j) & 0x0F;
                    let hi = q_nibble(d_off + 8 + j) & 0x0F;
                    dst[b_off + j] = lo | (hi << 4);
                }
            }

            let mut d = tail_start;
            let mut b_pos = blocks16 * 8;
            while d < dim {
                let lo = q_nibble(d) & 0x0F;
                let hi = if d + 1 < dim {
                    q_nibble(d + 1) & 0x0F
                } else {
                    0
                };
                dst[b_pos] = lo | (hi << 4);
                d += 2;
                b_pos += 1;
            }
        }

        Self {
            num_vectors,
            dim,
            stride_bytes,
            metric,
            vmin,
            vstep,
            codes,
        }
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.codes.len() + (self.vmin.len() + self.vstep.len()) * core::mem::size_of::<f32>()
    }

    pub fn reconstruct(&self, id: usize) -> Vec<f32> {
        assert!(id < self.num_vectors);
        let packed = &self.codes[id * self.stride_bytes..(id + 1) * self.stride_bytes];
        let mut out = vec![0.0f32; self.dim];
        let blocks16 = self.dim / 16;
        for b in 0..blocks16 {
            let d_off = b * 16;
            let b_off = b * 8;
            for j in 0..8 {
                let byte = packed[b_off + j];
                out[d_off + j] = self.vmin[d_off + j] + ((byte & 0x0F) as f32) * self.vstep[d_off + j];
                out[d_off + 8 + j] = self.vmin[d_off + 8 + j]
                    + ((byte >> 4) as f32) * self.vstep[d_off + 8 + j];
            }
        }
        let mut d = blocks16 * 16;
        let mut b_pos = blocks16 * 8;
        while d < self.dim {
            let byte = packed[b_pos];
            out[d] = self.vmin[d] + ((byte & 0x0F) as f32) * self.vstep[d];
            if d + 1 < self.dim {
                out[d + 1] = self.vmin[d + 1] + ((byte >> 4) as f32) * self.vstep[d + 1];
            }
            d += 2;
            b_pos += 1;
        }
        out
    }

    fn score_scalar(&self, packed: &[u8], q_aux: &[f32], q_base: f32) -> f32 {
        let blocks16 = self.dim / 16;
        let mut sum = 0.0f32;
        match self.metric {
            MetricType::L2 => {
                for b in 0..blocks16 {
                    let d_off = b * 16;
                    let b_off = b * 8;
                    for j in 0..8 {
                        let byte = packed[b_off + j];
                        let d0 = q_aux[d_off + j] - ((byte & 0x0F) as f32) * self.vstep[d_off + j];
                        let d1 = q_aux[d_off + 8 + j]
                            - ((byte >> 4) as f32) * self.vstep[d_off + 8 + j];
                        sum += d0 * d0 + d1 * d1;
                    }
                }
                let mut d = blocks16 * 16;
                let mut b_pos = blocks16 * 8;
                while d < self.dim {
                    let byte = packed[b_pos];
                    let d0 = q_aux[d] - ((byte & 0x0F) as f32) * self.vstep[d];
                    sum += d0 * d0;
                    if d + 1 < self.dim {
                        let d1 = q_aux[d + 1] - ((byte >> 4) as f32) * self.vstep[d + 1];
                        sum += d1 * d1;
                    }
                    d += 2;
                    b_pos += 1;
                }
                sum
            }
            MetricType::InnerProduct => {
                for b in 0..blocks16 {
                    let d_off = b * 16;
                    let b_off = b * 8;
                    for j in 0..8 {
                        let byte = packed[b_off + j];
                        sum += ((byte & 0x0F) as f32) * q_aux[d_off + j]
                            + ((byte >> 4) as f32) * q_aux[d_off + 8 + j];
                    }
                }
                let mut d = blocks16 * 16;
                let mut b_pos = blocks16 * 8;
                while d < self.dim {
                    let byte = packed[b_pos];
                    sum += ((byte & 0x0F) as f32) * q_aux[d];
                    if d + 1 < self.dim {
                        sum += ((byte >> 4) as f32) * q_aux[d + 1];
                    }
                    d += 2;
                    b_pos += 1;
                }
                q_base + sum
            }
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn score_avx2(&self, packed: &[u8], q_aux: &[f32], q_base: f32) -> f32 {
        let blocks16 = self.dim / 16;
        let pp = packed.as_ptr();
        let qp = q_aux.as_ptr();
        let sp = self.vstep.as_ptr();
        let mask_0f = _mm_set1_epi8(0x0F);

        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();

        match self.metric {
            MetricType::L2 => {
                for b in 0..blocks16 {
                    let d_off = b * 16;
                    let raw8 = _mm_loadl_epi64(pp.add(b * 8) as *const __m128i);
                    let lo8 = _mm_and_si128(raw8, mask_0f);
                    let hi8 = _mm_and_si128(_mm_srli_epi16(raw8, 4), mask_0f);

                    let c0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo8));
                    let c1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi8));

                    let diff0 = _mm256_sub_ps(
                        _mm256_loadu_ps(qp.add(d_off)),
                        _mm256_mul_ps(c0, _mm256_loadu_ps(sp.add(d_off))),
                    );
                    let diff1 = _mm256_sub_ps(
                        _mm256_loadu_ps(qp.add(d_off + 8)),
                        _mm256_mul_ps(c1, _mm256_loadu_ps(sp.add(d_off + 8))),
                    );

                    acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(diff0, diff0));
                    acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(diff1, diff1));
                }

                let mut sum = hsum_ps_avx2(_mm256_add_ps(acc0, acc1));
                let mut d = blocks16 * 16;
                let mut b_pos = blocks16 * 8;
                while d < self.dim {
                    let byte = *pp.add(b_pos);
                    let d0 = *qp.add(d) - ((byte & 0x0F) as f32) * (*sp.add(d));
                    sum += d0 * d0;
                    if d + 1 < self.dim {
                        let d1 = *qp.add(d + 1) - ((byte >> 4) as f32) * (*sp.add(d + 1));
                        sum += d1 * d1;
                    }
                    d += 2;
                    b_pos += 1;
                }
                sum
            }
            MetricType::InnerProduct => {
                for b in 0..blocks16 {
                    let d_off = b * 16;
                    let raw8 = _mm_loadl_epi64(pp.add(b * 8) as *const __m128i);
                    let lo8 = _mm_and_si128(raw8, mask_0f);
                    let hi8 = _mm_and_si128(_mm_srli_epi16(raw8, 4), mask_0f);

                    let c0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo8));
                    let c1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi8));

                    acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(c0, _mm256_loadu_ps(qp.add(d_off))));
                    acc1 = _mm256_add_ps(
                        acc1,
                        _mm256_mul_ps(c1, _mm256_loadu_ps(qp.add(d_off + 8))),
                    );
                }

                let mut sum = hsum_ps_avx2(_mm256_add_ps(acc0, acc1));
                let mut d = blocks16 * 16;
                let mut b_pos = blocks16 * 8;
                while d < self.dim {
                    let byte = *pp.add(b_pos);
                    sum += ((byte & 0x0F) as f32) * (*qp.add(d));
                    if d + 1 < self.dim {
                        sum += ((byte >> 4) as f32) * (*qp.add(d + 1));
                    }
                    d += 2;
                    b_pos += 1;
                }
                q_base + sum
            }
        }
    }

    pub fn search(&self, query: &[f32], k: usize) -> Vec<(usize, f32)> {
        assert_eq!(query.len(), self.dim);
        if k == 0 || self.num_vectors == 0 {
            return Vec::new();
        }
        let mut acc = TopKAccumulator::new(k.min(self.num_vectors), self.metric);

        let (q_aux, q_base): (Vec<f32>, f32) = match self.metric {
            MetricType::L2 => (
                (0..self.dim).map(|d| query[d] - self.vmin[d]).collect(),
                0.0,
            ),
            MetricType::InnerProduct => {
                let mut base = 0.0f32;
                let mut scaled = Vec::with_capacity(self.dim);
                for d in 0..self.dim {
                    base += query[d] * self.vmin[d];
                    scaled.push(query[d] * self.vstep[d]);
                }
                (scaled, base)
            }
        };

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let use_avx2 = std::is_x86_feature_detected!("avx2");
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        let use_avx2 = false;

        if use_avx2 {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            unsafe {
                for i in 0..self.num_vectors {
                    let packed = &self.codes[i * self.stride_bytes..(i + 1) * self.stride_bytes];
                    acc.push(i, self.score_avx2(packed, &q_aux, q_base));
                }
            }
        } else {
            for i in 0..self.num_vectors {
                let packed = &self.codes[i * self.stride_bytes..(i + 1) * self.stride_bytes];
                acc.push(i, self.score_scalar(packed, &q_aux, q_base));
            }
        }

        acc.into_sorted_vec()
    }
}
