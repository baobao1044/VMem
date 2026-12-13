// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Layer 1E: Linear-Trend `FOR + Slope` + 8-Lane SIMD BitPacking (`SimdForSlopeArray`).
//!
//! Decomposes each 256-element block `B` (`i in 0..blen`) via exact integer fixed-point trend:
//! $$x_i = \text{base}_B + \left((m_B \cdot i) \gg 8\right) + \delta_i, \quad \delta_i \in [0, 2^{b_B} - 1]$$
//! where $m_B \in [-8{,}000{,}000, +8{,}000{,}000]$ (`|m_B * 255| < i32::MAX`, enabling single-instruction
//! AVX2 `_mm256_mullo_epi32` + `_mm256_srai_epi32(..., 8)` in-register trend synthesis!).
//!
//! Homomorphic Summation Property:
//! $$\sum_{i=0}^{\text{blen}-1} x_i = \underbrace{\sum_{i=0}^{\text{blen}-1} \left(\text{base}_B + ((m_B \cdot i) \gg 8)\right)}_{\text{precomputed } \texttt{trend\_sum: u64}} + \sum_{i=0}^{\text{blen}-1} \delta_i$$
//! Because tail slots `blen..256` store `delta_i = 0`, `sum_u64` adds `trend_sum` in `O(1)` per block
//! and sums `delta_i` directly in YMM registers with **zero per-element trend evaluation**.

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use crate::for_pack::{
    hsum_epi64_avx2, pack_block_256, unpack_block_256_avx2, unpack_block_256_scalar,
};

const BLOCK_LEN: usize = 256;
const MAX_ABS_SLOPE_Q8: i64 = 8_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ForSlopeBlockMeta {
    pub base: u32,
    pub slope_q8: i32,
    pub true_min: u32,
    pub true_max: u32,
    pub trend_sum: u64,
    pub payload_offset: u32,
    pub bit_width: u8,
}

/// 256-tuple Linear-Trend `FOR + Slope` + 8-lane SIMD-BitPacked `u32` column.
#[derive(Debug, Clone)]
pub struct SimdForSlopeArray {
    len: usize,
    metas: Vec<ForSlopeBlockMeta>,
    payload: Vec<u8>,
}

#[inline]
fn median3(a: u32, b: u32, c: u32) -> u32 {
    a.max(b).min(a.min(b).max(c))
}

#[inline]
fn estimate_slope_q8(chunk: &[u32]) -> i32 {
    let n = chunk.len();
    if n < 4 {
        return 0;
    }
    let (i0, y0, i1, y1) = if n >= 16 {
        let a = n / 8;
        let b = (n * 7) / 8 - 2;
        (
            (a + 1) as i64,
            median3(chunk[a], chunk[a + 1], chunk[a + 2]) as i64,
            (b + 1) as i64,
            median3(chunk[b], chunk[b + 1], chunk[b + 2]) as i64,
        )
    } else {
        (0i64, chunk[0] as i64, (n - 1) as i64, chunk[n - 1] as i64)
    };
    let dx = (i1 - i0).max(1);
    let dy = y1 - y0;
    let m = (dy * 256 + (if dy >= 0 { dx / 2 } else { -dx / 2 })) / dx;
    m.clamp(-MAX_ABS_SLOPE_Q8, MAX_ABS_SLOPE_Q8) as i32
}

#[inline]
fn evaluate_slope_candidate(chunk: &[u32], slope_q8: i32) -> Option<(u32, u8, u64)> {
    let m = slope_q8 as i64;
    let mut z_min = i64::MAX;
    let mut z_max = i64::MIN;
    for (i, &v) in chunk.iter().enumerate() {
        let t = (m * (i as i64)) >> 8;
        let z = (v as i64) - t;
        if z < z_min {
            z_min = z;
        }
        if z > z_max {
            z_max = z;
        }
    }
    if !(0..=u32::MAX as i64).contains(&z_min) {
        return None;
    }
    let max_delta = z_max - z_min;
    if max_delta > u32::MAX as i64 {
        return None;
    }
    let base = z_min as u32;
    let mut trend_sum = 0u64;
    for i in 0..chunk.len() {
        let y_hat = (base as i64) + ((m * (i as i64)) >> 8);
        if !(0..=u32::MAX as i64).contains(&y_hat) {
            return None;
        }
        trend_sum += y_hat as u64;
    }
    let md = max_delta as u32;
    let bw = if md == 0 {
        0
    } else {
        (32 - md.leading_zeros()) as u8
    };
    Some((base, bw, trend_sum))
}

impl SimdForSlopeArray {
    /// Compresses `data` into 256-tuple blocks, automatically choosing between flat `FOR` (`slope_q8 == 0`)
    /// and linear-trend `FOR + Slope` (`slope_q8 != 0`) per block whenever slope reduces bit-width.
    pub fn from_slice(data: &[u32]) -> Self {
        if data.is_empty() {
            return Self {
                len: 0,
                metas: Vec::new(),
                payload: Vec::new(),
            };
        }

        let num_blocks = data.len().div_ceil(BLOCK_LEN);
        let mut metas = Vec::with_capacity(num_blocks);
        let mut total_payload_bytes = 0usize;

        for chunk in data.chunks(BLOCK_LEN) {
            let mut true_min = u32::MAX;
            let mut true_max = 0u32;
            for &v in chunk {
                if v < true_min {
                    true_min = v;
                }
                if v > true_max {
                    true_max = v;
                }
            }
            let flat_delta = true_max - true_min;
            let bw_flat = if flat_delta == 0 {
                0u8
            } else {
                (32 - flat_delta.leading_zeros()) as u8
            };

            let mut best_base = true_min;
            let mut best_slope = 0i32;
            let mut best_bw = bw_flat;
            let mut best_trend_sum = (chunk.len() as u64) * (true_min as u64);

            if bw_flat > 0 {
                let est_m = estimate_slope_q8(chunk);
                if est_m != 0 {
                    let candidates: &[i32] = if est_m.abs() <= 64 {
                        &[est_m - 1, est_m, est_m + 1]
                    } else {
                        std::slice::from_ref(&est_m)
                    };
                    for &cand_m in candidates {
                        if cand_m == 0 {
                            continue;
                        }
                        if let Some((s_base, s_bw, s_tsum)) =
                            evaluate_slope_candidate(chunk, cand_m)
                        {
                            if s_bw < best_bw {
                                best_base = s_base;
                                best_slope = cand_m;
                                best_bw = s_bw;
                                best_trend_sum = s_tsum;
                            }
                        }
                    }
                }
            }

            let payload_offset = total_payload_bytes as u32;
            total_payload_bytes += 32 * (best_bw as usize);
            metas.push(ForSlopeBlockMeta {
                base: best_base,
                slope_q8: best_slope,
                true_min,
                true_max,
                trend_sum: best_trend_sum,
                payload_offset,
                bit_width: best_bw,
            });
        }

        let mut payload = vec![0u8; total_payload_bytes];
        let mut deltas = [0u32; BLOCK_LEN];

        for (b_idx, chunk) in data.chunks(BLOCK_LEN).enumerate() {
            let meta = &metas[b_idx];
            let bw = meta.bit_width;
            if bw == 0 {
                continue;
            }
            let m = meta.slope_q8 as i64;
            let base = meta.base as i64;
            for (i, &v) in chunk.iter().enumerate() {
                let y_hat = base + ((m * (i as i64)) >> 8);
                deltas[i] = ((v as i64) - y_hat) as u32;
            }
            if chunk.len() < BLOCK_LEN {
                deltas[chunk.len()..BLOCK_LEN].fill(0);
            }
            let off = meta.payload_offset as usize;
            pack_block_256(&deltas, bw, &mut payload[off..off + 32 * (bw as usize)]);
        }

        Self {
            len: data.len(),
            metas,
            payload,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn logical_bytes(&self) -> usize {
        self.len * std::mem::size_of::<u32>()
    }

    #[inline]
    pub fn compressed_bytes(&self) -> usize {
        self.payload.len() + self.metas.len() * std::mem::size_of::<ForSlopeBlockMeta>()
    }

    #[inline]
    pub fn block_metas(&self) -> &[ForSlopeBlockMeta] {
        &self.metas
    }

    #[inline]
    pub fn sloped_blocks(&self) -> usize {
        self.metas.iter().filter(|m| m.slope_q8 != 0).count()
    }

    /// O(1) random read of element `idx` without unpacking neighboring elements.
    #[inline]
    pub fn get(&self, idx: usize) -> u32 {
        assert!(idx < self.len, "SimdForSlopeArray::get out of bounds");
        let b_idx = idx >> 8;
        let in_block = idx & 255;
        let meta = &self.metas[b_idx];
        let y_hat = (meta.base as i64) + (((meta.slope_q8 as i64) * (in_block as i64)) >> 8);
        let bw = meta.bit_width;
        if bw == 0 {
            return y_hat as u32;
        }
        let g = in_block >> 3;
        let lane = in_block & 7;
        let bit_pos = g * (bw as usize);
        let w_idx = bit_pos >> 5;
        let shift = bit_pos & 31;
        let mask = if bw == 32 { u32::MAX } else { (1u32 << bw) - 1 };
        let byte_off0 = (meta.payload_offset as usize) + w_idx * 32 + lane * 4;
        let w0 = u32::from_le_bytes(self.payload[byte_off0..byte_off0 + 4].try_into().unwrap());
        let delta = if shift + (bw as usize) <= 32 {
            (w0 >> shift) & mask
        } else {
            let w1 = u32::from_le_bytes(
                self.payload[byte_off0 + 32..byte_off0 + 36]
                    .try_into()
                    .unwrap(),
            );
            ((w0 >> shift) | (w1 << (32 - shift))) & mask
        };
        (y_hat + delta as i64) as u32
    }

    /// Reconstructs all elements into a contiguous `Vec<u32>`.
    pub fn to_vec(&self) -> Vec<u32> {
        let mut out = vec![0u32; self.len];
        if self.len == 0 {
            return out;
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                unsafe {
                    self.decode_all_avx2(&mut out);
                }
                return out;
            }
        }
        self.decode_all_scalar(&mut out);
        out
    }

    /// Homomorphic `sum_u64` (`O(1)` precomputed `trend_sum` + in-register AVX2 residual sum).
    pub fn sum_u64(&self) -> u64 {
        self.sum_u64_block_range(0, self.metas.len())
    }

    /// Homomorphic `sum_u64` over 256-tuple block range `[b_start..b_end)` in AVX2 registers.
    pub fn sum_u64_block_range(&self, b_start: usize, b_end: usize) -> u64 {
        let end = b_end.min(self.metas.len());
        if self.len == 0 || b_start >= end {
            return 0;
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                return unsafe { self.sum_u64_range_avx2(b_start, end) };
            }
        }
        self.sum_u64_range_scalar(b_start, end)
    }

    /// ZoneMap-pruned compressed-domain `count_ge(threshold)`.
    pub fn count_ge(&self, threshold: u32) -> usize {
        if self.len == 0 {
            return 0;
        }
        if threshold == 0 {
            return self.len;
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                return unsafe { self.count_ge_avx2(threshold) };
            }
        }
        self.count_ge_scalar(threshold)
    }

    pub(crate) fn decode_all_scalar(&self, out: &mut [u32]) {
        let mut buf = [0u32; BLOCK_LEN];
        for (b_idx, meta) in self.metas.iter().enumerate() {
            let start = b_idx * BLOCK_LEN;
            let blen = (self.len - start).min(BLOCK_LEN);
            if meta.bit_width == 0 {
                buf[..blen].fill(0);
            } else {
                let off = meta.payload_offset as usize;
                unpack_block_256_scalar(
                    &self.payload[off..off + 32 * (meta.bit_width as usize)],
                    0,
                    meta.bit_width,
                    &mut buf,
                );
            }
            let base = meta.base as i64;
            let m = meta.slope_q8 as i64;
            for i in 0..blen {
                let y_hat = base + ((m * (i as i64)) >> 8);
                out[start + i] = (y_hat + buf[i] as i64) as u32;
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn sum_u64_scalar(&self) -> u64 {
        self.sum_u64_range_scalar(0, self.metas.len())
    }

    pub(crate) fn sum_u64_range_scalar(&self, b_start: usize, b_end: usize) -> u64 {
        let mut total = 0u64;
        let mut buf = [0u32; BLOCK_LEN];
        for b_idx in b_start..b_end {
            let meta = &self.metas[b_idx];
            let blen = (self.len - b_idx * BLOCK_LEN).min(BLOCK_LEN);
            total = total.wrapping_add(meta.trend_sum);
            if meta.bit_width > 0 {
                let off = meta.payload_offset as usize;
                unpack_block_256_scalar(
                    &self.payload[off..off + 32 * (meta.bit_width as usize)],
                    0,
                    meta.bit_width,
                    &mut buf,
                );
                for &d in &buf[..blen] {
                    total = total.wrapping_add(d as u64);
                }
            }
        }
        total
    }

    pub(crate) fn count_ge_scalar(&self, threshold: u32) -> usize {
        let mut count = 0usize;
        let mut buf = [0u32; BLOCK_LEN];
        for (b_idx, meta) in self.metas.iter().enumerate() {
            let blen = (self.len - b_idx * BLOCK_LEN).min(BLOCK_LEN);
            if threshold <= meta.true_min {
                count += blen;
                continue;
            }
            if threshold > meta.true_max {
                continue;
            }
            if meta.bit_width == 0 {
                buf[..blen].fill(0);
            } else {
                let off = meta.payload_offset as usize;
                unpack_block_256_scalar(
                    &self.payload[off..off + 32 * (meta.bit_width as usize)],
                    0,
                    meta.bit_width,
                    &mut buf,
                );
            }
            let base = meta.base as i64;
            let m = meta.slope_q8 as i64;
            for i in 0..blen {
                let v = ((base + ((m * (i as i64)) >> 8)) + buf[i] as i64) as u32;
                if v >= threshold {
                    count += 1;
                }
            }
        }
        count
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn decode_block_256_avx2(&self, meta: &ForSlopeBlockMeta, dst_ptr: *mut u32) {
        if meta.bit_width == 0 {
            let vbase = _mm256_set1_epi32(meta.base as i32);
            if meta.slope_q8 == 0 {
                for g in 0..32 {
                    _mm256_storeu_si256(dst_ptr.add(g * 8) as *mut __m256i, vbase);
                }
            } else {
                let vm = _mm256_set1_epi32(meta.slope_q8);
                let mut vidx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
                let vstep = _mm256_set1_epi32(8);
                for g in 0..32 {
                    let t = _mm256_srai_epi32(_mm256_mullo_epi32(vm, vidx), 8);
                    _mm256_storeu_si256(
                        dst_ptr.add(g * 8) as *mut __m256i,
                        _mm256_add_epi32(vbase, t),
                    );
                    vidx = _mm256_add_epi32(vidx, vstep);
                }
            }
            return;
        }

        let packed_ptr = self.payload.as_ptr().add(meta.payload_offset as usize);
        unpack_block_256_avx2(packed_ptr, meta.base, meta.bit_width, dst_ptr);
        if meta.slope_q8 != 0 {
            let vm = _mm256_set1_epi32(meta.slope_q8);
            let mut vidx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
            let vstep = _mm256_set1_epi32(8);
            for g in 0..32 {
                let p = dst_ptr.add(g * 8) as *mut __m256i;
                let cur = _mm256_loadu_si256(p);
                let t = _mm256_srai_epi32(_mm256_mullo_epi32(vm, vidx), 8);
                _mm256_storeu_si256(p, _mm256_add_epi32(cur, t));
                vidx = _mm256_add_epi32(vidx, vstep);
            }
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn decode_all_avx2(&self, out: &mut [u32]) {
        let mut buf = [0u32; BLOCK_LEN];
        for (b_idx, meta) in self.metas.iter().enumerate() {
            let start = b_idx * BLOCK_LEN;
            let blen = (self.len - start).min(BLOCK_LEN);
            if blen == BLOCK_LEN {
                self.decode_block_256_avx2(meta, out.as_mut_ptr().add(start));
            } else {
                self.decode_block_256_avx2(meta, buf.as_mut_ptr());
                out[start..start + blen].copy_from_slice(&buf[..blen]);
            }
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn sum_u64_range_avx2(&self, b_start: usize, b_end: usize) -> u64 {
        let mask_lo32 = _mm256_set1_epi64x(0x0000_0000_FFFF_FFFF);
        let mut total = 0u64;
        let mut buf = [0u32; BLOCK_LEN];
        for meta in &self.metas[b_start..b_end] {
            total = total.wrapping_add(meta.trend_sum);
            if meta.bit_width == 0 {
                continue;
            }
            let packed_ptr = self.payload.as_ptr().add(meta.payload_offset as usize);
            // Tail padding deltas [blen..256) are guaranteed 0!
            unpack_block_256_avx2(packed_ptr, 0, meta.bit_width, buf.as_mut_ptr());
            let mut acc64 = _mm256_setzero_si256();
            let p = buf.as_ptr() as *const __m256i;
            for g in 0..32 {
                let v = _mm256_loadu_si256(p.add(g));
                acc64 = _mm256_add_epi64(
                    acc64,
                    _mm256_add_epi64(_mm256_and_si256(v, mask_lo32), _mm256_srli_epi64(v, 32)),
                );
            }
            total = total.wrapping_add(hsum_epi64_avx2(acc64));
        }
        total
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn count_ge_avx2(&self, threshold: u32) -> usize {
        let vthr = _mm256_set1_epi32(threshold as i32);
        let mask_lo32 = _mm256_set1_epi64x(0x0000_0000_FFFF_FFFF);
        let mut count = 0usize;
        let mut buf = [0u32; BLOCK_LEN];

        for (b_idx, meta) in self.metas.iter().enumerate() {
            let blen = (self.len - b_idx * BLOCK_LEN).min(BLOCK_LEN);
            if threshold <= meta.true_min {
                count += blen;
                continue;
            }
            if threshold > meta.true_max {
                continue;
            }
            self.decode_block_256_avx2(meta, buf.as_mut_ptr());
            if blen == BLOCK_LEN {
                let mut cnt32 = _mm256_setzero_si256();
                let p = buf.as_ptr() as *const __m256i;
                for g in 0..32 {
                    let v = _mm256_loadu_si256(p.add(g));
                    let ge = _mm256_cmpeq_epi32(_mm256_max_epu32(v, vthr), v);
                    cnt32 = _mm256_sub_epi32(cnt32, ge);
                }
                let sum64 = _mm256_add_epi64(
                    _mm256_and_si256(cnt32, mask_lo32),
                    _mm256_srli_epi64(cnt32, 32),
                );
                count += hsum_epi64_avx2(sum64) as usize;
            } else {
                for &v in &buf[..blen] {
                    if v >= threshold {
                        count += 1;
                    }
                }
            }
        }
        count
    }
}
