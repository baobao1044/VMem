// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! `FastLanes1024`: VLDB '23 (Afroozeh & Boncz) Unified Transposed 1024-Tuple 8-Lane SIMD
//! Bit-Packing + Cost-Optimal PFOR Sparse Exceptions.
//!
//! Layout per 1024-tuple block (`bit_width = bw in 0..=32`):
//! - Logical element `in_block = 8 * t + lane` (`t in 0..128`, `lane in 0..8`) is placed
//!   exclusively inside 32-bit AVX2 `lane`.
//! - Within each lane independently, 128 `bw`-bit unsigned values occupy `128 * bw` bits =
//!   `4 * bw` 32-bit words (`128 * bw` bytes across all 8 lanes = `4 * bw` `__m256i` vectors).
//! - Sparse PFOR outliers (`delta_i >= 2^bw`, capped at `<= 64` per 1024-block) store `0` in their
//!   packed `bw`-bit slot and `(in_block as u16, full_delta: u32)` in `exc_indices` / `exc_deltas`.
//!   Tail padding slots (`block_len..1024`) also store `0` in their packed `bw`-bit slot.
//! - Unpacking uses AVX2 `_mm256_srlv_epi32` / `_mm256_srli_epi32` completely inside each lane
//!   with ZERO cross-lane permutes (`vperm*` / `vpshuf*`), executing `sum_u64` and `count_ge`
//!   entirely in YMM registers!

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::native_narrow::hsum_u64_avx2;

pub const FL_BLOCK_LEN: usize = 1024;
const MAX_PFOR_EXCEPTIONS_PER_BLOCK: usize = 64;

/// Compact per-1024-tuple block descriptor for [`FastLanes1024`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FastLanesBlockMeta {
    pub base: u32,
    pub max_delta: u32,
    pub bit_width: u8,
    pub payload_offset: u32,
    pub exc_start: u32,
    pub exc_len: u16,
}

/// VLDB '23 FastLanes 1024-tuple transposed 8-lane bit-packed + PFOR column.
#[derive(Debug, Clone)]
pub struct FastLanes1024 {
    len: usize,
    metas: Vec<FastLanesBlockMeta>,
    payload: Vec<u8>,
    exc_indices: Vec<u16>,
    exc_deltas: Vec<u32>,
}

impl FastLanes1024 {
    /// Compresses `data` into 1024-tuple transposed 8-lane FastLanes blocks with cost-optimal
    /// PFOR exception selection.
    pub fn from_slice(data: &[u32]) -> Self {
        if data.is_empty() {
            return Self {
                len: 0,
                metas: Vec::new(),
                payload: Vec::new(),
                exc_indices: Vec::new(),
                exc_deltas: Vec::new(),
            };
        }

        let num_blocks = data.len().div_ceil(FL_BLOCK_LEN);
        let mut metas = Vec::with_capacity(num_blocks);
        let mut payload = Vec::new();
        let mut exc_indices = Vec::new();
        let mut exc_deltas = Vec::new();
        let mut packed_buf = [0u32; FL_BLOCK_LEN];

        for chunk in data.chunks(FL_BLOCK_LEN) {
            let (base, max_delta, bw) = choose_optimal_pfor_width_1024(chunk);
            let payload_offset = payload.len() as u32;
            let exc_start = exc_indices.len() as u32;

            packed_buf.fill(0);
            let limit: u64 = if bw == 32 {
                (u32::MAX as u64) + 1
            } else if bw == 0 {
                1
            } else {
                1u64 << bw
            };

            for (i, &v) in chunk.iter().enumerate() {
                let d = v - base;
                if bw == 0 {
                    if d > 0 {
                        exc_indices.push(i as u16);
                        exc_deltas.push(d);
                    }
                } else if (d as u64) < limit {
                    packed_buf[i] = d;
                } else {
                    // Store `0` in packed slot; exact `d` goes to sparse PFOR patch list!
                    packed_buf[i] = 0;
                    exc_indices.push(i as u16);
                    exc_deltas.push(d);
                }
            }

            let block_bytes = 128 * (bw as usize);
            if block_bytes > 0 {
                let start = payload.len();
                payload.resize(start + block_bytes, 0);
                pack_1024_8lane(&packed_buf, bw, &mut payload[start..start + block_bytes]);
            }

            let exc_len = (exc_indices.len() as u32 - exc_start) as u16;
            metas.push(FastLanesBlockMeta {
                base,
                max_delta,
                bit_width: bw,
                payload_offset,
                exc_start,
                exc_len,
            });
        }

        Self {
            len: data.len(),
            metas,
            payload,
            exc_indices,
            exc_deltas,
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
    pub fn block_metas(&self) -> &[FastLanesBlockMeta] {
        &self.metas
    }

    #[inline]
    pub fn total_exceptions(&self) -> usize {
        self.exc_deltas.len()
    }

    #[inline]
    pub fn compressed_bytes(&self) -> usize {
        self.payload.len()
            + self.metas.len() * std::mem::size_of::<FastLanesBlockMeta>()
            + self.exc_indices.len() * std::mem::size_of::<u16>()
            + self.exc_deltas.len() * std::mem::size_of::<u32>()
    }

    #[inline]
    fn block_len(&self, b_idx: usize) -> usize {
        (self.len - b_idx * FL_BLOCK_LEN).min(FL_BLOCK_LEN)
    }

    /// O(1) random element extraction directly from the target lane + binary-searched exception list.
    #[inline]
    pub fn get(&self, idx: usize) -> u32 {
        assert!(
            idx < self.len,
            "FastLanes1024::get index {} out of bounds for len {}",
            idx,
            self.len
        );
        let b_idx = idx >> 10;
        let in_block = idx & 1023;
        let meta = &self.metas[b_idx];

        if meta.exc_len > 0 {
            let start = meta.exc_start as usize;
            let end = start + meta.exc_len as usize;
            if let Ok(pos) = self.exc_indices[start..end].binary_search(&(in_block as u16)) {
                return meta.base + self.exc_deltas[start + pos];
            }
        }

        if meta.bit_width == 0 {
            return meta.base;
        }
        let block_off = meta.payload_offset as usize;
        let delta = get_1024_8lane(
            &self.payload[block_off..block_off + 128 * (meta.bit_width as usize)],
            meta.bit_width,
            in_block,
        );
        meta.base + delta
    }

    pub fn to_vec(&self) -> Vec<u32> {
        (0..self.len).map(|i| self.get(i)).collect()
    }

    /// In-register AVX2 `sum_u64` across 8 independent 32-bit transposed lanes with zero permutes.
    pub fn sum_u64(&self) -> u64 {
        if self.len == 0 {
            return 0;
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                return unsafe { self.sum_u64_avx2() };
            }
        }
        self.sum_u64_scalar()
    }

    pub fn sum_u64_scalar(&self) -> u64 {
        let mut total = 0u64;
        for (b_idx, meta) in self.metas.iter().enumerate() {
            let blen = self.block_len(b_idx);
            total += (blen as u64) * (meta.base as u64);
            if meta.bit_width > 0 {
                let off = meta.payload_offset as usize;
                let slice = &self.payload[off..off + 128 * (meta.bit_width as usize)];
                total += sum_1024_8lane_scalar(slice, meta.bit_width);
            }
        }
        let exc_sum: u64 = self.exc_deltas.iter().map(|&d| d as u64).sum();
        total + exc_sum
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn sum_u64_avx2(&self) -> u64 {
        let mut total = 0u64;
        let base_ptr = self.payload.as_ptr();
        for (b_idx, meta) in self.metas.iter().enumerate() {
            let blen = self.block_len(b_idx);
            total += (blen as u64) * (meta.base as u64);
            if meta.bit_width > 0 {
                let ptr = base_ptr.add(meta.payload_offset as usize);
                total += unpack_sum_1024_avx2(ptr, meta.bit_width);
            }
        }
        let exc_sum: u64 = self.exc_deltas.iter().map(|&d| d as u64).sum();
        total + exc_sum
    }

    /// In-register AVX2 `count_ge(threshold)` with block ZoneMap pruning and zero permutes.
    pub fn count_ge(&self, threshold: u32) -> usize {
        if self.len == 0 {
            return 0;
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                return unsafe { self.count_ge_avx2(threshold) };
            }
        }
        self.count_ge_scalar(threshold)
    }

    pub fn count_ge_scalar(&self, threshold: u32) -> usize {
        let mut count = 0usize;
        for (b_idx, meta) in self.metas.iter().enumerate() {
            let blen = self.block_len(b_idx);
            if threshold <= meta.base {
                count += blen;
                continue;
            }
            let target_delta = threshold - meta.base;
            if target_delta > meta.max_delta {
                continue;
            }
            let bw = meta.bit_width;
            let packed_limit: u64 = if bw == 32 {
                (u32::MAX as u64) + 1
            } else if bw == 0 {
                0
            } else {
                1u64 << bw
            };
            if bw > 0 && (target_delta as u64) < packed_limit {
                let off = meta.payload_offset as usize;
                let slice = &self.payload[off..off + 128 * (bw as usize)];
                count += count_ge_1024_8lane_scalar(slice, bw, target_delta);
            }
            if meta.exc_len > 0 {
                let start = meta.exc_start as usize;
                let end = start + meta.exc_len as usize;
                for &ed in &self.exc_deltas[start..end] {
                    if ed >= target_delta {
                        count += 1;
                    }
                }
            }
        }
        count
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn count_ge_avx2(&self, threshold: u32) -> usize {
        let mut count = 0usize;
        let base_ptr = self.payload.as_ptr();

        for (b_idx, meta) in self.metas.iter().enumerate() {
            let blen = self.block_len(b_idx);
            if threshold <= meta.base {
                count += blen;
                continue;
            }
            let target_delta = threshold - meta.base;
            if target_delta > meta.max_delta {
                continue;
            }
            let bw = meta.bit_width;
            let packed_limit: u64 = if bw == 32 {
                (u32::MAX as u64) + 1
            } else if bw == 0 {
                0
            } else {
                1u64 << bw
            };
            if bw > 0 && (target_delta as u64) < packed_limit {
                let ptr = base_ptr.add(meta.payload_offset as usize);
                count += unpack_count_ge_1024_avx2(ptr, bw, target_delta);
            }
            if meta.exc_len > 0 {
                let start = meta.exc_start as usize;
                let end = start + meta.exc_len as usize;
                for &ed in &self.exc_deltas[start..end] {
                    if ed >= target_delta {
                        count += 1;
                    }
                }
            }
        }
        count
    }
}

// ============================================================================
// Shared 1024-Tuple 8-Lane Transposed Bit-Packing Primitives (reused by Vortex!)
// ============================================================================

pub(crate) fn choose_optimal_pfor_width_1024(chunk: &[u32]) -> (u32, u32, u8) {
    let mut min_v = u32::MAX;
    let mut max_v = 0u32;
    for &v in chunk {
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
    }
    let max_delta = max_v - min_v;
    if max_delta == 0 {
        return (min_v, 0, 0);
    }

    let mut hist = [0usize; 33];
    for &v in chunk {
        let d = v - min_v;
        let b = if d == 0 {
            0
        } else {
            (32 - d.leading_zeros()) as usize
        };
        hist[b] += 1;
    }

    let max_bw = (32 - max_delta.leading_zeros()) as usize;
    let mut best_bw = max_bw as u8;
    let mut best_cost = 128 * max_bw;
    let mut exc_above = 0usize;

    for bw in (0..=max_bw).rev() {
        if bw < max_bw {
            exc_above += hist[bw + 1];
        }
        if exc_above <= MAX_PFOR_EXCEPTIONS_PER_BLOCK {
            let cost = 128 * bw + 6 * exc_above;
            if cost < best_cost {
                best_cost = cost;
                best_bw = bw as u8;
            }
        }
    }

    (min_v, max_delta, best_bw)
}

pub(crate) fn pack_1024_8lane(deltas: &[u32; FL_BLOCK_LEN], bw: u8, out: &mut [u8]) {
    assert_eq!(out.len(), 128 * (bw as usize));
    out.fill(0);
    if bw == 0 {
        return;
    }
    if bw == 32 {
        for (i, &v) in deltas.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        return;
    }

    let mask = (1u32 << bw) - 1;
    let bw_usize = bw as usize;
    for t in 0..128 {
        let bit_pos = t * bw_usize;
        let w_idx = bit_pos >> 5;
        let shift = bit_pos & 31;
        for lane in 0..8 {
            let v = deltas[t * 8 + lane] & mask;
            let off0 = w_idx * 32 + lane * 4;
            let w0 = u32::from_le_bytes([
                out[off0],
                out[off0 + 1],
                out[off0 + 2],
                out[off0 + 3],
            ]) | (v << shift);
            out[off0..off0 + 4].copy_from_slice(&w0.to_le_bytes());

            if shift + bw_usize > 32 {
                let off1 = off0 + 32;
                let w1 = u32::from_le_bytes([
                    out[off1],
                    out[off1 + 1],
                    out[off1 + 2],
                    out[off1 + 3],
                ]) | (v >> (32 - shift));
                out[off1..off1 + 4].copy_from_slice(&w1.to_le_bytes());
            }
        }
    }
}

#[inline]
pub(crate) fn get_1024_8lane(block: &[u8], bw: u8, in_block: usize) -> u32 {
    if bw == 0 {
        return 0;
    }
    if bw == 32 {
        let off = in_block * 4;
        return u32::from_le_bytes([block[off], block[off + 1], block[off + 2], block[off + 3]]);
    }
    let t = in_block >> 3;
    let lane = in_block & 7;
    let bit_pos = t * (bw as usize);
    let w_idx = bit_pos >> 5;
    let shift = bit_pos & 31;
    let mask = (1u32 << bw) - 1;
    let off0 = w_idx * 32 + lane * 4;
    let w0 = u32::from_le_bytes([
        block[off0],
        block[off0 + 1],
        block[off0 + 2],
        block[off0 + 3],
    ]);
    if shift + (bw as usize) <= 32 {
        (w0 >> shift) & mask
    } else {
        let off1 = off0 + 32;
        let w1 = u32::from_le_bytes([
            block[off1],
            block[off1 + 1],
            block[off1 + 2],
            block[off1 + 3],
        ]);
        ((w0 >> shift) | (w1 << (32 - shift))) & mask
    }
}

pub(crate) fn sum_1024_8lane_scalar(block: &[u8], bw: u8) -> u64 {
    let mut sum = 0u64;
    for i in 0..FL_BLOCK_LEN {
        sum += get_1024_8lane(block, bw, i) as u64;
    }
    sum
}

pub(crate) fn count_ge_1024_8lane_scalar(block: &[u8], bw: u8, target_delta: u32) -> usize {
    let mut cnt = 0usize;
    for i in 0..FL_BLOCK_LEN {
        if get_1024_8lane(block, bw, i) >= target_delta {
            cnt += 1;
        }
    }
    cnt
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn unpack_sum_1024_avx2(ptr: *const u8, bw: u8) -> u64 {
    if bw == 0 {
        return 0;
    }
    let mask_lo32 = _mm256_set1_epi64x(0x0000_0000_FFFF_FFFF);

    // Commutative algebraic fast paths for byte/nibble/u16/u32-aligned widths!
    if bw == 4 {
        let zero = _mm256_setzero_si256();
        let mask_0f = _mm256_set1_epi8(0x0F);
        let mut acc = zero;
        for w in 0..16 {
            let v = _mm256_loadu_si256(ptr.add(w * 32) as *const __m256i);
            let s = _mm256_add_epi8(
                _mm256_and_si256(v, mask_0f),
                _mm256_and_si256(_mm256_srli_epi16(v, 4), mask_0f),
            );
            acc = _mm256_add_epi64(acc, _mm256_sad_epu8(s, zero));
        }
        return hsum_u64_avx2(acc);
    }
    if bw == 8 {
        let zero = _mm256_setzero_si256();
        let mut acc0 = zero;
        let mut acc1 = zero;
        for w in (0..32).step_by(2) {
            let v0 = _mm256_loadu_si256(ptr.add(w * 32) as *const __m256i);
            let v1 = _mm256_loadu_si256(ptr.add((w + 1) * 32) as *const __m256i);
            acc0 = _mm256_add_epi64(acc0, _mm256_sad_epu8(v0, zero));
            acc1 = _mm256_add_epi64(acc1, _mm256_sad_epu8(v1, zero));
        }
        return hsum_u64_avx2(_mm256_add_epi64(acc0, acc1));
    }
    if bw == 16 {
        let mask_u16 = _mm256_set1_epi32(0x0000_FFFF);
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        for w in (0..64).step_by(2) {
            let v0 = _mm256_loadu_si256(ptr.add(w * 32) as *const __m256i);
            let v1 = _mm256_loadu_si256(ptr.add((w + 1) * 32) as *const __m256i);
            acc0 = _mm256_add_epi32(
                acc0,
                _mm256_add_epi32(_mm256_and_si256(v0, mask_u16), _mm256_srli_epi32(v0, 16)),
            );
            acc1 = _mm256_add_epi32(
                acc1,
                _mm256_add_epi32(_mm256_and_si256(v1, mask_u16), _mm256_srli_epi32(v1, 16)),
            );
        }
        let acc = _mm256_add_epi32(acc0, acc1);
        let sum64 = _mm256_add_epi64(_mm256_and_si256(acc, mask_lo32), _mm256_srli_epi64(acc, 32));
        return hsum_u64_avx2(sum64);
    }
    if bw == 12 {
        // Dedicated 4-subblock x 12-word compile-time `_mm256_srli_epi32` kernel (32 tuples per 3 words)!
        let mask12 = _mm256_set1_epi32(0x0FFF);
        let mut acc32 = _mm256_setzero_si256();
        for group8 in 0..16 {
            let p = ptr.add(group8 * 3 * 32);
            let w0 = _mm256_loadu_si256(p as *const __m256i);
            let w1 = _mm256_loadu_si256(p.add(32) as *const __m256i);
            let w2 = _mm256_loadu_si256(p.add(64) as *const __m256i);

            let d0 = _mm256_and_si256(w0, mask12);
            let d1 = _mm256_and_si256(_mm256_srli_epi32(w0, 12), mask12);
            let d2 = _mm256_and_si256(
                _mm256_or_si256(_mm256_srli_epi32(w0, 24), _mm256_slli_epi32(w1, 8)),
                mask12,
            );
            let d3 = _mm256_and_si256(_mm256_srli_epi32(w1, 4), mask12);
            let d4 = _mm256_and_si256(_mm256_srli_epi32(w1, 16), mask12);
            let d5 = _mm256_and_si256(
                _mm256_or_si256(_mm256_srli_epi32(w1, 28), _mm256_slli_epi32(w2, 4)),
                mask12,
            );
            let d6 = _mm256_and_si256(_mm256_srli_epi32(w2, 8), mask12);
            let d7 = _mm256_srli_epi32(w2, 20);

            let s0123 = _mm256_add_epi32(_mm256_add_epi32(d0, d1), _mm256_add_epi32(d2, d3));
            let s4567 = _mm256_add_epi32(_mm256_add_epi32(d4, d5), _mm256_add_epi32(d6, d7));
            acc32 = _mm256_add_epi32(acc32, _mm256_add_epi32(s0123, s4567));
        }
        let sum64 = _mm256_add_epi64(
            _mm256_and_si256(acc32, mask_lo32),
            _mm256_srli_epi64(acc32, 32),
        );
        return hsum_u64_avx2(sum64);
    }
    if bw == 32 {
        let mut acc64 = _mm256_setzero_si256();
        for t in 0..128 {
            let v = _mm256_loadu_si256(ptr.add(t * 32) as *const __m256i);
            acc64 = _mm256_add_epi64(
                acc64,
                _mm256_add_epi64(_mm256_and_si256(v, mask_lo32), _mm256_srli_epi64(v, 32)),
            );
        }
        return hsum_u64_avx2(acc64);
    }

    // General in-lane AVX2 `_mm256_srlv_epi32` / `_mm256_sllv_epi32` unpacker for `bw in 1..=31` (ZERO permutes!).
    let mask = _mm256_set1_epi32(((1u32 << bw) - 1) as i32);
    let bw_usize = bw as usize;

    if bw <= 25 {
        // 128 * (2^25 - 1) = 4,294,967,168 <= u32::MAX: zero u32 overflow across all 128 groups!
        let mut acc32 = _mm256_setzero_si256();
        let mut cur_w_idx = usize::MAX;
        let mut w0 = _mm256_setzero_si256();

        for t in 0..128 {
            let bit_pos = t * bw_usize;
            let w_idx = bit_pos >> 5;
            let shift = bit_pos & 31;
            if w_idx != cur_w_idx {
                w0 = _mm256_loadu_si256(ptr.add(w_idx * 32) as *const __m256i);
                cur_w_idx = w_idx;
            }
            let v_shift = _mm256_set1_epi32(shift as i32);
            let val = if shift + bw_usize <= 32 {
                _mm256_and_si256(_mm256_srlv_epi32(w0, v_shift), mask)
            } else {
                let w1 = _mm256_loadu_si256(ptr.add((w_idx + 1) * 32) as *const __m256i);
                let v_lshift = _mm256_set1_epi32((32 - shift) as i32);
                let combined = _mm256_or_si256(
                    _mm256_srlv_epi32(w0, v_shift),
                    _mm256_sllv_epi32(w1, v_lshift),
                );
                w0 = w1;
                cur_w_idx = w_idx + 1;
                _mm256_and_si256(combined, mask)
            };
            acc32 = _mm256_add_epi32(acc32, val);
        }
        let sum64 = _mm256_add_epi64(
            _mm256_and_si256(acc32, mask_lo32),
            _mm256_srli_epi64(acc32, 32),
        );
        hsum_u64_avx2(sum64)
    } else {
        let mut acc64 = _mm256_setzero_si256();
        for t in 0..128 {
            let bit_pos = t * bw_usize;
            let w_idx = bit_pos >> 5;
            let shift = bit_pos & 31;
            let w0 = _mm256_loadu_si256(ptr.add(w_idx * 32) as *const __m256i);
            let v_shift = _mm256_set1_epi32(shift as i32);
            let val = if shift + bw_usize <= 32 {
                _mm256_and_si256(_mm256_srlv_epi32(w0, v_shift), mask)
            } else {
                let w1 = _mm256_loadu_si256(ptr.add((w_idx + 1) * 32) as *const __m256i);
                let v_lshift = _mm256_set1_epi32((32 - shift) as i32);
                _mm256_and_si256(
                    _mm256_or_si256(
                        _mm256_srlv_epi32(w0, v_shift),
                        _mm256_sllv_epi32(w1, v_lshift),
                    ),
                    mask,
                )
            };
            acc64 = _mm256_add_epi64(
                acc64,
                _mm256_add_epi64(_mm256_and_si256(val, mask_lo32), _mm256_srli_epi64(val, 32)),
            );
        }
        hsum_u64_avx2(acc64)
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn unpack_count_ge_1024_avx2(
    ptr: *const u8,
    bw: u8,
    target_delta: u32,
) -> usize {
    if bw == 0 {
        return 0;
    }
    let mask_lo32 = _mm256_set1_epi64x(0x0000_0000_FFFF_FFFF);

    if bw == 8 && target_delta <= 255 {
        let zero = _mm256_setzero_si256();
        let vt = _mm256_set1_epi8(target_delta as u8 as i8);
        let mut total = zero;
        for batch in 0..4 {
            let mut bacc = zero;
            for step in 0..8 {
                let v = _mm256_loadu_si256(ptr.add((batch * 8 + step) * 32) as *const __m256i);
                bacc = _mm256_sub_epi8(bacc, _mm256_cmpeq_epi8(_mm256_max_epu8(v, vt), v));
            }
            total = _mm256_add_epi64(total, _mm256_sad_epu8(bacc, zero));
        }
        return hsum_u64_avx2(total) as usize;
    }

    if bw == 12 {
        let mask12 = _mm256_set1_epi32(0x0FFF);
        let vt = _mm256_set1_epi32(target_delta as i32);
        let mut cnt32 = _mm256_setzero_si256();
        for group8 in 0..16 {
            let p = ptr.add(group8 * 3 * 32);
            let w0 = _mm256_loadu_si256(p as *const __m256i);
            let w1 = _mm256_loadu_si256(p.add(32) as *const __m256i);
            let w2 = _mm256_loadu_si256(p.add(64) as *const __m256i);

            let d0 = _mm256_and_si256(w0, mask12);
            let d1 = _mm256_and_si256(_mm256_srli_epi32(w0, 12), mask12);
            let d2 = _mm256_and_si256(
                _mm256_or_si256(_mm256_srli_epi32(w0, 24), _mm256_slli_epi32(w1, 8)),
                mask12,
            );
            let d3 = _mm256_and_si256(_mm256_srli_epi32(w1, 4), mask12);
            let d4 = _mm256_and_si256(_mm256_srli_epi32(w1, 16), mask12);
            let d5 = _mm256_and_si256(
                _mm256_or_si256(_mm256_srli_epi32(w1, 28), _mm256_slli_epi32(w2, 4)),
                mask12,
            );
            let d6 = _mm256_and_si256(_mm256_srli_epi32(w2, 8), mask12);
            let d7 = _mm256_srli_epi32(w2, 20);

            for d in [d0, d1, d2, d3, d4, d5, d6, d7] {
                cnt32 = _mm256_sub_epi32(cnt32, _mm256_cmpeq_epi32(_mm256_max_epu32(d, vt), d));
            }
        }
        let sum64 = _mm256_add_epi64(
            _mm256_and_si256(cnt32, mask_lo32),
            _mm256_srli_epi64(cnt32, 32),
        );
        return hsum_u64_avx2(sum64) as usize;
    }

    let vt = _mm256_set1_epi32(target_delta as i32);
    let mut cnt32 = _mm256_setzero_si256();

    if bw == 32 {
        for t in 0..128 {
            let v = _mm256_loadu_si256(ptr.add(t * 32) as *const __m256i);
            cnt32 = _mm256_sub_epi32(cnt32, _mm256_cmpeq_epi32(_mm256_max_epu32(v, vt), v));
        }
    } else {
        let mask = _mm256_set1_epi32(((1u32 << bw) - 1) as i32);
        let bw_usize = bw as usize;
        let mut cur_w_idx = usize::MAX;
        let mut w0 = _mm256_setzero_si256();

        for t in 0..128 {
            let bit_pos = t * bw_usize;
            let w_idx = bit_pos >> 5;
            let shift = bit_pos & 31;
            if w_idx != cur_w_idx {
                w0 = _mm256_loadu_si256(ptr.add(w_idx * 32) as *const __m256i);
                cur_w_idx = w_idx;
            }
            let v_shift = _mm256_set1_epi32(shift as i32);
            let val = if shift + bw_usize <= 32 {
                _mm256_and_si256(_mm256_srlv_epi32(w0, v_shift), mask)
            } else {
                let w1 = _mm256_loadu_si256(ptr.add((w_idx + 1) * 32) as *const __m256i);
                let v_lshift = _mm256_set1_epi32((32 - shift) as i32);
                let combined = _mm256_or_si256(
                    _mm256_srlv_epi32(w0, v_shift),
                    _mm256_sllv_epi32(w1, v_lshift),
                );
                w0 = w1;
                cur_w_idx = w_idx + 1;
                _mm256_and_si256(combined, mask)
            };
            cnt32 = _mm256_sub_epi32(cnt32, _mm256_cmpeq_epi32(_mm256_max_epu32(val, vt), val));
        }
    }

    let sum64 = _mm256_add_epi64(
        _mm256_and_si256(cnt32, mask_lo32),
        _mm256_srli_epi64(cnt32, 32),
    );
    hsum_u64_avx2(sum64) as usize
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn unpack_gather_dict_sum_1024_avx2(
    ptr: *const u8,
    code_width: u8,
    dict: &[u32],
) -> u64 {
    if code_width == 0 {
        return (FL_BLOCK_LEN as u64) * (dict[0] as u64);
    }
    let dict_ptr = dict.as_ptr() as *const i32;
    let mask_lo32 = _mm256_set1_epi64x(0x0000_0000_FFFF_FFFF);
    let mask = _mm256_set1_epi32(((1u32 << code_width) - 1) as i32);
    let bw_usize = code_width as usize;

    let mut acc64 = _mm256_setzero_si256();
    let mut cur_w_idx = usize::MAX;
    let mut w0 = _mm256_setzero_si256();

    for t in 0..128 {
        let bit_pos = t * bw_usize;
        let w_idx = bit_pos >> 5;
        let shift = bit_pos & 31;
        if w_idx != cur_w_idx {
            w0 = _mm256_loadu_si256(ptr.add(w_idx * 32) as *const __m256i);
            cur_w_idx = w_idx;
        }
        let v_shift = _mm256_set1_epi32(shift as i32);
        let codes = if shift + bw_usize <= 32 {
            _mm256_and_si256(_mm256_srlv_epi32(w0, v_shift), mask)
        } else {
            let w1 = _mm256_loadu_si256(ptr.add((w_idx + 1) * 32) as *const __m256i);
            let v_lshift = _mm256_set1_epi32((32 - shift) as i32);
            let combined = _mm256_or_si256(
                _mm256_srlv_epi32(w0, v_shift),
                _mm256_sllv_epi32(w1, v_lshift),
            );
            w0 = w1;
            cur_w_idx = w_idx + 1;
            _mm256_and_si256(combined, mask)
        };
        let vals = _mm256_i32gather_epi32(dict_ptr, codes, 4);
        acc64 = _mm256_add_epi64(
            acc64,
            _mm256_add_epi64(_mm256_and_si256(vals, mask_lo32), _mm256_srli_epi64(vals, 32)),
        );
    }

    hsum_u64_avx2(acc64)
}
