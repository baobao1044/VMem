// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Layer 1A: Frame-of-Reference + BitPack-AVX2 (`SimdForArray`) and Fair AVX2 Raw Baselines.
//!
//! Layout per 256-element `u32` block (`bit_width = b in 0..=32`):
//! - `base: u32` = minimum value in the block.
//! - `bit_width: u8` = minimum bits (`0..=32`) required to store `val - base`.
//! - Payload (`32 * b` bytes for `b > 0`, `0` bytes for `b == 0`):
//!   8 parallel 32-bit AVX2 lanes (`lane in 0..8`), where group `g in 0..32` represents
//!   sequential element `8 * g + lane`. Within each lane independently, the 32 `b`-bit
//!   unsigned deltas are packed contiguously across `b` 32-bit words (`W[0..b][lane]`).
//!
//! This layout enables:
//! 1. O(1) random access (`get(idx)`) in ~6 instructions without decoding neighbors.
//! 2. Direct in-register AVX2 unpacking in sequential `[8*g .. 8*g + 8]` order with ZERO
//!    cross-lane shuffles for `sum_u64`, `dot_i64`, `count_ge`, and `to_vec` — never
//!    materializing unpacked blocks to DRAM.

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

const BLOCK_LEN: usize = 256;

/// Frame-of-Reference + 8-lane SIMD-BitPacked array of `u32` integers.
#[derive(Debug, Clone)]
pub struct SimdForArray {
    len: usize,
    bases: Vec<u32>,
    widths: Vec<u8>,
    offsets: Vec<usize>,
    payload: Vec<u8>,
}

impl SimdForArray {
    /// Compresses `data` into 256-element Frame-of-Reference + BitPack-AVX2 blocks (`bit_width 0..=32`).
    pub fn from_slice(data: &[u32]) -> Self {
        if data.is_empty() {
            return Self {
                len: 0,
                bases: Vec::new(),
                widths: Vec::new(),
                offsets: Vec::new(),
                payload: Vec::new(),
            };
        }

        let num_blocks = data.len().div_ceil(BLOCK_LEN);
        let mut bases = Vec::with_capacity(num_blocks);
        let mut widths = Vec::with_capacity(num_blocks);
        let mut offsets = Vec::with_capacity(num_blocks);

        // First pass over block min/max to compute exact payload capacity (zero reallocation!).
        let mut total_payload_bytes: usize = 0;
        for chunk in data.chunks(BLOCK_LEN) {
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
            let bw: u8 = if max_delta == 0 {
                0
            } else {
                (32 - max_delta.leading_zeros()) as u8
            };
            bases.push(min_v);
            widths.push(bw);
            offsets.push(total_payload_bytes);
            total_payload_bytes += 32 * (bw as usize);
        }

        let mut payload = vec![0u8; total_payload_bytes];
        let mut deltas = [0u32; BLOCK_LEN];

        for (b_idx, chunk) in data.chunks(BLOCK_LEN).enumerate() {
            let bw = widths[b_idx];
            if bw == 0 {
                continue;
            }
            let base = bases[b_idx];
            for (i, &v) in chunk.iter().enumerate() {
                deltas[i] = v - base;
            }
            if chunk.len() < BLOCK_LEN {
                deltas[chunk.len()..BLOCK_LEN].fill(0);
            }
            let start = offsets[b_idx];
            let end = start + 32 * (bw as usize);
            pack_block_256(&deltas, bw, &mut payload[start..end]);
        }

        Self {
            len: data.len(),
            bases,
            widths,
            offsets,
            payload,
        }
    }

    /// Number of logical `u32` elements stored.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the array contains 0 elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Uncompressed logical byte size (`self.len() * 4`).
    #[inline]
    pub fn logical_bytes(&self) -> usize {
        self.len * std::mem::size_of::<u32>()
    }

    /// Total compressed in-RAM byte footprint (block headers + bit-packed payload).
    #[inline]
    pub fn compressed_bytes(&self) -> usize {
        self.payload.len()
            + self.bases.len() * std::mem::size_of::<u32>()
            + self.widths.len() * std::mem::size_of::<u8>()
            + self.offsets.len() * std::mem::size_of::<usize>()
    }

    /// O(1) random element extraction without unpacking the surrounding 256-element block.
    #[inline]
    pub fn get(&self, idx: usize) -> u32 {
        assert!(
            idx < self.len,
            "SimdForArray::get index {} out of bounds for len {}",
            idx,
            self.len
        );
        let b_idx = idx >> 8;
        let base = self.bases[b_idx];
        let bw = self.widths[b_idx];
        if bw == 0 {
            return base;
        }

        let in_block = idx & 255;
        let g = in_block >> 3;
        let lane = in_block & 7;
        let bit_pos = g * (bw as usize);
        let w_idx = bit_pos >> 5;
        let shift = bit_pos & 31;

        let mask: u32 = if bw == 32 {
            u32::MAX
        } else {
            (1u32 << bw) - 1
        };

        let block_off = self.offsets[b_idx];
        let byte_off0 = block_off + w_idx * 32 + lane * 4;
        let w0 = u32::from_le_bytes([
            self.payload[byte_off0],
            self.payload[byte_off0 + 1],
            self.payload[byte_off0 + 2],
            self.payload[byte_off0 + 3],
        ]);

        let delta = if shift + (bw as usize) <= 32 {
            (w0 >> shift) & mask
        } else {
            let byte_off1 = byte_off0 + 32;
            let w1 = u32::from_le_bytes([
                self.payload[byte_off1],
                self.payload[byte_off1 + 1],
                self.payload[byte_off1 + 2],
                self.payload[byte_off1 + 3],
            ]);
            ((w0 >> shift) | (w1 << (32 - shift))) & mask
        };

        base.wrapping_add(delta)
    }

    /// Decompresses all elements into a contiguous `Vec<u32>`.
    pub fn to_vec(&self) -> Vec<u32> {
        let mut out = vec![0u32; self.len];
        if self.len == 0 {
            return out;
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if crate::simd_avx2_enabled() {
                // SAFETY: AVX2 support verified at runtime; slices are pre-sized to `self.len`.
                unsafe {
                    self.decode_all_avx2(&mut out);
                }
                return out;
            }
        }
        self.decode_all_scalar(&mut out);
        out
    }

    /// Sums all elements as `u64` directly inside YMM `__m256i` registers without
    /// materializing unpacked blocks to DRAM.
    pub fn sum_u64(&self) -> u64 {
        if self.len == 0 {
            return 0;
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if crate::simd_avx2_enabled() {
                // SAFETY: AVX2 verified via runtime feature detection.
                return unsafe { self.sum_u64_avx2() };
            }
        }
        self.sum_u64_scalar()
    }

    /// Computes the signed 64-bit dot product `sum_i (self[i] as i64) * (weights[i] as i64)`
    /// directly inside YMM `__m256i` registers without materializing unpacked blocks to DRAM.
    pub fn dot_i64(&self, weights: &[i32]) -> i64 {
        assert_eq!(
            weights.len(),
            self.len,
            "SimdForArray::dot_i64 weights len ({}) must equal array len ({})",
            weights.len(),
            self.len
        );
        if self.len == 0 {
            return 0;
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if crate::simd_avx2_enabled() {
                // SAFETY: AVX2 verified via runtime feature detection and `weights.len() == self.len`.
                return unsafe { self.dot_i64_avx2(weights) };
            }
        }
        self.dot_i64_scalar(weights)
    }

    /// Counts elements `>= threshold` directly inside YMM `__m256i` registers (with block-level
    /// min/max pruning and dedicated sub-word SIMD predicates) without materializing blocks to DRAM.
    pub fn count_ge(&self, threshold: u32) -> usize {
        if self.len == 0 {
            return 0;
        }
        if threshold == 0 {
            return self.len;
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if crate::simd_avx2_enabled() {
                // SAFETY: AVX2 verified via runtime feature detection.
                return unsafe { self.count_ge_avx2(threshold) };
            }
        }
        self.count_ge_scalar(threshold)
    }

    // =========================================================================
    // Bit-identical Scalar Fallbacks (also directly tested in #[cfg(test)])
    // =========================================================================

    pub(crate) fn decode_all_scalar(&self, out: &mut [u32]) {
        let num_full = self.len / BLOCK_LEN;
        let tail_len = self.len % BLOCK_LEN;
        let mut buf = [0u32; BLOCK_LEN];

        for b_idx in 0..num_full {
            let base = self.bases[b_idx];
            let bw = self.widths[b_idx];
            let dst = &mut out[b_idx * BLOCK_LEN..(b_idx + 1) * BLOCK_LEN];
            if bw == 0 {
                dst.fill(base);
            } else {
                let off = self.offsets[b_idx];
                unpack_block_256_scalar(
                    &self.payload[off..off + 32 * (bw as usize)],
                    base,
                    bw,
                    dst.try_into().unwrap(),
                );
            }
        }

        if tail_len > 0 {
            let b_idx = num_full;
            let base = self.bases[b_idx];
            let bw = self.widths[b_idx];
            let dst = &mut out[num_full * BLOCK_LEN..self.len];
            if bw == 0 {
                dst.fill(base);
            } else {
                let off = self.offsets[b_idx];
                unpack_block_256_scalar(
                    &self.payload[off..off + 32 * (bw as usize)],
                    base,
                    bw,
                    &mut buf,
                );
                dst.copy_from_slice(&buf[..tail_len]);
            }
        }
    }

    pub(crate) fn sum_u64_scalar(&self) -> u64 {
        let num_full = self.len / BLOCK_LEN;
        let tail_len = self.len % BLOCK_LEN;
        let mut total: u64 = 0;
        let mut buf = [0u32; BLOCK_LEN];

        for b_idx in 0..num_full {
            let base = self.bases[b_idx];
            let bw = self.widths[b_idx];
            if bw == 0 {
                total = total.wrapping_add((base as u64) * (BLOCK_LEN as u64));
            } else {
                let off = self.offsets[b_idx];
                unpack_block_256_scalar(
                    &self.payload[off..off + 32 * (bw as usize)],
                    base,
                    bw,
                    &mut buf,
                );
                for &v in &buf {
                    total = total.wrapping_add(v as u64);
                }
            }
        }

        if tail_len > 0 {
            let b_idx = num_full;
            let base = self.bases[b_idx];
            let bw = self.widths[b_idx];
            if bw == 0 {
                total = total.wrapping_add((base as u64) * (tail_len as u64));
            } else {
                let off = self.offsets[b_idx];
                unpack_block_256_scalar(
                    &self.payload[off..off + 32 * (bw as usize)],
                    base,
                    bw,
                    &mut buf,
                );
                for &v in &buf[..tail_len] {
                    total = total.wrapping_add(v as u64);
                }
            }
        }

        total
    }

    pub(crate) fn dot_i64_scalar(&self, weights: &[i32]) -> i64 {
        let num_full = self.len / BLOCK_LEN;
        let tail_len = self.len % BLOCK_LEN;
        let mut total: i64 = 0;
        let mut buf = [0u32; BLOCK_LEN];

        for b_idx in 0..num_full {
            let base = self.bases[b_idx];
            let bw = self.widths[b_idx];
            let w_slice = &weights[b_idx * BLOCK_LEN..(b_idx + 1) * BLOCK_LEN];
            if bw == 0 {
                let mut w_sum: i64 = 0;
                for &w in w_slice {
                    w_sum = w_sum.wrapping_add(w as i64);
                }
                total = total.wrapping_add((base as i64).wrapping_mul(w_sum));
            } else {
                let off = self.offsets[b_idx];
                unpack_block_256_scalar(
                    &self.payload[off..off + 32 * (bw as usize)],
                    base,
                    bw,
                    &mut buf,
                );
                for i in 0..BLOCK_LEN {
                    total = total.wrapping_add((buf[i] as i64).wrapping_mul(w_slice[i] as i64));
                }
            }
        }

        if tail_len > 0 {
            let b_idx = num_full;
            let base = self.bases[b_idx];
            let bw = self.widths[b_idx];
            let w_slice = &weights[num_full * BLOCK_LEN..self.len];
            if bw == 0 {
                let mut w_sum: i64 = 0;
                for &w in w_slice {
                    w_sum = w_sum.wrapping_add(w as i64);
                }
                total = total.wrapping_add((base as i64).wrapping_mul(w_sum));
            } else {
                let off = self.offsets[b_idx];
                unpack_block_256_scalar(
                    &self.payload[off..off + 32 * (bw as usize)],
                    base,
                    bw,
                    &mut buf,
                );
                for i in 0..tail_len {
                    total = total.wrapping_add((buf[i] as i64).wrapping_mul(w_slice[i] as i64));
                }
            }
        }

        total
    }

    pub(crate) fn count_ge_scalar(&self, threshold: u32) -> usize {
        if threshold == 0 {
            return self.len;
        }
        let num_full = self.len / BLOCK_LEN;
        let tail_len = self.len % BLOCK_LEN;
        let mut count: usize = 0;
        let mut buf = [0u32; BLOCK_LEN];

        for b_idx in 0..num_full {
            let base = self.bases[b_idx];
            let bw = self.widths[b_idx];
            if base >= threshold {
                count += BLOCK_LEN;
                continue;
            }
            if bw == 0 {
                continue;
            }
            let need = (threshold - base) as u64;
            if bw < 32 && need >= (1u64 << bw) {
                continue;
            }
            let off = self.offsets[b_idx];
            unpack_block_256_scalar(
                &self.payload[off..off + 32 * (bw as usize)],
                base,
                bw,
                &mut buf,
            );
            for &v in &buf {
                if v >= threshold {
                    count += 1;
                }
            }
        }

        if tail_len > 0 {
            let b_idx = num_full;
            let base = self.bases[b_idx];
            let bw = self.widths[b_idx];
            if base >= threshold {
                count += tail_len;
            } else if bw > 0 {
                let need = (threshold - base) as u64;
                if bw == 32 || need < (1u64 << bw) {
                    let off = self.offsets[b_idx];
                    unpack_block_256_scalar(
                        &self.payload[off..off + 32 * (bw as usize)],
                        base,
                        bw,
                        &mut buf,
                    );
                    for &v in &buf[..tail_len] {
                        if v >= threshold {
                            count += 1;
                        }
                    }
                }
            }
        }

        count
    }

    // =========================================================================
    // In-Register AVX2 Kernels (DRAM -> YMM unpack + base -> YMM accumulate)
    // =========================================================================

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn sum_u64_avx2(&self) -> u64 {
        let num_full = self.len / BLOCK_LEN;
        let tail_len = self.len % BLOCK_LEN;

        let zero = _mm256_setzero_si256();
        let mask_0f = _mm256_set1_epi8(0x0F);
        let mask_fff = _mm256_set1_epi32(0x0FFF);
        let mask_ffff = _mm256_set1_epi32(0xFFFF);
        let mask_u32 = _mm256_set1_epi64x(0xFFFF_FFFF);

        let mut ymm_acc0 = zero;
        let mut ymm_acc1 = zero;
        let mut base_acc: u64 = 0;

        let payload_ptr = self.payload.as_ptr();

        for b_idx in 0..num_full {
            let base = *self.bases.get_unchecked(b_idx);
            let bw = *self.widths.get_unchecked(b_idx);

            match bw {
                0 => {
                    base_acc = base_acc.wrapping_add((base as u64) << 8);
                }
                4 => {
                    // 128 packed bytes -> 4 YMM loads -> nibble unpack + SAD directly in YMM!
                    let ptr = payload_ptr.add(*self.offsets.get_unchecked(b_idx)) as *const __m256i;
                    let w0 = _mm256_loadu_si256(ptr);
                    let w1 = _mm256_loadu_si256(ptr.add(1));
                    let w2 = _mm256_loadu_si256(ptr.add(2));
                    let w3 = _mm256_loadu_si256(ptr.add(3));

                    let s0 = _mm256_add_epi8(
                        _mm256_and_si256(w0, mask_0f),
                        _mm256_and_si256(_mm256_srli_epi16(w0, 4), mask_0f),
                    );
                    let s1 = _mm256_add_epi8(
                        _mm256_and_si256(w1, mask_0f),
                        _mm256_and_si256(_mm256_srli_epi16(w1, 4), mask_0f),
                    );
                    let s2 = _mm256_add_epi8(
                        _mm256_and_si256(w2, mask_0f),
                        _mm256_and_si256(_mm256_srli_epi16(w2, 4), mask_0f),
                    );
                    let s3 = _mm256_add_epi8(
                        _mm256_and_si256(w3, mask_0f),
                        _mm256_and_si256(_mm256_srli_epi16(w3, 4), mask_0f),
                    );

                    // Max per byte across 4 vectors = 4 * 30 = 120 <= 255 (overflow-free u8!).
                    let s01 = _mm256_add_epi8(s0, s1);
                    let s23 = _mm256_add_epi8(s2, s3);
                    let s0123 = _mm256_add_epi8(s01, s23);

                    let sad = _mm256_sad_epu8(s0123, zero);
                    // Add block base (64 * base per 64-bit lane = 256 * base across 4 lanes) inside YMM!
                    let vbase_lane = _mm256_set1_epi64x(((base as u64) << 6) as i64);
                    ymm_acc0 = _mm256_add_epi64(ymm_acc0, _mm256_add_epi64(sad, vbase_lane));
                }
                8 => {
                    // 256 packed bytes -> 8 YMM loads -> 1-cycle vpsadbw per 32 elements!
                    let ptr = payload_ptr.add(*self.offsets.get_unchecked(b_idx)) as *const __m256i;
                    let sad0 = _mm256_sad_epu8(_mm256_loadu_si256(ptr), zero);
                    let sad1 = _mm256_sad_epu8(_mm256_loadu_si256(ptr.add(1)), zero);
                    let sad2 = _mm256_sad_epu8(_mm256_loadu_si256(ptr.add(2)), zero);
                    let sad3 = _mm256_sad_epu8(_mm256_loadu_si256(ptr.add(3)), zero);
                    let sad4 = _mm256_sad_epu8(_mm256_loadu_si256(ptr.add(4)), zero);
                    let sad5 = _mm256_sad_epu8(_mm256_loadu_si256(ptr.add(5)), zero);
                    let sad6 = _mm256_sad_epu8(_mm256_loadu_si256(ptr.add(6)), zero);
                    let sad7 = _mm256_sad_epu8(_mm256_loadu_si256(ptr.add(7)), zero);

                    let a0 = _mm256_add_epi64(
                        _mm256_add_epi64(sad0, sad1),
                        _mm256_add_epi64(sad2, sad3),
                    );
                    let a1 = _mm256_add_epi64(
                        _mm256_add_epi64(sad4, sad5),
                        _mm256_add_epi64(sad6, sad7),
                    );
                    let vbase_lane = _mm256_set1_epi64x(((base as u64) << 6) as i64);
                    ymm_acc0 = _mm256_add_epi64(ymm_acc0, _mm256_add_epi64(a0, vbase_lane));
                    ymm_acc1 = _mm256_add_epi64(ymm_acc1, a1);
                }
                12 => {
                    // 384 packed bytes -> 4 triplets of 3 YMM vectors (each triplet = 64 x 12-bit deltas).
                    let ptr = payload_ptr.add(*self.offsets.get_unchecked(b_idx)) as *const __m256i;
                    let mut sum32 = zero;
                    for t in 0..4 {
                        let w0 = _mm256_loadu_si256(ptr.add(t * 3));
                        let w1 = _mm256_loadu_si256(ptr.add(t * 3 + 1));
                        let w2 = _mm256_loadu_si256(ptr.add(t * 3 + 2));

                        let d0 = _mm256_and_si256(w0, mask_fff);
                        let d1 = _mm256_and_si256(_mm256_srli_epi32(w0, 12), mask_fff);
                        let d2 = _mm256_and_si256(
                            _mm256_or_si256(_mm256_srli_epi32(w0, 24), _mm256_slli_epi32(w1, 8)),
                            mask_fff,
                        );
                        let d3 = _mm256_and_si256(_mm256_srli_epi32(w1, 4), mask_fff);
                        let d4 = _mm256_and_si256(_mm256_srli_epi32(w1, 16), mask_fff);
                        let d5 = _mm256_and_si256(
                            _mm256_or_si256(_mm256_srli_epi32(w1, 28), _mm256_slli_epi32(w2, 4)),
                            mask_fff,
                        );
                        let d6 = _mm256_and_si256(_mm256_srli_epi32(w2, 8), mask_fff);
                        let d7 = _mm256_srli_epi32(w2, 20);

                        let s01 = _mm256_add_epi32(d0, d1);
                        let s23 = _mm256_add_epi32(d2, d3);
                        let s45 = _mm256_add_epi32(d4, d5);
                        let s67 = _mm256_add_epi32(d6, d7);
                        sum32 = _mm256_add_epi32(
                            sum32,
                            _mm256_add_epi32(_mm256_add_epi32(s01, s23), _mm256_add_epi32(s45, s67)),
                        );
                    }
                    // Max sum32 per lane = 32 * 4095 = 131,040 << 2^32. Widen without port-5 shuffle!
                    let lo64 = _mm256_and_si256(sum32, mask_u32);
                    let hi64 = _mm256_srli_epi64(sum32, 32);
                    let vbase_lane = _mm256_set1_epi64x(((base as u64) << 6) as i64);
                    ymm_acc0 = _mm256_add_epi64(ymm_acc0, _mm256_add_epi64(lo64, vbase_lane));
                    ymm_acc1 = _mm256_add_epi64(ymm_acc1, hi64);
                }
                16 => {
                    // 512 packed bytes -> 16 YMM loads -> 2 x u16 per u32 lane!
                    let ptr = payload_ptr.add(*self.offsets.get_unchecked(b_idx)) as *const __m256i;
                    let mut sum32_a = zero;
                    let mut sum32_b = zero;
                    for i in 0..8 {
                        let wa = _mm256_loadu_si256(ptr.add(i * 2));
                        let wb = _mm256_loadu_si256(ptr.add(i * 2 + 1));
                        let pa = _mm256_add_epi32(
                            _mm256_and_si256(wa, mask_ffff),
                            _mm256_srli_epi32(wa, 16),
                        );
                        let pb = _mm256_add_epi32(
                            _mm256_and_si256(wb, mask_ffff),
                            _mm256_srli_epi32(wb, 16),
                        );
                        sum32_a = _mm256_add_epi32(sum32_a, pa);
                        sum32_b = _mm256_add_epi32(sum32_b, pb);
                    }
                    let sum32 = _mm256_add_epi32(sum32_a, sum32_b);
                    let lo64 = _mm256_and_si256(sum32, mask_u32);
                    let hi64 = _mm256_srli_epi64(sum32, 32);
                    let vbase_lane = _mm256_set1_epi64x(((base as u64) << 6) as i64);
                    ymm_acc0 = _mm256_add_epi64(ymm_acc0, _mm256_add_epi64(lo64, vbase_lane));
                    ymm_acc1 = _mm256_add_epi64(ymm_acc1, hi64);
                }
                32 => {
                    // 1024 packed bytes -> 32 YMM vectors, add base inside YMM, widen & accumulate!
                    let ptr = payload_ptr.add(*self.offsets.get_unchecked(b_idx)) as *const __m256i;
                    let vbase32 = _mm256_set1_epi32(base as i32);
                    for i in 0..16 {
                        let va = _mm256_add_epi32(_mm256_loadu_si256(ptr.add(i * 2)), vbase32);
                        let vb = _mm256_add_epi32(_mm256_loadu_si256(ptr.add(i * 2 + 1)), vbase32);
                        ymm_acc0 = _mm256_add_epi64(
                            ymm_acc0,
                            _mm256_add_epi64(
                                _mm256_and_si256(va, mask_u32),
                                _mm256_srli_epi64(va, 32),
                            ),
                        );
                        ymm_acc1 = _mm256_add_epi64(
                            ymm_acc1,
                            _mm256_add_epi64(
                                _mm256_and_si256(vb, mask_u32),
                                _mm256_srli_epi64(vb, 32),
                            ),
                        );
                    }
                }
                _ => {
                    // General in-register AVX2 streaming unpacker for all remaining widths 1..=31!
                    let ptr = payload_ptr.add(*self.offsets.get_unchecked(b_idx)) as *const __m256i;
                    let vbase32 = _mm256_set1_epi32(base as i32);
                    let vmask = _mm256_set1_epi32(((1u32 << bw) - 1) as i32);
                    let b_usize = bw as usize;

                    let mut cur_w = 0usize;
                    let mut cur_vec = _mm256_loadu_si256(ptr);

                    for g in 0..32 {
                        let bit_pos = g * b_usize;
                        let w_idx = bit_pos >> 5;
                        let shift = bit_pos & 31;
                        if w_idx > cur_w {
                            cur_w = w_idx;
                            cur_vec = _mm256_loadu_si256(ptr.add(w_idx));
                        }
                        let shifted = _mm256_srl_epi32(cur_vec, _mm_cvtsi32_si128(shift as i32));
                        let delta = if shift + b_usize <= 32 {
                            _mm256_and_si256(shifted, vmask)
                        } else {
                            let next_vec = _mm256_loadu_si256(ptr.add(w_idx + 1));
                            cur_w = w_idx + 1;
                            let hi =
                                _mm256_sll_epi32(next_vec, _mm_cvtsi32_si128((32 - shift) as i32));
                            cur_vec = next_vec;
                            _mm256_and_si256(_mm256_or_si256(shifted, hi), vmask)
                        };
                        let val = _mm256_add_epi32(delta, vbase32);
                        ymm_acc0 = _mm256_add_epi64(ymm_acc0, _mm256_and_si256(val, mask_u32));
                        ymm_acc1 = _mm256_add_epi64(ymm_acc1, _mm256_srli_epi64(val, 32));
                    }
                }
            }
        }

        let mut total = base_acc.wrapping_add(hsum_epi64_avx2(_mm256_add_epi64(ymm_acc0, ymm_acc1)));

        if tail_len > 0 {
            let b_idx = num_full;
            let base = self.bases[b_idx];
            let bw = self.widths[b_idx];
            if bw == 0 {
                total = total.wrapping_add((base as u64) * (tail_len as u64));
            } else {
                let mut buf = [0u32; BLOCK_LEN];
                let off = self.offsets[b_idx];
                unpack_block_256_avx2(
                    self.payload.as_ptr().add(off),
                    base,
                    bw,
                    buf.as_mut_ptr(),
                );
                for &v in &buf[..tail_len] {
                    total = total.wrapping_add(v as u64);
                }
            }
        }

        total
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn dot_i64_avx2(&self, weights: &[i32]) -> i64 {
        let num_full = self.len / BLOCK_LEN;
        let tail_len = self.len % BLOCK_LEN;

        let zero = _mm256_setzero_si256();
        let mask_30 = _mm256_set1_epi32(0x3FFF_FFFF);
        let mut acc_even = zero;
        let mut acc_odd = zero;
        let mut scalar_acc: i64 = 0;

        let payload_ptr = self.payload.as_ptr();
        let weights_ptr = weights.as_ptr();

        for b_idx in 0..num_full {
            let base = *self.bases.get_unchecked(b_idx);
            let bw = *self.widths.get_unchecked(b_idx);
            let w_block_ptr = weights_ptr.add(b_idx * BLOCK_LEN);

            if bw == 0 {
                let w_sum = sum_i32_block_256_avx2(w_block_ptr);
                scalar_acc = scalar_acc.wrapping_add((base as i64).wrapping_mul(w_sum));
                continue;
            }

            // Sum weights for base contribution: sum((base + delta_i) * w_i) = base * sum(w_i) + sum(delta_i * w_i)
            if base != 0 {
                let w_sum = sum_i32_block_256_avx2(w_block_ptr);
                scalar_acc = scalar_acc.wrapping_add((base as i64).wrapping_mul(w_sum));
            }

            let ptr = payload_ptr.add(*self.offsets.get_unchecked(b_idx)) as *const __m256i;

            match bw {
                4 => {
                    let mask_0f = _mm256_set1_epi32(0x0F);
                    for w_idx in 0..4 {
                        let packed = _mm256_loadu_si256(ptr.add(w_idx));
                        for k in 0..8 {
                            let delta = if k == 0 {
                                _mm256_and_si256(packed, mask_0f)
                            } else {
                                _mm256_and_si256(
                                    _mm256_srl_epi32(packed, _mm_cvtsi32_si128((k * 4) as i32)),
                                    mask_0f,
                                )
                            };
                            let wv = _mm256_loadu_si256(
                                w_block_ptr.add((w_idx * 8 + k) * 8) as *const __m256i
                            );
                            acc_even = _mm256_add_epi64(acc_even, _mm256_mul_epi32(delta, wv));
                            acc_odd = _mm256_add_epi64(
                                acc_odd,
                                _mm256_mul_epi32(
                                    _mm256_srli_epi64(delta, 32),
                                    _mm256_srli_epi64(wv, 32),
                                ),
                            );
                        }
                    }
                }
                8 => {
                    let mask_ff = _mm256_set1_epi32(0xFF);
                    for w_idx in 0..8 {
                        let packed = _mm256_loadu_si256(ptr.add(w_idx));
                        for k in 0..4 {
                            let delta = if k == 0 {
                                _mm256_and_si256(packed, mask_ff)
                            } else {
                                _mm256_and_si256(
                                    _mm256_srl_epi32(packed, _mm_cvtsi32_si128((k * 8) as i32)),
                                    mask_ff,
                                )
                            };
                            let wv = _mm256_loadu_si256(
                                w_block_ptr.add((w_idx * 4 + k) * 8) as *const __m256i
                            );
                            acc_even = _mm256_add_epi64(acc_even, _mm256_mul_epi32(delta, wv));
                            acc_odd = _mm256_add_epi64(
                                acc_odd,
                                _mm256_mul_epi32(
                                    _mm256_srli_epi64(delta, 32),
                                    _mm256_srli_epi64(wv, 32),
                                ),
                            );
                        }
                    }
                }
                16 => {
                    let mask_ffff = _mm256_set1_epi32(0xFFFF);
                    for w_idx in 0..16 {
                        let packed = _mm256_loadu_si256(ptr.add(w_idx));
                        let d0 = _mm256_and_si256(packed, mask_ffff);
                        let d1 = _mm256_srli_epi32(packed, 16);
                        let wv0 = _mm256_loadu_si256(w_block_ptr.add(w_idx * 16) as *const __m256i);
                        let wv1 =
                            _mm256_loadu_si256(w_block_ptr.add(w_idx * 16 + 8) as *const __m256i);

                        acc_even = _mm256_add_epi64(acc_even, _mm256_mul_epi32(d0, wv0));
                        acc_odd = _mm256_add_epi64(
                            acc_odd,
                            _mm256_mul_epi32(
                                _mm256_srli_epi64(d0, 32),
                                _mm256_srli_epi64(wv0, 32),
                            ),
                        );
                        acc_even = _mm256_add_epi64(acc_even, _mm256_mul_epi32(d1, wv1));
                        acc_odd = _mm256_add_epi64(
                            acc_odd,
                            _mm256_mul_epi32(
                                _mm256_srli_epi64(d1, 32),
                                _mm256_srli_epi64(wv1, 32),
                            ),
                        );
                    }
                }
                32 => {
                    for g in 0..32 {
                        let delta = _mm256_loadu_si256(ptr.add(g));
                        let wv = _mm256_loadu_si256(w_block_ptr.add(g * 8) as *const __m256i);
                        // Split u32 delta into 30-bit low + 2-bit high so both are positive i32 for vpmuldq!
                        let d_lo = _mm256_and_si256(delta, mask_30);
                        let d_hi = _mm256_srli_epi32(delta, 30);
                        let w_odd = _mm256_srli_epi64(wv, 32);

                        let p_even = _mm256_add_epi64(
                            _mm256_mul_epi32(d_lo, wv),
                            _mm256_slli_epi64(_mm256_mul_epi32(d_hi, wv), 30),
                        );
                        let p_odd = _mm256_add_epi64(
                            _mm256_mul_epi32(_mm256_srli_epi64(d_lo, 32), w_odd),
                            _mm256_slli_epi64(
                                _mm256_mul_epi32(_mm256_srli_epi64(d_hi, 32), w_odd),
                                30,
                            ),
                        );
                        acc_even = _mm256_add_epi64(acc_even, p_even);
                        acc_odd = _mm256_add_epi64(acc_odd, p_odd);
                    }
                }
                _ => {
                    // General in-register AVX2 unpack + dot product for widths 1..=31
                    let vmask = _mm256_set1_epi32(((1u32 << bw) - 1) as i32);
                    let b_usize = bw as usize;
                    let mut cur_w = 0usize;
                    let mut cur_vec = _mm256_loadu_si256(ptr);

                    for g in 0..32 {
                        let bit_pos = g * b_usize;
                        let w_idx = bit_pos >> 5;
                        let shift = bit_pos & 31;
                        if w_idx > cur_w {
                            cur_w = w_idx;
                            cur_vec = _mm256_loadu_si256(ptr.add(w_idx));
                        }
                        let shifted = _mm256_srl_epi32(cur_vec, _mm_cvtsi32_si128(shift as i32));
                        let delta = if shift + b_usize <= 32 {
                            _mm256_and_si256(shifted, vmask)
                        } else {
                            let next_vec = _mm256_loadu_si256(ptr.add(w_idx + 1));
                            cur_w = w_idx + 1;
                            let hi =
                                _mm256_sll_epi32(next_vec, _mm_cvtsi32_si128((32 - shift) as i32));
                            cur_vec = next_vec;
                            _mm256_and_si256(_mm256_or_si256(shifted, hi), vmask)
                        };
                        let wv = _mm256_loadu_si256(w_block_ptr.add(g * 8) as *const __m256i);
                        let w_odd = _mm256_srli_epi64(wv, 32);

                        if bw <= 30 {
                            // delta <= 2^30 - 1, strictly non-negative i32!
                            acc_even = _mm256_add_epi64(acc_even, _mm256_mul_epi32(delta, wv));
                            acc_odd = _mm256_add_epi64(
                                acc_odd,
                                _mm256_mul_epi32(_mm256_srli_epi64(delta, 32), w_odd),
                            );
                        } else {
                            // bw == 31: bit 30 fits in positive i32, no bit 31 set!
                            // Wait: 2^31 - 1 == i32::MAX (0x7FFF_FFFF), ALSO strictly non-negative i32!
                            acc_even = _mm256_add_epi64(acc_even, _mm256_mul_epi32(delta, wv));
                            acc_odd = _mm256_add_epi64(
                                acc_odd,
                                _mm256_mul_epi32(_mm256_srli_epi64(delta, 32), w_odd),
                            );
                        }
                    }
                }
            }
        }

        let simd_sum = hsum_epi64_avx2(_mm256_add_epi64(acc_even, acc_odd)) as i64;
        let mut total = scalar_acc.wrapping_add(simd_sum);

        if tail_len > 0 {
            let b_idx = num_full;
            let base = self.bases[b_idx];
            let bw = self.widths[b_idx];
            let w_slice = &weights[num_full * BLOCK_LEN..self.len];
            if bw == 0 {
                let mut w_sum: i64 = 0;
                for &w in w_slice {
                    w_sum = w_sum.wrapping_add(w as i64);
                }
                total = total.wrapping_add((base as i64).wrapping_mul(w_sum));
            } else {
                let mut buf = [0u32; BLOCK_LEN];
                let off = self.offsets[b_idx];
                unpack_block_256_avx2(
                    self.payload.as_ptr().add(off),
                    base,
                    bw,
                    buf.as_mut_ptr(),
                );
                for i in 0..tail_len {
                    total = total.wrapping_add((buf[i] as i64).wrapping_mul(w_slice[i] as i64));
                }
            }
        }

        total
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn count_ge_avx2(&self, threshold: u32) -> usize {
        if threshold == 0 {
            return self.len;
        }
        let num_full = self.len / BLOCK_LEN;
        let tail_len = self.len % BLOCK_LEN;

        let zero = _mm256_setzero_si256();
        let mask_0f = _mm256_set1_epi8(0x0F);
        let mask_ffff = _mm256_set1_epi32(0xFFFF);
        let mask_u32 = _mm256_set1_epi64x(0xFFFF_FFFF);

        let mut ymm_count64 = zero;
        let mut fast_count: usize = 0;

        let payload_ptr = self.payload.as_ptr();

        for b_idx in 0..num_full {
            let base = *self.bases.get_unchecked(b_idx);
            // Block min short-circuit: all 256 elements >= base >= threshold! (0 payload DRAM reads!)
            if base >= threshold {
                fast_count += BLOCK_LEN;
                continue;
            }
            let bw = *self.widths.get_unchecked(b_idx);
            if bw == 0 {
                continue;
            }
            let need = threshold - base; // >= 1 since base < threshold
            // Block max short-circuit: max delta in block is (2^bw - 1) < need! (0 payload DRAM reads!)
            if bw < 32 && (need as u64) >= (1u64 << bw) {
                continue;
            }

            let ptr = payload_ptr.add(*self.offsets.get_unchecked(b_idx)) as *const __m256i;

            match bw {
                4 => {
                    // need in 1..=15 -> compare 64 nibbles per YMM load directly as u8!
                    let vneed8 = _mm256_set1_epi8(need as i8);
                    let mut byte_cnt = zero;
                    for i in 0..4 {
                        let w = _mm256_loadu_si256(ptr.add(i));
                        let lo = _mm256_and_si256(w, mask_0f);
                        let hi = _mm256_and_si256(_mm256_srli_epi16(w, 4), mask_0f);
                        let c_lo = _mm256_cmpeq_epi8(_mm256_max_epu8(lo, vneed8), lo);
                        let c_hi = _mm256_cmpeq_epi8(_mm256_max_epu8(hi, vneed8), hi);
                        byte_cnt = _mm256_sub_epi8(byte_cnt, c_lo);
                        byte_cnt = _mm256_sub_epi8(byte_cnt, c_hi);
                    }
                    ymm_count64 = _mm256_add_epi64(ymm_count64, _mm256_sad_epu8(byte_cnt, zero));
                }
                8 => {
                    // need in 1..=255 -> compare 32 bytes per YMM load directly as u8!
                    let vneed8 = _mm256_set1_epi8(need as u8 as i8);
                    let mut byte_cnt = zero;
                    for i in 0..8 {
                        let w = _mm256_loadu_si256(ptr.add(i));
                        let cmp = _mm256_cmpeq_epi8(_mm256_max_epu8(w, vneed8), w);
                        byte_cnt = _mm256_sub_epi8(byte_cnt, cmp);
                    }
                    ymm_count64 = _mm256_add_epi64(ymm_count64, _mm256_sad_epu8(byte_cnt, zero));
                }
                16 => {
                    // need in 1..=65535 -> compare 16 u16 words per YMM load directly!
                    let vneed16 = _mm256_set1_epi16(need as u16 as i16);
                    let mut word_cnt = zero;
                    for i in 0..16 {
                        let w = _mm256_loadu_si256(ptr.add(i));
                        let cmp = _mm256_cmpeq_epi16(_mm256_max_epu16(w, vneed16), w);
                        word_cnt = _mm256_sub_epi16(word_cnt, cmp);
                    }
                    let cnt32 = _mm256_add_epi32(
                        _mm256_and_si256(word_cnt, mask_ffff),
                        _mm256_srli_epi32(word_cnt, 16),
                    );
                    ymm_count64 = _mm256_add_epi64(
                        ymm_count64,
                        _mm256_add_epi64(
                            _mm256_and_si256(cnt32, mask_u32),
                            _mm256_srli_epi64(cnt32, 32),
                        ),
                    );
                }
                32 => {
                    let vneed32 = _mm256_set1_epi32(need as i32);
                    let mut cnt32 = zero;
                    for g in 0..32 {
                        let d = _mm256_loadu_si256(ptr.add(g));
                        let cmp = _mm256_cmpeq_epi32(_mm256_max_epu32(d, vneed32), d);
                        cnt32 = _mm256_sub_epi32(cnt32, cmp);
                    }
                    ymm_count64 = _mm256_add_epi64(
                        ymm_count64,
                        _mm256_add_epi64(
                            _mm256_and_si256(cnt32, mask_u32),
                            _mm256_srli_epi64(cnt32, 32),
                        ),
                    );
                }
                _ => {
                    let vneed32 = _mm256_set1_epi32(need as i32);
                    let vmask = _mm256_set1_epi32(((1u32 << bw) - 1) as i32);
                    let b_usize = bw as usize;
                    let mut cur_w = 0usize;
                    let mut cur_vec = _mm256_loadu_si256(ptr);
                    let mut cnt32 = zero;

                    for g in 0..32 {
                        let bit_pos = g * b_usize;
                        let w_idx = bit_pos >> 5;
                        let shift = bit_pos & 31;
                        if w_idx > cur_w {
                            cur_w = w_idx;
                            cur_vec = _mm256_loadu_si256(ptr.add(w_idx));
                        }
                        let shifted = _mm256_srl_epi32(cur_vec, _mm_cvtsi32_si128(shift as i32));
                        let delta = if shift + b_usize <= 32 {
                            _mm256_and_si256(shifted, vmask)
                        } else {
                            let next_vec = _mm256_loadu_si256(ptr.add(w_idx + 1));
                            cur_w = w_idx + 1;
                            let hi =
                                _mm256_sll_epi32(next_vec, _mm_cvtsi32_si128((32 - shift) as i32));
                            cur_vec = next_vec;
                            _mm256_and_si256(_mm256_or_si256(shifted, hi), vmask)
                        };
                        let cmp = _mm256_cmpeq_epi32(_mm256_max_epu32(delta, vneed32), delta);
                        cnt32 = _mm256_sub_epi32(cnt32, cmp);
                    }
                    ymm_count64 = _mm256_add_epi64(
                        ymm_count64,
                        _mm256_add_epi64(
                            _mm256_and_si256(cnt32, mask_u32),
                            _mm256_srli_epi64(cnt32, 32),
                        ),
                    );
                }
            }
        }

        let mut total = fast_count + (hsum_epi64_avx2(ymm_count64) as usize);

        if tail_len > 0 {
            let b_idx = num_full;
            let base = self.bases[b_idx];
            let bw = self.widths[b_idx];
            if base >= threshold {
                total += tail_len;
            } else if bw > 0 {
                let need = (threshold - base) as u64;
                if bw == 32 || need < (1u64 << bw) {
                    let mut buf = [0u32; BLOCK_LEN];
                    let off = self.offsets[b_idx];
                    unpack_block_256_avx2(
                        self.payload.as_ptr().add(off),
                        base,
                        bw,
                        buf.as_mut_ptr(),
                    );
                    for &v in &buf[..tail_len] {
                        if v >= threshold {
                            total += 1;
                        }
                    }
                }
            }
        }

        total
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn decode_all_avx2(&self, out: &mut [u32]) {
        let num_full = self.len / BLOCK_LEN;
        let tail_len = self.len % BLOCK_LEN;
        let out_ptr = out.as_mut_ptr();
        let payload_ptr = self.payload.as_ptr();

        for b_idx in 0..num_full {
            let base = *self.bases.get_unchecked(b_idx);
            let bw = *self.widths.get_unchecked(b_idx);
            let dst = out_ptr.add(b_idx * BLOCK_LEN);
            if bw == 0 {
                let vbase = _mm256_set1_epi32(base as i32);
                for g in 0..32 {
                    _mm256_storeu_si256(dst.add(g * 8) as *mut __m256i, vbase);
                }
            } else {
                let off = *self.offsets.get_unchecked(b_idx);
                unpack_block_256_avx2(payload_ptr.add(off), base, bw, dst);
            }
        }

        if tail_len > 0 {
            let b_idx = num_full;
            let base = self.bases[b_idx];
            let bw = self.widths[b_idx];
            if bw == 0 {
                out[num_full * BLOCK_LEN..self.len].fill(base);
            } else {
                let mut buf = [0u32; BLOCK_LEN];
                let off = self.offsets[b_idx];
                unpack_block_256_avx2(payload_ptr.add(off), base, bw, buf.as_mut_ptr());
                out[num_full * BLOCK_LEN..self.len].copy_from_slice(&buf[..tail_len]);
            }
        }
    }
}

// =============================================================================
// Fair AVX2 Raw Baselines (4x-unrolled multi-accumulator DDR4 saturating loops)
// =============================================================================

/// Fair AVX2 raw `u32 -> u64` sum baseline (4x-unrolled = 128 bytes / two cache lines per iter,
/// zero Port-5-only shuffles). Falls back to bit-identical scalar sum if AVX2 is unavailable.
pub fn raw_avx2_sum_u64(data: &[u32]) -> u64 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if crate::simd_avx2_enabled() {
            // SAFETY: AVX2 detected at runtime.
            return unsafe { raw_avx2_sum_u64_inner(data) };
        }
        if crate::simd_sse2_enabled() {
            // SAFETY: 128-bit SSE2 baseline on x86_64 / runtime-verified on x86.
            return unsafe { raw_sse2_sum_u64_inner(data) };
        }
    }
    raw_scalar_sum_u64(data)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
unsafe fn raw_sse2_sum_u64_inner(data: &[u32]) -> u64 {
    let len = data.len();
    let ptr = data.as_ptr();
    let zero = _mm_setzero_si128();
    let mask_u32 = _mm_set_epi32(0, -1, 0, -1);

    let mut acc0 = zero;
    let mut acc1 = zero;
    let mut acc2 = zero;
    let mut acc3 = zero;

    let mut i = 0usize;
    // Process 16 x u32 (64 bytes = 1 cache line) per SSE2 iteration
    while i + 16 <= len {
        let v0 = _mm_loadu_si128(ptr.add(i) as *const __m128i);
        let v1 = _mm_loadu_si128(ptr.add(i + 4) as *const __m128i);
        let v2 = _mm_loadu_si128(ptr.add(i + 8) as *const __m128i);
        let v3 = _mm_loadu_si128(ptr.add(i + 12) as *const __m128i);

        acc0 = _mm_add_epi64(
            acc0,
            _mm_add_epi64(_mm_and_si128(v0, mask_u32), _mm_srli_epi64(v0, 32)),
        );
        acc1 = _mm_add_epi64(
            acc1,
            _mm_add_epi64(_mm_and_si128(v1, mask_u32), _mm_srli_epi64(v1, 32)),
        );
        acc2 = _mm_add_epi64(
            acc2,
            _mm_add_epi64(_mm_and_si128(v2, mask_u32), _mm_srli_epi64(v2, 32)),
        );
        acc3 = _mm_add_epi64(
            acc3,
            _mm_add_epi64(_mm_and_si128(v3, mask_u32), _mm_srli_epi64(v3, 32)),
        );
        i += 16;
    }

    let sum128 = _mm_add_epi64(_mm_add_epi64(acc0, acc1), _mm_add_epi64(acc2, acc3));
    let mut lanes = [0u64; 2];
    _mm_storeu_si128(lanes.as_mut_ptr() as *mut __m128i, sum128);
    let mut total = lanes[0].wrapping_add(lanes[1]);
    while i < len {
        total = total.wrapping_add(*ptr.add(i) as u64);
        i += 1;
    }
    total
}

pub(crate) fn raw_scalar_sum_u64(data: &[u32]) -> u64 {
    let mut sum: u64 = 0;
    for &v in data {
        sum = sum.wrapping_add(v as u64);
    }
    sum
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn raw_avx2_sum_u64_inner(data: &[u32]) -> u64 {
    let len = data.len();
    let ptr = data.as_ptr();
    let zero = _mm256_setzero_si256();
    let mask_u32 = _mm256_set1_epi64x(0xFFFF_FFFF);

    let mut acc0 = zero;
    let mut acc1 = zero;
    let mut acc2 = zero;
    let mut acc3 = zero;

    let mut i = 0usize;
    // Process 32 x u32 (128 bytes = 2 full 64-byte cache lines) per iteration
    while i + 32 <= len {
        let v0 = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
        let v1 = _mm256_loadu_si256(ptr.add(i + 8) as *const __m256i);
        let v2 = _mm256_loadu_si256(ptr.add(i + 16) as *const __m256i);
        let v3 = _mm256_loadu_si256(ptr.add(i + 24) as *const __m256i);

        acc0 = _mm256_add_epi64(
            acc0,
            _mm256_add_epi64(_mm256_and_si256(v0, mask_u32), _mm256_srli_epi64(v0, 32)),
        );
        acc1 = _mm256_add_epi64(
            acc1,
            _mm256_add_epi64(_mm256_and_si256(v1, mask_u32), _mm256_srli_epi64(v1, 32)),
        );
        acc2 = _mm256_add_epi64(
            acc2,
            _mm256_add_epi64(_mm256_and_si256(v2, mask_u32), _mm256_srli_epi64(v2, 32)),
        );
        acc3 = _mm256_add_epi64(
            acc3,
            _mm256_add_epi64(_mm256_and_si256(v3, mask_u32), _mm256_srli_epi64(v3, 32)),
        );
        i += 32;
    }

    while i + 8 <= len {
        let v = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
        acc0 = _mm256_add_epi64(
            acc0,
            _mm256_add_epi64(_mm256_and_si256(v, mask_u32), _mm256_srli_epi64(v, 32)),
        );
        i += 8;
    }

    let sum_ymm = _mm256_add_epi64(_mm256_add_epi64(acc0, acc1), _mm256_add_epi64(acc2, acc3));
    let mut total = hsum_epi64_avx2(sum_ymm);

    while i < len {
        total = total.wrapping_add(*ptr.add(i) as u64);
        i += 1;
    }
    total
}

/// Fair AVX2 raw unsigned `>= threshold` count baseline (4x-unrolled `vpmaxud` + `vpcmpeqd`).
pub fn raw_avx2_count_ge(data: &[u32], threshold: u32) -> usize {
    if threshold == 0 {
        return data.len();
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if crate::simd_avx2_enabled() {
            // SAFETY: AVX2 detected at runtime.
            return unsafe { raw_avx2_count_ge_inner(data, threshold) };
        }
        if crate::simd_sse2_enabled() {
            // SAFETY: Pure SSE2 (`_mm_xor_si128` sign-bias + `_mm_cmpgt_epi32`), works on 100% of x86_64 CPUs!
            return unsafe { raw_sse2_count_ge_inner(data, threshold) };
        }
    }
    raw_scalar_count_ge(data, threshold)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
unsafe fn raw_sse2_count_ge_inner(data: &[u32], threshold: u32) -> usize {
    let len = data.len();
    let ptr = data.as_ptr();
    let zero = _mm_setzero_si128();
    let sign_flip = _mm_set1_epi32(i32::MIN);
    // Unsigned `v >= threshold` <=> signed `(v ^ 0x80000000) > ((threshold - 1) ^ 0x80000000)` (since threshold > 0)!
    let thr_minus_1_biased = _mm_set1_epi32(((threshold - 1) ^ 0x8000_0000) as i32);
    let mask_u32 = _mm_set_epi32(0, -1, 0, -1);

    let mut total64 = zero;
    let mut i = 0usize;
    const CHUNK_ELEMS: usize = 65_536;
    while i + 16 <= len {
        let chunk_end = (i + CHUNK_ELEMS).min(len - (len % 16));
        let mut c0 = zero;
        let mut c1 = zero;
        while i < chunk_end {
            let v0 = _mm_xor_si128(_mm_loadu_si128(ptr.add(i) as *const __m128i), sign_flip);
            let v1 = _mm_xor_si128(_mm_loadu_si128(ptr.add(i + 4) as *const __m128i), sign_flip);
            let v2 = _mm_xor_si128(_mm_loadu_si128(ptr.add(i + 8) as *const __m128i), sign_flip);
            let v3 = _mm_xor_si128(_mm_loadu_si128(ptr.add(i + 12) as *const __m128i), sign_flip);

            c0 = _mm_sub_epi32(c0, _mm_cmpgt_epi32(v0, thr_minus_1_biased));
            c1 = _mm_sub_epi32(c1, _mm_cmpgt_epi32(v1, thr_minus_1_biased));
            c0 = _mm_sub_epi32(c0, _mm_cmpgt_epi32(v2, thr_minus_1_biased));
            c1 = _mm_sub_epi32(c1, _mm_cmpgt_epi32(v3, thr_minus_1_biased));
            i += 16;
        }
        let c32 = _mm_add_epi32(c0, c1);
        total64 = _mm_add_epi64(
            total64,
            _mm_add_epi64(_mm_and_si128(c32, mask_u32), _mm_srli_epi64(c32, 32)),
        );
    }

    let mut lanes = [0u64; 2];
    _mm_storeu_si128(lanes.as_mut_ptr() as *mut __m128i, total64);
    let mut count = (lanes[0] + lanes[1]) as usize;
    while i < len {
        if *ptr.add(i) >= threshold {
            count += 1;
        }
        i += 1;
    }
    count
}

pub(crate) fn raw_scalar_count_ge(data: &[u32], threshold: u32) -> usize {
    let mut count = 0usize;
    for &v in data {
        if v >= threshold {
            count += 1;
        }
    }
    count
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn raw_avx2_count_ge_inner(data: &[u32], threshold: u32) -> usize {
    let len = data.len();
    let ptr = data.as_ptr();
    let zero = _mm256_setzero_si256();
    let vthresh = _mm256_set1_epi32(threshold as i32);
    let mask_u32 = _mm256_set1_epi64x(0xFFFF_FFFF);

    let mut total64 = zero;
    let mut i = 0usize;

    // Drain u32 lane counters into u64 every 65,536 elements (well below u32::MAX)
    const CHUNK_ELEMS: usize = 65_536;
    while i + 32 <= len {
        let chunk_end = (i + CHUNK_ELEMS).min(len - (len % 32));
        let mut c0 = zero;
        let mut c1 = zero;
        let mut c2 = zero;
        let mut c3 = zero;

        while i < chunk_end {
            let v0 = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
            let v1 = _mm256_loadu_si256(ptr.add(i + 8) as *const __m256i);
            let v2 = _mm256_loadu_si256(ptr.add(i + 16) as *const __m256i);
            let v3 = _mm256_loadu_si256(ptr.add(i + 24) as *const __m256i);

            c0 = _mm256_sub_epi32(c0, _mm256_cmpeq_epi32(_mm256_max_epu32(v0, vthresh), v0));
            c1 = _mm256_sub_epi32(c1, _mm256_cmpeq_epi32(_mm256_max_epu32(v1, vthresh), v1));
            c2 = _mm256_sub_epi32(c2, _mm256_cmpeq_epi32(_mm256_max_epu32(v2, vthresh), v2));
            c3 = _mm256_sub_epi32(c3, _mm256_cmpeq_epi32(_mm256_max_epu32(v3, vthresh), v3));
            i += 32;
        }

        let c01 = _mm256_add_epi32(c0, c1);
        let c23 = _mm256_add_epi32(c2, c3);
        let c = _mm256_add_epi32(c01, c23);
        total64 = _mm256_add_epi64(
            total64,
            _mm256_add_epi64(_mm256_and_si256(c, mask_u32), _mm256_srli_epi64(c, 32)),
        );
    }

    let mut total = hsum_epi64_avx2(total64) as usize;
    while i < len {
        if *ptr.add(i) >= threshold {
            total += 1;
        }
        i += 1;
    }
    total
}

// =============================================================================
// Internal 256-Element Block BitPack / Unpack Helpers
// =============================================================================

pub(crate) fn pack_block_256(deltas: &[u32; BLOCK_LEN], bw: u8, out: &mut [u8]) {
    debug_assert!((1..=32).contains(&bw));
    debug_assert_eq!(out.len(), 32 * (bw as usize));
    out.fill(0);

    let b_usize = bw as usize;
    for g in 0..32 {
        let bit_pos = g * b_usize;
        let w_idx = bit_pos >> 5;
        let shift = bit_pos & 31;
        let straddles = shift + b_usize > 32;

        for lane in 0..8 {
            let d = deltas[g * 8 + lane];
            let off0 = w_idx * 32 + lane * 4;
            let prev0 = u32::from_le_bytes([out[off0], out[off0 + 1], out[off0 + 2], out[off0 + 3]]);
            let next0 = prev0 | (d << shift);
            out[off0..off0 + 4].copy_from_slice(&next0.to_le_bytes());

            if straddles {
                let off1 = off0 + 32;
                let prev1 =
                    u32::from_le_bytes([out[off1], out[off1 + 1], out[off1 + 2], out[off1 + 3]]);
                let next1 = prev1 | (d >> (32 - shift));
                out[off1..off1 + 4].copy_from_slice(&next1.to_le_bytes());
            }
        }
    }
}

pub(crate) fn unpack_block_256_scalar(packed: &[u8], base: u32, bw: u8, out: &mut [u32; BLOCK_LEN]) {
    debug_assert!((1..=32).contains(&bw));
    let mask: u32 = if bw == 32 {
        u32::MAX
    } else {
        (1u32 << bw) - 1
    };
    let b_usize = bw as usize;

    for g in 0..32 {
        let bit_pos = g * b_usize;
        let w_idx = bit_pos >> 5;
        let shift = bit_pos & 31;
        let straddles = shift + b_usize > 32;

        for lane in 0..8 {
            let off0 = w_idx * 32 + lane * 4;
            let w0 = u32::from_le_bytes([
                packed[off0],
                packed[off0 + 1],
                packed[off0 + 2],
                packed[off0 + 3],
            ]);
            let d = if !straddles {
                (w0 >> shift) & mask
            } else {
                let off1 = off0 + 32;
                let w1 = u32::from_le_bytes([
                    packed[off1],
                    packed[off1 + 1],
                    packed[off1 + 2],
                    packed[off1 + 3],
                ]);
                ((w0 >> shift) | (w1 << (32 - shift))) & mask
            };
            out[g * 8 + lane] = base.wrapping_add(d);
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn unpack_block_256_avx2(packed_ptr: *const u8, base: u32, bw: u8, dst_ptr: *mut u32) {
    let ptr = packed_ptr as *const __m256i;
    let vbase = _mm256_set1_epi32(base as i32);

    if bw == 32 {
        for g in 0..32 {
            let w = _mm256_loadu_si256(ptr.add(g));
            _mm256_storeu_si256(dst_ptr.add(g * 8) as *mut __m256i, _mm256_add_epi32(w, vbase));
        }
        return;
    }

    let vmask = _mm256_set1_epi32(((1u32 << bw) - 1) as i32);
    let b_usize = bw as usize;
    let mut cur_w = 0usize;
    let mut cur_vec = _mm256_loadu_si256(ptr);

    for g in 0..32 {
        let bit_pos = g * b_usize;
        let w_idx = bit_pos >> 5;
        let shift = bit_pos & 31;
        if w_idx > cur_w {
            cur_w = w_idx;
            cur_vec = _mm256_loadu_si256(ptr.add(w_idx));
        }
        let shifted = _mm256_srl_epi32(cur_vec, _mm_cvtsi32_si128(shift as i32));
        let delta = if shift + b_usize <= 32 {
            _mm256_and_si256(shifted, vmask)
        } else {
            let next_vec = _mm256_loadu_si256(ptr.add(w_idx + 1));
            cur_w = w_idx + 1;
            let hi = _mm256_sll_epi32(next_vec, _mm_cvtsi32_si128((32 - shift) as i32));
            cur_vec = next_vec;
            _mm256_and_si256(_mm256_or_si256(shifted, hi), vmask)
        };
        _mm256_storeu_si256(
            dst_ptr.add(g * 8) as *mut __m256i,
            _mm256_add_epi32(delta, vbase),
        );
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn sum_i32_block_256_avx2(w_ptr: *const i32) -> i64 {
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    for i in 0..16 {
        let v0 = _mm256_loadu_si256(w_ptr.add(i * 16) as *const __m256i);
        let v1 = _mm256_loadu_si256(w_ptr.add(i * 16 + 8) as *const __m256i);
        // Sign-extend low 128 and high 128 32-bit signed integers to i64!
        acc0 = _mm256_add_epi64(acc0, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(v0)));
        acc1 = _mm256_add_epi64(acc1, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(v0, 1)));
        acc0 = _mm256_add_epi64(acc0, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(v1)));
        acc1 = _mm256_add_epi64(acc1, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(v1, 1)));
    }
    hsum_epi64_avx2(_mm256_add_epi64(acc0, acc1)) as i64
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn hsum_epi64_avx2(v: __m256i) -> u64 {
    let lo128 = _mm256_castsi256_si128(v);
    let hi128 = _mm256_extracti128_si256(v, 1);
    let sum128 = _mm_add_epi64(lo128, hi128);
    let hi64 = _mm_unpackhi_epi64(sum128, sum128);
    let sum64 = _mm_add_epi64(sum128, hi64);
    _mm_cvtsi128_si64(sum64) as u64
}
