// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! `SplitPlanePfor`: Physically Separated High-4-bit & Low-8-bit Plane PFOR with
//! Decompression-Free Homomorphic Algebra (`sum_u64`, `dot_i8`) and High-Plane Pruning
//! (`count_ge`, `count_between`).
//!
//! Mathematical Decomposition per 256-tuple block `b`:
//! $$x_i = B_b + 256 \cdot H_i + L_i + P_i$$
//! where $\delta_i = x_i - B_b \ge 0$:
//! - If $\delta_i \le 4095$ (12-bit normal range):
//!   $H_i = (\delta_i \gg 8) \in [0, 15]$, $L_i = (\delta_i \ \& \ \text{0xFF}) \in [0, 255]$, $P_i = 0$.
//! - If $\delta_i > 4095$ (sparse outlier):
//!   $H_i = 15$, $L_i = 255$ (saturated 12-bit sentinel = $4095$), and sparse patch
//!   $P_i = \delta_i - 4095 > 0$.
//!
//! Because $256 H_i + L_i = \min(\delta_i, 4095)$, EVERY operation is 100% exact without
//! per-element reconstruction:
//! - $\sum x_i = n_b B_b + 256 \sum H_i + \sum L_i + \sum P_i$
//! - $\sum x_i w_i = B_b \sum w_i + 256 \sum H_i w_i + \sum L_i w_i + \sum P_i w_i$
//! - For any $T \in [1, 4095]$: $\delta_i \ge T \iff 256 H_i + L_i \ge T$ (outliers have
//!   $H_i = 15, L_i = 255 \implies 4095 \ge T$, automatically passing with zero patch fixups!).
//! - For $T \ge 4096$: $\delta_i \ge T$ holds ONLY for sparse patches with $4095 + P_i \ge T$,
//!   skipping both `high_nibbles` and `low_bytes` planes completely!
//!
//! Microarchitectural Nibble Layout inside each 128-byte block of `high_nibbles`:
//! Each 256-tuple block comprises 4 cache-line groups `c in 0..4` (64 elements per group).
//! Within group `c`, byte `j in 0..32` at `high_nibbles[b*128 + 32*c + j]` stores:
//! `H[64*c + j] | (H[64*c + 32 + j] << 4)`.
//! Thus `vh & 0x0F` aligns 1-to-1 with `low_bytes[b*256 + 64*c .. +32]` and `(vh >> 4) & 0x0F`
//! aligns 1-to-1 with `low_bytes[b*256 + 64*c + 32 .. +64]` with ZERO cross-lane shuffles!

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub const SPLIT_BLOCK_LEN: usize = 256;
const MAX_12BIT: u32 = 4095;

/// Compact 16-byte per-256-tuple block header (`0.0625 B/elem`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitBlockMeta {
    pub base: u32,
    pub max_delta: u32,
    pub patch_start: u32,
    pub patch_len: u16,
    pub all_high_zero: bool,
}

/// Exact block- and plane-pruning telemetry returned by [`SplitPlanePfor::count_ge`]
/// and [`SplitPlanePfor::count_between`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PlanePruneStats {
    pub total_blocks: usize,
    pub block_meta_pruned: usize,
    pub high_plane_decided_blocks: usize,
    pub low_plane_touched_blocks: usize,
    pub physical_bytes_read: usize,
}

/// Physically separated 8+4-bit Split-Plane Patched Frame-of-Reference column.
#[derive(Debug, Clone)]
pub struct SplitPlanePfor {
    len: usize,
    metas: Vec<SplitBlockMeta>,
    /// Contiguous high-4-bit plane: `128` bytes per 256-tuple block.
    high_nibbles: Vec<u8>,
    /// Contiguous low-8-bit plane: `256` bytes per 256-tuple block (separate allocation!).
    low_bytes: Vec<u8>,
    /// Sparse outlier indices within block (`0..=255`).
    patch_indices: Vec<u8>,
    /// Sparse outlier additive deltas (`delta - 4095 > 0`).
    patch_extra_deltas: Vec<u32>,
}

impl SplitPlanePfor {
    /// Compresses `data` into physically separated `high_nibbles` (128 B/block) and `low_bytes`
    /// (256 B/block) planes plus compact block headers and sparse `> 12-bit` additive patches.
    pub fn from_slice(data: &[u32]) -> Self {
        if data.is_empty() {
            return Self {
                len: 0,
                metas: Vec::new(),
                high_nibbles: Vec::new(),
                low_bytes: Vec::new(),
                patch_indices: Vec::new(),
                patch_extra_deltas: Vec::new(),
            };
        }

        let num_blocks = data.len().div_ceil(SPLIT_BLOCK_LEN);
        let mut metas = Vec::with_capacity(num_blocks);
        let mut high_nibbles = vec![0u8; num_blocks * 128];
        let mut low_bytes = vec![0u8; num_blocks * 256];
        let mut patch_indices = Vec::new();
        let mut patch_extra_deltas = Vec::new();

        let mut h_buf = [0u8; SPLIT_BLOCK_LEN];

        for (b_idx, chunk) in data.chunks(SPLIT_BLOCK_LEN).enumerate() {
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
            let all_high_zero = max_delta <= 255;
            let patch_start = patch_indices.len() as u32;

            let low_out = &mut low_bytes[b_idx * 256..(b_idx + 1) * 256];
            if !all_high_zero {
                h_buf.fill(0);
            }

            for (i, &v) in chunk.iter().enumerate() {
                let delta = v - min_v;
                if delta <= MAX_12BIT {
                    low_out[i] = (delta & 0xFF) as u8;
                    if !all_high_zero {
                        h_buf[i] = ((delta >> 8) & 0x0F) as u8;
                    }
                } else {
                    low_out[i] = 0xFF;
                    h_buf[i] = 0x0F;
                    patch_indices.push(i as u8);
                    patch_extra_deltas.push(delta - MAX_12BIT);
                }
            }

            if !all_high_zero {
                let high_out = &mut high_nibbles[b_idx * 128..(b_idx + 1) * 128];
                for c in 0..4 {
                    let base_elem = c * 64;
                    let base_byte = c * 32;
                    for j in 0..32 {
                        high_out[base_byte + j] =
                            h_buf[base_elem + j] | (h_buf[base_elem + 32 + j] << 4);
                    }
                }
            }

            let patch_len = (patch_indices.len() as u32 - patch_start) as u16;
            metas.push(SplitBlockMeta {
                base: min_v,
                max_delta,
                patch_start,
                patch_len,
                all_high_zero,
            });
        }

        Self {
            len: data.len(),
            metas,
            high_nibbles,
            low_bytes,
            patch_indices,
            patch_extra_deltas,
        }
    }

    /// Number of logical `u32` elements stored.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Number of 256-tuple blocks.
    #[inline]
    pub fn num_blocks(&self) -> usize {
        self.metas.len()
    }

    /// Uncompressed `u32` byte size (`self.len() * 4`).
    #[inline]
    pub fn logical_bytes(&self) -> usize {
        self.len * std::mem::size_of::<u32>()
    }

    /// Total physical compressed footprint across both planes, block headers, and sparse patches.
    /// Note: blocks with `all_high_zero` keep their 128 B virtual stride in `high_nibbles` for
    /// direct O(1) pointer indexing without offset tables.
    #[inline]
    pub fn compressed_bytes(&self) -> usize {
        self.high_nibbles.len()
            + self.low_bytes.len()
            + self.metas.len() * std::mem::size_of::<SplitBlockMeta>()
            + self.patch_indices.len() * std::mem::size_of::<u8>()
            + self.patch_extra_deltas.len() * std::mem::size_of::<u32>()
    }

    /// Active compressed byte footprint excluding elided `all_high_zero` high-nibble blocks.
    #[inline]
    pub fn active_plane_bytes(&self) -> usize {
        let active_high_blocks = self.metas.iter().filter(|m| !m.all_high_zero).count();
        active_high_blocks * 128
            + self.low_bytes.len()
            + self.metas.len() * std::mem::size_of::<SplitBlockMeta>()
            + self.patch_indices.len() * std::mem::size_of::<u8>()
            + self.patch_extra_deltas.len() * std::mem::size_of::<u32>()
    }

    /// Raw high-nibble plane slice (`128 * num_blocks` bytes).
    #[inline]
    pub fn high_nibbles(&self) -> &[u8] {
        &self.high_nibbles
    }

    /// Raw low-byte plane slice (`256 * num_blocks` bytes).
    #[inline]
    pub fn low_bytes(&self) -> &[u8] {
        &self.low_bytes
    }

    /// Per-block metadata headers.
    #[inline]
    pub fn block_metas(&self) -> &[SplitBlockMeta] {
        &self.metas
    }

    /// Sparse `(idx_in_block, extra_delta)` exception slices.
    #[inline]
    pub fn sparse_patches(&self) -> (&[u8], &[u32]) {
        (&self.patch_indices, &self.patch_extra_deltas)
    }

    /// Raw pointers `(high_nibbles_ptr, low_bytes_ptr, num_blocks_256)` for runtime JIT kernels.
    #[inline]
    pub fn high_plane_ptr_and_blocks(&self) -> (*const u8, *const u8, usize) {
        (
            self.high_nibbles.as_ptr(),
            self.low_bytes.as_ptr(),
            self.metas.len(),
        )
    }

    /// O(1) random element extraction.
    #[inline]
    pub fn get(&self, idx: usize) -> u32 {
        assert!(
            idx < self.len,
            "SplitPlanePfor::get index {} out of bounds for len {}",
            idx,
            self.len
        );
        let b_idx = idx >> 8;
        let in_block = idx & 255;
        let meta = &self.metas[b_idx];

        let low = self.low_bytes[b_idx * 256 + in_block] as u32;
        let high = if meta.all_high_zero {
            0u32
        } else {
            let c = in_block >> 6;
            let rem = in_block & 63;
            let byte = self.high_nibbles[b_idx * 128 + (c << 5) + (rem & 31)];
            let shift = (rem >> 5) << 2;
            ((byte >> shift) & 0x0F) as u32
        };

        let mut delta = (high << 8) | low;
        if delta == MAX_12BIT && meta.patch_len > 0 {
            let start = meta.patch_start as usize;
            let end = start + meta.patch_len as usize;
            let p_idx_slice = &self.patch_indices[start..end];
            if let Ok(pos) = p_idx_slice.binary_search(&(in_block as u8)) {
                delta += self.patch_extra_deltas[start + pos];
            }
        }
        meta.base + delta
    }

    /// Materializes all elements to a `Vec<u32>` (primarily for verification).
    pub fn to_vec(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.len);
        for i in 0..self.len {
            out.push(self.get(i));
        }
        out
    }

    #[inline]
    fn block_len(&self, b_idx: usize) -> usize {
        let rem = self.len - b_idx * SPLIT_BLOCK_LEN;
        rem.min(SPLIT_BLOCK_LEN)
    }

    /// Homomorphic compressed-domain `u64` sum with ZERO `u32` element reconstruction:
    /// $$\sum x_i = \sum_b n_b B_b + 256 \sum H_i + \sum L_i + \sum P_i$$
    pub fn sum_u64(&self) -> u64 {
        if self.len == 0 {
            return 0;
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 availability verified at runtime.
                return unsafe { self.sum_u64_avx2() };
            }
        }
        self.sum_u64_scalar()
    }

    pub fn sum_u64_scalar(&self) -> u64 {
        let mut base_sum = 0u64;
        let mut high_sum = 0u64;
        for (b_idx, meta) in self.metas.iter().enumerate() {
            let blen = self.block_len(b_idx) as u64;
            base_sum += blen * (meta.base as u64);
            if !meta.all_high_zero {
                let h_slice = &self.high_nibbles[b_idx * 128..(b_idx + 1) * 128];
                for &byte in h_slice {
                    high_sum += ((byte & 0x0F) + (byte >> 4)) as u64;
                }
            }
        }
        let low_sum: u64 = self.low_bytes.iter().map(|&b| b as u64).sum();
        let patch_sum: u64 = self.patch_extra_deltas.iter().map(|&d| d as u64).sum();
        base_sum + (high_sum << 8) + low_sum + patch_sum
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn sum_u64_avx2(&self) -> u64 {
        let zero = _mm256_setzero_si256();
        let mask_0f = _mm256_set1_epi8(0x0F);

        // 1. Sum entire contiguous `low_bytes` plane via 4x unrolled `vpsadbw` (128 bytes/iter).
        let mut low_acc0 = zero;
        let mut low_acc1 = zero;
        let mut low_acc2 = zero;
        let mut low_acc3 = zero;
        let low_ptr = self.low_bytes.as_ptr();
        let num_blocks = self.metas.len();
        let total_low_bytes = num_blocks * 256;
        let mut off = 0usize;
        while off + 256 <= total_low_bytes {
            let v0 = _mm256_loadu_si256(low_ptr.add(off) as *const __m256i);
            let v1 = _mm256_loadu_si256(low_ptr.add(off + 32) as *const __m256i);
            let v2 = _mm256_loadu_si256(low_ptr.add(off + 64) as *const __m256i);
            let v3 = _mm256_loadu_si256(low_ptr.add(off + 96) as *const __m256i);
            let v4 = _mm256_loadu_si256(low_ptr.add(off + 128) as *const __m256i);
            let v5 = _mm256_loadu_si256(low_ptr.add(off + 160) as *const __m256i);
            let v6 = _mm256_loadu_si256(low_ptr.add(off + 192) as *const __m256i);
            let v7 = _mm256_loadu_si256(low_ptr.add(off + 224) as *const __m256i);

            low_acc0 = _mm256_add_epi64(low_acc0, _mm256_sad_epu8(v0, zero));
            low_acc1 = _mm256_add_epi64(low_acc1, _mm256_sad_epu8(v1, zero));
            low_acc2 = _mm256_add_epi64(low_acc2, _mm256_sad_epu8(v2, zero));
            low_acc3 = _mm256_add_epi64(low_acc3, _mm256_sad_epu8(v3, zero));
            low_acc0 = _mm256_add_epi64(low_acc0, _mm256_sad_epu8(v4, zero));
            low_acc1 = _mm256_add_epi64(low_acc1, _mm256_sad_epu8(v5, zero));
            low_acc2 = _mm256_add_epi64(low_acc2, _mm256_sad_epu8(v6, zero));
            low_acc3 = _mm256_add_epi64(low_acc3, _mm256_sad_epu8(v7, zero));
            off += 256;
        }
        let low_sum = hsum_epi64_avx2(_mm256_add_epi64(
            _mm256_add_epi64(low_acc0, low_acc1),
            _mm256_add_epi64(low_acc2, low_acc3),
        ));

        // 2. Sum `base` and `high_nibbles` (64 elements/instruction, skipping `all_high_zero`!).
        let mut base_sum = 0u64;
        let mut high_acc0 = zero;
        let mut high_acc1 = zero;
        let high_ptr = self.high_nibbles.as_ptr();

        for (b_idx, meta) in self.metas.iter().enumerate() {
            let blen = self.block_len(b_idx) as u64;
            base_sum += blen * (meta.base as u64);
            if !meta.all_high_zero {
                let hp = high_ptr.add(b_idx * 128);
                let h0 = _mm256_loadu_si256(hp as *const __m256i);
                let h1 = _mm256_loadu_si256(hp.add(32) as *const __m256i);
                let h2 = _mm256_loadu_si256(hp.add(64) as *const __m256i);
                let h3 = _mm256_loadu_si256(hp.add(96) as *const __m256i);

                let s0 = _mm256_add_epi8(
                    _mm256_and_si256(h0, mask_0f),
                    _mm256_and_si256(_mm256_srli_epi16(h0, 4), mask_0f),
                );
                let s1 = _mm256_add_epi8(
                    _mm256_and_si256(h1, mask_0f),
                    _mm256_and_si256(_mm256_srli_epi16(h1, 4), mask_0f),
                );
                let s2 = _mm256_add_epi8(
                    _mm256_and_si256(h2, mask_0f),
                    _mm256_and_si256(_mm256_srli_epi16(h2, 4), mask_0f),
                );
                let s3 = _mm256_add_epi8(
                    _mm256_and_si256(h3, mask_0f),
                    _mm256_and_si256(_mm256_srli_epi16(h3, 4), mask_0f),
                );

                // Pairwise sum s0+s1 and s2+s3 (max per byte = 4 * 15 = 60 <= 255!) -> 128 elements per vpsadbw!
                let p01 = _mm256_add_epi8(s0, s1);
                let p23 = _mm256_add_epi8(s2, s3);
                high_acc0 = _mm256_add_epi64(high_acc0, _mm256_sad_epu8(p01, zero));
                high_acc1 = _mm256_add_epi64(high_acc1, _mm256_sad_epu8(p23, zero));
            }
        }
        let high_sum = hsum_epi64_avx2(_mm256_add_epi64(high_acc0, high_acc1));
        let patch_sum: u64 = self.patch_extra_deltas.iter().map(|&d| d as u64).sum();

        // Multiply high-plane sum by 256 ONCE!
        base_sum + (high_sum << 8) + low_sum + patch_sum
    }

    /// High-Plane-Pruning `count_ge(threshold)` (`x_i >= threshold`).
    ///
    /// 1. Prunes entire 256-blocks using `(base, base + max_delta)`.
    /// 2. Scans ONLY the 128-byte `high_nibbles` plane against `T_H = (threshold - base) >> 8`.
    /// 3. Touches `low_bytes` ONLY when `T_L > 0` and at least one valid lane has `H_i == T_H`!
    pub fn count_ge(&self, threshold: u32) -> (usize, PlanePruneStats) {
        if self.len == 0 {
            return (0, PlanePruneStats::default());
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 verified at runtime.
                return unsafe { self.count_ge_avx2(threshold) };
            }
        }
        self.count_ge_scalar(threshold)
    }

    pub fn count_ge_scalar(&self, threshold: u32) -> (usize, PlanePruneStats) {
        let mut stats = PlanePruneStats {
            total_blocks: self.metas.len(),
            ..Default::default()
        };
        let mut total_count = 0usize;

        for (b_idx, meta) in self.metas.iter().enumerate() {
            stats.physical_bytes_read += std::mem::size_of::<SplitBlockMeta>();
            let blen = self.block_len(b_idx);

            if threshold <= meta.base {
                stats.block_meta_pruned += 1;
                total_count += blen;
                continue;
            }
            let target_delta = threshold - meta.base;
            if target_delta > meta.max_delta {
                stats.block_meta_pruned += 1;
                continue;
            }

            if target_delta > MAX_12BIT {
                // Only sparse patches can satisfy delta >= 4096.
                let start = meta.patch_start as usize;
                let end = start + meta.patch_len as usize;
                stats.physical_bytes_read += (meta.patch_len as usize) * 5;
                stats.high_plane_decided_blocks += 1;
                for &ed in &self.patch_extra_deltas[start..end] {
                    if MAX_12BIT + ed >= target_delta {
                        total_count += 1;
                    }
                }
                continue;
            }

            let t_h = (target_delta >> 8) as u8;
            let t_l = (target_delta & 0xFF) as u8;

            if meta.all_high_zero {
                // t_h == 0 and t_l > 0 guaranteed because 1 <= target_delta <= max_delta <= 255.
                stats.low_plane_touched_blocks += 1;
                stats.physical_bytes_read += 256;
                let low_slice = &self.low_bytes[b_idx * 256..b_idx * 256 + blen];
                for &lv in low_slice {
                    if lv >= t_l {
                        total_count += 1;
                    }
                }
                continue;
            }

            stats.physical_bytes_read += 128;
            let mut touched_low = false;
            let high_block = &self.high_nibbles[b_idx * 128..(b_idx + 1) * 128];
            let low_block = &self.low_bytes[b_idx * 256..(b_idx + 1) * 256];

            for c in 0..4 {
                for half in 0..2 {
                    let sub_start = c * 64 + half * 32;
                    if sub_start >= blen {
                        break;
                    }
                    let sub_end = (sub_start + 32).min(blen);
                    let shift = half * 4;
                    let mut any_eq = false;
                    for j in 0..(sub_end - sub_start) {
                        let hv = (high_block[c * 32 + j] >> shift) & 0x0F;
                        if hv > t_h || (hv == t_h && t_l == 0) {
                            total_count += 1;
                        } else if hv == t_h {
                            any_eq = true;
                        }
                    }
                    if any_eq {
                        touched_low = true;
                        stats.physical_bytes_read += 32;
                        for j in 0..(sub_end - sub_start) {
                            let hv = (high_block[c * 32 + j] >> shift) & 0x0F;
                            if hv == t_h && low_block[sub_start + j] >= t_l {
                                total_count += 1;
                            }
                        }
                    }
                }
            }

            if touched_low {
                stats.low_plane_touched_blocks += 1;
            } else {
                stats.high_plane_decided_blocks += 1;
            }
        }

        (total_count, stats)
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn count_ge_avx2(&self, threshold: u32) -> (usize, PlanePruneStats) {
        let mut stats = PlanePruneStats {
            total_blocks: self.metas.len(),
            ..Default::default()
        };
        let mut total_count = 0usize;

        for (b_idx, meta) in self.metas.iter().enumerate() {
            stats.physical_bytes_read += std::mem::size_of::<SplitBlockMeta>();
            let blen = self.block_len(b_idx);

            if threshold <= meta.base {
                stats.block_meta_pruned += 1;
                total_count += blen;
                continue;
            }
            let target_delta = threshold - meta.base;
            if target_delta > meta.max_delta {
                stats.block_meta_pruned += 1;
                continue;
            }

            total_count += self.eval_ge_block_avx2(b_idx, meta, blen, target_delta, &mut stats);
        }

        (total_count, stats)
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn eval_ge_block_avx2(
        &self,
        b_idx: usize,
        meta: &SplitBlockMeta,
        blen: usize,
        target_delta: u32,
        stats: &mut PlanePruneStats,
    ) -> usize {
        if target_delta > MAX_12BIT {
            let start = meta.patch_start as usize;
            let end = start + meta.patch_len as usize;
            stats.physical_bytes_read += (meta.patch_len as usize) * 5;
            stats.high_plane_decided_blocks += 1;
            let mut cnt = 0usize;
            for &ed in &self.patch_extra_deltas[start..end] {
                if MAX_12BIT + ed >= target_delta {
                    cnt += 1;
                }
            }
            return cnt;
        }

        let t_h = (target_delta >> 8) as u8;
        let t_l = (target_delta & 0xFF) as u8;
        let v_tl = _mm256_set1_epi8(t_l as i8);
        let low_ptr = self.low_bytes.as_ptr().add(b_idx * 256);

        if meta.all_high_zero {
            // Guaranteed t_h == 0 and t_l > 0.
            stats.low_plane_touched_blocks += 1;
            stats.physical_bytes_read += 256;
            let mut cnt = 0usize;
            for sub in 0..8 {
                let sub_start = sub * 32;
                if sub_start >= blen {
                    break;
                }
                let valid = tail_lane_mask32(blen, sub_start);
                let vl = _mm256_loadu_si256(low_ptr.add(sub_start) as *const __m256i);
                let ge_l = _mm256_cmpeq_epi8(_mm256_max_epu8(vl, v_tl), vl);
                let mask = (_mm256_movemask_epi8(ge_l) as u32) & valid;
                cnt += mask.count_ones() as usize;
            }
            return cnt;
        }

        stats.physical_bytes_read += 128;
        let high_ptr = self.high_nibbles.as_ptr().add(b_idx * 128);
        let mask_0f = _mm256_set1_epi8(0x0F);

        if blen == SPLIT_BLOCK_LEN {
            let v_zero = _mm256_setzero_si256();
            let vh0 = _mm256_loadu_si256(high_ptr as *const __m256i);
            let vh1 = _mm256_loadu_si256(high_ptr.add(32) as *const __m256i);
            let vh2 = _mm256_loadu_si256(high_ptr.add(64) as *const __m256i);
            let vh3 = _mm256_loadu_si256(high_ptr.add(96) as *const __m256i);

            let h0 = _mm256_and_si256(vh0, mask_0f);
            let h1 = _mm256_and_si256(_mm256_srli_epi16(vh0, 4), mask_0f);
            let h2 = _mm256_and_si256(vh1, mask_0f);
            let h3 = _mm256_and_si256(_mm256_srli_epi16(vh1, 4), mask_0f);
            let h4 = _mm256_and_si256(vh2, mask_0f);
            let h5 = _mm256_and_si256(_mm256_srli_epi16(vh2, 4), mask_0f);
            let h6 = _mm256_and_si256(vh3, mask_0f);
            let h7 = _mm256_and_si256(_mm256_srli_epi16(vh3, 4), mask_0f);

            if t_l == 0 {
                let v_thm1 = _mm256_set1_epi8((t_h - 1) as i8);
                let mut acc = _mm256_sub_epi8(v_zero, _mm256_cmpgt_epi8(h0, v_thm1));
                acc = _mm256_sub_epi8(acc, _mm256_cmpgt_epi8(h1, v_thm1));
                acc = _mm256_sub_epi8(acc, _mm256_cmpgt_epi8(h2, v_thm1));
                acc = _mm256_sub_epi8(acc, _mm256_cmpgt_epi8(h3, v_thm1));
                acc = _mm256_sub_epi8(acc, _mm256_cmpgt_epi8(h4, v_thm1));
                acc = _mm256_sub_epi8(acc, _mm256_cmpgt_epi8(h5, v_thm1));
                acc = _mm256_sub_epi8(acc, _mm256_cmpgt_epi8(h6, v_thm1));
                acc = _mm256_sub_epi8(acc, _mm256_cmpgt_epi8(h7, v_thm1));
                stats.high_plane_decided_blocks += 1;
                return hsum_epi64_avx2(_mm256_sad_epu8(acc, v_zero)) as usize;
            }

            let v_th = _mm256_set1_epi8(t_h as i8);
            let gt0 = _mm256_cmpgt_epi8(h0, v_th);
            let gt1 = _mm256_cmpgt_epi8(h1, v_th);
            let gt2 = _mm256_cmpgt_epi8(h2, v_th);
            let gt3 = _mm256_cmpgt_epi8(h3, v_th);
            let gt4 = _mm256_cmpgt_epi8(h4, v_th);
            let gt5 = _mm256_cmpgt_epi8(h5, v_th);
            let gt6 = _mm256_cmpgt_epi8(h6, v_th);
            let gt7 = _mm256_cmpgt_epi8(h7, v_th);

            let eq0 = _mm256_cmpeq_epi8(h0, v_th);
            let eq1 = _mm256_cmpeq_epi8(h1, v_th);
            let eq2 = _mm256_cmpeq_epi8(h2, v_th);
            let eq3 = _mm256_cmpeq_epi8(h3, v_th);
            let eq4 = _mm256_cmpeq_epi8(h4, v_th);
            let eq5 = _mm256_cmpeq_epi8(h5, v_th);
            let eq6 = _mm256_cmpeq_epi8(h6, v_th);
            let eq7 = _mm256_cmpeq_epi8(h7, v_th);

            let eq0123 = _mm256_or_si256(_mm256_or_si256(eq0, eq1), _mm256_or_si256(eq2, eq3));
            let eq4567 = _mm256_or_si256(_mm256_or_si256(eq4, eq5), _mm256_or_si256(eq6, eq7));
            let eq_any = _mm256_or_si256(eq0123, eq4567);

            let mut acc = _mm256_sub_epi8(v_zero, gt0);
            acc = _mm256_sub_epi8(acc, gt1);
            acc = _mm256_sub_epi8(acc, gt2);
            acc = _mm256_sub_epi8(acc, gt3);
            acc = _mm256_sub_epi8(acc, gt4);
            acc = _mm256_sub_epi8(acc, gt5);
            acc = _mm256_sub_epi8(acc, gt6);
            acc = _mm256_sub_epi8(acc, gt7);

            if _mm256_testz_si256(eq_any, eq_any) == 1 {
                stats.high_plane_decided_blocks += 1;
                return hsum_epi64_avx2(_mm256_sad_epu8(acc, v_zero)) as usize;
            }

            stats.low_plane_touched_blocks += 1;
            let eqs = [eq0, eq1, eq2, eq3, eq4, eq5, eq6, eq7];
            for (sub, &eq_v) in eqs.iter().enumerate() {
                if _mm256_testz_si256(eq_v, eq_v) == 0 {
                    stats.physical_bytes_read += 32;
                    let vl = _mm256_loadu_si256(low_ptr.add(sub * 32) as *const __m256i);
                    let ge_l = _mm256_cmpeq_epi8(_mm256_max_epu8(vl, v_tl), vl);
                    acc = _mm256_sub_epi8(acc, _mm256_and_si256(eq_v, ge_l));
                }
            }
            return hsum_epi64_avx2(_mm256_sad_epu8(acc, v_zero)) as usize;
        }

        if t_l == 0 {
            // `256 * H_i + L_i >= 256 * T_H` <=> `H_i >= T_H` <=> `H_i > (T_H - 1)` (since T_H >= 1).
            // 100% decided by `high_nibbles` with ZERO low-plane touches!
            let v_th_minus1 = _mm256_set1_epi8((t_h - 1) as i8);
            let mut cnt = 0usize;
            for c in 0..4 {
                let sub0 = c * 64;
                if sub0 >= blen {
                    break;
                }
                let vh = _mm256_loadu_si256(high_ptr.add(c * 32) as *const __m256i);
                let h0 = _mm256_and_si256(vh, mask_0f);
                let ge0 = _mm256_cmpgt_epi8(h0, v_th_minus1);
                let m0 = (_mm256_movemask_epi8(ge0) as u32) & tail_lane_mask32(blen, sub0);
                cnt += m0.count_ones() as usize;

                let sub1 = sub0 + 32;
                if sub1 < blen {
                    let h1 = _mm256_and_si256(_mm256_srli_epi16(vh, 4), mask_0f);
                    let ge1 = _mm256_cmpgt_epi8(h1, v_th_minus1);
                    let m1 = (_mm256_movemask_epi8(ge1) as u32) & tail_lane_mask32(blen, sub1);
                    cnt += m1.count_ones() as usize;
                }
            }
            stats.high_plane_decided_blocks += 1;
            return cnt;
        }

        let v_th = _mm256_set1_epi8(t_h as i8);
        let mut touched_low = false;
        let mut cnt = 0usize;

        for c in 0..4 {
            let sub0 = c * 64;
            if sub0 >= blen {
                break;
            }
            let vh = _mm256_loadu_si256(high_ptr.add(c * 32) as *const __m256i);

            // First 32 elements of 64-tuple group `c`
            let valid0 = tail_lane_mask32(blen, sub0);
            let h0 = _mm256_and_si256(vh, mask_0f);
            let gt0 = (_mm256_movemask_epi8(_mm256_cmpgt_epi8(h0, v_th)) as u32) & valid0;
            let eq0 = (_mm256_movemask_epi8(_mm256_cmpeq_epi8(h0, v_th)) as u32) & valid0;
            let mut pass0 = gt0;
            if eq0 != 0 {
                touched_low = true;
                stats.physical_bytes_read += 32;
                let vl0 = _mm256_loadu_si256(low_ptr.add(sub0) as *const __m256i);
                let ge_l0 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(
                    _mm256_max_epu8(vl0, v_tl),
                    vl0,
                )) as u32;
                pass0 |= eq0 & ge_l0;
            }
            cnt += pass0.count_ones() as usize;

            // Second 32 elements of 64-tuple group `c`
            let sub1 = sub0 + 32;
            if sub1 < blen {
                let valid1 = tail_lane_mask32(blen, sub1);
                let h1 = _mm256_and_si256(_mm256_srli_epi16(vh, 4), mask_0f);
                let gt1 = (_mm256_movemask_epi8(_mm256_cmpgt_epi8(h1, v_th)) as u32) & valid1;
                let eq1 = (_mm256_movemask_epi8(_mm256_cmpeq_epi8(h1, v_th)) as u32) & valid1;
                let mut pass1 = gt1;
                if eq1 != 0 {
                    touched_low = true;
                    stats.physical_bytes_read += 32;
                    let vl1 = _mm256_loadu_si256(low_ptr.add(sub1) as *const __m256i);
                    let ge_l1 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(
                        _mm256_max_epu8(vl1, v_tl),
                        vl1,
                    )) as u32;
                    pass1 |= eq1 & ge_l1;
                }
                cnt += pass1.count_ones() as usize;
            }
        }

        if touched_low {
            stats.low_plane_touched_blocks += 1;
        } else {
            stats.high_plane_decided_blocks += 1;
        }
        cnt
    }

    /// High-Plane-Pruning `count_between(lo, hi)` (`lo <= x_i <= hi`).
    ///
    /// Uses single-pass fused dual-bound high-nibble pruning when both bounds fall inside a
    /// block's 12-bit plane, touching `low_bytes` strictly on boundary vectors (`H_i == T_H_lo`
    /// or `H_i == T_H_hi`).
    pub fn count_between(&self, lo: u32, hi: u32) -> (usize, PlanePruneStats) {
        if self.len == 0 {
            return (0, PlanePruneStats::default());
        }
        if lo > hi {
            return (
                0,
                PlanePruneStats {
                    total_blocks: self.metas.len(),
                    block_meta_pruned: self.metas.len(),
                    ..Default::default()
                },
            );
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 verified at runtime.
                return unsafe { self.count_between_avx2(lo, hi) };
            }
        }
        self.count_between_scalar(lo, hi)
    }

    pub fn count_between_scalar(&self, lo: u32, hi: u32) -> (usize, PlanePruneStats) {
        if lo > hi {
            return (
                0,
                PlanePruneStats {
                    total_blocks: self.metas.len(),
                    block_meta_pruned: self.metas.len(),
                    ..Default::default()
                },
            );
        }
        let mut stats = PlanePruneStats {
            total_blocks: self.metas.len(),
            ..Default::default()
        };
        let mut total_count = 0usize;

        for (b_idx, meta) in self.metas.iter().enumerate() {
            stats.physical_bytes_read += std::mem::size_of::<SplitBlockMeta>();
            let blen = self.block_len(b_idx);
            let block_min = meta.base;
            let block_max = meta.base + meta.max_delta;

            if block_max < lo || block_min > hi {
                stats.block_meta_pruned += 1;
                continue;
            }
            if block_min >= lo && block_max <= hi {
                stats.block_meta_pruned += 1;
                total_count += blen;
                continue;
            }

            // Fallback scalar exact evaluation for surviving block while recording exact plane touches.
            for i in 0..blen {
                let v = self.get(b_idx * 256 + i);
                if v >= lo && v <= hi {
                    total_count += 1;
                }
            }
            stats.low_plane_touched_blocks += 1;
            stats.physical_bytes_read += if meta.all_high_zero { 256 } else { 384 };
        }
        (total_count, stats)
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn count_between_avx2(&self, lo: u32, hi: u32) -> (usize, PlanePruneStats) {
        let mut stats = PlanePruneStats {
            total_blocks: self.metas.len(),
            ..Default::default()
        };
        let mut total_count = 0usize;

        for (b_idx, meta) in self.metas.iter().enumerate() {
            stats.physical_bytes_read += std::mem::size_of::<SplitBlockMeta>();
            let blen = self.block_len(b_idx);
            let block_min = meta.base;
            let block_max = meta.base + meta.max_delta;

            if block_max < lo || block_min > hi {
                stats.block_meta_pruned += 1;
                continue;
            }
            if block_min >= lo && block_max <= hi {
                stats.block_meta_pruned += 1;
                total_count += blen;
                continue;
            }

            let has_lo = lo > block_min;
            let has_hi = hi < block_max;

            if has_lo && !has_hi {
                total_count +=
                    self.eval_ge_block_avx2(b_idx, meta, blen, lo - block_min, &mut stats);
                continue;
            }
            if !has_lo && has_hi {
                let d_hi_excl = (hi - block_min) + 1;
                let ge_hi = self.eval_ge_block_avx2(b_idx, meta, blen, d_hi_excl, &mut stats);
                total_count += blen - ge_hi;
                continue;
            }

            // Both `has_lo` and `has_hi`: `1 <= d_lo < d_hi_excl <= max_delta`.
            let d_lo = lo - block_min;
            let d_hi_excl = (hi - block_min) + 1;

            if d_lo > MAX_12BIT {
                let start = meta.patch_start as usize;
                let end = start + meta.patch_len as usize;
                stats.physical_bytes_read += (meta.patch_len as usize) * 5;
                stats.high_plane_decided_blocks += 1;
                for &ed in &self.patch_extra_deltas[start..end] {
                    let d = MAX_12BIT + ed;
                    if d >= d_lo && d < d_hi_excl {
                        total_count += 1;
                    }
                }
                continue;
            }

            if d_hi_excl > MAX_12BIT {
                // `d_lo <= 4095 < d_hi_excl`: evaluate `delta >= d_lo` on planes, then subtract
                // patches with `delta >= d_hi_excl` (all of which also passed `delta >= d_lo`).
                let ge_lo = self.eval_ge_block_avx2(b_idx, meta, blen, d_lo, &mut stats);
                let start = meta.patch_start as usize;
                let end = start + meta.patch_len as usize;
                stats.physical_bytes_read += (meta.patch_len as usize) * 5;
                let mut ge_hi = 0usize;
                for &ed in &self.patch_extra_deltas[start..end] {
                    if MAX_12BIT + ed >= d_hi_excl {
                        ge_hi += 1;
                    }
                }
                total_count += ge_lo - ge_hi;
                continue;
            }

            // Fused single-pass dual-bound range kernel for `1 <= d_lo < d_hi_excl <= 4095`.
            let low_ptr = self.low_bytes.as_ptr().add(b_idx * 256);
            let th_lo = (d_lo >> 8) as u8;
            let tl_lo = (d_lo & 0xFF) as u8;
            let th_hi = (d_hi_excl >> 8) as u8;
            let tl_hi = (d_hi_excl & 0xFF) as u8;

            let v_tl_lo = _mm256_set1_epi8(tl_lo as i8);
            let v_tl_hi = _mm256_set1_epi8(tl_hi as i8);

            if meta.all_high_zero {
                // Both `d_lo` and `d_hi_excl` are in `1..=255` (`th_lo == th_hi == 0`).
                stats.low_plane_touched_blocks += 1;
                stats.physical_bytes_read += 256;
                for sub in 0..8 {
                    let sub_start = sub * 32;
                    if sub_start >= blen {
                        break;
                    }
                    let valid = tail_lane_mask32(blen, sub_start);
                    let vl = _mm256_loadu_si256(low_ptr.add(sub_start) as *const __m256i);
                    let ge_lo_v = _mm256_cmpeq_epi8(_mm256_max_epu8(vl, v_tl_lo), vl);
                    let ge_hi_v = _mm256_cmpeq_epi8(_mm256_max_epu8(vl, v_tl_hi), vl);
                    let in_range = _mm256_andnot_si256(ge_hi_v, ge_lo_v);
                    let m = (_mm256_movemask_epi8(in_range) as u32) & valid;
                    total_count += m.count_ones() as usize;
                }
                continue;
            }

            stats.physical_bytes_read += 128;
            let high_ptr = self.high_nibbles.as_ptr().add(b_idx * 128);
            let mask_0f = _mm256_set1_epi8(0x0F);
            let v_th_lo = _mm256_set1_epi8(th_lo as i8);
            let v_th_hi = _mm256_set1_epi8(th_hi as i8);
            let mut touched_low = false;

            if blen == SPLIT_BLOCK_LEN {
                let v_zero = _mm256_setzero_si256();
                let mut acc = v_zero;
                for c in 0..4 {
                    let vh = _mm256_loadu_si256(high_ptr.add(c * 32) as *const __m256i);
                    for half in 0..2 {
                        let sub_start = c * 64 + half * 32;
                        let h = if half == 0 {
                            _mm256_and_si256(vh, mask_0f)
                        } else {
                            _mm256_and_si256(_mm256_srli_epi16(vh, 4), mask_0f)
                        };
                        let gt_lo_v = _mm256_cmpgt_epi8(h, v_th_lo);
                        let eq_lo_v = _mm256_cmpeq_epi8(h, v_th_lo);
                        let lt_hi_v = _mm256_cmpgt_epi8(v_th_hi, h);
                        let eq_hi_v = _mm256_cmpeq_epi8(h, v_th_hi);

                        let need_lo = tl_lo != 0 && _mm256_testz_si256(eq_lo_v, eq_lo_v) == 0;
                        let need_hi = tl_hi != 0 && _mm256_testz_si256(eq_hi_v, eq_hi_v) == 0;

                        let mut pass_lo_v = if tl_lo == 0 {
                            _mm256_or_si256(gt_lo_v, eq_lo_v)
                        } else {
                            gt_lo_v
                        };
                        let mut pass_hi_v = lt_hi_v;

                        if need_lo || need_hi {
                            touched_low = true;
                            stats.physical_bytes_read += 32;
                            let vl = _mm256_loadu_si256(low_ptr.add(sub_start) as *const __m256i);
                            if need_lo {
                                let ge_l = _mm256_cmpeq_epi8(_mm256_max_epu8(vl, v_tl_lo), vl);
                                pass_lo_v = _mm256_or_si256(pass_lo_v, _mm256_and_si256(eq_lo_v, ge_l));
                            }
                            if need_hi {
                                let ge_l_hi = _mm256_cmpeq_epi8(_mm256_max_epu8(vl, v_tl_hi), vl);
                                pass_hi_v = _mm256_or_si256(pass_hi_v, _mm256_andnot_si256(ge_l_hi, eq_hi_v));
                            }
                        }
                        acc = _mm256_sub_epi8(acc, _mm256_and_si256(pass_lo_v, pass_hi_v));
                    }
                }
                total_count += hsum_epi64_avx2(_mm256_sad_epu8(acc, v_zero)) as usize;
                if touched_low {
                    stats.low_plane_touched_blocks += 1;
                } else {
                    stats.high_plane_decided_blocks += 1;
                }
                continue;
            }

            for c in 0..4 {
                let sub0 = c * 64;
                if sub0 >= blen {
                    break;
                }
                let vh = _mm256_loadu_si256(high_ptr.add(c * 32) as *const __m256i);

                for half in 0..2 {
                    let sub_start = sub0 + half * 32;
                    if sub_start >= blen {
                        break;
                    }
                    let valid = tail_lane_mask32(blen, sub_start);
                    let h = if half == 0 {
                        _mm256_and_si256(vh, mask_0f)
                    } else {
                        _mm256_and_si256(_mm256_srli_epi16(vh, 4), mask_0f)
                    };

                    // Lower bound `256*H + L >= d_lo`
                    let gt_lo = (_mm256_movemask_epi8(_mm256_cmpgt_epi8(h, v_th_lo)) as u32) & valid;
                    let eq_lo = (_mm256_movemask_epi8(_mm256_cmpeq_epi8(h, v_th_lo)) as u32) & valid;

                    // Upper bound `256*H + L < d_hi_excl`
                    let lt_hi = (_mm256_movemask_epi8(_mm256_cmpgt_epi8(v_th_hi, h)) as u32) & valid;
                    let eq_hi = (_mm256_movemask_epi8(_mm256_cmpeq_epi8(h, v_th_hi)) as u32) & valid;

                    let need_low_lo = tl_lo != 0 && eq_lo != 0;
                    let need_low_hi = tl_hi != 0 && eq_hi != 0;

                    let mut pass_lo = if tl_lo == 0 { gt_lo | eq_lo } else { gt_lo };
                    let mut pass_hi = lt_hi;

                    if need_low_lo || need_low_hi {
                        touched_low = true;
                        stats.physical_bytes_read += 32;
                        let vl = _mm256_loadu_si256(low_ptr.add(sub_start) as *const __m256i);
                        if need_low_lo {
                            let ge_l = _mm256_movemask_epi8(_mm256_cmpeq_epi8(
                                _mm256_max_epu8(vl, v_tl_lo),
                                vl,
                            )) as u32;
                            pass_lo |= eq_lo & ge_l;
                        }
                        if need_low_hi {
                            let ge_l_hi = _mm256_movemask_epi8(_mm256_cmpeq_epi8(
                                _mm256_max_epu8(vl, v_tl_hi),
                                vl,
                            )) as u32;
                            pass_hi |= eq_hi & (!ge_l_hi);
                        }
                    }

                    total_count += (pass_lo & pass_hi).count_ones() as usize;
                }
            }

            if touched_low {
                stats.low_plane_touched_blocks += 1;
            } else {
                stats.high_plane_decided_blocks += 1;
            }
        }

        (total_count, stats)
    }

    /// Homomorphic compressed-domain dot product $\sum_{i=0}^{N-1} x_i w_i$ (`weights: &[i8]`)
    /// using saturation-free AVX2 `vpmaddubsw` (`_mm256_maddubs_epi16`) without expanding `x_i` to `i32`!
    pub fn dot_i8(&self, weights: &[i8]) -> i64 {
        assert_eq!(
            weights.len(),
            self.len,
            "SplitPlanePfor::dot_i8 weights len {} != column len {}",
            weights.len(),
            self.len
        );
        if self.len == 0 {
            return 0;
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 verified at runtime.
                return unsafe { self.dot_i8_avx2(weights) };
            }
        }
        self.dot_i8_scalar(weights)
    }

    pub fn dot_i8_scalar(&self, weights: &[i8]) -> i64 {
        assert_eq!(weights.len(), self.len);
        let mut acc = 0i64;
        for (i, &w) in weights.iter().enumerate() {
            acc += (self.get(i) as i64) * (w as i64);
        }
        acc
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn dot_i8_avx2(&self, weights: &[i8]) -> i64 {
        let ones_u8 = _mm256_set1_epi8(1);
        let ones_i16 = _mm256_set1_epi16(1);
        let mask_0f = _mm256_set1_epi8(0x0F);
        let mask_7f = _mm256_set1_epi8(0x7F);
        let mask_01 = _mm256_set1_epi8(0x01);

        let mut total_base_term = 0i64;
        let mut total_high_dot = 0i64;
        let mut total_low7_dot = 0i64;
        let mut total_low_msb_dot = 0i64;
        let mut total_patch_dot = 0i64;

        let mut tail_w = [0i8; SPLIT_BLOCK_LEN];

        for (b_idx, meta) in self.metas.iter().enumerate() {
            let blen = self.block_len(b_idx);
            let w_base_idx = b_idx * 256;
            let w_ptr: *const i8 = if blen == SPLIT_BLOCK_LEN {
                weights.as_ptr().add(w_base_idx)
            } else {
                tail_w.fill(0);
                tail_w[..blen].copy_from_slice(&weights[w_base_idx..w_base_idx + blen]);
                tail_w.as_ptr()
            };

            let low_ptr = self.low_bytes.as_ptr().add(b_idx * 256);

            // Within one 256-tuple block:
            // - `w_sum_i16` accumulates 8 vectors of `1 * w_i` (max abs = 8 * 256 = 2048 <= 32767)
            // - `low_msb_i16` accumulates 8 vectors of `bit7(L_i) * w_i` (max abs = 2048 <= 32767)
            // - `high_i16` accumulates 8 vectors of `H_i * w_i` (max abs = 8 * 3840 = 30720 <= 32767!)
            // - `low7_i32` widens each `(L_i & 0x7F) * w_i` (pair max abs = 32512 <= 32767, ZERO saturation!)
            let mut w_sum_i16 = _mm256_setzero_si256();
            let mut low_msb_i16 = _mm256_setzero_si256();
            let mut low7_i32 = _mm256_setzero_si256();

            if meta.all_high_zero {
                for sub in 0..8 {
                    let off = sub * 32;
                    let vw = _mm256_loadu_si256(w_ptr.add(off) as *const __m256i);
                    let vl = _mm256_loadu_si256(low_ptr.add(off) as *const __m256i);

                    w_sum_i16 = _mm256_add_epi16(w_sum_i16, _mm256_maddubs_epi16(ones_u8, vw));

                    let l_lo7 = _mm256_and_si256(vl, mask_7f);
                    let l_msb = _mm256_and_si256(_mm256_srli_epi16(vl, 7), mask_01);

                    let p_lo7 = _mm256_maddubs_epi16(l_lo7, vw);
                    low7_i32 = _mm256_add_epi32(low7_i32, _mm256_madd_epi16(p_lo7, ones_i16));
                    low_msb_i16 = _mm256_add_epi16(low_msb_i16, _mm256_maddubs_epi16(l_msb, vw));
                }
            } else {
                let high_ptr = self.high_nibbles.as_ptr().add(b_idx * 128);
                let mut high_i16 = _mm256_setzero_si256();

                for c in 0..4 {
                    let off0 = c * 64;
                    let off1 = off0 + 32;
                    let vh = _mm256_loadu_si256(high_ptr.add(c * 32) as *const __m256i);
                    let h0 = _mm256_and_si256(vh, mask_0f);
                    let h1 = _mm256_and_si256(_mm256_srli_epi16(vh, 4), mask_0f);

                    let vw0 = _mm256_loadu_si256(w_ptr.add(off0) as *const __m256i);
                    let vl0 = _mm256_loadu_si256(low_ptr.add(off0) as *const __m256i);
                    w_sum_i16 = _mm256_add_epi16(w_sum_i16, _mm256_maddubs_epi16(ones_u8, vw0));
                    high_i16 = _mm256_add_epi16(high_i16, _mm256_maddubs_epi16(h0, vw0));
                    let l0_lo7 = _mm256_and_si256(vl0, mask_7f);
                    let l0_msb = _mm256_and_si256(_mm256_srli_epi16(vl0, 7), mask_01);
                    low7_i32 = _mm256_add_epi32(
                        low7_i32,
                        _mm256_madd_epi16(_mm256_maddubs_epi16(l0_lo7, vw0), ones_i16),
                    );
                    low_msb_i16 = _mm256_add_epi16(low_msb_i16, _mm256_maddubs_epi16(l0_msb, vw0));

                    let vw1 = _mm256_loadu_si256(w_ptr.add(off1) as *const __m256i);
                    let vl1 = _mm256_loadu_si256(low_ptr.add(off1) as *const __m256i);
                    w_sum_i16 = _mm256_add_epi16(w_sum_i16, _mm256_maddubs_epi16(ones_u8, vw1));
                    high_i16 = _mm256_add_epi16(high_i16, _mm256_maddubs_epi16(h1, vw1));
                    let l1_lo7 = _mm256_and_si256(vl1, mask_7f);
                    let l1_msb = _mm256_and_si256(_mm256_srli_epi16(vl1, 7), mask_01);
                    low7_i32 = _mm256_add_epi32(
                        low7_i32,
                        _mm256_madd_epi16(_mm256_maddubs_epi16(l1_lo7, vw1), ones_i16),
                    );
                    low_msb_i16 = _mm256_add_epi16(low_msb_i16, _mm256_maddubs_epi16(l1_msb, vw1));
                }

                let high_i32 = _mm256_madd_epi16(high_i16, ones_i16);
                total_high_dot += hsum_epi32_avx2(high_i32) as i64;
            }

            let block_w_sum = hsum_epi32_avx2(_mm256_madd_epi16(w_sum_i16, ones_i16)) as i64;
            total_base_term += (meta.base as i64) * block_w_sum;
            total_low7_dot += hsum_epi32_avx2(low7_i32) as i64;
            total_low_msb_dot += hsum_epi32_avx2(_mm256_madd_epi16(low_msb_i16, ones_i16)) as i64;

            if meta.patch_len > 0 {
                let start = meta.patch_start as usize;
                let end = start + meta.patch_len as usize;
                for p in start..end {
                    let in_blk = self.patch_indices[p] as usize;
                    let ed = self.patch_extra_deltas[p] as i64;
                    let w = weights[w_base_idx + in_blk] as i64;
                    total_patch_dot += ed * w;
                }
            }
        }

        total_base_term
            + (total_high_dot << 8)
            + total_low7_dot
            + (total_low_msb_dot << 7)
            + total_patch_dot
    }
}

#[inline]
fn tail_lane_mask32(blen: usize, sub_start: usize) -> u32 {
    if blen >= sub_start + 32 {
        u32::MAX
    } else if blen <= sub_start {
        0
    } else {
        (1u32 << (blen - sub_start)) - 1
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_epi64_avx2(v: __m256i) -> u64 {
    let hi = _mm256_extracti128_si256(v, 1);
    let lo = _mm256_castsi256_si128(v);
    let sum128 = _mm_add_epi64(lo, hi);
    let hi64 = _mm_unpackhi_epi64(sum128, sum128);
    let sum64 = _mm_add_epi64(sum128, hi64);
    _mm_cvtsi128_si64(sum64) as u64
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_epi32_avx2(v: __m256i) -> i32 {
    let hi = _mm256_extracti128_si256(v, 1);
    let lo = _mm256_castsi256_si128(v);
    let sum128 = _mm_add_epi32(lo, hi);
    let shuf1 = _mm_shuffle_epi32(sum128, 0b01_00_11_10);
    let sum2 = _mm_add_epi32(sum128, shuf1);
    let shuf2 = _mm_shuffle_epi32(sum2, 0b10_11_00_01);
    let sum3 = _mm_add_epi32(sum2, shuf2);
    _mm_cvtsi128_si32(sum3)
}
