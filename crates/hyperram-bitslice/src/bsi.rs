// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! BitWeaving-V / Bit-Sliced Index (`BsiColumn`) implementation.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
use core::mem::size_of;

/// Number of tuples per BitWeaving-V / BSI block (`256 bits = 32 bytes = 1 AVX2 __m256i`).
pub const BSI_BLOCK_LEN: usize = 256;

/// One 256-tuple bit-plane (`32 bytes = 256 bits`), 32-byte aligned for single-instruction
/// aligned AVX2 loads (`vmovdqa`).
#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BitPlane256(pub [u64; 4]);

impl Default for BitPlane256 {
    #[inline]
    fn default() -> Self {
        Self([0u64; 4])
    }
}

/// Compact per-256-tuple block metadata (`16 bytes` per 256 elements = `0.0625 B/elem`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BsiBlockMeta {
    /// Block minimum value (`Frame-of-Reference` base `B`).
    pub base: u32,
    /// Maximum delta within this block (`max_val - base`), used for O(1) zone-map pruning.
    pub max_delta: u32,
    /// Starting index in `BsiColumn::planes` for this block's MSB-first bit-planes.
    pub plane_offset: u32,
    /// Number of valid elements in this block (`1..=256`; `256` for all non-tail blocks).
    pub valid_len: u16,
    /// Number of stored bit-planes `k` (`0` for constant blocks, `1..=24` typical, up to `32`).
    pub bit_width: u8,
    pub _pad: u8,
}

/// Bit-plane DRAM touch statistics returned by `BsiColumn` predicate scans.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BsiScanStats {
    /// Total 32-byte bit-planes stored across all blocks in the column.
    pub total_bitplanes: usize,
    /// Actual 32-byte bit-planes loaded during the query (after block pruning + MSB early exit).
    pub bitplanes_read: usize,
}

impl BsiScanStats {
    /// Fraction of stored bit-planes skipped without touching DRAM (`0.0..=1.0`).
    #[inline]
    pub fn skipped_ratio(&self) -> f64 {
        if self.total_bitplanes == 0 {
            1.0
        } else {
            1.0 - (self.bitplanes_read as f64 / self.total_bitplanes as f64)
        }
    }
}

/// BitWeaving-V / Bit-Sliced Index (`BsiColumn`) storing 256-tuple blocks as MSB-first 32-byte bit-planes.
#[derive(Clone, Debug)]
pub struct BsiColumn {
    len: usize,
    blocks: Vec<BsiBlockMeta>,
    planes: Vec<BitPlane256>,
}

#[inline]
fn valid_mask_256(valid_len: u16) -> [u64; 4] {
    let n = valid_len as usize;
    if n >= BSI_BLOCK_LEN {
        return [u64::MAX; 4];
    }
    let mut mask = [0u64; 4];
    let full_words = n >> 6;
    for item in mask.iter_mut().take(full_words) {
        *item = u64::MAX;
    }
    let rem_bits = n & 63;
    if rem_bits > 0 {
        mask[full_words] = (1u64 << rem_bits) - 1;
    }
    mask
}

impl BsiColumn {
    /// Encodes a slice of `u32` values into 256-tuple Frame-of-Reference MSB-first bit-planes.
    pub fn from_slice(data: &[u32]) -> Self {
        if data.is_empty() {
            return Self {
                len: 0,
                blocks: Vec::new(),
                planes: Vec::new(),
            };
        }

        let num_blocks = data.len().div_ceil(BSI_BLOCK_LEN);
        let mut blocks = Vec::with_capacity(num_blocks);
        // Pre-estimate ~12 bit-planes per block to minimize reallocations.
        let mut planes = Vec::with_capacity(num_blocks * 12);

        #[cfg(target_arch = "x86_64")]
        let has_avx2 = std::is_x86_feature_detected!("avx2");

        for chunk in data.chunks(BSI_BLOCK_LEN) {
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
            let bit_width = if max_delta == 0 {
                0u8
            } else {
                (32 - max_delta.leading_zeros()) as u8
            };

            let plane_offset = planes.len() as u32;
            blocks.push(BsiBlockMeta {
                base: min_v,
                max_delta,
                plane_offset,
                valid_len: chunk.len() as u16,
                bit_width,
                _pad: 0,
            });

            if bit_width > 0 {
                let mut padded_deltas = [0u32; BSI_BLOCK_LEN];
                for (dst, &src) in padded_deltas.iter_mut().zip(chunk.iter()) {
                    *dst = src - min_v;
                }

                #[cfg(target_arch = "x86_64")]
                if has_avx2 {
                    // SAFETY: AVX2 support verified via runtime detection.
                    unsafe {
                        encode_block_planes_avx2(&padded_deltas, bit_width, &mut planes);
                    }
                    continue;
                }

                encode_block_planes_scalar(&padded_deltas, bit_width, &mut planes);
            }
        }

        planes.shrink_to_fit();
        Self {
            len: data.len(),
            blocks,
            planes,
        }
    }

    /// Number of `u32` elements stored in the column.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the column contains zero elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Number of 256-tuple blocks in the column.
    #[inline]
    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Total number of 32-byte bit-planes stored across all blocks.
    #[inline]
    pub fn total_bitplanes(&self) -> usize {
        self.planes.len()
    }

    /// Raw read-only access to block metadata slice.
    #[inline]
    pub fn blocks_meta(&self) -> &[BsiBlockMeta] {
        &self.blocks
    }

    /// Raw read-only access to the 32-byte aligned bit-planes slice.
    #[inline]
    pub fn bitplanes(&self) -> &[BitPlane256] {
        &self.planes
    }

    /// Total physical memory footprint in bytes (metadata + 32-byte bit-planes).
    #[inline]
    pub fn compressed_bytes(&self) -> usize {
        self.blocks.len() * size_of::<BsiBlockMeta>() + self.planes.len() * size_of::<BitPlane256>()
    }

    /// Random-access point lookup of element `idx` (`O(k)` bit-plane bit extractions).
    #[inline]
    pub fn get(&self, idx: usize) -> u32 {
        assert!(
            idx < self.len,
            "BsiColumn::get index {idx} out of bounds for len {}",
            self.len
        );
        let blk = &self.blocks[idx >> 8];
        let k = blk.bit_width as usize;
        if k == 0 {
            return blk.base;
        }
        let lane = idx & 255;
        let word_idx = lane >> 6;
        let bit_idx = lane & 63;
        let off = blk.plane_offset as usize;
        let mut delta = 0u32;
        for s in 0..k {
            let bit = ((self.planes[off + s].0[word_idx] >> bit_idx) & 1) as u32;
            delta = (delta << 1) | bit;
        }
        blk.base.wrapping_add(delta)
    }

    /// Materializes the entire column back into a `Vec<u32>` (primarily for validation).
    pub fn to_vec(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.len);
        for idx in 0..self.len {
            out.push(self.get(idx));
        }
        out
    }

    /// Decompression-free exact column sum:
    /// $$\sum_{i=0}^{n-1} (B + \delta_i) = n B + \sum_{b=0}^{k-1} 2^b \cdot \text{popcnt}(\text{plane}_b)$$
    /// Uses hardware `POPCNT` directly on the 4x `u64` words of each bit-plane with zero unpacking.
    pub fn sum_u64(&self) -> u64 {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("popcnt") {
                // SAFETY: AVX2 and POPCNT verified via runtime CPUID check.
                return unsafe { self.sum_u64_popcnt_hw() };
            }
        }
        self.sum_u64_scalar()
    }

    /// Scalar fallback for `sum_u64` (bit-exact across all architectures).
    pub fn sum_u64_scalar(&self) -> u64 {
        let mut total = 0u64;
        for blk in &self.blocks {
            let base_sum = (blk.valid_len as u64) * (blk.base as u64);
            let k = blk.bit_width as usize;
            let off = blk.plane_offset as usize;
            let mut delta_sum = 0u64;
            for s in 0..k {
                let p = &self.planes[off + s].0;
                let c = (p[0].count_ones()
                    + p[1].count_ones()
                    + p[2].count_ones()
                    + p[3].count_ones()) as u64;
                delta_sum = (delta_sum << 1) + c;
            }
            total = total.wrapping_add(base_sum + delta_sum);
        }
        total
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,popcnt")]
    unsafe fn sum_u64_popcnt_hw(&self) -> u64 {
        let mut total = 0u64;
        let planes_ptr = self.planes.as_ptr();

        for blk in &self.blocks {
            let base_sum = (blk.valid_len as u64) * (blk.base as u64);
            let k = blk.bit_width as usize;
            let mut p_ptr = planes_ptr.add(blk.plane_offset as usize);
            let mut delta_sum = 0u64;
            let mut s = 0usize;

            // Unroll 2 MSB-first planes per iteration to overlap POPCNT 3-cycle latency on Port 1.
            while s + 2 <= k {
                let p0 = &(*p_ptr).0;
                let p1 = &(*p_ptr.add(1)).0;
                let c0 = (p0[0].count_ones()
                    + p0[1].count_ones()
                    + p0[2].count_ones()
                    + p0[3].count_ones()) as u64;
                let c1 = (p1[0].count_ones()
                    + p1[1].count_ones()
                    + p1[2].count_ones()
                    + p1[3].count_ones()) as u64;
                delta_sum = (delta_sum << 2) + (c0 << 1) + c1;
                p_ptr = p_ptr.add(2);
                s += 2;
            }
            if s < k {
                let p0 = &(*p_ptr).0;
                let c0 = (p0[0].count_ones()
                    + p0[1].count_ones()
                    + p0[2].count_ones()
                    + p0[3].count_ones()) as u64;
                delta_sum = (delta_sum << 1) + c0;
            }
            total = total.wrapping_add(base_sum + delta_sum);
        }
        total
    }

    /// Decompression-free range count `WHERE x >= threshold`, returning `(match_count, scan_stats)`.
    ///
    /// Evaluates 256 tuples in parallel per AVX2 instruction from MSB `b = k - 1` down to `0`
    /// with per-block min/max pruning AND early exit as soon as `undecided == 0`
    /// (`_mm256_testz_si256`) or remaining lower threshold bits are all zeros.
    pub fn count_ge(&self, threshold: u32) -> (usize, BsiScanStats) {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("popcnt") {
                // SAFETY: AVX2 and POPCNT verified via runtime CPUID check.
                return unsafe { self.count_ge_avx2(threshold) };
            }
        }
        self.count_ge_scalar(threshold)
    }

    /// Scalar fallback for `count_ge` (produces bit-identical counts and `BsiScanStats` as AVX2).
    pub fn count_ge_scalar(&self, threshold: u32) -> (usize, BsiScanStats) {
        let mut count = 0usize;
        let mut bitplanes_read = 0usize;

        for blk in &self.blocks {
            if threshold <= blk.base {
                count += blk.valid_len as usize;
                continue;
            }
            let max_val = blk.base + blk.max_delta;
            if threshold > max_val {
                continue;
            }

            let target = threshold - blk.base;
            let mask = eval_block_ge_scalar(
                &self.planes,
                blk.plane_offset as usize,
                blk.bit_width,
                blk.valid_len,
                target,
                &mut bitplanes_read,
            );
            count += (mask[0].count_ones()
                + mask[1].count_ones()
                + mask[2].count_ones()
                + mask[3].count_ones()) as usize;
        }

        (
            count,
            BsiScanStats {
                total_bitplanes: self.planes.len(),
                bitplanes_read,
            },
        )
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,popcnt")]
    unsafe fn count_ge_avx2(&self, threshold: u32) -> (usize, BsiScanStats) {
        let mut scalar_count = 0usize;
        let mut vec_counts = _mm256_setzero_si256();
        let mut bitplanes_read = 0usize;
        let planes_ptr = self.planes.as_ptr();

        for blk in &self.blocks {
            if threshold <= blk.base {
                scalar_count += blk.valid_len as usize;
                continue;
            }
            let max_val = blk.base + blk.max_delta;
            if threshold > max_val {
                continue;
            }

            let target = threshold - blk.base;
            let ge_vec = eval_block_ge_avx2(
                planes_ptr.add(blk.plane_offset as usize),
                blk.bit_width,
                blk.valid_len,
                target,
                &mut bitplanes_read,
            );
            vec_counts = _mm256_add_epi64(vec_counts, popcnt256_lut_avx2(ge_vec));
        }

        let mut words = BitPlane256([0u64; 4]);
        _mm256_store_si256(words.0.as_mut_ptr() as *mut __m256i, vec_counts);
        let total_count =
            scalar_count + (words.0[0] + words.0[1] + words.0[2] + words.0[3]) as usize;

        (
            total_count,
            BsiScanStats {
                total_bitplanes: self.planes.len(),
                bitplanes_read,
            },
        )
    }

    /// Decompression-free double-bounded range count `WHERE lo <= x && x <= hi`,
    /// returning `(match_count, scan_stats)`.
    ///
    /// Scans surviving blocks in a single MSB-to-LSB pass, loading each bit-plane at most once
    /// and exiting early as soon as both `lo` and `hi` undecided masks settle.
    pub fn count_between(&self, lo: u32, hi: u32) -> (usize, BsiScanStats) {
        if lo > hi {
            return (
                0,
                BsiScanStats {
                    total_bitplanes: self.planes.len(),
                    bitplanes_read: 0,
                },
            );
        }
        if hi == u32::MAX {
            return self.count_ge(lo);
        }

        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("popcnt") {
                // SAFETY: AVX2 and POPCNT verified via runtime CPUID check.
                return unsafe { self.count_between_avx2(lo, hi) };
            }
        }
        self.count_between_scalar(lo, hi)
    }

    /// Scalar fallback for `count_between` (produces bit-identical counts and `BsiScanStats`).
    pub fn count_between_scalar(&self, lo: u32, hi: u32) -> (usize, BsiScanStats) {
        if lo > hi {
            return (
                0,
                BsiScanStats {
                    total_bitplanes: self.planes.len(),
                    bitplanes_read: 0,
                },
            );
        }
        if hi == u32::MAX {
            return self.count_ge_scalar(lo);
        }

        let mut count = 0usize;
        let mut bitplanes_read = 0usize;

        for blk in &self.blocks {
            let b_min = blk.base;
            let b_max = blk.base + blk.max_delta;

            if hi < b_min || lo > b_max {
                continue;
            }
            if lo <= b_min && hi >= b_max {
                count += blk.valid_len as usize;
                continue;
            }

            if lo <= b_min {
                // Only upper bound x <= hi (i.e. !(x >= hi + 1)) is active.
                let t_hi = (hi + 1) - b_min;
                let ge_hi = eval_block_ge_scalar(
                    &self.planes,
                    blk.plane_offset as usize,
                    blk.bit_width,
                    blk.valid_len,
                    t_hi,
                    &mut bitplanes_read,
                );
                let vmask = valid_mask_256(blk.valid_len);
                for w in 0..4 {
                    count += (vmask[w] & !ge_hi[w]).count_ones() as usize;
                }
            } else if hi >= b_max {
                // Only lower bound x >= lo is active.
                let t_lo = lo - b_min;
                let ge_lo = eval_block_ge_scalar(
                    &self.planes,
                    blk.plane_offset as usize,
                    blk.bit_width,
                    blk.valid_len,
                    t_lo,
                    &mut bitplanes_read,
                );
                count += (ge_lo[0].count_ones()
                    + ge_lo[1].count_ones()
                    + ge_lo[2].count_ones()
                    + ge_lo[3].count_ones()) as usize;
            } else {
                // Both bounds active inside this block: single MSB-to-LSB pass!
                let t_lo = lo - b_min;
                let t_hi = (hi + 1) - b_min;
                let mask = eval_block_between_scalar(
                    &self.planes,
                    blk.plane_offset as usize,
                    blk.bit_width,
                    blk.valid_len,
                    t_lo,
                    t_hi,
                    &mut bitplanes_read,
                );
                count += (mask[0].count_ones()
                    + mask[1].count_ones()
                    + mask[2].count_ones()
                    + mask[3].count_ones()) as usize;
            }
        }

        (
            count,
            BsiScanStats {
                total_bitplanes: self.planes.len(),
                bitplanes_read,
            },
        )
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,popcnt")]
    unsafe fn count_between_avx2(&self, lo: u32, hi: u32) -> (usize, BsiScanStats) {
        let mut scalar_count = 0usize;
        let mut vec_counts = _mm256_setzero_si256();
        let mut bitplanes_read = 0usize;
        let planes_ptr = self.planes.as_ptr();

        for blk in &self.blocks {
            let b_min = blk.base;
            let b_max = blk.base + blk.max_delta;

            if hi < b_min || lo > b_max {
                continue;
            }
            if lo <= b_min && hi >= b_max {
                scalar_count += blk.valid_len as usize;
                continue;
            }

            let match_vec = if lo <= b_min {
                let t_hi = (hi + 1) - b_min;
                let ge_hi = eval_block_ge_avx2(
                    planes_ptr.add(blk.plane_offset as usize),
                    blk.bit_width,
                    blk.valid_len,
                    t_hi,
                    &mut bitplanes_read,
                );
                let vmask = load_valid_mask_avx2(blk.valid_len);
                _mm256_andnot_si256(ge_hi, vmask)
            } else if hi >= b_max {
                let t_lo = lo - b_min;
                eval_block_ge_avx2(
                    planes_ptr.add(blk.plane_offset as usize),
                    blk.bit_width,
                    blk.valid_len,
                    t_lo,
                    &mut bitplanes_read,
                )
            } else {
                let t_lo = lo - b_min;
                let t_hi = (hi + 1) - b_min;
                eval_block_between_avx2(
                    planes_ptr.add(blk.plane_offset as usize),
                    blk.bit_width,
                    blk.valid_len,
                    t_lo,
                    t_hi,
                    &mut bitplanes_read,
                )
            };

            vec_counts = _mm256_add_epi64(vec_counts, popcnt256_lut_avx2(match_vec));
        }

        let mut words = BitPlane256([0u64; 4]);
        _mm256_store_si256(words.0.as_mut_ptr() as *mut __m256i, vec_counts);
        let total_count =
            scalar_count + (words.0[0] + words.0[1] + words.0[2] + words.0[3]) as usize;

        (
            total_count,
            BsiScanStats {
                total_bitplanes: self.planes.len(),
                bitplanes_read,
            },
        )
    }

    /// Evaluates `WHERE x >= threshold` without decompression, returning a packed `Vec<u64>`
    /// selection bitmap of length `self.len().div_ceil(64)` where bit `(idx & 63)` of
    /// `bitmap[idx >> 6]` is `1` iff `self.get(idx) >= threshold` (trailing bits zeroed).
    pub fn filter_ge_bitmap(&self, threshold: u32) -> Vec<u64> {
        self.filter_ge_bitmap_with_stats(threshold).0
    }

    /// Like [`BsiColumn::filter_ge_bitmap`], also returning [`BsiScanStats`].
    pub fn filter_ge_bitmap_with_stats(&self, threshold: u32) -> (Vec<u64>, BsiScanStats) {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 verified via runtime CPUID check.
                return unsafe { self.filter_ge_bitmap_avx2(threshold) };
            }
        }
        self.filter_ge_bitmap_scalar(threshold)
    }

    /// Scalar fallback for `filter_ge_bitmap_with_stats`.
    pub fn filter_ge_bitmap_scalar(&self, threshold: u32) -> (Vec<u64>, BsiScanStats) {
        let num_words = self.len.div_ceil(64);
        let mut out = vec![0u64; num_words];
        let mut bitplanes_read = 0usize;

        for (blk_idx, blk) in self.blocks.iter().enumerate() {
            let word_base = blk_idx * 4;
            let rem_words = (num_words - word_base).min(4);

            if threshold > blk.base + blk.max_delta {
                continue;
            }
            let mask = if threshold <= blk.base {
                valid_mask_256(blk.valid_len)
            } else {
                eval_block_ge_scalar(
                    &self.planes,
                    blk.plane_offset as usize,
                    blk.bit_width,
                    blk.valid_len,
                    threshold - blk.base,
                    &mut bitplanes_read,
                )
            };
            out[word_base..word_base + rem_words].copy_from_slice(&mask[..rem_words]);
        }

        (
            out,
            BsiScanStats {
                total_bitplanes: self.planes.len(),
                bitplanes_read,
            },
        )
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn filter_ge_bitmap_avx2(&self, threshold: u32) -> (Vec<u64>, BsiScanStats) {
        let num_words = self.len.div_ceil(64);
        let mut out = vec![0u64; num_words];
        let mut bitplanes_read = 0usize;
        let planes_ptr = self.planes.as_ptr();
        let out_ptr = out.as_mut_ptr();

        for (blk_idx, blk) in self.blocks.iter().enumerate() {
            if threshold > blk.base + blk.max_delta {
                continue;
            }
            let ge_vec = if threshold <= blk.base {
                load_valid_mask_avx2(blk.valid_len)
            } else {
                eval_block_ge_avx2(
                    planes_ptr.add(blk.plane_offset as usize),
                    blk.bit_width,
                    blk.valid_len,
                    threshold - blk.base,
                    &mut bitplanes_read,
                )
            };

            let word_base = blk_idx * 4;
            if word_base + 4 <= num_words {
                _mm256_storeu_si256(out_ptr.add(word_base) as *mut __m256i, ge_vec);
            } else {
                let rem_words = num_words - word_base;
                let mut tmp = BitPlane256([0u64; 4]);
                _mm256_store_si256(tmp.0.as_mut_ptr() as *mut __m256i, ge_vec);
                out[word_base..word_base + rem_words].copy_from_slice(&tmp.0[..rem_words]);
            }
        }

        (
            out,
            BsiScanStats {
                total_bitplanes: self.planes.len(),
                bitplanes_read,
            },
        )
    }
}

fn encode_block_planes_scalar(
    padded_deltas: &[u32; BSI_BLOCK_LEN],
    bit_width: u8,
    planes: &mut Vec<BitPlane256>,
) {
    let k = bit_width as usize;
    for s in 0..k {
        let b = (k - 1 - s) as u32;
        let mut words = [0u64; 4];
        for word_idx in 0..4 {
            let mut w = 0u64;
            let base = word_idx * 64;
            for bit_idx in 0..64 {
                w |= (((padded_deltas[base + bit_idx] >> b) & 1) as u64) << bit_idx;
            }
            words[word_idx] = w;
        }
        planes.push(BitPlane256(words));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn encode_block_planes_avx2(
    padded_deltas: &[u32; BSI_BLOCK_LEN],
    bit_width: u8,
    planes: &mut Vec<BitPlane256>,
) {
    // Pre-load the 32 AVX2 vectors (32 * 8 = 256 u32s) from stack L1d per plane.
    let ptr = padded_deltas.as_ptr();
    let k = bit_width as usize;
    for s in 0..k {
        let b = (k - 1 - s) as i32;
        let shift = _mm_cvtsi32_si128(31 - b);
        let mut words = [0u64; 4];

        for (word_idx, dst_word) in words.iter_mut().enumerate() {
            let sub_base = ptr.add(word_idx * 64);
            let mut w = 0u64;
            for j in 0..8 {
                let v = _mm256_loadu_si256(sub_base.add(j * 8) as *const __m256i);
                let shifted = _mm256_sll_epi32(v, shift);
                let mask8 = _mm256_movemask_ps(_mm256_castsi256_ps(shifted)) as u32 as u64;
                w |= mask8 << (j * 8);
            }
            *dst_word = w;
        }
        planes.push(BitPlane256(words));
    }
}

#[inline]
fn eval_block_ge_scalar(
    planes: &[BitPlane256],
    plane_offset: usize,
    bit_width: u8,
    valid_len: u16,
    target: u32,
    bitplanes_read: &mut usize,
) -> [u64; 4] {
    let k = bit_width as usize;
    let min_bit = (target.trailing_zeros() as usize).min(k);
    let mut gt = [0u64; 4];
    let mut eq = valid_mask_256(valid_len);

    for s in 0..k {
        let b = k - 1 - s;
        let p = &planes[plane_offset + s].0;
        *bitplanes_read += 1;

        if ((target >> b) & 1) == 1 {
            eq[0] &= p[0];
            eq[1] &= p[1];
            eq[2] &= p[2];
            eq[3] &= p[3];
        } else {
            gt[0] |= eq[0] & p[0];
            gt[1] |= eq[1] & p[1];
            gt[2] |= eq[2] & p[2];
            gt[3] |= eq[3] & p[3];
            eq[0] &= !p[0];
            eq[1] &= !p[1];
            eq[2] &= !p[2];
            eq[3] &= !p[3];
        }

        if b == min_bit || (eq[0] | eq[1] | eq[2] | eq[3]) == 0 {
            break;
        }
    }

    [gt[0] | eq[0], gt[1] | eq[1], gt[2] | eq[2], gt[3] | eq[3]]
}

#[inline]
fn eval_block_between_scalar(
    planes: &[BitPlane256],
    plane_offset: usize,
    bit_width: u8,
    valid_len: u16,
    t_lo: u32,
    t_hi: u32,
    bitplanes_read: &mut usize,
) -> [u64; 4] {
    let k = bit_width as usize;
    let min_bit_lo = (t_lo.trailing_zeros() as usize).min(k);
    let min_bit_hi = (t_hi.trailing_zeros() as usize).min(k);
    let vmask = valid_mask_256(valid_len);

    let mut gt_lo = [0u64; 4];
    let mut eq_lo = vmask;
    let mut gt_hi = [0u64; 4];
    let mut eq_hi = vmask;
    let mut lo_active = true;
    let mut hi_active = true;

    for s in 0..k {
        let b = k - 1 - s;
        let p = &planes[plane_offset + s].0;
        *bitplanes_read += 1;

        if lo_active {
            if ((t_lo >> b) & 1) == 1 {
                for w in 0..4 {
                    eq_lo[w] &= p[w];
                }
            } else {
                for w in 0..4 {
                    gt_lo[w] |= eq_lo[w] & p[w];
                    eq_lo[w] &= !p[w];
                }
            }
            if b == min_bit_lo || (eq_lo[0] | eq_lo[1] | eq_lo[2] | eq_lo[3]) == 0 {
                lo_active = false;
            }
        }

        if hi_active {
            if ((t_hi >> b) & 1) == 1 {
                for w in 0..4 {
                    eq_hi[w] &= p[w];
                }
            } else {
                for w in 0..4 {
                    gt_hi[w] |= eq_hi[w] & p[w];
                    eq_hi[w] &= !p[w];
                }
            }
            if b == min_bit_hi || (eq_hi[0] | eq_hi[1] | eq_hi[2] | eq_hi[3]) == 0 {
                hi_active = false;
            }
        }

        if !lo_active && !hi_active {
            break;
        }
    }

    let mut out = [0u64; 4];
    for w in 0..4 {
        let ge_lo = gt_lo[w] | eq_lo[w];
        let ge_hi = gt_hi[w] | eq_hi[w];
        out[w] = ge_lo & !ge_hi;
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn load_valid_mask_avx2(valid_len: u16) -> __m256i {
    if valid_len >= BSI_BLOCK_LEN as u16 {
        _mm256_set1_epi64x(-1)
    } else {
        let m = BitPlane256(valid_mask_256(valid_len));
        _mm256_load_si256(m.0.as_ptr() as *const __m256i)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn eval_block_ge_avx2(
    block_planes_ptr: *const BitPlane256,
    bit_width: u8,
    valid_len: u16,
    target: u32,
    bitplanes_read: &mut usize,
) -> __m256i {
    let k = bit_width as usize;
    let min_bit = (target.trailing_zeros() as usize).min(k);
    let mut gt = _mm256_setzero_si256();
    let mut eq = load_valid_mask_avx2(valid_len);

    for s in 0..k {
        let b = k - 1 - s;
        let p = _mm256_load_si256((*block_planes_ptr.add(s)).0.as_ptr() as *const __m256i);
        *bitplanes_read += 1;

        let t_mask = _mm256_set1_epi32(-(((target >> b) & 1) as i32));
        gt = _mm256_or_si256(gt, _mm256_and_si256(eq, _mm256_andnot_si256(t_mask, p)));
        eq = _mm256_andnot_si256(_mm256_xor_si256(t_mask, p), eq);

        if b == min_bit || _mm256_testz_si256(eq, eq) == 1 {
            break;
        }
    }

    _mm256_or_si256(gt, eq)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn eval_block_between_avx2(
    block_planes_ptr: *const BitPlane256,
    bit_width: u8,
    valid_len: u16,
    t_lo: u32,
    t_hi: u32,
    bitplanes_read: &mut usize,
) -> __m256i {
    let k = bit_width as usize;
    let min_bit_lo = (t_lo.trailing_zeros() as usize).min(k);
    let min_bit_hi = (t_hi.trailing_zeros() as usize).min(k);
    let vmask = load_valid_mask_avx2(valid_len);

    let mut gt_lo = _mm256_setzero_si256();
    let mut eq_lo = vmask;
    let mut gt_hi = _mm256_setzero_si256();
    let mut eq_hi = vmask;

    for s in 0..k {
        let b = k - 1 - s;
        let p = _mm256_load_si256((*block_planes_ptr.add(s)).0.as_ptr() as *const __m256i);
        *bitplanes_read += 1;

        let t_lo_mask = _mm256_set1_epi32(-(((t_lo >> b) & 1) as i32));
        gt_lo = _mm256_or_si256(
            gt_lo,
            _mm256_and_si256(eq_lo, _mm256_andnot_si256(t_lo_mask, p)),
        );
        eq_lo = _mm256_andnot_si256(_mm256_xor_si256(t_lo_mask, p), eq_lo);
        if b == min_bit_lo {
            gt_lo = _mm256_or_si256(gt_lo, eq_lo);
            eq_lo = _mm256_setzero_si256();
        }

        let t_hi_mask = _mm256_set1_epi32(-(((t_hi >> b) & 1) as i32));
        gt_hi = _mm256_or_si256(
            gt_hi,
            _mm256_and_si256(eq_hi, _mm256_andnot_si256(t_hi_mask, p)),
        );
        eq_hi = _mm256_andnot_si256(_mm256_xor_si256(t_hi_mask, p), eq_hi);
        if b == min_bit_hi {
            gt_hi = _mm256_or_si256(gt_hi, eq_hi);
            eq_hi = _mm256_setzero_si256();
        }

        let undecided = _mm256_or_si256(eq_lo, eq_hi);
        if _mm256_testz_si256(undecided, undecided) == 1 {
            break;
        }
    }

    let ge_lo = _mm256_or_si256(gt_lo, eq_lo);
    let ge_hi = _mm256_or_si256(gt_hi, eq_hi);
    _mm256_andnot_si256(ge_hi, ge_lo)
}

/// AVX2 Harley-Seal Carry-Save Adder (CSA) popcount over a contiguous slice of [`BitPlane256`]s.
///
/// Reduces groups of 15 x 256-bit vectors into 4 bit-sliced carry vectors using full-adder trees
/// before invoking `vpshufb` + `vpsadbw`, with hardware `POPCNT` tail handling.
pub fn harley_seal_popcnt_planes(planes: &[BitPlane256]) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("popcnt") {
            // SAFETY: AVX2 and POPCNT verified via runtime CPUID check.
            return unsafe { harley_seal_popcnt_planes_avx2(planes) };
        }
    }
    planes
        .iter()
        .map(|p| {
            (p.0[0].count_ones()
                + p.0[1].count_ones()
                + p.0[2].count_ones()
                + p.0[3].count_ones()) as u64
        })
        .sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
#[inline]
unsafe fn csa_avx2(a: __m256i, b: __m256i, c: __m256i) -> (__m256i, __m256i) {
    let u = _mm256_xor_si256(a, b);
    let twos = _mm256_or_si256(_mm256_and_si256(a, b), _mm256_and_si256(u, c));
    let ones = _mm256_xor_si256(u, c);
    (twos, ones)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn popcnt256_lut_avx2(v: __m256i) -> __m256i {
    let lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, //
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
    );
    let low_mask = _mm256_set1_epi8(0x0F);
    let lo = _mm256_and_si256(v, low_mask);
    let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), low_mask);
    let cnt = _mm256_add_epi8(_mm256_shuffle_epi8(lut, lo), _mm256_shuffle_epi8(lut, hi));
    _mm256_sad_epu8(cnt, _mm256_setzero_si256())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn harley_seal_popcnt_planes_avx2(planes: &[BitPlane256]) -> u64 {
    let mut total_vec = _mm256_setzero_si256();
    let mut ones = _mm256_setzero_si256();
    let mut twos = _mm256_setzero_si256();
    let mut fours = _mm256_setzero_si256();
    let mut eights = _mm256_setzero_si256();

    let n = planes.len();
    let ptr = planes.as_ptr();
    let mut i = 0usize;

    while i + 16 <= n {
        let (twos_a, ones_new) = csa_avx2(
            ones,
            _mm256_load_si256((*ptr.add(i)).0.as_ptr() as *const __m256i),
            _mm256_load_si256((*ptr.add(i + 1)).0.as_ptr() as *const __m256i),
        );
        ones = ones_new;
        let (twos_b, ones_new) = csa_avx2(
            ones,
            _mm256_load_si256((*ptr.add(i + 2)).0.as_ptr() as *const __m256i),
            _mm256_load_si256((*ptr.add(i + 3)).0.as_ptr() as *const __m256i),
        );
        ones = ones_new;
        let (fours_a, twos_new) = csa_avx2(twos, twos_a, twos_b);
        twos = twos_new;

        let (twos_a, ones_new) = csa_avx2(
            ones,
            _mm256_load_si256((*ptr.add(i + 4)).0.as_ptr() as *const __m256i),
            _mm256_load_si256((*ptr.add(i + 5)).0.as_ptr() as *const __m256i),
        );
        ones = ones_new;
        let (twos_b, ones_new) = csa_avx2(
            ones,
            _mm256_load_si256((*ptr.add(i + 6)).0.as_ptr() as *const __m256i),
            _mm256_load_si256((*ptr.add(i + 7)).0.as_ptr() as *const __m256i),
        );
        ones = ones_new;
        let (fours_b, twos_new) = csa_avx2(twos, twos_a, twos_b);
        twos = twos_new;
        let (eights_a, fours_new) = csa_avx2(fours, fours_a, fours_b);
        fours = fours_new;

        let (twos_a, ones_new) = csa_avx2(
            ones,
            _mm256_load_si256((*ptr.add(i + 8)).0.as_ptr() as *const __m256i),
            _mm256_load_si256((*ptr.add(i + 9)).0.as_ptr() as *const __m256i),
        );
        ones = ones_new;
        let (twos_b, ones_new) = csa_avx2(
            ones,
            _mm256_load_si256((*ptr.add(i + 10)).0.as_ptr() as *const __m256i),
            _mm256_load_si256((*ptr.add(i + 11)).0.as_ptr() as *const __m256i),
        );
        ones = ones_new;
        let (fours_a, twos_new) = csa_avx2(twos, twos_a, twos_b);
        twos = twos_new;

        let (twos_a, ones_new) = csa_avx2(
            ones,
            _mm256_load_si256((*ptr.add(i + 12)).0.as_ptr() as *const __m256i),
            _mm256_load_si256((*ptr.add(i + 13)).0.as_ptr() as *const __m256i),
        );
        ones = ones_new;
        let (twos_b, ones_new) = csa_avx2(
            ones,
            _mm256_load_si256((*ptr.add(i + 14)).0.as_ptr() as *const __m256i),
            _mm256_load_si256((*ptr.add(i + 15)).0.as_ptr() as *const __m256i),
        );
        ones = ones_new;
        let (fours_b, twos_new) = csa_avx2(twos, twos_a, twos_b);
        twos = twos_new;
        let (eights_b, fours_new) = csa_avx2(fours, fours_a, fours_b);
        fours = fours_new;

        let (sixteens, eights_new) = csa_avx2(eights, eights_a, eights_b);
        eights = eights_new;

        total_vec = _mm256_add_epi64(total_vec, popcnt256_lut_avx2(sixteens));
        i += 16;
    }

    total_vec = _mm256_slli_epi64(total_vec, 1);
    total_vec = _mm256_add_epi64(total_vec, popcnt256_lut_avx2(eights));
    total_vec = _mm256_slli_epi64(total_vec, 1);
    total_vec = _mm256_add_epi64(total_vec, popcnt256_lut_avx2(fours));
    total_vec = _mm256_slli_epi64(total_vec, 1);
    total_vec = _mm256_add_epi64(total_vec, popcnt256_lut_avx2(twos));
    total_vec = _mm256_slli_epi64(total_vec, 1);
    total_vec = _mm256_add_epi64(total_vec, popcnt256_lut_avx2(ones));

    let mut acc = BitPlane256([0u64; 4]);
    _mm256_store_si256(acc.0.as_mut_ptr() as *mut __m256i, total_vec);
    let mut sum = acc.0[0] + acc.0[1] + acc.0[2] + acc.0[3];

    while i < n {
        let p = &(*ptr.add(i)).0;
        sum += (p[0].count_ones()
            + p[1].count_ones()
            + p[2].count_ones()
            + p[3].count_ones()) as u64;
        i += 1;
    }
    sum
}

/// Baseline raw `u32` AVX2 sum for fair out-of-cache throughput comparison against [`BsiColumn::sum_u64`].
pub fn raw_avx2_sum_u64(data: &[u32]) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 verified via runtime CPUID check.
            return unsafe { raw_avx2_sum_u64_inner(data) };
        }
    }
    data.iter().map(|&v| v as u64).sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn raw_avx2_sum_u64_inner(data: &[u32]) -> u64 {
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let zero = _mm256_setzero_si256();
    let ptr = data.as_ptr();
    let n = data.len();
    let mut i = 0usize;

    while i + 16 <= n {
        let v0 = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
        let v1 = _mm256_loadu_si256(ptr.add(i + 8) as *const __m256i);
        acc0 = _mm256_add_epi64(acc0, _mm256_unpacklo_epi32(v0, zero));
        acc0 = _mm256_add_epi64(acc0, _mm256_unpackhi_epi32(v0, zero));
        acc1 = _mm256_add_epi64(acc1, _mm256_unpacklo_epi32(v1, zero));
        acc1 = _mm256_add_epi64(acc1, _mm256_unpackhi_epi32(v1, zero));
        i += 16;
    }

    let sum_vec = _mm256_add_epi64(acc0, acc1);
    let mut words = BitPlane256([0u64; 4]);
    _mm256_store_si256(words.0.as_mut_ptr() as *mut __m256i, sum_vec);
    let mut sum = words.0[0] + words.0[1] + words.0[2] + words.0[3];
    for &v in &data[i..] {
        sum += v as u64;
    }
    sum
}

/// Baseline raw `u32` AVX2 `WHERE x >= threshold` count for fair comparison against [`BsiColumn::count_ge`].
pub fn raw_avx2_count_ge(data: &[u32], threshold: u32) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("popcnt") {
            // SAFETY: AVX2 and POPCNT verified via runtime CPUID check.
            return unsafe { raw_avx2_count_ge_inner(data, threshold) };
        }
    }
    data.iter().filter(|&&v| v >= threshold).count()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn raw_avx2_count_ge_inner(data: &[u32], threshold: u32) -> usize {
    let sign_flip = _mm256_set1_epi32(i32::MIN);
    let thresh_biased = _mm256_xor_si256(_mm256_set1_epi32(threshold as i32), sign_flip);
    let ptr = data.as_ptr();
    let n = data.len();
    let mut i = 0usize;
    let mut count = 0usize;

    while i + 8 <= n {
        let v = _mm256_xor_si256(_mm256_loadu_si256(ptr.add(i) as *const __m256i), sign_flip);
        let gt = _mm256_cmpgt_epi32(v, thresh_biased);
        let eq = _mm256_cmpeq_epi32(v, thresh_biased);
        let ge = _mm256_or_si256(gt, eq);
        let mask8 = _mm256_movemask_ps(_mm256_castsi256_ps(ge)) as u32;
        count += mask8.count_ones() as usize;
        i += 8;
    }
    for &v in &data[i..] {
        if v >= threshold {
            count += 1;
        }
    }
    count
}

/// Baseline raw `u32` AVX2 `WHERE lo <= x && x <= hi` count for fair comparison against [`BsiColumn::count_between`].
pub fn raw_avx2_count_between(data: &[u32], lo: u32, hi: u32) -> usize {
    if lo > hi {
        return 0;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("popcnt") {
            // SAFETY: AVX2 and POPCNT verified via runtime CPUID check.
            return unsafe { raw_avx2_count_between_inner(data, lo, hi) };
        }
    }
    data.iter().filter(|&&v| v >= lo && v <= hi).count()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn raw_avx2_count_between_inner(data: &[u32], lo: u32, hi: u32) -> usize {
    let sign_flip = _mm256_set1_epi32(i32::MIN);
    let lo_vec = _mm256_set1_epi32(lo as i32);
    let span_biased = _mm256_xor_si256(_mm256_set1_epi32((hi - lo) as i32), sign_flip);
    let ptr = data.as_ptr();
    let n = data.len();
    let mut i = 0usize;
    let mut count = 0usize;

    while i + 8 <= n {
        let v = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
        let diff_biased = _mm256_xor_si256(_mm256_sub_epi32(v, lo_vec), sign_flip);
        let gt_span = _mm256_cmpgt_epi32(diff_biased, span_biased);
        // Matched lanes have diff <= span, i.e., gt_span == 0 -> invert 8-bit movemask.
        let mask8 = (_mm256_movemask_ps(_mm256_castsi256_ps(gt_span)) as u32) ^ 0xFF;
        count += mask8.count_ones() as usize;
        i += 8;
    }
    for &v in &data[i..] {
        if v >= lo && v <= hi {
            count += 1;
        }
    }
    count
}
