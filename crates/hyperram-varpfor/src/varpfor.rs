// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! `VarWidthPforColumn`: Adaptive Variable-Width Patched Frame-of-Reference Column
//! with Cost-Optimal Homomorphic `FOR + Slope` Linear-Trend Blocks and Persistent
//! `< 80 ns` `SpinParkPool` Multi-Threading.
//!
//! Mathematical Decomposition per 1024-tuple block `B`:
//! - **Flat PFOR block (`is_sloped == false`)**:
//!   $$x_i = \text{base}_B + s_i + P_i$$
//! - **Linear-Trend `FOR + Slope` PFOR block (`is_sloped == true`)**:
//!   $$x_i = \text{base}_B + \left((m_B \cdot i) \gg 10\right) + s_i + P_i$$
//!   where $s_i = \min(\delta_i, M_{b^*}) \in [0, M_{b^*}]$ and sparse outlier $P_i = \delta_i - M_{b^*}$
//!   use the identical 13-width transposed/sub-byte layout and SoA `(u16_idx, u32_extra_delta)` patches.
//!   Because $\text{trend\_sum}_B = \sum_{i=0}^{\text{blen}-1} (\text{base}_B + ((m_B \cdot i) \gg 10))$
//!   is precomputed once at build time and tail slots $i \in [\text{blen}, 1024)$ store $s_i = 0$,
//!   `sum_u64` remains **100% homomorphic** ($\text{trend\_sum}_B + \sum s_i + \sum P_p$) with zero
//!   per-element trend multiplication!

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use crate::kernels::{
    alu_cost_bias, count_between_block_scalar, count_ge_block_scalar, get_packed_slot,
    max_packed_value, pack_block_1024, packed_block_bytes, select_optimal_width, sum_block_scalar,
    unpack_slots_1024_scalar, VARPFOR_BLOCK_LEN,
};
use crate::pool::global_pool;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::kernels::{
    count_ge_block_avx2, count_range_block_avx2, hsum_u64_avx2, sum_block_avx2,
    unpack_slots_1024_avx2,
};

const META_FLAG_SLOPED: u8 = 0x01;
const MAX_ABS_SLOPE_Q10: i64 = 2_000_000;
const SLOPE_META_OVERHEAD_BIAS: usize = 44; // 24B SlopeBlockMeta + 4B index + 16B ALU margin

/// Compact 20-byte per-1024-tuple block header (`0.0195 B/elem`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VarPforBlockMeta {
    pub base: u32,
    pub max_delta: u32,
    pub payload_offset: u32,
    pub patch_start: u32,
    pub patch_len: u16,
    pub bit_width: u8,
    pub _reserved: u8,
}

const _: () = assert!(std::mem::size_of::<VarPforBlockMeta>() == 20);

impl VarPforBlockMeta {
    /// Returns `true` iff this block uses linear-trend `FOR + Slope` encoding.
    #[inline]
    pub const fn is_sloped(&self) -> bool {
        (self._reserved & META_FLAG_SLOPED) != 0
    }
}

/// Auxiliary 24-byte descriptor allocated ONLY for blocks where `FOR + Slope` strictly wins.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlopeBlockMeta {
    pub slope_q10: i32,
    pub true_min: u32,
    pub true_max: u32,
    pub trend_sum: u64,
}

const _: () = assert!(std::mem::size_of::<SlopeBlockMeta>() == 24);

/// Result of evaluating a range predicate `[lo..=hi]` over a 1024-tuple block into a 1024-bit bitmap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockMaskKind {
    /// Zero elements in the block match `[lo..=hi]` (`mask_out` is left untouched for O(1) skip).
    AllZero,
    /// Every valid element `0..blen` in the block matches `[lo..=hi]` (`mask_out` untouched for O(1) hit).
    AllOnes(usize),
    /// Partial match (`1..=blen` elements match); exact 1024-bit bitmap written to `mask_out`
    /// with tail padding bits `blen..1024` cleared to `0`.
    Partial,
}

#[inline]
fn median5(mut v: [u32; 5]) -> u32 {
    v.sort_unstable();
    v[2]
}

/// Outlier-immune 4-anchor monotonicity pre-filter & `slope_q10` estimator.
/// Returns `None` in ~10 ns on flat/random blocks so non-trend columns pay zero build overhead.
fn try_estimate_linear_slope_q10(chunk: &[u32]) -> Option<i32> {
    let n = chunk.len();
    if n < 32 {
        return None;
    }
    let idx_a = (n / 8).saturating_sub(2);
    let idx_b = (3 * n / 8).saturating_sub(2);
    let idx_c = (5 * n / 8).saturating_sub(2);
    let idx_d = (7 * n / 8).saturating_sub(2).min(n - 5);

    let sample5 = |s: usize| -> u32 {
        median5([chunk[s], chunk[s + 1], chunk[s + 2], chunk[s + 3], chunk[s + 4]])
    };

    let ya = sample5(idx_a) as i64;
    let yb = sample5(idx_b) as i64;
    let yc = sample5(idx_c) as i64;
    let yd = sample5(idx_d) as i64;

    let inc = ya <= yb && yb <= yc && yc <= yd && yd > ya;
    let dec = ya >= yb && yb >= yc && yc >= yd && ya > yd;
    if !inc && !dec {
        return None;
    }

    let dx = ((idx_d + 2) - (idx_a + 2)).max(1) as i64;
    let dy = yd - ya;
    let m = (dy * 1024 + (if dy >= 0 { dx / 2 } else { -dx / 2 })) / dx;
    let clamped = m.clamp(-MAX_ABS_SLOPE_Q10, MAX_ABS_SLOPE_Q10) as i32;
    if clamped == 0 {
        None
    } else {
        Some(clamped)
    }
}

fn evaluate_pfor_slope_candidate(
    chunk: &[u32],
    slope_q10: i32,
    residuals: &mut [u32; VARPFOR_BLOCK_LEN],
) -> Option<(u32, u32, u8, usize, u64, usize)> {
    if slope_q10 == 0 {
        return None;
    }
    let m = slope_q10 as i64;
    let mut z_min = i64::MAX;
    let mut z_max = i64::MIN;
    for (i, &v) in chunk.iter().enumerate() {
        let z = (v as i64) - ((m * (i as i64)) >> 10);
        if z < z_min {
            z_min = z;
        }
        if z > z_max {
            z_max = z;
        }
    }
    if !(0..=u32::MAX as i64).contains(&z_min) || (z_max - z_min) > (u32::MAX as i64) {
        return None;
    }
    let base_z = z_min as u32;
    let mut trend_sum = 0u64;
    for (i, &v) in chunk.iter().enumerate() {
        let t = (m * (i as i64)) >> 10;
        let y_hat = (base_z as i64) + t;
        if !(0..=u32::MAX as i64).contains(&y_hat) {
            return None;
        }
        trend_sum += y_hat as u64;
        residuals[i] = ((v as i64) - y_hat) as u32;
    }
    let (r_base, r_max_delta, r_bw, r_exc) = select_optimal_width(&residuals[..chunk.len()]);
    let final_base = base_z.checked_add(r_base)?;
    let final_trend_sum = trend_sum + (chunk.len() as u64) * (r_base as u64);
    let cost =
        packed_block_bytes(r_bw) + 6 * r_exc + alu_cost_bias(r_bw) + SLOPE_META_OVERHEAD_BIAS;
    Some((final_base, r_max_delta, r_bw, r_exc, final_trend_sum, cost))
}

/// Adaptive Variable-Width Patched Frame-of-Reference (`VarWidthPforColumn`) over 1024-tuple blocks.
#[derive(Debug, Clone)]
pub struct VarWidthPforColumn {
    len: usize,
    metas: Vec<VarPforBlockMeta>,
    payload: Vec<u8>,
    patch_indices: Vec<u16>,
    patch_extra_deltas: Vec<u32>,
    slope_metas: Vec<SlopeBlockMeta>,
    block_slope_idx: Vec<u32>,
}

impl VarWidthPforColumn {
    /// Compresses `data` into 1024-tuple variable-width PFOR (+ cost-optimal `FOR + Slope`) blocks
    /// using a two-pass zero-reallocation builder (`capacity == len` across all buffers).
    pub fn from_slice(data: &[u32]) -> Self {
        if data.is_empty() {
            return Self {
                len: 0,
                metas: Vec::new(),
                payload: Vec::new(),
                patch_indices: Vec::new(),
                patch_extra_deltas: Vec::new(),
                slope_metas: Vec::new(),
                block_slope_idx: Vec::new(),
            };
        }

        let num_blocks = data.len().div_ceil(VARPFOR_BLOCK_LEN);
        let mut metas = Vec::with_capacity(num_blocks);
        let mut slope_metas: Vec<SlopeBlockMeta> = Vec::new();
        let mut temp_slope_idx: Vec<u32> = Vec::new();
        let mut total_payload_bytes = 0usize;
        let mut total_patches = 0usize;
        let mut residual_scratch = [0u32; VARPFOR_BLOCK_LEN];

        // Pass 1: Minimum-cost width & optional FOR+Slope selection per block.
        for (b_idx, chunk) in data.chunks(VARPFOR_BLOCK_LEN).enumerate() {
            let (mut best_base, mut best_max_delta, mut best_bw, mut best_exc) =
                select_optimal_width(chunk);
            let mut best_cost =
                packed_block_bytes(best_bw) + 6 * best_exc + alu_cost_bias(best_bw);
            let mut chosen_slope: Option<SlopeBlockMeta> = None;

            if best_bw > 0 {
                if let Some(est_m) = try_estimate_linear_slope_q10(chunk) {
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

                    let candidates: &[i32] = if est_m.abs() <= 64 {
                        &[est_m - 1, est_m, est_m + 1]
                    } else {
                        std::slice::from_ref(&est_m)
                    };
                    for &cand_m in candidates {
                        if let Some((s_base, s_md, s_bw, s_exc, s_tsum, s_cost)) =
                            evaluate_pfor_slope_candidate(chunk, cand_m, &mut residual_scratch)
                        {
                            if s_cost < best_cost {
                                best_cost = s_cost;
                                best_base = s_base;
                                best_max_delta = s_md;
                                best_bw = s_bw;
                                best_exc = s_exc;
                                chosen_slope = Some(SlopeBlockMeta {
                                    slope_q10: cand_m,
                                    true_min,
                                    true_max,
                                    trend_sum: s_tsum,
                                });
                            }
                        }
                    }
                }
            }

            let payload_offset = total_payload_bytes as u32;
            let patch_start = total_patches as u32;
            total_payload_bytes += packed_block_bytes(best_bw);
            total_patches += best_exc;

            let reserved = if let Some(sm) = chosen_slope {
                if temp_slope_idx.is_empty() {
                    temp_slope_idx.resize(num_blocks, 0);
                }
                let s_idx = slope_metas.len() as u32;
                slope_metas.push(sm);
                temp_slope_idx[b_idx] = s_idx;
                META_FLAG_SLOPED
            } else {
                0
            };

            metas.push(VarPforBlockMeta {
                base: best_base,
                max_delta: best_max_delta,
                payload_offset,
                patch_start,
                patch_len: best_exc as u16,
                bit_width: best_bw,
                _reserved: reserved,
            });
        }

        slope_metas.shrink_to_fit();
        let block_slope_idx = if slope_metas.is_empty() {
            Vec::new()
        } else {
            temp_slope_idx
        };

        // Exact single-shot allocations (zero Vec doubling spikes!).
        let mut payload = vec![0u8; total_payload_bytes];
        let mut patch_indices = Vec::with_capacity(total_patches);
        let mut patch_extra_deltas = Vec::with_capacity(total_patches);
        let mut slots = [0u32; VARPFOR_BLOCK_LEN];

        // Pass 2: Pack saturated slots & emit sparse additive `(u16_idx, u32_extra_delta)` patches.
        for (b_idx, chunk) in data.chunks(VARPFOR_BLOCK_LEN).enumerate() {
            let meta = &metas[b_idx];
            let bw = meta.bit_width;
            if bw == 0 && meta.patch_len == 0 {
                continue;
            }
            let max_slot = max_packed_value(bw);
            if chunk.len() < VARPFOR_BLOCK_LEN {
                slots.fill(0);
            }
            if meta.is_sloped() {
                let m = slope_metas[block_slope_idx[b_idx] as usize].slope_q10 as i64;
                let base = meta.base as i64;
                for (i, &v) in chunk.iter().enumerate() {
                    let y_hat = base + ((m * (i as i64)) >> 10);
                    let d = ((v as i64) - y_hat) as u32;
                    if d <= max_slot {
                        slots[i] = d;
                    } else {
                        slots[i] = max_slot;
                        patch_indices.push(i as u16);
                        patch_extra_deltas.push(d - max_slot);
                    }
                }
            } else {
                for (i, &v) in chunk.iter().enumerate() {
                    let d = v - meta.base;
                    if d <= max_slot {
                        slots[i] = d;
                    } else {
                        slots[i] = max_slot;
                        patch_indices.push(i as u16);
                        patch_extra_deltas.push(d - max_slot);
                    }
                }
            }
            if bw > 0 {
                let off = meta.payload_offset as usize;
                let bbytes = packed_block_bytes(bw);
                pack_block_1024(&slots, bw, &mut payload[off..off + bbytes]);
            }
        }

        debug_assert_eq!(patch_indices.len(), total_patches);
        debug_assert_eq!(patch_extra_deltas.len(), total_patches);

        Self {
            len: data.len(),
            metas,
            payload,
            patch_indices,
            patch_extra_deltas,
            slope_metas,
            block_slope_idx,
        }
    }

    /// Logical element count.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if `self.len() == 0`.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Number of 1024-tuple blocks.
    #[inline]
    pub fn num_blocks(&self) -> usize {
        self.metas.len()
    }

    /// Number of blocks encoded with linear-trend `FOR + Slope`.
    #[inline]
    pub fn sloped_block_count(&self) -> usize {
        self.slope_metas.len()
    }

    /// Uncompressed `u32` byte size (`self.len() * 4`).
    #[inline]
    pub fn logical_bytes(&self) -> usize {
        self.len * std::mem::size_of::<u32>()
    }

    /// Total physical compressed byte footprint (payload + block headers + sparse SoA patches + any slope descriptors).
    #[inline]
    pub fn compressed_bytes(&self) -> usize {
        self.payload.len()
            + self.metas.len() * std::mem::size_of::<VarPforBlockMeta>()
            + self.patch_indices.len() * std::mem::size_of::<u16>()
            + self.patch_extra_deltas.len() * std::mem::size_of::<u32>()
            + self.slope_metas.len() * std::mem::size_of::<SlopeBlockMeta>()
            + self.block_slope_idx.len() * std::mem::size_of::<u32>()
    }

    /// Compression ratio (`logical_bytes / compressed_bytes`).
    #[inline]
    pub fn compression_ratio(&self) -> f64 {
        if self.len == 0 {
            return 1.0;
        }
        self.logical_bytes() as f64 / self.compressed_bytes().max(1) as f64
    }

    /// Per-block metadata slice.
    #[inline]
    pub fn block_metas(&self) -> &[VarPforBlockMeta] {
        &self.metas
    }

    /// Packed payload bytes across all blocks.
    #[inline]
    pub fn payload_bytes(&self) -> &[u8] {
        &self.payload
    }

    /// Sparse SoA patch arrays `(patch_indices, patch_extra_deltas)`.
    #[inline]
    pub fn patch_slices(&self) -> (&[u16], &[u32]) {
        (&self.patch_indices, &self.patch_extra_deltas)
    }

    /// Total number of sparse PFOR outlier patches across all blocks.
    #[inline]
    pub fn total_exceptions(&self) -> usize {
        self.patch_extra_deltas.len()
    }

    /// Histogram `hist[0..=32]` of block counts per chosen bit-width `b*`.
    pub fn width_histogram(&self) -> [usize; 33] {
        let mut hist = [0usize; 33];
        for m in &self.metas {
            hist[m.bit_width as usize] += 1;
        }
        hist
    }

    /// Valid element count (`1..=1024`) inside block `b_idx`.
    #[inline]
    pub fn block_len_at(&self, b_idx: usize) -> usize {
        (self.len - b_idx * VARPFOR_BLOCK_LEN).min(VARPFOR_BLOCK_LEN)
    }

    #[inline]
    fn block_len(&self, b_idx: usize) -> usize {
        self.block_len_at(b_idx)
    }

    #[inline]
    fn slope_meta(&self, b_idx: usize) -> &SlopeBlockMeta {
        &self.slope_metas[self.block_slope_idx[b_idx] as usize]
    }

    /// Exact `(min_value, max_value)` ZoneMap bounds for block `b_idx` in O(1).
    #[inline]
    pub fn block_value_bounds(&self, b_idx: usize) -> (u32, u32) {
        let meta = &self.metas[b_idx];
        if meta.is_sloped() {
            let sm = self.slope_meta(b_idx);
            (sm.true_min, sm.true_max)
        } else {
            (meta.base, meta.base.saturating_add(meta.max_delta))
        }
    }

    /// O(1) random element extraction (`binary_search` over block patches runs ONLY when the
    /// packed slot holds the saturated sentinel `2^bw - 1`).
    #[inline]
    pub fn get(&self, idx: usize) -> u32 {
        assert!(
            idx < self.len,
            "VarWidthPforColumn::get index {} out of bounds for len {}",
            idx,
            self.len
        );
        let b_idx = idx >> 10;
        let in_block = idx & 1023;
        let meta = &self.metas[b_idx];
        let bw = meta.bit_width;

        let slot = if bw == 0 {
            0u32
        } else {
            let off = meta.payload_offset as usize;
            let bbytes = packed_block_bytes(bw);
            get_packed_slot(&self.payload[off..off + bbytes], bw, in_block)
        };

        let mut delta = slot;
        let max_slot = max_packed_value(bw);
        if meta.patch_len > 0 && slot == max_slot {
            let start = meta.patch_start as usize;
            let end = start + meta.patch_len as usize;
            if let Ok(pos) = self.patch_indices[start..end].binary_search(&(in_block as u16)) {
                delta += self.patch_extra_deltas[start + pos];
            }
        }

        if meta.is_sloped() {
            let m = self.slope_meta(b_idx).slope_q10 as i64;
            let y_hat = (meta.base as i64) + ((m * (in_block as i64)) >> 10);
            (y_hat + delta as i64) as u32
        } else {
            meta.base + delta
        }
    }

    /// Fast L1d 1024-tuple block decoder (`AVX2` + scalar fallback), reconstructing all valid
    /// elements `0..blen` into caller-provided `out` (`0` heap allocations) and returning `blen`.
    pub fn decode_block_u32(
        &self,
        b_idx: usize,
        out: &mut [u32; VARPFOR_BLOCK_LEN],
    ) -> usize {
        assert!(b_idx < self.metas.len(), "block index out of bounds");
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if crate::varpfor_avx2_enabled() {
                return unsafe { self.decode_block_u32_avx2(b_idx, out) };
            }
        }
        self.decode_block_u32_scalar(b_idx, out)
    }

    pub fn decode_block_u32_scalar(
        &self,
        b_idx: usize,
        out: &mut [u32; VARPFOR_BLOCK_LEN],
    ) -> usize {
        let meta = &self.metas[b_idx];
        let blen = self.block_len_at(b_idx);
        let bw = meta.bit_width;
        let off = meta.payload_offset as usize;
        let bbytes = packed_block_bytes(bw);
        unpack_slots_1024_scalar(&self.payload[off..off + bbytes], bw, meta.base, out);

        if meta.is_sloped() {
            let m = self.slope_meta(b_idx).slope_q10 as i64;
            for (i, slot) in out[..blen].iter_mut().enumerate() {
                let t = (m * (i as i64)) >> 10;
                *slot = ((*slot as i64) + t) as u32;
            }
        }
        if meta.patch_len > 0 {
            let start = meta.patch_start as usize;
            let end = start + meta.patch_len as usize;
            for (&p_idx, &ed) in self.patch_indices[start..end]
                .iter()
                .zip(&self.patch_extra_deltas[start..end])
            {
                out[p_idx as usize] = out[p_idx as usize].wrapping_add(ed);
            }
        }
        blen
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    pub unsafe fn decode_block_u32_avx2(
        &self,
        b_idx: usize,
        out: &mut [u32; VARPFOR_BLOCK_LEN],
    ) -> usize {
        let meta = &self.metas[b_idx];
        let blen = self.block_len_at(b_idx);
        let ptr = self.payload.as_ptr().add(meta.payload_offset as usize);
        unpack_slots_1024_avx2(ptr, meta.bit_width, meta.base, out);

        if meta.is_sloped() {
            let vm = _mm256_set1_epi32(self.slope_meta(b_idx).slope_q10);
            let mut vidx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
            let vstep = _mm256_set1_epi32(8);
            let dst = out.as_mut_ptr();
            let vecs = blen.div_ceil(8);
            for t in 0..vecs {
                let p = dst.add(t * 8) as *mut __m256i;
                let cur = _mm256_loadu_si256(p);
                let tr = _mm256_srai_epi32(_mm256_mullo_epi32(vm, vidx), 10);
                _mm256_storeu_si256(p, _mm256_add_epi32(cur, tr));
                vidx = _mm256_add_epi32(vidx, vstep);
            }
        }
        if meta.patch_len > 0 {
            let start = meta.patch_start as usize;
            let end = start + meta.patch_len as usize;
            for (&p_idx, &ed) in self.patch_indices[start..end]
                .iter()
                .zip(&self.patch_extra_deltas[start..end])
            {
                let i = p_idx as usize;
                out[i] = out[i].wrapping_add(ed);
            }
        }
        blen
    }

    /// Evaluates `lo <= x_i <= hi` for block `b_idx` directly into a 1024-bit (`[u64; 16]`) bitmap
    /// with O(1) ZoneMap pruning and direct 1-bit / 8-bit compressed-domain fast paths (`0` heap allocs).
    pub fn eval_block_between_bitmap(
        &self,
        b_idx: usize,
        lo: u32,
        hi: u32,
        mask_out: &mut [u64; 16],
    ) -> BlockMaskKind {
        if lo > hi || b_idx >= self.metas.len() {
            return BlockMaskKind::AllZero;
        }
        let (bmin, bmax) = self.block_value_bounds(b_idx);
        if hi < bmin || lo > bmax {
            return BlockMaskKind::AllZero;
        }
        let blen = self.block_len_at(b_idx);
        if lo <= bmin && hi >= bmax {
            return BlockMaskKind::AllOnes(blen);
        }

        let meta = &self.metas[b_idx];
        // Fast path 1: 1-bit unsloped block (e.g. boolean / flag column `128 B` = already a 1024-bit bitmap!)
        if !meta.is_sloped() && meta.bit_width == 1 && meta.patch_len == 0 {
            let d_lo = lo.saturating_sub(meta.base);
            let off = meta.payload_offset as usize;
            let src = &self.payload[off..off + 128];
            let mut any = 0u64;
            if d_lo == 1 {
                for w in 0..16 {
                    let word = u64::from_le_bytes(src[w * 8..w * 8 + 8].try_into().unwrap());
                    mask_out[w] = word;
                    any |= word;
                }
            } else {
                // d_lo == 0 && d_hi == 0 -> match `slot == 0` (`!word`)
                for w in 0..16 {
                    let word = !u64::from_le_bytes(src[w * 8..w * 8 + 8].try_into().unwrap());
                    mask_out[w] = word;
                    any |= word;
                }
            }
            if blen < VARPFOR_BLOCK_LEN {
                clear_tail_bits_1024(mask_out, blen);
                any = mask_out.iter().fold(0u64, |a, &x| a | x);
            }
            return if any == 0 {
                BlockMaskKind::AllZero
            } else {
                BlockMaskKind::Partial
            };
        }

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if crate::varpfor_avx2_enabled() {
                return unsafe { self.eval_block_between_bitmap_avx2(b_idx, lo, hi, blen, mask_out) };
            }
        }

        let mut buf = [0u32; VARPFOR_BLOCK_LEN];
        self.decode_block_u32_scalar(b_idx, &mut buf);
        mask_out.fill(0);
        let mut any = 0u64;
        for (i, &v) in buf[..blen].iter().enumerate() {
            if v >= lo && v <= hi {
                let w = 1u64 << (i & 63);
                mask_out[i >> 6] |= w;
                any |= w;
            }
        }
        if any == 0 {
            BlockMaskKind::AllZero
        } else {
            BlockMaskKind::Partial
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn eval_block_between_bitmap_avx2(
        &self,
        b_idx: usize,
        lo: u32,
        hi: u32,
        blen: usize,
        mask_out: &mut [u64; 16],
    ) -> BlockMaskKind {
        let meta = &self.metas[b_idx];
        // Fast path 2: 8-bit unsloped block where saturated sentinel 255 requires zero patch fixups!
        let d_lo = lo.saturating_sub(meta.base);
        let d_hi = hi.saturating_sub(meta.base);
        if !meta.is_sloped()
            && meta.bit_width == 8
            && d_lo <= 255
            && (d_hi < 255 || d_hi >= meta.max_delta || meta.patch_len == 0)
        {
            let eff_hi = d_hi.min(255) as u8;
            let eff_lo = d_lo as u8;
            let vlo = _mm256_set1_epi8(eff_lo as i8);
            let vspan = _mm256_set1_epi8(eff_hi.wrapping_sub(eff_lo) as i8);
            let ptr = self.payload.as_ptr().add(meta.payload_offset as usize);
            let mut any = 0u64;
            for w in 0..16 {
                let v0 = _mm256_loadu_si256(ptr.add(w * 64) as *const __m256i);
                let v1 = _mm256_loadu_si256(ptr.add(w * 64 + 32) as *const __m256i);
                let s0 = _mm256_sub_epi8(v0, vlo);
                let s1 = _mm256_sub_epi8(v1, vlo);
                let m0 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(s0, vspan), vspan))
                    as u32 as u64;
                let m1 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(s1, vspan), vspan))
                    as u32 as u64;
                let word = m0 | (m1 << 32);
                mask_out[w] = word;
                any |= word;
            }
            if blen < VARPFOR_BLOCK_LEN {
                clear_tail_bits_1024(mask_out, blen);
                any = mask_out.iter().fold(0u64, |a, &x| a | x);
            }
            return if any == 0 {
                BlockMaskKind::AllZero
            } else {
                BlockMaskKind::Partial
            };
        }

        // General AVX2 path across all 13 bit-widths, sloped blocks, and patched blocks:
        let mut buf = [0u32; VARPFOR_BLOCK_LEN];
        self.decode_block_u32_avx2(b_idx, &mut buf);
        let vlo = _mm256_set1_epi32(lo as i32);
        let vspan = _mm256_set1_epi32(hi.wrapping_sub(lo) as i32);
        let p = buf.as_ptr();
        let mut any = 0u64;
        for w in 0..16 {
            let mut word = 0u64;
            for sub in 0..8 {
                let v = _mm256_loadu_si256(p.add(w * 64 + sub * 8) as *const __m256i);
                let sh = _mm256_sub_epi32(v, vlo);
                let eq = _mm256_cmpeq_epi32(_mm256_max_epu32(sh, vspan), vspan);
                let m8 = _mm256_movemask_ps(_mm256_castsi256_ps(eq)) as u64;
                word |= m8 << (sub * 8);
            }
            mask_out[w] = word;
            any |= word;
        }
        if blen < VARPFOR_BLOCK_LEN {
            clear_tail_bits_1024(mask_out, blen);
            any = mask_out.iter().fold(0u64, |a, &x| a | x);
        }
        if any == 0 {
            BlockMaskKind::AllZero
        } else {
            BlockMaskKind::Partial
        }
    }

    /// Reconstructs the full `Vec<u32>` via fast block-at-a-time AVX2 unpacking.
    pub fn to_vec(&self) -> Vec<u32> {
        let mut out = vec![0u32; self.len];
        if self.len == 0 {
            return out;
        }
        for b_idx in 0..self.metas.len() {
            let start = b_idx * VARPFOR_BLOCK_LEN;
            let blen = self.block_len_at(b_idx);
            if blen == VARPFOR_BLOCK_LEN {
                let dst: &mut [u32; VARPFOR_BLOCK_LEN] = (&mut out
                    [start..start + VARPFOR_BLOCK_LEN])
                    .try_into()
                    .unwrap();
                self.decode_block_u32(b_idx, dst);
            } else {
                let mut scratch = [0u32; VARPFOR_BLOCK_LEN];
                self.decode_block_u32(b_idx, &mut scratch);
                out[start..start + blen].copy_from_slice(&scratch[..blen]);
            }
        }
        out
    }

    // ========================================================================
    // Compressed-Domain `sum_u64` & `sum_u64_mt` (Persistent SpinParkPool!)
    // ========================================================================

    /// Compressed-domain `sum_u64` over all elements (`AVX2` hybrid dispatch + scalar fallback).
    pub fn sum_u64(&self) -> u64 {
        if self.len == 0 {
            return 0;
        }
        self.sum_block_range(0, self.metas.len())
    }

    /// Scalar reference `sum_u64` over all elements.
    pub fn sum_u64_scalar(&self) -> u64 {
        if self.len == 0 {
            return 0;
        }
        self.sum_block_range_scalar(0, self.metas.len())
    }

    /// Multi-threaded compressed-domain `sum_u64` across `threads` persistent `SpinParkPool` workers (`< 80 ns` wakeup).
    pub fn sum_u64_mt(&self, threads: usize) -> u64 {
        let nb = self.metas.len();
        if self.len == 0 {
            return 0;
        }
        let nt = threads.max(1).min(nb.max(1));
        if nt <= 1 || nb <= 1 {
            return self.sum_u64();
        }
        global_pool().parallel_chunks_reduce(
            nb,
            1,
            nt,
            0u64,
            |b_start, b_end| self.sum_block_range(b_start, b_end),
            |a, b| a + b,
        )
    }

    /// Sums block range `[b_start..b_end)` directly in the compressed domain.
    pub fn sum_block_range(&self, b_start: usize, b_end: usize) -> u64 {
        if b_start >= b_end {
            return 0;
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if crate::varpfor_avx2_enabled() {
                return unsafe { self.sum_block_range_avx2(b_start, b_end) };
            }
        }
        self.sum_block_range_scalar(b_start, b_end)
    }

    fn sum_block_range_scalar(&self, b_start: usize, b_end: usize) -> u64 {
        let mut total = 0u64;
        for b_idx in b_start..b_end {
            let meta = &self.metas[b_idx];
            if meta.is_sloped() {
                total += self.slope_meta(b_idx).trend_sum;
            } else {
                let blen = self.block_len(b_idx);
                total += (blen as u64) * (meta.base as u64);
            }
            let bw = meta.bit_width;
            if bw > 0 {
                let off = meta.payload_offset as usize;
                let bbytes = packed_block_bytes(bw);
                let slice = &self.payload[off..off + bbytes];
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                {
                    if crate::varpfor_sse2_enabled() {
                        total += unsafe { crate::kernels::sum_block_sse2(slice, bw) };
                        continue;
                    }
                }
                total += sum_block_scalar(slice, bw);
            }
        }
        let p_begin = self.metas[b_start].patch_start as usize;
        let last = &self.metas[b_end - 1];
        let p_end = last.patch_start as usize + last.patch_len as usize;
        let patch_sum: u64 = self.patch_extra_deltas[p_begin..p_end]
            .iter()
            .map(|&d| d as u64)
            .sum();
        total + patch_sum
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn sum_block_range_avx2(&self, b_start: usize, b_end: usize) -> u64 {
        let mut total = 0u64;
        let base_ptr = self.payload.as_ptr();
        for b_idx in b_start..b_end {
            let meta = &self.metas[b_idx];
            if meta.is_sloped() {
                total += self.slope_meta(b_idx).trend_sum;
            } else {
                let blen = self.block_len(b_idx);
                total += (blen as u64) * (meta.base as u64);
            }
            let bw = meta.bit_width;
            if bw > 0 {
                let ptr = base_ptr.add(meta.payload_offset as usize);
                total += sum_block_avx2(ptr, bw);
            }
        }
        let p_begin = self.metas[b_start].patch_start as usize;
        let last = &self.metas[b_end - 1];
        let p_end = last.patch_start as usize + last.patch_len as usize;
        let patch_sum: u64 = self.patch_extra_deltas[p_begin..p_end]
            .iter()
            .map(|&d| d as u64)
            .sum();
        total + patch_sum
    }

    // ========================================================================
    // Compressed-Domain `count_ge` & `count_ge_mt`
    // ========================================================================

    /// Compressed-domain `count_ge(thr)` (`#{ i : x_i >= thr }`) with ZoneMap & saturated-sentinel pruning.
    pub fn count_ge(&self, thr: u32) -> usize {
        if self.len == 0 {
            return 0;
        }
        self.count_ge_block_range(0, self.metas.len(), thr)
    }

    /// Scalar reference `count_ge(thr)`.
    pub fn count_ge_scalar(&self, thr: u32) -> usize {
        if self.len == 0 {
            return 0;
        }
        self.count_ge_block_range_scalar(0, self.metas.len(), thr)
    }

    /// Multi-threaded compressed-domain `count_ge(thr)` across persistent `SpinParkPool` workers.
    pub fn count_ge_mt(&self, thr: u32, threads: usize) -> usize {
        let nb = self.metas.len();
        if self.len == 0 {
            return 0;
        }
        let nt = threads.max(1).min(nb.max(1));
        if nt <= 1 || nb <= 1 {
            return self.count_ge(thr);
        }
        global_pool().parallel_chunks_reduce(
            nb,
            1,
            nt,
            0usize,
            |b_start, b_end| self.count_ge_block_range(b_start, b_end, thr),
            |a, b| a + b,
        )
    }

    pub fn count_ge_block_range(&self, b_start: usize, b_end: usize, thr: u32) -> usize {
        if b_start >= b_end {
            return 0;
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if crate::varpfor_avx2_enabled() {
                return unsafe { self.count_ge_block_range_avx2(b_start, b_end, thr) };
            }
        }
        self.count_ge_block_range_scalar(b_start, b_end, thr)
    }

    fn count_ge_block_range_scalar(&self, b_start: usize, b_end: usize, thr: u32) -> usize {
        let mut count = 0usize;
        let mut sloped_buf = [0u32; VARPFOR_BLOCK_LEN];
        for b_idx in b_start..b_end {
            let meta = &self.metas[b_idx];
            let blen = self.block_len(b_idx);
            if meta.is_sloped() {
                let sm = self.slope_meta(b_idx);
                if thr <= sm.true_min {
                    count += blen;
                    continue;
                }
                if thr > sm.true_max || blen == 0 {
                    continue;
                }
                let m = sm.slope_q10 as i64;
                let max_trend = if m >= 0 {
                    (m * ((blen - 1) as i64)) >> 10
                } else {
                    0
                };
                let unpatched_max = ((meta.base as i64) + max_trend) as u64
                    + (max_packed_value(meta.bit_width) as u64);
                if (thr as u64) > unpatched_max {
                    if meta.patch_len > 0 {
                        let start = meta.patch_start as usize;
                        let end = start + meta.patch_len as usize;
                        let base_elem = b_idx * VARPFOR_BLOCK_LEN;
                        for &p_idx in &self.patch_indices[start..end] {
                            if self.get(base_elem + p_idx as usize) >= thr {
                                count += 1;
                            }
                        }
                    }
                    continue;
                }
                self.decode_block_u32_scalar(b_idx, &mut sloped_buf);
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                {
                    if crate::varpfor_sse2_enabled() {
                        count += unsafe {
                            crate::kernels::count_ge_u32_slice_sse2(&sloped_buf[..blen], thr)
                        };
                        continue;
                    }
                }
                count += sloped_buf[..blen].iter().filter(|&&x| x >= thr).count();
                continue;
            }
            if thr <= meta.base {
                count += blen;
                continue;
            }
            let target_delta = thr - meta.base;
            if target_delta > meta.max_delta {
                continue;
            }
            let bw = meta.bit_width;
            let max_slot = max_packed_value(bw);
            if target_delta <= max_slot {
                let off = meta.payload_offset as usize;
                let bbytes = packed_block_bytes(bw);
                let slice = &self.payload[off..off + bbytes];
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                {
                    if crate::varpfor_sse2_enabled() {
                        count += unsafe { crate::kernels::count_ge_block_sse2(slice, bw, target_delta) };
                        continue;
                    }
                }
                count += count_ge_block_scalar(slice, bw, target_delta);
            } else if meta.patch_len > 0 {
                let need_extra = target_delta - max_slot;
                let start = meta.patch_start as usize;
                let end = start + meta.patch_len as usize;
                for &ed in &self.patch_extra_deltas[start..end] {
                    if ed >= need_extra {
                        count += 1;
                    }
                }
            }
        }
        count
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn count_ge_block_range_avx2(&self, b_start: usize, b_end: usize, thr: u32) -> usize {
        let mut count = 0usize;
        let base_ptr = self.payload.as_ptr();
        let mut sloped_buf = [0u32; VARPFOR_BLOCK_LEN];
        let vthr = _mm256_set1_epi32(thr as i32);
        let mask_lo32 = _mm256_set1_epi64x(0x0000_0000_FFFF_FFFF);

        for b_idx in b_start..b_end {
            let meta = &self.metas[b_idx];
            let blen = self.block_len(b_idx);
            if meta.is_sloped() {
                let sm = self.slope_meta(b_idx);
                if thr <= sm.true_min {
                    count += blen;
                    continue;
                }
                if thr > sm.true_max || blen == 0 {
                    continue;
                }
                let m = sm.slope_q10 as i64;
                let max_trend = if m >= 0 {
                    (m * ((blen - 1) as i64)) >> 10
                } else {
                    0
                };
                let unpatched_max = ((meta.base as i64) + max_trend) as u64
                    + (max_packed_value(meta.bit_width) as u64);
                if (thr as u64) > unpatched_max {
                    if meta.patch_len > 0 {
                        let start = meta.patch_start as usize;
                        let end = start + meta.patch_len as usize;
                        let base_elem = b_idx * VARPFOR_BLOCK_LEN;
                        for &p_idx in &self.patch_indices[start..end] {
                            if self.get(base_elem + p_idx as usize) >= thr {
                                count += 1;
                            }
                        }
                    }
                    continue;
                }
                self.decode_block_u32_avx2(b_idx, &mut sloped_buf);
                if blen == VARPFOR_BLOCK_LEN {
                    let mut cnt32 = _mm256_setzero_si256();
                    let p = sloped_buf.as_ptr() as *const __m256i;
                    for t in 0..128 {
                        let v = _mm256_loadu_si256(p.add(t));
                        let ge = _mm256_cmpeq_epi32(_mm256_max_epu32(v, vthr), v);
                        cnt32 = _mm256_sub_epi32(cnt32, ge);
                    }
                    let sum64 = _mm256_add_epi64(
                        _mm256_and_si256(cnt32, mask_lo32),
                        _mm256_srli_epi64(cnt32, 32),
                    );
                    count += hsum_u64_avx2(sum64) as usize;
                } else {
                    count += sloped_buf[..blen].iter().filter(|&&x| x >= thr).count();
                }
                continue;
            }
            if thr <= meta.base {
                count += blen;
                continue;
            }
            let target_delta = thr - meta.base;
            if target_delta > meta.max_delta {
                continue;
            }
            let bw = meta.bit_width;
            let max_slot = max_packed_value(bw);
            if target_delta <= max_slot {
                let ptr = base_ptr.add(meta.payload_offset as usize);
                count += count_ge_block_avx2(ptr, bw, target_delta);
            } else if meta.patch_len > 0 {
                let need_extra = target_delta - max_slot;
                let start = meta.patch_start as usize;
                let end = start + meta.patch_len as usize;
                for &ed in &self.patch_extra_deltas[start..end] {
                    if ed >= need_extra {
                        count += 1;
                    }
                }
            }
        }
        count
    }

    // ========================================================================
    // Compressed-Domain `count_between` & `count_between_mt`
    // ========================================================================

    /// Single-pass compressed-domain `count_between(lo, hi)` (`#{ i : lo <= x_i <= hi }`).
    pub fn count_between(&self, lo: u32, hi: u32) -> usize {
        if self.len == 0 || lo > hi {
            return 0;
        }
        self.count_between_block_range(0, self.metas.len(), lo, hi)
    }

    /// Scalar reference `count_between(lo, hi)`.
    pub fn count_between_scalar(&self, lo: u32, hi: u32) -> usize {
        if self.len == 0 || lo > hi {
            return 0;
        }
        self.count_between_block_range_scalar(0, self.metas.len(), lo, hi)
    }

    /// Multi-threaded compressed-domain `count_between(lo, hi)` across persistent `SpinParkPool` workers.
    pub fn count_between_mt(&self, lo: u32, hi: u32, threads: usize) -> usize {
        if self.len == 0 || lo > hi {
            return 0;
        }
        let nb = self.metas.len();
        let nt = threads.max(1).min(nb.max(1));
        if nt <= 1 || nb <= 1 {
            return self.count_between(lo, hi);
        }
        global_pool().parallel_chunks_reduce(
            nb,
            1,
            nt,
            0usize,
            |b_start, b_end| self.count_between_block_range(b_start, b_end, lo, hi),
            |a, b| a + b,
        )
    }

    pub fn count_between_block_range(
        &self,
        b_start: usize,
        b_end: usize,
        lo: u32,
        hi: u32,
    ) -> usize {
        if b_start >= b_end {
            return 0;
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if crate::varpfor_avx2_enabled() {
                return unsafe { self.count_between_block_range_avx2(b_start, b_end, lo, hi) };
            }
        }
        self.count_between_block_range_scalar(b_start, b_end, lo, hi)
    }

    fn count_between_block_range_scalar(
        &self,
        b_start: usize,
        b_end: usize,
        lo: u32,
        hi: u32,
    ) -> usize {
        let mut count = 0usize;
        let mut sloped_buf = [0u32; VARPFOR_BLOCK_LEN];
        for b_idx in b_start..b_end {
            let meta = &self.metas[b_idx];
            let blen = self.block_len(b_idx);
            if meta.is_sloped() {
                let sm = self.slope_meta(b_idx);
                if hi < sm.true_min || lo > sm.true_max {
                    continue;
                }
                if lo <= sm.true_min && hi >= sm.true_max {
                    count += blen;
                    continue;
                }
                self.decode_block_u32_scalar(b_idx, &mut sloped_buf);
                count += sloped_buf[..blen]
                    .iter()
                    .filter(|&&x| x >= lo && x <= hi)
                    .count();
                continue;
            }

            let block_max = meta.base + meta.max_delta;
            if hi < meta.base || lo > block_max {
                continue;
            }
            if lo <= meta.base && hi >= block_max {
                count += blen;
                continue;
            }

            let d_lo = lo.saturating_sub(meta.base);
            let d_hi = hi - meta.base;
            let bw = meta.bit_width;
            let max_slot = max_packed_value(bw);
            let off = meta.payload_offset as usize;
            let bbytes = packed_block_bytes(bw);

            if d_lo > max_slot {
                let min_ed = d_lo - max_slot;
                let max_ed = d_hi - max_slot;
                let start = meta.patch_start as usize;
                let end = start + meta.patch_len as usize;
                for &ed in &self.patch_extra_deltas[start..end] {
                    if ed >= min_ed && ed <= max_ed {
                        count += 1;
                    }
                }
            } else if d_hi >= meta.max_delta {
                count += count_ge_block_scalar(&self.payload[off..off + bbytes], bw, d_lo);
            } else if d_hi >= max_slot {
                let base_ge = if d_lo == 0 {
                    blen
                } else {
                    count_ge_block_scalar(&self.payload[off..off + bbytes], bw, d_lo)
                };
                let max_ed = d_hi - max_slot;
                let start = meta.patch_start as usize;
                let end = start + meta.patch_len as usize;
                let mut over_hi = 0usize;
                for &ed in &self.patch_extra_deltas[start..end] {
                    if ed > max_ed {
                        over_hi += 1;
                    }
                }
                count += base_ge - over_hi;
            } else {
                let raw_cnt =
                    count_between_block_scalar(&self.payload[off..off + bbytes], bw, d_lo, d_hi);
                let tail_adj = if d_lo == 0 {
                    VARPFOR_BLOCK_LEN - blen
                } else {
                    0
                };
                count += raw_cnt - tail_adj;
            }
        }
        count
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn count_between_block_range_avx2(
        &self,
        b_start: usize,
        b_end: usize,
        lo: u32,
        hi: u32,
    ) -> usize {
        let mut count = 0usize;
        let base_ptr = self.payload.as_ptr();
        let mut sloped_buf = [0u32; VARPFOR_BLOCK_LEN];
        let vlo = _mm256_set1_epi32(lo as i32);
        let vspan = _mm256_set1_epi32(hi.wrapping_sub(lo) as i32);
        let mask_lo32 = _mm256_set1_epi64x(0x0000_0000_FFFF_FFFF);

        for b_idx in b_start..b_end {
            let meta = &self.metas[b_idx];
            let blen = self.block_len(b_idx);
            if meta.is_sloped() {
                let sm = self.slope_meta(b_idx);
                if hi < sm.true_min || lo > sm.true_max {
                    continue;
                }
                if lo <= sm.true_min && hi >= sm.true_max {
                    count += blen;
                    continue;
                }
                self.decode_block_u32_avx2(b_idx, &mut sloped_buf);
                if blen == VARPFOR_BLOCK_LEN {
                    let mut cnt32 = _mm256_setzero_si256();
                    let p = sloped_buf.as_ptr() as *const __m256i;
                    for t in 0..128 {
                        let v = _mm256_loadu_si256(p.add(t));
                        let sh = _mm256_sub_epi32(v, vlo);
                        let in_rng = _mm256_cmpeq_epi32(_mm256_max_epu32(sh, vspan), vspan);
                        cnt32 = _mm256_sub_epi32(cnt32, in_rng);
                    }
                    let sum64 = _mm256_add_epi64(
                        _mm256_and_si256(cnt32, mask_lo32),
                        _mm256_srli_epi64(cnt32, 32),
                    );
                    count += hsum_u64_avx2(sum64) as usize;
                } else {
                    count += sloped_buf[..blen]
                        .iter()
                        .filter(|&&x| x >= lo && x <= hi)
                        .count();
                }
                continue;
            }

            let block_max = meta.base + meta.max_delta;
            if hi < meta.base || lo > block_max {
                continue;
            }
            if lo <= meta.base && hi >= block_max {
                count += blen;
                continue;
            }

            let d_lo = lo.saturating_sub(meta.base);
            let d_hi = hi - meta.base;
            let bw = meta.bit_width;
            let max_slot = max_packed_value(bw);
            let ptr = base_ptr.add(meta.payload_offset as usize);

            if d_lo > max_slot {
                let min_ed = d_lo - max_slot;
                let max_ed = d_hi - max_slot;
                let start = meta.patch_start as usize;
                let end = start + meta.patch_len as usize;
                for &ed in &self.patch_extra_deltas[start..end] {
                    if ed >= min_ed && ed <= max_ed {
                        count += 1;
                    }
                }
            } else if d_hi >= meta.max_delta {
                count += count_ge_block_avx2(ptr, bw, d_lo);
            } else if d_hi >= max_slot {
                let base_ge = if d_lo == 0 {
                    blen
                } else {
                    count_ge_block_avx2(ptr, bw, d_lo)
                };
                let max_ed = d_hi - max_slot;
                let start = meta.patch_start as usize;
                let end = start + meta.patch_len as usize;
                let mut over_hi = 0usize;
                for &ed in &self.patch_extra_deltas[start..end] {
                    if ed > max_ed {
                        over_hi += 1;
                    }
                }
                count += base_ge - over_hi;
            } else {
                let raw_cnt = count_range_block_avx2(ptr, bw, d_lo, d_hi);
                let tail_adj = if d_lo == 0 {
                    VARPFOR_BLOCK_LEN - blen
                } else {
                    0
                };
                count += raw_cnt - tail_adj;
            }
        }
        count
    }
}

#[inline]
fn clear_tail_bits_1024(mask: &mut [u64; 16], blen: usize) {
    let w_idx = blen >> 6;
    let bit = blen & 63;
    if w_idx < 16 {
        if bit == 0 {
            mask[w_idx] = 0;
        } else {
            mask[w_idx] &= (1u64 << bit) - 1;
        }
        for slot in &mut mask[(w_idx + 1)..16] {
            *slot = 0;
        }
    }
}
