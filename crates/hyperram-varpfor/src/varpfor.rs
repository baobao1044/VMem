// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! `VarWidthPforColumn`: Adaptive Variable-Width Patched Frame-of-Reference Column.
//!
//! Mathematical Decomposition per 1024-tuple block `B`:
//! $$x_i = \text{base}_B + s_i + P_i$$
//! where $\delta_i = x_i - \text{base}_B \ge 0$, $M_{b^*} = 2^{b^*} - 1$ (or `u32::MAX` for $b^* = 32$,
//! `0` for $b^* = 0$):
//! - Packed slot stores saturated value $s_i = \min(\delta_i, M_{b^*}) \in [0, M_{b^*}]$
//!   (tail padding slots $i \in [\text{blen}, 1024)$ store $0$).
//! - Sparse outlier ($\delta_i > M_{b^*}$) appends `(i as u16, extra_delta = delta_i - M_{b^*})`
//!   to Struct-of-Arrays `(patch_indices: Vec<u16>, patch_extra_deltas: Vec<u32>)` (`6 B/outlier`,
//!   zero struct alignment padding!).
//!
//! Consequently:
//! - `sum_u64`: $\text{blen} \cdot \text{base}_B + \sum_{i=0}^{1023} s_i + \sum_{p \in B} P_p$.
//! - `count_ge(thr)`:
//!   - `thr <= base_B` -> `blen` (O(1) ZoneMap hit)
//!   - `T = thr - base_B > max_delta_B` -> `0` (O(1) ZoneMap prune)
//!   - `1 <= T <= M_{b^*}` -> `#{ i in 0..1024 : s_i >= T }` (outliers have $s_i = M_{b^*} \ge T$ and
//!     automatically pass with ZERO patch fixups; tail slots have $s_i = 0 < T$ and never match!)
//!   - `T > M_{b^*}` -> skips entire packed payload (`0` bytes read!) and scans only sparse patches
//!     with $P_p \ge T - M_{b^*}$.
//! - `count_between(lo, hi)`: single-pass ZoneMap + saturated-sentinel range scan.

use crate::kernels::{
    count_between_block_scalar, count_ge_block_scalar, get_packed_slot, max_packed_value,
    pack_block_1024, packed_block_bytes, select_optimal_width, sum_block_scalar,
    VARPFOR_BLOCK_LEN,
};

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::kernels::{count_ge_block_avx2, count_range_block_avx2, sum_block_avx2};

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

/// Adaptive Variable-Width Patched Frame-of-Reference (`VarWidthPforColumn`) over 1024-tuple blocks.
#[derive(Debug, Clone)]
pub struct VarWidthPforColumn {
    len: usize,
    metas: Vec<VarPforBlockMeta>,
    payload: Vec<u8>,
    patch_indices: Vec<u16>,
    patch_extra_deltas: Vec<u32>,
}

impl VarWidthPforColumn {
    /// Compresses `data` into 1024-tuple variable-width PFOR blocks using a two-pass
    /// zero-reallocation builder (`capacity == len` across all internal buffers to minimize
    /// virtual commit footprint).
    pub fn from_slice(data: &[u32]) -> Self {
        if data.is_empty() {
            return Self {
                len: 0,
                metas: Vec::new(),
                payload: Vec::new(),
                patch_indices: Vec::new(),
                patch_extra_deltas: Vec::new(),
            };
        }

        let num_blocks = data.len().div_ceil(VARPFOR_BLOCK_LEN);
        let mut metas = Vec::with_capacity(num_blocks);
        let mut total_payload_bytes = 0usize;
        let mut total_patches = 0usize;

        // Pass 1: Minimum-cost width selection per block & exact byte/exception accounting.
        for chunk in data.chunks(VARPFOR_BLOCK_LEN) {
            let (base, max_delta, bw, exc_cnt) = select_optimal_width(chunk);
            let payload_offset = total_payload_bytes as u32;
            let patch_start = total_patches as u32;
            total_payload_bytes += packed_block_bytes(bw);
            total_patches += exc_cnt;
            metas.push(VarPforBlockMeta {
                base,
                max_delta,
                payload_offset,
                patch_start,
                patch_len: exc_cnt as u16,
                bit_width: bw,
                _reserved: 0,
            });
        }

        // Exact single-shot allocations (zero Vec doubling spikes!).
        let mut payload = vec![0u8; total_payload_bytes];
        let mut patch_indices = Vec::with_capacity(total_patches);
        let mut patch_extra_deltas = Vec::with_capacity(total_patches);
        let mut slots = [0u32; VARPFOR_BLOCK_LEN];

        // Pass 2: Pack saturated slots & emit sparse additive `(u16_idx, u32_extra_delta)` patches.
        for (b_idx, chunk) in data.chunks(VARPFOR_BLOCK_LEN).enumerate() {
            let meta = &metas[b_idx];
            let bw = meta.bit_width;
            if bw == 0 {
                continue;
            }
            let max_slot = max_packed_value(bw);
            if chunk.len() < VARPFOR_BLOCK_LEN {
                slots.fill(0);
            }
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
            let off = meta.payload_offset as usize;
            let bbytes = packed_block_bytes(bw);
            pack_block_1024(&slots, bw, &mut payload[off..off + bbytes]);
        }

        debug_assert_eq!(patch_indices.len(), total_patches);
        debug_assert_eq!(patch_extra_deltas.len(), total_patches);

        Self {
            len: data.len(),
            metas,
            payload,
            patch_indices,
            patch_extra_deltas,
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

    /// Uncompressed `u32` byte size (`self.len() * 4`).
    #[inline]
    pub fn logical_bytes(&self) -> usize {
        self.len * std::mem::size_of::<u32>()
    }

    /// Total physical compressed byte footprint (payload + block headers + sparse SoA patches).
    #[inline]
    pub fn compressed_bytes(&self) -> usize {
        self.payload.len()
            + self.metas.len() * std::mem::size_of::<VarPforBlockMeta>()
            + self.patch_indices.len() * std::mem::size_of::<u16>()
            + self.patch_extra_deltas.len() * std::mem::size_of::<u32>()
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

    #[inline]
    fn block_len(&self, b_idx: usize) -> usize {
        (self.len - b_idx * VARPFOR_BLOCK_LEN).min(VARPFOR_BLOCK_LEN)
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
        if bw == 0 {
            return meta.base;
        }

        let off = meta.payload_offset as usize;
        let bbytes = packed_block_bytes(bw);
        let slot = get_packed_slot(&self.payload[off..off + bbytes], bw, in_block);
        let max_slot = max_packed_value(bw);

        if meta.patch_len > 0 && slot == max_slot {
            let start = meta.patch_start as usize;
            let end = start + meta.patch_len as usize;
            if let Ok(pos) = self.patch_indices[start..end].binary_search(&(in_block as u16)) {
                return meta.base + slot + self.patch_extra_deltas[start + pos];
            }
        }

        meta.base + slot
    }

    /// Reconstructs the full `Vec<u32>`.
    pub fn to_vec(&self) -> Vec<u32> {
        (0..self.len).map(|i| self.get(i)).collect()
    }

    // ========================================================================
    // Compressed-Domain `sum_u64` & `sum_u64_mt`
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

    /// Multi-threaded compressed-domain `sum_u64` across `threads` OS worker threads (`std::thread::scope`).
    pub fn sum_u64_mt(&self, threads: usize) -> u64 {
        let nb = self.metas.len();
        let nt = threads.max(1).min(nb.max(1));
        if self.len == 0 {
            return 0;
        }
        if nt <= 1 || nb <= 1 {
            return self.sum_u64();
        }
        let blocks_per_thread = nb.div_ceil(nt);
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(nt);
            for t in 0..nt {
                let b_start = t * blocks_per_thread;
                if b_start >= nb {
                    break;
                }
                let b_end = (b_start + blocks_per_thread).min(nb);
                handles.push(s.spawn(move || self.sum_block_range(b_start, b_end)));
            }
            handles.into_iter().map(|h| h.join().unwrap()).sum()
        })
    }

    fn sum_block_range(&self, b_start: usize, b_end: usize) -> u64 {
        if b_start >= b_end {
            return 0;
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                return unsafe { self.sum_block_range_avx2(b_start, b_end) };
            }
        }
        self.sum_block_range_scalar(b_start, b_end)
    }

    fn sum_block_range_scalar(&self, b_start: usize, b_end: usize) -> u64 {
        let mut total = 0u64;
        for b_idx in b_start..b_end {
            let meta = &self.metas[b_idx];
            let blen = self.block_len(b_idx);
            total += (blen as u64) * (meta.base as u64);
            let bw = meta.bit_width;
            if bw > 0 {
                let off = meta.payload_offset as usize;
                let bbytes = packed_block_bytes(bw);
                total += sum_block_scalar(&self.payload[off..off + bbytes], bw);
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
            let blen = self.block_len(b_idx);
            total += (blen as u64) * (meta.base as u64);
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

    /// Multi-threaded compressed-domain `count_ge(thr)` across `threads` OS worker threads.
    pub fn count_ge_mt(&self, thr: u32, threads: usize) -> usize {
        let nb = self.metas.len();
        let nt = threads.max(1).min(nb.max(1));
        if self.len == 0 {
            return 0;
        }
        if nt <= 1 || nb <= 1 {
            return self.count_ge(thr);
        }
        let blocks_per_thread = nb.div_ceil(nt);
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(nt);
            for t in 0..nt {
                let b_start = t * blocks_per_thread;
                if b_start >= nb {
                    break;
                }
                let b_end = (b_start + blocks_per_thread).min(nb);
                handles.push(s.spawn(move || self.count_ge_block_range(b_start, b_end, thr)));
            }
            handles.into_iter().map(|h| h.join().unwrap()).sum()
        })
    }

    fn count_ge_block_range(&self, b_start: usize, b_end: usize, thr: u32) -> usize {
        if b_start >= b_end {
            return 0;
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                return unsafe { self.count_ge_block_range_avx2(b_start, b_end, thr) };
            }
        }
        self.count_ge_block_range_scalar(b_start, b_end, thr)
    }

    fn count_ge_block_range_scalar(&self, b_start: usize, b_end: usize, thr: u32) -> usize {
        let mut count = 0usize;
        for b_idx in b_start..b_end {
            let meta = &self.metas[b_idx];
            let blen = self.block_len(b_idx);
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
                count += count_ge_block_scalar(&self.payload[off..off + bbytes], bw, target_delta);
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
        for b_idx in b_start..b_end {
            let meta = &self.metas[b_idx];
            let blen = self.block_len(b_idx);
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

    /// Multi-threaded compressed-domain `count_between(lo, hi)` across `threads` OS worker threads.
    pub fn count_between_mt(&self, lo: u32, hi: u32, threads: usize) -> usize {
        if self.len == 0 || lo > hi {
            return 0;
        }
        let nb = self.metas.len();
        let nt = threads.max(1).min(nb.max(1));
        if nt <= 1 || nb <= 1 {
            return self.count_between(lo, hi);
        }
        let blocks_per_thread = nb.div_ceil(nt);
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(nt);
            for t in 0..nt {
                let b_start = t * blocks_per_thread;
                if b_start >= nb {
                    break;
                }
                let b_end = (b_start + blocks_per_thread).min(nb);
                handles.push(s.spawn(move || {
                    self.count_between_block_range(b_start, b_end, lo, hi)
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).sum()
        })
    }

    fn count_between_block_range(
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
            if std::is_x86_feature_detected!("avx2") {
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
        for b_idx in b_start..b_end {
            let meta = &self.metas[b_idx];
            let blen = self.block_len(b_idx);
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
                // Guaranteed `d_lo >= 1` because `d_lo == 0 && d_hi >= max_delta` was caught above!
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

        for b_idx in b_start..b_end {
            let meta = &self.metas[b_idx];
            let blen = self.block_len(b_idx);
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
