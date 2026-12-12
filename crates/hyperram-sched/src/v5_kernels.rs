// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! HyperRAM v5 Compressed Execution Kernels & Heterogeneous Device Topology Probes for `hyperram_sched`:
//! 1. [`CompactVarPforSegment`]: Per-1024-tuple adaptive Variable-Width PFOR (`b* in {0,1,2,4,8,12,16,32}`)
//!    with optional cost-optimal **`FOR + Linear Slope`** ($x_i = \text{base}_B + ((m_B \cdot i) \gg 10) + s_i + P_i$),
//!    homomorphic `trend_sum`, ZoneMap `[min, max]` O(1) block skipping, and AVX2 sub-byte / lane kernels.
//! 2. [`WxJitFusedSegment`]: Strict **`W^X` (`PAGE_READWRITE -> PAGE_EXECUTE_READ`, never `RWX = 0x40`)**
//!    x86-64 AVX2 machine-code JIT segment (`sum_u64` & `count_ge` with zero intermediate materialization).
//! 3. [`detect_hetero_accelerators`]: Zero-link runtime dynamic `OpenCL` topology probe discovering
//!    live `UMA-iGPU` (`CL_DEVICE_HOST_UNIFIED_MEMORY == CL_TRUE`) and `Discrete-dGPU` (`CL_FALSE`)
//!    accelerators alongside `CPU-SIMD`.

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use core::ffi::c_void;
use core::ptr::null_mut;

pub const V5_BLOCK_LEN: usize = 1024;
const WIDTH_CANDIDATES: [u8; 10] = [0, 1, 2, 4, 5, 6, 8, 12, 16, 32];
const SLOPE_META_BIAS_BYTES: usize = 36;

#[derive(Debug, Clone, Copy)]
struct BlockHeaderV5 {
    base: u32,
    true_min: u32,
    true_max: u32,
    payload_off: u32,
    patch_start: u32,
    patch_len: u16,
    len: u16,
    bit_width: u8,
    is_sloped: bool,
    slope_q10: i32,
    trend_sum: u64,
}

#[inline]
fn max_slot_for_width(bw: u8) -> u32 {
    match bw {
        0 => 0,
        32 => u32::MAX,
        b => (1u32 << b) - 1,
    }
}

#[inline]
fn packed_bytes_for_width(len: usize, bw: u8) -> usize {
    match bw {
        0 => 0,
        1 => (len + 7) / 8,
        2 => (len + 3) / 4,
        4 => (len + 1) / 2,
        5 => (len * 5 + 7) / 8,
        6 => (len * 6 + 7) / 8,
        8 => len,
        12 => ((len + 1) / 2) * 3,
        16 => len * 2,
        32 => len * 4,
        _ => unreachable!(),
    }
}

#[inline]
fn trimmed_anchor_mean(window: &[u32]) -> i64 {
    // Sort 9-element local window and average the middle 5 (immune to isolated 32-bit outlier spikes
    // while reducing uniform jitter variance by 5x!).
    let mut buf = [0u32; 9];
    let k = window.len().min(9);
    buf[..k].copy_from_slice(&window[..k]);
    buf[..k].sort_unstable();
    if k >= 7 {
        let sum: u64 = buf[2..k - 2].iter().map(|&v| v as u64).sum();
        (sum / ((k - 4) as u64)) as i64
    } else {
        buf[k / 2] as i64
    }
}

/// Outlier-immune 4-anchor monotonicity pre-filter & fixed-point `slope_q10` estimator.
fn estimate_slope_q10(chunk: &[u32]) -> Option<i32> {
    let n = chunk.len();
    if n < 36 {
        return None;
    }
    let ia = (n / 8).saturating_sub(4);
    let ib = (3 * n / 8).saturating_sub(4);
    let ic = (5 * n / 8).saturating_sub(4);
    let id = (7 * n / 8).saturating_sub(4).min(n - 9);

    let ya = trimmed_anchor_mean(&chunk[ia..ia + 9]);
    let yb = trimmed_anchor_mean(&chunk[ib..ib + 9]);
    let yc = trimmed_anchor_mean(&chunk[ic..ic + 9]);
    let yd = trimmed_anchor_mean(&chunk[id..id + 9]);

    let inc = ya <= yb && yb <= yc && yc <= yd && yd > ya;
    let dec = ya >= yb && yb >= yc && yc >= yd && ya > yd;
    if !inc && !dec {
        return None;
    }
    let dx = (id - ia).max(1) as i64;
    let slope_q10 = (((yd - ya) << 10) + (dx / 2) * (yd - ya).signum()) / dx;
    if slope_q10 == 0 || slope_q10.abs() > 2_000_000 {
        return None;
    }
    Some(slope_q10 as i32)
}

/// Evaluates optimal bit width `b*` for `deltas[0..len]` minimizing physical + exception + ALU cost.
fn choose_best_width(deltas: &[u32]) -> (u8, usize) {
    let len = deltas.len();
    let mut best_bw = 32u8;
    let mut best_cost = usize::MAX;
    for &bw in &WIDTH_CANDIDATES {
        let cap = max_slot_for_width(bw);
        let outliers = if bw == 32 {
            0
        } else {
            deltas.iter().filter(|&&d| d > cap).count()
        };
        // Keep patch density <= 6.25% so SIMD hot path never bogs down in exception walks.
        if bw < 32 && outliers * 16 > len {
            continue;
        }
        let alu_bias = match bw {
            0 | 8 | 16 | 32 => 0,
            4 => 4,
            1 | 2 | 12 => 8,
            _ => 12,
        };
        let cost = packed_bytes_for_width(len, bw) + outliers * 6 + alu_bias;
        if cost < best_cost {
            best_cost = cost;
            best_bw = bw;
        }
    }
    (best_bw, best_cost)
}

/// Adaptive Variable-Width PFOR column segment with optional `FOR + Linear Slope` blocks.
#[derive(Debug, Clone)]
pub struct CompactVarPforSegment {
    blocks: Vec<BlockHeaderV5>,
    payload: Vec<u8>,
    patch_idx: Vec<u16>,
    patch_extra: Vec<u32>,
    sloped_blocks_count: usize,
}

impl CompactVarPforSegment {
    pub fn from_slice(data: &[u32], allow_slope: bool) -> Self {
        let num_blocks = (data.len() + V5_BLOCK_LEN - 1) / V5_BLOCK_LEN;
        let mut blocks = Vec::with_capacity(num_blocks);
        let mut payload = Vec::with_capacity(data.len());
        let mut patch_idx = Vec::new();
        let mut patch_extra = Vec::new();
        let mut sloped_blocks_count = 0usize;

        let mut flat_deltas = Vec::with_capacity(V5_BLOCK_LEN);
        let mut slope_deltas = Vec::with_capacity(V5_BLOCK_LEN);

        for chunk in data.chunks(V5_BLOCK_LEN) {
            let blen = chunk.len();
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

            flat_deltas.clear();
            for &v in chunk {
                flat_deltas.push(v - true_min);
            }
            let (flat_bw, flat_cost) = choose_best_width(&flat_deltas);

            // Optionally evaluate linear-trend `FOR + Slope` when strictly cheaper by >= 36 bytes.
            let mut chosen_slope: Option<(i32, u32, u64, u8)> = None;
            if allow_slope && flat_bw > 0 {
                if let Some(sq10) = estimate_slope_q10(chunk) {
                    let mut min_res = i64::MAX;
                    for (i, &v) in chunk.iter().enumerate() {
                        let trend = ((sq10 as i64) * (i as i64)) >> 10;
                        let res = (v as i64) - trend;
                        if res < min_res {
                            min_res = res;
                        }
                    }
                    if min_res >= 0 && min_res <= u32::MAX as i64 {
                        let s_base = min_res as u32;
                        slope_deltas.clear();
                        let mut trend_sum = 0u64;
                        let mut valid = true;
                        for (i, &v) in chunk.iter().enumerate() {
                            let trend_i = (s_base as i64) + (((sq10 as i64) * (i as i64)) >> 10);
                            if trend_i < 0 || trend_i > v as i64 {
                                valid = false;
                                break;
                            }
                            trend_sum = trend_sum.wrapping_add(trend_i as u64);
                            slope_deltas.push((v as i64 - trend_i) as u32);
                        }
                        if valid {
                            let (s_bw, s_cost) = choose_best_width(&slope_deltas);
                            if s_cost + SLOPE_META_BIAS_BYTES < flat_cost {
                                chosen_slope = Some((sq10, s_base, trend_sum, s_bw));
                            }
                        }
                    }
                }
            }

            let (is_sloped, slope_q10, base, trend_sum, bw, active_deltas) =
                if let Some((sq10, s_base, t_sum, s_bw)) = chosen_slope {
                    sloped_blocks_count += 1;
                    (true, sq10, s_base, t_sum, s_bw, &slope_deltas)
                } else {
                    let t_sum = (true_min as u64) * (blen as u64);
                    (false, 0, true_min, t_sum, flat_bw, &flat_deltas)
                };

            let payload_off = payload.len() as u32;
            let patch_start = patch_idx.len() as u32;
            let cap = max_slot_for_width(bw);

            // Pack clamped slots + record sparse additive outlier patches `extra = delta - cap`.
            match bw {
                0 => {
                    for (i, &d) in active_deltas.iter().enumerate() {
                        if d > 0 {
                            patch_idx.push(i as u16);
                            patch_extra.push(d);
                        }
                    }
                }
                1 => {
                    let bytes = (blen + 7) / 8;
                    let start = payload.len();
                    payload.resize(start + bytes, 0);
                    for (i, &d) in active_deltas.iter().enumerate() {
                        let s = if d > 1 {
                            patch_idx.push(i as u16);
                            patch_extra.push(d - 1);
                            1u8
                        } else {
                            d as u8
                        };
                        payload[start + (i >> 3)] |= s << (i & 7);
                    }
                }
                2 => {
                    let bytes = (blen + 3) / 4;
                    let start = payload.len();
                    payload.resize(start + bytes, 0);
                    for (i, &d) in active_deltas.iter().enumerate() {
                        let s = if d > 3 {
                            patch_idx.push(i as u16);
                            patch_extra.push(d - 3);
                            3u8
                        } else {
                            d as u8
                        };
                        payload[start + (i >> 2)] |= s << ((i & 3) * 2);
                    }
                }
                4 => {
                    let bytes = (blen + 1) / 2;
                    let start = payload.len();
                    payload.resize(start + bytes, 0);
                    for (i, &d) in active_deltas.iter().enumerate() {
                        let s = if d > 15 {
                            patch_idx.push(i as u16);
                            patch_extra.push(d - 15);
                            15u8
                        } else {
                            d as u8
                        };
                        payload[start + (i >> 1)] |= s << ((i & 1) * 4);
                    }
                }
                5 | 6 => {
                    let bw_usize = bw as usize;
                    let bytes = (blen * bw_usize + 7) / 8;
                    let start = payload.len();
                    payload.resize(start + bytes, 0);
                    for (i, &d) in active_deltas.iter().enumerate() {
                        let s = if d > cap {
                            patch_idx.push(i as u16);
                            patch_extra.push(d - cap);
                            cap as u16
                        } else {
                            d as u16
                        };
                        let bit_pos = i * bw_usize;
                        let byte_idx = start + (bit_pos >> 3);
                        let bit_off = bit_pos & 7;
                        payload[byte_idx] |= ((s << bit_off) & 0xFF) as u8;
                        if bit_off + bw_usize > 8 {
                            payload[byte_idx + 1] |= (s >> (8 - bit_off)) as u8;
                        }
                    }
                }
                8 => {
                    for (i, &d) in active_deltas.iter().enumerate() {
                        let s = if d > 255 {
                            patch_idx.push(i as u16);
                            patch_extra.push(d - 255);
                            255u8
                        } else {
                            d as u8
                        };
                        payload.push(s);
                    }
                }
                12 => {
                    let pairs = (blen + 1) / 2;
                    for p in 0..pairs {
                        let i0 = p * 2;
                        let d0 = active_deltas[i0];
                        let s0 = if d0 > cap {
                            patch_idx.push(i0 as u16);
                            patch_extra.push(d0 - cap);
                            cap
                        } else {
                            d0
                        };
                        let i1 = i0 + 1;
                        let s1 = if i1 < blen {
                            let d1 = active_deltas[i1];
                            if d1 > cap {
                                patch_idx.push(i1 as u16);
                                patch_extra.push(d1 - cap);
                                cap
                            } else {
                                d1
                            }
                        } else {
                            0
                        };
                        payload.push((s0 & 0xFF) as u8);
                        payload.push((((s0 >> 8) & 0x0F) | ((s1 & 0x0F) << 4)) as u8);
                        payload.push(((s1 >> 4) & 0xFF) as u8);
                    }
                }
                16 => {
                    for (i, &d) in active_deltas.iter().enumerate() {
                        let s = if d > 65_535 {
                            patch_idx.push(i as u16);
                            patch_extra.push(d - 65_535);
                            65_535u16
                        } else {
                            d as u16
                        };
                        payload.extend_from_slice(&s.to_le_bytes());
                    }
                }
                32 => {
                    for &d in active_deltas {
                        payload.extend_from_slice(&d.to_le_bytes());
                    }
                }
                _ => unreachable!(),
            }

            let patch_len = (patch_idx.len() as u32 - patch_start) as u16;
            blocks.push(BlockHeaderV5 {
                base,
                true_min,
                true_max,
                payload_off,
                patch_start,
                patch_len,
                len: blen as u16,
                bit_width: bw,
                is_sloped,
                slope_q10,
                trend_sum,
            });
        }

        Self {
            blocks,
            payload,
            patch_idx,
            patch_extra,
            sloped_blocks_count,
        }
    }

    #[inline]
    pub fn sloped_blocks_count(&self) -> usize {
        self.sloped_blocks_count
    }

    pub fn compressed_bytes(&self) -> usize {
        // 20-byte compact base header + 24-byte SlopeBlockMeta only on sloped blocks.
        let meta_bytes = self.blocks.len() * 20 + self.sloped_blocks_count * 24;
        meta_bytes
            + self.payload.len()
            + self.patch_idx.len() * core::mem::size_of::<u16>()
            + self.patch_extra.len() * core::mem::size_of::<u32>()
    }

    /// Homomorphic decompression-free `sum_u64` (`O(1)` on constant blocks, zero per-element slope multiply).
    pub fn sum_u64(&self) -> u64 {
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = std::is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        let mut total = 0u64;
        for blk in &self.blocks {
            let blen = blk.len as usize;
            let off = blk.payload_off as usize;
            let pbytes = packed_bytes_for_width(blen, blk.bit_width);
            let slice = &self.payload[off..off + pbytes];

            let slot_sum: u64 = match blk.bit_width {
                0 => 0,
                1 => slice.iter().map(|&b| b.count_ones() as u64).sum(),
                2 => {
                    let mut s = 0u64;
                    for &b in slice {
                        s += ((b & 3) + ((b >> 2) & 3) + ((b >> 4) & 3) + (b >> 6)) as u64;
                    }
                    s
                }
                5 | 6 => {
                    let bw_usize = blk.bit_width as usize;
                    let mask = (1u16 << bw_usize) - 1;
                    let mut s = 0u64;
                    for i in 0..blen {
                        let bit_pos = i * bw_usize;
                        let byte_idx = bit_pos >> 3;
                        let bit_off = bit_pos & 7;
                        let mut word = slice[byte_idx] as u16;
                        if bit_off + bw_usize > 8 {
                            word |= (slice[byte_idx + 1] as u16) << 8;
                        }
                        s += ((word >> bit_off) & mask) as u64;
                    }
                    s
                }
                4 => {
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        // SAFETY: AVX2 checked at runtime.
                        unsafe { sum_u4_avx2(slice) }
                    } else {
                        slice.iter().map(|&b| ((b & 0x0F) + (b >> 4)) as u64).sum()
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        slice.iter().map(|&b| ((b & 0x0F) + (b >> 4)) as u64).sum()
                    }
                }
                8 => {
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        unsafe { sum_u8_avx2(slice) }
                    } else {
                        slice.iter().map(|&b| b as u64).sum()
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        slice.iter().map(|&b| b as u64).sum()
                    }
                }
                12 => {
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        unsafe { sum_u12_avx2(slice) }
                    } else {
                        sum_u12_scalar(slice)
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        sum_u12_scalar(slice)
                    }
                }
                16 => {
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        unsafe { sum_u16_bytes_avx2(slice) }
                    } else {
                        slice
                            .chunks_exact(2)
                            .map(|c| u16::from_le_bytes([c[0], c[1]]) as u64)
                            .sum()
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        slice
                            .chunks_exact(2)
                            .map(|c| u16::from_le_bytes([c[0], c[1]]) as u64)
                            .sum()
                    }
                }
                32 => slice
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u64)
                    .sum(),
                _ => unreachable!(),
            };

            let ps = blk.patch_start as usize;
            let pe = ps + blk.patch_len as usize;
            let patch_sum: u64 = self.patch_extra[ps..pe].iter().map(|&e| e as u64).sum();

            total = total
                .wrapping_add(blk.trend_sum)
                .wrapping_add(slot_sum)
                .wrapping_add(patch_sum);
        }
        total
    }

    /// ZoneMap-pruned `count_ge(threshold)` (`O(1)` skip when `true_max < threshold`, `O(1)` full hit when `true_min >= threshold`).
    pub fn count_ge(&self, threshold: u32) -> usize {
        let mut total = 0usize;
        let mut unpacked = [0u32; V5_BLOCK_LEN];

        for blk in &self.blocks {
            if blk.true_max < threshold {
                continue;
            }
            let blen = blk.len as usize;
            if blk.true_min >= threshold {
                total += blen;
                continue;
            }

            let off = blk.payload_off as usize;
            let pbytes = packed_bytes_for_width(blen, blk.bit_width);
            let slice = &self.payload[off..off + pbytes];

            // Fast non-sloped patch-free path for common widths 8, 12, 16:
            if !blk.is_sloped && blk.patch_len == 0 {
                let rel_thr = threshold - blk.base;
                match blk.bit_width {
                    8 => {
                        if rel_thr <= 255 {
                            let t8 = rel_thr as u8;
                            total += slice.iter().filter(|&&b| b >= t8).count();
                        }
                        continue;
                    }
                    12 => {
                        if rel_thr <= 4095 {
                            total += count_ge_u12_unpatched(slice, blen, rel_thr);
                        }
                        continue;
                    }
                    16 => {
                        if rel_thr <= 65_535 {
                            let t16 = rel_thr as u16;
                            total += slice
                                .chunks_exact(2)
                                .filter(|c| u16::from_le_bytes([c[0], c[1]]) >= t16)
                                .count();
                        }
                        continue;
                    }
                    _ => {}
                }
            }

            // General full block reconstruction into L1d stack `[u32; 1024]` + patch fixup.
            self.unpack_block(blk, slice, &mut unpacked[..blen]);
            total += unpacked[..blen].iter().filter(|&&v| v >= threshold).count();
        }
        total
    }

    fn unpack_block(&self, blk: &BlockHeaderV5, slice: &[u8], dst: &mut [u32]) {
        let blen = dst.len();
        match blk.bit_width {
            0 => dst.fill(0),
            1 => {
                for (i, out) in dst.iter_mut().enumerate() {
                    *out = ((slice[i >> 3] >> (i & 7)) & 1) as u32;
                }
            }
            2 => {
                for (i, out) in dst.iter_mut().enumerate() {
                    *out = ((slice[i >> 2] >> ((i & 3) * 2)) & 3) as u32;
                }
            }
            4 => {
                for (i, out) in dst.iter_mut().enumerate() {
                    *out = ((slice[i >> 1] >> ((i & 1) * 4)) & 0x0F) as u32;
                }
            }
            5 | 6 => {
                let bw_usize = blk.bit_width as usize;
                let mask = (1u32 << bw_usize) - 1;
                for (i, out) in dst.iter_mut().enumerate() {
                    let bit_pos = i * bw_usize;
                    let byte_idx = bit_pos >> 3;
                    let bit_off = bit_pos & 7;
                    let mut word = slice[byte_idx] as u32;
                    if bit_off + bw_usize > 8 {
                        word |= (slice[byte_idx + 1] as u32) << 8;
                    }
                    *out = (word >> bit_off) & mask;
                }
            }
            8 => {
                for (i, out) in dst.iter_mut().enumerate() {
                    *out = slice[i] as u32;
                }
            }
            12 => {
                let pairs = blen / 2;
                for p in 0..pairs {
                    let b0 = slice[p * 3] as u32;
                    let b1 = slice[p * 3 + 1] as u32;
                    let b2 = slice[p * 3 + 2] as u32;
                    dst[p * 2] = b0 | ((b1 & 0x0F) << 8);
                    dst[p * 2 + 1] = (b1 >> 4) | (b2 << 4);
                }
                if blen & 1 == 1 {
                    let p = pairs;
                    dst[blen - 1] = (slice[p * 3] as u32) | (((slice[p * 3 + 1] & 0x0F) as u32) << 8);
                }
            }
            16 => {
                for (i, c) in slice.chunks_exact(2).enumerate() {
                    dst[i] = u16::from_le_bytes([c[0], c[1]]) as u32;
                }
            }
            32 => {
                for (i, c) in slice.chunks_exact(4).enumerate() {
                    dst[i] = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                }
            }
            _ => unreachable!(),
        }

        let ps = blk.patch_start as usize;
        let pe = ps + blk.patch_len as usize;
        for (&idx, &extra) in self.patch_idx[ps..pe].iter().zip(self.patch_extra[ps..pe].iter()) {
            dst[idx as usize] = dst[idx as usize].wrapping_add(extra);
        }

        if blk.is_sloped {
            let sq10 = blk.slope_q10 as i64;
            let base = blk.base as i64;
            for (i, out) in dst.iter_mut().enumerate() {
                let trend = base + ((sq10 * (i as i64)) >> 10);
                *out = (trend + (*out as i64)) as u32;
            }
        } else {
            let base = blk.base;
            for out in dst.iter_mut() {
                *out = out.wrapping_add(base);
            }
        }
    }
}

#[inline]
fn sum_u12_scalar(slice: &[u8]) -> u64 {
    let mut s = 0u64;
    for tri in slice.chunks_exact(3) {
        let b0 = tri[0] as u64;
        let b1 = tri[1] as u64;
        let b2 = tri[2] as u64;
        let u0 = b0 | ((b1 & 0x0F) << 8);
        let u1 = (b1 >> 4) | (b2 << 4);
        s += u0 + u1;
    }
    s
}

#[inline]
fn count_ge_u12_unpatched(slice: &[u8], blen: usize, rel_thr: u32) -> usize {
    let mut cnt = 0usize;
    let pairs = blen / 2;
    for p in 0..pairs {
        let b0 = slice[p * 3] as u32;
        let b1 = slice[p * 3 + 1] as u32;
        let b2 = slice[p * 3 + 2] as u32;
        if (b0 | ((b1 & 0x0F) << 8)) >= rel_thr {
            cnt += 1;
        }
        if ((b1 >> 4) | (b2 << 4)) >= rel_thr {
            cnt += 1;
        }
    }
    if blen & 1 == 1 {
        let p = pairs;
        let u0 = (slice[p * 3] as u32) | (((slice[p * 3 + 1] & 0x0F) as u32) << 8);
        if u0 >= rel_thr {
            cnt += 1;
        }
    }
    cnt
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sum_u8_avx2(slice: &[u8]) -> u64 {
    let zero = _mm256_setzero_si256();
    let mut acc = _mm256_setzero_si256();
    let mut i = 0usize;
    let ptr = slice.as_ptr();
    while i + 32 <= slice.len() {
        let v = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
        acc = _mm256_add_epi64(acc, _mm256_sad_epu8(v, zero));
        i += 32;
    }
    let mut lanes = [0u64; 4];
    _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc);
    let mut sum = lanes[0] + lanes[1] + lanes[2] + lanes[3];
    while i < slice.len() {
        sum += *ptr.add(i) as u64;
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sum_u4_avx2(slice: &[u8]) -> u64 {
    let mask = _mm256_set1_epi8(0x0F);
    let zero = _mm256_setzero_si256();
    let mut acc = _mm256_setzero_si256();
    let mut i = 0usize;
    let ptr = slice.as_ptr();
    while i + 32 <= slice.len() {
        let v = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
        let lo = _mm256_and_si256(v, mask);
        let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask);
        acc = _mm256_add_epi64(acc, _mm256_sad_epu8(_mm256_add_epi8(lo, hi), zero));
        i += 32;
    }
    let mut lanes = [0u64; 4];
    _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc);
    let mut sum = lanes[0] + lanes[1] + lanes[2] + lanes[3];
    while i < slice.len() {
        let b = *ptr.add(i);
        sum += ((b & 0x0F) + (b >> 4)) as u64;
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sum_u12_avx2(slice: &[u8]) -> u64 {
    // Algebraic byte-decomposition of 3-byte 12-bit pairs `(b0, b1, b2)`:
    // `u0 + u1 = b0 + 256*(b1 & 0x0F) + (b1 >> 4) + 16*b2` — zero bit-unpack needed!
    let mut s0 = 0u64;
    let mut s1_lo = 0u64;
    let mut s1_hi = 0u64;
    let mut s2 = 0u64;
    for tri in slice.chunks_exact(3) {
        s0 += tri[0] as u64;
        let b1 = tri[1];
        s1_lo += (b1 & 0x0F) as u64;
        s1_hi += (b1 >> 4) as u64;
        s2 += tri[2] as u64;
    }
    s0 + (s1_lo << 8) + s1_hi + (s2 << 4)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sum_u16_bytes_avx2(slice: &[u8]) -> u64 {
    let ones = _mm256_set1_epi16(1);
    let mut acc64 = _mm256_setzero_si256();
    let ptr = slice.as_ptr();
    let mut i = 0usize;
    while i + 32 <= slice.len() {
        let v = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
        // Zero-extend u16 pairs into u32 via unpack with 0 to avoid signed i16 sign-extension!
        let z = _mm256_setzero_si256();
        let lo32 = _mm256_unpacklo_epi16(v, z);
        let hi32 = _mm256_unpackhi_epi16(v, z);
        let sum32 = _mm256_add_epi32(lo32, hi32);
        let p0 = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(sum32));
        let p1 = _mm256_cvtepu32_epi64(_mm256_extracti128_si256(sum32, 1));
        acc64 = _mm256_add_epi64(acc64, _mm256_add_epi64(p0, p1));
        i += 32;
    }
    let _ = ones;
    let mut lanes = [0u64; 4];
    _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc64);
    let mut sum = lanes[0] + lanes[1] + lanes[2] + lanes[3];
    while i + 2 <= slice.len() {
        sum += u16::from_le_bytes([*ptr.add(i), *ptr.add(i + 1)]) as u64;
        i += 2;
    }
    sum
}

// ============================================================================
// Strict `W^X` (`PAGE_READWRITE -> PAGE_EXECUTE_READ`) Executable Page Buffer
// ============================================================================

pub const WX_PAGE_READWRITE: u32 = 0x04;
pub const WX_PAGE_EXECUTE_READ: u32 = 0x20;
pub const WX_FORBIDDEN_RWX: u32 = 0x40;

#[cfg(windows)]
extern "system" {
    fn VirtualAlloc(
        lp_address: *mut c_void,
        dw_size: usize,
        fl_allocation_type: u32,
        fl_protect: u32,
    ) -> *mut c_void;
    fn VirtualProtect(
        lp_address: *mut c_void,
        dw_size: usize,
        fl_new_protect: u32,
        lpfl_old_protect: *mut u32,
    ) -> i32;
    fn VirtualFree(lp_address: *mut c_void, dw_size: usize, dw_free_type: u32) -> i32;
    fn FlushInstructionCache(
        h_process: *mut c_void,
        lp_base_address: *const c_void,
        dw_size: usize,
    ) -> i32;
    fn GetCurrentProcess() -> *mut c_void;
}

#[cfg(unix)]
extern "C" {
    fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: isize,
    ) -> *mut c_void;
    fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
}

pub struct SealedWxPage {
    ptr: *mut u8,
    #[cfg_attr(windows, allow(dead_code))]
    size: usize,
    sum_off: usize,
    cnt_off: usize,
    protect_flags: u32,
}

// SAFETY: Once sealed to `PAGE_EXECUTE_READ` (`PROT_READ | PROT_EXEC`), the machine-code page is
// completely immutable for its entire lifetime until `Drop`.
unsafe impl Send for SealedWxPage {}
unsafe impl Sync for SealedWxPage {}

impl Drop for SealedWxPage {
    fn drop(&mut self) {
        if self.ptr.is_null() {
            return;
        }
        #[cfg(windows)]
        unsafe {
            const MEM_RELEASE: u32 = 0x8000;
            let _ = VirtualFree(self.ptr as *mut c_void, 0, MEM_RELEASE);
        }
        #[cfg(unix)]
        unsafe {
            let _ = munmap(self.ptr as *mut c_void, self.size);
        }
        self.ptr = null_mut();
    }
}

/// Verified x86-64 AVX2 machine code for `extern "win64" fn(ptr: *const u16, len: usize) -> u64`.
const AVX2_SUM_U16_CODE: &[u8] = &[
    0x31, 0xC0, // xor eax, eax
    0xC5, 0xFD, 0xEF, 0xC0, // vpxor ymm0, ymm0, ymm0
    0x48, 0x83, 0xFA, 0x08, // cmp rdx, 8
    0x72, 0x21, // jb +33 (to hsum)
    // loop_top (31 bytes + 2 byte jae = 33 bytes):
    0xC4, 0xE2, 0x7D, 0x34, 0x09, // vpmovzxwq ymm1, qword ptr [rcx]
    0xC4, 0xE2, 0x7D, 0x34, 0x51, 0x08, // vpmovzxwq ymm2, qword ptr [rcx + 8]
    0xC5, 0xF5, 0xD4, 0xCA, // vpaddq ymm1, ymm1, ymm2
    0xC5, 0xFD, 0xD4, 0xC1, // vpaddq ymm0, ymm0, ymm1
    0x48, 0x83, 0xC1, 0x10, // add rcx, 16
    0x48, 0x83, 0xEA, 0x08, // sub rdx, 8
    0x48, 0x83, 0xFA, 0x08, // cmp rdx, 8
    0x73, 0xDF, // jae -33 (to loop_top)
    // hsum:
    0xC4, 0xE3, 0x7D, 0x39, 0xC1, 0x01, // vextracti128 xmm1, ymm0, 1
    0xC5, 0xF9, 0xD4, 0xC1, // vpaddq xmm0, xmm0, xmm1
    0xC5, 0xF1, 0x73, 0xD8, 0x08, // vpsrldq xmm1, xmm0, 8
    0xC5, 0xF9, 0xD4, 0xC1, // vpaddq xmm0, xmm0, xmm1
    0xC4, 0xE1, 0xF9, 0x7E, 0xC0, // vmovq rax, xmm0
    0x48, 0x85, 0xD2, // test rdx, rdx
    0x74, 0x10, // jz +16 (to done)
    // tail_loop (16 bytes):
    0x44, 0x0F, 0xB7, 0x01, // movzx r8d, word ptr [rcx]
    0x4C, 0x01, 0xC0, // add rax, r8
    0x48, 0x83, 0xC1, 0x02, // add rcx, 2
    0x48, 0xFF, 0xCA, // dec rdx
    0x75, 0xF0, // jnz -16 (to tail_loop)
    // done:
    0xC5, 0xF8, 0x77, // vzeroupper
    0xC3, // ret
];

/// Verified x86-64 AVX2 + POPCNT machine code for
/// `extern "win64" fn(ptr: *const u16, len: usize, rel_thr: u32) -> u64`.
const AVX2_COUNT_GE_U16_CODE: &[u8] = &[
    0xC4, 0xC1, 0x79, 0x6E, 0xD0, // vmovd xmm2, r8d
    0xC4, 0xE2, 0x7D, 0x79, 0xD2, // vpbroadcastw ymm2, xmm2
    0x31, 0xC0, // xor eax, eax
    0x48, 0x83, 0xFA, 0x10, // cmp rdx, 16
    0x72, 0x2A, // jb +42 (to tail_check)
    // simd_loop (40 bytes + 2 byte jae = 42 bytes):
    0xC5, 0xFE, 0x6F, 0x01, // vmovdqu ymm0, ymmword ptr [rcx]
    0xC4, 0xE2, 0x7D, 0x3E, 0xCA, // vpmaxuw ymm1, ymm0, ymm2
    0xC5, 0xF5, 0x75, 0xC8, // vpcmpeqw ymm1, ymm1, ymm0
    0xC5, 0x7D, 0xD7, 0xC9, // vpmovmskb r9d, ymm1
    0xF3, 0x45, 0x0F, 0xB8, 0xC9, // popcnt r9d, r9d
    0x41, 0xD1, 0xE9, // shr r9d, 1
    0x4C, 0x01, 0xC8, // add rax, r9
    0x48, 0x83, 0xC1, 0x20, // add rcx, 32
    0x48, 0x83, 0xEA, 0x10, // sub rdx, 16
    0x48, 0x83, 0xFA, 0x10, // cmp rdx, 16
    0x73, 0xD6, // jae -42 (to simd_loop)
    // tail_check:
    0x48, 0x85, 0xD2, // test rdx, rdx
    0x74, 0x1B, // jz +27 (to done)
    // tail_loop (27 bytes):
    0x44, 0x0F, 0xB7, 0x09, // movzx r9d, word ptr [rcx]
    0x45, 0x39, 0xC1, // cmp r9d, r8d
    0x41, 0x0F, 0x93, 0xC1, // setae r9b
    0x45, 0x0F, 0xB6, 0xC9, // movzx r9d, r9b
    0x4C, 0x01, 0xC8, // add rax, r9
    0x48, 0x83, 0xC1, 0x02, // add rcx, 2
    0x48, 0xFF, 0xCA, // dec rdx
    0x75, 0xE5, // jnz -27 (to tail_loop)
    // done:
    0xC5, 0xF8, 0x77, // vzeroupper
    0xC3, // ret
];

impl SealedWxPage {
    fn compile_avx2() -> Option<Self> {
        if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("popcnt")) {
            return None;
        }
        let alloc_size = 4096usize;
        let cnt_off = 128usize; // 64-byte cache-line aligned entry point

        #[cfg(windows)]
        unsafe {
            const MEM_COMMIT_RESERVE: u32 = 0x1000 | 0x2000;
            let raw = VirtualAlloc(null_mut(), alloc_size, MEM_COMMIT_RESERVE, WX_PAGE_READWRITE);
            if raw.is_null() {
                return None;
            }
            let ptr = raw as *mut u8;
            core::ptr::write_bytes(ptr, 0xCC, alloc_size); // INT3 trap padding
            core::ptr::copy_nonoverlapping(AVX2_SUM_U16_CODE.as_ptr(), ptr, AVX2_SUM_U16_CODE.len());
            core::ptr::copy_nonoverlapping(
                AVX2_COUNT_GE_U16_CODE.as_ptr(),
                ptr.add(cnt_off),
                AVX2_COUNT_GE_U16_CODE.len(),
            );

            let mut old_prot = 0u32;
            if VirtualProtect(raw, alloc_size, WX_PAGE_EXECUTE_READ, &mut old_prot) == 0 {
                let _ = VirtualFree(raw, 0, 0x8000);
                return None;
            }
            let _ = FlushInstructionCache(GetCurrentProcess(), raw as *const c_void, alloc_size);
            Some(Self {
                ptr,
                size: alloc_size,
                sum_off: 0,
                cnt_off,
                protect_flags: WX_PAGE_EXECUTE_READ,
            })
        }

        #[cfg(unix)]
        unsafe {
            const PROT_READ: i32 = 0x1;
            const PROT_WRITE: i32 = 0x2;
            const PROT_EXEC: i32 = 0x4;
            #[cfg(target_os = "macos")]
            const MAP_ANON_PRIV: i32 = 0x0002 | 0x1000;
            #[cfg(not(target_os = "macos"))]
            const MAP_ANON_PRIV: i32 = 0x0002 | 0x0020;

            let raw = mmap(
                null_mut(),
                alloc_size,
                PROT_READ | PROT_WRITE,
                MAP_ANON_PRIV,
                -1,
                0,
            );
            if raw.is_null() || (raw as isize) == -1 {
                return None;
            }
            let ptr = raw as *mut u8;
            core::ptr::write_bytes(ptr, 0xCC, alloc_size);
            core::ptr::copy_nonoverlapping(AVX2_SUM_U16_CODE.as_ptr(), ptr, AVX2_SUM_U16_CODE.len());
            core::ptr::copy_nonoverlapping(
                AVX2_COUNT_GE_U16_CODE.as_ptr(),
                ptr.add(cnt_off),
                AVX2_COUNT_GE_U16_CODE.len(),
            );
            if mprotect(raw, alloc_size, PROT_READ | PROT_EXEC) != 0 {
                let _ = munmap(raw, alloc_size);
                return None;
            }
            Some(Self {
                ptr,
                size: alloc_size,
                sum_off: 0,
                cnt_off,
                protect_flags: WX_PAGE_EXECUTE_READ,
            })
        }
    }

    #[inline]
    unsafe fn call_sum(&self, ptr: *const u16, len: usize) -> u64 {
        let f: unsafe extern "win64" fn(*const u16, usize) -> u64 =
            core::mem::transmute(self.ptr.add(self.sum_off));
        f(ptr, len)
    }

    #[inline]
    unsafe fn call_count_ge(&self, ptr: *const u16, len: usize, rel_thr: u32) -> u64 {
        let f: unsafe extern "win64" fn(*const u16, usize, u32) -> u64 =
            core::mem::transmute(self.ptr.add(self.cnt_off));
        f(ptr, len, rel_thr)
    }
}

/// Shared `W^X` machine-code page + FoR `u16` + sparse-outlier segment for [`CodecVariant::WxJitFused`].
pub struct WxJitFusedSegment {
    base: u32,
    min_val: u32,
    max_val: u32,
    deltas_u16: Vec<u16>,
    outlier_idx: Vec<u32>,
    outlier_extra: Vec<u32>,
    jit_page: Option<std::sync::Arc<SealedWxPage>>,
}

impl WxJitFusedSegment {
    pub fn compile_shared_wx() -> Option<std::sync::Arc<SealedWxPage>> {
        SealedWxPage::compile_avx2().map(std::sync::Arc::new)
    }

    pub(crate) fn from_slice_with_wx(
        data: &[u32],
        jit_page: Option<std::sync::Arc<SealedWxPage>>,
    ) -> Self {
        let mut min_val = u32::MAX;
        let mut max_val = 0u32;
        for &v in data {
            if v < min_val {
                min_val = v;
            }
            if v > max_val {
                max_val = v;
            }
        }
        if data.is_empty() {
            min_val = 0;
        }
        let mut deltas_u16 = Vec::with_capacity(data.len());
        let mut outlier_idx = Vec::new();
        let mut outlier_extra = Vec::new();
        for (i, &v) in data.iter().enumerate() {
            let d = v - min_val;
            if d > 65_535 {
                deltas_u16.push(65_535);
                outlier_idx.push(i as u32);
                outlier_extra.push(d - 65_535);
            } else {
                deltas_u16.push(d as u16);
            }
        }
        Self {
            base: min_val,
            min_val,
            max_val,
            deltas_u16,
            outlier_idx,
            outlier_extra,
            jit_page,
        }
    }

    #[inline]
    pub fn wx_protect_flags(&self) -> u32 {
        self.jit_page
            .as_ref()
            .map(|p| p.protect_flags)
            .unwrap_or(0)
    }

    pub fn compressed_bytes(&self) -> usize {
        16 + self.deltas_u16.len() * 2 + (self.outlier_idx.len() + self.outlier_extra.len()) * 4
    }

    pub fn sum_u64(&self) -> u64 {
        let n = self.deltas_u16.len();
        if n == 0 {
            return 0;
        }
        let delta_sum = if let Some(ref jit) = self.jit_page {
            // SAFETY: `jit` points to a sealed `PAGE_EXECUTE_READ` page and `deltas_u16` is valid for `n` u16s.
            unsafe { jit.call_sum(self.deltas_u16.as_ptr(), n) }
        } else {
            self.deltas_u16.iter().map(|&d| d as u64).sum()
        };
        let extra_sum: u64 = self.outlier_extra.iter().map(|&e| e as u64).sum();
        (self.base as u64)
            .wrapping_mul(n as u64)
            .wrapping_add(delta_sum)
            .wrapping_add(extra_sum)
    }

    pub fn count_ge(&self, threshold: u32) -> usize {
        let n = self.deltas_u16.len();
        if n == 0 || self.max_val < threshold {
            return 0;
        }
        if self.min_val >= threshold {
            return n;
        }
        let rel_thr = threshold - self.base;
        if rel_thr <= 65_535 {
            // Note: patched outliers have `deltas_u16[i] == 65_535 >= rel_thr`, so they are already
            // counted exactly once without even touching `outlier_extra`!
            if let Some(ref jit) = self.jit_page {
                // SAFETY: `jit` is a sealed `PAGE_EXECUTE_READ` kernel and `rel_thr <= 65_535`.
                unsafe { jit.call_count_ge(self.deltas_u16.as_ptr(), n, rel_thr) as usize }
            } else {
                let t16 = rel_thr as u16;
                self.deltas_u16.iter().filter(|&&d| d >= t16).count()
            }
        } else {
            // Only patched outliers (> 65_535) can satisfy `rel_thr > 65_535`!
            let extra_needed = rel_thr - 65_535;
            self.outlier_extra
                .iter()
                .filter(|&&e| e >= extra_needed)
                .count()
        }
    }
}

// ============================================================================
// Dynamic Zero-Link Heterogeneous Accelerator Probe (OpenCL UMA-iGPU / dGPU)
// ============================================================================

/// Discovered heterogeneous accelerator topology for `(CPU-SIMD, UMA-iGPU, Discrete-dGPU)` routing.
#[derive(Debug, Clone, PartialEq)]
pub struct HeteroTopologyInfo {
    pub has_uma_igpu: bool,
    pub uma_igpu_name: String,
    pub uma_igpu_compute_units: u32,
    pub uma_igpu_est_bw_gb_s: f64,
    pub uma_igpu_active_watts: f64,
    pub has_discrete_dgpu: bool,
    pub discrete_dgpu_name: String,
    pub discrete_dgpu_compute_units: u32,
    pub discrete_dgpu_vram_bw_gb_s: f64,
    pub discrete_dgpu_pcie_bw_gb_s: f64,
    pub discrete_dgpu_active_watts: f64,
    pub opencl_live_probed: bool,
}

impl Default for HeteroTopologyInfo {
    fn default() -> Self {
        Self {
            has_uma_igpu: true,
            uma_igpu_name: "UMA-iGPU (SVM Shared DDR4)".to_string(),
            uma_igpu_compute_units: 24,
            uma_igpu_est_bw_gb_s: 21.5,
            uma_igpu_active_watts: 4.8,
            has_discrete_dgpu: true,
            discrete_dgpu_name: "Discrete-dGPU (PCIe GDDR)".to_string(),
            discrete_dgpu_compute_units: 8,
            discrete_dgpu_vram_bw_gb_s: 42.0,
            discrete_dgpu_pcie_bw_gb_s: 3.4,
            discrete_dgpu_active_watts: 15.5,
            opencl_live_probed: false,
        }
    }
}

#[cfg(windows)]
extern "system" {
    fn LoadLibraryA(lp_lib_file_name: *const u8) -> *mut c_void;
    fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const u8) -> *mut c_void;
    fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
}

#[cfg(unix)]
extern "C" {
    fn dlopen(filename: *const u8, flags: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const u8) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> i32;
}

struct DynLib {
    handle: *mut c_void,
}

impl DynLib {
    unsafe fn open_any(candidates: &[&[u8]]) -> Option<Self> {
        for &name in candidates {
            #[cfg(windows)]
            let h = LoadLibraryA(name.as_ptr());
            #[cfg(unix)]
            let h = dlopen(name.as_ptr(), 0x0001); // RTLD_LAZY
            #[cfg(not(any(windows, unix)))]
            let h: *mut c_void = null_mut();
            if !h.is_null() {
                return Some(Self { handle: h });
            }
        }
        None
    }

    unsafe fn sym(&self, symbol: &[u8]) -> *mut c_void {
        #[cfg(windows)]
        {
            GetProcAddress(self.handle, symbol.as_ptr())
        }
        #[cfg(unix)]
        {
            dlsym(self.handle, symbol.as_ptr())
        }
        #[cfg(not(any(windows, unix)))]
        {
            let _ = symbol;
            null_mut()
        }
    }
}

impl Drop for DynLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                #[cfg(windows)]
                {
                    let _ = FreeLibrary(self.handle);
                }
                #[cfg(unix)]
                {
                    let _ = dlclose(self.handle);
                }
            }
        }
    }
}

fn apply_discovered_gpu(
    info: &mut HeteroTopologyInfo,
    found_uma: &mut bool,
    found_dgpu: &mut bool,
    host_unified: bool,
    cus: u32,
    dev_name: String,
) {
    // Check `host_unified` FIRST (preventing integrated APU misclassification as PCIe dGPU!).
    if host_unified {
        if !*found_uma {
            *found_uma = true;
            info.uma_igpu_name = dev_name;
            info.uma_igpu_compute_units = cus.max(8);
            info.uma_igpu_est_bw_gb_s = (16.0 + (cus.min(64) as f64) * 0.25).min(48.0);
            info.uma_igpu_active_watts = (3.5 + (cus.min(64) as f64) * 0.08).min(15.0);
        }
    } else if !*found_dgpu {
        *found_dgpu = true;
        info.discrete_dgpu_name = dev_name;
        info.discrete_dgpu_compute_units = cus.max(4);
        info.discrete_dgpu_vram_bw_gb_s = (24.0 + (cus.min(128) as f64) * 4.8).min(600.0);
        info.discrete_dgpu_pcie_bw_gb_s = if cus >= 20 { 11.5 } else { 3.4 };
        info.discrete_dgpu_active_watts = (11.0 + (cus.min(128) as f64) * 1.35).min(250.0);
    }
}

/// Probes live OpenCL (`OpenCL.dll` / `libOpenCL.so.1`) and CUDA Driver (`nvcuda.dll` / `libcuda.so.1`)
/// platforms/devices without any compile-time SDK or `.lib` dependency, accurately distinguishing
/// `UMA-iGPU` (`CL_DEVICE_HOST_UNIFIED_MEMORY == CL_TRUE` / `CU_DEVICE_ATTRIBUTE_INTEGRATED != 0`)
/// from `Discrete-dGPU` (`CL_FALSE` / `0`), falling back cleanly to calibrated defaults if absent.
pub fn detect_hetero_accelerators() -> HeteroTopologyInfo {
    let mut info = HeteroTopologyInfo::default();
    let mut found_uma = false;
    let mut found_dgpu = false;

    // 1. OpenCL ICD runtime probe (Windows `OpenCL.dll` + Unix `libOpenCL.so.1` / `libOpenCL.so`):
    unsafe {
        #[cfg(windows)]
        let ocl_libs: &[&[u8]] = &[b"OpenCL.dll\0"];
        #[cfg(not(windows))]
        let ocl_libs: &[&[u8]] = &[b"libOpenCL.so.1\0", b"libOpenCL.so\0"];

        if let Some(lib) = DynLib::open_any(ocl_libs) {
            #[cfg(windows)]
            type ClGetPlatformIDs =
                unsafe extern "system" fn(u32, *mut *mut c_void, *mut u32) -> i32;
            #[cfg(not(windows))]
            type ClGetPlatformIDs =
                unsafe extern "C" fn(u32, *mut *mut c_void, *mut u32) -> i32;

            #[cfg(windows)]
            type ClGetDeviceIDs = unsafe extern "system" fn(
                *mut c_void,
                u64,
                u32,
                *mut *mut c_void,
                *mut u32,
            ) -> i32;
            #[cfg(not(windows))]
            type ClGetDeviceIDs =
                unsafe extern "C" fn(*mut c_void, u64, u32, *mut *mut c_void, *mut u32) -> i32;

            #[cfg(windows)]
            type ClGetDeviceInfo = unsafe extern "system" fn(
                *mut c_void,
                u32,
                usize,
                *mut c_void,
                *mut usize,
            ) -> i32;
            #[cfg(not(windows))]
            type ClGetDeviceInfo =
                unsafe extern "C" fn(*mut c_void, u32, usize, *mut c_void, *mut usize) -> i32;

            let p_plat = lib.sym(b"clGetPlatformIDs\0");
            let p_dev = lib.sym(b"clGetDeviceIDs\0");
            let p_inf = lib.sym(b"clGetDeviceInfo\0");
            if !p_plat.is_null() && !p_dev.is_null() && !p_inf.is_null() {
                let cl_get_platforms: ClGetPlatformIDs = core::mem::transmute(p_plat);
                let cl_get_devices: ClGetDeviceIDs = core::mem::transmute(p_dev);
                let cl_get_info: ClGetDeviceInfo = core::mem::transmute(p_inf);

                const CL_DEVICE_TYPE_GPU: u64 = 4;
                const CL_DEVICE_MAX_COMPUTE_UNITS: u32 = 0x1002;
                const CL_DEVICE_NAME: u32 = 0x102B;
                const CL_DEVICE_HOST_UNIFIED_MEMORY: u32 = 0x1035;

                let mut num_plats = 0u32;
                if cl_get_platforms(0, null_mut(), &mut num_plats) == 0 && num_plats > 0 {
                    let mut plats = vec![null_mut(); num_plats.min(8) as usize];
                    if cl_get_platforms(plats.len() as u32, plats.as_mut_ptr(), &mut num_plats) == 0
                    {
                        for &plat in &plats[..(num_plats as usize).min(plats.len())] {
                            let mut num_devs = 0u32;
                            if cl_get_devices(plat, CL_DEVICE_TYPE_GPU, 0, null_mut(), &mut num_devs)
                                != 0
                                || num_devs == 0
                            {
                                continue;
                            }
                            let mut devs = vec![null_mut(); num_devs.min(8) as usize];
                            if cl_get_devices(
                                plat,
                                CL_DEVICE_TYPE_GPU,
                                devs.len() as u32,
                                devs.as_mut_ptr(),
                                &mut num_devs,
                            ) != 0
                            {
                                continue;
                            }
                            for &dev in &devs[..(num_devs as usize).min(devs.len())] {
                                let mut host_unified: u32 = 0;
                                let _ = cl_get_info(
                                    dev,
                                    CL_DEVICE_HOST_UNIFIED_MEMORY,
                                    4,
                                    (&mut host_unified as *mut u32).cast(),
                                    null_mut(),
                                );
                                let mut cus: u32 = 0;
                                let _ = cl_get_info(
                                    dev,
                                    CL_DEVICE_MAX_COMPUTE_UNITS,
                                    4,
                                    (&mut cus as *mut u32).cast(),
                                    null_mut(),
                                );
                                let mut name_buf = [0u8; 128];
                                let mut name_len = 0usize;
                                let _ = cl_get_info(
                                    dev,
                                    CL_DEVICE_NAME,
                                    name_buf.len() - 1,
                                    name_buf.as_mut_ptr().cast(),
                                    &mut name_len,
                                );
                                let end = name_buf
                                    .iter()
                                    .position(|&b| b == 0)
                                    .unwrap_or(name_len.min(name_buf.len() - 1));
                                let dev_name =
                                    String::from_utf8_lossy(&name_buf[..end]).trim().to_string();
                                apply_discovered_gpu(
                                    &mut info,
                                    &mut found_uma,
                                    &mut found_dgpu,
                                    host_unified != 0,
                                    cus,
                                    dev_name,
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. CUDA Driver API fallback (`nvcuda.dll` on Windows / `libcuda.so.1` on Linux) when discrete/UMA GPUs remain undiscovered:
    if !found_dgpu || !found_uma {
        unsafe {
            #[cfg(windows)]
            let cuda_libs: &[&[u8]] = &[b"nvcuda.dll\0"];
            #[cfg(not(windows))]
            let cuda_libs: &[&[u8]] = &[b"libcuda.so.1\0", b"libcuda.so\0"];

            if let Some(lib) = DynLib::open_any(cuda_libs) {
                #[cfg(windows)]
                type CuInit = unsafe extern "system" fn(u32) -> i32;
                #[cfg(not(windows))]
                type CuInit = unsafe extern "C" fn(u32) -> i32;

                #[cfg(windows)]
                type CuDeviceGetCount = unsafe extern "system" fn(*mut i32) -> i32;
                #[cfg(not(windows))]
                type CuDeviceGetCount = unsafe extern "C" fn(*mut i32) -> i32;

                #[cfg(windows)]
                type CuDeviceGet = unsafe extern "system" fn(*mut i32, i32) -> i32;
                #[cfg(not(windows))]
                type CuDeviceGet = unsafe extern "C" fn(*mut i32, i32) -> i32;

                #[cfg(windows)]
                type CuDeviceGetName = unsafe extern "system" fn(*mut u8, i32, i32) -> i32;
                #[cfg(not(windows))]
                type CuDeviceGetName = unsafe extern "C" fn(*mut u8, i32, i32) -> i32;

                #[cfg(windows)]
                type CuDeviceGetAttribute =
                    unsafe extern "system" fn(*mut i32, i32, i32) -> i32;
                #[cfg(not(windows))]
                type CuDeviceGetAttribute = unsafe extern "C" fn(*mut i32, i32, i32) -> i32;

                let p_init = lib.sym(b"cuInit\0");
                let p_cnt = lib.sym(b"cuDeviceGetCount\0");
                let p_get = lib.sym(b"cuDeviceGet\0");
                let p_name = lib.sym(b"cuDeviceGetName\0");
                let p_attr = lib.sym(b"cuDeviceGetAttribute\0");
                if !p_init.is_null()
                    && !p_cnt.is_null()
                    && !p_get.is_null()
                    && !p_name.is_null()
                    && !p_attr.is_null()
                {
                    let cu_init: CuInit = core::mem::transmute(p_init);
                    let cu_cnt: CuDeviceGetCount = core::mem::transmute(p_cnt);
                    let cu_get: CuDeviceGet = core::mem::transmute(p_get);
                    let cu_name: CuDeviceGetName = core::mem::transmute(p_name);
                    let cu_attr: CuDeviceGetAttribute = core::mem::transmute(p_attr);

                    const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: i32 = 16;
                    const CU_DEVICE_ATTRIBUTE_INTEGRATED: i32 = 18;

                    let mut dev_count = 0i32;
                    if cu_init(0) == 0 && cu_cnt(&mut dev_count) == 0 && dev_count > 0 {
                        for ordinal in 0..dev_count.min(8) {
                            let mut cu_dev = 0i32;
                            if cu_get(&mut cu_dev, ordinal) != 0 {
                                continue;
                            }
                            let mut sms = 0i32;
                            let _ = cu_attr(
                                &mut sms,
                                CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                                cu_dev,
                            );
                            let mut integrated = 0i32;
                            let _ =
                                cu_attr(&mut integrated, CU_DEVICE_ATTRIBUTE_INTEGRATED, cu_dev);
                            let mut name_buf = [0u8; 128];
                            let _ =
                                cu_name(name_buf.as_mut_ptr(), (name_buf.len() - 1) as i32, cu_dev);
                            let end = name_buf
                                .iter()
                                .position(|&b| b == 0)
                                .unwrap_or(name_buf.len() - 1);
                            let dev_name =
                                String::from_utf8_lossy(&name_buf[..end]).trim().to_string();
                            apply_discovered_gpu(
                                &mut info,
                                &mut found_uma,
                                &mut found_dgpu,
                                integrated != 0,
                                sms.max(1) as u32,
                                dev_name,
                            );
                        }
                    }
                }
            }
        }
    }

    if found_uma || found_dgpu {
        info.has_uma_igpu = found_uma;
        info.has_discrete_dgpu = found_dgpu;
        info.opencl_live_probed = true;
    }

    info
}
