// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! `VortexCascadeColumn`: Vortex-Inspired Per-1024-Chunk Adaptive Cascading Encoding Tree.
//!
//! For each 1024-element chunk, evaluates exact compressed byte cost across 4 physical encodings
//! and materializes the minimum-footprint compressed node:
//! 1. [`CascadeNode::Constant`]: Single-value constant run (`O(1)` `sum_u64` & `count_ge`).
//! 2. [`CascadeNode::RunEnd`]: Run-End Encoded `(ends: Vec<u16>, vals: Vec<u32>)` executing
//!    run-length-weighted `sum_u64` and `count_ge` directly on compressed runs without expansion.
//! 3. [`CascadeNode::Dict8BitPack`]: Order-preserving sorted dictionary (`<= 256` distinct values)
//!    + 8-lane transposed bit-packed codes (`1..=8` bits/code). `count_ge` binary-searches the
//!    sorted dictionary ONCE (`O(log D)`) and filters bit-packed codes directly via AVX2; `sum_u64`
//!    executes AVX2 in-lane code unpacking + L1d `vpgatherdd` (`_mm256_i32gather_epi32`).
//! 4. [`CascadeNode::ForBitPackPatch`]: Frame-of-Reference + 8-lane transposed Bit-Packing +
//!    sparse PFOR patches (`(u16, u32)`), executing in-register AVX2 `sum_u64` and `count_ge`.

use crate::fastlanes::{
    choose_optimal_pfor_width_1024, count_ge_1024_8lane_scalar, get_1024_8lane, pack_1024_8lane,
    sum_1024_8lane_scalar, FL_BLOCK_LEN,
};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::fastlanes::{
    unpack_count_ge_1024_avx2, unpack_gather_dict_sum_1024_avx2, unpack_sum_1024_avx2,
};

pub const VORTEX_CHUNK_LEN: usize = FL_BLOCK_LEN;

/// Summary of adaptive chunk node selections across a [`VortexCascadeColumn`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CascadeEncodingCounts {
    pub constant_chunks: usize,
    pub run_end_chunks: usize,
    pub dict_chunks: usize,
    pub for_bitpack_chunks: usize,
}

/// Compressed 1024-element physical node inside [`VortexCascadeColumn`].
#[derive(Debug, Clone)]
pub enum CascadeNode {
    Constant {
        val: u32,
        len: u16,
    },
    RunEnd {
        ends: Vec<u16>,
        vals: Vec<u32>,
        min_val: u32,
        max_val: u32,
    },
    Dict8BitPack {
        /// Strictly sorted ascending distinct `u32` dictionary (`2..=256` entries).
        dict: Vec<u32>,
        code_width: u8,
        packed_codes: Vec<u8>,
        len: u16,
    },
    ForBitPackPatch {
        base: u32,
        max_delta: u32,
        bit_width: u8,
        len: u16,
        packed: Vec<u8>,
        patch_idx: Vec<u16>,
        patch_deltas: Vec<u32>,
    },
}

impl CascadeNode {
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            CascadeNode::Constant { len, .. } => *len as usize,
            CascadeNode::RunEnd { ends, .. } => *ends.last().unwrap_or(&0) as usize,
            CascadeNode::Dict8BitPack { len, .. } => *len as usize,
            CascadeNode::ForBitPackPatch { len, .. } => *len as usize,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn compressed_bytes(&self) -> usize {
        match self {
            CascadeNode::Constant { .. } => 8,
            CascadeNode::RunEnd { ends, vals, .. } => {
                12 + ends.len() * std::mem::size_of::<u16>() + vals.len() * std::mem::size_of::<u32>()
            }
            CascadeNode::Dict8BitPack {
                dict, packed_codes, ..
            } => 8 + dict.len() * std::mem::size_of::<u32>() + packed_codes.len(),
            CascadeNode::ForBitPackPatch {
                packed,
                patch_idx,
                patch_deltas,
                ..
            } => {
                16 + packed.len()
                    + patch_idx.len() * std::mem::size_of::<u16>()
                    + patch_deltas.len() * std::mem::size_of::<u32>()
            }
        }
    }

    #[inline]
    pub fn get(&self, in_chunk: usize) -> u32 {
        match self {
            CascadeNode::Constant { val, .. } => *val,
            CascadeNode::RunEnd { ends, vals, .. } => {
                let r = ends.partition_point(|&e| (e as usize) <= in_chunk);
                vals[r]
            }
            CascadeNode::Dict8BitPack {
                dict,
                code_width,
                packed_codes,
                ..
            } => {
                let code = get_1024_8lane(packed_codes, *code_width, in_chunk) as usize;
                dict[code]
            }
            CascadeNode::ForBitPackPatch {
                base,
                bit_width,
                packed,
                patch_idx,
                patch_deltas,
                ..
            } => {
                if !patch_idx.is_empty() {
                    if let Ok(pos) = patch_idx.binary_search(&(in_chunk as u16)) {
                        return *base + patch_deltas[pos];
                    }
                }
                if *bit_width == 0 {
                    *base
                } else {
                    *base + get_1024_8lane(packed, *bit_width, in_chunk)
                }
            }
        }
    }
}

/// Adaptive cascading compressed column.
#[derive(Debug, Clone)]
pub struct VortexCascadeColumn {
    len: usize,
    chunks: Vec<CascadeNode>,
}

impl VortexCascadeColumn {
    /// Compresses `data` into 1024-tuple cascading chunks (`Constant`, `RunEnd`, `Dict8BitPack`,
    /// or `ForBitPackPatch`).
    pub fn from_slice(data: &[u32]) -> Self {
        if data.is_empty() {
            return Self {
                len: 0,
                chunks: Vec::new(),
            };
        }

        let num_chunks = data.len().div_ceil(VORTEX_CHUNK_LEN);
        let mut chunks = Vec::with_capacity(num_chunks);
        let mut pack_buf = [0u32; VORTEX_CHUNK_LEN];

        for chunk in data.chunks(VORTEX_CHUNK_LEN) {
            let clen = chunk.len() as u16;
            let mut min_v = chunk[0];
            let mut max_v = chunk[0];
            let mut run_count = 1usize;
            let mut prev = chunk[0];

            for &v in &chunk[1..] {
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
                if v != prev {
                    run_count += 1;
                    prev = v;
                }
            }

            // 1. ConstantRun wins unconditionally whenever min == max.
            if min_v == max_v {
                chunks.push(CascadeNode::Constant {
                    val: min_v,
                    len: clen,
                });
                continue;
            }

            // 2. Cost of Run-End Encoding (REE)
            let ree_cost = 12 + run_count * 6;

            // 3. Cost of Dict8 + BitPackCodes (probe distinct values up to 256)
            let mut distinct = Vec::with_capacity(64);
            let mut dict_eligible = true;
            for &v in chunk {
                if let Err(pos) = distinct.binary_search(&v) {
                    if distinct.len() == 256 {
                        dict_eligible = false;
                        break;
                    }
                    distinct.insert(pos, v);
                }
            }
            let (dict_cost, code_width) = if dict_eligible {
                let max_code = (distinct.len() - 1) as u32;
                let cw = (32 - max_code.leading_zeros()) as u8; // 1..=8 since distinct.len() >= 2
                let cost = 8 + distinct.len() * 4 + 128 * (cw as usize);
                (cost, cw)
            } else {
                (usize::MAX, 0)
            };

            // 4. Cost of FoR + BitPack + SparsePatches
            let (base, max_delta, for_bw) = choose_optimal_pfor_width_1024(chunk);
            let limit: u64 = if for_bw == 32 {
                (u32::MAX as u64) + 1
            } else if for_bw == 0 {
                1
            } else {
                1u64 << for_bw
            };
            let for_exc_cnt = chunk
                .iter()
                .filter(|&&v| ((v - base) as u64) >= limit)
                .count();
            let for_cost = 16 + 128 * (for_bw as usize) + 6 * for_exc_cnt;

            // Pick minimum physical byte representation!
            if ree_cost <= dict_cost && ree_cost <= for_cost {
                let mut ends = Vec::with_capacity(run_count);
                let mut vals = Vec::with_capacity(run_count);
                let mut cur = chunk[0];
                for (idx, &v) in chunk.iter().enumerate().skip(1) {
                    if v != cur {
                        ends.push(idx as u16);
                        vals.push(cur);
                        cur = v;
                    }
                }
                ends.push(clen);
                vals.push(cur);
                chunks.push(CascadeNode::RunEnd {
                    ends,
                    vals,
                    min_val: min_v,
                    max_val: max_v,
                });
            } else if dict_cost <= for_cost {
                // Tail slots `chunk.len()..1024` remain `0` (mapping to `distinct[0]`), compensated cleanly in `sum_u64`!
                pack_buf.fill(0);
                for (i, &v) in chunk.iter().enumerate() {
                    pack_buf[i] = distinct.binary_search(&v).unwrap() as u32;
                }
                let mut packed_codes = vec![0u8; 128 * (code_width as usize)];
                pack_1024_8lane(&pack_buf, code_width, &mut packed_codes);
                chunks.push(CascadeNode::Dict8BitPack {
                    dict: distinct,
                    code_width,
                    packed_codes,
                    len: clen,
                });
            } else {
                pack_buf.fill(0);
                let mut patch_idx = Vec::with_capacity(for_exc_cnt);
                let mut patch_deltas = Vec::with_capacity(for_exc_cnt);
                for (i, &v) in chunk.iter().enumerate() {
                    let d = v - base;
                    if for_bw > 0 && (d as u64) < limit {
                        pack_buf[i] = d;
                    } else if d > 0 {
                        patch_idx.push(i as u16);
                        patch_deltas.push(d);
                    }
                }
                let mut packed = vec![0u8; 128 * (for_bw as usize)];
                if for_bw > 0 {
                    pack_1024_8lane(&pack_buf, for_bw, &mut packed);
                }
                chunks.push(CascadeNode::ForBitPackPatch {
                    base,
                    max_delta,
                    bit_width: for_bw,
                    len: clen,
                    packed,
                    patch_idx,
                    patch_deltas,
                });
            }
        }

        Self {
            len: data.len(),
            chunks,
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
    pub fn chunks(&self) -> &[CascadeNode] {
        &self.chunks
    }

    #[inline]
    pub fn compressed_bytes(&self) -> usize {
        self.chunks.iter().map(|c| c.compressed_bytes()).sum()
    }

    /// Returns breakdown of adaptive chunk encodings chosen across the column.
    pub fn encoding_counts(&self) -> CascadeEncodingCounts {
        let mut counts = CascadeEncodingCounts::default();
        for c in &self.chunks {
            match c {
                CascadeNode::Constant { .. } => counts.constant_chunks += 1,
                CascadeNode::RunEnd { .. } => counts.run_end_chunks += 1,
                CascadeNode::Dict8BitPack { .. } => counts.dict_chunks += 1,
                CascadeNode::ForBitPackPatch { .. } => counts.for_bitpack_chunks += 1,
            }
        }
        counts
    }

    #[inline]
    pub fn get(&self, idx: usize) -> u32 {
        assert!(
            idx < self.len,
            "VortexCascadeColumn::get index {} out of bounds for len {}",
            idx,
            self.len
        );
        self.chunks[idx >> 10].get(idx & 1023)
    }

    pub fn to_vec(&self) -> Vec<u32> {
        (0..self.len).map(|i| self.get(i)).collect()
    }

    /// Executes `sum_u64` directly on each chunk's compressed cascade node (`Constant`, `REE`,
    /// `Dict8 + AVX2 Gather`, or `FoR + AVX2 BitUnpack`).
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
        for node in &self.chunks {
            match node {
                CascadeNode::Constant { val, len } => {
                    total += (*val as u64) * (*len as u64);
                }
                CascadeNode::RunEnd { ends, vals, .. } => {
                    let mut prev = 0u16;
                    for (&end, &v) in ends.iter().zip(vals) {
                        total += ((end - prev) as u64) * (v as u64);
                        prev = end;
                    }
                }
                CascadeNode::Dict8BitPack {
                    dict,
                    code_width,
                    packed_codes,
                    len,
                } => {
                    let n = *len as usize;
                    for i in 0..n {
                        let code = get_1024_8lane(packed_codes, *code_width, i) as usize;
                        total += dict[code] as u64;
                    }
                }
                CascadeNode::ForBitPackPatch {
                    base,
                    bit_width,
                    len,
                    packed,
                    patch_deltas,
                    ..
                } => {
                    total += (*len as u64) * (*base as u64);
                    if *bit_width > 0 {
                        total += sum_1024_8lane_scalar(packed, *bit_width);
                    }
                    total += patch_deltas.iter().map(|&d| d as u64).sum::<u64>();
                }
            }
        }
        total
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn sum_u64_avx2(&self) -> u64 {
        let mut total = 0u64;
        for node in &self.chunks {
            match node {
                CascadeNode::Constant { val, len } => {
                    total += (*val as u64) * (*len as u64);
                }
                CascadeNode::RunEnd { ends, vals, .. } => {
                    let mut prev = 0u16;
                    for (&end, &v) in ends.iter().zip(vals) {
                        total += ((end - prev) as u64) * (v as u64);
                        prev = end;
                    }
                }
                CascadeNode::Dict8BitPack {
                    dict,
                    code_width,
                    packed_codes,
                    len,
                } => {
                    let full_sum = unpack_gather_dict_sum_1024_avx2(
                        packed_codes.as_ptr(),
                        *code_width,
                        dict,
                    );
                    let pad_count = (VORTEX_CHUNK_LEN - (*len as usize)) as u64;
                    total += full_sum - pad_count * (dict[0] as u64);
                }
                CascadeNode::ForBitPackPatch {
                    base,
                    bit_width,
                    len,
                    packed,
                    patch_deltas,
                    ..
                } => {
                    total += (*len as u64) * (*base as u64);
                    if *bit_width > 0 {
                        total += unpack_sum_1024_avx2(packed.as_ptr(), *bit_width);
                    }
                    total += patch_deltas.iter().map(|&d| d as u64).sum::<u64>();
                }
            }
        }
        total
    }

    /// Executes `count_ge(threshold)` directly on each chunk's compressed cascade node.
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
        for node in &self.chunks {
            match node {
                CascadeNode::Constant { val, len } => {
                    if *val >= threshold {
                        count += *len as usize;
                    }
                }
                CascadeNode::RunEnd {
                    ends,
                    vals,
                    min_val,
                    max_val,
                } => {
                    let clen = *ends.last().unwrap_or(&0) as usize;
                    if threshold <= *min_val {
                        count += clen;
                    } else if threshold <= *max_val {
                        let mut prev = 0u16;
                        for (&end, &v) in ends.iter().zip(vals) {
                            if v >= threshold {
                                count += (end - prev) as usize;
                            }
                            prev = end;
                        }
                    }
                }
                CascadeNode::Dict8BitPack {
                    dict,
                    code_width,
                    packed_codes,
                    len,
                } => {
                    let clen = *len as usize;
                    let min_v = dict[0];
                    let max_v = *dict.last().unwrap();
                    if threshold <= min_v {
                        count += clen;
                    } else if threshold <= max_v {
                        // `threshold > dict[0]` => `code_threshold >= 1`, so zero-padded tail slots never match!
                        let code_threshold = dict.partition_point(|&v| v < threshold) as u32;
                        count +=
                            count_ge_1024_8lane_scalar(packed_codes, *code_width, code_threshold);
                    }
                }
                CascadeNode::ForBitPackPatch {
                    base,
                    max_delta,
                    bit_width,
                    len,
                    packed,
                    patch_deltas,
                    ..
                } => {
                    let clen = *len as usize;
                    if threshold <= *base {
                        count += clen;
                    } else {
                        let target_delta = threshold - *base;
                        if target_delta <= *max_delta {
                            let bw = *bit_width;
                            let limit: u64 = if bw == 32 {
                                (u32::MAX as u64) + 1
                            } else if bw == 0 {
                                0
                            } else {
                                1u64 << bw
                            };
                            if bw > 0 && (target_delta as u64) < limit {
                                count += count_ge_1024_8lane_scalar(packed, bw, target_delta);
                            }
                            for &pd in patch_deltas {
                                if pd >= target_delta {
                                    count += 1;
                                }
                            }
                        }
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
        for node in &self.chunks {
            match node {
                CascadeNode::Constant { val, len } => {
                    if *val >= threshold {
                        count += *len as usize;
                    }
                }
                CascadeNode::RunEnd {
                    ends,
                    vals,
                    min_val,
                    max_val,
                } => {
                    let clen = *ends.last().unwrap_or(&0) as usize;
                    if threshold <= *min_val {
                        count += clen;
                    } else if threshold <= *max_val {
                        let mut prev = 0u16;
                        for (&end, &v) in ends.iter().zip(vals) {
                            if v >= threshold {
                                count += (end - prev) as usize;
                            }
                            prev = end;
                        }
                    }
                }
                CascadeNode::Dict8BitPack {
                    dict,
                    code_width,
                    packed_codes,
                    len,
                } => {
                    let clen = *len as usize;
                    let min_v = dict[0];
                    let max_v = *dict.last().unwrap();
                    if threshold <= min_v {
                        count += clen;
                    } else if threshold <= max_v {
                        let code_threshold = dict.partition_point(|&v| v < threshold) as u32;
                        count += unpack_count_ge_1024_avx2(
                            packed_codes.as_ptr(),
                            *code_width,
                            code_threshold,
                        );
                    }
                }
                CascadeNode::ForBitPackPatch {
                    base,
                    max_delta,
                    bit_width,
                    len,
                    packed,
                    patch_deltas,
                    ..
                } => {
                    let clen = *len as usize;
                    if threshold <= *base {
                        count += clen;
                    } else {
                        let target_delta = threshold - *base;
                        if target_delta <= *max_delta {
                            let bw = *bit_width;
                            let limit: u64 = if bw == 32 {
                                (u32::MAX as u64) + 1
                            } else if bw == 0 {
                                0
                            } else {
                                1u64 << bw
                            };
                            if bw > 0 && (target_delta as u64) < limit {
                                count +=
                                    unpack_count_ge_1024_avx2(packed.as_ptr(), bw, target_delta);
                            }
                            for &pd in patch_deltas {
                                if pd >= target_delta {
                                    count += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        count
    }
}
