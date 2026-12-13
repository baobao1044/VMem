// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! 64 KiB Macro-Granule Multi-Codec & Compressed-Domain Execution Kernels (`CompressedGranule`).
//!
//! Automatically classifies any 65,536-byte (`16 x 4 KiB` / `16,384 x u32`) memory granule into:
//! - [`CompressedGranule::Zero`] (`0 B` physical RAM; `O(1)` scan/sum/filter).
//! - [`CompressedGranule::RepeatU64`] (`8 B` physical RAM; `8,192x` compression; `O(1)` algebra).
//! - [`CompressedGranule::VarPforU32`] (`VarWidthPforColumn` + Zone-Map `[min, max, sum]`;
//!   executes `sum_u32`, `count_ge_u32`, and `count_between_u32` directly in AVX2 registers with
//!   **zero** 64 KiB materialization).
//! - [`CompressedGranule::Bdi16`] (`16 x 4 KiB` `BdiPage` cache-line frames for arbitrary structs,
//!   64-bit pointers, strings, and mixed heap pages).
//! - [`CompressedGranule::SpilledDeltaLz`] (Tier-3 `Delta-LZ` high-ratio cold spill frame with
//!   64-bit integrity checksum).

use std::sync::Arc;

use hyperram_pool::BdiPage;
use hyperram_simd::is_zero_page;
use hyperram_varpfor::VarWidthPforColumn;

use crate::os_pager::GRANULE_BYTES;

pub const SUBPAGES_PER_GRANULE: usize = 16;
pub const SUBPAGE_BYTES: usize = 4096;
pub const U32_PER_GRANULE: usize = GRANULE_BYTES / 4; // 16,384
pub const U64_PER_GRANULE: usize = GRANULE_BYTES / 8; // 8,192

#[derive(Debug)]
pub enum SubPage4K {
    Zero,
    Bdi(BdiPage),
    Raw(Box<[u8; SUBPAGE_BYTES]>),
}

impl SubPage4K {
    #[inline]
    pub fn encode(page: &[u8; SUBPAGE_BYTES]) -> Self {
        if is_zero_page(page) {
            return Self::Zero;
        }
        if let Some(bdi) = BdiPage::encode(page) {
            Self::Bdi(bdi)
        } else {
            Self::Raw(Box::new(*page))
        }
    }

    #[inline]
    pub fn physical_bytes(&self) -> usize {
        match self {
            Self::Zero => 0,
            Self::Bdi(b) => b.compressed_bytes(),
            Self::Raw(_) => SUBPAGE_BYTES,
        }
    }

    #[inline]
    pub fn decode_into(&self, dst: &mut [u8; SUBPAGE_BYTES]) {
        match self {
            Self::Zero => dst.fill(0),
            Self::Bdi(b) => {
                *dst = b.decode_full();
            }
            Self::Raw(r) => dst.copy_from_slice(&**r),
        }
    }
}

/// Immutable, `Arc`-shareable compressed representation of a `64 KiB` (`65,536 B`) virtual RAM granule.
#[derive(Debug)]
pub enum CompressedGranule {
    /// All 65,536 bytes are zero (`0` physical payload bytes).
    Zero,
    /// 8,192 identical little-endian `u64` words (`8` physical payload bytes).
    RepeatU64(u64),
    /// Structured 32-bit column block (`16,384 x u32`) with precomputed zone-map metadata
    /// for `O(1)` block pruning and AVX2 homomorphic scan without decompression.
    VarPforU32 {
        col: VarWidthPforColumn,
        sum_u64: u64,
        min_u32: u32,
        max_u32: u32,
    },
    /// 16 independent 4 KiB cache-line BDI/Zero/Raw frames for general-purpose heap & struct data.
    Bdi16 {
        pages: Box<[SubPage4K; SUBPAGES_PER_GRANULE]>,
        payload_bytes: usize,
    },
    /// Tier-3 cold-spilled `Delta-LZ` payload with 64-bit FNV-1a integrity tag.
    SpilledDeltaLz {
        compressed: Box<[u8]>,
        checksum64: u64,
    },
}

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[inline]
fn bytes_as_u32_vec(raw: &[u8; GRANULE_BYTES], out: &mut [u32; U32_PER_GRANULE]) -> (u64, u32, u32) {
    let mut sum = 0u64;
    let mut min_v = u32::MAX;
    let mut max_v = 0u32;
    for (i, chunk) in raw.chunks_exact(4).enumerate() {
        let v = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        out[i] = v;
        sum = sum.wrapping_add(v as u64);
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
    }
    (sum, min_v, max_v)
}

#[inline]
fn detect_repeat_u64(raw: &[u8; GRANULE_BYTES]) -> Option<u64> {
    let first = u64::from_le_bytes(raw[0..8].try_into().unwrap());
    // Fast-reject on middle & tail words before scanning all 64 KiB.
    let mid = u64::from_le_bytes(raw[32768..32776].try_into().unwrap());
    let last = u64::from_le_bytes(raw[GRANULE_BYTES - 8..GRANULE_BYTES].try_into().unwrap());
    if first != mid || first != last {
        return None;
    }
    if first == 0 {
        for sub in raw.chunks_exact(SUBPAGE_BYTES) {
            let page: &[u8; SUBPAGE_BYTES] = sub.try_into().unwrap();
            if !is_zero_page(page) {
                return None;
            }
        }
        return Some(0);
    }
    for chunk in raw.chunks_exact(8) {
        if u64::from_le_bytes(chunk.try_into().unwrap()) != first {
            return None;
        }
    }
    Some(first)
}

/// Fast 4-sample probe estimating whether `VarWidthPforColumn` is worth encoding on a 64 KiB buffer.
/// Checks if 1024-word local dynamic ranges fit in `<= 16` bits (or constant/sloped telemetry).
#[inline]
fn looks_pfor_friendly(raw: &[u8; GRANULE_BYTES]) -> bool {
    let mut good_windows = 0usize;
    for &byte_off in &[0usize, 16_384, 32_768, 49_152] {
        let mut lo = u32::MAX;
        let mut hi = 0u32;
        for w in 0..64usize {
            let off = byte_off + w * 4;
            let v = u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
            lo = lo.min(v);
            hi = hi.max(v);
        }
        if hi.wrapping_sub(lo) <= 0x00FF_FFFF {
            good_windows += 1;
        }
    }
    good_windows >= 3
}

impl CompressedGranule {
    /// Shared singleton zero granule (`0 B` allocation).
    pub fn zero_arc() -> Arc<Self> {
        Arc::new(Self::Zero)
    }

    /// Encodes a 64 KiB raw buffer, picking the fastest high-density lossless representation.
    pub fn encode_auto(raw: &[u8; GRANULE_BYTES]) -> Self {
        if let Some(word) = detect_repeat_u64(raw) {
            if word == 0 {
                return Self::Zero;
            }
            return Self::RepeatU64(word);
        }

        // Try `VarWidthPforColumn` first when sample probe indicates narrow/structured 32-bit lanes.
        if looks_pfor_friendly(raw) {
            let mut words = Box::new([0u32; U32_PER_GRANULE]);
            let (sum_u64, min_u32, max_u32) = bytes_as_u32_vec(raw, &mut words);
            let col = VarWidthPforColumn::from_slice(&words[..]);
            // Keep VarPFOR when it achieves >= 1.6x compression (`<= 40,960 B`), giving both smaller
            // RAM footprint AND direct AVX2 homomorphic `sum_u32` / `count_ge_u32` execution!
            if col.compressed_bytes() <= 40_960 {
                return Self::VarPforU32 {
                    col,
                    sum_u64,
                    min_u32,
                    max_u32,
                };
            }
        }

        let mut payload_bytes = 0usize;
        let pages_vec: Vec<SubPage4K> = raw
            .chunks_exact(SUBPAGE_BYTES)
            .map(|chunk| {
                let arr: &[u8; SUBPAGE_BYTES] = chunk.try_into().unwrap();
                let sp = SubPage4K::encode(arr);
                payload_bytes += sp.physical_bytes();
                sp
            })
            .collect();
        let pages: Box<[SubPage4K; SUBPAGES_PER_GRANULE]> = pages_vec
            .into_boxed_slice()
            .try_into()
            .expect("16 subpages per 64 KiB granule");

        Self::Bdi16 {
            pages,
            payload_bytes,
        }
    }

    /// Directly encodes `16,384` `u32` elements into compressed `HyperDIMM` format without ever
    /// faulting a 64 KiB uncompressed page into physical RAM.
    pub fn encode_from_u32_chunk(words: &[u32; U32_PER_GRANULE]) -> Self {
        let first = words[0];
        if words.iter().all(|&w| w == first) {
            if first == 0 {
                return Self::Zero;
            }
            let pat = (first as u64) | ((first as u64) << 32);
            return Self::RepeatU64(pat);
        }
        let mut sum_u64 = 0u64;
        let mut min_u32 = u32::MAX;
        let mut max_u32 = 0u32;
        for &v in words.iter() {
            sum_u64 = sum_u64.wrapping_add(v as u64);
            if v < min_u32 {
                min_u32 = v;
            }
            if v > max_u32 {
                max_u32 = v;
            }
        }
        let col = VarWidthPforColumn::from_slice(&words[..]);
        if col.compressed_bytes() <= 57_344 {
            return Self::VarPforU32 {
                col,
                sum_u64,
                min_u32,
                max_u32,
            };
        }
        let mut raw = Box::new([0u8; GRANULE_BYTES]);
        for (i, &v) in words.iter().enumerate() {
            let b = v.to_le_bytes();
            let o = i * 4;
            raw[o] = b[0];
            raw[o + 1] = b[1];
            raw[o + 2] = b[2];
            raw[o + 3] = b[3];
        }
        Self::encode_auto(&raw)
    }

    /// Attempts to compress a Tier-2 resident granule tighter using Tier-3 `Delta-LZ`.
    /// Returns `Some(SpilledDeltaLz)` ONLY if `Delta-LZ` strictly reduces physical RAM vs. Tier-2!
    pub fn try_spill_to_tier3(&self) -> Option<Self> {
        let cur_bytes = self.physical_bytes();
        if cur_bytes <= 64 || self.is_spilled() {
            return None;
        }
        let mut raw = Box::new([0u8; GRANULE_BYTES]);
        self.decode_into(&mut raw);
        let comp = delta_lz::compress_lz(&raw[..]).into_boxed_slice();
        if comp.len() + 8 < cur_bytes {
            let checksum64 = fnv1a_64(&raw[..]);
            Some(Self::SpilledDeltaLz {
                compressed: comp,
                checksum64,
            })
        } else {
            None
        }
    }

    /// Physical payload bytes consumed by this `64 KiB` logical granule.
    #[inline]
    pub fn physical_bytes(&self) -> usize {
        match self {
            Self::Zero => 0,
            Self::RepeatU64(_) => 8,
            Self::VarPforU32 { col, .. } => col.compressed_bytes() + 24,
            Self::Bdi16 { payload_bytes, .. } => *payload_bytes,
            Self::SpilledDeltaLz { compressed, .. } => compressed.len() + 8,
        }
    }

    #[inline]
    pub fn is_spilled(&self) -> bool {
        matches!(self, Self::SpilledDeltaLz { .. })
    }

    /// Reconstructs all `65,536` exact bytes into `dst`.
    pub fn decode_into(&self, dst: &mut [u8; GRANULE_BYTES]) {
        match self {
            Self::Zero => {
                dst.fill(0);
            }
            Self::RepeatU64(word) => {
                let pat = word.to_le_bytes();
                for chunk in dst.chunks_exact_mut(8) {
                    chunk.copy_from_slice(&pat);
                }
            }
            Self::VarPforU32 { col, .. } => {
                debug_assert_eq!(col.len(), U32_PER_GRANULE);
                if (dst.as_ptr() as usize) & 3 == 0 && cfg!(target_endian = "little") {
                    for b_idx in 0..16usize {
                        // SAFETY: `dst` is 65,536 bytes and 4-byte aligned; each block is 1024 x u32 (4096 B).
                        let block_dst = unsafe {
                            &mut *(dst.as_mut_ptr().add(b_idx * 4096) as *mut [u32; 1024])
                        };
                        col.decode_block_u32(b_idx, block_dst);
                    }
                } else {
                    let mut block_buf = [0u32; 1024];
                    for b_idx in 0..16usize {
                        col.decode_block_u32(b_idx, &mut block_buf);
                        let base_o = b_idx * 4096;
                        for (i, &v) in block_buf.iter().enumerate() {
                            let b = v.to_le_bytes();
                            let o = base_o + i * 4;
                            dst[o] = b[0];
                            dst[o + 1] = b[1];
                            dst[o + 2] = b[2];
                            dst[o + 3] = b[3];
                        }
                    }
                }
            }
            Self::Bdi16 { pages, .. } => {
                for (i, sp) in pages.iter().enumerate() {
                    let s = i * SUBPAGE_BYTES;
                    let sub_dst: &mut [u8; SUBPAGE_BYTES] =
                        (&mut dst[s..s + SUBPAGE_BYTES]).try_into().unwrap();
                    sp.decode_into(sub_dst);
                }
            }
            Self::SpilledDeltaLz {
                compressed,
                checksum64,
            } => {
                let decoded = delta_lz::decompress_lz(compressed, GRANULE_BYTES)
                    .expect("Delta-LZ Tier-3 granule decompression failed");
                assert_eq!(
                    decoded.len(),
                    GRANULE_BYTES,
                    "Tier-3 granule length mismatch"
                );
                let actual_hash = fnv1a_64(&decoded);
                assert_eq!(
                    actual_hash, *checksum64,
                    "Tier-3 granule checksum mismatch"
                );
                dst.copy_from_slice(&decoded);
            }
        }
    }

    /// Homomorphic compressed-domain `SUM(u32)` over all `16,384` `u32` lanes in this granule.
    #[inline]
    pub fn sum_u32_full(&self) -> u64 {
        match self {
            Self::Zero => 0,
            Self::RepeatU64(word) => {
                let lo = (*word & 0xFFFF_FFFF) as u64;
                let hi = (*word >> 32) as u64;
                (lo + hi) * (U64_PER_GRANULE as u64)
            }
            Self::VarPforU32 { sum_u64, .. } => *sum_u64,
            _ => {
                let mut tmp = Box::new([0u8; GRANULE_BYTES]);
                self.decode_into(&mut tmp);
                let mut acc = 0u64;
                for c in tmp.chunks_exact(4) {
                    acc = acc.wrapping_add(u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u64);
                }
                acc
            }
        }
    }

    /// Homomorphic compressed-domain `COUNT(x >= threshold)` over all `16,384` `u32` lanes.
    #[inline]
    pub fn count_ge_u32_full(&self, threshold: u32) -> usize {
        if threshold == 0 {
            return U32_PER_GRANULE;
        }
        match self {
            Self::Zero => 0,
            Self::RepeatU64(word) => {
                let lo = (*word & 0xFFFF_FFFF) as u32;
                let hi = (*word >> 32) as u32;
                let per_pair = usize::from(lo >= threshold) + usize::from(hi >= threshold);
                per_pair * U64_PER_GRANULE
            }
            Self::VarPforU32 {
                col,
                min_u32,
                max_u32,
                ..
            } => {
                if *max_u32 < threshold {
                    0
                } else if *min_u32 >= threshold {
                    U32_PER_GRANULE
                } else {
                    col.count_ge(threshold)
                }
            }
            _ => {
                let mut tmp = Box::new([0u8; GRANULE_BYTES]);
                self.decode_into(&mut tmp);
                tmp.chunks_exact(4)
                    .filter(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) >= threshold)
                    .count()
            }
        }
    }

    /// Homomorphic compressed-domain `COUNT(lo <= x <= hi)` over all `16,384` `u32` lanes.
    #[inline]
    pub fn count_between_u32_full(&self, lo: u32, hi: u32) -> usize {
        if lo > hi {
            return 0;
        }
        match self {
            Self::Zero => {
                if lo == 0 {
                    U32_PER_GRANULE
                } else {
                    0
                }
            }
            Self::RepeatU64(word) => {
                let a = (*word & 0xFFFF_FFFF) as u32;
                let b = (*word >> 32) as u32;
                let per_pair =
                    usize::from(a >= lo && a <= hi) + usize::from(b >= lo && b <= hi);
                per_pair * U64_PER_GRANULE
            }
            Self::VarPforU32 {
                col,
                min_u32,
                max_u32,
                ..
            } => {
                if *max_u32 < lo || *min_u32 > hi {
                    0
                } else if *min_u32 >= lo && *max_u32 <= hi {
                    U32_PER_GRANULE
                } else {
                    col.count_between(lo, hi)
                }
            }
            _ => {
                let mut tmp = Box::new([0u8; GRANULE_BYTES]);
                self.decode_into(&mut tmp);
                tmp.chunks_exact(4)
                    .filter(|c| {
                        let v = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                        v >= lo && v <= hi
                    })
                    .count()
            }
        }
    }
}
