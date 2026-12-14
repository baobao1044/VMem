// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! 64 KiB Macro-Granule Multi-Modal VMem v5 Codec & Compressed-Domain Execution Kernels (`CompressedGranule`).
//!
//! Unifies all VMem compression & homomorphic execution engines inside Ring-3 `HyperDIMM`:
//! - [`CompressedGranule::Zero`] (`0 B` physical RAM; `O(1)` scan/sum/filter).
//! - [`CompressedGranule::RepeatU64`] (`8 B` physical RAM; `8,192x` compression; `O(1)` algebra).
//! - [`CompressedGranule::ForSlopeU32`] (`SimdForSlopeArray` linear-trend `FOR + Slope_Q8` + Zone-Map;
//!   compresses monotonic timestamps, counters, offsets & time-series `4x–16x` tighter than flat FoR
//!   with `O(1)` `sum_u32` and AVX2 `count_ge_u32`).
//! - [`CompressedGranule::VarPforU32`] (13-width `VarWidthPforColumn` + Zone-Map `[min, max, sum]`;
//!   executes `sum_u32`, `count_ge_u32`, `count_between_u32`, and fused `filter_sum_u32` directly in
//!   AVX2 registers with **zero** 64 KiB materialization).
//! - [`CompressedGranule::ByteShuffleLz`] (AVX2 `vpshufb` `rol16`/`rol32` IEEE-754 `BF16`/`FP32`/`u16`/`u32`
//!   exponent/byte-plane transpose + per-plane `LZ4/rANS4` via `delta_lz`; compresses AI weights, floats,
//!   and structured binary buffers `2.2x–4.0x` in Tier-2).
//! - [`CompressedGranule::Bdi16`] (`16 x 4 KiB` hybrid `SubPage4K` frames combining `Zero`, `Same64`,
//!   `8`-mode `BdiPage`, and `EntropyGate`-shielded `LZ4` so JSON/code/UTF-8 strings/heap structs compress
//!   `3x–35x` immediately in Tier-2 while high-entropy encrypted pages bypass in `< 2 µs` at `0` expansion).
//! - [`CompressedGranule::SpilledDeltaLz`] (Tier-3 `delta_lz::compress_cold_archive` high-ratio
//!   `ByteShuffle + LZ4 + 4-Way rANS4` cold RAM frame with `64-bit` integrity hash).
//! - [`CompressedGranule::Tier4FlashSpill`] (Tier-4 sequential `2 MiB`-superblock `.fls` disk spill frame
//!   with `WAF = 1.000` and FIPS 180-4 `SHA-256` verification).

use std::sync::Arc;

use delta_lz::{
    compress_byte_shuffled, compress_cold_archive, compress_lz, decompress_lz, detect_byte_shuffle,
    estimate_entropy,
};
use hyperram_pool::BdiPage;
use hyperram_simd::{is_zero_page, SimdForSlopeArray};
use hyperram_varpfor::VarWidthPforColumn;
use vector_cdc::fast_hash64;
use vmem_zram::detect_uniform_u64;

use crate::os_pager::GRANULE_BYTES;

pub const SUBPAGES_PER_GRANULE: usize = 16;
pub const SUBPAGE_BYTES: usize = 4096;
pub const U32_PER_GRANULE: usize = GRANULE_BYTES / 4; // 16,384
pub const U64_PER_GRANULE: usize = GRANULE_BYTES / 8; // 8,192

/// Entropy ceiling (`bits/byte`) above which `EntropyGate` bypasses LZ/rANS on encrypted/random pages.
const SUBPAGE_ENTROPY_GATE: f32 = 7.38;
const ARCHIVE_ENTROPY_GATE: f32 = 7.50;

/// Hybrid `4 KiB` sub-page representation for general-purpose heap, strings, JSON, pointers, and structs.
#[derive(Debug)]
pub enum SubPage4K {
    Zero,
    Same64(u64),
    Bdi(BdiPage),
    Lz4(Box<[u8]>),
    Raw(Box<[u8; SUBPAGE_BYTES]>),
}

impl SubPage4K {
    #[inline]
    pub fn encode(page: &[u8; SUBPAGE_BYTES]) -> Self {
        if let Some(word) = detect_uniform_u64(page) {
            if word == 0 {
                return Self::Zero;
            }
            return Self::Same64(word);
        }

        let bdi_opt = BdiPage::encode(page);
        let bdi_bytes = bdi_opt
            .as_ref()
            .map(|b| b.compressed_bytes())
            .unwrap_or(SUBPAGE_BYTES);

        // If BDI already compressed tightly (`<= 1536 B` = `>= 2.67x`), keep ultra-fast cache-line BDI.
        if bdi_bytes <= 1536 {
            if let Some(bdi) = bdi_opt {
                return Self::Bdi(bdi);
            }
        }

        // Otherwise run `< 2 µs` integer-LUT EntropyGate: compresses JSON/UTF-8/code/Python heap 3x-35x!
        if estimate_entropy(page) < SUBPAGE_ENTROPY_GATE {
            let lz = compress_lz(page);
            if lz.len() + 64 < bdi_bytes {
                return Self::Lz4(lz.into_boxed_slice());
            }
        }

        if let Some(bdi) = bdi_opt {
            Self::Bdi(bdi)
        } else {
            Self::Raw(Box::new(*page))
        }
    }

    #[inline]
    pub fn physical_bytes(&self) -> usize {
        match self {
            Self::Zero => 0,
            Self::Same64(_) => 8,
            Self::Bdi(b) => b.compressed_bytes(),
            Self::Lz4(c) => c.len(),
            Self::Raw(_) => SUBPAGE_BYTES,
        }
    }

    #[inline]
    pub fn decode_into(&self, dst: &mut [u8; SUBPAGE_BYTES]) {
        match self {
            Self::Zero => dst.fill(0),
            Self::Same64(w) => {
                let pat = w.to_le_bytes();
                for chunk in dst.chunks_exact_mut(8) {
                    chunk.copy_from_slice(&pat);
                }
            }
            Self::Bdi(b) => {
                *dst = b.decode_full();
            }
            Self::Lz4(c) => {
                let dec = decompress_lz(c, SUBPAGE_BYTES)
                    .expect("SubPage4K LZ4 lossless decode invariant");
                dst.copy_from_slice(&dec);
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
    /// Linear-trend `FOR + Slope_Q8` 32-bit column (`16,384 x u32`) for monotonic timestamps, counters & sorted IDs.
    ForSlopeU32 {
        col: SimdForSlopeArray,
        sum_u64: u64,
        min_u32: u32,
        max_u32: u32,
    },
    /// Adaptive 13-width `VarWidthPforColumn` (`16,384 x u32`) with precomputed zone-map metadata
    /// for `O(1)` block pruning and AVX2 homomorphic scan without decompression.
    VarPforU32 {
        col: VarWidthPforColumn,
        sum_u64: u64,
        min_u32: u32,
        max_u32: u32,
    },
    /// IEEE-754 `BF16` / `FP32` / `u16` / `u32` AVX2 `vpshufb` Byte-Plane Shuffle + `LZ4/rANS4`.
    ByteShuffleLz {
        compressed: Box<[u8]>,
        sum_u64: u64,
    },
    /// 16 independent 4 KiB hybrid (`Zero` | `Same64` | `Bdi` | `EntropyGated LZ4` | `Raw`) frames.
    Bdi16 {
        pages: Box<[SubPage4K; SUBPAGES_PER_GRANULE]>,
        payload_bytes: usize,
        sum_u64: u64,
    },
    /// Tier-3 cold in-RAM high-ratio `compress_cold_archive` (`ByteShuffle + LZ4 + 4-Way rANS4`) payload.
    SpilledDeltaLz {
        compressed: Box<[u8]>,
        checksum64: u64,
    },
    /// Tier-4 cold sequential `FlashStream` `2 MiB`-superblock `.fls` spill descriptor (`WAF = 1.000` + `SHA-256`).
    Tier4FlashSpill {
        offset: u64,
        payload_len: u32,
        was_compressed: bool,
        sha256: [u8; 32],
    },
}

#[inline]
fn raw_bytes_sum_u32_le(raw: &[u8; GRANULE_BYTES]) -> u64 {
    let mut sum = 0u64;
    for chunk in raw.chunks_exact(4) {
        sum = sum.wrapping_add(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as u64);
    }
    sum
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

/// Fast 4-window probe estimating whether 32-bit integer PFOR / `FOR+Slope` is worth attempting.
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

/// Fast `O(1)` probe detecting strong monotonic / linear-trend drift inside `words` (e.g. timestamps, IDs).
#[inline]
fn looks_sloped_u32(words: &[u32; U32_PER_GRANULE]) -> bool {
    let mut monotonic = 0usize;
    for &base in &[0usize, 4096, 8192, 12288] {
        let a = words[base] as i64;
        let b = words[base + 64] as i64;
        let c = words[base + 128] as i64;
        let d = words[base + 192] as i64;
        let d1 = b - a;
        let d2 = c - b;
        let d3 = d - c;
        if d1 != 0 && d1.signum() == d2.signum() && d2.signum() == d3.signum() {
            let avg = (d1 + d2 + d3) / 3;
            if avg.abs() >= 2 && (d1 - avg).abs() <= avg.abs() / 2 + 8 {
                monotonic += 1;
            }
        }
    }
    monotonic >= 3
}

impl CompressedGranule {
    /// Shared singleton zero granule (`0 B` allocation).
    pub fn zero_arc() -> Arc<Self> {
        Arc::new(Self::Zero)
    }

    /// Computes fast 64-bit SIMD content fingerprint over a raw 64 KiB buffer (`vector_cdc::fast_hash64`).
    #[inline]
    pub fn content_hash64(raw: &[u8; GRANULE_BYTES]) -> u64 {
        fast_hash64(raw)
    }

    /// Encodes a 64 KiB raw buffer, automatically picking the highest-efficiency lossless VMem v5 codec.
    pub fn encode_auto(raw: &[u8; GRANULE_BYTES]) -> Self {
        if let Some(word) = detect_repeat_u64(raw) {
            if word == 0 {
                return Self::Zero;
            }
            return Self::RepeatU64(word);
        }

        // 1. Structured / narrow / sloped 32-bit integer columns (`ForSlopeU32` vs `VarPforU32`)
        if looks_pfor_friendly(raw) {
            let mut words = Box::new([0u32; U32_PER_GRANULE]);
            let (sum_u64, min_u32, max_u32) = bytes_as_u32_vec(raw, &mut words);
            let var_col = VarWidthPforColumn::from_slice(&words[..]);
            let var_bytes = var_col.compressed_bytes();

            if looks_sloped_u32(&words) {
                let slope_col = SimdForSlopeArray::from_slice(&words[..]);
                if slope_col.sloped_blocks() > 0 && slope_col.compressed_bytes() + 128 < var_bytes {
                    if slope_col.compressed_bytes() <= 40_960 {
                        return Self::ForSlopeU32 {
                            col: slope_col,
                            sum_u64,
                            min_u32,
                            max_u32,
                        };
                    }
                }
            }

            if var_bytes <= 40_960 {
                return Self::VarPforU32 {
                    col: var_col,
                    sum_u64,
                    min_u32,
                    max_u32,
                };
            }
        }

        // 2. Probe first 4 KiB sub-page (`Zero` | `Same64` | `8-mode BDI` | `EntropyGate 4K-LZ4`):
        //    If 4 KiB sub-page codecs struggle (`>= 3,328 B`, e.g. unshuffled IEEE-754 `BF16`/`FP32`
        //    tensors whose random mantissa bits defeat byte-aligned BDI & LZ4), engage AVX2 `vpshufb`
        //    `ByteShuffleLz` across the 64 KiB granule (`rol16`/`rol32` exponent-mantissa separation)!
        let first_sub: &[u8; SUBPAGE_BYTES] = raw[..SUBPAGE_BYTES].try_into().unwrap();
        let sp0 = SubPage4K::encode(first_sub);
        if sp0.physical_bytes() > 2_048 {
            if let Some((mode, _skip, _raw_h, shuf_h)) = detect_byte_shuffle(&raw[..8192]) {
                if shuf_h < 6.85 {
                    let comp = compress_byte_shuffled(raw, mode);
                    if comp.len() <= 58_368
                        && comp.len() + 512 < sp0.physical_bytes() * SUBPAGES_PER_GRANULE
                    {
                        return Self::ByteShuffleLz {
                            compressed: comp.into_boxed_slice(),
                            sum_u64: raw_bytes_sum_u32_le(raw),
                        };
                    }
                }
            }
        }

        // 3. General-purpose 16 x 4 KiB hybrid (`Zero` | `Same64` | `8-mode BDI` | `EntropyGate LZ4` | `Raw`),
        //    reusing already-encoded `sp0` so sub-page 0 is never encoded twice!
        let sum_u64 = raw_bytes_sum_u32_le(raw);
        let mut payload_bytes = sp0.physical_bytes();
        let mut pages_vec: Vec<SubPage4K> = Vec::with_capacity(SUBPAGES_PER_GRANULE);
        pages_vec.push(sp0);
        for chunk in raw[SUBPAGE_BYTES..].chunks_exact(SUBPAGE_BYTES) {
            let arr: &[u8; SUBPAGE_BYTES] = chunk.try_into().unwrap();
            let sp = SubPage4K::encode(arr);
            payload_bytes += sp.physical_bytes();
            pages_vec.push(sp);
        }
        let pages: Box<[SubPage4K; SUBPAGES_PER_GRANULE]> = pages_vec
            .into_boxed_slice()
            .try_into()
            .expect("16 subpages per 64 KiB granule");

        Self::Bdi16 {
            pages,
            payload_bytes,
            sum_u64,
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

        let var_col = VarWidthPforColumn::from_slice(&words[..]);
        let var_bytes = var_col.compressed_bytes();
        if looks_sloped_u32(words) {
            let slope_col = SimdForSlopeArray::from_slice(&words[..]);
            if slope_col.sloped_blocks() > 0
                && slope_col.compressed_bytes() + 128 < var_bytes
                && slope_col.compressed_bytes() <= 57_344
            {
                return Self::ForSlopeU32 {
                    col: slope_col,
                    sum_u64,
                    min_u32,
                    max_u32,
                };
            }
        }
        if var_bytes <= 57_344 {
            return Self::VarPforU32 {
                col: var_col,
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

    /// Compresses a Tier-2 resident granule tighter into Tier-3 (`ByteShuffle + LZ4 + 4-Way rANS4`
    /// via `delta_lz::compress_cold_archive`, gated by a fast `4 KiB` compressibility probe so both
    /// high-order LZ77 periodic patterns and low-entropy streams compress while CSPRNG pages bypass in `< 4 µs`).
    /// Returns `Some(SpilledDeltaLz)` ONLY if Tier-3 strictly reduces physical RAM vs. Tier-2!
    pub fn try_spill_to_tier3(&self) -> Option<Self> {
        let cur_bytes = self.physical_bytes();
        if cur_bytes <= 64 || self.is_spilled() || self.is_flash_spilled() {
            return None;
        }
        let mut raw = Box::new([0u8; GRANULE_BYTES]);
        self.decode_into(&mut raw);
        // Fast gate: skip heavy rANS4 archive pass ONLY when 4 KiB sample has both near-8.0 0th-order
        // entropy AND zero LZ4 dictionary repetition (true encrypted/CSPRNG pages).
        if estimate_entropy(&raw[..4096]) >= ARCHIVE_ENTROPY_GATE
            && compress_lz(&raw[..4096]).len() >= 3968
        {
            return None;
        }
        let archive = compress_cold_archive(&raw[..]);
        let fast_lz = compress_lz(&raw[..]);
        let best = if fast_lz.len() < archive.len() {
            fast_lz
        } else {
            archive
        };
        let comp = best.into_boxed_slice();
        if comp.len() + 8 < cur_bytes {
            let checksum64 = fast_hash64(&raw[..]);
            Some(Self::SpilledDeltaLz {
                compressed: comp,
                checksum64,
            })
        } else {
            None
        }
    }

    /// Physical RAM bytes consumed by this `64 KiB` logical granule (`0 B` when spilled to Tier-4 `.fls`).
    #[inline]
    pub fn physical_bytes(&self) -> usize {
        match self {
            Self::Zero => 0,
            Self::RepeatU64(_) => 8,
            Self::ForSlopeU32 { col, .. } => col.compressed_bytes() + 24,
            Self::VarPforU32 { col, .. } => col.compressed_bytes() + 24,
            Self::ByteShuffleLz { compressed, .. } => compressed.len() + 8,
            Self::Bdi16 { payload_bytes, .. } => *payload_bytes + 8,
            Self::SpilledDeltaLz { compressed, .. } => compressed.len() + 8,
            Self::Tier4FlashSpill { .. } => 0,
        }
    }

    #[inline]
    pub fn is_spilled(&self) -> bool {
        matches!(self, Self::SpilledDeltaLz { .. })
    }

    #[inline]
    pub fn is_flash_spilled(&self) -> bool {
        matches!(self, Self::Tier4FlashSpill { .. })
    }

    /// Reconstructs all `65,536` exact bytes into `dst` (for in-RAM Tier-2/Tier-3 variants).
    /// Note: `Tier4FlashSpill` is restored via `DimmCore::restore_flash_granule` before calling `decode_into`.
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
            Self::ForSlopeU32 { col, .. } => {
                let words = col.to_vec();
                debug_assert_eq!(words.len(), U32_PER_GRANULE);
                for (i, &v) in words.iter().enumerate() {
                    let b = v.to_le_bytes();
                    let o = i * 4;
                    dst[o] = b[0];
                    dst[o + 1] = b[1];
                    dst[o + 2] = b[2];
                    dst[o + 3] = b[3];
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
            Self::ByteShuffleLz { compressed, .. } => {
                let decoded = decompress_lz(compressed, GRANULE_BYTES)
                    .expect("ByteShuffleLz Tier-2 granule decompression failed");
                dst.copy_from_slice(&decoded);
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
                let decoded = decompress_lz(compressed, GRANULE_BYTES)
                    .expect("ColdArchive Tier-3 granule decompression failed");
                assert_eq!(
                    decoded.len(),
                    GRANULE_BYTES,
                    "Tier-3 granule length mismatch"
                );
                let actual_hash = fast_hash64(&decoded);
                assert_eq!(
                    actual_hash, *checksum64,
                    "Tier-3 granule checksum mismatch"
                );
                dst.copy_from_slice(&decoded);
            }
            Self::Tier4FlashSpill { .. } => {
                panic!("Tier4FlashSpill must be hydrated via FlashSpillStore before decode_into");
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
            Self::ForSlopeU32 { sum_u64, .. }
            | Self::VarPforU32 { sum_u64, .. }
            | Self::ByteShuffleLz { sum_u64, .. }
            | Self::Bdi16 { sum_u64, .. } => *sum_u64,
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
            Self::ForSlopeU32 {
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
            Self::ForSlopeU32 {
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
                    let c_lo = col.count_ge(lo);
                    let c_hi = if hi == u32::MAX {
                        0
                    } else {
                        col.count_ge(hi + 1)
                    };
                    c_lo.saturating_sub(c_hi)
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

    /// Fused single-pass `WHERE x BETWEEN lo AND hi -> (COUNT, SUM_U64)` with `O(1)` Zone-Map short-circuit!
    #[inline]
    pub fn filter_sum_u32_full(&self, lo: u32, hi: u32) -> (usize, u64) {
        if lo > hi {
            return (0, 0);
        }
        match self {
            Self::Zero => {
                if lo == 0 {
                    (U32_PER_GRANULE, 0)
                } else {
                    (0, 0)
                }
            }
            Self::RepeatU64(word) => {
                let a = (*word & 0xFFFF_FFFF) as u32;
                let b = (*word >> 32) as u32;
                let mut cnt = 0usize;
                let mut sum = 0u64;
                if a >= lo && a <= hi {
                    cnt += U64_PER_GRANULE;
                    sum = sum.wrapping_add((a as u64) * (U64_PER_GRANULE as u64));
                }
                if b >= lo && b <= hi {
                    cnt += U64_PER_GRANULE;
                    sum = sum.wrapping_add((b as u64) * (U64_PER_GRANULE as u64));
                }
                (cnt, sum)
            }
            Self::VarPforU32 {
                col,
                sum_u64,
                min_u32,
                max_u32,
            } => {
                if *max_u32 < lo || *min_u32 > hi {
                    (0, 0)
                } else if *min_u32 >= lo && *max_u32 <= hi {
                    (U32_PER_GRANULE, *sum_u64)
                } else {
                    let mut block_buf = [0u32; 1024];
                    let mut cnt = 0usize;
                    let mut acc = 0u64;
                    for b_idx in 0..16usize {
                        col.decode_block_u32(b_idx, &mut block_buf);
                        for &v in &block_buf {
                            if v >= lo && v <= hi {
                                cnt += 1;
                                acc = acc.wrapping_add(v as u64);
                            }
                        }
                    }
                    (cnt, acc)
                }
            }
            Self::ForSlopeU32 {
                col,
                sum_u64,
                min_u32,
                max_u32,
            } => {
                if *max_u32 < lo || *min_u32 > hi {
                    (0, 0)
                } else if *min_u32 >= lo && *max_u32 <= hi {
                    (U32_PER_GRANULE, *sum_u64)
                } else {
                    let words = col.to_vec();
                    let mut cnt = 0usize;
                    let mut acc = 0u64;
                    for &v in &words {
                        if v >= lo && v <= hi {
                            cnt += 1;
                            acc = acc.wrapping_add(v as u64);
                        }
                    }
                    (cnt, acc)
                }
            }
            _ => {
                let mut tmp = Box::new([0u8; GRANULE_BYTES]);
                self.decode_into(&mut tmp);
                let mut cnt = 0usize;
                let mut acc = 0u64;
                for c in tmp.chunks_exact(4) {
                    let v = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    if v >= lo && v <= hi {
                        cnt += 1;
                        acc = acc.wrapping_add(v as u64);
                    }
                }
                (cnt, acc)
            }
        }
    }
}
