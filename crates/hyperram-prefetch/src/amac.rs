// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! AMAC (Asynchronous Memory Access Chaining) 3-stage software-prefetched
//! dependent pointer chasing over BDI-compressed 4 KB virtual pages.
//!
//! Each dependent hop strictly computes:
//! `next_byte_idx = (((val ^ mix) as usize) % total_u64s) * 8`
//! from the `u64` value decoded at the current hop, preventing hardware OoO
//! speculation across steps of a single chain.
//!
//! [`chase_amac_prefetched`] interleaves `GROUP` independent dependent chains
//! through a 3-stage ring:
//! - **Stage 0**: Read prefetched compact slot entry & `_mm_prefetch` (`_MM_HINT_T0`)
//!   the target BDI frame's 128-byte directory cache line.
//! - **Stage 1**: Read 2-byte `u16` BDI directory entry, compute exact compressed
//!   cache-line payload offset, and `_mm_prefetch` (`_MM_HINT_T0`) the payload cache line(s).
//! - **Stage 2**: Decode the 64-byte BDI cache line from L1d, extract the target `u64`,
//!   advance the dependent pointer, and `_mm_prefetch` the next page's slot entry.

use std::collections::HashMap;
use std::time::Instant;

use hyperram_pool::bdi::{CACHE_LINES_PER_PAGE, CACHE_LINE_SIZE, PAGE_SIZE};
use hyperram_pool::{PageId, VirtualRamPool};

const DIR_BYTES: usize = CACHE_LINES_PER_PAGE * 2; // 128 bytes (2 x 64B cache lines)
const U64S_PER_PAGE: usize = PAGE_SIZE / 8; // 512 u64 words per 4 KB page

const SLOT_TAG_MASK: u64 = 0x3;
const SLOT_ZERO: u64 = 0;
const SLOT_BDI: u64 = 1;
const SLOT_RAW: u64 = 2;

const GOLDEN_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

/// Summary statistics (in nanoseconds) over sampled access or operation latencies.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LatencySummary {
    pub samples: usize,
    pub min_ns: f64,
    pub p50_ns: f64,
    pub p95_ns: f64,
    pub p99_ns: f64,
    pub max_ns: f64,
    pub mean_ns: f64,
}

impl LatencySummary {
    /// Computes percentile and mean latency metrics (in ns) from raw latency samples.
    pub fn from_samples(raw: &[f64]) -> Self {
        if raw.is_empty() {
            return Self {
                samples: 0,
                min_ns: 0.0,
                p50_ns: 0.0,
                p95_ns: 0.0,
                p99_ns: 0.0,
                max_ns: 0.0,
                mean_ns: 0.0,
            };
        }
        let mut sorted: Vec<f64> = raw.to_vec();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let n = sorted.len();
        let sum: f64 = sorted.iter().copied().sum();
        let pct = |q: f64| -> f64 {
            let idx = ((n - 1) as f64 * q).round() as usize;
            sorted[idx.min(n - 1)]
        };
        Self {
            samples: n,
            min_ns: sorted[0],
            p50_ns: pct(0.50),
            p95_ns: pct(0.95),
            p99_ns: pct(0.99),
            max_ns: sorted[n - 1],
            mean_ns: sum / (n as f64),
        }
    }
}

/// 64-byte cache-line-aligned chunk so every BDI 128-byte directory aligns cleanly
/// onto two contiguous 64-byte hardware cache lines.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct AlignedLine([u8; 64]);

/// Contiguous, 64-byte-aligned BDI compressed page arena with a flat 8-byte-per-page
/// slot table designed for direct hardware `_mm_prefetch` pointer chasing.
pub struct CompactBdiArena {
    /// Entry `p`: `(byte_offset << 2) | tag`, where `byte_offset` is 64-byte aligned.
    slots: Box<[u64]>,
    /// Contiguous 64-byte-aligned storage slab holding compressed BDI frames and raw fallback frames.
    slab: Box<[AlignedLine]>,
    payload_bytes_used: usize,
    zero_pages: usize,
    cow_shared_pages: usize,
    bdi_frames: usize,
    raw_frames: usize,
}

#[inline]
fn prefetch_l1(ptr: *const u8) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::x86_64::_mm_prefetch(ptr as *const i8, core::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = ptr;
    }
}

#[inline]
fn is_zero_4k(page: &[u8; PAGE_SIZE]) -> bool {
    let mut off = 0;
    while off < PAGE_SIZE {
        let w0 = u64::from_le_bytes(page[off..off + 8].try_into().unwrap());
        let w1 = u64::from_le_bytes(page[off + 8..off + 16].try_into().unwrap());
        let w2 = u64::from_le_bytes(page[off + 16..off + 24].try_into().unwrap());
        let w3 = u64::from_le_bytes(page[off + 24..off + 32].try_into().unwrap());
        if (w0 | w1 | w2 | w3) != 0 {
            return false;
        }
        off += 32;
    }
    true
}

#[inline]
fn hash_4k(page: &[u8; PAGE_SIZE]) -> u64 {
    const K0: u64 = 0x9E37_79B1_85EB_CA87;
    const K1: u64 = 0xC2B2_AE3D_27D4_EB4F;
    const K2: u64 = 0x1656_67B1_9E37_79F9;
    const K3: u64 = 0x85EB_CA77_C2B2_AE63;
    let (mut h0, mut h1, mut h2, mut h3) = (K0, K1, K2, K3);
    let mut off = 0;
    while off < PAGE_SIZE {
        let w0 = u64::from_le_bytes(page[off..off + 8].try_into().unwrap());
        let w1 = u64::from_le_bytes(page[off + 8..off + 16].try_into().unwrap());
        let w2 = u64::from_le_bytes(page[off + 16..off + 24].try_into().unwrap());
        let w3 = u64::from_le_bytes(page[off + 24..off + 32].try_into().unwrap());
        h0 = h0.wrapping_add(w0.wrapping_mul(K1)).rotate_left(31).wrapping_mul(K0);
        h1 = h1.wrapping_add(w1.wrapping_mul(K2)).rotate_left(31).wrapping_mul(K1);
        h2 = h2.wrapping_add(w2.wrapping_mul(K3)).rotate_left(31).wrapping_mul(K2);
        h3 = h3.wrapping_add(w3.wrapping_mul(K0)).rotate_left(31).wrapping_mul(K3);
        off += 32;
    }
    let mut h = h0
        .rotate_left(1)
        .wrapping_add(h1.rotate_left(7))
        .wrapping_add(h2.rotate_left(12))
        .wrapping_add(h3.rotate_left(18));
    h ^= h >> 33;
    h = h.wrapping_mul(K1);
    h ^= h >> 29;
    h = h.wrapping_mul(K2);
    h ^ (h >> 32)
}

#[inline]
fn write_bdi_dir_entry(buf: &mut [u8], line_idx: usize, mode: u16, payload_offset: usize) {
    debug_assert_eq!(payload_offset & 3, 0);
    let word_offset = (payload_offset >> 2) as u16;
    let entry = (word_offset << 3) | mode;
    let eb = entry.to_le_bytes();
    buf[line_idx * 2] = eb[0];
    buf[line_idx * 2 + 1] = eb[1];
}

/// Encodes a 4 KB page into the exact 128-byte directory + 6-mode BDI cache-line format
/// used by `hyperram_pool::BdiPage`. Returns `Some(total_len)` if `< 4096`, else `None`.
fn encode_bdi_frame_into(page: &[u8; PAGE_SIZE], out: &mut [u8; DIR_BYTES + PAGE_SIZE]) -> Option<usize> {
    out[..DIR_BYTES].fill(0);
    let mut write_pos = DIR_BYTES;

    for line_idx in 0..CACHE_LINES_PER_PAGE {
        let line = &page[line_idx * CACHE_LINE_SIZE..(line_idx + 1) * CACHE_LINE_SIZE];
        let mut w = [0u64; 8];
        for k in 0..8 {
            let s = k * 8;
            w[k] = u64::from_le_bytes(line[s..s + 8].try_into().unwrap());
        }
        let w0 = w[0];
        let all_eq = (w[1] == w0)
            & (w[2] == w0)
            & (w[3] == w0)
            & (w[4] == w0)
            & (w[5] == w0)
            & (w[6] == w0)
            & (w[7] == w0);

        if all_eq {
            if w0 == 0 {
                write_bdi_dir_entry(out, line_idx, 0, write_pos - DIR_BYTES);
                continue;
            }
            if write_pos + 8 >= PAGE_SIZE {
                return None;
            }
            write_bdi_dir_entry(out, line_idx, 1, write_pos - DIR_BYTES);
            out[write_pos..write_pos + 8].copy_from_slice(&w0.to_le_bytes());
            write_pos += 8;
            continue;
        }

        let mut rel8 = [0i64; 8];
        let mut min8 = 0i64;
        let mut max8 = 0i64;
        let mut fits_i16_window = true;
        for k in 1..8 {
            let r = w[k].wrapping_sub(w0) as i64;
            if !(-65535..=65535).contains(&r) {
                fits_i16_window = false;
                break;
            }
            rel8[k] = r;
            if r < min8 {
                min8 = r;
            }
            if r > max8 {
                max8 = r;
            }
        }

        // Mode 2: Base8Delta1 (16 B)
        if fits_i16_window && (max8 - min8) <= 255 {
            if write_pos + 16 >= PAGE_SIZE {
                return None;
            }
            let shift = if min8 >= -128 && max8 <= 127 {
                0
            } else {
                min8 + 128
            };
            let base = w0.wrapping_add(shift as u64);
            write_bdi_dir_entry(out, line_idx, 2, write_pos - DIR_BYTES);
            out[write_pos..write_pos + 8].copy_from_slice(&base.to_le_bytes());
            for k in 0..8 {
                out[write_pos + 8 + k] = ((rel8[k] - shift) as i8) as u8;
            }
            write_pos += 16;
            continue;
        }

        // Mode 3: Base4Delta1 (20 B)
        let u0 = w0 as u32;
        let mut rel4 = [0i64; 16];
        let mut min4 = 0i64;
        let mut max4 = 0i64;
        let mut fits_u32_d1 = true;
        for k in 0..8 {
            let lo = w[k] as u32;
            let hi = (w[k] >> 32) as u32;
            let r_lo = (lo.wrapping_sub(u0) as i32) as i64;
            let r_hi = (hi.wrapping_sub(u0) as i32) as i64;
            if !(-255..=255).contains(&r_lo) || !(-255..=255).contains(&r_hi) {
                fits_u32_d1 = false;
                break;
            }
            rel4[k * 2] = r_lo;
            rel4[k * 2 + 1] = r_hi;
            if r_lo < min4 {
                min4 = r_lo;
            }
            if r_lo > max4 {
                max4 = r_lo;
            }
            if r_hi < min4 {
                min4 = r_hi;
            }
            if r_hi > max4 {
                max4 = r_hi;
            }
        }

        if fits_u32_d1 && (max4 - min4) <= 255 {
            if write_pos + 20 >= PAGE_SIZE {
                return None;
            }
            let shift = if min4 >= -128 && max4 <= 127 {
                0
            } else {
                min4 + 128
            };
            let base = u0.wrapping_add(shift as i32 as u32);
            write_bdi_dir_entry(out, line_idx, 3, write_pos - DIR_BYTES);
            out[write_pos..write_pos + 4].copy_from_slice(&base.to_le_bytes());
            for k in 0..16 {
                out[write_pos + 4 + k] = ((rel4[k] - shift) as i8) as u8;
            }
            write_pos += 20;
            continue;
        }

        // Mode 4: Base8Delta2 (24 B)
        if fits_i16_window && (max8 - min8) <= 65535 {
            if write_pos + 24 >= PAGE_SIZE {
                return None;
            }
            let shift = if min8 >= -32768 && max8 <= 32767 {
                0
            } else {
                min8 + 32768
            };
            let base = w0.wrapping_add(shift as u64);
            write_bdi_dir_entry(out, line_idx, 4, write_pos - DIR_BYTES);
            out[write_pos..write_pos + 8].copy_from_slice(&base.to_le_bytes());
            for k in 0..8 {
                let db = ((rel8[k] - shift) as i16).to_le_bytes();
                out[write_pos + 8 + k * 2] = db[0];
                out[write_pos + 8 + k * 2 + 1] = db[1];
            }
            write_pos += 24;
            continue;
        }

        // Mode 5: Raw64 (64 B)
        if write_pos + CACHE_LINE_SIZE >= PAGE_SIZE {
            return None;
        }
        write_bdi_dir_entry(out, line_idx, 5, write_pos - DIR_BYTES);
        out[write_pos..write_pos + CACHE_LINE_SIZE].copy_from_slice(line);
        write_pos += CACHE_LINE_SIZE;
    }

    if write_pos >= PAGE_SIZE {
        None
    } else {
        Some(write_pos)
    }
}

#[inline]
const fn bdi_mode_payload_len(mode: u8) -> usize {
    match mode {
        0 => 0,
        1 => 8,
        2 => 16,
        3 => 20,
        4 => 24,
        _ => 64,
    }
}

/// Decodes a full 64-byte (`8 x u64`) BDI cache line from L1d into registers/stack
/// and returns all 8 `u64` words.
#[inline(always)]
fn decode_bdi_line_u64x8(slab_bytes: &[u8], mode: u8, payload_off: usize) -> [u64; 8] {
    match mode {
        0 => [0u64; 8],
        1 => {
            let v = u64::from_le_bytes(slab_bytes[payload_off..payload_off + 8].try_into().unwrap());
            [v; 8]
        }
        2 => {
            let base =
                u64::from_le_bytes(slab_bytes[payload_off..payload_off + 8].try_into().unwrap());
            let deltas = &slab_bytes[payload_off + 8..payload_off + 16];
            let mut out = [0u64; 8];
            for k in 0..8 {
                let d = (deltas[k] as i8) as i64 as u64;
                out[k] = base.wrapping_add(d);
            }
            out
        }
        3 => {
            let base =
                u32::from_le_bytes(slab_bytes[payload_off..payload_off + 4].try_into().unwrap());
            let deltas = &slab_bytes[payload_off + 4..payload_off + 20];
            let mut out = [0u64; 8];
            for k in 0..8 {
                let d_lo = (deltas[k * 2] as i8) as i32 as u32;
                let d_hi = (deltas[k * 2 + 1] as i8) as i32 as u32;
                let lo = base.wrapping_add(d_lo) as u64;
                let hi = base.wrapping_add(d_hi) as u64;
                out[k] = lo | (hi << 32);
            }
            out
        }
        4 => {
            let base =
                u64::from_le_bytes(slab_bytes[payload_off..payload_off + 8].try_into().unwrap());
            let deltas = &slab_bytes[payload_off + 8..payload_off + 24];
            let mut out = [0u64; 8];
            for k in 0..8 {
                let d = i16::from_le_bytes([deltas[k * 2], deltas[k * 2 + 1]]) as i64 as u64;
                out[k] = base.wrapping_add(d);
            }
            out
        }
        _ => {
            let raw = &slab_bytes[payload_off..payload_off + 64];
            let mut out = [0u64; 8];
            for k in 0..8 {
                let s = k * 8;
                out[k] = u64::from_le_bytes(raw[s..s + 8].try_into().unwrap());
            }
            out
        }
    }
}

impl CompactBdiArena {
    /// Packs all resident logical pages of a [`VirtualRamPool`] into a contiguous,
    /// 64-byte-aligned compressed BDI arena while preserving Zero-Page elision
    /// and Copy-on-Write frame deduplication.
    pub fn from_pool(pool: &VirtualRamPool) -> Self {
        let logical_pages = pool.stats().logical_pages;
        let mut page_buf = [0u8; PAGE_SIZE];
        Self::build_from_generator(logical_pages, |pid, dst| {
            let id = PageId(pid as u32);
            for line_idx in 0..CACHE_LINES_PER_PAGE {
                if let Some(line) = pool.read_cache_line(id, line_idx) {
                    dst[line_idx * CACHE_LINE_SIZE..(line_idx + 1) * CACHE_LINE_SIZE]
                        .copy_from_slice(&line);
                } else {
                    dst[line_idx * CACHE_LINE_SIZE..(line_idx + 1) * CACHE_LINE_SIZE].fill(0);
                }
            }
        }, &mut page_buf)
    }

    /// Packs a slice of raw 4 KB pages directly into a [`CompactBdiArena`].
    pub fn from_pages(pages: &[[u8; PAGE_SIZE]]) -> Self {
        let mut page_buf = [0u8; PAGE_SIZE];
        Self::build_from_generator(
            pages.len(),
            |pid, dst| {
                dst.copy_from_slice(&pages[pid]);
            },
            &mut page_buf,
        )
    }

    fn build_from_generator<F>(
        logical_pages: usize,
        mut fill_page: F,
        page_buf: &mut [u8; PAGE_SIZE],
    ) -> Self
    where
        F: FnMut(usize, &mut [u8; PAGE_SIZE]),
    {
        let mut slots = vec![0u64; logical_pages];
        let mut lines: Vec<AlignedLine> = Vec::with_capacity(logical_pages * 32);
        let mut dedup: HashMap<u64, Vec<u64>> = HashMap::new();
        let mut scratch = [0u8; DIR_BYTES + PAGE_SIZE];

        let mut payload_bytes_used = 0usize;
        let mut zero_pages = 0usize;
        let mut cow_shared_pages = 0usize;
        let mut bdi_frames = 0usize;
        let mut raw_frames = 0usize;

        for pid in 0..logical_pages {
            fill_page(pid, page_buf);

            if is_zero_4k(page_buf) {
                slots[pid] = SLOT_ZERO;
                zero_pages += 1;
                continue;
            }

            let h = hash_4k(page_buf);
            if let Some(candidates) = dedup.get(&h) {
                let slab_bytes = Self::lines_as_bytes(&lines);
                if let Some(&existing_slot) = candidates
                    .iter()
                    .find(|&&slot| Self::slot_equals_page(slab_bytes, slot, page_buf))
                {
                    slots[pid] = existing_slot;
                    cow_shared_pages += 1;
                    continue;
                }
            }

            let start_line_idx = lines.len();
            let start_byte_off = start_line_idx * 64;

            let slot_val = if let Some(encoded_len) = encode_bdi_frame_into(page_buf, &mut scratch)
            {
                let needed_lines = (encoded_len + 63) / 64;
                for l in 0..needed_lines {
                    let mut al = AlignedLine([0u8; 64]);
                    let s = l * 64;
                    let e = (s + 64).min(encoded_len);
                    al.0[..e - s].copy_from_slice(&scratch[s..e]);
                    lines.push(al);
                }
                payload_bytes_used += encoded_len;
                bdi_frames += 1;
                ((start_byte_off as u64) << 2) | SLOT_BDI
            } else {
                for l in 0..(PAGE_SIZE / 64) {
                    let mut al = AlignedLine([0u8; 64]);
                    let s = l * 64;
                    al.0.copy_from_slice(&page_buf[s..s + 64]);
                    lines.push(al);
                }
                payload_bytes_used += PAGE_SIZE;
                raw_frames += 1;
                ((start_byte_off as u64) << 2) | SLOT_RAW
            };

            slots[pid] = slot_val;
            dedup.entry(h).or_default().push(slot_val);
        }

        Self {
            slots: slots.into_boxed_slice(),
            slab: lines.into_boxed_slice(),
            payload_bytes_used,
            zero_pages,
            cow_shared_pages,
            bdi_frames,
            raw_frames,
        }
    }

    #[inline(always)]
    fn lines_as_bytes(lines: &[AlignedLine]) -> &[u8] {
        // SAFETY: `AlignedLine` is `#[repr(C, align(64))]` wrapping `[u8; 64]` with no padding.
        unsafe { std::slice::from_raw_parts(lines.as_ptr() as *const u8, lines.len() * 64) }
    }

    #[inline(always)]
    fn slab_bytes(&self) -> &[u8] {
        Self::lines_as_bytes(&self.slab)
    }

    fn slot_equals_page(slab_bytes: &[u8], slot: u64, raw: &[u8; PAGE_SIZE]) -> bool {
        let tag = slot & SLOT_TAG_MASK;
        let frame_off = (slot >> 2) as usize;
        match tag {
            SLOT_ZERO => is_zero_4k(raw),
            SLOT_RAW => &slab_bytes[frame_off..frame_off + PAGE_SIZE] == raw,
            SLOT_BDI => {
                for line_idx in 0..CACHE_LINES_PER_PAGE {
                    let dir_pos = frame_off + line_idx * 2;
                    let entry = u16::from_le_bytes([slab_bytes[dir_pos], slab_bytes[dir_pos + 1]]);
                    let mode = (entry & 0x7) as u8;
                    let payload_off = frame_off + DIR_BYTES + (((entry >> 3) as usize) << 2);
                    let words = decode_bdi_line_u64x8(slab_bytes, mode, payload_off);
                    let s = line_idx * 64;
                    for k in 0..8 {
                        let expected =
                            u64::from_le_bytes(raw[s + k * 8..s + (k + 1) * 8].try_into().unwrap());
                        if words[k] != expected {
                            return false;
                        }
                    }
                }
                true
            }
            _ => false,
        }
    }

    /// Number of logical 4 KB pages in this arena.
    #[inline]
    pub fn logical_pages(&self) -> usize {
        self.slots.len()
    }

    /// Total physical RAM bytes occupied by the slot directory + aligned compressed frame slab.
    #[inline]
    pub fn physical_bytes(&self) -> usize {
        self.slots.len() * std::mem::size_of::<u64>() + self.slab.len() * 64
    }

    /// Unpadded compressed payload bytes stored inside the slab.
    #[inline]
    pub fn unpadded_payload_bytes(&self) -> usize {
        self.payload_bytes_used
    }

    /// Breakdown `(zero_pages, cow_shared_pages, unique_bdi_frames, unique_raw_frames)`.
    #[inline]
    pub fn frame_counts(&self) -> (usize, usize, usize, usize) {
        (
            self.zero_pages,
            self.cow_shared_pages,
            self.bdi_frames,
            self.raw_frames,
        )
    }

    /// Reads an 8-byte-aligned `u64` at `(page_id, byte_offset)` (`byte_offset + 8 <= 4096`) in O(1).
    #[inline]
    pub fn read_u64(&self, page_id: usize, byte_offset: usize) -> u64 {
        assert!(page_id < self.slots.len(), "page_id out of bounds");
        assert!(
            byte_offset + 8 <= PAGE_SIZE && (byte_offset & 7) == 0,
            "byte_offset must be 8-byte aligned within 4096B page"
        );
        let slot = self.slots[page_id];
        let tag = slot & SLOT_TAG_MASK;
        let frame_off = (slot >> 2) as usize;
        let slab = self.slab_bytes();

        match tag {
            SLOT_ZERO => 0,
            SLOT_RAW => {
                let pos = frame_off + byte_offset;
                u64::from_le_bytes(slab[pos..pos + 8].try_into().unwrap())
            }
            SLOT_BDI => {
                let line_idx = byte_offset >> 6;
                let word_idx = (byte_offset & 63) >> 3;
                let dir_pos = frame_off + line_idx * 2;
                let entry = u16::from_le_bytes([slab[dir_pos], slab[dir_pos + 1]]);
                let mode = (entry & 0x7) as u8;
                let payload_off = frame_off + DIR_BYTES + (((entry >> 3) as usize) << 2);
                let words = decode_bdi_line_u64x8(slab, mode, payload_off);
                words[word_idx]
            }
            _ => unreachable!(),
        }
    }
}

#[inline(always)]
fn splitmix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// True dependent pointer-chasing transition:
/// updates `chain_acc` using the newly decoded `val` and computes
/// `next_byte_idx = (((val ^ mix) as usize) % total_u64s) * 8`.
#[inline(always)]
pub fn dependent_advance(
    val: u64,
    chain_acc: &mut u64,
    step: usize,
    total_u64s: usize,
) -> usize {
    *chain_acc = chain_acc
        .rotate_left(13)
        .wrapping_add(val)
        ^ ((step as u64).wrapping_add(1).wrapping_mul(GOLDEN_GAMMA));
    let mix = splitmix64(*chain_acc ^ (step as u64));
    let next_u64_idx = ((val ^ mix) as usize) % total_u64s;
    next_u64_idx * 8
}

#[inline(always)]
fn initial_chain_state(chain_idx: usize, start_slot: usize, total_u64s: usize) -> (usize, u64) {
    let byte_idx = (start_slot % total_u64s) * 8;
    let acc = (chain_idx as u64)
        .wrapping_add(1)
        .wrapping_mul(GOLDEN_GAMMA);
    (byte_idx, acc)
}

#[inline(always)]
fn fold_chain_checksum(global: &mut u64, chain_acc: u64) {
    // Commutative & associative combination so out-of-order chain completion in AMAC
    // yields the exact same 64-bit checksum as serial execution.
    *global = global.wrapping_add(splitmix64(chain_acc));
}

/// Naive 1-chain-at-a-time dependent pointer chasing directly over [`VirtualRamPool`].
///
/// Returns `(checksum, per_step_latencies_ns)`.
pub fn chase_serial_dependent(
    pool: &VirtualRamPool,
    start_slots: &[usize],
    steps_per_chain: usize,
) -> (u64, Vec<f64>) {
    let logical_pages = pool.stats().logical_pages;
    if logical_pages == 0 || start_slots.is_empty() || steps_per_chain == 0 {
        return (0, Vec::new());
    }
    let total_u64s = logical_pages * U64S_PER_PAGE;
    let mut global_checksum = 0u64;

    // Ensure each timed sample spans >= 64 hops so Windows 100ns QPC granularity has < 1% jitter.
    let chains_per_sample = (64 / steps_per_chain.max(1)).max(1);
    let mut latencies_ns = Vec::with_capacity((start_slots.len() + chains_per_sample - 1) / chains_per_sample);

    let mut batch_start = Instant::now();
    let mut batch_hops = 0usize;

    for (c_idx, &start_slot) in start_slots.iter().enumerate() {
        if batch_hops == 0 {
            batch_start = Instant::now();
        }
        let (mut byte_idx, mut chain_acc) = initial_chain_state(c_idx, start_slot, total_u64s);

        for step in 0..steps_per_chain {
            let page_id = PageId((byte_idx >> 12) as u32);
            let in_page = byte_idx & (PAGE_SIZE - 1);
            let val = pool
                .read_u64(page_id, in_page)
                .expect("resident page required for pointer chasing");
            byte_idx = dependent_advance(val, &mut chain_acc, step, total_u64s);
        }

        fold_chain_checksum(&mut global_checksum, chain_acc);
        batch_hops += steps_per_chain;

        if ((c_idx + 1) % chains_per_sample == 0) || (c_idx + 1 == start_slots.len()) {
            let elapsed_ns = batch_start.elapsed().as_secs_f64() * 1e9;
            latencies_ns.push(elapsed_ns / (batch_hops as f64));
            batch_hops = 0;
        }
    }

    (global_checksum, latencies_ns)
}

/// Naive 1-chain-at-a-time dependent pointer chasing over [`CompactBdiArena`] (without software prefetch).
///
/// Isolates pure AMAC 3-stage MLP gain on the exact same compact data layout and returns
/// the exact same checksum as [`chase_serial_dependent`] and [`chase_amac_prefetched`].
pub fn chase_serial_arena(
    arena: &CompactBdiArena,
    start_slots: &[usize],
    steps_per_chain: usize,
) -> (u64, Vec<f64>) {
    let logical_pages = arena.logical_pages();
    if logical_pages == 0 || start_slots.is_empty() || steps_per_chain == 0 {
        return (0, Vec::new());
    }
    let total_u64s = logical_pages * U64S_PER_PAGE;
    let mut global_checksum = 0u64;

    let chains_per_sample = (64 / steps_per_chain.max(1)).max(1);
    let mut latencies_ns =
        Vec::with_capacity((start_slots.len() + chains_per_sample - 1) / chains_per_sample);

    let mut batch_start = Instant::now();
    let mut batch_hops = 0usize;

    for (c_idx, &start_slot) in start_slots.iter().enumerate() {
        if batch_hops == 0 {
            batch_start = Instant::now();
        }
        let (mut byte_idx, mut chain_acc) = initial_chain_state(c_idx, start_slot, total_u64s);

        for step in 0..steps_per_chain {
            let page_id = byte_idx >> 12;
            let in_page = byte_idx & (PAGE_SIZE - 1);
            let val = arena.read_u64(page_id, in_page);
            byte_idx = dependent_advance(val, &mut chain_acc, step, total_u64s);
        }

        fold_chain_checksum(&mut global_checksum, chain_acc);
        batch_hops += steps_per_chain;

        if ((c_idx + 1) % chains_per_sample == 0) || (c_idx + 1 == start_slots.len()) {
            let elapsed_ns = batch_start.elapsed().as_secs_f64() * 1e9;
            latencies_ns.push(elapsed_ns / (batch_hops as f64));
            batch_hops = 0;
        }
    }

    (global_checksum, latencies_ns)
}

#[derive(Clone, Copy)]
struct AmacLane {
    active: bool,
    /// `0` = Stage 0 (read slot & prefetch BDI 128B directory),
    /// `1` = Stage 1 (read BDI directory entry & prefetch exact compressed cache-line payload),
    /// `2` = Stage 2 (decode 64B BDI cache line in L1d, advance dependent pointer & prefetch next slot).
    stage: u8,
    bdi_mode: u8,
    word_idx: u8,
    tag: u8,
    step: usize,
    byte_idx: usize,
    frame_or_payload_off: usize,
    chain_acc: u64,
}

impl Default for AmacLane {
    fn default() -> Self {
        Self {
            active: false,
            stage: 0,
            bdi_mode: 0,
            word_idx: 0,
            tag: 0,
            step: 0,
            byte_idx: 0,
            frame_or_payload_off: 0,
            chain_acc: 0,
        }
    }
}

/// 3-Stage AMAC (Asynchronous Memory Access Chaining) software-prefetched dependent pointer
/// chasing over [`CompactBdiArena`].
///
/// Interleaves `GROUP` (e.g., `8` or `16`) independent dependent chains simultaneously:
/// - **Stage 0**: Reads prefetched compact slot entry and issues `_mm_prefetch` (`_MM_HINT_T0`)
///   on the BDI 128-byte header cache line (or raw target cache line).
/// - **Stage 1**: Reads the 2-byte `u16` BDI directory entry and issues `_mm_prefetch` (`_MM_HINT_T0`)
///   on the exact compressed cache-line payload in the arena slab.
/// - **Stage 2**: Decodes the 64-byte BDI cache line from L1d, extracts the `u64`, advances the
///   dependent pointer (`next_byte_idx`), and prefetches the next page's slot entry.
///
/// Returns `(checksum, sampled_step_latencies_ns)` with a **bit-exact identical checksum**
/// to [`chase_serial_dependent`] and [`chase_serial_arena`].
pub fn chase_amac_prefetched<const GROUP: usize>(
    arena: &CompactBdiArena,
    start_slots: &[usize],
    steps_per_chain: usize,
) -> (u64, Vec<f64>) {
    assert!(GROUP >= 1, "AMAC GROUP size must be >= 1");
    let logical_pages = arena.logical_pages();
    if logical_pages == 0 || start_slots.is_empty() || steps_per_chain == 0 {
        return (0, Vec::new());
    }

    let total_u64s = logical_pages * U64S_PER_PAGE;
    let slots = &*arena.slots;
    let slab = arena.slab_bytes();
    let slots_ptr = slots.as_ptr();
    let slab_ptr = slab.as_ptr();

    let mut lanes = [AmacLane::default(); GROUP];
    let mut next_chain_idx = 0usize;
    let mut active_count = 0usize;

    // Seed up to GROUP initial chains into Stage 0 and prefetch their slot table entries.
    for lane in lanes.iter_mut() {
        if next_chain_idx >= start_slots.len() {
            break;
        }
        let c_idx = next_chain_idx;
        next_chain_idx += 1;
        let (byte_idx, chain_acc) = initial_chain_state(c_idx, start_slots[c_idx], total_u64s);
        let page_id = byte_idx >> 12;
        prefetch_l1(slots_ptr.wrapping_add(page_id) as *const u8);
        *lane = AmacLane {
            active: true,
            stage: 0,
            bdi_mode: 0,
            word_idx: 0,
            tag: 0,
            step: 0,
            byte_idx,
            frame_or_payload_off: 0,
            chain_acc,
        };
        active_count += 1;
    }

    let mut global_checksum = 0u64;
    let sample_hop_target = 128usize.max(GROUP * 8);
    let mut latencies_ns =
        Vec::with_capacity((start_slots.len() * steps_per_chain) / sample_hop_target + 2);

    let mut epoch_start = Instant::now();
    let mut epoch_hops = 0usize;

    while active_count > 0 {
        for lane in lanes.iter_mut() {
            if !lane.active {
                continue;
            }

            match lane.stage {
                // Stage 0: Slot entry is in L1d -> read slot & prefetch BDI 128B directory cache line.
                0 => {
                    let page_id = lane.byte_idx >> 12;
                    let in_page = lane.byte_idx & (PAGE_SIZE - 1);
                    let line_idx = in_page >> 6;
                    lane.word_idx = ((in_page & 63) >> 3) as u8;

                    let slot = slots[page_id];
                    let tag = (slot & SLOT_TAG_MASK) as u8;
                    let frame_off = (slot >> 2) as usize;
                    lane.tag = tag;

                    match tag as u64 {
                        SLOT_BDI => {
                            let dir_pos = frame_off + line_idx * 2;
                            prefetch_l1(slab_ptr.wrapping_add(dir_pos));
                            lane.frame_or_payload_off = frame_off;
                            lane.stage = 1;
                        }
                        SLOT_RAW => {
                            let target_line_off = frame_off + (in_page & !63);
                            prefetch_l1(slab_ptr.wrapping_add(target_line_off));
                            lane.frame_or_payload_off = target_line_off;
                            // Raw page has no BDI directory indirection; Still wait 1 stage or go via Stage 1 no-op so prefetch distance stays uniform.
                            lane.stage = 1;
                        }
                        _ => {
                            // SLOT_ZERO: zero DRAM bytes needed; proceed straight through ring.
                            lane.frame_or_payload_off = 0;
                            lane.stage = 2;
                        }
                    }
                }

                // Stage 1: BDI 128B directory is in L1d -> read u16 entry & prefetch exact compressed cache-line payload.
                1 => {
                    if (lane.tag as u64) == SLOT_BDI {
                        let line_idx = (lane.byte_idx & (PAGE_SIZE - 1)) >> 6;
                        let frame_off = lane.frame_or_payload_off;
                        let dir_pos = frame_off + line_idx * 2;
                        let entry = u16::from_le_bytes([slab[dir_pos], slab[dir_pos + 1]]);
                        let mode = (entry & 0x7) as u8;
                        let payload_off = frame_off + DIR_BYTES + (((entry >> 3) as usize) << 2);
                        let payload_len = bdi_mode_payload_len(mode);

                        if payload_len > 0 {
                            prefetch_l1(slab_ptr.wrapping_add(payload_off));
                            if ((payload_off & 63) + payload_len) > 64 {
                                prefetch_l1(slab_ptr.wrapping_add(payload_off + 64));
                            }
                        }
                        lane.bdi_mode = mode;
                        lane.frame_or_payload_off = payload_off;
                    }
                    lane.stage = 2;
                }

                // Stage 2: Compressed cache-line payload is in L1d -> decode 64B line, advance dependent pointer, prefetch next slot.
                _ => {
                    let val = match lane.tag as u64 {
                        SLOT_ZERO => 0,
                        SLOT_RAW => {
                            let off = lane.frame_or_payload_off + ((lane.word_idx as usize) * 8);
                            u64::from_le_bytes(slab[off..off + 8].try_into().unwrap())
                        }
                        _ => {
                            let words = decode_bdi_line_u64x8(
                                slab,
                                lane.bdi_mode,
                                lane.frame_or_payload_off,
                            );
                            words[lane.word_idx as usize]
                        }
                    };

                    let next_byte_idx = dependent_advance(
                        val,
                        &mut lane.chain_acc,
                        lane.step,
                        total_u64s,
                    );
                    lane.step += 1;
                    epoch_hops += 1;

                    if lane.step < steps_per_chain {
                        lane.byte_idx = next_byte_idx;
                        lane.stage = 0;
                        let next_page_id = next_byte_idx >> 12;
                        prefetch_l1(slots_ptr.wrapping_add(next_page_id) as *const u8);
                    } else {
                        fold_chain_checksum(&mut global_checksum, lane.chain_acc);
                        if next_chain_idx < start_slots.len() {
                            let c_idx = next_chain_idx;
                            next_chain_idx += 1;
                            let (byte_idx, chain_acc) =
                                initial_chain_state(c_idx, start_slots[c_idx], total_u64s);
                            let page_id = byte_idx >> 12;
                            prefetch_l1(slots_ptr.wrapping_add(page_id) as *const u8);
                            lane.stage = 0;
                            lane.step = 0;
                            lane.byte_idx = byte_idx;
                            lane.chain_acc = chain_acc;
                        } else {
                            lane.active = false;
                            active_count -= 1;
                        }
                    }
                }
            }
        }

        if epoch_hops >= sample_hop_target {
            let elapsed_ns = epoch_start.elapsed().as_secs_f64() * 1e9;
            latencies_ns.push(elapsed_ns / (epoch_hops as f64));
            epoch_hops = 0;
            epoch_start = Instant::now();
        }
    }

    if epoch_hops > 0 {
        let elapsed_ns = epoch_start.elapsed().as_secs_f64() * 1e9;
        latencies_ns.push(elapsed_ns / (epoch_hops as f64));
    }

    (global_checksum, latencies_ns)
}
