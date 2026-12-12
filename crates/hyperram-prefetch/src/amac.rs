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

use hyperram_pool::bdi::{
    decode_line_from_slice, encode_page_into, mode_max_prefetch_bytes, read_line_u64_from_slice,
    CACHE_LINES_PER_PAGE, DIR_BYTES, PAGE_SIZE,
};
use hyperram_pool::{PageId, VirtualRamPool};
use hyperram_win11::{LargePageSlab, SlabBackingKind, LARGE_PAGE_BYTES};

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

enum ArenaSlabStorage {
    /// 2 MiB HugePage / LargePage (`MEM_LARGE_PAGES` / `MADV_HUGEPAGE`) or 2 MiB-aligned virtual slab.
    HugeAligned(LargePageSlab),
    /// 64-byte-aligned heap fallback if OS virtual memory reservation is restricted.
    HeapAligned(Box<[AlignedLine]>),
}

/// Contiguous, 64-byte & 2 MiB HugePage-aligned BDI v2 compressed page arena with a flat 8-byte-per-page
/// slot table designed for direct hardware `_mm_prefetch` pointer chasing with minimal TLB misses.
pub struct CompactBdiArena {
    /// Entry `p`: `(byte_offset << 2) | tag`, where `byte_offset` is 64-byte aligned.
    slots: Box<[u64]>,
    /// Contiguous storage slab (2 MiB LargePage / HugePage backed where available).
    slab: ArenaSlabStorage,
    /// Active 64-byte lines populated inside `slab`.
    slab_lines: usize,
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
    hyperram_simd::is_zero_page(page)
}

#[inline]
fn hash_4k(page: &[u8; PAGE_SIZE]) -> u64 {
    hyperram_simd::fast_page_hash64(page)
}

impl CompactBdiArena {
    /// Packs all resident logical pages of a [`VirtualRamPool`] into a contiguous,
    /// 64-byte-aligned compressed BDI arena while preserving Zero-Page elision
    /// and Copy-on-Write frame deduplication.
    pub fn from_pool(pool: &VirtualRamPool) -> Self {
        let logical_pages = pool.stats().logical_pages;
        let mut page_buf = [0u8; PAGE_SIZE];
        Self::build_from_generator(
            logical_pages,
            |pid, dst| {
                let id = PageId(pid as u32);
                if let Some(full) = pool.peek_page(id) {
                    dst.copy_from_slice(&full);
                } else {
                    dst.fill(0);
                }
            },
            &mut page_buf,
        )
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

            let slot_val = if let Some(encoded_len) = encode_page_into(page_buf, &mut scratch)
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

        let slab_lines = lines.len();
        let total_slab_bytes = slab_lines * 64;
        let slab = match LargePageSlab::alloc_bytes_aligned(total_slab_bytes) {
            Ok(mut huge) => {
                if total_slab_bytes > 0 {
                    huge.as_mut_slice()
                        .copy_from_slice(Self::lines_as_bytes(&lines));
                }
                drop(lines);
                ArenaSlabStorage::HugeAligned(huge)
            }
            Err(_) => ArenaSlabStorage::HeapAligned(lines.into_boxed_slice()),
        };

        Self {
            slots: slots.into_boxed_slice(),
            slab,
            slab_lines,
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
        match &self.slab {
            ArenaSlabStorage::HugeAligned(huge) => huge.as_slice(),
            ArenaSlabStorage::HeapAligned(lines) => Self::lines_as_bytes(lines),
        }
    }

    /// Returns the OS HugePage / LargePage backing kind if backed by [`LargePageSlab`].
    #[inline]
    pub fn slab_backing(&self) -> Option<SlabBackingKind> {
        match &self.slab {
            ArenaSlabStorage::HugeAligned(huge) => Some(huge.backing()),
            ArenaSlabStorage::HeapAligned(_) => None,
        }
    }

    /// Returns `true` if the compressed frame slab base pointer is `2 MiB` HugePage-aligned.
    #[inline]
    pub fn is_2m_aligned(&self) -> bool {
        match &self.slab {
            ArenaSlabStorage::HugeAligned(huge) => huge.is_2m_aligned(),
            ArenaSlabStorage::HeapAligned(lines) => {
                ((lines.as_ptr() as usize) & (LARGE_PAGE_BYTES - 1)) == 0
            }
        }
    }

    fn slot_equals_page(slab_bytes: &[u8], slot: u64, raw: &[u8; PAGE_SIZE]) -> bool {
        let tag = slot & SLOT_TAG_MASK;
        let frame_off = (slot >> 2) as usize;
        match tag {
            SLOT_ZERO => is_zero_4k(raw),
            SLOT_RAW => {
                let existing: &[u8; PAGE_SIZE] = slab_bytes[frame_off..frame_off + PAGE_SIZE]
                    .try_into()
                    .unwrap();
                hyperram_simd::pages_equal(existing, raw)
            }
            SLOT_BDI => {
                for line_idx in 0..CACHE_LINES_PER_PAGE {
                    let dir_pos = frame_off + line_idx * 2;
                    let entry = u16::from_le_bytes([slab_bytes[dir_pos], slab_bytes[dir_pos + 1]]);
                    let mode = (entry & 0x7) as u8;
                    let payload_off = frame_off + DIR_BYTES + (((entry >> 3) as usize) << 2);
                    let decoded = decode_line_from_slice(slab_bytes, mode, payload_off);
                    let s = line_idx * 64;
                    if decoded != raw[s..s + 64] {
                        return false;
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
        self.slots.len() * std::mem::size_of::<u64>() + self.slab_lines * 64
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
                read_line_u64_from_slice(slab, mode, payload_off, word_idx)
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
                        let payload_len = mode_max_prefetch_bytes(mode);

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
                        _ => read_line_u64_from_slice(
                            slab,
                            lane.bdi_mode,
                            lane.frame_or_payload_off,
                            lane.word_idx as usize,
                        ),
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
