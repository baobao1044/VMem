// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! 4 KB Random-Access Virtual RAM Expander combining Zero-Page elision,
//! Exact Copy-on-Write (CoW) page deduplication, O(1) BDI cache-line compression,
//! and monotonic access-tick tracking for cold-page eviction & swap restoration.

use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::mem::{self, size_of};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::bdi::{BdiPage, CACHE_LINES_PER_PAGE, CACHE_LINE_SIZE, PAGE_SIZE};

/// Low-bit lazy CLOCK read flag (`bit 0 = 1`) paired with even mutation epochs (`clock += 2`),
/// enabling zero-RMW shared `&self` read tracking while preserving strict chronological causality
/// across interleaved reads, writes, allocations, swap restorations, and multi-wave evictions.
const CLOCK_READ_OFFSET: u64 = 1;
const CLOCK_EPOCH_STEP: u64 = 2;

/// Handle identifying a logical 4 KB virtual page inside [`VirtualRamPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PageId(pub u32);

/// Telemetry and memory accounting snapshot of a [`VirtualRamPool`].
#[derive(Debug, Clone)]
pub struct PoolStats {
    pub logical_pages: usize,
    pub logical_bytes: usize,
    pub physical_ram_bytes: usize,
    pub capacity_multiplier: f64,
    pub zero_pages: usize,
    pub cow_shared_pages: usize,
    pub bdi_compressed_pages: usize,
    pub raw_pages: usize,
    pub spilled_pages: usize,
    pub unique_cow_frames: usize,
}

#[derive(Debug)]
enum FrameData {
    Bdi(BdiPage),
    Raw(Box<[u8; PAGE_SIZE]>),
}

impl FrameData {
    #[inline]
    fn decode_full(&self) -> [u8; PAGE_SIZE] {
        match self {
            Self::Bdi(bdi) => bdi.decode_full(),
            Self::Raw(raw) => **raw,
        }
    }

    #[inline]
    fn read_cache_line(&self, line_idx: usize) -> [u8; CACHE_LINE_SIZE] {
        match self {
            Self::Bdi(bdi) => bdi.decode_cache_line(line_idx),
            Self::Raw(raw) => {
                let mut out = [0u8; CACHE_LINE_SIZE];
                let s = line_idx * CACHE_LINE_SIZE;
                out.copy_from_slice(&raw[s..s + CACHE_LINE_SIZE]);
                out
            }
        }
    }

    #[inline]
    fn read_u64(&self, byte_offset: usize) -> u64 {
        match self {
            Self::Bdi(bdi) => bdi.read_u64(byte_offset),
            Self::Raw(raw) => {
                u64::from_le_bytes(raw[byte_offset..byte_offset + 8].try_into().unwrap())
            }
        }
    }

    #[inline]
    fn equals_raw_page(&self, data: &[u8; PAGE_SIZE]) -> bool {
        match self {
            Self::Bdi(bdi) => bdi.equals_raw_page(data),
            Self::Raw(raw) => hyperram_simd::pages_equal(&**raw, data),
        }
    }
}

#[derive(Debug)]
struct CowFrame {
    hash: u64,
    refcount: u32,
    /// XOR of all `PageId::0` values currently sharing this frame.
    /// When `refcount` drops from 2 to 1, `owner_xor` equals the sole surviving `PageId::0` in O(1).
    owner_xor: u32,
    data: FrameData,
}

#[derive(Debug)]
enum SlotKind {
    Zero,
    Spilled,
    Bdi { hash: u64, page: BdiPage },
    Raw { hash: u64, page: Box<[u8; PAGE_SIZE]> },
    Cow { frame_id: u32 },
}

#[derive(Debug)]
struct PageSlot {
    kind: SlotKind,
    last_access_tick: AtomicU64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DedupTarget {
    UniquePage(PageId),
    CowFrame(u32),
}

#[derive(Debug, Clone)]
enum DedupBucket {
    Single(DedupTarget),
    Collision(Vec<DedupTarget>),
}

#[inline]
fn is_zero_page(page: &[u8; PAGE_SIZE]) -> bool {
    hyperram_simd::is_zero_page(page)
}

/// High-throughput 16-lane AVX2 64-bit hash over all 4,096 bytes of a page (with bit-identical scalar fallback).
#[inline]
fn hash_page_4k(page: &[u8; PAGE_SIZE]) -> u64 {
    hyperram_simd::fast_page_hash64(page)
}

/// 4 KB Virtual RAM Pool supporting Zero-Page elision, Exact CoW Page Deduplication,
/// O(1) BDI cache-line compression, and LRU tick-based cold page eviction.
#[derive(Debug)]
pub struct VirtualRamPool {
    pages: Vec<PageSlot>,
    cow_frames: Vec<Option<CowFrame>>,
    free_cow_frames: Vec<u32>,
    dedup_index: HashMap<u64, DedupBucket>,
    clock: AtomicU64,

    // Running O(1) accounting counters
    zero_pages: usize,
    cow_shared_pages: usize,
    bdi_compressed_pages: usize,
    raw_pages: usize,
    spilled_pages: usize,
    unique_cow_frames: usize,
    dedup_entries: usize,
    payload_ram_bytes: usize,
}

impl Default for VirtualRamPool {
    fn default() -> Self {
        Self::new()
    }
}

impl VirtualRamPool {
    /// Creates an empty [`VirtualRamPool`].
    pub fn new() -> Self {
        Self {
            pages: Vec::new(),
            cow_frames: Vec::new(),
            free_cow_frames: Vec::new(),
            dedup_index: HashMap::new(),
            clock: AtomicU64::new(0),
            zero_pages: 0,
            cow_shared_pages: 0,
            bdi_compressed_pages: 0,
            raw_pages: 0,
            spilled_pages: 0,
            unique_cow_frames: 0,
            dedup_entries: 0,
            payload_ram_bytes: 0,
        }
    }

    #[inline]
    fn next_tick_mut(&mut self) -> u64 {
        let clock = self.clock.get_mut();
        *clock += CLOCK_EPOCH_STEP;
        *clock
    }

    #[inline]
    fn touch_slot_mut(&mut self, idx: usize) {
        let tick = self.next_tick_mut();
        *self.pages[idx].last_access_tick.get_mut() = tick;
    }

    /// Lazy CLOCK epoch update: performs **zero** atomic RMW (`fetch_add`) on `self.clock`
    /// and **zero** cache-line writes once the page has been marked at `epoch | 1`,
    /// keeping hot read cache lines in MESI Shared (`S`) state across all CPU cores while
    /// strictly ordering reads after prior `<= epoch` writes/allocations and before future
    /// `>= epoch + 2` writes/allocations/restorations.
    #[inline]
    fn touch_slot_shared(&self, idx: usize) {
        let slot_tick = &self.pages[idx].last_access_tick;
        let cur = slot_tick.load(Ordering::Relaxed);
        let target = self.clock.load(Ordering::Relaxed) | CLOCK_READ_OFFSET;
        if cur < target {
            slot_tick.store(target, Ordering::Relaxed);
        }
    }

    fn target_equals(&self, target: DedupTarget, data: &[u8; PAGE_SIZE]) -> bool {
        match target {
            DedupTarget::UniquePage(pid) => match &self.pages[pid.0 as usize].kind {
                SlotKind::Bdi { page, .. } => page.equals_raw_page(data),
                SlotKind::Raw { page, .. } => hyperram_simd::pages_equal(&**page, data),
                _ => unreachable!("dedup_index UniquePage must reference Bdi or Raw slot"),
            },
            DedupTarget::CowFrame(fid) => {
                let frame = self.cow_frames[fid as usize]
                    .as_ref()
                    .expect("dedup_index CowFrame must reference active frame");
                frame.data.equals_raw_page(data)
            }
        }
    }

    fn find_matching_target(&self, hash: u64, data: &[u8; PAGE_SIZE]) -> Option<DedupTarget> {
        let bucket = self.dedup_index.get(&hash)?;
        match bucket {
            DedupBucket::Single(target) => {
                if self.target_equals(*target, data) {
                    Some(*target)
                } else {
                    None
                }
            }
            DedupBucket::Collision(list) => {
                list.iter().copied().find(|&t| self.target_equals(t, data))
            }
        }
    }

    fn dedup_insert(&mut self, hash: u64, target: DedupTarget) {
        match self.dedup_index.entry(hash) {
            Entry::Vacant(v) => {
                v.insert(DedupBucket::Single(target));
            }
            Entry::Occupied(mut o) => match o.get_mut() {
                DedupBucket::Single(existing) => {
                    let prev = *existing;
                    *o.get_mut() = DedupBucket::Collision(vec![prev, target]);
                }
                DedupBucket::Collision(list) => {
                    list.push(target);
                }
            },
        }
        self.dedup_entries += 1;
    }

    fn dedup_replace(&mut self, hash: u64, old_target: DedupTarget, new_target: DedupTarget) {
        let bucket = self
            .dedup_index
            .get_mut(&hash)
            .expect("hash missing in dedup_replace");
        match bucket {
            DedupBucket::Single(existing) => {
                debug_assert_eq!(*existing, old_target);
                *existing = new_target;
            }
            DedupBucket::Collision(list) => {
                let entry = list
                    .iter_mut()
                    .find(|t| **t == old_target)
                    .expect("old_target missing in collision bucket");
                *entry = new_target;
            }
        }
    }

    fn dedup_remove(&mut self, hash: u64, target: DedupTarget) {
        if let Entry::Occupied(mut o) = self.dedup_index.entry(hash) {
            let remove_key = match o.get_mut() {
                DedupBucket::Single(existing) => {
                    debug_assert_eq!(*existing, target);
                    true
                }
                DedupBucket::Collision(list) => {
                    let pos = list
                        .iter()
                        .position(|&t| t == target)
                        .expect("target missing in collision bucket");
                    list.swap_remove(pos);
                    if list.len() == 1 {
                        let sole = list[0];
                        *o.get_mut() = DedupBucket::Single(sole);
                        false
                    } else {
                        list.is_empty()
                    }
                }
            };
            if remove_key {
                o.remove();
            }
            self.dedup_entries -= 1;
        } else {
            unreachable!("hash missing in dedup_remove");
        }
    }

    fn alloc_cow_frame(&mut self, frame: CowFrame) -> u32 {
        if let Some(fid) = self.free_cow_frames.pop() {
            self.cow_frames[fid as usize] = Some(frame);
            fid
        } else {
            let fid = u32::try_from(self.cow_frames.len()).expect("CowFrame table overflow");
            self.cow_frames.push(Some(frame));
            fid
        }
    }

    /// Attaches `data` into `pid`, assuming `self.pages[pid]` currently holds an uncounted placeholder (`Spilled`).
    fn attach_into_uncounted_slot(&mut self, pid: PageId, data: &[u8; PAGE_SIZE]) {
        let idx = pid.0 as usize;

        if is_zero_page(data) {
            self.pages[idx].kind = SlotKind::Zero;
            self.zero_pages += 1;
            return;
        }

        let hash = hash_page_4k(data);

        if let Some(matched) = self.find_matching_target(hash, data) {
            match matched {
                DedupTarget::CowFrame(fid) => {
                    let frame = self.cow_frames[fid as usize]
                        .as_mut()
                        .expect("active CowFrame");
                    frame.refcount += 1;
                    frame.owner_xor ^= pid.0;
                    self.pages[idx].kind = SlotKind::Cow { frame_id: fid };
                    self.cow_shared_pages += 1;
                    return;
                }
                DedupTarget::UniquePage(other_pid) => {
                    let other_idx = other_pid.0 as usize;
                    let old_other = mem::replace(&mut self.pages[other_idx].kind, SlotKind::Spilled);
                    let frame_data = match old_other {
                        SlotKind::Bdi { page, .. } => {
                            self.bdi_compressed_pages -= 1;
                            FrameData::Bdi(page)
                        }
                        SlotKind::Raw { page, .. } => {
                            self.raw_pages -= 1;
                            FrameData::Raw(page)
                        }
                        _ => unreachable!("UniquePage must be Bdi or Raw"),
                    };

                    let fid = self.alloc_cow_frame(CowFrame {
                        hash,
                        refcount: 2,
                        owner_xor: other_pid.0 ^ pid.0,
                        data: frame_data,
                    });
                    self.pages[other_idx].kind = SlotKind::Cow { frame_id: fid };
                    self.pages[idx].kind = SlotKind::Cow { frame_id: fid };
                    self.dedup_replace(
                        hash,
                        DedupTarget::UniquePage(other_pid),
                        DedupTarget::CowFrame(fid),
                    );
                    self.unique_cow_frames += 1;
                    self.cow_shared_pages += 2;
                    return;
                }
            }
        }

        if let Some(bdi) = BdiPage::encode(data) {
            self.payload_ram_bytes += bdi.compressed_bytes();
            self.bdi_compressed_pages += 1;
            self.pages[idx].kind = SlotKind::Bdi { hash, page: bdi };
        } else {
            self.payload_ram_bytes += PAGE_SIZE;
            self.raw_pages += 1;
            self.pages[idx].kind = SlotKind::Raw {
                hash,
                page: Box::new(*data),
            };
        }
        self.dedup_insert(hash, DedupTarget::UniquePage(pid));
    }

    /// Detaches and frees `pid`'s resident payload (if any), leaving the slot in `SlotKind::Spilled`
    /// and accounted for in `self.spilled_pages`.
    fn detach_to_spilled(&mut self, pid: PageId) {
        let idx = pid.0 as usize;
        let prev = mem::replace(&mut self.pages[idx].kind, SlotKind::Spilled);

        match prev {
            SlotKind::Spilled => {
                // Already counted in `self.spilled_pages`.
                return;
            }
            SlotKind::Zero => {
                self.zero_pages -= 1;
            }
            SlotKind::Bdi { hash, page } => {
                self.bdi_compressed_pages -= 1;
                self.payload_ram_bytes -= page.compressed_bytes();
                self.dedup_remove(hash, DedupTarget::UniquePage(pid));
            }
            SlotKind::Raw { hash, .. } => {
                self.raw_pages -= 1;
                self.payload_ram_bytes -= PAGE_SIZE;
                self.dedup_remove(hash, DedupTarget::UniquePage(pid));
            }
            SlotKind::Cow { frame_id: fid } => {
                self.cow_shared_pages -= 1;
                let (new_refcount, survivor_raw) = {
                    let frame = self.cow_frames[fid as usize]
                        .as_mut()
                        .expect("active CowFrame");
                    frame.refcount -= 1;
                    frame.owner_xor ^= pid.0;
                    (frame.refcount, frame.owner_xor)
                };

                if new_refcount == 1 {
                    let survivor = PageId(survivor_raw);
                    let removed_frame = self.cow_frames[fid as usize]
                        .take()
                        .expect("active CowFrame");
                    self.free_cow_frames.push(fid);
                    self.unique_cow_frames -= 1;
                    self.cow_shared_pages -= 1;

                    self.dedup_replace(
                        removed_frame.hash,
                        DedupTarget::CowFrame(fid),
                        DedupTarget::UniquePage(survivor),
                    );

                    match removed_frame.data {
                        FrameData::Bdi(bdi) => {
                            self.bdi_compressed_pages += 1;
                            self.pages[survivor.0 as usize].kind = SlotKind::Bdi {
                                hash: removed_frame.hash,
                                page: bdi,
                            };
                        }
                        FrameData::Raw(raw) => {
                            self.raw_pages += 1;
                            self.pages[survivor.0 as usize].kind = SlotKind::Raw {
                                hash: removed_frame.hash,
                                page: raw,
                            };
                        }
                    }
                }
            }
        }

        self.spilled_pages += 1;
    }

    #[inline]
    fn decode_resident_slot(&self, idx: usize) -> Option<[u8; PAGE_SIZE]> {
        match &self.pages[idx].kind {
            SlotKind::Spilled => None,
            SlotKind::Zero => Some([0u8; PAGE_SIZE]),
            SlotKind::Bdi { page, .. } => Some(page.decode_full()),
            SlotKind::Raw { page, .. } => Some(**page),
            SlotKind::Cow { frame_id } => {
                let frame = self.cow_frames[*frame_id as usize]
                    .as_ref()
                    .expect("active CowFrame");
                Some(frame.data.decode_full())
            }
        }
    }

    /// Allocates a new logical 4 KB page, automatically applying Zero-Page elision,
    /// Exact CoW deduplication, or BDI cache-line compression.
    pub fn alloc_page(&mut self, data: &[u8; PAGE_SIZE]) -> PageId {
        let raw_id = u32::try_from(self.pages.len()).expect("PageId u32 overflow");
        let pid = PageId(raw_id);
        let tick = self.next_tick_mut();
        self.pages.push(PageSlot {
            kind: SlotKind::Spilled,
            last_access_tick: AtomicU64::new(tick),
        });
        self.attach_into_uncounted_slot(pid, data);
        pid
    }

    /// Reads and reconstructs the full 4 KB page if resident (`None` if invalid `PageId` or `Spilled`).
    pub fn read_page(&mut self, id: PageId) -> Option<[u8; PAGE_SIZE]> {
        let idx = id.0 as usize;
        if idx >= self.pages.len() {
            return None;
        }
        let page = self.decode_resident_slot(idx)?;
        self.touch_slot_mut(idx);
        Some(page)
    }

    /// Reads and reconstructs the full 4 KB page under a shared `&self` reference using lazy CLOCK tracking.
    pub fn read_page_shared(&self, id: PageId) -> Option<[u8; PAGE_SIZE]> {
        let idx = id.0 as usize;
        if idx >= self.pages.len() {
            return None;
        }
        let page = self.decode_resident_slot(idx)?;
        self.touch_slot_shared(idx);
        Some(page)
    }

    /// Reconstructs the full 4 KB page under `&self` without modifying its CLOCK access timestamp
    /// (ideal for bulk arena snapshotting without perturbing cold-page eviction order).
    pub fn peek_page(&self, id: PageId) -> Option<[u8; PAGE_SIZE]> {
        let idx = id.0 as usize;
        if idx >= self.pages.len() {
            return None;
        }
        self.decode_resident_slot(idx)
    }

    /// Returns `true` in O(1) iff `id` currently shares a refcounted Copy-on-Write (`CowFrame`) slot.
    #[inline]
    pub fn is_page_cow_shared(&self, id: PageId) -> bool {
        let idx = id.0 as usize;
        matches!(
            self.pages.get(idx).map(|s| &s.kind),
            Some(SlotKind::Cow { .. })
        )
    }

    /// Reads ONLY a single 64-byte cache line (`line_idx < 64`) in O(1) without full-page decompression.
    pub fn read_cache_line(&self, id: PageId, line_idx: usize) -> Option<[u8; CACHE_LINE_SIZE]> {
        let idx = id.0 as usize;
        if idx >= self.pages.len() || line_idx >= CACHE_LINES_PER_PAGE {
            return None;
        }
        let line = match &self.pages[idx].kind {
            SlotKind::Spilled => return None,
            SlotKind::Zero => [0u8; CACHE_LINE_SIZE],
            SlotKind::Bdi { page, .. } => page.decode_cache_line(line_idx),
            SlotKind::Raw { page, .. } => {
                let mut out = [0u8; CACHE_LINE_SIZE];
                let s = line_idx * CACHE_LINE_SIZE;
                out.copy_from_slice(&page[s..s + CACHE_LINE_SIZE]);
                out
            }
            SlotKind::Cow { frame_id } => {
                let frame = self.cow_frames[*frame_id as usize]
                    .as_ref()
                    .expect("active CowFrame");
                frame.data.read_cache_line(line_idx)
            }
        };
        self.touch_slot_shared(idx);
        Some(line)
    }

    /// Reads a little-endian `u64` at `byte_offset` (`byte_offset + 8 <= 4096`) in O(1),
    /// decoding ONLY the target cache line.
    #[inline]
    pub fn read_u64(&self, id: PageId, byte_offset: usize) -> Option<u64> {
        let idx = id.0 as usize;
        if idx >= self.pages.len() || byte_offset + 8 > PAGE_SIZE {
            return None;
        }
        let val = match &self.pages[idx].kind {
            SlotKind::Spilled => return None,
            SlotKind::Zero => 0,
            SlotKind::Bdi { page, .. } => page.read_u64(byte_offset),
            SlotKind::Raw { page, .. } => {
                u64::from_le_bytes(page[byte_offset..byte_offset + 8].try_into().unwrap())
            }
            SlotKind::Cow { frame_id } => {
                let frame = self.cow_frames[*frame_id as usize]
                    .as_ref()
                    .expect("active CowFrame");
                frame.data.read_u64(byte_offset)
            }
        };
        self.touch_slot_shared(idx);
        Some(val)
    }

    /// Overwrites logical page `id` with `new_data`, cleanly detaching any shared CoW refcount
    /// without mutating sibling pages. Returns `false` only if `id` is out of bounds.
    pub fn write_page(&mut self, id: PageId, new_data: &[u8; PAGE_SIZE]) -> bool {
        let idx = id.0 as usize;
        if idx >= self.pages.len() {
            return false;
        }
        self.detach_to_spilled(id);
        self.spilled_pages -= 1;
        self.attach_into_uncounted_slot(id, new_data);
        self.touch_slot_mut(idx);
        true
    }

    /// Selects up to `count` least-recently-accessed resident pages (prioritizing payload-bearing
    /// pages before zero-byte `Zero` pages), materializes their 4 KB contents for swap spilling,
    /// marks their slots as `Spilled`, and frees their in-RAM payloads.
    pub fn evict_coldest_pages(&mut self, count: usize) -> Vec<(PageId, [u8; PAGE_SIZE])> {
        if count == 0 {
            return Vec::new();
        }

        // Key: (is_zero_page, last_access_tick, raw_page_id)
        let mut candidates: Vec<(bool, u64, u32)> = Vec::with_capacity(
            self.pages.len().saturating_sub(self.spilled_pages),
        );
        for (idx, slot) in self.pages.iter().enumerate() {
            match slot.kind {
                SlotKind::Spilled => continue,
                SlotKind::Zero => {
                    let tick = slot.last_access_tick.load(Ordering::Relaxed);
                    candidates.push((true, tick, idx as u32));
                }
                _ => {
                    let tick = slot.last_access_tick.load(Ordering::Relaxed);
                    candidates.push((false, tick, idx as u32));
                }
            }
        }

        if candidates.is_empty() {
            return Vec::new();
        }

        let take_n = count.min(candidates.len());
        if take_n < candidates.len() {
            candidates.select_nth_unstable(take_n - 1);
            candidates.truncate(take_n);
        }
        candidates.sort_unstable();

        let mut evicted = Vec::with_capacity(take_n);
        for (_, _, raw_id) in candidates {
            let pid = PageId(raw_id);
            let bytes = self
                .decode_resident_slot(raw_id as usize)
                .expect("candidate page must be resident");
            self.detach_to_spilled(pid);
            evicted.push((pid, bytes));
        }

        // Advance CLOCK epoch in O(1) so surviving pages preserve their exact historical order
        // while any page accessed after this eviction wave promotes to the new epoch (`clock | 1`).
        let _ = self.next_tick_mut();

        evicted
    }

    /// Restores a previously `Spilled` page back into RAM (re-applying Zero, CoW, or BDI compression).
    /// Returns `false` if `id` is out of bounds or not currently `Spilled`.
    pub fn restore_spilled_page(&mut self, id: PageId, data: &[u8; PAGE_SIZE]) -> bool {
        let idx = id.0 as usize;
        if idx >= self.pages.len() {
            return false;
        }
        if !matches!(self.pages[idx].kind, SlotKind::Spilled) {
            return false;
        }
        self.spilled_pages -= 1;
        self.attach_into_uncounted_slot(id, data);
        self.touch_slot_mut(idx);
        true
    }

    /// Returns an O(1) memory accounting and compression snapshot of the pool.
    pub fn stats(&self) -> PoolStats {
        let logical_pages = self.pages.len();
        debug_assert_eq!(
            logical_pages,
            self.zero_pages
                + self.cow_shared_pages
                + self.bdi_compressed_pages
                + self.raw_pages
                + self.spilled_pages
        );

        let logical_bytes = logical_pages * PAGE_SIZE;
        let metadata_bytes = (self.pages.len() * size_of::<PageSlot>())
            + (self.unique_cow_frames * size_of::<CowFrame>())
            + (self.dedup_entries * (size_of::<u64>() + size_of::<DedupBucket>()));
        let physical_ram_bytes = self.payload_ram_bytes + metadata_bytes;

        let capacity_multiplier = if physical_ram_bytes == 0 {
            0.0
        } else {
            (logical_bytes as f64) / (physical_ram_bytes as f64)
        };

        PoolStats {
            logical_pages,
            logical_bytes,
            physical_ram_bytes,
            capacity_multiplier,
            zero_pages: self.zero_pages,
            cow_shared_pages: self.cow_shared_pages,
            bdi_compressed_pages: self.bdi_compressed_pages,
            raw_pages: self.raw_pages,
            spilled_pages: self.spilled_pages,
            unique_cow_frames: self.unique_cow_frames,
        }
    }
}
