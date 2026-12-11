// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! 64-Shard Cache-Line/Sector-Padded Multi-Threaded Copy-on-Write Virtual RAM Pool.
//!
//! [`ConcurrentRamPool`] partitions logical `PageId`s across `64` 128-byte-aligned
//! (`#[repr(align(128))]`) `RwLock<VirtualRamPool>` shards so `1..=8+` threads can perform
//! concurrent `read_u64`, `read_cache_line`, `read_page` (all under shared `RwLock::read()`),
//! and `write_page` (exclusive per-shard `RwLock::write()` with exact Copy-on-Write detach
//! accounting and per-operation write latency telemetry) without global lock contention
//! or cross-core L2 spatial-prefetcher false sharing.

use std::array;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{OnceLock, RwLock};
use std::time::Instant;

use hyperram_pool::bdi::{CACHE_LINES_PER_PAGE, CACHE_LINE_SIZE, PAGE_SIZE};
use hyperram_pool::{PageId, VirtualRamPool};

use crate::amac::LatencySummary;

/// Number of independent lock shards in [`ConcurrentRamPool`].
pub const NUM_SHARDS: usize = 64;
const SHARD_MASK: u32 = (NUM_SHARDS as u32) - 1;
const SHARD_SHIFT: u32 = 6; // log2(64)

static ZERO_PAGE_4K: [u8; PAGE_SIZE] = [0u8; PAGE_SIZE];

#[inline]
fn is_zero_page_fast(data: &[u8; PAGE_SIZE]) -> bool {
    let mut off = 0;
    while off < PAGE_SIZE {
        let w0 = u64::from_le_bytes(data[off..off + 8].try_into().unwrap());
        let w1 = u64::from_le_bytes(data[off + 8..off + 16].try_into().unwrap());
        let w2 = u64::from_le_bytes(data[off + 16..off + 24].try_into().unwrap());
        let w3 = u64::from_le_bytes(data[off + 24..off + 32].try_into().unwrap());
        if (w0 | w1 | w2 | w3) != 0 {
            return false;
        }
        off += 32;
    }
    true
}

/// Calibrates invariant TSC ticks-per-nanosecond once per process (~2 ms) on x86_64
/// so individual microsecond `write_page` operations are measured without 100 ns QPC quantization.
fn ns_per_tsc_tick() -> f64 {
    static NS_PER_TICK: OnceLock<f64> = OnceLock::new();
    *NS_PER_TICK.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            let t0 = Instant::now();
            let c0 = core::arch::x86_64::_rdtsc();
            while t0.elapsed().as_micros() < 2_000 {
                core::hint::spin_loop();
            }
            let c1 = core::arch::x86_64::_rdtsc();
            let elapsed_ns = t0.elapsed().as_secs_f64() * 1e9;
            let cycles = c1.saturating_sub(c0).max(1) as f64;
            elapsed_ns / cycles
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            1.0
        }
    })
}

#[inline]
fn measure_op_ns<F, R>(f: F) -> (R, f64)
where
    F: FnOnce() -> R,
{
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let scale = ns_per_tsc_tick();
        let c0 = core::arch::x86_64::_rdtsc();
        let out = f();
        let c1 = core::arch::x86_64::_rdtsc();
        (out, (c1.saturating_sub(c0) as f64) * scale)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let t0 = Instant::now();
        let out = f();
        (out, t0.elapsed().as_secs_f64() * 1e9)
    }
}

struct ShardInner {
    pool: VirtualRamPool,
    write_latencies_ns: Vec<f64>,
}

/// 128-byte sector-aligned shard eliminating both 64B cache-line false sharing
/// and 128B Intel L2 adjacent-line spatial prefetcher false sharing.
#[repr(align(128))]
struct PaddedShard {
    inner: RwLock<ShardInner>,
    read_ops: AtomicU64,
    write_ops: AtomicU64,
    cow_detaches: AtomicU64,
}

impl PaddedShard {
    fn new() -> Self {
        Self {
            inner: RwLock::new(ShardInner {
                pool: VirtualRamPool::new(),
                write_latencies_ns: Vec::new(),
            }),
            read_ops: AtomicU64::new(0),
            write_ops: AtomicU64::new(0),
            cow_detaches: AtomicU64::new(0),
        }
    }
}

/// Aggregated memory, compression, and concurrency telemetry across all 64 shards.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConcurrentPoolMetrics {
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
    pub read_ops: u64,
    pub write_ops: u64,
    pub cow_detaches: u64,
}

/// 64-shard concurrent Copy-on-Write Virtual RAM Pool.
pub struct ConcurrentRamPool {
    shards: Box<[PaddedShard; NUM_SHARDS]>,
    rr_cursor: AtomicU64,
}

impl Default for ConcurrentRamPool {
    fn default() -> Self {
        Self::new()
    }
}

impl ConcurrentRamPool {
    /// Creates a new 64-shard [`ConcurrentRamPool`] and warms the invariant TSC timer calibration.
    pub fn new() -> Self {
        let _ = ns_per_tsc_tick();
        let shards = Box::new(array::from_fn(|_| PaddedShard::new()));
        Self {
            shards,
            rr_cursor: AtomicU64::new(0),
        }
    }

    /// Always returns `64` (`NUM_SHARDS`).
    #[inline]
    pub const fn shard_count(&self) -> usize {
        NUM_SHARDS
    }

    /// Extracts `(shard_idx, shard_local_page_id)` from a global `PageId`.
    #[inline]
    pub const fn decode_page_id(id: PageId) -> (usize, PageId) {
        let shard_idx = (id.0 & SHARD_MASK) as usize;
        let local_id = PageId(id.0 >> SHARD_SHIFT);
        (shard_idx, local_id)
    }

    /// Encodes `(shard_idx, shard_local_page_id)` into a global `PageId`.
    #[inline]
    pub const fn encode_page_id(shard_idx: usize, local_id: PageId) -> PageId {
        debug_assert!(shard_idx < NUM_SHARDS);
        PageId((local_id.0 << SHARD_SHIFT) | (shard_idx as u32))
    }

    /// Allocates a new 4 KB logical page using lock-free round-robin shard distribution.
    pub fn alloc_page(&self, data: &[u8; PAGE_SIZE]) -> PageId {
        let shard_idx = (self.rr_cursor.fetch_add(1, Ordering::Relaxed) as usize) & (NUM_SHARDS - 1);
        self.alloc_page_in_shard(shard_idx, data)
    }

    /// Allocates a new 4 KB logical page inside a specific shard `shard_idx` (`0..64`).
    ///
    /// Allocating identical pages in the same shard enables immediate intra-shard Copy-on-Write
    /// frame deduplication inside that shard's [`VirtualRamPool`].
    pub fn alloc_page_in_shard(&self, shard_idx: usize, data: &[u8; PAGE_SIZE]) -> PageId {
        assert!(shard_idx < NUM_SHARDS, "shard_idx {shard_idx} >= {NUM_SHARDS}");
        let shard = &self.shards[shard_idx];
        let mut guard = shard.inner.write().expect("shard RwLock poisoned");
        let local_id = guard.pool.alloc_page(data);
        Self::encode_page_id(shard_idx, local_id)
    }

    /// Concurrent O(1) `u64` random read under a shared per-shard `RwLock::read()` guard.
    #[inline]
    pub fn read_u64(&self, id: PageId, byte_offset: usize) -> Option<u64> {
        let (shard_idx, local_id) = Self::decode_page_id(id);
        let shard = &self.shards[shard_idx];
        let out = {
            let guard = shard.inner.read().expect("shard RwLock poisoned");
            guard.pool.read_u64(local_id, byte_offset)
        };
        if out.is_some() {
            shard.read_ops.fetch_add(1, Ordering::Relaxed);
        }
        out
    }

    /// Concurrent O(1) 64-byte cache-line read under a shared per-shard `RwLock::read()` guard.
    #[inline]
    pub fn read_cache_line(&self, id: PageId, line_idx: usize) -> Option<[u8; CACHE_LINE_SIZE]> {
        let (shard_idx, local_id) = Self::decode_page_id(id);
        let shard = &self.shards[shard_idx];
        let out = {
            let guard = shard.inner.read().expect("shard RwLock poisoned");
            guard.pool.read_cache_line(local_id, line_idx)
        };
        if out.is_some() {
            shard.read_ops.fetch_add(1, Ordering::Relaxed);
        }
        out
    }

    /// Concurrent full 4 KB page read under a shared per-shard `RwLock::read()` guard
    /// (allowing multiple concurrent readers on the same shard with snapshot isolation).
    pub fn read_page(&self, id: PageId) -> Option<[u8; PAGE_SIZE]> {
        let (shard_idx, local_id) = Self::decode_page_id(id);
        let shard = &self.shards[shard_idx];
        let page = {
            let guard = shard.inner.read().expect("shard RwLock poisoned");
            let mut buf = [0u8; PAGE_SIZE];
            for line_idx in 0..CACHE_LINES_PER_PAGE {
                let line = guard.pool.read_cache_line(local_id, line_idx)?;
                buf[line_idx * CACHE_LINE_SIZE..(line_idx + 1) * CACHE_LINE_SIZE]
                    .copy_from_slice(&line);
            }
            Some(buf)
        };
        if page.is_some() {
            shard.read_ops.fetch_add(1, Ordering::Relaxed);
        }
        page
    }

    /// Overwrites logical page `id` with `new_data` under the target shard's exclusive write lock,
    /// cleanly detaching any shared Copy-on-Write reference without mutating sibling pages,
    /// tracking exact `cow_detaches` and `write_ops`, and recording the write latency sample (in ns).
    pub fn write_page(&self, id: PageId, new_data: &[u8; PAGE_SIZE]) -> bool {
        let (shard_idx, local_id) = Self::decode_page_id(id);
        let shard = &self.shards[shard_idx];

        let ((ok, was_cow), elapsed_ns) = measure_op_ns(|| {
            let mut guard = shard.inner.write().expect("shard RwLock poisoned");
            let before_cow = guard.pool.stats().cow_shared_pages;

            if before_cow == 0 {
                let ok = guard.pool.write_page(local_id, new_data);
                (ok, false)
            } else {
                // Two-phase zero-page probe isolates exact CoW detach of `local_id`
                // even if `new_data` itself deduplicates against another frame.
                if !guard.pool.write_page(local_id, &ZERO_PAGE_4K) {
                    return (false, false);
                }
                let mid_cow = guard.pool.stats().cow_shared_pages;
                let detached_cow = mid_cow < before_cow;
                if !is_zero_page_fast(new_data) {
                    let ok = guard.pool.write_page(local_id, new_data);
                    debug_assert!(ok);
                }
                (true, detached_cow)
            }
        });

        if ok {
            shard.write_ops.fetch_add(1, Ordering::Relaxed);
            if was_cow {
                shard.cow_detaches.fetch_add(1, Ordering::Relaxed);
            }
            if let Ok(mut guard) = shard.inner.write() {
                guard.write_latencies_ns.push(elapsed_ns);
            }
        }
        ok
    }

    /// Aggregates exact memory, compression, and operation counters across all 64 shards.
    pub fn metrics(&self) -> ConcurrentPoolMetrics {
        let mut logical_pages = 0usize;
        let mut logical_bytes = 0usize;
        let mut physical_ram_bytes = 0usize;
        let mut zero_pages = 0usize;
        let mut cow_shared_pages = 0usize;
        let mut bdi_compressed_pages = 0usize;
        let mut raw_pages = 0usize;
        let mut spilled_pages = 0usize;
        let mut unique_cow_frames = 0usize;
        let mut read_ops = 0u64;
        let mut write_ops = 0u64;
        let mut cow_detaches = 0u64;

        for shard in self.shards.iter() {
            let st = shard
                .inner
                .read()
                .expect("shard RwLock poisoned")
                .pool
                .stats();
            logical_pages += st.logical_pages;
            logical_bytes += st.logical_bytes;
            physical_ram_bytes += st.physical_ram_bytes;
            zero_pages += st.zero_pages;
            cow_shared_pages += st.cow_shared_pages;
            bdi_compressed_pages += st.bdi_compressed_pages;
            raw_pages += st.raw_pages;
            spilled_pages += st.spilled_pages;
            unique_cow_frames += st.unique_cow_frames;

            read_ops += shard.read_ops.load(Ordering::Relaxed);
            write_ops += shard.write_ops.load(Ordering::Relaxed);
            cow_detaches += shard.cow_detaches.load(Ordering::Relaxed);
        }

        let capacity_multiplier = if physical_ram_bytes == 0 {
            0.0
        } else {
            (logical_bytes as f64) / (physical_ram_bytes as f64)
        };

        ConcurrentPoolMetrics {
            logical_pages,
            logical_bytes,
            physical_ram_bytes,
            capacity_multiplier,
            zero_pages,
            cow_shared_pages,
            bdi_compressed_pages,
            raw_pages,
            spilled_pages,
            unique_cow_frames,
            read_ops,
            write_ops,
            cow_detaches,
        }
    }

    /// Collects all recorded per-operation `write_page` latency samples (in ns) across all 64 shards.
    pub fn write_latency_samples_ns(&self) -> Vec<f64> {
        let mut all = Vec::new();
        for shard in self.shards.iter() {
            let guard = shard.inner.read().expect("shard RwLock poisoned");
            all.extend_from_slice(&guard.write_latencies_ns);
        }
        all
    }

    /// Computes P50/P95/P99/mean summary statistics over all `write_page` latency samples.
    pub fn write_latency_summary(&self) -> LatencySummary {
        let samples = self.write_latency_samples_ns();
        LatencySummary::from_samples(&samples)
    }
}
