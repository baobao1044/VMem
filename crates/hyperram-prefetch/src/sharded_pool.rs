// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! 64-Shard Cache-Line/Sector-Padded Multi-Threaded Content-Routed Copy-on-Write Virtual RAM Pool.
//!
//! [`ConcurrentRamPool`] partitions logical `PageId`s across `64` 128-byte-aligned
//! (`#[repr(align(128))]`) `RwLock<VirtualRamPool>` shards with:
//! 1. **Content-Hash Shard Routing (`content_hash & 63`) + Lock-Free `PageShardDirectory`**:
//!    `alloc_page` routes identical non-zero pages to the same deterministic shard regardless of
//!    calling thread, achieving `100%` cross-thread CoW frame deduplication (fixing the `63/64 = 98.4%`
//!    round-robin dedup loss) while zero pages spread lock-free across all 64 shards (`0 B` payload).
//! 2. **Zero-Contention Read Path**:
//!    Combines `VirtualRamPool`'s lazy `CLOCK` reference-bit tracking (`0` atomic RMWs on hot reads)
//!    with 64 thread-local-striped 128-byte-padded `read_ops` counters (`0` cross-core cache-line bouncing).
//! 3. **Bounded Ring-Buffered Write Latency Telemetry**:
//!    Caps per-shard `write_latencies_ns` to [`MAX_WRITE_LATENCY_SAMPLES_PER_SHARD`] (`4,096` samples = `32 KiB`)
//!    inside a single `RwLock::write()` acquisition so long-running pools never leak unbounded RAM.

use std::array;
use std::cell::Cell;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{OnceLock, RwLock};
use std::time::Instant;

use hyperram_pool::bdi::{CACHE_LINE_SIZE, PAGE_SIZE};
use hyperram_pool::{PageId, VirtualRamPool};

use crate::amac::LatencySummary;

/// Number of independent lock shards in [`ConcurrentRamPool`].
pub const NUM_SHARDS: usize = 64;
const SHARD_MASK: u32 = (NUM_SHARDS as u32) - 1;
const SHARD_SHIFT: u32 = 6; // log2(64)

/// Maximum retained per-operation write latency samples per shard (`4,096 * 8 B = 32 KiB` cap).
pub const MAX_WRITE_LATENCY_SAMPLES_PER_SHARD: usize = 4096;

const DIR_CHUNK_ENTRIES: usize = 16_384;
const MAX_DIR_CHUNKS: usize = 4_096; // Up to 67,108,864 logical pages (256 GiB) lock-free
const UNINIT_PAGE_ID: u32 = u32::MAX;

static NEXT_THREAD_STRIPE: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static THREAD_READ_STRIPE: Cell<usize> = Cell::new(
        NEXT_THREAD_STRIPE.fetch_add(1, Ordering::Relaxed) & (NUM_SHARDS - 1)
    );
}

#[inline]
fn current_read_stripe() -> usize {
    THREAD_READ_STRIPE.with(Cell::get)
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

/// Bounded circular buffer capping retained write latency samples at [`MAX_WRITE_LATENCY_SAMPLES_PER_SHARD`].
struct BoundedLatencyRing {
    samples: Vec<f64>,
    cursor: usize,
}

impl BoundedLatencyRing {
    #[inline]
    fn new() -> Self {
        Self {
            samples: Vec::new(),
            cursor: 0,
        }
    }

    #[inline]
    fn push(&mut self, latency_ns: f64) {
        if self.samples.len() < MAX_WRITE_LATENCY_SAMPLES_PER_SHARD {
            self.samples.push(latency_ns);
        } else {
            self.samples[self.cursor] = latency_ns;
            self.cursor = (self.cursor + 1) & (MAX_WRITE_LATENCY_SAMPLES_PER_SHARD - 1);
        }
    }

    #[inline]
    fn extend_chronological(&self, out: &mut Vec<f64>) {
        if self.samples.len() < MAX_WRITE_LATENCY_SAMPLES_PER_SHARD || self.cursor == 0 {
            out.extend_from_slice(&self.samples);
        } else {
            out.extend_from_slice(&self.samples[self.cursor..]);
            out.extend_from_slice(&self.samples[..self.cursor]);
        }
    }
}

/// Lock-free chunked directory mapping allocation ordinal `0, 1, 2, ...` -> encoded `PageId`
/// (`(local_id << 6) | shard_idx`), allocating 64 KiB chunks lazily on demand.
struct PageShardDirectory {
    next_ordinal: AtomicUsize,
    chunks: Box<[OnceLock<Box<[AtomicU32; DIR_CHUNK_ENTRIES]>>; MAX_DIR_CHUNKS]>,
}

impl PageShardDirectory {
    fn new() -> Self {
        let chunks = Box::new(array::from_fn(|_| OnceLock::new()));
        Self {
            next_ordinal: AtomicUsize::new(0),
            chunks,
        }
    }

    #[inline]
    fn record(&self, encoded_id: PageId) -> usize {
        let ord = self.next_ordinal.fetch_add(1, Ordering::Relaxed);
        let chunk_idx = ord / DIR_CHUNK_ENTRIES;
        if chunk_idx < MAX_DIR_CHUNKS {
            let slot_idx = ord & (DIR_CHUNK_ENTRIES - 1);
            let chunk = self.chunks[chunk_idx].get_or_init(|| {
                let v: Vec<AtomicU32> = (0..DIR_CHUNK_ENTRIES)
                    .map(|_| AtomicU32::new(UNINIT_PAGE_ID))
                    .collect();
                v.into_boxed_slice()
                    .try_into()
                    .unwrap_or_else(|_| unreachable!())
            });
            chunk[slot_idx].store(encoded_id.0, Ordering::Release);
        }
        ord
    }

    #[inline]
    fn len(&self) -> usize {
        self.next_ordinal.load(Ordering::Acquire)
    }

    #[inline]
    fn resolve(&self, ordinal: usize) -> Option<(usize, PageId)> {
        if ordinal >= self.next_ordinal.load(Ordering::Acquire) {
            return None;
        }
        let chunk_idx = ordinal / DIR_CHUNK_ENTRIES;
        if chunk_idx >= MAX_DIR_CHUNKS {
            return None;
        }
        let slot_idx = ordinal & (DIR_CHUNK_ENTRIES - 1);
        // An in-flight `record()` thread already reserved `ordinal < next_ordinal` and is
        // non-blockingly initializing the chunk / publishing `encoded_id.0` with `Release`.
        // Spin briefly until published so `0..allocated_page_count()` is 100% linearizable.
        loop {
            if let Some(chunk) = self.chunks[chunk_idx].get() {
                let raw = chunk[slot_idx].load(Ordering::Acquire);
                if raw != UNINIT_PAGE_ID {
                    let pid = PageId(raw);
                    let (shard_idx, _) = ConcurrentRamPool::decode_page_id(pid);
                    return Some((shard_idx, pid));
                }
            }
            core::hint::spin_loop();
        }
    }
}

struct ShardInner {
    pool: VirtualRamPool,
    write_latencies: BoundedLatencyRing,
}

/// 128-byte sector-aligned counter stripe eliminating cross-core read-counter bouncing.
#[repr(align(128))]
struct PaddedReadCounter {
    count: AtomicU64,
}

impl PaddedReadCounter {
    const fn new() -> Self {
        Self {
            count: AtomicU64::new(0),
        }
    }
}

/// 128-byte sector-aligned shard eliminating both 64B cache-line false sharing
/// and 128B Intel L2 adjacent-line spatial prefetcher false sharing.
#[repr(align(128))]
struct PaddedShard {
    inner: RwLock<ShardInner>,
    write_ops: AtomicU64,
    cow_detaches: AtomicU64,
}

impl PaddedShard {
    fn new() -> Self {
        Self {
            inner: RwLock::new(ShardInner {
                pool: VirtualRamPool::new(),
                write_latencies: BoundedLatencyRing::new(),
            }),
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

/// 64-shard content-routed concurrent Copy-on-Write Virtual RAM Pool.
pub struct ConcurrentRamPool {
    shards: Box<[PaddedShard; NUM_SHARDS]>,
    read_stripes: Box<[PaddedReadCounter; NUM_SHARDS]>,
    directory: PageShardDirectory,
    zero_rr_cursor: AtomicU64,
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
        let read_stripes = Box::new(array::from_fn(|_| PaddedReadCounter::new()));
        Self {
            shards,
            read_stripes,
            directory: PageShardDirectory::new(),
            zero_rr_cursor: AtomicU64::new(0),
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
    ///
    /// Panics if `shard_idx >= 64` or `local_id.0 >= (1 << 26)` (`67,108,864` pages in one shard)
    /// to prevent silent 32-bit shift truncation / `PageId` aliasing.
    #[inline]
    pub const fn encode_page_id(shard_idx: usize, local_id: PageId) -> PageId {
        assert!(shard_idx < NUM_SHARDS, "shard_idx out of range");
        assert!(
            local_id.0 < (1u32 << (32 - SHARD_SHIFT)),
            "shard-local PageId exceeded 26-bit capacity (67,108,864 pages/shard)"
        );
        PageId((local_id.0 << SHARD_SHIFT) | (shard_idx as u32))
    }

    /// Number of logical pages recorded in the lock-free `page_id -> shard` allocation directory.
    #[inline]
    pub fn allocated_page_count(&self) -> usize {
        self.directory.len()
    }

    /// Resolves dense allocation ordinal `0..allocated_page_count()` to `(shard_idx, PageId)` in O(1) lock-free.
    #[inline]
    pub fn resolve_allocated_ordinal(&self, ordinal: usize) -> Option<(usize, PageId)> {
        self.directory.resolve(ordinal)
    }

    /// Deterministic shard index `(content_hash & (NUM_SHARDS - 1))` for a non-zero 4 KB page.
    #[inline]
    pub fn content_shard_for_page(data: &[u8; PAGE_SIZE]) -> usize {
        (hyperram_simd::fast_page_hash64(data) as usize) & (NUM_SHARDS - 1)
    }

    /// Allocates a new 4 KB logical page, routing non-zero pages deterministically by
    /// `content_hash & (NUM_SHARDS - 1)` so identical pages allocated across any number of threads
    /// achieve `100%` Copy-on-Write frame deduplication, while zero pages distribute lock-free
    /// across all 64 shards (`0` payload bytes).
    pub fn alloc_page(&self, data: &[u8; PAGE_SIZE]) -> PageId {
        let shard_idx = if hyperram_simd::is_zero_page(data) {
            (self.zero_rr_cursor.fetch_add(1, Ordering::Relaxed) as usize) & (NUM_SHARDS - 1)
        } else {
            Self::content_shard_for_page(data)
        };
        self.alloc_page_in_shard(shard_idx, data)
    }

    /// Allocates a new 4 KB logical page inside a specific shard `shard_idx` (`0..64`)
    /// and registers it in the lock-free `PageShardDirectory`.
    pub fn alloc_page_in_shard(&self, shard_idx: usize, data: &[u8; PAGE_SIZE]) -> PageId {
        assert!(shard_idx < NUM_SHARDS, "shard_idx {shard_idx} >= {NUM_SHARDS}");
        let shard = &self.shards[shard_idx];
        let local_id = {
            let mut guard = shard.inner.write().expect("shard RwLock poisoned");
            guard.pool.alloc_page(data)
        };
        let pid = Self::encode_page_id(shard_idx, local_id);
        let _ = self.directory.record(pid);
        pid
    }

    #[inline]
    fn record_read_op(&self) {
        let stripe = current_read_stripe();
        self.read_stripes[stripe]
            .count
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Concurrent O(1) `u64` random read under a shared per-shard `RwLock::read()` guard
    /// with lazy `CLOCK` access tracking and thread-striped read telemetry.
    #[inline]
    pub fn read_u64(&self, id: PageId, byte_offset: usize) -> Option<u64> {
        let (shard_idx, local_id) = Self::decode_page_id(id);
        let shard = &self.shards[shard_idx];
        let out = {
            let guard = shard.inner.read().expect("shard RwLock poisoned");
            guard.pool.read_u64(local_id, byte_offset)
        };
        if out.is_some() {
            self.record_read_op();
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
            self.record_read_op();
        }
        out
    }

    /// Concurrent full 4 KB page read under a shared per-shard `RwLock::read()` guard
    /// (allowing multiple concurrent readers on the same shard with snapshot isolation
    /// and a single lazy `CLOCK` update per page instead of 64 per-line touches).
    pub fn read_page(&self, id: PageId) -> Option<[u8; PAGE_SIZE]> {
        let (shard_idx, local_id) = Self::decode_page_id(id);
        let shard = &self.shards[shard_idx];
        let page = {
            let guard = shard.inner.read().expect("shard RwLock poisoned");
            guard.pool.read_page_shared(local_id)
        };
        if page.is_some() {
            self.record_read_op();
        }
        page
    }

    /// Overwrites logical page `id` with `new_data` under a SINGLE per-shard exclusive write lock,
    /// cleanly detaching any shared Copy-on-Write reference in O(1) without mutating sibling pages,
    /// tracking exact `cow_detaches` and `write_ops`, and recording the bounded ring-buffered latency sample.
    pub fn write_page(&self, id: PageId, new_data: &[u8; PAGE_SIZE]) -> bool {
        let (shard_idx, local_id) = Self::decode_page_id(id);
        let shard = &self.shards[shard_idx];

        #[cfg(target_arch = "x86_64")]
        let scale = ns_per_tsc_tick();
        #[cfg(target_arch = "x86_64")]
        let c0 = unsafe { core::arch::x86_64::_rdtsc() };
        #[cfg(not(target_arch = "x86_64"))]
        let t0 = Instant::now();

        let (ok, was_cow) = {
            let mut guard = shard.inner.write().expect("shard RwLock poisoned");
            let was_cow = guard.pool.is_page_cow_shared(local_id);
            let ok = guard.pool.write_page(local_id, new_data);
            if ok {
                #[cfg(target_arch = "x86_64")]
                let elapsed_ns = {
                    let c1 = unsafe { core::arch::x86_64::_rdtsc() };
                    (c1.saturating_sub(c0) as f64) * scale
                };
                #[cfg(not(target_arch = "x86_64"))]
                let elapsed_ns = t0.elapsed().as_secs_f64() * 1e9;
                guard.write_latencies.push(elapsed_ns);
            }
            (ok, was_cow)
        };

        if ok {
            shard.write_ops.fetch_add(1, Ordering::Relaxed);
            if was_cow {
                shard.cow_detaches.fetch_add(1, Ordering::Relaxed);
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

            write_ops += shard.write_ops.load(Ordering::Relaxed);
            cow_detaches += shard.cow_detaches.load(Ordering::Relaxed);
        }

        let read_ops: u64 = self
            .read_stripes
            .iter()
            .map(|s| s.count.load(Ordering::Relaxed))
            .sum();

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

    /// Collects all retained ring-buffered `write_page` latency samples (in ns) across all 64 shards
    /// in per-shard chronological order (strictly bounded at `<= 64 * 4,096 = 262,144` samples).
    pub fn write_latency_samples_ns(&self) -> Vec<f64> {
        let mut all = Vec::new();
        for shard in self.shards.iter() {
            let guard = shard.inner.read().expect("shard RwLock poisoned");
            guard.write_latencies.extend_chronological(&mut all);
        }
        all
    }

    /// Computes P50/P95/P99/mean summary statistics over retained `write_page` latency samples.
    pub fn write_latency_summary(&self) -> LatencySummary {
        let samples = self.write_latency_samples_ns();
        LatencySummary::from_samples(&samples)
    }
}
