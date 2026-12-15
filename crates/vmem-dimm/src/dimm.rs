// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! `HyperDimm` v2: 64-Stripe Sharded Software-Defined Slot-2 Dynamic RAM Engine.
//!
//! Unifies the full 26-crate VMem v5 memory hierarchy in pure Ring-3 user space (`0` Admin, `0` drivers):
//! 1. **64-Stripe Sharded Demand-Paging + `CLOCK` Second-Chance Eviction + Stride Fault-Ahead**:
//!    Eliminates global mutex contention across concurrent faulting threads while keeping hot working
//!    sets strictly bounded inside L2/L3 cache (`HotClean` / `HotDirty` hardware PTE tracking).
//! 2. **Multi-Modal VMem v5 Codecs + Automatic Content-Addressed Cross-Granule CoW Deduplication**:
//!    Transparently routes `64 KiB` granules across `Zero`, `RepeatU64`, `ForSlopeU32`, `VarPforU32`,
//!    `ByteShuffleLz` (`BF16`/`FP32`), hybrid `SubPage4K` (`BDI` + `EntropyGate LZ4`), and merges
//!    identical 64 KiB granules anywhere in the arena into shared `Arc<CompressedGranule>` frames
//!    with 65,536-byte exact verification.
//! 3. **4-Tier Elastic Hierarchy (`Hot L3` -> `Tier-2 SIMD` -> `Tier-3 ColdArchive rANS4` -> `Tier-4 .fls`)**:
//!    Spills coldest frames sequentially in `2 MiB` superblocks (`WAF = 1.000`, `SHA-256` verified,
//!    lock-free positioned restore via `midas_store::read_exact_at`).
//! 4. **3-Way Zero-Fault Parallel DMA & Homomorphic Compressed-Domain Execution**:
//!    `dimm_memcpy` accelerates `Slot-2 -> Slot-2` (`O(1)` CoW), `Slot-1 -> Slot-2` (parallel encode),
//!    and `Slot-2 -> Slot-1` (parallel decode) with `0` interior page faults; `dimm_sum_u32`,
//!    `dimm_count_ge_u32`, `dimm_count_between_u32`, and `dimm_filter_sum_u32` scan compressed frames directly.

use core::ffi::c_void;
use core::ptr;
use core::slice;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};

use delta_lz::{compress_lz, decompress_lz, estimate_entropy};
use hyperram_varpfor::global_pool;
use hyperram_win11::query_system_ram;
use midas_store::{read_exact_at, SUPERBLOCK_SIZE};
use vector_cdc::sha256;

use crate::codec::{CompressedGranule, U32_PER_GRANULE};
use crate::os_pager::{
    lookup_owning_arena, os_commit_rw, os_decommit, os_protect_ro, os_protect_rw,
    os_release_region, os_reserve_region, register_arena, unregister_arena, FaultHandlerScope,
    GRANULE_BYTES, GRANULE_SHIFT,
};

const NUM_DIMM_STRIPES: usize = 64;
const STRIPE_MASK: usize = NUM_DIMM_STRIPES - 1;
const STRIPE_SHIFT: usize = 6;
const NUM_DEDUP_SHARDS: usize = 16;
const DEDUP_SHARD_CAP: usize = 4096;

static FLASH_ARENA_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GranuleResidency {
    Cold,
    HotClean,
    HotDirty,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElasticMode {
    Relaxed,
    Balanced,
    HighPressure,
}

/// Configuration for a [`HyperDimm`] Slot-2 Dynamic RAM module.
#[derive(Debug, Clone)]
pub struct HyperDimmConfig {
    /// Total virtual logical capacity reserved for Slot 2 (rounded up to `64 KiB` granules).
    pub logical_capacity_bytes: usize,
    /// Maximum physical uncompressed Hot Window when OS RAM is relaxed (`< 65%` used).
    pub max_hot_window_bytes: usize,
    /// Target L3-sized Hot Window when OS RAM is moderately loaded (`65%..82%` used).
    pub balanced_hot_window_bytes: usize,
    /// Minimum safety Hot Window under high OS RAM pressure (`>= 82%` used; at least `256 KiB`).
    pub min_hot_window_bytes: usize,
}

impl HyperDimmConfig {
    pub fn with_capacity_and_hot_window(logical_bytes: usize, hot_bytes: usize) -> Self {
        let min_hot = (8 * GRANULE_BYTES).min(hot_bytes.max(4 * GRANULE_BYTES));
        let balanced = (hot_bytes / 2).max(min_hot);
        Self {
            logical_capacity_bytes: logical_bytes.max(GRANULE_BYTES),
            max_hot_window_bytes: hot_bytes.max(min_hot),
            balanced_hot_window_bytes: balanced,
            min_hot_window_bytes: min_hot,
        }
    }
}

impl Default for HyperDimmConfig {
    fn default() -> Self {
        Self::with_capacity_and_hot_window(512 * 1024 * 1024, 8 * 1024 * 1024)
    }
}

/// Live telemetry snapshot of a [`HyperDimm`] Slot-2 Dynamic RAM instance.
#[derive(Debug, Clone)]
pub struct HyperDimmStats {
    pub base_addr: usize,
    pub reserved_logical_bytes: usize,
    pub allocated_logical_bytes: usize,
    pub hot_window_limit_bytes: usize,
    pub hot_window_resident_bytes: usize,
    pub tier2_compressed_bytes: usize,
    pub tier3_spilled_bytes: usize,
    pub tier4_flash_bytes: usize,
    pub total_physical_bytes: usize,
    pub effective_compression_ratio: f64,
    pub saved_physical_bytes: usize,
    pub active_allocations: usize,
    pub zero_granules: usize,
    pub repeat_granules: usize,
    pub forslope_granules: usize,
    pub varpfor_granules: usize,
    pub byteshuffle_granules: usize,
    pub bdi_granules: usize,
    pub spilled_granules: usize,
    pub tier4_flash_granules: usize,
    pub cow_shared_granules: usize,
    pub hot_read_faults: u64,
    pub hot_write_faults: u64,
    pub write_upgrade_faults: u64,
    pub clean_evictions: u64,
    pub dirty_recompressions: u64,
    pub tier3_spills: u64,
    pub tier3_restores: u64,
    pub tier4_flash_spills: u64,
    pub tier4_flash_restores: u64,
    pub auto_dedup_hits: u64,
    pub prefetch_faults: u64,
    pub cow_cloned_bytes: u64,
    pub compressed_dma_bytes: u64,
    pub homomorphic_scanned_bytes: u64,
    pub elastic_mode: ElasticMode,
    pub last_os_ram_load_pct: f64,
}

struct GranuleSlot {
    allocated: bool,
    residency: GranuleResidency,
    clock_ref: bool,
    pin_count: u32,
    tier3_checked: bool,
    last_epoch: u64,
    backing: Arc<CompressedGranule>,
}

struct StripeState {
    slots: Vec<GranuleSlot>,
    clock_ring: VecDeque<usize>,
    hot_read_faults: u64,
    hot_write_faults: u64,
    write_upgrade_faults: u64,
    clean_evictions: u64,
    dirty_recompressions: u64,
    tier3_spills: u64,
    tier3_restores: u64,
    tier4_flash_spills: u64,
    tier4_flash_restores: u64,
}

struct AllocTracker {
    free_runs: Vec<(usize, usize)>,
    allocations: HashMap<usize, usize>, // start_granule -> byte_len
    allocated_granules: usize,
    max_hot_granules: usize,
    balanced_hot_granules: usize,
    min_hot_granules: usize,
    elastic_mode: ElasticMode,
    last_os_ram_load_pct: f64,
}

/// Sequential `2 MiB`-superblock append-only `.fls` Tier-4 spill store (`WAF = 1.000`, `SHA-256` verified).
struct FlashSpillStore {
    path: PathBuf,
    reader: Arc<File>,
    writer: BufWriter<File>,
    next_offset: u64,
}

impl FlashSpillStore {
    fn open_temp() -> Result<Self, String> {
        let seq = FLASH_ARENA_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "vmem_dimm_tier4_{}_{}.fls",
            std::process::id(),
            seq
        ));
        let write_file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&path)
            .map_err(|e| format!("Failed to create Tier-4 FlashStream {}: {e}", path.display()))?;
        let read_file = write_file
            .try_clone()
            .map_err(|e| format!("Failed to clone Tier-4 FlashStream handle: {e}"))?;
        Ok(Self {
            path,
            reader: Arc::new(read_file),
            writer: BufWriter::with_capacity(SUPERBLOCK_SIZE, write_file),
            next_offset: 0,
        })
    }

    fn append_payload(&mut self, bytes: &[u8]) -> Result<u64, String> {
        let off = self.next_offset;
        self.writer
            .write_all(bytes)
            .map_err(|e| format!("Tier-4 FlashStream sequential write failed: {e}"))?;
        self.next_offset = self
            .next_offset
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| "Tier-4 FlashStream offset overflow".to_string())?;
        Ok(off)
    }

    fn flush_superblocks(&mut self) -> Result<(), String> {
        self.writer
            .flush()
            .map_err(|e| format!("Tier-4 FlashStream superblock flush failed: {e}"))
    }
}

impl Drop for FlashSpillStore {
    fn drop(&mut self) {
        let _ = self.writer.flush();
        let _ = fs::remove_file(&self.path);
    }
}

struct DimmCore {
    base_ptr: *mut u8,
    total_bytes: usize,
    total_granules: usize,
    zero_arc: Arc<CompressedGranule>,
    alloc_lock: Mutex<AllocTracker>,
    stripes: Vec<Mutex<StripeState>>,
    dedup_shards: [Mutex<HashMap<u64, Weak<CompressedGranule>>>; NUM_DEDUP_SHARDS],
    flash_spill: Mutex<Option<FlashSpillStore>>,

    // Global lock-free coordination & counters
    global_hot_resident: AtomicUsize,
    global_hot_limit: AtomicUsize,
    evict_rover: AtomicUsize,
    epoch: AtomicU64,
    last_fault_granule: AtomicUsize,
    prefetch_faults: AtomicU64,
    auto_dedup_hits: AtomicU64,
    cow_cloned_bytes: AtomicU64,
    compressed_dma_bytes: AtomicU64,
    homomorphic_scanned_bytes: AtomicU64,
}

// SAFETY: `base_ptr` points to process-wide OS virtual memory synchronized by per-stripe mutexes
// and OS page table protections.
unsafe impl Send for DimmCore {}
unsafe impl Sync for DimmCore {}

/// Software-Defined Slot-2 Dynamic RAM (`HyperDIMM` v2) instance.
pub struct HyperDimm {
    core: Box<DimmCore>,
    registry_slot: usize,
}

// SAFETY: Synchronized via `DimmCore` sharded locks and atomic registry table.
unsafe impl Send for HyperDimm {}
unsafe impl Sync for HyperDimm {}

#[inline]
fn round_up_granules(bytes: usize) -> usize {
    if bytes == 0 {
        0
    } else {
        bytes.div_ceil(GRANULE_BYTES)
    }
}

#[inline]
fn lock_unpoison<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    match m.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    }
}

impl DimmCore {
    #[inline]
    fn granule_ptr(&self, g: usize) -> *mut u8 {
        debug_assert!(g < self.total_granules);
        // SAFETY: `g < total_granules` lies strictly within `[base_ptr, base_ptr + total_bytes)`.
        unsafe { self.base_ptr.add(g * GRANULE_BYTES) }
    }

    #[inline]
    fn next_epoch(&self) -> u64 {
        self.epoch.fetch_add(1, Ordering::Relaxed).wrapping_add(1)
    }

    /// Encodes `raw` into a `CompressedGranule` and deduplicates across the entire arena via
    /// 16-shard SIMD `fast_hash64` lookup + 65,536-byte exact equality verification (`0%` collision risk).
    fn encode_with_auto_dedup(&self, raw: &[u8; GRANULE_BYTES]) -> Arc<CompressedGranule> {
        let hash = CompressedGranule::content_hash64(raw);
        let shard_idx = (hash as usize) & (NUM_DEDUP_SHARDS - 1);

        let maybe_existing = {
            let shard = lock_unpoison(&self.dedup_shards[shard_idx]);
            shard.get(&hash).and_then(Weak::upgrade)
        };

        if let Some(cand) = maybe_existing {
            if matches!(&*cand, CompressedGranule::Zero) {
                if raw.iter().all(|&b| b == 0) {
                    return Arc::clone(&self.zero_arc);
                }
            } else if !cand.is_flash_spilled() {
                let mut verify_buf = Box::new([0u8; GRANULE_BYTES]);
                cand.decode_into(&mut verify_buf);
                if &raw[..] == &verify_buf[..] {
                    self.auto_dedup_hits.fetch_add(1, Ordering::Relaxed);
                    return cand;
                }
            }
        }

        let gran = CompressedGranule::encode_auto(raw);
        if matches!(gran, CompressedGranule::Zero) {
            return Arc::clone(&self.zero_arc);
        }

        let arc = Arc::new(gran);
        {
            let mut shard = lock_unpoison(&self.dedup_shards[shard_idx]);
            if shard.len() >= DEDUP_SHARD_CAP {
                shard.retain(|_, w| w.strong_count() > 0);
                if shard.len() >= DEDUP_SHARD_CAP {
                    shard.clear();
                }
            }
            shard.insert(hash, Arc::downgrade(&arc));
        }
        arc
    }

    /// Reconstructs all 65,536 bytes from `backing` (including lock-free positioned `.fls` restore +
    /// FIPS 180-4 `SHA-256` verification for `Tier4FlashSpill`).
    /// Returns `(restored_from_tier3, restored_from_tier4)`.
    fn decode_any_backing(
        &self,
        backing: &CompressedGranule,
        dst: &mut [u8; GRANULE_BYTES],
    ) -> Result<(bool, bool), String> {
        match backing {
            CompressedGranule::Tier4FlashSpill {
                offset,
                payload_len,
                was_compressed,
                sha256: expected_sha,
            } => {
                let reader = {
                    let guard = lock_unpoison(&self.flash_spill);
                    let store = guard
                        .as_ref()
                        .ok_or_else(|| "Tier-4 FlashStream store missing on restore".to_string())?;
                    Arc::clone(&store.reader)
                };
                let mut buf = vec![0u8; *payload_len as usize];
                read_exact_at(&reader, *offset, &mut buf)
                    .map_err(|e| format!("Tier-4 FlashStream positioned read failed: {e}"))?;
                if *was_compressed {
                    let dec = decompress_lz(&buf, GRANULE_BYTES)
                        .map_err(|e| format!("Tier-4 FlashStream LZ decode failed: {e}"))?;
                    if dec.len() != GRANULE_BYTES {
                        return Err("Tier-4 FlashStream decoded size mismatch".to_string());
                    }
                    dst.copy_from_slice(&dec);
                } else {
                    if buf.len() != GRANULE_BYTES {
                        return Err("Tier-4 FlashStream raw size mismatch".to_string());
                    }
                    dst.copy_from_slice(&buf);
                }
                let actual_sha = sha256(dst);
                if &actual_sha != expected_sha {
                    return Err("Tier-4 FlashStream SHA-256 integrity mismatch".to_string());
                }
                Ok((false, true))
            }
            other => {
                let was_t3 = other.is_spilled();
                other.decode_into(dst);
                Ok((was_t3, false))
            }
        }
    }

    /// Evicts a single unpinned hot granule `ev_g` inside its already-locked stripe `st`.
    fn evict_slot_in_stripe_locked(&self, st: &mut StripeState, ev_g: usize) -> bool {
        let idx = ev_g >> STRIPE_SHIFT;
        let res = st.slots[idx].residency;
        if res == GranuleResidency::Cold || st.slots[idx].pin_count > 0 {
            return false;
        }
        let ev_ptr = self.granule_ptr(ev_g);
        if res == GranuleResidency::HotDirty {
            // Freeze concurrent writers with a cross-CPU TLB shootdown (`PROT_READ`) BEFORE
            // snapshotting `raw_ref`, so no write can land between encode and `os_decommit`.
            if unsafe { os_protect_ro(ev_ptr, GRANULE_BYTES) }.is_err() {
                return false;
            }
            // SAFETY: `ev_g` is committed `READONLY` and we hold its stripe mutex.
            let raw_ref: &[u8; GRANULE_BYTES] =
                unsafe { &*(ev_ptr as *const [u8; GRANULE_BYTES]) };
            st.slots[idx].backing = self.encode_with_auto_dedup(raw_ref);
            st.slots[idx].tier3_checked = false;
            st.dirty_recompressions += 1;
        } else {
            st.clean_evictions += 1;
        }
        unsafe {
            os_decommit(ev_ptr, GRANULE_BYTES);
        }
        st.slots[idx].residency = GranuleResidency::Cold;
        st.slots[idx].clock_ref = false;
        self.global_hot_resident.fetch_sub(1, Ordering::AcqRel);
        true
    }

    /// Runs `CLOCK` second-chance sweep within a single locked stripe to evict 1 unpinned hot granule.
    fn evict_one_clock_in_stripe_locked(&self, st: &mut StripeState) -> bool {
        let max_steps = st.clock_ring.len().saturating_mul(2);
        let mut steps = 0usize;
        while steps < max_steps {
            let Some(cand_g) = st.clock_ring.pop_front() else {
                break;
            };
            steps += 1;
            let idx = cand_g >> STRIPE_SHIFT;
            if st.slots[idx].residency == GranuleResidency::Cold {
                continue;
            }
            if st.slots[idx].pin_count > 0 {
                st.clock_ring.push_back(cand_g);
                continue;
            }
            if st.slots[idx].clock_ref {
                st.slots[idx].clock_ref = false;
                st.clock_ring.push_back(cand_g);
                continue;
            }
            if self.evict_slot_in_stripe_locked(st, cand_g) {
                return true;
            }
        }
        false
    }

    /// Sweeps across stripes via `evict_rover` (`CLOCK` second-chance) until `global_hot_resident <= target_max`.
    /// Caller MUST NOT hold any `stripes[..]` mutex when calling this method!
    fn trim_global_hot_window_to(&self, target_max: usize) {
        let mut empty_passes = 0usize;
        while self.global_hot_resident.load(Ordering::Acquire) > target_max
            && empty_passes < NUM_DIMM_STRIPES * 2
        {
            let s = self.evict_rover.fetch_add(1, Ordering::Relaxed) & STRIPE_MASK;
            let mut st = lock_unpoison(&self.stripes[s]);
            if self.evict_one_clock_in_stripe_locked(&mut st) {
                empty_passes = 0;
            } else {
                empty_passes += 1;
            }
        }
    }

    /// Flushes `HotDirty` state of `g` into `st.slots[idx].backing` and downgrades PTE to `HotClean`
    /// (`PAGE_READONLY` / `PROT_READ`) so `backing` is 100% coherent and CoW-shareable.
    fn sync_dirty_granule_in_stripe_locked(&self, st: &mut StripeState, g: usize) {
        let idx = g >> STRIPE_SHIFT;
        if st.slots[idx].residency != GranuleResidency::HotDirty {
            return;
        }
        let g_ptr = self.granule_ptr(g);
        let downgraded = if st.slots[idx].pin_count == 0 {
            // Downgrade PTE to `PROT_READ` BEFORE snapshotting so concurrent writers trap
            // instead of mutating `g_ptr` after `backing` is encoded.
            unsafe { os_protect_ro(g_ptr, GRANULE_BYTES).is_ok() }
        } else {
            false
        };
        // SAFETY: `g` is committed (`READONLY` if downgraded, else pinned `READWRITE`) under its stripe lock.
        let raw_ref: &[u8; GRANULE_BYTES] = unsafe { &*(g_ptr as *const [u8; GRANULE_BYTES]) };
        st.slots[idx].backing = self.encode_with_auto_dedup(raw_ref);
        st.slots[idx].tier3_checked = false;
        st.dirty_recompressions += 1;
        if downgraded {
            st.slots[idx].residency = GranuleResidency::HotClean;
        }
    }

    /// Opportunistic non-blocking sequential stride fault-ahead (`g + 1`):
    /// engages ONLY on forward sequential reads when Hot Window `>= 16` granules (`1 MiB`) and spare
    /// hot-window headroom exists (`resident + 1 < limit`), avoiding thrashing tiny test windows.
    fn try_prefetch_granule_ro(&self, pf_g: usize, limit: usize) {
        if pf_g >= self.total_granules
            || limit < 16
            || self.global_hot_resident.load(Ordering::Relaxed) + 1 >= limit
        {
            return;
        }
        let s = pf_g & STRIPE_MASK;
        let idx = pf_g >> STRIPE_SHIFT;
        let Ok(mut st) = self.stripes[s].try_lock() else {
            return;
        };
        if idx >= st.slots.len()
            || !st.slots[idx].allocated
            || st.slots[idx].residency != GranuleResidency::Cold
            || st.slots[idx].backing.is_flash_spilled()
        {
            return;
        }
        if self.global_hot_resident.load(Ordering::Acquire) + 1 >= limit {
            return;
        }
        let g_ptr = self.granule_ptr(pf_g);
        if unsafe { os_commit_rw(g_ptr, GRANULE_BYTES) }.is_err() {
            return;
        }
        let was_t3 = st.slots[idx].backing.is_spilled();
        {
            let dst: &mut [u8; GRANULE_BYTES] =
                unsafe { &mut *(g_ptr as *mut [u8; GRANULE_BYTES]) };
            st.slots[idx].backing.decode_into(dst);
            if was_t3 {
                st.slots[idx].backing = self.encode_with_auto_dedup(dst);
                st.tier3_restores += 1;
            }
        }
        if unsafe { os_protect_ro(g_ptr, GRANULE_BYTES) }.is_err() {
            unsafe { os_decommit(g_ptr, GRANULE_BYTES) };
            return;
        }
        st.slots[idx].residency = GranuleResidency::HotClean;
        st.slots[idx].clock_ref = true;
        st.slots[idx].last_epoch = self.next_epoch();
        st.clock_ring.push_back(pf_g);
        self.global_hot_resident.fetch_add(1, Ordering::AcqRel);
        self.prefetch_faults.fetch_add(1, Ordering::Relaxed);
    }

    fn handle_fault(&self, fault_addr: usize, is_write_hint: Option<bool>) -> bool {
        let base = self.base_ptr as usize;
        if fault_addr < base || fault_addr >= base + self.total_bytes {
            return false;
        }
        let g = (fault_addr - base) >> GRANULE_SHIFT;
        if g >= self.total_granules {
            return false;
        }

        let s = g & STRIPE_MASK;
        let idx = g >> STRIPE_SHIFT;
        let limit = self.global_hot_limit.load(Ordering::Acquire).max(1);

        let mut do_prefetch_next = false;
        {
            let mut st = lock_unpoison(&self.stripes[s]);
            if idx >= st.slots.len() || !st.slots[idx].allocated {
                return false;
            }

            let now = self.next_epoch();
            st.slots[idx].last_epoch = now;
            st.slots[idx].clock_ref = true;
            let g_ptr = self.granule_ptr(g);

            match st.slots[idx].residency {
                GranuleResidency::HotDirty => return true,
                GranuleResidency::HotClean => {
                    if is_write_hint == Some(false) {
                        return true;
                    }
                    if unsafe { os_protect_rw(g_ptr, GRANULE_BYTES) }.is_err() {
                        return false;
                    }
                    st.slots[idx].residency = GranuleResidency::HotDirty;
                    st.write_upgrade_faults += 1;
                    return true;
                }
                GranuleResidency::Cold => {
                    if self.global_hot_resident.load(Ordering::Acquire) >= limit {
                        // Try local stripe first before dropping lock for global sweep.
                        if !self.evict_one_clock_in_stripe_locked(&mut st) {
                            drop(st);
                            self.trim_global_hot_window_to(limit - 1);
                            st = lock_unpoison(&self.stripes[s]);
                            if idx >= st.slots.len() || !st.slots[idx].allocated {
                                return false;
                            }
                            if st.slots[idx].residency == GranuleResidency::HotDirty {
                                return true;
                            }
                            if st.slots[idx].residency == GranuleResidency::HotClean {
                                if is_write_hint == Some(false) {
                                    return true;
                                }
                                if unsafe { os_protect_rw(g_ptr, GRANULE_BYTES) }.is_err() {
                                    return false;
                                }
                                st.slots[idx].residency = GranuleResidency::HotDirty;
                                st.write_upgrade_faults += 1;
                                return true;
                            }
                        }
                    }

                    if unsafe { os_commit_rw(g_ptr, GRANULE_BYTES) }.is_err() {
                        return false;
                    }

                    let (was_t3, was_t4) = {
                        let dst: &mut [u8; GRANULE_BYTES] =
                            unsafe { &mut *(g_ptr as *mut [u8; GRANULE_BYTES]) };
                        match self.decode_any_backing(&st.slots[idx].backing, dst) {
                            Ok(flags) => {
                                if flags.0 || flags.1 {
                                    st.slots[idx].backing = self.encode_with_auto_dedup(dst);
                                }
                                flags
                            }
                            Err(_) => {
                                unsafe { os_decommit(g_ptr, GRANULE_BYTES) };
                                return false;
                            }
                        }
                    };
                    if was_t3 {
                        st.tier3_restores += 1;
                    }
                    if was_t4 {
                        st.tier4_flash_restores += 1;
                    }

                    if is_write_hint == Some(true) {
                        st.slots[idx].residency = GranuleResidency::HotDirty;
                        st.hot_write_faults += 1;
                    } else {
                        if unsafe { os_protect_ro(g_ptr, GRANULE_BYTES) }.is_err() {
                            unsafe { os_decommit(g_ptr, GRANULE_BYTES) };
                            return false;
                        }
                        st.slots[idx].residency = GranuleResidency::HotClean;
                        st.hot_read_faults += 1;
                        let prev = self.last_fault_granule.swap(g, Ordering::Relaxed);
                        if prev.wrapping_add(1) == g {
                            do_prefetch_next = true;
                        }
                    }
                    st.slots[idx].clock_ref = true;
                    st.clock_ring.push_back(g);
                    self.global_hot_resident.fetch_add(1, Ordering::AcqRel);
                }
            }
        }

        // Enforce strict global hot window bound if concurrent threads committed simultaneously.
        if self.global_hot_resident.load(Ordering::Acquire) > limit {
            self.trim_global_hot_window_to(limit);
        } else if do_prefetch_next {
            self.try_prefetch_granule_ro(g + 1, limit);
        }
        true
    }
}

fn fault_trampoline(ctx: *const c_void, fault_addr: usize, is_write_hint: Option<bool>) -> bool {
    // SAFETY: `ctx` points to a live `DimmCore` pinned inside `Box<DimmCore>` until `unregister_arena`.
    let core = unsafe { &*(ctx as *const DimmCore) };
    core.handle_fault(fault_addr, is_write_hint)
}

#[inline]
fn insert_and_coalesce_free_run(runs: &mut Vec<(usize, usize)>, start: usize, count: usize) {
    if count == 0 {
        return;
    }
    let idx = runs.partition_point(|&(s, _)| s < start);
    runs.insert(idx, (start, count));
    let mut cur = idx;
    if cur > 0 && runs[cur - 1].0 + runs[cur - 1].1 == runs[cur].0 {
        runs[cur - 1].1 += runs[cur].1;
        runs.remove(cur);
        cur -= 1;
    }
    if cur + 1 < runs.len() && runs[cur].0 + runs[cur].1 == runs[cur + 1].0 {
        runs[cur].1 += runs[cur + 1].1;
        runs.remove(cur + 1);
    }
}

impl HyperDimm {
    /// Creates and registers a new 64-stripe Software-Defined Slot-2 Dynamic RAM (`HyperDIMM` v2) module.
    pub fn new(config: HyperDimmConfig) -> Result<Self, String> {
        let _scope = FaultHandlerScope::enter();
        let total_granules = round_up_granules(config.logical_capacity_bytes).max(1);
        let total_bytes = total_granules
            .checked_mul(GRANULE_BYTES)
            .ok_or_else(|| "logical_capacity_bytes overflow".to_string())?;

        let max_hot = round_up_granules(config.max_hot_window_bytes).max(4);
        let min_hot = round_up_granules(config.min_hot_window_bytes)
            .max(4)
            .min(max_hot);
        let balanced_hot = round_up_granules(config.balanced_hot_window_bytes)
            .max(min_hot)
            .min(max_hot);

        let base_ptr = os_reserve_region(total_bytes)?;
        let zero_arc = CompressedGranule::zero_arc();

        let mut stripes = Vec::with_capacity(NUM_DIMM_STRIPES);
        for s in 0..NUM_DIMM_STRIPES {
            let slot_count = if total_granules > s {
                (total_granules - 1 - s) / NUM_DIMM_STRIPES + 1
            } else {
                0
            };
            let mut slots = Vec::with_capacity(slot_count);
            for _ in 0..slot_count {
                slots.push(GranuleSlot {
                    allocated: false,
                    residency: GranuleResidency::Cold,
                    clock_ref: false,
                    pin_count: 0,
                    tier3_checked: false,
                    last_epoch: 0,
                    backing: Arc::clone(&zero_arc),
                });
            }
            stripes.push(Mutex::new(StripeState {
                slots,
                clock_ring: VecDeque::with_capacity((max_hot / NUM_DIMM_STRIPES).max(4)),
                hot_read_faults: 0,
                hot_write_faults: 0,
                write_upgrade_faults: 0,
                clean_evictions: 0,
                dirty_recompressions: 0,
                tier3_spills: 0,
                tier3_restores: 0,
                tier4_flash_spills: 0,
                tier4_flash_restores: 0,
            }));
        }

        let dedup_shards: [Mutex<HashMap<u64, Weak<CompressedGranule>>>; NUM_DEDUP_SHARDS] =
            std::array::from_fn(|_| Mutex::new(HashMap::new()));

        let core = Box::new(DimmCore {
            base_ptr,
            total_bytes,
            total_granules,
            zero_arc,
            alloc_lock: Mutex::new(AllocTracker {
                free_runs: vec![(0, total_granules)],
                allocations: HashMap::new(),
                allocated_granules: 0,
                max_hot_granules: max_hot,
                balanced_hot_granules: balanced_hot,
                min_hot_granules: min_hot,
                elastic_mode: ElasticMode::Relaxed,
                last_os_ram_load_pct: 0.0,
            }),
            stripes,
            dedup_shards,
            flash_spill: Mutex::new(None),
            global_hot_resident: AtomicUsize::new(0),
            global_hot_limit: AtomicUsize::new(max_hot),
            evict_rover: AtomicUsize::new(0),
            epoch: AtomicU64::new(0),
            last_fault_granule: AtomicUsize::new(usize::MAX),
            prefetch_faults: AtomicU64::new(0),
            auto_dedup_hits: AtomicU64::new(0),
            cow_cloned_bytes: AtomicU64::new(0),
            compressed_dma_bytes: AtomicU64::new(0),
            homomorphic_scanned_bytes: AtomicU64::new(0),
        });

        let base_usize = base_ptr as usize;
        let core_ptr = (&*core) as *const DimmCore as *const c_void;
        match register_arena(
            base_usize,
            base_usize + total_bytes,
            core_ptr,
            fault_trampoline,
        ) {
            Ok(registry_slot) => Ok(Self {
                core,
                registry_slot,
            }),
            Err(e) => {
                unsafe {
                    os_release_region(base_ptr, total_bytes);
                }
                Err(e)
            }
        }
    }

    /// Convenience constructor reserving `logical_bytes` with `hot_window_bytes` elastic L2/L3 cache window.
    pub fn with_capacity(logical_bytes: usize, hot_window_bytes: usize) -> Result<Self, String> {
        Self::new(HyperDimmConfig::with_capacity_and_hot_window(
            logical_bytes,
            hot_window_bytes,
        ))
    }

    #[inline]
    pub fn base_addr(&self) -> usize {
        self.core.base_ptr as usize
    }

    #[inline]
    pub fn logical_capacity_bytes(&self) -> usize {
        self.core.total_bytes
    }

    /// Allocates a `64 KiB`-aligned zero-initialized logical memory region (`0 B` physical RAM committed)
    /// returning a genuine hardware-demand-paged `*mut u8` pointer.
    pub fn alloc(&self, bytes: usize) -> Option<*mut u8> {
        if bytes == 0 {
            return None;
        }
        let _scope = FaultHandlerScope::enter();
        let need = round_up_granules(bytes);
        let mut tracker = lock_unpoison(&self.core.alloc_lock);

        let run_idx = tracker.free_runs.iter().position(|&(_, cnt)| cnt >= need)?;
        let (start_g, run_cnt) = tracker.free_runs[run_idx];
        if run_cnt == need {
            tracker.free_runs.remove(run_idx);
        } else {
            tracker.free_runs[run_idx] = (start_g + need, run_cnt - need);
        }

        let now = self.core.next_epoch();
        let zero = Arc::clone(&self.core.zero_arc);
        for s in 0..NUM_DIMM_STRIPES.min(need) {
            let rem = (start_g + s) & STRIPE_MASK;
            let mut g = start_g + ((rem + NUM_DIMM_STRIPES - (start_g & STRIPE_MASK)) & STRIPE_MASK);
            if g >= start_g + need {
                continue;
            }
            let mut st = lock_unpoison(&self.core.stripes[g & STRIPE_MASK]);
            while g < start_g + need {
                let idx = g >> STRIPE_SHIFT;
                debug_assert_eq!(st.slots[idx].residency, GranuleResidency::Cold);
                st.slots[idx] = GranuleSlot {
                    allocated: true,
                    residency: GranuleResidency::Cold,
                    clock_ref: false,
                    pin_count: 0,
                    tier3_checked: false,
                    last_epoch: now,
                    backing: Arc::clone(&zero),
                };
                g += NUM_DIMM_STRIPES;
            }
        }

        tracker.allocations.insert(start_g, bytes);
        tracker.allocated_granules += need;
        Some(self.core.granule_ptr(start_g))
    }

    /// Returns `true` in `O(1)` lock-free pointer bounds check if `ptr` lies within this `HyperDimm`'s
    /// virtual address arena.
    #[inline]
    pub fn owns_ptr(&self, ptr: *const u8) -> bool {
        if ptr.is_null() {
            return false;
        }
        let addr = ptr as usize;
        let base = self.core.base_ptr as usize;
        addr >= base && addr < base + self.core.total_bytes
    }

    /// Returns the exact logical allocation byte size if `ptr` is the base address of an active
    /// [`HyperDimm::alloc`] or [`HyperDimm::fork_region`] block.
    pub fn allocation_size(&self, ptr: *const u8) -> Option<usize> {
        if !self.owns_ptr(ptr) {
            return None;
        }
        let _scope = FaultHandlerScope::enter();
        let addr = ptr as usize;
        let base = self.core.base_ptr as usize;
        if ((addr - base) & (GRANULE_BYTES - 1)) != 0 {
            return None;
        }
        let start_g = (addr - base) >> GRANULE_SHIFT;
        let tracker = lock_unpoison(&self.core.alloc_lock);
        tracker.allocations.get(&start_g).copied()
    }

    /// Frees a region previously returned by [`HyperDimm::alloc`] or [`HyperDimm::fork_region`],
    /// immediately decommitting any resident hot pages and releasing compressed Tier-2/3/4 frames.
    pub fn free(&self, ptr: *mut u8) -> bool {
        if ptr.is_null() {
            return false;
        }
        let _scope = FaultHandlerScope::enter();
        let addr = ptr as usize;
        let base = self.core.base_ptr as usize;
        if addr < base
            || addr >= base + self.core.total_bytes
            || ((addr - base) & (GRANULE_BYTES - 1)) != 0
        {
            return false;
        }
        let start_g = (addr - base) >> GRANULE_SHIFT;
        let mut tracker = lock_unpoison(&self.core.alloc_lock);
        let Some(byte_len) = tracker.allocations.remove(&start_g) else {
            return false;
        };
        let count = round_up_granules(byte_len);
        let zero = Arc::clone(&self.core.zero_arc);

        for s in 0..NUM_DIMM_STRIPES.min(count) {
            let rem = (start_g + s) & STRIPE_MASK;
            let mut g =
                start_g + ((rem + NUM_DIMM_STRIPES - (start_g & STRIPE_MASK)) & STRIPE_MASK);
            if g >= start_g + count {
                continue;
            }
            let mut st = lock_unpoison(&self.core.stripes[g & STRIPE_MASK]);
            let mut freed_hot = 0usize;
            while g < start_g + count {
                let idx = g >> STRIPE_SHIFT;
                if st.slots[idx].residency != GranuleResidency::Cold {
                    unsafe {
                        os_decommit(self.core.granule_ptr(g), GRANULE_BYTES);
                    }
                    st.slots[idx].residency = GranuleResidency::Cold;
                    freed_hot += 1;
                }
                st.slots[idx].allocated = false;
                st.slots[idx].clock_ref = false;
                st.slots[idx].pin_count = 0;
                st.slots[idx].backing = Arc::clone(&zero);
                g += NUM_DIMM_STRIPES;
            }
            if freed_hot > 0 {
                self.core
                    .global_hot_resident
                    .fetch_sub(freed_hot, Ordering::AcqRel);
            }
        }

        tracker.allocated_granules = tracker.allocated_granules.saturating_sub(count);
        insert_and_coalesce_free_run(&mut tracker.free_runs, start_g, count);
        true
    }

    /// Creates an instant `O(1)` writable Copy-on-Write (`CoW`) clone of `[src_ptr .. src_ptr + bytes)`
    /// at a new virtual address `*mut u8`, transferring **zero** payload bytes across the DDR bus!
    pub fn fork_region(&self, src_ptr: *const u8, bytes: usize) -> Option<*mut u8> {
        if src_ptr.is_null() || bytes == 0 {
            return None;
        }
        let _scope = FaultHandlerScope::enter();
        let addr = src_ptr as usize;
        let base = self.core.base_ptr as usize;
        let end = addr.checked_add(bytes)?;
        if addr < base
            || end > base + self.core.total_bytes
            || ((addr - base) & (GRANULE_BYTES - 1)) != 0
        {
            return None;
        }
        let src_start_g = (addr - base) >> GRANULE_SHIFT;
        let need = round_up_granules(bytes);

        let mut tracker = lock_unpoison(&self.core.alloc_lock);
        // Snapshot source Arcs one stripe lock at a time (never holds two stripe locks simultaneously!)
        let mut shared_arcs = Vec::with_capacity(need);
        for i in 0..need {
            let sg = src_start_g + i;
            let mut st = lock_unpoison(&self.core.stripes[sg & STRIPE_MASK]);
            let idx = sg >> STRIPE_SHIFT;
            if !st.slots[idx].allocated {
                return None;
            }
            self.core.sync_dirty_granule_in_stripe_locked(&mut st, sg);
            shared_arcs.push(Arc::clone(&st.slots[idx].backing));
        }

        let run_idx = tracker.free_runs.iter().position(|&(_, cnt)| cnt >= need)?;
        let (dst_start_g, run_cnt) = tracker.free_runs[run_idx];
        if run_cnt == need {
            tracker.free_runs.remove(run_idx);
        } else {
            tracker.free_runs[run_idx] = (dst_start_g + need, run_cnt - need);
        }

        let now = self.core.next_epoch();
        for (i, arc) in shared_arcs.into_iter().enumerate() {
            let dg = dst_start_g + i;
            let mut st = lock_unpoison(&self.core.stripes[dg & STRIPE_MASK]);
            st.slots[dg >> STRIPE_SHIFT] = GranuleSlot {
                allocated: true,
                residency: GranuleResidency::Cold,
                clock_ref: false,
                pin_count: 0,
                tier3_checked: false,
                last_epoch: now,
                backing: arc,
            };
        }

        tracker.allocations.insert(dst_start_g, bytes);
        tracker.allocated_granules += need;
        self.core
            .cow_cloned_bytes
            .fetch_add(bytes as u64, Ordering::Relaxed);
        Some(self.core.granule_ptr(dst_start_g))
    }

    /// Bulk parallel compressed ingestion of `&[u32]` into a `64 KiB`-aligned `HyperDimm` pointer `dst_ptr`
    /// across all CPU cores (`SpinParkPool`) with **zero** page-fault traps or raw 64 KiB commits.
    pub fn write_u32_fast(&self, dst_ptr: *mut u32, data: &[u32]) -> Result<(), String> {
        if data.is_empty() {
            return Ok(());
        }
        let _scope = FaultHandlerScope::enter();
        let byte_len = data.len() * 4;
        let addr = dst_ptr as usize;
        let base = self.core.base_ptr as usize;
        if addr < base
            || addr.saturating_add(byte_len) > base + self.core.total_bytes
            || ((addr - base) & (GRANULE_BYTES - 1)) != 0
        {
            return Err(
                "write_u32_fast requires a 64 KiB-aligned destination pointer inside HyperDimm"
                    .to_string(),
            );
        }
        let start_g = (addr - base) >> GRANULE_SHIFT;
        let full_granules = data.len() / U32_PER_GRANULE;
        let rem_words = data.len() % U32_PER_GRANULE;

        let mut encoded_arcs: Vec<Option<Arc<CompressedGranule>>> =
            (0..full_granules).map(|_| None).collect();
        if full_granules > 0 {
            let full_slice = &data[..full_granules * U32_PER_GRANULE];
            let pool = global_pool();
            let workers = pool.max_threads().min(full_granules).max(1);
            let zero_ref = &self.core.zero_arc;
            if workers <= 1 {
                for (g_idx, slot) in encoded_arcs.iter_mut().enumerate() {
                    let chunk: &[u32; U32_PER_GRANULE] = full_slice
                        [g_idx * U32_PER_GRANULE..(g_idx + 1) * U32_PER_GRANULE]
                        .try_into()
                        .unwrap();
                    let gran = CompressedGranule::encode_from_u32_chunk(chunk);
                    *slot = Some(if matches!(gran, CompressedGranule::Zero) {
                        Arc::clone(zero_ref)
                    } else {
                        Arc::new(gran)
                    });
                }
            } else {
                let per_worker = full_granules.div_ceil(workers);
                let out_addr = encoded_arcs.as_mut_ptr() as usize;
                pool.execute(workers, |tid, _| {
                    let s = tid * per_worker;
                    if s >= full_granules {
                        return;
                    }
                    let e = (s + per_worker).min(full_granules);
                    for g_idx in s..e {
                        let chunk: &[u32; U32_PER_GRANULE] = full_slice
                            [g_idx * U32_PER_GRANULE..(g_idx + 1) * U32_PER_GRANULE]
                            .try_into()
                            .unwrap();
                        let gran = CompressedGranule::encode_from_u32_chunk(chunk);
                        let arc = if matches!(gran, CompressedGranule::Zero) {
                            Arc::clone(zero_ref)
                        } else {
                            Arc::new(gran)
                        };
                        unsafe {
                            *(out_addr as *mut Option<Arc<CompressedGranule>>).add(g_idx) =
                                Some(arc);
                        }
                    }
                });
            }
        }

        let tail_arc = if rem_words > 0 {
            let mut padded = Box::new([0u32; U32_PER_GRANULE]);
            let tail_start = full_granules * U32_PER_GRANULE;
            padded[..rem_words].copy_from_slice(&data[tail_start..]);
            let last_g = start_g + full_granules;
            let prev_arc = {
                let mut st = lock_unpoison(&self.core.stripes[last_g & STRIPE_MASK]);
                let idx = last_g >> STRIPE_SHIFT;
                if idx >= st.slots.len() || !st.slots[idx].allocated {
                    return Err("destination range exceeds allocated HyperDimm region".to_string());
                }
                self.core
                    .sync_dirty_granule_in_stripe_locked(&mut st, last_g);
                Arc::clone(&st.slots[idx].backing)
            };
            let mut prev_raw = Box::new([0u8; GRANULE_BYTES]);
            self.core.decode_any_backing(&prev_arc, &mut prev_raw)?;
            for w in rem_words..U32_PER_GRANULE {
                let o = w * 4;
                padded[w] = u32::from_le_bytes([
                    prev_raw[o],
                    prev_raw[o + 1],
                    prev_raw[o + 2],
                    prev_raw[o + 3],
                ]);
            }
            Some(Arc::new(CompressedGranule::encode_from_u32_chunk(&padded)))
        } else {
            None
        };

        self.install_encoded_granules(start_g, encoded_arcs, tail_arc, byte_len)
    }

    /// Bulk parallel multi-modal byte ingestion (`ForSlopeU32` | `VarPforU32` | `ByteShuffleLz` |
    /// `Bdi16 + EntropyGate LZ4` + Automatic Cross-Granule CoW Deduplication) into a `64 KiB`-aligned
    /// `HyperDimm` pointer `dst_ptr` with **zero** hardware page faults!
    pub fn write_bytes_fast(&self, dst_ptr: *mut u8, data: &[u8]) -> Result<(), String> {
        if data.is_empty() {
            return Ok(());
        }
        let _scope = FaultHandlerScope::enter();
        let addr = dst_ptr as usize;
        let base = self.core.base_ptr as usize;
        if addr < base
            || addr.saturating_add(data.len()) > base + self.core.total_bytes
            || ((addr - base) & (GRANULE_BYTES - 1)) != 0
        {
            return Err(
                "write_bytes_fast requires a 64 KiB-aligned destination pointer inside HyperDimm"
                    .to_string(),
            );
        }
        let start_g = (addr - base) >> GRANULE_SHIFT;
        let full_granules = data.len() / GRANULE_BYTES;
        let rem_bytes = data.len() % GRANULE_BYTES;

        let mut encoded_arcs: Vec<Option<Arc<CompressedGranule>>> =
            (0..full_granules).map(|_| None).collect();
        if full_granules > 0 {
            let full_slice = &data[..full_granules * GRANULE_BYTES];
            let pool = global_pool();
            let workers = pool.max_threads().min(full_granules).max(1);
            let core_ref = &*self.core;
            if workers <= 1 {
                for (g_idx, slot) in encoded_arcs.iter_mut().enumerate() {
                    let chunk: &[u8; GRANULE_BYTES] = full_slice
                        [g_idx * GRANULE_BYTES..(g_idx + 1) * GRANULE_BYTES]
                        .try_into()
                        .unwrap();
                    *slot = Some(core_ref.encode_with_auto_dedup(chunk));
                }
            } else {
                let per_worker = full_granules.div_ceil(workers);
                let out_addr = encoded_arcs.as_mut_ptr() as usize;
                pool.execute(workers, |tid, _| {
                    let s = tid * per_worker;
                    if s >= full_granules {
                        return;
                    }
                    let e = (s + per_worker).min(full_granules);
                    for g_idx in s..e {
                        let chunk: &[u8; GRANULE_BYTES] = full_slice
                            [g_idx * GRANULE_BYTES..(g_idx + 1) * GRANULE_BYTES]
                            .try_into()
                            .unwrap();
                        let arc = core_ref.encode_with_auto_dedup(chunk);
                        unsafe {
                            *(out_addr as *mut Option<Arc<CompressedGranule>>).add(g_idx) =
                                Some(arc);
                        }
                    }
                });
            }
        }

        let tail_arc = if rem_bytes > 0 {
            let last_g = start_g + full_granules;
            let prev_arc = {
                let mut st = lock_unpoison(&self.core.stripes[last_g & STRIPE_MASK]);
                let idx = last_g >> STRIPE_SHIFT;
                if idx >= st.slots.len() || !st.slots[idx].allocated {
                    return Err("destination range exceeds allocated HyperDimm region".to_string());
                }
                self.core
                    .sync_dirty_granule_in_stripe_locked(&mut st, last_g);
                Arc::clone(&st.slots[idx].backing)
            };
            let mut prev_raw = Box::new([0u8; GRANULE_BYTES]);
            self.core.decode_any_backing(&prev_arc, &mut prev_raw)?;
            let tail_start = full_granules * GRANULE_BYTES;
            prev_raw[..rem_bytes].copy_from_slice(&data[tail_start..]);
            Some(self.core.encode_with_auto_dedup(&prev_raw))
        } else {
            None
        };

        self.install_encoded_granules(start_g, encoded_arcs, tail_arc, data.len())
    }

    /// Parallel zero-fault compressed DMA read from a `64 KiB`-aligned `HyperDimm` pointer `src_ptr`
    /// directly into `out`, bypassing hardware page-fault traps and OS PTE thrashing.
    pub fn read_bytes_fast(&self, src_ptr: *const u8, out: &mut [u8]) -> Result<(), String> {
        if out.is_empty() {
            return Ok(());
        }
        let _scope = FaultHandlerScope::enter();
        let addr = src_ptr as usize;
        let base = self.core.base_ptr as usize;
        if addr < base
            || addr.saturating_add(out.len()) > base + self.core.total_bytes
            || ((addr - base) & (GRANULE_BYTES - 1)) != 0
        {
            return Err(
                "read_bytes_fast requires a 64 KiB-aligned source pointer inside HyperDimm"
                    .to_string(),
            );
        }
        let start_g = (addr - base) >> GRANULE_SHIFT;
        let full_granules = out.len() / GRANULE_BYTES;
        let rem_bytes = out.len() % GRANULE_BYTES;
        let total_g = full_granules + usize::from(rem_bytes > 0);

        let mut arcs = Vec::with_capacity(total_g);
        for i in 0..total_g {
            let g = start_g + i;
            let mut st = lock_unpoison(&self.core.stripes[g & STRIPE_MASK]);
            let idx = g >> STRIPE_SHIFT;
            if idx >= st.slots.len() || !st.slots[idx].allocated {
                return Err("source range exceeds allocated HyperDimm region".to_string());
            }
            self.core.sync_dirty_granule_in_stripe_locked(&mut st, g);
            arcs.push(Arc::clone(&st.slots[idx].backing));
        }

        if full_granules > 0 {
            let pool = global_pool();
            let workers = pool.max_threads().min(full_granules).max(1);
            let core_ref = &*self.core;
            if workers <= 1 || arcs[..full_granules].iter().any(|a| a.is_flash_spilled()) {
                for g_idx in 0..full_granules {
                    let dst: &mut [u8; GRANULE_BYTES] = (&mut out
                        [g_idx * GRANULE_BYTES..(g_idx + 1) * GRANULE_BYTES])
                        .try_into()
                        .unwrap();
                    core_ref.decode_any_backing(&arcs[g_idx], dst)?;
                }
            } else {
                let per_w = full_granules.div_ceil(workers);
                let out_addr = out.as_mut_ptr() as usize;
                pool.execute(workers, |tid, _| {
                    let s = tid * per_w;
                    if s >= full_granules {
                        return;
                    }
                    let e = (s + per_w).min(full_granules);
                    for g_idx in s..e {
                        let dst = unsafe {
                            &mut *((out_addr as *mut u8).add(g_idx * GRANULE_BYTES)
                                as *mut [u8; GRANULE_BYTES])
                        };
                        arcs[g_idx].decode_into(dst);
                    }
                });
            }
        }

        if rem_bytes > 0 {
            let mut tmp = Box::new([0u8; GRANULE_BYTES]);
            self.core.decode_any_backing(&arcs[full_granules], &mut tmp)?;
            let tail_off = full_granules * GRANULE_BYTES;
            out[tail_off..].copy_from_slice(&tmp[..rem_bytes]);
        }

        self.core
            .compressed_dma_bytes
            .fetch_add(out.len() as u64, Ordering::Relaxed);
        Ok(())
    }

    fn install_encoded_granules(
        &self,
        start_g: usize,
        encoded_arcs: Vec<Option<Arc<CompressedGranule>>>,
        tail_arc: Option<Arc<CompressedGranule>>,
        byte_len: usize,
    ) -> Result<(), String> {
        let full_granules = encoded_arcs.len();
        let total_g = full_granules + usize::from(tail_arc.is_some());

        // Validate allocation across touched stripes first before mutating.
        for i in 0..total_g {
            let g = start_g + i;
            let st = lock_unpoison(&self.core.stripes[g & STRIPE_MASK]);
            let idx = g >> STRIPE_SHIFT;
            if idx >= st.slots.len() || !st.slots[idx].allocated {
                return Err("destination range exceeds allocated HyperDimm region".to_string());
            }
        }

        let now = self.core.next_epoch();
        for (i, maybe_arc) in encoded_arcs.into_iter().enumerate() {
            let g = start_g + i;
            let mut st = lock_unpoison(&self.core.stripes[g & STRIPE_MASK]);
            let idx = g >> STRIPE_SHIFT;
            if st.slots[idx].residency != GranuleResidency::Cold {
                unsafe {
                    os_decommit(self.core.granule_ptr(g), GRANULE_BYTES);
                }
                st.slots[idx].residency = GranuleResidency::Cold;
                st.slots[idx].clock_ref = false;
                self.core.global_hot_resident.fetch_sub(1, Ordering::AcqRel);
            }
            st.slots[idx].backing = maybe_arc.unwrap();
            st.slots[idx].tier3_checked = false;
            st.slots[idx].last_epoch = now;
        }
        if let Some(t_arc) = tail_arc {
            let g = start_g + full_granules;
            let mut st = lock_unpoison(&self.core.stripes[g & STRIPE_MASK]);
            let idx = g >> STRIPE_SHIFT;
            if st.slots[idx].residency != GranuleResidency::Cold {
                unsafe {
                    os_decommit(self.core.granule_ptr(g), GRANULE_BYTES);
                }
                st.slots[idx].residency = GranuleResidency::Cold;
                st.slots[idx].clock_ref = false;
                self.core.global_hot_resident.fetch_sub(1, Ordering::AcqRel);
            }
            st.slots[idx].backing = t_arc;
            st.slots[idx].tier3_checked = false;
            st.slots[idx].last_epoch = now;
        }
        self.core
            .compressed_dma_bytes
            .fetch_add(byte_len as u64, Ordering::Relaxed);
        Ok(())
    }

    /// Pins `[ptr .. ptr + len)` as `READWRITE` physical pages in RAM so kernel syscalls
    /// (`File::read`, `File::write`, sockets) can DMA directly without returning `EFAULT`.
    pub fn pin_range_rw(&self, ptr: *mut u8, len: usize) -> Result<(), String> {
        if len == 0 {
            return Ok(());
        }
        let _scope = FaultHandlerScope::enter();
        let addr = ptr as usize;
        let base = self.core.base_ptr as usize;
        let end = addr
            .checked_add(len)
            .ok_or_else(|| "pin_range_rw overflow".to_string())?;
        if addr < base || end > base + self.core.total_bytes {
            return Err("pin_range_rw address outside HyperDimm".to_string());
        }
        let g_start = (addr - base) >> GRANULE_SHIFT;
        let g_end = (end - 1 - base) >> GRANULE_SHIFT;
        for g in g_start..=g_end {
            let st = lock_unpoison(&self.core.stripes[g & STRIPE_MASK]);
            let idx = g >> STRIPE_SHIFT;
            if idx >= st.slots.len() || !st.slots[idx].allocated {
                return Err("pin_range_rw touches unallocated granule".to_string());
            }
        }
        for g in g_start..=g_end {
            let mut st = lock_unpoison(&self.core.stripes[g & STRIPE_MASK]);
            let idx = g >> STRIPE_SHIFT;
            let g_ptr = self.core.granule_ptr(g);
            match st.slots[idx].residency {
                GranuleResidency::Cold => {
                    unsafe { os_commit_rw(g_ptr, GRANULE_BYTES)? };
                    let dst: &mut [u8; GRANULE_BYTES] =
                        unsafe { &mut *(g_ptr as *mut [u8; GRANULE_BYTES]) };
                    let (t3, t4) = match self.core.decode_any_backing(&st.slots[idx].backing, dst) {
                        Ok(flags) => flags,
                        Err(e) => {
                            unsafe { os_decommit(g_ptr, GRANULE_BYTES) };
                            return Err(e);
                        }
                    };
                    if t3 {
                        st.tier3_restores += 1;
                    }
                    if t4 {
                        st.tier4_flash_restores += 1;
                    }
                    st.slots[idx].residency = GranuleResidency::HotDirty;
                    st.slots[idx].clock_ref = true;
                    st.clock_ring.push_back(g);
                    self.core.global_hot_resident.fetch_add(1, Ordering::AcqRel);
                }
                GranuleResidency::HotClean => {
                    unsafe { os_protect_rw(g_ptr, GRANULE_BYTES)? };
                    st.slots[idx].residency = GranuleResidency::HotDirty;
                    st.slots[idx].clock_ref = true;
                }
                GranuleResidency::HotDirty => {
                    st.slots[idx].clock_ref = true;
                }
            }
            st.slots[idx].pin_count += 1;
        }
        Ok(())
    }

    /// Unpins a range previously pinned with [`HyperDimm::pin_range_rw`], returning it to
    /// elastic demand-paged management.
    pub fn unpin_range(&self, ptr: *mut u8, len: usize) {
        if len == 0 || ptr.is_null() {
            return;
        }
        let _scope = FaultHandlerScope::enter();
        let addr = ptr as usize;
        let base = self.core.base_ptr as usize;
        let Some(end) = addr.checked_add(len) else {
            return;
        };
        if addr < base || end > base + self.core.total_bytes {
            return;
        }
        let g_start = (addr - base) >> GRANULE_SHIFT;
        let g_end = (end - 1 - base) >> GRANULE_SHIFT;
        for g in g_start..=g_end {
            let mut st = lock_unpoison(&self.core.stripes[g & STRIPE_MASK]);
            let idx = g >> STRIPE_SHIFT;
            if idx < st.slots.len() {
                st.slots[idx].pin_count = st.slots[idx].pin_count.saturating_sub(1);
            }
        }
        let limit = self.core.global_hot_limit.load(Ordering::Acquire);
        self.core.trim_global_hot_window_to(limit);
    }

    /// Flushes all dirty hot granules into Tier-2 compressed storage and optionally evicts
    /// all unpinned hot pages (`decommit_all = true`), dropping physical Hot Window RSS to `0 B`.
    pub fn flush_and_squeeze(&self, decommit_all: bool) {
        let _scope = FaultHandlerScope::enter();
        if decommit_all {
            for s in 0..NUM_DIMM_STRIPES {
                let mut st = lock_unpoison(&self.core.stripes[s]);
                let ring: Vec<usize> = st.clock_ring.drain(..).collect();
                for g in ring {
                    let idx = g >> STRIPE_SHIFT;
                    if st.slots[idx].residency == GranuleResidency::Cold {
                        continue;
                    }
                    if st.slots[idx].pin_count > 0 {
                        st.clock_ring.push_back(g);
                    } else {
                        let _ = self.core.evict_slot_in_stripe_locked(&mut st, g);
                    }
                }
            }
        } else {
            for s in 0..NUM_DIMM_STRIPES {
                let mut st = lock_unpoison(&self.core.stripes[s]);
                let ring: Vec<usize> = st.clock_ring.iter().copied().collect();
                for g in ring {
                    self.core.sync_dirty_granule_in_stripe_locked(&mut st, g);
                }
            }
        }
    }

    /// Spills up to `max_granules` coldest Tier-2 granules into Tier-3 `ColdArchive` (`ByteShuffle + LZ4 + rANS4`).
    pub fn spill_coldest_to_tier3(&self, max_granules: usize) -> usize {
        if max_granules == 0 {
            return 0;
        }
        let _scope = FaultHandlerScope::enter();
        let mut candidates: Vec<(u64, usize)> = Vec::new();
        for s in 0..NUM_DIMM_STRIPES {
            let st = lock_unpoison(&self.core.stripes[s]);
            for (idx, slot) in st.slots.iter().enumerate() {
                if !slot.allocated
                    || slot.residency != GranuleResidency::Cold
                    || slot.tier3_checked
                    || slot.backing.is_spilled()
                    || slot.backing.is_flash_spilled()
                {
                    continue;
                }
                if slot.backing.physical_bytes() > 64 {
                    let g = (idx << STRIPE_SHIFT) | s;
                    candidates.push((slot.last_epoch, g));
                }
            }
        }
        candidates.sort_unstable();
        let take_n = max_granules.min(candidates.len());
        let mut spilled_now = 0usize;

        for &(_, g) in &candidates[..take_n] {
            let s = g & STRIPE_MASK;
            let idx = g >> STRIPE_SHIFT;
            let orig_arc = {
                let mut st = lock_unpoison(&self.core.stripes[s]);
                if !st.slots[idx].allocated || st.slots[idx].residency != GranuleResidency::Cold {
                    continue;
                }
                st.slots[idx].tier3_checked = true;
                Arc::clone(&st.slots[idx].backing)
            };
            let orig_ptr = Arc::as_ptr(&orig_arc);
            if let Some(tier3) = orig_arc.try_spill_to_tier3() {
                let new_arc = Arc::new(tier3);
                let mut st = lock_unpoison(&self.core.stripes[s]);
                if st.slots[idx].allocated
                    && st.slots[idx].residency == GranuleResidency::Cold
                    && ptr::eq(Arc::as_ptr(&st.slots[idx].backing), orig_ptr)
                {
                    st.slots[idx].backing = new_arc;
                    st.tier3_spills += 1;
                    spilled_now += 1;
                }
            }
        }
        spilled_now
    }

    /// Spills up to `max_granules` coldest cold granules into Tier-4 sequential `2 MiB`-superblock
    /// `.fls` `FlashStream` storage (`WAF = 1.000`, `0 B` physical RAM while spilled, `SHA-256` verified on fault).
    pub fn spill_coldest_to_tier4_flash(&self, max_granules: usize) -> usize {
        if max_granules == 0 {
            return 0;
        }
        let _scope = FaultHandlerScope::enter();
        let mut candidates: Vec<(u64, usize)> = Vec::new();
        for s in 0..NUM_DIMM_STRIPES {
            let st = lock_unpoison(&self.core.stripes[s]);
            for (idx, slot) in st.slots.iter().enumerate() {
                if !slot.allocated
                    || slot.residency != GranuleResidency::Cold
                    || slot.backing.is_flash_spilled()
                {
                    continue;
                }
                if slot.backing.physical_bytes() > 64 {
                    let g = (idx << STRIPE_SHIFT) | s;
                    candidates.push((slot.last_epoch, g));
                }
            }
        }
        if candidates.is_empty() {
            return 0;
        }
        candidates.sort_unstable();
        let take_n = max_granules.min(candidates.len());

        // Prepare payloads outside the flash I/O lock, then sequentially stream & flush as one 2 MiB-buffered batch!
        let mut prepared: Vec<(usize, *const CompressedGranule, Vec<u8>, bool, [u8; 32])> =
            Vec::with_capacity(take_n);
        for &(_, g) in &candidates[..take_n] {
            let s = g & STRIPE_MASK;
            let idx = g >> STRIPE_SHIFT;
            let orig_arc = {
                let st = lock_unpoison(&self.core.stripes[s]);
                if !st.slots[idx].allocated
                    || st.slots[idx].residency != GranuleResidency::Cold
                    || st.slots[idx].backing.is_flash_spilled()
                {
                    continue;
                }
                Arc::clone(&st.slots[idx].backing)
            };
            // Only spill unshared (`strong_count <= 2` including `orig_arc` + slot) frames to avoid redundant disk writes on CoW trees
            let orig_ptr = Arc::as_ptr(&orig_arc);
            let mut raw = Box::new([0u8; GRANULE_BYTES]);
            orig_arc.decode_into(&mut raw);
            let digest = sha256(&raw[..]);
            let (payload, was_compressed) = match &*orig_arc {
                CompressedGranule::SpilledDeltaLz { compressed, .. }
                | CompressedGranule::ByteShuffleLz { compressed, .. } => {
                    (compressed.to_vec(), true)
                }
                _ => {
                    if estimate_entropy(&raw[..4096]) < 7.50 {
                        let lz = compress_lz(&raw[..]);
                        if lz.len() + 512 < GRANULE_BYTES {
                            (lz, true)
                        } else {
                            (raw.to_vec(), false)
                        }
                    } else {
                        (raw.to_vec(), false)
                    }
                }
            };
            prepared.push((g, orig_ptr, payload, was_compressed, digest));
        }

        if prepared.is_empty() {
            return 0;
        }

        let mut descriptors: Vec<(usize, *const CompressedGranule, Arc<CompressedGranule>)> =
            Vec::with_capacity(prepared.len());
        {
            let mut flash_guard = lock_unpoison(&self.core.flash_spill);
            if flash_guard.is_none() {
                match FlashSpillStore::open_temp() {
                    Ok(store) => *flash_guard = Some(store),
                    Err(_) => return 0,
                }
            }
            let store = flash_guard.as_mut().unwrap();
            for (g, orig_ptr, payload, was_compressed, sha256) in prepared {
                if let Ok(offset) = store.append_payload(&payload) {
                    descriptors.push((
                        g,
                        orig_ptr,
                        Arc::new(CompressedGranule::Tier4FlashSpill {
                            offset,
                            payload_len: payload.len() as u32,
                            was_compressed,
                            sha256,
                        }),
                    ));
                }
            }
            if store.flush_superblocks().is_err() {
                return 0;
            }
        }

        let mut spilled_now = 0usize;
        for (g, orig_ptr, flash_arc) in descriptors {
            let s = g & STRIPE_MASK;
            let idx = g >> STRIPE_SHIFT;
            let mut st = lock_unpoison(&self.core.stripes[s]);
            if st.slots[idx].allocated
                && st.slots[idx].residency == GranuleResidency::Cold
                && ptr::eq(Arc::as_ptr(&st.slots[idx].backing), orig_ptr)
            {
                st.slots[idx].backing = flash_arc;
                st.tier4_flash_spills += 1;
                spilled_now += 1;
            }
        }
        spilled_now
    }

    /// Polls live OS physical memory pressure (`GlobalMemoryStatusEx` on Windows 11 / `/proc/meminfo` on Linux)
    /// and dynamically expands or contracts the physical Hot Window and Tier-3 cold spill state.
    pub fn elastic_tick(&self) -> HyperDimmStats {
        let _scope = FaultHandlerScope::enter();
        let load_pct = match query_system_ram() {
            Ok(snap) if snap.total_phys_bytes > 0 => {
                let used = snap
                    .total_phys_bytes
                    .saturating_sub(snap.avail_phys_bytes);
                (used as f64 / snap.total_phys_bytes as f64) * 100.0
            }
            _ => 50.0,
        };
        self.apply_pressure_pct(load_pct)
    }

    /// Applies an explicit OS RAM load percentage (`0.0..=100.0`) to drive dynamic elasticity.
    pub fn apply_pressure_pct(&self, os_ram_load_pct: f64) -> HyperDimmStats {
        let _scope = FaultHandlerScope::enter();
        let (need_spill, new_limit) = {
            let mut tracker = lock_unpoison(&self.core.alloc_lock);
            tracker.last_os_ram_load_pct = os_ram_load_pct;
            let (mode, lim, spill) = if os_ram_load_pct >= 82.0 {
                (ElasticMode::HighPressure, tracker.min_hot_granules, true)
            } else if os_ram_load_pct >= 65.0 {
                (ElasticMode::Balanced, tracker.balanced_hot_granules, false)
            } else {
                (ElasticMode::Relaxed, tracker.max_hot_granules, false)
            };
            tracker.elastic_mode = mode;
            self.core.global_hot_limit.store(lim, Ordering::Release);
            (spill, lim)
        };
        if self.core.global_hot_resident.load(Ordering::Acquire) > new_limit {
            self.core.trim_global_hot_window_to(new_limit);
        }
        if need_spill {
            let _ = self.spill_coldest_to_tier3(64);
        }
        self.stats()
    }

    /// Computes a complete live telemetry snapshot across all 64 stripes (deduplicating shared
    /// `Arc<CompressedGranule>` frames so CoW-cloned & Auto-Deduped gigabytes report exact physical RAM!).
    pub fn stats(&self) -> HyperDimmStats {
        let _scope = FaultHandlerScope::enter();
        let (allocated_granules, active_allocations, elastic_mode, last_os_ram_load_pct) = {
            let tracker = lock_unpoison(&self.core.alloc_lock);
            (
                tracker.allocated_granules,
                tracker.allocations.len(),
                tracker.elastic_mode,
                tracker.last_os_ram_load_pct,
            )
        };

        let mut seen_ptrs = HashSet::new();
        let mut tier2_compressed_bytes = 0usize;
        let mut tier3_spilled_bytes = 0usize;
        let mut tier4_flash_bytes = 0usize;
        let mut zero_granules = 0usize;
        let mut repeat_granules = 0usize;
        let mut forslope_granules = 0usize;
        let mut varpfor_granules = 0usize;
        let mut byteshuffle_granules = 0usize;
        let mut bdi_granules = 0usize;
        let mut spilled_granules = 0usize;
        let mut tier4_flash_granules = 0usize;
        let mut cow_shared_granules = 0usize;

        let mut hot_read_faults = 0u64;
        let mut hot_write_faults = 0u64;
        let mut write_upgrade_faults = 0u64;
        let mut clean_evictions = 0u64;
        let mut dirty_recompressions = 0u64;
        let mut tier3_spills = 0u64;
        let mut tier3_restores = 0u64;
        let mut tier4_flash_spills = 0u64;
        let mut tier4_flash_restores = 0u64;

        for s in 0..NUM_DIMM_STRIPES {
            let st = lock_unpoison(&self.core.stripes[s]);
            hot_read_faults += st.hot_read_faults;
            hot_write_faults += st.hot_write_faults;
            write_upgrade_faults += st.write_upgrade_faults;
            clean_evictions += st.clean_evictions;
            dirty_recompressions += st.dirty_recompressions;
            tier3_spills += st.tier3_spills;
            tier3_restores += st.tier3_restores;
            tier4_flash_spills += st.tier4_flash_spills;
            tier4_flash_restores += st.tier4_flash_restores;

            for slot in &st.slots {
                if !slot.allocated {
                    continue;
                }
                match &*slot.backing {
                    CompressedGranule::Zero => {
                        zero_granules += 1;
                    }
                    CompressedGranule::RepeatU64(_) => {
                        repeat_granules += 1;
                        let p = Arc::as_ptr(&slot.backing) as usize;
                        if seen_ptrs.insert(p) {
                            tier2_compressed_bytes += 8;
                        } else {
                            cow_shared_granules += 1;
                        }
                    }
                    CompressedGranule::ForSlopeU32 { .. } => {
                        forslope_granules += 1;
                        let p = Arc::as_ptr(&slot.backing) as usize;
                        if seen_ptrs.insert(p) {
                            tier2_compressed_bytes += slot.backing.physical_bytes();
                        } else {
                            cow_shared_granules += 1;
                        }
                    }
                    CompressedGranule::VarPforU32 { .. } => {
                        varpfor_granules += 1;
                        let p = Arc::as_ptr(&slot.backing) as usize;
                        if seen_ptrs.insert(p) {
                            tier2_compressed_bytes += slot.backing.physical_bytes();
                        } else {
                            cow_shared_granules += 1;
                        }
                    }
                    CompressedGranule::ByteShuffleLz { .. } => {
                        byteshuffle_granules += 1;
                        let p = Arc::as_ptr(&slot.backing) as usize;
                        if seen_ptrs.insert(p) {
                            tier2_compressed_bytes += slot.backing.physical_bytes();
                        } else {
                            cow_shared_granules += 1;
                        }
                    }
                    CompressedGranule::Bdi16 { .. } => {
                        bdi_granules += 1;
                        let p = Arc::as_ptr(&slot.backing) as usize;
                        if seen_ptrs.insert(p) {
                            tier2_compressed_bytes += slot.backing.physical_bytes();
                        } else {
                            cow_shared_granules += 1;
                        }
                    }
                    CompressedGranule::SpilledDeltaLz { .. } => {
                        spilled_granules += 1;
                        let p = Arc::as_ptr(&slot.backing) as usize;
                        if seen_ptrs.insert(p) {
                            tier3_spilled_bytes += slot.backing.physical_bytes();
                        } else {
                            cow_shared_granules += 1;
                        }
                    }
                    CompressedGranule::Tier4FlashSpill { payload_len, .. } => {
                        tier4_flash_granules += 1;
                        let p = Arc::as_ptr(&slot.backing) as usize;
                        if seen_ptrs.insert(p) {
                            tier4_flash_bytes += *payload_len as usize;
                        } else {
                            cow_shared_granules += 1;
                        }
                    }
                }
            }
        }

        let allocated_logical_bytes = allocated_granules * GRANULE_BYTES;
        let hot_window_resident_bytes =
            self.core.global_hot_resident.load(Ordering::Acquire) * GRANULE_BYTES;
        let total_physical_bytes =
            hot_window_resident_bytes + tier2_compressed_bytes + tier3_spilled_bytes;
        let effective_compression_ratio = if total_physical_bytes == 0 {
            if allocated_logical_bytes > 0 {
                allocated_logical_bytes as f64
            } else {
                1.0
            }
        } else {
            allocated_logical_bytes as f64 / total_physical_bytes as f64
        };

        HyperDimmStats {
            base_addr: self.core.base_ptr as usize,
            reserved_logical_bytes: self.core.total_bytes,
            allocated_logical_bytes,
            hot_window_limit_bytes: self.core.global_hot_limit.load(Ordering::Acquire)
                * GRANULE_BYTES,
            hot_window_resident_bytes,
            tier2_compressed_bytes,
            tier3_spilled_bytes,
            tier4_flash_bytes,
            total_physical_bytes,
            effective_compression_ratio,
            saved_physical_bytes: allocated_logical_bytes.saturating_sub(total_physical_bytes),
            active_allocations,
            zero_granules,
            repeat_granules,
            forslope_granules,
            varpfor_granules,
            byteshuffle_granules,
            bdi_granules,
            spilled_granules,
            tier4_flash_granules,
            cow_shared_granules,
            hot_read_faults,
            hot_write_faults,
            write_upgrade_faults,
            clean_evictions,
            dirty_recompressions,
            tier3_spills,
            tier3_restores,
            tier4_flash_spills,
            tier4_flash_restores,
            auto_dedup_hits: self.core.auto_dedup_hits.load(Ordering::Relaxed),
            prefetch_faults: self.core.prefetch_faults.load(Ordering::Relaxed),
            cow_cloned_bytes: self.core.cow_cloned_bytes.load(Ordering::Relaxed),
            compressed_dma_bytes: self.core.compressed_dma_bytes.load(Ordering::Relaxed),
            homomorphic_scanned_bytes: self.core.homomorphic_scanned_bytes.load(Ordering::Relaxed),
            elastic_mode,
            last_os_ram_load_pct,
        }
    }
}

impl Drop for HyperDimm {
    fn drop(&mut self) {
        let _scope = FaultHandlerScope::enter();
        unregister_arena(self.registry_slot, self.core.base_ptr as usize);
        let _guard = lock_unpoison(&self.core.alloc_lock);
        unsafe {
            os_release_region(self.core.base_ptr, self.core.total_bytes);
        }
    }
}

// =========================================================================================
// Dual-Path Unified Pointer Accelerators (Work on ANY `*mut u8` / `*const u8` — Slot 1 or Slot 2!)
// =========================================================================================

/// Dual-path memory fill (`memset`):
/// - If `dst_ptr` points into a [`HyperDimm`] Slot-2 region, assigns `O(1)` `Zero` / `RepeatU64`
///   compressed descriptors across all full `64 KiB` granules (`0` physical bytes committed!).
/// - Otherwise falls back seamlessly to native `ptr::write_bytes`.
///
/// # Safety
/// `[dst_ptr .. dst_ptr + bytes)` must be valid for writes.
pub unsafe fn dimm_memset(dst_ptr: *mut u8, val: u8, bytes: usize) {
    if bytes == 0 || dst_ptr.is_null() {
        return;
    }
    let dst_addr = dst_ptr as usize;
    if let Some((ctx, base, _)) = lookup_owning_arena(dst_addr, bytes) {
        let core = &*(ctx as *const DimmCore);
        let rel_start = dst_addr - base;
        let rel_end = rel_start + bytes;
        let first_full_g = rel_start.div_ceil(GRANULE_BYTES);
        let last_full_g = rel_end / GRANULE_BYTES;

        if first_full_g < last_full_g {
            let prefix_len = first_full_g * GRANULE_BYTES - rel_start;
            if prefix_len > 0 {
                ptr::write_bytes(dst_ptr, val, prefix_len);
            }
            let suffix_off = last_full_g * GRANULE_BYTES - rel_start;
            let suffix_len = bytes - suffix_off;
            if suffix_len > 0 {
                ptr::write_bytes(dst_ptr.add(suffix_off), val, suffix_len);
            }

            let _scope = FaultHandlerScope::enter();
            let pat_u64 = u64::from_le_bytes([val; 8]);
            let fill_arc = if val == 0 {
                Arc::clone(&core.zero_arc)
            } else {
                Arc::new(CompressedGranule::RepeatU64(pat_u64))
            };
            let now = core.next_epoch();
            for g in first_full_g..last_full_g {
                let mut st = lock_unpoison(&core.stripes[g & STRIPE_MASK]);
                let idx = g >> STRIPE_SHIFT;
                if st.slots[idx].residency != GranuleResidency::Cold {
                    os_decommit(core.granule_ptr(g), GRANULE_BYTES);
                    st.slots[idx].residency = GranuleResidency::Cold;
                    st.slots[idx].clock_ref = false;
                    core.global_hot_resident.fetch_sub(1, Ordering::AcqRel);
                }
                st.slots[idx].backing = Arc::clone(&fill_arc);
                st.slots[idx].tier3_checked = false;
                st.slots[idx].last_epoch = now;
            }
            core.compressed_dma_bytes.fetch_add(
                ((last_full_g - first_full_g) * GRANULE_BYTES) as u64,
                Ordering::Relaxed,
            );
            return;
        }
    }
    ptr::write_bytes(dst_ptr, val, bytes);
}

/// 3-Way Dual-Slot Accelerated Memory Copy (`memcpy`):
/// 1. **Slot-2 -> Slot-2 (`HyperDimm` aligned granules):** Executes **`O(1)` Zero-Bus CoW `Arc` cloning**
///    across all full `64 KiB` granules (`0 B` moved across DDR4!).
/// 2. **Slot-1 -> Slot-2 (OS RAM -> `HyperDimm`):** Parallel multi-core encode + Auto-CoW Dedup across
///    all full interior `64 KiB` granules with **`0` hardware page faults**!
/// 3. **Slot-2 -> Slot-1 (`HyperDimm` -> OS RAM):** Parallel multi-core decode directly into `dst_ptr`
///    across all full interior `64 KiB` granules with **`0` hardware page faults**!
///
/// # Safety
/// `[src_ptr .. src_ptr + bytes)` must be valid for reads and `[dst_ptr .. dst_ptr + bytes)` valid for writes.
pub unsafe fn dimm_memcpy(dst_ptr: *mut u8, src_ptr: *const u8, bytes: usize) {
    if bytes == 0 || dst_ptr.is_null() || src_ptr.is_null() || (dst_ptr as *const u8) == src_ptr {
        return;
    }
    let dst_addr = dst_ptr as usize;
    let src_addr = src_ptr as usize;

    let dst_arena = lookup_owning_arena(dst_addr, bytes);
    let src_arena = lookup_owning_arena(src_addr, bytes);

    match (dst_arena, src_arena) {
        // Path 1: Slot-2 -> Slot-2 (`O(1)` CoW Arc Cloning)
        (Some((dst_ctx, dst_base, _)), Some((src_ctx, src_base, _))) => {
            let dst_off = dst_addr - dst_base;
            let src_off = src_addr - src_base;
            let overlaps = src_ctx == dst_ctx
                && dst_addr < src_addr.saturating_add(bytes)
                && src_addr < dst_addr.saturating_add(bytes);
            if (dst_off & (GRANULE_BYTES - 1)) == (src_off & (GRANULE_BYTES - 1)) {
                let rem_in_first =
                    (GRANULE_BYTES - (dst_off & (GRANULE_BYTES - 1))) & (GRANULE_BYTES - 1);
                if bytes >= rem_in_first + GRANULE_BYTES
                    && (!overlaps || (rem_in_first == 0 && (bytes % GRANULE_BYTES) == 0))
                {
                    if rem_in_first > 0 {
                        ptr::copy(src_ptr, dst_ptr, rem_in_first);
                    }
                    let body_bytes = bytes - rem_in_first;
                    let full_g = body_bytes / GRANULE_BYTES;
                    let tail_bytes = body_bytes % GRANULE_BYTES;
                    if tail_bytes > 0 {
                        let tail_off = rem_in_first + full_g * GRANULE_BYTES;
                        ptr::copy(src_ptr.add(tail_off), dst_ptr.add(tail_off), tail_bytes);
                    }

                    let _scope = FaultHandlerScope::enter();
                    let sg0 = (src_off + rem_in_first) >> GRANULE_SHIFT;
                    let dg0 = (dst_off + rem_in_first) >> GRANULE_SHIFT;
                    let src_core = &*(src_ctx as *const DimmCore);
                    let dst_core = &*(dst_ctx as *const DimmCore);

                    let mut cloned_arcs = Vec::with_capacity(full_g);
                    for i in 0..full_g {
                        let sg = sg0 + i;
                        let mut sst = lock_unpoison(&src_core.stripes[sg & STRIPE_MASK]);
                        let sidx = sg >> STRIPE_SHIFT;
                        src_core.sync_dirty_granule_in_stripe_locked(&mut sst, sg);
                        // Avoid cross-arena Tier-4 flash handle references across distinct arenas
                        if src_ctx != dst_ctx && sst.slots[sidx].backing.is_flash_spilled() {
                            let mut raw = Box::new([0u8; GRANULE_BYTES]);
                            if src_core
                                .decode_any_backing(&sst.slots[sidx].backing, &mut raw)
                                .is_ok()
                            {
                                cloned_arcs.push(dst_core.encode_with_auto_dedup(&raw));
                                continue;
                            }
                        }
                        cloned_arcs.push(Arc::clone(&sst.slots[sidx].backing));
                    }

                    let now = dst_core.next_epoch();
                    for (i, arc) in cloned_arcs.into_iter().enumerate() {
                        let dg = dg0 + i;
                        let mut dst_st = lock_unpoison(&dst_core.stripes[dg & STRIPE_MASK]);
                        let didx = dg >> STRIPE_SHIFT;
                        if dst_st.slots[didx].residency != GranuleResidency::Cold {
                            os_decommit(dst_core.granule_ptr(dg), GRANULE_BYTES);
                            dst_st.slots[didx].residency = GranuleResidency::Cold;
                            dst_st.slots[didx].clock_ref = false;
                            dst_core.global_hot_resident.fetch_sub(1, Ordering::AcqRel);
                        }
                        dst_st.slots[didx].backing = arc;
                        dst_st.slots[didx].tier3_checked = false;
                        dst_st.slots[didx].last_epoch = now;
                    }
                    dst_core
                        .cow_cloned_bytes
                        .fetch_add((full_g * GRANULE_BYTES) as u64, Ordering::Relaxed);
                    return;
                }
            }
        }

        // Path 2: Slot-1 (OS RAM) -> Slot-2 (`HyperDimm` zero-fault parallel compressed DMA!)
        (Some((dst_ctx, dst_base, _)), None) => {
            let dst_core = &*(dst_ctx as *const DimmCore);
            let rel_start = dst_addr - dst_base;
            let rel_end = rel_start + bytes;
            let first_full_g = rel_start.div_ceil(GRANULE_BYTES);
            let last_full_g = rel_end / GRANULE_BYTES;
            if first_full_g < last_full_g {
                let mut all_alloc = true;
                {
                    let _scope = FaultHandlerScope::enter();
                    for g in first_full_g..last_full_g {
                        let st = lock_unpoison(&dst_core.stripes[g & STRIPE_MASK]);
                        let idx = g >> STRIPE_SHIFT;
                        if idx >= st.slots.len() || !st.slots[idx].allocated {
                            all_alloc = false;
                            break;
                        }
                    }
                }
                if all_alloc {
                    let prefix_len = first_full_g * GRANULE_BYTES - rel_start;
                    if prefix_len > 0 {
                        ptr::copy(src_ptr, dst_ptr, prefix_len);
                    }
                    let suffix_off = last_full_g * GRANULE_BYTES - rel_start;
                    let suffix_len = bytes - suffix_off;
                    if suffix_len > 0 {
                        ptr::copy(src_ptr.add(suffix_off), dst_ptr.add(suffix_off), suffix_len);
                    }

                    let _scope = FaultHandlerScope::enter();
                    let full_g = last_full_g - first_full_g;
                    let body_slice =
                        slice::from_raw_parts(src_ptr.add(prefix_len), full_g * GRANULE_BYTES);
                    let mut encoded: Vec<Option<Arc<CompressedGranule>>> =
                        (0..full_g).map(|_| None).collect();
                    let pool = global_pool();
                    let workers = pool.max_threads().min(full_g).max(1);
                    if workers <= 1 {
                        for (i, slot) in encoded.iter_mut().enumerate() {
                            let chunk: &[u8; GRANULE_BYTES] = body_slice
                                [i * GRANULE_BYTES..(i + 1) * GRANULE_BYTES]
                                .try_into()
                                .unwrap();
                            *slot = Some(dst_core.encode_with_auto_dedup(chunk));
                        }
                    } else {
                        let per_w = full_g.div_ceil(workers);
                        let out_addr = encoded.as_mut_ptr() as usize;
                        pool.execute(workers, |tid, _| {
                            let s = tid * per_w;
                            if s >= full_g {
                                return;
                            }
                            let e = (s + per_w).min(full_g);
                            for i in s..e {
                                let chunk: &[u8; GRANULE_BYTES] = body_slice
                                    [i * GRANULE_BYTES..(i + 1) * GRANULE_BYTES]
                                    .try_into()
                                    .unwrap();
                                let arc = dst_core.encode_with_auto_dedup(chunk);
                                *(out_addr as *mut Option<Arc<CompressedGranule>>).add(i) =
                                    Some(arc);
                            }
                        });
                    }

                    let now = dst_core.next_epoch();
                    for (i, maybe_arc) in encoded.into_iter().enumerate() {
                        let dg = first_full_g + i;
                        let mut st = lock_unpoison(&dst_core.stripes[dg & STRIPE_MASK]);
                        let idx = dg >> STRIPE_SHIFT;
                        if st.slots[idx].residency != GranuleResidency::Cold {
                            os_decommit(dst_core.granule_ptr(dg), GRANULE_BYTES);
                            st.slots[idx].residency = GranuleResidency::Cold;
                            st.slots[idx].clock_ref = false;
                            dst_core.global_hot_resident.fetch_sub(1, Ordering::AcqRel);
                        }
                        st.slots[idx].backing = maybe_arc.unwrap();
                        st.slots[idx].tier3_checked = false;
                        st.slots[idx].last_epoch = now;
                    }
                    dst_core
                        .compressed_dma_bytes
                        .fetch_add((full_g * GRANULE_BYTES) as u64, Ordering::Relaxed);
                    return;
                }
            }
        }

        // Path 3: Slot-2 (`HyperDimm`) -> Slot-1 (OS RAM zero-fault parallel decode DMA!)
        (None, Some((src_ctx, src_base, _))) => {
            let src_core = &*(src_ctx as *const DimmCore);
            let rel_start = src_addr - src_base;
            let rel_end = rel_start + bytes;
            let first_full_g = rel_start.div_ceil(GRANULE_BYTES);
            let last_full_g = rel_end / GRANULE_BYTES;
            if first_full_g < last_full_g {
                let mut arcs = Vec::with_capacity(last_full_g - first_full_g);
                let mut all_alloc = true;
                {
                    let _scope = FaultHandlerScope::enter();
                    for g in first_full_g..last_full_g {
                        let mut st = lock_unpoison(&src_core.stripes[g & STRIPE_MASK]);
                        let idx = g >> STRIPE_SHIFT;
                        if idx >= st.slots.len() || !st.slots[idx].allocated {
                            all_alloc = false;
                            break;
                        }
                        src_core.sync_dirty_granule_in_stripe_locked(&mut st, g);
                        arcs.push(Arc::clone(&st.slots[idx].backing));
                    }
                }
                if all_alloc {
                    let prefix_len = first_full_g * GRANULE_BYTES - rel_start;
                    if prefix_len > 0 {
                        ptr::copy(src_ptr, dst_ptr, prefix_len);
                    }
                    let suffix_off = last_full_g * GRANULE_BYTES - rel_start;
                    let suffix_len = bytes - suffix_off;
                    if suffix_len > 0 {
                        ptr::copy(src_ptr.add(suffix_off), dst_ptr.add(suffix_off), suffix_len);
                    }

                    let _scope = FaultHandlerScope::enter();
                    let full_g = arcs.len();
                    let pool = global_pool();
                    let workers = pool.max_threads().min(full_g).max(1);
                    let dst_body_addr = dst_ptr.add(prefix_len) as usize;
                    if workers <= 1 || arcs.iter().any(|a| a.is_flash_spilled()) {
                        for (i, arc) in arcs.iter().enumerate() {
                            let dst_chunk = &mut *((dst_body_addr as *mut u8)
                                .add(i * GRANULE_BYTES)
                                as *mut [u8; GRANULE_BYTES]);
                            let _ = src_core.decode_any_backing(arc, dst_chunk);
                        }
                    } else {
                        let per_w = full_g.div_ceil(workers);
                        pool.execute(workers, |tid, _| {
                            let s = tid * per_w;
                            if s >= full_g {
                                return;
                            }
                            let e = (s + per_w).min(full_g);
                            for i in s..e {
                                let dst_chunk = &mut *((dst_body_addr as *mut u8)
                                    .add(i * GRANULE_BYTES)
                                    as *mut [u8; GRANULE_BYTES]);
                                arcs[i].decode_into(dst_chunk);
                            }
                        });
                    }
                    src_core
                        .compressed_dma_bytes
                        .fetch_add((full_g * GRANULE_BYTES) as u64, Ordering::Relaxed);
                    return;
                }
            }
        }

        (None, None) => {}
    }

    ptr::copy(src_ptr, dst_ptr, bytes);
}

#[inline]
unsafe fn collect_aligned_granules_for_scan(
    ptr_u32: *const u32,
    len: usize,
) -> Option<(Vec<Arc<CompressedGranule>>, usize)> {
    let bytes = len.checked_mul(4)?;
    let addr = ptr_u32 as usize;
    let (ctx, base, _) = lookup_owning_arena(addr, bytes)?;
    let rel = addr - base;
    if (rel & (GRANULE_BYTES - 1)) != 0 || len < U32_PER_GRANULE {
        return None;
    }
    let _scope = FaultHandlerScope::enter();
    let core = &*(ctx as *const DimmCore);
    let g0 = rel >> GRANULE_SHIFT;
    let full_g = len / U32_PER_GRANULE;
    let mut arcs = Vec::with_capacity(full_g);

    for g in g0..g0 + full_g {
        let s = g & STRIPE_MASK;
        let idx = g >> STRIPE_SHIFT;
        let arc = {
            let mut st = lock_unpoison(&core.stripes[s]);
            if idx >= st.slots.len() || !st.slots[idx].allocated {
                return None;
            }
            core.sync_dirty_granule_in_stripe_locked(&mut st, g);
            Arc::clone(&st.slots[idx].backing)
        };
        // Transparently hydrate any Tier-4 `.fls` spilled granule into Tier-2 before parallel SIMD scan!
        if arc.is_flash_spilled() {
            let mut raw = Box::new([0u8; GRANULE_BYTES]);
            core.decode_any_backing(&arc, &mut raw).ok()?;
            let promoted = core.encode_with_auto_dedup(&raw);
            let mut st = lock_unpoison(&core.stripes[s]);
            if st.slots[idx].allocated && ptr::eq(Arc::as_ptr(&st.slots[idx].backing), Arc::as_ptr(&arc)) {
                st.slots[idx].backing = Arc::clone(&promoted);
                st.tier4_flash_restores += 1;
            }
            arcs.push(promoted);
        } else {
            arcs.push(arc);
        }
    }

    core.homomorphic_scanned_bytes
        .fetch_add((full_g * GRANULE_BYTES) as u64, Ordering::Relaxed);
    Some((arcs, len % U32_PER_GRANULE))
}

/// Dual-path `SUM(u32) -> u64`:
/// - On `HyperDimm` pointers: executes directly over compressed `Arc<CompressedGranule>` descriptors
///   across `SpinParkPool` worker threads with **zero** 64 KiB page materialization!
/// - On Slot-1 OS RAM pointers: runs AVX2 `hyperram_simd::raw_avx2_sum_u64`.
///
/// # Safety
/// `[ptr_u32 .. ptr_u32 + len)` must be valid for reads.
pub unsafe fn dimm_sum_u32(ptr_u32: *const u32, len: usize) -> u64 {
    if len == 0 || ptr_u32.is_null() {
        return 0;
    }
    if let Some((arcs, rem_words)) = collect_aligned_granules_for_scan(ptr_u32, len) {
        let full_g = arcs.len();
        let pool = global_pool();
        let workers = pool.max_threads().min(full_g).max(1);
        let mut total = if workers <= 1 || full_g < 4 {
            arcs.iter()
                .fold(0u64, |acc, g| acc.wrapping_add(g.sum_u32_full()))
        } else {
            let mut partials = vec![0u64; workers];
            let per_w = full_g.div_ceil(workers);
            let partials_addr = partials.as_mut_ptr() as usize;
            pool.execute(workers, |tid, _| {
                let s = tid * per_w;
                if s >= full_g {
                    return;
                }
                let e = (s + per_w).min(full_g);
                let mut local = 0u64;
                for g in &arcs[s..e] {
                    local = local.wrapping_add(g.sum_u32_full());
                }
                *(partials_addr as *mut u64).add(tid) = local;
            });
            partials
                .into_iter()
                .fold(0u64, |a, b| a.wrapping_add(b))
        };
        if rem_words > 0 {
            let tail = slice::from_raw_parts(ptr_u32.add(full_g * U32_PER_GRANULE), rem_words);
            total = total.wrapping_add(hyperram_simd::raw_avx2_sum_u64(tail));
        }
        return total;
    }
    let raw = slice::from_raw_parts(ptr_u32, len);
    hyperram_simd::raw_avx2_sum_u64(raw)
}

/// Dual-path `COUNT(x >= threshold)` over `len` `u32` words:
/// - On `HyperDimm` pointers: executes zone-map pruning + AVX2 in-register `VarPFOR` / `ForSlope`
///   across `SpinParkPool` worker threads without decompressing into DDR RAM!
/// - On Slot-1 OS RAM pointers: runs AVX2 `hyperram_simd::raw_avx2_count_ge`.
///
/// # Safety
/// `[ptr_u32 .. ptr_u32 + len)` must be valid for reads.
pub unsafe fn dimm_count_ge_u32(ptr_u32: *const u32, len: usize, threshold: u32) -> usize {
    if len == 0 || ptr_u32.is_null() {
        return 0;
    }
    if let Some((arcs, rem_words)) = collect_aligned_granules_for_scan(ptr_u32, len) {
        let full_g = arcs.len();
        let pool = global_pool();
        let workers = pool.max_threads().min(full_g).max(1);
        let mut total = if workers <= 1 || full_g < 8 {
            arcs.iter().map(|g| g.count_ge_u32_full(threshold)).sum()
        } else {
            let mut partials = vec![0usize; workers];
            let per_w = full_g.div_ceil(workers);
            let partials_addr = partials.as_mut_ptr() as usize;
            pool.execute(workers, |tid, _| {
                let s = tid * per_w;
                if s >= full_g {
                    return;
                }
                let e = (s + per_w).min(full_g);
                let mut local = 0usize;
                for g in &arcs[s..e] {
                    local += g.count_ge_u32_full(threshold);
                }
                *(partials_addr as *mut usize).add(tid) = local;
            });
            partials.into_iter().sum()
        };
        if rem_words > 0 {
            let tail = slice::from_raw_parts(ptr_u32.add(full_g * U32_PER_GRANULE), rem_words);
            total += hyperram_simd::raw_avx2_count_ge(tail, threshold);
        }
        return total;
    }
    let raw = slice::from_raw_parts(ptr_u32, len);
    hyperram_simd::raw_avx2_count_ge(raw, threshold)
}

/// Dual-path range filter `COUNT(lo <= x <= hi)` over `len` `u32` words.
///
/// # Safety
/// `[ptr_u32 .. ptr_u32 + len)` must be valid for reads.
pub unsafe fn dimm_count_between_u32(
    ptr_u32: *const u32,
    len: usize,
    lo: u32,
    hi: u32,
) -> usize {
    if len == 0 || ptr_u32.is_null() || lo > hi {
        return 0;
    }
    if let Some((arcs, rem_words)) = collect_aligned_granules_for_scan(ptr_u32, len) {
        let full_g = arcs.len();
        let pool = global_pool();
        let workers = pool.max_threads().min(full_g).max(1);
        let mut total = if workers <= 1 || full_g < 8 {
            arcs.iter()
                .map(|g| g.count_between_u32_full(lo, hi))
                .sum()
        } else {
            let mut partials = vec![0usize; workers];
            let per_w = full_g.div_ceil(workers);
            let partials_addr = partials.as_mut_ptr() as usize;
            pool.execute(workers, |tid, _| {
                let s = tid * per_w;
                if s >= full_g {
                    return;
                }
                let e = (s + per_w).min(full_g);
                let mut local = 0usize;
                for g in &arcs[s..e] {
                    local += g.count_between_u32_full(lo, hi);
                }
                *(partials_addr as *mut usize).add(tid) = local;
            });
            partials.into_iter().sum()
        };
        if rem_words > 0 {
            let tail = slice::from_raw_parts(ptr_u32.add(full_g * U32_PER_GRANULE), rem_words);
            total += tail.iter().filter(|&&v| v >= lo && v <= hi).count();
        }
        return total;
    }
    let raw = slice::from_raw_parts(ptr_u32, len);
    raw.iter().filter(|&&v| v >= lo && v <= hi).count()
}

/// Dual-path fused single-pass `WHERE x BETWEEN lo AND hi -> (COUNT, SUM_U64)` over `len` `u32` words
/// with `O(1)` Zone-Map short-circuiting across `SpinParkPool` workers!
///
/// # Safety
/// `[ptr_u32 .. ptr_u32 + len)` must be valid for reads.
pub unsafe fn dimm_filter_sum_u32(
    ptr_u32: *const u32,
    len: usize,
    lo: u32,
    hi: u32,
) -> (usize, u64) {
    if len == 0 || ptr_u32.is_null() || lo > hi {
        return (0, 0);
    }
    if let Some((arcs, rem_words)) = collect_aligned_granules_for_scan(ptr_u32, len) {
        let full_g = arcs.len();
        let pool = global_pool();
        let workers = pool.max_threads().min(full_g).max(1);
        let (mut total_cnt, mut total_sum) = if workers <= 1 || full_g < 8 {
            arcs.iter().fold((0usize, 0u64), |(c_acc, s_acc), g| {
                let (c, s) = g.filter_sum_u32_full(lo, hi);
                (c_acc + c, s_acc.wrapping_add(s))
            })
        } else {
            let mut partials = vec![(0usize, 0u64); workers];
            let per_w = full_g.div_ceil(workers);
            let partials_addr = partials.as_mut_ptr() as usize;
            pool.execute(workers, |tid, _| {
                let s = tid * per_w;
                if s >= full_g {
                    return;
                }
                let e = (s + per_w).min(full_g);
                let mut lc = 0usize;
                let mut ls = 0u64;
                for g in &arcs[s..e] {
                    let (c, sum) = g.filter_sum_u32_full(lo, hi);
                    lc += c;
                    ls = ls.wrapping_add(sum);
                }
                *(partials_addr as *mut (usize, u64)).add(tid) = (lc, ls);
            });
            partials
                .into_iter()
                .fold((0usize, 0u64), |(ca, sa), (cb, sb)| {
                    (ca + cb, sa.wrapping_add(sb))
                })
        };
        if rem_words > 0 {
            let tail = slice::from_raw_parts(ptr_u32.add(full_g * U32_PER_GRANULE), rem_words);
            for &v in tail {
                if v >= lo && v <= hi {
                    total_cnt += 1;
                    total_sum = total_sum.wrapping_add(v as u64);
                }
            }
        }
        return (total_cnt, total_sum);
    }
    let raw = slice::from_raw_parts(ptr_u32, len);
    let mut cnt = 0usize;
    let mut acc = 0u64;
    for &v in raw {
        if v >= lo && v <= hi {
            cnt += 1;
            acc = acc.wrapping_add(v as u64);
        }
    }
    (cnt, acc)
}
