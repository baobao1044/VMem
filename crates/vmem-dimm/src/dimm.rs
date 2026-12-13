// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! `HyperDimm`: Software-Defined Slot-2 Dynamic RAM Engine.
//!
//! Unifies:
//! 1. **Transparent Hardware Demand-Paging (`*mut u8`)**: Raw pointer reads/writes fault `64 KiB`
//!    granules into an L2/L3-bounded Elastic Hot Window with hardware PTE clean/dirty tracking.
//! 2. **Compressed-Domain DMA & Homomorphic SIMD**: `dimm_memcpy`, `dimm_memset`, `dimm_fill_u64`,
//!    `fork_region`, `dimm_sum_u32`, `dimm_count_ge_u32`, and `dimm_count_between_u32` recognize
//!    `HyperDimm` virtual addresses and execute directly on compressed `Arc<CompressedGranule>`
//!    descriptors without materializing raw pages across the DDR bus.
//! 3. **Dynamic Elasticity (`elastic_tick`)**: Continuously adapts Hot Window & Tier-2/Tier-3
//!    footprint to real-time OS physical RAM pressure (`GlobalMemoryStatusEx` / `/proc/meminfo`).

use core::ffi::c_void;
use core::ptr;
use core::slice;
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use hyperram_varpfor::global_pool;
use hyperram_win11::query_system_ram;

use crate::codec::{CompressedGranule, U32_PER_GRANULE};
use crate::os_pager::{
    lookup_owning_arena, os_commit_rw, os_decommit, os_protect_ro, os_protect_rw,
    os_release_region, os_reserve_region, register_arena, unregister_arena, FaultHandlerScope,
    GRANULE_BYTES, GRANULE_SHIFT,
};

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
    /// Minimum safety Hot Window under high OS RAM pressure (`>= 82%` used; at least `512 KiB`).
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
    pub total_physical_bytes: usize,
    pub effective_compression_ratio: f64,
    pub saved_physical_bytes: usize,
    pub active_allocations: usize,
    pub zero_granules: usize,
    pub repeat_granules: usize,
    pub varpfor_granules: usize,
    pub bdi_granules: usize,
    pub spilled_granules: usize,
    pub cow_shared_granules: usize,
    pub hot_read_faults: u64,
    pub hot_write_faults: u64,
    pub write_upgrade_faults: u64,
    pub clean_evictions: u64,
    pub dirty_recompressions: u64,
    pub tier3_spills: u64,
    pub tier3_restores: u64,
    pub cow_cloned_bytes: u64,
    pub compressed_dma_bytes: u64,
    pub homomorphic_scanned_bytes: u64,
    pub elastic_mode: ElasticMode,
    pub last_os_ram_load_pct: f64,
}

struct GranuleSlot {
    allocated: bool,
    residency: GranuleResidency,
    pin_count: u32,
    tier3_checked: bool,
    last_epoch: u64,
    backing: Arc<CompressedGranule>,
}

struct DimmState {
    granules: Vec<GranuleSlot>,
    free_runs: Vec<(usize, usize)>,
    allocations: HashMap<usize, usize>, // start_granule -> byte_len
    hot_ring: VecDeque<usize>,
    hot_resident_granules: usize,
    hot_limit_granules: usize,
    max_hot_granules: usize,
    balanced_hot_granules: usize,
    min_hot_granules: usize,
    allocated_granules: usize,
    zero_arc: Arc<CompressedGranule>,
    epoch: u64,
    elastic_mode: ElasticMode,
    last_os_ram_load_pct: f64,

    // Cumulative telemetry counters
    hot_read_faults: u64,
    hot_write_faults: u64,
    write_upgrade_faults: u64,
    clean_evictions: u64,
    dirty_recompressions: u64,
    tier3_spills: u64,
    tier3_restores: u64,
    cow_cloned_bytes: u64,
    compressed_dma_bytes: u64,
    homomorphic_scanned_bytes: u64,
}

struct DimmCore {
    base_ptr: *mut u8,
    total_bytes: usize,
    total_granules: usize,
    state: Mutex<DimmState>,
}

// SAFETY: `base_ptr` points to process-wide OS virtual memory synchronized by `DimmCore::state`
// and OS page table protections.
unsafe impl Send for DimmCore {}
unsafe impl Sync for DimmCore {}

/// Software-Defined Slot-2 Dynamic RAM (`HyperDIMM`) instance.
pub struct HyperDimm {
    core: Box<DimmCore>,
    registry_slot: usize,
}

// SAFETY: Synchronized via `DimmCore::state` mutex and atomic registry table.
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

impl DimmCore {
    #[inline]
    fn granule_ptr(&self, g: usize) -> *mut u8 {
        debug_assert!(g < self.total_granules);
        // SAFETY: `g < total_granules` lies strictly within `[base_ptr, base_ptr + total_bytes)`.
        unsafe { self.base_ptr.add(g * GRANULE_BYTES) }
    }

    /// Evicts a single resident hot granule `ev_g` back to Tier-2 compressed RAM and decommits
    /// its physical pages back to the OS. Caller must hold `self.state` lock and `ev_g` must have `pin_count == 0`.
    fn evict_one_hot_locked(&self, st: &mut DimmState, ev_g: usize) {
        let res = st.granules[ev_g].residency;
        if res == GranuleResidency::Cold || st.granules[ev_g].pin_count > 0 {
            return;
        }
        let ev_ptr = self.granule_ptr(ev_g);
        if res == GranuleResidency::HotDirty {
            // SAFETY: `ev_g` is committed `READWRITE` (`HotDirty`) and we hold `self.state`.
            let raw_ref: &[u8; GRANULE_BYTES] =
                unsafe { &*(ev_ptr as *const [u8; GRANULE_BYTES]) };
            let encoded = Arc::new(CompressedGranule::encode_auto(raw_ref));
            st.granules[ev_g].backing = encoded;
            st.granules[ev_g].tier3_checked = false;
            st.dirty_recompressions += 1;
        } else {
            st.clean_evictions += 1;
        }
        // SAFETY: Decommits physical RAM frames immediately back to Windows/Linux.
        unsafe {
            os_decommit(ev_ptr, GRANULE_BYTES);
        }
        st.granules[ev_g].residency = GranuleResidency::Cold;
        st.hot_resident_granules = st.hot_resident_granules.saturating_sub(1);
    }

    /// Trims `hot_ring` until `hot_resident_granules <= target_max`.
    fn trim_hot_window_to_locked(&self, st: &mut DimmState, target_max: usize) {
        let mut scanned = 0usize;
        let ring_len = st.hot_ring.len();
        while st.hot_resident_granules > target_max && scanned <= ring_len {
            let Some(ev_g) = st.hot_ring.pop_front() else {
                break;
            };
            scanned += 1;
            if st.granules[ev_g].residency == GranuleResidency::Cold {
                continue;
            }
            if st.granules[ev_g].pin_count > 0 {
                st.hot_ring.push_back(ev_g);
                continue;
            }
            self.evict_one_hot_locked(st, ev_g);
        }
    }

    /// Flushes `HotDirty` state of `g` into `st.granules[g].backing` and downgrades PTE to `HotClean`
    /// (`PAGE_READONLY` / `PROT_READ`) so `backing` is 100% up-to-date and CoW-shareable!
    fn sync_dirty_granule_locked(&self, st: &mut DimmState, g: usize) {
        if st.granules[g].residency != GranuleResidency::HotDirty {
            return;
        }
        let g_ptr = self.granule_ptr(g);
        // SAFETY: `g` is `HotDirty` (`READWRITE`).
        let raw_ref: &[u8; GRANULE_BYTES] = unsafe { &*(g_ptr as *const [u8; GRANULE_BYTES]) };
        st.granules[g].backing = Arc::new(CompressedGranule::encode_auto(raw_ref));
        st.granules[g].tier3_checked = false;
        st.dirty_recompressions += 1;
        if st.granules[g].pin_count == 0 {
            // Downgrade PTE to Read-Only so any future raw pointer mutation traps and breaks CoW!
            unsafe {
                if os_protect_ro(g_ptr, GRANULE_BYTES).is_ok() {
                    st.granules[g].residency = GranuleResidency::HotClean;
                }
            }
        }
    }

    fn handle_fault(&self, fault_addr: usize, is_write_hint: Option<bool>) -> bool {
        let base = self.base_ptr as usize;
        if fault_addr < base || fault_addr >= base + self.total_bytes {
            return false;
        }
        let g = (fault_addr - base) >> GRANULE_SHIFT;
        let mut st = match self.state.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };

        if g >= st.granules.len() || !st.granules[g].allocated {
            // Unallocated or freed address: decline fault so OS catches Use-After-Free / Out-Of-Bounds!
            return false;
        }

        st.epoch = st.epoch.wrapping_add(1);
        let now = st.epoch;
        st.granules[g].last_epoch = now;
        let g_ptr = self.granule_ptr(g);

        match st.granules[g].residency {
            GranuleResidency::HotDirty => {
                // Concurrent thread already faulted and upgraded `g` to RW while we waited on `state`.
                true
            }
            GranuleResidency::HotClean => {
                if is_write_hint == Some(false) {
                    // Concurrent thread already faulted `g` in as RO for a read.
                    return true;
                }
                // Write fault on clean RO granule: upgrade PTE to RW in-place (zero decompression!).
                let res = unsafe { os_protect_rw(g_ptr, GRANULE_BYTES) };
                if res.is_err() {
                    return false;
                }
                st.granules[g].residency = GranuleResidency::HotDirty;
                st.write_upgrade_faults += 1;
                true
            }
            GranuleResidency::Cold => {
                let limit = st.hot_limit_granules.max(1);
                if st.hot_resident_granules >= limit {
                    self.trim_hot_window_to_locked(&mut st, limit - 1);
                }

                if unsafe { os_commit_rw(g_ptr, GRANULE_BYTES) }.is_err() {
                    return false;
                }

                let was_spilled = st.granules[g].backing.is_spilled();
                {
                    // SAFETY: `g_ptr` was just committed `READWRITE` exclusively under `self.state`.
                    let dst: &mut [u8; GRANULE_BYTES] =
                        unsafe { &mut *(g_ptr as *mut [u8; GRANULE_BYTES]) };
                    st.granules[g].backing.decode_into(dst);
                    if was_spilled {
                        // Promote restored Tier-3 page back to fast Tier-2 representation.
                        st.granules[g].backing = Arc::new(CompressedGranule::encode_auto(dst));
                    }
                }
                if was_spilled {
                    st.tier3_restores += 1;
                }

                if is_write_hint == Some(true) {
                    st.granules[g].residency = GranuleResidency::HotDirty;
                    st.hot_write_faults += 1;
                } else {
                    if unsafe { os_protect_ro(g_ptr, GRANULE_BYTES) }.is_err() {
                        unsafe { os_decommit(g_ptr, GRANULE_BYTES) };
                        return false;
                    }
                    st.granules[g].residency = GranuleResidency::HotClean;
                    st.hot_read_faults += 1;
                }
                st.hot_ring.push_back(g);
                st.hot_resident_granules += 1;
                true
            }
        }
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
    // Merge with previous if contiguous
    let mut cur = idx;
    if cur > 0 && runs[cur - 1].0 + runs[cur - 1].1 == runs[cur].0 {
        runs[cur - 1].1 += runs[cur].1;
        runs.remove(cur);
        cur -= 1;
    }
    // Merge with next if contiguous
    if cur + 1 < runs.len() && runs[cur].0 + runs[cur].1 == runs[cur + 1].0 {
        runs[cur].1 += runs[cur + 1].1;
        runs.remove(cur + 1);
    }
}

impl HyperDimm {
    /// Creates and registers a new Software-Defined Slot-2 Dynamic RAM (`HyperDIMM`) module.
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
        let mut granules = Vec::with_capacity(total_granules);
        for _ in 0..total_granules {
            granules.push(GranuleSlot {
                allocated: false,
                residency: GranuleResidency::Cold,
                pin_count: 0,
                tier3_checked: false,
                last_epoch: 0,
                backing: Arc::clone(&zero_arc),
            });
        }

        let core = Box::new(DimmCore {
            base_ptr,
            total_bytes,
            total_granules,
            state: Mutex::new(DimmState {
                granules,
                free_runs: vec![(0, total_granules)],
                allocations: HashMap::new(),
                hot_ring: VecDeque::with_capacity(max_hot * 2),
                hot_resident_granules: 0,
                hot_limit_granules: max_hot,
                max_hot_granules: max_hot,
                balanced_hot_granules: balanced_hot,
                min_hot_granules: min_hot,
                allocated_granules: 0,
                zero_arc,
                epoch: 0,
                elastic_mode: ElasticMode::Relaxed,
                last_os_ram_load_pct: 0.0,
                hot_read_faults: 0,
                hot_write_faults: 0,
                write_upgrade_faults: 0,
                clean_evictions: 0,
                dirty_recompressions: 0,
                tier3_spills: 0,
                tier3_restores: 0,
                cow_cloned_bytes: 0,
                compressed_dma_bytes: 0,
                homomorphic_scanned_bytes: 0,
            }),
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
        let mut st = self.core.state.lock().unwrap_or_else(|p| p.into_inner());

        let run_idx = st.free_runs.iter().position(|&(_, cnt)| cnt >= need)?;
        let (start_g, run_cnt) = st.free_runs[run_idx];
        if run_cnt == need {
            st.free_runs.remove(run_idx);
        } else {
            st.free_runs[run_idx] = (start_g + need, run_cnt - need);
        }

        st.epoch = st.epoch.wrapping_add(1);
        let now = st.epoch;
        let zero = Arc::clone(&st.zero_arc);
        for g in start_g..start_g + need {
            debug_assert_eq!(st.granules[g].residency, GranuleResidency::Cold);
            st.granules[g] = GranuleSlot {
                allocated: true,
                residency: GranuleResidency::Cold,
                pin_count: 0,
                tier3_checked: false,
                last_epoch: now,
                backing: Arc::clone(&zero),
            };
        }
        st.allocations.insert(start_g, bytes);
        st.allocated_granules += need;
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
        let st = self.core.state.lock().unwrap_or_else(|p| p.into_inner());
        st.allocations.get(&start_g).copied()
    }

    /// Frees a region previously returned by [`HyperDimm::alloc`] or [`HyperDimm::fork_region`],
    /// immediately decommitting any resident hot pages and releasing compressed Tier-2/3 frames.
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
        let mut st = self.core.state.lock().unwrap_or_else(|p| p.into_inner());
        let Some(byte_len) = st.allocations.remove(&start_g) else {
            return false;
        };
        let count = round_up_granules(byte_len);
        let zero = Arc::clone(&st.zero_arc);
        for g in start_g..start_g + count {
            if st.granules[g].residency != GranuleResidency::Cold {
                unsafe {
                    os_decommit(self.core.granule_ptr(g), GRANULE_BYTES);
                }
                st.granules[g].residency = GranuleResidency::Cold;
                st.hot_resident_granules = st.hot_resident_granules.saturating_sub(1);
            }
            st.granules[g].allocated = false;
            st.granules[g].pin_count = 0;
            st.granules[g].backing = Arc::clone(&zero);
        }
        st.allocated_granules = st.allocated_granules.saturating_sub(count);
        insert_and_coalesce_free_run(&mut st.free_runs, start_g, count);
        true
    }

    /// Creates an instant `O(1)` writable Copy-on-Write (`CoW`) clone of `[src_ptr .. src_ptr + bytes)`
    /// at a new virtual address `*mut u8`, transferring **zero** payload bytes across the DDR bus!
    /// Subsequent writes to either region isolate ONLY the touched `64 KiB` granule.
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

        let mut st = self.core.state.lock().unwrap_or_else(|p| p.into_inner());
        for g in src_start_g..src_start_g + need {
            if !st.granules[g].allocated {
                return None;
            }
        }
        let run_idx = st.free_runs.iter().position(|&(_, cnt)| cnt >= need)?;
        let (dst_start_g, run_cnt) = st.free_runs[run_idx];
        if run_cnt == need {
            st.free_runs.remove(run_idx);
        } else {
            st.free_runs[run_idx] = (dst_start_g + need, run_cnt - need);
        }

        st.epoch = st.epoch.wrapping_add(1);
        let now = st.epoch;
        for i in 0..need {
            let sg = src_start_g + i;
            let dg = dst_start_g + i;
            self.core.sync_dirty_granule_locked(&mut st, sg);
            let shared_arc = Arc::clone(&st.granules[sg].backing);
            st.granules[dg] = GranuleSlot {
                allocated: true,
                residency: GranuleResidency::Cold,
                pin_count: 0,
                tier3_checked: false,
                last_epoch: now,
                backing: shared_arc,
            };
        }
        st.allocations.insert(dst_start_g, bytes);
        st.allocated_granules += need;
        st.cow_cloned_bytes = st.cow_cloned_bytes.wrapping_add(bytes as u64);
        Some(self.core.granule_ptr(dst_start_g))
    }

    /// Bulk parallel compressed ingestion of `&[u32]` into a `HyperDimm` pointer `dst_ptr`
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
        let total_g = full_granules + usize::from(rem_words > 0);

        // Parallel encode full 64 KiB granules outside the arena lock!
        let mut encoded_arcs: Vec<Option<Arc<CompressedGranule>>> =
            (0..full_granules).map(|_| None).collect();
        if full_granules > 0 {
            let full_slice = &data[..full_granules * U32_PER_GRANULE];
            let pool = global_pool();
            let workers = pool.max_threads().min(full_granules).max(1);
            if workers <= 1 {
                for (g_idx, slot) in encoded_arcs.iter_mut().enumerate() {
                    let chunk: &[u32; U32_PER_GRANULE] = full_slice
                        [g_idx * U32_PER_GRANULE..(g_idx + 1) * U32_PER_GRANULE]
                        .try_into()
                        .unwrap();
                    *slot = Some(Arc::new(CompressedGranule::encode_from_u32_chunk(chunk)));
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
                        let arc = Arc::new(CompressedGranule::encode_from_u32_chunk(chunk));
                        // SAFETY: Disjoint index `g_idx` per worker thread.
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
            // Preserve any existing trailing bytes beyond `rem_words * 4` in the last granule.
            {
                let mut st = self.core.state.lock().unwrap_or_else(|p| p.into_inner());
                let last_g = start_g + full_granules;
                if last_g >= st.granules.len() || !st.granules[last_g].allocated {
                    return Err("destination range exceeds allocated HyperDimm region".to_string());
                }
                self.core.sync_dirty_granule_locked(&mut st, last_g);
                let mut prev_raw = Box::new([0u8; GRANULE_BYTES]);
                st.granules[last_g].backing.decode_into(&mut prev_raw);
                for w in rem_words..U32_PER_GRANULE {
                    let o = w * 4;
                    padded[w] = u32::from_le_bytes([
                        prev_raw[o],
                        prev_raw[o + 1],
                        prev_raw[o + 2],
                        prev_raw[o + 3],
                    ]);
                }
            }
            Some(Arc::new(CompressedGranule::encode_from_u32_chunk(&padded)))
        } else {
            None
        };

        let mut st = self.core.state.lock().unwrap_or_else(|p| p.into_inner());
        for g in start_g..start_g + total_g {
            if g >= st.granules.len() || !st.granules[g].allocated {
                return Err("destination range exceeds allocated HyperDimm region".to_string());
            }
        }
        st.epoch = st.epoch.wrapping_add(1);
        let now = st.epoch;
        for (i, maybe_arc) in encoded_arcs.into_iter().enumerate() {
            let g = start_g + i;
            if st.granules[g].residency != GranuleResidency::Cold {
                unsafe {
                    os_decommit(self.core.granule_ptr(g), GRANULE_BYTES);
                }
                st.granules[g].residency = GranuleResidency::Cold;
                st.hot_resident_granules = st.hot_resident_granules.saturating_sub(1);
            }
            st.granules[g].backing = maybe_arc.unwrap();
            st.granules[g].tier3_checked = false;
            st.granules[g].last_epoch = now;
        }
        if let Some(t_arc) = tail_arc {
            let g = start_g + full_granules;
            if st.granules[g].residency != GranuleResidency::Cold {
                unsafe {
                    os_decommit(self.core.granule_ptr(g), GRANULE_BYTES);
                }
                st.granules[g].residency = GranuleResidency::Cold;
                st.hot_resident_granules = st.hot_resident_granules.saturating_sub(1);
            }
            st.granules[g].backing = t_arc;
            st.granules[g].tier3_checked = false;
            st.granules[g].last_epoch = now;
        }
        st.compressed_dma_bytes = st.compressed_dma_bytes.wrapping_add(byte_len as u64);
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
        let mut st = self.core.state.lock().unwrap_or_else(|p| p.into_inner());
        for g in g_start..=g_end {
            if !st.granules[g].allocated {
                return Err("pin_range_rw touches unallocated granule".to_string());
            }
        }
        for g in g_start..=g_end {
            let g_ptr = self.core.granule_ptr(g);
            match st.granules[g].residency {
                GranuleResidency::Cold => {
                    unsafe { os_commit_rw(g_ptr, GRANULE_BYTES)? };
                    let dst: &mut [u8; GRANULE_BYTES] =
                        unsafe { &mut *(g_ptr as *mut [u8; GRANULE_BYTES]) };
                    st.granules[g].backing.decode_into(dst);
                    st.granules[g].residency = GranuleResidency::HotDirty;
                    st.hot_ring.push_back(g);
                    st.hot_resident_granules += 1;
                }
                GranuleResidency::HotClean => {
                    unsafe { os_protect_rw(g_ptr, GRANULE_BYTES)? };
                    st.granules[g].residency = GranuleResidency::HotDirty;
                }
                GranuleResidency::HotDirty => {}
            }
            st.granules[g].pin_count += 1;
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
        let mut st = self.core.state.lock().unwrap_or_else(|p| p.into_inner());
        for g in g_start..=g_end {
            st.granules[g].pin_count = st.granules[g].pin_count.saturating_sub(1);
        }
        let limit = st.hot_limit_granules;
        self.core.trim_hot_window_to_locked(&mut st, limit);
    }

    /// Flushes all dirty hot granules into Tier-2 compressed storage and optionally evicts
    /// all unpinned hot pages (`decommit_all = true`), dropping physical Hot Window RSS to `0 B`.
    pub fn flush_and_squeeze(&self, decommit_all: bool) {
        let _scope = FaultHandlerScope::enter();
        let mut st = self.core.state.lock().unwrap_or_else(|p| p.into_inner());
        if decommit_all {
            self.core.trim_hot_window_to_locked(&mut st, 0);
        } else {
            let hot_indices: Vec<usize> = st.hot_ring.iter().copied().collect();
            for g in hot_indices {
                self.core.sync_dirty_granule_locked(&mut st, g);
            }
        }
    }

    /// Spills up to `max_granules` coldest Tier-2 granules into Tier-3 `Delta-LZ` high-density storage.
    pub fn spill_coldest_to_tier3(&self, max_granules: usize) -> usize {
        if max_granules == 0 {
            return 0;
        }
        let _scope = FaultHandlerScope::enter();
        let mut st = self.core.state.lock().unwrap_or_else(|p| p.into_inner());
        let mut candidates: Vec<(u64, usize)> = Vec::new();
        for (g, slot) in st.granules.iter().enumerate() {
            if !slot.allocated
                || slot.residency != GranuleResidency::Cold
                || slot.tier3_checked
            {
                continue;
            }
            if slot.backing.physical_bytes() > 64 && !slot.backing.is_spilled() {
                candidates.push((slot.last_epoch, g));
            }
        }
        candidates.sort_unstable();
        let take_n = max_granules.min(candidates.len());
        let mut spilled_now = 0usize;
        for &(_, g) in &candidates[..take_n] {
            st.granules[g].tier3_checked = true;
            if let Some(tier3) = st.granules[g].backing.try_spill_to_tier3() {
                st.granules[g].backing = Arc::new(tier3);
                spilled_now += 1;
            }
        }
        st.tier3_spills += spilled_now as u64;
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

    /// Applies an explicit OS RAM load percentage (`0.0..=100.0`) to drive dynamic elasticity
    /// (used both by [`HyperDimm::elastic_tick`] and deterministic elasticity unit tests).
    pub fn apply_pressure_pct(&self, os_ram_load_pct: f64) -> HyperDimmStats {
        let _scope = FaultHandlerScope::enter();
        let mut need_spill = false;
        {
            let mut st = self.core.state.lock().unwrap_or_else(|p| p.into_inner());
            st.last_os_ram_load_pct = os_ram_load_pct;
            let (mode, new_limit) = if os_ram_load_pct >= 82.0 {
                need_spill = true;
                (ElasticMode::HighPressure, st.min_hot_granules)
            } else if os_ram_load_pct >= 65.0 {
                (ElasticMode::Balanced, st.balanced_hot_granules)
            } else {
                (ElasticMode::Relaxed, st.max_hot_granules)
            };
            st.elastic_mode = mode;
            st.hot_limit_granules = new_limit;
            if st.hot_resident_granules > new_limit {
                self.core.trim_hot_window_to_locked(&mut st, new_limit);
            }
        }
        if need_spill {
            let _ = self.spill_coldest_to_tier3(64);
        }
        self.stats()
    }

    /// Computes a complete live telemetry snapshot (deduplicating shared `Arc<CompressedGranule>` frames
    /// so CoW-cloned gigabytes report exact physical RAM consumed!).
    pub fn stats(&self) -> HyperDimmStats {
        let _scope = FaultHandlerScope::enter();
        let st = self.core.state.lock().unwrap_or_else(|p| p.into_inner());
        let mut seen_ptrs = std::collections::HashSet::new();
        let mut tier2_compressed_bytes = 0usize;
        let mut tier3_spilled_bytes = 0usize;
        let mut zero_granules = 0usize;
        let mut repeat_granules = 0usize;
        let mut varpfor_granules = 0usize;
        let mut bdi_granules = 0usize;
        let mut spilled_granules = 0usize;
        let mut cow_shared_granules = 0usize;

        for slot in &st.granules {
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
                CompressedGranule::VarPforU32 { .. } => {
                    varpfor_granules += 1;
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
            }
        }

        let allocated_logical_bytes = st.allocated_granules * GRANULE_BYTES;
        let hot_window_resident_bytes = st.hot_resident_granules * GRANULE_BYTES;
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
            hot_window_limit_bytes: st.hot_limit_granules * GRANULE_BYTES,
            hot_window_resident_bytes,
            tier2_compressed_bytes,
            tier3_spilled_bytes,
            total_physical_bytes,
            effective_compression_ratio,
            saved_physical_bytes: allocated_logical_bytes.saturating_sub(total_physical_bytes),
            active_allocations: st.allocations.len(),
            zero_granules,
            repeat_granules,
            varpfor_granules,
            bdi_granules,
            spilled_granules,
            cow_shared_granules,
            hot_read_faults: st.hot_read_faults,
            hot_write_faults: st.hot_write_faults,
            write_upgrade_faults: st.write_upgrade_faults,
            clean_evictions: st.clean_evictions,
            dirty_recompressions: st.dirty_recompressions,
            tier3_spills: st.tier3_spills,
            tier3_restores: st.tier3_restores,
            cow_cloned_bytes: st.cow_cloned_bytes,
            compressed_dma_bytes: st.compressed_dma_bytes,
            homomorphic_scanned_bytes: st.homomorphic_scanned_bytes,
            elastic_mode: st.elastic_mode,
            last_os_ram_load_pct: st.last_os_ram_load_pct,
        }
    }
}

impl Drop for HyperDimm {
    fn drop(&mut self) {
        let _scope = FaultHandlerScope::enter();
        unregister_arena(self.registry_slot, self.core.base_ptr as usize);
        let _guard = self.core.state.lock().unwrap_or_else(|p| p.into_inner());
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
            // Handle unaligned prefix via normal demand-paged write
            let prefix_len = first_full_g * GRANULE_BYTES - rel_start;
            if prefix_len > 0 {
                ptr::write_bytes(dst_ptr, val, prefix_len);
            }
            // Handle unaligned suffix via normal demand-paged write
            let suffix_off = last_full_g * GRANULE_BYTES - rel_start;
            let suffix_len = bytes - suffix_off;
            if suffix_len > 0 {
                ptr::write_bytes(dst_ptr.add(suffix_off), val, suffix_len);
            }

            let _scope = FaultHandlerScope::enter();
            let pat_u64 = u64::from_le_bytes([val; 8]);
            let mut st = core.state.lock().unwrap_or_else(|p| p.into_inner());
            let fill_arc = if val == 0 {
                Arc::clone(&st.zero_arc)
            } else {
                Arc::new(CompressedGranule::RepeatU64(pat_u64))
            };
            st.epoch = st.epoch.wrapping_add(1);
            let now = st.epoch;
            for g in first_full_g..last_full_g {
                if st.granules[g].residency != GranuleResidency::Cold {
                    os_decommit(core.granule_ptr(g), GRANULE_BYTES);
                    st.granules[g].residency = GranuleResidency::Cold;
                    st.hot_resident_granules = st.hot_resident_granules.saturating_sub(1);
                }
                st.granules[g].backing = Arc::clone(&fill_arc);
                st.granules[g].last_epoch = now;
            }
            st.compressed_dma_bytes = st
                .compressed_dma_bytes
                .wrapping_add(((last_full_g - first_full_g) * GRANULE_BYTES) as u64);
            return;
        }
    }
    ptr::write_bytes(dst_ptr, val, bytes);
}

/// Dual-path memory copy (`memcpy`):
/// - **Slot-2 -> Slot-2 (`HyperDimm` aligned granules):** Executes **`O(1)` Zero-Bus CoW `Arc` cloning**
///   across all full `64 KiB` granules (`0 B` moved across DDR4!).
/// - **Slot-1 -> Slot-2 / Other:** Falls back seamlessly to `ptr::copy` or parallel compressed DMA.
///
/// # Safety
/// `[src_ptr .. src_ptr + bytes)` must be valid for reads and `[dst_ptr .. dst_ptr + bytes)` valid for writes.
pub unsafe fn dimm_memcpy(dst_ptr: *mut u8, src_ptr: *const u8, bytes: usize) {
    if bytes == 0 || dst_ptr.is_null() || src_ptr.is_null() || (dst_ptr as *const u8) == src_ptr {
        return;
    }
    let dst_addr = dst_ptr as usize;
    let src_addr = src_ptr as usize;

    if let (Some((dst_ctx, dst_base, _)), Some((src_ctx, src_base, _))) = (
        lookup_owning_arena(dst_addr, bytes),
        lookup_owning_arena(src_addr, bytes),
    ) {
        let dst_off = dst_addr - dst_base;
        let src_off = src_addr - src_base;
        // When both offsets share the same modulo alignment within 64 KiB granules, interior granules
        // clone in O(1) via `Arc<CompressedGranule>`!
        if (dst_off & (GRANULE_BYTES - 1)) == (src_off & (GRANULE_BYTES - 1)) {
            let rem_in_first = (GRANULE_BYTES - (dst_off & (GRANULE_BYTES - 1))) & (GRANULE_BYTES - 1);
            if bytes >= rem_in_first + GRANULE_BYTES {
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

                if src_ctx == dst_ctx {
                    let mut st = src_core.state.lock().unwrap_or_else(|p| p.into_inner());
                    // Snapshot source Arcs first so overlapping ranges within the same arena stay exact!
                    let mut cloned_arcs = Vec::with_capacity(full_g);
                    for i in 0..full_g {
                        src_core.sync_dirty_granule_locked(&mut st, sg0 + i);
                        cloned_arcs.push(Arc::clone(&st.granules[sg0 + i].backing));
                    }
                    st.epoch = st.epoch.wrapping_add(1);
                    let now = st.epoch;
                    for (i, arc) in cloned_arcs.into_iter().enumerate() {
                        let dg = dg0 + i;
                        if st.granules[dg].residency != GranuleResidency::Cold {
                            os_decommit(src_core.granule_ptr(dg), GRANULE_BYTES);
                            st.granules[dg].residency = GranuleResidency::Cold;
                            st.hot_resident_granules = st.hot_resident_granules.saturating_sub(1);
                        }
                        st.granules[dg].backing = arc;
                        st.granules[dg].last_epoch = now;
                    }
                    st.cow_cloned_bytes = st
                        .cow_cloned_bytes
                        .wrapping_add((full_g * GRANULE_BYTES) as u64);
                } else {
                    let cloned_arcs: Vec<Arc<CompressedGranule>> = {
                        let mut sst = src_core.state.lock().unwrap_or_else(|p| p.into_inner());
                        let mut v = Vec::with_capacity(full_g);
                        for i in 0..full_g {
                            src_core.sync_dirty_granule_locked(&mut sst, sg0 + i);
                            v.push(Arc::clone(&sst.granules[sg0 + i].backing));
                        }
                        v
                    };
                    let mut dst_st = dst_core.state.lock().unwrap_or_else(|p| p.into_inner());
                    dst_st.epoch = dst_st.epoch.wrapping_add(1);
                    let now = dst_st.epoch;
                    for (i, arc) in cloned_arcs.into_iter().enumerate() {
                        let dg = dg0 + i;
                        if dst_st.granules[dg].residency != GranuleResidency::Cold {
                            os_decommit(dst_core.granule_ptr(dg), GRANULE_BYTES);
                            dst_st.granules[dg].residency = GranuleResidency::Cold;
                            dst_st.hot_resident_granules =
                                dst_st.hot_resident_granules.saturating_sub(1);
                        }
                        dst_st.granules[dg].backing = arc;
                        dst_st.granules[dg].last_epoch = now;
                    }
                    dst_st.cow_cloned_bytes = dst_st
                        .cow_cloned_bytes
                        .wrapping_add((full_g * GRANULE_BYTES) as u64);
                }
                return;
            }
        }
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
    let mut st = core.state.lock().unwrap_or_else(|p| p.into_inner());
    let mut arcs = Vec::with_capacity(full_g);
    for g in g0..g0 + full_g {
        if !st.granules[g].allocated {
            return None;
        }
        core.sync_dirty_granule_locked(&mut st, g);
        arcs.push(Arc::clone(&st.granules[g].backing));
    }
    st.homomorphic_scanned_bytes = st
        .homomorphic_scanned_bytes
        .wrapping_add((full_g * GRANULE_BYTES) as u64);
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
        let mut total = if workers <= 1 || full_g < 16 {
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
/// - On `HyperDimm` pointers: executes zone-map pruning + AVX2 in-register `VarWidthPforColumn::count_ge`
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
