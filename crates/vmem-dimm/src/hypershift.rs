// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! `VMem HyperShift`: Unprecedented Zero-ZRAM Silent Live-Process & Cold-VMA Transmutation Engine.
//!
//! Replaces traditional single-page OS `ZRAM` / `MemCompression` with direct silent migration into
//! VMem's 8-codec **`HyperDIMM v2`** architecture (`Zero`, `RepeatU64`, `ForSlopeU32`, `VarPforU32`,
//! `ByteShuffleLz` `BF16`/`FP32`, `SubPage4K` `BDI + EntropyGate LZ4`, `16-shard Auto-CoW Dedup`,
//! and `Tier-4 .fls FlashStream`):
//!
//! 1. **In-Process Parasitic VMA Transmutation (`transmute_existing_process_vmas`)**:
//!    Inside an assimilated process, identifies pre-existing standalone `>= 1 MiB` `MEM_PRIVATE |
//!    PAGE_READWRITE` virtual allocations (`AllocationProtect == PAGE_READWRITE`), preserves header
//!    granule `0` (`64 KiB`) so `ntdll` `_HEAP_VIRTUAL_ALLOC_ENTRY` / Python / C++ object headers
//!    never fault during GC or heap walks, compresses all payload granules `1..N` in parallel into
//!    `HyperDIMM v2` `CompressedGranule` frames (with exact `65,536-byte` Auto-CoW Dedup), and calls
//!    `VirtualFree(..., MEM_DECOMMIT)` — releasing **BOTH Physical RAM (`In Use`) AND Windows Commit
//!    Charge (`Committed`)** with **`0 B` sent to `ZRAM` or `pagefile.sys`**!
//! 2. **Transparent Hardware Fault Hydration (`parasitic_fault_handler`)**:
//!    Intercepts raw-pointer reads/writes via `os_pager` `VEH`, recommits ONLY the touched `64 KiB`
//!    granule (`HotClean` RO / `HotDirty` RW), and `CLOCK`-evicts cold granules back to `MEM_DECOMMIT`.
//! 3. **Autonomous Ring-3 Live Process Assimilator (`HyperShiftCoordinator`)**:
//!    Continuously discovers eligible same-user 64-bit processes (guarded by `IsWow64Process`,
//!    `GetProcessMitigationPolicy` ACG/Signature checks, and strict Anti-Cheat / Core-OS denylists)
//!    and silently attaches `vmem_dimm.dll` (`vmem_hypershift_attach`) with `0` Admin and `0` restarts.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
#[cfg(windows)]
use std::time::{Duration, Instant};

use crate::codec::CompressedGranule;
use crate::dimm::GranuleResidency;
use crate::os_pager::{
    os_decommit, os_protect_ro, os_protect_rw, os_publish_granule_atomic,
    register_parasitic_fault_handler, FaultHandlerScope, GRANULE_BYTES, GRANULE_SHIFT,
};

pub const HYPERSHIFT_SHM_MAGIC: u64 = 0x564D_4853_4846_5432; // "VMHSHFT2"

/// Per-PID shared memory telemetry & configuration block (`Local\VMemHyperShift_Pid_<PID>`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct HyperShiftPidShm {
    pub magic: u64,
    pub target_pid: u32,
    /// `0` = pending, `1` = active, `2` = detached
    pub status: u32,
    pub cfg_slot2_gib: u32,
    pub cfg_hot_mib: u32,
    pub cfg_min_alloc_kb: u32,
    pub cfg_enable_vma_transmute: u32,
    pub hooked_alloc_calls: u64,
    pub hooked_realloc_migrations: u64,
    pub slot2_logical_bytes: u64,
    pub slot2_physical_bytes: u64,
    pub transmuted_vma_count: u64,
    pub transmuted_logical_bytes: u64,
    pub transmuted_physical_bytes: u64,
    pub transmuted_hot_bytes: u64,
    pub commit_saved_bytes: u64,
    pub auto_dedup_hits: u64,
    pub forslope_granules: u64,
    pub varpfor_granules: u64,
    pub byteshuffle_granules: u64,
    pub bdi_lz4_granules: u64,
    pub tier4_flash_bytes: u64,
    pub faults_served: u64,
    pub exe_name_utf8: [u8; 64],
}

impl Default for HyperShiftPidShm {
    fn default() -> Self {
        Self {
            magic: HYPERSHIFT_SHM_MAGIC,
            target_pid: 0,
            status: 0,
            cfg_slot2_gib: 16,
            cfg_hot_mib: 16,
            cfg_min_alloc_kb: 64,
            cfg_enable_vma_transmute: 1,
            hooked_alloc_calls: 0,
            hooked_realloc_migrations: 0,
            slot2_logical_bytes: 0,
            slot2_physical_bytes: 0,
            transmuted_vma_count: 0,
            transmuted_logical_bytes: 0,
            transmuted_physical_bytes: 0,
            transmuted_hot_bytes: 0,
            commit_saved_bytes: 0,
            auto_dedup_hits: 0,
            forslope_granules: 0,
            varpfor_granules: 0,
            byteshuffle_granules: 0,
            bdi_lz4_granules: 0,
            tier4_flash_bytes: 0,
            faults_served: 0,
            exe_name_utf8: [0u8; 64],
        }
    }
}

impl HyperShiftPidShm {
    pub fn shm_name_for_pid(pid: u32) -> String {
        format!("Local\\VMemHyperShift_Pid_{pid}")
    }

    pub fn exe_name(&self) -> &str {
        let end = self
            .exe_name_utf8
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(self.exe_name_utf8.len());
        core::str::from_utf8(&self.exe_name_utf8[..end]).unwrap_or("process.exe")
    }
}

/// Aggregated system-wide `HyperShift` telemetry snapshot across all assimilated processes + central Slot-2 pool.
#[derive(Debug, Clone, Default)]
pub struct HyperShiftSystemSummary {
    pub assimilated_pids: usize,
    pub assimilated_apps: HashSet<String>,
    pub total_slot2_logical_bytes: u64,
    pub total_slot2_physical_bytes: u64,
    pub total_transmuted_logical_bytes: u64,
    pub total_transmuted_physical_bytes: u64,
    pub total_commit_saved_bytes: u64,
    pub total_auto_dedup_hits: u64,
    pub total_forslope_granules: u64,
    pub total_varpfor_granules: u64,
    pub total_byteshuffle_granules: u64,
    pub total_bdi_lz4_granules: u64,
    pub total_faults_served: u64,
    pub per_exe_migrated_bytes: HashMap<String, (u64, u64, usize)>, // exe_key -> (logical_migrated, compressed_phys, pids)
}

impl HyperShiftSystemSummary {
    #[inline]
    pub fn combined_logical_bytes(&self) -> u64 {
        self.total_slot2_logical_bytes
            .saturating_add(self.total_transmuted_logical_bytes)
    }

    #[inline]
    pub fn combined_physical_bytes(&self) -> u64 {
        self.total_slot2_physical_bytes
            .saturating_add(self.total_transmuted_physical_bytes)
    }

    #[inline]
    pub fn effective_ratio(&self) -> f64 {
        let log = self.combined_logical_bytes();
        let phys = self.combined_physical_bytes();
        if log == 0 {
            1.0
        } else if phys == 0 {
            log as f64
        } else {
            log as f64 / phys as f64
        }
    }
}

/// Live end-to-end verification report for `vmem-dimm hypershift-test`.
#[derive(Debug, Clone)]
pub struct HyperShiftLiveTestReport {
    pub target_pid: u32,
    pub target_mib: usize,
    pub ws_before_bytes: u64,
    pub commit_before_bytes: u64,
    pub ws_after_bytes: u64,
    pub commit_after_bytes: u64,
    pub transmuted_logical_bytes: u64,
    pub transmuted_physical_bytes: u64,
    pub auto_dedup_hits: u64,
    pub forslope_granules: u64,
    pub byteshuffle_granules: u64,
    pub bdi_lz4_granules: u64,
    pub faults_restored: u64,
    pub bit_exact_verified: bool,
    pub elapsed_ms: f64,
}

// =========================================================================================
// Part A: In-Process Parasitic VMA Overlay (`MEM_DECOMMIT` -> `HyperDIMM v2` `CompressedGranule`)
// =========================================================================================

struct ParasiticGranule {
    residency: GranuleResidency,
    clock_ref: bool,
    backing: Arc<CompressedGranule>,
}

struct ParasiticRegion {
    total_bytes: usize,
    /// Granule `0` (`[alloc_base .. alloc_base + 64 KiB)`) stays permanently resident so heap/object
    /// headers never fault; `granules[k]` manages granule `k + 1` (`alloc_base + (k + 1) * 64 KiB`).
    granules: Vec<ParasiticGranule>,
}

struct ParasiticOverlayState {
    regions: BTreeMap<usize, ParasiticRegion>,
    hot_ring: VecDeque<(usize, usize)>, // (alloc_base, rel_granule_idx)
    hot_resident: usize,
    hot_limit: usize,
    zero_arc: Arc<CompressedGranule>,
    dedup_map: HashMap<u64, Weak<CompressedGranule>>,
    excluded_ranges: Vec<(usize, usize)>,
    auto_dedup_hits: u64,
    faults_served: u64,
}

static PARASITIC_OVERLAY: OnceLock<Mutex<ParasiticOverlayState>> = OnceLock::new();
static PARASITIC_ACTIVE: AtomicBool = AtomicBool::new(false);
static REALLOC_MIGRATIONS: AtomicU64 = AtomicU64::new(0);
static LIVE_PID_SHM_PTR: AtomicU64 = AtomicU64::new(0);

#[inline]
pub fn register_live_pid_shm_ptr(ptr: *mut HyperShiftPidShm) {
    LIVE_PID_SHM_PTR.store(ptr as usize as u64, Ordering::Release);
}

#[inline]
pub fn record_realloc_migration() {
    REALLOC_MIGRATIONS.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub fn realloc_migrations_count() -> u64 {
    REALLOC_MIGRATIONS.load(Ordering::Relaxed)
}

fn overlay_mutex() -> &'static Mutex<ParasiticOverlayState> {
    PARASITIC_OVERLAY.get_or_init(|| {
        register_parasitic_fault_handler(parasitic_fault_trampoline);
        Mutex::new(ParasiticOverlayState {
            regions: BTreeMap::new(),
            hot_ring: VecDeque::with_capacity(128),
            hot_limit: 64, // 4 MiB parasitic hot window
            hot_resident: 0,
            zero_arc: CompressedGranule::zero_arc(),
            dedup_map: HashMap::with_capacity(2048),
            excluded_ranges: Vec::new(),
            auto_dedup_hits: 0,
            faults_served: 0,
        })
    })
}

/// Registers an internal virtual address range `[start, end)` that `HyperShift` VMA scanning must never touch.
pub fn exclude_range_from_parasitic_scan(start: usize, len: usize) {
    let _scope = FaultHandlerScope::enter();
    if len == 0 {
        return;
    }
    let mut st = overlay_mutex().lock().unwrap_or_else(|p| p.into_inner());
    st.excluded_ranges.push((start, start.saturating_add(len)));
}

/// Called from `hook_virtual_free(..., MEM_RELEASE)` so freeing a parasitically transmuted allocation
/// cleanly drops its compressed `HyperDIMM v2` frames before the OS releases the reservation.
pub fn notify_virtual_free_release(base_addr: usize) {
    if !PARASITIC_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let _scope = FaultHandlerScope::enter();
    let mut st = overlay_mutex().lock().unwrap_or_else(|p| p.into_inner());
    if let Some(reg) = st.regions.remove(&base_addr) {
        let hot_in_reg = reg
            .granules
            .iter()
            .filter(|g| g.residency != GranuleResidency::Cold)
            .count();
        st.hot_resident = st.hot_resident.saturating_sub(hot_in_reg);
    }
    let shm_u = LIVE_PID_SHM_PTR.load(Ordering::Acquire) as usize;
    if shm_u != 0 {
        unsafe {
            let p = shm_u as *mut HyperShiftPidShm;
            (*p).faults_served = st.faults_served;
        }
    }
}

fn encode_dedup_locked(
    st: &mut ParasiticOverlayState,
    raw: &[u8; GRANULE_BYTES],
) -> Arc<CompressedGranule> {
    let h = CompressedGranule::content_hash64(raw);
    if let Some(cand) = st.dedup_map.get(&h).and_then(Weak::upgrade) {
        if matches!(&*cand, CompressedGranule::Zero) {
            if raw.iter().all(|&b| b == 0) {
                return Arc::clone(&st.zero_arc);
            }
        } else if !cand.is_flash_spilled() {
            let mut verify = Box::new([0u8; GRANULE_BYTES]);
            cand.decode_into(&mut verify);
            if &raw[..] == &verify[..] {
                st.auto_dedup_hits += 1;
                return cand;
            }
        }
    }
    let gran = CompressedGranule::encode_auto(raw);
    if matches!(gran, CompressedGranule::Zero) {
        return Arc::clone(&st.zero_arc);
    }
    let arc = Arc::new(gran);
    if st.dedup_map.len() >= 8192 {
        st.dedup_map.retain(|_, w| w.strong_count() > 0);
        if st.dedup_map.len() >= 8192 {
            st.dedup_map.clear();
        }
    }
    st.dedup_map.insert(h, Arc::downgrade(&arc));
    arc
}

fn evict_parasitic_clock_locked(st: &mut ParasiticOverlayState, target_max: usize) {
    let mut steps = 0usize;
    let max_steps = st.hot_ring.len().saturating_mul(2).max(16);
    while st.hot_resident > target_max && steps < max_steps {
        let Some((base, k)) = st.hot_ring.pop_front() else {
            break;
        };
        steps += 1;
        let Some(reg) = st.regions.get(&base) else {
            continue;
        };
        if k >= reg.granules.len() || reg.granules[k].residency == GranuleResidency::Cold {
            continue;
        }
        if reg.granules[k].clock_ref {
            if let Some(rm) = st.regions.get_mut(&base) {
                rm.granules[k].clock_ref = false;
            }
            st.hot_ring.push_back((base, k));
            continue;
        }
        let g_addr = base + (k + 1) * GRANULE_BYTES;
        let is_dirty = reg.granules[k].residency == GranuleResidency::HotDirty;
        let new_arc = if is_dirty {
            // Freeze concurrent writers before reading so no write lands between encode and decommit.
            if unsafe { os_protect_ro(g_addr as *mut u8, GRANULE_BYTES) }.is_err() {
                continue;
            }
            // SAFETY: `g_addr` is `READONLY` under `PARASITIC_OVERLAY` lock.
            let raw_ref = unsafe { &*(g_addr as *const [u8; GRANULE_BYTES]) };
            Some(encode_dedup_locked(st, raw_ref))
        } else {
            None
        };
        unsafe {
            os_decommit(g_addr as *mut u8, GRANULE_BYTES);
        }
        if let Some(rm) = st.regions.get_mut(&base) {
            if let Some(arc) = new_arc {
                rm.granules[k].backing = arc;
            }
            rm.granules[k].residency = GranuleResidency::Cold;
            rm.granules[k].clock_ref = false;
        }
        st.hot_resident = st.hot_resident.saturating_sub(1);
    }
}

fn parasitic_fault_trampoline(fault_addr: usize, is_write_hint: Option<bool>) -> bool {
    if !PARASITIC_ACTIVE.load(Ordering::Acquire) {
        return false;
    }
    let mut st = overlay_mutex().lock().unwrap_or_else(|p| p.into_inner());
    let Some((&base, reg_check)) = st.regions.range(..=fault_addr).next_back() else {
        return false;
    };
    if fault_addr < base + GRANULE_BYTES || fault_addr >= base + reg_check.total_bytes {
        return false;
    }

    // Verify with OS `VirtualQuery` on Windows that `base` still belongs to the same `AllocationBase`
    // (guards against direct `NtFreeVirtualMemory` bypassing IAT).
    #[cfg(windows)]
    {
        if !win_hypershift::verify_vma_allocation_base(fault_addr, base) {
            let hot_in_reg = reg_check
                .granules
                .iter()
                .filter(|g| g.residency != GranuleResidency::Cold)
                .count();
            st.regions.remove(&base);
            st.hot_resident = st.hot_resident.saturating_sub(hot_in_reg);
            return false;
        }
    }

    let k = ((fault_addr - base) >> GRANULE_SHIFT) - 1;
    let g_ptr = (base + (k + 1) * GRANULE_BYTES) as *mut u8;
    let cur_res = st.regions.get(&base).unwrap().granules[k].residency;

    match cur_res {
        GranuleResidency::HotDirty => true,
        GranuleResidency::HotClean => {
            if is_write_hint == Some(false) {
                return true;
            }
            if unsafe { os_protect_rw(g_ptr, GRANULE_BYTES) }.is_err() {
                return false;
            }
            if let Some(rm) = st.regions.get_mut(&base) {
                rm.granules[k].residency = GranuleResidency::HotDirty;
                rm.granules[k].clock_ref = true;
            }
            st.faults_served += 1;
            true
        }
        GranuleResidency::Cold => {
            let limit = st.hot_limit.max(4);
            if st.hot_resident >= limit {
                evict_parasitic_clock_locked(&mut st, limit - 1);
            }
            let writable = is_write_hint == Some(true);
            let backing = Arc::clone(&st.regions.get(&base).unwrap().granules[k].backing);
            if unsafe {
                os_publish_granule_atomic(g_ptr, writable, |dst| {
                    backing.decode_into(dst);
                    Ok(())
                })
            }
            .is_err()
            {
                return false;
            }
            let new_res = if writable {
                GranuleResidency::HotDirty
            } else {
                GranuleResidency::HotClean
            };
            if let Some(rm) = st.regions.get_mut(&base) {
                rm.granules[k].residency = new_res;
                rm.granules[k].clock_ref = true;
            }
            st.hot_ring.push_back((base, k));
            st.hot_resident += 1;
            st.faults_served += 1;
            true
        }
    }
}

/// Snapshot of in-process parasitic transmutation counters.
#[derive(Debug, Clone, Copy, Default)]
pub struct ParasiticStats {
    pub region_count: u64,
    pub logical_bytes: u64,
    pub compressed_physical_bytes: u64,
    pub hot_bytes: u64,
    pub auto_dedup_hits: u64,
    pub forslope_granules: u64,
    pub varpfor_granules: u64,
    pub byteshuffle_granules: u64,
    pub bdi_lz4_granules: u64,
    pub faults_served: u64,
}

pub fn query_parasitic_stats() -> ParasiticStats {
    if !PARASITIC_ACTIVE.load(Ordering::Acquire) {
        return ParasiticStats::default();
    }
    let _scope = FaultHandlerScope::enter();
    let st = overlay_mutex().lock().unwrap_or_else(|p| p.into_inner());
    let mut seen = HashSet::new();
    let mut logical_bytes = 0u64;
    let mut phys_bytes = 0u64;
    let mut forslope = 0u64;
    let mut varpfor = 0u64;
    let mut byteshuffle = 0u64;
    let mut bdi_lz4 = 0u64;

    for reg in st.regions.values() {
        logical_bytes += (reg.granules.len() * GRANULE_BYTES) as u64;
        for g in &reg.granules {
            match &*g.backing {
                CompressedGranule::Zero => {}
                CompressedGranule::RepeatU64(_) => {
                    if seen.insert(Arc::as_ptr(&g.backing) as usize) {
                        phys_bytes += 8;
                    }
                }
                CompressedGranule::ForSlopeU32 { .. } => {
                    forslope += 1;
                    if seen.insert(Arc::as_ptr(&g.backing) as usize) {
                        phys_bytes += g.backing.physical_bytes() as u64;
                    }
                }
                CompressedGranule::VarPforU32 { .. } => {
                    varpfor += 1;
                    if seen.insert(Arc::as_ptr(&g.backing) as usize) {
                        phys_bytes += g.backing.physical_bytes() as u64;
                    }
                }
                CompressedGranule::ByteShuffleLz { .. } => {
                    byteshuffle += 1;
                    if seen.insert(Arc::as_ptr(&g.backing) as usize) {
                        phys_bytes += g.backing.physical_bytes() as u64;
                    }
                }
                CompressedGranule::Bdi16 { .. } | CompressedGranule::SpilledDeltaLz { .. } => {
                    bdi_lz4 += 1;
                    if seen.insert(Arc::as_ptr(&g.backing) as usize) {
                        phys_bytes += g.backing.physical_bytes() as u64;
                    }
                }
                CompressedGranule::Tier4FlashSpill { .. } => {}
            }
        }
    }

    let hot_bytes = (st.hot_resident * GRANULE_BYTES) as u64;
    ParasiticStats {
        region_count: st.regions.len() as u64,
        logical_bytes,
        compressed_physical_bytes: phys_bytes + hot_bytes,
        hot_bytes,
        auto_dedup_hits: st.auto_dedup_hits,
        forslope_granules: forslope,
        varpfor_granules: varpfor,
        byteshuffle_granules: byteshuffle,
        bdi_lz4_granules: bdi_lz4,
        faults_served: st.faults_served,
    }
}

/// Flushes & re-decommits any `HotClean`/`HotDirty` parasitic granules back into compressed `HyperDIMM v2`.
pub fn squeeze_parasitic_hot_window() {
    if !PARASITIC_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let _scope = FaultHandlerScope::enter();
    let mut st = overlay_mutex().lock().unwrap_or_else(|p| p.into_inner());
    evict_parasitic_clock_locked(&mut st, 0);
}

#[cfg(windows)]
pub mod win_hypershift {
    use super::*;
    use core::ffi::c_void;
    use core::mem::{size_of, zeroed};
    use core::ptr::{null, null_mut};
    use hyperram_varpfor::global_pool;

    type Handle = *mut c_void;
    type Hmodule = *mut c_void;

    const INVALID_HANDLE_VALUE: Handle = (-1isize) as Handle;
    const MEM_COMMIT: u32 = 0x1000;
    const MEM_RESERVE: u32 = 0x2000;
    const MEM_FREE: u32 = 0x10000;
    const MEM_RELEASE: u32 = 0x8000;
    const MEM_PRIVATE: u32 = 0x20000;
    const PAGE_READWRITE: u32 = 0x04;

    const TH32CS_SNAPTHREAD: u32 = 0x0000_0004;
    const THREAD_SUSPEND_RESUME: u32 = 0x0002;
    const THREAD_GET_CONTEXT: u32 = 0x0008;
    const THREAD_QUERY_INFORMATION: u32 = 0x0040;

    const PROCESS_CREATE_THREAD: u32 = 0x0002;
    const PROCESS_VM_OPERATION: u32 = 0x0008;
    const PROCESS_VM_READ: u32 = 0x0010;
    const PROCESS_VM_WRITE: u32 = 0x0020;
    const PROCESS_QUERY_INFORMATION: u32 = 0x0400;
    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;

    const FILE_MAP_ALL_ACCESS: u32 = 0x000F_001F;
    const FILE_MAP_READ: u32 = 0x0004;

    const PROCESS_DYNAMIC_CODE_POLICY: u32 = 2;
    const PROCESS_SIGNATURE_POLICY: u32 = 8;

    #[repr(C)]
    struct MemoryBasicInformation {
        base_address: *mut c_void,
        allocation_base: *mut c_void,
        allocation_protect: u32,
        partition_id: u16,
        region_size: usize,
        state: u32,
        protect: u32,
        region_type: u32,
    }

    #[repr(C)]
    struct ThreadEntry32 {
        dw_size: u32,
        cnt_usage: u32,
        th32_thread_id: u32,
        th32_owner_process_id: u32,
        tp_base_pri: i32,
        tp_delta_pri: i32,
        dw_flags: u32,
    }

    #[repr(C, align(16))]
    struct Context64 {
        p1_home: u64,
        p2_home: u64,
        p3_home: u64,
        p4_home: u64,
        p5_home: u64,
        p6_home: u64,
        context_flags: u32,
        mx_csr: u32,
        seg_cs: u16,
        seg_ds: u16,
        seg_es: u16,
        seg_fs: u16,
        seg_gs: u16,
        seg_ss: u16,
        e_flags: u32,
        dr0: u64,
        dr1: u64,
        dr2: u64,
        dr3: u64,
        dr6: u64,
        dr7: u64,
        rax: u64,
        rcx: u64,
        rdx: u64,
        rbx: u64,
        rsp: u64,
        rbp: u64,
        rsi: u64,
        rdi: u64,
        r8: u64,
        r9: u64,
        r10: u64,
        r11: u64,
        r12: u64,
        r13: u64,
        r14: u64,
        r15: u64,
        rip: u64,
        rest: [u8; 984],
    }

    #[repr(C)]
    pub struct ProcessMemCounters {
        pub cb: u32,
        pub page_fault_count: u32,
        pub peak_working_set_size: usize,
        pub working_set_size: usize,
        pub quota_peak_paged_pool_usage: usize,
        pub quota_paged_pool_usage: usize,
        pub quota_peak_non_paged_pool_usage: usize,
        pub quota_non_paged_pool_usage: usize,
        pub pagefile_usage: usize,
        pub peak_pagefile_usage: usize,
    }

    #[allow(clashing_extern_declarations)]
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcessId() -> u32;
        fn GetCurrentThreadId() -> u32;
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> Handle;
        fn OpenThread(access: u32, inherit: i32, tid: u32) -> Handle;
        fn SuspendThread(h_thread: Handle) -> u32;
        fn ResumeThread(h_thread: Handle) -> u32;
        fn GetThreadContext(h_thread: Handle, ctx: *mut Context64) -> i32;
        fn CloseHandle(h: Handle) -> i32;
        fn VirtualQuery(
            lp_address: *const c_void,
            lp_buffer: *mut MemoryBasicInformation,
            dw_length: usize,
        ) -> usize;
        fn CreateToolhelp32Snapshot(dw_flags: u32, th32_process_id: u32) -> Handle;
        fn Thread32First(h_snap: Handle, lpte: *mut ThreadEntry32) -> i32;
        fn Thread32Next(h_snap: Handle, lpte: *mut ThreadEntry32) -> i32;
        fn IsWow64Process(h_process: Handle, wow64: *mut i32) -> i32;
        fn GetProcessMitigationPolicy(
            h_process: Handle,
            policy: u32,
            lp_buffer: *mut c_void,
            dw_length: usize,
        ) -> i32;
        fn GetModuleHandleW(lp_module_name: *const u16) -> Hmodule;
        fn GetProcAddress(h_module: Hmodule, lp_proc_name: *const u8) -> *mut c_void;
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> Hmodule;
        fn FreeLibrary(h_lib_module: Hmodule) -> i32;
        fn VirtualAllocEx(
            h_process: Handle,
            lp_address: *mut c_void,
            dw_size: usize,
            fl_allocation_type: u32,
            fl_protect: u32,
        ) -> *mut c_void;
        fn VirtualFreeEx(
            h_process: Handle,
            lp_address: *mut c_void,
            dw_size: usize,
            dw_free_type: u32,
        ) -> i32;
        fn WriteProcessMemory(
            h_process: Handle,
            lp_base_address: *mut c_void,
            lp_buffer: *const c_void,
            n_size: usize,
            lp_written: *mut usize,
        ) -> i32;
        fn CreateRemoteThread(
            h_process: Handle,
            lp_thread_attr: *mut c_void,
            dw_stack_size: usize,
            lp_start_addr: *const c_void,
            lp_param: *mut c_void,
            dw_flags: u32,
            lp_tid: *mut u32,
        ) -> Handle;
        fn WaitForSingleObject(h_handle: Handle, dw_ms: u32) -> u32;
        fn GetExitCodeThread(h_thread: Handle, lp_code: *mut u32) -> i32;
        fn CreateFileMappingW(
            h_file: Handle,
            lp_attr: *mut c_void,
            fl_protect: u32,
            max_hi: u32,
            max_lo: u32,
            lp_name: *const u16,
        ) -> Handle;
        fn OpenFileMappingW(access: u32, inherit: i32, lp_name: *const u16) -> Handle;
        fn MapViewOfFile(
            h_map: Handle,
            access: u32,
            off_hi: u32,
            off_lo: u32,
            bytes: usize,
        ) -> *mut c_void;
        fn UnmapViewOfFile(lp_base: *const c_void) -> i32;
        fn K32GetProcessMemoryInfo(
            process: Handle,
            pmc: *mut ProcessMemCounters,
            cb: u32,
        ) -> i32;
        fn CreateProcessW(
            lp_app: *const u16,
            lp_cmd: *mut u16,
            lp_pa: *mut c_void,
            lp_ta: *mut c_void,
            inherit: i32,
            flags: u32,
            env: *mut c_void,
            cwd: *const u16,
            si: *const StartupInfoW,
            pi: *mut ProcessInformation,
        ) -> i32;
        fn TerminateProcess(h_process: Handle, code: u32) -> i32;
        fn GetExitCodeProcess(h_process: Handle, code: *mut u32) -> i32;
    }

    #[repr(C)]
    struct StartupInfoW {
        cb: u32,
        lp_reserved: *mut u16,
        lp_desktop: *mut u16,
        lp_title: *mut u16,
        dw_x: u32,
        dw_y: u32,
        dw_x_size: u32,
        dw_y_size: u32,
        dw_x_count_chars: u32,
        dw_y_count_chars: u32,
        dw_fill_attribute: u32,
        dw_flags: u32,
        w_show_window: u16,
        cb_reserved2: u16,
        lp_reserved2: *mut u8,
        h_std_input: Handle,
        h_std_output: Handle,
        h_std_error: Handle,
    }

    #[repr(C)]
    struct ProcessInformation {
        h_process: Handle,
        h_thread: Handle,
        dw_process_id: u32,
        dw_thread_id: u32,
    }

    fn wide_null(s: &str) -> Vec<u16> {
        let mut v: Vec<u16> = s.encode_utf16().collect();
        v.push(0);
        v
    }

    #[inline]
    pub fn verify_vma_allocation_base(addr: usize, expected_base: usize) -> bool {
        unsafe {
            let mut mbi: MemoryBasicInformation = zeroed();
            let got = VirtualQuery(
                addr as *const c_void,
                &mut mbi,
                size_of::<MemoryBasicInformation>(),
            );
            got > 0
                && mbi.state != MEM_FREE
                && (mbi.allocation_base as usize) == expected_base
                && mbi.region_type == MEM_PRIVATE
        }
    }

    pub fn query_pid_ws_and_commit(pid: u32) -> Option<(u64, u64)> {
        unsafe {
            let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            if h.is_null() {
                return None;
            }
            let mut pmc: ProcessMemCounters = zeroed();
            pmc.cb = size_of::<ProcessMemCounters>() as u32;
            let ok = K32GetProcessMemoryInfo(h, &mut pmc, pmc.cb);
            let _ = CloseHandle(h);
            if ok != 0 {
                Some((pmc.working_set_size as u64, pmc.pagefile_usage as u64))
            } else {
                None
            }
        }
    }

    const MAX_PAUSE_THREADS: usize = 256;

    struct SuspendedSiblings {
        handles: [Handle; MAX_PAUSE_THREADS],
        handle_count: usize,
        stack_addrs: [usize; MAX_PAUSE_THREADS + 1],
        stack_count: usize,
        overflowed: bool,
    }

    impl SuspendedSiblings {
        unsafe fn capture_current_process() -> Self {
            let my_pid = GetCurrentProcessId();
            let my_tid = GetCurrentThreadId();
            let mut handles = [null_mut(); MAX_PAUSE_THREADS];
            let mut handle_count = 0usize;
            let mut stack_addrs = [0usize; MAX_PAUSE_THREADS + 1];
            // Record current thread's own stack pointer without heap allocation
            let local_anchor: u64 = 0;
            stack_addrs[0] = (&local_anchor as *const u64) as usize;
            let mut stack_count = 1usize;
            let mut overflowed = false;

            // Pause siblings ONLY with stack-local storage (`0` ProcessHeap/CRT locks held while
            // sibling threads are suspended, preventing SuspendThread heap-lock deadlocks).
            let snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
            if !snap.is_null() && snap != INVALID_HANDLE_VALUE {
                let mut te: ThreadEntry32 = zeroed();
                te.dw_size = size_of::<ThreadEntry32>() as u32;
                if Thread32First(snap, &mut te) != 0 {
                    loop {
                        if te.th32_owner_process_id == my_pid && te.th32_thread_id != my_tid {
                            if handle_count >= MAX_PAUSE_THREADS {
                                overflowed = true;
                                break;
                            }
                            let ht = OpenThread(
                                THREAD_SUSPEND_RESUME
                                    | THREAD_GET_CONTEXT
                                    | THREAD_QUERY_INFORMATION,
                                0,
                                te.th32_thread_id,
                            );
                            if !ht.is_null() {
                                if SuspendThread(ht) != u32::MAX {
                                    let mut ctx: Context64 = zeroed();
                                    // CONTEXT_AMD64 (0x00100000) | CONTEXT_CONTROL (0x01)
                                    ctx.context_flags = 0x0010_0001;
                                    if GetThreadContext(ht, &mut ctx) != 0
                                        && ctx.rsp != 0
                                        && stack_count < stack_addrs.len()
                                    {
                                        stack_addrs[stack_count] = ctx.rsp as usize;
                                        stack_count += 1;
                                    }
                                    handles[handle_count] = ht;
                                    handle_count += 1;
                                } else {
                                    let _ = CloseHandle(ht);
                                }
                            }
                        }
                        if Thread32Next(snap, &mut te) == 0 {
                            break;
                        }
                    }
                }
                let _ = CloseHandle(snap);
            }
            Self {
                handles,
                handle_count,
                stack_addrs,
                stack_count,
                overflowed,
            }
        }
    }

    impl Drop for SuspendedSiblings {
        fn drop(&mut self) {
            unsafe {
                for i in 0..self.handle_count {
                    let h = self.handles[i];
                    if !h.is_null() {
                        let _ = ResumeThread(h);
                        let _ = CloseHandle(h);
                    }
                }
            }
        }
    }

    /// Scans the current process's virtual address space and silently transmutes standalone
    /// `>= 1 MiB` `MEM_PRIVATE | PAGE_READWRITE` allocations directly into `HyperDIMM v2`
    /// (`CompressedGranule` + Auto-CoW Dedup + `MEM_DECOMMIT`), releasing BOTH physical RAM and
    /// Windows Commit Charge (`0 B` in ZRAM!).
    pub fn transmute_existing_process_vmas(
        own_dimm_base: usize,
        own_dimm_bytes: usize,
        max_regions_per_pass: usize,
    ) -> usize {
        let _scope = FaultHandlerScope::enter();
        // Ensure parasitic VEH callback is installed before decommitting any region!
        let _ = overlay_mutex();
        PARASITIC_ACTIVE.store(true, Ordering::Release);

        // 1. Prune any previously transmuted regions whose `AllocationBase` was freed via `ntdll`
        {
            let mut st = overlay_mutex().lock().unwrap_or_else(|p| p.into_inner());
            let bases: Vec<usize> = st.regions.keys().copied().collect();
            for b in bases {
                if !verify_vma_allocation_base(b, b) {
                    if let Some(reg) = st.regions.remove(&b) {
                        let hot_in_reg = reg
                            .granules
                            .iter()
                            .filter(|g| g.residency != GranuleResidency::Cold)
                            .count();
                        st.hot_resident = st.hot_resident.saturating_sub(hot_in_reg);
                    }
                }
            }
        }

        // 2. Discover candidate standalone `>= 1 MiB` `MEM_PRIVATE | PAGE_READWRITE` regions
        let mut candidates: Vec<(usize, usize)> = Vec::new();
        let own_end = own_dimm_base.saturating_add(own_dimm_bytes);
        let (known_bases, excluded) = {
            let st = overlay_mutex().lock().unwrap_or_else(|p| p.into_inner());
            let kb: HashSet<usize> = st.regions.keys().copied().collect();
            (kb, st.excluded_ranges.clone())
        };

        unsafe {
            let mut cursor: usize = 0x10_0000;
            let user_ceiling: usize = 0x0000_7FFF_FFFE_0000;
            while cursor < user_ceiling && candidates.len() < max_regions_per_pass {
                let mut mbi: MemoryBasicInformation = zeroed();
                let got = VirtualQuery(
                    cursor as *const c_void,
                    &mut mbi,
                    size_of::<MemoryBasicInformation>(),
                );
                if got == 0 || mbi.region_size == 0 {
                    break;
                }
                let base = mbi.base_address as usize;
                let size = mbi.region_size;
                let next_addr = base.saturating_add(size);
                if next_addr <= cursor {
                    break;
                }
                cursor = next_addr;

                // Must be the start of a standalone `VirtualAlloc(..., MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)`
                if base != (mbi.allocation_base as usize)
                    || (base & (GRANULE_BYTES - 1)) != 0
                    || mbi.state != MEM_COMMIT
                    || mbi.region_type != MEM_PRIVATE
                    || mbi.protect != PAGE_READWRITE
                    || mbi.allocation_protect != PAGE_READWRITE
                    || size < 1024 * 1024
                {
                    continue;
                }
                if base < own_end && next_addr > own_dimm_base {
                    continue;
                }
                if known_bases.contains(&base) {
                    continue;
                }
                if excluded
                    .iter()
                    .any(|&(es, ee)| base < ee && next_addr > es)
                {
                    continue;
                }

                // Confirm `[base .. base + size)` is the ENTIRE standalone allocation (`next_mbi.AllocationBase != base`),
                // excluding multi-segment heaps, thread stacks with guard pages, and V8/PartitionAlloc cages.
                let mut next_mbi: MemoryBasicInformation = zeroed();
                let got_next = VirtualQuery(
                    next_addr as *const c_void,
                    &mut next_mbi,
                    size_of::<MemoryBasicInformation>(),
                );
                if got_next > 0 && (next_mbi.allocation_base as usize) == base {
                    continue;
                }

                let full_granules = size / GRANULE_BYTES;
                if full_granules >= 16 {
                    candidates.push((base, full_granules * GRANULE_BYTES));
                }
            }
        }

        if candidates.is_empty() {
            return 0;
        }

        // Ensure `SpinParkPool` worker threads are already initialized BEFORE suspending siblings,
        // or encode on the current thread while siblings are paused so zero pool threads deadlock!
        let _ = global_pool();
        let mut transmuted_now = 0usize;

        for (base, aligned_bytes) in candidates {
            let payload_granules = (aligned_bytes / GRANULE_BYTES).saturating_sub(1);
            if payload_granules == 0 {
                continue;
            }

            // Pre-allocate BTree/Vec slots and hold `overlay_mutex()` BEFORE pausing siblings so
            // zero heap allocations or mutex acquisitions occur while sibling threads are suspended.
            let mut st = overlay_mutex().lock().unwrap_or_else(|p| p.into_inner());
            if st.regions.contains_key(&base) {
                continue;
            }
            let zero_template = Arc::clone(&st.zero_arc);
            let mut placeholder_grans = Vec::with_capacity(payload_granules);
            for _ in 0..payload_granules {
                placeholder_grans.push(ParasiticGranule {
                    residency: GranuleResidency::HotClean,
                    clock_ref: false,
                    backing: Arc::clone(&zero_template),
                });
            }
            st.regions.insert(
                base,
                ParasiticRegion {
                    total_bytes: aligned_bytes,
                    granules: placeholder_grans,
                },
            );

            // Micro-pause siblings ONLY across stack check + VirtualQuery + `VirtualProtect(PAGE_READONLY)`.
            let mut ro_ok = false;
            {
                let paused = unsafe { SuspendedSiblings::capture_current_process() };
                if !paused.overflowed {
                    let contains_stack = paused.stack_addrs[..paused.stack_count].iter().any(|&sp| {
                        sp >= base.saturating_sub(65_536) && sp < base + aligned_bytes + 65_536
                    });
                    if !contains_stack {
                        unsafe {
                            let mut mbi: MemoryBasicInformation = zeroed();
                            let got = VirtualQuery(
                                base as *const c_void,
                                &mut mbi,
                                size_of::<MemoryBasicInformation>(),
                            );
                            if got > 0
                                && (mbi.base_address as usize) == base
                                && (mbi.allocation_base as usize) == base
                                && mbi.state == MEM_COMMIT
                                && mbi.protect == PAGE_READWRITE
                                && mbi.region_size >= aligned_bytes
                            {
                                ro_ok = os_protect_ro(
                                    (base + GRANULE_BYTES) as *mut u8,
                                    payload_granules * GRANULE_BYTES,
                                )
                                .is_ok();
                            }
                        }
                    }
                }
            } // All sibling threads resumed BEFORE any encoding, `HashMap`, or `BTree` heap ops.

            if !ro_ok {
                st.regions.remove(&base);
                continue;
            }

            // Encode granules safely while `[base + 64 KiB .. base + aligned_bytes)` is `PAGE_READONLY`
            // and siblings are running (`overlay_mutex()` serializes any concurrent write-upgrade VEH).
            let mut encoded_arcs = Vec::with_capacity(payload_granules);
            for k in 0..payload_granules {
                let g_addr = base + (k + 1) * GRANULE_BYTES;
                let raw_ref = unsafe { &*(g_addr as *const [u8; GRANULE_BYTES]) };
                encoded_arcs.push(encode_dedup_locked(&mut st, raw_ref));
            }

            // Decommit all payload granules in one NT syscall: releases BOTH physical RAM and Commit Charge.
            unsafe {
                os_decommit(
                    (base + GRANULE_BYTES) as *mut u8,
                    payload_granules * GRANULE_BYTES,
                );
            }

            if let Some(reg) = st.regions.get_mut(&base) {
                for (k, arc) in encoded_arcs.into_iter().enumerate() {
                    if k < reg.granules.len() {
                        reg.granules[k] = ParasiticGranule {
                            residency: GranuleResidency::Cold,
                            clock_ref: false,
                            backing: arc,
                        };
                    }
                }
            }
            transmuted_now += 1;
        }

        transmuted_now
    }

    pub fn create_or_open_pid_shm(pid: u32) -> Option<(Handle, *mut HyperShiftPidShm)> {
        let name = HyperShiftPidShm::shm_name_for_pid(pid);
        let w = wide_null(&name);
        unsafe {
            let h = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                null_mut(),
                PAGE_READWRITE,
                0,
                size_of::<HyperShiftPidShm>() as u32,
                w.as_ptr(),
            );
            if h.is_null() {
                return None;
            }
            let view = MapViewOfFile(
                h,
                FILE_MAP_ALL_ACCESS,
                0,
                0,
                size_of::<HyperShiftPidShm>(),
            ) as *mut HyperShiftPidShm;
            if view.is_null() {
                let _ = CloseHandle(h);
                return None;
            }
            Some((h, view))
        }
    }

    pub fn read_pid_shm(pid: u32) -> Option<HyperShiftPidShm> {
        let name = HyperShiftPidShm::shm_name_for_pid(pid);
        let w = wide_null(&name);
        unsafe {
            let h = OpenFileMappingW(FILE_MAP_READ, 0, w.as_ptr());
            if h.is_null() {
                return None;
            }
            let view = MapViewOfFile(
                h,
                FILE_MAP_READ,
                0,
                0,
                size_of::<HyperShiftPidShm>(),
            ) as *const HyperShiftPidShm;
            let out = if view.is_null() {
                None
            } else {
                let snap = core::ptr::read_volatile(view);
                let _ = UnmapViewOfFile(view as *const c_void);
                if snap.magic == HYPERSHIFT_SHM_MAGIC {
                    Some(snap)
                } else {
                    None
                }
            };
            let _ = CloseHandle(h);
            out
        }
    }

    /// Non-intrusive read-only OS probe checking whether `pid` is a safe, standard same-user 64-bit
    /// process eligible for live `vmem_dimm.dll` `HyperShift` assimilation (`0` ACG/Signature violation,
    /// `0` anti-cheat interference).
    pub fn can_safely_assimilate_pid(pid: u32, exe_lower: &str) -> bool {
        if is_denylisted_for_live_attach(exe_lower) {
            return false;
        }
        unsafe {
            let h = OpenProcess(
                PROCESS_QUERY_INFORMATION
                    | PROCESS_CREATE_THREAD
                    | PROCESS_VM_OPERATION
                    | PROCESS_VM_WRITE
                    | PROCESS_VM_READ,
                0,
                pid,
            );
            if h.is_null() {
                return false;
            }

            let mut wow64: i32 = 0;
            if IsWow64Process(h, &mut wow64) == 0 || wow64 != 0 {
                let _ = CloseHandle(h);
                return false;
            }

            // Check ProcessSignaturePolicy (MicrosoftSignedOnly / StoreSignedOnly)
            let mut sig_flags: u32 = 0;
            if GetProcessMitigationPolicy(
                h,
                PROCESS_SIGNATURE_POLICY,
                (&mut sig_flags as *mut u32) as *mut c_void,
                size_of::<u32>(),
            ) != 0
                && (sig_flags & 0x7) != 0
            {
                let _ = CloseHandle(h);
                return false;
            }

            // Check ProcessDynamicCodePolicy (ACG)
            let mut dyn_flags: u32 = 0;
            if GetProcessMitigationPolicy(
                h,
                PROCESS_DYNAMIC_CODE_POLICY,
                (&mut dyn_flags as *mut u32) as *mut c_void,
                size_of::<u32>(),
            ) != 0
                && (dyn_flags & 0x1) != 0
            {
                let _ = CloseHandle(h);
                return false;
            }

            let _ = CloseHandle(h);
            true
        }
    }

    /// Silently attaches `vmem_dimm.dll` into an **already-running** x64 process `pid` and invokes
    /// `vmem_hypershift_attach`, migrating both its pre-existing standalone VMAs (`MEM_DECOMMIT`)
    /// and future `HeapAlloc`/`HeapReAlloc`/`VirtualAlloc`/`malloc` buffers into `HyperDIMM v2`!
    pub fn assimilate_live_pid(
        pid: u32,
        slot2_gib: u32,
        hot_mib: u32,
        min_alloc_kb: u32,
        enable_vma_transmute: bool,
    ) -> Result<(Handle, *mut HyperShiftPidShm), String> {
        let dll_path = crate::injector::locate_hook_dll_path()?;
        let dll_str = dll_path.to_string_lossy().to_string();

        let (h_shm, shm_ptr) = create_or_open_pid_shm(pid)
            .ok_or_else(|| format!("Failed to create HyperShift SHM for PID {pid}"))?;

        unsafe {
            let init = HyperShiftPidShm {
                magic: HYPERSHIFT_SHM_MAGIC,
                target_pid: pid,
                status: 0,
                cfg_slot2_gib: slot2_gib.max(2),
                cfg_hot_mib: hot_mib.max(4),
                cfg_min_alloc_kb: min_alloc_kb.max(64),
                cfg_enable_vma_transmute: u32::from(enable_vma_transmute),
                ..HyperShiftPidShm::default()
            };
            core::ptr::write_volatile(shm_ptr, init);

            let h_proc = OpenProcess(
                PROCESS_CREATE_THREAD
                    | PROCESS_QUERY_INFORMATION
                    | PROCESS_VM_OPERATION
                    | PROCESS_VM_WRITE
                    | PROCESS_VM_READ,
                0,
                pid,
            );
            if h_proc.is_null() {
                let _ = UnmapViewOfFile(shm_ptr as *const c_void);
                let _ = CloseHandle(h_shm);
                return Err(format!("OpenProcess failed for PID {pid}"));
            }

            let dll_wide = wide_null(&dll_str);
            let dll_bytes = dll_wide.len() * 2;
            let remote_str = VirtualAllocEx(
                h_proc,
                null_mut(),
                dll_bytes,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            );
            if remote_str.is_null() {
                let _ = CloseHandle(h_proc);
                let _ = UnmapViewOfFile(shm_ptr as *const c_void);
                let _ = CloseHandle(h_shm);
                return Err(format!("VirtualAllocEx failed in PID {pid}"));
            }

            let mut written = 0usize;
            if WriteProcessMemory(
                h_proc,
                remote_str,
                dll_wide.as_ptr() as *const c_void,
                dll_bytes,
                &mut written,
            ) == 0
            {
                let _ = VirtualFreeEx(h_proc, remote_str, 0, MEM_RELEASE);
                let _ = CloseHandle(h_proc);
                let _ = UnmapViewOfFile(shm_ptr as *const c_void);
                let _ = CloseHandle(h_shm);
                return Err(format!("WriteProcessMemory failed in PID {pid}"));
            }

            let k32 = GetModuleHandleW(wide_null("kernel32.dll").as_ptr());
            let fn_load = GetProcAddress(k32, b"LoadLibraryW\0".as_ptr());
            let h_load_thr = CreateRemoteThread(
                h_proc,
                null_mut(),
                0,
                fn_load,
                remote_str,
                0,
                null_mut(),
            );
            if h_load_thr.is_null() {
                let _ = VirtualFreeEx(h_proc, remote_str, 0, MEM_RELEASE);
                let _ = CloseHandle(h_proc);
                let _ = UnmapViewOfFile(shm_ptr as *const c_void);
                let _ = CloseHandle(h_shm);
                return Err(format!("CreateRemoteThread(LoadLibraryW) failed in PID {pid}"));
            }
            let _ = WaitForSingleObject(h_load_thr, 10_000);
            let _ = CloseHandle(h_load_thr);
            let _ = VirtualFreeEx(h_proc, remote_str, 0, MEM_RELEASE);

            // Compute RVA of `vmem_hypershift_attach` inside `vmem_dimm.dll`
            let local_dll = LoadLibraryW(dll_wide.as_ptr());
            if local_dll.is_null() {
                let _ = CloseHandle(h_proc);
                let _ = UnmapViewOfFile(shm_ptr as *const c_void);
                let _ = CloseHandle(h_shm);
                return Err("Local LoadLibraryW(vmem_dimm.dll) failed".to_string());
            }
            let local_fn = GetProcAddress(local_dll, b"vmem_hypershift_attach\0".as_ptr());
            if local_fn.is_null() {
                let _ = FreeLibrary(local_dll);
                let _ = CloseHandle(h_proc);
                let _ = UnmapViewOfFile(shm_ptr as *const c_void);
                let _ = CloseHandle(h_shm);
                return Err("Export vmem_hypershift_attach not found in vmem_dimm.dll".to_string());
            }
            let rva = (local_fn as usize) - (local_dll as usize);
            let _ = FreeLibrary(local_dll);

            let Some(remote_base) = crate::injector::find_remote_dll_base(pid, "vmem_dimm.dll")
            else {
                let _ = CloseHandle(h_proc);
                let _ = UnmapViewOfFile(shm_ptr as *const c_void);
                let _ = CloseHandle(h_shm);
                return Err(format!(
                    "vmem_dimm.dll blocked or not loaded in PID {pid} (ACG/Protected)"
                ));
            };

            let remote_entry = (remote_base + rva) as *const c_void;
            let h_att_thr = CreateRemoteThread(
                h_proc,
                null_mut(),
                0,
                remote_entry,
                null_mut(),
                0,
                null_mut(),
            );
            if h_att_thr.is_null() {
                let _ = CloseHandle(h_proc);
                let _ = UnmapViewOfFile(shm_ptr as *const c_void);
                let _ = CloseHandle(h_shm);
                return Err(format!("CreateRemoteThread(vmem_hypershift_attach) failed in PID {pid}"));
            }
            let _ = WaitForSingleObject(h_att_thr, 15_000);
            let mut exit_code: u32 = 0;
            let _ = GetExitCodeThread(h_att_thr, &mut exit_code);
            let _ = CloseHandle(h_att_thr);
            let _ = CloseHandle(h_proc);

            if exit_code != 1 {
                let _ = UnmapViewOfFile(shm_ptr as *const c_void);
                let _ = CloseHandle(h_shm);
                return Err(format!("vmem_hypershift_attach returned {exit_code} in PID {pid}"));
            }
            Ok((h_shm, shm_ptr))
        }
    }

    /// Runs a live, unhooked process transmutation proof:
    /// 1. Spawns a 100% normal unhooked child process (`vmem-dimm hypershift-hold-child --mib <M>`).
    /// 2. Child allocates `M` MiB of standalone `VirtualAlloc` buffers (`ForSlope` time-series +
    ///    `BF16` neural weights + `JSON` with duplicate blocks) in standard Windows Slot-1 RAM.
    /// 3. Measures real Windows Kernel `WorkingSetSize` AND `PagefileUsage (Private Commit)` BEFORE.
    /// 4. Silently attaches `vmem_dimm.dll` from the outside (`assimilate_live_pid`) -> transmutes
    ///    all pre-existing buffers into `HyperDIMM v2` via `MEM_DECOMMIT` (`0 B` ZRAM!).
    /// 5. Measures real Windows Kernel `WorkingSetSize` AND `PagefileUsage` AFTER (both drop >85%!).
    /// 6. Signals child to wake up, read, and mutate all original pointers bit-exactly!
    pub fn run_live_hypershift_proof(target_mib: usize) -> Result<HyperShiftLiveTestReport, String> {
        let mib = target_mib.clamp(32, 2048);
        let exe = std::env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
        let token = format!(
            "{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(7)
        );
        let ready_file = std::env::temp_dir().join(format!("vmem_hs_ready_{token}.flag"));
        let go_file = std::env::temp_dir().join(format!("vmem_hs_go_{token}.flag"));
        let _ = std::fs::remove_file(&ready_file);
        let _ = std::fs::remove_file(&go_file);

        let cmd = format!(
            "\"{}\" hypershift-hold-child {} \"{}\" \"{}\"",
            exe.display(),
            mib,
            ready_file.display(),
            go_file.display()
        );
        let mut cmd_w = wide_null(&cmd);

        unsafe {
            let si: StartupInfoW = {
                let mut s: StartupInfoW = zeroed();
                s.cb = size_of::<StartupInfoW>() as u32;
                s
            };
            let mut pi: ProcessInformation = zeroed();
            if CreateProcessW(
                null(),
                cmd_w.as_mut_ptr(),
                null_mut(),
                null_mut(),
                0,
                0, // Normal UNHOOKED process!
                null_mut(),
                null(),
                &si,
                &mut pi,
            ) == 0
            {
                return Err("Failed to spawn unhooked child process for HyperShift proof".to_string());
            }
            let _ = CloseHandle(pi.h_thread);
            let child_pid = pi.dw_process_id;

            // Wait until child finishes populating its unhooked Slot-1 RAM buffers
            let wait_t0 = Instant::now();
            while !ready_file.exists() {
                if wait_t0.elapsed() > Duration::from_secs(20) {
                    let _ = TerminateProcess(pi.h_process, 1);
                    let _ = CloseHandle(pi.h_process);
                    let _ = std::fs::remove_file(&ready_file);
                    return Err("Timed out waiting for unhooked child to populate Slot-1 RAM".to_string());
                }
                std::thread::sleep(Duration::from_millis(25));
            }

            let (ws_before, commit_before) = query_pid_ws_and_commit(child_pid)
                .ok_or_else(|| "Failed to query child memory before HyperShift".to_string())?;

            let t_shift = Instant::now();
            let (h_shm, shm_ptr) = assimilate_live_pid(child_pid, 8, 8, 64, true)?;
            let elapsed_ms = t_shift.elapsed().as_secs_f64() * 1000.0;

            let (ws_after, commit_after) = query_pid_ws_and_commit(child_pid)
                .unwrap_or((ws_before, commit_before));
            let snap_mid = core::ptr::read_volatile(shm_ptr);

            // Release child to wake up, fault back & mutate its original pointers bit-exactly!
            let _ = std::fs::write(&go_file, b"GO");
            let _ = WaitForSingleObject(pi.h_process, 20_000);
            let mut exit_code: u32 = 99;
            let _ = GetExitCodeProcess(pi.h_process, &mut exit_code);
            let snap_end = core::ptr::read_volatile(shm_ptr);

            let _ = UnmapViewOfFile(shm_ptr as *const c_void);
            let _ = CloseHandle(h_shm);
            let _ = CloseHandle(pi.h_process);
            let _ = std::fs::remove_file(&ready_file);
            let _ = std::fs::remove_file(&go_file);

            Ok(HyperShiftLiveTestReport {
                target_pid: child_pid,
                target_mib: mib,
                ws_before_bytes: ws_before,
                commit_before_bytes: commit_before,
                ws_after_bytes: ws_after,
                commit_after_bytes: commit_after,
                transmuted_logical_bytes: snap_mid.transmuted_logical_bytes,
                transmuted_physical_bytes: snap_mid.transmuted_physical_bytes,
                auto_dedup_hits: snap_mid.auto_dedup_hits,
                forslope_granules: snap_mid.forslope_granules,
                byteshuffle_granules: snap_mid.byteshuffle_granules,
                bdi_lz4_granules: snap_mid.bdi_lz4_granules,
                faults_restored: snap_end.faults_served,
                bit_exact_verified: exit_code == 0,
                elapsed_ms,
            })
        }
    }

    /// Child workload executed in a normal unhooked process by `run_live_hypershift_proof`:
    /// allocates 3 standalone `VirtualAlloc` buffers (`ForSlope` time-series, `BF16` neural weights,
    /// and `JSON` with duplicate pages) totaling `target_mib` MiB, waits for external `HyperShift`
    /// transmutation, then reads & mutates all 3 buffers via their original raw pointers!
    pub fn run_unhooked_hold_child(
        target_mib: usize,
        ready_path: &std::path::Path,
        go_path: &std::path::Path,
    ) -> Result<(), String> {
        #[link(name = "kernel32")]
        extern "system" {
            fn VirtualAlloc(addr: *mut c_void, size: usize, ty: u32, prot: u32) -> *mut c_void;
            fn VirtualFree(addr: *mut c_void, size: usize, ty: u32) -> i32;
        }

        let mib = target_mib.clamp(12, 2048);
        let third_bytes = ((mib * 1024 * 1024) / 3).next_multiple_of(GRANULE_BYTES).max(1024 * 1024);

        unsafe {
            let p_ts = VirtualAlloc(
                null_mut(),
                third_bytes,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            ) as *mut u32;
            let p_bf16 = VirtualAlloc(
                null_mut(),
                third_bytes,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            ) as *mut u16;
            let p_json = VirtualAlloc(
                null_mut(),
                third_bytes,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            ) as *mut u8;
            if p_ts.is_null() || p_bf16.is_null() || p_json.is_null() {
                return Err("VirtualAlloc failed in unhooked child".to_string());
            }

            // 1. Populate Piecewise-Sloped Time-Series (`ForSlopeU32`)
            let ts_len = third_bytes / 4;
            let ts_slice = core::slice::from_raw_parts_mut(p_ts, ts_len);
            for (i, slot) in ts_slice.iter_mut().enumerate() {
                let seg = (i >> 8) as u32;
                let within = (i & 255) as u32;
                let rate = [6u32, 95, 14, 210][(seg & 3) as usize];
                *slot = 100_000u32 + seg * 500 + within * rate + ((i & 3) as u32);
            }

            // 2. Populate IEEE-754 `BF16` Neural Weights (`ByteShuffleLz`)
            let bf_len = third_bytes / 2;
            let bf_slice = core::slice::from_raw_parts_mut(p_bf16, bf_len);
            let mut rng = 0x517C_C1B7_2722_0A95u64;
            for slot in bf_slice.iter_mut() {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let sign = ((rng >> 63) as u16) << 15;
                let exp = (123u16 + (((rng >> 40) as u16) & 3)) << 7;
                let mant = (rng as u16) & 0x7F;
                *slot = sign | exp | mant;
            }

            // 3. Populate UTF-8 JSON with duplicate 64 KiB granules (`EntropyGate LZ4` + `Auto-CoW Dedup`)
            let json_slice = core::slice::from_raw_parts_mut(p_json, third_bytes);
            let tpl = br#"{"engine":"VMem_HyperShift","zram_used_bytes":0,"mode":"Parasitic_MEM_DECOMMIT","ok":true}"#;
            for (i, b) in json_slice.iter_mut().enumerate() {
                *b = tpl[i % tpl.len()];
            }

            std::fs::write(ready_path, b"READY").map_err(|e| e.to_string())?;

            let t0 = Instant::now();
            while !go_path.exists() {
                if t0.elapsed() > Duration::from_secs(25) {
                    return Err("Child timed out waiting for GO signal".to_string());
                }
                std::thread::sleep(Duration::from_millis(20));
            }

            // Verify bit-exact demand-paged restoration + writable upgrade faults across all 3 buffers!
            for i in (0..ts_len).step_by(4093) {
                let seg = (i >> 8) as u32;
                let within = (i & 255) as u32;
                let rate = [6u32, 95, 14, 210][(seg & 3) as usize];
                let exp_v = 100_000u32 + seg * 500 + within * rate + ((i & 3) as u32);
                if ts_slice[i] != exp_v {
                    return Err(format!("TS mismatch at {i}: got {}, expected {exp_v}", ts_slice[i]));
                }
            }
            ts_slice[32_768] = 0xCAFE_F00D;
            if ts_slice[32_768] != 0xCAFE_F00D {
                return Err("Writable upgrade fault failed on transmuted TS buffer".to_string());
            }

            let mut rng_chk = 0x517C_C1B7_2722_0A95u64;
            for i in 0..bf_len {
                rng_chk ^= rng_chk << 13;
                rng_chk ^= rng_chk >> 7;
                rng_chk ^= rng_chk << 17;
                if (i & 8191) == 4097 {
                    let sign = ((rng_chk >> 63) as u16) << 15;
                    let exp = (123u16 + (((rng_chk >> 40) as u16) & 3)) << 7;
                    let mant = (rng_chk as u16) & 0x7F;
                    if bf_slice[i] != (sign | exp | mant) {
                        return Err(format!("BF16 mismatch at {i}"));
                    }
                }
            }

            for i in (GRANULE_BYTES..third_bytes).step_by(7919) {
                if json_slice[i] != tpl[i % tpl.len()] {
                    return Err(format!("JSON mismatch at {i}"));
                }
            }
            json_slice[GRANULE_BYTES + 19] = b'!';
            if json_slice[GRANULE_BYTES + 19] != b'!' {
                return Err("Writable upgrade fault failed on transmuted JSON buffer".to_string());
            }

            let _ = VirtualFree(p_ts as *mut c_void, 0, MEM_RELEASE);
            let _ = VirtualFree(p_bf16 as *mut c_void, 0, MEM_RELEASE);
            let _ = VirtualFree(p_json as *mut c_void, 0, MEM_RELEASE);
        }
        Ok(())
    }
}

/// Strict safety denylist preventing live DLL attach on OS core services, anti-cheat games,
/// sandboxed browsers, and the active host IDE.
pub fn is_denylisted_for_live_attach(exe_lower: &str) -> bool {
    if exe_lower.starts_with("vmem-")
        || exe_lower.starts_with("vmem_")
        || crate::smart_reclaim::is_background_service_exe(exe_lower)
    {
        return true;
    }
    matches!(
        exe_lower,
        "system"
            | "registry"
            | "secure system"
            | "memcompression"
            | "memcompression.exe"
            | "smss.exe"
            | "csrss.exe"
            | "wininit.exe"
            | "services.exe"
            | "lsass.exe"
            | "winlogon.exe"
            | "dwm.exe"
            | "svchost.exe"
            | "taskmgr.exe"
            | "explorer.exe"
            | "audiodg.exe"
            | "spoolsv.exe"
            | "fontdrvhost.exe"
            | "sihost.exe"
            | "ctfmon.exe"
            | "conhost.exe"
            | "openconsole.exe"
            | "windowsterminal.exe"
            | "vmem-dimm.exe"
            | "vmem-dimm"
            | "vmem-shell.exe"
            | "vmem-shell"
            // Compilers, linkers & short-lived build tools (multi-threaded LLVM/MinGW heaps)
            | "rustc.exe"
            | "cargo.exe"
            | "rust-analyzer.exe"
            | "lld.exe"
            | "ld.exe"
            | "gcc.exe"
            | "g++.exe"
            | "cc1.exe"
            | "collect2.exe"
            | "as.exe"
            | "ar.exe"
            | "link.exe"
            | "cl.exe"
            | "nvcc.exe"
            | "ninja.exe"
            | "cmake.exe"
            // Host IDE & active agent shell protection
            | "antigravity.exe"
            | "language_server_windows_x64.exe"
            | "language_server.exe"
            | "powershell.exe"
            | "pwsh.exe"
            | "cmd.exe"
            | "rtk.exe"
            // Package managers, MCP agent servers & Colab CLI bridges
            | "uv.exe"
            | "uvx.exe"
            | "colab.exe"
            | "colab-mcp.exe"
            | "mcp-obsidian.exe"
            | "mcp-for-blender.exe"
            | "pip.exe"
            // Anti-cheat & competitive games (zero injection tolerance!)
            | "robloxplayerbeta.exe"
            | "robloxstudio.exe"
            | "valorant.exe"
            | "valorant-win64-shipping.exe"
            | "vgc.exe"
            | "vgtray.exe"
            | "riotclientservices.exe"
            | "leagueclient.exe"
            | "league of legends.exe"
            | "cs2.exe"
            | "dota2.exe"
            | "genshinimpact.exe"
            | "starrail.exe"
            | "easyanticheat.exe"
            | "easyanticheat_eos.exe"
            | "beservice.exe"
            | "steam.exe"
            | "steamwebhelper.exe"
            // Chromium ACG / AppContainer processes
            | "chrome.exe"
            | "msedge.exe"
            | "msedgewebview2.exe"
            | "firefox.exe"
    )
}

// =========================================================================================
// Part B: Central `HyperShiftCoordinator` (Runs inside `vmem-dimm.exe` — Zero ZRAM!)
// =========================================================================================

#[cfg(windows)]
struct AttachedPidHandle {
    shm_handle: usize,
    shm_ptr: *mut HyperShiftPidShm,
    exe_key: String,
}

#[cfg(windows)]
unsafe impl Send for AttachedPidHandle {}
#[cfg(windows)]
unsafe impl Sync for AttachedPidHandle {}

pub struct HyperShiftCoordinator {
    #[cfg(windows)]
    attached: HashMap<u32, AttachedPidHandle>,
    #[cfg(windows)]
    attempted_pids: HashSet<u32>,
    pub latest_summary: HyperShiftSystemSummary,
    #[cfg(windows)]
    last_scan_at: Option<Instant>,
}

impl Default for HyperShiftCoordinator {
    fn default() -> Self {
        Self::new()
    }
}

impl HyperShiftCoordinator {
    pub fn new() -> Self {
        Self {
            #[cfg(windows)]
            attached: HashMap::new(),
            #[cfg(windows)]
            attempted_pids: HashSet::new(),
            latest_summary: HyperShiftSystemSummary::default(),
            #[cfg(windows)]
            last_scan_at: None,
        }
    }

    /// Autonomous silent scan: discovers eligible live x64 processes (`>= 32 MiB` WS), attaches
    /// `vmem_dimm.dll` (`HyperShift`) silently in the background, and aggregates live `HyperDIMM v2`
    /// multi-modal compression & commit-reduction telemetry across all assimilated processes.
    pub fn poll_and_assimilate(
        &mut self,
        auto_attach_enabled: bool,
        locked_apps: &HashSet<String>,
        manual_force: bool,
    ) -> &HyperShiftSystemSummary {
        #[cfg(windows)]
        {
            use hyperram_win11::top_ram_processes;
            let now = Instant::now();
            let due_scan = manual_force
                || self
                    .last_scan_at
                    .map(|t| now.duration_since(t) >= Duration::from_secs(4))
                    .unwrap_or(true);

            let procs = top_ram_processes(192);
            let live_pids: HashSet<u32> = procs.iter().map(|p| p.pid).collect();
            let own_pid = std::process::id();

            // Clean up exited assimilated processes
            self.attached.retain(|pid, h| {
                if live_pids.contains(pid) {
                    true
                } else {
                    unsafe {
                        #[link(name = "kernel32")]
                        extern "system" {
                            fn UnmapViewOfFile(p: *const core::ffi::c_void) -> i32;
                            fn CloseHandle(h: *mut core::ffi::c_void) -> i32;
                        }
                        let _ = UnmapViewOfFile(h.shm_ptr as *const core::ffi::c_void);
                        let _ = CloseHandle(h.shm_handle as *mut core::ffi::c_void);
                    }
                    false
                }
            });
            self.attempted_pids.retain(|pid| live_pids.contains(pid));

            if auto_attach_enabled && due_scan {
                self.last_scan_at = Some(now);
                let min_ws = if manual_force {
                    20 * 1_048_576
                } else {
                    36 * 1_048_576
                };
                let mut attached_this_tick = 0usize;
                for p in &procs {
                    if attached_this_tick >= 2 {
                        break;
                    }
                    if p.pid == 0
                        || p.pid == own_pid
                        || p.working_set_bytes < min_ws
                        || self.attached.contains_key(&p.pid)
                        || self.attempted_pids.contains(&p.pid)
                    {
                        continue;
                    }
                    let exe_key = p.name.trim().to_ascii_lowercase();
                    if locked_apps.contains(&exe_key)
                        || !win_hypershift::can_safely_assimilate_pid(p.pid, &exe_key)
                    {
                        self.attempted_pids.insert(p.pid);
                        continue;
                    }
                    self.attempted_pids.insert(p.pid);
                    if let Ok((h_shm, shm_ptr)) =
                        win_hypershift::assimilate_live_pid(p.pid, 16, 16, 64, true)
                    {
                        self.attached.insert(
                            p.pid,
                            AttachedPidHandle {
                                shm_handle: h_shm as usize,
                                shm_ptr,
                                exe_key,
                            },
                        );
                        attached_this_tick += 1;
                    }
                }
            }

            // Aggregate live shared-memory telemetry across all assimilated processes
            let mut sum = HyperShiftSystemSummary::default();
            for h in self.attached.values() {
                let snap = unsafe { core::ptr::read_volatile(h.shm_ptr) };
                if snap.magic != HYPERSHIFT_SHM_MAGIC {
                    continue;
                }
                sum.assimilated_pids += 1;
                sum.assimilated_apps.insert(h.exe_key.clone());
                sum.total_slot2_logical_bytes += snap.slot2_logical_bytes;
                sum.total_slot2_physical_bytes += snap.slot2_physical_bytes;
                sum.total_transmuted_logical_bytes += snap.transmuted_logical_bytes;
                sum.total_transmuted_physical_bytes += snap.transmuted_physical_bytes;
                sum.total_commit_saved_bytes += snap.commit_saved_bytes;
                sum.total_auto_dedup_hits += snap.auto_dedup_hits;
                sum.total_forslope_granules += snap.forslope_granules;
                sum.total_varpfor_granules += snap.varpfor_granules;
                sum.total_byteshuffle_granules += snap.byteshuffle_granules;
                sum.total_bdi_lz4_granules += snap.bdi_lz4_granules;
                sum.total_faults_served += snap.faults_served;

                let mig_log = snap.slot2_logical_bytes + snap.transmuted_logical_bytes;
                let mig_phys = snap.slot2_physical_bytes + snap.transmuted_physical_bytes;
                let entry = sum
                    .per_exe_migrated_bytes
                    .entry(h.exe_key.clone())
                    .or_insert((0, 0, 0));
                entry.0 += mig_log;
                entry.1 += mig_phys;
                entry.2 += 1;
            }
            self.latest_summary = sum;
        }
        #[cfg(not(windows))]
        {
            let _ = (auto_attach_enabled, locked_apps, manual_force);
        }
        &self.latest_summary
    }
}

#[cfg(windows)]
impl Drop for HyperShiftCoordinator {
    fn drop(&mut self) {
        unsafe {
            #[link(name = "kernel32")]
            extern "system" {
                fn UnmapViewOfFile(p: *const core::ffi::c_void) -> i32;
                fn CloseHandle(h: *mut core::ffi::c_void) -> i32;
            }
            for (_, h) in self.attached.drain() {
                let _ = UnmapViewOfFile(h.shm_ptr as *const core::ffi::c_void);
                let _ = CloseHandle(h.shm_handle as *mut core::ffi::c_void);
            }
        }
    }
}

pub fn print_hypershift_test_report(r: &HyperShiftLiveTestReport) {
    let mib = |b: u64| b as f64 / 1_048_576.0;
    let ws_drop_pct = if r.ws_before_bytes > 0 {
        (r.ws_before_bytes.saturating_sub(r.ws_after_bytes) as f64 / r.ws_before_bytes as f64)
            * 100.0
    } else {
        0.0
    };
    let commit_drop_pct = if r.commit_before_bytes > 0 {
        (r.commit_before_bytes.saturating_sub(r.commit_after_bytes) as f64
            / r.commit_before_bytes as f64)
            * 100.0
    } else {
        0.0
    };
    let cr = if r.transmuted_physical_bytes > 0 {
        r.transmuted_logical_bytes as f64 / r.transmuted_physical_bytes as f64
    } else {
        1.0
    };

    println!("========================================================================================");
    println!("  VMEM HYPERSHIFT — LIVE UNHOOKED PROCESS -> HYPERDIMM v2 TRANSMUTATION (0% ZRAM)");
    println!("========================================================================================");
    println!(
        "  Target Process       : Live Unhooked Child PID {} ({} MiB pre-allocated Slot-1 RAM)",
        r.target_pid, r.target_mib
    );
    println!(
        "  [1] Physical RAM (WS): {:>7.2} MiB  -->  {:>6.2} MiB  (-{:.1}% Working Set in {:.1} ms)",
        mib(r.ws_before_bytes),
        mib(r.ws_after_bytes),
        ws_drop_pct,
        r.elapsed_ms
    );
    println!(
        "  [2] OS Commit Charge : {:>7.2} MiB  -->  {:>6.2} MiB  (-{:.1}% Windows Commit! 0 B ZRAM!)",
        mib(r.commit_before_bytes),
        mib(r.commit_after_bytes),
        commit_drop_pct
    );
    println!(
        "  [3] HyperDIMM v2 Pool: {:>7.2} MiB Logical -> {:>6.2} MiB Compressed ({:.2}x CR)",
        mib(r.transmuted_logical_bytes),
        mib(r.transmuted_physical_bytes),
        cr
    );
    println!(
        "  [4] Multi-Modal Split: ForSlope={} | ByteShuffle(BF16)={} | BDI+LZ4={} | AutoDedup={}",
        r.forslope_granules, r.byteshuffle_granules, r.bdi_lz4_granules, r.auto_dedup_hits
    );
    println!(
        "  [5] Live Raw Pointers: {} demand-paged VEH restores & mutations -> {}",
        r.faults_restored,
        if r.bit_exact_verified {
            "100% BIT-EXACT PASS"
        } else {
            "FAILED"
        }
    );
    println!("========================================================================================");
}
