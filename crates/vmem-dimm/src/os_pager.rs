// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Cross-Platform Hardware Demand-Paging Subsystem (`Windows x86_64` `VEH` + `VirtualAlloc`;
//! `Linux/Unix x86_64` chained `sigaction(SIGSEGV)` + `mmap`/`mprotect`/`madvise`).
//!
//! Reserves contiguous multi-gigabyte virtual address ranges with `0 B` physical RAM committed,
//! intercepts hardware page faults transparently on raw `*mut u8` / `*const u8` dereferences,
//! tracks hardware clean (`READONLY`) vs. dirty (`READWRITE`) granules in CPU PTEs, and returns
//! physical frames immediately to the OS on eviction (`MEM_DECOMMIT` / `MADV_DONTNEED`).

#[cfg(not(any(windows, unix)))]
compile_error!("vmem_dimm requires Windows or Unix targets.");

use core::cell::Cell;
use core::ffi::c_void;
use core::ptr::null_mut;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Once;

/// Hardware allocation & demand-paging macro-granule (`64 KiB` = `16 x 4 KiB` pages = `16,384 x u32`).
/// Matches Win32 `dwAllocationGranularity` (`65,536 B`) and `16 x 1024`-element `VarWidthPfor` blocks.
pub const GRANULE_SHIFT: usize = 16;
pub const GRANULE_BYTES: usize = 1 << GRANULE_SHIFT; // 65,536 bytes

/// Maximum simultaneously active `HyperDimm` instances registered in the process-wide fault table.
const MAX_REGISTERED_DIMMS: usize = 64;

/// Callback invoked by the OS hardware fault trap when an instruction reads or writes `fault_addr`
/// inside `[base, end)`. `is_write_hint` is `Some(true/false)` when provided by the OS trap record
/// (Win32 `VEH`), or `None` when inferred seamlessly via the `Unmapped -> Clean(RO) -> Dirty(RW)` PTE machine.
pub type FaultCallback = fn(ctx: *const c_void, fault_addr: usize, is_write_hint: Option<bool>) -> bool;

#[derive(Clone, Copy)]
struct RegistrySlot {
    base: usize,
    end: usize,
    ctx: usize,
    cb: Option<FaultCallback>,
}

impl RegistrySlot {
    const EMPTY: Self = Self {
        base: 0,
        end: 0,
        ctx: 0,
        cb: None,
    };
}

/// Callback invoked for parasitically transmuted pre-existing process VMAs (`HyperShift`).
pub type ParasiticFaultCallback = fn(fault_addr: usize, is_write_hint: Option<bool>) -> bool;

static REGISTRY_LOCK: AtomicBool = AtomicBool::new(false);
static REGISTRY_COUNT: AtomicUsize = AtomicUsize::new(0);
static PARASITIC_FAULT_CB: AtomicUsize = AtomicUsize::new(0);
static mut REGISTRY_SLOTS: [RegistrySlot; MAX_REGISTERED_DIMMS] =
    [RegistrySlot::EMPTY; MAX_REGISTERED_DIMMS];
static HANDLER_INIT: Once = Once::new();

thread_local! {
    static FAULT_DEPTH: Cell<u32> = const { Cell::new(0) };
}

/// RAII thread-local re-entrancy guard ensuring `HyperDimmGlobalAlloc` never recurses into
/// `HyperDimm` while servicing a hardware page fault or holding an internal arena lock.
pub struct FaultHandlerScope;

impl FaultHandlerScope {
    #[inline]
    pub fn enter() -> Self {
        FAULT_DEPTH.with(|d| d.set(d.get().saturating_add(1)));
        Self
    }
}

impl Drop for FaultHandlerScope {
    #[inline]
    fn drop(&mut self) {
        FAULT_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

/// Returns `true` if the current thread is currently inside a `HyperDimm` fault/internal scope.
#[inline]
pub fn is_in_dimm_internal_scope() -> bool {
    FAULT_DEPTH.with(|d| d.get() > 0)
}

#[inline]
fn lock_registry() {
    while REGISTRY_LOCK
        .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        core::hint::spin_loop();
    }
}

#[inline]
fn unlock_registry() {
    REGISTRY_LOCK.store(false, Ordering::Release);
}

/// Registers an arena range `[base, end)` in the lock-free/spin-guarded fault dispatch table.
pub fn register_arena(
    base: usize,
    end: usize,
    ctx: *const c_void,
    cb: FaultCallback,
) -> Result<usize, String> {
    install_global_fault_handler();
    let _scope = FaultHandlerScope::enter();
    lock_registry();
    let mut chosen = None;
    // SAFETY: Protected by `REGISTRY_LOCK`.
    unsafe {
        let slots = &mut *core::ptr::addr_of_mut!(REGISTRY_SLOTS);
        for (idx, slot) in slots.iter_mut().enumerate() {
            if slot.cb.is_none() {
                *slot = RegistrySlot {
                    base,
                    end,
                    ctx: ctx as usize,
                    cb: Some(cb),
                };
                REGISTRY_COUNT.fetch_add(1, Ordering::Release);
                chosen = Some(idx);
                break;
            }
        }
    }
    unlock_registry();
    chosen.ok_or_else(|| {
        format!("HyperDIMM registry full (max {MAX_REGISTERED_DIMMS} active instances per process)")
    })
}

/// Unregisters a previously registered arena slot before releasing its virtual address space.
pub fn unregister_arena(slot_idx: usize, expected_base: usize) {
    if slot_idx >= MAX_REGISTERED_DIMMS {
        return;
    }
    let _scope = FaultHandlerScope::enter();
    lock_registry();
    // SAFETY: Protected by `REGISTRY_LOCK`.
    unsafe {
        let slots = &mut *core::ptr::addr_of_mut!(REGISTRY_SLOTS);
        if slots[slot_idx].base == expected_base && slots[slot_idx].cb.is_some() {
            slots[slot_idx] = RegistrySlot::EMPTY;
            REGISTRY_COUNT.fetch_sub(1, Ordering::Release);
        }
    }
    unlock_registry();
}

/// Installs an in-process parasitic VMA fault handler (`HyperShift`) invoked whenever a hardware
/// fault occurs outside dedicated `HyperDimm` arenas.
pub fn register_parasitic_fault_handler(cb: ParasiticFaultCallback) {
    install_global_fault_handler();
    PARASITIC_FAULT_CB.store(cb as usize, Ordering::Release);
}

/// Dispatches `fault_addr` to the owning `HyperDimm` callback if it falls within a registered arena,
/// or to the `HyperShift` parasitic VMA overlay handler if active.
#[inline]
fn dispatch_hardware_fault(fault_addr: usize, is_write_hint: Option<bool>) -> bool {
    let has_arenas = REGISTRY_COUNT.load(Ordering::Acquire) > 0;
    let parasitic_ptr = PARASITIC_FAULT_CB.load(Ordering::Acquire);
    if (!has_arenas && parasitic_ptr == 0) || fault_addr == 0 {
        return false;
    }
    // Re-entrant fault inside our own handler indicates a genuine bug; refuse recursion cleanly.
    if is_in_dimm_internal_scope() {
        return false;
    }

    let mut matched: Option<(usize, FaultCallback)> = None;
    if has_arenas {
        lock_registry();
        // SAFETY: Read under `REGISTRY_LOCK`; copied out before invoking callback so multiple arenas
        // never block behind `REGISTRY_LOCK` during decompression.
        unsafe {
            let slots = &*core::ptr::addr_of!(REGISTRY_SLOTS);
            for slot in slots.iter() {
                if let Some(cb) = slot.cb {
                    if fault_addr >= slot.base && fault_addr < slot.end {
                        matched = Some((slot.ctx, cb));
                        break;
                    }
                }
            }
        }
        unlock_registry();
    }

    if let Some((ctx_usize, cb)) = matched {
        let _scope = FaultHandlerScope::enter();
        cb(ctx_usize as *const c_void, fault_addr, is_write_hint)
    } else if parasitic_ptr != 0 {
        let _scope = FaultHandlerScope::enter();
        // SAFETY: `parasitic_ptr` was stored from a valid `ParasiticFaultCallback` fn pointer.
        let pcb: ParasiticFaultCallback = unsafe { core::mem::transmute(parasitic_ptr) };
        pcb(fault_addr, is_write_hint)
    } else {
        false
    }
}

/// Lookup helper returning `(arena_ctx, arena_base, arena_end)` if `[ptr, ptr + len)` lies completely
/// inside a single registered `HyperDimm` arena.
pub fn lookup_owning_arena(ptr: usize, len: usize) -> Option<(*const c_void, usize, usize)> {
    if REGISTRY_COUNT.load(Ordering::Acquire) == 0 || ptr == 0 {
        return None;
    }
    let end = ptr.checked_add(len)?;
    let mut found = None;
    lock_registry();
    // SAFETY: Read under `REGISTRY_LOCK`.
    unsafe {
        let slots = &*core::ptr::addr_of!(REGISTRY_SLOTS);
        for slot in slots.iter() {
            if slot.cb.is_some() && ptr >= slot.base && end <= slot.end {
                found = Some((slot.ctx as *const c_void, slot.base, slot.end));
                break;
            }
        }
    }
    unlock_registry();
    found
}

// =========================================================================================
// Windows x86_64 Implementation (`VirtualAlloc` + `AddVectoredExceptionHandler`)
// =========================================================================================

#[cfg(windows)]
mod imp {
    use super::{c_void, dispatch_hardware_fault, null_mut, HANDLER_INIT};

    const MEM_COMMIT: u32 = 0x0000_1000;
    const MEM_RESERVE: u32 = 0x0000_2000;
    const MEM_DECOMMIT: u32 = 0x0000_4000;
    const MEM_RELEASE: u32 = 0x0000_8000;

    const PAGE_NOACCESS: u32 = 0x01;
    const PAGE_READONLY: u32 = 0x02;
    const PAGE_READWRITE: u32 = 0x04;

    const EXCEPTION_ACCESS_VIOLATION: u32 = 0xC000_0005;
    const EXCEPTION_CONTINUE_EXECUTION: i32 = -1;
    const EXCEPTION_CONTINUE_SEARCH: i32 = 0;

    #[repr(C)]
    struct ExceptionRecord {
        exception_code: u32,
        exception_flags: u32,
        exception_record: *mut ExceptionRecord,
        exception_address: *mut c_void,
        number_parameters: u32,
        exception_information: [usize; 15],
    }

    #[repr(C)]
    struct ExceptionPointers {
        exception_record: *mut ExceptionRecord,
        context_record: *mut c_void,
    }

    type VectoredHandler = unsafe extern "system" fn(*mut ExceptionPointers) -> i32;

    #[link(name = "kernel32")]
    extern "system" {
        fn VirtualAlloc(
            lp_address: *mut c_void,
            dw_size: usize,
            fl_allocation_type: u32,
            fl_protect: u32,
        ) -> *mut c_void;
        fn VirtualProtect(
            lp_address: *mut c_void,
            dw_size: usize,
            fl_new_protect: u32,
            lpfl_old_protect: *mut u32,
        ) -> i32;
        fn VirtualFree(lp_address: *mut c_void, dw_size: usize, dw_free_type: u32) -> i32;
        fn AddVectoredExceptionHandler(first: u32, handler: VectoredHandler) -> *mut c_void;
        fn GetLastError() -> u32;
    }

    unsafe extern "system" fn dimm_veh_handler(info: *mut ExceptionPointers) -> i32 {
        if info.is_null() {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let rec_ptr = (*info).exception_record;
        if rec_ptr.is_null() {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let rec = &*rec_ptr;
        if rec.exception_code != EXCEPTION_ACCESS_VIOLATION || rec.number_parameters < 2 {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let access_code = rec.exception_information[0];
        // Only handle data Read (0) and Write (1) faults; never intercept DEP execute (8) faults.
        if access_code != 0 && access_code != 1 {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let fault_addr = rec.exception_information[1];
        if dispatch_hardware_fault(fault_addr, Some(access_code == 1)) {
            EXCEPTION_CONTINUE_EXECUTION
        } else {
            EXCEPTION_CONTINUE_SEARCH
        }
    }

    pub fn install_global_fault_handler() {
        HANDLER_INIT.call_once(|| {
            // SAFETY: Registers process-wide first-chance VEH for `HyperDimm` reserved ranges.
            unsafe {
                let handle = AddVectoredExceptionHandler(1, dimm_veh_handler);
                assert!(
                    !handle.is_null(),
                    "AddVectoredExceptionHandler failed (Win32 error {})",
                    GetLastError()
                );
            }
        });
    }

    pub fn os_reserve_region(bytes: usize) -> Result<*mut u8, String> {
        // SAFETY: Reserves uncommitted virtual address space (`0 B` physical RAM / commit).
        let ptr = unsafe { VirtualAlloc(null_mut(), bytes, MEM_RESERVE, PAGE_NOACCESS) };
        if ptr.is_null() {
            let err = unsafe { GetLastError() };
            Err(format!(
                "VirtualAlloc(MEM_RESERVE, {bytes} B) failed with Win32 error {err}"
            ))
        } else {
            Ok(ptr as *mut u8)
        }
    }

    pub unsafe fn os_release_region(base: *mut u8, _bytes: usize) {
        let _ = VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
    }

    pub unsafe fn os_commit_rw(granule_addr: *mut u8, bytes: usize) -> Result<(), String> {
        let p = VirtualAlloc(
            granule_addr as *mut c_void,
            bytes,
            MEM_COMMIT,
            PAGE_READWRITE,
        );
        if p.is_null() {
            Err(format!(
                "VirtualAlloc(MEM_COMMIT, {bytes} B) failed with Win32 error {}",
                GetLastError()
            ))
        } else {
            Ok(())
        }
    }

    pub unsafe fn os_protect_ro(granule_addr: *mut u8, bytes: usize) -> Result<(), String> {
        let mut old = 0u32;
        let ok = VirtualProtect(granule_addr as *mut c_void, bytes, PAGE_READONLY, &mut old);
        if ok == 0 {
            Err(format!(
                "VirtualProtect(PAGE_READONLY) failed with Win32 error {}",
                GetLastError()
            ))
        } else {
            Ok(())
        }
    }

    pub unsafe fn os_protect_rw(granule_addr: *mut u8, bytes: usize) -> Result<(), String> {
        let mut old = 0u32;
        let ok = VirtualProtect(granule_addr as *mut c_void, bytes, PAGE_READWRITE, &mut old);
        if ok == 0 {
            Err(format!(
                "VirtualProtect(PAGE_READWRITE) failed with Win32 error {}",
                GetLastError()
            ))
        } else {
            Ok(())
        }
    }

    pub unsafe fn os_decommit(granule_addr: *mut u8, bytes: usize) {
        let _ = VirtualFree(granule_addr as *mut c_void, bytes, MEM_DECOMMIT);
    }

    pub unsafe fn os_publish_granule_atomic<T, F>(
        granule_addr: *mut u8,
        writable: bool,
        fill: F,
    ) -> Result<T, String>
    where
        F: FnOnce(&mut [u8; super::GRANULE_BYTES]) -> Result<T, String>,
    {
        let bytes = super::GRANULE_BYTES;
        os_commit_rw(granule_addr, bytes)?;
        let dst = &mut *(granule_addr as *mut [u8; super::GRANULE_BYTES]);
        let out = match fill(dst) {
            Ok(v) => v,
            Err(e) => {
                os_decommit(granule_addr, bytes);
                return Err(e);
            }
        };
        if !writable {
            if let Err(e) = os_protect_ro(granule_addr, bytes) {
                os_decommit(granule_addr, bytes);
                return Err(e);
            }
        }
        Ok(out)
    }
}

// =========================================================================================
// Linux / Unix x86_64 Implementation (`mmap` + `mprotect` + `madvise` + `sigaction(SIGSEGV)`)
// =========================================================================================

#[cfg(unix)]
mod imp {
    use super::{c_void, dispatch_hardware_fault, null_mut, HANDLER_INIT};
    use core::mem::zeroed;

    const PROT_NONE: i32 = 0x0;
    const PROT_READ: i32 = 0x1;
    const PROT_WRITE: i32 = 0x2;
    const MAP_PRIVATE: i32 = 0x02;
    const MAP_ANONYMOUS: i32 = 0x20;
    const MADV_DONTNEED: i32 = 4;
    #[cfg(target_os = "linux")]
    const MREMAP_MAYMOVE: i32 = 1;
    #[cfg(target_os = "linux")]
    const MREMAP_FIXED: i32 = 2;

    const SIGSEGV: i32 = 11;
    const SA_SIGINFO: i32 = 0x0000_0004;
    const SIG_DFL: usize = 0;
    const SIG_IGN: usize = 1;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SigSet {
        val: [u64; 16],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SigAction {
        sa_sigaction: usize,
        sa_mask: SigSet,
        sa_flags: i32,
        sa_restorer: Option<unsafe extern "C" fn()>,
    }

    /// Prefix of POSIX/Linux 64-bit `siginfo_t` exposing `si_addr` at canonical byte offset 16.
    #[repr(C)]
    struct SigInfoPrefix {
        si_signo: i32,
        si_errno: i32,
        si_code: i32,
        _pad0: i32,
        si_addr: *mut c_void,
    }

    extern "C" {
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
        fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
        #[cfg(target_os = "linux")]
        fn mremap(
            old_address: *mut c_void,
            old_size: usize,
            new_size: usize,
            flags: i32,
            ...
        ) -> *mut c_void;
        fn sigemptyset(set: *mut SigSet) -> i32;
        fn sigaction(signum: i32, act: *const SigAction, oldact: *mut SigAction) -> i32;
    }

    static mut PREV_SIGSEGV: SigAction = SigAction {
        sa_sigaction: 0,
        sa_mask: SigSet { val: [0; 16] },
        sa_flags: 0,
        sa_restorer: None,
    };

    unsafe extern "C" fn dimm_sigsegv_handler(
        signum: i32,
        info: *mut SigInfoPrefix,
        ucontext: *mut c_void,
    ) {
        if !info.is_null() {
            let fault_addr = (*info).si_addr as usize;
            if dispatch_hardware_fault(fault_addr, None) {
                return;
            }
        }
        // Not a `HyperDimm` address: chain to Rust's previous handler (e.g. stack-overflow guard).
        let prev = *core::ptr::addr_of!(PREV_SIGSEGV);
        if prev.sa_sigaction != SIG_DFL && prev.sa_sigaction != SIG_IGN {
            if (prev.sa_flags & SA_SIGINFO) != 0 {
                let f: unsafe extern "C" fn(i32, *mut SigInfoPrefix, *mut c_void) =
                    core::mem::transmute(prev.sa_sigaction);
                f(signum, info, ucontext);
                return;
            } else {
                let f: unsafe extern "C" fn(i32) = core::mem::transmute(prev.sa_sigaction);
                f(signum);
                return;
            }
        }
        // Restore default SIGSEGV disposition so the kernel delivers a genuine crash signal.
        let mut dfl: SigAction = zeroed();
        dfl.sa_sigaction = SIG_DFL;
        let _ = sigemptyset(&mut dfl.sa_mask);
        let _ = sigaction(SIGSEGV, &dfl, null_mut());
    }

    pub fn install_global_fault_handler() {
        HANDLER_INIT.call_once(|| {
            // SAFETY: Installs chained `SA_SIGINFO` SIGSEGV handler running on the faulting thread's
            // normal 2-8 MiB stack (avoiding Rust's 8 KiB `SA_ONSTACK` sigaltstack overflow during SIMD decode).
            unsafe {
                let mut act: SigAction = zeroed();
                act.sa_sigaction = dimm_sigsegv_handler as *const () as usize;
                let _ = sigemptyset(&mut act.sa_mask);
                act.sa_flags = SA_SIGINFO;
                let rc = sigaction(SIGSEGV, &act, core::ptr::addr_of_mut!(PREV_SIGSEGV));
                assert_eq!(rc, 0, "sigaction(SIGSEGV) registration failed");
            }
        });
    }

    pub fn os_reserve_region(bytes: usize) -> Result<*mut u8, String> {
        let map_failed = (-1isize) as *mut c_void;
        let map_bytes = (bytes + 4095) & !4095;
        let over = map_bytes
            .checked_add(super::GRANULE_BYTES)
            .ok_or_else(|| "mmap size overflow".to_string())?;
        // SAFETY: Over-reserves by 64 KiB and unmaps unaligned head/tail so `base_ptr` is strictly
        // 65,536-byte aligned (`posix_memalign` / `aligned_alloc` compatible up to 64 KiB!).
        let raw = unsafe {
            mmap(
                null_mut(),
                over,
                PROT_NONE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if raw == map_failed || raw.is_null() {
            return Err(format!("mmap(PROT_NONE, {bytes} B) failed"));
        }
        let raw_u = raw as usize;
        let aligned_u = (raw_u + (super::GRANULE_BYTES - 1)) & !(super::GRANULE_BYTES - 1);
        let head = aligned_u - raw_u;
        let tail = super::GRANULE_BYTES - head;
        unsafe {
            if head > 0 {
                let _ = munmap(raw, head);
            }
            if tail > 0 {
                let _ = munmap((aligned_u + map_bytes) as *mut c_void, tail);
            }
        }
        Ok(aligned_u as *mut u8)
    }

    pub unsafe fn os_release_region(base: *mut u8, bytes: usize) {
        let map_bytes = (bytes + 4095) & !4095;
        let _ = munmap(base as *mut c_void, map_bytes);
    }

    pub unsafe fn os_commit_rw(granule_addr: *mut u8, bytes: usize) -> Result<(), String> {
        let rc = mprotect(granule_addr as *mut c_void, bytes, PROT_READ | PROT_WRITE);
        if rc != 0 {
            Err(format!("mprotect(PROT_READ|PROT_WRITE, {bytes} B) failed"))
        } else {
            Ok(())
        }
    }

    pub unsafe fn os_protect_ro(granule_addr: *mut u8, bytes: usize) -> Result<(), String> {
        let rc = mprotect(granule_addr as *mut c_void, bytes, PROT_READ);
        if rc != 0 {
            Err("mprotect(PROT_READ) failed".to_string())
        } else {
            Ok(())
        }
    }

    pub unsafe fn os_protect_rw(granule_addr: *mut u8, bytes: usize) -> Result<(), String> {
        let rc = mprotect(granule_addr as *mut c_void, bytes, PROT_READ | PROT_WRITE);
        if rc != 0 {
            Err("mprotect(PROT_READ|PROT_WRITE) failed".to_string())
        } else {
            Ok(())
        }
    }

    pub unsafe fn os_decommit(granule_addr: *mut u8, bytes: usize) {
        let _ = mprotect(granule_addr as *mut c_void, bytes, PROT_NONE);
        let _ = madvise(granule_addr as *mut c_void, bytes, MADV_DONTNEED);
    }

    #[cfg(target_os = "linux")]
    pub unsafe fn os_publish_granule_atomic<T, F>(
        granule_addr: *mut u8,
        writable: bool,
        fill: F,
    ) -> Result<T, String>
    where
        F: FnOnce(&mut [u8; super::GRANULE_BYTES]) -> Result<T, String>,
    {
        let bytes = super::GRANULE_BYTES;
        let map_failed = (-1isize) as *mut c_void;
        let stage = mmap(
            null_mut(),
            bytes,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS,
            -1,
            0,
        );
        if stage == map_failed || stage.is_null() {
            return Err(format!("mmap(stage, {bytes} B) failed"));
        }
        let dst = &mut *(stage as *mut [u8; super::GRANULE_BYTES]);
        let out = match fill(dst) {
            Ok(v) => v,
            Err(e) => {
                let _ = munmap(stage, bytes);
                return Err(e);
            }
        };
        if !writable && mprotect(stage, bytes, PROT_READ) != 0 {
            let _ = munmap(stage, bytes);
            return Err("mprotect(stage, PROT_READ) failed".to_string());
        }
        let moved = mremap(
            stage,
            bytes,
            bytes,
            MREMAP_MAYMOVE | MREMAP_FIXED,
            granule_addr as *mut c_void,
        );
        if moved == map_failed || moved != granule_addr as *mut c_void {
            let _ = munmap(stage, bytes);
            return Err("mremap(MREMAP_FIXED) atomic granule publish failed".to_string());
        }
        Ok(out)
    }

    #[cfg(not(target_os = "linux"))]
    pub unsafe fn os_publish_granule_atomic<T, F>(
        granule_addr: *mut u8,
        writable: bool,
        fill: F,
    ) -> Result<T, String>
    where
        F: FnOnce(&mut [u8; super::GRANULE_BYTES]) -> Result<T, String>,
    {
        let bytes = super::GRANULE_BYTES;
        os_commit_rw(granule_addr, bytes)?;
        let dst = &mut *(granule_addr as *mut [u8; super::GRANULE_BYTES]);
        let out = match fill(dst) {
            Ok(v) => v,
            Err(e) => {
                os_decommit(granule_addr, bytes);
                return Err(e);
            }
        };
        if !writable {
            if let Err(e) = os_protect_ro(granule_addr, bytes) {
                os_decommit(granule_addr, bytes);
                return Err(e);
            }
        }
        Ok(out)
    }
}

pub use imp::{
    install_global_fault_handler, os_commit_rw, os_decommit, os_protect_ro, os_protect_rw,
    os_publish_granule_atomic, os_release_region, os_reserve_region,
};

/// Result of benchmarking Linux kernel `userfaultfd` (`UFFDIO_COPY` / `UFFDIO_ZEROPAGE`) zero-signal-frame demand paging.
#[derive(Debug, Clone, Default)]
pub struct LinuxUffdBenchReport {
    pub supported: bool,
    pub total_pages: usize,
    pub zero_pages_resolved: usize,
    pub copy_pages_resolved: usize,
    pub avg_fault_ns: f64,
    pub logical_throughput_mbs: f64,
    pub note: String,
}

#[cfg(target_os = "linux")]
mod linux_uffd {
    use super::LinuxUffdBenchReport;
    use core::ffi::c_void;
    use core::ptr::null_mut;
    use std::time::Instant;

    const SYS_USERFAULTFD: i64 = 323;
    const O_CLOEXEC: i32 = 0x0008_0000;
    const UFFD_USER_MODE_ONLY: i32 = 1;

    const PROT_READ: i32 = 0x1;
    const PROT_WRITE: i32 = 0x2;
    const MAP_PRIVATE: i32 = 0x02;
    const MAP_ANONYMOUS: i32 = 0x20;

    const UFFD_API: u64 = 0xAA;
    const UFFDIO_API: u64 = 0xC018_AA3F;
    const UFFDIO_REGISTER: u64 = 0xC020_AA00;
    const UFFDIO_UNREGISTER: u64 = 0x8010_AA01;
    const UFFDIO_COPY: u64 = 0xC028_AA03;
    const UFFDIO_ZEROPAGE: u64 = 0xC020_AA04;
    const UFFDIO_REGISTER_MODE_MISSING: u64 = 1;
    const UFFD_EVENT_PAGEFAULT: u8 = 0x12;

    #[repr(C)]
    struct UffdioApi {
        api: u64,
        features: u64,
        ioctls: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct UffdioRange {
        start: u64,
        len: u64,
    }

    #[repr(C)]
    struct UffdioRegister {
        range: UffdioRange,
        mode: u64,
        ioctls: u64,
    }

    #[repr(C)]
    struct UffdioCopy {
        dst: u64,
        src: u64,
        len: u64,
        mode: u64,
        copy: i64,
    }

    #[repr(C)]
    struct UffdioZeroPage {
        range: UffdioRange,
        mode: u64,
        zeropage: i64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct UffdMsg {
        event: u8,
        reserved1: u8,
        reserved2: u16,
        reserved3: u32,
        arg_flags: u64,
        arg_address: u64,
        arg_ptid: u64,
    }

    extern "C" {
        fn syscall(num: i64, ...) -> isize;
        fn ioctl(fd: i32, req: u64, ...) -> i32;
        fn read(fd: i32, buf: *mut c_void, count: usize) -> isize;
        fn close(fd: i32) -> i32;
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
    }

    pub fn bench_uffd(num_pages: usize) -> LinuxUffdBenchReport {
        let pages = num_pages.clamp(16, 65_536);
        let total_bytes = pages * 4096;
        unsafe {
            let mut uffd = syscall(SYS_USERFAULTFD, O_CLOEXEC | UFFD_USER_MODE_ONLY) as i32;
            if uffd < 0 {
                uffd = syscall(SYS_USERFAULTFD, O_CLOEXEC) as i32;
            }
            if uffd < 0 {
                return LinuxUffdBenchReport {
                    supported: false,
                    total_pages: pages,
                    note: "userfaultfd restricted by sysctl vm.unprivileged_userfaultfd=0 (using fast SIGSEGV engine)".to_string(),
                    ..LinuxUffdBenchReport::default()
                };
            }

            let mut api = UffdioApi {
                api: UFFD_API,
                features: 0,
                ioctls: 0,
            };
            if ioctl(uffd, UFFDIO_API, &mut api as *mut UffdioApi) != 0 {
                let _ = close(uffd);
                return LinuxUffdBenchReport {
                    supported: false,
                    total_pages: pages,
                    note: "UFFDIO_API handshake failed".to_string(),
                    ..LinuxUffdBenchReport::default()
                };
            }

            let map_failed = (-1isize) as *mut c_void;
            let region = mmap(
                null_mut(),
                total_bytes,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            );
            if region.is_null() || region == map_failed {
                let _ = close(uffd);
                return LinuxUffdBenchReport {
                    supported: false,
                    total_pages: pages,
                    note: "mmap failed for uffd arena".to_string(),
                    ..LinuxUffdBenchReport::default()
                };
            }
            let base_addr = region as u64;
            let mut reg = UffdioRegister {
                range: UffdioRange {
                    start: base_addr,
                    len: total_bytes as u64,
                },
                mode: UFFDIO_REGISTER_MODE_MISSING,
                ioctls: 0,
            };
            if ioctl(uffd, UFFDIO_REGISTER, &mut reg as *mut UffdioRegister) != 0 {
                let _ = munmap(region, total_bytes);
                let _ = close(uffd);
                return LinuxUffdBenchReport {
                    supported: false,
                    total_pages: pages,
                    note: "UFFDIO_REGISTER failed".to_string(),
                    ..LinuxUffdBenchReport::default()
                };
            }

            let pager_handle = std::thread::spawn(move || -> (usize, usize) {
                let mut zero_cnt = 0usize;
                let mut copy_cnt = 0usize;
                let mut src_page = [0u8; 4096];
                while zero_cnt + copy_cnt < pages {
                    let mut msg = UffdMsg {
                        event: 0,
                        reserved1: 0,
                        reserved2: 0,
                        reserved3: 0,
                        arg_flags: 0,
                        arg_address: 0,
                        arg_ptid: 0,
                    };
                    let n = read(
                        uffd,
                        (&mut msg as *mut UffdMsg) as *mut c_void,
                        core::mem::size_of::<UffdMsg>(),
                    );
                    if n != core::mem::size_of::<UffdMsg>() as isize {
                        break;
                    }
                    if msg.event != UFFD_EVENT_PAGEFAULT {
                        continue;
                    }
                    let page_addr = msg.arg_address & !4095u64;
                    let p_idx = ((page_addr - base_addr) / 4096) as usize;
                    if (p_idx & 1) == 0 {
                        let mut zp = UffdioZeroPage {
                            range: UffdioRange {
                                start: page_addr,
                                len: 4096,
                            },
                            mode: 0,
                            zeropage: 0,
                        };
                        if ioctl(uffd, UFFDIO_ZEROPAGE, &mut zp as *mut UffdioZeroPage) != 0 {
                            break;
                        }
                        zero_cnt += 1;
                    } else {
                        let pat = (0x564D_0000u32 | (p_idx as u32)).to_le_bytes();
                        for chunk in src_page.chunks_exact_mut(4) {
                            chunk.copy_from_slice(&pat);
                        }
                        let mut cp = UffdioCopy {
                            dst: page_addr,
                            src: src_page.as_ptr() as u64,
                            len: 4096,
                            mode: 0,
                            copy: 0,
                        };
                        if ioctl(uffd, UFFDIO_COPY, &mut cp as *mut UffdioCopy) != 0 {
                            break;
                        }
                        copy_cnt += 1;
                    }
                }
                (zero_cnt, copy_cnt)
            });

            let t0 = Instant::now();
            let base_u32 = region as *const u32;
            let mut ok = true;
            for p_idx in 0..pages {
                let val = core::ptr::read_volatile(base_u32.add(p_idx * 1024));
                let expected = if (p_idx & 1) == 0 {
                    0u32
                } else {
                    0x564D_0000u32 | (p_idx as u32)
                };
                if val != expected {
                    ok = false;
                    break;
                }
            }
            let elapsed = t0.elapsed().as_secs_f64().max(1e-9);

            let mut unreg = UffdioRange {
                start: base_addr,
                len: total_bytes as u64,
            };
            let _ = ioctl(uffd, UFFDIO_UNREGISTER, &mut unreg as *mut UffdioRange);
            let _ = close(uffd);
            let (z_cnt, c_cnt) = pager_handle.join().unwrap_or((0, 0));
            let _ = munmap(region, total_bytes);

            LinuxUffdBenchReport {
                supported: ok && (z_cnt + c_cnt == pages),
                total_pages: pages,
                zero_pages_resolved: z_cnt,
                copy_pages_resolved: c_cnt,
                avg_fault_ns: (elapsed * 1e9) / (pages as f64),
                logical_throughput_mbs: (total_bytes as f64 / 1_048_576.0) / elapsed,
                note: if ok {
                    "Kernel userfaultfd (UFFDIO_ZEROPAGE + UFFDIO_COPY) bit-exact PASS".to_string()
                } else {
                    "userfaultfd payload mismatch".to_string()
                },
            }
        }
    }
}

/// Benchmarks Linux kernel `userfaultfd` (`UFFDIO_ZEROPAGE` + `UFFDIO_COPY`) across `num_pages` 4 KiB pages.
pub fn run_linux_userfaultfd_benchmark(num_pages: usize) -> LinuxUffdBenchReport {
    #[cfg(target_os = "linux")]
    {
        linux_uffd::bench_uffd(num_pages)
    }
    #[cfg(not(target_os = "linux"))]
    {
        LinuxUffdBenchReport {
            supported: false,
            total_pages: num_pages,
            note: "userfaultfd is a Linux-only kernel demand-paging interface".to_string(),
            ..LinuxUffdBenchReport::default()
        }
    }
}
