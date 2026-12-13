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

static REGISTRY_LOCK: AtomicBool = AtomicBool::new(false);
static REGISTRY_COUNT: AtomicUsize = AtomicUsize::new(0);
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

/// Dispatches `fault_addr` to the owning `HyperDimm` callback if it falls within a registered arena.
#[inline]
fn dispatch_hardware_fault(fault_addr: usize, is_write_hint: Option<bool>) -> bool {
    if REGISTRY_COUNT.load(Ordering::Acquire) == 0 || fault_addr == 0 {
        return false;
    }
    // Re-entrant fault inside our own handler indicates a genuine bug; refuse recursion cleanly.
    if is_in_dimm_internal_scope() {
        return false;
    }

    let mut matched: Option<(usize, FaultCallback)> = None;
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

    if let Some((ctx_usize, cb)) = matched {
        let _scope = FaultHandlerScope::enter();
        cb(ctx_usize as *const c_void, fault_addr, is_write_hint)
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
        // SAFETY: `PROT_NONE` anonymous private mapping reserves VA space with 0 physical RSS.
        let ptr = unsafe {
            mmap(
                null_mut(),
                bytes,
                PROT_NONE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if ptr == map_failed || ptr.is_null() {
            Err(format!("mmap(PROT_NONE, {bytes} B) failed"))
        } else {
            Ok(ptr as *mut u8)
        }
    }

    pub unsafe fn os_release_region(base: *mut u8, bytes: usize) {
        let _ = munmap(base as *mut c_void, bytes);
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
}

pub use imp::{
    install_global_fault_handler, os_commit_rw, os_decommit, os_protect_ro, os_protect_rw,
    os_release_region, os_reserve_region,
};
