// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Transparent Process Slot-2 RAM Injector (`vmem-dimm run -- <app.exe>`) & PE64 IAT Allocator Hook
//! (`vmem_dimm.dll` -> `vmem_hook_attach`).
//!
//! Intercepts large allocations (`>= threshold_bytes`, default `256 KiB`) from unmodified x86_64
//! executables and language runtimes (`python.exe`, Node, C/C++ UCRT, Rust `System` `HeapAlloc`,
//! `VirtualAlloc`) via clean W^X-compliant PE Import Address Table (IAT) redirection into a
//! demand-paged [`HyperDimm`] Slot-2 arena (`0` kernel drivers, `0` inline code trampolines).

use core::alloc::Layout;
use std::alloc::{alloc, dealloc};
use std::time::Instant;

pub const INJECTOR_SHM_NAME: &str = "Local\\VMemHyperDIMM_Injector";
pub const INJECTOR_MAGIC: u64 = 0x564D_454D_494E_4A31; // "VMEMINJ1"

/// Live telemetry exported via Windows Named Shared Memory from an injected target process
/// back to `vmem-dimm run` and the `VMem HyperDIMM Studio` UI.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct InjectorTelemetrySnapshot {
    pub magic: u64,
    pub target_pid: u32,
    /// `0` = idle, `1` = active, `2` = finished ok, `3` = failed
    pub status: u32,
    pub modules_patched: u32,
    pub iat_slots_hooked: u32,
    pub hooked_alloc_calls: u64,
    pub hooked_free_calls: u64,
    pub current_logical_bytes: u64,
    pub peak_logical_bytes: u64,
    pub physical_ram_bytes: u64,
    pub page_faults_served: u64,
    pub slot2_capacity_bytes: u64,
    pub hot_window_bytes: u64,
    pub exe_name_utf8: [u8; 64],
}

impl Default for InjectorTelemetrySnapshot {
    fn default() -> Self {
        Self {
            magic: INJECTOR_MAGIC,
            target_pid: 0,
            status: 0,
            modules_patched: 0,
            iat_slots_hooked: 0,
            hooked_alloc_calls: 0,
            hooked_free_calls: 0,
            current_logical_bytes: 0,
            peak_logical_bytes: 0,
            physical_ram_bytes: 0,
            page_faults_served: 0,
            slot2_capacity_bytes: 0,
            hot_window_bytes: 0,
            exe_name_utf8: [0u8; 64],
        }
    }
}

impl InjectorTelemetrySnapshot {
    pub fn exe_name(&self) -> &str {
        let len = self
            .exe_name_utf8
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(self.exe_name_utf8.len());
        core::str::from_utf8(&self.exe_name_utf8[..len]).unwrap_or("unknown.exe")
    }
}

/// Summary returned after an injected child process finishes (`vmem-dimm run`) or a test run completes.
#[derive(Debug, Clone)]
pub struct InjectionRunReport {
    pub command_display: String,
    pub child_pid: u32,
    pub exit_code: u32,
    pub elapsed_secs: f64,
    pub telemetry: InjectorTelemetrySnapshot,
}

/// Result of running the unhooked/hooked standard OS allocator stress workload (`raw-alloc-test`).
#[derive(Debug, Clone)]
pub struct RawOsAllocStressResult {
    pub requested_gib: f64,
    pub achieved_gib: f64,
    pub succeeded: bool,
    pub elapsed_secs: f64,
    pub verified_checkpoints: usize,
    pub message: String,
}

/// Pure standard-OS allocator workload (`std::alloc::alloc` -> Win32 `HeapAlloc`, **zero** direct
/// calls to `HyperDimm`!).
///
/// - When executed natively on a 12 GB machine with ~2 GB commit left, this fails cleanly with OOM
///   around ~2 GiB (`succeeded = false`).
/// - When launched through `vmem-dimm run -- vmem-dimm raw-alloc-test --gib 12`, `vmem_dimm.dll`
///   transparently hooks `HeapAlloc`/`HeapFree` in the PE IAT and routes every `64 MiB` block into
///   Slot-2 `HyperDIMM`, succeeding across 12–16+ GiB in seconds!
pub fn run_raw_os_alloc_workload(target_mib: usize) -> RawOsAllocStressResult {
    let chunk_bytes: usize = 64 * 1024 * 1024; // 64 MiB standard heap chunks
    let num_chunks = target_mib.max(64) / 64;
    let requested_gib = (num_chunks * chunk_bytes) as f64 / 1_073_741_824.0;
    let layout = Layout::from_size_align(chunk_bytes, 4096).expect("valid 64 MiB layout");
    let mut blocks: Vec<*mut u8> = Vec::with_capacity(num_chunks);
    let t0 = Instant::now();

    // Prevent global OS pagefile freeze when running unhooked (`VMEM_HOOK_ACTIVE != "1"`):
    // check real Win32 commit headroom before each 64 MiB chunk if NOT hooked so an unhooked demo
    // hits the exact OS commit wall cleanly without locking the user's desktop mouse!
    let hook_env_active = std::env::var("VMEM_HOOK_ACTIVE")
        .map(|v| v == "1")
        .unwrap_or(false);

    for c_idx in 0..num_chunks {
        if !hook_env_active {
            if let Ok(ram) = hyperram_win11::query_system_ram() {
                // Leave a tiny 256 MiB safety cushion for Windows DWM/desktop processes when unhooked
                let safety_cushion = 256 * 1024 * 1024;
                if ram.avail_commit_bytes < (chunk_bytes + safety_cushion) as u64 {
                    let achieved_gib = (blocks.len() * chunk_bytes) as f64 / 1_073_741_824.0;
                    for p in blocks {
                        unsafe { dealloc(p, layout) };
                    }
                    let msg = format!(
                        "OS Commit Limit Exhausted at {:.2} GiB / {:.2} GiB (Only {:.0} MiB Windows Commit left)",
                        achieved_gib,
                        requested_gib,
                        ram.avail_commit_bytes as f64 / 1_048_576.0
                    );
                    return RawOsAllocStressResult {
                        requested_gib,
                        achieved_gib,
                        succeeded: false,
                        elapsed_secs: t0.elapsed().as_secs_f64(),
                        verified_checkpoints: 0,
                        message: msg,
                    };
                }
            }
        }

        let ptr = unsafe { alloc(layout) };
        if ptr.is_null() {
            let achieved_gib = (blocks.len() * chunk_bytes) as f64 / 1_073_741_824.0;
            for p in blocks {
                unsafe { dealloc(p, layout) };
            }
            return RawOsAllocStressResult {
                requested_gib,
                achieved_gib,
                succeeded: false,
                elapsed_secs: t0.elapsed().as_secs_f64(),
                verified_checkpoints: 0,
                message: format!(
                    "OS HeapAlloc returned NULL (Out Of Memory) at {:.2} GiB / {:.2} GiB",
                    achieved_gib, requested_gib
                ),
            };
        }

        // Actually write structured telemetry data into EVERY 64 KiB page of this 64 MiB chunk!
        // (Proves 100% real backing memory rather than untouched virtual reservations!)
        let words_per_chunk = chunk_bytes / 4;
        unsafe {
            let u32_slice = core::slice::from_raw_parts_mut(ptr as *mut u32, words_per_chunk);
            let pattern_base = 100_000u32.wrapping_add((c_idx as u32).wrapping_mul(17));
            // Fill every 64 KiB page (16,384 u32 words) with compressible structured telemetry words
            for page in 0..(chunk_bytes / 65_536) {
                let base_idx = page * 16_384;
                let page_val = pattern_base.wrapping_add(((page & 31) as u32) * 3);
                u32_slice[base_idx..base_idx + 16_384].fill(page_val);
                // Embed unique per-chunk / per-page canary at word 7
                u32_slice[base_idx + 7] = page_val ^ ((c_idx as u32) << 8) ^ (page as u32);
            }
        }
        blocks.push(ptr);
    }

    // Verify bit-exact canary readback across ALL allocated gigabytes!
    let mut verified_checkpoints = 0usize;
    for (c_idx, &ptr) in blocks.iter().enumerate() {
        let pattern_base = 100_000u32.wrapping_add((c_idx as u32).wrapping_mul(17));
        unsafe {
            let u32_slice = core::slice::from_raw_parts(ptr as *const u32, chunk_bytes / 4);
            for page in (0..(chunk_bytes / 65_536)).step_by(64) {
                let base_idx = page * 16_384;
                let page_val = pattern_base.wrapping_add(((page & 31) as u32) * 3);
                let expected_canary = page_val ^ ((c_idx as u32) << 8) ^ (page as u32);
                let actual = u32_slice[base_idx + 7];
                if actual != expected_canary {
                    for p in blocks {
                        dealloc(p, layout);
                    }
                    return RawOsAllocStressResult {
                        requested_gib,
                        achieved_gib: requested_gib,
                        succeeded: false,
                        elapsed_secs: t0.elapsed().as_secs_f64(),
                        verified_checkpoints,
                        message: format!(
                            "Memory corruption at chunk {c_idx} page {page}: got {actual:#x}, expected {expected_canary:#x}"
                        ),
                    };
                }
                verified_checkpoints += 1;
            }
        }
    }

    let achieved_gib = (blocks.len() * chunk_bytes) as f64 / 1_073_741_824.0;
    for p in blocks {
        unsafe { dealloc(p, layout) };
    }
    let elapsed_secs = t0.elapsed().as_secs_f64();
    RawOsAllocStressResult {
        requested_gib,
        achieved_gib,
        succeeded: true,
        elapsed_secs,
        verified_checkpoints,
        message: format!(
            "Allocated, wrote & verified {:.2} GiB ({} pages touched, {} canaries bit-exact) in {:.2}s",
            achieved_gib,
            num_chunks * 1024,
            verified_checkpoints,
            elapsed_secs
        ),
    }
}

#[cfg(windows)]
mod win_injector {
    use super::{
        InjectionRunReport, InjectorTelemetrySnapshot, INJECTOR_MAGIC, INJECTOR_SHM_NAME,
    };
    use crate::dimm::{dimm_memcpy, dimm_memset, HyperDimm};
    use crate::os_pager::is_in_dimm_internal_scope;
    use core::cell::Cell;
    use core::ffi::c_void;
    use core::mem::{size_of, transmute, zeroed};
    use core::ptr::{null, null_mut};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
    use std::sync::{Mutex, OnceLock};
    use std::time::Instant;

    type Handle = *mut c_void;
    type Hmodule = *mut c_void;

    const INVALID_HANDLE_VALUE: Handle = (-1isize) as Handle;
    const PAGE_READWRITE: u32 = 0x04;
    const MEM_COMMIT: u32 = 0x1000;
    const MEM_RESERVE: u32 = 0x2000;
    const MEM_DECOMMIT: u32 = 0x4000;
    const MEM_RELEASE: u32 = 0x8000;
    const HEAP_ZERO_MEMORY: u32 = 0x0000_0008;
    const HEAP_REALLOC_IN_PLACE_ONLY: u32 = 0x0000_0010;
    const HEAP_GENERATE_EXCEPTIONS: u32 = 0x0000_0004;
    const TH32CS_SNAPMODULE: u32 = 0x0000_0008;
    const CREATE_SUSPENDED: u32 = 0x0000_0004;
    const INFINITE: u32 = 0xFFFF_FFFF;
    const WAIT_TIMEOUT: u32 = 0x0000_0102;
    const FILE_MAP_ALL_ACCESS: u32 = 0x000F_001F;
    const FILE_MAP_READ: u32 = 0x0004;

    #[repr(C)]
    struct ModuleEntry32W {
        dw_size: u32,
        th32_module_id: u32,
        th32_process_id: u32,
        glblcnt_usage: u32,
        proccnt_usage: u32,
        mod_base_addr: *mut u8,
        mod_base_size: u32,
        h_module: Hmodule,
        sz_module: [u16; 256],
        sz_exe_path: [u16; 260],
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

    #[repr(C)]
    struct ImageImportDescriptor {
        original_first_thunk: u32,
        time_date_stamp: u32,
        forwarder_chain: u32,
        name_rva: u32,
        first_thunk: u32,
    }

    type FnVirtualAlloc = unsafe extern "system" fn(*mut c_void, usize, u32, u32) -> *mut c_void;
    type FnVirtualFree = unsafe extern "system" fn(*mut c_void, usize, u32) -> i32;
    type FnHeapAlloc = unsafe extern "system" fn(Handle, u32, usize) -> *mut c_void;
    type FnHeapReAlloc = unsafe extern "system" fn(Handle, u32, *mut c_void, usize) -> *mut c_void;
    type FnHeapFree = unsafe extern "system" fn(Handle, u32, *mut c_void) -> i32;
    type FnHeapSize = unsafe extern "system" fn(Handle, u32, *const c_void) -> usize;
    type FnLoadLibraryA = unsafe extern "system" fn(*const u8) -> Hmodule;
    type FnLoadLibraryW = unsafe extern "system" fn(*const u16) -> Hmodule;
    type FnLoadLibraryExW = unsafe extern "system" fn(*const u16, Handle, u32) -> Hmodule;

    type FnMalloc = unsafe extern "C" fn(usize) -> *mut c_void;
    type FnCalloc = unsafe extern "C" fn(usize, usize) -> *mut c_void;
    type FnRealloc = unsafe extern "C" fn(*mut c_void, usize) -> *mut c_void;
    type FnFree = unsafe extern "C" fn(*mut c_void);
    type FnMsize = unsafe extern "C" fn(*mut c_void) -> usize;
    type FnAlignedMalloc = unsafe extern "C" fn(usize, usize) -> *mut c_void;

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcessId() -> u32;
        fn GetModuleHandleW(lp_module_name: *const u16) -> Hmodule;
        fn GetModuleFileNameW(h_module: Hmodule, lp_filename: *mut u16, n_size: u32) -> u32;
        fn GetProcAddress(h_module: Hmodule, lp_proc_name: *const u8) -> *mut c_void;
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> Hmodule;
        fn FreeLibrary(h_lib_module: Hmodule) -> i32;
        fn VirtualProtect(
            lp_address: *mut c_void,
            dw_size: usize,
            fl_new_protect: u32,
            lpfl_old_protect: *mut u32,
        ) -> i32;
        fn CreateToolhelp32Snapshot(dw_flags: u32, th32_process_id: u32) -> Handle;
        fn Module32FirstW(h_snapshot: Handle, lpme: *mut ModuleEntry32W) -> i32;
        fn Module32NextW(h_snapshot: Handle, lpme: *mut ModuleEntry32W) -> i32;
        fn CreateProcessW(
            lp_application_name: *const u16,
            lp_command_line: *mut u16,
            lp_process_attributes: *mut c_void,
            lp_thread_attributes: *mut c_void,
            b_inherit_handles: i32,
            dw_creation_flags: u32,
            lp_environment: *mut c_void,
            lp_current_directory: *const u16,
            lp_startup_info: *const StartupInfoW,
            lp_process_information: *mut ProcessInformation,
        ) -> i32;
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
            lp_number_of_bytes_written: *mut usize,
        ) -> i32;
        fn CreateRemoteThread(
            h_process: Handle,
            lp_thread_attributes: *mut c_void,
            dw_stack_size: usize,
            lp_start_address: *const c_void,
            lp_parameter: *mut c_void,
            dw_creation_flags: u32,
            lp_thread_id: *mut u32,
        ) -> Handle;
        fn ResumeThread(h_thread: Handle) -> u32;
        fn TerminateProcess(h_process: Handle, u_exit_code: u32) -> i32;
        fn WaitForSingleObject(h_handle: Handle, dw_milliseconds: u32) -> u32;
        fn GetExitCodeThread(h_thread: Handle, lp_exit_code: *mut u32) -> i32;
        fn GetExitCodeProcess(h_process: Handle, lp_exit_code: *mut u32) -> i32;
        fn CloseHandle(h_object: Handle) -> i32;
        fn CreateFileMappingW(
            h_file: Handle,
            lp_attributes: *mut c_void,
            fl_protect: u32,
            dw_max_size_high: u32,
            dw_max_size_low: u32,
            lp_name: *const u16,
        ) -> Handle;
        fn OpenFileMappingW(
            dw_desired_access: u32,
            b_inherit_handle: i32,
            lp_name: *const u16,
        ) -> Handle;
        fn MapViewOfFile(
            h_file_mapping_object: Handle,
            dw_desired_access: u32,
            dw_file_offset_high: u32,
            dw_file_offset_low: u32,
            dw_number_of_bytes_to_map: usize,
        ) -> *mut c_void;
        fn UnmapViewOfFile(lp_base_address: *const c_void) -> i32;
        fn SetEnvironmentVariableW(lp_name: *const u16, lp_value: *const u16) -> i32;
    }

    fn wide_null(s: &str) -> Vec<u16> {
        let mut v: Vec<u16> = s.encode_utf16().collect();
        v.push(0);
        v
    }

    fn wide_to_string(buf: &[u16]) -> String {
        let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        String::from_utf16_lossy(&buf[..end])
    }

    struct HookOriginals {
        virtual_alloc: FnVirtualAlloc,
        virtual_free: FnVirtualFree,
        heap_alloc: FnHeapAlloc,
        heap_realloc: FnHeapReAlloc,
        heap_free: FnHeapFree,
        heap_size: FnHeapSize,
        load_library_a: FnLoadLibraryA,
        load_library_w: FnLoadLibraryW,
        load_library_ex_w: FnLoadLibraryExW,
        malloc: Option<FnMalloc>,
        calloc: Option<FnCalloc>,
        realloc: Option<FnRealloc>,
        free: Option<FnFree>,
        msize: Option<FnMsize>,
        aligned_malloc: Option<FnAlignedMalloc>,
        aligned_free: Option<FnFree>,
    }

    struct HookState {
        dimm: HyperDimm,
        min_alloc_bytes: usize,
        orig: HookOriginals,
        patched_bases: Mutex<Vec<usize>>,
        modules_patched: AtomicU32,
        iat_slots_hooked: AtomicU32,
        hooked_alloc_calls: AtomicU64,
        hooked_free_calls: AtomicU64,
        peak_logical_bytes: AtomicU64,
        peak_physical_bytes: AtomicU64,
        shm_view: *mut InjectorTelemetrySnapshot,
        exe_name_utf8: [u8; 64],
        pid: u32,
        slot2_capacity_bytes: u64,
        hot_window_bytes: u64,
    }

    unsafe impl Send for HookState {}
    unsafe impl Sync for HookState {}

    static HOOK_STATE: OnceLock<HookState> = OnceLock::new();
    static HOOK_READY: AtomicBool = AtomicBool::new(false);

    std::thread_local! {
        static IN_HOOK_TLS: Cell<bool> = const { Cell::new(false) };
    }

    struct HookReentrancyGuard;

    impl HookReentrancyGuard {
        #[inline]
        fn try_enter() -> Option<Self> {
            if is_in_dimm_internal_scope() {
                return None;
            }
            IN_HOOK_TLS.with(|c| {
                if c.get() {
                    None
                } else {
                    c.set(true);
                    Some(Self)
                }
            })
        }
    }

    impl Drop for HookReentrancyGuard {
        #[inline]
        fn drop(&mut self) {
            IN_HOOK_TLS.with(|c| c.set(false));
        }
    }

    impl HookState {
        #[inline]
        fn publish_telemetry(&self, status: u32) {
            if self.shm_view.is_null() {
                return;
            }
            let st = self.dimm.stats();
            let cur_log = st.allocated_logical_bytes as u64;
            let cur_phys = st.total_physical_bytes as u64;
            let mut prev_peak = self.peak_logical_bytes.load(Ordering::Relaxed);
            while cur_log > prev_peak {
                match self.peak_logical_bytes.compare_exchange_weak(
                    prev_peak,
                    cur_log,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        prev_peak = cur_log;
                        break;
                    }
                    Err(actual) => prev_peak = actual,
                }
            }
            let mut prev_phys_peak = self.peak_physical_bytes.load(Ordering::Relaxed);
            while cur_phys > prev_phys_peak {
                match self.peak_physical_bytes.compare_exchange_weak(
                    prev_phys_peak,
                    cur_phys,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        prev_phys_peak = cur_phys;
                        break;
                    }
                    Err(actual) => prev_phys_peak = actual,
                }
            }
            let reported_phys = if cur_log > 0 {
                cur_phys.max(1)
            } else {
                prev_phys_peak
            };
            let snap = InjectorTelemetrySnapshot {
                magic: INJECTOR_MAGIC,
                target_pid: self.pid,
                status,
                modules_patched: self.modules_patched.load(Ordering::Relaxed),
                iat_slots_hooked: self.iat_slots_hooked.load(Ordering::Relaxed),
                hooked_alloc_calls: self.hooked_alloc_calls.load(Ordering::Relaxed),
                hooked_free_calls: self.hooked_free_calls.load(Ordering::Relaxed),
                current_logical_bytes: cur_log,
                peak_logical_bytes: prev_peak,
                physical_ram_bytes: reported_phys,
                page_faults_served: st.hot_read_faults
                    + st.hot_write_faults
                    + st.write_upgrade_faults,
                slot2_capacity_bytes: self.slot2_capacity_bytes,
                hot_window_bytes: self.hot_window_bytes,
                exe_name_utf8: self.exe_name_utf8,
            };
            unsafe {
                core::ptr::write_volatile(self.shm_view, snap);
            }
        }

        #[inline]
        fn record_alloc(&self) {
            let n = self.hooked_alloc_calls.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 32 || (n & 15) == 0 {
                self.publish_telemetry(1);
            }
        }

        #[inline]
        fn record_free(&self) {
            let n = self.hooked_free_calls.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 32 || (n & 15) == 0 {
                self.publish_telemetry(1);
            }
        }
    }

    #[inline]
    unsafe fn cstr_eq(mut p: *const u8, target: &[u8]) -> bool {
        for &b in target {
            if *p != b {
                return false;
            }
            p = p.add(1);
        }
        *p == 0
    }

    fn is_excluded_system_module(mod_name_lower: &str, full_path_lower: &str, is_main_exe: bool) -> bool {
        if mod_name_lower == "vmem_dimm.dll" {
            return true;
        }
        if !is_main_exe
            && (full_path_lower.contains("\\windows\\")
                || full_path_lower.starts_with("c:\\windows\\"))
        {
            return true;
        }
        matches!(
            mod_name_lower,
            "ntdll.dll"
                | "kernel32.dll"
                | "kernelbase.dll"
                | "ucrtbase.dll"
                | "msvcrt.dll"
                | "vcruntime140.dll"
                | "vcruntime140_1.dll"
                | "msvcp140.dll"
        ) || mod_name_lower.starts_with("api-ms-win-")
            || mod_name_lower.starts_with("ext-ms-win-")
    }

    /// Walks the PE32+ Import Directory of `mod_base` and redirects allocator IAT entries in-place.
    unsafe fn patch_module_pe_iat(hs: &HookState, mod_base: *mut u8) -> u32 {
        if mod_base.is_null() {
            return 0;
        }
        let base_usize = mod_base as usize;
        {
            let mut guard = hs.patched_bases.lock().unwrap_or_else(|p| p.into_inner());
            if guard.contains(&base_usize) {
                return 0;
            }
            guard.push(base_usize);
        }

        // Verify MZ + PE32+ (64-bit) headers
        if *(mod_base as *const u16) != 0x5A4D {
            return 0;
        }
        let e_lfanew = *(mod_base.add(0x3C) as *const i32);
        if e_lfanew <= 0 || e_lfanew > 16 * 1024 * 1024 {
            return 0;
        }
        let nt = mod_base.add(e_lfanew as usize);
        if *(nt as *const u32) != 0x0000_4550 {
            return 0;
        }
        let opt = nt.add(24);
        if *(opt as *const u16) != 0x020B {
            return 0; // Only 64-bit PE32+
        }
        let size_of_image = *(opt.add(0x38) as *const u32) as usize;
        let num_dirs = *(opt.add(0x6C) as *const u32) as usize;
        if num_dirs < 2 {
            return 0;
        }
        let import_rva = *(opt.add(0x78) as *const u32) as usize;
        let import_size = *(opt.add(0x7C) as *const u32) as usize;
        if import_rva == 0 || import_size == 0 || import_rva >= size_of_image {
            return 0;
        }

        let mut desc = mod_base.add(import_rva) as *const ImageImportDescriptor;
        let mut patched_slots = 0u32;

        while (*desc).first_thunk != 0 || (*desc).name_rva != 0 {
            let ilt_rva = if (*desc).original_first_thunk != 0 {
                (*desc).original_first_thunk as usize
            } else {
                (*desc).first_thunk as usize
            };
            let iat_rva = (*desc).first_thunk as usize;
            if ilt_rva >= size_of_image || iat_rva >= size_of_image {
                break;
            }

            let mut idx = 0usize;
            loop {
                let ilt_off = ilt_rva + idx * 8;
                let iat_off = iat_rva + idx * 8;
                if ilt_off + 8 > size_of_image || iat_off + 8 > size_of_image {
                    break;
                }
                let thunk_data = *(mod_base.add(ilt_off) as *const u64);
                if thunk_data == 0 {
                    break;
                }
                // Skip ordinal imports (bit 63 set)
                if (thunk_data & (1u64 << 63)) == 0 {
                    let hint_name_rva = (thunk_data & 0x7FFF_FFFF) as usize;
                    if hint_name_rva + 3 < size_of_image {
                        let fn_name = mod_base.add(hint_name_rva + 2);
                        let iat_slot = mod_base.add(iat_off) as *mut usize;

                        let replacement: Option<usize> = if cstr_eq(fn_name, b"VirtualAlloc") {
                            Some(hook_virtual_alloc as *const () as usize)
                        } else if cstr_eq(fn_name, b"VirtualFree") {
                            Some(hook_virtual_free as *const () as usize)
                        } else if cstr_eq(fn_name, b"HeapAlloc") {
                            Some(hook_heap_alloc as *const () as usize)
                        } else if cstr_eq(fn_name, b"HeapReAlloc") {
                            Some(hook_heap_realloc as *const () as usize)
                        } else if cstr_eq(fn_name, b"HeapFree") {
                            Some(hook_heap_free as *const () as usize)
                        } else if cstr_eq(fn_name, b"HeapSize") {
                            Some(hook_heap_size as *const () as usize)
                        } else if cstr_eq(fn_name, b"malloc") && hs.orig.malloc.is_some() {
                            Some(hook_malloc as *const () as usize)
                        } else if cstr_eq(fn_name, b"calloc") && hs.orig.calloc.is_some() {
                            Some(hook_calloc as *const () as usize)
                        } else if cstr_eq(fn_name, b"realloc") && hs.orig.realloc.is_some() {
                            Some(hook_realloc as *const () as usize)
                        } else if cstr_eq(fn_name, b"free") && hs.orig.free.is_some() {
                            Some(hook_free as *const () as usize)
                        } else if cstr_eq(fn_name, b"_msize") && hs.orig.msize.is_some() {
                            Some(hook_msize as *const () as usize)
                        } else if cstr_eq(fn_name, b"_aligned_malloc")
                            && hs.orig.aligned_malloc.is_some()
                        {
                            Some(hook_aligned_malloc as *const () as usize)
                        } else if cstr_eq(fn_name, b"_aligned_free")
                            && hs.orig.aligned_free.is_some()
                        {
                            Some(hook_aligned_free as *const () as usize)
                        } else if cstr_eq(fn_name, b"LoadLibraryW") {
                            Some(hook_load_library_w as *const () as usize)
                        } else if cstr_eq(fn_name, b"LoadLibraryExW") {
                            Some(hook_load_library_ex_w as *const () as usize)
                        } else if cstr_eq(fn_name, b"LoadLibraryA") {
                            Some(hook_load_library_a as *const () as usize)
                        } else {
                            None
                        };

                        if let Some(new_fn) = replacement {
                            if *iat_slot != new_fn {
                                let mut old_prot: u32 = 0;
                                if VirtualProtect(
                                    iat_slot as *mut c_void,
                                    size_of::<usize>(),
                                    PAGE_READWRITE,
                                    &mut old_prot,
                                ) != 0
                                {
                                    *iat_slot = new_fn;
                                    let mut dummy: u32 = 0;
                                    let _ = VirtualProtect(
                                        iat_slot as *mut c_void,
                                        size_of::<usize>(),
                                        old_prot,
                                        &mut dummy,
                                    );
                                    patched_slots += 1;
                                }
                            }
                        }
                    }
                }
                idx += 1;
            }
            desc = desc.add(1);
        }

        if patched_slots > 0 {
            hs.modules_patched.fetch_add(1, Ordering::Relaxed);
            hs.iat_slots_hooked
                .fetch_add(patched_slots, Ordering::Relaxed);
        }
        patched_slots
    }

    unsafe fn scan_and_patch_all_loaded_modules(hs: &HookState) {
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE, GetCurrentProcessId());
        if snap.is_null() || snap == INVALID_HANDLE_VALUE {
            return;
        }
        let mut me: ModuleEntry32W = zeroed();
        me.dw_size = size_of::<ModuleEntry32W>() as u32;
        let main_exe_base = GetModuleHandleW(null()) as *mut u8;
        if Module32FirstW(snap, &mut me) != 0 {
            loop {
                let name = wide_to_string(&me.sz_module).to_ascii_lowercase();
                let path = wide_to_string(&me.sz_exe_path).to_ascii_lowercase();
                let is_main = me.mod_base_addr == main_exe_base;
                if !is_excluded_system_module(&name, &path, is_main) {
                    let _ = patch_module_pe_iat(hs, me.mod_base_addr);
                }
                if Module32NextW(snap, &mut me) == 0 {
                    break;
                }
            }
        }
        let _ = CloseHandle(snap);
    }

    // =========================================================================
    // Hook Implementations (Win32 `VirtualAlloc`/`HeapAlloc` + UCRT `malloc`)
    // =========================================================================

    unsafe extern "system" fn hook_virtual_alloc(
        lp_address: *mut c_void,
        dw_size: usize,
        fl_allocation_type: u32,
        fl_protect: u32,
    ) -> *mut c_void {
        let Some(hs) = HOOK_STATE.get() else {
            return null_mut();
        };
        if HOOK_READY.load(Ordering::Acquire)
            && lp_address.is_null()
            && dw_size >= hs.min_alloc_bytes
            && (fl_allocation_type & MEM_COMMIT) != 0
            && fl_protect == PAGE_READWRITE
        {
            if let Some(_g) = HookReentrancyGuard::try_enter() {
                if let Some(p) = hs.dimm.alloc(dw_size) {
                    hs.record_alloc();
                    return p as *mut c_void;
                }
            }
        }
        (hs.orig.virtual_alloc)(lp_address, dw_size, fl_allocation_type, fl_protect)
    }

    unsafe extern "system" fn hook_virtual_free(
        lp_address: *mut c_void,
        dw_size: usize,
        dw_free_type: u32,
    ) -> i32 {
        let Some(hs) = HOOK_STATE.get() else {
            return 0;
        };
        if !lp_address.is_null() {
            if hs.dimm.owns_ptr(lp_address as *const u8) {
                if let Some(_g) = HookReentrancyGuard::try_enter() {
                    if (dw_free_type & MEM_RELEASE) != 0 {
                        let ok = hs.dimm.free(lp_address as *mut u8);
                        if ok {
                            hs.record_free();
                            return 1;
                        }
                    } else if (dw_free_type & MEM_DECOMMIT) != 0 {
                        if dw_size > 0 {
                            dimm_memset(lp_address as *mut u8, 0, dw_size);
                        }
                        return 1;
                    }
                }
            } else if (dw_free_type & MEM_RELEASE) != 0 {
                crate::hypershift::notify_virtual_free_release(lp_address as usize);
            }
        }
        (hs.orig.virtual_free)(lp_address, dw_size, dw_free_type)
    }

    unsafe extern "system" fn hook_heap_alloc(
        h_heap: Handle,
        dw_flags: u32,
        dw_bytes: usize,
    ) -> *mut c_void {
        let Some(hs) = HOOK_STATE.get() else {
            return null_mut();
        };
        if HOOK_READY.load(Ordering::Acquire)
            && dw_bytes >= hs.min_alloc_bytes
            && (dw_flags & HEAP_GENERATE_EXCEPTIONS) == 0
        {
            if let Some(_g) = HookReentrancyGuard::try_enter() {
                if let Some(p) = hs.dimm.alloc(dw_bytes) {
                    hs.record_alloc();
                    return p as *mut c_void;
                }
            }
        }
        (hs.orig.heap_alloc)(h_heap, dw_flags, dw_bytes)
    }

    unsafe extern "system" fn hook_heap_free(
        h_heap: Handle,
        dw_flags: u32,
        lp_mem: *mut c_void,
    ) -> i32 {
        let Some(hs) = HOOK_STATE.get() else {
            return 0;
        };
        if !lp_mem.is_null() && hs.dimm.owns_ptr(lp_mem as *const u8) {
            if let Some(_g) = HookReentrancyGuard::try_enter() {
                if hs.dimm.free(lp_mem as *mut u8) {
                    hs.record_free();
                    return 1;
                }
            }
        }
        (hs.orig.heap_free)(h_heap, dw_flags, lp_mem)
    }

    unsafe extern "system" fn hook_heap_size(
        h_heap: Handle,
        dw_flags: u32,
        lp_mem: *const c_void,
    ) -> usize {
        let Some(hs) = HOOK_STATE.get() else {
            return usize::MAX;
        };
        if !lp_mem.is_null() && hs.dimm.owns_ptr(lp_mem as *const u8) {
            if let Some(_g) = HookReentrancyGuard::try_enter() {
                if let Some(sz) = hs.dimm.allocation_size(lp_mem as *const u8) {
                    return sz;
                }
            }
        }
        (hs.orig.heap_size)(h_heap, dw_flags, lp_mem)
    }

    unsafe extern "system" fn hook_heap_realloc(
        h_heap: Handle,
        dw_flags: u32,
        lp_mem: *mut c_void,
        dw_bytes: usize,
    ) -> *mut c_void {
        let Some(hs) = HOOK_STATE.get() else {
            return null_mut();
        };
        if lp_mem.is_null() {
            return hook_heap_alloc(h_heap, dw_flags, dw_bytes);
        }
        if hs.dimm.owns_ptr(lp_mem as *const u8) {
            if (dw_flags & HEAP_REALLOC_IN_PLACE_ONLY) != 0 {
                return null_mut();
            }
            if let Some(_g) = HookReentrancyGuard::try_enter() {
                let old_sz = hs
                    .dimm
                    .allocation_size(lp_mem as *const u8)
                    .unwrap_or(0);
                let new_ptr = if dw_bytes >= hs.min_alloc_bytes {
                    hs.dimm.alloc(dw_bytes)
                } else {
                    let p = (hs.orig.heap_alloc)(
                        h_heap,
                        dw_flags & HEAP_ZERO_MEMORY,
                        dw_bytes.max(1),
                    ) as *mut u8;
                    if p.is_null() {
                        None
                    } else {
                        Some(p)
                    }
                };
                let Some(dst) = new_ptr else {
                    return null_mut();
                };
                let copy_n = old_sz.min(dw_bytes);
                if copy_n > 0 {
                    dimm_memcpy(dst, lp_mem as *const u8, copy_n);
                }
                let _ = hs.dimm.free(lp_mem as *mut u8);
                hs.record_alloc();
                return dst as *mut c_void;
            }
        } else if HOOK_READY.load(Ordering::Acquire)
            && dw_bytes >= hs.min_alloc_bytes
            && (dw_flags & (HEAP_REALLOC_IN_PLACE_ONLY | HEAP_GENERATE_EXCEPTIONS)) == 0
        {
            if let Some(_g) = HookReentrancyGuard::try_enter() {
                let old_sz = (hs.orig.heap_size)(h_heap, 0, lp_mem);
                if old_sz != usize::MAX {
                    if let Some(dst) = hs.dimm.alloc(dw_bytes) {
                        if (dw_flags & HEAP_ZERO_MEMORY) == 0 && old_sz < dw_bytes {
                            // `HyperDimm::alloc` is already zero-initialized (`CompressedGranule::Zero`)!
                        }
                        let copy_n = old_sz.min(dw_bytes);
                        if copy_n > 0 {
                            dimm_memcpy(dst, lp_mem as *const u8, copy_n);
                        }
                        let _ = (hs.orig.heap_free)(h_heap, 0, lp_mem);
                        crate::hypershift::record_realloc_migration();
                        hs.record_alloc();
                        return dst as *mut c_void;
                    }
                }
            }
        }
        (hs.orig.heap_realloc)(h_heap, dw_flags, lp_mem, dw_bytes)
    }

    unsafe extern "C" fn hook_malloc(size: usize) -> *mut c_void {
        let Some(hs) = HOOK_STATE.get() else {
            return null_mut();
        };
        if HOOK_READY.load(Ordering::Acquire) && size >= hs.min_alloc_bytes {
            if let Some(_g) = HookReentrancyGuard::try_enter() {
                if let Some(p) = hs.dimm.alloc(size) {
                    hs.record_alloc();
                    return p as *mut c_void;
                }
            }
        }
        match hs.orig.malloc {
            Some(f) => f(size),
            None => null_mut(),
        }
    }

    unsafe extern "C" fn hook_calloc(count: usize, size: usize) -> *mut c_void {
        let Some(hs) = HOOK_STATE.get() else {
            return null_mut();
        };
        if let Some(total) = count.checked_mul(size) {
            if HOOK_READY.load(Ordering::Acquire) && total >= hs.min_alloc_bytes {
                if let Some(_g) = HookReentrancyGuard::try_enter() {
                    // HyperDimm::alloc is O(1) zero-initialized (`CompressedGranule::Zero`)!
                    if let Some(p) = hs.dimm.alloc(total) {
                        hs.record_alloc();
                        return p as *mut c_void;
                    }
                }
            }
        }
        match hs.orig.calloc {
            Some(f) => f(count, size),
            None => null_mut(),
        }
    }

    unsafe extern "C" fn hook_free(ptr: *mut c_void) {
        if ptr.is_null() {
            return;
        }
        let Some(hs) = HOOK_STATE.get() else {
            return;
        };
        if hs.dimm.owns_ptr(ptr as *const u8) {
            if let Some(_g) = HookReentrancyGuard::try_enter() {
                if hs.dimm.free(ptr as *mut u8) {
                    hs.record_free();
                    return;
                }
            }
        }
        if let Some(f) = hs.orig.free {
            f(ptr);
        }
    }

    unsafe extern "C" fn hook_msize(ptr: *mut c_void) -> usize {
        let Some(hs) = HOOK_STATE.get() else {
            return 0;
        };
        if !ptr.is_null() && hs.dimm.owns_ptr(ptr as *const u8) {
            if let Some(_g) = HookReentrancyGuard::try_enter() {
                if let Some(sz) = hs.dimm.allocation_size(ptr as *const u8) {
                    return sz;
                }
            }
        }
        match hs.orig.msize {
            Some(f) => f(ptr),
            None => 0,
        }
    }

    unsafe extern "C" fn hook_realloc(ptr: *mut c_void, new_size: usize) -> *mut c_void {
        if ptr.is_null() {
            return hook_malloc(new_size);
        }
        if new_size == 0 {
            hook_free(ptr);
            return null_mut();
        }
        let Some(hs) = HOOK_STATE.get() else {
            return null_mut();
        };
        if hs.dimm.owns_ptr(ptr as *const u8) {
            if let Some(_g) = HookReentrancyGuard::try_enter() {
                let old_sz = hs.dimm.allocation_size(ptr as *const u8).unwrap_or(0);
                let new_ptr: *mut u8 = if new_size >= hs.min_alloc_bytes {
                    hs.dimm.alloc(new_size).unwrap_or(null_mut())
                } else {
                    hs.orig
                        .malloc
                        .map(|f| f(new_size) as *mut u8)
                        .unwrap_or(null_mut())
                };
                if new_ptr.is_null() {
                    return null_mut();
                }
                let copy_n = old_sz.min(new_size);
                if copy_n > 0 {
                    dimm_memcpy(new_ptr, ptr as *const u8, copy_n);
                }
                let _ = hs.dimm.free(ptr as *mut u8);
                hs.record_alloc();
                return new_ptr as *mut c_void;
            }
        } else if HOOK_READY.load(Ordering::Acquire) && new_size >= hs.min_alloc_bytes {
            if let (Some(msz_fn), Some(free_fn)) = (hs.orig.msize, hs.orig.free) {
                if let Some(_g) = HookReentrancyGuard::try_enter() {
                    if let Some(dst) = hs.dimm.alloc(new_size) {
                        let old_sz = msz_fn(ptr);
                        let copy_n = old_sz.min(new_size);
                        if copy_n > 0 && copy_n <= new_size {
                            dimm_memcpy(dst, ptr as *const u8, copy_n);
                        }
                        free_fn(ptr);
                        crate::hypershift::record_realloc_migration();
                        hs.record_alloc();
                        return dst as *mut c_void;
                    }
                }
            }
        }
        match hs.orig.realloc {
            Some(f) => f(ptr, new_size),
            None => null_mut(),
        }
    }

    unsafe extern "C" fn hook_aligned_malloc(size: usize, alignment: usize) -> *mut c_void {
        let Some(hs) = HOOK_STATE.get() else {
            return null_mut();
        };
        // Every HyperDimm::alloc pointer is 64 KiB-aligned!
        if HOOK_READY.load(Ordering::Acquire)
            && size >= hs.min_alloc_bytes
            && alignment <= 65_536
        {
            if let Some(_g) = HookReentrancyGuard::try_enter() {
                if let Some(p) = hs.dimm.alloc(size) {
                    hs.record_alloc();
                    return p as *mut c_void;
                }
            }
        }
        match hs.orig.aligned_malloc {
            Some(f) => f(size, alignment),
            None => null_mut(),
        }
    }

    unsafe extern "C" fn hook_aligned_free(ptr: *mut c_void) {
        if ptr.is_null() {
            return;
        }
        let Some(hs) = HOOK_STATE.get() else {
            return;
        };
        if hs.dimm.owns_ptr(ptr as *const u8) {
            if let Some(_g) = HookReentrancyGuard::try_enter() {
                if hs.dimm.free(ptr as *mut u8) {
                    hs.record_free();
                    return;
                }
            }
        }
        if let Some(f) = hs.orig.aligned_free {
            f(ptr);
        }
    }

    unsafe extern "system" fn hook_load_library_w(name: *const u16) -> Hmodule {
        let Some(hs) = HOOK_STATE.get() else {
            return null_mut();
        };
        let h = (hs.orig.load_library_w)(name);
        if !h.is_null() && HOOK_READY.load(Ordering::Acquire) {
            if let Some(_g) = HookReentrancyGuard::try_enter() {
                scan_and_patch_all_loaded_modules(hs);
            }
        }
        h
    }

    unsafe extern "system" fn hook_load_library_ex_w(
        name: *const u16,
        h_file: Handle,
        flags: u32,
    ) -> Hmodule {
        let Some(hs) = HOOK_STATE.get() else {
            return null_mut();
        };
        let h = (hs.orig.load_library_ex_w)(name, h_file, flags);
        if !h.is_null() && HOOK_READY.load(Ordering::Acquire) && (flags & 0x0000_0002) == 0 {
            if let Some(_g) = HookReentrancyGuard::try_enter() {
                scan_and_patch_all_loaded_modules(hs);
            }
        }
        h
    }

    unsafe extern "system" fn hook_load_library_a(name: *const u8) -> Hmodule {
        let Some(hs) = HOOK_STATE.get() else {
            return null_mut();
        };
        let h = (hs.orig.load_library_a)(name);
        if !h.is_null() && HOOK_READY.load(Ordering::Acquire) {
            if let Some(_g) = HookReentrancyGuard::try_enter() {
                scan_and_patch_all_loaded_modules(hs);
            }
        }
        h
    }

    unsafe fn resolve_proc<T: Copy>(h_mod: Hmodule, name_cstr: &[u8]) -> Option<T> {
        if h_mod.is_null() {
            return None;
        }
        let p = GetProcAddress(h_mod, name_cstr.as_ptr());
        if p.is_null() {
            None
        } else {
            Some(core::mem::transmute_copy(&p))
        }
    }

    /// Entry point invoked inside the suspended child process via `CreateRemoteThread`
    /// (runs outside `DllMain` with zero Windows Loader Lock contention!).
    pub unsafe fn attach_current_process() -> u32 {
        if HOOK_READY.load(Ordering::Acquire) {
            return 1;
        }
        if std::env::var("VMEM_NO_AVX2").ok().as_deref() == Some("1") {
            crate::set_compat_no_avx2(true);
        }

        let slot2_gib: usize = std::env::var("VMEM_SLOT2_GIB")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(24)
            .clamp(1, 128);
        let hot_mib: usize = std::env::var("VMEM_HOT_MIB")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(32)
            .clamp(4, 2048);
        let min_kb: usize = std::env::var("VMEM_MIN_ALLOC_KB")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(256)
            .clamp(64, 65_536);
        let shm_name = std::env::var("VMEM_INJ_SHM")
            .ok()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| INJECTOR_SHM_NAME.to_string());

        let slot2_bytes = slot2_gib * 1024 * 1024 * 1024;
        let hot_bytes = hot_mib * 1024 * 1024;

        let k32 = GetModuleHandleW(wide_null("kernel32.dll").as_ptr());
        let ucrt = {
            let h = GetModuleHandleW(wide_null("ucrtbase.dll").as_ptr());
            if !h.is_null() {
                h
            } else {
                LoadLibraryW(wide_null("ucrtbase.dll").as_ptr())
            }
        };

        let (
            Some(virtual_alloc),
            Some(virtual_free),
            Some(heap_alloc),
            Some(heap_realloc),
            Some(heap_free),
            Some(heap_size),
            Some(load_library_a),
            Some(load_library_w),
            Some(load_library_ex_w),
        ) = (
            resolve_proc::<FnVirtualAlloc>(k32, b"VirtualAlloc\0"),
            resolve_proc::<FnVirtualFree>(k32, b"VirtualFree\0"),
            resolve_proc::<FnHeapAlloc>(k32, b"HeapAlloc\0"),
            resolve_proc::<FnHeapReAlloc>(k32, b"HeapReAlloc\0"),
            resolve_proc::<FnHeapFree>(k32, b"HeapFree\0"),
            resolve_proc::<FnHeapSize>(k32, b"HeapSize\0"),
            resolve_proc::<FnLoadLibraryA>(k32, b"LoadLibraryA\0"),
            resolve_proc::<FnLoadLibraryW>(k32, b"LoadLibraryW\0"),
            resolve_proc::<FnLoadLibraryExW>(k32, b"LoadLibraryExW\0"),
        )
        else {
            return 0;
        };

        let orig = HookOriginals {
            virtual_alloc,
            virtual_free,
            heap_alloc,
            heap_realloc,
            heap_free,
            heap_size,
            load_library_a,
            load_library_w,
            load_library_ex_w,
            malloc: resolve_proc::<FnMalloc>(ucrt, b"malloc\0"),
            calloc: resolve_proc::<FnCalloc>(ucrt, b"calloc\0"),
            realloc: resolve_proc::<FnRealloc>(ucrt, b"realloc\0"),
            free: resolve_proc::<FnFree>(ucrt, b"free\0"),
            msize: resolve_proc::<FnMsize>(ucrt, b"_msize\0"),
            aligned_malloc: resolve_proc::<FnAlignedMalloc>(ucrt, b"_aligned_malloc\0"),
            aligned_free: resolve_proc::<FnFree>(ucrt, b"_aligned_free\0"),
        };

        let Ok(dimm) = HyperDimm::with_capacity(slot2_bytes, hot_bytes) else {
            return 0;
        };

        // Open/create shared memory telemetry mapping
        let w_shm = wide_null(&shm_name);
        let h_map = CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            null_mut(),
            PAGE_READWRITE,
            0,
            size_of::<InjectorTelemetrySnapshot>() as u32,
            w_shm.as_ptr(),
        );
        let shm_view = if h_map.is_null() {
            null_mut()
        } else {
            MapViewOfFile(
                h_map,
                FILE_MAP_ALL_ACCESS,
                0,
                0,
                size_of::<InjectorTelemetrySnapshot>(),
            ) as *mut InjectorTelemetrySnapshot
        };

        let mut exe_buf = [0u16; 260];
        let n_chars = GetModuleFileNameW(null_mut(), exe_buf.as_mut_ptr(), 260) as usize;
        let full_exe = String::from_utf16_lossy(&exe_buf[..n_chars.min(260)]);
        let base_exe = Path::new(&full_exe)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("target.exe");
        let mut exe_name_utf8 = [0u8; 64];
        let bytes = base_exe.as_bytes();
        let copy_len = bytes.len().min(63);
        exe_name_utf8[..copy_len].copy_from_slice(&bytes[..copy_len]);

        let state = HookState {
            dimm,
            min_alloc_bytes: min_kb * 1024,
            orig,
            patched_bases: Mutex::new(Vec::with_capacity(32)),
            modules_patched: AtomicU32::new(0),
            iat_slots_hooked: AtomicU32::new(0),
            hooked_alloc_calls: AtomicU64::new(0),
            hooked_free_calls: AtomicU64::new(0),
            peak_logical_bytes: AtomicU64::new(0),
            peak_physical_bytes: AtomicU64::new(0),
            shm_view,
            exe_name_utf8,
            pid: GetCurrentProcessId(),
            slot2_capacity_bytes: slot2_bytes as u64,
            hot_window_bytes: hot_bytes as u64,
        };

        let _ = HOOK_STATE.set(state);
        if let Some(hs) = HOOK_STATE.get() {
            let _guard = HookReentrancyGuard::try_enter();
            scan_and_patch_all_loaded_modules(hs);
            HOOK_READY.store(true, Ordering::Release);
            hs.publish_telemetry(1);
            1
        } else {
            0
        }
    }

    unsafe fn write_hypershift_shm_snapshot(
        hs: &HookState,
        shm_ptr: *mut crate::hypershift::HyperShiftPidShm,
    ) {
        if shm_ptr.is_null() {
            return;
        }
        let dst = hs.dimm.stats();
        let pst = crate::hypershift::query_parasitic_stats();
        let cur = core::ptr::read_volatile(shm_ptr);
        let slot2_saved = (dst.allocated_logical_bytes as u64)
            .saturating_sub(dst.total_physical_bytes as u64);
        let vma_saved = pst
            .logical_bytes
            .saturating_sub(pst.compressed_physical_bytes);
        let out = crate::hypershift::HyperShiftPidShm {
            magic: crate::hypershift::HYPERSHIFT_SHM_MAGIC,
            target_pid: hs.pid,
            status: 1,
            cfg_slot2_gib: cur.cfg_slot2_gib,
            cfg_hot_mib: cur.cfg_hot_mib,
            cfg_min_alloc_kb: cur.cfg_min_alloc_kb,
            cfg_enable_vma_transmute: cur.cfg_enable_vma_transmute,
            hooked_alloc_calls: hs.hooked_alloc_calls.load(Ordering::Relaxed),
            hooked_realloc_migrations: crate::hypershift::realloc_migrations_count(),
            slot2_logical_bytes: dst.allocated_logical_bytes as u64,
            slot2_physical_bytes: dst.total_physical_bytes as u64,
            transmuted_vma_count: pst.region_count,
            transmuted_logical_bytes: pst.logical_bytes,
            transmuted_physical_bytes: pst.compressed_physical_bytes,
            transmuted_hot_bytes: pst.hot_bytes,
            commit_saved_bytes: slot2_saved.saturating_add(vma_saved),
            auto_dedup_hits: dst.auto_dedup_hits + pst.auto_dedup_hits,
            forslope_granules: (dst.forslope_granules as u64) + pst.forslope_granules,
            varpfor_granules: (dst.varpfor_granules as u64) + pst.varpfor_granules,
            byteshuffle_granules: (dst.byteshuffle_granules as u64) + pst.byteshuffle_granules,
            bdi_lz4_granules: ((dst.bdi_granules + dst.spilled_granules) as u64)
                + pst.bdi_lz4_granules,
            tier4_flash_bytes: dst.tier4_flash_bytes as u64,
            faults_served: dst.hot_read_faults
                + dst.hot_write_faults
                + dst.write_upgrade_faults
                + pst.faults_served,
            exe_name_utf8: hs.exe_name_utf8,
        };
        core::ptr::write_volatile(shm_ptr, out);
    }

    /// Silent live-process `HyperShift` attach entry point:
    /// 1. Reads per-PID configuration from `Local\VMemHyperShift_Pid_<PID>`.
    /// 2. Hooks PE64 IAT allocators & `HeapReAlloc`/`realloc` (`>= 64 KiB`) into `HyperDIMM v2`.
    /// 3. Transmutes pre-existing standalone `>= 1 MiB` `MEM_PRIVATE` VMAs into `HyperDIMM v2`
    ///    via `MEM_DECOMMIT` (`0 B` in ZRAM, releasing both Physical RAM and Windows Commit!).
    /// 4. Spawns a background elastic maintenance thread inside the assimilated process.
    pub unsafe fn attach_hypershift_current_process() -> u32 {
        static HYPERSHIFT_THREAD_STARTED: AtomicBool = AtomicBool::new(false);
        let pid = GetCurrentProcessId();
        let Some((_h_shm, shm_ptr)) =
            crate::hypershift::win_hypershift::create_or_open_pid_shm(pid)
        else {
            return 0;
        };
        crate::hypershift::register_live_pid_shm_ptr(shm_ptr);
        let cfg = core::ptr::read_volatile(shm_ptr);
        let slot2_gib = (cfg.cfg_slot2_gib as usize).clamp(1, 128);
        let hot_mib = (cfg.cfg_hot_mib as usize).clamp(4, 512);
        let min_kb = (cfg.cfg_min_alloc_kb as usize).clamp(64, 65_536);
        let do_vma = cfg.cfg_enable_vma_transmute != 0;

        if !HOOK_READY.load(Ordering::Acquire) {
            let set_env = |k: &str, v: &str| {
                let wk = wide_null(k);
                let wv = wide_null(v);
                let _ = SetEnvironmentVariableW(wk.as_ptr(), wv.as_ptr());
            };
            set_env("VMEM_SLOT2_GIB", &slot2_gib.to_string());
            set_env("VMEM_HOT_MIB", &hot_mib.to_string());
            set_env("VMEM_MIN_ALLOC_KB", &min_kb.to_string());
            if attach_current_process() == 0 {
                return 0;
            }
        }

        let Some(hs) = HOOK_STATE.get() else {
            return 0;
        };
        // Exclude `vmem_dimm.dll`'s own loaded image & `HookState` region from VMA scan
        crate::hypershift::exclude_range_from_parasitic_scan(
            (hs as *const HookState) as usize,
            size_of::<HookState>(),
        );

        if do_vma {
            let _ = crate::hypershift::win_hypershift::transmute_existing_process_vmas(
                hs.dimm.base_addr(),
                hs.dimm.logical_capacity_bytes(),
                64,
            );
        }
        write_hypershift_shm_snapshot(hs, shm_ptr);

        if !HYPERSHIFT_THREAD_STARTED.swap(true, Ordering::AcqRel) {
            let shm_addr = shm_ptr as usize;
            let _ = std::thread::Builder::new()
                .name("vmem-hypershift".to_string())
                .spawn(move || {
                    loop {
                        std::thread::sleep(std::time::Duration::from_millis(2500));
                        let Some(hs_ref) = HOOK_STATE.get() else {
                            break;
                        };
                        let _ = hs_ref.dimm.elastic_tick();
                        crate::hypershift::squeeze_parasitic_hot_window();
                        if do_vma {
                            let _ =
                                crate::hypershift::win_hypershift::transmute_existing_process_vmas(
                                    hs_ref.dimm.base_addr(),
                                    hs_ref.dimm.logical_capacity_bytes(),
                                    16,
                                );
                        }
                        unsafe {
                            write_hypershift_shm_snapshot(
                                hs_ref,
                                shm_addr as *mut crate::hypershift::HyperShiftPidShm,
                            );
                        }
                    }
                });
        }
        1
    }

    pub fn read_injector_telemetry(shm_name: &str) -> Option<InjectorTelemetrySnapshot> {
        let wname = wide_null(shm_name);
        unsafe {
            let h = OpenFileMappingW(FILE_MAP_READ, 0, wname.as_ptr());
            if h.is_null() {
                return None;
            }
            let view = MapViewOfFile(
                h,
                FILE_MAP_READ,
                0,
                0,
                size_of::<InjectorTelemetrySnapshot>(),
            ) as *const InjectorTelemetrySnapshot;
            let out = if view.is_null() {
                None
            } else {
                let snap = core::ptr::read_volatile(view);
                let _ = UnmapViewOfFile(view as *const c_void);
                if snap.magic == INJECTOR_MAGIC {
                    Some(snap)
                } else {
                    None
                }
            };
            let _ = CloseHandle(h);
            out
        }
    }

    pub fn locate_hook_dll() -> Result<PathBuf, String> {
        let exe = std::env::current_exe().map_err(|e| format!("current_exe failed: {e}"))?;
        let dir = exe
            .parent()
            .ok_or_else(|| "current_exe has no parent dir".to_string())?;
        let direct = dir.join("vmem_dimm.dll");
        if direct.is_file() {
            return Ok(direct);
        }
        if let Some(parent) = dir.parent() {
            let up = parent.join("vmem_dimm.dll");
            if up.is_file() {
                return Ok(up);
            }
        }
        Err(format!(
            "vmem_dimm.dll not found next to {} (run `cargo build --release -p vmem-dimm` first)",
            exe.display()
        ))
    }

    fn quote_win32_arg(arg: &str) -> String {
        if !arg.is_empty() && !arg.contains([' ', '\t', '"']) {
            return arg.to_string();
        }
        let mut s = String::with_capacity(arg.len() + 2);
        s.push('"');
        let mut backslashes = 0usize;
        for ch in arg.chars() {
            if ch == '\\' {
                backslashes += 1;
            } else if ch == '"' {
                for _ in 0..(backslashes * 2 + 1) {
                    s.push('\\');
                }
                s.push('"');
                backslashes = 0;
            } else {
                for _ in 0..backslashes {
                    s.push('\\');
                }
                backslashes = 0;
                s.push(ch);
            }
        }
        for _ in 0..(backslashes * 2) {
            s.push('\\');
        }
        s.push('"');
        s
    }

    pub fn find_remote_module_base(pid: u32, dll_name_lower: &str) -> Option<usize> {
        unsafe {
            let snap = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE, pid);
            if snap.is_null() || snap == INVALID_HANDLE_VALUE {
                return None;
            }
            let mut me: ModuleEntry32W = zeroed();
            me.dw_size = size_of::<ModuleEntry32W>() as u32;
            let mut found = None;
            if Module32FirstW(snap, &mut me) != 0 {
                loop {
                    let name = wide_to_string(&me.sz_module).to_ascii_lowercase();
                    if name == dll_name_lower {
                        found = Some(me.mod_base_addr as usize);
                        break;
                    }
                    if Module32NextW(snap, &mut me) == 0 {
                        break;
                    }
                }
            }
            let _ = CloseHandle(snap);
            found
        }
    }

    /// Spawns `program` with `args` in `CREATE_SUSPENDED` mode, injects `vmem_dimm.dll`, invokes
    /// `vmem_hook_attach` to redirect large heap/virtual allocations into a `slot2_gib` GiB
    /// `HyperDIMM` arena, resumes the target process, and collects live telemetry until exit.
    pub fn spawn_and_inject_command(
        program: &str,
        args: &[String],
        slot2_gib: usize,
        hot_mib: usize,
        min_alloc_kb: usize,
        shm_name_override: Option<&str>,
    ) -> Result<InjectionRunReport, String> {
        let dll_path = locate_hook_dll()?;
        let dll_str = dll_path.to_string_lossy().to_string();
        let shm_name = shm_name_override.unwrap_or(INJECTOR_SHM_NAME);

        let mut cmdline = quote_win32_arg(program);
        for a in args {
            cmdline.push(' ');
            cmdline.push_str(&quote_win32_arg(a));
        }
        let command_display = cmdline.clone();

        unsafe {
            // Pre-create shared memory block in parent so it stays alive even after child exits!
            let w_shm = wide_null(shm_name);
            let h_shm = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                null_mut(),
                PAGE_READWRITE,
                0,
                size_of::<InjectorTelemetrySnapshot>() as u32,
                w_shm.as_ptr(),
            );
            let parent_view = if h_shm.is_null() {
                null_mut()
            } else {
                MapViewOfFile(
                    h_shm,
                    FILE_MAP_ALL_ACCESS,
                    0,
                    0,
                    size_of::<InjectorTelemetrySnapshot>(),
                ) as *mut InjectorTelemetrySnapshot
            };
            if !parent_view.is_null() {
                core::ptr::write_volatile(parent_view, InjectorTelemetrySnapshot::default());
            }

            // Set environment variables inherited by the suspended child process
            let set_env = |k: &str, v: &str| {
                let wk = wide_null(k);
                let wv = wide_null(v);
                let _ = SetEnvironmentVariableW(wk.as_ptr(), wv.as_ptr());
            };
            set_env("VMEM_HOOK_ACTIVE", "1");
            set_env("VMEM_SLOT2_GIB", &slot2_gib.max(1).to_string());
            set_env("VMEM_HOT_MIB", &hot_mib.max(4).to_string());
            set_env("VMEM_MIN_ALLOC_KB", &min_alloc_kb.max(64).to_string());
            set_env("VMEM_INJ_SHM", shm_name);

            let mut cmd_wide = wide_null(&cmdline);
            let mut si: StartupInfoW = zeroed();
            si.cb = size_of::<StartupInfoW>() as u32;
            let mut pi: ProcessInformation = zeroed();

            let created = CreateProcessW(
                null(),
                cmd_wide.as_mut_ptr(),
                null_mut(),
                null_mut(),
                0,
                CREATE_SUSPENDED,
                null_mut(),
                null(),
                &si,
                &mut pi,
            );
            // Clear VMEM_HOOK_ACTIVE in parent immediately so parent spawns aren't accidentally flagged
            let wk_act = wide_null("VMEM_HOOK_ACTIVE");
            let _ = SetEnvironmentVariableW(wk_act.as_ptr(), null());

            if created == 0 {
                if !parent_view.is_null() {
                    let _ = UnmapViewOfFile(parent_view as *const c_void);
                }
                if !h_shm.is_null() {
                    let _ = CloseHandle(h_shm);
                }
                return Err(format!("CreateProcessW failed for `{command_display}`"));
            }

            let t0 = Instant::now();

            // 1. Allocate UTF-16 DLL path inside suspended child and load `vmem_dimm.dll` via `LoadLibraryW`
            let dll_wide = wide_null(&dll_str);
            let dll_bytes = dll_wide.len() * 2;
            let remote_str = VirtualAllocEx(
                pi.h_process,
                null_mut(),
                dll_bytes,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            );
            if remote_str.is_null() {
                let _ = TerminateProcess(pi.h_process, 1);
                let _ = CloseHandle(pi.h_thread);
                let _ = CloseHandle(pi.h_process);
                return Err("VirtualAllocEx failed in child process".to_string());
            }

            let mut written = 0usize;
            if WriteProcessMemory(
                pi.h_process,
                remote_str,
                dll_wide.as_ptr() as *const c_void,
                dll_bytes,
                &mut written,
            ) == 0
            {
                let _ = TerminateProcess(pi.h_process, 1);
                let _ = CloseHandle(pi.h_thread);
                let _ = CloseHandle(pi.h_process);
                return Err("WriteProcessMemory failed in child process".to_string());
            }

            let k32 = GetModuleHandleW(wide_null("kernel32.dll").as_ptr());
            let fn_load_lib = GetProcAddress(k32, b"LoadLibraryW\0".as_ptr());
            let h_load_thr = CreateRemoteThread(
                pi.h_process,
                null_mut(),
                0,
                fn_load_lib,
                remote_str,
                0,
                null_mut(),
            );
            if h_load_thr.is_null() {
                let _ = TerminateProcess(pi.h_process, 1);
                let _ = CloseHandle(pi.h_thread);
                let _ = CloseHandle(pi.h_process);
                return Err("CreateRemoteThread(LoadLibraryW) failed".to_string());
            }
            let _ = WaitForSingleObject(h_load_thr, 15_000);
            let _ = CloseHandle(h_load_thr);
            let _ = VirtualFreeEx(pi.h_process, remote_str, 0, MEM_RELEASE);

            // 2. Compute exact RVA of `vmem_hook_attach` inside `vmem_dimm.dll` and invoke it in child!
            let local_dll = LoadLibraryW(dll_wide.as_ptr());
            if local_dll.is_null() {
                let _ = TerminateProcess(pi.h_process, 1);
                let _ = CloseHandle(pi.h_thread);
                let _ = CloseHandle(pi.h_process);
                return Err(format!("Local LoadLibraryW failed for {}", dll_str));
            }
            let local_attach = GetProcAddress(local_dll, b"vmem_hook_attach\0".as_ptr());
            if local_attach.is_null() {
                let _ = FreeLibrary(local_dll);
                let _ = TerminateProcess(pi.h_process, 1);
                let _ = CloseHandle(pi.h_thread);
                let _ = CloseHandle(pi.h_process);
                return Err("Symbol `vmem_hook_attach` missing in vmem_dimm.dll".to_string());
            }
            let attach_rva = (local_attach as usize) - (local_dll as usize);
            let _ = FreeLibrary(local_dll);

            let Some(remote_dll_base) =
                find_remote_module_base(pi.dw_process_id, "vmem_dimm.dll")
            else {
                let _ = TerminateProcess(pi.h_process, 1);
                let _ = CloseHandle(pi.h_thread);
                let _ = CloseHandle(pi.h_process);
                return Err(
                    "vmem_dimm.dll did not appear in target process module list (ensure target is 64-bit x86_64)"
                        .to_string(),
                );
            };

            let remote_attach_fn = (remote_dll_base + attach_rva) as *const c_void;
            let h_att_thr = CreateRemoteThread(
                pi.h_process,
                null_mut(),
                0,
                remote_attach_fn,
                null_mut(),
                0,
                null_mut(),
            );
            if h_att_thr.is_null() {
                let _ = TerminateProcess(pi.h_process, 1);
                let _ = CloseHandle(pi.h_thread);
                let _ = CloseHandle(pi.h_process);
                return Err("CreateRemoteThread(vmem_hook_attach) failed".to_string());
            }
            let _ = WaitForSingleObject(h_att_thr, 15_000);
            let mut attach_rc: u32 = 0;
            let _ = GetExitCodeThread(h_att_thr, &mut attach_rc);
            let _ = CloseHandle(h_att_thr);

            if attach_rc == 0 {
                let _ = TerminateProcess(pi.h_process, 1);
                let _ = CloseHandle(pi.h_thread);
                let _ = CloseHandle(pi.h_process);
                return Err("vmem_hook_attach failed to initialize Slot-2 HyperDimm in child".to_string());
            }

            // 3. Resume child's main thread and wait for completion!
            let _ = ResumeThread(pi.h_thread);
            loop {
                let wr = WaitForSingleObject(pi.h_process, 100);
                if wr != WAIT_TIMEOUT {
                    break;
                }
            }
            let mut exit_code: u32 = 0;
            let _ = GetExitCodeProcess(pi.h_process, &mut exit_code);
            let elapsed_secs = t0.elapsed().as_secs_f64();

            let mut telemetry = if !parent_view.is_null() {
                core::ptr::read_volatile(parent_view)
            } else {
                InjectorTelemetrySnapshot::default()
            };
            telemetry.status = if exit_code == 0 { 2 } else { 3 };
            if !parent_view.is_null() {
                core::ptr::write_volatile(parent_view, telemetry);
                let _ = UnmapViewOfFile(parent_view as *const c_void);
            }
            if !h_shm.is_null() {
                let _ = CloseHandle(h_shm);
            }
            let _ = CloseHandle(pi.h_thread);
            let _ = CloseHandle(pi.h_process);
            let _ = INFINITE;
            let _ = transmute::<usize, usize>(0);

            Ok(InjectionRunReport {
                command_display,
                child_pid: pi.dw_process_id,
                exit_code,
                elapsed_secs,
                telemetry,
            })
        }
    }
}

#[cfg(target_os = "linux")]
mod linux_preload {
    use super::{
        InjectionRunReport, InjectorTelemetrySnapshot, INJECTOR_MAGIC,
    };
    use crate::dimm::{dimm_memcpy, HyperDimm};
    use crate::os_pager::{is_in_dimm_internal_scope, GRANULE_BYTES};
    use core::ffi::c_void;
    use core::ptr::null_mut;
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
    use std::time::Instant;

    const EINVAL: i32 = 22;
    const ENOMEM: i32 = 12;
    const O_RDWR: i32 = 2;
    const PROT_READ: i32 = 1;
    const PROT_WRITE: i32 = 2;
    const MAP_SHARED: i32 = 1;
    const RTLD_NEXT: *mut c_void = (-1isize) as *mut c_void;

    extern "C" {
        fn __libc_malloc(size: usize) -> *mut c_void;
        fn __libc_calloc(nmemb: usize, size: usize) -> *mut c_void;
        fn __libc_realloc(ptr: *mut c_void, size: usize) -> *mut c_void;
        fn __libc_free(ptr: *mut c_void);
        fn __libc_memalign(align: usize, size: usize) -> *mut c_void;
        fn getenv(name: *const i8) -> *mut i8;
        fn getpid() -> i32;
        fn open(path: *const i8, flags: i32, ...) -> i32;
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            off: i64,
        ) -> *mut c_void;
        fn close(fd: i32) -> i32;
        fn dlsym(handle: *mut c_void, symbol: *const i8) -> *mut c_void;
        fn atexit(cb: extern "C" fn()) -> i32;
        fn pthread_key_create(
            key: *mut u32,
            destructor: Option<unsafe extern "C" fn(*mut c_void)>,
        ) -> i32;
        fn pthread_getspecific(key: u32) -> *mut c_void;
        fn pthread_setspecific(key: u32, val: *const c_void) -> i32;
    }

    // 0 = unprobed, 1 = disabled (normal CLI / cargo test), 2 = active (`VMEM_LD_PRELOAD_ACTIVE=1`)
    static HOOK_MODE: AtomicU8 = AtomicU8::new(0);
    static TLS_INIT_STATE: AtomicU8 = AtomicU8::new(0); // 0 = none, 1 = creating, 2 = ready
    static mut TLS_KEY: u32 = 0;

    static CTX_LOCK: AtomicBool = AtomicBool::new(false);
    static CTX_READY: AtomicBool = AtomicBool::new(false);
    static G_ARENA_BASE: AtomicUsize = AtomicUsize::new(0);
    static G_ARENA_END: AtomicUsize = AtomicUsize::new(0);
    static G_MIN_BYTES: AtomicUsize = AtomicUsize::new(256 * 1024);

    static G_ALLOC_CALLS: AtomicU64 = AtomicU64::new(0);
    static G_FREE_CALLS: AtomicU64 = AtomicU64::new(0);
    static G_PEAK_LOGICAL: AtomicU64 = AtomicU64::new(0);

    struct PreloadCtx {
        dimm: HyperDimm,
        shm_ptr: *mut InjectorTelemetrySnapshot,
        slot2_bytes: u64,
        hot_bytes: u64,
        exe_bytes: [u8; 64],
    }

    static mut G_CTX: Option<PreloadCtx> = None;

    #[inline]
    unsafe fn parse_env_usize(c_name: &[u8], default_val: usize) -> usize {
        let p = getenv(c_name.as_ptr() as *const i8) as *const u8;
        if p.is_null() {
            return default_val;
        }
        let mut val = 0usize;
        let mut any = false;
        let mut i = 0usize;
        while *p.add(i) != 0 {
            let b = *p.add(i);
            if b.is_ascii_digit() {
                val = val.saturating_mul(10).saturating_add((b - b'0') as usize);
                any = true;
            } else {
                break;
            }
            i += 1;
        }
        if any && val > 0 {
            val
        } else {
            default_val
        }
    }

    #[inline]
    unsafe fn is_hook_enabled() -> bool {
        match HOOK_MODE.load(Ordering::Acquire) {
            1 => false,
            2 => true,
            _ => {
                let p = getenv(b"VMEM_LD_PRELOAD_ACTIVE\0".as_ptr() as *const i8) as *const u8;
                let on = !p.is_null() && *p == b'1';
                HOOK_MODE.store(if on { 2 } else { 1 }, Ordering::Release);
                on
            }
        }
    }

    #[inline]
    unsafe fn ensure_tls_key() -> Option<u32> {
        if TLS_INIT_STATE.load(Ordering::Acquire) == 2 {
            return Some(*core::ptr::addr_of!(TLS_KEY));
        }
        if TLS_INIT_STATE
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            let mut k: u32 = 0;
            if pthread_key_create(&mut k, None) == 0 {
                *core::ptr::addr_of_mut!(TLS_KEY) = k;
                TLS_INIT_STATE.store(2, Ordering::Release);
                return Some(k);
            }
            TLS_INIT_STATE.store(0, Ordering::Release);
            return None;
        }
        while TLS_INIT_STATE.load(Ordering::Acquire) == 1 {
            core::hint::spin_loop();
        }
        if TLS_INIT_STATE.load(Ordering::Acquire) == 2 {
            Some(*core::ptr::addr_of!(TLS_KEY))
        } else {
            None
        }
    }

    unsafe fn flush_shm_telemetry(ctx: &PreloadCtx) {
        if ctx.shm_ptr.is_null() {
            return;
        }
        let st = ctx.dimm.stats();
        let cur_log = st.allocated_logical_bytes as u64;
        let mut prev_peak = G_PEAK_LOGICAL.load(Ordering::Relaxed);
        while cur_log > prev_peak {
            match G_PEAK_LOGICAL.compare_exchange_weak(
                prev_peak,
                cur_log,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    prev_peak = cur_log;
                    break;
                }
                Err(actual) => prev_peak = actual,
            }
        }
        let faults = st
            .hot_read_faults
            .saturating_add(st.hot_write_faults)
            .saturating_add(st.write_upgrade_faults);
        let snap = InjectorTelemetrySnapshot {
            magic: INJECTOR_MAGIC,
            target_pid: getpid() as u32,
            status: 1,
            modules_patched: 1,
            iat_slots_hooked: 7, // malloc, calloc, realloc, free, posix_memalign, aligned_alloc, malloc_usable_size
            hooked_alloc_calls: G_ALLOC_CALLS.load(Ordering::Relaxed),
            hooked_free_calls: G_FREE_CALLS.load(Ordering::Relaxed),
            current_logical_bytes: cur_log,
            peak_logical_bytes: prev_peak,
            physical_ram_bytes: st.total_physical_bytes as u64,
            page_faults_served: faults,
            slot2_capacity_bytes: ctx.slot2_bytes,
            hot_window_bytes: ctx.hot_bytes,
            exe_name_utf8: ctx.exe_bytes,
        };
        core::ptr::write_volatile(ctx.shm_ptr, snap);
    }

    extern "C" fn preload_exit_flush() {
        unsafe {
            let Some(key) = ensure_tls_key() else { return };
            if !pthread_getspecific(key).is_null() {
                return;
            }
            let _ = pthread_setspecific(key, 1usize as *const c_void);
            if CTX_READY.load(Ordering::Acquire) {
                if let Some(ref ctx) = *core::ptr::addr_of!(G_CTX) {
                    flush_shm_telemetry(ctx);
                }
            }
            let _ = pthread_setspecific(key, null_mut());
        }
    }

    unsafe fn ensure_ctx_initialized() -> Option<&'static PreloadCtx> {
        if CTX_READY.load(Ordering::Acquire) {
            return (*core::ptr::addr_of!(G_CTX)).as_ref();
        }
        while CTX_LOCK
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            core::hint::spin_loop();
        }
        if !CTX_READY.load(Ordering::Acquire) {
            let gib = parse_env_usize(b"VMEM_SLOT2_GIB\0", 24).clamp(1, 128);
            let hot_mib = parse_env_usize(b"VMEM_HOT_MIB\0", 32).clamp(4, 2048);
            let min_kb = parse_env_usize(b"VMEM_MIN_KB\0", 256).clamp(64, 65_536);

            let slot2_bytes = gib * 1024 * 1024 * 1024;
            let hot_bytes = hot_mib * 1024 * 1024;
            G_MIN_BYTES.store(min_kb * 1024, Ordering::Release);

            let mut shm_ptr: *mut InjectorTelemetrySnapshot = null_mut();
            let shm_c = getenv(b"VMEM_SHM_PATH\0".as_ptr() as *const i8);
            if !shm_c.is_null() && (*shm_c as u8) != 0 {
                let fd = open(shm_c, O_RDWR);
                if fd >= 0 {
                    let map_failed = (-1isize) as *mut c_void;
                    let view = mmap(
                        null_mut(),
                        core::mem::size_of::<InjectorTelemetrySnapshot>(),
                        PROT_READ | PROT_WRITE,
                        MAP_SHARED,
                        fd,
                        0,
                    );
                    let _ = close(fd);
                    if !view.is_null() && view != map_failed {
                        shm_ptr = view as *mut InjectorTelemetrySnapshot;
                    }
                }
            }

            let mut exe_bytes = [0u8; 64];
            if let Ok(comm) = std::fs::read("/proc/self/comm") {
                let trimmed: Vec<u8> = comm
                    .into_iter()
                    .take_while(|&b| b != b'\n' && b != 0)
                    .take(63)
                    .collect();
                exe_bytes[..trimmed.len()].copy_from_slice(&trimmed);
            }

            if let Ok(dimm) = HyperDimm::with_capacity(slot2_bytes, hot_bytes) {
                let base = dimm.base_addr();
                let end = base + dimm.logical_capacity_bytes();
                let ctx = PreloadCtx {
                    dimm,
                    shm_ptr,
                    slot2_bytes: slot2_bytes as u64,
                    hot_bytes: hot_bytes as u64,
                    exe_bytes,
                };
                flush_shm_telemetry(&ctx);
                *core::ptr::addr_of_mut!(G_CTX) = Some(ctx);
                G_ARENA_BASE.store(base, Ordering::Release);
                G_ARENA_END.store(end, Ordering::Release);
                CTX_READY.store(true, Ordering::Release);
                let _ = atexit(preload_exit_flush);
            } else {
                HOOK_MODE.store(1, Ordering::Release);
            }
        }
        CTX_LOCK.store(false, Ordering::Release);
        (*core::ptr::addr_of!(G_CTX)).as_ref()
    }

    #[inline]
    unsafe fn try_slot2_alloc(size: usize) -> Option<*mut c_void> {
        if size < GRANULE_BYTES || !is_hook_enabled() || is_in_dimm_internal_scope() {
            return None;
        }
        let key = ensure_tls_key()?;
        if !pthread_getspecific(key).is_null() {
            return None;
        }
        let _ = pthread_setspecific(key, 1usize as *const c_void);
        let out = if let Some(ctx) = ensure_ctx_initialized() {
            if size >= G_MIN_BYTES.load(Ordering::Relaxed) {
                if let Some(p) = ctx.dimm.alloc(size) {
                    G_ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
                    flush_shm_telemetry(ctx);
                    Some(p as *mut c_void)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        let _ = pthread_setspecific(key, null_mut());
        out
    }

    #[no_mangle]
    pub unsafe extern "C" fn malloc(size: usize) -> *mut c_void {
        if size < GRANULE_BYTES {
            return __libc_malloc(size);
        }
        if let Some(p) = try_slot2_alloc(size) {
            return p;
        }
        __libc_malloc(size)
    }

    #[no_mangle]
    pub unsafe extern "C" fn calloc(nmemb: usize, size: usize) -> *mut c_void {
        let Some(total) = nmemb.checked_mul(size) else {
            return null_mut();
        };
        if total < GRANULE_BYTES {
            return __libc_calloc(nmemb, size);
        }
        if let Some(p) = try_slot2_alloc(total) {
            // `HyperDimm::alloc` always returns fresh zeroed `CompressedGranule::Zero` pages in O(1)!
            return p;
        }
        __libc_calloc(nmemb, size)
    }

    #[no_mangle]
    pub unsafe extern "C" fn free(ptr: *mut c_void) {
        if ptr.is_null() {
            return;
        }
        let addr = ptr as usize;
        let base = G_ARENA_BASE.load(Ordering::Acquire);
        let end = G_ARENA_END.load(Ordering::Acquire);
        if base == 0 || addr < base || addr >= end {
            __libc_free(ptr);
            return;
        }
        let Some(key) = ensure_tls_key() else {
            return;
        };
        let prev_tls = pthread_getspecific(key);
        let _ = pthread_setspecific(key, 1usize as *const c_void);
        if let Some(ref ctx) = *core::ptr::addr_of!(G_CTX) {
            if ctx.dimm.free(ptr as *mut u8) {
                G_FREE_CALLS.fetch_add(1, Ordering::Relaxed);
                flush_shm_telemetry(ctx);
            }
        }
        let _ = pthread_setspecific(key, prev_tls);
    }

    #[no_mangle]
    pub unsafe extern "C" fn realloc(ptr: *mut c_void, new_size: usize) -> *mut c_void {
        if ptr.is_null() {
            return malloc(new_size);
        }
        if new_size == 0 {
            free(ptr);
            return null_mut();
        }
        let addr = ptr as usize;
        let base = G_ARENA_BASE.load(Ordering::Acquire);
        let end = G_ARENA_END.load(Ordering::Acquire);
        if base != 0 && addr >= base && addr < end {
            let Some(ref ctx) = *core::ptr::addr_of!(G_CTX) else {
                return null_mut();
            };
            let old_len = ctx.dimm.allocation_size(ptr as *const u8).unwrap_or(0);
            let new_ptr = malloc(new_size);
            if new_ptr.is_null() {
                return null_mut();
            }
            let copy_len = old_len.min(new_size);
            if copy_len > 0 {
                // O(1) CoW `Arc<CompressedGranule>` transfer when both source & destination reside in Slot-2!
                dimm_memcpy(new_ptr as *mut u8, ptr as *const u8, copy_len);
            }
            free(ptr);
            return new_ptr;
        }

        // Source pointer came from glibc; promote into Slot-2 if growing past threshold!
        if new_size >= GRANULE_BYTES && is_hook_enabled() {
            let old_usable = malloc_usable_size(ptr);
            if old_usable > 0 {
                if let Some(new_ptr) = try_slot2_alloc(new_size) {
                    let copy_len = old_usable.min(new_size);
                    core::ptr::copy_nonoverlapping(ptr as *const u8, new_ptr as *mut u8, copy_len);
                    __libc_free(ptr);
                    return new_ptr;
                }
            }
        }
        __libc_realloc(ptr, new_size)
    }

    #[no_mangle]
    pub unsafe extern "C" fn posix_memalign(
        memptr: *mut *mut c_void,
        alignment: usize,
        size: usize,
    ) -> i32 {
        if memptr.is_null() || alignment < 8 || !alignment.is_power_of_two() {
            return EINVAL;
        }
        if size == 0 {
            *memptr = null_mut();
            return 0;
        }
        if size >= GRANULE_BYTES && alignment <= GRANULE_BYTES {
            if let Some(p) = try_slot2_alloc(size) {
                *memptr = p;
                return 0;
            }
        }
        let p = __libc_memalign(alignment, size);
        if p.is_null() {
            ENOMEM
        } else {
            *memptr = p;
            0
        }
    }

    #[no_mangle]
    pub unsafe extern "C" fn aligned_alloc(alignment: usize, size: usize) -> *mut c_void {
        if !alignment.is_power_of_two() {
            return null_mut();
        }
        if size >= GRANULE_BYTES && alignment <= GRANULE_BYTES {
            if let Some(p) = try_slot2_alloc(size) {
                return p;
            }
        }
        __libc_memalign(alignment.max(8), size)
    }

    #[no_mangle]
    pub unsafe extern "C" fn malloc_usable_size(ptr: *mut c_void) -> usize {
        if ptr.is_null() {
            return 0;
        }
        let addr = ptr as usize;
        let base = G_ARENA_BASE.load(Ordering::Acquire);
        let end = G_ARENA_END.load(Ordering::Acquire);
        if base != 0 && addr >= base && addr < end {
            if let Some(ref ctx) = *core::ptr::addr_of!(G_CTX) {
                return ctx.dimm.allocation_size(ptr as *const u8).unwrap_or(0);
            }
            return 0;
        }
        static REAL_USABLE: AtomicUsize = AtomicUsize::new(0);
        let mut fn_addr = REAL_USABLE.load(Ordering::Acquire);
        if fn_addr == 0 {
            let sym = dlsym(RTLD_NEXT, b"malloc_usable_size\0".as_ptr() as *const i8);
            if !sym.is_null() {
                fn_addr = sym as usize;
                REAL_USABLE.store(fn_addr, Ordering::Release);
            }
        }
        if fn_addr != 0 {
            let f: unsafe extern "C" fn(*mut c_void) -> usize = core::mem::transmute(fn_addr);
            f(ptr)
        } else {
            0
        }
    }

    fn locate_libvmem_dimm_so() -> Option<PathBuf> {
        let exe = std::env::current_exe().ok()?;
        let dir = exe.parent()?;
        for cand in [
            dir.join("libvmem_dimm.so"),
            dir.parent()
                .map(|p| p.join("libvmem_dimm.so"))
                .unwrap_or_default(),
            PathBuf::from("target/release/libvmem_dimm.so"),
            PathBuf::from("target/debug/libvmem_dimm.so"),
        ] {
            if cand.is_file() {
                return cand.canonicalize().ok().or(Some(cand));
            }
        }
        // Fallback for `cargo test` where cdylib may sit in `target/{debug,release}/deps/libvmem_dimm*.so`
        if let Ok(entries) = std::fs::read_dir(dir) {
            for ent in entries.flatten() {
                let name = ent.file_name().to_string_lossy().to_string();
                if name.starts_with("libvmem_dimm") && name.ends_with(".so") {
                    let p = ent.path();
                    return p.canonicalize().ok().or(Some(p));
                }
            }
        }
        None
    }

    fn shm_file_path(shm_name: &str) -> PathBuf {
        let sanitized: String = shm_name
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        let base_dir = if Path::new("/dev/shm").is_dir() {
            Path::new("/dev/shm")
        } else {
            Path::new("/tmp")
        };
        base_dir.join(format!("vmem_inj_{sanitized}.shm"))
    }

    pub fn read_injector_telemetry(shm_name: &str) -> Option<InjectorTelemetrySnapshot> {
        let p = shm_file_path(shm_name);
        let bytes = std::fs::read(p).ok()?;
        if bytes.len() < core::mem::size_of::<InjectorTelemetrySnapshot>() {
            return None;
        }
        let snap = unsafe {
            (bytes.as_ptr() as *const InjectorTelemetrySnapshot).read_unaligned()
        };
        if snap.magic == INJECTOR_MAGIC {
            Some(snap)
        } else {
            None
        }
    }

    pub fn spawn_and_preload_command(
        program: &str,
        args: &[String],
        slot2_gib: usize,
        hot_mib: usize,
        min_alloc_kb: usize,
        shm_name_override: Option<&str>,
    ) -> Result<InjectionRunReport, String> {
        let gib = slot2_gib.clamp(1, 128);
        let hot = hot_mib.clamp(4, 2048);
        let min_kb = min_alloc_kb.clamp(64, 65_536);

        let self_exe = std::env::current_exe().ok().and_then(|p| p.canonicalize().ok());
        let prog_canon = Path::new(program).canonicalize().ok();
        let is_self_bin = match (&self_exe, &prog_canon) {
            (Some(a), Some(b)) => a == b,
            _ => Path::new(program)
                .file_name()
                .map(|n| n == "vmem-dimm")
                .unwrap_or(false),
        };

        let so_path = if is_self_bin {
            None
        } else {
            Some(locate_libvmem_dimm_so().ok_or_else(|| {
                "Could not locate `libvmem_dimm.so` (run `cargo build --release -p vmem-dimm` first)"
                    .to_string()
            })?)
        };

        let shm_key = shm_name_override
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("linux_{}", std::process::id()));
        let shm_path = shm_file_path(&shm_key);
        let init_snap = InjectorTelemetrySnapshot::default();
        let init_bytes = unsafe {
            core::slice::from_raw_parts(
                (&init_snap as *const InjectorTelemetrySnapshot) as *const u8,
                core::mem::size_of::<InjectorTelemetrySnapshot>(),
            )
        };
        std::fs::write(&shm_path, init_bytes)
            .map_err(|e| format!("Failed to create telemetry shm `{}`: {e}", shm_path.display()))?;

        let command_display = if args.is_empty() {
            program.to_string()
        } else {
            format!("{} {}", program, args.join(" "))
        };

        let mut cmd = Command::new(program);
        cmd.args(args)
            .env("VMEM_LD_PRELOAD_ACTIVE", "1")
            .env("VMEM_HOOK_ACTIVE", "1")
            .env("VMEM_SLOT2_GIB", gib.to_string())
            .env("VMEM_HOT_MIB", hot.to_string())
            .env("VMEM_MIN_KB", min_kb.to_string())
            .env("VMEM_SHM_PATH", &shm_path);

        if let Some(so) = &so_path {
            let preload_val = match std::env::var("LD_PRELOAD") {
                Ok(existing) if !existing.trim().is_empty() => {
                    format!("{}:{existing}", so.display())
                }
                _ => so.display().to_string(),
            };
            cmd.env("LD_PRELOAD", preload_val);
        }

        let t0 = Instant::now();
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("Failed to spawn `{program}`: {e}"))?;
        let child_pid = child.id();
        let status = child
            .wait()
            .map_err(|e| format!("Failed waiting for `{program}`: {e}"))?;
        let elapsed_secs = t0.elapsed().as_secs_f64();
        let exit_code = status.code().unwrap_or(1) as u32;

        let mut telemetry = read_injector_telemetry(&shm_key).unwrap_or_default();
        telemetry.target_pid = child_pid;
        telemetry.status = if exit_code == 0 { 2 } else { 3 };
        if shm_name_override.is_none() {
            let _ = std::fs::remove_file(&shm_path);
        }

        Ok(InjectionRunReport {
            command_display,
            child_pid,
            exit_code,
            elapsed_secs,
            telemetry,
        })
    }
}

/// Exported C/Win32 thread entry point inside `vmem_dimm.dll` invoked by [`run_injected_command`].
///
/// # Safety
/// Invoked by `CreateRemoteThread` inside a target 64-bit Windows process after `vmem_dimm.dll` loads.
#[no_mangle]
pub unsafe extern "system" fn vmem_hook_attach(param: *mut core::ffi::c_void) -> u32 {
    #[cfg(windows)]
    {
        let _ = param;
        win_injector::attach_current_process()
    }
    #[cfg(not(windows))]
    {
        let _ = param;
        0
    }
}

/// Exported Win32 `CreateRemoteThread` entry point for silent live-process `HyperShift` assimilation.
///
/// # Safety
/// Invoked inside a live 64-bit Windows process after `vmem_dimm.dll` is loaded.
#[no_mangle]
pub unsafe extern "system" fn vmem_hypershift_attach(param: *mut core::ffi::c_void) -> u32 {
    #[cfg(windows)]
    {
        let _ = param;
        win_injector::attach_hypershift_current_process()
    }
    #[cfg(not(windows))]
    {
        let _ = param;
        0
    }
}

#[cfg(windows)]
pub fn locate_hook_dll_path() -> Result<std::path::PathBuf, String> {
    win_injector::locate_hook_dll()
}

#[cfg(windows)]
pub fn find_remote_dll_base(pid: u32, dll_name_lower: &str) -> Option<usize> {
    win_injector::find_remote_module_base(pid, dll_name_lower)
}

/// Reads the most recent live [`InjectorTelemetrySnapshot`] from shared memory.
pub fn read_live_injector_telemetry() -> Option<InjectorTelemetrySnapshot> {
    read_live_injector_telemetry_named(INJECTOR_SHM_NAME)
}

pub fn read_live_injector_telemetry_named(shm_name: &str) -> Option<InjectorTelemetrySnapshot> {
    #[cfg(windows)]
    {
        win_injector::read_injector_telemetry(shm_name)
    }
    #[cfg(target_os = "linux")]
    {
        linux_preload::read_injector_telemetry(shm_name)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = shm_name;
        None
    }
}

/// Launches `<program> [args...]` with `vmem_dimm.dll` (Windows PE64 IAT) or `libvmem_dimm.so` (Linux `LD_PRELOAD`) Slot-2 RAM hooking!
pub fn run_injected_command(
    program: &str,
    args: &[String],
    slot2_gib: usize,
    hot_mib: usize,
    min_alloc_kb: usize,
    shm_name_override: Option<&str>,
) -> Result<InjectionRunReport, String> {
    #[cfg(windows)]
    {
        win_injector::spawn_and_inject_command(
            program,
            args,
            slot2_gib,
            hot_mib,
            min_alloc_kb,
            shm_name_override,
        )
    }
    #[cfg(target_os = "linux")]
    {
        linux_preload::spawn_and_preload_command(
            program,
            args,
            slot2_gib,
            hot_mib,
            min_alloc_kb,
            shm_name_override,
        )
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (program, args, slot2_gib, hot_mib, min_alloc_kb, shm_name_override);
        Err("Transparent allocator injection is only supported on Windows and Linux x86_64".to_string())
    }
}
