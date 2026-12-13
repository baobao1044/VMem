// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Layer 3: Native OS RAM Telemetry & Safe Working-Set Optimizer (`Windows 11` & `Linux x86_64`).
//!
//! Pure `std` Rust implementation with zero external crate dependencies:
//! - On `#[cfg(windows)]`: direct `extern "system"` FFI to `kernel32` and `user32` with strict
//!   Win32 HANDLE RAII and fail-closed protection for foreground and critical Windows processes.
//! - On `#[cfg(unix)]`: direct Linux `/proc` & `/sys` kernel telemetry (`/proc/meminfo`,
//!   `/sys/devices/system/cpu/cpu*/cache/index*`, `/proc/<pid>/{statm,status,stat,comm}`)
//!   and safe non-root glibc `malloc_trim` self-reclamation.

#[cfg(not(any(windows, unix)))]
compile_error!("hyperram_win11 only supports Windows and Unix targets.");

use core::ptr::NonNull;
use std::sync::OnceLock;
use std::time::Instant;

#[cfg(windows)]
use core::ffi::c_void;
#[cfg(windows)]
use core::mem::{size_of, zeroed};
#[cfg(windows)]
use core::ptr::null_mut;
#[cfg(windows)]
use std::collections::HashMap;

#[cfg(unix)]
use std::collections::HashSet;

#[cfg(windows)]
type Handle = *mut c_void;
#[cfg(windows)]
type Hwnd = *mut c_void;

#[cfg(windows)]
const INVALID_HANDLE_VALUE: Handle = (-1isize) as Handle;

#[cfg(windows)]
const ERROR_INSUFFICIENT_BUFFER: u32 = 122;

#[cfg(windows)]
const RELATION_PROCESSOR_CORE: u32 = 0;
#[cfg(windows)]
const RELATION_CACHE: u32 = 2;

#[cfg(windows)]
const CACHE_UNIFIED: u32 = 0;
#[cfg(windows)]
const CACHE_DATA: u32 = 2;

#[cfg(windows)]
const PROCESS_VM_READ: u32 = 0x0010;
#[cfg(windows)]
const PROCESS_SET_QUOTA: u32 = 0x0100;
#[cfg(windows)]
const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;

#[cfg(windows)]
const PROCESS_NAME_WIN32: u32 = 0;
#[cfg(windows)]
const PROCESS_NAME_NATIVE: u32 = 1;

#[cfg(windows)]
const TH32CS_SNAPPROCESS: u32 = 0x0000_0002;
#[cfg(windows)]
const MAX_PATH: usize = 260;

#[cfg(windows)]
const TOKEN_QUERY: u32 = 0x0008;
#[cfg(windows)]
const TOKEN_ADJUST_PRIVILEGES: u32 = 0x0020;
#[cfg(windows)]
const SE_PRIVILEGE_ENABLED: u32 = 0x0000_0002;
#[cfg(windows)]
const ERROR_NOT_ALL_ASSIGNED: u32 = 1300;

#[cfg(windows)]
const MEM_COMMIT: u32 = 0x0000_1000;
#[cfg(windows)]
const MEM_RESERVE: u32 = 0x0000_2000;
#[cfg(windows)]
const MEM_RELEASE: u32 = 0x0000_8000;
#[cfg(windows)]
const MEM_LARGE_PAGES: u32 = 0x2000_0000;
#[cfg(windows)]
const PAGE_READWRITE: u32 = 0x04;

/// Hardware 2 MiB Large-Page / Transparent HugePage granule size (2,097,152 bytes).
pub const LARGE_PAGE_BYTES: usize = 2 * 1024 * 1024;

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;

/// Critical system processes that must NEVER have their working sets trimmed.
const CRITICAL_WINDOWS_PROCESSES: &[&str] = &[
    "smss.exe",
    "csrss.exe",
    "wininit.exe",
    "services.exe",
    "lsass.exe",
    "winlogon.exe",
    "dwm.exe",
    "svchost.exe",
    "MemCompression",
    "MemCompression.exe",
    "System",
    "Registry",
    "Secure System",
    "systemd",
    "init",
    "kthreadd",
    "journald",
    "systemd-journald",
    "udevd",
    "systemd-udevd",
    "dbus-daemon",
    "sshd",
    "containerd",
    "dockerd",
];

#[cfg(windows)]
#[repr(C)]
struct MemoryStatusEx {
    dw_length: u32,
    dw_memory_load: u32,
    ull_total_phys: u64,
    ull_avail_phys: u64,
    ull_total_page_file: u64,
    ull_avail_page_file: u64,
    ull_total_virtual: u64,
    ull_avail_virtual: u64,
    ull_avail_extended_virtual: u64,
}

#[cfg(windows)]
#[repr(C)]
#[derive(Clone, Copy)]
struct CacheDescriptor {
    level: u8,
    associativity: u8,
    line_size: u16,
    size: u32,
    cache_type: u32,
}

#[cfg(windows)]
#[repr(C)]
#[derive(Clone, Copy)]
union ProcessorInfoUnion {
    processor_core_flags: u8,
    numa_node_number: u32,
    cache: CacheDescriptor,
    reserved: [u64; 2],
}

#[cfg(windows)]
#[repr(C)]
#[derive(Clone, Copy)]
struct SystemLogicalProcessorInformation {
    processor_mask: usize,
    relationship: u32,
    info: ProcessorInfoUnion,
}

#[cfg(windows)]
#[repr(C)]
struct ProcessMemoryCountersEx {
    cb: u32,
    page_fault_count: u32,
    peak_working_set_size: usize,
    working_set_size: usize,
    quota_peak_paged_pool_usage: usize,
    quota_paged_pool_usage: usize,
    quota_peak_non_paged_pool_usage: usize,
    quota_non_paged_pool_usage: usize,
    pagefile_usage: usize,
    peak_pagefile_usage: usize,
    private_usage: usize,
}

#[cfg(windows)]
#[repr(C)]
struct ProcessEntry32W {
    dw_size: u32,
    cnt_usage: u32,
    th32_process_id: u32,
    th32_default_heap_id: usize,
    th32_module_id: u32,
    cnt_threads: u32,
    th32_parent_process_id: u32,
    pc_pri_class_base: i32,
    dw_flags: u32,
    sz_exe_file: [u16; MAX_PATH],
}

#[cfg(windows)]
#[repr(C)]
#[derive(Clone, Copy)]
struct Luid {
    low_part: u32,
    high_part: i32,
}

#[cfg(windows)]
#[repr(C)]
#[derive(Clone, Copy)]
struct LuidAndAttributes {
    luid: Luid,
    attributes: u32,
}

#[cfg(windows)]
#[repr(C)]
struct TokenPrivileges {
    privilege_count: u32,
    privileges: [LuidAndAttributes; 1],
}

#[cfg(all(windows, target_pointer_width = "64"))]
const _: () = {
    assert!(size_of::<MemoryStatusEx>() == 64);
    assert!(size_of::<CacheDescriptor>() == 12);
    assert!(size_of::<ProcessorInfoUnion>() == 16);
    assert!(size_of::<SystemLogicalProcessorInformation>() == 32);
    assert!(size_of::<ProcessMemoryCountersEx>() == 80);
    assert!(size_of::<ProcessEntry32W>() == 568);
    assert!(size_of::<Luid>() == 8);
    assert!(size_of::<LuidAndAttributes>() == 12);
    assert!(size_of::<TokenPrivileges>() == 16);
};

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    fn GetLogicalProcessorInformation(
        buffer: *mut SystemLogicalProcessorInformation,
        returned_length: *mut u32,
    ) -> i32;
    fn K32EnumProcesses(lpid_process: *mut u32, cb: u32, lpcb_needed: *mut u32) -> i32;
    fn OpenProcess(dw_desired_access: u32, b_inherit_handle: i32, dw_process_id: u32) -> Handle;
    fn CloseHandle(h_object: Handle) -> i32;
    fn K32GetProcessMemoryInfo(
        process: Handle,
        ppsmem_counters: *mut ProcessMemoryCountersEx,
        cb: u32,
    ) -> i32;
    fn QueryFullProcessImageNameW(
        h_process: Handle,
        dw_flags: u32,
        lp_exe_name: *mut u16,
        lpdw_size: *mut u32,
    ) -> i32;
    fn K32EmptyWorkingSet(h_process: Handle) -> i32;
    fn GetCurrentProcess() -> Handle;
    fn GetCurrentProcessId() -> u32;
    fn GetCurrentThread() -> Handle;
    fn SetThreadAffinityMask(h_thread: Handle, dw_thread_affinity_mask: usize) -> usize;
    fn GetLastError() -> u32;
    fn SetLastError(dw_err_code: u32);
    fn GetLargePageMinimum() -> usize;
    fn VirtualAlloc(
        lp_address: *mut c_void,
        dw_size: usize,
        fl_allocation_type: u32,
        fl_protect: u32,
    ) -> *mut c_void;
    fn VirtualFree(lp_address: *mut c_void, dw_size: usize, dw_free_type: u32) -> i32;
    fn CreateToolhelp32Snapshot(dw_flags: u32, th32_process_id: u32) -> Handle;
    fn Process32FirstW(h_snapshot: Handle, lppe: *mut ProcessEntry32W) -> i32;
    fn Process32NextW(h_snapshot: Handle, lppe: *mut ProcessEntry32W) -> i32;
}

#[cfg(windows)]
#[link(name = "advapi32")]
extern "system" {
    fn OpenProcessToken(
        process_handle: Handle,
        desired_access: u32,
        token_handle: *mut Handle,
    ) -> i32;
    fn LookupPrivilegeValueW(
        lp_system_name: *const u16,
        lp_name: *const u16,
        lp_luid: *mut Luid,
    ) -> i32;
    fn AdjustTokenPrivileges(
        token_handle: Handle,
        disable_all_privileges: i32,
        new_state: *const TokenPrivileges,
        buffer_length: u32,
        previous_state: *mut TokenPrivileges,
        return_length: *mut u32,
    ) -> i32;
}

#[cfg(windows)]
#[link(name = "user32")]
extern "system" {
    fn GetForegroundWindow() -> Hwnd;
    fn GetWindowThreadProcessId(h_wnd: Hwnd, lpdw_process_id: *mut u32) -> u32;
}

#[cfg(unix)]
extern "C" {
    fn sysconf(name: i32) -> isize;
}

#[cfg(all(unix, target_os = "linux", target_env = "gnu"))]
extern "C" {
    fn malloc_trim(pad: usize) -> i32;
}

#[cfg(all(unix, target_os = "linux"))]
extern "C" {
    fn mmap(
        addr: *mut core::ffi::c_void,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: isize,
    ) -> *mut core::ffi::c_void;
    fn munmap(addr: *mut core::ffi::c_void, length: usize) -> i32;
    fn madvise(addr: *mut core::ffi::c_void, length: usize, advice: i32) -> i32;
    fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const usize) -> i32;
    fn sched_getaffinity(pid: i32, cpusetsize: usize, mask: *mut usize) -> i32;
}

/// RAII wrapper around an owned Win32 `HANDLE` ensuring `CloseHandle` is always called on drop.
#[cfg(windows)]
struct OwnedHandle(Handle);

#[cfg(windows)]
impl OwnedHandle {
    #[inline]
    fn from_raw(h: Handle) -> Option<Self> {
        if h.is_null() || h == INVALID_HANDLE_VALUE {
            None
        } else {
            Some(Self(h))
        }
    }

    #[inline]
    fn open_process(desired_access: u32, pid: u32) -> Option<Self> {
        // SAFETY: `OpenProcess` is safe to call with any access mask and PID; returns NULL on error.
        let h = unsafe { OpenProcess(desired_access, 0, pid) };
        Self::from_raw(h)
    }

    #[inline]
    fn raw(&self) -> Handle {
        self.0
    }
}

#[cfg(windows)]
impl Drop for OwnedHandle {
    fn drop(&mut self) {
        if !self.0.is_null() && self.0 != INVALID_HANDLE_VALUE {
            // SAFETY: `self.0` is a valid owned Win32 handle acquired by this guard and closed once.
            unsafe {
                let _ = CloseHandle(self.0);
            }
        }
    }
}

/// System-wide physical RAM and commit charge telemetry snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SystemRamSnapshot {
    pub memory_load_pct: u32,
    pub total_phys_bytes: u64,
    pub avail_phys_bytes: u64,
    pub total_commit_bytes: u64,
    pub avail_commit_bytes: u64,
    pub flex_mode_single_channel_risk: bool,
}

/// CPU cache hierarchy and core/thread counts detected via native OS topology APIs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuCacheTopology {
    pub l1d_total_kb: usize,
    pub l2_total_kb: usize,
    pub l3_total_kb: usize,
    pub physical_cores: usize,
    pub logical_cpus: usize,
}

/// Per-process physical working set and private commit telemetry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProcessRamInfo {
    pub pid: u32,
    pub name: String,
    pub working_set_bytes: u64,
    pub peak_working_set_bytes: u64,
    pub private_commit_bytes: u64,
    pub page_faults: u32,
    pub is_foreground: bool,
}

/// Summary of an idle background working-set reclamation pass (dry-run or live).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReclaimReport {
    pub dry_run: bool,
    pub inspected_processes: usize,
    pub eligible_processes: usize,
    pub trimmed_processes: usize,
    pub estimated_or_freed_bytes: i64,
    pub avail_phys_before: u64,
    pub avail_phys_after: u64,
}

#[cfg(windows)]
#[inline]
fn last_win32_error() -> u32 {
    // SAFETY: Thread-local Win32 error retrieval takes no arguments and is always safe.
    unsafe { GetLastError() }
}

fn extract_basename(path: &str) -> &str {
    path.rsplit(['\\', '/']).next().unwrap_or(path).trim()
}

fn is_protected_process_name(name_or_path: &str) -> bool {
    let base = extract_basename(name_or_path);
    if base.is_empty() {
        return true;
    }
    CRITICAL_WINDOWS_PROCESSES
        .iter()
        .any(|critical| base.eq_ignore_ascii_case(critical))
}

#[inline]
fn is_protected_pid(pid: u32, current_pid: u32, foreground_pid: Option<u32>) -> bool {
    #[cfg(windows)]
    {
        pid == 0 || pid == 4 || pid == current_pid || foreground_pid == Some(pid)
    }
    #[cfg(unix)]
    {
        pid == 0
            || pid == 1
            || pid == 2
            || pid == 4
            || pid == current_pid
            || foreground_pid == Some(pid)
    }
}

/// Queries system-wide physical memory and commit charge via `GlobalMemoryStatusEx` (Windows)
/// or `/proc/meminfo` (Linux).
///
/// Sets `flex_mode_single_channel_risk = true` when used physical RAM exceeds 8 GiB
/// (spilling past an 8 GiB dual-channel Flex-Mode boundary) or available commit drops below 4 GiB.
#[cfg(windows)]
pub fn query_system_ram() -> Result<SystemRamSnapshot, String> {
    let mut status = MemoryStatusEx {
        dw_length: size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };

    // SAFETY: `status` is properly sized and `dw_length` is initialized to `sizeof(MEMORYSTATUSEX)`.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    if ok == 0 {
        return Err(format!(
            "GlobalMemoryStatusEx failed with Win32 error {}",
            last_win32_error()
        ));
    }

    let used_phys_bytes = status.ull_total_phys.saturating_sub(status.ull_avail_phys);
    let flex_mode_single_channel_risk =
        used_phys_bytes > 8 * GIB || status.ull_avail_page_file < 4 * GIB;

    Ok(SystemRamSnapshot {
        memory_load_pct: status.dw_memory_load,
        total_phys_bytes: status.ull_total_phys,
        avail_phys_bytes: status.ull_avail_phys,
        total_commit_bytes: status.ull_total_page_file,
        avail_commit_bytes: status.ull_avail_page_file,
        flex_mode_single_channel_risk,
    })
}

/// Queries system-wide physical memory and commit charge from Linux `/proc/meminfo`.
#[cfg(unix)]
pub fn query_system_ram() -> Result<SystemRamSnapshot, String> {
    let content = std::fs::read_to_string("/proc/meminfo")
        .map_err(|e| format!("failed to read /proc/meminfo: {e}"))?;

    let mut mem_total_kb: Option<u64> = None;
    let mut mem_avail_kb: Option<u64> = None;
    let mut mem_free_kb: u64 = 0;
    let mut buffers_kb: u64 = 0;
    let mut cached_kb: u64 = 0;
    let mut swap_total_kb: u64 = 0;
    let mut swap_free_kb: u64 = 0;
    let mut commit_limit_kb: Option<u64> = None;
    let mut committed_as_kb: Option<u64> = None;

    for line in content.lines() {
        let Some((key, rest)) = line.split_once(':') else {
            continue;
        };
        let val_kb = rest
            .split_whitespace()
            .next()
            .and_then(|tok| tok.parse::<u64>().ok());
        let Some(v) = val_kb else {
            continue;
        };
        match key.trim() {
            "MemTotal" => mem_total_kb = Some(v),
            "MemAvailable" => mem_avail_kb = Some(v),
            "MemFree" => mem_free_kb = v,
            "Buffers" => buffers_kb = v,
            "Cached" => cached_kb = v,
            "SwapTotal" => swap_total_kb = v,
            "SwapFree" => swap_free_kb = v,
            "CommitLimit" => commit_limit_kb = Some(v),
            "Committed_AS" => committed_as_kb = Some(v),
            _ => {}
        }
    }

    let total_kb = mem_total_kb
        .filter(|&v| v > 0)
        .ok_or_else(|| "MemTotal missing or zero in /proc/meminfo".to_string())?;
    let raw_avail_kb = mem_avail_kb.unwrap_or_else(|| {
        mem_free_kb
            .saturating_add(buffers_kb)
            .saturating_add(cached_kb)
    });
    let avail_kb = raw_avail_kb.min(total_kb).max(1);

    let total_phys_bytes = total_kb.saturating_mul(1024);
    let avail_phys_bytes = avail_kb.saturating_mul(1024).min(total_phys_bytes);
    let used_phys_bytes = total_phys_bytes.saturating_sub(avail_phys_bytes);

    let memory_load_pct = (((used_phys_bytes as u128) * 100) / (total_phys_bytes as u128))
        .min(100) as u32;

    let phys_plus_swap = total_phys_bytes.saturating_add(swap_total_kb.saturating_mul(1024));
    let avail_phys_plus_swap = avail_phys_bytes.saturating_add(swap_free_kb.saturating_mul(1024));

    let total_commit_bytes = match commit_limit_kb {
        Some(cl_kb) => cl_kb.saturating_mul(1024).max(phys_plus_swap),
        None => phys_plus_swap,
    };

    let avail_commit_bytes = match (commit_limit_kb, committed_as_kb) {
        (Some(cl_kb), Some(cas_kb)) => {
            let cl_bytes = cl_kb.saturating_mul(1024);
            let cas_bytes = cas_kb.saturating_mul(1024);
            if total_commit_bytes > cl_bytes {
                total_commit_bytes
                    .saturating_sub(cas_bytes)
                    .min(avail_phys_plus_swap.max(cl_bytes.saturating_sub(cas_bytes)))
            } else {
                cl_bytes.saturating_sub(cas_bytes)
            }
        }
        _ => avail_phys_plus_swap,
    };

    let flex_mode_single_channel_risk =
        used_phys_bytes > 8 * GIB || avail_commit_bytes < 4 * GIB;

    Ok(SystemRamSnapshot {
        memory_load_pct,
        total_phys_bytes,
        avail_phys_bytes,
        total_commit_bytes,
        avail_commit_bytes,
        flex_mode_single_channel_risk,
    })
}

/// Queries physical CPU core count, logical hardware threads, and total L1d/L2/L3 cache sizes
/// in KiB via `GetLogicalProcessorInformation`.
#[cfg(windows)]
pub fn query_cpu_caches() -> Result<CpuCacheTopology, String> {
    let mut returned_bytes: u32 = 0;

    // SAFETY: Probing required buffer byte length with NULL pointer per Win32 contract.
    let first_ok = unsafe { GetLogicalProcessorInformation(null_mut(), &mut returned_bytes) };
    if first_ok == 0 {
        let err = last_win32_error();
        if err != ERROR_INSUFFICIENT_BUFFER {
            return Err(format!(
                "GetLogicalProcessorInformation size probe failed with Win32 error {err}"
            ));
        }
    }

    let elem_size = size_of::<SystemLogicalProcessorInformation>();
    if returned_bytes == 0 || (returned_bytes as usize) < elem_size {
        return Err("GetLogicalProcessorInformation returned empty buffer length".to_string());
    }

    let capacity = ((returned_bytes as usize) + elem_size - 1) / elem_size;
    // SAFETY: `SystemLogicalProcessorInformation` is plain old data (integers + union of integers).
    let zero_elem: SystemLogicalProcessorInformation = unsafe { zeroed() };
    let mut entries = vec![zero_elem; capacity];
    let mut actual_bytes = (capacity * elem_size) as u32;

    // SAFETY: `entries` has `actual_bytes` bytes of valid writable memory properly aligned.
    let ok = unsafe { GetLogicalProcessorInformation(entries.as_mut_ptr(), &mut actual_bytes) };
    if ok == 0 {
        return Err(format!(
            "GetLogicalProcessorInformation failed with Win32 error {}",
            last_win32_error()
        ));
    }

    let count = (actual_bytes as usize) / elem_size;
    if count == 0 || count > entries.len() {
        return Err(format!(
            "GetLogicalProcessorInformation returned invalid byte length {actual_bytes}"
        ));
    }

    let mut l1d_bytes: usize = 0;
    let mut l2_bytes: usize = 0;
    let mut l3_bytes: usize = 0;
    let mut physical_cores: usize = 0;
    let mut logical_cpus: usize = 0;

    for entry in &entries[..count] {
        match entry.relationship {
            RELATION_PROCESSOR_CORE => {
                physical_cores += 1;
                logical_cpus += entry.processor_mask.count_ones() as usize;
            }
            RELATION_CACHE => {
                // SAFETY: `entry.relationship == RELATION_CACHE` guarantees the `cache` union arm is active.
                let cache = unsafe { entry.info.cache };
                match cache.level {
                    1 => {
                        if cache.cache_type == CACHE_DATA || cache.cache_type == CACHE_UNIFIED {
                            l1d_bytes += cache.size as usize;
                        }
                    }
                    2 => {
                        if cache.cache_type == CACHE_UNIFIED || cache.cache_type == CACHE_DATA {
                            l2_bytes += cache.size as usize;
                        }
                    }
                    3 => {
                        if cache.cache_type == CACHE_UNIFIED || cache.cache_type == CACHE_DATA {
                            l3_bytes += cache.size as usize;
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    Ok(CpuCacheTopology {
        l1d_total_kb: l1d_bytes / 1024,
        l2_total_kb: l2_bytes / 1024,
        l3_total_kb: l3_bytes / 1024,
        physical_cores,
        logical_cpus,
    })
}

#[cfg(unix)]
fn parse_cache_size_kb(raw: &str) -> Option<usize> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    let split_idx = s
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(s.len());
    let num: usize = s[..split_idx].parse().ok()?;
    let unit = s[split_idx..].trim().to_ascii_uppercase();
    match unit.as_str() {
        "" => Some((num / 1024).max(1)),
        "B" => Some((num / 1024).max(1)),
        "K" | "KB" | "KIB" => Some(num),
        "M" | "MB" | "MIB" => Some(num.saturating_mul(1024)),
        "G" | "GB" | "GIB" => Some(num.saturating_mul(1024 * 1024)),
        _ => None,
    }
}

#[cfg(unix)]
fn canonicalize_cpu_list(raw: &str) -> String {
    let mut cpus: Vec<u32> = Vec::new();
    for part in raw.trim().split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if let Some((a, b)) = p.split_once('-') {
            if let (Ok(start), Ok(end)) = (a.trim().parse::<u32>(), b.trim().parse::<u32>()) {
                if start <= end && end.saturating_sub(start) <= 4096 {
                    for c in start..=end {
                        cpus.push(c);
                    }
                }
            }
        } else if let Ok(single) = p.parse::<u32>() {
            cpus.push(single);
        }
    }
    if cpus.is_empty() {
        return raw.trim().to_string();
    }
    cpus.sort_unstable();
    cpus.dedup();
    let mut out = String::with_capacity(cpus.len() * 3);
    for (idx, c) in cpus.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str(&c.to_string());
    }
    out
}

/// Queries physical CPU core count, logical hardware threads, and total L1d/L2/L3 cache sizes
/// in KiB via Linux sysfs (`/sys/devices/system/cpu/cpu*/cache/index*`), with container-safe fallbacks.
#[cfg(unix)]
pub fn query_cpu_caches() -> Result<CpuCacheTopology, String> {
    let logical_cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1);

    let mut physical_core_groups: HashSet<String> = HashSet::new();
    let mut seen_caches: HashSet<(u8, String, String)> = HashSet::new();
    let mut l1d_total_kb: usize = 0;
    let mut l2_total_kb: usize = 0;
    let mut l3_total_kb: usize = 0;

    if let Ok(cpu_entries) = std::fs::read_dir("/sys/devices/system/cpu") {
        for entry in cpu_entries.flatten() {
            let file_name = entry.file_name();
            let Some(name_str) = file_name.to_str() else {
                continue;
            };
            let Some(cpu_num_str) = name_str.strip_prefix("cpu") else {
                continue;
            };
            if cpu_num_str.is_empty() || !cpu_num_str.bytes().all(|b| b.is_ascii_digit()) {
                continue;
            }

            let cpu_path = entry.path();
            if let Ok(siblings) = std::fs::read_to_string(cpu_path.join("topology/thread_siblings_list")) {
                let canon = canonicalize_cpu_list(&siblings);
                if !canon.is_empty() {
                    physical_core_groups.insert(canon);
                }
            }

            let cache_dir = cpu_path.join("cache");
            let Ok(index_entries) = std::fs::read_dir(&cache_dir) else {
                continue;
            };
            for idx_entry in index_entries.flatten() {
                let idx_name = idx_entry.file_name();
                let Some(idx_str) = idx_name.to_str() else {
                    continue;
                };
                if !idx_str.starts_with("index") {
                    continue;
                }
                let idx_path = idx_entry.path();
                let Ok(level_raw) = std::fs::read_to_string(idx_path.join("level")) else {
                    continue;
                };
                let Ok(level) = level_raw.trim().parse::<u8>() else {
                    continue;
                };
                if !(1..=3).contains(&level) {
                    continue;
                }
                let cache_type = std::fs::read_to_string(idx_path.join("type"))
                    .unwrap_or_else(|_| "Unified".to_string());
                let cache_type_norm = cache_type.trim().to_ascii_lowercase();
                if cache_type_norm != "data" && cache_type_norm != "unified" {
                    continue;
                }
                let Ok(size_raw) = std::fs::read_to_string(idx_path.join("size")) else {
                    continue;
                };
                let Some(size_kb) = parse_cache_size_kb(&size_raw) else {
                    continue;
                };
                if size_kb == 0 {
                    continue;
                }
                let shared_list = std::fs::read_to_string(idx_path.join("shared_cpu_list"))
                    .map(|s| canonicalize_cpu_list(&s))
                    .unwrap_or_else(|_| cpu_num_str.to_string());
                let key = (
                    level,
                    cache_type_norm,
                    if shared_list.is_empty() {
                        cpu_num_str.to_string()
                    } else {
                        shared_list
                    },
                );
                if seen_caches.insert(key) {
                    match level {
                        1 => l1d_total_kb = l1d_total_kb.saturating_add(size_kb),
                        2 => l2_total_kb = l2_total_kb.saturating_add(size_kb),
                        3 => l3_total_kb = l3_total_kb.saturating_add(size_kb),
                        _ => {}
                    }
                }
            }
        }
    }

    // Fallback to `/proc/cpuinfo` physical core identification and `cache size` if sysfs was masked.
    let mut cpuinfo_cache_kb: usize = 0;
    if physical_core_groups.is_empty() || l3_total_kb == 0 {
        if let Ok(cpuinfo) = std::fs::read_to_string("/proc/cpuinfo") {
            let mut phys_id: Option<String> = None;
            let mut core_id: Option<String> = None;
            let mut core_pairs: HashSet<(String, String)> = HashSet::new();
            for line in cpuinfo.lines() {
                if line.trim().is_empty() {
                    if let (Some(p), Some(c)) = (phys_id.take(), core_id.take()) {
                        core_pairs.insert((p, c));
                    }
                    phys_id = None;
                    core_id = None;
                    continue;
                }
                if let Some((k, v)) = line.split_once(':') {
                    let key = k.trim();
                    let val = v.trim();
                    match key {
                        "physical id" => phys_id = Some(val.to_string()),
                        "core id" => core_id = Some(val.to_string()),
                        "cache size" => {
                            if let Some(kb) = parse_cache_size_kb(val) {
                                cpuinfo_cache_kb = cpuinfo_cache_kb.max(kb);
                            }
                        }
                        _ => {}
                    }
                }
            }
            if let (Some(p), Some(c)) = (phys_id.take(), core_id.take()) {
                core_pairs.insert((p, c));
            }
            if physical_core_groups.is_empty() && !core_pairs.is_empty() {
                for (p, c) in core_pairs {
                    physical_core_groups.insert(format!("{p}:{c}"));
                }
            }
        }
    }

    let physical_cores = if !physical_core_groups.is_empty() {
        physical_core_groups.len().min(logical_cpus).max(1)
    } else {
        logical_cpus
    };

    if l1d_total_kb == 0 {
        l1d_total_kb = (32usize.saturating_mul(physical_cores)).max(32);
    }
    if l2_total_kb == 0 {
        l2_total_kb = (256usize.saturating_mul(physical_cores)).max(256);
    }
    if l3_total_kb == 0 {
        l3_total_kb = if cpuinfo_cache_kb >= 2048 {
            cpuinfo_cache_kb
        } else {
            (2048usize.saturating_mul((physical_cores + 1) / 2)).max(2048)
        };
    }

    Ok(CpuCacheTopology {
        l1d_total_kb: l1d_total_kb.max(32),
        l2_total_kb: l2_total_kb.max(256),
        l3_total_kb: l3_total_kb.max(2048),
        physical_cores,
        logical_cpus,
    })
}

#[cfg(windows)]
fn enumerate_pids() -> Result<Vec<u32>, String> {
    let mut cap: usize = 1024;
    loop {
        let mut pids = vec![0u32; cap];
        let cb = (cap * size_of::<u32>()) as u32;
        let mut cb_needed: u32 = 0;

        // SAFETY: `pids` is a valid writable slice of `cb` bytes.
        let ok = unsafe { K32EnumProcesses(pids.as_mut_ptr(), cb, &mut cb_needed) };
        if ok == 0 {
            return Err(format!(
                "K32EnumProcesses failed with Win32 error {}",
                last_win32_error()
            ));
        }

        if (cb_needed as usize) < (cb as usize) || cap >= 65_536 {
            let count = ((cb_needed as usize) / size_of::<u32>()).min(pids.len());
            pids.truncate(count);
            return Ok(pids);
        }

        cap *= 2;
    }
}

#[cfg(windows)]
fn get_foreground_pid() -> Option<u32> {
    // SAFETY: `GetForegroundWindow` takes no arguments and returns NULL if no window is active.
    let hwnd = unsafe { GetForegroundWindow() };
    if hwnd.is_null() {
        return None;
    }
    let mut fg_pid: u32 = 0;
    // SAFETY: `hwnd` is checked non-null and `fg_pid` is a valid writable `u32`.
    let tid = unsafe { GetWindowThreadProcessId(hwnd, &mut fg_pid) };
    if tid != 0 && fg_pid != 0 {
        Some(fg_pid)
    } else {
        None
    }
}

#[cfg(windows)]
fn get_process_memory_counters(handle: Handle) -> Result<ProcessMemoryCountersEx, String> {
    let mut pmc = ProcessMemoryCountersEx {
        cb: size_of::<ProcessMemoryCountersEx>() as u32,
        page_fault_count: 0,
        peak_working_set_size: 0,
        working_set_size: 0,
        quota_peak_paged_pool_usage: 0,
        quota_paged_pool_usage: 0,
        quota_peak_non_paged_pool_usage: 0,
        quota_non_paged_pool_usage: 0,
        pagefile_usage: 0,
        peak_pagefile_usage: 0,
        private_usage: 0,
    };

    // SAFETY: `handle` is a valid process handle and `pmc` matches `cb` byte size.
    let ok = unsafe { K32GetProcessMemoryInfo(handle, &mut pmc, pmc.cb) };
    if ok == 0 {
        return Err(format!(
            "K32GetProcessMemoryInfo failed with Win32 error {}",
            last_win32_error()
        ));
    }
    Ok(pmc)
}

#[cfg(windows)]
fn query_image_basename_with_flag(handle: Handle, flags: u32) -> Option<String> {
    let mut stack_buf = [0u16; 1024];
    let mut size = stack_buf.len() as u32;
    // SAFETY: `stack_buf` has `size` UTF-16 code units of writable capacity.
    let ok = unsafe { QueryFullProcessImageNameW(handle, flags, stack_buf.as_mut_ptr(), &mut size) };
    if ok != 0 && size > 0 && (size as usize) <= stack_buf.len() {
        let full = String::from_utf16_lossy(&stack_buf[..size as usize]);
        let base = extract_basename(&full);
        if !base.is_empty() {
            return Some(base.to_string());
        }
    } else if ok == 0 && last_win32_error() == ERROR_INSUFFICIENT_BUFFER {
        let mut heap_buf = vec![0u16; 32_768];
        let mut heap_size = heap_buf.len() as u32;
        // SAFETY: `heap_buf` has `heap_size` UTF-16 code units of writable capacity.
        let ok2 = unsafe {
            QueryFullProcessImageNameW(handle, flags, heap_buf.as_mut_ptr(), &mut heap_size)
        };
        if ok2 != 0 && heap_size > 0 && (heap_size as usize) <= heap_buf.len() {
            let full = String::from_utf16_lossy(&heap_buf[..heap_size as usize]);
            let base = extract_basename(&full);
            if !base.is_empty() {
                return Some(base.to_string());
            }
        }
    }
    None
}

#[cfg(windows)]
fn query_process_image_basename(handle: Handle) -> Option<String> {
    query_image_basename_with_flag(handle, PROCESS_NAME_WIN32)
        .or_else(|| query_image_basename_with_flag(handle, PROCESS_NAME_NATIVE))
}

#[cfg(windows)]
fn build_toolhelp_name_map() -> HashMap<u32, String> {
    let mut map = HashMap::new();
    // SAFETY: `CreateToolhelp32Snapshot` with `TH32CS_SNAPPROCESS` is safe and returns a snapshot handle.
    let snap = match OwnedHandle::from_raw(unsafe {
        CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    }) {
        Some(h) => h,
        None => return map,
    };

    let mut entry = ProcessEntry32W {
        dw_size: size_of::<ProcessEntry32W>() as u32,
        cnt_usage: 0,
        th32_process_id: 0,
        th32_default_heap_id: 0,
        th32_module_id: 0,
        cnt_threads: 0,
        th32_parent_process_id: 0,
        pc_pri_class_base: 0,
        dw_flags: 0,
        sz_exe_file: [0u16; MAX_PATH],
    };

    // SAFETY: `snap.raw()` is a valid process snapshot handle and `entry.dw_size` is initialized.
    let mut has_item = unsafe { Process32FirstW(snap.raw(), &mut entry) } != 0;
    while has_item {
        let nul_pos = entry
            .sz_exe_file
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(entry.sz_exe_file.len());
        if nul_pos > 0 {
            let exe = String::from_utf16_lossy(&entry.sz_exe_file[..nul_pos]);
            let base = extract_basename(&exe);
            if !base.is_empty() {
                map.insert(entry.th32_process_id, base.to_string());
            }
        }
        // SAFETY: Iterating next entry on valid snapshot handle with properly sized struct.
        has_item = unsafe { Process32NextW(snap.raw(), &mut entry) } != 0;
    }

    map
}

#[cfg(unix)]
#[inline]
fn linux_page_size_bytes() -> u64 {
    const SC_PAGESIZE: i32 = 30;
    // SAFETY: `sysconf(_SC_PAGESIZE)` is thread-safe and reads the OS page size from auxv/libc.
    let ps = unsafe { sysconf(SC_PAGESIZE) };
    if ps > 0 {
        ps as u64
    } else {
        4096
    }
}

#[cfg(unix)]
fn read_linux_pid_info(pid: u32, page_size: u64) -> Option<ProcessRamInfo> {
    let statm_path = format!("/proc/{pid}/statm");
    let statm = std::fs::read_to_string(&statm_path).ok()?;
    let mut fields = statm.split_whitespace();
    let size_pages: u64 = fields.next()?.parse().ok()?;
    let resident_pages: u64 = fields.next()?.parse().ok()?;
    let shared_pages: u64 = fields.next().and_then(|s| s.parse().ok()).unwrap_or(0);

    let working_set_bytes = resident_pages.saturating_mul(page_size);
    if working_set_bytes == 0 && size_pages == 0 {
        // Kernel thread with no user-space mm (`statm` all zeros).
        return None;
    }

    let comm_path = format!("/proc/{pid}/comm");
    let raw_name = std::fs::read_to_string(&comm_path)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| format!("pid_{pid}"));

    let mut peak_working_set_bytes = working_set_bytes;
    let mut private_commit_bytes = size_pages
        .saturating_sub(shared_pages)
        .saturating_mul(page_size);

    let status_path = format!("/proc/{pid}/status");
    if let Ok(status) = std::fs::read_to_string(&status_path) {
        let mut vm_hwm_kb: Option<u64> = None;
        let mut rss_anon_kb: Option<u64> = None;
        let mut vm_swap_kb: u64 = 0;
        let mut vm_data_kb: Option<u64> = None;
        for line in status.lines() {
            let Some((k, rest)) = line.split_once(':') else {
                continue;
            };
            let val = rest
                .split_whitespace()
                .next()
                .and_then(|t| t.parse::<u64>().ok());
            let Some(v) = val else {
                continue;
            };
            match k.trim() {
                "VmHWM" => vm_hwm_kb = Some(v),
                "RssAnon" => rss_anon_kb = Some(v),
                "VmSwap" => vm_swap_kb = v,
                "VmData" => vm_data_kb = Some(v),
                _ => {}
            }
        }
        if let Some(hwm) = vm_hwm_kb {
            peak_working_set_bytes = peak_working_set_bytes.max(hwm.saturating_mul(1024));
        }
        if let Some(anon) = rss_anon_kb {
            private_commit_bytes = anon.saturating_add(vm_swap_kb).saturating_mul(1024);
        } else if let Some(data) = vm_data_kb {
            private_commit_bytes = data.saturating_add(vm_swap_kb).saturating_mul(1024);
        }
    }

    let mut page_faults: u32 = 0;
    let stat_path = format!("/proc/{pid}/stat");
    if let Ok(stat_str) = std::fs::read_to_string(&stat_path) {
        if let Some(rparen) = stat_str.rfind(')') {
            let after = &stat_str[rparen + 1..];
            // Fields after `(comm)`: 0=state, 1=ppid, ..., 7=minflt, 8=cminflt, 9=majflt
            let mut it = after.split_whitespace();
            let minflt = it.nth(7).and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
            let _cminflt = it.next();
            let majflt = it.next().and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
            page_faults = minflt.saturating_add(majflt).min(u32::MAX as u64) as u32;
        }
    }

    Some(ProcessRamInfo {
        pid,
        name: raw_name,
        working_set_bytes,
        peak_working_set_bytes,
        private_commit_bytes,
        page_faults,
        is_foreground: false,
    })
}

/// Returns up to `limit` processes sorted descending by physical working set (`working_set_bytes`).
#[cfg(windows)]
pub fn top_ram_processes(limit: usize) -> Vec<ProcessRamInfo> {
    if limit == 0 {
        return Vec::new();
    }

    let pids = match enumerate_pids() {
        Ok(list) => list,
        Err(_) => return Vec::new(),
    };

    let foreground_pid = get_foreground_pid();
    let mut fallback_names: Option<HashMap<u32, String>> = None;
    let mut processes = Vec::with_capacity(pids.len());

    for pid in pids {
        if pid == 0 {
            continue;
        }

        let handle = OwnedHandle::open_process(
            PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ,
            pid,
        )
        .or_else(|| OwnedHandle::open_process(PROCESS_QUERY_LIMITED_INFORMATION, pid));

        let Some(handle) = handle else {
            continue;
        };

        let Ok(pmc) = get_process_memory_counters(handle.raw()) else {
            continue;
        };

        let name = match query_process_image_basename(handle.raw()) {
            Some(n) => n,
            None => {
                let map = fallback_names.get_or_insert_with(build_toolhelp_name_map);
                map.get(&pid)
                    .cloned()
                    .unwrap_or_else(|| format!("pid_{pid}"))
            }
        };

        let private_commit = if pmc.private_usage != 0 {
            pmc.private_usage as u64
        } else {
            pmc.pagefile_usage as u64
        };

        processes.push(ProcessRamInfo {
            pid,
            name,
            working_set_bytes: pmc.working_set_size as u64,
            peak_working_set_bytes: pmc.peak_working_set_size as u64,
            private_commit_bytes: private_commit,
            page_faults: pmc.page_fault_count,
            is_foreground: foreground_pid == Some(pid),
        });
    }

    processes.sort_by(|a, b| {
        b.working_set_bytes
            .cmp(&a.working_set_bytes)
            .then_with(|| b.private_commit_bytes.cmp(&a.private_commit_bytes))
            .then_with(|| a.pid.cmp(&b.pid))
    });
    processes.truncate(limit);
    processes
}

/// Returns up to `limit` processes sorted descending by RSS (`working_set_bytes`) from Linux `/proc/<pid>/statm` & `/proc/<pid>/comm`.
#[cfg(unix)]
pub fn top_ram_processes(limit: usize) -> Vec<ProcessRamInfo> {
    if limit == 0 {
        return Vec::new();
    }

    let Ok(entries) = std::fs::read_dir("/proc") else {
        return Vec::new();
    };

    let page_size = linux_page_size_bytes();
    let mut processes = Vec::new();

    for entry in entries.flatten() {
        let fname = entry.file_name();
        let Some(s) = fname.to_str() else {
            continue;
        };
        let Ok(pid) = s.parse::<u32>() else {
            continue;
        };
        if pid == 0 {
            continue;
        }
        if let Some(info) = read_linux_pid_info(pid, page_size) {
            if info.working_set_bytes > 0 {
                processes.push(info);
            }
        }
    }

    processes.sort_by(|a, b| {
        b.working_set_bytes
            .cmp(&a.working_set_bytes)
            .then_with(|| b.private_commit_bytes.cmp(&a.private_commit_bytes))
            .then_with(|| a.pid.cmp(&b.pid))
    });
    processes.truncate(limit);
    processes
}

/// Safely trims working sets of idle background processes exceeding `min_working_set_mb` MiB.
///
/// Safety guarantees:
/// - Unconditionally skips PID 0, PID 4, current PID (`GetCurrentProcessId`), and the active foreground window PID.
/// - Unconditionally skips critical Windows processes (`smss.exe`, `csrss.exe`, `wininit.exe`,
///   `services.exe`, `lsass.exe`, `winlogon.exe`, `dwm.exe`, `svchost.exe`, `MemCompression`, `System`)
///   as well as any process whose image name cannot be positively verified.
/// - When `dry_run == true`, modifies nothing (never requests `PROCESS_SET_QUOTA` and never calls `K32EmptyWorkingSet`).
/// - All `HANDLE`s are closed deterministically via `OwnedHandle` RAII drop guards.
#[cfg(windows)]
pub fn reclaim_idle_working_sets(min_working_set_mb: u64, dry_run: bool) -> ReclaimReport {
    let avail_phys_before = query_system_ram()
        .map(|s| s.avail_phys_bytes)
        .unwrap_or(0);

    let pids = match enumerate_pids() {
        Ok(list) => list,
        Err(_) => {
            return ReclaimReport {
                dry_run,
                inspected_processes: 0,
                eligible_processes: 0,
                trimmed_processes: 0,
                estimated_or_freed_bytes: 0,
                avail_phys_before,
                avail_phys_after: avail_phys_before,
            };
        }
    };

    // SAFETY: `GetCurrentProcessId` takes no arguments and always returns the calling process's PID.
    let current_pid = unsafe { GetCurrentProcessId() };
    let foreground_pid = get_foreground_pid();
    let min_ws_bytes = min_working_set_mb.saturating_mul(MIB);

    let mut inspected_processes: usize = 0;
    let mut eligible_processes: usize = 0;
    let mut trimmed_processes: usize = 0;
    let mut estimated_or_freed_bytes: i64 = 0;

    for pid in pids {
        inspected_processes += 1;

        if is_protected_pid(pid, current_pid, foreground_pid) {
            continue;
        }

        let Some(query_handle) =
            OwnedHandle::open_process(PROCESS_QUERY_LIMITED_INFORMATION, pid)
        else {
            continue;
        };

        // Fail-closed: if we cannot resolve a verified image name, treat the process as protected.
        let Some(exe_name) = query_process_image_basename(query_handle.raw()) else {
            continue;
        };
        if is_protected_process_name(&exe_name) {
            continue;
        }

        let Ok(pmc) = get_process_memory_counters(query_handle.raw()) else {
            continue;
        };
        let ws_bytes = pmc.working_set_size as u64;
        if ws_bytes < min_ws_bytes {
            continue;
        }

        eligible_processes += 1;
        drop(query_handle);

        if dry_run {
            estimated_or_freed_bytes =
                estimated_or_freed_bytes.saturating_add(ws_bytes.min(i64::MAX as u64) as i64);
        } else {
            // Re-check foreground window PID right before trimming to prevent TOCTOU focus race.
            if is_protected_pid(pid, current_pid, get_foreground_pid()) {
                continue;
            }

            let Some(trim_handle) = OwnedHandle::open_process(
                PROCESS_SET_QUOTA | PROCESS_QUERY_LIMITED_INFORMATION,
                pid,
            ) else {
                continue;
            };

            // Re-verify process identity on the freshly opened handle (defends against PID reuse).
            let Some(recheck_name) = query_process_image_basename(trim_handle.raw()) else {
                continue;
            };
            if is_protected_process_name(&recheck_name) {
                continue;
            }

            let ws_before = get_process_memory_counters(trim_handle.raw())
                .map(|c| c.working_set_size as u64)
                .unwrap_or(ws_bytes);

            // SAFETY: `trim_handle` was opened with `PROCESS_SET_QUOTA | PROCESS_QUERY_LIMITED_INFORMATION`.
            let trimmed_ok = unsafe { K32EmptyWorkingSet(trim_handle.raw()) };
            if trimmed_ok != 0 {
                trimmed_processes += 1;
                if let Ok(after_pmc) = get_process_memory_counters(trim_handle.raw()) {
                    let ws_after = after_pmc.working_set_size as u64;
                    let delta = (ws_before as i128) - (ws_after as i128);
                    let clamped = delta.clamp(i64::MIN as i128, i64::MAX as i128) as i64;
                    estimated_or_freed_bytes = estimated_or_freed_bytes.saturating_add(clamped);
                }
            }
        }
    }

    let avail_phys_after = if dry_run {
        avail_phys_before
    } else {
        query_system_ram()
            .map(|s| s.avail_phys_bytes)
            .unwrap_or(avail_phys_before)
    };

    ReclaimReport {
        dry_run,
        inspected_processes,
        eligible_processes,
        trimmed_processes,
        estimated_or_freed_bytes,
        avail_phys_before,
        avail_phys_after,
    }
}

/// Smart Zero-SSD-Spike Budgeted Working-Set Pacer (`Windows 11`).
///
/// Prevents `pagefile.sys` write spikes on SSDs by:
/// 1. Stopping as soon as physical RAM usage reaches `target_load_pct` (pass `0` for manual 1-step trim).
/// 2. Capping each gentle step to at most `max_step_mb` MiB and `max_procs` largest idle background
///    processes so trimmed pages stay inside Windows's in-RAM Standby / `MemCompression` lists
///    without triggering Modified Page Writer disk flushes.
#[cfg(windows)]
pub fn reclaim_idle_working_sets_paced(
    min_working_set_mb: u64,
    target_load_pct: u32,
    max_step_mb: u64,
    max_procs: usize,
    dry_run: bool,
) -> ReclaimReport {
    let snap = query_system_ram().ok();
    let avail_phys_before = snap.as_ref().map(|s| s.avail_phys_bytes).unwrap_or(0);
    let total_phys = snap.as_ref().map(|s| s.total_phys_bytes).unwrap_or(0);
    let used_before = total_phys.saturating_sub(avail_phys_before);

    let step_cap_bytes = max_step_mb.max(32).saturating_mul(MIB);
    let target_budget_bytes = if target_load_pct == 0 || total_phys == 0 {
        step_cap_bytes
    } else {
        let target_used = (total_phys as u128 * (target_load_pct.min(99) as u128) / 100) as u64;
        if used_before <= target_used {
            return ReclaimReport {
                dry_run,
                inspected_processes: 0,
                eligible_processes: 0,
                trimmed_processes: 0,
                estimated_or_freed_bytes: 0,
                avail_phys_before,
                avail_phys_after: avail_phys_before,
            };
        }
        used_before.saturating_sub(target_used).min(step_cap_bytes)
    };

    let Ok(pids) = enumerate_pids() else {
        return ReclaimReport {
            dry_run,
            inspected_processes: 0,
            eligible_processes: 0,
            trimmed_processes: 0,
            estimated_or_freed_bytes: 0,
            avail_phys_before,
            avail_phys_after: avail_phys_before,
        };
    };

    let current_pid = unsafe { GetCurrentProcessId() };
    let foreground_pid = get_foreground_pid();
    let min_ws_bytes = min_working_set_mb.saturating_mul(MIB);

    let mut inspected_processes = 0usize;
    let mut candidates: Vec<(u64, u32)> = Vec::new();

    for pid in pids {
        inspected_processes += 1;
        if is_protected_pid(pid, current_pid, foreground_pid) {
            continue;
        }
        let Some(qh) = OwnedHandle::open_process(PROCESS_QUERY_LIMITED_INFORMATION, pid) else {
            continue;
        };
        let Some(exe_name) = query_process_image_basename(qh.raw()) else {
            continue;
        };
        if is_protected_process_name(&exe_name) {
            continue;
        }
        let Ok(pmc) = get_process_memory_counters(qh.raw()) else {
            continue;
        };
        let ws_bytes = pmc.working_set_size as u64;
        if ws_bytes >= min_ws_bytes {
            candidates.push((ws_bytes, pid));
        }
    }

    let eligible_processes = candidates.len();
    // Largest bloated idle background processes first -> fewest processes touched per step!
    candidates.sort_unstable_by(|a, b| b.0.cmp(&a.0));

    let proc_limit = max_procs.max(1);
    let mut trimmed_processes = 0usize;
    let mut estimated_or_freed_bytes: i64 = 0;
    let mut accumulated_bytes: u64 = 0;

    for (ws_bytes, pid) in candidates {
        if trimmed_processes >= proc_limit || accumulated_bytes >= target_budget_bytes {
            break;
        }
        if dry_run {
            trimmed_processes += 1;
            accumulated_bytes = accumulated_bytes.saturating_add(ws_bytes);
            estimated_or_freed_bytes =
                estimated_or_freed_bytes.saturating_add(ws_bytes.min(i64::MAX as u64) as i64);
            continue;
        }

        if is_protected_pid(pid, current_pid, get_foreground_pid()) {
            continue;
        }
        let Some(th) = OwnedHandle::open_process(
            PROCESS_SET_QUOTA | PROCESS_QUERY_LIMITED_INFORMATION,
            pid,
        ) else {
            continue;
        };
        let Some(recheck_name) = query_process_image_basename(th.raw()) else {
            continue;
        };
        if is_protected_process_name(&recheck_name) {
            continue;
        }
        let ws_before = get_process_memory_counters(th.raw())
            .map(|c| c.working_set_size as u64)
            .unwrap_or(ws_bytes);

        let ok = unsafe { K32EmptyWorkingSet(th.raw()) };
        if ok != 0 {
            trimmed_processes += 1;
            if let Ok(after_pmc) = get_process_memory_counters(th.raw()) {
                let ws_after = after_pmc.working_set_size as u64;
                let freed = ws_before.saturating_sub(ws_after);
                accumulated_bytes = accumulated_bytes.saturating_add(freed);
                let delta = (ws_before as i128) - (ws_after as i128);
                let clamped = delta.clamp(i64::MIN as i128, i64::MAX as i128) as i64;
                estimated_or_freed_bytes = estimated_or_freed_bytes.saturating_add(clamped);
            }
        }
    }

    let avail_phys_after = if dry_run {
        avail_phys_before
    } else {
        query_system_ram()
            .map(|s| s.avail_phys_bytes)
            .unwrap_or(avail_phys_before)
    };

    ReclaimReport {
        dry_run,
        inspected_processes,
        eligible_processes,
        trimmed_processes,
        estimated_or_freed_bytes,
        avail_phys_before,
        avail_phys_after,
    }
}

/// Safe non-root Linux working-set inspection and current-allocator reclamation report.
///
/// Linux does not permit unprivileged cross-process working-set eviction without `CAP_SYS_ADMIN` /
/// `process_madvise(MADV_PAGEOUT)`, so external non-critical processes exceeding `min_working_set_mb`
/// are safely inspected and counted as eligible in dry-run, while live runs perform safe in-process
/// glibc `malloc_trim(0)` reclamation without requiring root privileges.
#[cfg(unix)]
pub fn reclaim_idle_working_sets(min_working_set_mb: u64, dry_run: bool) -> ReclaimReport {
    let avail_phys_before = query_system_ram()
        .map(|s| s.avail_phys_bytes)
        .unwrap_or(0);

    let Ok(entries) = std::fs::read_dir("/proc") else {
        return ReclaimReport {
            dry_run,
            inspected_processes: 0,
            eligible_processes: 0,
            trimmed_processes: 0,
            estimated_or_freed_bytes: 0,
            avail_phys_before,
            avail_phys_after: avail_phys_before,
        };
    };

    let current_pid = std::process::id();
    let page_size = linux_page_size_bytes();
    let min_ws_bytes = min_working_set_mb.saturating_mul(MIB);

    let mut inspected_processes: usize = 0;
    let mut eligible_processes: usize = 0;
    let mut estimated_or_freed_bytes: i64 = 0;

    for entry in entries.flatten() {
        let fname = entry.file_name();
        let Some(s) = fname.to_str() else {
            continue;
        };
        let Ok(pid) = s.parse::<u32>() else {
            continue;
        };
        inspected_processes += 1;

        if is_protected_pid(pid, current_pid, None) {
            continue;
        }
        let Some(info) = read_linux_pid_info(pid, page_size) else {
            continue;
        };
        if is_protected_process_name(&info.name) {
            continue;
        }
        if info.working_set_bytes < min_ws_bytes {
            continue;
        }

        eligible_processes += 1;
        if dry_run {
            estimated_or_freed_bytes = estimated_or_freed_bytes
                .saturating_add(info.working_set_bytes.min(i64::MAX as u64) as i64);
        }
    }

    let mut trimmed_processes: usize = 0;
    if !dry_run {
        if let Ok((before, after)) = trim_current_process_working_set() {
            let delta = (before as i128) - (after as i128);
            let clamped = delta.clamp(i64::MIN as i128, i64::MAX as i128) as i64;
            estimated_or_freed_bytes = estimated_or_freed_bytes.saturating_add(clamped);
            if after < before {
                trimmed_processes = 1;
            }
        }
    }

    let avail_phys_after = if dry_run {
        avail_phys_before
    } else {
        query_system_ram()
            .map(|s| s.avail_phys_bytes)
            .unwrap_or(avail_phys_before)
    };

    ReclaimReport {
        dry_run,
        inspected_processes,
        eligible_processes,
        trimmed_processes,
        estimated_or_freed_bytes,
        avail_phys_before,
        avail_phys_after,
    }
}

/// Smart Zero-SSD-Spike Budgeted Working-Set Pacer (`Unix / Linux` non-root fallback).
#[cfg(unix)]
pub fn reclaim_idle_working_sets_paced(
    min_working_set_mb: u64,
    target_load_pct: u32,
    _max_step_mb: u64,
    _max_procs: usize,
    dry_run: bool,
) -> ReclaimReport {
    if target_load_pct > 0 {
        if let Ok(snap) = query_system_ram() {
            if snap.memory_load_pct <= target_load_pct {
                return ReclaimReport {
                    dry_run,
                    inspected_processes: 0,
                    eligible_processes: 0,
                    trimmed_processes: 0,
                    estimated_or_freed_bytes: 0,
                    avail_phys_before: snap.avail_phys_bytes,
                    avail_phys_after: snap.avail_phys_bytes,
                };
            }
        }
    }
    reclaim_idle_working_sets(min_working_set_mb, dry_run)
}

/// Trims the calling process's own physical working set via `GetCurrentProcess()` and `K32EmptyWorkingSet`,
/// returning `(ws_before_bytes, ws_after_bytes)`.
#[cfg(windows)]
pub fn trim_current_process_working_set() -> Result<(u64, u64), String> {
    // SAFETY: `GetCurrentProcess()` returns a constant pseudo-handle (-1) for the current process
    // that carries full access rights and does not require `CloseHandle`.
    let current_proc = unsafe { GetCurrentProcess() };

    let before = get_process_memory_counters(current_proc)?.working_set_size as u64;

    // SAFETY: `current_proc` is the valid current-process pseudo-handle.
    let ok = unsafe { K32EmptyWorkingSet(current_proc) };
    if ok == 0 {
        return Err(format!(
            "K32EmptyWorkingSet(GetCurrentProcess) failed with Win32 error {}",
            last_win32_error()
        ));
    }

    let after = get_process_memory_counters(current_proc)?.working_set_size as u64;
    Ok((before, after))
}

#[cfg(unix)]
fn read_self_rss_bytes() -> Result<u64, String> {
    let statm = std::fs::read_to_string("/proc/self/statm")
        .map_err(|e| format!("failed to read /proc/self/statm: {e}"))?;
    let resident_pages: u64 = statm
        .split_whitespace()
        .nth(1)
        .ok_or_else(|| "missing resident field in /proc/self/statm".to_string())?
        .parse()
        .map_err(|e| format!("invalid resident field in /proc/self/statm: {e}"))?;
    Ok(resident_pages.saturating_mul(linux_page_size_bytes()))
}

/// Releases free heap arenas back to the Linux kernel via glibc `malloc_trim(0)` and returns
/// `(rss_before_bytes, rss_after_bytes)` from `/proc/self/statm`.
#[cfg(unix)]
pub fn trim_current_process_working_set() -> Result<(u64, u64), String> {
    let before = read_self_rss_bytes()?;
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe {
        // SAFETY: `malloc_trim(0)` is thread-safe in glibc and releases unused top-of-heap/arena pages.
        let _ = malloc_trim(0);
    }
    let after = read_self_rss_bytes()?;
    Ok((before, after))
}

// ============================================================================
// v5.0: Dynamic `SeLockMemoryPrivilege` + 2 MiB Large-Page / HugePage Slab +
//       Timing-Guided RDTSCP Dual-Channel Bandwidth Sieve + Core Affinity
// ============================================================================

/// Result of attempting to enable OS 2 MiB Large Pages (`SeLockMemoryPrivilege` on Windows,
/// Transparent HugePages / `MADV_HUGEPAGE` on Linux).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LargePagePrivilegeStatus {
    pub enabled: bool,
    pub large_page_min_bytes: usize,
    pub detail: String,
}

/// Physical/virtual backing mechanism obtained for a [`LargePageSlab`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlabBackingKind {
    /// Non-pageable 2 MiB hardware OS Large Pages (`VirtualAlloc(MEM_LARGE_PAGES)`).
    OsLargePages2M,
    /// 2 MiB-aligned region backed by Linux `MADV_HUGEPAGE` Transparent HugePages.
    ThpAligned2M,
    /// 2 MiB-aligned virtual region committed in standard 4 KiB pages (graceful unprivileged fallback).
    VirtualAligned2M,
}

/// Micro-benchmark probe measurement for a single 2 MiB [`LargePageSlab`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SlabBandwidthProbe {
    pub bandwidth_gbs: f64,
    pub cycles_per_cache_line: f64,
    pub backing: SlabBackingKind,
}

/// Telemetry emitted by [`sieve_dual_channel_2m_slabs`] isolating high-bandwidth Dual-Channel
/// 2 MiB frames from slower Flex-Mode Single-Channel frames under `VBS=2`.
#[derive(Debug, Clone, PartialEq)]
pub struct DualChannelSieveReport {
    pub privilege: LargePagePrivilegeStatus,
    pub backing: SlabBackingKind,
    pub probed_frames: usize,
    pub kept_frames: usize,
    pub discarded_frames: usize,
    pub fastest_gbs: f64,
    pub median_kept_gbs: f64,
    pub slowest_discarded_gbs: f64,
    pub dual_channel_frames: usize,
}

/// Dynamically enables `SeLockMemoryPrivilege` on the calling process token via `advapi32.dll`
/// (`OpenProcessToken` + `LookupPrivilegeValueW` + `AdjustTokenPrivileges(SE_PRIVILEGE_ENABLED)`),
/// returning a cached [`LargePagePrivilegeStatus`] with graceful fallback when unprivileged.
pub fn enable_large_page_privilege() -> LargePagePrivilegeStatus {
    static STATUS: OnceLock<LargePagePrivilegeStatus> = OnceLock::new();
    STATUS.get_or_init(enable_large_page_privilege_uncached).clone()
}

#[cfg(windows)]
fn enable_large_page_privilege_uncached() -> LargePagePrivilegeStatus {
    // SAFETY: `GetLargePageMinimum` takes no parameters and returns 0 if large pages are unsupported.
    let min_bytes = unsafe { GetLargePageMinimum() };
    if min_bytes == 0 {
        return LargePagePrivilegeStatus {
            enabled: false,
            large_page_min_bytes: LARGE_PAGE_BYTES,
            detail: "GetLargePageMinimum returned 0 (CPU/OS large pages unavailable)".to_string(),
        };
    }

    let mut raw_token: Handle = null_mut();
    // SAFETY: `GetCurrentProcess()` pseudo-handle and stack `raw_token` pointer are valid.
    let opened = unsafe {
        OpenProcessToken(
            GetCurrentProcess(),
            TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY,
            &mut raw_token,
        )
    };
    let Some(token) = (if opened != 0 {
        OwnedHandle::from_raw(raw_token)
    } else {
        None
    }) else {
        return LargePagePrivilegeStatus {
            enabled: false,
            large_page_min_bytes: min_bytes,
            detail: format!(
                "OpenProcessToken failed with Win32 error {}",
                last_win32_error()
            ),
        };
    };

    // Null-terminated UTF-16 "SeLockMemoryPrivilege\0"
    let priv_name: [u16; 22] = [
        b'S' as u16, b'e' as u16, b'L' as u16, b'o' as u16, b'c' as u16, b'k' as u16,
        b'M' as u16, b'e' as u16, b'm' as u16, b'o' as u16, b'r' as u16, b'y' as u16,
        b'P' as u16, b'r' as u16, b'i' as u16, b'v' as u16, b'i' as u16, b'l' as u16,
        b'e' as u16, b'g' as u16, b'e' as u16, 0,
    ];
    let mut luid = Luid {
        low_part: 0,
        high_part: 0,
    };
    // SAFETY: `priv_name` is NUL-terminated UTF-16 and `luid` is a valid writable `Luid`.
    let looked_up = unsafe { LookupPrivilegeValueW(null_mut(), priv_name.as_ptr(), &mut luid) };
    if looked_up == 0 {
        return LargePagePrivilegeStatus {
            enabled: false,
            large_page_min_bytes: min_bytes,
            detail: format!(
                "LookupPrivilegeValueW(SeLockMemoryPrivilege) failed with Win32 error {}",
                last_win32_error()
            ),
        };
    }

    let tp = TokenPrivileges {
        privilege_count: 1,
        privileges: [LuidAndAttributes {
            luid,
            attributes: SE_PRIVILEGE_ENABLED,
        }],
    };

    // CRITICAL: `AdjustTokenPrivileges` returns TRUE even when the token lacks the privilege,
    // signaling refusal via `GetLastError() == ERROR_NOT_ALL_ASSIGNED (1300)`.
    // SAFETY: `token.raw()` has `TOKEN_ADJUST_PRIVILEGES` and `tp` is valid.
    let (adj_ok, adj_err) = unsafe {
        SetLastError(0);
        let ok = AdjustTokenPrivileges(
            token.raw(),
            0,
            &tp,
            0,
            null_mut(),
            null_mut(),
        );
        (ok, GetLastError())
    };

    if adj_ok != 0 && adj_err == 0 {
        LargePagePrivilegeStatus {
            enabled: true,
            large_page_min_bytes: min_bytes,
            detail: format!(
                "SeLockMemoryPrivilege enabled (large_page_min={} KiB)",
                min_bytes / 1024
            ),
        }
    } else if adj_ok != 0 && adj_err == ERROR_NOT_ALL_ASSIGNED {
        LargePagePrivilegeStatus {
            enabled: false,
            large_page_min_bytes: min_bytes,
            detail: "SeLockMemoryPrivilege not assigned to current user token (ERROR_NOT_ALL_ASSIGNED=1300); using 2 MiB-aligned fallback".to_string(),
        }
    } else {
        LargePagePrivilegeStatus {
            enabled: false,
            large_page_min_bytes: min_bytes,
            detail: format!(
                "AdjustTokenPrivileges failed (ok={adj_ok}, last_error={adj_err}); using 2 MiB-aligned fallback"
            ),
        }
    }
}

#[cfg(unix)]
fn enable_large_page_privilege_uncached() -> LargePagePrivilegeStatus {
    let mut huge_kb: usize = 2048;
    if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
        for line in meminfo.lines() {
            if let Some(rest) = line.strip_prefix("Hugepagesize:") {
                if let Some(kb) = rest
                    .split_whitespace()
                    .next()
                    .and_then(|t| t.parse::<usize>().ok())
                {
                    if kb > 0 {
                        huge_kb = kb;
                    }
                }
                break;
            }
        }
    }
    let min_bytes = huge_kb.saturating_mul(1024).max(LARGE_PAGE_BYTES);
    if let Ok(thp) = std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/enabled") {
        let trimmed = thp.trim();
        let enabled = trimmed.contains("[always]") || trimmed.contains("[madvise]");
        return LargePagePrivilegeStatus {
            enabled,
            large_page_min_bytes: min_bytes,
            detail: format!("Linux THP status: {trimmed}"),
        };
    }
    LargePagePrivilegeStatus {
        enabled: cfg!(target_os = "linux"),
        large_page_min_bytes: min_bytes,
        detail: "Unix MADV_HUGEPAGE / 2 MiB-aligned slab fallback".to_string(),
    }
}

/// Owned, RAII-managed `2 MiB`-aligned memory slab backed by `MEM_LARGE_PAGES` (Windows) or
/// `MADV_HUGEPAGE` (Linux) when available, with automatic race-free `2 MiB`-aligned fallback.
pub struct LargePageSlab {
    ptr: NonNull<u8>,
    len: usize,
    capacity: usize,
    backing: SlabBackingKind,
    #[cfg(windows)]
    raw_alloc_base: *mut c_void,
    #[cfg(all(unix, target_os = "linux"))]
    mmap_base: *mut core::ffi::c_void,
    #[cfg(all(unix, target_os = "linux"))]
    mmap_len: usize,
}

// SAFETY: `LargePageSlab` has sole ownership of its virtual memory allocation and frees it on Drop.
unsafe impl Send for LargePageSlab {}
// SAFETY: Shared `&LargePageSlab` only permits immutable slice reads (`&[u8]`).
unsafe impl Sync for LargePageSlab {}

impl core::fmt::Debug for LargePageSlab {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("LargePageSlab")
            .field("addr", &self.ptr)
            .field("len", &self.len)
            .field("capacity", &self.capacity)
            .field("backing", &self.backing)
            .finish()
    }
}

impl LargePageSlab {
    /// Allocates `num_frames` contiguous `2 MiB` frames (`num_frames * 2 MiB` bytes),
    /// preferring hardware `MEM_LARGE_PAGES` / `MADV_HUGEPAGE` with automatic `2 MiB`-aligned fallback.
    pub fn alloc_2m_frames(num_frames: usize) -> Result<Self, String> {
        if num_frames == 0 {
            return Self::alloc_bytes_aligned(0);
        }
        let byte_len = num_frames
            .checked_mul(LARGE_PAGE_BYTES)
            .ok_or_else(|| "2 MiB frame allocation size overflow".to_string())?;
        Self::alloc_internal(byte_len, true)
    }

    /// Allocates at least `byte_len` zero-initialized bytes at a `2 MiB`-aligned base address,
    /// automatically promoting slabs `>= 512 KiB` to OS `2 MiB` Large Pages / `MADV_HUGEPAGE` when available.
    pub fn alloc_bytes_aligned(byte_len: usize) -> Result<Self, String> {
        let try_os_large = byte_len >= (LARGE_PAGE_BYTES / 4);
        Self::alloc_internal(byte_len, try_os_large)
    }

    fn empty_dangling() -> Self {
        // `LARGE_PAGE_BYTES` (0x20_0000) is non-null and 2 MiB-aligned.
        let ptr = NonNull::new(LARGE_PAGE_BYTES as *mut u8).expect("non-null 2 MiB aligned sentinel");
        Self {
            ptr,
            len: 0,
            capacity: 0,
            backing: SlabBackingKind::VirtualAligned2M,
            #[cfg(windows)]
            raw_alloc_base: null_mut(),
            #[cfg(all(unix, target_os = "linux"))]
            mmap_base: core::ptr::null_mut(),
            #[cfg(all(unix, target_os = "linux"))]
            mmap_len: 0,
        }
    }

    #[cfg(windows)]
    fn alloc_internal(byte_len: usize, try_os_large: bool) -> Result<Self, String> {
        if byte_len == 0 {
            return Ok(Self::empty_dangling());
        }

        let priv_status = if try_os_large {
            Some(enable_large_page_privilege())
        } else {
            None
        };

        // 1. Try hardware non-pageable 2 MiB Large Pages if `SeLockMemoryPrivilege` is active.
        if let Some(ref st) = priv_status {
            if st.enabled && st.large_page_min_bytes > 0 {
                let gran = st.large_page_min_bytes.max(LARGE_PAGE_BYTES);
                if let Some(rem) = byte_len.checked_add(gran - 1) {
                    let large_cap = (rem / gran) * gran;
                    // SAFETY: `large_cap` is a positive multiple of `GetLargePageMinimum()`.
                    let lp = unsafe {
                        VirtualAlloc(
                            null_mut(),
                            large_cap,
                            MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES,
                            PAGE_READWRITE,
                        )
                    };
                    if let Some(nn) = NonNull::new(lp as *mut u8) {
                        debug_assert_eq!((nn.as_ptr() as usize) & (LARGE_PAGE_BYTES - 1), 0);
                        return Ok(Self {
                            ptr: nn,
                            len: byte_len,
                            capacity: large_cap,
                            backing: SlabBackingKind::OsLargePages2M,
                            raw_alloc_base: lp,
                        });
                    }
                }
            }
        }

        // 2. Graceful race-free 2 MiB-aligned fallback:
        //    Reserve `commit_cap + 2 MiB` virtual address space (0 physical RAM / 0 commit charge for padding),
        //    then commit ONLY `[aligned_addr .. aligned_addr + commit_cap]`.
        let commit_cap = byte_len
            .checked_add(4095)
            .map(|n| n & !4095)
            .ok_or_else(|| "allocation size overflow".to_string())?;
        let reserve_bytes = commit_cap
            .checked_add(LARGE_PAGE_BYTES)
            .ok_or_else(|| "reservation size overflow".to_string())?;

        // SAFETY: Reserving virtual address range without committing physical backing yet.
        let raw_base =
            unsafe { VirtualAlloc(null_mut(), reserve_bytes, MEM_RESERVE, PAGE_READWRITE) };
        if raw_base.is_null() {
            return Err(format!(
                "VirtualAlloc(MEM_RESERVE, {reserve_bytes} B) failed with Win32 error {}",
                last_win32_error()
            ));
        }

        let aligned_addr =
            ((raw_base as usize) + (LARGE_PAGE_BYTES - 1)) & !(LARGE_PAGE_BYTES - 1);
        // SAFETY: `[aligned_addr .. aligned_addr + commit_cap]` lies strictly inside `[raw_base .. raw_base + reserve_bytes]`.
        let committed = unsafe {
            VirtualAlloc(
                aligned_addr as *mut c_void,
                commit_cap,
                MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        let Some(nn) = NonNull::new(committed as *mut u8) else {
            let err = last_win32_error();
            // SAFETY: Freeing `raw_base` reservation on commit failure.
            unsafe {
                let _ = VirtualFree(raw_base, 0, MEM_RELEASE);
            }
            return Err(format!(
                "VirtualAlloc(MEM_COMMIT, {commit_cap} B) failed with Win32 error {err}"
            ));
        };

        Ok(Self {
            ptr: nn,
            len: byte_len,
            capacity: commit_cap,
            backing: SlabBackingKind::VirtualAligned2M,
            raw_alloc_base: raw_base,
        })
    }

    #[cfg(all(unix, target_os = "linux"))]
    fn alloc_internal(byte_len: usize, try_os_large: bool) -> Result<Self, String> {
        if byte_len == 0 {
            return Ok(Self::empty_dangling());
        }
        const PROT_READ_WRITE: i32 = 0x1 | 0x2;
        const MAP_PRIVATE_ANON: i32 = 0x02 | 0x20;
        const MADV_HUGEPAGE: i32 = 14;
        const MAP_FAILED_ADDR: usize = usize::MAX;

        let gran = if try_os_large { LARGE_PAGE_BYTES } else { 4096 };
        let commit_cap = byte_len
            .checked_add(gran - 1)
            .map(|n| (n / gran) * gran)
            .ok_or_else(|| "allocation size overflow".to_string())?;
        let map_len = commit_cap
            .checked_add(LARGE_PAGE_BYTES)
            .ok_or_else(|| "mmap length overflow".to_string())?;

        // SAFETY: Anonymous private `mmap` of `map_len` bytes.
        let raw = unsafe {
            mmap(
                core::ptr::null_mut(),
                map_len,
                PROT_READ_WRITE,
                MAP_PRIVATE_ANON,
                -1,
                0,
            )
        };
        if raw.is_null() || (raw as usize) == MAP_FAILED_ADDR {
            return Err(format!("mmap({map_len} B) failed"));
        }

        let aligned_addr = ((raw as usize) + (LARGE_PAGE_BYTES - 1)) & !(LARGE_PAGE_BYTES - 1);
        let mut backing = SlabBackingKind::VirtualAligned2M;
        if try_os_large {
            // SAFETY: `[aligned_addr .. aligned_addr + commit_cap]` is 2 MiB-aligned inside `raw`.
            let adv_rc = unsafe {
                madvise(
                    aligned_addr as *mut core::ffi::c_void,
                    commit_cap,
                    MADV_HUGEPAGE,
                )
            };
            if adv_rc == 0 {
                backing = SlabBackingKind::ThpAligned2M;
            }
        }

        let nn = NonNull::new(aligned_addr as *mut u8).expect("aligned mmap pointer non-null");
        Ok(Self {
            ptr: nn,
            len: byte_len,
            capacity: commit_cap,
            backing,
            mmap_base: raw,
            mmap_len: map_len,
        })
    }

    #[cfg(all(unix, not(target_os = "linux")))]
    fn alloc_internal(byte_len: usize, _try_os_large: bool) -> Result<Self, String> {
        if byte_len == 0 {
            return Ok(Self::empty_dangling());
        }
        let cap = byte_len
            .checked_add(4095)
            .map(|n| n & !4095)
            .ok_or_else(|| "allocation size overflow".to_string())?;
        let layout = std::alloc::Layout::from_size_align(cap, LARGE_PAGE_BYTES)
            .map_err(|e| format!("invalid 2 MiB layout: {e}"))?;
        // SAFETY: `cap > 0` and `LARGE_PAGE_BYTES` is a power of two.
        let raw = unsafe { std::alloc::alloc_zeroed(layout) };
        let Some(nn) = NonNull::new(raw) else {
            return Err(format!("alloc_zeroed({cap} B, align=2MiB) failed"));
        };
        Ok(Self {
            ptr: nn,
            len: byte_len,
            capacity: cap,
            backing: SlabBackingKind::VirtualAligned2M,
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn capacity_bytes(&self) -> usize {
        self.capacity
    }

    #[inline]
    pub fn backing(&self) -> SlabBackingKind {
        self.backing
    }

    #[inline]
    pub fn is_2m_aligned(&self) -> bool {
        ((self.ptr.as_ptr() as usize) & (LARGE_PAGE_BYTES - 1)) == 0
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: `[self.ptr .. self.ptr + self.len]` is committed, initialized, and exclusively owned.
            unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.len == 0 {
            &mut []
        } else {
            // SAFETY: `[self.ptr .. self.ptr + self.len]` is committed, initialized, and mutably borrowed.
            unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
        }
    }
}

impl Drop for LargePageSlab {
    fn drop(&mut self) {
        if self.capacity == 0 {
            return;
        }
        #[cfg(windows)]
        {
            if !self.raw_alloc_base.is_null() {
                // SAFETY: `raw_alloc_base` is the base address returned by `VirtualAlloc(MEM_RESERVE)`.
                unsafe {
                    let _ = VirtualFree(self.raw_alloc_base, 0, MEM_RELEASE);
                }
            }
        }
        #[cfg(all(unix, target_os = "linux"))]
        {
            if !self.mmap_base.is_null() && self.mmap_len > 0 {
                // SAFETY: `mmap_base` and `mmap_len` match the original `mmap` call.
                unsafe {
                    let _ = munmap(self.mmap_base, self.mmap_len);
                }
            }
        }
        #[cfg(all(unix, not(target_os = "linux")))]
        {
            if let Ok(layout) = std::alloc::Layout::from_size_align(self.capacity, LARGE_PAGE_BYTES)
            {
                // SAFETY: Allocated with the identical `layout` via `std::alloc::alloc_zeroed`.
                unsafe {
                    std::alloc::dealloc(self.ptr.as_ptr(), layout);
                }
            }
        }
    }
}

/// Returns `true` on x86_64 hosts whose CPU/hypervisor exposes the serialized `RDTSCP` instruction
/// (`CPUID.80000001H:EDX[27]`), falling back to `LFENCE + RDTSC` on restricted VMs (e.g. `qemu64`).
#[cfg(target_arch = "x86_64")]
#[inline]
fn has_rdtscp() -> bool {
    use core::sync::atomic::{AtomicU8, Ordering};
    static STATE: AtomicU8 = AtomicU8::new(0);
    match STATE.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let max_ext = core::arch::x86_64::__cpuid(0x8000_0000).eax;
            let supported = if max_ext >= 0x8000_0001 {
                (core::arch::x86_64::__cpuid(0x8000_0001).edx & (1 << 27)) != 0
            } else {
                false
            };
            STATE.store(if supported { 1 } else { 2 }, Ordering::Relaxed);
            supported
        }
    }
}

/// Reads the serialized x86_64 Time-Stamp Counter + processor ID via `RDTSCP` (`(tsc, aux_cpu_id)`),
/// with automatic `LFENCE + RDTSC` fallback if `RDTSCP` is masked by a VM hypervisor.
#[inline]
pub fn rdtscp_cycles() -> (u64, u32) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if has_rdtscp() {
            let mut aux: u32 = 0;
            let tsc = core::arch::x86_64::__rdtscp(&mut aux);
            (tsc, aux)
        } else {
            core::arch::x86_64::_mm_lfence();
            let tsc = core::arch::x86_64::_rdtsc();
            core::arch::x86_64::_mm_lfence();
            (tsc, 0)
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        (0, 0)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn probe_2m_dram_avx2_once(ptr: *mut u8, byte_len: usize, pattern: u64) -> (f64, f64) {
    use core::arch::x86_64::*;

    let chunks_256b = byte_len / 256;
    let vpat = _mm256_set1_epi64x(pattern as i64);

    // Step 1: Non-temporal `VMOVNTDQ` (`_mm256_stream_si256`) across the entire 2 MiB frame.
    // Faults physical backing AND invalidates any stale L1/L2/L3 cache lines per Intel SDM §10.4.6.2,
    // guaranteeing the subsequent AVX2 load sweep fetches 100% of cache lines from physical DRAM!
    let mut dst = ptr as *mut __m256i;
    for _ in 0..chunks_256b {
        _mm256_stream_si256(dst, vpat);
        _mm256_stream_si256(dst.add(1), vpat);
        _mm256_stream_si256(dst.add(2), vpat);
        _mm256_stream_si256(dst.add(3), vpat);
        _mm256_stream_si256(dst.add(4), vpat);
        _mm256_stream_si256(dst.add(5), vpat);
        _mm256_stream_si256(dst.add(6), vpat);
        _mm256_stream_si256(dst.add(7), vpat);
        dst = dst.add(8);
    }
    _mm_sfence();
    _mm_lfence();

    // Step 2: Serialized `RDTSCP` (or `LFENCE + RDTSC`) + `Instant` cold-DRAM 8x-YMM burst read sweep.
    let use_rdtscp = has_rdtscp();
    let mut aux0 = 0u32;
    let mut aux1 = 0u32;
    let t0 = Instant::now();
    let c0 = if use_rdtscp {
        __rdtscp(&mut aux0)
    } else {
        _mm_lfence();
        _rdtsc()
    };

    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let mut acc2 = _mm256_setzero_si256();
    let mut acc3 = _mm256_setzero_si256();
    let mut src = ptr as *const __m256i;
    for _ in 0..chunks_256b {
        let a = _mm256_load_si256(src);
        let b = _mm256_load_si256(src.add(1));
        let c = _mm256_load_si256(src.add(2));
        let d = _mm256_load_si256(src.add(3));
        let e = _mm256_load_si256(src.add(4));
        let f = _mm256_load_si256(src.add(5));
        let g = _mm256_load_si256(src.add(6));
        let h = _mm256_load_si256(src.add(7));
        acc0 = _mm256_xor_si256(acc0, _mm256_or_si256(a, e));
        acc1 = _mm256_xor_si256(acc1, _mm256_or_si256(b, f));
        acc2 = _mm256_xor_si256(acc2, _mm256_or_si256(c, g));
        acc3 = _mm256_xor_si256(acc3, _mm256_or_si256(d, h));
        src = src.add(8);
    }
    let merged = _mm256_xor_si256(
        _mm256_xor_si256(acc0, acc1),
        _mm256_xor_si256(acc2, acc3),
    );
    std::hint::black_box(merged);

    _mm_lfence();
    let c1 = if use_rdtscp {
        __rdtscp(&mut aux1)
    } else {
        _rdtsc()
    };
    let secs = t0.elapsed().as_secs_f64().max(1e-9);
    let cycles = c1.saturating_sub(c0) as f64;
    let lines = (chunks_256b * 4).max(1) as f64;
    let gbs = ((chunks_256b * 256) as f64) / secs / 1e9;
    (gbs, cycles / lines)
}

/// Measures the true cold-DRAM read bandwidth (`GB/s`) and `RDTSCP` cycles/cache-line of a [`LargePageSlab`]
/// without Ring-0 PFN inspection (compatible with Windows 11 `VBS=2` HVCI).
///
/// Restores zero-initialized contents upon completion so returned slabs remain cleanly zeroed.
pub fn probe_slab_dram_bandwidth(slab: &mut LargePageSlab) -> SlabBandwidthProbe {
    let backing = slab.backing();
    let byte_len = slab.capacity_bytes() & !255;
    if byte_len < 256 || !slab.is_2m_aligned() {
        return SlabBandwidthProbe {
            bandwidth_gbs: 0.0,
            cycles_per_cache_line: 0.0,
            backing,
        };
    }

    let mut samples_gbs = [0.0f64; 3];
    let mut samples_cyc = [0.0f64; 3];

    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            let ptr = slab.as_mut_ptr();
            for trial in 0..3usize {
                // Final trial writes `0` so the slab is left completely zero-initialized!
                let pat = if trial == 2 {
                    0u64
                } else {
                    0xA55A_F00F_3CC3_6996u64 ^ (trial as u64)
                };
                // SAFETY: AVX2 verified at runtime, `ptr` is 2 MiB-aligned (hence 32B-aligned) with `byte_len` committed bytes.
                let (gbs, cyc) = unsafe { probe_2m_dram_avx2_once(ptr, byte_len, pat) };
                samples_gbs[trial] = gbs;
                samples_cyc[trial] = cyc;
            }
            // Median of 3 trials eliminates OS interrupt outliers while preserving true channel speed.
            let mut idx = [0usize, 1, 2];
            idx.sort_by(|&a, &b| samples_gbs[a].total_cmp(&samples_gbs[b]));
            let med = idx[1];
            return SlabBandwidthProbe {
                bandwidth_gbs: samples_gbs[med],
                cycles_per_cache_line: samples_cyc[med],
                backing,
            };
        }
    }

    // Portable non-AVX2 fallback
    let slice = slab.as_mut_slice();
    for trial in 0..3usize {
        let fill_b = if trial == 2 { 0u8 } else { 0x5Au8 };
        slice.fill(fill_b);
        let t0 = Instant::now();
        let mut acc = 0u64;
        for chunk in slice.chunks_exact(64) {
            acc ^= u64::from_le_bytes(chunk[0..8].try_into().unwrap());
        }
        std::hint::black_box(acc);
        let secs = t0.elapsed().as_secs_f64().max(1e-9);
        samples_gbs[trial] = (slice.len() as f64) / secs / 1e9;
        samples_cyc[trial] = 0.0;
    }
    let mut idx = [0usize, 1, 2];
    idx.sort_by(|&a, &b| samples_gbs[a].total_cmp(&samples_gbs[b]));
    let med = idx[1];
    SlabBandwidthProbe {
        bandwidth_gbs: samples_gbs[med],
        cycles_per_cache_line: samples_cyc[med],
        backing,
    }
}

/// Timing-Guided `2 MiB` Dual-Channel Bandwidth Sieve (`VBS=2` user-mode safe).
///
/// Allocates `target_frames + safe_oversample` `2 MiB` slabs, pins the probe thread transiently
/// to a physical core for jitter-free `RDTSCP` measurement, probes each slab's cold-DRAM bandwidth,
/// retains the fastest `target_frames` slabs (preferentially isolating Dual-Channel interleaved DRAM
/// over slower Flex-Mode Single-Channel tail frames), and immediately releases the slower frames back to the OS.
pub fn sieve_dual_channel_2m_slabs(
    target_frames: usize,
    oversample_extra_frames: usize,
) -> Result<(Vec<LargePageSlab>, DualChannelSieveReport), String> {
    let privilege = enable_large_page_privilege();
    if target_frames == 0 {
        return Ok((
            Vec::new(),
            DualChannelSieveReport {
                privilege,
                backing: SlabBackingKind::VirtualAligned2M,
                probed_frames: 0,
                kept_frames: 0,
                discarded_frames: 0,
                fastest_gbs: 0.0,
                median_kept_gbs: 0.0,
                slowest_discarded_gbs: 0.0,
                dual_channel_frames: 0,
            },
        ));
    }

    // Guard physical RAM budget: never oversample past 25% of currently available physical RAM.
    let safe_max_frames = match query_system_ram() {
        Ok(ram) => ((ram.avail_phys_bytes / 4) as usize / LARGE_PAGE_BYTES).max(target_frames),
        Err(_) => target_frames.saturating_add(oversample_extra_frames.min(8)),
    };
    let desired_total = target_frames
        .saturating_add(oversample_extra_frames)
        .min(safe_max_frames)
        .max(target_frames);

    let mut candidates: Vec<LargePageSlab> = Vec::with_capacity(desired_total);
    for idx in 0..desired_total {
        match LargePageSlab::alloc_2m_frames(1) {
            Ok(slab) => candidates.push(slab),
            Err(e) => {
                if idx < target_frames {
                    return Err(e);
                }
                break;
            }
        }
    }

    // Transiently pin probe thread to physical core 0 so OS migration cannot skew RDTSCP deltas;
    // original thread affinity is automatically restored when `_affinity_guard` drops.
    let _affinity_guard = pin_current_thread_to_physical_core_scoped(0).ok();

    let mut measured: Vec<(LargePageSlab, SlabBandwidthProbe)> =
        Vec::with_capacity(candidates.len());
    for mut slab in candidates {
        let probe = probe_slab_dram_bandwidth(&mut slab);
        measured.push((slab, probe));
    }

    // Sort descending by measured cold-DRAM bandwidth (`GB/s`), tie-breaking by lower `cycles_per_cache_line`.
    measured.sort_by(|(_, a), (_, b)| {
        b.bandwidth_gbs
            .total_cmp(&a.bandwidth_gbs)
            .then_with(|| a.cycles_per_cache_line.total_cmp(&b.cycles_per_cache_line))
    });

    let probed_frames = measured.len();
    let fastest_gbs = measured.first().map_or(0.0, |(_, p)| p.bandwidth_gbs);
    let primary_backing = measured
        .first()
        .map_or(SlabBackingKind::VirtualAligned2M, |(_, p)| p.backing);

    let discarded_tail = measured.split_off(target_frames);
    let discarded_frames = discarded_tail.len();
    let slowest_discarded_gbs = discarded_tail
        .last()
        .map_or(0.0, |(_, p)| p.bandwidth_gbs);
    // Immediately return slower Single-Channel frames to the OS!
    drop(discarded_tail);

    let median_kept_gbs = measured[measured.len() / 2].1.bandwidth_gbs;
    // Dual-channel frames either stay within >= 75% of the peak observed DRAM channel bandwidth
    // (when bimodal Flex-Mode is active, single-channel drops to ~50% of dual-channel) or >= 18.0 GB/s.
    let dc_cutoff = (fastest_gbs * 0.75).min(18.0).max(fastest_gbs * 0.68);
    let dual_channel_frames = measured
        .iter()
        .filter(|(_, p)| p.bandwidth_gbs >= dc_cutoff && p.bandwidth_gbs > 0.0)
        .count();

    let kept_slabs: Vec<LargePageSlab> = measured.into_iter().map(|(s, _)| s).collect();
    let report = DualChannelSieveReport {
        privilege,
        backing: primary_backing,
        probed_frames,
        kept_frames: kept_slabs.len(),
        discarded_frames,
        fastest_gbs,
        median_kept_gbs,
        slowest_discarded_gbs,
        dual_channel_frames,
    };
    Ok((kept_slabs, report))
}

/// Returns the sorted primary logical CPU index for each distinct physical CPU core
/// (e.g. `[0, 2, 4, 6]` on a 4C/8T SMT processor), eliminating Hyper-Threading sibling contention.
#[cfg(windows)]
pub fn physical_core_cpu_ids() -> Vec<usize> {
    let mut returned_bytes: u32 = 0;
    // SAFETY: Size probe per Win32 contract.
    let _ = unsafe { GetLogicalProcessorInformation(null_mut(), &mut returned_bytes) };
    let elem_size = size_of::<SystemLogicalProcessorInformation>();
    if returned_bytes as usize >= elem_size {
        let cap = ((returned_bytes as usize) + elem_size - 1) / elem_size;
        // SAFETY: POD struct zero-init.
        let zero_elem: SystemLogicalProcessorInformation = unsafe { zeroed() };
        let mut entries = vec![zero_elem; cap];
        let mut actual = (cap * elem_size) as u32;
        // SAFETY: Writable slice of `actual` bytes.
        if unsafe { GetLogicalProcessorInformation(entries.as_mut_ptr(), &mut actual) } != 0 {
            let count = ((actual as usize) / elem_size).min(entries.len());
            let mut primary_cpus: Vec<usize> = entries[..count]
                .iter()
                .filter(|e| e.relationship == RELATION_PROCESSOR_CORE && e.processor_mask != 0)
                .map(|e| e.processor_mask.trailing_zeros() as usize)
                .collect();
            primary_cpus.sort_unstable();
            primary_cpus.dedup();
            if !primary_cpus.is_empty() {
                return primary_cpus;
            }
        }
    }
    let n = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1);
    (0..n).collect()
}

/// Returns the sorted primary logical CPU index for each distinct physical CPU core on Unix.
#[cfg(unix)]
pub fn physical_core_cpu_ids() -> Vec<usize> {
    let mut primaries: Vec<usize> = Vec::new();
    if let Ok(entries) = std::fs::read_dir("/sys/devices/system/cpu") {
        for entry in entries.flatten() {
            let fname = entry.file_name();
            let Some(name) = fname.to_str() else {
                continue;
            };
            let Some(num_s) = name.strip_prefix("cpu") else {
                continue;
            };
            if num_s.is_empty() || !num_s.bytes().all(|b| b.is_ascii_digit()) {
                continue;
            }
            if let Ok(sibs) =
                std::fs::read_to_string(entry.path().join("topology/thread_siblings_list"))
            {
                let canon = canonicalize_cpu_list(&sibs);
                if let Some(first_tok) = canon.split(',').next() {
                    if let Ok(first_cpu) = first_tok.trim().parse::<usize>() {
                        primaries.push(first_cpu);
                    }
                }
            }
        }
    }
    primaries.sort_unstable();
    primaries.dedup();
    if !primaries.is_empty() {
        return primaries;
    }
    let n = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1);
    (0..n).collect()
}

/// Thread-bound RAII guard restoring the calling thread's prior OS CPU affinity mask when dropped.
///
/// Marked `!Send` + `!Sync` via `PhantomData<*mut ()>` so it can never be moved and dropped on a
/// different OS thread than the one it pinned.
pub struct ThreadAffinityGuard {
    #[cfg(windows)]
    prev_mask: usize,
    #[cfg(all(unix, target_os = "linux"))]
    prev_set: [usize; 16],
    target_cpu: usize,
    _not_send: core::marker::PhantomData<*mut ()>,
}

impl ThreadAffinityGuard {
    /// Logical CPU ID to which the current thread was pinned.
    #[inline]
    pub fn pinned_cpu(&self) -> usize {
        self.target_cpu
    }
}

impl Drop for ThreadAffinityGuard {
    fn drop(&mut self) {
        #[cfg(windows)]
        {
            if self.prev_mask != 0 {
                // SAFETY: Restores valid prior thread affinity mask on current thread pseudo-handle.
                unsafe {
                    let _ = SetThreadAffinityMask(GetCurrentThread(), self.prev_mask);
                }
            }
        }
        #[cfg(all(unix, target_os = "linux"))]
        {
            // SAFETY: Restores saved 1024-bit `cpu_set_t` on current thread (`pid == 0`).
            unsafe {
                let _ = sched_setaffinity(
                    0,
                    core::mem::size_of_val(&self.prev_set),
                    self.prev_set.as_ptr(),
                );
            }
        }
    }
}

/// Pins the calling thread to `cpu_id` and returns a [`ThreadAffinityGuard`] that restores
/// the thread's original affinity mask on drop.
pub fn pin_current_thread_to_cpu_scoped(cpu_id: usize) -> Result<ThreadAffinityGuard, String> {
    #[cfg(windows)]
    {
        if cpu_id >= (usize::BITS as usize) {
            return Err(format!(
                "cpu_id {cpu_id} exceeds 64-bit processor group affinity mask"
            ));
        }
        let mask = 1usize << cpu_id;
        // SAFETY: `GetCurrentThread()` returns the current thread pseudo-handle (-2).
        let prev_mask = unsafe { SetThreadAffinityMask(GetCurrentThread(), mask) };
        if prev_mask == 0 {
            return Err(format!(
                "SetThreadAffinityMask(cpu={cpu_id}) failed with Win32 error {}",
                last_win32_error()
            ));
        }
        Ok(ThreadAffinityGuard {
            prev_mask,
            target_cpu: cpu_id,
            _not_send: core::marker::PhantomData,
        })
    }
    #[cfg(all(unix, target_os = "linux"))]
    {
        let word_bits = usize::BITS as usize;
        let max_cpus = 16 * word_bits;
        if cpu_id >= max_cpus {
            return Err(format!("cpu_id {cpu_id} >= {max_cpus}"));
        }
        let mut prev_set = [0usize; 16];
        // SAFETY: `prev_set` is a 128-byte (1024-CPU) `cpu_set_t` buffer.
        let get_rc = unsafe {
            sched_getaffinity(0, core::mem::size_of_val(&prev_set), prev_set.as_mut_ptr())
        };
        if get_rc != 0 {
            return Err("sched_getaffinity failed".to_string());
        }
        let mut new_set = [0usize; 16];
        new_set[cpu_id / word_bits] = 1usize << (cpu_id % word_bits);
        // SAFETY: `new_set` is a valid 128-byte `cpu_set_t` buffer.
        let set_rc =
            unsafe { sched_setaffinity(0, core::mem::size_of_val(&new_set), new_set.as_ptr()) };
        if set_rc != 0 {
            return Err(format!("sched_setaffinity(cpu={cpu_id}) failed"));
        }
        Ok(ThreadAffinityGuard {
            prev_set,
            target_cpu: cpu_id,
            _not_send: core::marker::PhantomData,
        })
    }
    #[cfg(all(unix, not(target_os = "linux")))]
    {
        Ok(ThreadAffinityGuard {
            target_cpu: cpu_id,
            _not_send: core::marker::PhantomData,
        })
    }
}

/// Permanently pins the calling worker thread to logical `cpu_id`.
pub fn pin_current_thread_to_cpu(cpu_id: usize) -> Result<(), String> {
    let guard = pin_current_thread_to_cpu_scoped(cpu_id)?;
    core::mem::forget(guard);
    Ok(())
}

/// Pins the calling thread to the primary hardware thread of `core_ordinal % physical_cores`,
/// returning an RAII [`ThreadAffinityGuard`] that restores prior affinity on drop.
pub fn pin_current_thread_to_physical_core_scoped(
    core_ordinal: usize,
) -> Result<ThreadAffinityGuard, String> {
    let cores = physical_core_cpu_ids();
    if cores.is_empty() {
        return Err("no physical CPU cores enumerated".to_string());
    }
    let cpu_id = cores[core_ordinal % cores.len()];
    pin_current_thread_to_cpu_scoped(cpu_id)
}

/// Permanently pins the calling worker thread to the primary hardware thread of
/// `core_ordinal % physical_cores` and returns the chosen logical `cpu_id`.
pub fn pin_current_thread_to_physical_core(core_ordinal: usize) -> Result<usize, String> {
    let guard = pin_current_thread_to_physical_core_scoped(core_ordinal)?;
    let cpu_id = guard.pinned_cpu();
    core::mem::forget(guard);
    Ok(cpu_id)
}

/// Live host power source & battery snapshot (used by `HyperDIMM` Battery Mode & Auto-Tuning).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SystemPowerSnapshot {
    pub on_battery: bool,
    pub battery_saver_active: bool,
    pub battery_percent: u8,
}

/// Queries live AC / Battery status (`GetSystemPowerStatus` on Windows; `/sys/class/power_supply` on Linux).
pub fn query_power_status() -> SystemPowerSnapshot {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct WinPowerStatus {
            ac_line_status: u8,
            battery_flag: u8,
            battery_life_percent: u8,
            system_status_flag: u8,
            battery_life_time: u32,
            battery_full_life_time: u32,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GetSystemPowerStatus(lp: *mut WinPowerStatus) -> i32;
        }
        let mut st = WinPowerStatus {
            ac_line_status: 1,
            battery_flag: 0,
            battery_life_percent: 100,
            system_status_flag: 0,
            battery_life_time: 0,
            battery_full_life_time: 0,
        };
        let ok = unsafe { GetSystemPowerStatus(&mut st) };
        if ok != 0 {
            let on_battery = st.ac_line_status == 0;
            let pct = if st.battery_life_percent <= 100 {
                st.battery_life_percent
            } else {
                100
            };
            return SystemPowerSnapshot {
                on_battery,
                battery_saver_active: st.system_status_flag == 1,
                battery_percent: pct,
            };
        }
        SystemPowerSnapshot {
            on_battery: false,
            battery_saver_active: false,
            battery_percent: 100,
        }
    }
    #[cfg(unix)]
    {
        let status = std::fs::read_to_string("/sys/class/power_supply/BAT0/status")
            .unwrap_or_default();
        let on_battery = status.trim().eq_ignore_ascii_case("Discharging");
        let pct = std::fs::read_to_string("/sys/class/power_supply/BAT0/capacity")
            .ok()
            .and_then(|s| s.trim().parse::<u8>().ok())
            .unwrap_or(100)
            .min(100);
        SystemPowerSnapshot {
            on_battery,
            battery_saver_active: on_battery && pct <= 20,
            battery_percent: pct,
        }
    }
}

/// Safely trims a single specific background `pid` if and only if it passes all fail-closed
/// protection invariants (not current PID, not foreground window, not critical Windows process,
/// not `Taskmgr.exe`, and `working_set >= min_working_set_mb`). Returns `Some(freed_bytes)` on trim.
pub fn trim_process_by_pid_safe(pid: u32, min_working_set_mb: u64) -> Option<u64> {
    #[cfg(windows)]
    {
        let current_pid = unsafe { GetCurrentProcessId() };
        if is_protected_pid(pid, current_pid, get_foreground_pid()) {
            return None;
        }
        let th = OwnedHandle::open_process(
            PROCESS_SET_QUOTA | PROCESS_QUERY_LIMITED_INFORMATION,
            pid,
        )?;
        let exe_name = query_process_image_basename(th.raw())?;
        if is_protected_process_name(&exe_name)
            || exe_name.eq_ignore_ascii_case("Taskmgr.exe")
            || exe_name.eq_ignore_ascii_case("explorer.exe")
        {
            return None;
        }
        let ws_before = get_process_memory_counters(th.raw()).ok()?.working_set_size as u64;
        if ws_before < min_working_set_mb.saturating_mul(MIB) {
            return None;
        }
        let ok = unsafe { K32EmptyWorkingSet(th.raw()) };
        if ok == 0 {
            return None;
        }
        let ws_after = get_process_memory_counters(th.raw())
            .map(|c| c.working_set_size as u64)
            .unwrap_or(ws_before);
        Some(ws_before.saturating_sub(ws_after))
    }
    #[cfg(unix)]
    {
        let _ = (pid, min_working_set_mb);
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::{compiler_fence, Ordering};
    use std::hint::black_box;

    #[inline(always)]
    fn deterministic_byte(idx: usize) -> u8 {
        let x = (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        (((x >> 32) ^ (x >> 15) ^ x) & 0xFF) as u8
    }

    #[test]
    fn test_live_system_ram_and_cpu_caches() {
        let ram = query_system_ram().expect("query_system_ram must succeed");
        let used_phys = ram.total_phys_bytes.saturating_sub(ram.avail_phys_bytes);
        println!(
            "[SystemRamSnapshot] load={}% total_phys={:.2} GiB used_phys={:.2} GiB avail_phys={:.2} GiB total_commit={:.2} GiB avail_commit={:.2} GiB flex_mode_risk={}",
            ram.memory_load_pct,
            ram.total_phys_bytes as f64 / GIB as f64,
            used_phys as f64 / GIB as f64,
            ram.avail_phys_bytes as f64 / GIB as f64,
            ram.total_commit_bytes as f64 / GIB as f64,
            ram.avail_commit_bytes as f64 / GIB as f64,
            ram.flex_mode_single_channel_risk,
        );

        assert!(ram.total_phys_bytes > 0);
        assert!(ram.avail_phys_bytes > 0);
        assert!(ram.avail_phys_bytes <= ram.total_phys_bytes);
        assert!(ram.total_commit_bytes >= ram.total_phys_bytes);
        assert!(ram.memory_load_pct <= 100);
        let expected_risk = used_phys > 8 * GIB || ram.avail_commit_bytes < 4 * GIB;
        assert_eq!(ram.flex_mode_single_channel_risk, expected_risk);

        let caches = query_cpu_caches().expect("query_cpu_caches must succeed");
        println!(
            "[CpuCacheTopology] physical_cores={} logical_cpus={} L1d={} KB L2={} KB L3={} KB",
            caches.physical_cores,
            caches.logical_cpus,
            caches.l1d_total_kb,
            caches.l2_total_kb,
            caches.l3_total_kb,
        );

        assert!(caches.physical_cores > 0);
        assert!(caches.logical_cpus >= caches.physical_cores);
        assert!(caches.l1d_total_kb > 0);
        assert!(caches.l2_total_kb > 0);
        assert!(
            caches.l3_total_kb > 0,
            "Expected non-zero L3 cache reported by OS"
        );
    }

    #[test]
    fn test_top_ram_processes_and_dry_run_reclaim() {
        let top = top_ram_processes(10);
        println!("[top_ram_processes(10)] returned {} entries:", top.len());
        for (rank, p) in top.iter().enumerate() {
            println!(
                "  #{:02} PID={:<6} {:<28} WS={:>7.2} MiB PeakWS={:>7.2} MiB Commit={:>7.2} MiB Faults={:<9} FG={}",
                rank + 1,
                p.pid,
                p.name,
                p.working_set_bytes as f64 / MIB as f64,
                p.peak_working_set_bytes as f64 / MIB as f64,
                p.private_commit_bytes as f64 / MIB as f64,
                p.page_faults,
                p.is_foreground,
            );
        }

        assert!(!top.is_empty(), "top_ram_processes(10) must not be empty");
        assert!(top.len() <= 10);
        assert!(top_ram_processes(0).is_empty());
        for pair in top.windows(2) {
            assert!(
                pair[0].working_set_bytes >= pair[1].working_set_bytes,
                "Processes must be sorted descending by working_set_bytes"
            );
        }
        for p in &top {
            assert_ne!(p.pid, 0);
            assert!(!p.name.is_empty());
            assert!(p.working_set_bytes > 0);
        }

        let report = reclaim_idle_working_sets(50, true);
        println!(
            "[ReclaimReport dry_run=true min=50MB] inspected={} eligible={} trimmed={} est_bytes={:.2} MiB avail_before={:.2} GiB avail_after={:.2} GiB",
            report.inspected_processes,
            report.eligible_processes,
            report.trimmed_processes,
            report.estimated_or_freed_bytes as f64 / MIB as f64,
            report.avail_phys_before as f64 / GIB as f64,
            report.avail_phys_after as f64 / GIB as f64,
        );

        assert!(report.dry_run);
        assert!(report.inspected_processes > 0);
        assert!(report.eligible_processes <= report.inspected_processes);
        assert_eq!(
            report.trimmed_processes, 0,
            "dry_run=true must NEVER trim any process"
        );
        assert_eq!(report.avail_phys_before, report.avail_phys_after);
        if report.eligible_processes > 0 {
            assert!(report.estimated_or_freed_bytes >= 50 * (MIB as i64));
        }
    }

    #[test]
    fn test_safety_protection_rules() {
        #[cfg(windows)]
        let cur_pid = unsafe { GetCurrentProcessId() };
        #[cfg(unix)]
        let cur_pid = std::process::id();

        assert!(is_protected_pid(0, cur_pid, Some(9999)));
        assert!(is_protected_pid(4, cur_pid, Some(9999)));
        assert!(is_protected_pid(cur_pid, cur_pid, Some(9999)));
        assert!(is_protected_pid(9999, cur_pid, Some(9999)));
        assert!(!is_protected_pid(12345, cur_pid, Some(9999)));

        let required_critical = [
            "smss.exe",
            "csrss.exe",
            "wininit.exe",
            "services.exe",
            "lsass.exe",
            "winlogon.exe",
            "dwm.exe",
            "svchost.exe",
            "MemCompression",
            "System",
        ];
        for name in required_critical {
            assert!(
                is_protected_process_name(name),
                "Critical process {name} must be protected"
            );
            assert!(
                is_protected_process_name(&name.to_ascii_uppercase()),
                "Uppercase critical process {name} must be protected"
            );
            let win_path = format!(r"C:\Windows\System32\{name}");
            assert!(
                is_protected_process_name(&win_path),
                "Full path {win_path} must be protected"
            );
        }
        assert!(is_protected_process_name(""));
        assert!(!is_protected_process_name(r"C:\Apps\worker_bg.exe"));
        assert!(!is_protected_process_name("/usr/local/bin/worker_bg"));
    }

    #[test]
    fn test_deterministic_32mb_working_set_trim_and_data_integrity() {
        const BUF_BYTES: usize = 32 * 1024 * 1024;
        let mut buf = vec![0u8; BUF_BYTES];

        // Dirty every byte (all 8,192 4-KB pages) with a deterministic pattern so the OS faults
        // all 32 MiB into our physical working set.
        for (i, slot) in buf.iter_mut().enumerate() {
            *slot = deterministic_byte(i);
        }
        black_box(buf.as_mut_slice());
        compiler_fence(Ordering::SeqCst);

        let (ws_before, ws_after) = trim_current_process_working_set()
            .expect("trim_current_process_working_set must succeed");
        compiler_fence(Ordering::SeqCst);

        let dropped_bytes = ws_before.saturating_sub(ws_after);
        println!(
            "[SelfTrim 32 MiB] ws_before={:.2} MiB ({} B) -> ws_after={:.2} MiB ({} B), dropped={:.2} MiB ({} B)",
            ws_before as f64 / MIB as f64,
            ws_before,
            ws_after as f64 / MIB as f64,
            ws_after,
            dropped_bytes as f64 / MIB as f64,
            dropped_bytes,
        );

        assert!(
            ws_before >= BUF_BYTES as u64,
            "Expected ws_before ({ws_before}) >= 32 MiB ({BUF_BYTES}) after touching all pages"
        );
        #[cfg(windows)]
        assert!(
            ws_after < ws_before && dropped_bytes >= 16 * MIB,
            "Expected working set to drop cleanly (before={ws_before}, after={ws_after})"
        );
        #[cfg(unix)]
        assert!(
            ws_after > 0,
            "Expected positive RSS on Linux (Swap may be 0B on CI/Colab so anonymous pages remain resident: before={ws_before}, after={ws_after})"
        );

        // Verify 100% bit-exact integrity across all 33,554,432 bytes.
        let slice = black_box(buf.as_slice());
        for (i, &actual) in slice.iter().enumerate() {
            let expected = deterministic_byte(i);
            if actual != expected {
                panic!(
                    "Memory corruption after working-set trim at byte offset {i}: got {actual:#04x}, expected {expected:#04x}"
                );
            }
        }
        println!("[SelfTrim 32 MiB] Verified all {} bytes 100% intact post-trim.", slice.len());
    }

    #[test]
    fn test_large_page_privilege_and_dual_channel_2m_sieve_and_affinity() {
        let priv_status = enable_large_page_privilege();
        println!(
            "[LargePagePrivilege] enabled={} min_bytes={} ({:.2} MiB) detail='{}'",
            priv_status.enabled,
            priv_status.large_page_min_bytes,
            priv_status.large_page_min_bytes as f64 / MIB as f64,
            priv_status.detail
        );
        assert!(priv_status.large_page_min_bytes >= LARGE_PAGE_BYTES);

        // Edge case: 0-byte and 0-frame allocations must succeed cleanly with 0 physical capacity.
        let empty = LargePageSlab::alloc_bytes_aligned(0).expect("0-byte slab must succeed");
        assert!(empty.is_empty());
        assert_eq!(empty.len(), 0);
        assert_eq!(empty.capacity_bytes(), 0);
        assert!(empty.is_2m_aligned());
        assert_eq!(empty.as_slice().len(), 0);

        let (empty_sieve, empty_rep) =
            sieve_dual_channel_2m_slabs(0, 2).expect("0-frame sieve must succeed");
        assert!(empty_sieve.is_empty());
        assert_eq!(empty_rep.kept_frames, 0);

        // Live Dual-Channel 2 MiB Sieve: request 4 frames (8 MiB > 6 MiB L3) with +2 oversampled frames (12 MiB probed)
        let (mut kept, rep) =
            sieve_dual_channel_2m_slabs(4, 2).expect("sieve_dual_channel_2m_slabs(4, 2) must succeed");
        println!(
            "[DualChannelSieve 4+2 x 2MiB] backing={:?} probed={} kept={} discarded={} fastest={:.2} GB/s median_kept={:.2} GB/s slowest_discarded={:.2} GB/s dual_ch_frames={}",
            rep.backing,
            rep.probed_frames,
            rep.kept_frames,
            rep.discarded_frames,
            rep.fastest_gbs,
            rep.median_kept_gbs,
            rep.slowest_discarded_gbs,
            rep.dual_channel_frames,
        );

        assert_eq!(kept.len(), 4);
        assert_eq!(rep.kept_frames, 4);
        assert!(rep.probed_frames >= 4);
        assert!(rep.fastest_gbs > 0.0);
        assert!(rep.median_kept_gbs > 0.0);
        if rep.discarded_frames > 0 {
            assert!(
                rep.fastest_gbs >= rep.slowest_discarded_gbs,
                "Sieve must retain frames >= discarded frames ({:.2} vs {:.2} GB/s)",
                rep.fastest_gbs,
                rep.slowest_discarded_gbs
            );
        }

        for (f_idx, slab) in kept.iter_mut().enumerate() {
            assert!(slab.is_2m_aligned(), "frame {f_idx} must be 2 MiB-aligned");
            assert_eq!(slab.len(), LARGE_PAGE_BYTES);
            // Probe must leave slab cleanly zero-initialized
            assert!(
                slab.as_slice().iter().all(|&b| b == 0),
                "frame {f_idx} must be zero-initialized after sieve"
            );
            // Verify full read/write accessibility across boundaries
            let s = slab.as_mut_slice();
            s[0] = 0xAB;
            s[LARGE_PAGE_BYTES - 1] = 0xCD;
            assert_eq!(s[0], 0xAB);
            assert_eq!(s[LARGE_PAGE_BYTES - 1], 0xCD);
        }
        drop(kept);

        // Verify physical-core enumeration & scoped thread affinity pin + restore
        let phys_cpus = physical_core_cpu_ids();
        let topo = query_cpu_caches().unwrap();
        println!("[PhysicalCoreCPUs] {:?} (physical_cores={})", phys_cpus, topo.physical_cores);
        assert!(!phys_cpus.is_empty());
        assert_eq!(phys_cpus.len(), topo.physical_cores);

        for ord in 0..phys_cpus.len() {
            let guard = pin_current_thread_to_physical_core_scoped(ord)
                .expect("pin_current_thread_to_physical_core_scoped must succeed");
            assert_eq!(guard.pinned_cpu(), phys_cpus[ord]);
            let (tsc, _aux) = rdtscp_cycles();
            #[cfg(target_arch = "x86_64")]
            assert!(tsc > 0);
            drop(guard);
        }

        // Invalid out-of-range CPU index (>= 64 on Win64) must return clean Err without panicking
        assert!(pin_current_thread_to_cpu_scoped(10_000).is_err());
    }
}
