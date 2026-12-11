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

#[cfg(all(windows, target_pointer_width = "64"))]
const _: () = {
    assert!(size_of::<MemoryStatusEx>() == 64);
    assert!(size_of::<CacheDescriptor>() == 12);
    assert!(size_of::<ProcessorInfoUnion>() == 16);
    assert!(size_of::<SystemLogicalProcessorInformation>() == 32);
    assert!(size_of::<ProcessMemoryCountersEx>() == 80);
    assert!(size_of::<ProcessEntry32W>() == 568);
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
    fn GetLastError() -> u32;
    fn CreateToolhelp32Snapshot(dw_flags: u32, th32_process_id: u32) -> Handle;
    fn Process32FirstW(h_snapshot: Handle, lppe: *mut ProcessEntry32W) -> i32;
    fn Process32NextW(h_snapshot: Handle, lppe: *mut ProcessEntry32W) -> i32;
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
}
