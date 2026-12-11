// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Hardware-verified profiling engine for Windows 11 x86-64 (`hyperram_profiler`).
//!
//! Pure `std` Rust implementation using direct `extern "system"` FFI to Windows
//! `pdh.dll` and `kernel32.dll` with zero external crate dependencies and strict
//! RAII handle management (`Drop` closes every `PDH_HQUERY` and Win32 `HANDLE`).
//!
//! Provides:
//! 1. Intel RAPL package/core/DRAM energy (`EmiMeasurementUnitPicowattHours`: `1 pWh = 3.6e-9 J`)
//!    and real-time power (milliwatts -> Watts) cross-checking + APERF/MPERF effective CPU
//!    frequency via `pdh.dll`.
//! 2. Serialized `RDTSCP` cycles, per-thread unhalted cycle accounting (`QueryThreadCycleTime`),
//!    process working-set / commit / page-fault deltas (`K32GetProcessMemoryInfo`), and OS I/O
//!    operation/byte deltas (`GetProcessIoCounters`).
//! 3. Zero-allocation in-place nanosecond latency percentile statistics (`LatencyStats`).
//! 4. Physical volume/disk I/O counter snapshots via `IOCTL_DISK_PERFORMANCE` (`0x00070020`).

#[cfg(not(all(windows, target_arch = "x86_64")))]
compile_error!("hyperram_profiler only supports Windows x86_64 targets.");

use core::arch::x86_64::{__rdtscp, _mm_lfence};
use core::ffi::c_void;
use core::mem::{size_of, zeroed};
use core::ptr::{null, null_mut};
use std::time::{Duration, Instant};

type Handle = *mut c_void;
type PdhHQuery = *mut c_void;
type PdhHCounter = *mut c_void;

const INVALID_HANDLE_VALUE: Handle = (-1isize) as Handle;
const ERROR_SUCCESS: u32 = 0;

const PDH_FMT_DOUBLE: u32 = 0x0000_0200;
const PDH_FMT_LARGE: u32 = 0x0000_0400;
const PDH_FMT_NOCAP100: u32 = 0x0000_8000;

const PDH_CSTATUS_VALID_DATA: u32 = 0x0000_0000;
const PDH_CSTATUS_NEW_DATA: u32 = 0x0000_0001;

const FILE_SHARE_READ: u32 = 0x0000_0001;
const FILE_SHARE_WRITE: u32 = 0x0000_0002;
const OPEN_EXISTING: u32 = 3;
const IOCTL_DISK_PERFORMANCE: u32 = 0x0007_0020;

// Windows Energy Metering Interface (`shared/emi.h`: `EmiMeasurementUnitPicowattHours`)
// reports `\Energy Meter(*)\Energy` in picowatt-hours (`1 pWh = 3600 pJ = 3.6e-9 J`),
// cross-checked directly against `\Energy Meter(*)\Power` in milliwatts (`1e-3 W`).
const PICOWATT_HOURS_TO_JOULES: f64 = 3.6e-9;
const MILLIWATTS_TO_WATTS: f64 = 1e-3;

const COUNTER_DRAM_ENERGY: &str = r"\Energy Meter(RAPL_Package0_DRAM)\Energy";
const COUNTER_DRAM_POWER: &str = r"\Energy Meter(RAPL_Package0_DRAM)\Power";
const COUNTER_PP0_ENERGY: &str = r"\Energy Meter(RAPL_Package0_PP0)\Energy";
const COUNTER_PP0_POWER: &str = r"\Energy Meter(RAPL_Package0_PP0)\Power";
const COUNTER_PKG_ENERGY: &str = r"\Energy Meter(RAPL_Package0_PKG)\Energy";
const COUNTER_PKG_POWER: &str = r"\Energy Meter(RAPL_Package0_PKG)\Power";
const COUNTER_PROC_PERF_PCT: &str = r"\Processor Information(_Total)\% Processor Performance";
const COUNTER_PROC_FREQ_MHZ: &str = r"\Processor Information(_Total)\Processor Frequency";

#[repr(C)]
#[derive(Clone, Copy)]
union PdhFmtValueUnion {
    long_value: i32,
    double_value: f64,
    large_value: i64,
    ansi_string_value: *const u8,
    wide_string_value: *const u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PdhFmtCounterValue {
    c_status: u32,
    value: PdhFmtValueUnion,
}

#[repr(C)]
#[derive(Clone, Copy)]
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

#[repr(C)]
#[derive(Clone, Copy)]
struct IoCounters {
    read_operation_count: u64,
    write_operation_count: u64,
    other_operation_count: u64,
    read_transfer_count: u64,
    write_transfer_count: u64,
    other_transfer_count: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DiskPerformanceRaw {
    bytes_read: i64,
    bytes_written: i64,
    read_time: i64,
    write_time: i64,
    idle_time: i64,
    read_count: u32,
    write_count: u32,
    queue_depth: u32,
    split_count: u32,
    query_time: i64,
    storage_device_number: u32,
    storage_manager_name: [u16; 8],
}

const _: () = {
    assert!(size_of::<PdhFmtValueUnion>() == 8);
    assert!(size_of::<PdhFmtCounterValue>() == 16);
    assert!(size_of::<ProcessMemoryCountersEx>() == 80);
    assert!(size_of::<IoCounters>() == 48);
    assert!(size_of::<DiskPerformanceRaw>() == 88);
};

#[link(name = "pdh")]
extern "system" {
    fn PdhOpenQueryW(
        sz_data_source: *const u16,
        dw_user_data: usize,
        ph_query: *mut PdhHQuery,
    ) -> u32;
    fn PdhAddEnglishCounterW(
        h_query: PdhHQuery,
        sz_full_counter_path: *const u16,
        dw_user_data: usize,
        ph_counter: *mut PdhHCounter,
    ) -> u32;
    fn PdhCollectQueryData(h_query: PdhHQuery) -> u32;
    fn PdhGetFormattedCounterValue(
        h_counter: PdhHCounter,
        dw_format: u32,
        lpdw_type: *mut u32,
        p_value: *mut PdhFmtCounterValue,
    ) -> u32;
    fn PdhCloseQuery(h_query: PdhHQuery) -> u32;
}

#[link(name = "kernel32")]
extern "system" {
    fn GetCurrentProcess() -> Handle;
    fn GetCurrentThread() -> Handle;
    fn QueryThreadCycleTime(thread_handle: Handle, cycle_time: *mut u64) -> i32;
    fn K32GetProcessMemoryInfo(
        process: Handle,
        ppsmem_counters: *mut ProcessMemoryCountersEx,
        cb: u32,
    ) -> i32;
    fn GetProcessIoCounters(h_process: Handle, lp_io_counters: *mut IoCounters) -> i32;
    fn CreateFileW(
        lp_file_name: *const u16,
        dw_desired_access: u32,
        dw_share_mode: u32,
        lp_security_attributes: *mut c_void,
        dw_creation_disposition: u32,
        dw_flags_and_attributes: u32,
        h_template_file: Handle,
    ) -> Handle;
    fn DeviceIoControl(
        h_device: Handle,
        dw_io_control_code: u32,
        lp_in_buffer: *const c_void,
        n_in_buffer_size: u32,
        lp_out_buffer: *mut c_void,
        n_out_buffer_size: u32,
        lp_bytes_returned: *mut u32,
        lp_overlapped: *mut c_void,
    ) -> i32;
    fn CloseHandle(h_object: Handle) -> i32;
    fn GetLastError() -> u32;
}

/// RAII wrapper for Win32 `HANDLE` ensuring `CloseHandle` on all control paths.
struct OwnedWinHandle(Handle);

impl OwnedWinHandle {
    #[inline]
    fn new(h: Handle) -> Result<Self, u32> {
        if h.is_null() || h == INVALID_HANDLE_VALUE {
            // SAFETY: `GetLastError` reads thread-local Win32 error code without side effects.
            Err(unsafe { GetLastError() })
        } else {
            Ok(Self(h))
        }
    }

    #[inline]
    fn raw(&self) -> Handle {
        self.0
    }
}

impl Drop for OwnedWinHandle {
    fn drop(&mut self) {
        if !self.0.is_null() && self.0 != INVALID_HANDLE_VALUE {
            // SAFETY: `self.0` was validated as a live Win32 handle at construction and is closed once.
            unsafe {
                let _ = CloseHandle(self.0);
            }
            self.0 = null_mut();
        }
    }
}

/// RAII wrapper for `PDH_HQUERY` ensuring `PdhCloseQuery` releases the query and all counters.
struct OwnedPdhQuery {
    query: PdhHQuery,
    dram_energy: Option<PdhHCounter>,
    dram_power: Option<PdhHCounter>,
    pp0_energy: Option<PdhHCounter>,
    pp0_power: Option<PdhHCounter>,
    pkg_energy: Option<PdhHCounter>,
    pkg_power: Option<PdhHCounter>,
    proc_perf_pct: Option<PdhHCounter>,
    proc_freq_mhz: Option<PdhHCounter>,
    rapl_counters_present: bool,
}

impl OwnedPdhQuery {
    fn open() -> Option<Self> {
        let mut query: PdhHQuery = null_mut();
        // SAFETY: `query` is a valid stack out-pointer; `null()` selects real-time local PDH source.
        let status = unsafe { PdhOpenQueryW(null(), 0, &mut query) };
        if status != ERROR_SUCCESS || query.is_null() {
            return None;
        }

        // Construct guard immediately so any subsequent work or panic still closes `query`.
        let mut guard = Self {
            query,
            dram_energy: None,
            dram_power: None,
            pp0_energy: None,
            pp0_power: None,
            pkg_energy: None,
            pkg_power: None,
            proc_perf_pct: None,
            proc_freq_mhz: None,
            rapl_counters_present: false,
        };

        guard.dram_energy = add_english_counter(query, COUNTER_DRAM_ENERGY);
        guard.dram_power = add_english_counter(query, COUNTER_DRAM_POWER);
        guard.pp0_energy = add_english_counter(query, COUNTER_PP0_ENERGY);
        guard.pp0_power = add_english_counter(query, COUNTER_PP0_POWER);
        guard.pkg_energy = add_english_counter(query, COUNTER_PKG_ENERGY);
        guard.pkg_power = add_english_counter(query, COUNTER_PKG_POWER);
        guard.proc_perf_pct = add_english_counter(query, COUNTER_PROC_PERF_PCT);
        guard.proc_freq_mhz = add_english_counter(query, COUNTER_PROC_FREQ_MHZ);

        guard.rapl_counters_present = guard.pkg_energy.is_some()
            && (guard.dram_energy.is_some() || guard.pp0_energy.is_some());

        Some(guard)
    }

    #[inline]
    fn collect(&self) -> bool {
        if self.query.is_null() {
            return false;
        }
        // SAFETY: `self.query` is an open PDH query handle owned by `self`.
        unsafe { PdhCollectQueryData(self.query) == ERROR_SUCCESS }
    }
}

impl Drop for OwnedPdhQuery {
    fn drop(&mut self) {
        if !self.query.is_null() {
            // SAFETY: `self.query` was opened by `PdhOpenQueryW` and is closed exactly once here.
            // `PdhCloseQuery` automatically closes all counter handles attached to `self.query`.
            unsafe {
                let _ = PdhCloseQuery(self.query);
            }
            self.query = null_mut();
        }
    }
}

fn encode_utf16_nul(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(core::iter::once(0)).collect()
}

fn add_english_counter(query: PdhHQuery, path: &str) -> Option<PdhHCounter> {
    let wide = encode_utf16_nul(path);
    let mut counter: PdhHCounter = null_mut();
    // SAFETY: `query` is valid, `wide` is NUL-terminated UTF-16, `counter` is a valid out-pointer.
    let status = unsafe { PdhAddEnglishCounterW(query, wide.as_ptr(), 0, &mut counter) };
    if status == ERROR_SUCCESS && !counter.is_null() {
        Some(counter)
    } else {
        None
    }
}

#[inline]
fn read_counter_i64(counter: Option<PdhHCounter>) -> Option<i64> {
    let h = counter?;
    let mut fmt: PdhFmtCounterValue = unsafe { zeroed() };
    // SAFETY: `h` belongs to an open query after `PdhCollectQueryData`, `fmt` is properly aligned.
    let status =
        unsafe { PdhGetFormattedCounterValue(h, PDH_FMT_LARGE, null_mut(), &mut fmt) };
    if status == ERROR_SUCCESS
        && (fmt.c_status == PDH_CSTATUS_VALID_DATA || fmt.c_status == PDH_CSTATUS_NEW_DATA)
    {
        // SAFETY: `PDH_FMT_LARGE` populates `large_value` when `status == ERROR_SUCCESS`.
        Some(unsafe { fmt.value.large_value })
    } else {
        None
    }
}

#[inline]
fn read_counter_f64_uncapped(counter: Option<PdhHCounter>) -> Option<f64> {
    let h = counter?;
    let mut fmt: PdhFmtCounterValue = unsafe { zeroed() };
    // SAFETY: `h` belongs to an open query after `PdhCollectQueryData`, `fmt` is properly aligned.
    let status = unsafe {
        PdhGetFormattedCounterValue(
            h,
            PDH_FMT_DOUBLE | PDH_FMT_NOCAP100,
            null_mut(),
            &mut fmt,
        )
    };
    if status == ERROR_SUCCESS
        && (fmt.c_status == PDH_CSTATUS_VALID_DATA || fmt.c_status == PDH_CSTATUS_NEW_DATA)
    {
        // SAFETY: `PDH_FMT_DOUBLE` populates `double_value` when `status == ERROR_SUCCESS`.
        let val = unsafe { fmt.value.double_value };
        if val.is_finite() {
            Some(val)
        } else {
            None
        }
    } else {
        None
    }
}

#[inline(always)]
fn read_rdtscp_start() -> u64 {
    let mut aux: u32 = 0;
    // SAFETY: Windows 11 x86-64 mandates SSE2 `lfence` and `rdtscp`.
    unsafe {
        _mm_lfence();
        let tsc = __rdtscp(&mut aux);
        _mm_lfence();
        tsc
    }
}

#[inline(always)]
fn read_rdtscp_end() -> u64 {
    let mut aux: u32 = 0;
    // SAFETY: `__rdtscp` waits for prior instructions to retire; `_mm_lfence` prevents younger loads/stores.
    unsafe {
        let tsc = __rdtscp(&mut aux);
        _mm_lfence();
        tsc
    }
}

#[inline]
fn read_thread_cycles() -> u64 {
    let mut cycles: u64 = 0;
    // SAFETY: `GetCurrentThread()` returns pseudo-handle `-2`; `cycles` is a valid out-pointer.
    let ok = unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut cycles) };
    if ok != 0 {
        cycles
    } else {
        0
    }
}

#[inline]
fn read_process_mem() -> Option<ProcessMemoryCountersEx> {
    let mut pmc: ProcessMemoryCountersEx = unsafe { zeroed() };
    pmc.cb = size_of::<ProcessMemoryCountersEx>() as u32;
    // SAFETY: `GetCurrentProcess()` returns pseudo-handle `-1`; `pmc` size matches `cb`.
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) };
    if ok != 0 {
        Some(pmc)
    } else {
        None
    }
}

#[inline]
fn read_process_io() -> Option<IoCounters> {
    let mut io: IoCounters = unsafe { zeroed() };
    // SAFETY: `GetCurrentProcess()` returns pseudo-handle `-1`; `io` is a valid 48-byte `IO_COUNTERS`.
    let ok = unsafe { GetProcessIoCounters(GetCurrentProcess(), &mut io) };
    if ok != 0 {
        Some(io)
    } else {
        None
    }
}

/// Complete hardware & OS telemetry profile over a measured interval.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct HardwareProfile {
    pub wall_sec: f64,
    pub rdtsc_cycles: u64,
    pub thread_cycles: u64,
    pub effective_freq_ghz: f64,
    pub dram_joules: f64,
    pub core_pp0_joules: f64,
    pub pkg_joules: f64,
    pub avg_dram_watts: f64,
    pub avg_core_watts: f64,
    pub avg_pkg_watts: f64,
    pub page_fault_delta: u64,
    pub working_set_delta_bytes: i64,
    pub commit_delta_bytes: i64,
    pub io_read_bytes_delta: u64,
    pub io_write_bytes_delta: u64,
    pub io_write_ops_delta: u64,
    pub rapl_available: bool,
}

impl HardwareProfile {
    /// Computes package energy efficiency in Joules per logical Gigabyte (`10^9` bytes).
    #[inline]
    pub fn pkg_joules_per_gb(&self, logical_bytes: usize) -> f64 {
        if logical_bytes == 0 {
            0.0
        } else {
            self.pkg_joules / (logical_bytes as f64 * 1e-9)
        }
    }

    /// Computes DRAM energy efficiency in Joules per logical Gigabyte (`10^9` bytes).
    #[inline]
    pub fn dram_joules_per_gb(&self, logical_bytes: usize) -> f64 {
        if logical_bytes == 0 {
            0.0
        } else {
            self.dram_joules / (logical_bytes as f64 * 1e-9)
        }
    }

    /// Computes thread unhalted cycles per processed element.
    #[inline]
    pub fn thread_cycles_per_elem(&self, elements: usize) -> f64 {
        if elements == 0 {
            0.0
        } else {
            self.thread_cycles as f64 / elements as f64
        }
    }
}

/// Independent cross-check readings from PDH `\Energy Meter(*)\Power` (milliwatts -> Watts),
/// allowing direct unit verification against `\Energy` picowatt-hour deltas (`Power_W * wall_sec == Energy_J`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RaplPowerCrossCheck {
    pub pdh_dram_watts: f64,
    pub pdh_core_pp0_watts: f64,
    pub pdh_pkg_watts: f64,
    pub pdh_proc_freq_mhz: f64,
    pub pdh_proc_perf_pct: f64,
}

/// Instantaneous OS process memory & I/O counter snapshot (`K32GetProcessMemoryInfo` + `GetProcessIoCounters`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ProcessOsSnapshot {
    pub page_fault_count: u64,
    pub working_set_bytes: usize,
    pub private_commit_bytes: usize,
    pub io_read_ops: u64,
    pub io_write_ops: u64,
    pub io_read_bytes: u64,
    pub io_write_bytes: u64,
}

/// Queries the current process's exact OS memory and I/O counters.
pub fn query_process_os_snapshot() -> Result<ProcessOsSnapshot, String> {
    let mem = read_process_mem()
        .ok_or_else(|| format!("K32GetProcessMemoryInfo failed (win32 error {})", unsafe { GetLastError() }))?;
    let io = read_process_io()
        .ok_or_else(|| format!("GetProcessIoCounters failed (win32 error {})", unsafe { GetLastError() }))?;
    Ok(ProcessOsSnapshot {
        page_fault_count: mem.page_fault_count as u64,
        working_set_bytes: mem.working_set_size,
        private_commit_bytes: mem.private_usage,
        io_read_ops: io.read_operation_count,
        io_write_ops: io.write_operation_count,
        io_read_bytes: io.read_transfer_count,
        io_write_bytes: io.write_transfer_count,
    })
}

/// Per-second telemetry sample for sustained thermal / power / bandwidth runs (e.g., 60-second runs).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SustainedSample {
    pub sec_idx: usize,
    pub logical_gb_s: f64,
    pub freq_ghz: f64,
    pub dram_watts: f64,
    pub core_watts: f64,
    pub pkg_watts: f64,
    pub page_faults: u64,
}

#[derive(Clone, Copy, Default)]
struct BaselineSnapshot {
    wall_start: Option<Instant>,
    rdtsc_start: u64,
    thread_cycles_start: u64,
    dram_pwh_start: Option<i64>,
    pp0_pwh_start: Option<i64>,
    pkg_pwh_start: Option<i64>,
    mem_start: Option<ProcessMemoryCountersEx>,
    io_start: Option<IoCounters>,
    pdh_collected_ok: bool,
}

/// Hardware-backed profiling session holding an RAII `PDH_HQUERY` handle and start snapshot.
///
/// Can be used one-shot via [`ProfilerSession::start`] + [`ProfilerSession::stop`], or reused
/// across many benchmarks without re-opening PDH handles via [`ProfilerSession::new`] +
/// [`ProfilerSession::profile`] / [`ProfilerSession::begin`] + [`ProfilerSession::finish`].
pub struct ProfilerSession {
    pdh: Option<OwnedPdhQuery>,
    baseline: BaselineSnapshot,
    last_crosscheck: RaplPowerCrossCheck,
}

impl Default for ProfilerSession {
    fn default() -> Self {
        Self::new()
    }
}

impl ProfilerSession {
    /// Opens a reusable hardware profiler session and primes the PDH counters.
    pub fn new() -> Self {
        let pdh = OwnedPdhQuery::open();
        let mut session = Self {
            pdh,
            baseline: BaselineSnapshot::default(),
            last_crosscheck: RaplPowerCrossCheck::default(),
        };
        session.begin();
        session
    }

    /// Creates a new profiler session and immediately latches the start snapshot.
    #[inline]
    pub fn start() -> Self {
        Self::new()
    }

    /// Returns whether live Intel RAPL energy counters are available on this host.
    #[inline]
    pub fn is_rapl_available(&self) -> bool {
        self.pdh
            .as_ref()
            .map(|q| q.rapl_counters_present)
            .unwrap_or(false)
    }

    /// Returns the independent PDH `\Power` and `% Processor Performance` readings from the last `finish` / `stop`.
    #[inline]
    pub fn last_power_crosscheck(&self) -> RaplPowerCrossCheck {
        self.last_crosscheck
    }

    /// Latches a fresh baseline snapshot across PDH RAPL, OS memory/I/O, thread cycles, wall clock, and RDTSCP.
    pub fn begin(&mut self) {
        let mut pdh_collected_ok = false;
        let (mut dram_pj, mut pp0_pj, mut pkg_pj) = (None, None, None);

        if let Some(ref q) = self.pdh {
            if q.collect() {
                pdh_collected_ok = true;
                dram_pj = read_counter_i64(q.dram_energy);
                pp0_pj = read_counter_i64(q.pp0_energy);
                pkg_pj = read_counter_i64(q.pkg_energy);
            }
        }

        let mem_start = read_process_mem();
        let io_start = read_process_io();
        let thread_cycles_start = read_thread_cycles();
        let wall_start = Instant::now();
        let rdtsc_start = read_rdtscp_start();

        self.baseline = BaselineSnapshot {
            wall_start: Some(wall_start),
            rdtsc_start,
            thread_cycles_start,
            dram_pwh_start: dram_pj,
            pp0_pwh_start: pp0_pj,
            pkg_pwh_start: pkg_pj,
            mem_start,
            io_start,
            pdh_collected_ok,
        };
    }

    /// Latches the end snapshot, computes deltas since [`ProfilerSession::begin`], and keeps the session open for reuse.
    pub fn finish(&mut self) -> HardwareProfile {
        let rdtsc_end = read_rdtscp_end();
        let wall_sec = self
            .baseline
            .wall_start
            .map(|t0| t0.elapsed().as_secs_f64())
            .unwrap_or(0.0);
        let thread_cycles_end = read_thread_cycles();
        let mem_end = read_process_mem();
        let io_end = read_process_io();

        let rdtsc_cycles = rdtsc_end.saturating_sub(self.baseline.rdtsc_start);
        let thread_cycles = thread_cycles_end.saturating_sub(self.baseline.thread_cycles_start);

        let mut dram_joules = 0.0;
        let mut core_pp0_joules = 0.0;
        let mut pkg_joules = 0.0;
        let mut rapl_available = false;
        let mut crosscheck = RaplPowerCrossCheck::default();

        if let Some(ref q) = self.pdh {
            if self.baseline.pdh_collected_ok && q.collect() {
                let dram_end = read_counter_i64(q.dram_energy);
                let pp0_end = read_counter_i64(q.pp0_energy);
                let pkg_end = read_counter_i64(q.pkg_energy);

                let pdh_dram_w = read_counter_f64_uncapped(q.dram_power)
                    .map(|mw| mw.max(0.0) * MILLIWATTS_TO_WATTS)
                    .unwrap_or(0.0);
                let pdh_pp0_w = read_counter_f64_uncapped(q.pp0_power)
                    .map(|mw| mw.max(0.0) * MILLIWATTS_TO_WATTS)
                    .unwrap_or(0.0);
                let pdh_pkg_w = read_counter_f64_uncapped(q.pkg_power)
                    .map(|mw| mw.max(0.0) * MILLIWATTS_TO_WATTS)
                    .unwrap_or(0.0);
                let proc_perf_pct = read_counter_f64_uncapped(q.proc_perf_pct).unwrap_or(0.0);
                let proc_freq_mhz = read_counter_f64_uncapped(q.proc_freq_mhz).unwrap_or(0.0);

                crosscheck = RaplPowerCrossCheck {
                    pdh_dram_watts: pdh_dram_w,
                    pdh_core_pp0_watts: pdh_pp0_w,
                    pdh_pkg_watts: pdh_pkg_w,
                    pdh_proc_freq_mhz: proc_freq_mhz,
                    pdh_proc_perf_pct: proc_perf_pct,
                };

                dram_joules = compute_energy_joules(
                    self.baseline.dram_pwh_start,
                    dram_end,
                    pdh_dram_w,
                    wall_sec,
                );
                core_pp0_joules = compute_energy_joules(
                    self.baseline.pp0_pwh_start,
                    pp0_end,
                    pdh_pp0_w,
                    wall_sec,
                );
                pkg_joules = compute_energy_joules(
                    self.baseline.pkg_pwh_start,
                    pkg_end,
                    pdh_pkg_w,
                    wall_sec,
                );

                rapl_available =
                    q.rapl_counters_present && self.baseline.pkg_pwh_start.is_some() && pkg_end.is_some();
            }
        }
        self.last_crosscheck = crosscheck;

        let (avg_dram_watts, avg_core_watts, avg_pkg_watts) = if wall_sec > 0.0 {
            (
                dram_joules / wall_sec,
                core_pp0_joules / wall_sec,
                pkg_joules / wall_sec,
            )
        } else {
            (0.0, 0.0, 0.0)
        };

        // Effective core clock in GHz: prefer hardware APERF/MPERF (% Processor Performance * Base MHz),
        // falling back to thread cycle rate when the measurement window is shorter than PPM counter update.
        let pdh_freq_ghz = if crosscheck.pdh_proc_freq_mhz > 0.0 && crosscheck.pdh_proc_perf_pct > 0.0 {
            (crosscheck.pdh_proc_freq_mhz * (crosscheck.pdh_proc_perf_pct * 0.01)) * 1e-3
        } else {
            0.0
        };
        let effective_freq_ghz = if pdh_freq_ghz > 0.0 {
            pdh_freq_ghz
        } else if wall_sec > 0.0 {
            (thread_cycles as f64 / wall_sec) * 1e-9
        } else {
            0.0
        };

        let (page_fault_delta, working_set_delta_bytes, commit_delta_bytes) =
            match (self.baseline.mem_start, mem_end) {
                (Some(s), Some(e)) => {
                    let pf = e.page_fault_count.wrapping_sub(s.page_fault_count) as u64;
                    let ws = (e.working_set_size as i128 - s.working_set_size as i128) as i64;
                    let cm = (e.private_usage as i128 - s.private_usage as i128) as i64;
                    (pf, ws, cm)
                }
                _ => (0, 0, 0),
            };

        let (io_read_bytes_delta, io_write_bytes_delta, io_write_ops_delta) =
            match (self.baseline.io_start, io_end) {
                (Some(s), Some(e)) => (
                    e.read_transfer_count.saturating_sub(s.read_transfer_count),
                    e.write_transfer_count.saturating_sub(s.write_transfer_count),
                    e.write_operation_count.saturating_sub(s.write_operation_count),
                ),
                _ => (0, 0, 0),
            };

        HardwareProfile {
            wall_sec,
            rdtsc_cycles,
            thread_cycles,
            effective_freq_ghz,
            dram_joules,
            core_pp0_joules,
            pkg_joules,
            avg_dram_watts,
            avg_core_watts,
            avg_pkg_watts,
            page_fault_delta,
            working_set_delta_bytes,
            commit_delta_bytes,
            io_read_bytes_delta,
            io_write_bytes_delta,
            io_write_ops_delta,
            rapl_available,
        }
    }

    /// Finishes measurement and consumes the session, immediately closing the underlying PDH query via `Drop`.
    #[inline]
    pub fn stop(mut self) -> HardwareProfile {
        self.finish()
    }

    /// Profiles a single closure using this open session without re-allocating PDH handles.
    pub fn profile<F, R>(&mut self, f: F) -> (R, HardwareProfile)
    where
        F: FnOnce() -> R,
    {
        self.begin();
        let out = f();
        let prof = self.finish();
        (out, prof)
    }

    /// Records a gap-free sustained interval sample (`SustainedSample`) since the previous tick (or `begin`),
    /// advancing the session baseline atomically to the current snapshot for 60-second sustained runs.
    pub fn sample_sustained_tick(
        &mut self,
        sec_idx: usize,
        logical_bytes_processed: u64,
    ) -> SustainedSample {
        let now = Instant::now();
        let rdtsc_now = read_rdtscp_end();
        let thread_cycles_now = read_thread_cycles();
        let mem_now = read_process_mem();
        let io_now = read_process_io();

        let dt = self
            .baseline
            .wall_start
            .map(|t0| now.duration_since(t0).as_secs_f64())
            .unwrap_or(0.0);
        let thread_cycles_delta =
            thread_cycles_now.saturating_sub(self.baseline.thread_cycles_start);

        let mut dram_watts = 0.0;
        let mut core_watts = 0.0;
        let mut pkg_watts = 0.0;
        let mut pdh_freq_ghz = 0.0;

        let mut next_dram_pj = None;
        let mut next_pp0_pj = None;
        let mut next_pkg_pj = None;
        let mut pdh_ok = false;

        if let Some(ref q) = self.pdh {
            if q.collect() {
                pdh_ok = true;
                next_dram_pj = read_counter_i64(q.dram_energy);
                next_pp0_pj = read_counter_i64(q.pp0_energy);
                next_pkg_pj = read_counter_i64(q.pkg_energy);

                let pdh_dram_w = read_counter_f64_uncapped(q.dram_power)
                    .map(|mw| mw.max(0.0) * MILLIWATTS_TO_WATTS)
                    .unwrap_or(0.0);
                let pdh_pp0_w = read_counter_f64_uncapped(q.pp0_power)
                    .map(|mw| mw.max(0.0) * MILLIWATTS_TO_WATTS)
                    .unwrap_or(0.0);
                let pdh_pkg_w = read_counter_f64_uncapped(q.pkg_power)
                    .map(|mw| mw.max(0.0) * MILLIWATTS_TO_WATTS)
                    .unwrap_or(0.0);

                if self.baseline.pdh_collected_ok && dt > 0.0 {
                    dram_watts = compute_energy_joules(
                        self.baseline.dram_pwh_start,
                        next_dram_pj,
                        pdh_dram_w,
                        dt,
                    ) / dt;
                    core_watts = compute_energy_joules(
                        self.baseline.pp0_pwh_start,
                        next_pp0_pj,
                        pdh_pp0_w,
                        dt,
                    ) / dt;
                    pkg_watts = compute_energy_joules(
                        self.baseline.pkg_pwh_start,
                        next_pkg_pj,
                        pdh_pkg_w,
                        dt,
                    ) / dt;
                }

                let perf_pct = read_counter_f64_uncapped(q.proc_perf_pct).unwrap_or(0.0);
                let freq_mhz = read_counter_f64_uncapped(q.proc_freq_mhz).unwrap_or(0.0);
                if freq_mhz > 0.0 && perf_pct > 0.0 {
                    pdh_freq_ghz = (freq_mhz * (perf_pct * 0.01)) * 1e-3;
                }
            }
        }

        let freq_ghz = if pdh_freq_ghz > 0.0 {
            pdh_freq_ghz
        } else if dt > 0.0 {
            (thread_cycles_delta as f64 / dt) * 1e-9
        } else {
            0.0
        };

        let page_faults = match (self.baseline.mem_start, mem_now) {
            (Some(s), Some(e)) => e.page_fault_count.wrapping_sub(s.page_fault_count) as u64,
            _ => 0,
        };

        let logical_gb_s = if dt > 0.0 {
            (logical_bytes_processed as f64 * 1e-9) / dt
        } else {
            0.0
        };

        // Roll baseline forward seamlessly without a second `PdhCollectQueryData` gap.
        self.baseline = BaselineSnapshot {
            wall_start: Some(now),
            rdtsc_start: rdtsc_now,
            thread_cycles_start: thread_cycles_now,
            dram_pwh_start: next_dram_pj,
            pp0_pwh_start: next_pp0_pj,
            pkg_pwh_start: next_pkg_pj,
            mem_start: mem_now,
            io_start: io_now,
            pdh_collected_ok: pdh_ok,
        };

        SustainedSample {
            sec_idx,
            logical_gb_s,
            freq_ghz,
            dram_watts,
            core_watts,
            pkg_watts,
            page_faults,
        }
    }
}

#[inline]
fn compute_energy_joules(
    start_pwh: Option<i64>,
    end_pwh: Option<i64>,
    fallback_power_watts: f64,
    wall_sec: f64,
) -> f64 {
    match (start_pwh, end_pwh) {
        (Some(s), Some(e)) if e >= s => ((e - s) as f64) * PICOWATT_HOURS_TO_JOULES,
        // Handle rare underlying hardware energy wraparound gracefully using PDH Power * dt.
        (Some(_), Some(_)) if fallback_power_watts > 0.0 && wall_sec > 0.0 => {
            fallback_power_watts * wall_sec
        }
        _ => 0.0,
    }
}

/// Profiles a closure `f`, opening and closing a dedicated [`ProfilerSession`] via RAII
/// and returning `(result, HardwareProfile)` with PDH initialization overhead excluded.
pub fn profile_closure<F, R>(f: F) -> (R, HardwareProfile)
where
    F: FnOnce() -> R,
{
    let mut session = ProfilerSession::new();
    session.profile(f)
}

/// Helper for 60-second (or arbitrary `duration_secs`) sustained thermal / RAPL / throughput runs.
///
/// Repeatedly invokes `step_fn()`, which returns logical bytes processed in that step,
/// emitting one [`SustainedSample`] at each 1-second boundary for `0..duration_secs`.
pub fn run_sustained_profile<F>(duration_secs: usize, mut step_fn: F) -> Vec<SustainedSample>
where
    F: FnMut() -> usize,
{
    let mut samples = Vec::with_capacity(duration_secs);
    if duration_secs == 0 {
        return samples;
    }

    let mut session = ProfilerSession::new();
    session.begin();

    for sec_idx in 0..duration_secs {
        let tick_deadline = Instant::now() + Duration::from_secs(1);
        let mut bytes_in_tick: u64 = 0;
        loop {
            bytes_in_tick = bytes_in_tick.saturating_add(step_fn() as u64);
            if Instant::now() >= tick_deadline {
                break;
            }
        }
        samples.push(session.sample_sustained_tick(sec_idx, bytes_in_tick));
    }

    samples
}

/// Nanosecond latency distribution summary (`min`, `P50`, `P90`, `P99`, `P99.9`, `max`, `mean`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct LatencyStats {
    pub count: usize,
    pub min_ns: f64,
    pub p50_ns: f64,
    pub p90_ns: f64,
    pub p99_ns: f64,
    pub p999_ns: f64,
    pub max_ns: f64,
    pub mean_ns: f64,
}

/// Computes nanosecond latency percentiles in-place (`O(1)` auxiliary memory) over `samples_ns`.
pub fn compute_latency_stats(samples_ns: &mut [f64]) -> LatencyStats {
    if samples_ns.is_empty() {
        return LatencyStats::default();
    }

    samples_ns.sort_unstable_by(f64::total_cmp);

    let n = samples_ns.len();
    // Neumaier compensated summation prevents floating-point drift on millions of samples.
    let mut sum = 0.0f64;
    let mut comp = 0.0f64;
    for &x in samples_ns.iter() {
        let t = sum + x;
        if sum.abs() >= x.abs() {
            comp += (sum - t) + x;
        } else {
            comp += (x - t) + sum;
        }
        sum = t;
    }
    let mean_ns = (sum + comp) / (n as f64);

    LatencyStats {
        count: n,
        min_ns: samples_ns[0],
        p50_ns: quantile_sorted(samples_ns, 0.50),
        p90_ns: quantile_sorted(samples_ns, 0.90),
        p99_ns: quantile_sorted(samples_ns, 0.99),
        p999_ns: quantile_sorted(samples_ns, 0.999),
        max_ns: samples_ns[n - 1],
        mean_ns,
    }
}

#[inline]
fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    debug_assert!(!sorted.is_empty());
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let clamped_q = q.clamp(0.0, 1.0);
    let pos = clamped_q * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = pos - (lo as f64);
        sorted[lo] + frac * (sorted[hi] - sorted[lo])
    }
}

/// Physical volume/disk I/O performance snapshot from `IOCTL_DISK_PERFORMANCE` (`0x00070020`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DiskPerfSnapshot {
    pub bytes_read: u64,
    pub bytes_written: u64,
    pub read_count: u32,
    pub write_count: u32,
    pub split_count: u32,
}

impl DiskPerfSnapshot {
    /// Computes saturating physical I/O deltas between `self` (later) and `earlier`.
    #[inline]
    pub fn delta_since(&self, earlier: &Self) -> Self {
        Self {
            bytes_read: self.bytes_read.saturating_sub(earlier.bytes_read),
            bytes_written: self.bytes_written.saturating_sub(earlier.bytes_written),
            read_count: self.read_count.saturating_sub(earlier.read_count),
            write_count: self.write_count.saturating_sub(earlier.write_count),
            split_count: self.split_count.saturating_sub(earlier.split_count),
        }
    }
}

/// Queries physical volume/disk I/O counters on `\\.\<drive_letter>:` (e.g., `'C'` or `'D'`)
/// using `CreateFileW` with `dwDesiredAccess = 0` (`FILE_SHARE_READ | FILE_SHARE_WRITE`)
/// and `DeviceIoControl(..., IOCTL_DISK_PERFORMANCE, ...)`.
pub fn query_volume_disk_perf(drive_letter: char) -> Result<DiskPerfSnapshot, String> {
    if !drive_letter.is_ascii_alphabetic() {
        return Err(format!(
            "invalid drive letter {:?}: expected ASCII A-Z",
            drive_letter
        ));
    }
    let upper = drive_letter.to_ascii_uppercase();
    // Exact NUL-terminated UTF-16 device path `\\.\X:\0` on stack (zero heap allocation).
    let device_path: [u16; 7] = [
        b'\\' as u16,
        b'\\' as u16,
        b'.' as u16,
        b'\\' as u16,
        upper as u16,
        b':' as u16,
        0,
    ];

    // SAFETY: `device_path` is NUL-terminated UTF-16; `dwDesiredAccess = 0` avoids locking volume data.
    let raw_handle = unsafe {
        CreateFileW(
            device_path.as_ptr(),
            0,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            null_mut(),
            OPEN_EXISTING,
            0,
            null_mut(),
        )
    };
    let handle = OwnedWinHandle::new(raw_handle).map_err(|err| {
        format!(
            "CreateFileW(\\\\\\.\\{}:) failed with Win32 error {}",
            upper, err
        )
    })?;

    let mut raw_perf: DiskPerformanceRaw = unsafe { zeroed() };
    let mut bytes_returned: u32 = 0;

    // SAFETY: `handle.raw()` is a live volume device handle; `raw_perf` is 88-byte `DISK_PERFORMANCE`.
    let ok = unsafe {
        DeviceIoControl(
            handle.raw(),
            IOCTL_DISK_PERFORMANCE,
            null(),
            0,
            (&mut raw_perf as *mut DiskPerformanceRaw).cast::<c_void>(),
            size_of::<DiskPerformanceRaw>() as u32,
            &mut bytes_returned,
            null_mut(),
        )
    };

    if ok == 0 {
        let err = unsafe { GetLastError() };
        return Err(format!(
            "DeviceIoControl(IOCTL_DISK_PERFORMANCE) on \\\\.\\{}: failed with Win32 error {}",
            upper, err
        ));
    }

    // Offset through `SplitCount` is 56 bytes; full `DISK_PERFORMANCE` is 88 bytes.
    if (bytes_returned as usize) < 56 {
        return Err(format!(
            "DeviceIoControl(IOCTL_DISK_PERFORMANCE) on \\\\.\\{}: returned short buffer ({} bytes)",
            upper, bytes_returned
        ));
    }

    Ok(DiskPerfSnapshot {
        bytes_read: raw_perf.bytes_read.max(0) as u64,
        bytes_written: raw_perf.bytes_written.max(0) as u64,
        read_count: raw_perf.read_count,
        write_count: raw_perf.write_count,
        split_count: raw_perf.split_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::arch::x86_64::{
        _mm256_add_epi64, _mm256_loadu_si256, _mm256_madd_epi16, _mm256_set1_epi16,
        _mm256_storeu_si256,
    };

    /// Runs a 250ms AVX2 + DRAM streaming workload over an 8 MiB buffer (exceeding 6 MiB L3 cache
    /// to exercise real DRAM traffic while staying well below the 64 MiB unit-test RAM budget).
    #[target_feature(enable = "avx2")]
    unsafe fn avx2_dram_busy_loop(buf: &mut [u64], duration: Duration) -> u64 {
        let start = Instant::now();
        let coeff = _mm256_set1_epi16(13);
        let mut acc = _mm256_set1_epi16(7);
        let byte_ptr = buf.as_mut_ptr().cast::<core::arch::x86_64::__m256i>();
        let vec_len = (buf.len() * size_of::<u64>()) / 32;
        let mut round: u64 = 0;

        while start.elapsed() < duration {
            // Stride by 2 vectors (64B = 1 cache line) across all 8 MiB to defeat L3 caching and drive DRAM + AVX2 ALU.
            let mut idx = (round as usize) & 1;
            while idx < vec_len {
                let v = _mm256_loadu_si256(byte_ptr.add(idx));
                let prod = _mm256_madd_epi16(v, coeff);
                acc = _mm256_add_epi64(acc, prod);
                if (round & 3) == 0 {
                    _mm256_storeu_si256(byte_ptr.add(idx), acc);
                }
                idx += 2;
            }
            round += 1;
        }

        let mut lanes = [0u64; 4];
        _mm256_storeu_si256(lanes.as_mut_ptr().cast(), acc);
        lanes[0] ^ lanes[1] ^ lanes[2] ^ lanes[3] ^ round
    }

    #[test]
    fn test_live_rapl_joules_watts_and_unit_consistency_250ms_avx2() {
        assert!(
            std::is_x86_feature_detected!("avx2"),
            "Intel Core i5-8250U must support AVX2"
        );

        // 8 MiB working buffer (1,048,576 u64s = 8 MiB << 64 MiB cap, > 6 MiB L3 cache).
        let mut arena: Vec<u64> = (0..(1024 * 1024))
            .map(|i| (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A_F0F0_0F0F)
            .collect();

        let mut session = ProfilerSession::new();
        let (sink, profile) = session.profile(|| {
            // SAFETY: AVX2 availability verified above.
            unsafe { avx2_dram_busy_loop(&mut arena, Duration::from_millis(260)) }
        });
        let crosscheck = session.last_power_crosscheck();

        println!(
            "[RAPL 260ms AVX2+DRAM] sink=0x{:016x} rapl_available={} wall={:.4}s freq={:.3} GHz",
            sink, profile.rapl_available, profile.wall_sec, profile.effective_freq_ghz
        );
        println!(
            "  Energy (J): PKG={:.6} J | Core(PP0)={:.6} J | DRAM={:.6} J",
            profile.pkg_joules, profile.core_pp0_joules, profile.dram_joules
        );
        println!(
            "  Avg Power from Energy/dt (W): PKG={:.3} W | Core(PP0)={:.3} W | DRAM={:.3} W",
            profile.avg_pkg_watts, profile.avg_core_watts, profile.avg_dram_watts
        );
        println!(
            "  PDH \\Power Counter (W):       PKG={:.3} W | Core(PP0)={:.3} W | DRAM={:.3} W | BaseMHz={:.0} PerfPct={:.1}%",
            crosscheck.pdh_pkg_watts,
            crosscheck.pdh_core_pp0_watts,
            crosscheck.pdh_dram_watts,
            crosscheck.pdh_proc_freq_mhz,
            crosscheck.pdh_proc_perf_pct
        );
        println!(
            "  Cycles: rdtsc={} thread_cycles={}",
            profile.rdtsc_cycles, profile.thread_cycles
        );

        assert_ne!(sink, 0);
        assert!(profile.wall_sec >= 0.24 && profile.wall_sec < 5.0);
        assert!(profile.rdtsc_cycles > 100_000_000);
        assert!(profile.thread_cycles > 100_000_000);

        if profile.rapl_available {
            assert!(
                profile.effective_freq_ghz > 0.5 && profile.effective_freq_ghz < 6.0,
                "unexpected effective_freq_ghz={}",
                profile.effective_freq_ghz
            );

            // Live RAPL Watts & Joules > 0 on PKG, PP0, and DRAM over 250ms+ AVX2+DRAM busy loop!
            assert!(
                profile.pkg_joules > 0.0 && profile.avg_pkg_watts > 0.5,
                "expected positive PKG RAPL power, got {} J / {} W",
                profile.pkg_joules,
                profile.avg_pkg_watts
            );
            assert!(
                profile.dram_joules > 0.0 && profile.avg_dram_watts > 0.05,
                "expected positive DRAM RAPL power, got {} J / {} W",
                profile.dram_joules,
                profile.avg_dram_watts
            );
            assert!(
                profile.core_pp0_joules > 0.0 && profile.avg_core_watts > 0.2,
                "expected positive PP0 core RAPL power, got {} J / {} W",
                profile.core_pp0_joules,
                profile.avg_core_watts
            );
            // Physical domain invariant: Package power >= Core (PP0) power (within tiny sampling jitter).
            assert!(
                profile.pkg_joules + 0.05 >= profile.core_pp0_joules,
                "PKG Joules ({}) should bound PP0 Joules ({})",
                profile.pkg_joules,
                profile.core_pp0_joules
            );

            let expected_pkg_j_from_power = crosscheck.pdh_pkg_watts * profile.wall_sec;
            let pkg_rel_diff =
                (profile.pkg_joules - expected_pkg_j_from_power).abs() / profile.pkg_joules;
            let expected_dram_j_from_power = crosscheck.pdh_dram_watts * profile.wall_sec;
            let dram_rel_diff =
                (profile.dram_joules - expected_dram_j_from_power).abs() / profile.dram_joules;

            println!(
                "  Unit Consistency Check: PKG Energy={:.6}J vs Power*dt={:.6}J (rel_diff={:.2}%) | DRAM Energy={:.6}J vs Power*dt={:.6}J (rel_diff={:.2}%)",
                profile.pkg_joules,
                expected_pkg_j_from_power,
                pkg_rel_diff * 100.0,
                profile.dram_joules,
                expected_dram_j_from_power,
                dram_rel_diff * 100.0
            );

            assert!(
                pkg_rel_diff < 0.12,
                "PKG Energy delta ({:.6} J) vs PDH Power*dt ({:.6} J) diverged by {:.2}%",
                profile.pkg_joules,
                expected_pkg_j_from_power,
                pkg_rel_diff * 100.0
            );
            assert!(
                dram_rel_diff < 0.12,
                "DRAM Energy delta ({:.6} J) vs PDH Power*dt ({:.6} J) diverged by {:.2}%",
                profile.dram_joules,
                expected_dram_j_from_power,
                dram_rel_diff * 100.0
            );
        } else {
            println!("[CI Notice] Intel RAPL EMI counters unavailable on virtualized runner; skipping RAPL watt assertions.");
        }
    }

    #[test]
    fn test_thread_cycles_memory_faults_and_process_io_counters() {
        let mut temp_path = std::env::temp_dir();
        temp_path.push(format!(
            "hyperram_profiler_io_probe_{}.bin",
            std::process::id()
        ));

        let payload = vec![0x5Au8; 64 * 1024]; // 64 KiB file write + read probe

        let before_os = query_process_os_snapshot().expect("query_process_os_snapshot before");
        let ((checksum, held_pages), prof) = profile_closure(|| {
            // 1. Trigger real OS page faults & retained commit/working-set delta via fresh 4 MiB allocation.
            let mut pages = vec![0u8; 4 * 1024 * 1024];
            for i in (0..pages.len()).step_by(4096) {
                pages[i] = ((i >> 12) & 0xFF) as u8;
            }

            // 2. Trigger deterministic OS file write & read operations (`GetProcessIoCounters`).
            std::fs::write(&temp_path, &payload).expect("write temp probe");
            let read_back = std::fs::read(&temp_path).expect("read temp probe");
            let _ = std::fs::remove_file(&temp_path);

            let sum = pages.iter().step_by(4096).map(|&b| b as u64).sum::<u64>()
                ^ (read_back.len() as u64);
            (sum, pages)
        });
        drop(held_pages);
        let after_os = query_process_os_snapshot().expect("query_process_os_snapshot after");

        println!(
            "[ThreadCycles & OS IO] checksum={} thread_cycles={} rdtsc={} page_faults={} ws_delta={}B commit_delta={}B io_write_ops={} io_write_bytes={} io_read_bytes={}",
            checksum,
            prof.thread_cycles,
            prof.rdtsc_cycles,
            prof.page_fault_delta,
            prof.working_set_delta_bytes,
            prof.commit_delta_bytes,
            prof.io_write_ops_delta,
            prof.io_write_bytes_delta,
            prof.io_read_bytes_delta
        );

        assert_ne!(checksum, 0);
        assert!(prof.thread_cycles > 10_000, "QueryThreadCycleTime must advance");
        assert!(prof.rdtsc_cycles >= prof.thread_cycles / 2);
        assert!(
            prof.page_fault_delta >= 256,
            "touching 1024 fresh 4K pages should record soft page faults, got {}",
            prof.page_fault_delta
        );
        assert!(
            prof.io_write_ops_delta >= 1 && prof.io_write_bytes_delta >= payload.len() as u64,
            "GetProcessIoCounters must capture 64 KiB write: ops={} bytes={}",
            prof.io_write_ops_delta,
            prof.io_write_bytes_delta
        );
        assert!(
            prof.io_read_bytes_delta >= payload.len() as u64,
            "GetProcessIoCounters must capture 64 KiB read: bytes={}",
            prof.io_read_bytes_delta
        );
        assert!(after_os.io_write_ops >= before_os.io_write_ops + 1);
        assert!(after_os.io_read_ops >= before_os.io_read_ops + 1);
        assert!(
            after_os.working_set_bytes <= 64 * 1024 * 1024,
            "unit-test working set ({} B) must stay <= 64 MiB budget",
            after_os.working_set_bytes
        );
    }

    #[test]
    fn test_raii_pdh_and_volume_handles_do_not_leak() {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetProcessHandleCount(h_process: Handle, pdw_handle_count: *mut u32) -> i32;
        }
        let handle_count = || -> u32 {
            let mut cnt: u32 = 0;
            let ok = unsafe { GetProcessHandleCount(GetCurrentProcess(), &mut cnt) };
            assert_ne!(ok, 0);
            cnt
        };

        // Warm up one-time PDH DLL internal initialization before measuring steady-state handles.
        {
            let s = ProfilerSession::start();
            let _ = s.stop();
            let _ = query_volume_disk_perf('C');
        }

        let before = handle_count();
        for _ in 0..16 {
            let s = ProfilerSession::start();
            let _ = s.stop();
            assert!(query_volume_disk_perf('C').is_ok());
            if std::path::Path::new("D:\\").exists() {
                assert!(query_volume_disk_perf('D').is_ok());
            }
            let _ = query_volume_disk_perf('Q'); // non-existent drive error path
            let _ = query_volume_disk_perf('!'); // invalid char error path
        }
        let after = handle_count();
        println!(
            "[RAII Handle Audit] before={} after={} (64 open/close cycles across PDH + CreateFileW)",
            before, after
        );
        // Allow small background test-thread noise, but reject any linear handle leak (16..64 leaked handles).
        assert!(
            after <= before + 6,
            "handle leak detected: before={} after={}",
            before,
            after
        );
    }

    #[test]
    fn test_sustained_sample_helper() {
        let mut buf = vec![1u64; 128 * 1024]; // 1 MiB
        let samples = run_sustained_profile(1, || {
            for v in buf.iter_mut().step_by(8) {
                *v = v.wrapping_add(3);
            }
            core::hint::black_box(&buf);
            buf.len() * size_of::<u64>()
        });

        assert_eq!(samples.len(), 1);
        let s = samples[0];
        println!(
            "[SustainedSample 1s] sec={} logical_gb_s={:.2} GB/s freq={:.3} GHz pkg={:.2} W core={:.2} W dram={:.2} W pf={}",
            s.sec_idx, s.logical_gb_s, s.freq_ghz, s.pkg_watts, s.core_watts, s.dram_watts, s.page_faults
        );
        assert_eq!(s.sec_idx, 0);
        assert!(s.logical_gb_s > 0.1);
        if ProfilerSession::start().is_rapl_available() {
            assert!(s.freq_ghz > 0.5);
            assert!(s.pkg_watts > 0.5);
            assert!(s.dram_watts > 0.05);
        }
    }

    #[test]
    fn test_latency_stats_percentiles_accuracy() {
        // Empty input edge case
        let empty_stats = compute_latency_stats(&mut []);
        assert_eq!(empty_stats.count, 0);
        assert_eq!(empty_stats.p50_ns, 0.0);

        // Single-element edge case
        let mut single = [42.5];
        let s1 = compute_latency_stats(&mut single);
        assert_eq!(s1.count, 1);
        assert_eq!(s1.min_ns, 42.5);
        assert_eq!(s1.p50_ns, 42.5);
        assert_eq!(s1.p99_ns, 42.5);
        assert_eq!(s1.max_ns, 42.5);
        assert_eq!(s1.mean_ns, 42.5);

        // Exact 1001-point scrambled sequence 0.0..=1000.0 ns
        let mut samples: Vec<f64> = (0..=1000)
            .map(|i| ((i * 733) % 1001) as f64)
            .collect();
        let stats = compute_latency_stats(&mut samples);

        println!(
            "[LatencyStats 0..=1000] count={} min={:.1} p50={:.1} p90={:.1} p99={:.1} p999={:.1} max={:.1} mean={:.1}",
            stats.count,
            stats.min_ns,
            stats.p50_ns,
            stats.p90_ns,
            stats.p99_ns,
            stats.p999_ns,
            stats.max_ns,
            stats.mean_ns
        );

        assert_eq!(stats.count, 1001);
        assert!((stats.min_ns - 0.0).abs() < 1e-9);
        assert!((stats.p50_ns - 500.0).abs() < 1e-9);
        assert!((stats.p90_ns - 900.0).abs() < 1e-9);
        assert!((stats.p99_ns - 990.0).abs() < 1e-9);
        assert!((stats.p999_ns - 999.0).abs() < 1e-9);
        assert!((stats.max_ns - 1000.0).abs() < 1e-9);
        assert!((stats.mean_ns - 500.0).abs() < 1e-9);
    }

    #[test]
    fn test_volume_disk_perf_c_and_d() {
        let c_perf = query_volume_disk_perf('C').expect("IOCTL_DISK_PERFORMANCE on \\\\.\\C:");
        println!(
            "[DiskPerf C:] bytes_read={} bytes_written={} read_count={} write_count={} split_count={}",
            c_perf.bytes_read,
            c_perf.bytes_written,
            c_perf.read_count,
            c_perf.write_count,
            c_perf.split_count
        );
        assert!(
            c_perf.bytes_read > 0 && c_perf.read_count > 0,
            "system drive C: must report non-zero cumulative physical reads"
        );
        if std::path::Path::new("D:\\").exists() {
            let d_perf = query_volume_disk_perf('D').expect("IOCTL_DISK_PERFORMANCE on \\\\.\\D:");
            println!(
                "[DiskPerf D:] bytes_read={} bytes_written={} read_count={} write_count={} split_count={}",
                d_perf.bytes_read,
                d_perf.bytes_written,
                d_perf.read_count,
                d_perf.write_count,
                d_perf.split_count
            );
            assert!(
                d_perf.bytes_read > 0 || d_perf.bytes_written > 0,
                "workspace drive D: must report non-zero cumulative physical I/O"
            );
        }

        // Invalid drive character must reject cleanly without leaking handles.
        assert!(query_volume_disk_perf('7').is_err());
    }
}
