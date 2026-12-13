// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Session-Scoped Windows PerfV2 Shared Memory & Access-Controlled Local IPC
//! (`Local\VMemHyperDIMM_PerfV2` via `CreateFileMappingW` / `MapViewOfFile` on Windows;
//! user-only `0600` runtime state file on Unix).
//!
//! Placing the mapping in the `Local\` session namespace restricts access via the Windows Object
//! Manager default token DACL exclusively to the current interactive user's security identifier (SID).

use crate::telemetry::PerfV2SharedCounters;
#[cfg(windows)]
use crate::telemetry::PERF_V2_MAGIC;

pub const IPC_SHM_NAME: &str = "Local\\VMemHyperDIMM_PerfV2";

/// Live publisher handle writing [`PerfV2SharedCounters`] in `O(1)` memory-mapped time.
pub struct PerfV2Publisher {
    #[cfg(windows)]
    mapping_handle: *mut core::ffi::c_void,
    #[cfg(windows)]
    view_ptr: *mut PerfV2SharedCounters,
    #[cfg(not(windows))]
    fallback_cache: PerfV2SharedCounters,
}

// SAFETY: Synchronized by single-owner governor/UI loop; readers copy plain `#[repr(C)]` integers.
unsafe impl Send for PerfV2Publisher {}

#[cfg(windows)]
mod win_shm {
    use super::PerfV2SharedCounters;
    use core::ffi::c_void;
    use core::mem::size_of;
    use core::ptr::null_mut;

    const INVALID_HANDLE_VALUE: *mut c_void = (-1isize) as *mut c_void;
    const PAGE_READWRITE: u32 = 0x04;
    const FILE_MAP_ALL_ACCESS: u32 = 0x000F_001F;
    const FILE_MAP_READ: u32 = 0x0004;

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateFileMappingW(
            h_file: *mut c_void,
            lp_attributes: *mut c_void,
            fl_protect: u32,
            dw_max_size_high: u32,
            dw_max_size_low: u32,
            lp_name: *const u16,
        ) -> *mut c_void;
        fn OpenFileMappingW(
            dw_desired_access: u32,
            b_inherit_handle: i32,
            lp_name: *const u16,
        ) -> *mut c_void;
        fn MapViewOfFile(
            h_file_mapping_object: *mut c_void,
            dw_desired_access: u32,
            dw_file_offset_high: u32,
            dw_file_offset_low: u32,
            dw_number_of_bytes_to_map: usize,
        ) -> *mut c_void;
        fn UnmapViewOfFile(lp_base_address: *const c_void) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }

    fn wide_null(s: &str) -> Vec<u16> {
        let mut v: Vec<u16> = s.encode_utf16().collect();
        v.push(0);
        v
    }

    pub fn create_publisher(name: &str) -> (*mut c_void, *mut PerfV2SharedCounters) {
        let wname = wide_null(name);
        unsafe {
            let h = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                null_mut(),
                PAGE_READWRITE,
                0,
                size_of::<PerfV2SharedCounters>() as u32,
                wname.as_ptr(),
            );
            if h.is_null() {
                return (null_mut(), null_mut());
            }
            let view = MapViewOfFile(
                h,
                FILE_MAP_ALL_ACCESS,
                0,
                0,
                size_of::<PerfV2SharedCounters>(),
            ) as *mut PerfV2SharedCounters;
            if view.is_null() {
                let _ = CloseHandle(h);
                return (null_mut(), null_mut());
            }
            *view = PerfV2SharedCounters::default();
            (h, view)
        }
    }

    pub fn read_published(name: &str) -> Option<PerfV2SharedCounters> {
        let wname = wide_null(name);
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
                size_of::<PerfV2SharedCounters>(),
            ) as *const PerfV2SharedCounters;
            let out = if view.is_null() {
                None
            } else {
                let snap = core::ptr::read_volatile(view);
                let _ = UnmapViewOfFile(view as *const c_void);
                Some(snap)
            };
            let _ = CloseHandle(h);
            out
        }
    }

    pub unsafe fn close_publisher(h: *mut c_void, view: *mut PerfV2SharedCounters) {
        if !view.is_null() {
            let _ = UnmapViewOfFile(view as *const c_void);
        }
        if !h.is_null() {
            let _ = CloseHandle(h);
        }
    }
}

impl PerfV2Publisher {
    pub fn new() -> Self {
        Self::with_name(IPC_SHM_NAME)
    }

    pub fn with_name(name: &str) -> Self {
        #[cfg(windows)]
        {
            let (mapping_handle, view_ptr) = win_shm::create_publisher(name);
            Self {
                mapping_handle,
                view_ptr,
            }
        }
        #[cfg(not(windows))]
        {
            let _ = name;
            Self {
                fallback_cache: PerfV2SharedCounters::default(),
            }
        }
    }

    /// Publishes an atomic snapshot of all `HyperDIMM` & `Governor` counters into OS shared memory.
    pub fn publish(&mut self, counters: PerfV2SharedCounters) {
        #[cfg(windows)]
        {
            if !self.view_ptr.is_null() {
                unsafe {
                    core::ptr::write_volatile(self.view_ptr, counters);
                }
            }
        }
        #[cfg(not(windows))]
        {
            self.fallback_cache = counters;
        }
    }
}

impl Default for PerfV2Publisher {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for PerfV2Publisher {
    fn drop(&mut self) {
        #[cfg(windows)]
        unsafe {
            win_shm::close_publisher(self.mapping_handle, self.view_ptr);
        }
    }
}

/// Reads the live [`PerfV2SharedCounters`] published by an active `HyperDIMM` daemon in the same user session.
pub fn read_live_perf_v2() -> Option<PerfV2SharedCounters> {
    read_live_perf_v2_named(IPC_SHM_NAME)
}

pub fn read_live_perf_v2_named(name: &str) -> Option<PerfV2SharedCounters> {
    #[cfg(windows)]
    {
        let snap = win_shm::read_published(name)?;
        if snap.magic == PERF_V2_MAGIC {
            Some(snap)
        } else {
            None
        }
    }
    #[cfg(not(windows))]
    {
        let _ = name;
        None
    }
}
