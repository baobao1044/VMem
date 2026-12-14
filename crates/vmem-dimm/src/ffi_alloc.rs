// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Deadlock-Free Rust [`GlobalAlloc`] Adapter & Cross-Language C-ABI (`extern "C"` `.dll` / `.so`)
//! for `HyperDIMM` (Slot-2 Dynamic RAM).
//!
//! - [`HyperDimmGlobalAlloc`]: Drop-in `#[global_allocator]` routing large buffer/tensor/column
//!   allocations (`>= threshold_bytes`) into `HyperDimm` while keeping small metadata/mutex
//!   objects and fault-handler internal allocations on `std::alloc::System`.
//! - `vmem_dimm_*` C-ABI: Exposes `HyperDimm` directly to C, C++, Python `ctypes`, Go, and C#.

use core::alloc::{GlobalAlloc, Layout};
use core::ptr::null_mut;
use std::alloc::System;
use std::sync::OnceLock;

use crate::dimm::{
    dimm_count_between_u32, dimm_count_ge_u32, dimm_filter_sum_u32, dimm_memcpy, dimm_memset,
    dimm_sum_u32, HyperDimm,
};
use crate::os_pager::{is_in_dimm_internal_scope, lookup_owning_arena, GRANULE_BYTES};

/// Drop-in Rust `#[global_allocator]` backed by a process-wide [`HyperDimm`] Slot-2 Dynamic RAM module.
pub struct HyperDimmGlobalAlloc {
    logical_capacity_bytes: usize,
    hot_window_bytes: usize,
    min_dimm_alloc_bytes: usize,
    dimm: OnceLock<HyperDimm>,
}

impl HyperDimmGlobalAlloc {
    /// Creates a `#[global_allocator]` adapter with custom logical capacity, hot window, and
    /// minimum allocation threshold routed to Slot-2 `HyperDimm` (`>= 64 KiB` recommended so OS
    /// futex/mutex words stay in Slot-1 `System` RAM).
    pub const fn new(
        logical_capacity_bytes: usize,
        hot_window_bytes: usize,
        min_dimm_alloc_bytes: usize,
    ) -> Self {
        Self {
            logical_capacity_bytes,
            hot_window_bytes,
            min_dimm_alloc_bytes,
            dimm: OnceLock::new(),
        }
    }

    /// Default `4 GiB` logical Slot-2 Dynamic RAM with `16 MiB` Hot Window for buffers `>= 64 KiB`.
    pub const fn default_4gib() -> Self {
        Self::new(4 * 1024 * 1024 * 1024, 16 * 1024 * 1024, GRANULE_BYTES)
    }

    #[inline]
    pub fn instance(&self) -> Option<&HyperDimm> {
        if is_in_dimm_internal_scope() {
            return None;
        }
        Some(self.dimm.get_or_init(|| {
            HyperDimm::with_capacity(self.logical_capacity_bytes, self.hot_window_bytes)
                .expect("failed to initialize global HyperDimm Slot-2 arena")
        }))
    }
}

unsafe impl GlobalAlloc for HyperDimmGlobalAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() >= self.min_dimm_alloc_bytes
            && layout.align() <= GRANULE_BYTES
            && !is_in_dimm_internal_scope()
        {
            if let Some(dimm) = self.instance() {
                if let Some(ptr) = dimm.alloc(layout.size()) {
                    return ptr;
                }
            }
        }
        System.alloc(layout)
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if layout.size() >= self.min_dimm_alloc_bytes
            && layout.align() <= GRANULE_BYTES
            && !is_in_dimm_internal_scope()
        {
            if let Some(dimm) = self.instance() {
                // `HyperDimm::alloc` is already O(1) zero-initialized (`CompressedGranule::Zero`)!
                if let Some(ptr) = dimm.alloc(layout.size()) {
                    return ptr;
                }
            }
        }
        System.alloc_zeroed(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if !ptr.is_null() && lookup_owning_arena(ptr as usize, 1).is_some() {
            if let Some(dimm) = self.dimm.get() {
                if dimm.free(ptr) {
                    return;
                }
            }
        }
        System.dealloc(ptr, layout);
    }
}

// =========================================================================================
// Cross-Language C-ABI (`extern "C"` for C / C++ / Python `ctypes`)
// =========================================================================================

/// C-ABI telemetry struct returned by [`vmem_dimm_stats`].
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct VMemDimmCStats {
    pub reserved_logical_bytes: u64,
    pub allocated_logical_bytes: u64,
    pub hot_window_resident_bytes: u64,
    pub tier2_compressed_bytes: u64,
    pub tier3_spilled_bytes: u64,
    pub total_physical_bytes: u64,
    pub saved_physical_bytes: u64,
    pub effective_compression_ratio: f64,
    pub hot_read_faults: u64,
    pub hot_write_faults: u64,
    pub cow_cloned_bytes: u64,
    pub homomorphic_scanned_bytes: u64,
    pub tier4_flash_bytes: u64,
    pub auto_dedup_hits: u64,
}

/// Creates a new `HyperDimm` handle (`NULL` on failure).
#[no_mangle]
pub extern "C" fn vmem_dimm_create(
    logical_capacity_bytes: usize,
    hot_window_bytes: usize,
) -> *mut HyperDimm {
    match HyperDimm::with_capacity(logical_capacity_bytes, hot_window_bytes) {
        Ok(d) => Box::into_raw(Box::new(d)),
        Err(_) => null_mut(),
    }
}

/// Destroys a `HyperDimm` handle created by [`vmem_dimm_create`].
///
/// # Safety
/// `handle` must be `NULL` or a valid pointer returned by [`vmem_dimm_create`] not yet destroyed.
#[no_mangle]
pub unsafe extern "C" fn vmem_dimm_destroy(handle: *mut HyperDimm) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

/// Allocates `bytes` of zero-initialized demand-paged virtual RAM (`NULL` if full or invalid).
///
/// # Safety
/// `handle` must be a valid [`HyperDimm`] pointer.
#[no_mangle]
pub unsafe extern "C" fn vmem_dimm_alloc(handle: *const HyperDimm, bytes: usize) -> *mut u8 {
    if handle.is_null() {
        return null_mut();
    }
    (*handle).alloc(bytes).unwrap_or(null_mut())
}

/// Frees a pointer allocated from `handle` (`1` on success, `0` on failure).
///
/// # Safety
/// `handle` must be a valid [`HyperDimm`] pointer.
#[no_mangle]
pub unsafe extern "C" fn vmem_dimm_free(handle: *const HyperDimm, ptr: *mut u8) -> i32 {
    if handle.is_null() {
        return 0;
    }
    i32::from((*handle).free(ptr))
}

/// Creates an `O(1)` writable Copy-on-Write clone of `[src_ptr .. src_ptr + bytes)`.
///
/// # Safety
/// `handle` must be a valid [`HyperDimm`] pointer and `[src_ptr .. src_ptr + bytes)` allocated in `handle`.
#[no_mangle]
pub unsafe extern "C" fn vmem_dimm_fork(
    handle: *const HyperDimm,
    src_ptr: *const u8,
    bytes: usize,
) -> *mut u8 {
    if handle.is_null() {
        return null_mut();
    }
    (*handle).fork_region(src_ptr, bytes).unwrap_or(null_mut())
}

/// Dual-path accelerated `memcpy` (`O(1)` CoW on aligned `HyperDimm` granules).
///
/// # Safety
/// `src_ptr` and `dst_ptr` must be valid for `bytes`.
#[no_mangle]
pub unsafe extern "C" fn vmem_dimm_memcpy(dst_ptr: *mut u8, src_ptr: *const u8, bytes: usize) {
    dimm_memcpy(dst_ptr, src_ptr, bytes);
}

/// Dual-path accelerated `memset` (`O(1)` metadata fill on aligned `HyperDimm` granules).
///
/// # Safety
/// `dst_ptr` must be valid for `bytes`.
#[no_mangle]
pub unsafe extern "C" fn vmem_dimm_memset(dst_ptr: *mut u8, val: u8, bytes: usize) {
    dimm_memset(dst_ptr, val, bytes);
}

/// Dual-path compressed-domain `SUM(u32)` over `len` 32-bit unsigned integers.
///
/// # Safety
/// `ptr_u32` must be valid for `len` `u32` elements.
#[no_mangle]
pub unsafe extern "C" fn vmem_dimm_sum_u32(ptr_u32: *const u32, len: usize) -> u64 {
    dimm_sum_u32(ptr_u32, len)
}

/// Dual-path compressed-domain `COUNT(x >= threshold)` over `len` 32-bit unsigned integers.
///
/// # Safety
/// `ptr_u32` must be valid for `len` `u32` elements.
#[no_mangle]
pub unsafe extern "C" fn vmem_dimm_count_ge_u32(
    ptr_u32: *const u32,
    len: usize,
    threshold: u32,
) -> usize {
    dimm_count_ge_u32(ptr_u32, len, threshold)
}

/// Dual-path compressed-domain `COUNT(lo <= x <= hi)` over `len` 32-bit unsigned integers.
///
/// # Safety
/// `ptr_u32` must be valid for `len` `u32` elements.
#[no_mangle]
pub unsafe extern "C" fn vmem_dimm_count_between_u32(
    ptr_u32: *const u32,
    len: usize,
    lo: u32,
    hi: u32,
) -> usize {
    dimm_count_between_u32(ptr_u32, len, lo, hi)
}

/// Dual-path fused single-pass `WHERE lo <= x <= hi -> (COUNT, *out_sum)` over `len` `u32` elements.
///
/// # Safety
/// `ptr_u32` must be valid for `len` `u32` elements; `out_sum` may be `NULL` or writable.
#[no_mangle]
pub unsafe extern "C" fn vmem_dimm_filter_sum_u32(
    ptr_u32: *const u32,
    len: usize,
    lo: u32,
    hi: u32,
    out_sum: *mut u64,
) -> usize {
    let (cnt, sum) = dimm_filter_sum_u32(ptr_u32, len, lo, hi);
    if !out_sum.is_null() {
        *out_sum = sum;
    }
    cnt
}

/// Streams `len` arbitrary bytes (`JSON`, `UTF-8`, `FP32`/`BF16` tensors, structs) from `src_ptr`
/// directly into multi-modal compressed + Auto-CoW-Deduplicated Slot-2 granules at `dst_ptr` (`1` = ok).
///
/// # Safety
/// `handle` must be valid, `dst_ptr` 64 KiB-aligned inside `handle`, and `src_ptr` readable for `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn vmem_dimm_write_bytes(
    handle: *const HyperDimm,
    dst_ptr: *mut u8,
    src_ptr: *const u8,
    len: usize,
) -> i32 {
    if handle.is_null() || dst_ptr.is_null() || (len > 0 && src_ptr.is_null()) {
        return 0;
    }
    if len == 0 {
        return 1;
    }
    let slice = core::slice::from_raw_parts(src_ptr, len);
    i32::from((*handle).write_bytes_fast(dst_ptr, slice).is_ok())
}

/// Parallel zero-fault DMA read of `len` bytes from `64 KiB`-aligned `src_ptr` inside `handle` into `dst_ptr` (`1` = ok).
///
/// # Safety
/// `handle` must be valid, `src_ptr` 64 KiB-aligned inside `handle`, and `dst_ptr` writable for `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn vmem_dimm_read_bytes(
    handle: *const HyperDimm,
    src_ptr: *const u8,
    dst_ptr: *mut u8,
    len: usize,
) -> i32 {
    if handle.is_null() || src_ptr.is_null() || (len > 0 && dst_ptr.is_null()) {
        return 0;
    }
    if len == 0 {
        return 1;
    }
    let out = core::slice::from_raw_parts_mut(dst_ptr, len);
    i32::from((*handle).read_bytes_fast(src_ptr, out).is_ok())
}

/// Spills up to `max_granules` coldest granules into Tier-4 sequential `2 MiB`-superblock `.fls` storage
/// (`WAF = 1.000`, `0 B` physical RAM while spilled, `SHA-256` verified on restore).
///
/// # Safety
/// `handle` must be a valid [`HyperDimm`] pointer.
#[no_mangle]
pub unsafe extern "C" fn vmem_dimm_spill_flash(
    handle: *const HyperDimm,
    max_granules: usize,
) -> usize {
    if handle.is_null() {
        return 0;
    }
    (*handle).spill_coldest_to_tier4_flash(max_granules)
}

/// Streams `len` 32-bit unsigned integers from `src_u32` directly into compressed Slot-2 `VarPFOR`
/// granules at `dst_u32` (`1` on success, `0` on failure) without faulting uncompressed pages.
///
/// # Safety
/// `handle` must be valid, `dst_u32` must lie inside `handle` for `len` `u32` elements, and
/// `src_u32` must be readable for `len` `u32` elements.
#[no_mangle]
pub unsafe extern "C" fn vmem_dimm_write_u32(
    handle: *const HyperDimm,
    dst_u32: *mut u32,
    src_u32: *const u32,
    len: usize,
) -> i32 {
    if handle.is_null() || dst_u32.is_null() || (len > 0 && src_u32.is_null()) {
        return 0;
    }
    if len == 0 {
        return 1;
    }
    let slice = core::slice::from_raw_parts(src_u32, len);
    i32::from((*handle).write_u32_fast(dst_u32, slice).is_ok())
}

/// Flushes dirty hot granules into Tier-2 compressed RAM and optionally decommits all unpinned
/// hot pages (`decommit_all != 0`), dropping Hot Window physical RSS to `0 B`.
///
/// # Safety
/// `handle` must be a valid [`HyperDimm`] pointer.
#[no_mangle]
pub unsafe extern "C" fn vmem_dimm_squeeze(handle: *const HyperDimm, decommit_all: i32) -> i32 {
    if handle.is_null() {
        return 0;
    }
    (*handle).flush_and_squeeze(decommit_all != 0);
    1
}

/// Runs one dynamic elasticity tick against live OS physical RAM pressure and writes `out_stats`.
///
/// # Safety
/// `handle` must be valid; `out_stats` may be `NULL` or a valid writable pointer.
#[no_mangle]
pub unsafe extern "C" fn vmem_dimm_elastic_tick(
    handle: *const HyperDimm,
    out_stats: *mut VMemDimmCStats,
) -> i32 {
    if handle.is_null() {
        return 0;
    }
    let s = (*handle).elastic_tick();
    if !out_stats.is_null() {
        *out_stats = VMemDimmCStats {
            reserved_logical_bytes: s.reserved_logical_bytes as u64,
            allocated_logical_bytes: s.allocated_logical_bytes as u64,
            hot_window_resident_bytes: s.hot_window_resident_bytes as u64,
            tier2_compressed_bytes: s.tier2_compressed_bytes as u64,
            tier3_spilled_bytes: s.tier3_spilled_bytes as u64,
            total_physical_bytes: s.total_physical_bytes as u64,
            saved_physical_bytes: s.saved_physical_bytes as u64,
            effective_compression_ratio: s.effective_compression_ratio,
            hot_read_faults: s.hot_read_faults,
            hot_write_faults: s.hot_write_faults,
            cow_cloned_bytes: s.cow_cloned_bytes,
            homomorphic_scanned_bytes: s.homomorphic_scanned_bytes,
            tier4_flash_bytes: s.tier4_flash_bytes as u64,
            auto_dedup_hits: s.auto_dedup_hits,
        };
    }
    1
}
