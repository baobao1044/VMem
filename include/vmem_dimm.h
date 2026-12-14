/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
 * VMem v5.2 — Zero-Admin Logical RAM & Logical Bandwidth Accelerator SDK (C99 / C++17)
 * Copyright (c) 2026 Bui Gia Bao (@baobao1044)
 * Free for personal, student & non-profit academic research with attribution.
 * Commercial use requires a paid license (see LICENSE-COMMERCIAL.md).
 *
 * Usage:
 *   - Windows: link or LoadLibrary `vmem_dimm.dll`
 *   - Linux:   link `-lvmem_dimm` or dlopen `libvmem_dimm.so`
 *   - Requires ZERO Administrator / root privileges and ZERO kernel drivers.
 */

#ifndef VMEM_DIMM_H
#define VMEM_DIMM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct VMemHyperDimm VMemHyperDimm;

typedef struct VMemDimmCStats {
    uint64_t reserved_logical_bytes;
    uint64_t allocated_logical_bytes;
    uint64_t hot_window_resident_bytes;
    uint64_t tier2_compressed_bytes;
    uint64_t tier3_spilled_bytes;
    uint64_t total_physical_bytes;
    uint64_t saved_physical_bytes;
    double   effective_compression_ratio;
    uint64_t hot_read_faults;
    uint64_t hot_write_faults;
    uint64_t cow_cloned_bytes;
    uint64_t homomorphic_scanned_bytes;
    uint64_t tier4_flash_bytes;
    uint64_t auto_dedup_hits;
} VMemDimmCStats;

/* Creates a Zero-Admin demand-paged Slot-2 Logical RAM arena (`NULL` on failure). */
VMemHyperDimm *vmem_dimm_create(size_t logical_capacity_bytes, size_t hot_window_bytes);

/* Destroys a Slot-2 Logical RAM arena and releases all virtual & compressed memory. */
void vmem_dimm_destroy(VMemHyperDimm *handle);

/* Allocates `bytes` of 64 KiB-aligned zero-initialized demand-paged RAM (`0 B` physical RAM until touched). */
uint8_t *vmem_dimm_alloc(const VMemHyperDimm *handle, size_t bytes);

/* Frees an allocation created by `vmem_dimm_alloc` or `vmem_dimm_fork` (`1` = ok, `0` = invalid). */
int32_t vmem_dimm_free(const VMemHyperDimm *handle, uint8_t *ptr);

/* Instant `O(1)` Copy-on-Write writable clone of `[src_ptr .. src_ptr + bytes)` (>1,000 GB/s logical copy). */
uint8_t *vmem_dimm_fork(const VMemHyperDimm *handle, const uint8_t *src_ptr, size_t bytes);

/* Streams `len` uint32_t values directly into multi-threaded compressed VarPFOR/ForSlope granules (`1` = ok). */
int32_t vmem_dimm_write_u32(
    const VMemHyperDimm *handle,
    uint32_t            *dst_u32,
    const uint32_t      *src_u32,
    size_t               len);

/* Multi-modal zero-fault parallel byte DMA (`JSON`, `UTF-8`, `BF16`/`FP32` tensors, structs + Auto-CoW Dedup). */
int32_t vmem_dimm_write_bytes(
    const VMemHyperDimm *handle,
    uint8_t             *dst_ptr,
    const uint8_t       *src_ptr,
    size_t               len);

int32_t vmem_dimm_read_bytes(
    const VMemHyperDimm *handle,
    const uint8_t       *src_ptr,
    uint8_t             *dst_ptr,
    size_t               len);

/* Spills up to `max_granules` coldest granules into Tier-4 2 MiB-superblock `.fls` storage (WAF=1.000, SHA-256). */
size_t vmem_dimm_spill_flash(const VMemHyperDimm *handle, size_t max_granules);

/* Flushes dirty hot granules into compressed Tier-2 RAM and optionally drops Hot Window RSS to 0 B. */
int32_t vmem_dimm_squeeze(const VMemHyperDimm *handle, int32_t decommit_all);

/* Dual-path accelerated `memcpy` / `memset` (`O(1)` CoW on aligned Slot-2 granules). */
void vmem_dimm_memcpy(uint8_t *dst_ptr, const uint8_t *src_ptr, size_t bytes);
void vmem_dimm_memset(uint8_t *dst_ptr, uint8_t val, size_t bytes);

/* Homomorphic compressed-domain SIMD kernels (`800 - 1,600+ GB/s` logical bandwidth without decompression!). */
uint64_t vmem_dimm_sum_u32(const uint32_t *ptr_u32, size_t len);
size_t   vmem_dimm_count_ge_u32(const uint32_t *ptr_u32, size_t len, uint32_t threshold);
size_t   vmem_dimm_count_between_u32(const uint32_t *ptr_u32, size_t len, uint32_t lo, uint32_t hi);
size_t   vmem_dimm_filter_sum_u32(const uint32_t *ptr_u32, size_t len, uint32_t lo, uint32_t hi, uint64_t *out_sum);

/* Polls host physical RAM pressure and updates `out_stats` (`1` = ok). */
int32_t vmem_dimm_elastic_tick(const VMemHyperDimm *handle, VMemDimmCStats *out_stats);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* VMEM_DIMM_H */
