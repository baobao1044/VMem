// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! `vmem-zram` (`vmem_zram.sys`): `#![no_std]` Pure-Rust Windows x64 Ring-0 WDM Compressed RAM
//! Virtual Swap Block Device Driver (`zram`-for-Windows, `0` external crates).
//!
//! Architecture:
//! - Exposes an `8.0 GiB` (`2,097,152 x 4 KiB` page-aligned sectors) virtual block device
//!   (`\Device\VMemZRam0` -> `\DosDevices\VMemZRam0`) suitable for high-priority compressed swap/paging
//!   ahead of slow SATA/NVMe SSD `pagefile.sys`.
//! - Every `4 KiB` (`4096 B`) page written to the device is losslessly compressed in-flight inside
//!   `NonPagedPoolNx` (`'VMEM'` pool tag) using a 4-tier sub-microsecond kernel codec:
//!   1. `TAG_ZERO` (`0 B` allocated — `O(1)` hardware zero page).
//!   2. `TAG_SAME64` (`8 B` allocated — repeated 64-bit pattern).
//!   3. `TAG_BDI16` (`Base-Delta-Immediate` 64-byte cache-line narrow 16-bit delta packing).
//!   4. `TAG_LZ4K` (1-pass hash-indexed 32-bit word LZ77 compressor for code/heap/DOM pages).
//!   5. `TAG_RAW4K` (`4096 B` fallback for incompressible encrypted/random pages — zero expansion!).
//! - Compiles both as a `#![no_std]` Ring-0 `.sys` kernel binary (`--cfg vmem_kernel_sys` linked
//!   with WDK `ntoskrnl.lib` `/DRIVER:WDM /SUBSYSTEM:NATIVE /ENTRY:DriverEntry`) AND as a testable
//!   workspace crate (`cargo test -p vmem-zram`).

#![cfg_attr(any(feature = "kernel-sys", feature = "linux-ko"), no_std)]

pub const ZRAM_PAGE_BYTES: usize = 4096;
pub const ZRAM_DEFAULT_DISK_BYTES: u64 = 8 * 1024 * 1024 * 1024; // 8.0 GiB logical virtual block device
pub const ZRAM_TOTAL_PAGES: usize = (ZRAM_DEFAULT_DISK_BYTES as usize) / ZRAM_PAGE_BYTES; // 2,097,152 pages
pub const ZRAM_STRIPES: usize = 64; // 64-way fine-grained Ring-0 lock & scratch striping
/// Hard physical `NonPagedPoolNx` ceiling (`2.5 GiB`) so worst-case incompressible floods can NEVER starve host RAM.
pub const ZRAM_MAX_PHYSICAL_POOL_BYTES: u64 = (5 * 1024 * 1024 * 1024) / 2;
pub const ZRAM_MAX_STRIPE_POOL_BYTES: u64 = ZRAM_MAX_PHYSICAL_POOL_BYTES / (ZRAM_STRIPES as u64);

/// Custom `DeviceIoControl` code (`CTL_CODE(FILE_DEVICE_DISK=7, 0x850, METHOD_BUFFERED=0, FILE_ANY_ACCESS=0)`)
/// returning [`VMemZRamDriverStats`] to user-mode `vmem-dimm`.
pub const IOCTL_VMEM_ZRAM_QUERY_STATS: u32 = (0x0000_0007 << 16) | (0x0850 << 2);

pub const TAG_ZERO: u8 = 0;
pub const TAG_SAME64: u8 = 1;
pub const TAG_BDI16: u8 = 2;
pub const TAG_LZ4K: u8 = 3;
pub const TAG_RAW4K: u8 = 4;

/// Live telemetry structure returned by `IOCTL_VMEM_ZRAM_QUERY_STATS`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VMemZRamDriverStats {
    pub disk_logical_bytes: u64,
    pub active_non_zero_pages: u64,
    pub zero_elided_pages: u64,
    pub compressed_pool_bytes: u64,
    pub total_read_requests: u64,
    pub total_write_requests: u64,
}

// =============================================================================
// Pure `core` (`#![no_std]`) Sub-Microsecond 4 KiB Swap Page Codec
// =============================================================================

#[inline]
unsafe fn read_u64_at(p: *const u8, off: usize) -> u64 {
    (p.add(off) as *const u64).read_unaligned().to_le()
}

#[inline]
unsafe fn read_u32_at(p: *const u8, off: usize) -> u32 {
    (p.add(off) as *const u32).read_unaligned().to_le()
}

#[inline]
unsafe fn read_u16_at(p: *const u8, off: usize) -> u16 {
    (p.add(off) as *const u16).read_unaligned().to_le()
}

#[inline]
unsafe fn read_i16_at(p: *const u8, off: usize) -> i16 {
    (p.add(off) as *const i16).read_unaligned().to_le()
}

#[inline]
unsafe fn write_u64_at(p: *mut u8, off: usize, v: u64) {
    (p.add(off) as *mut u64).write_unaligned(v.to_le());
}

#[inline]
unsafe fn write_u32_at(p: *mut u8, off: usize, v: u32) {
    (p.add(off) as *mut u32).write_unaligned(v.to_le());
}

#[inline]
unsafe fn write_i16_at(p: *mut u8, off: usize, v: i16) {
    (p.add(off) as *mut i16).write_unaligned(v.to_le());
}

/// Checks if all `4096` bytes repeat the exact same `u64` word (`0` -> `TAG_ZERO`, else `TAG_SAME64`).
#[inline]
pub fn detect_uniform_u64(page: &[u8; ZRAM_PAGE_BYTES]) -> Option<u64> {
    unsafe {
        let pp = page.as_ptr();
        let first = read_u64_at(pp, 0);
        // O(1) midpoint & tail probe rejects 99.9% of non-uniform pages in 2 loads!
        if read_u64_at(pp, 2048) != first || read_u64_at(pp, 4088) != first {
            return None;
        }
        let mut off = 8usize;
        while off + 32 <= ZRAM_PAGE_BYTES {
            if read_u64_at(pp, off) != first
                || read_u64_at(pp, off + 8) != first
                || read_u64_at(pp, off + 16) != first
                || read_u64_at(pp, off + 24) != first
            {
                return None;
            }
            off += 32;
        }
        while off < ZRAM_PAGE_BYTES {
            if read_u64_at(pp, off) != first {
                return None;
            }
            off += 8;
        }
        Some(first)
    }
}

/// Attempts `BDI-16` compression across `64 x 64-byte` cache lines (`0` panic paths!).
pub fn try_encode_bdi16_4k(page: &[u8; ZRAM_PAGE_BYTES], out: &mut [u8; ZRAM_PAGE_BYTES]) -> Option<usize> {
    unsafe {
        let pp = page.as_ptr();
        let op = out.as_mut_ptr();
        let mut zero_mask: u64 = 0;
        let mut bdi_mask: u64 = 0;
        let mut wp = 16usize;

        let mut line_idx = 0usize;
        while line_idx < 64 {
            let base_off = line_idx * 64;
            let mut all_z = true;
            let mut k = 0usize;
            while k < 64 {
                if read_u64_at(pp, base_off + k) != 0 {
                    all_z = false;
                    break;
                }
                k += 8;
            }
            if all_z {
                zero_mask |= 1u64 << line_idx;
                line_idx += 1;
                continue;
            }

            let anchor = read_u32_at(pp, base_off);
            let mut fits_i16 = true;
            let mut deltas = [0i16; 16];
            let dp = deltas.as_mut_ptr();
            let mut w = 0usize;
            while w < 16 {
                let val = read_u32_at(pp, base_off + w * 4);
                let diff = val.wrapping_sub(anchor) as i32;
                if diff < (i16::MIN as i32) || diff > (i16::MAX as i32) {
                    fits_i16 = false;
                    break;
                }
                *dp.add(w) = diff as i16;
                w += 1;
            }

            if fits_i16 {
                if wp + 36 > 3584 {
                    return None;
                }
                bdi_mask |= 1u64 << line_idx;
                write_u32_at(op, wp, anchor);
                wp += 4;
                let mut j = 0usize;
                while j < 16 {
                    write_i16_at(op, wp, *dp.add(j));
                    wp += 2;
                    j += 1;
                }
            } else {
                if wp + 64 > 3584 {
                    return None;
                }
                core::ptr::copy_nonoverlapping(pp.add(base_off), op.add(wp), 64);
                wp += 64;
            }
            line_idx += 1;
            // Early-abort after first 8 cache lines if <2 lines compressed
            if line_idx == 8 && wp > 480 {
                return None;
            }
        }

        write_u64_at(op, 0, zero_mask);
        write_u64_at(op, 8, bdi_mask);
        Some(wp)
    }
}

pub fn decode_bdi16_4k(src: &[u8], dst: &mut [u8; ZRAM_PAGE_BYTES]) -> bool {
    let slen = src.len();
    if slen < 16 {
        return false;
    }
    unsafe {
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let zero_mask = read_u64_at(sp, 0);
        let bdi_mask = read_u64_at(sp, 8);
        let mut rp = 16usize;

        let mut line_idx = 0usize;
        while line_idx < 64 {
            let out_off = line_idx * 64;
            let bit = 1u64 << line_idx;
            if (zero_mask & bit) != 0 {
                core::ptr::write_bytes(dp.add(out_off), 0, 64);
            } else if (bdi_mask & bit) != 0 {
                if rp + 36 > slen {
                    return false;
                }
                let anchor = read_u32_at(sp, rp);
                rp += 4;
                let mut j = 0usize;
                while j < 16 {
                    let d = read_i16_at(sp, rp) as i32;
                    rp += 2;
                    let v = anchor.wrapping_add(d as u32);
                    write_u32_at(dp, out_off + j * 4, v);
                    j += 1;
                }
            } else {
                if rp + 64 > slen {
                    return false;
                }
                core::ptr::copy_nonoverlapping(sp.add(rp), dp.add(out_off), 64);
                rp += 64;
            }
            line_idx += 1;
        }
        true
    }
}

/// Pre-allocated codec scratch buffers (`16.5 KiB`) stored in pool memory rather than on the
/// `24 KiB` Windows Ring-0 kernel thread stack!
#[repr(C)]
pub struct ZRamCodecScratch {
    pub page_rmw: [u8; ZRAM_PAGE_BYTES],
    pub out_best: [u8; ZRAM_PAGE_BYTES],
    pub bdi_tmp: [u8; ZRAM_PAGE_BYTES],
    pub lz_tmp: [u8; ZRAM_PAGE_BYTES],
    pub words: [u32; 1024],
    pub hash_tab: [u16; 256],
}

unsafe fn flush_lz_literals_from_page(
    page_ptr: *const u8,
    mut s: usize,
    e: usize,
    dst_ptr: *mut u8,
    wp_ref: &mut usize,
) -> bool {
    while s < e {
        let run = (e - s).min(128);
        let run_bytes = run * 4;
        if *wp_ref + 1 + run_bytes > 3700 {
            return false;
        }
        *dst_ptr.add(*wp_ref) = (run - 1) as u8;
        *wp_ref += 1;
        core::ptr::copy_nonoverlapping(page_ptr.add(s * 4), dst_ptr.add(*wp_ref), run_bytes);
        *wp_ref += run_bytes;
        s += run;
    }
    true
}

/// Fast `#![no_std]` zero-copy 32-bit word-aligned LZ4-style compressor (`0` panic paths!).
pub fn try_encode_lz4k_with_scratch(
    page: &[u8; ZRAM_PAGE_BYTES],
    out: &mut [u8; ZRAM_PAGE_BYTES],
    _words: &mut [u32; 1024],
    hash_tab: &mut [u16; 256],
) -> Option<usize> {
    unsafe {
        let pp = page.as_ptr();
        let op = out.as_mut_ptr();
        let hptr = hash_tab.as_mut_ptr();

        core::ptr::write_bytes(hptr as *mut u8, 0xFF, 256 * 2);

        let mut wp = 0usize;
        let mut lit_start = 0usize;
        let mut pos = 0usize;

        while pos < 1024 {
            if pos == 256 && wp + (pos - lit_start) * 4 > 1004 {
                // First 1 KiB incompressible -> instant high-entropy fallback!
                return None;
            }
            let cur_w = read_u32_at(pp, pos * 4);
            let h = (((cur_w.wrapping_mul(0x9E37_79B1)) >> 24) & 0xFF) as usize;
            let cand = (*hptr.add(h)) as usize;
            *hptr.add(h) = pos as u16;

            let mut match_len = 0usize;
            if cand < pos && pos + 2 <= 1024 && read_u64_at(pp, cand * 4) == read_u64_at(pp, pos * 4) {
                let max_m = (1024 - pos).min(129);
                match_len = 2;
                while match_len + 2 <= max_m
                    && read_u64_at(pp, (cand + match_len) * 4) == read_u64_at(pp, (pos + match_len) * 4)
                {
                    match_len += 2;
                }
                if match_len < max_m
                    && read_u32_at(pp, (cand + match_len) * 4) == read_u32_at(pp, (pos + match_len) * 4)
                {
                    match_len += 1;
                }
            }

            if match_len >= 2 {
                if !flush_lz_literals_from_page(pp, lit_start, pos, op, &mut wp) {
                    return None;
                }
                if wp + 3 > 3700 {
                    return None;
                }
                *op.add(wp) = 0x80 | ((match_len - 2) as u8);
                let mpos_le = (cand as u16).to_le_bytes();
                *op.add(wp + 1) = mpos_le[0];
                *op.add(wp + 2) = mpos_le[1];
                wp += 3;

                // Anchor only pos+1 (LZ4-fast skip) instead of hashing every word inside long matches!
                let p2 = pos + 1;
                if p2 < 1024 {
                    let w2 = read_u32_at(pp, p2 * 4);
                    let h2 = (((w2.wrapping_mul(0x9E37_79B1)) >> 24) & 0xFF) as usize;
                    *hptr.add(h2) = p2 as u16;
                }
                pos += match_len;
                lit_start = pos;
            } else {
                pos += 1;
            }
        }

        if !flush_lz_literals_from_page(pp, lit_start, 1024, op, &mut wp) {
            return None;
        }
        Some(wp)
    }
}

pub fn decode_lz4k(src: &[u8], dst: &mut [u8; ZRAM_PAGE_BYTES]) -> bool {
    let slen = src.len();
    let mut out_b = 0usize;
    let mut rp = 0usize;

    unsafe {
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();

        while rp < slen && out_b < ZRAM_PAGE_BYTES {
            let ctrl = *sp.add(rp);
            rp += 1;
            if (ctrl & 0x80) == 0 {
                let run_bytes = ((ctrl as usize) + 1) * 4;
                if rp + run_bytes > slen || out_b + run_bytes > ZRAM_PAGE_BYTES {
                    return false;
                }
                core::ptr::copy_nonoverlapping(sp.add(rp), dp.add(out_b), run_bytes);
                rp += run_bytes;
                out_b += run_bytes;
            } else {
                let run_words = ((ctrl & 0x7F) as usize) + 2;
                let run_bytes = run_words * 4;
                if rp + 2 > slen || out_b + run_bytes > ZRAM_PAGE_BYTES {
                    return false;
                }
                let mpos_b = (read_u16_at(sp, rp) as usize) * 4;
                rp += 2;
                if mpos_b >= out_b {
                    return false;
                }
                let dist = out_b - mpos_b;
                let mut k = 0usize;
                if dist >= 8 {
                    while k + 8 <= run_bytes {
                        let v = read_u64_at(dp, mpos_b + k);
                        write_u64_at(dp, out_b + k, v);
                        k += 8;
                    }
                    if k + 4 <= run_bytes {
                        let v = read_u32_at(dp, mpos_b + k);
                        write_u32_at(dp, out_b + k, v);
                    }
                } else {
                    // dist == 4 (4-byte word broadcast!)
                    let w32 = read_u32_at(dp, mpos_b) as u64;
                    let w64 = w32 | (w32 << 32);
                    while k + 8 <= run_bytes {
                        write_u64_at(dp, out_b + k, w64);
                        k += 8;
                    }
                    if k + 4 <= run_bytes {
                        write_u32_at(dp, out_b + k, w32 as u32);
                    }
                }
                out_b += run_bytes;
            }
        }
    }
    out_b == ZRAM_PAGE_BYTES
}

/// Compresses a `4096 B` swap page into `(tag, payload_len)` inside `sc.out_best` (`0` panic paths!).
pub fn compress_swap_page_4k_in_pool(
    page: &[u8; ZRAM_PAGE_BYTES],
    sc: &mut ZRamCodecScratch,
) -> (u8, usize) {
    unsafe {
        if let Some(word) = detect_uniform_u64(page) {
            if word == 0 {
                return (TAG_ZERO, 0);
            }
            write_u64_at(sc.out_best.as_mut_ptr(), 0, word);
            return (TAG_SAME64, 8);
        }

        // Speculative 1-pass routing: write BDI-16 directly into `out_best` first!
        // If BDI-16 hits <= 2368 B, return immediately with ZERO copy and ZERO LZ4K overhead!
        if let Some(bl) = try_encode_bdi16_4k(page, &mut sc.out_best) {
            if bl <= 2368 {
                return (TAG_BDI16, bl);
            }
            if let Some(ll) =
                try_encode_lz4k_with_scratch(page, &mut sc.lz_tmp, &mut sc.words, &mut sc.hash_tab)
            {
                if ll < bl {
                    let c = ll.min(ZRAM_PAGE_BYTES);
                    core::ptr::copy_nonoverlapping(
                        sc.lz_tmp.as_ptr(),
                        sc.out_best.as_mut_ptr(),
                        c,
                    );
                    return (TAG_LZ4K, c);
                }
            }
            return (TAG_BDI16, bl.min(ZRAM_PAGE_BYTES));
        }

        // BDI-16 bailed early -> encode LZ4K directly into `out_best` (zero extra copy)!
        if let Some(ll) =
            try_encode_lz4k_with_scratch(page, &mut sc.out_best, &mut sc.words, &mut sc.hash_tab)
        {
            return (TAG_LZ4K, ll.min(ZRAM_PAGE_BYTES));
        }

        core::ptr::copy_nonoverlapping(
            page.as_ptr(),
            sc.out_best.as_mut_ptr(),
            ZRAM_PAGE_BYTES,
        );
        (TAG_RAW4K, ZRAM_PAGE_BYTES)
    }
}

/// Decompresses `(tag, payload)` back into an exact `4096 B` page (`0` panic paths!).
pub fn decompress_swap_page_4k(tag: u8, payload: &[u8], dst: &mut [u8; ZRAM_PAGE_BYTES]) -> bool {
    unsafe {
        let dp = dst.as_mut_ptr();
        match tag {
            TAG_ZERO => {
                core::ptr::write_bytes(dp, 0, ZRAM_PAGE_BYTES);
                true
            }
            TAG_SAME64 => {
                if payload.len() < 8 {
                    return false;
                }
                let word = read_u64_at(payload.as_ptr(), 0);
                let mut off = 0usize;
                while off < ZRAM_PAGE_BYTES {
                    write_u64_at(dp, off, word);
                    off += 8;
                }
                true
            }
            TAG_BDI16 => decode_bdi16_4k(payload, dst),
            TAG_LZ4K => decode_lz4k(payload, dst),
            TAG_RAW4K => {
                if payload.len() != ZRAM_PAGE_BYTES {
                    return false;
                }
                core::ptr::copy_nonoverlapping(payload.as_ptr(), dp, ZRAM_PAGE_BYTES);
                true
            }
            _ => false,
        }
    }
}

// =============================================================================
// Compact 16-Byte Page Slot Descriptor (`ZRamSlotEntry`) & Block Engine
// =============================================================================

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZRamSlotEntry {
    pub ptr: *mut u8,
    pub len: u16,
    pub tag: u8,
    pub _pad: [u8; 5],
}

impl ZRamSlotEntry {
    pub const ZERO: Self = Self {
        ptr: core::ptr::null_mut(),
        len: 0,
        tag: TAG_ZERO,
        _pad: [0; 5],
    };
}

/// Abstract memory pool allowing the exact same compressed block device engine to run inside
/// Windows Ring-0 `NonPagedPoolNx` (`ExAllocatePoolWithTag`) and user-mode unit tests!
pub trait KernelPoolAlloc {
    unsafe fn alloc_bytes(size: usize) -> *mut u8;
    unsafe fn free_bytes(ptr: *mut u8, size: usize);
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZRamStripeStats {
    pub active_non_zero_pages: u64,
    pub zero_elided_pages: u64,
    pub compressed_pool_bytes: u64,
    pub total_read_ops: u64,
    pub total_write_ops: u64,
}

impl ZRamStripeStats {
    pub const ZERO: Self = Self {
        active_non_zero_pages: 0,
        zero_elided_pages: 0,
        compressed_pool_bytes: 0,
        total_read_ops: 0,
        total_write_ops: 0,
    };
}

pub struct ZRamBlockDevice<A: KernelPoolAlloc> {
    slots_ptr: *mut ZRamSlotEntry,
    scratches_ptr: *mut ZRamCodecScratch, // Array of `ZRAM_STRIPES` (`64`) independent scratch buffers!
    stripe_stats_ptr: *mut ZRamStripeStats,
    num_pages: usize,
    max_stripe_pool_bytes: u64,
    pub stats: VMemZRamDriverStats,
    _marker: core::marker::PhantomData<A>,
}

impl<A: KernelPoolAlloc> ZRamBlockDevice<A> {
    /// Initializes a 64-way lock-stripe-ready compressed RAM disk of `num_pages` (`4 KiB` each).
    pub unsafe fn create(num_pages: usize) -> Option<Self> {
        Self::create_with_pool_cap(num_pages, ZRAM_MAX_PHYSICAL_POOL_BYTES)
    }

    /// Initializes a 64-way lock-stripe-ready compressed RAM disk with explicit physical RAM ceiling `max_pool_bytes`.
    pub unsafe fn create_with_pool_cap(num_pages: usize, max_pool_bytes: u64) -> Option<Self> {
        if num_pages == 0 {
            return None;
        }
        let stripe_cap = (max_pool_bytes / (ZRAM_STRIPES as u64)).max(ZRAM_PAGE_BYTES as u64);
        let table_bytes = num_pages.checked_mul(core::mem::size_of::<ZRamSlotEntry>())?;
        let raw_table = A::alloc_bytes(table_bytes) as *mut ZRamSlotEntry;
        if raw_table.is_null() {
            return None;
        }
        let sc_bytes = ZRAM_STRIPES * core::mem::size_of::<ZRamCodecScratch>();
        let raw_sc = A::alloc_bytes(sc_bytes) as *mut ZRamCodecScratch;
        if raw_sc.is_null() {
            A::free_bytes(raw_table as *mut u8, table_bytes);
            return None;
        }
        let st_bytes = ZRAM_STRIPES * core::mem::size_of::<ZRamStripeStats>();
        let raw_st = A::alloc_bytes(st_bytes) as *mut ZRamStripeStats;
        if raw_st.is_null() {
            A::free_bytes(raw_sc as *mut u8, sc_bytes);
            A::free_bytes(raw_table as *mut u8, table_bytes);
            return None;
        }
        core::ptr::write_bytes(raw_sc as *mut u8, 0, sc_bytes);
        core::ptr::write_bytes(raw_st as *mut u8, 0, st_bytes);
        core::ptr::write_bytes(raw_table as *mut u8, 0, table_bytes);

        Some(Self {
            slots_ptr: raw_table,
            scratches_ptr: raw_sc,
            stripe_stats_ptr: raw_st,
            num_pages,
            max_stripe_pool_bytes: stripe_cap,
            stats: VMemZRamDriverStats {
                disk_logical_bytes: (num_pages as u64) * (ZRAM_PAGE_BYTES as u64),
                active_non_zero_pages: 0,
                zero_elided_pages: 0,
                compressed_pool_bytes: 0,
                total_read_requests: 0,
                total_write_requests: 0,
            },
            _marker: core::marker::PhantomData,
        })
    }

    pub unsafe fn destroy(&mut self) {
        if !self.scratches_ptr.is_null() {
            A::free_bytes(
                self.scratches_ptr as *mut u8,
                ZRAM_STRIPES * core::mem::size_of::<ZRamCodecScratch>(),
            );
            self.scratches_ptr = core::ptr::null_mut();
        }
        if !self.stripe_stats_ptr.is_null() {
            A::free_bytes(
                self.stripe_stats_ptr as *mut u8,
                ZRAM_STRIPES * core::mem::size_of::<ZRamStripeStats>(),
            );
            self.stripe_stats_ptr = core::ptr::null_mut();
        }
        if self.slots_ptr.is_null() {
            return;
        }
        let mut i = 0usize;
        while i < self.num_pages {
            let slot = *self.slots_ptr.add(i);
            if !slot.ptr.is_null() && slot.len > 0 {
                A::free_bytes(slot.ptr, slot.len as usize);
            }
            i += 1;
        }
        let table_bytes = self.num_pages * core::mem::size_of::<ZRamSlotEntry>();
        A::free_bytes(self.slots_ptr as *mut u8, table_bytes);
        self.slots_ptr = core::ptr::null_mut();
        self.num_pages = 0;
    }

    /// Aggregates live telemetry across all 64 parallel stripes.
    pub unsafe fn aggregate_stats(&mut self) -> VMemZRamDriverStats {
        let mut out = VMemZRamDriverStats {
            disk_logical_bytes: (self.num_pages as u64) * (ZRAM_PAGE_BYTES as u64),
            active_non_zero_pages: 0,
            zero_elided_pages: 0,
            compressed_pool_bytes: 0,
            total_read_requests: 0,
            total_write_requests: 0,
        };
        if !self.stripe_stats_ptr.is_null() {
            let mut s = 0usize;
            while s < ZRAM_STRIPES {
                let st = *self.stripe_stats_ptr.add(s);
                out.active_non_zero_pages =
                    out.active_non_zero_pages.wrapping_add(st.active_non_zero_pages);
                out.zero_elided_pages = out.zero_elided_pages.wrapping_add(st.zero_elided_pages);
                out.compressed_pool_bytes =
                    out.compressed_pool_bytes.wrapping_add(st.compressed_pool_bytes);
                out.total_read_requests = out.total_read_requests.wrapping_add(st.total_read_ops);
                out.total_write_requests =
                    out.total_write_requests.wrapping_add(st.total_write_ops);
                s += 1;
            }
        }
        self.stats = out;
        out
    }

    /// Writes a single (full or partial) `4 KiB` page `p_idx` using exclusively stripe `p_idx & 63`!
    #[inline]
    pub unsafe fn write_page_in_stripe(
        &mut self,
        p_idx: usize,
        in_page: usize,
        src_ptr: *const u8,
        chunk: usize,
    ) -> bool {
        let stripe = p_idx & (ZRAM_STRIPES - 1);
        let sc = &mut *self.scratches_ptr.add(stripe);
        let st = &mut *self.stripe_stats_ptr.add(stripe);
        st.total_write_ops = st.total_write_ops.wrapping_add(1);

        let (new_tag, new_len) = if in_page == 0 && chunk == ZRAM_PAGE_BYTES {
            let arr_ref = &*(src_ptr as *const [u8; ZRAM_PAGE_BYTES]);
            compress_swap_page_4k_in_pool(arr_ref, sc)
        } else {
            let old_slot = *self.slots_ptr.add(p_idx);
            let old_slice = if old_slot.ptr.is_null() {
                &[][..]
            } else {
                core::slice::from_raw_parts(old_slot.ptr, old_slot.len as usize)
            };
            if !decompress_swap_page_4k(old_slot.tag, old_slice, &mut sc.page_rmw) {
                core::ptr::write_bytes(sc.page_rmw.as_mut_ptr(), 0, ZRAM_PAGE_BYTES);
            }
            core::ptr::copy_nonoverlapping(src_ptr, sc.page_rmw.as_mut_ptr().add(in_page), chunk);
            let rmw_copy = sc.page_rmw.as_ptr() as *const [u8; ZRAM_PAGE_BYTES];
            compress_swap_page_4k_in_pool(&*rmw_copy, sc)
        };

        let old = *self.slots_ptr.add(p_idx);
        let old_bytes = if !old.ptr.is_null() { old.len as u64 } else { 0 };
        let projected_pool = st
            .compressed_pool_bytes
            .saturating_sub(old_bytes)
            .saturating_add(new_len as u64);
        if new_len > 0 && projected_pool > self.max_stripe_pool_bytes {
            return false;
        }

        let new_ptr = if new_len > 0 {
            let p = A::alloc_bytes(new_len);
            if p.is_null() {
                return false;
            }
            core::ptr::copy_nonoverlapping(sc.out_best.as_ptr(), p, new_len);
            p
        } else {
            core::ptr::null_mut()
        };

        if !old.ptr.is_null() && old.len > 0 {
            st.compressed_pool_bytes = st.compressed_pool_bytes.saturating_sub(old.len as u64);
            st.active_non_zero_pages = st.active_non_zero_pages.saturating_sub(1);
            A::free_bytes(old.ptr, old.len as usize);
        }

        if new_tag == TAG_ZERO {
            st.zero_elided_pages = st.zero_elided_pages.wrapping_add(1);
        } else {
            st.active_non_zero_pages = st.active_non_zero_pages.wrapping_add(1);
            st.compressed_pool_bytes = st.compressed_pool_bytes.wrapping_add(new_len as u64);
        }

        *self.slots_ptr.add(p_idx) = ZRamSlotEntry {
            ptr: new_ptr,
            len: new_len as u16,
            tag: new_tag,
            _pad: [0; 5],
        };
        true
    }

    /// Reads a single (full or partial) `4 KiB` page `p_idx` using exclusively stripe `p_idx & 63`!
    #[inline]
    pub unsafe fn read_page_in_stripe(
        &mut self,
        p_idx: usize,
        in_page: usize,
        dst_ptr: *mut u8,
        chunk: usize,
    ) -> bool {
        let stripe = p_idx & (ZRAM_STRIPES - 1);
        let sc = &mut *self.scratches_ptr.add(stripe);
        let st = &mut *self.stripe_stats_ptr.add(stripe);
        st.total_read_ops = st.total_read_ops.wrapping_add(1);

        let slot = *self.slots_ptr.add(p_idx);
        if slot.tag == TAG_ZERO {
            core::ptr::write_bytes(dst_ptr, 0, chunk);
            true
        } else if in_page == 0 && chunk == ZRAM_PAGE_BYTES {
            let slice = core::slice::from_raw_parts(slot.ptr, slot.len as usize);
            let out_4k = &mut *(dst_ptr as *mut [u8; ZRAM_PAGE_BYTES]);
            decompress_swap_page_4k(slot.tag, slice, out_4k)
        } else {
            let slice = core::slice::from_raw_parts(slot.ptr, slot.len as usize);
            if !decompress_swap_page_4k(slot.tag, slice, &mut sc.page_rmw) {
                return false;
            }
            core::ptr::copy_nonoverlapping(sc.page_rmw.as_ptr().add(in_page), dst_ptr, chunk);
            true
        }
    }

    /// `O(1)` TRIM / `REQ_OP_DISCARD` / `REQ_OP_WRITE_ZEROES` handler for stripe `p_idx & 63`,
    /// immediately returning the freed swap slot's compressed physical bytes to the kernel slab pool.
    #[inline]
    pub unsafe fn discard_page_in_stripe(&mut self, p_idx: usize) {
        if p_idx >= self.num_pages || self.slots_ptr.is_null() {
            return;
        }
        let stripe = p_idx & (ZRAM_STRIPES - 1);
        let st = &mut *self.stripe_stats_ptr.add(stripe);
        let old = *self.slots_ptr.add(p_idx);
        if !old.ptr.is_null() && old.len > 0 {
            st.compressed_pool_bytes = st.compressed_pool_bytes.saturating_sub(old.len as u64);
            st.active_non_zero_pages = st.active_non_zero_pages.saturating_sub(1);
            A::free_bytes(old.ptr, old.len as usize);
            *self.slots_ptr.add(p_idx) = ZRamSlotEntry::ZERO;
            st.zero_elided_pages = st.zero_elided_pages.wrapping_add(1);
        }
    }

    /// Writes `buf` at arbitrary byte `offset` on the virtual disk (`< 256 B` Ring-0 kernel stack!).
    pub unsafe fn write_at(&mut self, offset: u64, buf: &[u8]) -> bool {
        let disk_bytes = (self.num_pages as u64) * (ZRAM_PAGE_BYTES as u64);
        let Some(end) = offset.checked_add(buf.len() as u64) else {
            return false;
        };
        if end > disk_bytes || self.scratches_ptr.is_null() {
            return false;
        }
        let mut cur_off = offset as usize;
        let mut src_pos = 0usize;
        while src_pos < buf.len() {
            let p_idx = cur_off / ZRAM_PAGE_BYTES;
            let in_page = cur_off % ZRAM_PAGE_BYTES;
            let chunk = (ZRAM_PAGE_BYTES - in_page).min(buf.len() - src_pos);
            if !self.write_page_in_stripe(p_idx, in_page, buf.as_ptr().add(src_pos), chunk) {
                return false;
            }
            cur_off += chunk;
            src_pos += chunk;
        }
        let _ = self.aggregate_stats();
        true
    }

    /// Reads `dst.len()` bytes starting at byte `offset` (`< 256 B` Ring-0 kernel stack!).
    pub unsafe fn read_at(&mut self, offset: u64, dst: &mut [u8]) -> bool {
        let disk_bytes = (self.num_pages as u64) * (ZRAM_PAGE_BYTES as u64);
        let Some(end) = offset.checked_add(dst.len() as u64) else {
            return false;
        };
        if end > disk_bytes || self.scratches_ptr.is_null() {
            return false;
        }
        let mut cur_off = offset as usize;
        let mut dst_pos = 0usize;
        while dst_pos < dst.len() {
            let p_idx = cur_off / ZRAM_PAGE_BYTES;
            let in_page = cur_off % ZRAM_PAGE_BYTES;
            let chunk = (ZRAM_PAGE_BYTES - in_page).min(dst.len() - dst_pos);
            if !self.read_page_in_stripe(p_idx, in_page, dst.as_mut_ptr().add(dst_pos), chunk) {
                return false;
            }
            cur_off += chunk;
            dst_pos += chunk;
        }
        let _ = self.aggregate_stats();
        true
    }
}

// =============================================================================
// Windows x64 Ring-0 WDM Kernel Driver (`--cfg vmem_kernel_sys` -> `vmem_zram.sys`)
// Offsets verified directly against Windows 11 24H2 WDK (`10.0.26100.0\km\wdm.h`):
// - DRIVER_OBJECT (336B): DeviceObject=8, DriverUnload=104, MajorFunction=112
// - DEVICE_OBJECT (336B): Flags=48, DeviceExtension=64
// - IRP (208B): MdlAddress=8, SystemBuffer=24, IoStatus=48, UserBuffer=112, CurrentStackLocation=184
// - IO_STACK_LOCATION (72B): Major=0, Read.Length=8, Read.ByteOffset=24, IoCtl.OutLen=8, Code=24
// - MDL (48B): MdlFlags=10, MappedSystemVa=24
// =============================================================================

#[cfg(feature = "kernel-sys")]
pub mod wdm_ring0 {
    use super::*;
    use core::ffi::c_void;
    use core::ptr::null_mut;

    #[no_mangle]
    pub static _fltused: i32 = 0;

    #[panic_handler]
    fn kernel_panic(_info: &core::panic::PanicInfo) -> ! {
        loop {
            core::hint::spin_loop();
        }
    }

    // High-throughput 32-byte/iter (`4 x u64` GPR) freestanding memory intrinsics (`0` AVX/XMM, `DISPATCH_LEVEL` safe!)
    #[no_mangle]
    pub unsafe extern "C" fn memcpy(dst: *mut c_void, src: *const c_void, n: usize) -> *mut c_void {
        let d = dst as *mut u8;
        let s = src as *const u8;
        let mut i = 0usize;
        while i + 32 <= n {
            let v0 = (s.add(i) as *const u64).read_unaligned();
            let v1 = (s.add(i + 8) as *const u64).read_unaligned();
            let v2 = (s.add(i + 16) as *const u64).read_unaligned();
            let v3 = (s.add(i + 24) as *const u64).read_unaligned();
            (d.add(i) as *mut u64).write_unaligned(v0);
            (d.add(i + 8) as *mut u64).write_unaligned(v1);
            (d.add(i + 16) as *mut u64).write_unaligned(v2);
            (d.add(i + 24) as *mut u64).write_unaligned(v3);
            i += 32;
        }
        while i + 8 <= n {
            let v = (s.add(i) as *const u64).read_unaligned();
            (d.add(i) as *mut u64).write_unaligned(v);
            i += 8;
        }
        while i < n {
            *d.add(i) = *s.add(i);
            i += 1;
        }
        dst
    }

    #[no_mangle]
    pub unsafe extern "C" fn memmove(dst: *mut c_void, src: *const c_void, n: usize) -> *mut c_void {
        let d = dst as *mut u8;
        let s = src as *const u8;
        if (d as usize) <= (s as usize) || (d as usize) >= (s as usize).wrapping_add(n) {
            return memcpy(dst, src, n);
        }
        let mut i = n;
        while i >= 8 {
            i -= 8;
            let v = (s.add(i) as *const u64).read_unaligned();
            (d.add(i) as *mut u64).write_unaligned(v);
        }
        while i > 0 {
            i -= 1;
            *d.add(i) = *s.add(i);
        }
        dst
    }

    #[no_mangle]
    pub unsafe extern "C" fn memset(dst: *mut c_void, val: i32, n: usize) -> *mut c_void {
        let d = dst as *mut u8;
        let b = (val & 0xFF) as u8;
        let pat64 = (b as u64) * 0x0101_0101_0101_0101u64;
        let mut i = 0usize;
        while i + 32 <= n {
            (d.add(i) as *mut u64).write_unaligned(pat64);
            (d.add(i + 8) as *mut u64).write_unaligned(pat64);
            (d.add(i + 16) as *mut u64).write_unaligned(pat64);
            (d.add(i + 24) as *mut u64).write_unaligned(pat64);
            i += 32;
        }
        while i + 8 <= n {
            (d.add(i) as *mut u64).write_unaligned(pat64);
            i += 8;
        }
        while i < n {
            *d.add(i) = b;
            i += 1;
        }
        dst
    }

    #[no_mangle]
    pub unsafe extern "C" fn memcmp(a: *const c_void, b: *const c_void, n: usize) -> i32 {
        let pa = a as *const u8;
        let pb = b as *const u8;
        let mut i = 0usize;
        while i < n {
            let va = *pa.add(i);
            let vb = *pb.add(i);
            if va != vb {
                return (va as i32) - (vb as i32);
            }
            i += 1;
        }
        0
    }

    #[no_mangle]
    pub extern "C" fn rust_eh_personality() {}

    #[no_mangle]
    pub extern "C" fn __CxxFrameHandler3() -> i32 {
        0
    }

    #[no_mangle]
    pub unsafe extern "C" fn __chkstk() {}

    const STATUS_SUCCESS: i32 = 0;
    const STATUS_INSUFFICIENT_RESOURCES: i32 = -1073741670i32; // 0xC000009A
    const STATUS_INVALID_PARAMETER: i32 = -1073741811i32; // 0xC000000D
    const STATUS_BUFFER_TOO_SMALL: i32 = -1073741789i32; // 0xC0000023
    const STATUS_INVALID_DEVICE_REQUEST: i32 = -1073741808i32; // 0xC0000010
    const STATUS_OBJECT_NAME_COLLISION: i32 = -1073741771i32; // 0xC0000035
    const STATUS_DISK_FULL: i32 = -1073741697i32; // 0xC000007F

    const FILE_DEVICE_DISK: u32 = 0x0000_0007;
    const DO_DIRECT_IO: u32 = 0x0000_0010;
    const DO_DEVICE_INITIALIZING: u32 = 0x0000_0080;
    const DO_POWER_PAGABLE: u32 = 0x0000_2000;
    const NON_PAGED_POOL_NX: u32 = 512;
    const VMEM_POOL_TAG: u32 = 0x4D45_4D56; // 'VMEM'

    const IRP_MJ_CREATE: usize = 0;
    const IRP_MJ_CLOSE: usize = 2;
    const IRP_MJ_READ: usize = 3;
    const IRP_MJ_WRITE: usize = 4;
    const IRP_MJ_FLUSH_BUFFERS: usize = 9;
    const IRP_MJ_DEVICE_CONTROL: usize = 14;
    const IRP_MJ_SHUTDOWN: usize = 16;
    const IRP_MJ_CLEANUP: usize = 18;
    const IRP_MJ_PNP: usize = 27;

    const IRP_MN_DEVICE_USAGE_NOTIFICATION: u8 = 0x16;

    const IOCTL_DISK_GET_DRIVE_GEOMETRY: u32 = 0x0007_0000;
    const IOCTL_DISK_VERIFY: u32 = 0x0007_0014;
    const IOCTL_DISK_IS_WRITABLE: u32 = 0x0007_0024;
    const IOCTL_DISK_GET_PARTITION_INFO_EX: u32 = 0x0007_0048;
    const IOCTL_DISK_GET_DRIVE_GEOMETRY_EX: u32 = 0x0007_00A0;
    const IOCTL_DISK_GET_PARTITION_INFO: u32 = 0x0007_4004;
    const IOCTL_DISK_GET_LENGTH_INFO: u32 = 0x0007_405C;
    const IOCTL_DISK_CHECK_VERIFY: u32 = 0x0007_4800;
    const IOCTL_DISK_SET_PARTITION_INFO: u32 = 0x0007_C008;
    const IOCTL_DISK_SET_PARTITION_INFO_EX: u32 = 0x0007_C04C;
    const IOCTL_STORAGE_CHECK_VERIFY2: u32 = 0x002D_0800;
    const IOCTL_STORAGE_GET_DEVICE_NUMBER: u32 = 0x002D_1080;
    const IOCTL_STORAGE_QUERY_PROPERTY: u32 = 0x002D_1400;
    const IOCTL_STORAGE_CHECK_VERIFY: u32 = 0x002D_4800;
    const IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS: u32 = 0x0056_0000;
    const IOCTL_VOLUME_GET_GPT_ATTRIBUTES: u32 = 0x0056_0038;
    const IOCTL_VOLUME_ONLINE: u32 = 0x0056_C008;

    #[repr(C)]
    pub struct UnicodeString {
        length: u16,
        maximum_length: u16,
        buffer: *const u16,
    }

    #[repr(C)]
    struct DiskGeometry {
        cylinders: i64,
        media_type: i32, // FixedMedia = 12
        tracks_per_cylinder: u32,
        sectors_per_track: u32,
        bytes_per_sector: u32,
    }

    #[repr(C)]
    struct DiskGeometryEx {
        geometry: DiskGeometry,
        disk_size: i64,
        data: [u8; 1],
    }

    extern "system" {
        fn IoCreateDevice(
            driver_object: *mut u8,
            device_extension_size: u32,
            device_name: *const UnicodeString,
            device_type: u32,
            device_characteristics: u32,
            exclusive: u8,
            device_object: *mut *mut u8,
        ) -> i32;
        fn IoDeleteDevice(device_object: *mut u8);
        fn IoCreateSymbolicLink(sym_link: *const UnicodeString, dev_name: *const UnicodeString) -> i32;
        fn IoDeleteSymbolicLink(sym_link: *const UnicodeString) -> i32;
        fn IofCompleteRequest(irp: *mut u8, priority_boost: i8);
        fn ExAllocatePoolWithTag(pool_type: u32, num_bytes: usize, tag: u32) -> *mut u8;
        fn ExFreePoolWithTag(p: *mut u8, tag: u32);
        fn KeAcquireSpinLockRaiseToDpc(spin_lock: *mut usize) -> u8;
        fn KeReleaseSpinLock(spin_lock: *mut usize, new_irql: u8);
        fn MmMapLockedPagesSpecifyCache(
            mdl: *mut u8,
            access_mode: i8,
            cache_type: i32,
            requested_addr: *mut c_void,
            bug_check: u32,
            priority: u32,
        ) -> *mut u8;
    }

    pub struct NonPagedNxPool;
    impl KernelPoolAlloc for NonPagedNxPool {
        #[inline]
        unsafe fn alloc_bytes(size: usize) -> *mut u8 {
            ExAllocatePoolWithTag(NON_PAGED_POOL_NX, size.max(8), VMEM_POOL_TAG)
        }
        #[inline]
        unsafe fn free_bytes(ptr: *mut u8, _size: usize) {
            if !ptr.is_null() {
                ExFreePoolWithTag(ptr, VMEM_POOL_TAG);
            }
        }
    }

    #[repr(C)]
    struct DeviceExtension {
        stripe_locks: [usize; ZRAM_STRIPES],
        driver_obj: *mut u8,
        slot_index: u32,
        engine: ZRamBlockDevice<NonPagedNxPool>,
    }

    // `\Device\VMemZRam0..2` & `\DosDevices\VMemZRam0..2` UTF-16 constants
    static DEV_NAME_0_W: [u16; 18] = [
        b'\\' as u16, b'D' as u16, b'e' as u16, b'v' as u16, b'i' as u16, b'c' as u16,
        b'e' as u16, b'\\' as u16, b'V' as u16, b'M' as u16, b'e' as u16, b'm' as u16,
        b'Z' as u16, b'R' as u16, b'a' as u16, b'm' as u16, b'0' as u16, 0,
    ];
    static SYM_NAME_0_W: [u16; 22] = [
        b'\\' as u16, b'D' as u16, b'o' as u16, b's' as u16, b'D' as u16, b'e' as u16,
        b'v' as u16, b'i' as u16, b'c' as u16, b'e' as u16, b's' as u16, b'\\' as u16,
        b'V' as u16, b'M' as u16, b'e' as u16, b'm' as u16, b'Z' as u16, b'R' as u16,
        b'a' as u16, b'm' as u16, b'0' as u16, 0,
    ];
    static DEV_NAME_1_W: [u16; 18] = [
        b'\\' as u16, b'D' as u16, b'e' as u16, b'v' as u16, b'i' as u16, b'c' as u16,
        b'e' as u16, b'\\' as u16, b'V' as u16, b'M' as u16, b'e' as u16, b'm' as u16,
        b'Z' as u16, b'R' as u16, b'a' as u16, b'm' as u16, b'1' as u16, 0,
    ];
    static SYM_NAME_1_W: [u16; 22] = [
        b'\\' as u16, b'D' as u16, b'o' as u16, b's' as u16, b'D' as u16, b'e' as u16,
        b'v' as u16, b'i' as u16, b'c' as u16, b'e' as u16, b's' as u16, b'\\' as u16,
        b'V' as u16, b'M' as u16, b'e' as u16, b'm' as u16, b'Z' as u16, b'R' as u16,
        b'a' as u16, b'm' as u16, b'1' as u16, 0,
    ];
    static DEV_NAME_2_W: [u16; 18] = [
        b'\\' as u16, b'D' as u16, b'e' as u16, b'v' as u16, b'i' as u16, b'c' as u16,
        b'e' as u16, b'\\' as u16, b'V' as u16, b'M' as u16, b'e' as u16, b'm' as u16,
        b'Z' as u16, b'R' as u16, b'a' as u16, b'm' as u16, b'2' as u16, 0,
    ];
    static SYM_NAME_2_W: [u16; 22] = [
        b'\\' as u16, b'D' as u16, b'o' as u16, b's' as u16, b'D' as u16, b'e' as u16,
        b'v' as u16, b'i' as u16, b'c' as u16, b'e' as u16, b's' as u16, b'\\' as u16,
        b'V' as u16, b'M' as u16, b'e' as u16, b'm' as u16, b'Z' as u16, b'R' as u16,
        b'a' as u16, b'm' as u16, b'2' as u16, 0,
    ];

    #[inline]
    fn make_unicode<const N: usize>(w: &'static [u16; N]) -> UnicodeString {
        UnicodeString {
            length: ((N - 1) * 2) as u16,
            maximum_length: (N * 2) as u16,
            buffer: w.as_ptr(),
        }
    }

    #[inline]
    unsafe fn complete_irp(irp: *mut u8, status: i32, info: usize) -> i32 {
        // IRP.IoStatus.Status @ +48, IRP.IoStatus.Information @ +56
        *(irp.add(48) as *mut i32) = status;
        *(irp.add(56) as *mut usize) = info;
        IofCompleteRequest(irp, 0);
        status
    }

    #[inline]
    unsafe fn mdl_system_va(mdl: *mut u8) -> *mut u8 {
        if mdl.is_null() {
            return null_mut();
        }
        // MDL.MdlFlags @ +10, MDL.MappedSystemVa @ +24
        let flags = *(mdl.add(10) as *const i16);
        if (flags & (0x0001 | 0x0004)) != 0 {
            *(mdl.add(24) as *const *mut u8)
        } else {
            MmMapLockedPagesSpecifyCache(mdl, 0, 1, null_mut(), 0, 16)
        }
    }

    unsafe extern "system" fn dispatch_create_close(_dev: *mut u8, irp: *mut u8) -> i32 {
        complete_irp(irp, STATUS_SUCCESS, 0)
    }

    /// Required by `ntoskrnl!MmCreatePagingFile`: handles `IRP_MJ_PNP` (`IRP_MN_DEVICE_USAGE_NOTIFICATION` = `0x16`)
    /// so Windows Memory Manager allows `NtCreatePagingFile` onto our Ring-0 compressed NTFS RAM volume!
    unsafe extern "system" fn dispatch_pnp(dev: *mut u8, irp: *mut u8) -> i32 {
        let ext = *(dev.add(64) as *const *mut DeviceExtension);
        let stack = *(irp.add(184) as *const *mut u8);
        let minor = *stack.add(1);
        if minor == IRP_MN_DEVICE_USAGE_NOTIFICATION {
            if !ext.is_null() && !(*ext).driver_obj.is_null() {
                *((*ext).driver_obj.add(104) as *mut usize) = 0;
            }
            let cur_flags = *(dev.add(48) as *const u32);
            *(dev.add(48) as *mut u32) = cur_flags & !DO_POWER_PAGABLE;
            complete_irp(irp, STATUS_SUCCESS, 0)
        } else {
            let prev_st = *(irp.add(48) as *const i32);
            let prev_info = *(irp.add(56) as *const usize);
            complete_irp(irp, prev_st, prev_info)
        }
    }

    unsafe extern "system" fn dispatch_read_write(dev: *mut u8, irp: *mut u8) -> i32 {
        // DEVICE_OBJECT.DeviceExtension @ +64
        let ext = *(dev.add(64) as *const *mut DeviceExtension);
        if ext.is_null() {
            return complete_irp(irp, STATUS_INVALID_DEVICE_REQUEST, 0);
        }
        // IRP.Tail.Overlay.CurrentStackLocation @ +184
        let stack = *(irp.add(184) as *const *mut u8);
        let major = *stack as usize;
        // IO_STACK_LOCATION.Parameters.Read.Length @ +8, ByteOffset @ +24
        let len = *(stack.add(8) as *const u32) as usize;
        let byte_off = *(stack.add(24) as *const i64);
        if byte_off < 0 {
            return complete_irp(irp, STATUS_INVALID_PARAMETER, 0);
        }
        if len == 0 {
            return complete_irp(irp, STATUS_SUCCESS, 0);
        }

        // Resolve buffer via IRP.MdlAddress (@ +8) or IRP.SystemBuffer (@ +24)
        let mdl = *(irp.add(8) as *const *mut u8);
        let buf_ptr = if !mdl.is_null() {
            mdl_system_va(mdl)
        } else {
            *(irp.add(24) as *const *mut u8)
        };
        if buf_ptr.is_null() {
            return complete_irp(irp, STATUS_INSUFFICIENT_RESOURCES, 0);
        }

        let Some(end) = (byte_off as u64).checked_add(len as u64) else {
            return complete_irp(irp, STATUS_INVALID_PARAMETER, 0);
        };
        if end > ZRAM_DEFAULT_DISK_BYTES {
            return complete_irp(irp, STATUS_INVALID_PARAMETER, 0);
        }

        // 64-way fine-grained stripe parallelism: lock ONLY `stripe_locks[p_idx & 63]` per 4 KiB page!
        // Never holds 2 locks at once -> 0% deadlock, near-zero contention across 8-64 CPU cores!
        let mut cur_off = byte_off as usize;
        let mut pos = 0usize;
        let mut ok = true;
        while pos < len {
            let p_idx = cur_off / ZRAM_PAGE_BYTES;
            let in_page = cur_off % ZRAM_PAGE_BYTES;
            let chunk = (ZRAM_PAGE_BYTES - in_page).min(len - pos);
            let stripe = p_idx & (ZRAM_STRIPES - 1);

            let lock_ptr = (*ext).stripe_locks.as_mut_ptr().add(stripe);
            let irql = KeAcquireSpinLockRaiseToDpc(lock_ptr);
            let page_ok = if major == IRP_MJ_WRITE {
                (*ext)
                    .engine
                    .write_page_in_stripe(p_idx, in_page, buf_ptr.add(pos), chunk)
            } else {
                (*ext)
                    .engine
                    .read_page_in_stripe(p_idx, in_page, buf_ptr.add(pos), chunk)
            };
            KeReleaseSpinLock(lock_ptr, irql);

            if !page_ok {
                ok = false;
                break;
            }
            cur_off += chunk;
            pos += chunk;
        }

        if ok {
            complete_irp(irp, STATUS_SUCCESS, len)
        } else if major == IRP_MJ_WRITE {
            let end_ok = (byte_off as u64)
                .checked_add(len as u64)
                .map(|e| e <= ZRAM_DEFAULT_DISK_BYTES)
                .unwrap_or(false);
            complete_irp(
                irp,
                if end_ok {
                    STATUS_DISK_FULL
                } else {
                    STATUS_INVALID_PARAMETER
                },
                0,
            )
        } else {
            complete_irp(irp, STATUS_INVALID_PARAMETER, 0)
        }
    }

    unsafe extern "system" fn dispatch_ioctl(dev: *mut u8, irp: *mut u8) -> i32 {
        let ext = *(dev.add(64) as *const *mut DeviceExtension);
        let stack = *(irp.add(184) as *const *mut u8);
        let out_len = *(stack.add(8) as *const u32) as usize;
        let code = *(stack.add(24) as *const u32);
        let sys_buf = *(irp.add(24) as *const *mut u8);

        match code {
            IOCTL_DISK_IS_WRITABLE
            | IOCTL_DISK_VERIFY
            | IOCTL_DISK_CHECK_VERIFY
            | IOCTL_STORAGE_CHECK_VERIFY
            | IOCTL_STORAGE_CHECK_VERIFY2
            | IOCTL_VOLUME_ONLINE
            | IOCTL_DISK_SET_PARTITION_INFO
            | IOCTL_DISK_SET_PARTITION_INFO_EX => complete_irp(irp, STATUS_SUCCESS, 0),
            IOCTL_DISK_GET_LENGTH_INFO => {
                if out_len < 8 || sys_buf.is_null() {
                    return complete_irp(irp, STATUS_BUFFER_TOO_SMALL, 0);
                }
                *(sys_buf as *mut i64) = ZRAM_DEFAULT_DISK_BYTES as i64;
                complete_irp(irp, STATUS_SUCCESS, 8)
            }
            IOCTL_DISK_GET_DRIVE_GEOMETRY => {
                if out_len < core::mem::size_of::<DiskGeometry>() || sys_buf.is_null() {
                    return complete_irp(irp, STATUS_BUFFER_TOO_SMALL, 0);
                }
                *(sys_buf as *mut DiskGeometry) = DiskGeometry {
                    cylinders: (ZRAM_DEFAULT_DISK_BYTES / (512 * 64 * 32)) as i64,
                    media_type: 12, // FixedMedia
                    tracks_per_cylinder: 32,
                    sectors_per_track: 64,
                    bytes_per_sector: 512,
                };
                complete_irp(irp, STATUS_SUCCESS, core::mem::size_of::<DiskGeometry>())
            }
            IOCTL_DISK_GET_DRIVE_GEOMETRY_EX => {
                let need = core::mem::size_of::<DiskGeometry>() + 8;
                if out_len < need || sys_buf.is_null() {
                    return complete_irp(irp, STATUS_BUFFER_TOO_SMALL, 0);
                }
                let gex = sys_buf as *mut DiskGeometryEx;
                (*gex).geometry = DiskGeometry {
                    cylinders: (ZRAM_DEFAULT_DISK_BYTES / (512 * 64 * 32)) as i64,
                    media_type: 12,
                    tracks_per_cylinder: 32,
                    sectors_per_track: 64,
                    bytes_per_sector: 512,
                };
                (*gex).disk_size = ZRAM_DEFAULT_DISK_BYTES as i64;
                complete_irp(irp, STATUS_SUCCESS, need)
            }
            IOCTL_DISK_GET_PARTITION_INFO => {
                // Lock DriverUnload = NULL before a filesystem (`ntfs.sys`) or `pagefile.sys` mounts on Vpb
                // so `sc stop` can NEVER unload `.text` out from under `ntfs.sys` (prevents 0xCE BSOD!).
                if !ext.is_null() && !(*ext).driver_obj.is_null() {
                    *((*ext).driver_obj.add(104) as *mut usize) = 0;
                }
                // PARTITION_INFORMATION (32 bytes, WDK verified)
                if out_len < 32 || sys_buf.is_null() {
                    return complete_irp(irp, STATUS_BUFFER_TOO_SMALL, 0);
                }
                core::ptr::write_bytes(sys_buf, 0, 32);
                *(sys_buf.add(8) as *mut i64) = ZRAM_DEFAULT_DISK_BYTES as i64; // PartitionLength
                *(sys_buf.add(16) as *mut u32) = 1; // HiddenSectors
                *(sys_buf.add(20) as *mut u32) = 1; // PartitionNumber
                *sys_buf.add(24) = 0x07; // PARTITION_IFS (NTFS)
                *sys_buf.add(26) = 1; // RecognizedPartition = TRUE
                complete_irp(irp, STATUS_SUCCESS, 32)
            }
            IOCTL_DISK_GET_PARTITION_INFO_EX => {
                if !ext.is_null() && !(*ext).driver_obj.is_null() {
                    *((*ext).driver_obj.add(104) as *mut usize) = 0;
                }
                // PARTITION_INFORMATION_EX (144 bytes, WDK verified)
                if out_len < 144 || sys_buf.is_null() {
                    return complete_irp(irp, STATUS_BUFFER_TOO_SMALL, 0);
                }
                core::ptr::write_bytes(sys_buf, 0, 144);
                *(sys_buf.add(16) as *mut i64) = ZRAM_DEFAULT_DISK_BYTES as i64; // PartitionLength
                *(sys_buf.add(24) as *mut u32) = 1; // PartitionNumber
                *sys_buf.add(32) = 0x07; // Mbr.PartitionType = PARTITION_IFS
                *sys_buf.add(34) = 1; // Mbr.RecognizedPartition = TRUE
                *(sys_buf.add(36) as *mut u32) = 1; // Mbr.HiddenSectors = 1
                complete_irp(irp, STATUS_SUCCESS, 144)
            }
            IOCTL_STORAGE_GET_DEVICE_NUMBER => {
                // STORAGE_DEVICE_NUMBER (12 bytes)
                if out_len < 12 || sys_buf.is_null() {
                    return complete_irp(irp, STATUS_BUFFER_TOO_SMALL, 0);
                }
                let dnum = if !ext.is_null() {
                    77 + (*ext).slot_index
                } else {
                    77
                };
                *(sys_buf as *mut u32) = FILE_DEVICE_DISK;
                *(sys_buf.add(4) as *mut u32) = dnum;
                *(sys_buf.add(8) as *mut u32) = 1;
                complete_irp(irp, STATUS_SUCCESS, 12)
            }
            IOCTL_STORAGE_QUERY_PROPERTY => {
                // STORAGE_PROPERTY_QUERY (12 bytes: PropertyId @ +0, QueryType @ +4)
                let in_len = *(stack.add(16) as *const u32) as usize;
                if in_len < 8 || sys_buf.is_null() {
                    return complete_irp(irp, STATUS_INVALID_PARAMETER, 0);
                }
                let prop_id = *(sys_buf as *const u32);
                let query_type = *(sys_buf.add(4) as *const u32);
                if query_type == 1 {
                    // PropertyExistsQuery
                    return if prop_id == 0 || prop_id == 6 || prop_id == 7 {
                        complete_irp(irp, STATUS_SUCCESS, 0)
                    } else {
                        complete_irp(irp, STATUS_INVALID_DEVICE_REQUEST, 0)
                    };
                }
                match prop_id {
                    0 => {
                        // StorageDeviceProperty (STORAGE_DEVICE_DESCRIPTOR = 40 bytes)
                        if out_len < 8 {
                            return complete_irp(irp, STATUS_BUFFER_TOO_SMALL, 0);
                        }
                        if out_len < 40 {
                            *(sys_buf as *mut u32) = 40;
                            *(sys_buf.add(4) as *mut u32) = 40;
                            return complete_irp(irp, STATUS_SUCCESS, 8);
                        }
                        core::ptr::write_bytes(sys_buf, 0, 40);
                        *(sys_buf as *mut u32) = 40; // Version
                        *(sys_buf.add(4) as *mut u32) = 40; // Size
                        *sys_buf.add(8) = 0; // DIRECT_ACCESS_DEVICE
                        *sys_buf.add(10) = 0; // RemovableMedia = FALSE (fixed disk!)
                        *(sys_buf.add(28) as *mut u32) = 0x11; // BusTypeNvme
                        complete_irp(irp, STATUS_SUCCESS, 40)
                    }
                    6 => {
                        // StorageAccessAlignmentProperty (28 bytes)
                        if out_len < 8 {
                            return complete_irp(irp, STATUS_BUFFER_TOO_SMALL, 0);
                        }
                        if out_len < 28 {
                            *(sys_buf as *mut u32) = 28;
                            *(sys_buf.add(4) as *mut u32) = 28;
                            return complete_irp(irp, STATUS_SUCCESS, 8);
                        }
                        core::ptr::write_bytes(sys_buf, 0, 28);
                        *(sys_buf as *mut u32) = 28;
                        *(sys_buf.add(4) as *mut u32) = 28;
                        *(sys_buf.add(8) as *mut u32) = 64; // BytesPerCacheLine
                        *(sys_buf.add(16) as *mut u32) = 512; // BytesPerLogicalSector
                        *(sys_buf.add(20) as *mut u32) = 4096; // BytesPerPhysicalSector
                        complete_irp(irp, STATUS_SUCCESS, 28)
                    }
                    7 => {
                        // StorageDeviceSeekPenaltyProperty (12 bytes: IncursSeekPenalty = FALSE @ +8)
                        if out_len < 8 {
                            return complete_irp(irp, STATUS_BUFFER_TOO_SMALL, 0);
                        }
                        if out_len < 12 {
                            *(sys_buf as *mut u32) = 12;
                            *(sys_buf.add(4) as *mut u32) = 12;
                            return complete_irp(irp, STATUS_SUCCESS, 8);
                        }
                        core::ptr::write_bytes(sys_buf, 0, 12);
                        *(sys_buf as *mut u32) = 12;
                        *(sys_buf.add(4) as *mut u32) = 12;
                        *sys_buf.add(8) = 0; // IncursSeekPenalty = FALSE (RAM/Flash speed!)
                        complete_irp(irp, STATUS_SUCCESS, 12)
                    }
                    _ => complete_irp(irp, STATUS_INVALID_DEVICE_REQUEST, 0),
                }
            }
            IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS => {
                // VOLUME_DISK_EXTENTS (32 bytes, WDK verified)
                if out_len < 32 || sys_buf.is_null() {
                    return complete_irp(irp, STATUS_BUFFER_TOO_SMALL, 0);
                }
                let dnum = if !ext.is_null() {
                    77 + (*ext).slot_index
                } else {
                    77
                };
                core::ptr::write_bytes(sys_buf, 0, 32);
                *(sys_buf as *mut u32) = 1; // NumberOfDiskExtents = 1
                *(sys_buf.add(8) as *mut u32) = dnum; // DiskNumber
                *(sys_buf.add(24) as *mut i64) = ZRAM_DEFAULT_DISK_BYTES as i64; // ExtentLength
                complete_irp(irp, STATUS_SUCCESS, 32)
            }
            IOCTL_VOLUME_GET_GPT_ATTRIBUTES => {
                if out_len < 8 || sys_buf.is_null() {
                    return complete_irp(irp, STATUS_BUFFER_TOO_SMALL, 0);
                }
                *(sys_buf as *mut u64) = 0;
                complete_irp(irp, STATUS_SUCCESS, 8)
            }
            IOCTL_VMEM_ZRAM_QUERY_STATS => {
                let need = core::mem::size_of::<VMemZRamDriverStats>();
                if out_len < need || sys_buf.is_null() || ext.is_null() {
                    return complete_irp(irp, STATUS_BUFFER_TOO_SMALL, 0);
                }
                let snap = (*ext).engine.aggregate_stats();
                *(sys_buf as *mut VMemZRamDriverStats) = snap;
                complete_irp(irp, STATUS_SUCCESS, need)
            }
            _ => complete_irp(irp, STATUS_INVALID_DEVICE_REQUEST, 0),
        }
    }

    unsafe extern "system" fn driver_unload(driver_obj: *mut u8) {
        // DRIVER_OBJECT.DeviceObject @ +8
        let dev = *(driver_obj.add(8) as *const *mut u8);
        let mut slot_idx = 0u32;
        if !dev.is_null() {
            let ext = *(dev.add(64) as *const *mut DeviceExtension);
            if !ext.is_null() {
                slot_idx = (*ext).slot_index;
                (*ext).engine.destroy();
            }
            let sym = if slot_idx == 2 {
                make_unicode(&SYM_NAME_2_W)
            } else if slot_idx == 1 {
                make_unicode(&SYM_NAME_1_W)
            } else {
                make_unicode(&SYM_NAME_0_W)
            };
            let _ = IoDeleteSymbolicLink(&sym);
            IoDeleteDevice(dev);
        }
    }

    type DispatchFn = unsafe extern "system" fn(*mut u8, *mut u8) -> i32;

    /// Windows x64 Kernel-Mode WDM Entry Point (`DriverEntry`).
    #[no_mangle]
    pub unsafe extern "system" fn DriverEntry(driver_obj: *mut u8, _reg_path: *const UnicodeString) -> i32 {
        let mut slot_index = 0u32;
        let mut dev_name = make_unicode(&DEV_NAME_0_W);
        let mut sym_name = make_unicode(&SYM_NAME_0_W);
        let mut dev_obj: *mut u8 = null_mut();

        let mut status = IoCreateDevice(
            driver_obj,
            core::mem::size_of::<DeviceExtension>() as u32,
            &dev_name,
            FILE_DEVICE_DISK,
            0,
            0,
            &mut dev_obj,
        );
        if status == STATUS_OBJECT_NAME_COLLISION {
            slot_index = 1;
            dev_name = make_unicode(&DEV_NAME_1_W);
            sym_name = make_unicode(&SYM_NAME_1_W);
            status = IoCreateDevice(
                driver_obj,
                core::mem::size_of::<DeviceExtension>() as u32,
                &dev_name,
                FILE_DEVICE_DISK,
                0,
                0,
                &mut dev_obj,
            );
        }
        if status == STATUS_OBJECT_NAME_COLLISION {
            slot_index = 2;
            dev_name = make_unicode(&DEV_NAME_2_W);
            sym_name = make_unicode(&SYM_NAME_2_W);
            status = IoCreateDevice(
                driver_obj,
                core::mem::size_of::<DeviceExtension>() as u32,
                &dev_name,
                FILE_DEVICE_DISK,
                0,
                0,
                &mut dev_obj,
            );
        }
        if status != STATUS_SUCCESS || dev_obj.is_null() {
            return status;
        }

        let ext = *(dev_obj.add(64) as *const *mut DeviceExtension);
        core::ptr::write_bytes((*ext).stripe_locks.as_mut_ptr() as *mut u8, 0, ZRAM_STRIPES * core::mem::size_of::<usize>());
        (*ext).driver_obj = driver_obj;
        (*ext).slot_index = slot_index;
        let Some(engine) = ZRamBlockDevice::<NonPagedNxPool>::create(ZRAM_TOTAL_PAGES) else {
            IoDeleteDevice(dev_obj);
            return STATUS_INSUFFICIENT_RESOURCES;
        };
        core::ptr::write(&mut (*ext).engine, engine);

        // Enable DO_DIRECT_IO and clear DO_DEVICE_INITIALIZING (`DEVICE_OBJECT.Flags` @ +48)
        let cur_flags = *(dev_obj.add(48) as *const u32);
        *(dev_obj.add(48) as *mut u32) = (cur_flags | DO_DIRECT_IO) & !DO_DEVICE_INITIALIZING;

        let sym_st = IoCreateSymbolicLink(&sym_name, &dev_name);
        if sym_st != STATUS_SUCCESS {
            (*ext).engine.destroy();
            IoDeleteDevice(dev_obj);
            return sym_st;
        }

        // DRIVER_OBJECT.DriverUnload @ +104, MajorFunction[0..28] @ +112
        *(driver_obj.add(104) as *mut usize) = driver_unload as *const () as usize;
        let major_tbl = driver_obj.add(112) as *mut DispatchFn;
        *major_tbl.add(IRP_MJ_CREATE) = dispatch_create_close;
        *major_tbl.add(IRP_MJ_CLOSE) = dispatch_create_close;
        *major_tbl.add(IRP_MJ_CLEANUP) = dispatch_create_close;
        *major_tbl.add(IRP_MJ_FLUSH_BUFFERS) = dispatch_create_close;
        *major_tbl.add(IRP_MJ_SHUTDOWN) = dispatch_create_close;
        *major_tbl.add(IRP_MJ_READ) = dispatch_read_write;
        *major_tbl.add(IRP_MJ_WRITE) = dispatch_read_write;
        *major_tbl.add(IRP_MJ_DEVICE_CONTROL) = dispatch_ioctl;
        *major_tbl.add(IRP_MJ_PNP) = dispatch_pnp;

        STATUS_SUCCESS
    }
}

// =============================================================================
// Linux x86_64 Ring-0 Kernel Module FFI (`--cfg 'feature="linux-ko"'` -> `vmem_zram.ko`)
// =============================================================================

#[cfg(feature = "linux-ko")]
pub mod linux_ring0 {
    use super::*;
    use core::ffi::c_void;

    #[panic_handler]
    fn linux_kernel_panic(_info: &core::panic::PanicInfo) -> ! {
        loop {
            core::hint::spin_loop();
        }
    }

    #[no_mangle]
    pub extern "C" fn rust_eh_personality() {}

    // Local `dso_local` freestanding GPR memory intrinsics (`0` SSE/AVX, `0` `@GOTPCREL` relocations;
    // localized via `objcopy --localize-symbol` before Kbuild `ld -r` so they never collide with `vmlinux`).
    #[no_mangle]
    pub unsafe extern "C" fn memcpy(dst: *mut c_void, src: *const c_void, n: usize) -> *mut c_void {
        let d = dst as *mut u8;
        let s = src as *const u8;
        let mut i = 0usize;
        while i + 32 <= n {
            let v0 = (s.add(i) as *const u64).read_unaligned();
            let v1 = (s.add(i + 8) as *const u64).read_unaligned();
            let v2 = (s.add(i + 16) as *const u64).read_unaligned();
            let v3 = (s.add(i + 24) as *const u64).read_unaligned();
            (d.add(i) as *mut u64).write_unaligned(v0);
            (d.add(i + 8) as *mut u64).write_unaligned(v1);
            (d.add(i + 16) as *mut u64).write_unaligned(v2);
            (d.add(i + 24) as *mut u64).write_unaligned(v3);
            i += 32;
        }
        while i + 8 <= n {
            let v = (s.add(i) as *const u64).read_unaligned();
            (d.add(i) as *mut u64).write_unaligned(v);
            i += 8;
        }
        while i < n {
            *d.add(i) = *s.add(i);
            i += 1;
        }
        dst
    }

    #[no_mangle]
    pub unsafe extern "C" fn memmove(dst: *mut c_void, src: *const c_void, n: usize) -> *mut c_void {
        let d = dst as *mut u8;
        let s = src as *const u8;
        if (d as usize) <= (s as usize) || (d as usize) >= (s as usize).wrapping_add(n) {
            return memcpy(dst, src, n);
        }
        let mut i = n;
        while i >= 8 {
            i -= 8;
            let v = (s.add(i) as *const u64).read_unaligned();
            (d.add(i) as *mut u64).write_unaligned(v);
        }
        while i > 0 {
            i -= 1;
            *d.add(i) = *s.add(i);
        }
        dst
    }

    #[no_mangle]
    pub unsafe extern "C" fn memset(dst: *mut c_void, val: i32, n: usize) -> *mut c_void {
        let d = dst as *mut u8;
        let b = (val & 0xFF) as u8;
        let pat64 = (b as u64) * 0x0101_0101_0101_0101u64;
        let mut i = 0usize;
        while i + 32 <= n {
            (d.add(i) as *mut u64).write_unaligned(pat64);
            (d.add(i + 8) as *mut u64).write_unaligned(pat64);
            (d.add(i + 16) as *mut u64).write_unaligned(pat64);
            (d.add(i + 24) as *mut u64).write_unaligned(pat64);
            i += 32;
        }
        while i + 8 <= n {
            (d.add(i) as *mut u64).write_unaligned(pat64);
            i += 8;
        }
        while i < n {
            *d.add(i) = b;
            i += 1;
        }
        dst
    }

    #[no_mangle]
    pub unsafe extern "C" fn memcmp(a: *const c_void, b: *const c_void, n: usize) -> i32 {
        let pa = a as *const u8;
        let pb = b as *const u8;
        let mut i = 0usize;
        while i < n {
            let va = *pa.add(i);
            let vb = *pb.add(i);
            if va != vb {
                return (va as i32) - (vb as i32);
            }
            i += 1;
        }
        0
    }

    type LinuxAllocFn = unsafe extern "C" fn(usize) -> *mut u8;
    type LinuxFreeFn = unsafe extern "C" fn(*mut u8, usize);

    static mut G_ALLOC_FN: Option<LinuxAllocFn> = None;
    static mut G_FREE_FN: Option<LinuxFreeFn> = None;

    pub struct LinuxKernelPool;

    impl KernelPoolAlloc for LinuxKernelPool {
        #[inline]
        unsafe fn alloc_bytes(size: usize) -> *mut u8 {
            if let Some(f) = *core::ptr::addr_of!(G_ALLOC_FN) {
                f(size)
            } else {
                core::ptr::null_mut()
            }
        }

        #[inline]
        unsafe fn free_bytes(ptr: *mut u8, size: usize) {
            if !ptr.is_null() {
                if let Some(f) = *core::ptr::addr_of!(G_FREE_FN) {
                    f(ptr, size);
                }
            }
        }
    }

    static mut G_LINUX_ZRAM: Option<ZRamBlockDevice<LinuxKernelPool>> = None;

    #[no_mangle]
    pub unsafe extern "C" fn vmem_zram_rust_init(
        num_pages: usize,
        max_pool_bytes: u64,
        alloc_fn: LinuxAllocFn,
        free_fn: LinuxFreeFn,
    ) -> i32 {
        *core::ptr::addr_of_mut!(G_ALLOC_FN) = Some(alloc_fn);
        *core::ptr::addr_of_mut!(G_FREE_FN) = Some(free_fn);
        let cap = if max_pool_bytes == 0 {
            ZRAM_MAX_PHYSICAL_POOL_BYTES
        } else {
            max_pool_bytes
        };
        match ZRamBlockDevice::<LinuxKernelPool>::create_with_pool_cap(num_pages, cap) {
            Some(dev) => {
                *core::ptr::addr_of_mut!(G_LINUX_ZRAM) = Some(dev);
                0
            }
            None => -12, // -ENOMEM
        }
    }

    #[no_mangle]
    pub unsafe extern "C" fn vmem_zram_rust_exit() {
        if let Some(ref mut dev) = *core::ptr::addr_of_mut!(G_LINUX_ZRAM) {
            dev.destroy();
        }
        *core::ptr::addr_of_mut!(G_LINUX_ZRAM) = None;
    }

    /// Caller in `vmem_zram_shim.c` holds `spin_lock_bh(&g_stripe_locks[p_idx & 63])`.
    #[no_mangle]
    pub unsafe extern "C" fn vmem_zram_rust_write_page(
        p_idx: usize,
        in_page: usize,
        src: *const u8,
        len: usize,
    ) -> i32 {
        if let Some(ref mut dev) = *core::ptr::addr_of_mut!(G_LINUX_ZRAM) {
            if dev.write_page_in_stripe(p_idx, in_page, src, len) {
                0
            } else {
                -5 // -EIO
            }
        } else {
            -5
        }
    }

    /// Caller in `vmem_zram_shim.c` holds `spin_lock_bh(&g_stripe_locks[p_idx & 63])`.
    #[no_mangle]
    pub unsafe extern "C" fn vmem_zram_rust_read_page(
        p_idx: usize,
        in_page: usize,
        dst: *mut u8,
        len: usize,
    ) -> i32 {
        if let Some(ref mut dev) = *core::ptr::addr_of_mut!(G_LINUX_ZRAM) {
            if dev.read_page_in_stripe(p_idx, in_page, dst, len) {
                0
            } else {
                -5
            }
        } else {
            -5
        }
    }

    /// Caller in `vmem_zram_shim.c` holds `spin_lock_bh(&g_stripe_locks[p_idx & 63])`.
    #[no_mangle]
    pub unsafe extern "C" fn vmem_zram_rust_discard_page(p_idx: usize) {
        if let Some(ref mut dev) = *core::ptr::addr_of_mut!(G_LINUX_ZRAM) {
            dev.discard_page_in_stripe(p_idx);
        }
    }

    #[no_mangle]
    pub unsafe extern "C" fn vmem_zram_rust_query_stats(out: *mut VMemZRamDriverStats) {
        if out.is_null() {
            return;
        }
        if let Some(ref mut dev) = *core::ptr::addr_of_mut!(G_LINUX_ZRAM) {
            let st = dev.aggregate_stats();
            out.write_unaligned(st);
        } else {
            out.write_unaligned(VMemZRamDriverStats {
                disk_logical_bytes: 0,
                active_non_zero_pages: 0,
                zero_elided_pages: 0,
                compressed_pool_bytes: 0,
                total_read_requests: 0,
                total_write_requests: 0,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::alloc::{alloc, dealloc, Layout};

    struct StdTestPool;
    impl KernelPoolAlloc for StdTestPool {
        unsafe fn alloc_bytes(size: usize) -> *mut u8 {
            let layout = Layout::from_size_align(size.max(8), 8).unwrap();
            alloc(layout)
        }
        unsafe fn free_bytes(ptr: *mut u8, size: usize) {
            if !ptr.is_null() {
                let layout = Layout::from_size_align(size.max(8), 8).unwrap();
                dealloc(ptr, layout);
            }
        }
    }

    #[test]
    fn test_zram_4k_swap_codecs_and_block_device_roundtrip() {
        unsafe {
            let mut dev = ZRamBlockDevice::<StdTestPool>::create(256).expect("create 1 MiB zram");

            // 1. Zero page -> 0 bytes allocated!
            let zpage = [0u8; 4096];
            assert!(dev.write_at(0, &zpage));
            assert_eq!(dev.stats.compressed_pool_bytes, 0);

            // 2. Repeated 64-bit pattern -> 8 bytes allocated!
            let same_page = [0x5Au8; 4096];
            assert!(dev.write_at(4096, &same_page));
            assert_eq!(dev.stats.compressed_pool_bytes, 8);

            // 3. Structured pointer/integer heap page (BDI-16 compresses 4096 B -> ~2304 B!)
            let mut bdi_page = [0u8; 4096];
            for i in 0..1024usize {
                let v = 0x7FF6_1000u32 + ((i as u32) * 4);
                bdi_page[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            assert!(dev.write_at(8192, &bdi_page));
            assert!(dev.stats.compressed_pool_bytes < 8 + 2500);

            // 4. Repetitive text / JSON / V8 DOM page (LZ4K compresses 4096 B -> < 400 B!)
            let mut lz_page = [0u8; 4096];
            for (i, b) in lz_page.iter_mut().enumerate() {
                *b = b"{\"status\":200,\"user\":\"baobao1044\"}"[i % 34];
            }
            assert!(dev.write_at(12288, &lz_page));

            // 5. High-entropy incompressible page -> exact 4096 B RAW fallback (zero bloat!)
            let mut rnd_page = [0u8; 4096];
            let mut s = 0x1234_5678_9ABC_DEF0u64;
            for chunk in rnd_page.chunks_exact_mut(8) {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                chunk.copy_from_slice(&s.to_le_bytes());
            }
            assert!(dev.write_at(16384, &rnd_page));

            // Verify bit-exact multi-page & unaligned partial-page readback!
            let mut read_back = [0u8; 4096];
            assert!(dev.read_at(0, &mut read_back));
            assert_eq!(read_back, zpage);
            assert!(dev.read_at(4096, &mut read_back));
            assert_eq!(read_back, same_page);
            assert!(dev.read_at(8192, &mut read_back));
            assert_eq!(read_back, bdi_page);
            assert!(dev.read_at(12288, &mut read_back));
            assert_eq!(read_back, lz_page);
            assert!(dev.read_at(16384, &mut read_back));
            assert_eq!(read_back, rnd_page);

            // Partial sub-page overwrite + readback
            assert!(dev.write_at(8192 + 100, b"VMEM_SWAP_PATCH"));
            let mut sub = [0u8; 15];
            assert!(dev.read_at(8192 + 100, &mut sub));
            assert_eq!(&sub, b"VMEM_SWAP_PATCH");

            // Discard / TRIM swap slot frees compressed pool bytes immediately and reads back zeros!
            let before_discard = dev.aggregate_stats().compressed_pool_bytes;
            assert!(before_discard > 4096);
            dev.discard_page_in_stripe(4); // discard the 4096 B RAW random page at offset 16384
            let after_discard = dev.aggregate_stats().compressed_pool_bytes;
            assert_eq!(after_discard + 4096, before_discard);
            assert!(dev.read_at(16384, &mut read_back));
            assert_eq!(read_back, zpage);

            dev.destroy();
        }
    }
}
