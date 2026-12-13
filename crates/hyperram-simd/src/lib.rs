// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! HyperRAM Layer 1 (`hyperram_simd`): In-Register AVX2 Memory Bandwidth Acceleration.
//!
//! Pure `std` Rust (`edition = "2021"`, zero external dependencies) targeting x86-64 AVX2
//! (e.g., Intel Core i5-8250U, no AVX-512) with runtime `std::is_x86_feature_detected!("avx2")`
//! dispatch and 100% bit-identical scalar fallbacks.
//!
//! Exports:
//! 1. [`SimdForArray`] + [`raw_avx2_sum_u64`] + [`raw_avx2_count_ge`]:
//!    256-element Frame-of-Reference + 8-lane SIMD-BitPacking (`bit_width 0..=32`) with in-register
//!    YMM unpacking & accumulation (`sum_u64`, `dot_i64`, `count_ge`, `get`, `to_vec`).
//! 2. [`BytePlanePage`]:
//!    4096-byte SIMD Byte-Plane Transposition (`1024 x u32` -> `4 x 1024B` planes) with
//!    Zero/Constant-Plane Elision (`0` payload bytes per constant plane) and O(1) `read_u32`.
//! 3. [`is_zero_page`], [`pages_equal`], [`fast_page_hash64`]:
//!    AVX2 4 KB page inspection and bit-identical 16-lane SIMD hashing primitives.

pub mod bdi_simd;
pub mod byte_plane;
pub mod for_pack;
pub mod for_slope;
pub mod page_ops;

pub use bdi_simd::{
    bdi_decode_line, bdi_decode_page_fast, bdi_encode_line, bdi_encode_page_fast,
    bdi_nonzero_mask8, bdi_read_u64_line, BdiSimdMode, BDI_DIR_BYTES, BDI_LINES_PER_PAGE,
    BDI_LINE_BYTES, BDI_PAGE_BYTES,
};
pub use byte_plane::BytePlanePage;
pub use for_pack::{raw_avx2_count_ge, raw_avx2_sum_u64, SimdForArray};
pub use for_slope::{ForSlopeBlockMeta, SimdForSlopeArray};
pub use page_ops::{fast_page_hash64, is_zero_page, pages_equal};

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

static FORCE_NO_AVX2: AtomicBool = AtomicBool::new(false);
static ENV_NO_AVX2: OnceLock<bool> = OnceLock::new();

#[inline]
fn env_disables_avx2() -> bool {
    *ENV_NO_AVX2.get_or_init(|| {
        std::env::var("VMEM_NO_AVX2")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
    })
}

/// Forces the runtime SIMD dispatcher into non-AVX2 compatibility mode (`SSE2 128-bit` / `Scalar`),
/// enabling deterministic testing of non-AVX2 CPUs on any host and user-selectable compatibility mode.
#[inline]
pub fn set_force_no_avx2(disable_avx2: bool) {
    FORCE_NO_AVX2.store(disable_avx2, Ordering::Release);
}

#[inline]
pub fn is_force_no_avx2() -> bool {
    FORCE_NO_AVX2.load(Ordering::Acquire) || env_disables_avx2()
}

/// Returns `true` iff the CPU supports `AVX2` AND non-AVX2 compatibility mode is not active.
#[inline]
pub fn simd_avx2_enabled() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        !is_force_no_avx2() && std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

/// Returns `true` iff the CPU supports 128-bit `SSE2` (baseline on all 64-bit `x86_64` processors).
#[inline]
pub fn simd_sse2_enabled() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        true
    }
    #[cfg(target_arch = "x86")]
    {
        std::is_x86_feature_detected!("sse2")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

/// Human-readable active SIMD instruction set tier (`"AVX2 (256-bit)"`, `"SSE2 (128-bit)"`, or `"Scalar (64-bit)"`).
#[inline]
pub fn active_simd_isa_label() -> &'static str {
    if simd_avx2_enabled() {
        "AVX2 (256-bit)"
    } else if simd_sse2_enabled() {
        "SSE2 (128-bit)"
    } else {
        "Scalar (64-bit)"
    }
}

#[cfg(test)]
mod tests;
