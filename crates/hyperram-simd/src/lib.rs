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

#[cfg(test)]
mod tests;
