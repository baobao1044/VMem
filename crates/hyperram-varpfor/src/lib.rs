// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! HyperRAM v3 (`hyperram_varpfor`): Adaptive Variable-Width Patched Frame-of-Reference (`VarWidthPforColumn`).
//!
//! Pure `std` Rust (`edition = "2021"`, empty `[dependencies]`, zero crates.io dependencies)
//! targeting x86-64 AVX2 (Intel Core i5-8250U, no AVX-512) with runtime
//! `std::is_x86_feature_detected!("avx2")` dispatch and 100% bit-exact scalar fallbacks.
//!
//! ### Conquering `Dist C` (Skewed Narrow Core + 0.5% 32-Bit Outliers)
//! `SplitPlanePfor` uses a fixed `8+4`-bit split-plane footprint (`1.50 B/elem` + header/patches,
//! ~`2.5x` compression), wasting DRAM bandwidth whenever blocks have `< 12-bit` dynamic range.
//! [`VarWidthPforColumn`] evaluates `b in {0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 32}` per
//! 1024-tuple block via:
//! $$b^* = \arg\min_b \big(\text{packed\_bytes}(b) + \text{exception\_patch\_bytes}(b) + \text{alu\_cost\_bias}(b)\big)$$
//! and dispatches hybrid compressed-domain AVX2 kernels:
//! - `b* == 0`: `Constant` (`0` payload bytes; O(1) `sum_u64`, `count_ge`, `count_between`).
//! - `b* in {1, 2, 4, 8}`: Sub-byte / Byte homomorphic `_mm256_sad_epu8` (`vpsadbw`) &
//!   `_mm256_shuffle_epi8` (`vpshufb`) nibble/crumb LUTs (zero 32-bit reconstruction).
//! - `b* in {3, 5, 6, 7, 10, 12, 16, 32}`: 8-lane transposed SIMD bit-packing
//!   (`_mm256_srli_epi32` / `_mm256_srl_epi32`, zero cross-lane permutes) + saturated-sentinel
//!   sparse additive `(u16_idx, u32_extra_delta)` outlier patching.

pub mod kernels;
pub mod pool;
pub mod varpfor;

pub use kernels::{
    alu_cost_bias, max_packed_value, packed_block_bytes, select_optimal_width, CANDIDATE_WIDTHS,
    VARPFOR_BLOCK_LEN,
};
pub use pool::{global_pool, SpinParkPool, MAX_POOL_THREADS};
pub use varpfor::{BlockMaskKind, SlopeBlockMeta, VarPforBlockMeta, VarWidthPforColumn};

#[cfg(test)]
mod tests;
