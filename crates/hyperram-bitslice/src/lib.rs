// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! HyperRAM v2 (`hyperram_bitslice`): BitWeaving-V / Bit-Sliced Index (`BsiColumn`).
//!
//! Pure `std` Rust (`edition = "2021"`, zero external dependencies) targeting x86-64 AVX2
//! (Intel Core i5-8250U, no AVX-512) with runtime feature detection and 100% bit-exact
//! scalar fallbacks.
//!
//! ### Core Technique
//! Divides a `u32` column into 256-tuple Frame-of-Reference blocks (`x_i = base + delta_i`,
//! `bit_width k in 0..=24`, supporting up to `32` for arbitrary full-range `u32` inputs).
//! Every bit-plane `b in 0..k` of a 256-tuple block is stored MSB-first as a 32-byte aligned
//! `256-bit` bitmap ([`BitPlane256`] = 1 AVX2 `__m256i` register):
//! - **Decompression-Free `sum_u64`**: Evaluates $\sum (B + \delta_i) = n B + \sum_b 2^b \text{popcnt}(\text{plane}_b)$
//!   directly via hardware `POPCNT` / Harley-Seal Carry-Save Adder (CSA) with zero per-element unpacking.
//! - **Decompression-Free Predicate Evaluation (`count_ge`, `count_between`, `filter_ge_bitmap`)**:
//!   Evaluates 256 tuples in parallel per AVX2 instruction from MSB `b = k - 1` down to `0`,
//!   exiting early as soon as the `undecided` mask is all-zeros (`_mm256_testz_si256(u, u) == 1`)
//!   or remaining threshold bits are trivially satisfied, skipping trailing lower bit-planes in DRAM.

pub mod bsi;

pub use bsi::{
    harley_seal_popcnt_planes, raw_avx2_count_between, raw_avx2_count_ge, raw_avx2_sum_u64,
    BitPlane256, BsiBlockMeta, BsiColumn, BsiScanStats,
};

#[cfg(test)]
mod tests;
