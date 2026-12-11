// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! HyperRAM v2 (`hyperram_competitors`): Research & Native Narrow-Type Competitors.
//!
//! Pure `std` Rust (`edition = "2021"`, zero external dependencies) targeting x86-64 AVX2
//! (Intel Core i5-8250U, no AVX-512) with runtime `std::is_x86_feature_detected!("avx2")`
//! dispatch and 100% bit-exact scalar fallbacks.
//!
//! Exports:
//! 1. [`NativeU8Column`], [`NativeU16Column`], [`NativeU32Column`]:
//!    Hardware-optimal narrow integer arrays (`Vec<u8> + base_offset`, `Vec<u16> + base_offset`,
//!    `Vec<u32>`) accelerated with AVX2 `vpsadbw`, unsigned `vpmaxub`/`vpmaxuw`/`vpmaxud`, and
//!    branchless vector accumulators.
//! 2. [`FastLanes1024`] + [`FastLanesBlockMeta`]:
//!    VLDB '23 (Afroozeh & Boncz) unified transposed 1024-tuple 8-lane SIMD bit-packing
//!    (`bit_width 0..=32`, element `8*t + lane` in `lane`) + cost-optimal PFOR sparse exceptions,
//!    executing in-register AVX2 `sum_u64` and `count_ge` with ZERO cross-lane permutes.
//! 3. [`VortexCascadeColumn`] + [`CascadeEncodingCounts`] + [`CascadeNode`]:
//!    Vortex-inspired per-1024-chunk adaptive cascading encoding tree choosing among
//!    `ConstantRun`, `RunEndEncoded (REE)`, `Dict8 + BitPackCodes`, and `FoR + BitPack + SparsePatches`,
//!    executing `sum_u64` and `count_ge` directly on compressed chunk nodes.

pub mod fastlanes;
pub mod native_narrow;
pub mod vortex_cascade;

pub use fastlanes::{FastLanes1024, FastLanesBlockMeta, FL_BLOCK_LEN};
pub use native_narrow::{NativeU16Column, NativeU32Column, NativeU8Column};
pub use vortex_cascade::{CascadeEncodingCounts, CascadeNode, VortexCascadeColumn};

#[cfg(test)]
mod tests;
