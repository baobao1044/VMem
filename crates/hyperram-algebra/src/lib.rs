// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! HyperRAM v2 (`hyperram_algebra`): Decompression-Free Compressed-Domain Algebra.
//!
//! Pure `std` Rust (`edition = "2021"`, zero external dependencies) targeting x86-64 AVX2
//! (Intel Core i5-8250U, no AVX-512) with runtime `std::is_x86_feature_detected!("avx2")`
//! dispatch and 100% bit-exact scalar fallbacks.
//!
//! Exports:
//! 1. [`SplitPlanePfor`] + [`SplitBlockMeta`] + [`PlanePruneStats`]:
//!    256-tuple Patched Frame-of-Reference decomposed into physically separated contiguous
//!    4-bit `high_nibbles` (128 B/block) and 8-bit `low_bytes` (256 B/block) allocations plus
//!    sparse additive patches (`x_i = base + 256 * H_i + L_i + extra_delta_i`), supporting:
//!    - Homomorphic `sum_u64` via AVX2 `vpsadbw` (zero `u32` reconstruction, skipping `high_nibbles`
//!      completely on `all_high_zero` blocks).
//!    - High-plane-pruning `count_ge` and `count_between` (scanning only 128 B `high_nibbles`
//!      and touching `low_bytes` strictly on boundary blocks/vectors where `H_i == T_H`).
//!    - Homomorphic `dot_i8` via saturation-free AVX2 `vpmaddubsw` (`_mm256_maddubs_epi16`).
//! 2. [`QuantizedVectorStore`] + [`QuantMode`] + [`Fp32VectorStore`] + [`Int8VectorStore`]:
//!    Decompression-free `4-bit` (`0.5 B/dim`) and `8+4-bit` split-plane (`1.5 B/dim`) quantized
//!    embedding / KV-cache inner-product search (`top_k`, `dot_all`, `top_k_pruned_12bit`) using
//!    AVX2 `vpmaddubsw`, paired with fair AVX2 `Fp32VectorStore` and `Int8VectorStore` baselines.

pub mod split_plane;
pub mod vector_store;

pub use split_plane::{PlanePruneStats, SplitBlockMeta, SplitPlanePfor};
pub use vector_store::{Fp32VectorStore, Int8VectorStore, QuantMode, QuantizedVectorStore};

#[cfg(test)]
mod tests;
