// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! HyperRAM Layer 2: 4 KB Random-Access Virtual RAM Expander
//! (`BdiPage` O(1) 64-byte Cache-Line Compression + `VirtualRamPool` Zero/CoW/Eviction).

#![forbid(unsafe_code)]

pub mod bdi;
pub mod pool;

pub use bdi::{BdiLineMode, BdiPage};
pub use pool::{PageId, PoolStats, VirtualRamPool};

#[cfg(test)]
mod tests;
