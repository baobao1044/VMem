// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! HyperRAM v2 Runtime Layer (`hyperram_prefetch`):
//! 1. **AMAC (Asynchronous Memory Access Chaining)** 3-stage software-prefetched
//!    dependent pointer chasing over compressed 4 KB BDI frames (`CompactBdiArena` / `VirtualRamPool`),
//!    hiding main-memory latency via L1d/LFB Memory-Level Parallelism (`_mm_prefetch`).
//! 2. **`ConcurrentRamPool`**: 64-shard, 128-byte sector-aligned `RwLock<VirtualRamPool>`
//!    supporting concurrent multi-threaded `read_u64`, `read_page`, and `write_page` Copy-on-Write
//!    detaches with exact atomic CoW detach accounting and per-write latency telemetry.

pub mod amac;
pub mod sharded_pool;

pub use amac::{
    chase_amac_prefetched, chase_serial_arena, chase_serial_dependent, CompactBdiArena,
    LatencySummary,
};
pub use sharded_pool::{ConcurrentPoolMetrics, ConcurrentRamPool, NUM_SHARDS};

#[cfg(test)]
mod tests;
