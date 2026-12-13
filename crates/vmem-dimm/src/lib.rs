// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! `vmem-dimm` (`HyperDIMM`): Software-Defined Slot-2 Compressed Dynamic RAM, PE64 IAT Process
//! Allocator Hook (`vmem run`), Multi-Tens-of-GB File/Log Data Cruncher & Standalone Studio.

pub mod arena;
pub mod bench;
pub mod codec;
pub mod config;
pub mod cruncher;
pub mod daemon;
pub mod dimm;
pub mod driver_ctl;
pub mod ffi_alloc;
pub mod governor;
pub mod gui;
pub mod injector;
pub mod ipc;
pub mod kernel_tier;
pub mod linux_duel;
pub mod os_pager;
pub mod profiles;
pub mod service;
pub mod slot2_cache;
pub mod smart_reclaim;
pub mod telemetry;

pub use arena::{print_arena_report, run_multi_gib_arena, MultiGibArenaReport, NativeRamOutcome};
pub use bench::{run_slot_duel_benchmark, run_status_overview, SlotDuelReport};
pub use codec::{CompressedGranule, SubPage4K, SUBPAGES_PER_GRANULE, U32_PER_GRANULE};
pub use config::HyperDimmUserConfig;
pub use cruncher::{CruncherDataset, CruncherQueryResult};
pub use daemon::run_daemon;
pub use dimm::{
    dimm_count_between_u32, dimm_count_ge_u32, dimm_memcpy, dimm_memset, dimm_sum_u32, ElasticMode,
    GranuleResidency, HyperDimm, HyperDimmConfig, HyperDimmStats,
};
pub use ffi_alloc::{
    vmem_dimm_alloc, vmem_dimm_count_between_u32, vmem_dimm_count_ge_u32, vmem_dimm_create,
    vmem_dimm_destroy, vmem_dimm_elastic_tick, vmem_dimm_fork, vmem_dimm_free, vmem_dimm_memcpy,
    vmem_dimm_memset, vmem_dimm_squeeze, vmem_dimm_sum_u32, vmem_dimm_write_u32,
    HyperDimmGlobalAlloc, VMemDimmCStats,
};
pub use governor::{AppPolicyRow, MemoryGovernor};
pub use gui::{run_control_center, run_native_gui};
pub use injector::{
    read_live_injector_telemetry, read_live_injector_telemetry_named, run_injected_command,
    run_raw_os_alloc_workload, vmem_hook_attach, InjectionRunReport, InjectorTelemetrySnapshot,
    RawOsAllocStressResult, INJECTOR_MAGIC, INJECTOR_SHM_NAME,
};
pub use ipc::{read_live_perf_v2, PerfV2Publisher, IPC_SHM_NAME};
pub use kernel_tier::{
    boost_linux_mem_available, boost_linux_vma_range, KernelMemoryExpansionSnapshot,
    KernelTierController, LinuxMemBoostReport,
};
pub use linux_duel::{run_linux_full_stack_duel, BlockDuelRow};
pub use os_pager::{
    run_linux_userfaultfd_benchmark, LinuxUffdBenchReport, GRANULE_BYTES, GRANULE_SHIFT,
};
pub use profiles::{classify_default_app_policy, resolve_profile, AppMemoryPolicy, RuntimeProfile};
pub use service::{is_autostart_enabled, set_autostart_enabled};
pub use telemetry::{PerfV2SharedCounters, RuntimeHealthReport, TelemetryTracker, PERF_V2_MAGIC};

/// Enables or disables Non-AVX2 compatibility mode (`128-bit SSE2` / `Scalar`) across both
/// `hyperram_simd` and `hyperram_varpfor` at runtime.
#[inline]
pub fn set_compat_no_avx2(disable_avx2: bool) {
    hyperram_simd::set_force_no_avx2(disable_avx2);
    hyperram_varpfor::set_force_no_avx2(disable_avx2);
}

/// Returns the currently active SIMD execution tier label (`"AVX2 (256-bit)"`, `"SSE2 (128-bit)"`, or `"Scalar (64-bit)"`).
#[inline]
pub fn active_simd_isa_label() -> &'static str {
    hyperram_simd::active_simd_isa_label()
}

#[cfg(test)]
mod tests;
