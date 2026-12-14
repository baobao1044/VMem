// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

use core::alloc::{GlobalAlloc, Layout};
use core::slice;
use std::sync::Arc;
use std::thread;

use crate::{
    dimm_count_between_u32, dimm_count_ge_u32, dimm_memcpy, dimm_memset, dimm_sum_u32, ElasticMode,
    HyperDimm, HyperDimmConfig, HyperDimmGlobalAlloc, VMemDimmCStats, vmem_dimm_alloc,
    vmem_dimm_count_ge_u32, vmem_dimm_create, vmem_dimm_destroy, vmem_dimm_elastic_tick,
    vmem_dimm_fork, vmem_dimm_free, vmem_dimm_memcpy, vmem_dimm_memset, vmem_dimm_sum_u32,
    GRANULE_BYTES,
};

#[test]
fn test_transparent_hardware_demand_paging_and_hot_window_rotation() {
    // 4 MiB logical region (64 granules) inside a tiny 256 KiB (4-granule) physical Hot Window -> 16x overcommit!
    let dimm = HyperDimm::with_capacity(8 * 1024 * 1024, 4 * GRANULE_BYTES)
        .expect("HyperDimm creation must succeed");
    let total_bytes = 64 * GRANULE_BYTES;
    let total_u32 = total_bytes / 4;

    let ptr = dimm.alloc(total_bytes).expect("4 MiB alloc must succeed");
    assert_eq!(dimm.stats().hot_window_resident_bytes, 0);

    // 1. Write across all 64 granules directly through raw `*mut u32` (forces >60 dirty evictions + compressions!)
    unsafe {
        let s = slice::from_raw_parts_mut(ptr as *mut u32, total_u32);
        for (i, slot) in s.iter_mut().enumerate() {
            let base = 50_000u32 + ((i >> 14) as u32) * 19;
            *slot = base + ((i & 15) as u32);
        }
    }

    let st_mid = dimm.stats();
    assert!(
        st_mid.hot_window_resident_bytes <= 4 * GRANULE_BYTES,
        "Hot window exceeded 4 granules: {} B",
        st_mid.hot_window_resident_bytes
    );
    assert!(
        st_mid.dirty_recompressions >= 60,
        "Expected >=60 dirty recompressions, got {}",
        st_mid.dirty_recompressions
    );
    assert!(
        st_mid.total_physical_bytes < total_bytes / 2,
        "Expected compressed physical bytes ({}) < 50% of logical ({})",
        st_mid.total_physical_bytes,
        total_bytes
    );

    // 2. Read back all 64 granules in reverse order via raw `*const u32` (forces clean RO faults & clean evictions!)
    unsafe {
        let s = slice::from_raw_parts(ptr as *const u32, total_u32);
        for i in (0..total_u32).rev() {
            let expected = 50_000u32 + ((i >> 14) as u32) * 19 + ((i & 15) as u32);
            assert_eq!(s[i], expected, "Mismatch at index {i}");
        }
    }

    let st_after_ro = dimm.stats();
    assert!(st_after_ro.hot_read_faults >= 60);
    assert!(st_after_ro.clean_evictions >= 56);

    // 3. Mutate a currently HotClean (READONLY) granule in-place to verify `RO -> RW` upgrade fault!
    unsafe {
        let s = slice::from_raw_parts_mut(ptr as *mut u32, total_u32);
        // Index 0 was the very last granule read in the reverse loop, so granule 0 is guaranteed HotClean!
        s[0] = 0xCAFE_BABE;
        assert_eq!(s[0], 0xCAFE_BABE);
    }
    assert!(dimm.stats().write_upgrade_faults >= 1);

    assert!(dimm.free(ptr));
    assert_eq!(dimm.stats().allocated_logical_bytes, 0);
}

#[test]
fn test_o1_cow_fork_memcpy_memset_and_homomorphic_coherence() {
    let dimm = HyperDimm::with_capacity(32 * 1024 * 1024, 8 * GRANULE_BYTES).unwrap();
    let bytes = 4 * 1024 * 1024; // 64 granules
    let words = bytes / 4;

    let a = dimm.alloc(bytes).unwrap();
    let mut truth: Vec<u32> = (0..words)
        .map(|i| 1_000u32 + ((i >> 14) as u32) * 7 + ((i % 13) as u32))
        .collect();
    dimm.write_u32_fast(a as *mut u32, &truth).unwrap();

    let phys_single = dimm.stats().total_physical_bytes;

    // 1. O(1) CoW Fork (`b` shares 100% of `a`'s compressed `Arc<CompressedGranule>` frames -> 0 extra payload RAM!)
    let b = dimm.fork_region(a, bytes).unwrap();
    let st_fork = dimm.stats();
    assert_eq!(
        st_fork.total_physical_bytes, phys_single,
        "O(1) CoW fork must consume 0 additional physical bytes before mutation!"
    );
    assert_eq!(st_fork.cow_shared_granules, 64);

    // 2. Mutate `b` via raw `*mut u32` hardware demand-paging AND verify `a` is untouched + compressed sum updates!
    unsafe {
        let b_slice = slice::from_raw_parts_mut(b as *mut u32, words);
        let a_slice = slice::from_raw_parts(a as *const u32, words);
        let orig_val = truth[500];
        b_slice[500] = orig_val + 10_000;
        assert_eq!(a_slice[500], orig_val);
        assert_eq!(b_slice[500], orig_val + 10_000);

        let expected_a_sum: u64 = truth.iter().map(|&v| v as u64).sum();
        let expected_b_sum: u64 = expected_a_sum + 10_000;
        assert_eq!(dimm_sum_u32(a as *const u32, words), expected_a_sum);
        assert_eq!(dimm_sum_u32(b as *const u32, words), expected_b_sum);

        truth[500] += 10_000;
        let thr = 1_020u32;
        let expected_ge = truth.iter().filter(|&&v| v >= thr).count();
        assert_eq!(dimm_count_ge_u32(b as *const u32, words, thr), expected_ge);

        let expected_btw = truth.iter().filter(|&&v| (1_010..=1_100).contains(&v)).count();
        assert_eq!(
            dimm_count_between_u32(b as *const u32, words, 1_010, 1_100),
            expected_btw
        );
    }

    // 3. O(1) `dimm_memcpy` and `dimm_memset` (including unaligned head/tail boundaries!)
    let c = dimm.alloc(bytes).unwrap();
    unsafe {
        dimm_memcpy(c, b, bytes);
        assert_eq!(
            dimm_sum_u32(c as *const u32, words),
            truth.iter().map(|&v| v as u64).sum::<u64>()
        );

        // Unaligned `dimm_memset` leaving first 100 bytes and last 100 bytes untouched
        dimm_memset(c.add(100), 0x01, bytes - 200);
        let c_bytes = slice::from_raw_parts(c, bytes);
        assert_eq!(c_bytes[100], 0x01);
        assert_eq!(c_bytes[GRANULE_BYTES + 17], 0x01);
        assert_eq!(c_bytes[bytes - 101], 0x01);
        assert_eq!(
            c_bytes[0],
            (truth[0] & 0xFF) as u8,
            "Prefix before unaligned memset must remain intact"
        );
    }

    assert!(dimm.free(a));
    assert!(dimm.free(b));
    assert!(dimm.free(c));
}

#[test]
fn test_multithreaded_concurrent_demand_paging_and_tier3_elastic_spill() {
    let cfg = HyperDimmConfig {
        logical_capacity_bytes: 16 * 1024 * 1024,
        max_hot_window_bytes: 16 * GRANULE_BYTES,
        balanced_hot_window_bytes: 8 * GRANULE_BYTES,
        min_hot_window_bytes: 4 * GRANULE_BYTES,
    };
    let dimm = Arc::new(HyperDimm::new(cfg).unwrap());
    let region_bytes = 32 * GRANULE_BYTES; // 2 MiB (32 granules)
    let ptr_addr = dimm.alloc(region_bytes).unwrap() as usize;

    // 4 threads concurrently writing and reading disjoint granules inside a shared demand-paged arena!
    let mut handles = Vec::new();
    for tid in 0..4usize {
        let d = Arc::clone(&dimm);
        handles.push(thread::spawn(move || {
            let _keep_alive = &d;
            for g in (tid..32).step_by(4) {
                let g_u32_ptr = (ptr_addr + g * GRANULE_BYTES) as *mut u32;
                unsafe {
                    let s = slice::from_raw_parts_mut(g_u32_ptr, GRANULE_BYTES / 4);
                    // Repeated 256-byte ASCII log records -> Raw/BDI in Tier 2, shrinks >4x in Tier-3 Delta-LZ!
                    for (k, v) in s.iter_mut().enumerate() {
                        let rec = (k & 63) as u32;
                        *v = 0x4142_4300u32
                            .wrapping_add(rec.wrapping_mul(0x0103_070F))
                            .wrapping_add((g as u32) << 24);
                    }
                }
            }
        }));
    }
    for h in handles {
        h.join().expect("worker thread must not panic");
    }

    // Trigger High-Pressure Elasticity (`88%` simulated OS load) -> squeezes Hot Window to 4 granules + spills to Tier-3 Delta-LZ!
    let st_high = dimm.apply_pressure_pct(88.0);
    assert_eq!(st_high.elastic_mode, ElasticMode::HighPressure);
    assert!(st_high.hot_window_resident_bytes <= 4 * GRANULE_BYTES);
    assert!(
        st_high.tier3_spills > 0 && st_high.spilled_granules > 0,
        "Expected Tier-3 Delta-LZ spills under high pressure"
    );

    // Transparently read back all 32 granules via raw `*const u32` (proving Tier-3 -> Hot Window restoration!)
    for g in 0..32usize {
        let g_u32_ptr = (ptr_addr + g * GRANULE_BYTES) as *const u32;
        unsafe {
            let s = slice::from_raw_parts(g_u32_ptr, GRANULE_BYTES / 4);
            for (k, &v) in s.iter().enumerate() {
                let rec = (k & 63) as u32;
                let expected = 0x4142_4300u32
                    .wrapping_add(rec.wrapping_mul(0x0103_070F))
                    .wrapping_add((g as u32) << 24);
                assert_eq!(v, expected);
            }
        }
    }
    assert!(dimm.stats().tier3_restores > 0);

    // Pin/unpin test for syscall safety
    dimm.pin_range_rw(ptr_addr as *mut u8, 2 * GRANULE_BYTES)
        .unwrap();
    dimm.flush_and_squeeze(true);
    assert_eq!(
        dimm.stats().hot_window_resident_bytes,
        2 * GRANULE_BYTES,
        "Pinned granules must stay resident in physical RAM during squeeze"
    );
    dimm.unpin_range(ptr_addr as *mut u8, 2 * GRANULE_BYTES);
    dimm.flush_and_squeeze(true);
    assert_eq!(dimm.stats().hot_window_resident_bytes, 0);

    assert!(dimm.free(ptr_addr as *mut u8));
}

#[test]
fn test_global_alloc_adapter_and_c_abi_roundtrip() {
    static TEST_ALLOC: HyperDimmGlobalAlloc =
        HyperDimmGlobalAlloc::new(16 * 1024 * 1024, 2 * 1024 * 1024, GRANULE_BYTES);

    // 1. Large allocation (`256 KiB` >= `64 KiB`) routes to `HyperDimm`; small (`128 B`) routes to `System`
    unsafe {
        let big_layout = Layout::from_size_align(4 * GRANULE_BYTES, 64).unwrap();
        let big_ptr = TEST_ALLOC.alloc_zeroed(big_layout);
        assert!(!big_ptr.is_null());
        let dimm_ref = TEST_ALLOC.instance().unwrap();
        assert_eq!(dimm_ref.stats().allocated_logical_bytes, 4 * GRANULE_BYTES);

        let s = slice::from_raw_parts_mut(big_ptr as *mut u64, (4 * GRANULE_BYTES) / 8);
        assert_eq!(s[0], 0);
        s[0] = 0x1122_3344_5566_7788;
        s[s.len() - 1] = 0x99AA_BBCC_DDEE_FF00;
        assert_eq!(s[0], 0x1122_3344_5566_7788);
        assert_eq!(s[s.len() - 1], 0x99AA_BBCC_DDEE_FF00);

        let small_layout = Layout::from_size_align(128, 8).unwrap();
        let small_ptr = TEST_ALLOC.alloc(small_layout);
        assert!(!small_ptr.is_null());
        *small_ptr = 42;
        TEST_ALLOC.dealloc(small_ptr, small_layout);

        TEST_ALLOC.dealloc(big_ptr, big_layout);
        assert_eq!(dimm_ref.stats().allocated_logical_bytes, 0);
    }

    // 2. Full C-ABI (`extern "C"`) round-trip
    unsafe {
        let h = vmem_dimm_create(8 * 1024 * 1024, 1024 * 1024);
        assert!(!h.is_null());
        let len = 4 * GRANULE_BYTES;
        let p1 = vmem_dimm_alloc(h, len);
        assert!(!p1.is_null());
        vmem_dimm_memset(p1, 0x02, len);
        let p2 = vmem_dimm_fork(h, p1, len);
        assert!(!p2.is_null());

        let words = len / 4;
        let sum1 = vmem_dimm_sum_u32(p1 as *const u32, words);
        let sum2 = vmem_dimm_sum_u32(p2 as *const u32, words);
        assert_eq!(sum1, (0x0202_0202u64) * (words as u64));
        assert_eq!(sum1, sum2);
        assert_eq!(vmem_dimm_count_ge_u32(p2 as *const u32, words, 1), words);

        let p3 = vmem_dimm_alloc(h, len);
        vmem_dimm_memcpy(p3, p2, len);
        assert_eq!(vmem_dimm_sum_u32(p3 as *const u32, words), sum1);

        let src_words: Vec<u32> = (0..words).map(|i| 1000u32 + ((i & 7) as u32)).collect();
        let expected_wsum: u64 = src_words.iter().map(|&x| x as u64).sum();
        assert_eq!(
            crate::vmem_dimm_write_u32(h, p3 as *mut u32, src_words.as_ptr(), words),
            1
        );
        assert_eq!(crate::vmem_dimm_squeeze(h, 1), 1);
        assert_eq!(vmem_dimm_sum_u32(p3 as *const u32, words), expected_wsum);

        let mut cstats = VMemDimmCStats::default();
        assert_eq!(vmem_dimm_elastic_tick(h, &mut cstats), 1);
        assert!(cstats.allocated_logical_bytes >= (3 * len) as u64);

        assert_eq!(vmem_dimm_free(h, p1), 1);
        assert_eq!(vmem_dimm_free(h, p2), 1);
        assert_eq!(vmem_dimm_free(h, p3), 1);
        vmem_dimm_destroy(h);
    }

    // 3. Zero-SSD-Spike paced working-set budget invariants (dry-run, zero process modifications)
    let noop_rep = hyperram_win11::reclaim_idle_working_sets_paced(32, 99, 320, 2, true);
    assert_eq!(
        noop_rep.trimmed_processes, 0,
        "When RAM is below 99% target, pacer must touch 0 processes"
    );
    let capped_rep = hyperram_win11::reclaim_idle_working_sets_paced(32, 0, 320, 2, true);
    assert!(
        capped_rep.trimmed_processes <= 2,
        "Paced step must never exceed max_procs=2 per step"
    );
}

#[test]
fn test_control_center_config_profiles_ipc_cruncher_and_arena() {
    use crate::arena::run_multi_gib_arena;
    use crate::config::HyperDimmUserConfig;
    use crate::cruncher::CruncherDataset;
    use crate::governor::MemoryGovernor;
    use crate::ipc::PerfV2Publisher;
    use crate::profiles::{
        classify_default_app_policy, resolve_profile, AppMemoryPolicy, RuntimeProfile,
    };
    use crate::telemetry::{PerfV2SharedCounters, PERF_V2_MAGIC};
    use crate::{active_simd_isa_label, set_compat_no_avx2};

    // 1. Canonical Per-App Policy classification
    assert_eq!(
        classify_default_app_policy("chrome.exe"),
        AppMemoryPolicy::Balanced
    );
    assert_eq!(
        classify_default_app_policy("steam.exe"),
        AppMemoryPolicy::BackgroundReclaim
    );
    assert_eq!(
        classify_default_app_policy("blender.exe"),
        AppMemoryPolicy::CapacityPriority
    );
    assert_eq!(
        classify_default_app_policy("cs2.exe"),
        AppMemoryPolicy::NativePriority
    );
    assert_eq!(
        classify_default_app_policy("vmem-gguf.exe"),
        AppMemoryPolicy::HyperDimmAccelerated
    );
    assert_eq!(
        classify_default_app_policy("System"),
        AppMemoryPolicy::Protected
    );

    // 2. Auto-Tuning Profile resolution (Battery vs Gaming vs Capacity vs Balanced)
    let bat_pow = hyperram_win11::SystemPowerSnapshot {
        on_battery: true,
        battery_saver_active: false,
        battery_percent: 62,
    };
    let ac_pow = hyperram_win11::SystemPowerSnapshot {
        on_battery: false,
        battery_saver_active: false,
        battery_percent: 100,
    };
    assert_eq!(
        resolve_profile(RuntimeProfile::AutoTuning, bat_pow, false, 70.0).effective_profile,
        RuntimeProfile::BatteryMode
    );
    assert_eq!(
        resolve_profile(RuntimeProfile::AutoTuning, ac_pow, true, 70.0).effective_profile,
        RuntimeProfile::GamingMode
    );
    assert_eq!(
        resolve_profile(RuntimeProfile::AutoTuning, ac_pow, false, 89.0).effective_profile,
        RuntimeProfile::CapacityPriority
    );
    assert_eq!(
        resolve_profile(RuntimeProfile::AutoTuning, ac_pow, false, 60.0).effective_profile,
        RuntimeProfile::Balanced
    );

    // 3. Config persistence & policy cycling round-trip
    let mut cfg = HyperDimmUserConfig::default();
    cfg.profile = RuntimeProfile::GamingMode;
    cfg.reclaim_interval_secs = 15;
    cfg.ssd_guard_enabled = true;
    let p_after = cfg.cycle_policy_for_app("chrome.exe");
    assert_eq!(p_after, AppMemoryPolicy::BackgroundReclaim);
    assert_eq!(
        cfg.cycle_policy_for_app("System"),
        AppMemoryPolicy::Protected
    );
    assert_eq!(
        cfg.cycle_policy_for_app("vmem-gguf.exe"),
        AppMemoryPolicy::HyperDimmAccelerated
    );

    let serialized = cfg.serialize_str();
    let parsed = HyperDimmUserConfig::parse_str(&serialized);
    assert_eq!(parsed.profile, RuntimeProfile::GamingMode);
    assert_eq!(parsed.reclaim_interval_secs, 15);
    assert_eq!(
        parsed.policy_for_app("chrome.exe"),
        AppMemoryPolicy::BackgroundReclaim
    );

    // 4. Streaming File & Log Data Cruncher round-trip on real disk CSV/log file!
    let tmp_log = std::env::temp_dir().join(format!("vmem_crunch_test_{}.csv", std::process::id()));
    {
        let mut content = String::with_capacity(20_000 * 42);
        for i in 0..20_000usize {
            if i % 500 == 499 {
                content.push_str(&format!("2026-12-13T12:00:00Z,ERROR,8192,25000,500\n"));
            } else {
                content.push_str(&format!("2026-12-13T12:00:00Z,INFO,4096,{},200\n", 120 + (i & 3)));
            }
        }
        std::fs::write(&tmp_log, content.as_bytes()).expect("write temp CSV log");
    }
    let ds = CruncherDataset::from_file_streaming(&tmp_log, None)
        .expect("Streaming file cruncher must parse CSV/log");
    let _ = std::fs::remove_file(&tmp_log);
    assert_eq!(ds.row_count, 20_000);
    let q_flt = ds.run_filter_p99();
    assert_eq!(q_flt.matched_or_value, 40, "Expected 40 P99 spike rows");
    assert_eq!(q_flt.secondary_value, 40, "Expected 40 HTTP 500 error rows");
    let q_sum = ds.run_sum_aggregate();
    assert!(q_sum.matched_or_value > 20_000 * 4096);
    let q_snap = ds.run_zero_copy_snapshot();
    assert_eq!(q_snap.secondary_value, 0, "O(1) CoW snapshot must add 0 physical bytes before write");

    // 4b. 1 GiB Multi-GiB Arena end-to-end verification (512 strided raw demand-paged pointers!)
    let arena_1g = run_multi_gib_arena(1, None).expect("1 GiB Arena must succeed");
    assert_eq!(arena_1g.demand_page_probes, 512);
    assert!(
        arena_1g.slot2_amplification > 8.0,
        "Expected >8x compression amplification, got {:.2}x",
        arena_1g.slot2_amplification
    );

    // 4b-2. Dual-Slot Logical Bandwidth Calibration & Real Folder Pinning into Slot-2!
    let cal = crate::slot2_cache::calibrate_dual_slot_bandwidth();
    assert!(cal.slot1_physical_ddr_gbs > 1.0);
    assert!(
        cal.slot2_logical_simd_gbs > cal.slot1_physical_ddr_gbs,
        "Expected Slot-2 logical bandwidth ({:.1} GB/s) > physical DDR ({:.1} GB/s)",
        cal.slot2_logical_simd_gbs,
        cal.slot1_physical_ddr_gbs
    );
    let src_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let pinned = crate::slot2_cache::Slot2PinnedWorkspace::load_path(&src_dir, None)
        .expect("Pinning real crate src/ directory into Slot-2 must succeed");
    assert!(pinned.stats.files_loaded >= 5);
    assert!(pinned.stats.logical_bytes > 50_000);
    assert!(pinned.stats.measured_logical_bw_gbs > 1.0);
    drop(pinned);

    // 4c. Deterministic Non-AVX2 CPU Compatibility Mode (`SSE2 128-bit` / `Scalar`) bit-exact test!
    set_compat_no_avx2(true);
    assert!(
        !active_simd_isa_label().contains("AVX2"),
        "Expected non-AVX2 ISA label when compat mode is enabled, got {}",
        active_simd_isa_label()
    );
    {
        let d_compat = HyperDimm::with_capacity(8 * 1024 * 1024, 4 * GRANULE_BYTES).unwrap();
        let words = 64 * 1024; // 256 KiB = 4 granules
        assert!(!d_compat.owns_ptr(core::ptr::null()));
        let p = d_compat.alloc(words * 4).unwrap();
        assert!(d_compat.owns_ptr(p));
        assert_eq!(d_compat.allocation_size(p), Some(words * 4));
        let src: Vec<u32> = (0..words)
            .map(|i| 500u32 + ((i >> 10) as u32) * 11 + ((i & 15) as u32))
            .collect();
        d_compat.write_u32_fast(p as *mut u32, &src).unwrap();
        let expected_sum: u64 = src.iter().map(|&v| v as u64).sum();
        let expected_ge = src.iter().filter(|&&v| v >= 520).count();
        unsafe {
            assert_eq!(dimm_sum_u32(p as *const u32, words), expected_sum);
            assert_eq!(dimm_count_ge_u32(p as *const u32, words, 520), expected_ge);
            let s = slice::from_raw_parts_mut(p as *mut u32, words);
            assert_eq!(s[17], src[17]);
            s[17] += 100;
            assert_eq!(dimm_sum_u32(p as *const u32, words), expected_sum + 100);
        }
        assert!(d_compat.free(p));
    }
    set_compat_no_avx2(false);

    // 5. PerfV2 Shared Memory IPC & Governor Health Card invariants
    let shm_test_name = "Local\\VMemHyperDIMM_PerfV2_UnitTest";
    let mut pub_h = PerfV2Publisher::with_name(shm_test_name);
    pub_h.publish(PerfV2SharedCounters {
        magic: PERF_V2_MAGIC,
        live_amplification_x100: 1435,
        peak_bandwidth_mbs: 462_800,
        ..PerfV2SharedCounters::default()
    });
    #[cfg(windows)]
    {
        let read_back = crate::ipc::read_live_perf_v2_named(shm_test_name)
            .expect("Windows Named Shared Memory PerfV2 readback must succeed");
        assert_eq!(read_back.live_amplification_x100, 1435);
        assert_eq!(read_back.peak_bandwidth_mbs, 462_800);
    }

    let dimm = HyperDimm::with_capacity(8 * 1024 * 1024, 4 * GRANULE_BYTES).unwrap();
    let mut gov = MemoryGovernor::new(HyperDimmUserConfig::default());
    let (_, _, _, _, _, _, health, _) = gov.tick(&dimm, 177.4, 2507.3);
    assert_eq!(health.kernel_integrity, "Unmodified");
    assert_eq!(health.secure_boot, "Compatible");
    assert_eq!(health.compression_mode, "Lossless");

    // 6. `/proc/vmem_zram` parser & cross-platform `userfaultfd` probe invariant
    let sample_proc = "disk_logical_bytes=8589934592\nactive_non_zero_pages=262144\nzero_elided_pages=65536\ncompressed_pool_bytes=67108864\ntotal_read_requests=500000\ntotal_write_requests=600000\n";
    let parsed_z = crate::driver_ctl::parse_proc_vmem_zram_str(sample_proc)
        .expect("parse_proc_vmem_zram_str must parse /proc/vmem_zram key=value format");
    assert_eq!(parsed_z.disk_logical_bytes, 8_589_934_592);
    assert_eq!(parsed_z.compressed_pool_bytes, 67_108_864);
    let uffd_probe = crate::os_pager::run_linux_userfaultfd_benchmark(32);
    assert_eq!(uffd_probe.total_pages, 32);

    // 7. ELF64 `R_X86_64_GOTPCREL` (type 9) -> `R_X86_64_PC32` (`mov` -> `lea`) relaxer unit test
    let mut mock_elf = vec![0u8; 256];
    mock_elf[0..4].copy_from_slice(b"\x7fELF");
    mock_elf[4] = 2; // ELFCLASS64
    mock_elf[5] = 1; // ELFDATA2LSB
    mock_elf[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
    mock_elf[40..48].copy_from_slice(&128u64.to_le_bytes()); // e_shoff = 128
    mock_elf[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize = 64
    mock_elf[60..62].copy_from_slice(&2u16.to_le_bytes()); // e_shnum = 2
    // Section 0 (.text at offset 64, size 16): `48 8B 05 00 00 00 00` (`movq sym@GOTPCREL(%rip), %rax`)
    mock_elf[64..71].copy_from_slice(&[0x48, 0x8B, 0x05, 0, 0, 0, 0]);
    mock_elf[128 + 24..128 + 32].copy_from_slice(&64u64.to_le_bytes());
    mock_elf[128 + 32..128 + 40].copy_from_slice(&16u64.to_le_bytes());
    // Section 1 (.rela.text at offset 80, size 24, sh_info = 0, entsize = 24)
    mock_elf[80..88].copy_from_slice(&3u64.to_le_bytes()); // r_offset = 3 (disp32 after 48 8B 05)
    mock_elf[88..96].copy_from_slice(&((1u64 << 32) | 9u64).to_le_bytes()); // R_X86_64_GOTPCREL = 9
    mock_elf[96..104].copy_from_slice(&(-4i64).to_le_bytes());
    mock_elf[192 + 4..192 + 8].copy_from_slice(&4u32.to_le_bytes()); // SHT_RELA
    mock_elf[192 + 24..192 + 32].copy_from_slice(&80u64.to_le_bytes());
    mock_elf[192 + 32..192 + 40].copy_from_slice(&24u64.to_le_bytes());
    mock_elf[192 + 44..192 + 48].copy_from_slice(&0u32.to_le_bytes());
    mock_elf[192 + 56..192 + 64].copy_from_slice(&24u64.to_le_bytes());
    let relaxed = crate::driver_ctl::relax_elf64_gotpcrel_relocations(&mut mock_elf).unwrap();
    assert_eq!(relaxed, 1);
    assert_eq!(mock_elf[65], 0x8D, "0x8B MOV must relax to 0x8D LEA");
    let new_info = u64::from_le_bytes(mock_elf[88..96].try_into().unwrap());
    assert_eq!(new_info & 0xFFFF_FFFF, 2, "Relocation must become R_X86_64_PC32 (2)");

    // 8. Stealth ZRAM Per-App Visual Math & Kernel Snapshot invariants
    let row = crate::smart_reclaim::SmartAppRow {
        exe_key: "chrome.exe".to_string(),
        display_name: "Google Chrome".to_string(),
        total_pids: 24,
        sleeping_pids: 19,
        baseline_ws_bytes: 2_400 * 1_048_576,
        private_commit_bytes: 3_000 * 1_048_576,
        current_ws_bytes: 900 * 1_048_576,
        has_foreground: true,
        user_locked: false,
        status_text: "ZRAM test".to_string(),
    };
    assert_eq!(row.logical_ref_bytes(), 3_000 * 1_048_576);
    assert_eq!(row.zram_offloaded_bytes(), 2_100 * 1_048_576);
    assert_eq!(row.reduction_pct(), 70);
    let mut kctl = crate::KernelTierController::new();
    let _ = kctl.flush_modified_and_combine_cow(false, false);
    if cfg!(windows) {
        assert!(
            kctl.snapshot.modified_list_bytes <= 64 * 1_073_741_824
                && kctl.snapshot.kernel_compressed_store_bytes <= 64 * 1_073_741_824,
            "SystemProcessInformation(5) & SystemMemoryListInformation(80) telemetry bounds check"
        );
    }
}
