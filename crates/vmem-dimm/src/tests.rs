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

    // 8b. Background Windows & vendor services aggregate cleanly into `__vmem_win_services__`
    assert!(crate::smart_reclaim::is_background_service_exe("svchost.exe"));
    assert!(crate::smart_reclaim::is_background_service_exe("warp-svc.exe"));
    assert!(crate::smart_reclaim::is_background_service_exe("net_updater64.exe"));
    assert!(crate::smart_reclaim::is_background_service_exe("runtimebroker.exe"));
    assert!(!crate::smart_reclaim::is_background_service_exe("language_server_windows_x64.exe"));
    assert!(!crate::smart_reclaim::is_background_service_exe("chrome.exe"));
    assert!(crate::hypershift::is_denylisted_for_live_attach("rustc.exe"));
    assert!(crate::hypershift::is_denylisted_for_live_attach("svchost.exe"));
    assert!(crate::hypershift::is_denylisted_for_live_attach("warp-svc.exe"));
    assert!(crate::smart_reclaim::is_core_os_exe("msmpeng.exe"));
    assert!(crate::smart_reclaim::is_core_os_exe("nissrv.exe"));
    assert!(crate::smart_reclaim::is_core_os_exe("mpdefendercoreservice.exe"));

    #[cfg(windows)]
    {
        let cfg = crate::config::HyperDimmUserConfig::default();
        let mut reclaimer = crate::smart_reclaim::SmartMemoryReclaimer::new(&cfg);
        let svc_before = reclaimer
            .app_rows
            .iter()
            .find(|r| r.exe_key == "__vmem_win_services__")
            .cloned();
        let receipt = reclaimer.sweep_sleeping_subprocesses(true);
        let svc_after = reclaimer
            .app_rows
            .iter()
            .find(|r| r.exe_key == "__vmem_win_services__")
            .cloned();
        if let (Some(b), Some(a)) = (svc_before, svc_after) {
            eprintln!(
                "[LIVE SERVICE SWEEP] Services ({} PIDs): {:.1} MB -> {:.1} MB (-{}% | trimmed={} PIDs)",
                a.total_pids,
                b.current_ws_bytes as f64 / 1_048_576.0,
                a.current_ws_bytes as f64 / 1_048_576.0,
                a.reduction_pct(),
                receipt.sleeping_pids_trimmed
            );
            assert!(
                a.current_ws_bytes < b.current_ws_bytes || a.reduction_pct() >= 25,
                "Expected live service working set reduction after SeDebugPrivilege sweep"
            );
        }
    }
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

#[test]
fn test_turbo_fs_explorer_engine_and_safety() {
    use crate::turbo_fs::{
        list_drives, scan_directory, smart_wof_compress, turbo_copy, turbo_delete, turbo_move,
        turbo_pack_vpk, turbo_search_tree, turbo_unpack_vpk, validate_safe_delete_target, CopyMode,
        SortBy, WofAlgo,
    };

    // 1. Safety guard MUST refuse OS roots & protected system directories
    assert!(validate_safe_delete_target(std::path::Path::new("C:\\")).is_err());
    assert!(validate_safe_delete_target(std::path::Path::new("C:\\Windows")).is_err());
    assert!(validate_safe_delete_target(std::path::Path::new("C:\\Program Files")).is_err());
    assert!(validate_safe_delete_target(std::path::Path::new("/")).is_err());
    assert!(!list_drives().is_empty());

    // 2. Sandbox tree setup with nested folders, compressible file, incompressible file, and read-only file
    let root = std::env::temp_dir().join(format!(
        "vmem_turbo_fs_ut_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(42)
    ));
    let src = root.join("src_tree");
    let sub = src.join("sub_a/sub_b");
    std::fs::create_dir_all(&sub).unwrap();

    let comp_data: Vec<u8> = b"VMem TurboFS compressible payload line 0123456789\n"
        .iter()
        .copied()
        .cycle()
        .take(128 * 1024)
        .collect();
    let f1 = sub.join("report.log");
    std::fs::write(&f1, &comp_data).unwrap();

    // Pseudo-random high-entropy file (should be skipped by EntropyGate!)
    let mut rnd = vec![0u8; 32 * 1024];
    let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
    for b in &mut rnd {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *b = (x >> 24) as u8;
    }
    let f2 = src.join("media_random.bin");
    std::fs::write(&f2, &rnd).unwrap();

    // Read-only file to verify NT POSIX IGNORE_READONLY_ATTRIBUTE delete
    let f_ro = sub.join("locked_ro.txt");
    std::fs::write(&f_ro, b"readonly test payload").unwrap();
    let mut perms = std::fs::metadata(&f_ro).unwrap().permissions();
    perms.set_readonly(true);
    std::fs::set_permissions(&f_ro, perms).unwrap();

    // 3. TurboScan + Tree Search
    let listed = scan_directory(&src, SortBy::Name, true, "").unwrap();
    assert_eq!(listed.len(), 2);
    assert!(listed[0].is_dir);
    let (hits, _) = turbo_search_tree(&src, "report.log", 20);
    assert_eq!(hits.len(), 1);

    // 4. TurboCopy Independent + Instant O(1) Clone bit-exact check
    let dst_copy = root.join("dst_copy");
    let rep_cp = turbo_copy(&src, &dst_copy, CopyMode::Independent, None).unwrap();
    assert_eq!(rep_cp.errors, 0);
    assert_eq!(rep_cp.files_processed, 3);
    assert_eq!(std::fs::read(dst_copy.join("sub_a/sub_b/report.log")).unwrap(), comp_data);
    assert_eq!(std::fs::read(dst_copy.join("media_random.bin")).unwrap(), rnd);

    let dst_clone = root.join("dst_clone");
    let rep_cl = turbo_copy(&src, &dst_clone, CopyMode::InstantClone, None).unwrap();
    assert_eq!(rep_cl.errors, 0);
    assert_eq!(rep_cl.files_processed, 3);
    assert!(rep_cl.instant_clones >= 3);
    assert_eq!(std::fs::read(dst_clone.join("sub_a/sub_b/report.log")).unwrap(), comp_data);

    // 5. Smart WOF transparent compression (EntropyGate skips high-entropy media_random.bin!)
    let rep_wof = smart_wof_compress(&dst_copy, WofAlgo::Xpress8K, false, None).unwrap();
    assert_eq!(rep_wof.errors, 0);
    assert!(rep_wof.skipped_files >= 1, "EntropyGate must skip high-entropy file");
    #[cfg(windows)]
    assert!(
        rep_wof.physical_bytes < rep_wof.logical_bytes,
        "NTFS wof.sys must physically shrink compressible report.log on disk (got {} vs {})",
        rep_wof.physical_bytes,
        rep_wof.logical_bytes
    );
    assert_eq!(std::fs::read(dst_copy.join("sub_a/sub_b/report.log")).unwrap(), comp_data);
    let rep_unwof = smart_wof_compress(&dst_copy, WofAlgo::Xpress8K, true, None).unwrap();
    assert_eq!(rep_unwof.errors, 0);
    assert_eq!(std::fs::read(dst_copy.join("sub_a/sub_b/report.log")).unwrap(), comp_data);

    // 6. TurboPack (.vpk) + TurboUnpack bit-exact round-trip
    let vpk_file = root.join("bundle.vpk");
    let rep_pk = turbo_pack_vpk(&src, &vpk_file).unwrap();
    assert_eq!(rep_pk.errors, 0);
    assert_eq!(rep_pk.files_processed, 3);
    assert!(rep_pk.physical_bytes < rep_pk.logical_bytes);

    let unpacked_dir = root.join("unpacked");
    let rep_up = turbo_unpack_vpk(&vpk_file, &unpacked_dir).unwrap();
    assert_eq!(rep_up.errors, 0);
    assert_eq!(rep_up.files_processed, 3);
    assert_eq!(
        std::fs::read(unpacked_dir.join("src_tree/sub_a/sub_b/report.log")).unwrap(),
        comp_data
    );
    assert_eq!(
        std::fs::read(unpacked_dir.join("src_tree/media_random.bin")).unwrap(),
        rnd
    );

    // 7. TurboMove atomic rename
    let moved = root.join("moved_tree");
    let rep_mv = turbo_move(&dst_clone, &moved, None).unwrap();
    assert_eq!(rep_mv.errors, 0);
    assert!(!dst_clone.exists());
    assert!(moved.join("media_random.bin").exists());

    // 8. TurboDelete (NT POSIX unlink, including read-only files!)
    let rep_del = turbo_delete(&root, None).unwrap();
    assert_eq!(rep_del.errors, 0);
    assert!(!root.exists(), "Sandbox root must be cleanly deleted including read-only files");
}

#[test]
fn test_hyperdimm_v2_multimodal_codecs_auto_dedup_3way_dma_and_tier4_flash_spill() {
    use crate::dimm::dimm_filter_sum_u32;

    // 24-granule Hot Window (>= 16 granules) so Sequential Stride Fault-Ahead engages on sequential reads!
    let dimm = Arc::new(
        HyperDimm::with_capacity(64 * 1024 * 1024, 24 * GRANULE_BYTES)
            .expect("HyperDimm v2 creation must succeed"),
    );

    // 1. `ForSlopeU32` piecewise-sloped 256-tuple time-series compression + fused `dimm_filter_sum_u32`
    let slope_words = 4 * (GRANULE_BYTES / 4); // 4 granules (256 KiB)
    let slope_ptr = dimm.alloc(slope_words * 4).unwrap();
    let slope_vec: Vec<u32> = (0..slope_words)
        .map(|i| {
            let seg = (i >> 8) as u32;
            let within = (i & 255) as u32;
            let rate = [6u32, 95, 14, 210][(seg & 3) as usize];
            100_000u32 + seg * 500 + within * rate + ((i & 3) as u32)
        })
        .collect();
    dimm.write_u32_fast(slope_ptr as *mut u32, &slope_vec)
        .unwrap();
    let st_slope = dimm.stats();
    assert!(
        st_slope.forslope_granules >= 4,
        "Expected ForSlopeU32 to compress monotonic timestamp series, got {} forslope granules",
        st_slope.forslope_granules
    );
    let lo_t = slope_vec[10_000];
    let hi_t = slope_vec[42_000];
    let exp_cnt = slope_vec
        .iter()
        .filter(|&&v| v >= lo_t && v <= hi_t)
        .count();
    let exp_sum: u64 = slope_vec
        .iter()
        .filter(|&&v| v >= lo_t && v <= hi_t)
        .map(|&v| v as u64)
        .sum();
    unsafe {
        let (got_cnt, got_sum) =
            dimm_filter_sum_u32(slope_ptr as *const u32, slope_words, lo_t, hi_t);
        assert_eq!(got_cnt, exp_cnt);
        assert_eq!(got_sum, exp_sum);
    }

    // 2. `ByteShuffleLz` on IEEE-754 `FP32` AI tensor weights (full 23-bit mantissa + concentrated exponent)
    //    + `SubPage4K::Lz4` on UTF-8 JSON!
    let fp32_count = GRANULE_BYTES / 4; // 1 granule of FP32 neural weights
    let mut fp32_bytes = vec![0u8; GRANULE_BYTES];
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    for i in 0..fp32_count {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        let sign = ((rng >> 63) as u32) << 31;
        let exp = (123u32 + (((rng >> 40) as u32) & 3)) << 23; // exponents in [-4, -1]
        let mant = (rng as u32) & 0x007F_FFFF; // full 23-bit pseudo-random mantissa
        let bits = sign | exp | mant;
        fp32_bytes[i * 4..(i + 1) * 4].copy_from_slice(&bits.to_le_bytes());
    }
    let fp_ptr = dimm.alloc(GRANULE_BYTES).unwrap();
    dimm.write_bytes_fast(fp_ptr, &fp32_bytes).unwrap();
    let st_fp = dimm.stats();
    assert!(
        st_fp.byteshuffle_granules >= 1,
        "Expected ByteShuffleLz to engage on IEEE-754 FP32 tensor granule"
    );

    let json_sample = br#"{"service":"vmem-dimm-v2","slot":2,"status":"OK","latency_ns":84,"codec":"EntropyGated-LZ4"}"#;
    let json_bytes: Vec<u8> = json_sample
        .iter()
        .copied()
        .cycle()
        .take(2 * GRANULE_BYTES)
        .collect();
    let json_ptr = dimm.alloc(2 * GRANULE_BYTES).unwrap();
    dimm.write_bytes_fast(json_ptr, &json_bytes).unwrap();

    // 3. Automatic Content-Addressed Cross-Granule CoW Deduplication across unrelated pointers!
    let phys_before_dup = dimm.stats().total_physical_bytes;
    let dup_ptr = dimm.alloc(2 * GRANULE_BYTES).unwrap();
    dimm.write_bytes_fast(dup_ptr, &json_bytes).unwrap();
    let st_dup = dimm.stats();
    assert!(
        st_dup.auto_dedup_hits >= 2,
        "Expected >=2 Auto-CoW Dedup hits across identical JSON granules, got {}",
        st_dup.auto_dedup_hits
    );
    assert_eq!(
        st_dup.total_physical_bytes, phys_before_dup,
        "Auto-CoW deduplicated allocation must add 0 duplicate physical bytes!"
    );
    // Raw pointer mutation on `dup_ptr` must isolate ONLY the touched granule while `json_ptr` stays intact
    unsafe {
        *dup_ptr = b'[';
        assert_eq!(*dup_ptr, b'[');
        assert_eq!(*json_ptr, b'{');
    }
    dimm.flush_and_squeeze(true);

    // 4. 3-Way Zero-Fault `dimm_memcpy` (`Slot-1 -> Slot-2` and `Slot-2 -> Slot-1`) + `read_bytes_fast`!
    let dma_bytes = 4 * GRANULE_BYTES;
    let slot1_src: Vec<u8> = (0..dma_bytes)
        .map(|i| b"VMem3WayZeroFaultParallelDMA_"[i % 29].wrapping_add(((i >> 16) & 7) as u8))
        .collect();
    let dma_slot2 = dimm.alloc(dma_bytes).unwrap();
    let faults_before = {
        let s = dimm.stats();
        s.hot_read_faults + s.hot_write_faults
    };
    unsafe {
        // Slot-1 -> Slot-2 (aligned interior granules -> 0 hardware page faults!)
        dimm_memcpy(dma_slot2, slot1_src.as_ptr(), dma_bytes);
        let mut slot1_dst = vec![0u8; dma_bytes];
        // Slot-2 -> Slot-1 (aligned interior granules -> 0 hardware page faults!)
        dimm_memcpy(slot1_dst.as_mut_ptr(), dma_slot2, dma_bytes);
        assert_eq!(slot1_dst, slot1_src);
    }
    let faults_after = {
        let s = dimm.stats();
        s.hot_read_faults + s.hot_write_faults
    };
    assert_eq!(
        faults_after, faults_before,
        "Aligned Slot-1 <-> Slot-2 dimm_memcpy must execute with 0 hardware page faults!"
    );
    let mut fast_read_out = vec![0u8; dma_bytes];
    dimm.read_bytes_fast(dma_slot2, &mut fast_read_out).unwrap();
    assert_eq!(fast_read_out, slot1_src);

    // 5. Tier-4 `.fls` Sequential `FlashStream` Spill (`0 B` in-RAM payload + `SHA-256` demand-paged restore!)
    let spilled_t4 = dimm.spill_coldest_to_tier4_flash(8);
    assert!(spilled_t4 > 0, "Expected Tier-4 FlashStream to spill cold granules");
    let st_t4 = dimm.stats();
    assert!(st_t4.tier4_flash_granules > 0 && st_t4.tier4_flash_bytes > 0);

    // Sequential raw pointer read across `slope_ptr`, `fp_ptr`, `json_ptr`, `dma_slot2` verifies both
    // Tier-4 SHA-256 demand-paged fault restoration AND Sequential Stride Fault-Ahead (`prefetch_faults`)!
    unsafe {
        let fp_read = slice::from_raw_parts(fp_ptr, GRANULE_BYTES);
        assert_eq!(fp_read, &fp32_bytes[..]);
        let json_read = slice::from_raw_parts(json_ptr, 2 * GRANULE_BYTES);
        assert_eq!(json_read, &json_bytes[..]);
        let dma_read = slice::from_raw_parts(dma_slot2, dma_bytes);
        assert_eq!(dma_read, &slot1_src[..]);
        let slope_read = slice::from_raw_parts(slope_ptr as *const u32, slope_words);
        for k in (0..slope_words).step_by(4096) {
            assert_eq!(slope_read[k], slope_vec[k]);
        }
    }
    let st_restored = dimm.stats();
    assert!(
        st_restored.tier4_flash_restores > 0,
        "Expected Tier-4 FlashStream SHA-256 demand-paged restores"
    );
    assert!(
        st_restored.prefetch_faults >= 1,
        "Expected Sequential Stride Fault-Ahead to pre-fault >=1 sequential granule"
    );

    // 6. 8-Thread Concurrent 64-Stripe Demand-Paging Stress
    let stress_granules = 32usize;
    let stress_ptr_addr = dimm.alloc(stress_granules * GRANULE_BYTES).unwrap() as usize;
    let mut threads = Vec::new();
    for tid in 0..8usize {
        let d = Arc::clone(&dimm);
        threads.push(thread::spawn(move || {
            let _keep = &d;
            for g in (tid..stress_granules).step_by(8) {
                let p = (stress_ptr_addr + g * GRANULE_BYTES) as *mut u32;
                unsafe {
                    let s = slice::from_raw_parts_mut(p, GRANULE_BYTES / 4);
                    for (i, w) in s.iter_mut().enumerate() {
                        *w = ((g as u32) << 20) | (i as u32);
                    }
                    for (i, &w) in s.iter().enumerate().step_by(257) {
                        assert_eq!(w, ((g as u32) << 20) | (i as u32));
                    }
                }
            }
        }));
    }
    for th in threads {
        th.join().unwrap();
    }

    assert!(dimm.free(slope_ptr));
    assert!(dimm.free(fp_ptr));
    assert!(dimm.free(json_ptr));
    assert!(dimm.free(dup_ptr));
    assert!(dimm.free(dma_slot2));
    assert!(dimm.free(stress_ptr_addr as *mut u8));

    // 7. HyperShift safety shield & coordinator invariants (anti-cheat, OS core, ACG guard)
    assert!(crate::hypershift::is_denylisted_for_live_attach("robloxplayerbeta.exe"));
    assert!(crate::hypershift::is_denylisted_for_live_attach("valorant.exe"));
    assert!(crate::hypershift::is_denylisted_for_live_attach("system"));
    assert!(crate::hypershift::is_denylisted_for_live_attach("chrome.exe"));
    assert!(crate::hypershift::is_denylisted_for_live_attach("uv.exe"));
    assert!(crate::hypershift::is_denylisted_for_live_attach("uvx.exe"));
    assert!(crate::hypershift::is_denylisted_for_live_attach("colab.exe"));
    assert!(crate::hypershift::is_denylisted_for_live_attach("colab-mcp.exe"));
    assert!(crate::hypershift::is_denylisted_for_live_attach("vmem_dimm-test.exe"));
    assert!(!crate::hypershift::is_denylisted_for_live_attach("python.exe"));
    let mut coord = crate::HyperShiftCoordinator::new();
    let empty_locks = std::collections::HashSet::new();
    let summary = coord.poll_and_assimilate(false, &empty_locks, false);
    assert_eq!(summary.effective_ratio(), 1.0);
}

#[cfg(windows)]
#[test]
fn test_hypershift_vma_transmute_heap_concurrency() {
    use core::ffi::c_void;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    #[link(name = "kernel32")]
    extern "system" {
        fn VirtualAlloc(addr: *mut c_void, size: usize, alloc_type: u32, protect: u32) -> *mut c_void;
        fn VirtualFree(addr: *mut c_void, size: usize, free_type: u32) -> i32;
    }

    const LEN: usize = 2 * 1024 * 1024;
    let raw = unsafe { VirtualAlloc(core::ptr::null_mut(), LEN, 0x3000, 0x04) } as *mut u8;
    assert!(!raw.is_null(), "VirtualAlloc 2 MiB must succeed");
    let slice = unsafe { core::slice::from_raw_parts_mut(raw, LEN) };
    for (i, b) in slice.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(31)) ^ (i >> 8)) as u8;
    }

    let stop = Arc::new(AtomicBool::new(false));
    let mut workers = Vec::new();
    for _ in 0..2 {
        let s = Arc::clone(&stop);
        workers.push(std::thread::spawn(move || {
            while !s.load(Ordering::Relaxed) {
                let mut v = Vec::with_capacity(4096);
                v.extend(0u64..512);
                std::hint::black_box(&v);
            }
        }));
    }

    let _ = crate::hypershift::win_hypershift::transmute_existing_process_vmas(0, 0, 8);
    stop.store(true, Ordering::Relaxed);
    for w in workers {
        w.join().unwrap();
    }

    for off in (0..LEN).step_by(4096) {
        let expected = ((off.wrapping_mul(31)) ^ (off >> 8)) as u8;
        assert_eq!(slice[off], expected, "bit-exact mismatch at offset {off}");
    }

    crate::hypershift::notify_virtual_free_release(raw as usize);
    unsafe {
        assert_ne!(VirtualFree(raw as *mut c_void, 0, 0x8000), 0);
    }
}
