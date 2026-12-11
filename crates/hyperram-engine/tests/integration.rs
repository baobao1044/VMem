use std::fs;
use std::path::Path;

use hyperram_engine::bench::generate_mixed_heap_page;
use hyperram_engine::optimize::{execute_optimize, render_optimize_report, OptimizeConfig};
use hyperram_engine::{
    collect_live_status, render_status_report, HyperRamSpillReader, HyperRamSpillStore,
};
use hyperram_pool::{PageId, VirtualRamPool};
use hyperram_simd::{
    fast_page_hash64, raw_avx2_count_ge, raw_avx2_sum_u64, BytePlanePage, SimdForArray,
};

#[test]
fn test_live_status_and_dry_run_optimizer() {
    let status = collect_live_status(15).expect("collect_live_status must succeed on Windows 11");
    assert!(status.ram.total_phys_bytes > 0);
    assert!(status.ram.avail_phys_bytes > 0);
    assert!(status.caches.l3_total_kb > 0);
    assert!(!status.top_processes.is_empty());
    assert!(status.top_processes.len() <= 15);

    let rendered = render_status_report(&status);
    assert!(rendered.contains("HyperRAM Engine"));
    assert!(rendered.contains("Flex-Mode"));
    assert!(rendered.contains(&format!("L3={} KiB", status.caches.l3_total_kb)));

    let opt = execute_optimize(OptimizeConfig {
        apply: false,
        min_working_set_mb: 32,
    })
    .expect("dry-run optimize must succeed");
    assert!(opt.report.dry_run);
    assert_eq!(opt.report.trimmed_processes, 0);
    assert_eq!(opt.report.avail_phys_before, opt.report.avail_phys_after);
    let opt_text = render_optimize_report(&opt);
    assert!(opt_text.contains("DRY-RUN MODE"));
}

#[test]
fn test_tier2_simd_and_byteplane_cross_thread_equivalence() {
    const N: usize = 262_144; // 1.00 MiB quick integration check across 8 threads
    let mut raw = vec![0u32; N];
    for (b, chunk) in raw.chunks_exact_mut(256).enumerate() {
        let base = 5_000 + ((b as u32) % 64);
        chunk[0] = base;
        chunk[1] = base + 255;
        for (i, slot) in chunk[2..].iter_mut().enumerate() {
            *slot = base + (((b * 13 + i * 7) & 0xFF) as u32);
        }
    }

    let thresh = 5_128;
    let ref_sum = raw_avx2_sum_u64(&raw);
    let ref_cnt = raw_avx2_count_ge(&raw, thresh);

    let arr = SimdForArray::from_slice(&raw);
    assert_eq!(arr.sum_u64(), ref_sum);
    assert_eq!(arr.count_ge(thresh), ref_cnt);

    let shards: Vec<SimdForArray> = raw
        .chunks_exact(N / 8)
        .map(SimdForArray::from_slice)
        .collect();
    let (par_sum, par_cnt) = std::thread::scope(|s| {
        let handles: Vec<_> = shards
            .iter()
            .map(|sh| s.spawn(move || (sh.sum_u64(), sh.count_ge(thresh))))
            .collect();
        handles.into_iter().fold((0u64, 0usize), |(acc_s, acc_c), h| {
            let (s_part, c_part) = h.join().unwrap();
            (acc_s.wrapping_add(s_part), acc_c + c_part)
        })
    });
    assert_eq!(par_sum, ref_sum);
    assert_eq!(par_cnt, ref_cnt);

    // BytePlanePage encode/decode + fast_page_hash64 + read_u32
    let mut page = [0u8; 4096];
    generate_mixed_heap_page(64, &mut page);
    for w in 0..1024 {
        page[w * 4 + 2] = 0x12;
        page[w * 4 + 3] = 0x00;
    }
    let bp = BytePlanePage::encode(&page);
    assert_eq!(bp.elided_planes(), 2);
    let decoded = bp.decode();
    assert_eq!(decoded, page);
    assert_eq!(fast_page_hash64(&decoded), fast_page_hash64(&page));
    for w in (0..1024).step_by(17) {
        let expected_u32 = u32::from_le_bytes(page[w * 4..w * 4 + 4].try_into().unwrap());
        assert_eq!(bp.read_u32(w), expected_u32);
    }
}

#[test]
fn test_tier3_to_tier4_eviction_churn_and_bit_exact_restoration() {
    const TOTAL_PAGES: usize = 512; // 2.00 MiB logical pool
    const EVICT_PAGES: usize = 384; // 1.50 MiB evicted

    let mut pool = VirtualRamPool::new();
    let mut truth = Vec::with_capacity(TOTAL_PAGES);
    for idx in 0..TOTAL_PAGES {
        let mut p = [0u8; 4096];
        // Ensure non-zero payload pages for deterministic cold eviction ordering
        generate_mixed_heap_page(20 + (idx % 80), &mut p);
        p[4088..4096].copy_from_slice(&(idx as u64).to_le_bytes());
        pool.alloc_page(&p);
        truth.push(p);
    }

    // Touch hot tail pages `EVICT_PAGES..TOTAL_PAGES`
    for hot in EVICT_PAGES..TOTAL_PAGES {
        let _ = pool.read_u64(PageId(hot as u32), 0);
    }

    let mut spill = HyperRamSpillStore::new();
    let w0 = spill.evict_from_pool_and_spill(&mut pool, EVICT_PAGES);
    assert_eq!(w0.pages_evicted, EVICT_PAGES);
    assert_eq!(pool.stats().spilled_pages, EVICT_PAGES);

    // Simulate a dirty re-spill wave for 64 spilled pages
    let mut churn = Vec::with_capacity(64);
    for idx in 0..64usize {
        truth[idx][128..136].copy_from_slice(&0xDEAD_BEEF_2026_0001u64.to_le_bytes());
        churn.push((PageId(idx as u32), truth[idx]));
    }
    let w1 = spill.spill_evicted_batch(&churn);
    assert_eq!(w1.pages_evicted, 64);
    assert!(w1.delta_pages > 0, "expected Odess/anchor delta hits on mutated swap pages");

    let (_segs, lea_mem, raw_mem) = spill.verify_learned_index();
    assert!(lea_mem < raw_mem);

    // Test both in-memory bytes roundtrip AND file roundtrip inside a clean temporary path
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let root = manifest_dir.parent().unwrap().parent().unwrap();
    let tmp_dir = root.join("bench_tmp");
    if tmp_dir.exists() {
        let _ = fs::remove_dir_all(&tmp_dir);
    }
    fs::create_dir_all(&tmp_dir).unwrap();
    let fls_path = tmp_dir.join("integration_spill_test.fls");

    let fin = spill.save_to_file(&fls_path).expect("save_to_file must succeed");
    assert!(fin.superblocks_written >= 1);
    assert!(fin.container_bytes >= 2 * 1024 * 1024);

    let reader = HyperRamSpillReader::load_from_file(&fls_path).expect("load_from_file must succeed");
    assert_eq!(reader.spilled_page_count(), EVICT_PAGES);
    let restored = reader
        .restore_all_into_pool(&mut pool)
        .expect("restore_all_into_pool must verify SHA-256 and succeed");
    assert_eq!(restored, EVICT_PAGES);
    assert_eq!(pool.stats().spilled_pages, 0);

    // Clean up `bench_tmp` unconditionally before assertions finish
    let _ = fs::remove_dir_all(&tmp_dir);
    assert!(!tmp_dir.exists(), "bench_tmp must be deleted");

    for (idx, expected) in truth.iter().enumerate() {
        let actual = pool.read_page(PageId(idx as u32)).unwrap();
        assert_eq!(&actual, expected, "page {idx} mismatch after Tier-4 restore");
    }
}

#[test]
fn test_tampered_spill_container_rejected_by_footer_checksum() {
    let mut pool = VirtualRamPool::new();
    let mut page = [0u8; 4096];
    generate_mixed_heap_page(55, &mut page);
    pool.alloc_page(&page);

    let mut spill = HyperRamSpillStore::new();
    spill.evict_from_pool_and_spill(&mut pool, 1);
    let (mut container, stats) = spill.finalize_to_bytes();
    assert_eq!(stats.active_spilled_pages, 1);

    // Flip 1 bit inside the 2 MiB superblock payload region -> 64-bit footer checksum must catch it!
    container[64] ^= 0x01;
    assert!(
        HyperRamSpillReader::load_from_bytes(&container).is_err(),
        "tampered .fls container must be rejected"
    );
}

