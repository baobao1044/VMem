// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

use std::mem::{align_of, size_of};
use std::thread;
use std::time::Instant;

use hyperram_pool::bdi::PAGE_SIZE;
use hyperram_pool::{PageId, VirtualRamPool};

use crate::{
    chase_amac_prefetched, chase_serial_arena, chase_serial_dependent, CompactBdiArena,
    ConcurrentRamPool, LatencySummary, NUM_SHARDS,
};

fn make_bdi_compressible_page(page_seed: u64) -> [u8; PAGE_SIZE] {
    let mut page = [0u8; PAGE_SIZE];
    // Mix of BDI modes per page so average compressed frame is ~1.5 KB (~2.7x compression):
    // lines 0..8: Zero, lines 8..16: RepeatU64, lines 16..40: Base8Delta1,
    // lines 40..52: Base4Delta1, lines 52..64: Base8Delta2.
    for line_idx in 0..64usize {
        let line_start = line_idx * 64;
        let base = page_seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add((line_idx as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
        if line_idx < 8 {
            // Zero line
        } else if line_idx < 16 {
            for k in 0..8 {
                page[line_start + k * 8..line_start + (k + 1) * 8]
                    .copy_from_slice(&base.to_le_bytes());
            }
        } else if line_idx < 40 {
            for k in 0..8 {
                let delta = ((k as i64) * 9 - 30) as u64;
                let w = base.wrapping_add(delta);
                page[line_start + k * 8..line_start + (k + 1) * 8]
                    .copy_from_slice(&w.to_le_bytes());
            }
        } else if line_idx < 52 {
            let base32 = (base as u32) | 0x1000_0000;
            for k in 0..16 {
                let d = ((k as i32) * 7 - 50) as u32;
                let v = base32.wrapping_add(d);
                page[line_start + k * 4..line_start + (k + 1) * 4]
                    .copy_from_slice(&v.to_le_bytes());
            }
        } else {
            for k in 0..8 {
                let delta = ((k as i64) * 1700 - 5000) as u64;
                let w = base.wrapping_add(delta);
                page[line_start + k * 8..line_start + (k + 1) * 8]
                    .copy_from_slice(&w.to_le_bytes());
            }
        }
    }
    page
}

fn make_incompressible_page(seed: u64) -> [u8; PAGE_SIZE] {
    let mut page = [0u8; PAGE_SIZE];
    let mut s = seed ^ 0xD1B5_4A32_D192_ED03;
    for k in 0..(PAGE_SIZE / 8) {
        s = (s ^ (s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        s = (s ^ (s >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        s ^= s >> 31;
        page[k * 8..(k + 1) * 8].copy_from_slice(&s.to_le_bytes());
    }
    page
}

#[test]
fn compact_bdi_arena_matches_virtual_ram_pool_bit_for_bit() {
    let mut pool = VirtualRamPool::new();

    // Zero pages
    pool.alloc_page(&[0u8; PAGE_SIZE]);
    // CoW duplicate compressible pages
    let p1 = make_bdi_compressible_page(42);
    pool.alloc_page(&p1);
    pool.alloc_page(&p1);
    // Distinct BDI pages
    for s in 100..132 {
        pool.alloc_page(&make_bdi_compressible_page(s));
    }
    // Incompressible raw fallback pages + CoW twin
    let raw = make_incompressible_page(999);
    pool.alloc_page(&raw);
    pool.alloc_page(&raw);

    let arena = CompactBdiArena::from_pool(&pool);
    assert_eq!(arena.logical_pages(), pool.stats().logical_pages);

    for pid in 0..arena.logical_pages() {
        for word_idx in 0..(PAGE_SIZE / 8) {
            let off = word_idx * 8;
            let expected = pool.read_u64(PageId(pid as u32), off).unwrap();
            let actual = arena.read_u64(pid, off);
            assert_eq!(
                actual, expected,
                "mismatch at page {pid} offset {off}"
            );
        }
    }

    // Verify checksum parity across odd chain counts (37 chains, not divisible by 4, 8, or 16)
    let starts: Vec<usize> = (0..37).map(|i| i * 313 + 17).collect();
    let (chk_pool, lat_pool) = chase_serial_dependent(&pool, &starts, 73);
    let (chk_arena_ser, _) = chase_serial_arena(&arena, &starts, 73);
    let (chk_g4, _) = chase_amac_prefetched::<4>(&arena, &starts, 73);
    let (chk_g8, _) = chase_amac_prefetched::<8>(&arena, &starts, 73);
    let (chk_g16, lat_g16) = chase_amac_prefetched::<16>(&arena, &starts, 73);

    assert_ne!(chk_pool, 0);
    assert_eq!(chk_pool, chk_arena_ser);
    assert_eq!(chk_pool, chk_g4);
    assert_eq!(chk_pool, chk_g8);
    assert_eq!(chk_pool, chk_g16);
    assert!(!lat_pool.is_empty());
    assert!(!lat_g16.is_empty());

    // Edge cases: 0 chains / 0 steps / 1 chain
    assert_eq!(chase_amac_prefetched::<8>(&arena, &[], 10).0, 0);
    assert_eq!(chase_amac_prefetched::<8>(&arena, &[5], 0).0, 0);
    assert_eq!(
        chase_serial_dependent(&pool, &[19], 25).0,
        chase_amac_prefetched::<8>(&arena, &[19], 25).0
    );
}

#[test]
fn amac_dependent_pointer_chasing_hides_dram_latency() {
    // Build an ~18.5 MiB physical compressed BDI working set (12,288 logical 4 KB pages = 48 MiB logical,
    // > 3x larger than the 6 MiB L3 cache on Intel Core i5-8250U, while keeping total peak RAM ~38 MiB <= 64 MiB).
    const NUM_PAGES: usize = 12_288;
    const NUM_CHAINS: usize = 256;
    const STEPS_PER_CHAIN: usize = 256; // 65,536 true dependent DRAM hops per run

    let mut pool = VirtualRamPool::new();
    for i in 0..NUM_PAGES {
        let page = make_bdi_compressible_page((i as u64) + 1);
        pool.alloc_page(&page);
    }
    let pool_stats = pool.stats();
    let arena = CompactBdiArena::from_pool(&pool);

    println!(
        "\n[AMAC Working Set] logical = {:.2} MiB ({} pages), pool physical = {:.2} MiB, arena physical = {:.2} MiB (> 3x 6 MiB L3)",
        (pool_stats.logical_bytes as f64) / (1024.0 * 1024.0),
        NUM_PAGES,
        (pool_stats.physical_ram_bytes as f64) / (1024.0 * 1024.0),
        (arena.physical_bytes() as f64) / (1024.0 * 1024.0),
    );
    assert!(
        pool_stats.physical_ram_bytes + arena.physical_bytes() <= 60 * 1024 * 1024,
        "peak RAM must stay well within 64 MiB budget"
    );

    let total_u64s = NUM_PAGES * (PAGE_SIZE / 8);
    let start_slots: Vec<usize> = (0..NUM_CHAINS)
        .map(|c| ((c * 2654435761) ^ 0x5A5A_1234) % total_u64s)
        .collect();

    // Warm up TLB once
    let (warm_chk, _) = chase_amac_prefetched::<16>(&arena, &start_slots[..32], 32);
    assert_ne!(warm_chk, 0);

    let t0 = Instant::now();
    let (chk_serial_pool, lat_serial_pool) =
        chase_serial_dependent(&pool, &start_slots, STEPS_PER_CHAIN);
    let wall_serial_pool_ms = t0.elapsed().as_secs_f64() * 1e3;

    let t1 = Instant::now();
    let (chk_serial_arena, lat_serial_arena) =
        chase_serial_arena(&arena, &start_slots, STEPS_PER_CHAIN);
    let wall_serial_arena_ms = t1.elapsed().as_secs_f64() * 1e3;

    let t2 = Instant::now();
    let (chk_amac8, lat_amac8) =
        chase_amac_prefetched::<8>(&arena, &start_slots, STEPS_PER_CHAIN);
    let wall_amac8_ms = t2.elapsed().as_secs_f64() * 1e3;

    let t3 = Instant::now();
    let (chk_amac16, lat_amac16) =
        chase_amac_prefetched::<16>(&arena, &start_slots, STEPS_PER_CHAIN);
    let wall_amac16_ms = t3.elapsed().as_secs_f64() * 1e3;

    assert_eq!(chk_serial_pool, chk_serial_arena);
    assert_eq!(chk_serial_pool, chk_amac8);
    assert_eq!(chk_serial_pool, chk_amac16);

    let sum_pool = LatencySummary::from_samples(&lat_serial_pool);
    let sum_arena = LatencySummary::from_samples(&lat_serial_arena);
    let sum_amac8 = LatencySummary::from_samples(&lat_amac8);
    let sum_amac16 = LatencySummary::from_samples(&lat_amac16);

    let best_amac_p50 = sum_amac8.p50_ns.min(sum_amac16.p50_ns);
    let best_amac_wall = wall_amac8_ms.min(wall_amac16_ms);

    println!(
        "[AMAC Pointer Chasing: {} chains x {} dependent hops = {} hops]",
        NUM_CHAINS,
        STEPS_PER_CHAIN,
        NUM_CHAINS * STEPS_PER_CHAIN
    );
    println!(
        "  Serial VirtualRamPool : wall = {:6.2} ms | P50 = {:6.1} ns | P99 = {:6.1} ns | mean = {:6.1} ns",
        wall_serial_pool_ms, sum_pool.p50_ns, sum_pool.p99_ns, sum_pool.mean_ns
    );
    println!(
        "  Serial CompactArena   : wall = {:6.2} ms | P50 = {:6.1} ns | P99 = {:6.1} ns | mean = {:6.1} ns",
        wall_serial_arena_ms, sum_arena.p50_ns, sum_arena.p99_ns, sum_arena.mean_ns
    );
    println!(
        "  AMAC<8>  3-Stage Ring : wall = {:6.2} ms | P50 = {:6.1} ns | P99 = {:6.1} ns | mean = {:6.1} ns",
        wall_amac8_ms, sum_amac8.p50_ns, sum_amac8.p99_ns, sum_amac8.mean_ns
    );
    println!(
        "  AMAC<16> 3-Stage Ring : wall = {:6.2} ms | P50 = {:6.1} ns | P99 = {:6.1} ns | mean = {:6.1} ns",
        wall_amac16_ms, sum_amac16.p50_ns, sum_amac16.p99_ns, sum_amac16.mean_ns
    );
    println!(
        "  Speedup vs Serial Pool: {:.2}x wall ({:.2}x P50) | Speedup vs Serial Arena: {:.2}x wall ({:.2}x P50)",
        wall_serial_pool_ms / best_amac_wall,
        sum_pool.p50_ns / best_amac_p50,
        wall_serial_arena_ms / best_amac_wall,
        sum_arena.p50_ns / best_amac_p50,
    );

    // Release-mode performance assertions: AMAC must outperform serial dependent chasing
    if !cfg!(debug_assertions) {
        assert!(
            best_amac_p50 < sum_pool.p50_ns * 0.70,
            "expected AMAC P50 ({best_amac_p50:.1} ns) to beat serial pool P50 ({:.1} ns) by >1.4x",
            sum_pool.p50_ns
        );
        assert!(
            best_amac_p50 < sum_arena.p50_ns * 0.85,
            "expected AMAC P50 ({best_amac_p50:.1} ns) to beat serial arena P50 ({:.1} ns)",
            sum_arena.p50_ns
        );
    }
}

#[test]
fn concurrent_ram_pool_sharded_cow_correctness_and_scaling() {
    let pool = ConcurrentRamPool::new();
    assert_eq!(pool.shard_count(), NUM_SHARDS);

    // Populate all 64 shards with CoW-shared template clones:
    // In each shard s (0..64), allocate 16 identical copies of a shard-specific BDI template:
    // - Copy 0..8 (8 pages per shard = 512 pages total) stay IMMUTABLE CoW siblings (must never be corrupted!).
    // - Copy 8..16 (8 pages per shard = 512 pages total) will be mutated concurrently across 8 threads (512 exact CoW detaches!),
    //   and then overwritten a second time with unique non-CoW data (512 non-CoW writes -> must NOT increment cow_detaches!).
    let mut immutable_siblings: Vec<(usize, PageId)> = Vec::with_capacity(64 * 8);
    let mut mutable_targets: Vec<(usize, PageId)> = Vec::with_capacity(64 * 8);

    for shard_idx in 0..NUM_SHARDS {
        let tpl = make_bdi_compressible_page(10_000 + shard_idx as u64);
        for copy_idx in 0..16 {
            let pid = pool.alloc_page_in_shard(shard_idx, &tpl);
            assert_eq!(ConcurrentRamPool::decode_page_id(pid).0, shard_idx);
            if copy_idx < 8 {
                immutable_siblings.push((shard_idx, pid));
            } else {
                mutable_targets.push((shard_idx, pid));
            }
        }
    }

    let initial = pool.metrics();
    assert_eq!(initial.logical_pages, 64 * 16);
    assert_eq!(initial.cow_shared_pages, 64 * 16);
    assert_eq!(initial.unique_cow_frames, 64);
    assert_eq!(initial.cow_detaches, 0);

    // Run 8 concurrent threads doing mixed read_u64, read_page, CoW-detach write_page, and non-CoW write_page!
    const THREADS: usize = 8;
    let chunk_size = mutable_targets.len() / THREADS; // 64 targets per thread
    let imm_ref = &immutable_siblings;
    let pool_ref = &pool;

    let t_start = Instant::now();
    thread::scope(|s| {
        for tid in 0..THREADS {
            let my_targets = &mutable_targets[tid * chunk_size..(tid + 1) * chunk_size];
            s.spawn(move || {
                for (step, &(shard_idx, target_pid)) in my_targets.iter().enumerate() {
                    // 1. Concurrent read_u64 on immutable CoW siblings across multiple shards
                    for r in 0..16usize {
                        let (sib_shard, sib_pid) = imm_ref[(tid * 64 + step + r * 7) % imm_ref.len()];
                        let expected_page = make_bdi_compressible_page(10_000 + sib_shard as u64);
                        let off = ((step + r) % 512) * 8;
                        let expected_u64 =
                            u64::from_le_bytes(expected_page[off..off + 8].try_into().unwrap());
                        let got = pool_ref.read_u64(sib_pid, off).unwrap();
                        assert_eq!(got, expected_u64, "concurrent read_u64 mismatch");
                    }

                    // 2. Concurrent full 4 KB read_page on an immutable CoW sibling
                    let (sib_shard, sib_pid) = imm_ref[(tid * 31 + step) % imm_ref.len()];
                    let expected_full = make_bdi_compressible_page(10_000 + sib_shard as u64);
                    let got_full = pool_ref.read_page(sib_pid).unwrap();
                    assert_eq!(got_full, expected_full, "concurrent read_page torn/corrupted");

                    // 3. First write_page on `target_pid` -> MUST trigger an exact CoW detach!
                    let updated_a =
                        make_bdi_compressible_page(500_000 + (tid as u64) * 1000 + step as u64);
                    assert!(pool_ref.write_page(target_pid, &updated_a));

                    // 4. Second write_page on `target_pid` (now already detached unique BDI page!)
                    //    -> MUST NOT count as a second CoW detach!
                    let updated_b =
                        make_bdi_compressible_page(900_000 + (tid as u64) * 1000 + step as u64);
                    assert!(pool_ref.write_page(target_pid, &updated_b));

                    // Verify our written page and the shard's immutable sibling are completely isolated
                    assert_eq!(pool_ref.read_page(target_pid).unwrap(), updated_b);
                    let (_, same_shard_sib) = imm_ref[shard_idx * 8];
                    assert_eq!(
                        pool_ref.read_u64(same_shard_sib, 128).unwrap(),
                        u64::from_le_bytes(
                            make_bdi_compressible_page(10_000 + shard_idx as u64)[128..136]
                                .try_into()
                                .unwrap()
                        )
                    );
                }
            });
        }
    });
    let elapsed_8t_ms = t_start.elapsed().as_secs_f64() * 1e3;

    let after = pool.metrics();
    let expected_targets = (64 * 8) as u64; // 512 mutable pages
    // Per target: 16 sibling read_u64 + 1 sibling read_page + 1 target read_page + 1 same_shard_sib read_u64 = 19 reads
    assert_eq!(after.read_ops, expected_targets * 19);
    // Per target: 2 write_page calls = 1,024 writes total
    assert_eq!(after.write_ops, expected_targets * 2);
    // EXACTLY 512 CoW detaches (first write detached from CoW template; second write was already unique!)
    assert_eq!(after.cow_detaches, expected_targets);
    // Remaining 512 immutable pages (8 per shard) still share the 64 original CoW frames!
    assert_eq!(after.cow_shared_pages, 64 * 8);
    assert_eq!(after.unique_cow_frames, 64);

    let write_lat = pool.write_latency_summary();
    assert_eq!(write_lat.samples, (expected_targets * 2) as usize);
    assert!(write_lat.p50_ns > 0.0 && write_lat.p99_ns >= write_lat.p50_ns);

    // Also measure throughput scaling across 1, 2, 4, 8 threads on pure mixed read/CoW workload
    let mut thread_mops = Vec::new();
    for &nt in &[1usize, 2, 4, 8] {
        let ops_per_thread = 16_384usize / nt;
        let t0 = Instant::now();
        thread::scope(|s| {
            for tid in 0..nt {
                s.spawn(move || {
                    let mut acc = 0u64;
                    for i in 0..ops_per_thread {
                        let (_, pid) = imm_ref[(tid * 97 + i * 13) % imm_ref.len()];
                        acc = acc.wrapping_add(pool_ref.read_u64(pid, (i & 63) * 8).unwrap());
                    }
                    std::hint::black_box(acc);
                });
            }
        });
        let secs = t0.elapsed().as_secs_f64();
        let mops = (ops_per_thread * nt) as f64 / secs / 1e6;
        thread_mops.push((nt, mops));
    }

    println!(
        "\n[ConcurrentRamPool 64-Shard CoW Metrics (align={}, size={})]",
        align_of::<ConcurrentRamPool>(),
        size_of::<ConcurrentRamPool>()
    );
    println!(
        "  8-Thread Mixed CoW Torture: {:.2} ms | reads={} | writes={} | exact cow_detaches={} | capacity={:.2}x",
        elapsed_8t_ms,
        after.read_ops,
        after.write_ops,
        after.cow_detaches,
        after.capacity_multiplier,
    );
    println!(
        "  Write Page Latency (n={}): P50 = {:.0} ns | P95 = {:.0} ns | P99 = {:.0} ns | mean = {:.0} ns",
        write_lat.samples, write_lat.p50_ns, write_lat.p95_ns, write_lat.p99_ns, write_lat.mean_ns
    );
    println!("  Read_u64 Multi-Thread Scaling: {:?}", thread_mops);
}

#[test]
fn test_v5_content_routed_cross_thread_100pct_cow_and_bounded_latency_ring_and_mode67_arena() {
    use crate::sharded_pool::MAX_WRITE_LATENCY_SAMPLES_PER_SHARD;

    // 1. Cross-thread `alloc_page` CoW deduplication test:
    //    8 threads allocate 128 copies each (= 1,024 logical pages) of ONLY 4 distinct templates
    //    using `pool.alloc_page(&tpl)` (NOT `alloc_page_in_shard`!).
    //    Old round-robin lost 63/64 = 98.4% of CoW dedup (creating up to 256 frames);
    //    Content-hash shard routing MUST deduplicate 100% into EXACTLY 4 unique CoW frames!
    let pool = ConcurrentRamPool::new();
    let templates: Vec<[u8; PAGE_SIZE]> = (0..4u64)
        .map(|t| {
            let mut p = [0u8; PAGE_SIZE];
            // Include Mode 6 (NULL + 64-bit pointers) & Mode 7 (BF16 / u32 spans) lines!
            for line_idx in 0..64usize {
                let s = line_idx * 64;
                if line_idx % 2 == 0 {
                    // Mode 6: NULL + 64-bit pointers
                    let base_ptr = 0x0000_7FF9_1000_0000u64 + (t << 20) + (line_idx as u64) * 64;
                    for k in 0..8usize {
                        let w = if k % 3 == 0 { 0u64 } else { base_ptr + (k as u64) * 8 };
                        p[s + k * 8..s + (k + 1) * 8].copy_from_slice(&w.to_le_bytes());
                    }
                } else {
                    // Mode 7: BF16 FloatExpSplit activations
                    for m in 0..32usize {
                        let bf16: u16 = if m % 5 == 0 {
                            0x0000
                        } else {
                            (0x3Eu16 + ((m as u16) % 3)) << 8 | (((m * 17 + t as usize) & 0xFF) as u16)
                        };
                        p[s + m * 2..s + (m + 1) * 2].copy_from_slice(&bf16.to_le_bytes());
                    }
                }
            }
            p
        })
        .collect();

    let all_pids: std::sync::Mutex<Vec<(usize, PageId)>> = std::sync::Mutex::new(Vec::new());
    thread::scope(|s| {
        for tid in 0..8usize {
            let pool_ref = &pool;
            let tpls_ref = &templates;
            let out_ref = &all_pids;
            s.spawn(move || {
                let mut local = Vec::with_capacity(128);
                for i in 0..128usize {
                    let tpl_idx = (tid + i) & 3;
                    let pid = pool_ref.alloc_page(&tpls_ref[tpl_idx]);
                    local.push((tpl_idx, pid));
                }
                out_ref.lock().unwrap().extend(local);
            });
        }
    });

    let recorded = all_pids.into_inner().unwrap();
    assert_eq!(recorded.len(), 1024);
    assert_eq!(pool.allocated_page_count(), 1024);

    // Verify lock-free PageShardDirectory resolves every ordinal 0..1024
    for ord in 0..1024usize {
        let (sh, pid) = pool
            .resolve_allocated_ordinal(ord)
            .expect("directory ordinal must resolve");
        assert_eq!(sh, ConcurrentRamPool::decode_page_id(pid).0);
    }

    let m = pool.metrics();
    assert_eq!(m.logical_pages, 1024);
    assert_eq!(
        m.unique_cow_frames, 4,
        "Expected 100% cross-thread CoW dedup into 4 unique frames, got {}",
        m.unique_cow_frames
    );
    assert_eq!(m.cow_shared_pages, 1024);
    assert_eq!(m.bdi_compressed_pages, 0);
    assert_eq!(m.raw_pages, 0);

    // Verify bit-exact reads on all 1,024 CoW pages
    for &(tpl_idx, pid) in &recorded {
        assert_eq!(pool.read_page(pid).unwrap(), templates[tpl_idx]);
    }

    // 2. Verify `CompactBdiArena` lockstep with Mode 6 & Mode 7 + 2 MiB HugePage alignment!
    let mut single_pool = VirtualRamPool::new();
    for i in 0..512usize {
        let mut p = templates[i & 3];
        p[8..16].copy_from_slice(&(0x0000_7FF9_1000_0008u64 + (i as u64) * 8).to_le_bytes());
        single_pool.alloc_page(&p);
    }
    let arena = CompactBdiArena::from_pool(&single_pool);
    assert!(
        arena.is_2m_aligned(),
        "CompactBdiArena slab must be 2 MiB HugePage-aligned"
    );
    assert!(arena.slab_backing().is_some());
    let starts: Vec<usize> = (0..32).map(|c| c * 113 + 7).collect();
    let (chk_ser, _) = chase_serial_dependent(&single_pool, &starts, 64);
    let (chk_amac, _) = chase_amac_prefetched::<8>(&arena, &starts, 64);
    assert_eq!(chk_ser, chk_amac, "CompactBdiArena Mode 6/7 AMAC parity mismatch");

    // 3. Verify `write_latencies_ns` ring-buffer cap prevents unbounded RAM growth!
    let ring_pid = pool.alloc_page_in_shard(0, &[0u8; PAGE_SIZE]);
    let mut tiny_mut = [0u8; PAGE_SIZE];
    let total_writes = MAX_WRITE_LATENCY_SAMPLES_PER_SHARD * 3 + 137;
    for w in 0..total_writes {
        tiny_mut[0..8].copy_from_slice(&(w as u64).to_le_bytes());
        assert!(pool.write_page(ring_pid, &tiny_mut));
    }
    let samples = pool.write_latency_samples_ns();
    assert_eq!(
        samples.len(),
        MAX_WRITE_LATENCY_SAMPLES_PER_SHARD,
        "write_latencies_ns must be strictly capped at {MAX_WRITE_LATENCY_SAMPLES_PER_SHARD}"
    );
    assert_eq!(pool.metrics().write_ops, total_writes as u64);

    // 4. Edge cases: empty CompactBdiArena (0 pages) and out-of-bounds PageId on ConcurrentRamPool
    let empty_arena = CompactBdiArena::from_pages(&[]);
    assert_eq!(empty_arena.logical_pages(), 0);
    assert_eq!(empty_arena.physical_bytes(), 0);
    assert!(empty_arena.is_2m_aligned());
    assert_eq!(chase_amac_prefetched::<8>(&empty_arena, &[0], 16).0, 0);
    assert_eq!(chase_serial_arena(&empty_arena, &[0], 16).0, 0);

    let bogus_pid = ConcurrentRamPool::encode_page_id(7, PageId(999_999));
    assert!(pool.read_u64(bogus_pid, 0).is_none());
    assert!(pool.read_cache_line(bogus_pid, 0).is_none());
    assert!(pool.read_page(bogus_pid).is_none());
    assert!(!pool.write_page(bogus_pid, &tiny_mut));
    assert!(pool.resolve_allocated_ordinal(999_999).is_none());

    // 5. Concurrent directory linearizability race test:
    //    4 writer threads rapidly call `alloc_page` across chunk boundaries while 4 reader threads
    //    continuously poll `0..pool.allocated_page_count()` -> `resolve_allocated_ordinal` MUST NEVER return `None`!
    let race_pool = ConcurrentRamPool::new();
    let done = std::sync::atomic::AtomicBool::new(false);
    thread::scope(|s| {
        for w_tid in 0..4usize {
            let p_ref = &race_pool;
            let tpls_ref = &templates;
            let done_ref = &done;
            s.spawn(move || {
                for i in 0..512usize {
                    let _ = p_ref.alloc_page(&tpls_ref[(w_tid + i) & 3]);
                }
                if w_tid == 3 {
                    done_ref.store(true, std::sync::atomic::Ordering::Release);
                }
            });
        }
        for _ in 0..4usize {
            let p_ref = &race_pool;
            let done_ref = &done;
            s.spawn(move || {
                while !done_ref.load(std::sync::atomic::Ordering::Acquire) {
                    let n = p_ref.allocated_page_count();
                    if n > 0 {
                        let probe = n - 1;
                        assert!(
                            p_ref.resolve_allocated_ordinal(probe).is_some(),
                            "linearizability violation: ordinal {probe} < count {n} resolved to None!"
                        );
                    }
                }
            });
        }
    });
    assert_eq!(race_pool.allocated_page_count(), 2048);

    // 6. Verify `encode_page_id` guards against 26-bit shard-local PageId truncation overflow
    let overflow_res = std::panic::catch_unwind(|| {
        let _ = ConcurrentRamPool::encode_page_id(0, PageId(1u32 << 26));
    });
    assert!(overflow_res.is_err(), "encode_page_id must reject >= 2^26 shard-local PageId");

    // 7. Verify `CompactBdiArena::from_pool` does NOT pollute `VirtualRamPool`'s CLOCK eviction state
    let mut ev_pool = VirtualRamPool::new();
    let p_a = ev_pool.alloc_page(&make_bdi_compressible_page(1));
    let p_b = ev_pool.alloc_page(&make_bdi_compressible_page(2));
    assert!(ev_pool.read_u64(p_a, 0).is_some()); // p_a is HOT, p_b is COLD
    let _snap = CompactBdiArena::from_pool(&ev_pool);
    let evicted = ev_pool.evict_coldest_pages(1);
    assert_eq!(evicted[0].0, p_b, "from_pool snapshot must not clobber CLOCK eviction order");
}
