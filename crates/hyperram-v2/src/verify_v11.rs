// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Suite 1: `verify-v11` — Unassailable v1.1 Verification.
//!
//! Covers:
//! - (1a) 60-Second Sustained Thermal & RAPL Energy Benchmark (512 MiB SplitPlanePfor 8T + 10s Raw 8T)
//! - (1b) Progressive Dataset Scale Sweep (128 MiB -> 512 MiB -> 1 GiB -> 2 GiB -> 4 GiB Logical)
//! - (1c) True Dependent Pointer-Chasing (P50 / P90 / P99 / P99.9 ns) over 64 MiB (16,384 pages)
//! - (1d) Multi-Threaded Sharded CoW Contention (1T, 4T, 8T)
//! - (1e) Real Hardware SSD Confrontation (C: & D:, 16 MiB safe flushed test, auto-cleaned)
//! - (1f) Windows Optimizer Commit/Fault/I/O Audit

use std::fs::OpenOptions;
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;
use std::time::Instant;

use hyperram_algebra::SplitPlanePfor;
use hyperram_bitslice::raw_avx2_sum_u64;
use hyperram_pool::bdi::PAGE_SIZE;
use hyperram_pool::{PageId, VirtualRamPool};
use hyperram_prefetch::amac::dependent_advance;
use hyperram_prefetch::{
    chase_amac_prefetched, chase_serial_arena, chase_serial_dependent, CompactBdiArena,
    ConcurrentRamPool,
};
use hyperram_profiler::{
    compute_latency_stats, profile_closure, query_volume_disk_perf, run_sustained_profile,
    SustainedSample,
};
use hyperram_win11::{query_system_ram, trim_current_process_working_set};
use nand_womv::{NandConfig, QlcNandSimulator};

use crate::common::{
    os_snapshot_or_default, parallel_map_slices, print_mem_checkpoint, SplitMix64, TempDirGuard,
    GIB, MIB,
};

pub fn run() {
    println!("================================================================================");
    println!("  HYPERRAM v2 — SUITE 1: `verify-v11` UNASSAILABLE HARDWARE VERIFICATION");
    println!("================================================================================");
    print_mem_checkpoint("verify-v11 start");

    run_1a_sustained_60s();
    print_mem_checkpoint("after 1a");

    run_1b_scale_sweep();
    print_mem_checkpoint("after 1b");

    run_1c_pointer_chasing();
    print_mem_checkpoint("after 1c");

    run_1d_sharded_cow();
    print_mem_checkpoint("after 1d");

    run_1e_ssd_confrontation();
    print_mem_checkpoint("after 1e");

    run_1f_win11_audit();
    print_mem_checkpoint("after 1f");
}

fn build_split_plane_shards(total_elems: usize, num_shards: usize) -> (Vec<SplitPlanePfor>, u64) {
    let per_shard = total_elems / num_shards;
    let mut shards = Vec::with_capacity(num_shards);
    let mut expected_sum = 0u64;

    for s in 0..num_shards {
        let len = if s + 1 == num_shards {
            total_elems - s * per_shard
        } else {
            per_shard
        };
        let mut buf = Vec::with_capacity(len);
        let base_idx = (s * per_shard) as u64;
        for i in 0..len {
            let v = 100_000u32 + (((base_idx + i as u64) * 17 + 3) & 0x0FFF) as u32;
            expected_sum += v as u64;
            buf.push(v);
        }
        shards.push(SplitPlanePfor::from_slice(&buf));
        drop(buf);
    }
    (shards, expected_sum)
}

fn summarize_sustained(
    label: &str,
    samples: &[SustainedSample],
    total_wall_sec: f64,
    total_logical_bytes: u64,
    total_tuples: u64,
    phys_to_logical_ratio: f64,
    pkg_joules: f64,
    core_joules: f64,
    dram_joules: f64,
    page_faults: u64,
) {
    let n = samples.len().max(1) as f64;
    let mut min_gb_s = f64::INFINITY;
    let mut max_gb_s = 0.0f64;
    let mut sum_gb_s = 0.0f64;
    let mut sum_freq = 0.0f64;
    let mut sum_dram_w = 0.0f64;
    let mut sum_core_w = 0.0f64;
    let mut sum_pkg_w = 0.0f64;

    for s in samples {
        min_gb_s = min_gb_s.min(s.logical_gb_s);
        max_gb_s = max_gb_s.max(s.logical_gb_s);
        sum_gb_s += s.logical_gb_s;
        sum_freq += s.freq_ghz;
        sum_dram_w += s.dram_watts;
        sum_core_w += s.core_watts;
        sum_pkg_w += s.pkg_watts;
    }

    let mean_gb_s = sum_gb_s / n;
    let var = samples
        .iter()
        .map(|s| (s.logical_gb_s - mean_gb_s).powi(2))
        .sum::<f64>()
        / n;
    let stddev_gb_s = var.sqrt();
    let mean_phys_gb_s = mean_gb_s * phys_to_logical_ratio;
    let mean_freq_ghz = sum_freq / n;
    let mean_dram_w = sum_dram_w / n;
    let mean_core_w = sum_core_w / n;
    let mean_pkg_w = sum_pkg_w / n;
    let total_logical_gb = total_logical_bytes as f64 * 1e-9;
    let gb_per_pkg_j = if pkg_joules > 0.0 {
        total_logical_gb / pkg_joules
    } else {
        0.0
    };
    let wall_cycles_per_tuple = if total_tuples > 0 {
        (mean_freq_ghz * 1e9 * total_wall_sec) / (total_tuples as f64)
    } else {
        0.0
    };

    println!("\n  --- {label} Summary ({:.2}s) ---", total_wall_sec);
    println!(
        "  Logical GB/s : Mean={:.2} | Min={:.2} | Max={:.2} | StdDev={:.2}",
        mean_gb_s, min_gb_s, max_gb_s, stddev_gb_s
    );
    println!(
        "  Physical DRAM: Mean={:.2} GB/s (phys/log ratio={:.3}x) | CPU Freq={:.3} GHz",
        mean_phys_gb_s, phys_to_logical_ratio, mean_freq_ghz
    );
    println!(
        "  RAPL DRAM    : {:.2} J ({:.2} W avg) | PP0 Core: {:.2} J ({:.2} W avg) | PKG: {:.2} J ({:.2} W avg)",
        dram_joules, mean_dram_w, core_joules, mean_core_w, pkg_joules, mean_pkg_w
    );
    println!(
        "  Efficiency   : {:.3} Logical GB / Pkg Joule | {:.4} Wall-Cycles/Tuple | PageFaults={}",
        gb_per_pkg_j, wall_cycles_per_tuple, page_faults
    );
}

// ============================================================================
// (1a) 60-Second Sustained Thermal & RAPL Energy Benchmark
// ============================================================================
fn run_1a_sustained_60s() {
    println!("\n[1a] 60-Second Sustained Thermal & RAPL Energy Benchmark (512 MiB Logical, 8T AVX2)");
    let logical_bytes = 512 * MIB;
    let total_elems = logical_bytes / 4; // 134,217,728 u32s
    let num_shards = 8;

    let (shards, expected_sum) = build_split_plane_shards(total_elems, num_shards);
    let phys_bytes: usize = shards.iter().map(|s| s.compressed_bytes()).sum();
    let phys_ratio = phys_bytes as f64 / logical_bytes as f64;
    println!(
        "  Built 8 SplitPlanePfor shards: Logical={:.1} MiB, Physical={:.1} MiB ({:.2}x)",
        logical_bytes as f64 / MIB as f64,
        phys_bytes as f64 / MIB as f64,
        logical_bytes as f64 / phys_bytes as f64
    );

    let mut total_iters = 0u64;
    let mut sink = 0u64;
    let (samples_sp, prof_sp) = profile_closure(|| {
        run_sustained_profile(60, || {
            let partial = parallel_map_slices(&shards, 8, |_, shard| shard.sum_u64());
            let s: u64 = partial.into_iter().sum();
            assert_eq!(s, expected_sum);
            sink ^= s;
            total_iters += 1;
            logical_bytes
        })
    });
    std::hint::black_box(sink);

    println!("  [SplitPlanePfor 8T 60s] 5-second interval log:");
    println!("    Sec | Logical GB/s | Freq GHz | DRAM W | Core W | Pkg W  | PageFaults");
    for s in &samples_sp {
        if (s.sec_idx + 1) % 5 == 0 || s.sec_idx == 0 {
            println!(
                "    {:>3} | {:>12.2} | {:>8.3} | {:>6.2} | {:>6.2} | {:>6.2} | {:>10}",
                s.sec_idx + 1,
                s.logical_gb_s,
                s.freq_ghz,
                s.dram_watts,
                s.core_watts,
                s.pkg_watts,
                s.page_faults
            );
        }
    }

    let sp_total_bytes = total_iters * (logical_bytes as u64);
    let sp_total_tuples = total_iters * (total_elems as u64);
    summarize_sustained(
        "SplitPlanePfor 8T (60s)",
        &samples_sp,
        prof_sp.wall_sec,
        sp_total_bytes,
        sp_total_tuples,
        phys_ratio,
        prof_sp.pkg_joules,
        prof_sp.core_pp0_joules,
        prof_sp.dram_joules,
        prof_sp.page_fault_delta,
    );
    let sp_gb_per_j = (sp_total_bytes as f64 * 1e-9) / prof_sp.pkg_joules.max(1e-9);

    drop(shards);

    // 10-second Raw Vec<u32> AVX2 8-thread reference window
    println!("\n  Running 10-second Raw Vec<u32> AVX2 8T reference window (512 MiB)...");
    let mut raw_vec = Vec::with_capacity(total_elems);
    for i in 0..total_elems {
        raw_vec.push(100_000u32 + (((i as u64) * 17 + 3) & 0x0FFF) as u32);
    }
    let chunk_len = total_elems / 8;
    let raw_slices: Vec<&[u32]> = raw_vec.chunks(chunk_len).collect();

    let mut raw_iters = 0u64;
    let mut raw_sink = 0u64;
    let (samples_raw, prof_raw) = profile_closure(|| {
        run_sustained_profile(10, || {
            let partial = parallel_map_slices(&raw_slices, 8, |_, sl| raw_avx2_sum_u64(sl));
            let s: u64 = partial.into_iter().sum();
            assert_eq!(s, expected_sum);
            raw_sink ^= s;
            raw_iters += 1;
            logical_bytes
        })
    });
    std::hint::black_box(raw_sink);

    for s in &samples_raw {
        if (s.sec_idx + 1) % 5 == 0 || s.sec_idx == 0 {
            println!(
                "    Raw Sec {:>2} | {:.2} GB/s | {:.3} GHz | Pkg {:.2} W | PF {}",
                s.sec_idx + 1,
                s.logical_gb_s,
                s.freq_ghz,
                s.pkg_watts,
                s.page_faults
            );
        }
    }

    let raw_total_bytes = raw_iters * (logical_bytes as u64);
    let raw_total_tuples = raw_iters * (total_elems as u64);
    summarize_sustained(
        "Raw Vec<u32> AVX2 8T (10s)",
        &samples_raw,
        prof_raw.wall_sec,
        raw_total_bytes,
        raw_total_tuples,
        1.0,
        prof_raw.pkg_joules,
        prof_raw.core_pp0_joules,
        prof_raw.dram_joules,
        prof_raw.page_fault_delta,
    );
    let raw_gb_per_j = (raw_total_bytes as f64 * 1e-9) / prof_raw.pkg_joules.max(1e-9);
    if raw_gb_per_j > 0.0 {
        println!(
            "  >> Energy Efficiency Ratio (SplitPlanePfor vs Raw): {:.2}x Logical GB/Package Joule",
            sp_gb_per_j / raw_gb_per_j
        );
    }

    drop(raw_vec);
}

// ============================================================================
// (1b) Progressive Dataset Scale Sweep (128 MiB -> 512 MiB -> 1 GiB -> 2 GiB -> 4 GiB)
// ============================================================================
fn run_1b_scale_sweep() {
    println!("\n[1b] Progressive Dataset Scale Sweep (128 MiB -> 512 MiB -> 1 GiB -> 2 GiB -> 4 GiB Logical)");
    println!("  Scale     | Engine                 | Ingest GB/s | Scan GB/s | Phys RAM MiB | PageFaultDelta");
    println!("  ----------+------------------------+-------------+-----------+--------------+---------------");

    let scales: [(&str, usize); 5] = [
        ("128 MiB", 128 * MIB),
        ("512 MiB", 512 * MIB),
        ("1 GiB", 1 * GIB),
        ("2 GiB", 2 * GIB),
        ("4 GiB", 4 * GIB),
    ];

    for &(label, logical_bytes) in &scales {
        let total_elems = logical_bytes / 4;

        // 1. Raw Vec<u32> only at 128 MiB and 512 MiB (anti-paging cap)
        if logical_bytes <= 512 * MIB {
            let mut raw = Vec::new();
            let (_, prof_in) = profile_closure(|| {
                raw = Vec::with_capacity(total_elems);
                for i in 0..total_elems {
                    raw.push(100_000u32 + ((i as u32) & 0x0FFF));
                }
            });
            let chunk = (total_elems / 8).max(1);
            let slices: Vec<&[u32]> = raw.chunks(chunk).collect();
            let (sum, prof_scan) = profile_closure(|| {
                let p = parallel_map_slices(&slices, 8, |_, sl| raw_avx2_sum_u64(sl));
                p.into_iter().sum::<u64>()
            });
            std::hint::black_box(sum);
            let in_gbs = (logical_bytes as f64 * 1e-9) / prof_in.wall_sec.max(1e-9);
            let sc_gbs = (logical_bytes as f64 * 1e-9) / prof_scan.wall_sec.max(1e-9);
            println!(
                "  {:<9} | {:<22} | {:>11.2} | {:>9.2} | {:>12.1} | {:>14}",
                label,
                "Raw Vec<u32> 8T",
                in_gbs,
                sc_gbs,
                logical_bytes as f64 / MIB as f64,
                prof_in.page_fault_delta + prof_scan.page_fault_delta
            );
            drop(raw);
        }

        // 2. SplitPlanePfor (resident up to 2 GiB = 768 MiB phys; streaming 512 MiB windows at 4 GiB = 192 MiB phys)
        if logical_bytes <= 2 * GIB {
            let chunk_elems = 16 * MIB / 4; // 4M elems (16 MiB logical) per shard
            let num_shards = (total_elems / chunk_elems).max(8);
            let per_shard = total_elems / num_shards;
            let mut shards = Vec::with_capacity(num_shards);
            let mut gen_buf = vec![0u32; per_shard];

            let (_, prof_in) = profile_closure(|| {
                for s in 0..num_shards {
                    let base_i = s * per_shard;
                    for (j, slot) in gen_buf.iter_mut().enumerate() {
                        *slot = 100_000u32 + (((base_i + j) as u32) & 0x0FFF);
                    }
                    shards.push(SplitPlanePfor::from_slice(&gen_buf));
                }
            });
            drop(gen_buf);

            let phys_bytes: usize = shards.iter().map(|s| s.compressed_bytes()).sum();
            let (sum, prof_scan) = profile_closure(|| {
                let p = parallel_map_slices(&shards, 8, |_, sh| sh.sum_u64());
                p.into_iter().sum::<u64>()
            });
            std::hint::black_box(sum);
            let in_gbs = (logical_bytes as f64 * 1e-9) / prof_in.wall_sec.max(1e-9);
            let sc_gbs = (logical_bytes as f64 * 1e-9) / prof_scan.wall_sec.max(1e-9);
            println!(
                "  {:<9} | {:<22} | {:>11.2} | {:>9.2} | {:>12.1} | {:>14}",
                label,
                "SplitPlanePfor 8T",
                in_gbs,
                sc_gbs,
                phys_bytes as f64 / MIB as f64,
                prof_in.page_fault_delta + prof_scan.page_fault_delta
            );
            drop(shards);
        } else {
            // 4 GiB streaming-window SplitPlanePfor (8 x 512 MiB passes -> <= 208 MiB physical peak)
            let window_bytes = 512 * MIB;
            let window_elems = window_bytes / 4;
            let num_shards = 8;
            let per_shard = window_elems / num_shards;
            let mut gen_buf = vec![0u32; per_shard];
            let mut ingest_sec = 0.0f64;
            let mut scan_sec = 0.0f64;
            let mut total_pf = 0u64;
            let mut max_phys = 0usize;
            let mut total_sum = 0u64;

            for pass in 0..8usize {
                let mut shards = Vec::with_capacity(num_shards);
                let (_, prof_in) = profile_closure(|| {
                    for s in 0..num_shards {
                        let base_i = pass * window_elems + s * per_shard;
                        for (j, slot) in gen_buf.iter_mut().enumerate() {
                            *slot = 100_000u32 + (((base_i + j) as u32) & 0x0FFF);
                        }
                        shards.push(SplitPlanePfor::from_slice(&gen_buf));
                    }
                });
                let phys_bytes: usize = shards.iter().map(|s| s.compressed_bytes()).sum();
                max_phys = max_phys.max(phys_bytes);
                let (s_part, prof_sc) = profile_closure(|| {
                    let p = parallel_map_slices(&shards, 8, |_, sh| sh.sum_u64());
                    p.into_iter().sum::<u64>()
                });
                total_sum = total_sum.wrapping_add(s_part);
                ingest_sec += prof_in.wall_sec;
                scan_sec += prof_sc.wall_sec;
                total_pf += prof_in.page_fault_delta + prof_sc.page_fault_delta;
                drop(shards);
            }
            drop(gen_buf);
            std::hint::black_box(total_sum);
            let in_gbs = (logical_bytes as f64 * 1e-9) / ingest_sec.max(1e-9);
            let sc_gbs = (logical_bytes as f64 * 1e-9) / scan_sec.max(1e-9);
            println!(
                "  {:<9} | {:<22} | {:>11.2} | {:>9.2} | {:>12.1} | {:>14}",
                label,
                "SplitPlanePfor (Stream)",
                in_gbs,
                sc_gbs,
                max_phys as f64 / MIB as f64,
                total_pf
            );
        }

        // 3. VirtualRamPool (BDI + CoW + Zero-page compression, resident up to 4 GiB inside <= 950 MiB!)
        let num_pages = logical_bytes / PAGE_SIZE;
        let mut pool = VirtualRamPool::new();
        // Pre-build 4 page templates: zero, CoW-shared pattern, and 2 BDI-compressible templates
        let zero_page = [0u8; PAGE_SIZE];
        let mut cow_page = [0u8; PAGE_SIZE];
        for (i, b) in cow_page.iter_mut().enumerate() {
            *b = ((i * 7 + 13) & 0xFF) as u8;
        }
        let mut bdi_page = [0u8; PAGE_SIZE];
        for (i, chunk) in bdi_page.chunks_exact_mut(8).enumerate() {
            let val = 0x1000_0000_0000_0000u64 + (i as u64 & 0xFF);
            chunk.copy_from_slice(&val.to_le_bytes());
        }

        let (_, prof_in) = profile_closure(|| {
            for p in 0..num_pages {
                match p % 10 {
                    0..=2 => {
                        pool.alloc_page(&zero_page);
                    }
                    3..=6 => {
                        pool.alloc_page(&cow_page);
                    }
                    _ => {
                        // Slightly vary 1 word per 64th page to exercise BDI compression
                        if p % 64 == 5 {
                            let mut tmp = bdi_page;
                            tmp[0..8].copy_from_slice(&(p as u64).to_le_bytes());
                            pool.alloc_page(&tmp);
                        } else {
                            pool.alloc_page(&bdi_page);
                        }
                    }
                }
            }
        });
        let stats = pool.stats();
        let (scan_acc, prof_sc) = profile_closure(|| {
            let mut acc = 0u64;
            // Read 1 u64 per cache line across strided pages to measure pool read throughput
            let step = (num_pages / 16384).max(1);
            let mut idx = 0usize;
            while idx < num_pages {
                acc = acc.wrapping_add(pool.read_u64(PageId(idx as u32), 0).unwrap_or(0));
                idx += step;
            }
            acc
        });
        std::hint::black_box(scan_acc);
        let sampled_bytes = ((num_pages + (num_pages / 16384).max(1) - 1) / (num_pages / 16384).max(1)) * 8;
        let in_gbs = (logical_bytes as f64 * 1e-9) / prof_in.wall_sec.max(1e-9);
        let sc_mops = (sampled_bytes as f64 / 8.0 * 1e-6) / prof_sc.wall_sec.max(1e-9);
        println!(
            "  {:<9} | {:<22} | {:>11.2} | {:>6.2}M/s | {:>12.1} | {:>14}",
            label,
            "VirtualRamPool (BDI)",
            in_gbs,
            sc_mops,
            stats.physical_ram_bytes as f64 / MIB as f64,
            prof_in.page_fault_delta + prof_sc.page_fault_delta
        );
        drop(pool);
    }
}

// ============================================================================
// (1c) True Dependent Pointer-Chasing (P50 / P90 / P99 / P99.9 ns)
// ============================================================================
fn run_1c_pointer_chasing() {
    println!("\n[1c] True Dependent Pointer-Chasing (64 MiB = 16,384 Pages, Out-of-L3)");
    const PAGES: usize = 16_384;
    const LOGICAL_BYTES: usize = PAGES * PAGE_SIZE; // 64 MiB
    const TOTAL_U64S: usize = LOGICAL_BYTES / 8;

    // Build deterministic BDI-compressible pages
    let mut pages = Vec::with_capacity(PAGES);
    let mut raw_u64s = Vec::with_capacity(TOTAL_U64S);
    let mut rng = SplitMix64::new(0x2026_1211_BEEF);

    for p in 0..PAGES {
        let mut page = [0u8; PAGE_SIZE];
        let base = 0x4000_0000_0000_0000u64 + ((p as u64) << 12);
        for w in 0..(PAGE_SIZE / 8) {
            let val = base + (rng.next_u64() & 0xFFFF);
            page[w * 8..(w + 1) * 8].copy_from_slice(&val.to_le_bytes());
            raw_u64s.push(val);
        }
        pages.push(page);
    }

    let mut pool = VirtualRamPool::new();
    for page in &pages {
        pool.alloc_page(page);
    }
    let arena = CompactBdiArena::from_pool(&pool);
    drop(pages);

    let num_chains = 4096usize;
    let steps_per_chain = 32usize;
    let start_slots: Vec<usize> = (0..num_chains)
        .map(|i| (i.wrapping_mul(2654435761)) % TOTAL_U64S)
        .collect();

    // 1. Raw Vec<u64> dependent pointer-chasing
    let mut raw_lats = Vec::with_capacity(num_chains / 2);
    let mut raw_checksum = 0u64;
    let chains_per_sample = (64 / steps_per_chain).max(1);
    let mut batch_start = Instant::now();
    let mut batch_hops = 0usize;
    for (c_idx, &slot) in start_slots.iter().enumerate() {
        if batch_hops == 0 {
            batch_start = Instant::now();
        }
        let mut idx = (slot + c_idx * 13) % TOTAL_U64S;
        let mut byte_idx = idx * 8;
        let mut acc = 0x9E37_79B9_7F4A_7C15u64 ^ (c_idx as u64);
        for step in 0..steps_per_chain {
            idx = byte_idx >> 3;
            let val = raw_u64s[idx];
            byte_idx = dependent_advance(val, &mut acc, step, TOTAL_U64S);
        }
        let mut z = acc;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        raw_checksum = raw_checksum.wrapping_add(z ^ (z >> 31));
        batch_hops += steps_per_chain;
        if ((c_idx + 1) % chains_per_sample == 0) || (c_idx + 1 == start_slots.len()) {
            raw_lats.push((batch_start.elapsed().as_secs_f64() * 1e9) / (batch_hops as f64));
            batch_hops = 0;
        }
    }
    let raw_stats = compute_latency_stats(&mut raw_lats);

    // 2. Serial VirtualRamPool
    let (chk_pool, mut lats_pool) = chase_serial_dependent(&pool, &start_slots, steps_per_chain);
    let stats_pool = compute_latency_stats(&mut lats_pool);

    // 3. Serial CompactBdiArena
    let (chk_arena, mut lats_arena) = chase_serial_arena(&arena, &start_slots, steps_per_chain);
    let stats_arena = compute_latency_stats(&mut lats_arena);

    // 4. AMAC Prefetched GROUP=8
    let (chk_amac8, mut lats_amac8) =
        chase_amac_prefetched::<8>(&arena, &start_slots, steps_per_chain);
    let stats_amac8 = compute_latency_stats(&mut lats_amac8);

    // 5. AMAC Prefetched GROUP=16
    let (chk_amac16, mut lats_amac16) =
        chase_amac_prefetched::<16>(&arena, &start_slots, steps_per_chain);
    let stats_amac16 = compute_latency_stats(&mut lats_amac16);

    assert_eq!(chk_pool, chk_arena, "Serial pool vs arena checksum mismatch");
    assert_eq!(chk_pool, chk_amac8, "AMAC-8 checksum mismatch");
    assert_eq!(chk_pool, chk_amac16, "AMAC-16 checksum mismatch");

    println!(
        "  Arena Physical: {:.2} MiB vs Raw 64.00 MiB ({:.2}x) | Checksum=0x{:016X} (Bit-Exact)",
        arena.physical_bytes() as f64 / MIB as f64,
        LOGICAL_BYTES as f64 / arena.physical_bytes() as f64,
        chk_pool
    );
    println!("  Engine                    |  P50 ns |  P90 ns |  P99 ns | P99.9 ns | Mean ns");
    println!("  --------------------------+---------+---------+---------+----------+--------");
    for (name, st) in [
        ("Raw Vec<u64> (64 MiB)", raw_stats),
        ("Serial VirtualRamPool", stats_pool),
        ("Serial CompactBdiArena", stats_arena),
        ("AMAC Prefetch (GROUP=8)", stats_amac8),
        ("AMAC Prefetch (GROUP=16)", stats_amac16),
    ] {
        println!(
            "  {:<25} | {:>7.1} | {:>7.1} | {:>7.1} | {:>8.1} | {:>7.1}",
            name, st.p50_ns, st.p90_ns, st.p99_ns, st.p999_ns, st.mean_ns
        );
    }

    drop(raw_u64s);
    drop(arena);
    drop(pool);
}

// ============================================================================
// (1d) Multi-Threaded Sharded CoW Contention (1T, 4T, 8T)
// ============================================================================
fn run_1d_sharded_cow() {
    println!("\n[1d] Multi-Threaded Sharded CoW Contention (64 Shards, 1T / 4T / 8T)");
    const NUM_PAGES: usize = 4096;
    const OPS_PER_THREAD: usize = 50_000;

    println!("  Workload            | Threads |  Mops/s | Write P50 ns | Write P99 ns | CoW Detaches");
    println!("  --------------------+---------+---------+--------------+--------------+-------------");

    for &(label, write_pct, cow_mode) in &[
        ("95% Read / 5% Write", 5usize, false),
        ("50% Read / 50% Write", 50usize, false),
        ("100% CoW Detach", 100usize, true),
    ] {
        for &threads in &[1usize, 4usize, 8usize] {
            let pool = ConcurrentRamPool::new();
            let mut template_page = [0u8; PAGE_SIZE];
            for (i, b) in template_page.iter_mut().enumerate() {
                *b = (i.wrapping_mul(31) & 0xFF) as u8;
            }
            let mut page_ids = Vec::with_capacity(NUM_PAGES);
            for p in 0..NUM_PAGES {
                if cow_mode {
                    // Allocate identical template pages in same shards to force CoW sharing
                    page_ids.push(pool.alloc_page_in_shard(p % 64, &template_page));
                } else {
                    let mut unique = template_page;
                    unique[0..8].copy_from_slice(&(p as u64).to_le_bytes());
                    page_ids.push(pool.alloc_page(&unique));
                }
            }

            let ops = if cow_mode {
                (NUM_PAGES / threads).max(1)
            } else {
                OPS_PER_THREAD
            };
            let t0 = Instant::now();
            std::thread::scope(|s| {
                for t in 0..threads {
                    let pool_ref = &pool;
                    let ids_ref = &page_ids;
                    s.spawn(move || {
                        let mut rng = SplitMix64::new(0xCAFE_0000 + t as u64);
                        let mut new_page = [0u8; PAGE_SIZE];
                        for op_i in 0..ops {
                            if cow_mode {
                                let idx = t * ops + op_i;
                                new_page[0..8].copy_from_slice(&(idx as u64 + 1).to_le_bytes());
                                pool_ref.write_page(ids_ref[idx], &new_page);
                            } else {
                                let idx = (rng.next_u32() as usize) % NUM_PAGES;
                                if (rng.next_u32() as usize % 100) < write_pct {
                                    new_page[0..8]
                                        .copy_from_slice(&rng.next_u64().to_le_bytes());
                                    pool_ref.write_page(ids_ref[idx], &new_page);
                                } else {
                                    let _ = pool_ref.read_u64(ids_ref[idx], 0);
                                }
                            }
                        }
                    });
                }
            });
            let elapsed = t0.elapsed().as_secs_f64();
            let total_ops = threads * ops;
            let mops_s = (total_ops as f64 * 1e-6) / elapsed.max(1e-9);
            let wlat = pool.write_latency_summary();
            let metrics = pool.metrics();

            println!(
                "  {:<19} | {:>6}T | {:>7.2} | {:>12.1} | {:>12.1} | {:>12}",
                label, threads, mops_s, wlat.p50_ns, wlat.p99_ns, metrics.cow_detaches
            );
            drop(pool);
        }
    }
}

// ============================================================================
// (1e) Real Hardware SSD Confrontation (C: & D:, 16 MiB safe flushed test)
// ============================================================================
fn run_ssd_probe_on_drive(drive_letter: char, base_dir: &Path) {
    let guard = match TempDirGuard::new(base_dir) {
        Ok(g) => g,
        Err(e) => {
            println!("  [Drive {drive_letter}:] Skipped (cannot create temp dir: {e})");
            return;
        }
    };

    const TOTAL_BYTES: usize = 16 * MIB;
    const NUM_4K: usize = TOTAL_BYTES / 4096; // 4,096 x 4 KB
    const SUPERBLOCK: usize = 2 * MIB;
    const NUM_2M: usize = TOTAL_BYTES / SUPERBLOCK; // 8 x 2 MB

    let buf_4k = vec![0xA5u8; 4096];
    let buf_2m = vec![0x5Au8; SUPERBLOCK];

    // 1. 4,096 x 4 KB random-offset sync_all() writes
    let rand_path = guard.path().join("probe_4k_sync.bin");
    let disk_before_4k = query_volume_disk_perf(drive_letter).ok();
    let os_before_4k = os_snapshot_or_default();
    let t0 = Instant::now();
    {
        let mut f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&rand_path)
            .expect("open 4K probe file");
        f.set_len(TOTAL_BYTES as u64).expect("preallocate 16 MiB");
        let mut rng = SplitMix64::new(0xD15C_4B00);
        for _ in 0..NUM_4K {
            let block_idx = (rng.next_u32() as usize) % NUM_4K;
            f.seek(SeekFrom::Start((block_idx * 4096) as u64)).unwrap();
            f.write_all(&buf_4k).unwrap();
            f.sync_all().unwrap();
        }
    }
    let dt_4k = t0.elapsed().as_secs_f64();
    let os_after_4k = os_snapshot_or_default();
    let disk_after_4k = query_volume_disk_perf(drive_letter).ok();
    let _ = std::fs::remove_file(&rand_path);

    let (disk_wops_4k, disk_wbytes_4k) = match (disk_before_4k, disk_after_4k) {
        (Some(b), Some(a)) => {
            let d = a.delta_since(&b);
            (d.write_count, d.bytes_written)
        }
        _ => (0, 0),
    };

    // 2. FlashStream 8 x 2 MiB aligned Superblock sync_all() writes
    let seq_path = guard.path().join("probe_2m_superblock.fls");
    let disk_before_2m = query_volume_disk_perf(drive_letter).ok();
    let os_before_2m = os_snapshot_or_default();
    let t1 = Instant::now();
    {
        let mut f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&seq_path)
            .expect("open 2M probe file");
        for _ in 0..NUM_2M {
            f.write_all(&buf_2m).unwrap();
            f.sync_all().unwrap();
        }
    }
    let dt_2m = t1.elapsed().as_secs_f64();
    let os_after_2m = os_snapshot_or_default();
    let disk_after_2m = query_volume_disk_perf(drive_letter).ok();
    let _ = std::fs::remove_file(&seq_path);

    let (disk_wops_2m, disk_wbytes_2m) = match (disk_before_2m, disk_after_2m) {
        (Some(b), Some(a)) => {
            let d = a.delta_since(&b);
            (d.write_count, d.bytes_written)
        }
        _ => (0, 0),
    };

    let mb_s_4k = 16.0 / dt_4k.max(1e-9);
    let mb_s_2m = 16.0 / dt_2m.max(1e-9);
    println!(
        "  Drive {drive_letter}: | 4096x4KB sync_all: {:>6.2}s ({:>6.2} MB/s) | ProcIO_WriteOps={} | DiskWriteOps={} ({:.2} MiB)",
        dt_4k,
        mb_s_4k,
        os_after_4k.io_write_ops.saturating_sub(os_before_4k.io_write_ops),
        disk_wops_4k,
        disk_wbytes_4k as f64 / MIB as f64
    );
    println!(
        "  Drive {drive_letter}: | 8x2MB Superblock : {:>6.2}s ({:>6.2} MB/s) | ProcIO_WriteOps={} | DiskWriteOps={} ({:.2} MiB) | Speedup={:.1}x",
        dt_2m,
        mb_s_2m,
        os_after_2m.io_write_ops.saturating_sub(os_before_2m.io_write_ops),
        disk_wops_2m,
        disk_wbytes_2m as f64 / MIB as f64,
        dt_4k / dt_2m.max(1e-9)
    );
}

fn run_1e_ssd_confrontation() {
    println!("\n[1e] Real Hardware SSD Confrontation (16 MiB Safe Flushed Test, Auto-Cleaned)");
    let c_temp = std::env::temp_dir().join("hyperram_ssd_probe");
    let d_temp = Path::new(r"d:\speed IO\bench_tmp");

    run_ssd_probe_on_drive('C', &c_temp);
    run_ssd_probe_on_drive('D', d_temp);

    // QlcNandSimulator WAF validation
    let run_nand = |fdp: bool, wom: bool| {
        let mut sim = QlcNandSimulator::new(NandConfig {
            page_size: 4096,
            pages_per_block: 16,
            total_blocks: 32,
            enable_fdp_streams: fdp,
            enable_wom_v: wom,
        });
        let page = vec![0x3Cu8; 4096];
        for round in 0..80usize {
            for h in 0..24usize {
                let mut hot = page.clone();
                hot[0] = (round & 0xFF) as u8;
                sim.write_stream(10_000 + h, 0, &hot);
                if h % 4 == 0 {
                    let cold_lba = (round * 6 + h / 4) % 300;
                    sim.write_stream(cold_lba, 1, &page);
                }
            }
        }
        sim.report()
    };
    let nand_base = run_nand(false, false);
    let nand_wom = run_nand(true, true);
    println!(
        "  QlcNandSimulator: Baseline WAF={:.3} (Erases={}) vs FDP+WOM-v WAF={:.3} (Erases={}, InPlaceWOM={})",
        nand_base.waf,
        nand_base.block_erases,
        nand_wom.waf,
        nand_wom.block_erases,
        nand_wom.inplace_wom_rewrites
    );
}

// ============================================================================
// (1f) Windows Optimizer Commit/Fault/I/O Audit
// ============================================================================
fn run_1f_win11_audit() {
    println!("\n[1f] Windows Optimizer Commit / PageFault / I/O Audit (32 MiB VirtualRamPool)");
    let sys_before = query_system_ram().ok();
    let mut pool = VirtualRamPool::new();
    let pages = 8192usize; // 32 MiB logical
    let mut expected = 0u64;
    for p in 0..pages {
        let mut buf = [0u8; PAGE_SIZE];
        let val = 0x1234_0000_0000_0000u64 + p as u64;
        buf[0..8].copy_from_slice(&val.to_le_bytes());
        expected = expected.wrapping_add(val);
        pool.alloc_page(&buf);
    }

    let snap_pre = os_snapshot_or_default();
    let trim_res = trim_current_process_working_set();
    let snap_trimmed = os_snapshot_or_default();

    let mut actual = 0u64;
    for p in 0..pages {
        actual = actual.wrapping_add(pool.read_u64(PageId(p as u32), 0).unwrap_or(0));
    }
    assert_eq!(actual, expected, "Bit-exact verification failed after trim");
    let snap_reaccessed = os_snapshot_or_default();

    println!(
        "  Trim Result : {:?} | SysAvailPhys={:.1} MiB",
        trim_res,
        sys_before
            .map(|s| s.avail_phys_bytes as f64 / MIB as f64)
            .unwrap_or(0.0)
    );
    println!(
        "  Pre-Trim    : WS={:.2} MiB | Commit={:.2} MiB | PF={} | IOWrite={} B",
        snap_pre.working_set_bytes as f64 / MIB as f64,
        snap_pre.private_commit_bytes as f64 / MIB as f64,
        snap_pre.page_fault_count,
        snap_pre.io_write_bytes
    );
    println!(
        "  Post-Trim   : WS={:.2} MiB | Commit={:.2} MiB | PF_Delta={} | IOWrite_Delta={} B",
        snap_trimmed.working_set_bytes as f64 / MIB as f64,
        snap_trimmed.private_commit_bytes as f64 / MIB as f64,
        snap_trimmed
            .page_fault_count
            .saturating_sub(snap_pre.page_fault_count),
        snap_trimmed
            .io_write_bytes
            .saturating_sub(snap_pre.io_write_bytes)
    );
    println!(
        "  Re-Accessed : WS={:.2} MiB | Commit={:.2} MiB | PF_Delta={} | IOWrite_Delta={} B | Bit-Exact OK",
        snap_reaccessed.working_set_bytes as f64 / MIB as f64,
        snap_reaccessed.private_commit_bytes as f64 / MIB as f64,
        snap_reaccessed
            .page_fault_count
            .saturating_sub(snap_trimmed.page_fault_count),
        snap_reaccessed
            .io_write_bytes
            .saturating_sub(snap_trimmed.io_write_bytes)
    );
    drop(pool);
}
